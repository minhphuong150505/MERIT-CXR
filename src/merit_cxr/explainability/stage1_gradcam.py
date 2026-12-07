"""On-demand class-specific Grad-CAM for MERIT-CXR Stage 1 and R1 lateral experts.

Runs strictly as an independent observer:
* Normal inference stays inside ``torch.inference_mode()`` and is untouched.
* Frozen vision encoders run under ``torch.no_grad()``; gradients are taken
  only with respect to the captured spatial activations via
  ``torch.autograd.grad(..., retain_graph=False, create_graph=False)``, so
  zero parameter gradients are allocated and no computation graph is retained.
* Model flags (``training``, ``capture_streams``, ``_last_cam_streams``) are
  always restored in ``finally``.
"""

from __future__ import annotations

import base64
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
import torch
from PIL import Image

from merit_cxr.explainability.projection import (
    MODE_BILINEAR,
    OriginalFrame,
    PadToSquareGeometry,
    Stage1CropGeometry,
    normalize_map,
    padded_square_map_in_original,
    stage1_map_in_original,
)
from merit_cxr.models.encoders.shared_tokens import SharedVisualTokens
from merit_cxr.models.mhcac.explanation import (
    _cam_from_gradients,
    class_margin_score,
    resolve_target_class,
)
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES

XAI_VERSION = "1.0"
SCHEMA_VERSION = "1.0"

# Perceptually uniform Inferno-inspired 6-stop colormap (RGB in [0, 255]).
# Evaluated cleanly without matplotlib so GPU/CPU inference stays lightweight.
_COLORMAP_STOPS = np.asarray(
    [
        [0.00, 15.0, 23.0, 42.0],    # deep slate
        [0.20, 62.0, 32.0, 108.0],   # dark indigo
        [0.45, 148.0, 42.0, 96.0],   # magenta-plum
        [0.70, 219.0, 88.0, 44.0],   # vermilion
        [0.88, 248.0, 166.0, 32.0],  # warm amber
        [1.00, 252.0, 245.0, 182.0], # pale cream peak
    ],
    dtype=np.float32,
)


def _build_colormap_lut() -> np.ndarray:
    positions = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    stops = _COLORMAP_STOPS[:, 0]
    lut = np.empty((256, 3), dtype=np.uint8)
    for channel in range(3):
        values = np.interp(positions, stops, _COLORMAP_STOPS[:, channel + 1])
        lut[:, channel] = np.clip(np.round(values), 0, 255).astype(np.uint8)
    return lut


_COLORMAP_LUT = _build_colormap_lut()


@dataclass(frozen=True)
class Stage1ExplanationResult:
    """Structured result of one class-specific Grad-CAM explanation pass."""

    finding: str
    target_class: str
    predicted_class: str
    method: str
    view: str
    score: float
    class_margin: float
    probabilities: dict[str, float]
    heatmap: np.ndarray  # [H, W] float32 in [0, 1]
    heatmap_png_base64: str
    width: int
    height: int
    streams_used: tuple[str, ...]
    model_version: str | None = None
    xai_version: str = XAI_VERSION
    schema_version: str = SCHEMA_VERSION

    def to_payload(self, *, model_version: str | None = None) -> dict[str, Any]:
        return {
            "status": "success",
            "schema_version": self.schema_version,
            "finding": self.finding,
            "target_class": self.target_class,
            "predicted_class": self.predicted_class,
            "method": self.method,
            "view": self.view,
            "score": self.score,
            "class_margin": self.class_margin,
            "probabilities": dict(self.probabilities),
            "heatmap_png_base64": self.heatmap_png_base64,
            "width": self.width,
            "height": self.height,
            "streams_used": list(self.streams_used),
            "model_version": model_version if model_version is not None else self.model_version,
            "xai_version": self.xai_version,
        }


def validate_finding_name(finding: str) -> tuple[str, int]:
    """Validate a finding against the canonical 14 CheXpert labels and return its index."""
    if not isinstance(finding, str) or finding not in CHEXPERT_FINDINGS:
        raise ValueError(f"unsupported finding {finding!r}; expected one of {CHEXPERT_FINDINGS}")
    return finding, CHEXPERT_FINDINGS.index(finding)


def render_heatmap_png_base64(heatmap: np.ndarray | torch.Tensor) -> str:
    """Encode a finite 2-D ``[H, W]`` attribution map in ``[0, 1]`` as an RGBA PNG.

    Alpha tracks attribution intensity smoothly so zero-attribution regions remain
    transparent in overlay mode and constant zero maps produce zero alpha everywhere.
    """
    array = (
        heatmap.detach().float().cpu().numpy()
        if torch.is_tensor(heatmap)
        else np.asarray(heatmap, dtype=np.float32)
    )
    if array.ndim != 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"heatmap must be a non-empty 2-D [H, W] array, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("heatmap contains non-finite values")
    clamped = np.clip(array, 0.0, 1.0)
    indices = np.clip(np.round(clamped * 255.0), 0, 255).astype(np.uint8)
    rgb = _COLORMAP_LUT[indices]
    # Preserve exact 0 where attribution is 0; gently lift low non-zero values for legibility.
    alpha = np.where(clamped > 0.0, np.round(np.power(clamped, 0.85) * 255.0), 0.0)
    rgba = np.concatenate([rgb, np.clip(alpha, 0, 255).astype(np.uint8)[..., None]], axis=-1)
    buffer = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_heatmap_png_base64(encoded: str) -> Image.Image:
    """Decode a base64 PNG heatmap back to a PIL image (primarily for validation/tests)."""
    raw = base64.b64decode(encoded)
    with Image.open(BytesIO(raw), formats=["PNG"]) as image:
        image.load()
        return image.copy()


def _project_stream_cam_to_original(
    cam_2d: torch.Tensor,
    stream_name: str,
    frame: OriginalFrame,
    canvas_hw: tuple[int, int],
    *,
    resize_size: int,
    crop_size: int,
    pubmedclip_preprocess: str,
    swin_backend: str,
) -> torch.Tensor:
    """Project one stream's 2-D Grad-CAM back onto the original aspect-preserving canvas."""
    if stream_name == "swin" and swin_backend == "medclip":
        geom = PadToSquareGeometry.from_original(frame)
        return padded_square_map_in_original(
            cam_2d, geom, canvas_hw=canvas_hw, mode=MODE_BILINEAR, normalize=True
        )
    if stream_name == "pubmedclip" and pubmedclip_preprocess == "native":
        geom = Stage1CropGeometry.from_original(frame, short_side=224, crop_size=224)
        return stage1_map_in_original(
            cam_2d, geom, canvas_hw=canvas_hw, mode=MODE_BILINEAR, normalize=True
        )
    geom = Stage1CropGeometry.from_original(frame, short_side=resize_size, crop_size=crop_size)
    return stage1_map_in_original(
        cam_2d, geom, canvas_hw=canvas_hw, mode=MODE_BILINEAR, normalize=True
    )


def explain_stage1_frontal(
    stage1: Any,
    inputs: dict[str, torch.Tensor],
    original_size: tuple[int, int],
    *,
    finding: str,
    target_class: int | str,
    resize_size: int = 512,
    crop_size: int = 448,
    pubmedclip_preprocess: str = "biovil_tensor",
    swin_backend: str = "medclip",
    max_side: int = 448,
    model_version: str | None = None,
) -> Stage1ExplanationResult:
    """Compute class-specific Grad-CAM for one finding on the Stage-1 frontal MHCAC branch."""
    finding_name, label_index = validate_finding_name(finding)
    class_index = resolve_target_class(target_class)
    class_name = CLASS_NAMES[class_index]
    frame = OriginalFrame(int(original_size[0]), int(original_size[1]))
    canvas_hw = frame.canvas(max_side=max_side)

    mhcac = stage1.mhcac
    was_stage1_training = bool(getattr(stage1, "training", False))
    was_mhcac_training = bool(getattr(mhcac, "training", False))
    was_capture = bool(getattr(mhcac, "capture_streams", False))

    device = inputs["image"].device
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )

    try:
        stage1.eval()
        mhcac.eval()

        # 1. Run frozen vision encoders without building an encoder autograd graph.
        with torch.no_grad(), amp_ctx:
            shared_visual = stage1._encode_image_streams(
                inputs["image"],
                apply_aug=False,
                swin_image=inputs.get("swin_image"),
                pubmedclip_image=inputs.get("pubmedclip_image"),
            )

        # 2. Detach shared visual tokens and enable grad ONLY on this tensor so
        #    frozen MHCAC parameters still transmit gradients back to captured spatial streams.
        grad_tokens = shared_visual.tokens.detach().float().requires_grad_(True)
        grad_shared = SharedVisualTokens(tokens=grad_tokens, spans=dict(shared_visual.spans))

        mhcac.capture_streams = True
        with torch.enable_grad(), amp_ctx:
            mhcac_outputs = mhcac(
                grad_shared,
                text_embeddings=None,
                labels=None,
            )
            logits = mhcac_outputs[0]
            captured = dict(mhcac._last_cam_streams or {})

            if not captured:
                raise RuntimeError("MHCAC did not expose any spatial Grad-CAM streams")
            selected_names = getattr(stage1, "explanation_streams", None)
            if selected_names is not None:
                captured = {
                    name: value for name, value in captured.items() if name in selected_names
                }
            if not captured:
                raise RuntimeError("no captured MHCAC stream matches explanation_streams")

            margin = class_margin_score(logits, label_index, class_index)
            ordered_names = sorted(captured)
            activations = [captured[name][0] for name in ordered_names]
            grids = [captured[name][1] for name in ordered_names]

            gradients = torch.autograd.grad(
                outputs=margin.sum(),
                inputs=activations,
                retain_graph=False,
                create_graph=False,
            )

            projected_maps: list[torch.Tensor] = []
            for name, activation, gradient, grid_hw in zip(
                ordered_names, activations, gradients, grids, strict=True
            ):
                cam = _cam_from_gradients(activation, gradient, grid_hw)[0].detach().cpu()
                projected = _project_stream_cam_to_original(
                    cam,
                    name,
                    frame,
                    canvas_hw,
                    resize_size=resize_size,
                    crop_size=crop_size,
                    pubmedclip_preprocess=pubmedclip_preprocess,
                    swin_backend=swin_backend,
                )
                projected_maps.append(projected)

        fused_map = normalize_map(torch.stack(projected_maps, dim=0).mean(dim=0))
        heatmap_np = fused_map.numpy().astype(np.float32, copy=False)
        if not np.isfinite(heatmap_np).all():
            raise RuntimeError("fused Stage-1 Grad-CAM contains non-finite values")

        probs_row = logits[0, label_index].detach().float().softmax(-1).cpu().numpy()
        probabilities = {
            name: float(val) for name, val in zip(CLASS_NAMES, probs_row, strict=True)
        }
        predicted_class = max(CLASS_NAMES, key=probabilities.__getitem__)
        png_b64 = render_heatmap_png_base64(heatmap_np)

        return Stage1ExplanationResult(
            finding=finding_name,
            target_class=class_name,
            predicted_class=predicted_class,
            method="grad_cam",
            view="frontal",
            score=float(probabilities[class_name]),
            class_margin=float(margin[0].detach().float().cpu().item()),
            probabilities=probabilities,
            heatmap=heatmap_np,
            heatmap_png_base64=png_b64,
            width=int(heatmap_np.shape[1]),
            height=int(heatmap_np.shape[0]),
            streams_used=tuple(ordered_names),
            model_version=model_version,
        )
    finally:
        mhcac.capture_streams = was_capture
        mhcac._last_cam_streams = None
        if was_stage1_training:
            stage1.train()
        if was_mhcac_training:
            mhcac.train()


def explain_stage1_lateral(
    lateral_models: list[tuple[Any, list[tuple[Any, Any]]]],
    lateral_image: Image.Image,
    *,
    finding: str,
    target_class: int | str,
    max_side: int = 448,
    device: torch.device | None = None,
    model_version: str | None = None,
) -> Stage1ExplanationResult:
    """Compute class-specific Grad-CAM for the R1 MedCLIP-Swin+LoRA lateral expert.

    Runs the Swin encoder under ``torch.no_grad()``, then differentiates the
    three-class margin ``S_c = z_c - max_{j != c}(z_j)`` through each fold's
    attention probe with respect to the 7x7 spatial patch tokens (excluding the
    pooled token at index 0), averaging normalized CAMs across ensemble folds/seeds
    and projecting back onto the unpadded original lateral radiograph aspect ratio.
    """
    from merit_cxr.models.encoders.medclip_swin import medclip_preprocess

    if not lateral_models:
        raise ValueError("lateral_models must not be empty")
    finding_name, label_index = validate_finding_name(finding)
    class_index = resolve_target_class(target_class)
    class_name = CLASS_NAMES[class_index]

    frame = OriginalFrame(int(lateral_image.width), int(lateral_image.height))
    canvas_hw = frame.canvas(max_side=max_side)
    geom = PadToSquareGeometry.from_original(frame)

    first_encoder = lateral_models[0][0]
    if device is None:
        try:
            device = next(first_encoder.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    pixels = medclip_preprocess(lateral_image).unsqueeze(0).to(device)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )

    saved_states: list[tuple[Any, bool]] = []
    seen_ids: set[int] = set()
    for encoder, heads in lateral_models:
        if id(encoder) not in seen_ids:
            saved_states.append((encoder, bool(getattr(encoder, "training", False))))
            seen_ids.add(id(encoder))
        for _configure_fold, head in heads:
            if id(head) not in seen_ids:
                saved_states.append((head, bool(getattr(head, "training", False))))
                seen_ids.add(id(head))

    try:
        seed_cams: list[torch.Tensor] = []
        seed_probs: list[np.ndarray] = []
        seed_margins: list[float] = []

        for encoder, heads in lateral_models:
            encoder.eval()
            fold_cams: list[torch.Tensor] = []
            fold_probs: list[np.ndarray] = []
            fold_margins: list[float] = []
            for configure_fold, head in heads:
                configure_fold()
                head.eval()
                with torch.no_grad(), amp_ctx:
                    embeddings = encoder(pixels)
                if embeddings.ndim != 3 or embeddings.shape[1] != 50:
                    raise ValueError(
                        f"lateral Swin encoder produced shape {tuple(embeddings.shape)}; "
                        "expected 50 tokens (1 pooled + 7x7 spatial patches)"
                    )
                patch_tokens = embeddings[:, 1:].detach().float().requires_grad_(True)
                global_token = embeddings[:, 0].detach().float()
                with torch.enable_grad():
                    logits = head([patch_tokens], [global_token])
                    margin = class_margin_score(logits, label_index, class_index)
                    gradients = torch.autograd.grad(
                        outputs=margin.sum(),
                        inputs=patch_tokens,
                        retain_graph=False,
                        create_graph=False,
                    )[0]
                    cam = _cam_from_gradients(patch_tokens, gradients, (7, 7))[0].detach().cpu()
                    fold_cams.append(normalize_map(cam))
                    fold_probs.append(
                        logits[0, label_index].detach().float().softmax(-1).cpu().numpy()
                    )
                    fold_margins.append(float(margin[0].detach().float().cpu().item()))
            seed_cams.append(normalize_map(torch.stack(fold_cams, dim=0).mean(dim=0)))
            seed_probs.append(np.mean(fold_probs, axis=0))
            seed_margins.append(float(np.mean(fold_margins)))

        ensemble_cam = torch.stack(seed_cams, dim=0).mean(dim=0)
        projected = padded_square_map_in_original(
            ensemble_cam, geom, canvas_hw=canvas_hw, mode=MODE_BILINEAR, normalize=True
        )
        heatmap_np = projected.numpy().astype(np.float32, copy=False)
        if not np.isfinite(heatmap_np).all():
            raise RuntimeError("lateral expert Grad-CAM contains non-finite values")

        mean_probs = np.mean(seed_probs, axis=0)
        probabilities = {
            name: float(val) for name, val in zip(CLASS_NAMES, mean_probs, strict=True)
        }
        predicted_class = max(CLASS_NAMES, key=probabilities.__getitem__)
        png_b64 = render_heatmap_png_base64(heatmap_np)

        return Stage1ExplanationResult(
            finding=finding_name,
            target_class=class_name,
            predicted_class=predicted_class,
            method="grad_cam",
            view="lateral",
            score=float(probabilities[class_name]),
            class_margin=float(np.mean(seed_margins)),
            probabilities=probabilities,
            heatmap=heatmap_np,
            heatmap_png_base64=png_b64,
            width=int(heatmap_np.shape[1]),
            height=int(heatmap_np.shape[0]),
            streams_used=("lateral_swin_lora",),
            model_version=model_version,
        )
    finally:
        for mod, was_training in saved_states:
            if was_training:
                mod.train()
            else:
                mod.eval()
