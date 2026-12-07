"""Q-Former cross-attention capture and soft-token -> visual-patch -> X-ray mapping.

Implements the full Stage-2 Q-Former spatial attribution chain:

    MedGemma generated sentence
        -> Generated token attribution (Chefer/Abnar rollout over MedGemma)
        -> Q-Former soft-token attribution ([32])
        -> Q-Former cross-attention ([L_x, H, 32, V])
        -> Original visual patch tokens ([V], sliced by encoder span)
        -> Exact inverse preprocessing projection (Stage1CropGeometry / PadToSquareGeometry)
        -> Original radiograph coordinates ([H, W])

Scientific gate:
``QFormerSpatialAttribution.validated`` defaults to ``False``. Spatial sentence
heatmaps MUST stay disabled in user-facing UIs until the Q-Former pipeline passes
both the image-ablation gate and the Adebayo weight-randomization gate on GPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from merit_cxr.explainability import projection, rollout


@dataclass(frozen=True)
class QFormerCrossAttentionCapture:
    """Live Stage-1 Q-Former query embeddings and cross-attention weights."""

    query_embeddings: torch.Tensor  # [B, Q=32, D]
    cross_attentions: torch.Tensor  # [L_x, H, Q=32, V] fp32 for batch item 0
    spans: dict[str, slice]


@dataclass(frozen=True)
class QFormerSpatialAttribution:
    """Projected visual-patch attribution from Q-Former soft tokens onto original X-ray."""

    heatmap: torch.Tensor  # [H, W] float32 in [0, 1]
    per_stream_maps: dict[str, torch.Tensor]
    global_token_mass: dict[str, float]
    soft_token_attribution: torch.Tensor | None = None
    visual_token_attribution: torch.Tensor | None = None
    validated: bool = False


def capture_qformer_cross_attention(
    stage1: Any,
    shared_visual: Any,
) -> QFormerCrossAttentionCapture:
    """Run Stage-1 Q-Former with hooks on its cross-attention layers, cleaning up in ``finally``.

    Hooks each ``BertLayer.crossattention`` where ``layer.has_cross_attention`` is
    True, avoiding LAVIS's odd-layer ``output_attentions`` tuple indexing quirk and
    leaving ``third_party/lavis`` untouched.
    """
    qformer = stage1.Qformer
    bert = qformer.bert
    layers = bert.encoder.layer

    concat_image_embeds = stage1._qformer_tokens(shared_visual)
    batch_size = int(concat_image_embeds.shape[0])
    num_visual = int(concat_image_embeds.shape[1])
    query_tokens = stage1.query_tokens.expand(batch_size, -1, -1)
    num_queries = int(query_tokens.shape[1])

    image_atts = torch.ones(
        concat_image_embeds.shape[:-1],
        dtype=torch.long,
        device=concat_image_embeds.device,
    )

    cross_modules = [
        (idx, layer.crossattention)
        for idx, layer in enumerate(layers)
        if getattr(layer, "has_cross_attention", False) and hasattr(layer, "crossattention")
    ]
    if not cross_modules:
        raise RuntimeError("Q-Former exposes no cross-attention layers to capture")

    captured: dict[int, torch.Tensor] = {}

    def _make_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            if (
                isinstance(output, tuple)
                and len(output) > 1
                and torch.is_tensor(output[1])
                and output[1].ndim == 4
                and int(output[1].shape[2]) == num_queries
                and int(output[1].shape[3]) == num_visual
            ):
                captured[layer_idx] = output[1][0].detach().to(torch.float32).cpu()

        return _hook

    was_training = bool(getattr(qformer, "training", False))
    handles = [mod.register_forward_hook(_make_hook(idx)) for idx, mod in cross_modules]
    try:
        qformer.eval()
        with torch.no_grad():
            query_output = bert(
                query_embeds=query_tokens,
                encoder_hidden_states=concat_image_embeds,
                encoder_attention_mask=image_atts,
                output_attentions=True,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            qformer.train()

    if len(captured) != len(cross_modules):
        raise RuntimeError(
            f"captured {len(captured)} Q-Former cross-attention layers, expected {len(cross_modules)}"
        )
    stacked = torch.stack([captured[idx] for idx in sorted(captured)], dim=0)
    if not torch.isfinite(stacked).all():
        raise ValueError("captured Q-Former cross-attention contains non-finite values")
    return QFormerCrossAttentionCapture(
        query_embeddings=query_output.last_hidden_state.detach(),
        cross_attentions=stacked,
        spans=dict(shared_visual.spans),
    )


def map_soft_tokens_to_visual_tokens(
    soft_token_attribution: torch.Tensor,
    cross_attentions: torch.Tensor | Sequence[torch.Tensor],
    *,
    gradients: torch.Tensor | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Map ``[Q]`` soft-token attribution through ``[L_x, H, Q, V]`` Q-Former cross-attention to ``[V]``."""
    if not torch.is_tensor(soft_token_attribution) or soft_token_attribution.ndim != 1:
        raise ValueError("soft_token_attribution must be a 1-D [Q] tensor")
    soft = soft_token_attribution.detach().to(torch.float32)
    if not torch.isfinite(soft).all():
        raise ValueError("soft_token_attribution contains non-finite values")
    soft = soft.clamp(min=0.0)

    if isinstance(cross_attentions, Sequence) and not torch.is_tensor(cross_attentions):
        layers = [
            (item[0] if item.ndim == 4 else item).detach().to(torch.float32)
            for item in cross_attentions
        ]
        if not layers:
            raise ValueError("cross_attentions sequence must not be empty")
        cross = torch.stack(layers, dim=0)
    elif torch.is_tensor(cross_attentions):
        cross = cross_attentions.detach().to(torch.float32)
    else:
        raise TypeError("cross_attentions must be a tensor or sequence of tensors")

    if cross.ndim != 4:
        raise ValueError(
            f"cross_attentions must have shape [L_x, H, Q, V], got {tuple(cross.shape)}"
        )
    if not torch.isfinite(cross).all():
        raise ValueError("cross_attentions contains non-finite values")
    if int(cross.shape[2]) != int(soft.shape[0]):
        raise ValueError(
            f"soft_token_attribution length {soft.shape[0]} != Q-Former query count {cross.shape[2]}"
        )

    weighted = cross
    if gradients is not None:
        grad = gradients.detach().to(torch.float32)
        if grad.shape != cross.shape:
            raise ValueError(
                f"gradients shape {tuple(grad.shape)} != cross_attentions shape {tuple(cross.shape)}"
            )
        if not torch.isfinite(grad).all():
            raise ValueError("cross-attention gradients contain non-finite values")
        weighted = (cross * grad).clamp(min=0.0)

    # Average over heads and cross-attention layers -> [Q, V], row-normalized per query.
    matrix = weighted.clamp(min=0.0).mean(dim=(0, 1))
    row_sums = matrix.sum(dim=-1, keepdim=True)
    matrix = torch.where(row_sums > 0, matrix / row_sums, torch.zeros_like(matrix))

    visual = torch.matmul(soft.to(matrix.device), matrix)
    if normalize:
        total = visual.sum()
        visual = visual / total if float(total) > 0.0 else torch.zeros_like(visual)
    return visual


def project_qformer_visual_attribution(
    visual_attribution: torch.Tensor,
    spans: Mapping[str, slice],
    stream_layouts: Mapping[str, Any],
    frame: projection.OriginalFrame,
    *,
    canvas_hw: tuple[int, int] | None = None,
    resize_size: int = 512,
    crop_size: int = 448,
    pubmedclip_preprocess: str = "biovil_tensor",
    swin_backend: str = "medclip",
    validated: bool = False,
) -> QFormerSpatialAttribution:
    """Slice ``[V]`` visual-token attribution per encoder, peel global tokens, and project to original X-ray."""
    if not torch.is_tensor(visual_attribution) or visual_attribution.ndim != 1:
        raise ValueError("visual_attribution must be a 1-D [V] tensor")
    if not torch.isfinite(visual_attribution).all():
        raise ValueError("visual_attribution contains non-finite values")

    target_hw = canvas_hw if canvas_hw is not None else frame.canvas()
    per_stream_maps: dict[str, torch.Tensor] = {}
    global_token_mass: dict[str, float] = {}

    for name, span in sorted(spans.items(), key=lambda item: item[1].start):
        stream_vec = visual_attribution[span]
        layout = stream_layouts.get(name)
        num_global = int(getattr(layout, "num_global_tokens", 0)) if layout is not None else 0
        if layout is not None and int(stream_vec.shape[0]) != int(layout.num_tokens):
            raise ValueError(
                f"stream {name!r} has {stream_vec.shape[0]} tokens but layout declares {layout.num_tokens}"
            )
        global_vec, spatial_vec = projection.split_global_tokens(stream_vec, num_global)
        global_token_mass[name] = float(global_vec.sum().item()) if global_vec.numel() else 0.0

        grid = projection.infer_square_grid(int(spatial_vec.shape[0]))
        grid_2d = spatial_vec.to(torch.float32).reshape(grid.height, grid.width)

        if name == "swin" and swin_backend == "medclip":
            geom = projection.PadToSquareGeometry.from_original(frame)
            mapped = projection.padded_square_map_in_original(
                grid_2d, geom, canvas_hw=target_hw, normalize=True
            )
        elif name == "pubmedclip" and pubmedclip_preprocess == "native":
            geom = projection.Stage1CropGeometry.from_original(frame, short_side=224, crop_size=224)
            mapped = projection.stage1_map_in_original(
                grid_2d, geom, canvas_hw=target_hw, normalize=True
            )
        else:
            geom = projection.Stage1CropGeometry.from_original(
                frame, short_side=resize_size, crop_size=crop_size
            )
            mapped = projection.stage1_map_in_original(
                grid_2d, geom, canvas_hw=target_hw, normalize=True
            )
        per_stream_maps[name] = mapped

    if not per_stream_maps:
        raise ValueError("spans produced no spatial visual streams")

    fused = projection.normalize_map(torch.stack(list(per_stream_maps.values()), dim=0).mean(dim=0))
    return QFormerSpatialAttribution(
        heatmap=fused,
        per_stream_maps=per_stream_maps,
        global_token_mass=global_token_mass,
        visual_token_attribution=visual_attribution.detach().cpu(),
        validated=bool(validated),
    )


def attribute_qformer_sentence(
    medgemma_attention: torch.Tensor,
    soft_token_span: Any,
    query_positions: Sequence[int],
    cross_attentions: torch.Tensor | Sequence[torch.Tensor],
    spans: Mapping[str, slice],
    stream_layouts: Mapping[str, Any],
    frame: projection.OriginalFrame,
    *,
    medgemma_gradients: torch.Tensor | None = None,
    qformer_gradients: torch.Tensor | None = None,
    rollout_method: str = rollout.METHOD_CHEFER,
    canvas_hw: tuple[int, int] | None = None,
    resize_size: int = 512,
    crop_size: int = 448,
    pubmedclip_preprocess: str = "biovil_tensor",
    swin_backend: str = "medclip",
    validated: bool = False,
) -> QFormerSpatialAttribution:
    """End-to-end Q-Former sentence attribution: MedGemma -> 32 soft tokens -> visual patches -> X-ray."""
    fused_lm = rollout.fuse_heads(medgemma_attention, medgemma_gradients)
    rollout_matrix, _trace = rollout.rollout(
        fused_lm,
        method=rollout_method,
        gradient_weighted=medgemma_gradients is not None,
    )
    soft_attr = rollout.span_attribution(
        rollout_matrix,
        query_positions,
        soft_token_span.positions,
        normalize=True,
    )
    visual_attr = map_soft_tokens_to_visual_tokens(
        soft_attr,
        cross_attentions,
        gradients=qformer_gradients,
        normalize=True,
    )
    result = project_qformer_visual_attribution(
        visual_attr,
        spans=spans,
        stream_layouts=stream_layouts,
        frame=frame,
        canvas_hw=canvas_hw,
        resize_size=resize_size,
        crop_size=crop_size,
        pubmedclip_preprocess=pubmedclip_preprocess,
        swin_backend=swin_backend,
        validated=validated,
    )
    return QFormerSpatialAttribution(
        heatmap=result.heatmap,
        per_stream_maps=result.per_stream_maps,
        global_token_mass=result.global_token_mass,
        soft_token_attribution=soft_attr.detach().cpu(),
        visual_token_attribution=result.visual_token_attribution,
        validated=result.validated,
    )
