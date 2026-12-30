"""Compose repository inference components for an uploaded study without constructing a cohort."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from merit_cxr.cues.rules import CUE_RULE_CUTPOINTS, classify_with_thresholds, with_cue_state
from merit_cxr.models.fusion.r1 import r1_apply_params
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES, Stage1Context

from .live import LiveInference
from .view_guard import load_view_guard

logger = logging.getLogger(__name__)


@dataclass
class R1Recipe:
    a: np.ndarray
    b: np.ndarray
    off_cut: dict[str, tuple[float, float]]
    r1_cut: dict[str, tuple[float, float]]


def load_r1_recipe(path: Path) -> R1Recipe:
    """Read only calibration arrays, leaving the recipe's cohort arrays unopened."""
    with np.load(path, allow_pickle=False) as recipe:
        names = tuple(recipe["names"].tolist())
        if len(names) != len(CHEXPERT_FINDINGS) or set(names) != set(CHEXPERT_FINDINGS):
            raise ValueError("R1 recipe has an invalid set of findings")
        order = [names.index(name) for name in CHEXPERT_FINDINGS]
        a, b = recipe["A"][:, order], recipe["B"][:, order]
        cutpoints = [recipe[k][order] for k in ("off_cut", "r1_cut")]
    if a.ndim != 2 or not len(a) or b.shape != (*a.shape, 3):
        raise ValueError("R1 recipe has invalid parameter dimensions")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not ((0 <= a) & (a <= 3)).all():
        raise ValueError("R1 recipe has invalid parameter values")
    if any(cut.shape != (14, 2) or not np.isfinite(cut).all() for cut in cutpoints):
        raise ValueError("R1 recipe has invalid cutpoints")
    return R1Recipe(a, b, *(dict(zip(CHEXPERT_FINDINGS, map(tuple, cut), strict=True)) for cut in cutpoints))


class UploadedStudyModel:
    def __init__(self, device, config, stage1, lateral, llm, recipe, context, prompt):
        from model.lavis.data.ReportDataset import create_chest_xray_transform_for_inference

        self.device, self.config, self.stage1 = device, config, stage1
        self.lateral, self.llm, self.recipe = lateral, llm, recipe
        self.context, self.prompt = context, prompt
        processor = config.datasets_cfg.mimic_cxr.vis_processor.eval
        self._image_size = int(processor.get("image_size", 448))
        self._resize_size = int(processor.get("resize_size", round(self._image_size * 512 / 448)))
        self.biovil_transform = create_chest_xray_transform_for_inference(
            self._resize_size, self._image_size
        )

    def stage1_inputs(self, frontal):
        from PIL import ImageOps

        from merit_cxr.data.transforms import pubmedclip_preprocess, resolve_pubmedclip_preprocess
        from merit_cxr.models.encoders.medclip_swin import medclip_preprocess

        gray = ImageOps.autocontrast(frontal.convert("L"), cutoff=0)
        cfg = self.config.model_cfg
        encoders = cfg.get("encoders", {}) or {}
        inputs = {"image": self.biovil_transform(gray)}
        if encoders.get("swin") and str(cfg.get("swin", {}).get("backend", "")).lower() == "medclip":
            inputs["swin_image"] = medclip_preprocess(gray)
        if encoders.get("pubmedclip") and resolve_pubmedclip_preprocess(
            cfg.get("pubmedclip", {}).get("preprocess")
        ) == "native":
            inputs["pubmedclip_image"] = pubmedclip_preprocess(gray)
        return {name: value.unsqueeze(0).to(self.device) for name, value in inputs.items()}

    def predict_with_details(self, frontal, lateral):
        import torch

        from merit_cxr.explainability.r1_impact import build_r1_fusion_impact
        from merit_cxr.models.encoders.medclip_swin import medclip_preprocess

        r1_fusion = None
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, tokens = self.stage1.forward_image(self.stage1_inputs(frontal))
                p_off = logits.float().softmax(-1).cpu().numpy()
                p = p_off
                if lateral is not None:
                    pixels = medclip_preprocess(lateral).unsqueeze(0).to(self.device)
                    fused = []
                    seed_lateral = []
                    for (encoder, heads), a, b in zip(self.lateral, self.recipe.a, self.recipe.b, strict=True):
                        votes = []
                        for configure_fold, head in heads:
                            configure_fold()
                            embeddings = encoder(pixels)
                            scores = head([embeddings[:, 1:]], [embeddings[:, 0]])
                            votes.append(scores.float().softmax(-1).cpu().numpy())
                        seed_lat = np.mean(votes, axis=0)
                        seed_lateral.append(seed_lat)
                        fused.append(r1_apply_params(p_off, [seed_lat], a[:, None], b))
                    p = np.mean(fused, axis=0)
                    p_lateral = np.mean(seed_lateral, axis=0)
                    try:
                        r1_fusion = build_r1_fusion_impact(p_off[0], p_lateral[0], p[0])
                    except Exception as exc:  # pragma: no cover - defensive isolation
                        logger.warning("R1 fusion breakdown failed (%s)", type(exc).__name__)
                        r1_fusion = None
            if tuple(p.shape) != (1, 14, 3) or tuple(tokens.shape[:2]) != (1, 32):
                raise ValueError("Unexpected Stage-1 output dimensions")
            context = replace(self.context, cutpoints=self.recipe.r1_cut) if lateral is not None else self.context
            groups = classify_with_thresholds(
                context, torch.tensor(np.log(np.clip(p[0], 1e-12, 1))), cue_rule=CUE_RULE_CUTPOINTS
            )
            record = with_cue_state({
                "qformer_embs": tokens[0].detach().cpu().half(), "pred_groups": groups,
                "ref": "", "context": {},
            }, CUE_RULE_CUTPOINTS)
            text = self.llm.generate(record, self.prompt, max_new_tokens=256, num_beams=4, length_penalty=2.0)
        probabilities = {
            name: dict(zip(CLASS_NAMES, map(float, values), strict=True))
            for name, values in zip(CHEXPERT_FINDINGS, p[0], strict=True)
        }
        return probabilities, text, r1_fusion

    def __call__(self, frontal, lateral):
        probabilities, text, _r1_fusion = self.predict_with_details(frontal, lateral)
        return probabilities, text

    def explain(
        self,
        frontal,
        lateral,
        *,
        finding: str,
        target_class: str = "positive",
        view: str = "frontal",
        model_version: str | None = None,
    ) -> dict[str, Any]:
        from merit_cxr.data.transforms import resolve_pubmedclip_preprocess
        from merit_cxr.explainability.stage1_gradcam import (
            explain_stage1_frontal,
            explain_stage1_lateral,
        )

        from .live import GuardrailError

        if view == "lateral":
            if lateral is None:
                raise GuardrailError("lateral_required")
            result = explain_stage1_lateral(
                self.lateral,
                lateral,
                finding=finding,
                target_class=target_class,
                device=self.device,
                model_version=model_version,
            )
            return result.to_payload()

        cfg = self.config.model_cfg
        pubmed_mode = resolve_pubmedclip_preprocess(
            cfg.get("pubmedclip", {}).get("preprocess")
        )
        swin_backend = str(cfg.get("swin", {}).get("backend", "medclip")).lower()
        result = explain_stage1_frontal(
            self.stage1,
            self.stage1_inputs(frontal),
            original_size=frontal.size,
            finding=finding,
            target_class=target_class,
            resize_size=self._resize_size,
            crop_size=self._image_size,
            pubmedclip_preprocess=pubmed_mode,
            swin_backend=swin_backend,
            model_version=model_version,
        )
        return result.to_payload()


def load_lateral_folds(paths_by_seed: list, config: Any, device):
    """Reuse one frozen Swin backbone across folds with the same LoRA architecture."""
    from functools import partial

    import torch

    from merit_cxr.models.encoders.lora import SWIN_STAGE34_QV, apply_lora, load_lora_state_dict
    from merit_cxr.training.r1.train_expert import build_attention_probe
    from vision_encoders.swin.swin_encoder import SwinEncoder

    swin = config.model_cfg.swin
    if str(swin.backend).lower() != "medclip":
        raise ValueError("The lateral expert requires a MedCLIP Swin backbone")
    encoder = SwinEncoder(model_name=str(swin.model_name), backend="medclip", normalize=False,
                          weights_path=str(swin.weights_path), frozen=True).to(device).eval()
    model_hyper = None
    seeds = set()
    result = []
    for paths in paths_by_seed:
        if len(paths) != 2:
            raise ValueError("Each R1 seed must have two lateral folds")
        fold_models, folds, fold_seeds = [], set(), set()
        for path in paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["arm"] != "L_lora":
                raise ValueError("Expected a lateral LoRA checkpoint")
            folds.add(checkpoint["fold"])
            fold_seeds.add(checkpoint["seed"])
            hyper = tuple(checkpoint["hyper"][k] for k in ("r", "alpha", "dropout"))
            if model_hyper is None:
                apply_lora(encoder.model, SWIN_STAGE34_QV, *hyper)
                encoder.to(device).eval()
                model_hyper = hyper
            if hyper != model_hyper:
                raise ValueError("Lateral folds have incompatible LoRA architecture")
            head = build_attention_probe([(49, encoder.embed_dim)], [encoder.embed_dim]).to(device).eval()
            head.load_state_dict(checkpoint["head"])
            fold_models.append((partial(load_lora_state_dict, encoder, checkpoint["lora"]), head))
        if folds != {0, 1} or len(fold_seeds) != 1 or seeds.intersection(fold_seeds):
            raise ValueError("Lateral checkpoint seed/fold groups do not match")
        seeds.update(fold_seeds)
        result.append((encoder, fold_models))
    return result


def load_predictor() -> UploadedStudyModel:
    import json

    import torch
    from PIL import Image

    from merit_cxr.models.reporting.medgemma import VariantLLM
    from merit_cxr.models.stage1 import build_stage1_model

    checkpoint = Path(os.environ["MERIT_STAGE1_CHECKPOINT"])
    recipe = load_r1_recipe(Path(os.environ["MERIT_R1_RECIPE"]))
    adapter = Path(os.environ["MERIT_STAGE2_ADAPTER"])
    if not (adapter / "img_proj.pt").is_file():
        raise ValueError("Stage-2 adapter is missing its visual projector")
    fold_paths = json.loads(Path(os.environ["MERIT_R1_FOLDS"]).read_text())
    if len(fold_paths) != len(recipe.a):
        raise ValueError("R1 recipe seed count does not match the configured fold groups")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    device = torch.device("cuda")
    context = Stage1Context(
        run_name="live", checkpoint_path=checkpoint, cutpoints=recipe.off_cut,
        config_path=Path(os.environ["MERIT_STAGE1_CONFIG"]),
        config_options=("model.multi_view=false", "model.loss.lambda_mpc=0.0",
                        "model.loss.lambda_view_consistency=0.0"),
    )
    config, stage1 = build_stage1_model(context, checkpoint.parent, device)
    lateral = load_lateral_folds(fold_paths, config, device)
    prompt = os.environ.get("MERIT_STAGE2_PROMPT", "paper_context")
    llm = VariantLLM("medgemma", adapter=adapter, train_adapter=False, quantize_4bit=True,
                     image_mode="qformer", legacy_prompt_style=prompt)
    llm.load_img_proj_if_present(adapter)
    llm.model.requires_grad_(False).eval()
    predict = UploadedStudyModel(device, config, stage1, lateral, llm, recipe, context, prompt)
    # A generated draft from a synthetic input is discarded; it only checks tensor compatibility.
    synthetic = Image.new("RGB", (448, 448))
    predict(synthetic, synthetic)
    logger.info("GPU model warm-up completed")
    return predict


def load_live_model(*, external_review: bool = True) -> LiveInference:
    """``external_review=False`` keeps the local view and orientation guards and sends no pixels out."""
    from .orientation_guard import load_orientation_guard

    review_image = None
    if external_review:
        from .sonnet_review import SonnetReviewer

        review_image = SonnetReviewer(os.environ["MERIT_SONNET_REVIEW_URL"],
                                      os.environ["MERIT_SONNET_REVIEW_API_KEY"])
    else:
        logger.warning("External image review is off; only the local view and orientation guards run")
    research_pilot = os.environ.get("MERIT_PUBLIC_RESEARCH_PILOT") == "1"
    if research_pilot:
        logger.warning("Research pilot enabled with provisional projection thresholds")
    if pretrained_assets := os.environ.get("MERIT_PRETRAINED_GUARD_DIR"):
        from .pretrained_view_guard import load_pretrained_view_guard

        report = os.environ.get("MERIT_PRETRAINED_GUARD_REPORT")
        guard = load_pretrained_view_guard(
            Path(pretrained_assets), Path(report) if report else None, research_pilot=research_pilot
        )
    else:
        guard = load_view_guard(Path(os.environ["MERIT_VIEW_GUARD"]))
    is_upright = load_orientation_guard(
        Path(os.environ["MERIT_ORIENTATION_GUARD"]), Path(os.environ["MERIT_ORIENTATION_GUARD_REPORT"])
    )
    return LiveInference(guard, load_predictor(), os.environ["MERIT_MODEL_VERSION"],
                         is_upright=is_upright, review_image=review_image)
