"""R1 Lateral Expert model architecture: MedCLIP Swin-Tiny + LoRA + attention head.

The lateral expert predicts three-class probabilities over the 14 CheXpert
findings from lateral chest radiographs, feeding the prediction-level R1
residual stacker (:mod:`merit_cxr.models.fusion.r1`).
"""

from __future__ import annotations

from typing import Any

from merit_cxr.models.encoders.lora import inject_swin_lora, lora_parameters
from merit_cxr.models.encoders.medclip_swin import (
    MEDCLIP_IMG_SIZE,
    MEDCLIP_MEAN,
    MEDCLIP_STD,
    MedClipSwinEncoder,
    load_medclip_swin,
    medclip_preprocess,
)

__all__ = [
    "MEDCLIP_IMG_SIZE",
    "MEDCLIP_MEAN",
    "MEDCLIP_STD",
    "MedClipSwinEncoder",
    "inject_swin_lora",
    "load_medclip_swin",
    "lora_parameters",
    "medclip_preprocess",
    "build_lateral_lora_backbone",
]


def build_lateral_lora_backbone(
    weights_path: str,
    *,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    stages: tuple[int, ...] = (2, 3),
    device: str = "cpu",
) -> tuple[Any, list[Any]]:
    """Load frozen MedCLIP Swin-Tiny and inject LoRA adapters onto selected stages."""
    encoder = load_medclip_swin(weights_path=weights_path, frozen=True)
    if lora_rank > 0:
        inject_swin_lora(
            encoder,
            stages=stages,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
    encoder.to(device)
    return encoder, list(lora_parameters(encoder))
