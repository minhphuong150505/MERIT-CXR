"""SigLIP-style ITC and GradCache helpers for Stage-1 representation learning.

The GradCache chunking path lives inside ``Blip2Qformer`` in
``third_party/lavis/models/blip2_models/blip2_qformer.py`` so that Phase 1a can
score a full 128 x 128 contrastive matrix while holding activations for only 32
studies at a time on a 16 GB GPU. This module exposes clean configuration
validation and lazy access to those helpers without duplicating tensor math.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GradCacheConfig:
    """Validated GradCache chunking configuration for Phase 1a."""

    batch_size: int = 128
    chunk_size: int = 32

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.chunk_size < 0:
            raise ValueError(f"chunk_size must be >= 0 (0 disables GradCache), got {self.chunk_size}")

    @property
    def enabled(self) -> bool:
        return self.chunk_size > 0

    @property
    def num_chunks(self) -> int:
        if not self.enabled:
            return 1
        return (self.batch_size + self.chunk_size - 1) // self.chunk_size


def load_siglip_loss_fn() -> Any:
    """Lazily return the SigLIP contrastive loss helper from ``Blip2Qformer``."""
    from merit_cxr.runtime.lavis_bridge import ensure_lavis_on_path

    ensure_lavis_on_path()
    from model.lavis.models.blip2_models.blip2_qformer import siglip_contrastive_loss

    return siglip_contrastive_loss
