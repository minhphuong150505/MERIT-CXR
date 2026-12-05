"""Stage-1 feature extraction: frozen-encoder cache precompute and Stage-2 record builder."""

from __future__ import annotations

from merit_cxr.training.stage2.engine import (
    STAGE1_IMAGE_INPUT_KEYS,
    build_stage1_records,
    stage1_cohort_fingerprint,
)

__all__ = [
    "STAGE1_IMAGE_INPUT_KEYS",
    "build_stage1_records",
    "stage1_cohort_fingerprint",
    "precompute_main",
]


def precompute_main(argv: list[str] | None = None) -> int:
    """Lazy wrapper for frozen-encoder feature precomputation (requires LAVIS)."""
    from merit_cxr.inference.precompute_features import main as _main

    return int(_main(argv) or 0)
