"""Stage-1 classification inference and prediction-level R1 combination."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from merit_cxr.models.fusion.r1 import apply_r1_split
from merit_cxr.schemas import ClassificationPredictions


def predict_stage1_split(
    *,
    cfg_path: str | Path,
    checkpoint_path: str | Path,
    split: str = "test",
    output_dir: str | Path,
    options: list[str] | None = None,
) -> int:
    """Run Stage-1 evaluate-only inference via the canonical Stage-1 runner."""
    from merit_cxr.training.stage1.trainer import main as stage1_main

    cli_opts = [
        "run.evaluate=true",
        f"run.output_dir={output_dir}",
        f"run.resume_ckpt_path={checkpoint_path}",
        f"run.test_splits=[{split}]",
        "run.save_predictions=true",
        *(options or []),
    ]
    return stage1_main(["--cfg-path", str(cfg_path), "--options", *cli_opts])


def combine_off_with_r1_predictions(
    off: ClassificationPredictions,
    *,
    pl_indices: np.ndarray,
    lateral_expert_probs: list[np.ndarray],
    A: np.ndarray,
    B: np.ndarray,
    gate: str = "none",
    metadata_extra: dict[str, Any] | None = None,
) -> ClassificationPredictions:
    """Apply fitted R1 parameters to paired frontal+lateral studies only.

    Studies without a paired lateral radiograph retain their OFF probabilities
    bit-for-bit.
    """
    combined = apply_r1_split(
        off.probabilities,
        pl_indices=pl_indices,
        pl_experts=lateral_expert_probs,
        A=A,
        B=B,
        gate=gate,
    )
    meta = dict(off.metadata)
    meta["fusion"] = "r1_residual_stacking"
    meta["r1_gate"] = gate
    if metadata_extra:
        meta.update(metadata_extra)
    return ClassificationPredictions(
        labels=off.labels.copy(),
        probabilities=combined,
        pathology_names=off.pathology_names,
        sample_keys=off.sample_keys.copy(),
        logits=None,
        view_positions=off.view_positions.copy() if off.view_positions is not None else None,
        num_views=off.num_views.copy() if off.num_views is not None else None,
        metadata=meta,
    )
