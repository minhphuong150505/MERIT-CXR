"""R1 prediction-level lateral fusion breakdown (pure NumPy / stdlib).

Exposes exact frontal Stage-1 OFF probabilities, lateral expert probabilities,
final R1 fused probabilities, per-class deltas, and before/after argmax labels.
Explicitly distinguishes probability shifts from causal explanations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES

R1_IMPACT_NOTE = (
    "R1 combines frontal Stage-1 (OFF) and lateral expert probabilities at the output "
    "level via log-probability residual stacking. Probability shifts show how R1 "
    "adjusted the final prediction when a lateral view was provided; a probability "
    "change after fusion is not a causal explanation of model reasoning."
)


def _validate_prob_matrix(matrix: Any, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (len(CHEXPERT_FINDINGS), len(CLASS_NAMES)):
        raise ValueError(
            f"{name} must have shape ({len(CHEXPERT_FINDINGS)}, {len(CLASS_NAMES)}), "
            f"got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite probabilities")
    if (arr < -1e-6).any() or (arr > 1.0 + 1e-6).any():
        raise ValueError(f"{name} probabilities must lie in [0, 1]")
    sums = arr.sum(axis=-1)
    if not np.allclose(sums, 1.0, atol=1e-2):
        raise ValueError(f"{name} rows must sum to 1")
    return np.clip(arr, 0.0, 1.0)


def _prob_dict(row: np.ndarray) -> dict[str, float]:
    return {name: float(val) for name, val in zip(CLASS_NAMES, row, strict=True)}


def build_r1_fusion_impact(
    frontal_probs: Any,
    lateral_probs: Any,
    fused_probs: Any,
) -> dict[str, Any]:
    """Build the structured R1 fusion impact summary from exact model probabilities."""
    p_front = _validate_prob_matrix(frontal_probs, "frontal_probs")
    p_lat = _validate_prob_matrix(lateral_probs, "lateral_probs")
    p_fused = _validate_prob_matrix(fused_probs, "fused_probs")

    findings: list[dict[str, Any]] = []
    num_label_changes = 0
    for idx, finding_name in enumerate(CHEXPERT_FINDINGS):
        front_d = _prob_dict(p_front[idx])
        lat_d = _prob_dict(p_lat[idx])
        fused_d = _prob_dict(p_fused[idx])
        delta_d = {
            cls_name: float(fused_d[cls_name] - front_d[cls_name]) for cls_name in CLASS_NAMES
        }
        front_label = max(CLASS_NAMES, key=front_d.__getitem__)
        lat_label = max(CLASS_NAMES, key=lat_d.__getitem__)
        fused_label = max(CLASS_NAMES, key=fused_d.__getitem__)
        changed = front_label != fused_label
        if changed:
            num_label_changes += 1
        findings.append(
            {
                "name": finding_name,
                "frontal_label": front_label,
                "lateral_label": lat_label,
                "fused_label": fused_label,
                "frontal_score": float(front_d[front_label]),
                "lateral_score": float(lat_d[lat_label]),
                "fused_score": float(fused_d[fused_label]),
                "frontal_probabilities": front_d,
                "lateral_probabilities": lat_d,
                "fused_probabilities": fused_d,
                "delta_probabilities": delta_d,
                "label_changed": changed,
                "max_abs_delta": float(max(abs(v) for v in delta_d.values())),
            }
        )

    return {
        "available": True,
        "method": "r1_log_prob_residual_stacking",
        "num_label_changes": num_label_changes,
        "findings": findings,
        "note": R1_IMPACT_NOTE,
    }
