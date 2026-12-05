"""Three-class decision rules and Stage-2 abnormality cue formatting.

Leaf module: depends ONLY on ``merit_cxr.schemas`` (plus numpy/math), NEVER on
``merit_cxr.evaluation.*``, which eliminates the historical circular dependency
between classification metrics and threshold calibration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES, Stage1Context

#: ``abstain`` in :func:`apply_thresholds`: no class cleared its threshold.
ABSTAIN = -1

#: Canonical class index map matching MHCAC / Stage-1 / Stage-2.
CLASS_MAP: dict[str, int] = {"negative": 0, "positive": 1, "uncertain": 2}
ABNORMALITIES_14: list[str] = list(CHEXPERT_FINDINGS)

CUE_RULE_ARGMAX = "argmax"
CUE_RULE_PAPER = "paper_thresholds"
CUE_RULE_NONE = "none"
CUE_RULE_CUTPOINTS = "cutpoints"
CUE_RULES = (CUE_RULE_ARGMAX, CUE_RULE_PAPER, CUE_RULE_NONE, CUE_RULE_CUTPOINTS)
NON_ABSTAINING_CUE_RULES = (CUE_RULE_ARGMAX, CUE_RULE_CUTPOINTS)
DEFAULT_CUE_RULE = CUE_RULE_ARGMAX


class CalibrationError(ValueError):
    """A threshold file, cutpoint file, or calibration fit request is invalid."""


def severity_scores(probabilities: np.ndarray) -> np.ndarray:
    """``p_pos / (p_pos + p_neg)`` per cell (META-CXR Eq. 21 severity score)."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    pos, neg = probabilities[..., 1], probabilities[..., 0]
    return pos / np.maximum(pos + neg, 1e-12)


def decide_with_cutpoints(severity: np.ndarray, t1: float, t2: float) -> np.ndarray:
    """Three-class decision on severity: 0 below ``t1``, 2 in ``[t1, t2)``, 1 at/above ``t2``."""
    if t2 < t1:
        raise CalibrationError(f"cutpoints must satisfy t1 <= t2, got ({t1}, {t2})")
    s = np.asarray(severity, dtype=np.float64)
    out = np.zeros(s.shape, dtype=np.int64)
    out[s >= t1] = 2
    out[s >= t2] = 1
    return out


def apply_cutpoints(
    probabilities: np.ndarray,
    cutpoints: Mapping[str, tuple[float, float]],
    pathology_names: tuple[str, ...],
) -> np.ndarray:
    """``[N, P]`` three-class decisions under per-finding ``(t1, t2)`` cutpoints."""
    sev = severity_scores(probabilities)
    decisions = np.empty(sev.shape, dtype=np.int64)
    for index, name in enumerate(pathology_names):
        if name not in cutpoints:
            raise CalibrationError(f"no cutpoints for finding {name!r}")
        t1, t2 = cutpoints[name]
        decisions[:, index] = decide_with_cutpoints(sev[:, index], t1, t2)
    return decisions


def apply_thresholds(
    probabilities: np.ndarray,
    thresholds: Mapping[str, Mapping[str, float]],
    pathology_names: tuple[str, ...],
) -> np.ndarray:
    """``[N, P]`` class decisions under per-class Eq. 22 thresholds, or ``ABSTAIN``."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    table = np.full((len(pathology_names), len(CLASS_NAMES)), np.inf)
    for p, name in enumerate(pathology_names):
        if name not in thresholds:
            raise CalibrationError(f"no thresholds for finding {name!r}")
        for c, cls in enumerate(CLASS_NAMES):
            value = thresholds[name].get(cls)
            if value is not None and not math.isnan(float(value)):
                table[p, c] = float(value)
    margin = probabilities - table[None, :, :]
    margin[~np.isfinite(margin)] = -np.inf
    decision = margin.argmax(axis=-1)
    none = ~(margin.max(axis=-1) >= 0)
    decision[none] = ABSTAIN
    return decision


def decide_with_thresholds(
    probabilities: np.ndarray,
    thresholds: Mapping[str, Mapping[str, float]],
    pathology_names: tuple[str, ...],
) -> np.ndarray:
    """``[N, P]`` class decisions for evaluation under Eq. 22 thresholds (fallback argmax)."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    decision = apply_thresholds(probabilities, thresholds, pathology_names)
    abstained = decision == ABSTAIN
    decision[abstained] = probabilities.argmax(axis=-1)[abstained]
    return decision


def with_cue_state(record: dict[str, Any], cue_rule: str) -> dict[str, Any]:
    """Annotate fresh/legacy cached groups without changing cached tensors."""
    if cue_rule not in CUE_RULES:
        raise ValueError(f"unknown cue_rule: {cue_rule!r}; expected one of {CUE_RULES}")
    groups = record.get("pred_groups", {})
    if cue_rule == CUE_RULE_NONE:
        groups = {"positive": [], "negative": [], "uncertain": []}
        state = "not_provided"
    else:
        state = (
            "predicted"
            if any(groups.get(k) for k in ("positive", "negative", "uncertain"))
            else "abstained"
        )
    return {**record, "pred_groups": groups, "cue_rule": cue_rule, "cue_state": state}


def validate_cue_thresholds(context: Stage1Context, cue_rule: str) -> None:
    """Validate that ``paper_thresholds`` or ``cutpoints`` covers every reportable finding."""
    if cue_rule == CUE_RULE_CUTPOINTS:
        if not context.cutpoints:
            raise ValueError(
                "cue_rule=cutpoints needs --threshold-path: a cutpoint file from "
                "scripts/calibrate_thresholds.py --rule cutpoints fitted on the "
                "Stage-1 VALIDATION predictions"
            )
        missing = [
            n for n in ABNORMALITIES_14 if n != "No Finding" and n not in context.cutpoints
        ]
        if missing:
            raise ValueError(f"cutpoint file lacks {missing}")
        return
    if cue_rule != CUE_RULE_PAPER:
        return
    if not context.thresholds:
        raise ValueError(
            "cue_rule=paper_thresholds needs --threshold-path: a file from "
            "scripts/calibrate_thresholds.py fitted on the Stage-1 VALIDATION "
            "predictions"
        )
    for name in ABNORMALITIES_14:
        if name == "No Finding":
            continue
        missing = [c for c in CLASS_MAP if c not in context.threshold_for(name)]
        if missing:
            raise ValueError(f"threshold file lacks {missing} for {name}")


def classify_with_thresholds(
    context: Stage1Context,
    logits: Any,
    *,
    cue_rule: str = DEFAULT_CUE_RULE,
) -> dict[str, list[str]]:
    """Turn MHCAC's three-class logits into Stage-2 prompt P/N/U finding groups."""
    import torch

    if cue_rule not in CUE_RULES:
        raise ValueError(f"cue_rule must be one of {CUE_RULES}, got {cue_rule!r}")
    validate_cue_thresholds(context, cue_rule)
    out: dict[str, list[str]] = {"positive": [], "negative": [], "uncertain": []}
    if cue_rule == CUE_RULE_NONE:
        return out
    probs = torch.softmax(logits.float(), dim=-1).tolist()
    classes = list(CLASS_MAP)
    for abn, p in zip(ABNORMALITIES_14, probs, strict=False):
        if abn == "No Finding":
            continue
        if cue_rule == CUE_RULE_ARGMAX:
            out[classes[max(range(len(p)), key=lambda i: p[i])]].append(abn)
            continue
        if cue_rule == CUE_RULE_CUTPOINTS:
            t1, t2 = context.cutpoints[abn]
            p_neg, p_pos = float(p[CLASS_MAP["negative"]]), float(p[CLASS_MAP["positive"]])
            s = p_pos / max(p_pos + p_neg, 1e-12)
            out["positive" if s >= t2 else "uncertain" if s >= t1 else "negative"].append(abn)
            continue
        thresholds = context.threshold_for(abn)
        margins = [
            (float(p[i]) - float(thresholds[c]), c)
            for i, c in enumerate(classes)
            if thresholds.get(c) is not None
            and not math.isnan(float(thresholds[c]))
            and float(p[i]) >= float(thresholds[c])
        ]
        if margins:
            out[max(margins)[1]].append(abn)
    return out


def format_findings(groups: Mapping[str, list[str]]) -> str:
    """Format P/N/U finding groups into the canonical prompt text clause."""
    parts = []
    for key in ("positive", "negative", "uncertain"):
        if groups.get(key):
            parts.append(f"{key.capitalize()} findings: {', '.join(groups[key])}")
    return ". ".join(parts) if parts else "no common findings"
