"""Per-class decision thresholds, as the META-CXR paper fits them (Sec. V-C).

For every finding and every one of its THREE classes the paper draws the
one-vs-rest ROC curve of that class's softmax probability and takes the
threshold closest to the top-left corner (Eq. 22):

    distance = sqrt((1 - TPR)^2 + FPR^2)

Fig. 11 shows the result: one threshold per (finding, class), for Positive,
Negative and Uncertain alike. The thresholds are used when building the LLM
prompt -- "we only consider abnormalities with a confidence score higher than
the relevant threshold for each abnormality" -- not to turn the classifier
into a binary one. The classification metrics themselves use argmax
(``classification_metrics.decide``), as the reference code does.

Fit on VALIDATION only. Nothing here reads the test split.

This replaces the binary positive-threshold calibration that lived here until
2026-09-29 (D-023).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from merit_cxr.cues.rules import (
    ABSTAIN,
    CalibrationError,
    apply_cutpoints,
    apply_thresholds,
    decide_with_cutpoints,
    decide_with_thresholds,
    severity_scores,
)
from merit_cxr.schemas import CLASS_NAMES, MISSING, ClassificationPredictions

__all__ = [
    "ABSTAIN",
    "CUTPOINT_FORMAT",
    "CUTPOINT_OBJECTIVES",
    "CalibrationError",
    "CutpointFile",
    "THRESHOLD_FORMAT",
    "ThresholdFile",
    "apply_cutpoints",
    "apply_thresholds",
    "decide_with_cutpoints",
    "decide_with_thresholds",
    "fit_class_thresholds",
    "fit_severity_cutpoints",
    "load_cutpoint_file",
    "load_cutpoints",
    "load_thresholds",
    "present_fbeta",
    "roc_distance_threshold",
    "severity_scores",
]

#: Written into every threshold file; a reader refuses any other value, so a
#: file from the retired binary calibration cannot be mistaken for this one.
THRESHOLD_FORMAT = "meta_cxr_per_class_roc_distance_v1"


def roc_distance_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Eq. 22: the ROC threshold minimising ``sqrt((1-TPR)^2 + FPR^2)``.

    Candidate thresholds are the distinct scores (predict the class when
    ``score >= threshold``). Returns ``nan`` when either side is absent -- a
    class that never occurs has no ROC curve and no threshold.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(bool)
    n_pos = int(y_true.sum())
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    fp = np.cumsum(~sorted_true)
    last_of_tie = np.r_[np.where(np.diff(sorted_scores))[0], sorted_scores.size - 1]
    tpr = tp[last_of_tie] / n_pos
    fpr = fp[last_of_tie] / n_neg
    distance = np.sqrt((1.0 - tpr) ** 2 + fpr**2)
    return float(sorted_scores[last_of_tie][int(np.argmin(distance))])


def fit_class_thresholds(
    predictions: ClassificationPredictions,
) -> dict[str, dict[str, float]]:
    """``{finding: {class: threshold}}`` for all findings and all three classes."""
    out: dict[str, dict[str, float]] = {}
    for index, name in enumerate(predictions.pathology_names):
        valid = predictions.labels[:, index] != MISSING
        labels = predictions.labels[valid, index]
        probs = predictions.probabilities[valid, index, :]
        out[name] = {
            cls: roc_distance_threshold(probs[:, c], labels == c)
            for c, cls in enumerate(CLASS_NAMES)
        }
    return out


@dataclass
class ThresholdFile:
    thresholds: dict[str, dict[str, float]]
    metadata: dict

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": THRESHOLD_FORMAT,
            "thresholds": {
                name: {
                    cls: (None if math.isnan(v) else float(v)) for cls, v in by_class.items()
                }
                for name, by_class in self.thresholds.items()
            },
            "metadata": self.metadata,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return path


def load_thresholds(path: str | Path) -> dict[str, dict[str, float]]:
    """Read a per-class threshold file. Refuses any other format."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"threshold file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != THRESHOLD_FORMAT:
        raise CalibrationError(
            f"{path} is not a per-class threshold file (format "
            f"{payload.get('format')!r}, expected {THRESHOLD_FORMAT!r}). Binary "
            "positive-only threshold files were retired on 2026-09-29 (D-023); "
            "refit with scripts/calibrate_thresholds.py on the validation split."
        )
    out: dict[str, dict[str, float]] = {}
    for name, by_class in payload["thresholds"].items():
        missing = set(CLASS_NAMES) - set(by_class)
        if missing:
            raise CalibrationError(f"{path}: {name} lacks classes {sorted(missing)}")
        out[name] = {
            cls: (float("nan") if by_class[cls] is None else float(by_class[cls]))
            for cls in CLASS_NAMES
        }
    return out


# ---------------------------------------------------------------------------
# Ordinal cutpoints on the positive-vs-negative axis (2026-10-01; HEADLINE
# decision rule since 2026-10-10, user decision)
# ---------------------------------------------------------------------------
#
# NOT the paper's protocol (the paper reports argmax). Uncertain cases sit
# BETWEEN negatives and positives on s = p_pos / (p_pos + p_neg)
# (docs/handoff/plan-2026-09-30-...), so a finding can be decided by two
# cutpoints on s: Negative below t1, Uncertain in [t1, t2), Positive at or above
# t2. One cutpoint (t1 == t2) never calls Uncertain. Fit on VALIDATION only.
# Since 2026-10-10 this project's headline Stage-1 numbers use the two-cutpoint
# rule (scripts/evaluate_stage1.py --cutpoints); argmax is still reported
# beside them as the paper-protocol reference.

CUTPOINT_OBJECTIVES = ("weighted_f1", "macro_recall", "present_fbeta")


def present_fbeta(present: np.ndarray, called: np.ndarray, beta: float) -> float:
    """F-beta of "present" (P or U) vs Negative; 0 when nothing is present or called.

    ``beta > 1`` weighs recall above precision (beta = 2: recall counts four times).
    """
    present, called = np.asarray(present, bool), np.asarray(called, bool)
    tp = float(np.sum(present & called))
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * float(np.sum(present & ~called)) + float(np.sum(~present & called))
    return (1.0 + b2) * tp / denom if denom > 0 else 0.0


def fit_severity_cutpoints(
    predictions: ClassificationPredictions,
    *,
    objective: str = "weighted_f1",
    allow_uncertain: bool = True,
    grid_size: int = 121,
    min_uncertain: int = 5,
    beta: float = 2.0,
) -> dict[str, tuple[float, float]]:
    """``{finding: (t1, t2)}`` maximising ``objective`` per finding.

    Candidates are ``grid_size`` quantiles of the finding's own severity scores.
    A finding with fewer than ``min_uncertain`` Uncertain cells, or
    ``allow_uncertain=False``, gets a single cutpoint (``t1 == t2``).
    Ties keep the first (lowest) candidate, so the result is deterministic.

    ``present_fbeta`` (recall-leaning operating point, 2026-11-01, opt-in): ``t1``
    maximises :func:`present_fbeta` of ``s >= t1`` (P or U called) at ``beta``; then
    ``t2 >= t1`` maximises three-class weighted F1 with that ``t1``, which splits the
    "present" calls into P / U without changing them. A finding with no present
    cell falls back to the ``weighted_f1`` fit.
    """
    from merit_cxr.evaluation.classification import macro_recall, weighted_prf

    if objective not in CUTPOINT_OBJECTIVES:
        raise CalibrationError(f"objective must be one of {CUTPOINT_OBJECTIVES}")
    severity = severity_scores(predictions.probabilities)
    out: dict[str, tuple[float, float]] = {}
    for index, name in enumerate(predictions.pathology_names):
        valid = predictions.labels[:, index] != MISSING
        y = predictions.labels[valid, index].astype(int)
        s = severity[valid, index]
        if y.size == 0:
            out[name] = (0.5, 0.5)
            continue
        grid = np.unique(np.quantile(s, np.linspace(0.0, 1.0, grid_size)))
        two = allow_uncertain and int((y == 2).sum()) >= min_uncertain
        if objective == "present_fbeta" and np.any(y != 0):
            scores = [present_fbeta(y != 0, s >= t, beta) for t in grid]
            t1 = float(grid[int(np.argmax(scores))])  # argmax keeps the first (lowest) on ties
            best, t2 = -np.inf, t1
            for cand in (grid[grid >= t1] if two else (t1,)):
                value = weighted_prf(y, decide_with_cutpoints(s, t1, cand))["f1"]
                if value > best + 1e-12:
                    best, t2 = value, float(cand)
            out[name] = (t1, t2)
            continue
        best, arg = -np.inf, (float(grid[0]), float(grid[0]))
        for i, t1 in enumerate(grid):
            for t2 in (grid[i:] if two else (t1,)):
                d = decide_with_cutpoints(s, t1, t2)
                value = (macro_recall(y, d) if objective == "macro_recall"
                         else weighted_prf(y, d)["f1"])
                if value > best + 1e-12:
                    best, arg = value, (float(t1), float(t2))
        out[name] = arg
    return out


#: Written into every cutpoint file; :func:`load_cutpoints` refuses any other
#: value, so an Eq. 22 threshold file can never be read as cutpoints.
CUTPOINT_FORMAT = "meta_cxr_severity_cutpoints_v1"


@dataclass
class CutpointFile:
    """Per-finding ``(t1, t2)`` on ``p_pos / (p_pos + p_neg)``, fitted on validation."""

    cutpoints: dict[str, tuple[float, float]]
    metadata: dict

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": CUTPOINT_FORMAT,
            "cutpoints": {name: [float(t1), float(t2)]
                          for name, (t1, t2) in self.cutpoints.items()},
            "metadata": self.metadata,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        return path


def load_cutpoint_file(path: str | Path) -> tuple[dict[str, tuple[float, float]], dict]:
    """``(cutpoints, metadata)`` from a cutpoint file. Refuses any other format."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"cutpoint file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != CUTPOINT_FORMAT:
        raise CalibrationError(
            f"{path} is not a cutpoint file (format {payload.get('format')!r}, "
            f"expected {CUTPOINT_FORMAT!r}); fit one with "
            "scripts/calibrate_thresholds.py --rule cutpoints"
        )
    out: dict[str, tuple[float, float]] = {}
    for name, pair in payload["cutpoints"].items():
        if len(pair) != 2:
            raise CalibrationError(f"{path}: {name} needs [t1, t2], got {pair!r}")
        t1, t2 = float(pair[0]), float(pair[1])
        if t2 < t1:
            raise CalibrationError(f"{path}: {name} has t1 {t1} > t2 {t2}")
        out[name] = (t1, t2)
    return out, dict(payload.get("metadata", {}))


def load_cutpoints(path: str | Path) -> dict[str, tuple[float, float]]:
    return load_cutpoint_file(path)[0]
