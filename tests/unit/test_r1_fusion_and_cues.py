"""Unit tests for R1 prediction-level fusion, missing-lateral fallback, and cue rules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from merit_cxr.cues.rules import (
    CUE_RULE_ARGMAX,
    CUE_RULE_CUTPOINTS,
    CUE_RULE_NONE,
    CUE_RULE_PAPER,
    classify_with_thresholds,
    format_findings,
)
from merit_cxr.models.fusion.r1 import (
    A_MAX,
    apply_r1,
    apply_r1_split,
    fit_r1_finding,
    r1_apply_params,
)
from merit_cxr.schemas import CHEXPERT_FINDINGS, Stage1Context


def test_r1_zero_params_preserves_off_bit_for_bit():
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.05, 0.95, size=(12, 3))
    p_off = raw / raw.sum(axis=-1, keepdims=True)
    p_lat = rng.uniform(0.05, 0.95, size=(12, 3))
    p_lat /= p_lat.sum(axis=-1, keepdims=True)

    out = apply_r1(p_off, [p_lat], np.array([0.0]), np.zeros(3))
    assert np.array_equal(out, p_off)


def test_r1_fit_respects_bounds_and_improves_on_informative_expert():
    rng = np.random.default_rng(11)
    y = rng.choice([0, 1, 2], size=120, p=[0.6, 0.25, 0.15])
    # Uninformative OFF, sharp lateral expert
    p_off = np.full((120, 3), 1.0 / 3.0)
    p_lat = np.full((120, 3), 0.05)
    p_lat[np.arange(120), y] = 0.90

    a, b = fit_r1_finding(np.log(p_off), [np.log(p_lat)], y)
    assert 0.0 <= float(a[0]) <= A_MAX
    assert float(a[0]) > 0.5
    combined = apply_r1(p_off, [p_lat], a, b)
    assert (combined.argmax(axis=-1) == y).mean() > 0.95


def test_missing_lateral_studies_keep_off_predictions_bit_for_bit():
    rng = np.random.default_rng(21)
    n, f = 20, 14
    p_off = rng.dirichlet([2.0, 1.0, 0.5], size=(n, f))
    pl_indices = np.array([1, 4, 7, 13, 18], dtype=np.int64)
    p_lat = rng.dirichlet([1.0, 2.0, 0.5], size=(len(pl_indices), f))
    A = np.full((f, 1), 1.2)
    B = np.zeros((f, 3))

    combined = apply_r1_split(p_off, pl_indices, [p_lat], A, B)
    non_pl = np.setdiff1d(np.arange(n), pl_indices)
    assert np.array_equal(combined[non_pl], p_off[non_pl])
    assert np.allclose(combined[pl_indices], r1_apply_params(p_off[pl_indices], [p_lat], A, B))


def test_cue_rules_exclude_no_finding_and_handle_all_four_modes():
    logits = torch.tensor(
        [[0.1, 2.5, 0.0] if i % 2 == 0 else [2.5, 0.1, 0.0] for i in range(14)],
        dtype=torch.float32,
    )
    ctx_arg = Stage1Context(run_name="syn")
    groups = classify_with_thresholds(ctx_arg, logits, cue_rule=CUE_RULE_ARGMAX)
    all_listed = groups["positive"] + groups["negative"] + groups["uncertain"]
    assert "No Finding" not in all_listed
    assert len(all_listed) == 13

    groups_none = classify_with_thresholds(ctx_arg, logits, cue_rule=CUE_RULE_NONE)
    assert groups_none == {"positive": [], "negative": [], "uncertain": []}
    assert format_findings(groups_none) == "no common findings"

    cutpoints = {name: (0.25, 0.75) for name in CHEXPERT_FINDINGS}
    ctx_cut = Stage1Context(run_name="syn", cutpoints=cutpoints)
    groups_cut = classify_with_thresholds(ctx_cut, logits, cue_rule=CUE_RULE_CUTPOINTS)
    assert len(groups_cut["positive"] + groups_cut["negative"] + groups_cut["uncertain"]) == 13

    thresholds = {name: {"negative": 0.99, "positive": 0.99, "uncertain": 0.99} for name in CHEXPERT_FINDINGS}
    ctx_eq22 = Stage1Context(run_name="syn", thresholds=thresholds)
    groups_eq22 = classify_with_thresholds(ctx_eq22, logits, cue_rule=CUE_RULE_PAPER)
    assert groups_eq22 == {"positive": [], "negative": [], "uncertain": []}

    with pytest.raises(ValueError):
        classify_with_thresholds(ctx_arg, logits, cue_rule="binary_illegal")
