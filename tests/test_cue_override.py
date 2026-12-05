"""CPU tests for training/dataio/cue_override.py (R1 cues of PL studies from each record's own logits)."""

import importlib.util
from hashlib import blake2b
from pathlib import Path

import numpy as np
import pytest

from training.dataio import cue_override as co

_ROOT = Path(__file__).resolve().parents[1]
FINDINGS = ["No Finding", "Cardiomegaly", "Edema"]   # record (MHCAC) order
NAMES = ["Edema", "Cardiomegaly", "No Finding"]      # npz order


def _key(stem):
    return blake2b(stem.encode(), digest_size=12).hexdigest()


def _groups_from(p_rec, cut_npz_order):
    """Cues the Stage-2 builder would give: cutpoints on p_pos/(p_pos+p_neg), MHCAC order, No Finding skipped."""
    out = {"positive": [], "negative": [], "uncertain": []}
    perm = [NAMES.index(n) for n in FINDINGS]
    for j, name in enumerate(FINDINGS):
        if name == "No Finding":
            continue
        p = p_rec[j]
        t1, t2 = cut_npz_order[perm[j]]
        s = p[1] / (p[1] + p[0])
        out["positive" if s >= t2 else "uncertain" if s >= t1 else "negative"].append(name)
    return out


def _override(pl_row, l_probs, A, B, off_cut, r1_cut, stems):
    return {"keys": np.array([_key(s) for s in stems]), "pl_row": np.array(pl_row), "names": NAMES,
            "l_probs": l_probs, "A": A, "B": B, "off_cut": off_cut, "r1_cut": r1_cut,
            "index": {_key(s): i for i, s in enumerate(stems)}}


def _record(stem, logits, off_cut):
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    return {"image_path": f"/x/{stem}.jpg", "class_logits": logits, "pred_groups": _groups_from(p, off_cut)}


def test_zero_r1_keeps_cues_and_non_pl_is_untouched():
    rng = np.random.default_rng(0)
    off_cut = np.array([[0.3, 0.6]] * 3)
    recs = [_record(f"s{i}", rng.normal(size=(3, 3)), off_cut) for i in range(4)]
    before = [dict(r["pred_groups"]) for r in recs]
    ov = _override([0, -1, 1, -1], rng.dirichlet(np.ones(3), (1, 2, 3)), np.zeros((1, 3)), np.zeros((1, 3, 3)),
                   off_cut, off_cut, [f"s{i}" for i in range(4)])
    counts = co.apply_r1_cues(recs, ov, FINDINGS)
    assert [r["pred_groups"] for r in recs] == before
    assert counts == {"pl_records": 2, "changed_records": 0, "changed_cells": 0, "off_agreement": 1.0}


def test_r1_matches_residual_stack_and_changes_pl_cues():
    spec = importlib.util.spec_from_file_location("residual_stack", _ROOT / "scripts" / "residual_stack.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), 3)
    lp = rng.dirichlet(np.ones(3), (2, 3))
    A, B = np.array([[1.5, 0.2, 0.7], [0.3, 0.9, 0.0]]), rng.normal(size=(2, 3, 3)) * [0, 1, 1]
    got = co.r1_probs(p, lp, A, B)
    want = np.mean([[rs.apply_r1(p[j][None], [lp[s, j][None]], A[s, j:j + 1], B[s, j])[0] for j in range(3)]
                    for s in range(2)], 0)
    assert np.allclose(got, want)
    off_cut = np.array([[0.3, 0.6]] * 3)
    rec = _record("a", rng.normal(size=(3, 3)), off_cut)
    strong = np.zeros((1, 1, 3, 3)) + [0.01, 0.98, 0.01]  # the expert says Positive everywhere
    ov = _override([0], strong, np.full((1, 3), 3.0), np.zeros((1, 3, 3)), off_cut, off_cut, ["a"])
    co.apply_r1_cues([rec], ov, FINDINGS)
    assert rec["pred_groups"]["positive"] == ["Cardiomegaly", "Edema"]


def test_refuses_mismatch_and_missing_keys():
    off_cut = np.array([[0.3, 0.6]] * 3)
    rec = _record("a", np.array([[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]]), off_cut)
    rec["pred_groups"] = {"positive": [], "negative": [], "uncertain": ["Cardiomegaly", "Edema"]}
    ov = _override([0], np.full((1, 1, 3, 3), 1 / 3), np.zeros((1, 3)), np.zeros((1, 3, 3)), off_cut, off_cut, ["a"])
    with pytest.raises(SystemExit, match="agree with OFF"):
        co.apply_r1_cues([rec], ov, FINDINGS)
    with pytest.raises(SystemExit, match="not in the override"):
        co.apply_r1_cues([_record("zz", np.zeros((3, 3)), off_cut)], ov, FINDINGS)


# --------------------------------------------------------------------------
# 2026-12-04: Eq. 22 thresholds (--cue-rule paper_thresholds)
# --------------------------------------------------------------------------
def test_eq22_codes_match_threshold_calibration():
    from training.evaluation.threshold_calibration import apply_thresholds

    rng = np.random.default_rng(2)
    p, thr = rng.dirichlet(np.ones(3), (500, 3)), rng.uniform(0.2, 0.8, (3, 3))
    thr[1, 2] = np.nan
    table = {n: dict(zip(("negative", "positive", "uncertain"), thr[j], strict=False)) for j, n in enumerate(NAMES)}
    got = co.eq22_codes(p, thr)
    assert np.array_equal(got, apply_thresholds(p, table, tuple(NAMES)))
    assert set(got.ravel()) == {-1, 0, 1, 2}


def _eq22_override(r1_thr, off_thr, A):
    ov = _override([0, -1], np.full((1, 1, 3, 3), [0.01, 0.98, 0.01]), A, np.zeros((1, 3, 3)), None, None, ["a", "b"])
    del ov["off_cut"], ov["r1_cut"]
    return ov | {"off_thr": off_thr, "r1_thr": r1_thr}


def test_eq22_override_abstains_and_leaves_non_pl_alone():
    thr = np.full((3, 3), 0.6)
    logits = np.zeros((3, 3))  # every probability 1/3: nothing is listed
    empty = {"positive": [], "negative": [], "uncertain": []}

    def recs():
        return [{"image_path": f"/x/{s}.jpg", "class_logits": logits, "pred_groups": dict(empty),
                 "cue_state": "abstained"} for s in "ab"]
    r = recs()
    counts = co.apply_r1_cues(r, _eq22_override(thr, thr, np.zeros((1, 3))), FINDINGS)
    assert counts == {"pl_records": 1, "changed_records": 0, "changed_cells": 0, "off_agreement": 1.0}
    assert r[0]["pred_groups"] == empty and r[0]["cue_state"] == "abstained"
    r = recs()
    counts = co.apply_r1_cues(r, _eq22_override(thr, thr, np.full((1, 3), 3.0)), FINDINGS)
    assert r[0]["pred_groups"]["positive"] == ["Cardiomegaly", "Edema"] and r[0]["cue_state"] == "predicted"
    assert r[1]["pred_groups"] == empty and counts["changed_cells"] == 2
    # a listed finding that OFF's thresholds would not list is a disagreement
    r = recs()
    r[0]["pred_groups"] = {**empty, "positive": ["Edema"]}
    with pytest.raises(SystemExit, match="agree with OFF"):
        co.apply_r1_cues(r, _eq22_override(thr, thr, np.zeros((1, 3))), FINDINGS)


def test_load_override_refuses_the_other_rule(tmp_path):
    base = {"keys": np.array(["k"]), "names": np.array(NAMES)}
    np.savez(tmp_path / "cut.npz", **base, off_cut=np.zeros((3, 2)), r1_cut=np.zeros((3, 2)))
    np.savez(tmp_path / "eq.npz", **base, off_thr=np.zeros((3, 3)), r1_thr=np.zeros((3, 3)))
    co.load_override(tmp_path / "cut.npz")
    co.load_override(tmp_path / "eq.npz", "paper_thresholds")
    for name, rule in (("cut", "paper_thresholds"), ("eq", "cutpoints"), ("cut", "argmax")):
        with pytest.raises(SystemExit):
            co.load_override(tmp_path / f"{name}.npz", rule)
