#!/usr/bin/env python3
"""Turn the R1 cue-override npz files (cutpoints) into Eq. 22 ones, for ``--cue-rule paper_thresholds``.

Plan: ``docs/handoff/plan-2026-12-04-stage2-paper-r1.md``. The R1 recipe (``A``, ``B``, lateral-expert ``l_probs``, keys) is
copied bit for bit from ``scripts/r1_stage2_cues.py`` outputs; only the decision thresholds change:

* ``off_thr`` -- OFF's tracked Eq. 22 file (fitted on all of val), which the records' own cues were made with;
* ``r1_thr``  -- Eq. 22 refitted on the VAL PL studies under OFF + R1 (mean of seeds), as ``r1_cut`` was for cutpoints.
  A class absent from val PL gets NaN and is never a candidate (``threshold_calibration``).

Train and test get the val-fitted thresholds; their labels are never read. CPU only. Two checks make a misaligned input
fail: the cutpoints refitted here must reproduce the recipe's ``r1_cut``, and Eq. 22 refitted on OFF must reproduce the
tracked file. Output stays on the training host (MIMIC-CXR derivative).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from training.dataio.cue_override import ABSTAIN, eq22_codes, r1_probs  # noqa: E402
from training.evaluation.schemas import CLASS_NAMES, ClassificationPredictions  # noqa: E402
from training.evaluation.threshold_calibration import (  # noqa: E402
    fit_class_thresholds,
    fit_severity_cutpoints,
    load_thresholds,
)

SPLITS = ("val", "train", "test")


def threshold_array(thresholds: dict, names) -> np.ndarray:
    return np.array([[float(thresholds[n][c]) for c in CLASS_NAMES] for n in names])


def fit_r1_thresholds(p: np.ndarray, y: np.ndarray, recipe: dict, names) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 22 thresholds and R1 probabilities on the PL rows; ``p``/``y`` in the recipe's study order."""
    pl = np.flatnonzero(recipe["pl_row"] >= 0)
    rows = recipe["pl_row"][pl]
    probs = np.stack([r1_probs(p[i], recipe["l_probs"][:, r], recipe["A"], recipe["B"])
                      for i, r in zip(pl, rows, strict=True)])
    preds = SimpleNamespace(probabilities=probs, labels=y[pl], pathology_names=tuple(names))
    cut = fit_severity_cutpoints(preds)
    if not np.allclose([cut[n] for n in names], recipe["r1_cut"], atol=1e-4):
        raise SystemExit("refitted R1 cutpoints differ from the recipe's: predictions and recipe are not aligned")
    return threshold_array(fit_class_thresholds(preds), names), probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", type=Path, required=True, help="OFF VAL predictions npz")
    ap.add_argument("--view-map", type=Path, required=True, help="val view map (study order of the recipe)")
    ap.add_argument("--off-thresholds", type=Path, required=True, help="OFF's Eq. 22 file")
    for s in SPLITS:
        ap.add_argument(f"--{s}", type=Path, required=True, help=f"cutpoint override npz of {s}")
    ap.add_argument("--out-prefix", type=Path, required=True, help="writes <prefix>_{val,train,test}.npz and <prefix>.json")
    args = ap.parse_args(argv)
    outs = {s: Path(f"{args.out_prefix}_{s}.npz") for s in SPLITS}
    if any(o.exists() for o in outs.values()):
        raise SystemExit(f"refusing to overwrite {args.out_prefix}_*.npz")

    from training.evaluation.view_keys import PL, ViewMap, align

    src = {}
    for s in SPLITS:
        with np.load(getattr(args, s), allow_pickle=False) as h:
            src[s] = {k: h[k] for k in h.files}
    for s in SPLITS[1:]:
        for k in ("names", "A", "B", "off_cut", "r1_cut"):
            if not np.array_equal(src[s][k], src["val"][k]):
                raise SystemExit(f"{s}: {k} differs from the val recipe's")
    off = ClassificationPredictions.load(args.off)
    names = tuple(str(n) for n in src["val"]["names"])
    if tuple(off.pathology_names) != names:
        raise SystemExit("OFF npz has another finding order than the recipe")
    vmap = ViewMap.load(args.view_map)
    if not np.array_equal(vmap.groups == PL, src["val"]["pl_row"] >= 0):
        raise SystemExit("val view map and recipe disagree on the PL studies")
    o = align(off.sample_keys, vmap.frontal_keys)
    p = np.asarray(off.probabilities, dtype=np.float64)[o]
    y = np.asarray(off.labels, dtype=np.int64)[o]
    y[y < 0] = -1

    off_thr = threshold_array(load_thresholds(args.off_thresholds), names)
    refit = threshold_array(fit_class_thresholds(off), names)
    if not np.allclose(refit, off_thr, atol=1e-6, equal_nan=True):
        raise SystemExit("--off-thresholds is not the Eq. 22 fit of --off")
    r1_thr, r1_p = fit_r1_thresholds(p, y, src["val"], names)

    for s in SPLITS:
        keep = {k: v for k, v in src[s].items() if k not in ("off_cut", "r1_cut")}
        np.savez(outs[s], **keep, off_thr=off_thr, r1_thr=r1_thr)

    pl = src["val"]["pl_row"] >= 0
    rep = np.array([n != "No Finding" for n in names])
    a, b = eq22_codes(p[pl], off_thr)[:, rep], eq22_codes(r1_p, r1_thr)[:, rep]
    summary = {
        "val_pl": int(pl.sum()), "changed_cells": int((a != b).sum()), "changed_studies": int((a != b).any(1).sum()),
        "listed_per_study": {arm: {c: float((x == i).sum(1).mean()) for i, c in enumerate(CLASS_NAMES)}
                             | {"not_listed": float((x == ABSTAIN).sum(1).mean())}
                             for arm, x in (("off", a), ("r1", b))},
        "r1_thresholds": {n: {c: (None if np.isnan(v) else float(v)) for c, v in zip(CLASS_NAMES, row, strict=True)}
                          for n, row in zip(names, r1_thr, strict=True)},
    }
    Path(f"{args.out_prefix}.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[r1-eq22] val PL {summary['val_pl']}: {summary['changed_cells']} cells changed in "
          f"{summary['changed_studies']} studies; per study {summary['listed_per_study']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
