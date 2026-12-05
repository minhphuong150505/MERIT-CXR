"""Stage-2 cues of PL studies from OFF + the lateral R1 residual, applied to each record's OWN Stage-1 logits.

Plan: ``docs/handoff/plan-2026-11-04-residual-lateral.md``, sections "R1 vào giai đoạn 2" (steps A and B).
numpy + stdlib only (no torch, no LAVIS), so both Stage-2 CLIs can import it at module scope.

The override npz (``scripts/r1_stage2_cues.py``) carries the R1 RECIPE, not finished cues, because Stage-2 train
records are encoded from augmented images and their logits are not the clean OFF predictions:

* ``keys``       -- ``blake2b(anchor dicom_id, 12)`` per study of the split (``sample_key_for`` of the image path);
* ``pl_row``     -- row into ``l_probs`` for PL studies, -1 otherwise;
* ``names``      -- finding order of ``l_probs`` / ``A`` / ``B`` / cutpoints;
* ``l_probs``    -- ``[k, n_pl, F, 3]`` lateral-expert probabilities, one slice per expert seed;
* ``A``, ``B``   -- ``[k, F]`` and ``[k, F, 3]`` R1 parameters per seed (``residual_stack.r1_trainfit``);
* ``off_cut``, ``r1_cut`` -- ``[F, 2]`` cutpoints (t1, t2): OFF's, and the PL cutpoints under OFF + R1. Or, instead
  (2026-12-04, ``scripts/r1_eq22_cues.py``), ``off_thr``, ``r1_thr`` -- ``[F, 3]`` Eq. 22 thresholds per class (NaN =
  class never a candidate), for ``--cue-rule paper_thresholds``; a finding with no class above threshold is left out.

For a PL record: ``p`` = softmax of its own ``class_logits`` (MHCAC order ``findings``); per seed
``softmax(log p + A log l + B)``; mean over seeds; cutpoints ``r1_cut`` on ``p_pos / (p_pos + p_neg)`` (or ``r1_thr`` on
``p``). Before that, the
record's current cues are recomputed from ``p`` with ``off_cut`` / ``off_thr`` and must agree with what it carries (>= MIN_AGREEMENT
of cells) -- proof that the npz, the finding order and the record describe the same model. Non-PL records are never
touched. Must run BEFORE ``--train-cues oracle_mix``, so the oracle mix keeps R1's class where it keeps the model's.
"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import blake2b
from pathlib import Path

import numpy as np

EPS = 1e-7
MIN_AGREEMENT = 0.99
GROUPS = ("negative", "positive", "uncertain")  # code 0, 1, 2
ABSTAIN = -1  # Eq. 22 only: no class reached its threshold, the finding is not listed
#: ``--cue-rule`` -> the threshold arrays the npz must carry (OFF's, R1's)
RULE_ARRAYS = {"cutpoints": ("off_cut", "r1_cut"), "paper_thresholds": ("off_thr", "r1_thr")}


def record_key(record: dict) -> str:
    """``generate_stage2_reports.sample_key_for`` of the record's anchor image."""
    return blake2b(Path(str(record["image_path"])).stem.encode(), digest_size=12).hexdigest()


def load_override(path: str | Path, cue_rule: str = "cutpoints") -> dict:
    """Read an override npz and refuse one built for another ``--cue-rule``."""
    with np.load(Path(path), allow_pickle=False) as h:
        ov = {k: h[k] for k in h.files}
    if cue_rule not in RULE_ARRAYS:
        raise SystemExit(f"cue override: no R1 cues for --cue-rule {cue_rule}")
    if not all(k in ov for k in RULE_ARRAYS[cue_rule]):
        raise SystemExit(f"cue override: {path} was not built for --cue-rule {cue_rule}")
    ov["names"] = [str(n) for n in ov["names"]]
    ov["index"] = {str(k): i for i, k in enumerate(ov["keys"])}
    return ov


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _codes(p: np.ndarray, cut: np.ndarray) -> np.ndarray:
    s = p[..., 1] / np.maximum(p[..., 1] + p[..., 0], 1e-12)
    return np.where(s >= cut[:, 1], 1, np.where(s >= cut[:, 0], 2, 0))


def eq22_codes(p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Eq. 22 classes of ``p [..., F, 3]``: largest margin over its threshold, ``ABSTAIN`` when none is >= 0."""
    margin = p - np.where(np.isfinite(thr), thr, np.inf)
    return np.where(margin.max(-1) >= 0, margin.argmax(-1), ABSTAIN)


def r1_probs(p: np.ndarray, l_probs: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Mean over seeds of ``softmax(log p + A log l + B)``; ``p`` ``[F, 3]``, ``l_probs`` ``[k, F, 3]``."""
    logp = np.log(np.clip(p, EPS, 1.0))
    out = [_softmax(logp + A[s][:, None] * np.log(np.clip(l_probs[s], EPS, 1.0)) + B[s]) for s in range(len(A))]
    return np.mean(out, 0)


def _groups(codes: np.ndarray, names: Sequence[str], findings: Sequence[str]) -> dict[str, list[str]]:
    by_name = dict(zip(names, (int(c) for c in codes), strict=True))
    out = {"positive": [], "negative": [], "uncertain": []}
    for name in findings:
        if name != "No Finding" and by_name[name] != ABSTAIN:
            out[GROUPS[by_name[name]]].append(name)
    return out


def _n_differing(a: dict, b: dict, findings: Sequence[str]) -> int:
    return sum(any((n in a.get(g, [])) != (n in b.get(g, [])) for g in GROUPS) for n in findings)


def apply_r1_cues(records: list[dict], override: dict, findings: Sequence[str],
                  min_agreement: float = MIN_AGREEMENT) -> dict[str, float | int]:
    """Replace the cues of PL records in place; return counts only. Raises (SystemExit) on any mismatch."""
    names = override["names"]
    eq22 = "r1_thr" in override
    decide = eq22_codes if eq22 else _codes
    off_thr, r1_thr = (override[k] for k in RULE_ARRAYS["paper_thresholds" if eq22 else "cutpoints"])
    reportable = [n for n in findings if n != "No Finding"]
    if sorted(names) != sorted(findings):
        raise SystemExit("cue override: finding names differ from the Stage-1 head's")
    perm = np.array([list(findings).index(n) for n in names])  # npz order -> record logits order
    agree = total = n_pl = changed_records = changed_cells = 0
    missing = 0
    for record in records:
        i = override["index"].get(record_key(record))
        if i is None:
            missing += 1
            continue
        row = int(override["pl_row"][i])
        if row < 0:
            continue
        logits = np.asarray(record["class_logits"], dtype=np.float64)
        p = _softmax(logits)[perm]  # [F, 3] in npz order
        own = record.get("pred_groups", {})
        expected = _groups(decide(p, off_thr), names, findings)
        # per finding, "not listed" included, so an Eq. 22 abstention counts like any other class
        agree += len(reportable) - _n_differing(own, expected, reportable)
        total += len(reportable)
        new = _groups(decide(r1_probs(p, override["l_probs"][:, row], override["A"], override["B"]), r1_thr),
                      names, findings)
        diff = _n_differing(own, new, reportable)
        n_pl += 1
        changed_cells += diff
        changed_records += int(diff > 0)
        record["pred_groups"] = new
        if "cue_state" in record:
            record["cue_state"] = "predicted" if any(new.values()) else "abstained"
    if missing:
        raise SystemExit(f"cue override: {missing} records are not in the override")
    agreement = agree / total if total else 1.0
    if agreement < min_agreement:
        raise SystemExit(f"cue override: PL records agree with OFF's cues on {agreement:.4f} of cells "
                         f"(< {min_agreement}); records and override describe different things")
    return {"pl_records": n_pl, "changed_records": changed_records, "changed_cells": changed_cells,
            "off_agreement": round(agreement, 6)}
