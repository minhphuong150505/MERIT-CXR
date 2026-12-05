"""Integration tests verifying numerical equivalence and end-to-end synthetic workflows."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from merit_cxr.cues.build import apply_r1_cues
from merit_cxr.cues.calibrate import (
    CutpointFile,
    ThresholdFile,
    fit_class_thresholds,
    fit_severity_cutpoints,
    load_cutpoints,
    load_thresholds,
)
from merit_cxr.evaluation.classification import evaluate_classification
from merit_cxr.inference.classify import combine_off_with_r1_predictions
from merit_cxr.models.fusion.r1 import r1_trainfit
from merit_cxr.prompts.paper_templates import PROMPT_STYLE_PAPER_CONTEXT, build_instruction
from merit_cxr.runtime.checkpoints import CheckpointManager, TrainingState
from merit_cxr.schemas import CHEXPERT_FINDINGS
from merit_cxr.training.stage1.retired_keys import drop_retired_state
from tests.fixtures.synthetic_samples import make_synthetic_predictions


def test_legacy_and_canonical_classification_metrics_are_bit_identical():
    from training.evaluation.classification_metrics import evaluate_classification as legacy_eval

    preds = make_synthetic_predictions(n_samples=80, seed=101)
    canonical = evaluate_classification(preds)
    legacy = legacy_eval(preds)
    assert canonical.aggregates == legacy.aggregates


def test_end_to_end_synthetic_r1_calibration_cues_and_prompt(tmp_path: Path):
    val_off = make_synthetic_predictions(n_samples=60, seed=1)
    test_off = make_synthetic_predictions(n_samples=40, seed=2)

    # 1. Fit validation cutpoints and Eq. 22 thresholds strictly on validation
    cut = fit_severity_cutpoints(val_off, grid_size=21)
    thr = fit_class_thresholds(val_off)
    cut_path = CutpointFile(cut, {"split": "val"}).save(tmp_path / "cutpoints.json")
    thr_path = ThresholdFile(thr, {"split": "val"}).save(tmp_path / "eq22.json")
    assert load_cutpoints(cut_path) == cut
    assert set(load_thresholds(thr_path)) == set(CHEXPERT_FINDINGS)

    # 2. Fit prediction-level R1 on synthetic train/val PL rows and apply to test PL subset only
    rng = np.random.default_rng(3)
    pl_test_idx = np.array([2, 5, 9, 15, 22, 31], dtype=np.int64)
    ex_val = rng.dirichlet([1.5, 1.0, 0.5], size=(val_off.num_samples, 14))
    ex_test_pl = rng.dirichlet([1.5, 1.0, 0.5], size=(len(pl_test_idx), 14))
    _r1_va, params = r1_trainfit(
        val_off.probabilities, [ex_val], val_off.labels, val_off.probabilities, [ex_val]
    )
    A, B = params[0]

    combined = combine_off_with_r1_predictions(
        test_off,
        pl_indices=pl_test_idx,
        lateral_expert_probs=[ex_test_pl],
        A=A,
        B=B,
    )
    non_pl = np.setdiff1d(np.arange(test_off.num_samples), pl_test_idx)
    assert np.array_equal(combined.probabilities[non_pl], test_off.probabilities[non_pl])

    # 3. Score with paper-protocol three-class argmax
    report = evaluate_classification(combined)
    assert 0.0 <= report.aggregates["weighted_f1"] <= 1.0
    assert 0.0 <= report.aggregates["mean_weighted_f1_5"] <= 1.0

    # 4. Build Stage-2 paper_context prompt from synthetic R1-overridden cues
    import torch

    from merit_cxr.cues.rules import classify_with_thresholds
    from merit_cxr.schemas import Stage1Context

    ctx = Stage1Context(run_name="syn_off", cutpoints=cut)
    record = {
        "image_path": "synthetic/img_0002.jpg",
        "class_logits": test_off.logits[2],
        "pred_groups": classify_with_thresholds(
            ctx, torch.tensor(test_off.logits[2]), cue_rule="cutpoints"
        ),
        "cue_state": "predicted",
    }
    from merit_cxr.cues.build import record_key

    override = {
        "keys": np.array([record_key(record)]),
        "pl_row": np.array([0], dtype=np.int64),
        "names": list(CHEXPERT_FINDINGS),
        "index": {record_key(record): 0},
        "l_probs": ex_test_pl[:1][None, ...],
        "A": A[:, 0][None, ...],
        "B": B[None, ...],
        "off_cut": np.array([list(cut[n]) for n in CHEXPERT_FINDINGS]),
        "r1_cut": np.array([list(cut[n]) for n in CHEXPERT_FINDINGS]),
    }
    stats = apply_r1_cues([record], override, CHEXPERT_FINDINGS)
    assert stats["pl_records"] == 1
    assert stats["off_agreement"] == 1.0

    prompt = build_instruction(
        record["pred_groups"],
        PROMPT_STYLE_PAPER_CONTEXT,
        context={"indication": "Shortness of breath.", "prior_findings": "Lungs are clear.", "prior_days": 3},
    )
    assert "Indication: Shortness of breath." in prompt
    assert "Previous study findings (3 days earlier): Lungs are clear." in prompt


def test_checkpoint_resume_and_retired_head_compatibility(tmp_path: Path):
    mgr = CheckpointManager(tmp_path)
    state = TrainingState(epoch=2, micro_step=64, global_step=8, best_score=0.9489)
    mgr.save(state)
    assert mgr.is_resumable()
    restored = mgr.load()
    assert restored.epoch == 2
    assert restored.global_step == 8
    assert restored.best_score == 0.9489

    legacy_state = OrderedDict(
        [
            ("mhcac.classifiers.0.0.weight", 1),
            ("mhcac.mention_heads.0.weight", 2),
            ("Qformer.bert.embeddings.position_ids", 3),
        ]
    )
    cleaned = drop_retired_state(legacy_state)
    assert list(cleaned) == [
        "mhcac.classifiers.0.0.weight",
        "Qformer.bert.embeddings.position_ids",
    ]
