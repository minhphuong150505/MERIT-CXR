import json
from pathlib import Path

import pytest
from PIL import Image

from merit_cxr.inference.pretrained_view_guard import (
    SCHEMA_VERSION,
    GuardScores,
    PretrainedViewGuard,
    Thresholds,
)
from merit_cxr.training.pretrained_view_guard import ScoreRow, calibrate, summarize
from merit_cxr.training.view_guard import Example


def test_rejected_modality_never_calls_projection():
    def projection(_):
        pytest.fail("Projection ran for an image rejected by BiomedCLIP")

    guard = PretrainedViewGuard(lambda _: 0.25, projection, Thresholds(0.8, 0.9))
    assert guard(Image.new("RGB", (4, 4))) == "other"


@pytest.mark.parametrize(("probabilities", "expected"), [
    ((0.49, 0.02, 0.49), "frontal"),
    ((0.03, 0.95, 0.02), "lateral"),
    ((0.10, 0.70, 0.20), "other"),
    ((0.00, float("nan"), 1.0), "other"),
    ((0.10, 1.0, 0.10), "other"),
])
def test_projection_uses_published_ap_lateral_pa_order(probabilities, expected):
    guard = PretrainedViewGuard(lambda _: 0.95, lambda _: probabilities, Thresholds(0.8, 0.9))
    assert guard(Image.new("RGB", (4, 4))) == expected


def row(group, view, label, supported, laterality):
    return ScoreRow(Example(Path("synthetic.png"), view, label, group), GuardScores(supported, laterality))


def test_compute_calibration_and_bound_false_accepts_by_source_group():
    rows = [
        row("a", "AP", "frontal", 0.96, (0.51, 0.01, 0.48)),
        row("pa", "PA", "frontal", 0.96, (0.45, 0.02, 0.53)),
        row("b", "LL", "lateral", 0.97, (0.02, 0.96, 0.02)),
        row("c", "OBLIQUE", "other", 0.65, (0.02, 0.96, 0.02)),
        row("c", "OBLIQUE", "other", 0.63, (0.02, 0.96, 0.02)),
    ]
    cutoffs = calibrate(rows)
    summary = summarize(rows, cutoffs)
    assert summary["AP"]["false_reject"] == 0
    assert summary["LATERAL"]["false_reject"] == 0
    assert summary["OBLIQUE"]["false_accept"] == 0
    assert summary["OBLIQUE"]["source_groups"] == 1
    assert summary["OBLIQUE"]["wrong_accept_upper_95"] > 0.01


def test_approved_report_is_bound_to_pretrained_assets(tmp_path):
    from merit_cxr.inference.pretrained_view_guard import read_approved_thresholds

    report = tmp_path / "calibration.json"
    report.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "passed": True,
                                  "artifact_sha256": {"biomedclip": "old"}}))
    with pytest.raises(ValueError, match="changed"):
        read_approved_thresholds(report, {"biomedclip": "new"})


def test_research_pilot_uses_local_guards_and_explicit_thresholds(tmp_path, monkeypatch):
    from merit_cxr.inference import pretrained_view_guard as view_guard

    monkeypatch.setattr(view_guard, "load_biomedclip_scorer", lambda _: lambda image: image.width / 10)
    monkeypatch.setattr(view_guard, "load_cxr_view_scorer", lambda _: lambda image: (0.94, 0.04, 0.02))
    guard = view_guard.load_pretrained_view_guard(tmp_path, None, research_pilot=True)
    assert guard.thresholds == Thresholds(0.9, 0.9)
    assert guard(Image.new("RGB", (8, 8))) == "other"
    assert guard(Image.new("RGB", (10, 10))) == "frontal"


def test_default_pretrained_guard_requires_a_holdout_report(tmp_path):
    from merit_cxr.inference.pretrained_view_guard import load_pretrained_view_guard

    with pytest.raises(ValueError, match="holdout report"):
        load_pretrained_view_guard(tmp_path, None)
