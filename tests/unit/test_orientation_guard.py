import json

import pytest
from PIL import Image


def test_orientation_uses_four_right_angle_rotations_without_mirroring():
    from merit_cxr.inference.orientation_guard import rotation_margins

    image = Image.new("RGB", (7, 5))
    image.putpixel((0, 0), (255, 0, 0))

    def score(variants):
        assert [item.size for item in variants] == [(7, 5), (5, 7), (7, 5), (5, 7)]
        corners = ((0, 0), (4, 0), (6, 4), (0, 6))
        for item, corner in zip(variants, corners, strict=True):
            assert item.getpixel(corner) == (255, 0, 0)
        return (7.0, 2.0, 1.0, 4.0)

    assert rotation_margins(image, score) == (3.0, -5.0, -6.0, -3.0)


def test_validation_margin_has_floor_and_rejects_a_nonfinite_score():
    from merit_cxr.inference.orientation_guard import choose_orientation_margin, rotation_margins

    assert choose_orientation_margin([(4.0, -4.0, -5.0, -6.0)]) == 0.25
    assert choose_orientation_margin([(-4.0, 4.0, -5.0, -6.0)]) == 4.0
    image = Image.new("RGB", (7, 5))
    assert rotation_margins(image, lambda _: [2.0, float("nan"), 1.0, 3.0])[0] < 0


def test_orientation_report_cannot_approve_with_missing_or_failed_rotated_holdout(tmp_path):
    from merit_cxr.inference.guard_release import read_release_report
    from merit_cxr.inference.orientation_guard import ORIENTATION_VIEWS

    row = {"images": 310, "source_groups": 310, "wrong_accept_sources": 0, "missed_sources": 0}
    report = tmp_path / "orientation-report.json"
    artifact = {"view-guard.pt": "dummy-digest"}
    data = {"passed": True, "schema_version": 1, "artifact_sha256": artifact,
            "holdout": {view: row.copy() for view in ORIENTATION_VIEWS if view != "ROTATED"}}
    for rotated in (None, {**row, "wrong_accept_sources": 10}):
        if rotated is not None:
            data["holdout"]["ROTATED"] = rotated
        report.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="holdout evidence"):
            read_release_report(report, schema_version=1, fingerprints=artifact, views=ORIENTATION_VIEWS)
    data["holdout"]["ROTATED"] = row.copy()
    report.write_text(json.dumps(data))
    assert read_release_report(report, schema_version=1, fingerprints=artifact, views=ORIENTATION_VIEWS) == data


def test_orientation_holdout_counts_a_patient_once_across_rotations_and_views():
    from merit_cxr.training.orientation_guard import summarize_orientations

    results = summarize_orientations([
        ("AP", "patient-1", (2.0, -2.0, -3.0, -4.0)),
        ("LL", "patient-1", (-5.0, -4.0, 4.0, -5.0)),
        ("LATERAL", "patient-2", (4.0, -3.0, -5.0, -6.0)),
        ("PA", "patient-3", (0.25, -0.25, -3.0, -5.0)),
    ], 0.25)
    assert results["ROTATED"] == {
        "images": 12, "source_groups": 3, "wrong_accept_sources": 1, "missed_sources": 0,
    }
    assert results["LATERAL"]["missed_sources"] == 1
    assert results["PA"]["missed_sources"] == 1


def test_orientation_loader_uses_the_approved_margin_and_checks_the_weights(tmp_path, monkeypatch):
    import merit_cxr.inference.orientation_guard as orientation
    from merit_cxr.inference.guard_release import file_sha256

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic checkpoint")
    report = tmp_path / "orientation-report.json"
    row = {"images": 310, "source_groups": 310, "wrong_accept_sources": 0, "missed_sources": 0}
    report.write_text(json.dumps({
        "passed": True, "schema_version": 1, "orientation_margin": 0.25,
        "artifact_sha256": {"view-guard.pt": file_sha256(checkpoint)},
        "holdout": dict.fromkeys(orientation.ORIENTATION_VIEWS, row),
    }))
    scores = iter([(2.0, 0.0, 0.0, 0.0), (0.25, 0.0, 0.0, 0.0), (0.0, 2.0, 0.0, 0.0)])
    monkeypatch.setattr(orientation, "load_orientation_scorer", lambda _: lambda _: next(scores))
    upright = orientation.load_orientation_guard(checkpoint, report)
    image = Image.new("RGB", (7, 5))
    assert upright(image)
    assert not upright(image)
    assert not upright(image)
    checkpoint.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="artifact changed"):
        orientation.load_orientation_guard(checkpoint, report)
