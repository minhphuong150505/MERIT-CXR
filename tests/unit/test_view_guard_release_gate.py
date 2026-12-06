import json

import pytest

from merit_cxr.inference.pretrained_view_guard import SCHEMA_VERSION, read_approved_thresholds
from merit_cxr.inference.view_guard import SCHEMA_VERSION as MOBILENET_SCHEMA_VERSION
from merit_cxr.inference.view_guard import load_view_guard


@pytest.fixture
def report(tmp_path):
    groups = ("AP", "PA", "LATERAL", "OBLIQUE", "NON_CXR", "OTHER_RADIOGRAPH")
    data = {
        "schema_version": SCHEMA_VERSION,
        "artifact_sha256": {"test": "digest"},
        "passed": True,
        "thresholds": {"supported": 0.90, "projection": 0.95},
        "holdout": {name: {"images": 299, "source_groups": 299,
                           "wrong_accept_sources": 0, "missed_sources": 0} for name in groups},
    }
    return tmp_path / "calibration.json", data


def test_report_with_sufficient_evidence_loads(report):
    path, data = report
    path.write_text(json.dumps(data))
    assert read_approved_thresholds(path, data["artifact_sha256"]).projection == 0.95


@pytest.mark.parametrize(("name", "change"), [
    ("OBLIQUE", None),
    ("OBLIQUE", {"source_groups": 298}),
    ("OTHER_RADIOGRAPH", {"wrong_accept_sources": 1}),
    ("LATERAL", {"missed_sources": 30}),
    ("AP", {"source_groups": 300, "images": 299}),
    ("PA", {"wrong_accept_sources": False}),
])
def test_claim_of_pass_cannot_override_holdout_evidence(report, name, change):
    path, data = report
    if change is None:
        del data["holdout"][name]
    else:
        data["holdout"][name].update(change)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="holdout"):
        read_approved_thresholds(path, data["artifact_sha256"])


def test_mobilenet_requires_holdout_before_loading_weights(tmp_path):
    checkpoint = tmp_path / "view-guard.pt"
    checkpoint.write_bytes(b"not a Torch checkpoint")
    with pytest.raises(ValueError, match="holdout"):
        load_view_guard(checkpoint)


def test_mobilenet_cannot_reuse_another_checkpoints_holdout(report):
    path, data = report
    checkpoint = path.with_name("view-guard.pt")
    checkpoint.write_bytes(b"checkpoint did not participate in holdout")
    data["schema_version"] = MOBILENET_SCHEMA_VERSION
    data["artifact_sha256"] = {"view-guard.pt": "another-checkpoints-digest"}
    checkpoint.with_name("validation-report.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="artifact changed"):
        load_view_guard(checkpoint)


def test_holdout_counts_wrong_views_as_both_wrong_acceptance_and_missed_view():
    from merit_cxr.inference.guard_release import summarize_holdout

    result = summarize_holdout([
        ("LL", "study-a", "lateral", "frontal"),
        ("LATERAL", "study-a", "lateral", "other"),
        ("LATERAL", "study-b", "lateral", "lateral"),
    ])
    assert result["LATERAL"] == {
        "images": 3, "source_groups": 2, "wrong_accept_sources": 1, "missed_sources": 1,
    }
