"""Phase 4 tests: Stage-2 sentence-level report alignment (stdlib-only)."""

from __future__ import annotations

from merit_cxr.explainability.report_alignment import (
    ALIGNMENT_CONSISTENT,
    ALIGNMENT_INCONSISTENT,
    ALIGNMENT_NOT_VERIFIABLE,
    align_report_sentences,
)
from merit_cxr.explainability.sentence_attribution import (
    TIER_CHEXPERT_14,
    TIER_EXTENDED,
)
from merit_cxr.schemas import CHEXPERT_FINDINGS


def _stage1_probs(**overrides: dict[str, float]) -> dict[str, dict[str, float]]:
    base = {
        finding: {"negative": 0.90, "positive": 0.05, "uncertain": 0.05}
        for finding in CHEXPERT_FINDINGS
    }
    base.update(overrides)
    return base


def test_align_report_sentences_distinguishes_consistent_inconsistent_and_extended():
    probs = _stage1_probs(
        **{
            "Pleural Effusion": {"negative": 0.05, "positive": 0.90, "uncertain": 0.05},
            "Pneumothorax": {"negative": 0.92, "positive": 0.04, "uncertain": 0.04},
            "Pneumonia": {"negative": 0.10, "positive": 0.15, "uncertain": 0.75},
            "Cardiomegaly": {"negative": 0.95, "positive": 0.03, "uncertain": 0.02},
        }
    )
    report = (
        "Small right pleural effusion is present. "
        "No pneumothorax is seen. "
        "Cardiomegaly is present. "
        "Mild degenerative changes of the thoracic spine are noted. "
        "The patient is positioned upright."
    )

    result = align_report_sentences(report, probs)
    assert result["num_sentences"] == 5
    assert result["spatial_grounding_available"] is False
    assert "not proof of visual grounding" in result["note"].lower()
    assert result["labeler"] == "lexicon_v2"
    assert result["lexicon_hash"]

    sentences = result["sentences"]
    # 0: Pleural Effusion positive vs Stage-1 positive -> consistent
    assert sentences[0]["alignment"] == ALIGNMENT_CONSISTENT
    assert sentences[0]["mentions"][0]["finding"] == "Pleural Effusion"
    assert sentences[0]["mentions"][0]["polarity"] == "positive"
    assert sentences[0]["mentions"][0]["tier"] == TIER_CHEXPERT_14
    assert sentences[0]["mentions"][0]["stage1_label"] == "positive"

    # 1: No pneumothorax (negative) vs Stage-1 negative -> consistent
    assert sentences[1]["alignment"] == ALIGNMENT_CONSISTENT
    assert sentences[1]["mentions"][0]["finding"] == "Pneumothorax"
    assert sentences[1]["mentions"][0]["polarity"] == "negative"

    # 2: Cardiomegaly positive vs Stage-1 negative -> inconsistent
    assert sentences[2]["alignment"] == ALIGNMENT_INCONSISTENT
    assert sentences[2]["mentions"][0]["finding"] == "Cardiomegaly"
    assert sentences[2]["mentions"][0]["polarity"] == "positive"
    assert sentences[2]["mentions"][0]["stage1_label"] == "negative"

    # 3: Degenerative Change is outside CheXpert-14 -> extended, not verifiable
    assert sentences[3]["alignment"] == ALIGNMENT_NOT_VERIFIABLE
    assert sentences[3]["mentions"][0]["finding"] == "Degenerative Change"
    assert sentences[3]["mentions"][0]["tier"] == TIER_EXTENDED
    assert sentences[3]["mentions"][0]["stage1_label"] is None
    assert sentences[3]["mentions"][0]["alignment"] == ALIGNMENT_NOT_VERIFIABLE

    # 4: Unmatched sentence -> kept, not verifiable
    assert sentences[4]["alignment"] == ALIGNMENT_NOT_VERIFIABLE
    assert sentences[4]["mentions"] == []

    assert result["summary"] == {
        "consistent": 2,
        "inconsistent": 1,
        "not_verifiable": 2,
    }


def test_align_report_sentences_handles_uncertain_polarity_and_findings_list():
    findings_list = [
        {
            "name": name,
            "label": "uncertain" if name == "Pneumonia" else "negative",
            "score": 0.62 if name == "Pneumonia" else 0.88,
        }
        for name in CHEXPERT_FINDINGS
    ]
    result = align_report_sentences(
        "Underlying pneumonia cannot be excluded.",
        findings_list,
    )
    assert len(result["sentences"]) == 1
    sent = result["sentences"][0]
    assert sent["alignment"] == ALIGNMENT_CONSISTENT
    assert sent["mentions"][0]["finding"] == "Pneumonia"
    assert sent["mentions"][0]["polarity"] == "uncertain"
    assert sent["mentions"][0]["stage1_label"] == "uncertain"
    assert sent["mentions"][0]["stage1_score"] == 0.62
