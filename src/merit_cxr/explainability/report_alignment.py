"""Sentence-level report alignment against Stage-1 three-class predictions.

Pure standard library (reusing :mod:`merit_cxr.explainability.sentence_attribution`).
Maps each sentence of the generated ``FINDINGS`` section to CheXpert-14 and
extended-taxonomy mentions with clause-aware polarity, then compares only
CheXpert-14 mentions against Stage-1/R1 predictions.

Scientific honesty constraints:
* Lexical matching checks textual polarity against Stage-1 predictions and is
  NOT proof of visual grounding.
* Extended findings outside CheXpert-14 have no Stage-1 classifier head and are
  always marked ``not_verifiable``, never classifier-verified.
* Sentence-level spatial heatmaps remain disabled (``spatial_grounding_available=False``)
  until Q-Former cross-attention spatial grounding passes real-GPU sanity gates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from merit_cxr.explainability.sentence_attribution import (
    TIER_CHEXPERT_14,
    TIER_EXTENDED,
    SentenceLabeler,
    attribute_sentences,
    lexicon_metadata,
)
from merit_cxr.schemas import CLASS_NAMES

ALIGNMENT_CONSISTENT = "consistent"
ALIGNMENT_INCONSISTENT = "inconsistent"
ALIGNMENT_NOT_VERIFIABLE = "not_verifiable"

REPORT_ALIGNMENT_NOTE = (
    "Sentence alignment uses deterministic lexicon matching (lexicon_v2) to compare "
    "extracted CheXpert-14 mentions and polarities against Stage-1 predictions. "
    "Lexical alignment is not proof of visual grounding, and extended findings outside "
    "CheXpert-14 are not classifier-verified."
)


def _normalize_stage1_lookup(
    stage1_predictions: Mapping[str, Mapping[str, float]] | Sequence[Mapping[str, Any]],
) -> dict[str, tuple[str, float | None, dict[str, float] | None]]:
    """Return ``{finding_name: (predicted_label, predicted_score, full_probs_or_None)}``."""
    lookup: dict[str, tuple[str, float | None, dict[str, float] | None]] = {}
    if isinstance(stage1_predictions, Mapping):
        for finding, probs in stage1_predictions.items():
            if not isinstance(probs, Mapping):
                continue
            cleaned = {cls: float(probs[cls]) for cls in CLASS_NAMES if cls in probs}
            if len(cleaned) != len(CLASS_NAMES):
                continue
            label = max(CLASS_NAMES, key=cleaned.__getitem__)
            lookup[str(finding)] = (label, cleaned[label], cleaned)
        return lookup

    for item in stage1_predictions:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        label = item.get("label")
        if not isinstance(name, str) or label not in CLASS_NAMES:
            continue
        score = item.get("score")
        raw_probs = item.get("probabilities")
        full_probs = (
            {cls: float(raw_probs[cls]) for cls in CLASS_NAMES}
            if isinstance(raw_probs, Mapping) and all(cls in raw_probs for cls in CLASS_NAMES)
            else None
        )
        lookup[name] = (str(label), float(score) if score is not None else None, full_probs)
    return lookup


def align_report_sentences(
    report_text: str,
    stage1_predictions: Mapping[str, Mapping[str, float]] | Sequence[Mapping[str, Any]],
    *,
    labeler: SentenceLabeler | None = None,
) -> dict[str, Any]:
    """Compare every sentence of ``report_text`` against Stage-1 predictions."""
    study = attribute_sentences(report_text, labeler=labeler)
    lookup = _normalize_stage1_lookup(stage1_predictions)

    summary = {
        ALIGNMENT_CONSISTENT: 0,
        ALIGNMENT_INCONSISTENT: 0,
        ALIGNMENT_NOT_VERIFIABLE: 0,
    }
    sentences: list[dict[str, Any]] = []

    for record in study.sentences:
        mentions: list[dict[str, Any]] = []
        has_consistent = False
        has_inconsistent = False
        has_chexpert14 = False
        has_extended = False

        for label in record.labels:
            if label.tier == TIER_CHEXPERT_14:
                has_chexpert14 = True
                stage1_entry = lookup.get(label.finding)
                if stage1_entry is not None:
                    stage1_label, stage1_score, stage1_probs = stage1_entry
                    if label.polarity == stage1_label:
                        alignment = ALIGNMENT_CONSISTENT
                        has_consistent = True
                    else:
                        alignment = ALIGNMENT_INCONSISTENT
                        has_inconsistent = True
                else:
                    stage1_label, stage1_score, stage1_probs = None, None, None
                    alignment = ALIGNMENT_NOT_VERIFIABLE
            else:
                has_extended = label.tier == TIER_EXTENDED
                stage1_label, stage1_score, stage1_probs = None, None, None
                alignment = ALIGNMENT_NOT_VERIFIABLE

            mentions.append(
                {
                    "finding": label.finding,
                    "polarity": label.polarity,
                    "tier": label.tier,
                    "stage1_label": stage1_label,
                    "stage1_score": stage1_score,
                    "stage1_probabilities": stage1_probs,
                    "alignment": alignment,
                }
            )

        if has_inconsistent:
            sentence_alignment = ALIGNMENT_INCONSISTENT
        elif has_consistent:
            sentence_alignment = ALIGNMENT_CONSISTENT
        else:
            sentence_alignment = ALIGNMENT_NOT_VERIFIABLE
        summary[sentence_alignment] += 1

        sentences.append(
            {
                "index": record.index,
                "text": record.text,
                "char_start": record.char_start,
                "char_end": record.char_end,
                "alignment": sentence_alignment,
                "has_chexpert14": has_chexpert14,
                "has_extended": has_extended,
                "mentions": mentions,
            }
        )

    return {
        **lexicon_metadata(study.labeler),
        "parse_coverage": float(study.parse_coverage),
        "num_sentences": study.num_sentences,
        "num_labelled_sentences": study.num_labelled_sentences,
        "summary": summary,
        "sentences": sentences,
        "spatial_grounding_available": False,
        "note": REPORT_ALIGNMENT_NOTE,
    }
