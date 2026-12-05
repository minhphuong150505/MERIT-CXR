"""Three ILLUSTRATIVE cases, hand-written for the demo.

Nothing here comes from MIMIC-CXR or from any patient: no image, no report text, no identifier.
The findings text is generic textbook phrasing written for this page, and the labels are chosen to
show how a three-class (positive / negative / uncertain) output reads. It is not model output.
"""

from __future__ import annotations

from .schemas import CHEXPERT_FINDINGS, CaseDetail, CaseSummary

ILLUSTRATIVE_NOTE = "Illustrative example — not model output and not a real patient."


def _labels(positive: set[str], uncertain: set[str]) -> list[dict]:
    unknown = (positive | uncertain) - set(CHEXPERT_FINDINGS)
    if unknown:
        raise ValueError(f"unknown findings: {sorted(unknown)}")
    if positive & uncertain:
        raise ValueError("a finding cannot be both positive and uncertain")
    out = []
    for name in CHEXPERT_FINDINGS:
        if name in positive:
            label = "positive"
        elif name in uncertain:
            label = "uncertain"
        else:
            label = "negative"
        out.append({"name": name, "label": label, "score": None})
    return out


_CASES: tuple[CaseDetail, ...] = (
    CaseDetail(
        id="clear-chest",
        title="Clear chest",
        subtitle="No acute cardiopulmonary abnormality",
        view="Frontal (illustrative)",
        findings=_labels(positive={"No Finding"}, uncertain=set()),
        report_findings=(
            "The lungs are well expanded and clear. There is no focal consolidation, "
            "pleural effusion or pneumothorax. The cardiomediastinal silhouette is within "
            "normal limits. No acute osseous abnormality is seen."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="effusion-basal",
        title="Pleural effusion",
        subtitle="Small effusion with basal opacity",
        view="Frontal + lateral (illustrative)",
        findings=_labels(
            positive={"Pleural Effusion", "Lung Opacity"},
            uncertain={"Atelectasis", "Pneumonia"},
        ),
        report_findings=(
            "There is a small right pleural effusion with blunting of the costophrenic angle. "
            "Adjacent opacity at the right lung base may reflect atelectasis, although "
            "infection cannot be excluded. The left lung is clear. Heart size is normal. "
            "There is no pneumothorax."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="devices-edema",
        title="Support devices",
        subtitle="Lines in place, enlarged heart, possible edema",
        view="Frontal, portable (illustrative)",
        findings=_labels(
            positive={"Support Devices", "Cardiomegaly"},
            uncertain={"Edema", "Enlarged Cardiomediastinum"},
        ),
        report_findings=(
            "A central venous catheter terminates in the region of the cavoatrial junction. "
            "The heart is moderately enlarged. Mild prominence of the pulmonary vasculature "
            "may represent early interstitial edema. No large pleural effusion or "
            "pneumothorax is seen."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
)

_BY_ID = {case.id: case for case in _CASES}


def list_cases() -> list[CaseSummary]:
    return [CaseSummary(**case.model_dump(include=set(CaseSummary.model_fields))) for case in _CASES]


def get_case(case_id: str) -> CaseDetail | None:
    return _BY_ID.get(case_id)
