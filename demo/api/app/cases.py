"""Six ILLUSTRATIVE demo cases paired with open-licensed Wikimedia Commons chest radiographs.

Nothing here comes from MIMIC-CXR: no MIMIC image, no MIMIC report text, no MIMIC identifier.
Each radiograph is a de-identified public educational image from Wikimedia Commons (CC0 1.0 or
CC BY-SA 3.0 / 4.0; full attribution in THIRD_PARTY_NOTICES.md). The findings text is generic
textbook phrasing written for this demo, and the labels are chosen to show how a three-class
(positive / negative / uncertain) output reads. It is not model output.
"""

from __future__ import annotations

from .schemas import CHEXPERT_FINDINGS, CaseDetail, CaseSummary

ILLUSTRATIVE_NOTE = (
    "Open-licensed Wikimedia Commons radiograph with illustrative textbook findings — "
    "not model output and not MIMIC-CXR."
)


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
        view="Frontal PA (Wikimedia Commons, CC0)",
        image_url="/cases/clear-chest.jpg",
        image_credit="Mikael Häggström · Wikimedia Commons (CC0 1.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg"
        ),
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
        subtitle="Right-sided layering effusion with hemithorax haziness",
        view="Frontal AP, supine (Wikimedia Commons, CC BY-SA 4.0)",
        image_url="/cases/effusion-basal.jpg",
        image_credit="Hellerhoff · Wikimedia Commons (CC BY-SA 4.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:Einseitiger_Pleuraerguss_in_der_Bettlunge_80M_-_CR_ap_-_001.jpg"
        ),
        findings=_labels(
            positive={"Pleural Effusion", "Lung Opacity"},
            uncertain={"Atelectasis", "Pneumonia"},
        ),
        report_findings=(
            "There is diffuse haziness over the right hemithorax consistent with a layering "
            "right pleural effusion on this supine projection. Underlying basal atelectasis or "
            "superimposed infection cannot be excluded. The left lung is relatively clear and "
            "there is no pneumothorax."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="devices-edema",
        title="Acute pulmonary edema",
        subtitle="Portable AP view with monitoring leads and bilateral opacities",
        view="Frontal AP, portable (Wikimedia Commons, CC BY-SA 3.0)",
        image_url="/cases/devices-edema.jpg",
        image_credit="Frank Gaillard & Jeremy Jones · Wikimedia Commons (CC BY-SA 3.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:AP_portable_CXR_of_a_patient_in_acute_pulmonary_oedema.jpg"
        ),
        findings=_labels(
            positive={"Edema", "Cardiomegaly", "Lung Opacity", "Support Devices"},
            uncertain={"Pleural Effusion", "Enlarged Cardiomediastinum"},
        ),
        report_findings=(
            "Monitoring leads project over the thorax. The cardiac silhouette is enlarged. "
            "Bilateral perihilar and lower-zone alveolar opacities are consistent with acute "
            "pulmonary edema. Small bilateral pleural effusions cannot be excluded. No "
            "pneumothorax is seen."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="chf-edema",
        title="Congestive heart failure",
        subtitle="Cardiomegaly, sternotomy wires, Kerley B lines & fissure fluid",
        view="Frontal PA (Wikimedia Commons, CC0)",
        image_url="/cases/chf-edema.jpg",
        image_credit="Mikael Häggström · Wikimedia Commons (CC0 1.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:Chest_radiograph_of_a_lung_with_Kerley_B_lines.jpg"
        ),
        findings=_labels(
            positive={"Cardiomegaly", "Edema", "Pleural Effusion", "Support Devices"},
            uncertain={"Enlarged Cardiomediastinum", "Lung Opacity"},
        ),
        report_findings=(
            "Intact median sternotomy wires are present. The cardiac silhouette is moderately "
            "enlarged with mild pulmonary vascular prominence, septal Kerley B lines and fluid "
            "tracking along the right minor fissure, consistent with interstitial pulmonary "
            "edema and a small pleural effusion. No pneumothorax is identified."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="lobar-pneumonia",
        title="Pneumonia / consolidation",
        subtitle="Right upper-to-mid lung opacity with subtle left basal haze",
        view="Frontal PA (Wikimedia Commons, CC0)",
        image_url="/cases/lobar-pneumonia.jpg",
        image_credit="Mikael Häggström · Wikimedia Commons (CC0 1.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:Chest_radiograph_in_influensa_and_H_influenzae,_posteroanterior.jpg"
        ),
        findings=_labels(
            positive={"Pneumonia", "Consolidation", "Lung Opacity"},
            uncertain={"Atelectasis", "Pleural Effusion"},
        ),
        report_findings=(
            "Patchy airspace consolidation is present in the right upper-to-mid lung zone with "
            "additional hazy opacity at the left base, favoring multifocal pneumonia. Small "
            "parapneumonic effusion or adjacent atelectasis is uncertain. The cardiomediastinal "
            "contour is unremarkable and there is no pneumothorax."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
    CaseDetail(
        id="pneumothorax-apical",
        title="Apical pneumothorax",
        subtitle="Subtle right pneumothorax with chest drain and venous port",
        view="Frontal PA (Wikimedia Commons, CC0)",
        image_url="/cases/pneumothorax-apical.jpg",
        image_credit="Mikael Häggström · Wikimedia Commons (CC0 1.0)",
        image_source_url=(
            "https://commons.wikimedia.org/wiki/"
            "File:X-ray_subtle_pneumothorax_in_inspiration.jpg"
        ),
        findings=_labels(
            positive={"Pneumothorax", "Support Devices"},
            uncertain={"Atelectasis", "Pleural Effusion"},
        ),
        report_findings=(
            "A left chest wall subcutaneous venous port terminates near the cavoatrial junction "
            "and a right-sided chest tube is in place. A subtle residual right apical "
            "pneumothorax is present without mediastinal shift. Minimal adjacent atelectasis or "
            "trace pleural fluid cannot be excluded. Heart size is normal."
        ),
        note=ILLUSTRATIVE_NOTE,
    ),
)

_BY_ID = {case.id: case for case in _CASES}


def list_cases() -> list[CaseSummary]:
    return [CaseSummary(**case.model_dump(include=set(CaseSummary.model_fields))) for case in _CASES]


def get_case(case_id: str) -> CaseDetail | None:
    return _BY_ID.get(case_id)
