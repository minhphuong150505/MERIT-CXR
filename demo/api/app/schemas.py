"""Response schemas. Every finding is three-class: positive / negative / uncertain."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# The 14 CheXpert findings, in the order the paper lists them.
CHEXPERT_FINDINGS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)

Label = Literal["positive", "negative", "uncertain"]


class Finding(BaseModel):
    name: str
    label: Label
    score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("name")
    @classmethod
    def _known_finding(cls, value: str) -> str:
        if value not in CHEXPERT_FINDINGS:
            raise ValueError(f"unknown finding {value!r}")
        return value


def _check_fourteen(findings: list[Finding]) -> list[Finding]:
    names = [f.name for f in findings]
    if sorted(names) != sorted(CHEXPERT_FINDINGS):
        raise ValueError("findings must list each of the 14 CheXpert findings exactly once")
    return findings


class CaseSummary(BaseModel):
    id: str
    title: str
    subtitle: str
    view: str
    illustrative: bool = True
    image_url: str | None = None
    image_credit: str | None = None
    image_source_url: str | None = None


class CaseDetail(CaseSummary):
    findings: list[Finding]
    report_findings: str
    note: str

    @field_validator("findings")
    @classmethod
    def _fourteen(cls, value: list[Finding]) -> list[Finding]:
        return _check_fourteen(value)


class AnalyzeResult(BaseModel):
    findings: list[Finding]
    report_findings: str
    model_version: str | None = None
    illustrative: bool = False

    @field_validator("findings")
    @classmethod
    def _fourteen(cls, value: list[Finding]) -> list[Finding]:
        return _check_fourteen(value)


class StatusResponse(BaseModel):
    mode: Literal["illustrative", "remote"]
    live_inference: bool
    message: str
    max_upload_mb: int
    accepted_types: list[str]


class ErrorBody(BaseModel):
    error: str
    detail: str
