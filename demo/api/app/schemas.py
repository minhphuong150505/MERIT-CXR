"""Response schemas. Every finding is three-class: positive / negative / uncertain."""

from __future__ import annotations

import base64
import binascii
import math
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


class LiveFinding(Finding):
    probabilities: dict[Label, float] | None = None


class R1FindingImpact(BaseModel):
    name: str
    frontal_label: Label
    lateral_label: Label
    fused_label: Label
    frontal_score: float = Field(ge=0.0, le=1.0)
    lateral_score: float = Field(ge=0.0, le=1.0)
    fused_score: float = Field(ge=0.0, le=1.0)
    frontal_probabilities: dict[Label, float]
    lateral_probabilities: dict[Label, float]
    fused_probabilities: dict[Label, float]
    delta_probabilities: dict[Label, float]
    label_changed: bool
    max_abs_delta: float = Field(ge=0.0, le=1.0)

    @field_validator("name")
    @classmethod
    def _known_finding(cls, value: str) -> str:
        if value not in CHEXPERT_FINDINGS:
            raise ValueError(f"unknown finding {value!r}")
        return value


class R1FusionImpact(BaseModel):
    available: bool = True
    method: str
    num_label_changes: int = Field(ge=0, le=14)
    findings: list[R1FindingImpact]
    note: str


class SentenceMention(BaseModel):
    finding: str
    polarity: Label
    tier: Literal["chexpert_14", "extended"]
    stage1_label: Label | None = None
    stage1_score: float | None = Field(default=None, ge=0.0, le=1.0)
    stage1_probabilities: dict[Label, float] | None = None
    alignment: Literal["consistent", "inconsistent", "not_verifiable"]


class SentenceAlignmentRecord(BaseModel):
    index: int = Field(ge=0)
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    alignment: Literal["consistent", "inconsistent", "not_verifiable"]
    has_chexpert14: bool = False
    has_extended: bool = False
    mentions: list[SentenceMention] = Field(default_factory=list)


class ReportAttribution(BaseModel):
    labeler: str
    lexicon_version: str
    lexicon_hash: str
    lexicon_labels: str | None = None
    parse_coverage: float = Field(ge=0.0, le=1.0)
    num_sentences: int = Field(ge=0)
    num_labelled_sentences: int = Field(ge=0)
    summary: dict[Literal["consistent", "inconsistent", "not_verifiable"], int]
    sentences: list[SentenceAlignmentRecord]
    spatial_grounding_available: bool = False
    note: str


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
    findings: list[LiveFinding]
    report_findings: str
    model_version: str | None = None
    illustrative: bool = False
    r1_fusion: R1FusionImpact | None = None
    report_attribution: ReportAttribution | None = None

    @field_validator("findings")
    @classmethod
    def _fourteen(cls, value: list[LiveFinding]) -> list[LiveFinding]:
        return _check_fourteen(value)  # type: ignore[return-value]


class ExplainResponse(BaseModel):
    status: Literal["success"]
    schema_version: str
    finding: str
    target_class: Label
    predicted_class: Label
    method: str
    view: Literal["frontal", "lateral"]
    score: float = Field(ge=0.0, le=1.0)
    class_margin: float
    probabilities: dict[Label, float] | None = None
    heatmap_png_base64: str
    width: int = Field(gt=0, le=4096)
    height: int = Field(gt=0, le=4096)
    streams_used: list[str] | None = None
    model_version: str | None = None
    xai_version: str
    # Set by demo/api after it burns the research-use label into the PNG.
    research_label: str | None = None
    zero_attribution: bool | None = None

    @field_validator("finding")
    @classmethod
    def _known_finding(cls, value: str) -> str:
        if value not in CHEXPERT_FINDINGS:
            raise ValueError(f"unknown finding {value!r}")
        return value

    @field_validator("score", "class_margin")
    @classmethod
    def _finite_number(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be finite")
        return value

    @field_validator("heatmap_png_base64")
    @classmethod
    def _valid_png_base64(cls, value: str) -> str:
        if not value or len(value) > 4 * 1024 * 1024:
            raise ValueError("heatmap_png_base64 is empty or exceeds size limit")
        try:
            raw = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("heatmap_png_base64 is not valid base64") from exc
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("heatmap_png_base64 does not encode a PNG image")
        return value


class StatusResponse(BaseModel):
    mode: Literal["illustrative", "remote"]
    live_inference: bool
    message: str
    max_upload_mb: int
    accepted_types: list[str]
    # Who reviews uploaded pixels before inference; reported by the GPU service, never guessed here.
    image_review_provider: str | None = None
    # True only when the GPU service states that it sends no pixels to an external reviewer.
    image_review_local: bool = False


class InviteCode(BaseModel):
    code: str = Field(min_length=1, max_length=128)


class TermsAcceptance(BaseModel):
    version: str = Field(min_length=1, max_length=32)
    accepted: Literal[True]


class SessionState(BaseModel):
    active: bool
    terms_version: str
    terms_accepted: bool = False
    expires_at: int | None = None


class ErrorBody(BaseModel):
    error: str
    detail: str
