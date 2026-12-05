"""HTTP routes of the demo API."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .cases import get_case, list_cases
from .config import Settings
from .metrics import METRICS
from .schemas import AnalyzeResult, CaseDetail, CaseSummary, StatusResponse

router = APIRouter(prefix="/api")

ACCEPTED_TYPES = ("image/png", "image/jpeg")
_MAGIC = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
}

ILLUSTRATIVE_MESSAGE = (
    "Live inference is not deployed. MERIT-CXR needs a GPU (MedGemma 4B + three vision "
    "encoders) and this public demo runs on CPU only, so it serves illustrative cases. "
    "Uploads are not processed or stored."
)


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _error(status: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "detail": detail})


@router.get("/status", response_model=StatusResponse)
def status(request: Request) -> StatusResponse:
    settings = _settings(request)
    live = settings.mode == "remote"
    return StatusResponse(
        mode=settings.mode,
        live_inference=live,
        message=(
            "Uploads are forwarded to the configured inference service."
            if live
            else ILLUSTRATIVE_MESSAGE
        ),
        max_upload_mb=settings.max_upload_bytes // (1024 * 1024),
        accepted_types=list(ACCEPTED_TYPES),
    )


@router.get("/cases", response_model=list[CaseSummary])
def cases() -> list[CaseSummary]:
    return list_cases()


@router.get("/cases/{case_id}", response_model=CaseDetail)
def case_detail(case_id: str) -> CaseDetail:
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail=f"No illustrative case named {case_id!r}")
    return case


@router.get("/metrics")
def metrics() -> dict:
    return METRICS


def _sniff_type(head: bytes) -> str | None:
    for content_type, signatures in _MAGIC.items():
        if any(head.startswith(sig) for sig in signatures):
            return content_type
    return None


@router.post(
    "/analyze",
    response_model=AnalyzeResult,
    responses={
        413: {"description": "File larger than the upload limit"},
        415: {"description": "Not a PNG or JPEG image"},
        502: {"description": "Inference service returned an invalid response"},
        503: {"description": "Live inference is not deployed (illustrative mode)"},
        504: {"description": "Inference service timed out"},
    },
)
async def analyze(request: Request, file: UploadFile = File(...)) -> JSONResponse | AnalyzeResult:
    settings = _settings(request)
    if settings.mode != "remote":
        # Do not read, keep or forward anything in illustrative mode.
        return _error(503, "live_inference_unavailable", ILLUSTRATIVE_MESSAGE)

    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes // (1024 * 1024)
        return _error(413, "file_too_large", f"The upload limit is {limit_mb} MB.")
    if not data:
        return _error(400, "empty_file", "The uploaded file is empty.")
    declared = (file.content_type or "").lower()
    sniffed = _sniff_type(data[:16])
    if declared not in ACCEPTED_TYPES or sniffed is None or sniffed != declared:
        return _error(415, "unsupported_type", "Only PNG and JPEG images are accepted.")

    transport = getattr(request.app.state, "inference_transport", None)
    try:
        async with httpx.AsyncClient(timeout=settings.inference_timeout, transport=transport) as client:
            upstream = await client.post(
                settings.inference_url,  # type: ignore[arg-type]  # checked by Settings
                files={"file": (file.filename or "upload", data, declared)},
            )
    except httpx.TimeoutException:
        return _error(504, "inference_timeout", "The inference service did not answer in time.")
    except httpx.HTTPError:
        return _error(502, "inference_unreachable", "The inference service could not be reached.")

    if upstream.status_code != 200:
        return _error(
            502, "inference_error", f"The inference service answered HTTP {upstream.status_code}."
        )
    try:
        return AnalyzeResult.model_validate(upstream.json())
    except (ValueError, ValidationError):
        return _error(502, "invalid_inference_response", "The inference service answered with an invalid payload.")
