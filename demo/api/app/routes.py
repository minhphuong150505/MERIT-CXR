"""HTTP routes of the demo API."""

from __future__ import annotations

from secrets import compare_digest

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .cases import get_case, list_cases
from .config import Settings
from .live import gpu_request
from .metrics import METRICS
from .schemas import (
    CHEXPERT_FINDINGS,
    AnalyzeResult,
    CaseDetail,
    CaseSummary,
    ExplainResponse,
    StatusResponse,
)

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
async def status(request: Request) -> StatusResponse:
    settings = _settings(request)
    live = settings.mode == "remote"
    message = ILLUSTRATIVE_MESSAGE
    if live:
        message = "Live inference is ready."
        if settings.inference_token:
            live = False
            message = "The GPU service is offline."
            try:
                response = await gpu_request(request, "GET", "/readyz", timeout=2.0)
                if response.status_code == 200 and response.json().get("status") == "ready":
                    live, message = True, "Live inference is ready."
                elif response.status_code == 503:
                    message = {
                        "warming": "The GPU service is loading models.",
                        "paused": "Live inference is paused on the training machine.",
                        "error": "The GPU service could not load its models.",
                    }.get(response.json().get("status"), message)
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
    return StatusResponse(
        mode=settings.mode,
        live_inference=live,
        message=message,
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


_REJECTIONS = {
    "invalid_image": (422, "The uploaded image could not be decoded."),
    "invalid_orientation": (422, "Upload an upright image with its original left/right orientation."),
    "invalid_frontal_orientation": (422, "Rotate the frontal image upright and try again."),
    "invalid_lateral_orientation": (422, "Rotate the lateral image upright and try again."),
    "invalid_frontal_view": (422, "Use an upright frontal chest X-ray in the frontal field."),
    "invalid_lateral_view": (422, "Use an upright lateral chest X-ray in the lateral field."),
    "report_rejected": (422, "The generated report could not be verified."),
    "external_review_consent_required": (422, "Confirm that your images can be sent to an external AI service."),
    "input_review_unavailable": (503, "Image review is temporarily unavailable. Try again shortly."),
    "file_too_large": (413, "The image exceeds the file or pixel limit."),
    "unsupported_type": (415, "Only PNG and JPEG images are accepted."),
    "invalid_rotation": (422, "The image rotation is invalid."),
    "invalid_finding": (422, "Select one of the 14 supported CheXpert findings."),
    "invalid_target_class": (422, "Target class must be positive, negative, or uncertain."),
    "invalid_view": (422, "Explanation view must be frontal or lateral."),
    "lateral_required": (422, "Upload a lateral chest X-ray to request a lateral explanation."),
    "explanation_unavailable": (503, "On-demand explanation is not available on the GPU service."),
    "gpu_busy": (503, "The GPU is processing another request. Try again shortly."),
    "live_inference_unavailable": (503, "The GPU service is unavailable."),
}
VALID_TARGET_CLASSES = ("positive", "negative", "uncertain")
VALID_EXPLAIN_VIEWS = ("frontal", "lateral")


async def _bounded_stream(request: Request, limit: int):
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise MultiPartException("payload_too_large")
        yield chunk


@router.get("/monitor")
async def monitor(request: Request):
    token = _settings(request).monitor_token
    if not token or not compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
    ):
        return _error(401, "unauthorized", "Authentication required.")
    store = getattr(request.app.state, "metrics", None)
    if store is None:
        return _error(503, "metrics_unavailable", "Monitoring is unavailable.")
    return JSONResponse(await store.snapshot(), headers={"Cache-Control": "no-store"})


@router.post("/analyze", response_model=AnalyzeResult)
async def analyze(request: Request) -> JSONResponse | AnalyzeResult:
    settings = _settings(request)
    if settings.mode != "remote":
        return _error(503, "live_inference_unavailable", ILLUSTRATIVE_MESSAGE)
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return _error(422, "missing_file", "A frontal chest X-ray is required.")
    parser = MultiPartParser(
        request.headers, _bounded_stream(request, 2 * settings.max_upload_bytes + 16384),
        max_files=2, max_fields=2, max_part_size=128,
    )
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        if exc.message == "payload_too_large":
            return _error(413, "file_too_large", "The upload exceeds the size limit.")
        return _error(422, "invalid_upload", "The image upload is invalid.")
    try:
        if len(form.getlist("file")) != 1 or len(form.getlist("lateral")) > 1:
            return _error(422, "missing_file", "Exactly one frontal chest X-ray is required.")
        files = {}
        rotations = {}
        for field in ("file", "lateral"):
            upload = form.get(field)
            if upload is None:
                continue
            if not isinstance(upload, UploadFile):
                return _error(422, "invalid_upload", "The image upload is invalid.")
            data = await upload.read(settings.max_upload_bytes + 1)
            if len(data) > settings.max_upload_bytes:
                return _error(413, "file_too_large", "The upload limit is 10 MB per image.")
            if not data:
                return _error(400, "empty_file", "The uploaded file is empty.")
            content_type = (upload.content_type or "").lower()
            if content_type not in ACCEPTED_TYPES or _sniff_type(data[:16]) != content_type:
                return _error(415, "unsupported_type", "Only PNG and JPEG images are accepted.")
            files[field] = (field, data, content_type)
            rotation = form.get(f"{field}_rotation", "0")
            if rotation not in ("0", "90", "180", "270"):
                return _error(422, "invalid_rotation", "The image rotation is invalid.")
            rotations[f"{field}_rotation"] = rotation
    finally:
        await form.close()

    try:
        upstream = await gpu_request(request, "POST", "", timeout=settings.inference_timeout,
                                     files=files, data=rotations,
                                     review_consent=request.headers.get("X-External-Review-Consent") == "1")
    except httpx.TimeoutException:
        return _error(504, "inference_timeout", "The inference service did not answer in time.")
    except httpx.HTTPError:
        return _error(503, "live_inference_unavailable", "The GPU service is offline.")

    if upstream.status_code != 200:
        try:
            code = upstream.json().get("error")
        except (ValueError, AttributeError):
            code = None
        if isinstance(code, str) and code in _REJECTIONS:
            status_code, message = _REJECTIONS[code]
            if status_code == upstream.status_code:
                return _error(status_code, code, message)
        if upstream.status_code == 503:
            return _error(503, "live_inference_unavailable", "The GPU service is unavailable.")
        return _error(502, "inference_error", "The inference service returned an unexpected error.")
    try:
        result = AnalyzeResult.model_validate(upstream.json())
        if result.illustrative or not result.report_findings.strip():
            raise ValueError("invalid report")
        return result
    except (ValueError, ValidationError):
        return _error(502, "invalid_inference_response", "The inference service answered with an invalid payload.")


@router.post("/explain", response_model=ExplainResponse)
async def explain(request: Request) -> JSONResponse | ExplainResponse:
    settings = _settings(request)
    if settings.mode != "remote":
        return _error(503, "live_inference_unavailable", ILLUSTRATIVE_MESSAGE)
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return _error(422, "missing_file", "A frontal chest X-ray is required.")
    parser = MultiPartParser(
        request.headers,
        _bounded_stream(request, 2 * settings.max_upload_bytes + 16384),
        max_files=2,
        max_fields=6,
        max_part_size=256,
    )
    try:
        form = await parser.parse()
    except MultiPartException as exc:
        if exc.message == "payload_too_large":
            return _error(413, "file_too_large", "The upload exceeds the size limit.")
        return _error(422, "invalid_upload", "The image upload is invalid.")

    try:
        if len(form.getlist("file")) != 1 or len(form.getlist("lateral")) > 1:
            return _error(422, "missing_file", "Exactly one frontal chest X-ray is required.")

        finding = form.get("finding", "")
        if not isinstance(finding, str) or finding not in CHEXPERT_FINDINGS:
            return _error(422, "invalid_finding", "Select one of the 14 supported CheXpert findings.")
        target_class = form.get("target_class", "positive")
        if not isinstance(target_class, str) or target_class not in VALID_TARGET_CLASSES:
            return _error(422, "invalid_target_class", "Target class must be positive, negative, or uncertain.")
        view = form.get("view", "frontal")
        if not isinstance(view, str) or view not in VALID_EXPLAIN_VIEWS:
            return _error(422, "invalid_view", "Explanation view must be frontal or lateral.")
        if view == "lateral" and form.get("lateral") is None:
            return _error(422, "lateral_required", "Upload a lateral chest X-ray to request a lateral explanation.")

        files = {}
        payload_fields = {
            "finding": finding,
            "target_class": target_class,
            "view": view,
        }
        for field in ("file", "lateral"):
            upload = form.get(field)
            if upload is None:
                continue
            if not isinstance(upload, UploadFile):
                return _error(422, "invalid_upload", "The image upload is invalid.")
            data = await upload.read(settings.max_upload_bytes + 1)
            if len(data) > settings.max_upload_bytes:
                return _error(413, "file_too_large", "The upload limit is 10 MB per image.")
            if not data:
                return _error(400, "empty_file", "The uploaded file is empty.")
            content_type = (upload.content_type or "").lower()
            if content_type not in ACCEPTED_TYPES or _sniff_type(data[:16]) != content_type:
                return _error(415, "unsupported_type", "Only PNG and JPEG images are accepted.")
            files[field] = (field, data, content_type)
            rotation = form.get(f"{field}_rotation", "0")
            if rotation not in ("0", "90", "180", "270"):
                return _error(422, "invalid_rotation", "The image rotation is invalid.")
            payload_fields[f"{field}_rotation"] = rotation
    finally:
        await form.close()

    try:
        upstream = await gpu_request(
            request,
            "POST",
            "/explain",
            timeout=settings.explain_timeout,
            files=files,
            data=payload_fields,
            review_consent=request.headers.get("X-External-Review-Consent") == "1",
        )
    except httpx.TimeoutException:
        return _error(504, "explanation_timeout", "The explanation service did not answer in time.")
    except httpx.HTTPError:
        return _error(503, "live_inference_unavailable", "The GPU service is offline.")

    if upstream.status_code != 200:
        try:
            code = upstream.json().get("error")
        except (ValueError, AttributeError):
            code = None
        if isinstance(code, str) and code in _REJECTIONS:
            status_code, message = _REJECTIONS[code]
            if status_code == upstream.status_code:
                return _error(status_code, code, message)
        if upstream.status_code == 503:
            return _error(503, "live_inference_unavailable", "The GPU service is unavailable.")
        return _error(502, "explanation_error", "The explanation service returned an unexpected error.")

    try:
        return ExplainResponse.model_validate(upstream.json())
    except (ValueError, ValidationError):
        return _error(
            502,
            "invalid_explanation_response",
            "The explanation service answered with an invalid payload.",
        )
