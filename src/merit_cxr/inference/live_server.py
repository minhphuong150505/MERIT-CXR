"""Loopback-only inference API for deployment behind Tailscale Funnel."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from functools import partial
from secrets import compare_digest

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .live import MAX_BYTES, GuardrailError, decode_image

logger = logging.getLogger(__name__)
CONSENT_HEADER = "X-External-Review-Consent"
UPLOAD_ERRORS = {
    "file_too_large": 413,
    "unsupported_type": 415,
    "input_review_unavailable": 503,
    "explanation_unavailable": 503,
}


def reject(status: int, error: str) -> JSONResponse:
    return JSONResponse({"error": error}, status_code=status)


async def bounded_input(request: Request):
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > 2 * MAX_BYTES + 16384:
            raise MultiPartException("file_too_large")
        yield chunk


async def read_view(form, field: str):
    upload = form.get(field)
    if not isinstance(upload, UploadFile):
        raise GuardrailError("invalid_image")
    rotation = form.get(f"{field}_rotation", "0")
    if rotation not in ("0", "90", "180", "270"):
        raise GuardrailError("invalid_rotation")
    data = await upload.read(MAX_BYTES + 1)
    return data, upload.content_type or "", int(rotation)


def run_views(model, frontal, lateral):
    return model.analyze(decode_image(*frontal), decode_image(*lateral) if lateral else None)


def run_explain(model, frontal, lateral, *, finding: str, target_class: str, view: str):
    return model.explain(
        decode_image(*frontal),
        decode_image(*lateral) if lateral else None,
        finding=finding,
        target_class=target_class,
        view=view,
    )


def create_app(token: str, load_model, telemetry, *, require_review_consent: bool = False,
               image_review_provider: str | None = None, local_review: bool = False) -> FastAPI:
    """``image_review_provider`` is reported by ``/readyz`` so the demo can name, in its consent
    text, the service that receives the normalised pixels. It comes from the host's environment.
    ``local_review`` reports instead that no external service receives them."""
    if not token:
        raise ValueError("MERIT_GPU_TOKEN is required")
    image_review_provider = (image_review_provider or "").strip() or None
    if local_review and (image_review_provider or require_review_consent):
        raise ValueError("Local image review has no external provider or consent")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def load() -> None:
            app.state.model = None
            app.state.state = "warming"
            try:
                app.state.model = await asyncio.to_thread(load_model)
            except Exception as exc:
                app.state.state = "error"
                logger.error("GPU model initialization failed (%s)", type(exc).__name__)
            else:
                app.state.state = "ready"

        job = asyncio.create_task(load()) if load_model is not None else None
        if job is None:
            app.state.state = "paused"
        try:
            yield
        finally:
            if job is not None:
                job.cancel()
                with suppress(asyncio.CancelledError):
                    await job

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.state = "warming"
    app.state.model = None
    lock = asyncio.Lock()

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        actual = request.headers.get("authorization", "").encode()
        if not compare_digest(actual, f"Bearer {token}".encode()):
            return reject(401, "unauthorized")
        return await call_next(request)

    @app.get("/readyz")
    async def readiness():
        state = app.state.state
        body = {"status": state}
        if image_review_provider:
            body["image_review_provider"] = image_review_provider
        if local_review:
            body["image_review"] = "local"
        return JSONResponse(body, status_code=200 if state == "ready" else 503)

    @app.get("/telemetry")
    async def hardware():
        sample = await asyncio.to_thread(telemetry)
        state = "busy" if lock.locked() else app.state.state
        return {**sample, "state": state}

    @app.post("/analyze")
    async def analyze(request: Request):
        if app.state.state != "ready":
            return reject(503, "live_inference_unavailable")
        if require_review_consent and request.headers.get(CONSENT_HEADER) != "1":
            return reject(422, "external_review_consent_required")
        if lock.locked():
            return reject(503, "gpu_busy")
        async with lock:
            if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
                return reject(422, "invalid_image")
            try:
                parser = MultiPartParser(request.headers, bounded_input(request),
                                         max_files=2, max_fields=2, max_part_size=128)
                form = await parser.parse()
            except MultiPartException as exc:
                if exc.message == "file_too_large":
                    return reject(413, "file_too_large")
                return reject(422, "invalid_image")
            try:
                if len(form.getlist("file")) != 1 or len(form.getlist("lateral")) > 1:
                    return reject(422, "invalid_image")
                frontal = await read_view(form, "file")
                lateral = await read_view(form, "lateral") if "lateral" in form else None
                job = asyncio.create_task(asyncio.to_thread(run_views, app.state.model, frontal, lateral))
                try:
                    return await asyncio.shield(job)
                except asyncio.CancelledError:
                    # Keep the GPU slot until the worker actually finishes.
                    await job
                    raise
            except GuardrailError as exc:
                return reject(UPLOAD_ERRORS.get(str(exc), 422), str(exc))
            except Exception as exc:
                logger.error("GPU inference failed (%s)", type(exc).__name__)
                return reject(500, "inference_error")
            finally:
                await form.close()

    @app.post("/explain")
    async def explain(request: Request):
        if app.state.state != "ready":
            return reject(503, "live_inference_unavailable")
        if require_review_consent and request.headers.get(CONSENT_HEADER) != "1":
            return reject(422, "external_review_consent_required")
        if lock.locked():
            return reject(503, "gpu_busy")
        async with lock:
            if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
                return reject(422, "invalid_image")
            try:
                parser = MultiPartParser(
                    request.headers,
                    bounded_input(request),
                    max_files=2,
                    max_fields=6,
                    max_part_size=256,
                )
                form = await parser.parse()
            except MultiPartException as exc:
                if exc.message == "file_too_large":
                    return reject(413, "file_too_large")
                return reject(422, "invalid_image")
            try:
                if len(form.getlist("file")) != 1 or len(form.getlist("lateral")) > 1:
                    return reject(422, "invalid_image")
                frontal = await read_view(form, "file")
                lateral = await read_view(form, "lateral") if "lateral" in form else None
                finding = form.get("finding", "")
                target_class = form.get("target_class", "positive")
                view = form.get("view", "frontal")
                if not isinstance(finding, str) or not isinstance(target_class, str) or not isinstance(view, str):
                    return reject(422, "invalid_request")
                job = asyncio.create_task(
                    asyncio.to_thread(
                        run_explain,
                        app.state.model,
                        frontal,
                        lateral,
                        finding=finding,
                        target_class=target_class,
                        view=view,
                    )
                )
                try:
                    return await asyncio.shield(job)
                except asyncio.CancelledError:
                    await job
                    raise
            except GuardrailError as exc:
                return reject(UPLOAD_ERRORS.get(str(exc), 422), str(exc))
            except Exception as exc:
                logger.error("GPU explanation failed (%s)", type(exc).__name__)
                return reject(500, "explanation_error")
            finally:
                await form.close()
    return app


def sample_hardware() -> dict:
    import psutil
    import pynvml

    sample = {"cpu_percent": psutil.cpu_percent(), "ram_percent": psutil.virtual_memory().percent, "gpus": []}
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return sample
    try:
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu = {
                "index": index, "utilization_percent": pynvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                "vram_used_mb": round(memory.used / 2**20), "vram_total_mb": round(memory.total / 2**20),
            }
            with suppress(pynvml.NVMLError):
                gpu["temperature_c"] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            sample["gpus"].append(gpu)
    except pynvml.NVMLError:
        logger.warning("GPU telemetry could not be sampled")
    finally:
        pynvml.nvmlShutdown()
    return sample


def app_from_env() -> FastAPI:
    paused = os.environ.get("MERIT_INFERENCE_PAUSED") == "1"
    external = os.environ.get("MERIT_EXTERNAL_IMAGE_REVIEW", "1").strip()
    if external not in ("0", "1"):
        raise ValueError("MERIT_EXTERNAL_IMAGE_REVIEW must be 0 or 1")
    local_review = external == "0"
    # With the external review off, a leftover provider name must not reach the consent text.
    provider = "" if local_review else os.environ.get("MERIT_IMAGE_REVIEW_PROVIDER", "").strip()
    if not paused and not local_review and not provider:
        # Users consent to an image review by a named provider; without the name, no live service.
        raise ValueError("MERIT_IMAGE_REVIEW_PROVIDER is required unless MERIT_INFERENCE_PAUSED=1")
    from .live_model import load_live_model

    loader = None if paused else partial(load_live_model, external_review=not local_review)
    return create_app(os.environ["MERIT_GPU_TOKEN"], loader, sample_hardware,
                      require_review_consent=not local_review, image_review_provider=provider or None,
                      local_review=local_review)
