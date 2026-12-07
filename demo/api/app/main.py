"""FastAPI application for the MERIT-CXR demo website.

Run locally:  uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from ipaddress import ip_address

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.responses import JSONResponse

from .config import Settings
from .live import MetricsStore, RedisQuota
from .routes import router

logger = logging.getLogger(__name__)


async def collect_gpu(settings: Settings, metrics: MetricsStore) -> None:
    url = httpx.URL(settings.inference_url).copy_with(path="/telemetry", query=None)
    async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
        while True:
            try:
                response = await client.get(url, headers={"Authorization": f"Bearer {settings.inference_token}"})
                response.raise_for_status()
                sample = response.json()
                if isinstance(sample, dict) and sample.get("state") in {"warming", "ready", "busy", "paused", "error"}:
                    await metrics.sample({key: sample.get(key) for key in (
                        "state", "cpu_percent", "ram_percent", "gpus",
                    )})
            except (httpx.HTTPError, ValueError, RedisError):
                pass
            await asyncio.sleep(2)



def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        redis = None
        task = None
        if settings.redis_url:
            redis = Redis.from_url(settings.redis_url, decode_responses=True,
                                   socket_connect_timeout=1.0, socket_timeout=2.0)
            secret = settings.inference_token or settings.redis_url
            app.state.metrics = MetricsStore(redis)
            app.state.quota = RedisQuota(redis, secret, limit=3, prefix="merit:quota")
            app.state.explain_quota = RedisQuota(
                redis, secret, limit=settings.explain_quota_limit, prefix="merit:explain_quota"
            )
            if settings.inference_url and settings.inference_token:
                task = asyncio.create_task(collect_gpu(settings, app.state.metrics))
        try:
            yield
        finally:
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if redis:
                await redis.aclose()

    app = FastAPI(
        lifespan=lifespan,
        title="MERIT-CXR demo API",
        version="0.1.0",
        description=(
            "Research prototype, not a medical device. Serves illustrative cases and the "
            "reported benchmark numbers; live inference only when MERIT_DEMO_MODE=remote."
        ),
    )
    app.state.settings = settings
    @app.middleware("http")
    async def limit_and_measure(request: Request, call_next):
        is_analyze = request.method == "POST" and request.url.path in {"/api/analyze", "/api/analyze/"}
        is_explain = request.method == "POST" and request.url.path in {"/api/explain", "/api/explain/"}
        if not (is_analyze or is_explain):
            return await call_next(request)
        started = time.monotonic()
        response = None
        if settings.mode == "remote":
            quota = getattr(app.state, "quota" if is_analyze else "explain_quota", None)
            try:
                if quota:
                    source = request.headers.get("x-real-ip", "") if settings.trust_railway_ip else (
                        request.client.host if request.client else ""
                    )
                    address = ip_address(source)
                    retry = await quota.retry_after(str(getattr(address, "ipv4_mapped", None) or address))
                    if retry:
                        response = JSONResponse(
                            {"error": "rate_limited", "detail": f"Try again in {retry} seconds."},
                            status_code=429, headers={"Retry-After": str(retry)},
                        )
                elif settings.redis_url:
                    raise RedisError("Quota unavailable")
            except (ValueError, RedisError):
                response = JSONResponse(
                    {"error": "quota_unavailable", "detail": "Uploads are temporarily unavailable."},
                    status_code=503,
                )
        if response is None:
            response = await call_next(request)
        if is_analyze:
            metrics = getattr(app.state, "metrics", None)
            if metrics:
                try:
                    await metrics.record(response.status_code, round((time.monotonic() - started) * 1000))
                except RedisError:
                    logger.warning("Upload telemetry write failed")
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "mode": settings.mode}

    app.include_router(router)
    return app


app = create_app()
