"""FastAPI application for the MERIT-CXR demo website.

Run locally:  uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(
        title="MERIT-CXR demo API",
        version="0.1.0",
        description=(
            "Research prototype, not a medical device. Serves illustrative cases and the "
            "reported benchmark numbers; live inference only when MERIT_DEMO_MODE=remote."
        ),
    )
    app.state.settings = settings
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
