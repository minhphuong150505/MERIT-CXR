"""Settings read from environment variables.

``MERIT_DEMO_MODE``          ``illustrative`` (default) or ``remote``.
``MERIT_INFERENCE_URL``      URL of a future GPU inference service; required in ``remote`` mode.
``MERIT_INFERENCE_TIMEOUT``  seconds to wait for that service (default 60).
``REDIS_URL``                Redis for invites, sessions, quotas and telemetry; required in ``remote`` mode.
``MERIT_SESSION_SECRET``     HMAC key that signs the session cookie; required in ``remote`` mode.
``MERIT_INVITE_PEPPER``      HMAC key that hashes invite codes before they reach Redis; required in ``remote`` mode.
``ALLOWED_ORIGINS``          comma-separated list of origins allowed by CORS.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

DemoMode = Literal["illustrative", "remote"]

DEFAULT_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")
MIN_SECRET_LENGTH = 32
SESSION_MAX_SECONDS = 8 * 60 * 60


def _split_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_ORIGINS
    return tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    mode: DemoMode = "illustrative"
    inference_url: str | None = None
    inference_timeout: float = 60.0
    explain_timeout: float = 30.0
    explain_quota_limit: int = 30
    inference_token: str | None = None
    monitor_token: str | None = None
    redis_url: str | None = None
    trust_railway_ip: bool = False
    allowed_origins: tuple[str, ...] = field(default=DEFAULT_ORIGINS)
    max_upload_bytes: int = 10 * 1024 * 1024
    session_secret: str | None = field(default=None, repr=False)
    invite_pepper: str | None = field(default=None, repr=False)
    session_ttl_seconds: int = SESSION_MAX_SECONDS

    def __post_init__(self) -> None:
        if self.mode not in ("illustrative", "remote"):
            raise ValueError(f"MERIT_DEMO_MODE must be 'illustrative' or 'remote', got {self.mode!r}")
        if self.mode == "remote" and not self.inference_url:
            raise ValueError("MERIT_DEMO_MODE=remote needs MERIT_INFERENCE_URL")
        if self.mode == "remote":
            # Live inference serves a model derived from MIMIC-CXR (PhysioNet DUA) and MedGemma
            # (HAI-DEF terms), so it is only reachable with a per-person invite code.
            missing = [name for name, value in (
                ("REDIS_URL", self.redis_url),
                ("MERIT_SESSION_SECRET", self.session_secret),
                ("MERIT_INVITE_PEPPER", self.invite_pepper),
            ) if not value]
            if missing:
                raise ValueError(f"MERIT_DEMO_MODE=remote needs {', '.join(missing)}")
            for name, value in (("MERIT_SESSION_SECRET", self.session_secret),
                                ("MERIT_INVITE_PEPPER", self.invite_pepper)):
                if len(value) < MIN_SECRET_LENGTH:
                    raise ValueError(f"{name} must be at least {MIN_SECRET_LENGTH} characters")
            if self.session_secret == self.invite_pepper:
                raise ValueError("MERIT_SESSION_SECRET and MERIT_INVITE_PEPPER must differ")
        if not 60 <= self.session_ttl_seconds <= SESSION_MAX_SECONDS:
            raise ValueError("session lifetime must be between 1 minute and 8 hours")
        if self.explain_quota_limit < 1:
            raise ValueError("MERIT_EXPLAIN_QUOTA_PER_MINUTE must be >= 1")

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.environ.get("MERIT_DEMO_MODE", "illustrative").strip().lower() or "illustrative"
        settings = cls(
            mode=mode,  # type: ignore[arg-type]  # validated in __post_init__
            inference_url=os.environ.get("MERIT_INFERENCE_URL") or None,
            inference_timeout=float(os.environ.get("MERIT_INFERENCE_TIMEOUT", "60")),
            explain_timeout=float(os.environ.get("MERIT_EXPLAIN_TIMEOUT", "30")),
            explain_quota_limit=int(os.environ.get("MERIT_EXPLAIN_QUOTA_PER_MINUTE", "30")),
            inference_token=os.environ.get("MERIT_INFERENCE_TOKEN"),
            monitor_token=os.environ.get("MERIT_MONITOR_TOKEN"),
            redis_url=os.environ.get("REDIS_URL"),
            trust_railway_ip=os.environ.get("MERIT_TRUST_RAILWAY_IP") == "1",
            allowed_origins=_split_origins(os.environ.get("ALLOWED_ORIGINS")),
            session_secret=os.environ.get("MERIT_SESSION_SECRET") or None,
            invite_pepper=os.environ.get("MERIT_INVITE_PEPPER") or None,
        )
        if settings.mode == "remote" and os.environ.get("RAILWAY_PROJECT_ID"):
            if not (settings.inference_token and settings.redis_url and settings.trust_railway_ip):
                raise ValueError("Railway remote mode requires a GPU token, Redis and trusted edge IP")
            if not settings.inference_url.startswith("https://"):
                raise ValueError("Railway remote mode requires an HTTPS GPU URL")
        return settings
