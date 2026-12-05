"""Settings read from environment variables.

``MERIT_DEMO_MODE``          ``illustrative`` (default) or ``remote``.
``MERIT_INFERENCE_URL``      URL of a future GPU inference service; required in ``remote`` mode.
``MERIT_INFERENCE_TIMEOUT``  seconds to wait for that service (default 60).
``ALLOWED_ORIGINS``          comma-separated list of origins allowed by CORS.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

DemoMode = Literal["illustrative", "remote"]

DEFAULT_ORIGINS = ("http://localhost:3000", "http://127.0.0.1:3000")


def _split_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_ORIGINS
    return tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    mode: DemoMode = "illustrative"
    inference_url: str | None = None
    inference_timeout: float = 60.0
    allowed_origins: tuple[str, ...] = field(default=DEFAULT_ORIGINS)
    max_upload_bytes: int = 10 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.mode not in ("illustrative", "remote"):
            raise ValueError(f"MERIT_DEMO_MODE must be 'illustrative' or 'remote', got {self.mode!r}")
        if self.mode == "remote" and not self.inference_url:
            raise ValueError("MERIT_DEMO_MODE=remote needs MERIT_INFERENCE_URL")

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.environ.get("MERIT_DEMO_MODE", "illustrative").strip().lower() or "illustrative"
        return cls(
            mode=mode,  # type: ignore[arg-type]  # validated in __post_init__
            inference_url=os.environ.get("MERIT_INFERENCE_URL") or None,
            inference_timeout=float(os.environ.get("MERIT_INFERENCE_TIMEOUT", "60")),
            allowed_origins=_split_origins(os.environ.get("ALLOWED_ORIGINS")),
        )
