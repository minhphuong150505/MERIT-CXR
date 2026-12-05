from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings()))


@pytest.fixture
def remote_client() -> Callable[[httpx.MockTransport | None], TestClient]:
    def make(transport: httpx.MockTransport | None = None, **overrides) -> TestClient:
        settings = Settings(mode="remote", inference_url="http://inference.test/analyze", **overrides)
        app = create_app(settings)
        app.state.inference_transport = transport
        return TestClient(app)

    return make


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 64
