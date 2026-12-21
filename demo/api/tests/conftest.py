from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.invites import InviteStore
from app.main import create_app
from app.session import TERMS_VERSION

# Synthetic test-only secrets (>= 32 chars, distinct). Never real values.
SESSION_SECRET = "test-session-secret-0123456789abcdef"
INVITE_PEPPER = "test-invite-pepper-0123456789abcdef"
REMOTE_SECRETS = {
    "redis_url": "redis://fake.test/0",
    "session_secret": SESSION_SECRET,
    "invite_pepper": INVITE_PEPPER,
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings()))


@pytest.fixture
def remote_client() -> Callable[..., TestClient]:
    """A remote-mode app on an in-memory Redis.

    By default the client already holds a session from a synthetic invite (``reviewer-1``) with the
    research terms accepted, so tests of the upload path exercise an authorised caller. Pass
    ``session=False`` for an anonymous client, or ``terms=False`` to skip the terms step.
    ``client.redis`` is the fake Redis and ``client.invite_code`` the raw code (when created).
    """
    with ExitStack() as stack:
        def make(transport: httpx.MockTransport | None = None, *, session: bool = True,
                 terms: bool = True, **overrides) -> TestClient:
            redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer(), decode_responses=True)
            settings = Settings(mode="remote", inference_url="http://inference.test/analyze",
                                **{**REMOTE_SECRETS, **overrides})
            app = create_app(settings, redis=redis)
            app.state.inference_transport = transport
            test_client = stack.enter_context(
                TestClient(app, base_url="https://testserver", client=("198.51.100.7", 50000))
            )
            test_client.redis = redis
            test_client.invite_code = None
            if session:
                invite, code = test_client.portal.call(
                    InviteStore(redis, INVITE_PEPPER).create, "reviewer-1", None)
                test_client.invite_id = invite.id
                test_client.invite_code = code
                assert test_client.post("/api/session", json={"code": code}).status_code == 200
                if terms:
                    accepted = test_client.post("/api/session/terms",
                                                json={"version": TERMS_VERSION, "accepted": True})
                    assert accepted.status_code == 200
            return test_client

        yield make


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 64
