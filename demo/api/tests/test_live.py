from __future__ import annotations

import httpx
import pytest

from .conftest import JPEG_BYTES, PNG_BYTES
from .test_api import _valid_result


def test_live_status_tracks_gpu_and_uses_service_token(remote_client):
    states = iter([
        httpx.Response(503, json={"status": "warming", "image_review_provider": "Example Review Service"}),
        httpx.Response(200, json={"status": "ready", "image_review_provider": "Example Review Service"}),
    ])

    def gpu(request):
        assert request.url.path == "/readyz"
        assert request.headers["authorization"] == "Bearer synthetic-token"
        return next(states)

    client = remote_client(httpx.MockTransport(gpu), inference_token="synthetic-token")
    assert client.get("/api/status").json()["live_inference"] is False
    assert client.get("/api/status").json()["live_inference"] is True


def test_two_views_forward_without_client_filenames(remote_client):
    def gpu(request):
        assert b'name="lateral"' in request.content
        assert b"private-name" not in request.content
        return httpx.Response(200, json=_valid_result())

    client = remote_client(httpx.MockTransport(gpu))
    response = client.post("/api/analyze", files={
        "file": ("private-name.png", PNG_BYTES, "image/png"),
        "lateral": ("private-name.jpg", JPEG_BYTES, "image/jpeg"),
    })
    assert response.status_code == 200


def test_safe_upstream_rejections_are_exposed_without_upstream_text(remote_client):
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(
        422, json={"error": "invalid_lateral_view", "detail": "private upstream details"},
    )))
    response = client.post("/api/analyze", files={"file": ("test.png", PNG_BYTES, "image/png")})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_lateral_view"
    assert "private" not in response.text


@pytest.mark.parametrize("slot", ["frontal", "lateral"])
def test_orientation_rejection_tells_user_which_image_to_rotate(remote_client, slot):
    code = f"invalid_{slot}_orientation"
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(422, json={"error": code})))
    response = client.post("/api/analyze", files={"file": ("test.png", PNG_BYTES, "image/png")})
    assert response.status_code == 422
    assert response.json()["error"] == code
    assert f"Rotate the {slot} image" in response.text


def test_external_review_consent_is_forwarded_and_gateway_error_is_safe(remote_client):
    def gpu(request):
        assert request.headers["X-External-Review-Consent"] == "1"
        return httpx.Response(503, json={"error": "input_review_unavailable", "detail": "private upstream detail"})

    client = remote_client(httpx.MockTransport(gpu))
    response = client.post("/api/analyze", headers={"X-External-Review-Consent": "1"},
                           files={"file": ("test.png", PNG_BYTES, "image/png")})
    assert response.status_code == 503
    assert response.json()["error"] == "input_review_unavailable"
    assert "private" not in response.text


def test_rate_limit_counts_uploads_and_invalid_files(remote_client):
    class Quota:
        count = 0

        async def retry_after(self, ip):
            assert ip == "203.0.113.1"
            self.count += 1
            return 10 if self.count > 3 else 0

    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(200, json=_valid_result())),
                           trust_railway_ip=True)
    client.app.state.quota = Quota()
    headers = {"X-Real-IP": "203.0.113.1"}
    for _ in range(3):
        assert client.post("/api/analyze", headers=headers).status_code == 422
    denied = client.post("/api/analyze", headers=headers)
    assert denied.status_code == 429
    assert denied.headers["retry-after"] == "10"


def test_monitor_is_private_and_retains_last_sample(remote_client):
    class Metrics:
        async def snapshot(self):
            return {"gpu": {"state": "offline", "last_sample_at": 123}, "traffic": []}

    client = remote_client(monitor_token="monitor-token")
    client.app.state.metrics = Metrics()
    assert client.get("/api/monitor").status_code == 401
    response = client.get("/api/monitor", headers={"Authorization": "Bearer monitor-token"})
    assert response.status_code == 200
    assert response.json()["gpu"]["last_sample_at"] == 123
