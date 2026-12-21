"""Tests for POST /api/explain and enriched AnalyzeResult schema in demo/api."""

from __future__ import annotations

import base64
from io import BytesIO

import httpx
import pytest
from PIL import Image

from .conftest import JPEG_BYTES, PNG_BYTES
from .test_api import _valid_result


def _heatmap_png(size: tuple[int, int] = (448, 448), alpha: int = 160) -> bytes:
    """A synthetic RGBA attribution map: transparent top half, coloured bottom half."""
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    image.paste((230, 80, 20, alpha), (0, size[1] // 2, size[0], size[1]))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _valid_explain_payload(
    *,
    finding: str = "Pleural Effusion",
    target_class: str = "positive",
    view: str = "frontal",
) -> dict:
    return {
        "status": "success",
        "schema_version": "1.0",
        "finding": finding,
        "target_class": target_class,
        "predicted_class": "positive",
        "method": "grad_cam",
        "view": view,
        "score": 0.87,
        "class_margin": 1.92,
        "probabilities": {"negative": 0.08, "positive": 0.87, "uncertain": 0.05},
        "heatmap_png_base64": base64.b64encode(_heatmap_png()).decode("ascii"),
        "width": 448,
        "height": 448,
        "streams_used": ["biovil", "pubmedclip", "swin"],
        "model_version": "merit-cxr-v1",
        "xai_version": "1.0",
    }


def test_explain_is_503_in_illustrative_mode(client):
    response = client.post(
        "/api/explain",
        files={"file": ("x.png", PNG_BYTES, "image/png")},
        data={"finding": "Pleural Effusion", "target_class": "positive", "view": "frontal"},
    )
    assert response.status_code == 503
    assert response.json()["error"] == "live_inference_unavailable"


@pytest.mark.parametrize(
    ("data", "expected_error"),
    [
        ({"finding": "Unknown Finding", "target_class": "positive", "view": "frontal"}, "invalid_finding"),
        ({"finding": "Pleural Effusion", "target_class": "present", "view": "frontal"}, "invalid_target_class"),
        ({"finding": "Pleural Effusion", "target_class": "positive", "view": "oblique"}, "invalid_view"),
        ({"finding": "Pleural Effusion", "target_class": "positive", "view": "lateral"}, "lateral_required"),
    ],
)
def test_explain_validates_finding_class_view_before_calling_gpu(remote_client, data, expected_error):
    called = False

    def gpu(_request):
        nonlocal called
        called = True
        return httpx.Response(200, json=_valid_explain_payload())

    client = remote_client(httpx.MockTransport(gpu))
    response = client.post(
        "/api/explain",
        files={"file": ("x.png", PNG_BYTES, "image/png")},
        data=data,
    )
    assert response.status_code == 422
    assert response.json()["error"] == expected_error
    assert called is False


def test_explain_rejects_invalid_image_type(remote_client):
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(500)))
    response = client.post(
        "/api/explain",
        files={"file": ("x.png", b"%PDF-1.4" + b"\x00" * 32, "image/png")},
        data={"finding": "Cardiomegaly", "target_class": "positive", "view": "frontal"},
    )
    assert response.status_code == 415


def test_explain_forwards_auth_consent_and_strips_client_filename(remote_client):
    seen = {}

    def gpu(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["consent"] = request.headers.get("x-external-review-consent")
        seen["body"] = request.content
        return httpx.Response(
            200,
            json=_valid_explain_payload(finding="Edema", target_class="uncertain", view="frontal"),
        )

    client = remote_client(httpx.MockTransport(gpu), inference_token="secret-token")
    response = client.post(
        "/api/explain",
        headers={"X-External-Review-Consent": "1"},
        files={"file": ("patient-secret.jpg", JPEG_BYTES, "image/jpeg")},
        data={
            "file_rotation": "90",
            "finding": "Edema",
            "target_class": "uncertain",
            "view": "frontal",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["finding"] == "Edema"
    assert body["target_class"] == "uncertain"
    assert seen["path"] == "/explain"
    assert seen["auth"] == "Bearer secret-token"
    assert seen["consent"] == "1"
    assert b"patient-secret" not in seen["body"]


def test_explain_handles_gpu_offline_timeout_and_invalid_payload(remote_client):
    # GPU offline (ConnectError)
    def offline(request):
        raise httpx.ConnectError("down", request=request)

    client = remote_client(httpx.MockTransport(offline))
    r_off = client.post(
        "/api/explain",
        files={"file": ("x.png", PNG_BYTES, "image/png")},
        data={"finding": "Cardiomegaly", "target_class": "positive", "view": "frontal"},
    )
    assert r_off.status_code == 503

    # Invalid upstream payload -> 502
    bad = _valid_explain_payload()
    bad["heatmap_png_base64"] = "not-valid-base64!!!"
    client_bad = remote_client(httpx.MockTransport(lambda _: httpx.Response(200, json=bad)))
    r_bad = client_bad.post(
        "/api/explain",
        files={"file": ("x.png", PNG_BYTES, "image/png")},
        data={"finding": "Cardiomegaly", "target_class": "positive", "view": "frontal"},
    )
    assert r_bad.status_code == 502
    assert r_bad.json()["error"] == "invalid_explanation_response"


def test_explain_rate_limit_is_separate_from_analyze_three_upload_quota(remote_client):
    class FixedQuota:
        def __init__(self, limit: int):
            self.limit = limit
            self.count = 0

        async def retry_after(self, ip: str) -> int:
            self.count += 1
            return 15 if self.count > self.limit else 0

    def gpu(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/explain":
            return httpx.Response(200, json=_valid_explain_payload())
        return httpx.Response(200, json=_valid_result())

    client = remote_client(httpx.MockTransport(gpu), trust_railway_ip=True)
    analyze_q = FixedQuota(limit=3)
    explain_q = FixedQuota(limit=2)
    client.app.state.quota = analyze_q
    client.app.state.explain_quota = explain_q
    headers = {"X-Real-IP": "203.0.113.9"}

    # Two explain calls succeed, third is rate-limited at 429 — without consuming analyze quota.
    for _ in range(2):
        r = client.post(
            "/api/explain",
            headers=headers,
            files={"file": ("x.png", PNG_BYTES, "image/png")},
            data={"finding": "Pleural Effusion", "target_class": "positive", "view": "frontal"},
        )
        assert r.status_code == 200
    r_lim = client.post(
        "/api/explain",
        headers=headers,
        files={"file": ("x.png", PNG_BYTES, "image/png")},
        data={"finding": "Pleural Effusion", "target_class": "positive", "view": "frontal"},
    )
    assert r_lim.status_code == 429
    assert r_lim.headers["retry-after"] == "15"
    assert analyze_q.count == 0
