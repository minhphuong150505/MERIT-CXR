from io import BytesIO
from threading import Event

from fastapi.testclient import TestClient
from PIL import Image

from merit_cxr.inference.live import GuardrailError
from merit_cxr.inference.live_server import create_app

AUTH = {"Authorization": "Bearer fixture-token"}


def test_service_auth_precedes_decode_and_readiness():
    with TestClient(create_app("fixture-token", lambda: object(), lambda: {})) as client:
        assert client.post("/analyze", content=b"broken").status_code == 401
        assert client.get("/readyz").status_code == 401
        assert client.get("/telemetry").status_code == 401


def test_service_forwards_rotated_views_and_hides_report():
    class Model:
        def analyze(self, frontal, lateral):
            assert frontal.size == (20, 40)
            assert lateral.size == (40, 20)
            raise GuardrailError("report_rejected")

    data = BytesIO()
    Image.new("L", (40, 20)).save(data, format="PNG")
    with TestClient(create_app("fixture-token", Model, lambda: {})) as client:
        import time

        for _ in range(100):
            if client.get("/readyz", headers=AUTH).status_code == 200:
                break
            time.sleep(0.01)
        response = client.post("/analyze", headers=AUTH, data={"file_rotation": "90"}, files={
            "file": ("x.png", data.getvalue(), "image/png"),
            "lateral": ("y.png", data.getvalue(), "image/png"),
        })
        assert response.status_code == 422
        assert response.json() == {"error": "report_rejected"}


def test_paused_service_reports_hardware_without_accepting_uploads():
    with TestClient(create_app("fixture-token", None, lambda: {"cpu_percent": 22})) as client:
        assert client.get("/telemetry", headers=AUTH).json() == {"state": "paused", "cpu_percent": 22}
        assert client.get("/readyz", headers=AUTH).status_code == 503
        assert client.post("/analyze", headers=AUTH).status_code == 503


def test_external_image_review_requires_explicit_consent():
    ready = Event()

    class Model:
        def analyze(self, *_):
            raise GuardrailError("input_review_unavailable")

    def load():
        ready.set()
        return Model()

    data = BytesIO()
    Image.new("L", (40, 20)).save(data, format="PNG")
    files = {"file": ("x.png", data.getvalue(), "image/png")}
    with TestClient(create_app("fixture-token", load, lambda: {}, require_review_consent=True)) as client:
        assert ready.wait(2)
        import time

        for _ in range(100):
            if client.get("/readyz", headers=AUTH).status_code == 200:
                break
            time.sleep(0.01)
        rejected = client.post("/analyze", headers=AUTH, files=files)
        assert rejected.status_code == 422
        assert rejected.json() == {"error": "external_review_consent_required"}
        reviewed = client.post("/analyze", headers={**AUTH, "X-External-Review-Consent": "1"}, files=files)
        assert reviewed.status_code == 503
        assert reviewed.json() == {"error": "input_review_unavailable"}


def test_live_model_requires_a_sonnet_gateway(monkeypatch):
    import pytest

    from merit_cxr.inference.live_model import load_live_model

    monkeypatch.delenv("MERIT_SONNET_REVIEW_URL", raising=False)
    with pytest.raises(KeyError, match="MERIT_SONNET_REVIEW_URL"):
        load_live_model()


def test_readiness_reports_the_configured_image_review_provider():
    with TestClient(create_app("fixture-token", None, lambda: {},
                               image_review_provider="  Example Review Service ")) as client:
        body = client.get("/readyz", headers=AUTH).json()
        assert body == {"status": "paused", "image_review_provider": "Example Review Service"}
    with TestClient(create_app("fixture-token", None, lambda: {})) as client:
        assert "image_review_provider" not in client.get("/readyz", headers=AUTH).json()


def test_live_service_refuses_to_start_without_a_review_provider(monkeypatch):
    import pytest

    from merit_cxr.inference import live_server

    monkeypatch.setenv("MERIT_GPU_TOKEN", "fixture-token")
    monkeypatch.delenv("MERIT_INFERENCE_PAUSED", raising=False)
    monkeypatch.setenv("MERIT_IMAGE_REVIEW_PROVIDER", "   ")
    with pytest.raises(ValueError, match="MERIT_IMAGE_REVIEW_PROVIDER"):
        live_server.app_from_env()


def test_external_review_can_be_switched_off_explicitly(monkeypatch):
    import pytest

    from merit_cxr.inference import live_model, live_server

    seen = {}
    monkeypatch.setattr(live_model, "load_live_model", lambda **kwargs: seen.update(kwargs) or object())
    monkeypatch.setenv("MERIT_GPU_TOKEN", "fixture-token")
    monkeypatch.delenv("MERIT_INFERENCE_PAUSED", raising=False)
    monkeypatch.setenv("MERIT_IMAGE_REVIEW_PROVIDER", "Leftover Provider")
    monkeypatch.setenv("MERIT_EXTERNAL_IMAGE_REVIEW", "0")
    with TestClient(live_server.app_from_env()) as client:
        body = client.get("/readyz", headers=AUTH).json()
        assert body["image_review"] == "local"
        assert "image_review_provider" not in body
    assert seen == {"external_review": False}

    monkeypatch.setenv("MERIT_EXTERNAL_IMAGE_REVIEW", "off")
    with pytest.raises(ValueError, match="MERIT_EXTERNAL_IMAGE_REVIEW"):
        live_server.app_from_env()
