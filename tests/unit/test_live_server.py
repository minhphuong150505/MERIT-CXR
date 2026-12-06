from io import BytesIO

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
