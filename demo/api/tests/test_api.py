from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.schemas import CHEXPERT_FINDINGS

from .conftest import JPEG_BYTES, PNG_BYTES, REMOTE_SECRETS

LABELS = {"positive", "negative", "uncertain"}


def _valid_result() -> dict:
    return {
        "findings": [{"name": n, "label": "negative", "score": 0.1} for n in CHEXPERT_FINDINGS],
        "report_findings": "Generic text.",
        "model_version": "test",
    }


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "illustrative"}


def test_status_illustrative(client):
    body = client.get("/api/status").json()
    assert body["mode"] == "illustrative"
    assert body["live_inference"] is False
    assert body["max_upload_mb"] == 10
    assert body["accepted_types"] == ["image/png", "image/jpeg"]


def test_list_cases(client):
    cases = client.get("/api/cases").json()
    assert len(cases) == 6
    ids = [case["id"] for case in cases]
    assert ids == [
        "clear-chest",
        "effusion-basal",
        "devices-edema",
        "chf-edema",
        "lobar-pneumonia",
        "pneumothorax-apical",
    ]
    assert all(case["illustrative"] is True for case in cases)
    assert all(case["image_url"].startswith("/cases/") for case in cases)
    assert all(case["image_credit"] for case in cases)
    assert all(
        case["image_source_url"].startswith("https://commons.wikimedia.org/wiki/File:")
        for case in cases
    )
    assert "findings" not in cases[0]


def test_case_images_exist_in_web_public(client):
    from pathlib import Path

    web_public = Path(__file__).resolve().parents[2] / "web" / "public"
    if not web_public.exists():
        pytest.skip("web app not present (e.g. inside the API image)")
    for summary in client.get("/api/cases").json():
        img_path = web_public / summary["image_url"].lstrip("/")
        assert img_path.is_file(), f"missing demo case image {img_path}"


def test_case_detail_is_three_class_and_complete(client):
    for summary in client.get("/api/cases").json():
        detail = client.get(f"/api/cases/{summary['id']}").json()
        assert detail["illustrative"] is True
        assert "not model output" in detail["note"]
        assert detail["image_url"] == summary["image_url"]
        assert detail["image_credit"] == summary["image_credit"]
        assert detail["image_source_url"] == summary["image_source_url"]
        names = [f["name"] for f in detail["findings"]]
        assert sorted(names) == sorted(CHEXPERT_FINDINGS)
        assert {f["label"] for f in detail["findings"]} <= LABELS
        assert detail["report_findings"]


def test_case_not_found(client):
    response = client.get("/api/cases/does-not-exist")
    assert response.status_code == 404


def test_metrics_shape(client):
    body = client.get("/api/metrics").json()
    assert body["stage1"]["rows"][1]["values"]["wF1"] == 0.793

    stage2 = body["stage2"]
    row_names = [row["model"] for row in stage2["rows"]]
    assert row_names == [
        "META-CXR (Paper)",
        "(A) Paper Inputs (a_paper_inputs)",
        "(A+R1) Paper Inputs + R1 Cues (a_paper_r1)",
        "(B) OFF + Context (b_off_context)",
        "(C) MERIT-CXR Full (c_r1_context)",
    ]

    col_keys = [col["key"] for col in stage2["columns"]]
    assert col_keys == [
        "BLEU-1",
        "BLEU-4",
        "METEOR",
        "ROUGE-L",
        "CIDEr",
        "BERTScore",
        "CheXbert Micro F1-14",
        "CheXbert Macro F1-14*",
        "CheXbert Micro F1-5",
        "CheXbert Macro F1-5",
    ]

    by_model = {row["model"]: row["values"] for row in stage2["rows"]}
    assert by_model["META-CXR (Paper)"]["CheXbert Micro F1-14"] is None
    assert by_model["META-CXR (Paper)"]["CheXbert Macro F1-14*"] == 0.428
    assert by_model["(A) Paper Inputs (a_paper_inputs)"]["BERTScore"] == 0.371
    assert by_model["(A) Paper Inputs (a_paper_inputs)"]["CheXbert Micro F1-14"] == 0.493
    assert by_model["(A+R1) Paper Inputs + R1 Cues (a_paper_r1)"]["BERTScore"] == 0.375
    assert by_model["(A+R1) Paper Inputs + R1 Cues (a_paper_r1)"]["CheXbert Micro F1-14"] == 0.499
    assert by_model["(B) OFF + Context (b_off_context)"]["BERTScore"] == 0.469
    assert by_model["(B) OFF + Context (b_off_context)"]["CheXbert Micro F1-14"] == 0.556
    assert by_model["(C) MERIT-CXR Full (c_r1_context)"]["BERTScore"] == 0.471
    assert by_model["(C) MERIT-CXR Full (c_r1_context)"]["CheXbert Micro F1-14"] == 0.565
    assert "Non-equivalent comparison with META-CXR" in stage2["caveat"]
    assert stage2["footnote"]

    ablation = body["stage2_ablation"]
    assert len(ablation["rows"]) == 3
    assert "B − A" in ablation["rows"][0]["comparison"]
    assert "C − B" in ablation["rows"][1]["comparison"]
    assert "A+R1 − A" in ablation["rows"][2]["comparison"]


def test_analyze_is_503_in_illustrative_mode(client):
    response = client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "live_inference_unavailable"
    assert "not deployed" in body["detail"]


def test_cors_allows_configured_origin():
    from fastapi.testclient import TestClient

    from app.main import create_app

    client = TestClient(create_app(Settings(allowed_origins=("https://demo.example",))))
    ok = client.get("/healthz", headers={"Origin": "https://demo.example"})
    assert ok.headers.get("access-control-allow-origin") == "https://demo.example"
    other = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_remote_mode_needs_url():
    with pytest.raises(ValueError):
        Settings(mode="remote", **REMOTE_SECRETS)


@pytest.mark.parametrize("missing", ["redis_url", "session_secret", "invite_pepper"])
def test_remote_mode_needs_every_gate_secret(missing):
    values = {**REMOTE_SECRETS, missing: None}
    with pytest.raises(ValueError, match="remote needs"):
        Settings(mode="remote", inference_url="http://gpu.test/analyze", **values)


@pytest.mark.parametrize("missing", ["REDIS_URL", "MERIT_SESSION_SECRET", "MERIT_INVITE_PEPPER"])
def test_remote_from_env_refuses_to_start_without_a_gate_secret(monkeypatch, missing):
    monkeypatch.setenv("MERIT_DEMO_MODE", "remote")
    monkeypatch.setenv("MERIT_INFERENCE_URL", "http://gpu.test/analyze")
    monkeypatch.setenv("REDIS_URL", REMOTE_SECRETS["redis_url"])
    monkeypatch.setenv("MERIT_SESSION_SECRET", REMOTE_SECRETS["session_secret"])
    monkeypatch.setenv("MERIT_INVITE_PEPPER", REMOTE_SECRETS["invite_pepper"])
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        Settings.from_env()


def test_remote_gate_secrets_must_be_long_and_distinct():
    with pytest.raises(ValueError, match="at least 32"):
        Settings(mode="remote", inference_url="http://gpu.test/analyze",
                 **{**REMOTE_SECRETS, "session_secret": "short"})
    with pytest.raises(ValueError, match="must differ"):
        Settings(mode="remote", inference_url="http://gpu.test/analyze",
                 **{**REMOTE_SECRETS, "invite_pepper": REMOTE_SECRETS["session_secret"]})


def test_illustrative_mode_needs_no_gate_secrets():
    assert Settings().mode == "illustrative"


def test_from_env(monkeypatch):
    monkeypatch.setenv("MERIT_DEMO_MODE", "remote")
    monkeypatch.setenv("MERIT_INFERENCE_URL", "http://gpu.test/analyze")
    monkeypatch.setenv("REDIS_URL", REMOTE_SECRETS["redis_url"])
    monkeypatch.setenv("MERIT_SESSION_SECRET", REMOTE_SECRETS["session_secret"])
    monkeypatch.setenv("MERIT_INVITE_PEPPER", REMOTE_SECRETS["invite_pepper"])
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.example/, https://b.example")
    settings = Settings.from_env()
    assert settings.mode == "remote"
    assert settings.allowed_origins == ("https://a.example", "https://b.example")


# --- remote mode -------------------------------------------------------------------------


def test_remote_rejects_large_file(remote_client):
    client = remote_client(httpx.MockTransport(lambda r: httpx.Response(500)))
    big = PNG_BYTES + b"\x00" * (10 * 1024 * 1024)
    response = client.post("/api/analyze", files={"file": ("big.png", big, "image/png")})
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("payload", "content_type"),
    [
        (b"GIF89a" + b"\x00" * 32, "image/gif"),
        (b"%PDF-1.4" + b"\x00" * 32, "image/png"),  # declared PNG, is not
        (PNG_BYTES, "image/jpeg"),  # declared JPEG, is PNG
    ],
)
def test_remote_rejects_wrong_type(remote_client, payload, content_type):
    client = remote_client(httpx.MockTransport(lambda r: httpx.Response(500)))
    response = client.post("/api/analyze", files={"file": ("f", payload, content_type)})
    assert response.status_code == 415


def test_remote_forwards_and_validates(remote_client):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.content
        return httpx.Response(200, json=_valid_result())

    client = remote_client(httpx.MockTransport(handler))
    response = client.post("/api/analyze", files={"file": ("x.jpg", JPEG_BYTES, "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert body["illustrative"] is False
    assert len(body["findings"]) == 14
    assert seen["url"] == "http://inference.test/analyze"
    assert JPEG_BYTES in seen["body"]


def test_remote_invalid_payload_is_502(remote_client):
    bad = _valid_result()
    bad["findings"][0]["label"] = "present"  # binary framing is not accepted
    client = remote_client(httpx.MockTransport(lambda r: httpx.Response(200, json=bad)))
    response = client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})
    assert response.status_code == 502
    assert response.json()["error"] == "invalid_inference_response"


def test_remote_missing_findings_is_502(remote_client):
    bad = _valid_result()
    bad["findings"] = bad["findings"][:13]
    client = remote_client(httpx.MockTransport(lambda r: httpx.Response(200, json=bad)))
    response = client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})
    assert response.status_code == 502


def test_remote_upstream_error_is_502(remote_client):
    client = remote_client(httpx.MockTransport(lambda r: httpx.Response(500, text="boom")))
    response = client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})
    assert response.status_code == 502
    assert response.json()["error"] == "inference_error"


def test_remote_timeout_is_504(remote_client):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client = remote_client(httpx.MockTransport(handler))
    response = client.post("/api/analyze", files={"file": ("x.png", PNG_BYTES, "image/png")})
    assert response.status_code == 504


def test_remote_status(remote_client):
    client = remote_client(httpx.MockTransport(lambda _: httpx.Response(
        200, json={"status": "ready", "image_review_provider": "Example Review Service"})))
    body = client.get("/api/status").json()
    assert body["mode"] == "remote"
    assert body["live_inference"] is True
