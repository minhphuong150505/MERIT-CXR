"""Tests for LiveInference.explain, LiveInference.analyze XAI metadata, and GPU /explain route."""

from __future__ import annotations

import time
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from merit_cxr.explainability.stage1_gradcam import render_heatmap_png_base64
from merit_cxr.inference.live import GuardrailError, LiveInference
from merit_cxr.inference.live_server import create_app
from merit_cxr.schemas import CHEXPERT_FINDINGS

AUTH = {"Authorization": "Bearer fixture-token"}


def _png_bytes(size: tuple[int, int] = (40, 20)) -> bytes:
    buf = BytesIO()
    Image.new("L", size, color=128).save(buf, format="PNG")
    return buf.getvalue()


def _sample_probs() -> dict[str, dict[str, float]]:
    probs = {
        finding: {"negative": 0.90, "positive": 0.05, "uncertain": 0.05}
        for finding in CHEXPERT_FINDINGS
    }
    probs["Pleural Effusion"] = {"negative": 0.05, "positive": 0.90, "uncertain": 0.05}
    return probs


def _wait_ready(client: TestClient) -> None:
    for _ in range(100):
        if client.get("/readyz", headers=AUTH).status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("GPU service did not become ready")


def test_live_analyze_attaches_report_alignment_and_isolates_xai_errors(monkeypatch):
    image = Image.new("RGB", (32, 32))
    probs = _sample_probs()
    draft = "Small right pleural effusion is present. Mild degenerative changes of the spine."

    service = LiveInference(lambda _: "frontal", lambda *_: (probs, draft), "v1")
    result = service.analyze(image)
    assert result["report_findings"] == draft
    assert len(result["findings"]) == 14
    assert result["report_attribution"]["num_sentences"] == 2
    assert result["report_attribution"]["spatial_grounding_available"] is False
    assert result["r1_fusion"] is None

    # If report alignment fails, original inference and report must STILL succeed.
    monkeypatch.setattr(
        "merit_cxr.inference.live._safe_report_alignment",
        lambda *_a, **_k: None,
    )
    degraded = service.analyze(image)
    assert degraded["report_findings"] == draft
    assert len(degraded["findings"]) == 14
    assert degraded["report_attribution"] is None


def test_live_explain_validates_inputs_guardrails_and_returns_payload():
    frontal = Image.new("RGB", (40, 30))
    lateral = Image.new("RGB", (30, 40))
    calls = []

    def explainer(f_img, l_img, *, finding, target_class, view, model_version):
        calls.append((f_img.size, l_img.size if l_img else None, finding, target_class, view))
        return {
            "status": "success",
            "schema_version": "1.0",
            "finding": finding,
            "target_class": target_class,
            "predicted_class": "positive",
            "method": "grad_cam",
            "view": view,
            "score": 0.9,
            "class_margin": 2.4,
            "heatmap_png_base64": render_heatmap_png_base64(np.ones((30, 40), dtype=np.float32)),
            "width": 40,
            "height": 30,
            "model_version": model_version,
            "xai_version": "1.0",
        }

    service = LiveInference(
        lambda img: "frontal" if img is frontal else "lateral",
        lambda *_: (_sample_probs(), "Pleural effusion is present."),
        "merit-v1",
        explain=explainer,
    )

    with pytest.raises(GuardrailError, match="invalid_finding"):
        service.explain(frontal, finding="Not A Finding", target_class="positive", view="frontal")
    with pytest.raises(GuardrailError, match="invalid_target_class"):
        service.explain(frontal, finding="Pleural Effusion", target_class="present", view="frontal")
    with pytest.raises(GuardrailError, match="invalid_view"):
        service.explain(frontal, finding="Pleural Effusion", target_class="positive", view="oblique")
    with pytest.raises(GuardrailError, match="lateral_required"):
        service.explain(frontal, None, finding="Pleural Effusion", target_class="positive", view="lateral")

    res = service.explain(
        frontal,
        lateral,
        finding="Pleural Effusion",
        target_class="uncertain",
        view="lateral",
    )
    assert res["status"] == "success"
    assert res["finding"] == "Pleural Effusion"
    assert res["target_class"] == "uncertain"
    assert res["view"] == "lateral"
    assert res["model_version"] == "merit-v1"
    assert calls == [((40, 30), (30, 40), "Pleural Effusion", "uncertain", "lateral")]


def test_gpu_server_explain_enforces_auth_consent_rotation_and_validation():
    class Model:
        def explain(self, frontal, lateral, *, finding, target_class, view):
            assert frontal.size == (20, 40)  # rotated 90 deg from 40x20
            return {
                "status": "success",
                "schema_version": "1.0",
                "finding": finding,
                "target_class": target_class,
                "predicted_class": "positive",
                "method": "grad_cam",
                "view": view,
                "score": 0.88,
                "class_margin": 1.9,
                "heatmap_png_base64": render_heatmap_png_base64(
                    np.full((40, 20), 0.5, dtype=np.float32)
                ),
                "width": 20,
                "height": 40,
                "model_version": "test-v1",
                "xai_version": "1.0",
            }

    files = {"file": ("x.png", _png_bytes((40, 20)), "image/png")}
    data = {
        "file_rotation": "90",
        "finding": "Pleural Effusion",
        "target_class": "positive",
        "view": "frontal",
    }
    with TestClient(
        create_app("fixture-token", Model, lambda: {}, require_review_consent=True)
    ) as client:
        _wait_ready(client)
        # Auth required
        assert client.post("/explain", files=files, data=data).status_code == 401
        # Consent required
        no_consent = client.post("/explain", headers=AUTH, files=files, data=data)
        assert no_consent.status_code == 422
        assert no_consent.json() == {"error": "external_review_consent_required"}
        # Valid request succeeds
        ok = client.post(
            "/explain",
            headers={**AUTH, "X-External-Review-Consent": "1"},
            files=files,
            data=data,
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "success"
        assert body["finding"] == "Pleural Effusion"
        assert body["width"] == 20 and body["height"] == 40
