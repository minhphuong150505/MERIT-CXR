import base64
import json
from io import BytesIO

import httpx
import pytest
from PIL import Image

from merit_cxr.inference.live import GuardrailError


def response(view, orientation, finish="stop"):
    return httpx.Response(200, json={"model": "claude-sonnet-5-5", "choices": [{"finish_reason": finish,
        "message": {"content": json.dumps({"view": view, "orientation": orientation})}}]})


def test_sonnet_receives_sanitized_pixels_and_accepts_only_the_requested_view():
    from merit_cxr.inference.sonnet_review import SonnetReviewer

    original = Image.new("RGB", (1600, 800))
    original.info["exif"] = b"do not forward this metadata"

    def gateway(request):
        assert request.url == "https://fixture.example/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-token"
        data = json.loads(request.content)
        assert data["model"] == "claude-sonnet-5-5"
        assert data["max_tokens"] >= 1024
        encoded = data["messages"][1]["content"][1]["image_url"]["url"]
        prefix, jpeg = encoded.split(",", 1)
        assert prefix == "data:image/jpeg;base64"
        with Image.open(BytesIO(base64.b64decode(jpeg))) as image:
            assert image.size == (1152, 576)
            assert not image.getexif()
        return response("FRONTAL", "UPRIGHT")

    reviewer = SonnetReviewer("https://fixture.example", "fixture-token", transport=httpx.MockTransport(gateway))
    reviewer(original, "frontal")
    with pytest.raises(GuardrailError, match="invalid_lateral_view"):
        reviewer(original, "lateral")


@pytest.mark.parametrize(("answer", "error"), [
    (response("OBLIQUE", "UPRIGHT"), "invalid_frontal_view"),
    (response("FRONTAL", "UPRIGHT", finish="length"), "input_review_unavailable"),
    (response("FRONTAL", "ROTATED"), "invalid_frontal_orientation"),
    (response("FRONTAL", "UNCERTAIN"), "invalid_frontal_orientation"),
    (response("FRONTAL", "invented"), "input_review_unavailable"),
    (httpx.Response(200, text="unstructured"), "input_review_unavailable"),
    (httpx.Response(429), "input_review_unavailable"),
    (httpx.Response(302, headers={"location": "https://not-the-configured-gateway.example"}),
     "input_review_unavailable"),
])
def test_sonnet_veto_and_gateway_failures_close_the_gate(answer, error):
    from merit_cxr.inference.sonnet_review import SonnetReviewer

    def gateway(request):
        assert request.url.host == "fixture.example"
        return answer

    reviewer = SonnetReviewer("https://fixture.example", "fixture-token", transport=httpx.MockTransport(gateway))
    with pytest.raises(GuardrailError, match=error):
        reviewer(Image.new("RGB", (10, 20)), "frontal")
