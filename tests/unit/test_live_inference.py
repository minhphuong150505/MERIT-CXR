from io import BytesIO

import pytest
from PIL import Image

from merit_cxr.inference.live import GuardrailError, LiveInference, decode_image
from merit_cxr.schemas import CHEXPERT_FINDINGS


def test_decode_applies_exif_rotation_without_stretching():
    image = Image.new("RGB", (40, 20))
    exif = image.getexif()
    exif[274] = 6
    data = BytesIO()
    image.save(data, format="JPEG", exif=exif)
    assert decode_image(data.getvalue(), "image/jpeg").size == (20, 40)


def test_decode_rejects_forged_jpeg():
    with pytest.raises(GuardrailError, match="invalid_image"):
        decode_image(b"\xff\xd8\xffbroken", "image/jpeg")


@pytest.mark.parametrize("view", ["frontal", "other", "unknown"])
def test_wrong_second_view_stops_before_model(view):
    image = Image.new("RGB", (10, 20))
    votes = iter(["frontal", view])

    def predict(*args):
        pytest.fail("Inference must not run for a wrong lateral view")

    service = LiveInference(lambda _: next(votes), predict, "synthetic")
    with pytest.raises(GuardrailError, match="invalid_lateral_view"):
        service.analyze(image, image.copy())


def test_finding_schema_and_report_guardrail():
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    probabilities["No Finding"] = {"negative": 0.98, "positive": 0.01, "uncertain": 0.01}
    passed = LiveInference(lambda _: "frontal", lambda *_: (probabilities, "Pleural effusion is present."), "v1")
    result = passed.analyze(image)
    assert len(result["findings"]) == 14
    assert result["report_findings"] == "Pleural effusion is present."
    refused = LiveInference(lambda _: "frontal", lambda *_: (probabilities, "Unrecognized free text."), "v1")
    with pytest.raises(GuardrailError, match="report_rejected"):
        refused.analyze(image)
