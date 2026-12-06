from io import BytesIO

import numpy as np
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


def test_decode_preserves_the_contrast_of_high_bit_depth_png_after_rotation():
    pixels = np.tile(np.linspace(1500, 12000, 21, dtype=np.uint16), (10, 1))
    png = BytesIO()
    Image.fromarray(pixels).save(png, format="PNG")

    image = decode_image(png.getvalue(), "image/png", 90)
    assert image.size == (10, 21)
    values = np.asarray(image)[:, 0, 0].tolist()
    assert values[0] < 10 and values[-1] > 245
    assert len(set(values)) == 21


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


def test_multiple_claims_in_one_sentence_do_not_inflate_report_coverage():
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    draft = "Pleural effusion, pneumothorax and pulmonary edema are present. Unrecognized free text."
    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, draft), "synthetic")

    audit = service.safety.run(draft, classifier_probabilities=probabilities)
    assert len(audit.outcome.claims) >= 3
    assert not audit.outcome.requires_review
    assert audit.parse_coverage == 0.5
    with pytest.raises(GuardrailError, match="report_rejected"):
        service.analyze(image)


@pytest.mark.parametrize("uncertain", [False, True])
def test_report_with_mixed_polarity_for_the_same_finding_is_rejected(uncertain):
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.98, "positive": 0.01, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    if uncertain:
        probabilities["Pleural Effusion"] = {"negative": 0.33, "positive": 0.33, "uncertain": 0.34}
    draft = "No pleural effusion, but a small right pleural effusion is present."
    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, draft), "synthetic")
    with pytest.raises(GuardrailError, match="report_rejected"):
        service.analyze(image)
