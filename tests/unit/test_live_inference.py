from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from merit_cxr.inference.live import GuardrailError, LiveInference, decode_image
from merit_cxr.safety.pipeline import SafetyPipeline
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


@pytest.mark.parametrize(("expected", "checks"), [
    ("invalid_frontal_orientation", [False]),
    ("invalid_lateral_orientation", [True, False]),
])
def test_upright_guard_rejects_the_correct_slot_before_prediction(expected, checks):
    image = Image.new("RGB", (10, 20))
    views = iter(["frontal", "lateral"])
    orientations = iter(checks)

    def predict(*args):
        pytest.fail("Prediction must not run if image orientation is unconfirmed")

    service = LiveInference(lambda _: next(views), predict, "synthetic", is_upright=lambda _: next(orientations))
    with pytest.raises(GuardrailError, match=expected):
        service.analyze(image, image.copy())


def test_rotation_correction_reaches_both_guards_without_mirroring():
    raw = Image.new("RGB", (15, 10))
    raw.putpixel((0, 9), (255, 0, 0))
    buf = BytesIO()
    raw.save(buf, format="PNG")
    corrected = decode_image(buf.getvalue(), "image/png", 90)
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    probabilities["No Finding"] = {"negative": 0.98, "positive": 0.01, "uncertain": 0.01}

    def upright(image):
        return image.size == (10, 15) and image.getpixel((0, 0)) == (255, 0, 0)

    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, "Pleural effusion is present."),
                            "synthetic", is_upright=upright)
    assert service.analyze(corrected)["report_findings"] == "Pleural effusion is present."


@pytest.mark.parametrize("draft", ["Unrecognized free text.", "Pleural effusion is present."])
def test_live_returns_draft_and_fourteen_findings(draft):
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, draft), "v1")
    result = service.analyze(image)
    assert len(result["findings"]) == 14
    assert result["report_findings"] == draft


@pytest.mark.parametrize(("valid_scores", "draft"), [(True, " "), (False, "A model draft.")])
def test_live_rejects_an_incomplete_model_response(valid_scores, draft):
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS} if valid_scores else {}
    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, draft), "v1")
    with pytest.raises(GuardrailError, match="report_rejected"):
        service.analyze(image)


def test_local_checks_reject_the_pair_before_either_image_leaves_the_machine():
    image = Image.new("RGB", (10, 20))
    service = LiveInference(lambda _: "frontal", lambda *_: pytest.fail("report ran"), "test",
                            review_image=lambda *_: pytest.fail("local rejection sent an image externally"))
    with pytest.raises(GuardrailError, match="invalid_lateral_view"):
        service.analyze(image, image.copy())


def test_external_veto_can_reject_lateral_after_local_approval():
    frontal = Image.new("RGB", (14, 20))
    lateral = Image.new("RGB", (10, 20))
    reviewed = []

    def review(image, slot):
        reviewed.append((image.size, slot))
        if slot == "lateral":
            raise GuardrailError("invalid_lateral_view")

    service = LiveInference(lambda image: "frontal" if image is frontal else "lateral",
                            lambda *_: pytest.fail("report ran"), "test", review_image=review)
    with pytest.raises(GuardrailError, match="invalid_lateral_view"):
        service.analyze(frontal, lateral)
    assert reviewed == [((14, 20), "frontal"), ((10, 20), "lateral")]


def test_multiple_claims_in_one_sentence_do_not_inflate_report_coverage():
    probabilities = {finding: {"negative": 0.01, "positive": 0.98, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    draft = "Pleural effusion, pneumothorax and pulmonary edema are present. Unrecognized free text."
    audit = SafetyPipeline().run(draft, classifier_probabilities=probabilities)
    assert len(audit.outcome.claims) >= 3
    assert not audit.outcome.requires_review
    assert audit.parse_coverage == 0.5


@pytest.mark.parametrize("uncertain", [False, True])
def test_live_returns_draft_without_reconciling_conflicting_claims(uncertain):
    image = Image.new("RGB", (10, 20))
    probabilities = {finding: {"negative": 0.98, "positive": 0.01, "uncertain": 0.01}
                     for finding in CHEXPERT_FINDINGS}
    if uncertain:
        probabilities["Pleural Effusion"] = {"negative": 0.33, "positive": 0.33, "uncertain": 0.34}
    draft = "No pleural effusion, but a small right pleural effusion is present."
    service = LiveInference(lambda _: "frontal", lambda *_: (probabilities, draft), "synthetic")
    assert service.analyze(image)["report_findings"] == draft
    assert SafetyPipeline().run(draft, classifier_probabilities=probabilities).outcome.requires_review
