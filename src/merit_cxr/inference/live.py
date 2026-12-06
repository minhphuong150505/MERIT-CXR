"""Single-request image and report guardrails, independent of CUDA."""

from __future__ import annotations

import math
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from merit_cxr.safety.pipeline import SafetyPipeline
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
IMAGE_TYPES = {"image/png": "PNG", "image/jpeg": "JPEG"}


class GuardrailError(ValueError):
    """A stable error code safe to return to uploaders."""


def _window_high_bit_png(image: Image.Image) -> Image.Image:
    pixels = np.array(image, dtype=np.float32)
    low, high = np.percentile(pixels, (0.5, 99.5))
    if low == high:
        low, high = float(pixels.min()), float(pixels.max())
    if low == high:
        return Image.new("L", image.size)
    pixels -= low
    pixels *= 255 / (high - low)
    np.clip(pixels, 0, 255, out=pixels)
    return Image.fromarray(pixels.astype(np.uint8))


def decode_image(data: bytes, content_type: str, rotation: int = 0) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise GuardrailError("file_too_large")
    expected = IMAGE_TYPES.get(content_type)
    if expected is None:
        raise GuardrailError("unsupported_type")
    if rotation not in (0, 90, 180, 270):
        raise GuardrailError("invalid_rotation")
    try:
        with Image.open(BytesIO(data), formats=list(IMAGE_TYPES.values())) as image:
            if image.format != expected or getattr(image, "n_frames", 1) != 1:
                raise GuardrailError("invalid_image")
            if image.width * image.height > MAX_PIXELS:
                raise GuardrailError("file_too_large")
            if image.getexif().get(274) in (2, 4, 5, 7):
                raise GuardrailError("invalid_orientation")
            image.load()
            upright = ImageOps.exif_transpose(image)
            if rotation:
                upright = upright.rotate(-rotation, expand=True)
            if expected == "PNG" and (upright.mode == "I" or upright.mode.startswith("I;16")):
                upright = _window_high_bit_png(upright)
            clean = upright.convert("RGB")
            clean.info.clear()
            return clean
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise GuardrailError("invalid_image") from exc


class LiveInference:
    """Check the views and orientation before invoking the report pipeline."""

    def __init__(
        self, classify_view, predict, model_version: str, min_coverage: float = 0.75, *,
        is_upright=None, review_image=None,
    ):
        self.classify_view = classify_view
        self.predict = predict
        self.model_version = model_version
        self.min_coverage = min_coverage
        self.is_upright = is_upright
        self.review_image = review_image
        self.safety = SafetyPipeline()

    def analyze(self, frontal: Image.Image, lateral: Image.Image | None = None) -> dict:
        if self.classify_view(frontal) != "frontal":
            raise GuardrailError("invalid_frontal_view")
        if lateral is not None and self.classify_view(lateral) != "lateral":
            raise GuardrailError("invalid_lateral_view")
        if self.is_upright is not None:
            if not self.is_upright(frontal):
                raise GuardrailError("invalid_frontal_orientation")
            if lateral is not None and not self.is_upright(lateral):
                raise GuardrailError("invalid_lateral_orientation")
        if self.review_image is not None:
            self.review_image(frontal, "frontal")
            if lateral is not None:
                self.review_image(lateral, "lateral")

        probabilities, draft = self.predict(frontal, lateral)
        findings = []
        if set(probabilities) != set(CHEXPERT_FINDINGS):
            raise GuardrailError("report_rejected")
        for name in CHEXPERT_FINDINGS:
            values = probabilities[name]
            if set(values) != set(CLASS_NAMES) or any(
                not math.isfinite(score) or not 0 <= score <= 1 for score in values.values()
            ) or not math.isclose(sum(values.values()), 1.0, abs_tol=0.001):
                raise GuardrailError("report_rejected")
            label = max(CLASS_NAMES, key=values.__getitem__)
            findings.append({"name": name, "label": label, "score": values[label]})

        if not isinstance(draft, str) or not draft.strip():
            raise GuardrailError("report_rejected")
        report = self.safety.run(draft, classifier_probabilities=probabilities)
        if (
            report.outcome.abstained or report.outcome.requires_review
            or report.parse_coverage < self.min_coverage or not report.final_report.strip()
        ):
            raise GuardrailError("report_rejected")
        return {
            "findings": findings,
            "report_findings": report.final_report,
            "illustrative": False,
            "model_version": self.model_version,
        }
