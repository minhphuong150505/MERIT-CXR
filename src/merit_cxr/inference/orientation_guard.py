"""Check the upright orientation of an already decoded chest X-ray."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from .guard_release import POSITIVE_VIEWS, file_sha256, read_release_report
from .view_guard import VIEWS, build_classifier, view_tensor

ORIENTATION_VIEWS = POSITIVE_VIEWS | {"ROTATED"}
SCHEMA_VERSION = 1
MIN_MARGIN = 0.25


def rotation_margins(image: Image.Image, score) -> tuple[float, ...]:
    """Compare each clockwise orientation against its strongest alternative."""
    images = (image, image.transpose(Image.Transpose.ROTATE_270),
              image.transpose(Image.Transpose.ROTATE_180), image.transpose(Image.Transpose.ROTATE_90))
    scores = tuple(score(images))
    if len(scores) != len(images) or any(not math.isfinite(value) for value in scores):
        return (-math.inf,) * len(images)
    return tuple(value - max(scores[:index] + scores[index + 1:]) for index, value in enumerate(scores))


def choose_orientation_margin(validation_margins) -> float:
    """Choose a margin that rejects all wrong rotations on validation."""
    return max(MIN_MARGIN, max((max(margins[1:]) for margins in validation_margins), default=MIN_MARGIN))


def load_orientation_scorer(checkpoint_path: Path):
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != VIEWS:
        raise ValueError("Unexpected orientation guard class order")
    model = build_classifier().eval()
    model.load_state_dict(checkpoint["model"])

    @torch.inference_mode()
    def score(images):
        logits = model(torch.stack([view_tensor(image) for image in images]))
        # Compare the strongest in-scope class against the out-of-scope class.
        return (logits[:, :2].amax(dim=1) - logits[:, 2]).tolist()

    return score


def load_orientation_guard(checkpoint_path: Path, report_path: Path):
    report = read_release_report(
        report_path, schema_version=SCHEMA_VERSION,
        fingerprints={"view-guard.pt": file_sha256(checkpoint_path)}, views=ORIENTATION_VIEWS,
    )
    margin = report.get("orientation_margin")
    if type(margin) not in (int, float) or not math.isfinite(margin) or margin < MIN_MARGIN:
        raise ValueError("Invalid orientation margin in holdout report")
    score = load_orientation_scorer(checkpoint_path)
    return lambda image: rotation_margins(image, score)[0] > margin
