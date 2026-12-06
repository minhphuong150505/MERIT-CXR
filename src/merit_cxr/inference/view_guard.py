"""CPU chest-X-ray view classifier used before the report pipeline."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageOps

from .guard_release import file_sha256, read_release_report

VIEWS = ("frontal", "lateral", "other")
SCHEMA_VERSION = 2


def decide(scores, thresholds) -> str:
    index = max(range(len(VIEWS)), key=scores.__getitem__)
    view = VIEWS[index]
    if view in thresholds and math.isfinite(scores[index]) and scores[index] >= thresholds[view]:
        return view
    return "other"


def choose_thresholds(scores, labels) -> dict[str, float]:
    """Choose the lowest threshold above all validation false accepts, with a 0.9 floor."""
    outcomes = list(zip(scores, labels, strict=True))
    if {label for _, label in outcomes} != set(VIEWS):
        raise ValueError("Validation must include frontal, lateral and out-of-scope examples")
    thresholds = {}
    for index, view in enumerate(VIEWS[:2]):
        wrong = [row[index] for row, label in outcomes if label != view and max(row) == row[index]]
        thresholds[view] = max(0.9, math.nextafter(max(wrong, default=0), math.inf))
    return thresholds


def view_tensor(image: Image.Image):
    from torchvision.transforms.functional import normalize, to_tensor

    padded = ImageOps.pad(image.convert("RGB"), (224, 224), Image.Resampling.BILINEAR)
    return normalize(to_tensor(padded), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_classifier(weights=None):
    from torch.nn import Linear
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = Linear(model.classifier[-1].in_features, len(VIEWS))
    return model


def load_view_guard(path: Path):
    report = read_release_report(
        path.with_name("validation-report.json"),
        schema_version=SCHEMA_VERSION,
        fingerprints={"view-guard.pt": file_sha256(path)},
    )
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != VIEWS:
        raise ValueError("Unexpected view guard class order")
    thresholds = checkpoint["thresholds"]
    if thresholds != report.get("thresholds"):
        raise ValueError("View guard holdout thresholds changed")
    if set(thresholds) != set(VIEWS[:2]) or any(not 0 < value <= 1 for value in thresholds.values()):
        raise ValueError("View guard has missing or invalid validation thresholds")
    model = build_classifier().eval()
    model.load_state_dict(checkpoint["model"])

    @torch.inference_mode()
    def classify(image):
        scores = model(view_tensor(image).unsqueeze(0)).softmax(-1)[0].tolist()
        return decide(scores, thresholds)

    return classify
