"""Calibrate a MobileNet orientation guard on a private, grouped manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from merit_cxr.inference.guard_release import (
    POSITIVE_VIEWS,
    file_sha256,
    passes_holdout,
    summarize_holdout,
)
from merit_cxr.inference.live import MAX_BYTES, GuardrailError, decode_image
from merit_cxr.inference.orientation_guard import (
    ORIENTATION_VIEWS,
    SCHEMA_VERSION,
    choose_orientation_margin,
    load_orientation_scorer,
    rotation_margins,
)
from merit_cxr.training.view_guard import read_manifest


def summarize_orientations(rows, margin: float) -> dict:
    return summarize_holdout(
        (view if angle == 0 else "ROTATED", group, "upright" if angle == 0 else "other",
         "upright" if value > margin else "other")
        for view, group, margins in rows for angle, value in enumerate(margins)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    data = read_manifest(args.manifest, required_splits=("val", "test"), required_views=POSITIVE_VIEWS)
    fingerprint = file_sha256(args.checkpoint)
    score = load_orientation_scorer(args.checkpoint)

    def score_split(split):
        for index, example in enumerate(data[split], start=1):
            if example.label == "other":
                continue
            content_type = "image/png" if example.path.suffix.lower() == ".png" else "image/jpeg"
            try:
                with example.path.open("rb") as handle:
                    image = decode_image(handle.read(MAX_BYTES + 1), content_type)
            except (OSError, GuardrailError):
                raise ValueError(f"Invalid image {index} in the {split} split") from None
            yield example.view, example.group, rotation_margins(image, score)

    validation = list(score_split("val"))
    margin = choose_orientation_margin(values for _, _, values in validation)
    holdout = summarize_orientations(score_split("test"), margin)
    passed = passes_holdout(holdout, views=ORIENTATION_VIEWS)
    with args.report.open("x") as report:
        json.dump({
            "schema_version": SCHEMA_VERSION,
            "artifact_sha256": {"view-guard.pt": fingerprint},
            "orientation_margin": margin,
            "validation": summarize_orientations(validation, margin),
            "holdout": holdout,
            "passed": passed,
        }, report, indent=2)
        report.write("\n")
    print(f"Orientation guard holdout result: {'passed' if passed else 'failed'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
