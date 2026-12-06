"""Score a private labeled manifest with frozen models and calibrate on validation only."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from merit_cxr.inference.guard_release import passes_holdout
from merit_cxr.inference.live import MAX_BYTES, GuardrailError, decode_image
from merit_cxr.inference.pretrained_view_guard import (
    SCHEMA_VERSION,
    GuardScores,
    Thresholds,
    artifact_sha256,
    load_biomedclip_scorer,
    load_cxr_view_scorer,
)
from merit_cxr.training.view_guard import Example, read_manifest


@dataclass(frozen=True)
class ScoreRow:
    example: Example
    scores: GuardScores


def _group_rows(rows: list[ScoreRow]) -> dict[str, list[ScoreRow]]:
    by_view = defaultdict(list)
    for row in rows:
        view = "LATERAL" if row.example.view == "LL" else row.example.view
        by_view[view].append(row)
    return by_view


def calibrate(rows: list[ScoreRow]) -> Thresholds:
    by_view = _group_rows(rows)
    positive = [view for view, entries in by_view.items() if entries[0].example.label != "other"]
    grid = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99)
    best: tuple[float, float] | None = None
    selected = None
    for supported in grid:
        for projection in grid[1:]:
            thresholds = Thresholds(supported, projection)
            coverage = {}
            for view, entries in by_view.items():
                wrong_sources, correct = set(), 0
                for row in entries:
                    prediction = row.scores.decide(thresholds)
                    if prediction != row.example.label and prediction != "other":
                        wrong_sources.add(row.example.group)
                    correct += prediction == row.example.label and prediction != "other"
                if len(wrong_sources) > 0.01 * len({row.example.group for row in entries}):
                    break
                coverage[view] = correct / len(entries)
            if len(coverage) == len(by_view):
                values = [coverage[view] for view in positive]
                key = (min(values), sum(values) / len(values))
                if best is None or key > best:
                    selected, best = thresholds, key
    if selected is None or best[0] == 0:
        raise ValueError("No candidate meets the validation false-accept limit with coverage for every supported view")
    return selected


def summarize(rows: list[ScoreRow], thresholds: Thresholds) -> dict:
    from scipy.stats import beta

    results = {}
    for view, entries in _group_rows(rows).items():
        wrong_sources, missed_sources, seen_sources = set(), set(), set()
        wrong, missed = 0, 0
        for row in entries:
            predicted = row.scores.decide(thresholds)
            group = row.example.group
            seen_sources.add(group)
            if predicted != "other" and predicted != row.example.label:
                wrong += 1
                wrong_sources.add(group)
            if row.example.label != "other" and predicted != row.example.label:
                missed += 1
                missed_sources.add(group)
        size, count = len(seen_sources), len(wrong_sources)
        results[view] = {
            "images": len(entries),
            "source_groups": size,
            "wrong_accept_sources": count,
            "missed_sources": len(missed_sources),
            "false_accept": wrong,
            "false_reject": missed,
            "wrong_accept_upper_95": float(beta.ppf(0.95, count + 1, size - count)) if count < size else 1.0,
            "missed_source_rate": len(missed_sources) / size,
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    data = read_manifest(args.manifest, required_splits=("val", "test"))
    biomed, cxr = args.assets / "biomedclip", args.assets / "CXR_View_Predictor.pth"
    fingerprints = artifact_sha256(biomed, cxr)
    score_supported, score_projection = load_biomedclip_scorer(biomed), load_cxr_view_scorer(cxr)

    def score_split(split):
        rows = []
        for index, example in enumerate(data[split], start=1):
            content_type = "image/png" if example.path.suffix.lower() == ".png" else "image/jpeg"
            try:
                with example.path.open("rb") as source:
                    image = decode_image(source.read(MAX_BYTES + 1), content_type)
            except (OSError, GuardrailError):
                raise ValueError(f"Invalid image {index} in the {split} split") from None
            rows.append(ScoreRow(example, GuardScores(score_supported(image), score_projection(image))))
        return rows

    validation = score_split("val")
    selected = calibrate(validation)
    holdout = summarize(score_split("test"), selected)
    passed = passes_holdout(holdout)
    args.report.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "artifact_sha256": fingerprints,
        "thresholds": asdict(selected),
        "validation": summarize(validation, selected),
        "holdout": holdout,
        "passed": passed,
    }, indent=2) + "\n")
    print(f"Pretrained guard holdout result: {'passed' if passed else 'failed'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
