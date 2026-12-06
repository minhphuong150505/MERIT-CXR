"""Train MobileNetV3-Small on a private, pre-split and source-grouped manifest."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from merit_cxr.inference.guard_release import (
    HOLDOUT_VIEWS,
    file_sha256,
    passes_holdout,
    summarize_holdout,
)
from merit_cxr.inference.live import decode_image
from merit_cxr.inference.view_guard import (
    SCHEMA_VERSION,
    VIEWS,
    build_classifier,
    choose_thresholds,
    decide,
    view_tensor,
)

VIEW_LABELS = {
    "AP": "frontal", "PA": "frontal", "LL": "lateral", "LATERAL": "lateral",
    "OBLIQUE": "other", "NON_CXR": "other", "OTHER_RADIOGRAPH": "other",
}


@dataclass(frozen=True)
class Example:
    path: Path
    view: str
    label: str
    group: str


def read_manifest(
    path: Path, required_splits=("train", "val", "test"), *, required_views=HOLDOUT_VIEWS,
) -> dict[str, list[Example]]:
    splits = defaultdict(list)
    groups, files = {}, set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            split, group, view = row["split"], row["group"].strip(), row["view"].upper()
            if not group or split not in {"train", "val", "test"} or view not in VIEW_LABELS:
                raise ValueError("Invalid view, split or group in guard manifest")
            if groups.setdefault(group, split) != split:
                raise ValueError("A source or patient group crosses splits")
            image = (path.parent / row["path"]).resolve()
            if image in files:
                raise ValueError("An image path is duplicated in the guard manifest")
            files.add(image)
            splits[split].append(Example(image, view, VIEW_LABELS[view], group))
    for split in required_splits:
        views = {"LATERAL" if record.view == "LL" else record.view for record in splits[split]}
        if missing := required_views - views:
            raise ValueError(f"Guard manifest {split} split lacks required views: {', '.join(sorted(missing))}")
    return dict(splits)


def load_sample(record: Example, rotation: int):
    content_type = "image/png" if record.path.suffix.lower() == ".png" else "image/jpeg"
    with record.path.open("rb") as handle:
        data = handle.read(10 * 1024 * 1024 + 1)
    return view_tensor(decode_image(data, content_type, rotation))


def main() -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import MobileNet_V3_Small_Weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Use a new output directory and a positive number of epochs")
    splits = read_manifest(args.manifest)
    torch.manual_seed(16)

    class Samples(Dataset):
        def __init__(self, examples):
            self.rows = [(record, angle) for record in examples
                         for angle in ((0,) if record.label == "other" else (0, 90, 180, 270))]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            record, rotation = self.rows[index]
            label = record.label if rotation == 0 else "other"
            view = record.view if rotation == 0 else f"ROTATED_{record.view}"
            return load_sample(record, rotation), VIEWS.index(label), view, record.group

    def batches(split, *, shuffle=False):
        return DataLoader(Samples(splits[split]), batch_size=args.batch_size, shuffle=shuffle)

    model = build_classifier(MobileNet_V3_Small_Weights.DEFAULT).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(args.epochs):
        for images, labels, _views, _groups in batches("train", shuffle=True):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()

    @torch.inference_mode()
    def evaluate(split):
        model.eval()
        predictions, labels, views, groups = [], [], [], []
        for images, expected, batch_views, batch_groups in batches(split):
            predictions.extend(model(images.to(args.device)).softmax(-1).cpu().tolist())
            labels.extend(VIEWS[index] for index in expected.tolist())
            views.extend(batch_views)
            groups.extend(batch_groups)
        return predictions, labels, views, groups

    scores, labels, _, _ = evaluate("val")
    thresholds = choose_thresholds(scores, labels)
    if any(
        not any(label == category and decide(score, thresholds) == category
                for score, label in zip(scores, labels, strict=True))
        for category in VIEWS[:2]
    ):
        raise ValueError("Validation threshold rejects every example in at least one eligible view")
    holdout = summarize_holdout(
        (view, group, label, decide(score, thresholds))
        for score, label, view, group in zip(*evaluate("test"), strict=True)
    )

    args.output.mkdir(parents=True)
    checkpoint = args.output / "view-guard.pt"
    torch.save({"classes": list(VIEWS), "thresholds": thresholds, "model": model.cpu().state_dict()}, checkpoint)
    passed = passes_holdout(holdout)
    (args.output / "validation-report.json").write_text(json.dumps({
        "schema_version": SCHEMA_VERSION, "artifact_sha256": {"view-guard.pt": file_sha256(checkpoint)},
        "thresholds": thresholds, "holdout": holdout, "passed": passed,
    }, indent=2) + "\n")
    print(f"View guard holdout result: {'passed' if passed else 'failed'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
