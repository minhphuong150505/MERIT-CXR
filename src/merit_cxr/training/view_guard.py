"""Train MobileNetV3-Small on a private, pre-split and source-grouped manifest."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from merit_cxr.inference.live import decode_image
from merit_cxr.inference.view_guard import (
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


def read_manifest(path: Path, required_splits=("train", "val", "test")) -> dict[str, list[Example]]:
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
        required = {"AP", "PA", "OBLIQUE", "NON_CXR", "OTHER_RADIOGRAPH"}
        views = {record.view for record in splits[split]}
        if not required <= views or not views.intersection({"LL", "LATERAL"}):
            raise ValueError("Each split needs AP/PA, lateral, oblique, non-CXR and other radiographs")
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
            group = record.view if rotation == 0 else f"ROTATED_{record.view}"
            return load_sample(record, rotation), VIEWS.index(label), group

    def batches(split, *, shuffle=False):
        return DataLoader(Samples(splits[split]), batch_size=args.batch_size, shuffle=shuffle)

    model = build_classifier(MobileNet_V3_Small_Weights.DEFAULT).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(args.epochs):
        for images, labels, _group in batches("train", shuffle=True):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()

    @torch.inference_mode()
    def evaluate(split):
        model.eval()
        predictions, labels, groups = [], [], []
        for images, expected, group in batches(split):
            predictions.extend(model(images.to(args.device)).softmax(-1).cpu().tolist())
            labels.extend(VIEWS[index] for index in expected.tolist())
            groups.extend(group)
        return predictions, labels, groups

    scores, labels, _ = evaluate("val")
    thresholds = choose_thresholds(scores, labels)
    if any(
        not any(label == category and decide(score, thresholds) == category
                for score, label in zip(scores, labels, strict=True))
        for category in VIEWS[:2]
    ):
        raise ValueError("Validation threshold rejects every example in at least one eligible view")
    audit = defaultdict(Counter)
    for score, label, group in zip(*evaluate("test"), strict=True):
        accepted = decide(score, thresholds)
        audit[group]["total"] += 1
        audit[group]["false_accept"] += int(accepted != "other" and accepted != label)
        audit[group]["false_reject"] += int(label != "other" and accepted == "other")

    args.output.mkdir(parents=True)
    (args.output / "validation-report.json").write_text(json.dumps({
        "thresholds": thresholds, "holdout_by_view": audit,
    }, indent=2) + "\n")
    torch.save({"classes": list(VIEWS), "thresholds": thresholds, "model": model.cpu().state_dict()},
               args.output / "view-guard.pt")
    print("View guard checkpoint and aggregate validation report written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
