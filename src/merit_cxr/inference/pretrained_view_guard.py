"""CPU-only BiomedCLIP gate followed by the three-output CXR-View classifier."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# Changes to preprocessing, prompts, or score semantics require a new calibration schema.
SCHEMA_VERSION = 1
PROMPTS = (
    ("a chest x-ray", "a chest radiograph of the thorax, showing lungs and ribs"),
    ("a hand x-ray", "a musculoskeletal radiograph of a limb or spine"),
    ("a blank image", "an everyday photograph", "a screenshot", "a drawing or diagram"),
    ("a CT scan", "an MRI scan", "an ultrasound"),
)


@dataclass(frozen=True)
class Thresholds:
    supported: float
    projection: float

    def __post_init__(self):
        if not (0.5 <= self.supported <= 1 and 0.5 < self.projection <= 1):
            raise ValueError("Invalid pretrained view-guard thresholds")


@dataclass(frozen=True)
class GuardScores:
    supported: float
    projection: tuple[float, float, float]

    def decide(self, thresholds: Thresholds) -> str:
        if not thresholds.supported <= self.supported <= 1:
            return "other"
        ap, lateral, pa = self.projection
        if not all(0 <= score <= 1 for score in self.projection) or not math.isclose(
            ap + lateral + pa, 1.0, abs_tol=1e-5
        ):
            return "other"
        if lateral >= thresholds.projection:
            return "lateral"
        if ap + pa >= thresholds.projection:
            return "frontal"
        return "other"


class PretrainedViewGuard:
    def __init__(self, score_supported, score_projection, thresholds: Thresholds):
        self.score_supported = score_supported
        self.score_projection = score_projection
        self.thresholds = thresholds

    def __call__(self, image: Image.Image) -> str:
        supported = self.score_supported(image)
        if not self.thresholds.supported <= supported <= 1:
            return "other"
        return GuardScores(supported, self.score_projection(image)).decide(self.thresholds)


def artifact_sha256(biomed: Path, cxr_weights: Path) -> dict[str, str]:
    paths = {
        name: biomed / name for name in (
            "open_clip_pytorch_model.bin", "open_clip_config.json", "text/config.json",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
        )
    }
    paths["CXR_View_Predictor.pth"] = cxr_weights
    result = {}
    for name, path in paths.items():
        with path.open("rb") as artifact:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
                checksum.update(chunk)
            result[name] = checksum.hexdigest()
    return result


def read_approved_thresholds(path: Path, fingerprints: dict[str, str]) -> Thresholds:
    report = json.loads(path.read_text())
    if report["schema_version"] != SCHEMA_VERSION or report["passed"] is not True:
        raise ValueError("Pretrained view guard requires a passing holdout report")
    if report["artifact_sha256"] != fingerprints:
        raise ValueError("A calibrated pretrained artifact changed")
    return Thresholds(**report["thresholds"])


def load_biomedclip_scorer(directory: Path):
    import torch
    import torch.nn.functional as F
    from open_clip.model import CustomTextCLIP
    from open_clip.transform import image_transform
    from transformers import AutoTokenizer

    config = json.loads((directory / "open_clip_config.json").read_text())
    architecture = config["model_cfg"]
    architecture["text_cfg"]["hf_model_name"] = str(directory / "text")
    architecture["text_cfg"]["hf_model_pretrained"] = False
    model = CustomTextCLIP(**architecture).eval()
    weights = torch.load(directory / "open_clip_pytorch_model.bin", weights_only=True, map_location="cpu")
    # Transformers now generates this former persistent BERT buffer on initialization.
    position_ids = "text.transformer.embeddings.position_ids"
    if position_ids not in model.state_dict():
        weights.pop(position_ids, None)
    model.load_state_dict(weights)
    del weights
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    prepare = image_transform(224, is_train=False, **config["preprocess_cfg"])
    with torch.inference_mode():
        tokens = tokenizer(
            [text for group in PROMPTS for text in group], padding="max_length",
            max_length=256, truncation=True, return_tensors="pt",
        ).input_ids
        encoded = model.encode_text(tokens, normalize=True)
        groups = encoded.split([len(group) for group in PROMPTS])
        labels = F.normalize(torch.stack([group.mean(dim=0) for group in groups]), dim=1)

    @torch.inference_mode()
    def score(image: Image.Image) -> float:
        features = model.encode_image(prepare(image).unsqueeze(0), normalize=True)
        logits = model.logit_scale.exp() * (features @ labels.T)
        return logits.softmax(dim=-1)[0, 0].item()

    return score


def load_cxr_view_scorer(path: Path):
    import torch
    from torch import nn
    from torchvision.models import densenet121
    from torchvision.transforms import v2

    class ConcatenatePools(nn.Module):
        def forward(self, x):
            return torch.cat((nn.functional.adaptive_max_pool2d(x, 1),
                              nn.functional.adaptive_avg_pool2d(x, 1)), dim=1)

    # Rebuild the released fastai 2.5.3 architecture without loading an executable pickle.
    backbone = nn.Sequential(densenet121(weights=None).features)
    head = nn.Sequential(
        ConcatenatePools(), nn.Flatten(), nn.BatchNorm1d(2048), nn.Dropout(0.25),
        nn.Linear(2048, 512, bias=False), nn.ReLU(), nn.BatchNorm1d(512),
        nn.Dropout(0.5), nn.Linear(512, 3, bias=False),
    )
    model = nn.Sequential(backbone, head).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    transform = v2.Compose((
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ))

    @torch.inference_mode()
    def score(image: Image.Image) -> tuple[float, float, float]:
        # Match the validation center crop before resize used by fastai's Resize(320).
        width, height = image.size
        size = min(width, height)
        x, y = (width - size) // 2, (height - size) // 2
        cropped = image.convert("RGB").crop((x, y, x + size, y + size)).resize(
            (320, 320), Image.Resampling.BILINEAR
        )
        logits = model(transform(cropped).unsqueeze(0))
        ap, lateral, pa = logits.softmax(-1)[0].tolist()
        return ap, lateral, pa

    return score


def load_pretrained_view_guard(directory: Path, report: Path) -> PretrainedViewGuard:
    biomed, cxr_weights = directory / "biomedclip", directory / "CXR_View_Predictor.pth"
    thresholds = read_approved_thresholds(report, artifact_sha256(biomed, cxr_weights))
    return PretrainedViewGuard(load_biomedclip_scorer(biomed), load_cxr_view_scorer(cxr_weights), thresholds)
