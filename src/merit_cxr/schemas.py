"""Core domain schemas shared across MERIT-CXR stages.

Design constraints:
* **No torch or LAVIS imports.** Prediction serialization, Stage-1 run context,
  and canonical CheXpert label/class constants remain importable in CPU-only
  environments and preserve Stage-1 / Stage-2 isolation.
* **Three classes, never binary.** Every CheXpert abnormality uses the canonical
  3-class encoding: ``0 = negative``, ``1 = positive``, ``2 = uncertain``,
  ``-1 = missing``.
* **Privacy by default.** Study keys are salted non-reversible digests unless
  explicitly requested otherwise.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

NEGATIVE = 0
POSITIVE = 1
UNCERTAIN = 2
MISSING = -1
NUM_CLASSES = 3

#: Canonical 3-class order across training, evaluation, calibration, and cues.
CLASS_NAMES: tuple[str, ...] = ("negative", "positive", "uncertain")

#: Canonical 14 CheXpert findings order matching MIMIC-CXR / MHCAC / META-CXR.
CHEXPERT_FINDINGS: tuple[str, ...] = (
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)

#: Five common findings averaged in META-CXR Tables 5 and 7 (F1-5).
PAPER_FIVE_FINDINGS: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
)


class SchemaError(ValueError):
    """A prediction array or record does not satisfy the documented contract."""


def _digest(value: Any, salt: str) -> str:
    """Stable, non-reversible id for a record."""
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Stage1Context:
    """Immutable Stage-1 identity for a Stage-2 run or inference pass."""

    run_name: str
    config_path: Path | None = None
    checkpoint_path: Path | None = None
    thresholds: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    cutpoints: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    config_options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.run_name).strip():
            raise ValueError("run_name must not be empty")
        object.__setattr__(self, "run_name", str(self.run_name))
        if self.config_path is not None:
            object.__setattr__(self, "config_path", Path(self.config_path))
        if self.checkpoint_path is not None:
            object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        options = tuple(str(o) for o in (self.config_options or ()))
        bad = [o for o in options if "=" not in o or not o.split("=", 1)[0].strip()]
        if bad:
            raise ValueError(f"config_options must be KEY=VALUE; got {bad}")
        object.__setattr__(self, "config_options", options)
        object.__setattr__(
            self,
            "thresholds",
            MappingProxyType(
                {
                    str(name): MappingProxyType(dict(values))
                    for name, values in dict(self.thresholds).items()
                }
            ),
        )
        object.__setattr__(
            self,
            "cutpoints",
            MappingProxyType(
                {
                    str(name): (float(t1), float(t2))
                    for name, (t1, t2) in dict(self.cutpoints).items()
                }
            ),
        )

    def resolve_config_path(self, default: Path) -> Path:
        """Explicit --stage1-config wins; otherwise the caller's default."""
        return self.config_path if self.config_path is not None else Path(default)

    def resolve_checkpoint_path(self, checkpoint_root: Path) -> Path:
        """Explicit --stage1-checkpoint wins; otherwise <root>/<run>/checkpoint_best.pth."""
        if self.checkpoint_path is not None:
            return self.checkpoint_path
        return Path(checkpoint_root) / self.run_name / "checkpoint_best.pth"

    def threshold_for(self, abnormality: str) -> Mapping[str, float]:
        return self.thresholds.get(abnormality, MappingProxyType({}))

    def fingerprint_payload(self) -> dict[str, Any]:
        """JSON-safe view for cohort/eval fingerprints."""
        payload: dict[str, Any] = {
            "run_name": self.run_name,
            "config_path": str(self.config_path) if self.config_path else None,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "thresholds": {name: dict(values) for name, values in self.thresholds.items()},
        }
        if self.cutpoints:
            payload["cutpoints"] = {name: list(pair) for name, pair in self.cutpoints.items()}
        if self.config_options:
            payload["config_options"] = list(self.config_options)
        return payload


@dataclass
class ClassificationPredictions:
    """One split's worth of Stage-1 three-class predictions."""

    labels: np.ndarray
    probabilities: np.ndarray
    pathology_names: tuple[str, ...]
    sample_keys: np.ndarray
    logits: np.ndarray | None = None
    view_positions: np.ndarray | None = None
    num_views: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.labels = np.asarray(self.labels)
        self.probabilities = np.asarray(self.probabilities, dtype=np.float64)

        if self.labels.ndim != 2:
            raise SchemaError(f"labels must be [N, P]; got shape {self.labels.shape}")
        if self.probabilities.ndim != 3:
            raise SchemaError(f"probabilities must be [N, P, C]; got shape {self.probabilities.shape}")
        if self.probabilities.shape[:2] != self.labels.shape:
            raise SchemaError(
                f"probabilities[:2] must match labels: {self.probabilities.shape[:2]} vs {self.labels.shape}"
            )
        if len(self.pathology_names) != self.labels.shape[1]:
            raise SchemaError(
                f"got {len(self.pathology_names)} pathology names for {self.labels.shape[1]} label columns"
            )

        self.sample_keys = np.asarray(self.sample_keys)
        if self.sample_keys.shape[0] != self.labels.shape[0]:
            raise SchemaError(
                f"got {self.sample_keys.shape[0]} sample keys for {self.labels.shape[0]} rows"
            )

        if self.logits is not None:
            self.logits = np.asarray(self.logits, dtype=np.float64)
            if self.logits.shape != self.probabilities.shape:
                raise SchemaError(
                    f"logits shape {self.logits.shape} != probabilities shape {self.probabilities.shape}"
                )

        bad = np.unique(self.labels[(self.labels < MISSING) | (self.labels >= self.num_classes)])
        if bad.size:
            raise SchemaError(
                f"labels contain out-of-range values {bad.tolist()}; expected -1 (missing) or 0..{self.num_classes - 1}"
            )

        sums = self.probabilities.sum(axis=-1)
        if sums.size and not np.allclose(sums, 1.0, atol=1e-3):
            worst = float(np.max(np.abs(sums - 1.0)))
            logger.warning(
                "probabilities do not sum to 1 along the class axis "
                "(max deviation %.4g); per-class AUROC uses each column as-is",
                worst,
            )

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])

    @property
    def num_pathologies(self) -> int:
        return int(self.labels.shape[1])

    @property
    def num_classes(self) -> int:
        return int(self.probabilities.shape[2])

    def save(self, path: str | Path) -> Path:
        """Write a compressed ``.npz``. Returns the path actually written."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "labels": self.labels,
            "probabilities": self.probabilities,
            "sample_keys": self.sample_keys.astype("U"),
            "pathology_names": np.asarray(self.pathology_names, dtype="U"),
        }
        if self.logits is not None:
            arrays["logits"] = self.logits
        if self.view_positions is not None:
            arrays["view_positions"] = np.asarray(self.view_positions, dtype="U")
        if self.num_views is not None:
            arrays["num_views"] = np.asarray(self.num_views)
        arrays["metadata_json"] = np.asarray(json.dumps(self.metadata, default=str))
        np.savez_compressed(path, **arrays)
        logger.info(
            "wrote %d predictions x %d pathologies to %s",
            self.num_samples,
            self.num_pathologies,
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> ClassificationPredictions:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"prediction file not found: {path}")
        with np.load(path, allow_pickle=False) as handle:
            metadata: dict[str, Any] = {}
            if "metadata_json" in handle:
                metadata = json.loads(str(handle["metadata_json"]))
            return cls(
                labels=handle["labels"],
                probabilities=handle["probabilities"],
                pathology_names=tuple(str(x) for x in handle["pathology_names"]),
                sample_keys=handle["sample_keys"],
                logits=handle["logits"] if "logits" in handle else None,
                view_positions=handle["view_positions"] if "view_positions" in handle else None,
                num_views=handle["num_views"] if "num_views" in handle else None,
                metadata=metadata,
            )


def build_sample_keys(
    identifiers: list[Any],
    *,
    include_identifiers: bool = False,
    salt: str = "meta-cxr-eval",
) -> np.ndarray:
    """Turn raw study identifiers into storable keys (salted digests by default)."""
    if include_identifiers:
        return np.asarray([str(value) for value in identifiers], dtype="U")
    return np.asarray([_digest(value, salt) for value in identifiers], dtype="U")


@dataclass
class GenerationRecord:
    """One generated report paired with its reference."""

    sample_key: str
    generated: str
    reference: str
    view_position: str | None = None
    num_views: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "sample_key": self.sample_key,
            "generated": self.generated,
            "reference": self.reference,
        }
        if self.view_position is not None:
            record["view_position"] = self.view_position
        if self.num_views is not None:
            record["num_views"] = self.num_views
        record.update(self.metadata)
        return record


def load_generation_records(path: str | Path) -> list[GenerationRecord]:
    """Read a JSONL file of generated reports, failing on duplicate study keys."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"generation file not found: {path}")

    records: list[GenerationRecord] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{path}:{line_number} is not valid JSON: {exc}") from exc

            missing = {"sample_key", "generated", "reference"} - set(payload)
            if missing:
                raise SchemaError(
                    f"{path}:{line_number} is missing required field(s): "
                    f"{', '.join(sorted(missing))}"
                )

            key = str(payload["sample_key"])
            if key in seen:
                raise SchemaError(
                    f"{path}:{line_number} repeats sample_key {key!r}; every "
                    "study must appear exactly once"
                )
            seen.add(key)

            known = {"sample_key", "generated", "reference", "view_position", "num_views"}
            records.append(
                GenerationRecord(
                    sample_key=key,
                    generated=str(payload["generated"]),
                    reference=str(payload["reference"]),
                    view_position=payload.get("view_position"),
                    num_views=payload.get("num_views"),
                    metadata={k: v for k, v in payload.items() if k not in known},
                )
            )

    if not records:
        raise SchemaError(f"{path} contains no records")
    logger.info("loaded %d generation records from %s", len(records), path)
    return records


def save_generation_records(records: list[GenerationRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    return path
