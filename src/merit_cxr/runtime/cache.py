"""Feature cache and Stage-1 record cache identity & compatibility checks.

Preserves exact historical Stage-1 cohort fingerprints so existing Stage-1
record caches hit without recomputation, while providing explicit compatibility
validation and invalidation diagnostics for feature caches.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from merit_cxr.schemas import Stage1Context

DEFAULT_STAGE2_SEED = 16
CACHE_META_FILENAME = "cache_signature.json"


class CacheIncompatibleError(ValueError):
    """Raised when a cache directory does not match the requested model/data signature."""


def data_object_identity(path: str | Path) -> dict[str, Any]:
    """Cheap filesystem identity (resolved path, size, mtime_ns) for cache keying."""
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
        return {
            "path": str(resolved),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    except OSError:
        return {"path": str(resolved), "missing": True}


def stage1_cohort_fingerprint(
    context: Stage1Context,
    checkpoint_root: Path,
    split: str,
    sample_limit: int | None,
    cue_rule: str,
    clean_train_records: bool = False,
    *,
    train_seed: int | None = None,
    split_csv_path: str | Path | None = None,
    default_config_path: Path | None = None,
    default_seed: int = DEFAULT_STAGE2_SEED,
) -> tuple[str, dict[str, Any]]:
    """Compute the exact Stage-1 record cache cohort ID and fingerprint payload.

    Preserves bit-for-bit fingerprint compatibility with existing Stage-1 caches:
    optional fields (``clean_train_records``, ``train_seed``) only enter the
    payload when non-default so legacy cache hits remain intact.
    """
    cfg_path = context.resolve_config_path(
        default_config_path
        if default_config_path is not None
        else Path("pretraining/configs/encoder_comparison") / f"{context.run_name}.yaml"
    )
    ckpt_path = context.resolve_checkpoint_path(checkpoint_root)
    payload: dict[str, Any] = {
        "stage1": context.fingerprint_payload(),
        "config_file": data_object_identity(cfg_path),
        "checkpoint_file": data_object_identity(ckpt_path),
        "split": str(split),
        "split_csv": data_object_identity(split_csv_path) if split_csv_path else None,
        "sample_limit": int(sample_limit) if sample_limit and sample_limit > 0 else None,
        "cue_rule": str(cue_rule),
    }
    if clean_train_records and split == "train":
        payload["clean_train_records"] = True
    if (
        split == "train"
        and not clean_train_records
        and train_seed is not None
        and int(train_seed) != int(default_seed)
    ):
        payload["train_seed"] = int(train_seed)
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    cohort_id = hashlib.sha256(raw).hexdigest()[:16]
    return cohort_id, payload


@dataclass(frozen=True)
class CacheSignature:
    """Compatibility metadata persisted alongside precomputed encoder feature caches."""

    schema_version: str
    encoders: tuple[str, ...]
    anchor_only: bool
    split_identities: Mapping[str, Mapping[str, Any]]
    config_digest: str
    extra: Mapping[str, Any] | None = None

    def fingerprint(self) -> str:
        payload = asdict(self)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]

    def write(self, cache_dir: str | Path) -> Path:
        target = Path(cache_dir) / CACHE_META_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["fingerprint"] = self.fingerprint()
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target

    @classmethod
    def verify_directory(
        cls, cache_dir: str | Path, expected: CacheSignature
    ) -> dict[str, Any]:
        """Verify that ``cache_dir`` matches ``expected`` or raise ``CacheIncompatibleError``."""
        meta_path = Path(cache_dir) / CACHE_META_FILENAME
        if not meta_path.is_file():
            raise CacheIncompatibleError(
                f"Feature cache at {cache_dir} has no {CACHE_META_FILENAME}; "
                "recompute the cache or migrate its signature before reusing it."
            )
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        if stored.get("fingerprint") != expected.fingerprint():
            raise CacheIncompatibleError(
                f"Feature cache signature mismatch at {cache_dir}: "
                f"stored={stored.get('fingerprint')} vs expected={expected.fingerprint()}. "
                "Invalidate and regenerate the cache for the current encoders/splits."
            )
        return stored
