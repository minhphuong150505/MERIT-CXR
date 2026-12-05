"""Standardized external runtime workspace and experiment manifest management.

Layout outside the Git repository::

    <runtime_root>/
    ├── data/
    ├── cache/
    └── runs/
        └── <experiment>__<seed>__<run_id>/
            ├── config.resolved.yaml
            ├── manifest.json
            ├── checkpoints/
            ├── adapters/
            ├── calibration/
            ├── predictions/
            ├── metrics/
            └── logs/
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import save_resolved_config

MANIFEST_SCHEMA_VERSION = "merit_cxr_run_manifest_v1"

RUN_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "adapters",
    "calibration",
    "predictions",
    "metrics",
    "logs",
)


def _git_commit_hash() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def _environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("torch", "transformers", "peft", "numpy", "omegaconf"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            info[pkg] = None
    return info


@dataclass
class RunManifest:
    """Reproducibility manifest written alongside every managed run."""

    experiment: str
    seed: int
    run_id: str
    stage: str
    git_commit: str = field(default_factory=_git_commit_hash)
    created_at_utc: str = field(
        default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    )
    model_config: dict[str, Any] = field(default_factory=dict)
    dataset_version: str | None = None
    splits: dict[str, Any] = field(default_factory=dict)
    checkpoints: dict[str, str] = field(default_factory=dict)
    prompt_version: str | None = None
    calibration: dict[str, str] = field(default_factory=dict)
    evaluation_protocol: str | None = None
    artifact_dependencies: dict[str, str] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=_environment_info)
    status: str = "initialized"
    schema_version: str = MANIFEST_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> RunManifest:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)


@dataclass(frozen=True)
class RunWorkspace:
    """Resolved directory handles for a single standardized run."""

    root: Path
    config_path: Path
    manifest_path: Path
    checkpoints_dir: Path
    adapters_dir: Path
    calibration_dir: Path
    predictions_dir: Path
    metrics_dir: Path
    logs_dir: Path


def _sanitize_token(token: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in token.strip())
    return cleaned or "run"


def create_run_workspace(
    runtime_root: str | Path,
    *,
    experiment: str,
    seed: int,
    stage: str,
    run_id: str | None = None,
    resolved_config: Mapping[str, Any] | None = None,
    manifest_overrides: Mapping[str, Any] | None = None,
    allow_existing: bool = False,
) -> tuple[RunWorkspace, RunManifest]:
    """Create ``<runtime_root>/runs/<experiment>__<seed>__<run_id>/`` with manifest & config."""
    rid = run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = f"{_sanitize_token(experiment)}__{int(seed)}__{_sanitize_token(rid)}"
    run_root = Path(runtime_root).expanduser().resolve() / "runs" / folder
    if run_root.exists() and not allow_existing:
        raise FileExistsError(
            f"Run workspace already exists at {run_root}. "
            "Pass a new run_id or allow_existing=True for explicit resume."
        )
    run_root.mkdir(parents=True, exist_ok=True)
    for sub in RUN_SUBDIRS:
        (run_root / sub).mkdir(parents=True, exist_ok=True)

    ws = RunWorkspace(
        root=run_root,
        config_path=run_root / "config.resolved.yaml",
        manifest_path=run_root / "manifest.json",
        checkpoints_dir=run_root / "checkpoints",
        adapters_dir=run_root / "adapters",
        calibration_dir=run_root / "calibration",
        predictions_dir=run_root / "predictions",
        metrics_dir=run_root / "metrics",
        logs_dir=run_root / "logs",
    )
    if resolved_config is not None:
        save_resolved_config(resolved_config, ws.config_path)

    extra = dict(manifest_overrides or {})
    manifest = RunManifest(
        experiment=experiment,
        seed=int(seed),
        run_id=rid,
        stage=stage,
        **extra,
    )
    manifest.save(ws.manifest_path)
    return ws, manifest
