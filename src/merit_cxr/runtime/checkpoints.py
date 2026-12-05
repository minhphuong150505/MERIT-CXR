"""Checkpoint I/O, atomic saves, RNG snapshots, and resumable training state."""

from __future__ import annotations

import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

STATE_VERSION = 1
TRAINER_STATE_FILE = "trainer_state.pt"


def load_torch_checkpoint(path: str | Path) -> Any:
    """``torch.load`` onto CPU, tolerating torch versions without ``weights_only``."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def atomic_save(payload: Any, path: str | Path) -> None:
    """Write via a temporary file and POSIX rename so readers never see partial files."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)


@dataclass
class RngSnapshot:
    """Every RNG stream that influences the training trajectory."""

    python: Any
    numpy: Any
    torch_cpu: Any
    cuda: Any = None
    data_generator: Any = None

    @classmethod
    def capture(cls, data_generator: torch.Generator | None = None) -> RngSnapshot:
        return cls(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch_cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            data_generator=data_generator.get_state() if data_generator is not None else None,
        )

    def restore(self, data_generator: torch.Generator | None = None) -> None:
        random.setstate(self.python)
        np.random.set_state(self.numpy)
        torch.set_rng_state(self.torch_cpu)
        if self.cuda is not None and torch.cuda.is_available():
            if len(self.cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(self.cuda)
        if data_generator is not None and self.data_generator is not None:
            data_generator.set_state(self.data_generator)

    def to_dict(self) -> dict[str, Any]:
        return {
            "python": self.python,
            "numpy": self.numpy,
            "torch_cpu": self.torch_cpu,
            "cuda": self.cuda,
            "data_generator": self.data_generator,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RngSnapshot:
        return cls(**payload)


def git_sha(default: str = "unknown") -> str:
    """Current commit hash, or ``default`` outside a git checkout."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return default
    return proc.stdout.strip() if proc.returncode == 0 else default


@dataclass
class TrainingState:
    """Where a resumable training run is, how well it is doing, and its provenance."""

    epoch: int = 0
    micro_step: int = 0
    global_step: int = 0
    best_score: float = float("inf")
    lower_is_better: bool = True
    bad_epochs: int = 0
    rng: RngSnapshot | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def is_improvement(self, score: float) -> bool:
        return score < self.best_score if self.lower_is_better else score > self.best_score

    def record_score(self, score: float) -> bool:
        if self.is_improvement(score):
            self.best_score = float(score)
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    def should_stop(self, patience: int) -> bool:
        return self.bad_epochs >= patience

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_version": STATE_VERSION,
            "epoch": self.epoch,
            "micro_step": self.micro_step,
            "global_step": self.global_step,
            "best_score": self.best_score,
            "lower_is_better": self.lower_is_better,
            "bad_epochs": self.bad_epochs,
            "rng": self.rng.to_dict() if self.rng else None,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingState:
        version = payload.get("state_version")
        if version != STATE_VERSION:
            raise ValueError(
                f"trainer state version {version!r} cannot be read by this code "
                f"(expects {STATE_VERSION}). Resuming across an incompatible state "
                "format would silently restart counters and RNG streams."
            )
        rng = payload.get("rng")
        return cls(
            epoch=int(payload["epoch"]),
            micro_step=int(payload["micro_step"]),
            global_step=int(payload["global_step"]),
            best_score=float(payload["best_score"]),
            lower_is_better=bool(payload["lower_is_better"]),
            bad_epochs=int(payload["bad_epochs"]),
            rng=RngSnapshot.from_dict(rng) if rng else None,
            provenance=dict(payload.get("provenance") or {}),
        )


def build_provenance(
    *,
    config_snapshot: dict[str, Any] | None = None,
    dataset_fingerprint: str | None = None,
    model_revision: str | None = None,
    threshold_provenance: str | None = None,
) -> dict[str, Any]:
    """Capture minimal provenance metadata for checkpoints."""
    return {
        "git_sha": git_sha(),
        "config_snapshot": config_snapshot or {},
        "dataset_fingerprint": dataset_fingerprint,
        "model_revision": model_revision,
        "threshold_provenance": threshold_provenance or "image_only_argmax",
    }


class CheckpointManager:
    """Saves and restores optimizer, scheduler, AMP scaler, and ``TrainingState``."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def state_path(self, subdir: str = "") -> Path:
        base = self.root / subdir if subdir else self.root
        return base / TRAINER_STATE_FILE

    def save(
        self,
        state: TrainingState,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        scaler: Any = None,
        data_generator: torch.Generator | None = None,
        extra: dict[str, Any] | None = None,
        subdir: str = "",
    ) -> Path:
        state.rng = RngSnapshot.capture(data_generator)
        payload = {
            "state": state.to_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            **(extra or {}),
        }
        path = self.state_path(subdir)
        atomic_save(payload, path)
        return path

    def load(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        scaler: Any = None,
        data_generator: torch.Generator | None = None,
        subdir: str = "",
    ) -> TrainingState:
        path = self.state_path(subdir)
        if not path.is_file():
            raise FileNotFoundError(f"no trainer state to resume from: {path}")
        payload = load_torch_checkpoint(path)
        state = TrainingState.from_dict(payload["state"])

        for component, key in (
            (optimizer, "optimizer"),
            (scheduler, "scheduler"),
            (scaler, "scaler"),
        ):
            if component is None:
                continue
            saved = payload.get(key)
            if saved is None:
                raise ValueError(
                    f"checkpoint {path} has no {key} state but one was supplied to "
                    "resume. Continuing would reset it and silently change the "
                    "optimisation trajectory."
                )
            component.load_state_dict(saved)

        if state.rng is not None:
            state.rng.restore(data_generator)
        return state

    def is_resumable(self, subdir: str = "") -> bool:
        return self.state_path(subdir).is_file()

    def verify_resumable(self, required_files: tuple[str, ...] = (), subdir: str = "") -> None:
        """Fail before training starts if the resume directory is incomplete."""
        base = self.root / subdir if subdir else self.root
        missing = [
            name for name in (TRAINER_STATE_FILE, *required_files) if not (base / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"incomplete resume checkpoint {base}: missing {', '.join(missing)}"
            )
