"""Compatibility re-export; canonical module is ``merit_cxr.runtime.checkpoints``."""

from merit_cxr.runtime.checkpoints import (
    TRAINER_STATE_FILE,
    CheckpointManager,
    atomic_save,
)

__all__ = ["TRAINER_STATE_FILE", "CheckpointManager", "atomic_save"]
