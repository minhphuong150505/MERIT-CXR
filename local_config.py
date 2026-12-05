"""Backward-compatibility wrapper for legacy ``local_config`` imports.

.. deprecated:: 0.2.0
    Use ``merit_cxr.runtime.config.load_environment_paths()`` instead.

Paths are resolved lazily on attribute access so importing this module on a
CPU/CI machine without private ``configs/paths.yaml`` or
``configs/env_config.yaml`` does not fail eagerly.
"""

from __future__ import annotations

from merit_cxr.runtime.config import load_environment_paths

_LEGACY_KEYS = frozenset(
    {
        "PATH_TO_MIMIC_CXR",
        "VIS_ROOT",
        "SPLIT_CSV",
        "REPORTS_CSV",
        "CHEXPERT_CSV",
        "METADATA_CSV",
        "PROCESSED_TRAIN_CSV",
        "PROCESSED_VAL_CSV",
        "PROCESSED_TEST_CSV",
        "OUTPUT_DIR",
        "JAVA_HOME",
        "JAVA_PATH",
        "WANDB_ENTITY",
        "WANDB_PROJECT",
    }
)


def __getattr__(name: str) -> str:
    if name in _LEGACY_KEYS:
        return load_environment_paths().as_legacy_globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_LEGACY_KEYS)
