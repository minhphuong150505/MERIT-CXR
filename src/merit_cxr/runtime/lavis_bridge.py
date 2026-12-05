"""Isolated bridge to vendored ``third_party/lavis``.

Architectural boundary:
* Stage-2 native pipelines (``medgemma_direct``) MUST NEVER import this module.
* Only Stage-1 training, Stage-1 inference, feature precomputation, and Stage-2
  Q-Former/MHCAC modes may call :func:`ensure_lavis_on_path` lazily.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

from merit_cxr.runtime.config import find_repo_root


def lavis_root(repo_root: Path | None = None) -> Path:
    """Return the path to ``third_party/lavis``."""
    return find_repo_root(repo_root) / "third_party" / "lavis"


def ensure_lavis_on_path(repo_root: Path | None = None) -> Path:
    """Register ``third_party/lavis`` as ``model.lavis`` without eager ``__init__`` execution."""
    root = find_repo_root(repo_root)
    lavis_dir = root / "third_party" / "lavis"
    for entry in (root, root / "third_party"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))

    if "model" not in sys.modules:
        model_pkg = types.ModuleType("model")
        model_pkg.__path__ = [str(root / "model")]
        sys.modules["model"] = model_pkg

    if "model.lavis" not in sys.modules and lavis_dir.is_dir():
        lavis_pkg = types.ModuleType("model.lavis")
        lavis_pkg.__path__ = [str(lavis_dir)]
        lavis_pkg.__package__ = "model.lavis"
        sys.modules["model.lavis"] = lavis_pkg

    return lavis_dir
