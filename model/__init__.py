"""Backward-compatibility bridge for legacy ``model.lavis`` imports.

The vendored LAVIS fork now lives at ``third_party/lavis/``. Registering
``model.lavis`` as a path-only package pointing at ``third_party/lavis`` lets
both ``import model.lavis.*`` and vendored internal imports continue working
without eagerly executing ``third_party/lavis/__init__.py`` or modifying
third-party source files.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

_LAVIS_DIR = Path(__file__).resolve().parents[1] / "third_party" / "lavis"


def _register_lavis_alias() -> None:
    if "model.lavis" not in sys.modules and _LAVIS_DIR.is_dir():
        pkg = types.ModuleType("model.lavis")
        pkg.__path__ = [str(_LAVIS_DIR)]
        pkg.__package__ = "model.lavis"
        sys.modules["model.lavis"] = pkg


_register_lavis_alias()
