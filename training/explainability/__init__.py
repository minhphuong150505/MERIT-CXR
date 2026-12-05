"""Compatibility package; canonical package is ``merit_cxr.explainability``."""

from __future__ import annotations

import merit_cxr.explainability as _canonical
from merit_cxr.explainability import *  # noqa: F401, F403

__all__ = getattr(_canonical, "__all__", [k for k in vars(_canonical) if not k.startswith("__")])
