"""Compatibility package; canonical package is ``merit_cxr.prompts``."""

from __future__ import annotations

import merit_cxr.prompts as _canonical
from merit_cxr.prompts import *  # noqa: F401, F403

__all__ = getattr(_canonical, "__all__", [k for k in vars(_canonical) if not k.startswith("__")])
