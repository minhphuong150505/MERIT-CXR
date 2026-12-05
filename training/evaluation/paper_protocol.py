"""Compatibility shim; canonical module is ``merit_cxr.evaluation.paper_protocol``."""

from __future__ import annotations

import sys as _sys

import merit_cxr.evaluation.paper_protocol as _canonical

if __name__ != "__main__":
    _sys.modules[__name__] = _canonical


def __getattr__(name: str):
    return getattr(_canonical, name)
