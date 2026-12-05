"""Compatibility shim; canonical module is ``merit_cxr.data.preprocessing.mimic_cxr``."""

from __future__ import annotations

import sys as _sys

import merit_cxr.data.preprocessing.mimic_cxr as _canonical

if __name__ != "__main__":
    _sys.modules[__name__] = _canonical


def __getattr__(name: str):
    return getattr(_canonical, name)


if __name__ == "__main__":
    raise SystemExit(_canonical.main())
