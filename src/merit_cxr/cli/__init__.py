"""Unified CLI package for MERIT-CXR (``python -m merit_cxr`` / ``merit-cxr``)."""

from __future__ import annotations

from merit_cxr.cli.main import build_parser, main

__all__ = ["build_parser", "main"]
