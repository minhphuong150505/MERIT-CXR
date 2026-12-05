"""Collation helpers for Stage-2 record batches."""

from __future__ import annotations

from typing import Any


def identity_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep study record dictionaries un-stacked for custom prompt/image batching."""
    return list(batch)
