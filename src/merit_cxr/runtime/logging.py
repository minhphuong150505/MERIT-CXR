"""Structured logging configuration for MERIT-CXR CLIs and pipelines."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter suitable for experiment log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    json_format: bool = False,
) -> logging.Logger:
    """Configure root logger with human-readable or JSON output and optional log file."""
    resolved_level = getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else int(level)
    formatter: logging.Formatter = (
        JsonLogFormatter()
        if json_format
        else logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )

    root = logging.getLogger()
    root.setLevel(resolved_level)
    if not root.handlers:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return logging.getLogger("merit_cxr")
