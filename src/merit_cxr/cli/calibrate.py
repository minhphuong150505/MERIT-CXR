"""CLI subcommand: ``merit-cxr calibrate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import load_yaml_config


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "calibrate",
        help="Fit per-class Eq. 22 thresholds or three-class severity cutpoints on VALIDATION only.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML configuration.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit.")
    parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace, extra: list[str]) -> int:
    cfg: dict[str, Any] = (
        load_yaml_config(args.config, overrides=args.override) if args.config else {}
    )
    if args.dry_run:
        print(json.dumps({"command": "calibrate", "config": cfg, "extra": extra}, indent=2))
        return 0
    from merit_cxr.cues.calibrate_runner import main as calibrate_main

    return int(calibrate_main(extra) or 0)
