"""CLI subcommand: ``merit-cxr preprocess``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import load_yaml_config


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "preprocess",
        help="Build study-level MIMIC-CXR split CSVs or validate an existing manifest.",
    )
    parser.add_argument("--config", type=Path, help="Optional YAML config file.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run manifest schema & split-leakage validation instead of rebuilding CSVs.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit.")
    parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace, extra: list[str]) -> int:
    cfg: dict[str, Any] = (
        load_yaml_config(args.config, overrides=args.override) if args.config else {}
    )
    if args.dry_run:
        print(json.dumps({"command": "preprocess", "config": cfg, "extra": extra}, indent=2))
        return 0
    if args.validate_only:
        from merit_cxr.data.validate_manifest import main as validate_main

        return int(validate_main(extra) or 0)
    from merit_cxr.data.preprocessing.mimic_cxr import main as preprocess_main

    return int(preprocess_main(extra) or 0)
