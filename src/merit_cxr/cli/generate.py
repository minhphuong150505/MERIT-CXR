"""CLI subcommand: ``merit-cxr generate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import load_yaml_config


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "generate",
        help="Generate FINDINGS reports with MedGemma 1.5 4B (Stage-2 inference).",
    )
    parser.add_argument("--config", type=Path, required=True, help="Stage-2 inference or experiment YAML.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and argv.")
    parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace, extra: list[str]) -> int:
    cfg: dict[str, Any] = load_yaml_config(args.config, overrides=args.override)
    s2: dict[str, Any] = ((cfg.get("inference") or {}).get("stage2")) or cfg.get("stage2") or {}
    argv: list[str] = []
    flag_map = [
        ("pipeline_mode", "--pipeline-mode"),
        ("split", "--split"),
        ("prompt_style", "--prompt-style"),
        ("cue_rule", "--cue-rule"),
        ("threshold_path", "--threshold-path"),
        ("num_beams", "--num-beams"),
        ("length_penalty", "--length-penalty"),
        ("max_new_tokens", "--max-new-tokens"),
        ("limit", "--limit"),
    ]
    for key, flag in flag_map:
        if key in s2 and s2[key] is not None and flag not in extra:
            argv.extend([flag, str(s2[key])])
    argv.extend(extra)
    if args.dry_run:
        print(json.dumps({"command": "generate", "argv": argv, "config": cfg}, indent=2))
        return 0
    from merit_cxr.inference.generate import main as generate_main

    return int(generate_main(argv) or 0)
