"""CLI subcommand: ``merit-cxr predict``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import load_yaml_config


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "predict",
        help="Run Stage-1 classification inference or frozen-encoder feature extraction.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Inference YAML configuration.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument(
        "--mode",
        choices=("classify", "extract-features"),
        default="classify",
        help="Run evaluate-only Stage-1 classification or precompute encoder features.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Stage-1 checkpoint path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and print plan.")
    parser.set_defaults(handler=dispatch)


def dispatch(args: argparse.Namespace, extra: list[str]) -> int:
    cfg: dict[str, Any] = load_yaml_config(args.config, overrides=args.override)
    s1 = (cfg.get("inference") or {}).get("stage1") or {}
    cfg_path = str(s1.get("cfg_path", "pretraining/configs/mimic_cxr_full.yaml"))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "command": f"predict ({args.mode})",
                    "cfg_path": cfg_path,
                    "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                    "output_dir": str(args.output_dir) if args.output_dir else None,
                    "config": cfg,
                    "extra": extra,
                },
                indent=2,
            )
        )
        return 0
    if args.mode == "extract-features":
        from merit_cxr.inference.extract_features import precompute_main

        argv = ["--cfg-path", cfg_path]
        if args.output_dir is not None:
            argv.extend(["--output-dir", str(args.output_dir)])
        argv.extend(extra)
        return int(precompute_main(argv) or 0)

    if args.checkpoint is None or args.output_dir is None:
        raise SystemExit("predict --mode classify requires --checkpoint and --output-dir")
    from merit_cxr.inference.classify import predict_stage1_split

    return predict_stage1_split(
        cfg_path=cfg_path,
        checkpoint_path=args.checkpoint,
        split=str(s1.get("split", "test")),
        output_dir=args.output_dir,
        options=extra,
    )
