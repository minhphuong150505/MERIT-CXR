"""CLI subcommand: ``merit-cxr evaluate {classification,reporting,r1-table,chexbert}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.config import load_yaml_config


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="Optional evaluation YAML config.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit.")


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("evaluate", help="Evaluate classification or report generation.")
    nested = parser.add_subparsers(dest="eval_task", required=True)

    p_cls = nested.add_parser("classification", help="Evaluate 3-class Stage-1 predictions (paper protocol).")
    _add_common(p_cls)
    p_cls.set_defaults(handler=dispatch_classification)

    p_rep = nested.add_parser("reporting", help="Evaluate Stage-2 generated reports (NLG + clinical).")
    _add_common(p_rep)
    p_rep.set_defaults(handler=dispatch_reporting)

    p_r1 = nested.add_parser("r1-table", help="Build paired OFF+R1 vs OFF Stage-1 paper-protocol table.")
    _add_common(p_r1)
    p_r1.set_defaults(handler=dispatch_r1_table)

    p_ce = nested.add_parser("chexbert", help="Compute CheXbert clinical efficacy F1 on generated JSONL.")
    _add_common(p_ce)
    p_ce.set_defaults(handler=dispatch_chexbert)


def _load_opt_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return load_yaml_config(args.config, overrides=args.override) if args.config else {}


def dispatch_classification(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = _load_opt_cfg(args)
    if args.dry_run:
        print(json.dumps({"command": "evaluate classification", "config": cfg, "extra": extra}, indent=2))
        return 0
    from merit_cxr.evaluation.stage1_runner import main as eval_s1_main

    return int(eval_s1_main(extra) or 0)


def dispatch_reporting(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = _load_opt_cfg(args)
    if args.dry_run:
        print(json.dumps({"command": "evaluate reporting", "config": cfg, "extra": extra}, indent=2))
        return 0
    from merit_cxr.evaluation.stage2_runner import main as eval_s2_main

    return int(eval_s2_main(extra) or 0)


def dispatch_r1_table(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = _load_opt_cfg(args)
    if args.dry_run:
        print(json.dumps({"command": "evaluate r1-table", "config": cfg, "extra": extra}, indent=2))
        return 0
    from merit_cxr.evaluation.r1_tables import main as r1_table_main

    return int(r1_table_main(extra) or 0)


def dispatch_chexbert(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = _load_opt_cfg(args)
    if args.dry_run:
        print(json.dumps({"command": "evaluate chexbert", "config": cfg, "extra": extra}, indent=2))
        return 0
    from merit_cxr.evaluation.chexbert_runner import main as ce_main

    return int(ce_main(extra) or 0)
