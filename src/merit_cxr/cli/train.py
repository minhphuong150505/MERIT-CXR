"""CLI subcommand: ``merit-cxr train {stage1,lateral,stage2}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from merit_cxr.runtime.artifacts import create_run_workspace
from merit_cxr.runtime.config import load_yaml_config


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="YAML training or experiment config.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Config override in key.subkey=value format (repeatable).",
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        help="Optional external runtime root to initialize runs/<exp>__<seed>__<run_id>/.",
    )
    parser.add_argument("--run-id", default=None, help="Explicit run identifier.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve config and print command plan.")


def register_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="Train Stage 1, R1 Lateral Expert, or Stage 2.")
    nested = parser.add_subparsers(dest="stage", required=True)

    p_s1 = nested.add_parser("stage1", help="Train Stage-1 three-phase representation & MHCAC.")
    _add_common_args(p_s1)
    p_s1.add_argument("--phase", default=None, help="Phase name (phase1a, phase1b, phase1c).")
    p_s1.set_defaults(handler=dispatch_stage1)

    p_lat = nested.add_parser("lateral", help="Train R1 MedCLIP-Swin + LoRA lateral expert or fit R1 stacker.")
    _add_common_args(p_lat)
    p_lat.add_argument(
        "--step",
        choices=("expert", "fit-fusion"),
        default="expert",
        help="Run lateral expert LoRA training or R1 residual stacking fit.",
    )
    p_lat.set_defaults(handler=dispatch_lateral)

    p_s2 = nested.add_parser("stage2", help="Train Stage-2 MedGemma 1.5 4B QLoRA report generator.")
    _add_common_args(p_s2)
    p_s2.set_defaults(handler=dispatch_stage2)


def _prepare_workspace(
    args: argparse.Namespace, cfg: dict[str, Any], stage: str, seed: int
) -> Path | None:
    if args.runtime_dir is None:
        return None
    exp_name = str((cfg.get("experiment") or {}).get("name") or stage)
    ws, _manifest = create_run_workspace(
        args.runtime_dir,
        experiment=exp_name,
        seed=seed,
        stage=stage,
        run_id=args.run_id,
        resolved_config=cfg,
    )
    return ws.root


def dispatch_stage1(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = load_yaml_config(args.config, overrides=args.override)
    s1 = cfg.get("stage1") or {}
    base_cfg = str(s1.get("base_cfg_path", "pretraining/configs/mimic_cxr_full.yaml"))
    options = list(s1.get("options") or [])
    if args.phase:
        options.append(f"run.phase={args.phase}")
    seed = int(s1.get("seed", 42))
    ws_root = _prepare_workspace(args, cfg, "stage1", seed) if not args.dry_run else None
    if ws_root is not None:
        options.append(f"run.output_dir={ws_root / 'checkpoints'}")
    argv = ["--cfg-path", base_cfg]
    if options:
        argv.extend(["--options", *options])
    argv.extend(extra)
    if args.dry_run:
        print(json.dumps({"command": "train stage1", "argv": argv, "config": cfg}, indent=2))
        return 0
    from merit_cxr.training.stage1.trainer import main as stage1_main

    return int(stage1_main(argv) or 0)


def dispatch_lateral(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = load_yaml_config(args.config, overrides=args.override)
    seed = int(((cfg.get("lateral") or {}).get("seeds") or [42])[0])
    if not args.dry_run:
        _prepare_workspace(args, cfg, f"lateral_{args.step}", seed)
    if args.dry_run:
        print(json.dumps({"command": f"train lateral ({args.step})", "extra": extra, "config": cfg}, indent=2))
        return 0
    if args.step == "fit-fusion":
        from merit_cxr.training.r1.fit_fusion import main as fusion_main

        return int(fusion_main(extra) or 0)
    from merit_cxr.training.r1.train_expert import main as expert_main

    return int(expert_main(extra) or 0)


def dispatch_stage2(args: argparse.Namespace, extra: list[str]) -> int:
    cfg = load_yaml_config(args.config, overrides=args.override)
    s2: dict[str, Any] = cfg.get("stage2") or {}
    seed = int(s2.get("seed", 16))
    ws_root = _prepare_workspace(args, cfg, "stage2", seed) if not args.dry_run else None

    argv: list[str] = []
    flag_map = [
        ("pipeline_mode", "--pipeline-mode"),
        ("section_mode", "--section-mode"),
        ("prompt_style", "--prompt-style"),
        ("cue_rule", "--cue-rule"),
        ("threshold_path", "--threshold-path"),
        ("train_cues", "--train-cues"),
        ("train_cue_model_share", "--train-cue-model-share"),
        ("lora_rank", "--lora-rank"),
        ("lora_alpha", "--lora-alpha"),
        ("train_epochs", "--train-epochs"),
        ("batch_size", "--batch-size"),
        ("grad_accum", "--grad-accum"),
        ("lr", "--lr"),
        ("img_proj_lr", "--img-proj-lr"),
        ("seed", "--seed"),
    ]
    for key, flag in flag_map:
        if key in s2 and s2[key] is not None and flag not in extra:
            argv.extend([flag, str(s2[key])])
    if ws_root is not None and "--output-dir" not in extra:
        argv.extend(["--output-dir", str(ws_root)])
    if "--no-upload" not in extra:
        argv.append("--no-upload")
    argv.extend(extra)

    if args.dry_run:
        print(json.dumps({"command": "train stage2", "argv": argv, "config": cfg}, indent=2))
        return 0

    import sys

    from merit_cxr.training.stage2.trainer import main as stage2_main

    old_argv = sys.argv
    try:
        sys.argv = ["merit-cxr train stage2", *argv]
        return int(stage2_main() or 0)
    finally:
        sys.argv = old_argv
