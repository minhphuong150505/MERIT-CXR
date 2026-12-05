"""Stage-1 three-phase training orchestrator (Phases 1a, 1b, 1c).

Canonical entry point for Stage-1 pretraining, replacing ``pretraining/train.py``
while preserving identical three-phase schedule, retired-key guards, seed setup,
checkpoint resume, and LAVIS runner behavior.
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from merit_cxr.runtime.config import load_environment_paths
from merit_cxr.runtime.lavis_bridge import ensure_lavis_on_path
from merit_cxr.training.stage1.phases import (
    apply_phase_to_config,
    apply_trainable,
    filter_init_state,
    resolve_init_checkpoint,
)
from merit_cxr.training.stage1.retired_keys import (
    reject_retired_model_keys,
    reject_retired_run_keys,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MERIT-CXR Stage-1 Training")
    parser.add_argument("--cfg-path", required=True, help="Path to Stage-1 YAML configuration file.")
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank for distributed training.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="Override config keys in key=value dot notation.",
    )
    return parser.parse_args(argv)


def setup_seeds(config: Any) -> None:
    ensure_lavis_on_path()
    from model.lavis.common.dist_utils import get_rank

    seed = config.run_cfg.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def prepare_phase_model(model: Any, spec: Any, cfg: Any) -> None:
    """Initialize from the previous phase checkpoint and apply phase requires_grad."""
    init_path = resolve_init_checkpoint(spec, cfg.run_cfg.get("phase_root", ""))
    if init_path is not None:
        if not init_path.is_file():
            raise FileNotFoundError(
                f"phase {spec.name} starts from {init_path}, which does not exist; "
                "run the previous phase first"
            )
        state = torch.load(init_path, map_location="cpu")["model"]
        state, skipped = filter_init_state(
            state, spec.init_skip, spec.init_ignore, model_keys=model.state_dict().keys()
        )
        if skipped:
            logging.info(
                "Phase %s: %d tensors under %s NOT loaded from %s; skipped ones keep the "
                "model's own initialisation, ignored ones (%s) are modules this phase "
                "does not build",
                spec.name,
                len(skipped),
                list(spec.init_skip) + list(spec.init_ignore),
                init_path,
                list(spec.init_ignore),
            )
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(
                f"{init_path} holds {len(result.unexpected_keys)} tensors this model "
                f"does not have, e.g. {result.unexpected_keys[:5]}; the phases were "
                "built with different architectures"
            )
        logging.info(
            "Phase %s initialised from %s: %d tensors loaded, %d left at their "
            "own initialisation (e.g. %s)",
            spec.name,
            init_path,
            len(state),
            len(result.missing_keys),
            result.missing_keys[:5],
        )
    never = () if getattr(model, "itc_temp_learnable", True) else ("temp",)
    extra = tuple(sorted(getattr(model, "encoder_finetune_param_names", ()) or ()))
    if extra and not spec.unfreeze_encoder_blocks:
        raise ValueError("encoder_finetune is on but this phase does not unfreeze encoder blocks")
    if extra:
        spec = replace(spec, trainable=spec.trainable + extra)
    counts = apply_trainable(model, spec, never_train=never)
    logging.info(
        "Phase %s trainable: %s",
        spec.name,
        ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in sorted(counts.items())),
    )
    model.phase_spec = spec


def get_runner_class(cfg: Any) -> Any:
    ensure_lavis_on_path()
    from model.lavis.common.registry import registry

    return registry.get_runner_class(cfg.run_cfg.get("runner", "runner_base"))


def main(argv: list[str] | None = None) -> int:
    ensure_lavis_on_path()
    import importlib

    import model.lavis.tasks as tasks
    import wandb
    from model.lavis.common.config import Config
    from model.lavis.common.dist_utils import init_distributed_mode, is_main_process
    from model.lavis.common.logger import setup_logger
    from model.lavis.common.optims import (  # noqa: F401
        LinearWarmupCosineLRScheduler,
        LinearWarmupStepLRScheduler,
    )
    from model.lavis.common.registry import registry
    from model.lavis.common.utils import now
    from model.lavis.data.ReportDataset import MIMIC_CXR_Dataset
    from model.lavis.runners.runner_base import RunnerBase
    from omegaconf import OmegaConf

    # Trigger LAVIS registry population lazily without function-level star imports.
    for _reg_mod in (
        "model.lavis.datasets.builders",
        "model.lavis.models",
        "model.lavis.processors",
        "model.lavis.runners",
        "model.lavis.tasks",
    ):
        importlib.import_module(_reg_mod)

    env_paths = load_environment_paths()
    vis_root = env_paths.mimic_cxr_jpg_root

    registry.mapping["paths"]["cache_root"] = "."
    cfg = Config(parse_args(argv))
    phase_spec = apply_phase_to_config(cfg.config, cfg.run_cfg.get("phase", None))
    reject_retired_model_keys(cfg.model_cfg)
    reject_retired_run_keys(cfg.run_cfg)
    for phase_block in (cfg.run_cfg.get("phases", None) or {}).values():
        reject_retired_run_keys((phase_block or {}).get("run", None))
        reject_retired_model_keys((phase_block or {}).get("model", None))

    job_id = now()
    init_distributed_mode(cfg)
    if hasattr(cfg, "gpu"):
        OmegaConf.update(cfg.config, "run.gpu", cfg.gpu)
    if hasattr(cfg, "distributed"):
        OmegaConf.update(cfg.config, "run.distributed", cfg.distributed)

    setup_seeds(cfg)
    setup_logger()

    if is_main_process():
        try:
            wandb_entity = cfg.run_cfg.get("wandb_entity", env_paths.wandb_entity)
            wandb_run_id = cfg.run_cfg.get("wandb_run_id", None)
            wandb_resume = cfg.run_cfg.get("wandb_resume", None)
            wandb_kwargs: dict[str, Any] = {
                "project": cfg.run_cfg.get("project_name", env_paths.wandb_project),
                "entity": wandb_entity if wandb_entity else None,
                "name": cfg.run_cfg.run_name,
            }
            if wandb_run_id:
                wandb_kwargs["id"] = wandb_run_id
                wandb_kwargs["resume"] = wandb_resume or "allow"
            wandb_run = wandb.init(**wandb_kwargs)
        except wandb.errors.UsageError:
            print("wandb: No API key found — logging disabled")
            wandb_run = wandb.init(mode="disabled")
    else:
        wandb_run = wandb.init(mode="disabled")

    cfg.pretty_print()
    task = tasks.setup_task(cfg)

    datasets: dict[str, dict[str, Any]] = {"mimic_cxr": {}}
    truncate_train = cfg.run_cfg.get("truncate_train", None)
    truncate_val = cfg.run_cfg.get("truncate_val", None)
    truncate_test = cfg.run_cfg.get("truncate_test", None)

    if not cfg.run_cfg.evaluate:
        datasets["mimic_cxr"]["train"] = MIMIC_CXR_Dataset(
            vis_processor=None,
            text_processor=None,
            vis_root=vis_root,
            split="train",
            cfg=cfg,
            truncate=truncate_train,
        )
        datasets["mimic_cxr"]["val"] = MIMIC_CXR_Dataset(
            vis_processor=None,
            text_processor=None,
            vis_root=vis_root,
            split="val",
            cfg=cfg,
            truncate=truncate_val,
        )
        if len(cfg.run_cfg.get("test_splits", [])) > 0:
            datasets["mimic_cxr"]["test"] = MIMIC_CXR_Dataset(
                vis_processor=None,
                text_processor=None,
                vis_root=vis_root,
                split="test",
                cfg=cfg,
                truncate=truncate_test,
            )
    else:
        eval_splits = list(cfg.run_cfg.get("test_splits", []))
        if not eval_splits:
            eval_splits = list(cfg.run_cfg.get("valid_splits", []))
        if not eval_splits:
            raise ValueError("evaluate=true requires test_splits or valid_splits")
        for split in eval_splits:
            truncate = {
                "train": truncate_train,
                "val": truncate_val,
                "test": truncate_test,
            }.get(split)
            datasets["mimic_cxr"][split] = MIMIC_CXR_Dataset(
                vis_processor=None,
                text_processor=None,
                vis_root=vis_root,
                split=split,
                cfg=cfg,
                truncate=truncate,
            )

    model = task.build_model(cfg)
    if phase_spec is not None:
        prepare_phase_model(model, phase_spec, cfg)
    runner = RunnerBase(cfg=cfg, job_id=job_id, task=task, model=model, datasets=datasets)
    runner.train(wandb_run)
    return 0
