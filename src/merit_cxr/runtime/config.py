"""Lazy configuration and environment-path management for MERIT-CXR.

Key design guarantees:
* Importing this module (or ``local_config``) never crashes when private local
  path files (``configs/paths.yaml`` / ``configs/env_config.yaml``) are absent.
  Paths are loaded only when actually requested.
* Supports both the new canonical ``configs/paths.yaml`` and the legacy
  ``configs/env_config.yaml``, plus ``MERIT_CXR_PATHS_CONFIG`` env override.
* Provides YAML loading with ``inherits`` composition, dot-notation CLI
  overrides (``a.b.c=value``), schema checks, and ``config.resolved.yaml``
  persistence for reproducibility.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_PATHS_VAR = "MERIT_CXR_PATHS_CONFIG"
_INTERP_RE = re.compile(r"\$\{([^}]+)\}")


class ConfigError(ValueError):
    """Configuration file, override, or required path is invalid or missing."""


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the MERIT-CXR repository root from package path or CWD."""
    candidates = []
    if start is not None:
        candidates.append(Path(start).resolve())
    candidates.append(Path(__file__).resolve().parents[3])
    candidates.append(Path.cwd().resolve())
    for base in candidates:
        for parent in (base, *base.parents):
            if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
                return parent
    return Path(__file__).resolve().parents[3]


def _lookup_dotted(mapping: Mapping[str, Any], dotted: str) -> Any:
    current: Any = mapping
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"Unresolved interpolation key {dotted!r}")
        current = current[part]
    return current


def resolve_interpolations(data: Any) -> Any:
    """Resolve ``${a.b.c}`` placeholders in loaded YAML without requiring OmegaConf."""
    if not isinstance(data, dict):
        return data
    out = copy.deepcopy(data)

    def _resolve_node(node: Any, ctx: Mapping[str, Any]) -> tuple[Any, bool]:
        if isinstance(node, dict):
            changed = False
            new_dict = {}
            for k, v in node.items():
                rv, c = _resolve_node(v, ctx)
                new_dict[k] = rv
                changed = changed or c
            return new_dict, changed
        if isinstance(node, list):
            changed = False
            new_list = []
            for v in node:
                rv, c = _resolve_node(v, ctx)
                new_list.append(rv)
                changed = changed or c
            return new_list, changed
        if isinstance(node, str) and "${" in node:
            replaced = _INTERP_RE.sub(
                lambda m: str(_lookup_dotted(ctx, m.group(1).strip())),
                node,
            )
            return replaced, replaced != node
        return node, False

    for _ in range(6):
        out, changed = _resolve_node(out, out)
        if not changed:
            break
    return out


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(config: dict[str, Any], overrides: Sequence[str] | None) -> dict[str, Any]:
    """Apply ``key.subkey=value`` CLI overrides to a config dictionary."""
    result = copy.deepcopy(config)
    if not overrides:
        return result
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must have form KEY=VALUE, got {item!r}")
        key_path, raw_value = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ConfigError(f"Override key must not be empty: {item!r}")
        cursor = result
        for part in parts[:-1]:
            existing = cursor.get(part)
            if existing is None:
                cursor[part] = {}
            elif not isinstance(existing, dict):
                raise ConfigError(
                    f"Cannot descend into non-mapping key {part!r} while setting {key_path!r}"
                )
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_scalar(raw_value)
    return result


def load_yaml_config(
    path: str | Path,
    *,
    overrides: Sequence[str] | None = None,
    resolve: bool = True,
) -> dict[str, Any]:
    """Load a YAML config file, resolving optional ``inherits`` chains and CLI overrides."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level YAML in {cfg_path} must be a mapping, got {type(raw).__name__}")

    inherits = raw.pop("inherits", None)
    merged: dict[str, Any] = {}
    if inherits:
        parents = [inherits] if isinstance(inherits, str) else list(inherits)
        for parent_rel in parents:
            parent_path = Path(parent_rel)
            if not parent_path.is_absolute():
                candidate = (cfg_path.parent / parent_path).resolve()
                if not candidate.is_file():
                    candidate = (find_repo_root() / parent_path).resolve()
                parent_path = candidate
            parent_cfg = load_yaml_config(parent_path, resolve=False)
            merged = deep_merge(merged, parent_cfg)

    merged = deep_merge(merged, raw)
    merged = apply_overrides(merged, overrides)
    if resolve:
        merged = resolve_interpolations(merged)
    return merged


def save_resolved_config(config: Mapping[str, Any], path: str | Path) -> Path:
    """Persist a resolved configuration dictionary to YAML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


@dataclass(frozen=True)
class EnvironmentPaths:
    """Local machine paths for MIMIC-CXR, runtime workspace, and auxiliary tools."""

    data_root: str
    mimic_cxr_jpg_root: str
    split_csv: str
    reports_csv: str
    chexpert_csv: str
    metadata_csv: str
    processed_dir: str
    processed_train_csv: str
    processed_val_csv: str
    processed_test_csv: str
    output_dir: str
    checkpoint_dir: str
    runtime_dir: str
    java_home: str
    java_path: str
    wandb_entity: str
    wandb_project: str
    source_file: Path

    def as_legacy_globals(self) -> dict[str, str]:
        return {
            "PATH_TO_MIMIC_CXR": self.data_root,
            "VIS_ROOT": self.mimic_cxr_jpg_root,
            "SPLIT_CSV": self.split_csv,
            "REPORTS_CSV": self.reports_csv,
            "CHEXPERT_CSV": self.chexpert_csv,
            "METADATA_CSV": self.metadata_csv,
            "PROCESSED_TRAIN_CSV": self.processed_train_csv,
            "PROCESSED_VAL_CSV": self.processed_val_csv,
            "PROCESSED_TEST_CSV": self.processed_test_csv,
            "OUTPUT_DIR": self.output_dir,
            "JAVA_HOME": self.java_home,
            "JAVA_PATH": self.java_path,
            "WANDB_ENTITY": self.wandb_entity,
            "WANDB_PROJECT": self.wandb_project,
        }


def resolve_paths_config_file(explicit: str | Path | None = None, repo_root: Path | None = None) -> Path:
    """Locate the local machine paths YAML (paths.yaml preferred, env_config.yaml fallback)."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env_override = os.environ.get(ENV_PATHS_VAR, "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    root = find_repo_root(repo_root)
    for rel in ("configs/paths.yaml", "configs/env_config.yaml"):
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return root / "configs/env_config.yaml"


def load_environment_paths(
    path: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> EnvironmentPaths:
    """Load local machine paths lazily, raising a clear FileNotFoundError if absent."""
    cfg_path = resolve_paths_config_file(path, repo_root=repo_root)
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Paths config not found at {cfg_path}. "
            "Copy configs/paths.example.yaml to configs/paths.yaml "
            "(or configs/env_config.yaml.example to configs/env_config.yaml) and fill in your paths."
        )
    cfg = load_yaml_config(cfg_path, resolve=True)
    paths = cfg.get("paths") or {}
    java = cfg.get("java") or {}
    wandb_cfg = cfg.get("wandb") or {}
    data_root = str(paths["data_root"])
    processed_dir = str(paths.get("processed_dir", f"{data_root}/processed/full_allviews_v2"))
    output_dir = str(paths.get("output_dir", ""))
    return EnvironmentPaths(
        data_root=data_root,
        mimic_cxr_jpg_root=str(paths.get("mimic_cxr_jpg_root", data_root)),
        split_csv=str(paths["split_csv"]),
        reports_csv=str(paths.get("reports_csv", f"{data_root}/mimic_cxr_cleaned.csv")),
        chexpert_csv=str(paths["chexpert_csv"]),
        metadata_csv=str(paths["metadata_csv"]),
        processed_dir=processed_dir,
        processed_train_csv=str(paths.get("processed_train_csv", f"{processed_dir}/train.csv")),
        processed_val_csv=str(paths.get("processed_val_csv", f"{processed_dir}/val.csv")),
        processed_test_csv=str(paths.get("processed_test_csv", f"{processed_dir}/test.csv")),
        output_dir=output_dir,
        checkpoint_dir=str(paths.get("checkpoint_dir", "")),
        runtime_dir=str(
            os.environ.get("MERIT_CXR_RUNTIME_DIR")
            or paths.get("runtime_dir")
            or output_dir
        ),
        java_home=str(java.get("home", "")),
        java_path=str(java.get("path", "")),
        wandb_entity=str(wandb_cfg.get("entity", "")),
        wandb_project=str(wandb_cfg.get("project", "merit-cxr")),
        source_file=cfg_path,
    )
