"""Unit tests for runtime config resolution, workspaces, manifests, and cache validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from merit_cxr.runtime.artifacts import MANIFEST_SCHEMA_VERSION, RunManifest, create_run_workspace
from merit_cxr.runtime.cache import CacheIncompatibleError, CacheSignature
from merit_cxr.runtime.config import (
    ConfigError,
    apply_overrides,
    load_environment_paths,
    load_yaml_config,
    save_resolved_config,
)


def test_yaml_inherits_interpolations_and_overrides(tmp_path: Path):
    base = tmp_path / "base.yaml"
    base.write_text(
        "paths:\n  root: /data/synthetic\n  sub: '${paths.root}/sub'\ntraining:\n  lr: 1.0e-4\n  epochs: 2\n",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text("inherits: base.yaml\ntraining:\n  lr: 3.0e-4\n", encoding="utf-8")

    cfg = load_yaml_config(child, overrides=["training.epochs=5", "training.seed=42"])
    assert cfg["paths"]["sub"] == "/data/synthetic/sub"
    assert cfg["training"]["lr"] == pytest.approx(3e-4)
    assert cfg["training"]["epochs"] == 5
    assert cfg["training"]["seed"] == 42


def test_apply_overrides_rejects_malformed_input():
    with pytest.raises(ConfigError):
        apply_overrides({}, ["no_equals_sign"])
    with pytest.raises(ConfigError):
        apply_overrides({"a": 1}, ["a.b=2"])


def test_environment_paths_env_override_and_lazy_local_config(tmp_path: Path, monkeypatch):
    paths_yaml = tmp_path / "paths.yaml"
    paths_yaml.write_text(
        "paths:\n"
        "  data_root: /synthetic/mimic\n"
        "  split_csv: '${paths.data_root}/split.csv'\n"
        "  chexpert_csv: '${paths.data_root}/chexpert.csv'\n"
        "  metadata_csv: '${paths.data_root}/metadata.csv'\n"
        "  output_dir: /synthetic/out\n"
        "  checkpoint_dir: /synthetic/ckpt\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MERIT_CXR_PATHS_CONFIG", str(paths_yaml))
    env = load_environment_paths()
    assert env.data_root == "/synthetic/mimic"
    assert env.processed_train_csv == "/synthetic/mimic/processed/full_allviews_v2/train.csv"
    assert env.as_legacy_globals()["VIS_ROOT"] == "/synthetic/mimic"


def test_run_workspace_writes_resolved_config_and_manifest(tmp_path: Path):
    resolved = {"experiment": {"name": "c_r1_context"}, "stage2": {"seed": 16, "lr": 3e-4}}
    ws, manifest = create_run_workspace(
        tmp_path,
        experiment="c_r1_context",
        seed=16,
        stage="stage2",
        run_id="test01",
        resolved_config=resolved,
        manifest_overrides={"prompt_version": "paper_context"},
    )
    assert ws.root == tmp_path / "runs" / "c_r1_context__16__test01"
    assert ws.config_path.is_file()
    assert ws.manifest_path.is_file()
    for sub in ("checkpoints", "adapters", "calibration", "predictions", "metrics", "logs"):
        assert (ws.root / sub).is_dir()

    loaded = RunManifest.load(ws.manifest_path)
    assert loaded.schema_version == MANIFEST_SCHEMA_VERSION
    assert loaded.experiment == "c_r1_context"
    assert loaded.seed == 16
    assert loaded.prompt_version == "paper_context"
    assert manifest.git_commit == loaded.git_commit

    with pytest.raises(FileExistsError):
        create_run_workspace(tmp_path, experiment="c_r1_context", seed=16, stage="stage2", run_id="test01")

    # Round-trip resolved config
    out_cfg = tmp_path / "copy.yaml"
    save_resolved_config(resolved, out_cfg)
    assert load_yaml_config(out_cfg)["stage2"]["seed"] == 16


def test_feature_cache_signature_verify_and_invalidate(tmp_path: Path):
    sig_a = CacheSignature(
        schema_version="v1",
        encoders=("biovil", "pubmedclip", "swin"),
        anchor_only=True,
        split_identities={"train": {"size": 100}},
        config_digest="abc123",
    )
    sig_a.write(tmp_path)
    stored = CacheSignature.verify_directory(tmp_path, sig_a)
    assert stored["fingerprint"] == sig_a.fingerprint()

    sig_b = CacheSignature(
        schema_version="v1",
        encoders=("biovil", "swin"),
        anchor_only=True,
        split_identities={"train": {"size": 100}},
        config_digest="abc123",
    )
    with pytest.raises(CacheIncompatibleError, match="mismatch"):
        CacheSignature.verify_directory(tmp_path, sig_b)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(CacheIncompatibleError, match="cache_signature.json"):
        CacheSignature.verify_directory(empty_dir, sig_a)
    assert json.loads((tmp_path / "cache_signature.json").read_text())["anchor_only"] is True
