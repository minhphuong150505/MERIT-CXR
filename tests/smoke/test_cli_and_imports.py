"""Smoke tests for the unified ``merit_cxr`` CLI and package imports."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import merit_cxr
from merit_cxr.cli.main import main as cli_main
from merit_cxr.runtime.config import find_repo_root

REPO = find_repo_root()


def test_package_version_and_lightweight_import():
    assert merit_cxr.__version__ == "0.2.0"


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["preprocess", "--help"],
        ["train", "--help"],
        ["train", "stage1", "--help"],
        ["train", "lateral", "--help"],
        ["train", "stage2", "--help"],
        ["predict", "--help"],
        ["calibrate", "--help"],
        ["generate", "--help"],
        ["evaluate", "--help"],
        ["evaluate", "classification", "--help"],
        ["evaluate", "reporting", "--help"],
    ],
)
def test_cli_help_exits_zero(args: list[str]):
    proc = subprocess.run(
        [sys.executable, "-m", "merit_cxr", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("argv", "expected_cmd"),
    [
        (["preprocess", "--config", "configs/data/mimic_cxr.yaml", "--dry-run"], "preprocess"),
        (
            [
                "train",
                "stage1",
                "--config",
                "configs/experiments/c_r1_context.yaml",
                "--phase",
                "phase1b",
                "--override",
                "stage1.seed=17",
                "--dry-run",
            ],
            "train stage1",
        ),
        (
            ["train", "lateral", "--config", "configs/training/lateral.yaml", "--dry-run"],
            "train lateral (expert)",
        ),
        (
            [
                "train",
                "stage2",
                "--config",
                "configs/experiments/a_paper_inputs.yaml",
                "--override",
                "stage2.seed=99",
                "--dry-run",
            ],
            "train stage2",
        ),
        (
            ["predict", "--config", "configs/inference/stage1.yaml", "--dry-run"],
            "predict (classify)",
        ),
        (
            ["calibrate", "--config", "configs/evaluation/classification.yaml", "--dry-run"],
            "calibrate",
        ),
        (
            ["generate", "--config", "configs/inference/stage2.yaml", "--dry-run"],
            "generate",
        ),
        (
            [
                "evaluate",
                "classification",
                "--config",
                "configs/evaluation/classification.yaml",
                "--dry-run",
            ],
            "evaluate classification",
        ),
        (
            [
                "evaluate",
                "reporting",
                "--config",
                "configs/evaluation/reporting.yaml",
                "--dry-run",
            ],
            "evaluate reporting",
        ),
    ],
)
def test_cli_dry_run_dispatches_and_applies_overrides(
    argv: list[str], expected_cmd: str, capsys: pytest.CaptureFixture[str]
):
    rc = cli_main(argv)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == expected_cmd
