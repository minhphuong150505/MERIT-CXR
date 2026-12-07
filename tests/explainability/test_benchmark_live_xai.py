"""Tests for scripts/benchmark_live_xai.py sanity checks and latency harness."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from scripts.benchmark_live_xai import main, run_synthetic_cpu_benchmark  # noqa: E402


def test_synthetic_cpu_benchmark_checks_invariance_and_sanity(tmp_path):
    report = run_synthetic_cpu_benchmark(runs=3)
    assert report["mode"] == "synthetic_cpu"
    assert report["prediction_invariant"] is True
    assert report["report_invariant"] is True
    assert report["image_substitution_changed"] is True
    assert report["weight_randomization_changed"] is True
    assert report["frontal_latency_ms"]["median"] >= 0.0
    assert report["lateral_latency_ms"]["median"] >= 0.0
    assert report["peak_vram_mib"] is None

    out = tmp_path / "bench.json"
    assert main(["--synthetic-cpu", "--runs", "2", "--output", str(out)]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["prediction_invariant"] is True
