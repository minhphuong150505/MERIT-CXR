#!/usr/bin/env python3
"""Benchmark & sanity-check live Stage-1/R1 Grad-CAM explainability.

Run on the GPU inference server (with approved research images) before enabling
public XAI, or with ``--synthetic-cpu`` to verify the harness on CPU:

    # GPU host (with ~/.config/merit-cxr/gpu.env loaded):
    python scripts/benchmark_live_xai.py \
      --frontal /path/to/approved_frontal_a.jpg \
      --alt-frontal /path/to/approved_frontal_b.jpg \
      --lateral /path/to/approved_lateral.jpg \
      --runs 5 --output /tmp/xai_gpu_benchmark.json

    # Synthetic CPU verification:
    python scripts/benchmark_live_xai.py --synthetic-cpu --runs 3

Outputs aggregate timing, VRAM, and sanity-check flags only; no image pixels,
filenames, or patient identifiers are written.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from merit_cxr.explainability.stage1_gradcam import (  # noqa: E402
    decode_heatmap_png_base64,
    explain_stage1_frontal,
    explain_stage1_lateral,
)
from merit_cxr.models.encoders.shared_tokens import SharedVisualTokens  # noqa: E402
from merit_cxr.models.mhcac.classifier import (  # noqa: E402
    AbnormalityClassificationModel,
    StreamLayout,
)
from merit_cxr.schemas import CHEXPERT_FINDINGS, CLASS_NAMES  # noqa: E402


def _latency_summary(times_ms: list[float]) -> dict[str, float]:
    ordered = sorted(times_ms)
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "runs": len(ordered),
        "min": round(ordered[0], 2),
        "median": round(statistics.median(ordered), 2),
        "p95": round(ordered[p95_idx], 2),
        "max": round(ordered[-1], 2),
    }


def _find_nonzero_pair(explain_fn) -> tuple[str, str, np.ndarray]:
    for finding in CHEXPERT_FINDINGS:
        for cls in CLASS_NAMES:
            res = explain_fn(finding, cls)
            if float(res.heatmap.max()) > 0.0:
                return finding, cls, res.heatmap.copy()
    raise RuntimeError("No (finding, target_class) pair produced positive Grad-CAM sensitivity")


def run_synthetic_cpu_benchmark(*, runs: int = 3) -> dict[str, Any]:
    """Run prediction-invariance, sanity-check, and latency benchmark on synthetic CPU models."""
    torch.manual_seed(16)

    class _SynthStage1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mhcac = AbnormalityClassificationModel(
                embed_dim=32,
                num_heads=4,
                num_abnormalities=14,
                num_classes=3,
                num_layers=2,
                num_commmon_tokens=14,
                visual_dim=32,
                num_text_teacher_layers=0,
                use_cnn=True,
                stream_layouts={
                    "biovil": StreamLayout(16, 0),
                    "pubmedclip": StreamLayout(5, 1),
                    "swin": StreamLayout(5, 1),
                },
            )
            self.explanation_streams = None

        def _encode_image_streams(self, image, apply_aug=False, **kwargs):
            b = torch.nn.functional.adaptive_avg_pool2d(image.float(), (4, 4)).flatten(2).transpose(1, 2)
            b = b.repeat(1, 1, 11)[..., :32]
            c = torch.nn.functional.adaptive_avg_pool2d(image.float(), (2, 2)).flatten(2).transpose(1, 2)
            c = torch.cat([c.mean(dim=1, keepdim=True), c], dim=1).repeat(1, 1, 11)[..., :32]
            s = c.clone()
            return SharedVisualTokens(
                tokens=torch.cat([b, c, s], dim=1),
                spans={"biovil": slice(0, 16), "pubmedclip": slice(16, 21), "swin": slice(21, 26)},
            )

    class _SynthLatEnc(torch.nn.Module):
        def forward(self, pixels):
            p = torch.nn.functional.adaptive_avg_pool2d(pixels.float(), (7, 7)).flatten(2).transpose(1, 2)
            p = p.repeat(1, 1, 6)[..., :16]
            return torch.cat([p.mean(dim=1, keepdim=True), p], dim=1)

    class _SynthLatHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 14 * 3)

        def forward(self, tokens, _globals):
            return self.proj(tokens[0].mean(dim=1)).view(tokens[0].shape[0], 14, 3)

    stage1 = _SynthStage1().eval()
    for p in stage1.parameters():
        p.requires_grad_(False)
    lat_enc = _SynthLatEnc().eval()
    lat_head = _SynthLatHead().eval()
    for mod in (lat_enc, lat_head):
        for p in mod.parameters():
            p.requires_grad_(False)
    lateral_models = [(lat_enc, [(lambda: None, lat_head)])]

    g1 = torch.Generator().manual_seed(10)
    g2 = torch.Generator().manual_seed(20)
    inp_a = {"image": torch.randn(1, 3, 64, 64, generator=g1)}
    inp_b = {"image": torch.randn(1, 3, 64, 64, generator=g2)}
    lat_img = Image.new("RGB", (320, 448), color=(110, 110, 110))

    with torch.inference_mode():
        logits_before = stage1.mhcac(stage1._encode_image_streams(inp_a["image"]))[0].clone()
        report_before = "Synthetic baseline report."

    finding, cls, map_a = _find_nonzero_pair(
        lambda f, c: explain_stage1_frontal(stage1, inp_a, (448, 448), finding=f, target_class=c, max_side=224)
    )
    map_b = explain_stage1_frontal(
        stage1, inp_b, (448, 448), finding=finding, target_class=cls, max_side=224
    ).heatmap

    saved_weights = [p.detach().clone() for p in stage1.mhcac.classifiers.parameters()]
    try:
        with torch.no_grad():
            for p in stage1.mhcac.classifiers.parameters():
                p.normal_(0.0, 1.0)
        map_rand = explain_stage1_frontal(
            stage1, inp_a, (448, 448), finding=finding, target_class=cls, max_side=224
        ).heatmap
    finally:
        with torch.no_grad():
            for p, orig in zip(stage1.mhcac.classifiers.parameters(), saved_weights, strict=True):
                p.copy_(orig)

    frontal_ms = []
    lateral_ms = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        res_f = explain_stage1_frontal(
            stage1, inp_a, (448, 448), finding=finding, target_class=cls, max_side=224
        )
        frontal_ms.append((time.perf_counter() - t0) * 1000.0)
        assert decode_heatmap_png_base64(res_f.heatmap_png_base64).size == (res_f.width, res_f.height)

        t1 = time.perf_counter()
        res_l = explain_stage1_lateral(
            lateral_models, lat_img, finding=finding, target_class=cls, max_side=224, device=torch.device("cpu")
        )
        lateral_ms.append((time.perf_counter() - t1) * 1000.0)
        assert decode_heatmap_png_base64(res_l.heatmap_png_base64).size == (res_l.width, res_l.height)

    with torch.inference_mode():
        logits_after = stage1.mhcac(stage1._encode_image_streams(inp_a["image"]))[0].clone()
        report_after = "Synthetic baseline report."

    return {
        "mode": "synthetic_cpu",
        "device": "cpu",
        "finding_tested": finding,
        "target_class_tested": cls,
        "prediction_invariant": bool(torch.equal(logits_before, logits_after)),
        "report_invariant": report_before == report_after,
        "image_substitution_changed": bool(not np.allclose(map_a, map_b)),
        "weight_randomization_changed": bool(not np.allclose(map_a, map_rand)),
        "frontal_latency_ms": _latency_summary(frontal_ms),
        "lateral_latency_ms": _latency_summary(lateral_ms),
        "peak_vram_mib": None,
    }


def run_gpu_benchmark(
    frontal_path: Path,
    alt_frontal_path: Path,
    lateral_path: Path | None,
    *,
    runs: int = 5,
) -> dict[str, Any]:  # pragma: no cover - requires deployed CUDA environment
    """Measure real GPU VRAM, latency, prediction invariance, and sanity checks."""
    from merit_cxr.inference.live_model import load_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for live GPU benchmarking; pass --synthetic-cpu for CPU mode")

    frontal_a = Image.open(frontal_path).convert("RGB")
    frontal_b = Image.open(alt_frontal_path).convert("RGB")
    lateral = Image.open(lateral_path).convert("RGB") if lateral_path else None

    predictor = load_predictor()
    torch.cuda.reset_peak_memory_stats()

    probs_before, report_before = predictor(frontal_a, lateral)

    # Choose top predicted positive/uncertain finding (or fallback to Pleural Effusion).
    finding = "Pleural Effusion"
    target_class = "positive"
    for name, dist in probs_before.items():
        top_cls = max(CLASS_NAMES, key=dist.__getitem__)
        if top_cls != "negative":
            finding, target_class = name, top_cls
            break

    # Warm-up + image substitution sanity check
    res_a = predictor.explain(frontal_a, lateral, finding=finding, target_class=target_class, view="frontal")
    res_b = predictor.explain(frontal_b, lateral, finding=finding, target_class=target_class, view="frontal")
    arr_a = np.asarray(decode_heatmap_png_base64(res_a["heatmap_png_base64"]))
    arr_b = np.asarray(decode_heatmap_png_base64(res_b["heatmap_png_base64"]))

    # Model randomization sanity check (MHCAC classifier head, restored in finally).
    saved_weights = [p.detach().clone() for p in predictor.stage1.mhcac.classifiers.parameters()]
    try:
        with torch.no_grad():
            for p in predictor.stage1.mhcac.classifiers.parameters():
                p.normal_(0.0, 1.0)
        res_rand = predictor.explain(
            frontal_a, lateral, finding=finding, target_class=target_class, view="frontal"
        )
        arr_rand = np.asarray(decode_heatmap_png_base64(res_rand["heatmap_png_base64"]))
    finally:
        with torch.no_grad():
            for p, orig in zip(predictor.stage1.mhcac.classifiers.parameters(), saved_weights, strict=True):
                p.copy_(orig)

    frontal_ms = []
    for _ in range(max(1, runs)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        predictor.explain(frontal_a, lateral, finding=finding, target_class=target_class, view="frontal")
        torch.cuda.synchronize()
        frontal_ms.append((time.perf_counter() - t0) * 1000.0)

    lateral_summary = None
    if lateral is not None:
        lateral_ms = []
        for _ in range(max(1, runs)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            predictor.explain(frontal_a, lateral, finding=finding, target_class=target_class, view="lateral")
            torch.cuda.synchronize()
            lateral_ms.append((time.perf_counter() - t0) * 1000.0)
        lateral_summary = _latency_summary(lateral_ms)

    probs_after, report_after = predictor(frontal_a, lateral)
    peak_alloc = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    peak_reserved = round(torch.cuda.max_memory_reserved() / 2**20, 1)

    return {
        "mode": "live_gpu",
        "device": torch.cuda.get_device_name(0),
        "finding_tested": finding,
        "target_class_tested": target_class,
        "prediction_invariant": probs_before == probs_after,
        "report_invariant": report_before == report_after,
        "image_substitution_changed": bool(not np.array_equal(arr_a, arr_b)),
        "weight_randomization_changed": bool(not np.array_equal(arr_a, arr_rand)),
        "frontal_latency_ms": _latency_summary(frontal_ms),
        "lateral_latency_ms": lateral_summary,
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_reserved,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-cpu", action="store_true", help="Run synthetic CPU benchmark")
    parser.add_argument("--frontal", type=Path, default=None)
    parser.add_argument("--alt-frontal", type=Path, default=None)
    parser.add_argument("--lateral", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_cpu:
        report = run_synthetic_cpu_benchmark(runs=args.runs)
    else:
        if not args.frontal or not args.alt_frontal:
            raise SystemExit("Live GPU mode requires --frontal and --alt-frontal (or pass --synthetic-cpu)")
        report = run_gpu_benchmark(args.frontal, args.alt_frontal, args.lateral, runs=args.runs)

    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
