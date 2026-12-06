#!/usr/bin/env python3
"""Generate Figure 6: Qualitative Report Generation Comparison & Stacked MHCAC Attention Map.

Renders a 5-column academic comparison figure modeled on META-CXR Figure 6:
  Radiograph (Frontal + Lateral inset) | Ground Truth | MERIT-CXR (A: Paper Inputs) |
  MERIT-CXR (C: Full OFF+R1+Context) | Stacked Attention Map (6-layer MHCAC)

PRIVACY NOTICE:
  This script reads credentialed MIMIC-CXR-JPG radiographs and reports locally on the
  training host to produce a single git-ignored PNG figure for offline thesis review.
  It NEVER prints subject_id, study_id, dicom_id, image paths, or report text to stdout,
  and NEVER writes any patient text or identifiers to tracked text/JSON/CSV files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

FINDING_COLORS = {
    "Lung Opacity": "#00838F",
    "Edema": "#2E7D32",
    "Pleural Effusion": "#1565C0",
    "Cardiomegaly": "#6A1B9A",
    "Atelectasis": "#AD1457",
    "Consolidation": "#D84315",
    "Pneumonia": "#EF6C00",
    "Pneumothorax": "#C62828",
    "Enlarged Cardiomediastinum": "#00695C",
    "Support Devices": "#B71C1C",
    "Lung Lesion": "#4527A0",
    "Pleural Other": "#37474F",
    "Fracture": "#4E342E",
    "No Finding": "#1B5E20",
}

FINDING_KEYWORDS = {
    "Lung Opacity": [r"\bopacit(?:y|ies)\b", r"\binfiltrate(?:s)?\b"],
    "Edema": [r"\bedema\b", r"\bvascular congestion\b", r"\bfluid overload\b"],
    "Pleural Effusion": [r"\bpleural effusion(?:s)?\b", r"\beffusion(?:s)?\b"],
    "Cardiomegaly": [r"\bcardiomegaly\b", r"\benlarged heart\b", r"\bheart size\b", r"\bcardiac silhouette\b"],
    "Atelectasis": [r"\batelectasis\b", r"\batelectatic\b"],
    "Consolidation": [r"\bconsolidation(?:s)?\b"],
    "Pneumonia": [r"\bpneumonia\b", r"\binfection\b"],
    "Pneumothorax": [r"\bpneumothorax\b"],
    "Enlarged Cardiomediastinum": [r"\bmediastin\w*\b", r"\bcardiomediastinal\b"],
    "Support Devices": [r"\btube\b", r"\bcatheter\b", r"\bline\b", r"\bpacemaker\b", r"\bpicc\b", r"\bwire(?:s)?\b", r"\bdevice(?:s)?\b"],
}


def gen_key(dicom_id: str) -> str:
    return hashlib.blake2b(str(dicom_id).encode(), digest_size=12).hexdigest()


def _word_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z]+", a.lower()))
    sb = set(re.findall(r"[a-z]+", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _format_finding_groups(decisions: np.ndarray, names: Sequence[str]) -> tuple[list[str], list[str]]:
    pos = [str(n) for n, v in zip(names, decisions, strict=True) if int(v) == 1]
    unc = [str(n) for n, v in zip(names, decisions, strict=True) if int(v) == 2]
    return pos, unc


def _load_jsonl_map(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[str(row["sample_key"])] = row
    return out


def select_illustrative_cases(
    arms: dict,
    r1_keys: np.ndarray,
    paper_map: dict[str, dict],
    main_map: dict[str, dict],
    test_df: pd.DataFrame,
    image_root: Path,
) -> list[dict]:
    labels = np.asarray(arms["labels"], dtype=np.int64)
    names = [str(n) for n in arms["pathology_names"]]
    is_pl = np.asarray(arms["is_pl"], dtype=bool)
    off_dec = np.asarray(arms["off_decisions"], dtype=np.int64)
    # Majority / mean probability decision across 3 R1 seeds
    r1_dec = np.asarray(arms["r1_decisions"], dtype=np.int64)
    r1_probs = np.mean(np.asarray(arms["r1_probabilities"], dtype=np.float64), axis=0)
    r1_maj = np.zeros_like(off_dec)
    for c in range(3):
        votes = (r1_dec == c).sum(axis=0)
        if c == 0:
            best_v = votes
        else:
            better = votes > best_v
            r1_maj[better] = c
            best_v = np.maximum(best_v, votes)

    # Map dicom_id hash -> frontal row + study_id -> lateral image path
    test_df = test_df.copy()
    test_df["gkey"] = test_df["dicom_id"].astype(str).map(gen_key)
    key_to_row = {}
    for _, row in test_df.iterrows():
        key_to_row[row["gkey"]] = row

    study_to_lat = {}
    lat_df = test_df[test_df["ViewPosition"].isin(["LATERAL", "LL"])]
    for _, row in lat_df.iterrows():
        sid = row["study_id"]
        if sid not in study_to_lat:
            study_to_lat[sid] = (str(row["image_path"]), str(row["ViewPosition"]))

    candidates_case1 = []
    candidates_case2 = []

    for i, key in enumerate(r1_keys.tolist()):
        if not bool(is_pl[i]):
            continue
        if key not in paper_map or key not in main_map or key not in key_to_row:
            continue
        row = key_to_row[key]
        sid = row["study_id"]
        if sid not in study_to_lat:
            continue
        front_path = image_root / str(row["image_path"])
        lat_rel, lat_vp = study_to_lat[sid]
        lat_path = image_root / lat_rel
        if not (front_path.is_file() and lat_path.is_file()):
            continue

        ref = str(main_map[key]["reference"]).strip()
        gen_a = str(paper_map[key]["generated"]).strip()
        gen_c = str(main_map[key]["generated"]).strip()
        w_ref, w_a, w_c = len(ref.split()), len(gen_a.split()), len(gen_c.split())
        if not (28 <= w_ref <= 78 and 24 <= w_a <= 82 and 24 <= w_c <= 82):
            continue
        if ref.count("___") > 2 or gen_c.count("___") > 2:
            continue

        y = labels[i]
        if np.any(y < 0):
            continue
        gt_pos, gt_unc = _format_finding_groups(y, names)
        a_pos, a_unc = _format_finding_groups(off_dec[i], names)
        c_pos, c_unc = _format_finding_groups(r1_maj[i], names)

        jac_c = _word_jaccard(ref, gen_c)
        jac_a = _word_jaccard(ref, gen_a)

        entry = {
            "row_idx": i,
            "front_path": front_path,
            "front_vp": str(row["ViewPosition"]),
            "lat_path": lat_path,
            "lat_vp": lat_vp,
            "ref": ref,
            "gen_a": gen_a,
            "gen_c": gen_c,
            "gt_pos": gt_pos,
            "gt_unc": gt_unc,
            "a_pos": a_pos,
            "a_unc": a_unc,
            "c_pos": c_pos,
            "c_unc": c_unc,
            "r1_probs": r1_probs[i],
            "jac_c": jac_c,
            "jac_a": jac_a,
        }

        # Case 1: Clear multi-finding Positive PL case (2-4 positive findings, strong C match)
        if 2 <= len(gt_pos) <= 4 and len(gt_unc) == 0 and set(gt_pos) & {"Pleural Effusion", "Edema", "Cardiomegaly", "Lung Opacity"}:
            pos_match_c = len(set(gt_pos) & set(c_pos)) / max(len(gt_pos), 1)
            fp_c = len(set(c_pos) - set(gt_pos))
            score1 = 2.0 * pos_match_c + jac_c + 0.35 * (jac_c - jac_a) - 0.3 * fp_c
            candidates_case1.append((score1, entry))

        # Case 2: Uncertain finding present OR R1 changes prediction toward GT, C clearly beats A
        r1_changed = (set(c_pos) != set(a_pos)) or (set(c_unc) != set(a_unc))
        has_unc_match = len(gt_unc) >= 1 and (len(set(gt_unc) & set(c_unc)) >= 1 or len(set(gt_pos) & set(c_pos)) >= 1)
        if (has_unc_match or (r1_changed and len(gt_pos) >= 1)) and (jac_c > jac_a + 0.06):
            r1_gain = (len(set(gt_pos) & set(c_pos)) + len(set(gt_unc) & set(c_unc))) - (
                len(set(gt_pos) & set(a_pos)) + len(set(gt_unc) & set(a_unc))
            )
            score2 = 1.5 * (jac_c - jac_a) + 0.8 * jac_c + 0.6 * r1_gain + (0.8 if has_unc_match else 0.0)
            candidates_case2.append((score2, entry))

    candidates_case1.sort(key=lambda t: t[0], reverse=True)
    candidates_case2.sort(key=lambda t: t[0], reverse=True)
    if not candidates_case1 or not candidates_case2:
        raise RuntimeError(
            f"Insufficient illustrative PL cases found: case1={len(candidates_case1)}, case2={len(candidates_case2)}"
        )

    pick1 = candidates_case1[0][1]
    pick2 = next((e for _, e in candidates_case2 if e["row_idx"] != pick1["row_idx"]), candidates_case2[0][1])
    return [pick1, pick2]


def extract_stacked_mhcac_attention(
    cases: list[dict],
    repo_dir: Path,
    stage1_checkpoint: Path,
    stage1_config: Path,
) -> list[np.ndarray]:
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    sys.path.insert(0, str(repo_dir))
    try:
        from merit_cxr.data.transforms import pubmedclip_preprocess, resolve_pubmedclip_preprocess
        from merit_cxr.models.encoders.medclip_swin import medclip_preprocess
        from merit_cxr.models.stage1 import build_stage1_model
        from merit_cxr.schemas import Stage1Context
    except ImportError:
        from training.run_context import Stage1Context
        from training.stage1.lavis_loader import build_stage1_model
        from vision_encoders.pubmedclip.preprocess import (
            pubmedclip_preprocess,
            resolve_pubmedclip_preprocess,
        )
        from vision_encoders.swin.medclip_swin import medclip_preprocess
    from model.lavis.data.ReportDataset import create_chest_xray_transform_for_inference

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Stage1Context(
        run_name="fig6_xai",
        checkpoint_path=stage1_checkpoint,
        config_path=stage1_config,
        config_options=(
            "model.multi_view=false",
            "model.loss.lambda_mpc=0.0",
            "model.loss.lambda_view_consistency=0.0",
        ),
    )
    cfg, stage1 = build_stage1_model(ctx, stage1_checkpoint.parent, device)
    stage1.eval()

    processor = cfg.datasets_cfg.mimic_cxr.vis_processor.eval
    size = int(processor.get("image_size", 448))
    resize = int(processor.get("resize_size", round(size * 512 / 448)))
    biovil_tf = create_chest_xray_transform_for_inference(resize, size)
    mcfg = cfg.model_cfg
    encoders = mcfg.get("encoders", {}) or {}
    use_swin = bool(encoders.get("swin")) and str(mcfg.get("swin", {}).get("backend", "")).lower() == "medclip"
    use_pub = bool(encoders.get("pubmedclip")) and resolve_pubmedclip_preprocess(
        mcfg.get("pubmedclip", {}).get("preprocess")
    ) == "native"

    stage1.mhcac.capture_streams = True
    stage1.mhcac.requires_grad_(True)
    heatmaps: list[np.ndarray] = []

    try:
        for case in cases:
            with Image.open(case["front_path"]) as img:
                gray = ImageOps.autocontrast(img.convert("L"), cutoff=0)
            inputs = {"image": biovil_tf(gray)}
            if use_swin:
                inputs["swin_image"] = medclip_preprocess(gray)
            if use_pub:
                inputs["pubmedclip_image"] = pubmedclip_preprocess(gray)
            batch = {k: v.unsqueeze(0).to(device).requires_grad_(True) for k, v in inputs.items()}

            stage1.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits, _ = stage1.forward_image(batch)
                probs = logits.float().softmax(-1)[0]
                # Weight positive/uncertain findings by predicted probability (excluding No Finding at idx 0)
                active_scores = (logits.float()[0, 1:, 1] - logits.float()[0, 1:, 0])
                weights = (probs[1:, 1] + 0.5 * probs[1:, 2]).detach()
                target_score = (active_scores.square() * weights).sum().unsqueeze(0)

                streams_items = list((stage1.mhcac._last_cam_streams or {}).items())
                if not streams_items:
                    raise RuntimeError("No MHCAC CAM streams captured")
                acts = [act for _sn, (act, _ghw) in streams_items]
                grids_hw = [ghw for _sn, (_act, ghw) in streams_items]
                grads = torch.autograd.grad(target_score.sum(), acts, create_graph=False)
                stream_cams = []
                for act, grd, (gh, gw) in zip(acts, grads, grids_hw, strict=True):
                    w_ch = grd.float().mean(dim=1, keepdim=True)
                    cam = F.relu((w_ch * act.float()).sum(dim=-1)).reshape(act.shape[0], int(gh), int(gw))[0]
                    c_max = float(cam.max().item())
                    if c_max > 1e-8:
                        cam = cam / c_max
                    up = F.interpolate(
                        cam.unsqueeze(0).unsqueeze(0), size=(256, 256), mode="bicubic", align_corners=False
                    )[0, 0].detach().cpu().numpy()
                    stream_cams.append(np.clip(up, 0.0, None))

            if not stream_cams:
                raise RuntimeError("No MHCAC CAM streams captured")

            stacked = np.mean(stream_cams, axis=0)
            lo, hi = float(np.percentile(stacked, 20)), float(np.max(stacked))
            norm = np.clip((stacked - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
            norm = np.power(norm, 1.1)
            heatmaps.append(norm)
    finally:
        stage1.mhcac.capture_streams = False

    return heatmaps


def _draw_colored_findings(ax, x: float, y_top: float, header: str, pos: list[str], unc: list[str], report: str, width_chars: int = 40) -> None:
    y = y_top
    lh = 0.044
    ax.text(x, y, header, fontsize=8.6, fontweight="bold", va="top", ha="left", color="#111111")
    y -= lh

    pos_str = ", ".join(pos) if pos else "None"
    unc_str = ", ".join(unc) if unc else "None"

    ax.text(x, y, "Positive: ", fontsize=8.0, fontweight="bold", va="top", ha="left", color="#111111")
    pos_lines = textwrap.wrap(pos_str, width=width_chars - 10)
    for k, ln in enumerate(pos_lines):
        ax.text(x + (0.21 if k == 0 else 0.0), y, ln, fontsize=7.9, va="top", ha="left", color="#1565C0" if pos else "#444444", fontweight="bold" if pos else "normal")
        y -= lh * 0.92

    ax.text(x, y, "Uncertain: ", fontsize=8.0, fontweight="bold", va="top", ha="left", color="#111111")
    unc_lines = textwrap.wrap(unc_str, width=width_chars - 11)
    for k, ln in enumerate(unc_lines):
        ax.text(x + (0.23 if k == 0 else 0.0), y, ln, fontsize=7.9, va="top", ha="left", color="#D84315" if unc else "#444444", fontweight="bold" if unc else "normal")
        y -= lh * 0.92

    ax.text(x, y, "Negative: Rest", fontsize=7.9, va="top", ha="left", color="#333333")
    y -= lh * 1.25

    ax.text(x, y, "Report:", fontsize=8.5, fontweight="bold", va="top", ha="left", color="#111111")
    y -= lh * 0.98

    active = list(dict.fromkeys(pos + unc))
    rep_lines = textwrap.wrap(report, width=width_chars)[:14]
    for ln in rep_lines:
        color = "#1A1A1A"
        weight = "normal"
        for f in active:
            pats = FINDING_KEYWORDS.get(f, [])
            if any(re.search(p, ln, flags=re.IGNORECASE) for p in pats):
                color = FINDING_COLORS.get(f, "#00838F")
                weight = "semibold"
                break
        ax.text(x, y, ln, fontsize=7.7, va="top", ha="left", color=color, fontweight=weight)
        y -= lh * 0.92


def render_figure6(cases: list[dict], heatmaps: list[np.ndarray], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    plt.rcParams["font.family"] = "sans-serif"
    n_rows = len(cases)
    fig = plt.figure(figsize=(17.2, 4.7 * n_rows + 0.8), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(
        n_rows + 1,
        5,
        height_ratios=[0.11] + [1.0] * n_rows,
        width_ratios=[0.95, 1.38, 1.38, 1.38, 0.95],
        wspace=0.04,
        hspace=0.06,
    )

    headers = [
        "Radiograph\n(Frontal + Lateral)",
        "Ground Truth",
        "MERIT-CXR (A: Paper Inputs)",
        "MERIT-CXR (C: Full OFF+R1+Ctx)",
        "Stacked Attention\nMap (MHCAC)",
    ]
    for col, title in enumerate(headers):
        ax_h = fig.add_subplot(gs[0, col])
        ax_h.set_facecolor("#F7FAFC")
        ax_h.text(0.5, 0.5, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#111111")
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

    for r_idx, (case, heat) in enumerate(zip(cases, heatmaps, strict=True)):
        with Image.open(case["front_path"]) as im_f:
            front = np.asarray(ImageOps.autocontrast(im_f.convert("L"), cutoff=0).resize((256, 256))) / 255.0
        with Image.open(case["lat_path"]) as im_l:
            lat = np.asarray(ImageOps.autocontrast(im_l.convert("L"), cutoff=0).resize((128, 128))) / 255.0

        # Col 0: Radiograph + lateral inset
        ax0 = fig.add_subplot(gs[r_idx + 1, 0])
        ax0.imshow(front, cmap="gray")
        ax0.text(
            0.04, 0.95, case["front_vp"], transform=ax0.transAxes,
            fontsize=7.8, fontweight="bold", color="white", va="top",
            bbox={"facecolor": "#1A365D", "alpha": 0.8, "pad": 1.8, "edgecolor": "none"},
        )
        ins = ax0.inset_axes([0.58, 0.03, 0.39, 0.39])
        ins.imshow(lat, cmap="gray")
        ins.text(
            0.06, 0.92, f"+ {case['lat_vp']}", transform=ins.transAxes,
            fontsize=6.6, fontweight="bold", color="white", va="top",
            bbox={"facecolor": "#C05621", "alpha": 0.85, "pad": 1.2, "edgecolor": "none"},
        )
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor("#ED8936")
            sp.set_linewidth(1.3)
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

        # Col 1: Ground Truth
        ax1 = fig.add_subplot(gs[r_idx + 1, 1])
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        _draw_colored_findings(ax1, 0.035, 0.96, "Abnormalities:", case["gt_pos"], case["gt_unc"], case["ref"])
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

        # Col 2: MERIT-CXR (A: Paper Inputs)
        ax2 = fig.add_subplot(gs[r_idx + 1, 2])
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        _draw_colored_findings(ax2, 0.035, 0.96, "Predicted Abnormalities (OFF):", case["a_pos"], case["a_unc"], case["gen_a"])
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

        # Col 3: MERIT-CXR (C: Full OFF+R1+Context)
        ax3 = fig.add_subplot(gs[r_idx + 1, 3])
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        _draw_colored_findings(ax3, 0.035, 0.96, "Predicted Abnormalities (OFF+R1):", case["c_pos"], case["c_unc"], case["gen_c"])
        ax3.set_xticks([])
        ax3.set_yticks([])
        for sp in ax3.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

        # Col 4: Stacked Attention Map (alpha-weighted jet overlay matching META-CXR Fig. 6)
        ax4 = fig.add_subplot(gs[r_idx + 1, 4])
        ax4.imshow(front, cmap="gray")
        alpha_mask = np.clip((heat - 0.12) / 0.88, 0.0, 1.0) * 0.62
        ax4.imshow(heat, cmap="jet", alpha=alpha_mask, vmin=0.0, vmax=1.0)
        ax4.text(
            0.04, 0.95, "MHCAC Multi-Stream", transform=ax4.transAxes,
            fontsize=7.2, fontweight="bold", color="white", va="top",
            bbox={"facecolor": "#111111", "alpha": 0.72, "pad": 1.6, "edgecolor": "none"},
        )
        ax4.set_xticks([])
        ax4.set_yticks([])
        for sp in ax4.spines.values():
            sp.set_edgecolor("#4A5568")
            sp.set_linewidth(0.9)

    fig.suptitle(
        "Qualitative Report Generation Comparison on Paired Frontal+Lateral (PL) MIMIC-CXR Test Studies",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-dir", type=Path, required=True, help="Host checkout directory with Stage-1 loader")
    ap.add_argument("--stage1-checkpoint", type=Path, required=True)
    ap.add_argument("--stage1-config", type=Path, required=True)
    ap.add_argument("--arms-npz", type=Path, required=True)
    ap.add_argument("--r1-test-npz", type=Path, required=True)
    ap.add_argument("--paper-jsonl", type=Path, required=True)
    ap.add_argument("--main-jsonl", type=Path, required=True)
    ap.add_argument("--test-csv", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    with np.load(args.arms_npz, allow_pickle=False) as z:
        arms = {k: z[k] for k in z.files}
    with np.load(args.r1_test_npz, allow_pickle=False) as z:
        r1_keys = np.asarray(z["keys"])
        r1_pl = np.asarray(z["pl_row"]) >= 0

    if not np.array_equal(np.asarray(arms["is_pl"], dtype=bool), r1_pl):
        raise ValueError("arms_test.npz and r1_test.npz PL masks disagree; refusing misaligned join")

    paper_map = _load_jsonl_map(args.paper_jsonl)
    main_map = _load_jsonl_map(args.main_jsonl)
    test_df = pd.read_csv(
        args.test_csv,
        usecols=["study_id", "dicom_id", "ViewPosition", "image_path"],
    )

    cases = select_illustrative_cases(arms, r1_keys, paper_map, main_map, test_df, args.image_root)
    heatmaps = extract_stacked_mhcac_attention(
        cases, args.repo_dir, args.stage1_checkpoint, args.stage1_config
    )
    render_figure6(cases, heatmaps, args.out_png)
    print(f"[figure6] rendered {len(cases)} PL cases to {args.out_png} (local-only, git-ignored)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
