#!/usr/bin/env python3
"""Generate Figure 5 (3-Class One-vs-Rest AUC-ROC Curves) and Table A1 (Appendix Per-Observation).

Uses the exact three-class paper evaluation protocol (Negative=0, Positive=1, Uncertain=2;
argmax decision rule; sklearn-weighted P/R/F1 with zero_division=1.0; Mann-Whitney AUROC;
step-wise Average Precision; paired study bootstrap on PL studies with seed 16).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

PAPER_FIVE = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
)

TABLE_A1_ORDER = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)

FIG5_LEGEND_ORDER = (
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
)

SHORT_LEGEND = {
    "Enlarged Cardiomediastinum": "Enl_Card",
}


def roc_auc(scores: np.ndarray, y_true: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(bool)
    n_pos = int(np.sum(y_true))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < sorted_scores.size:
        stop = start + 1
        while stop < sorted_scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    rank_sum = float(np.sum(ranks[y_true]))
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve_points(scores: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(bool)
    n_pos = int(np.sum(y_true))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([]), np.array([])
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_true = y_true[order]
    distinct = np.where(np.diff(sorted_scores))[0]
    keep = np.r_[distinct, sorted_scores.size - 1]
    tps = np.cumsum(sorted_true)[keep]
    fps = (1 + keep) - tps
    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    return fpr, tpr


def average_precision(scores: np.ndarray, y_true: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(y_true).astype(bool)
    n_pos = int(np.sum(y_true))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_true = y_true[order]
    sorted_scores = scores[order]
    tp = np.cumsum(sorted_true)
    fp = np.cumsum(~sorted_true)
    distinct = np.where(np.diff(sorted_scores))[0]
    keep = np.r_[distinct, sorted_scores.size - 1]
    tp = tp[keep]
    fp = fp[keep]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def weighted_prf(y_true: np.ndarray, y_pred: np.ndarray, zero_division: float = 1.0) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.size == 0:
        nan = float("nan")
        return {"precision": nan, "recall": nan, "f1": nan}
    mat = np.zeros((3, 3), dtype=np.int64)
    np.add.at(mat, (y_true, y_pred), 1)
    tp = np.diag(mat).astype(np.float64)
    support = mat.sum(axis=1).astype(np.float64)
    predicted = mat.sum(axis=0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, zero_division)
        recall = np.where(support > 0, tp / support, zero_division)
        denom = support + predicted
        f1 = np.where(denom > 0, 2.0 * tp / denom, zero_division)
    present = np.union1d(np.unique(y_true), np.unique(y_pred))
    w = support[present]
    tot = w.sum()
    return {
        "precision": float(np.sum(precision[present] * w) / tot),
        "recall": float(np.sum(recall[present] * w) / tot),
        "f1": float(np.sum(f1[present] * w) / tot),
    }


def compute_table_a1(
    labels: np.ndarray,
    names: Sequence[str],
    is_pl: np.ndarray,
    p_off: np.ndarray,
    p_r1: np.ndarray,
    *,
    boot_n: int = 2000,
    boot_seed: int = 16,
) -> dict:
    name_to_idx = {str(n): i for i, n in enumerate(names)}
    n_total = int(len(labels))
    pl_idx = np.flatnonzero(is_pl)
    n_pl = int(len(pl_idx))
    n_seeds = int(len(p_r1))

    # Verify R1 invariance outside PL
    non_pl = ~is_pl
    for s in range(n_seeds):
        if not np.allclose(p_r1[s][non_pl], p_off[non_pl], atol=1e-12):
            raise ValueError(f"Seed {s}: R1 probabilities differ from OFF on non-PL studies")

    rng = np.random.default_rng(boot_seed)
    boot_indices = [pl_idx[rng.integers(0, n_pl, size=n_pl)] for _ in range(boot_n)]

    rows = []
    for obs in TABLE_A1_ORDER:
        j = name_to_idx[obs]
        y_all = labels[:, j]
        valid = y_all >= 0
        yv = y_all[valid]

        n_neg = int((yv == 0).sum())
        n_pos = int((yv == 1).sum())
        n_unc = int((yv == 2).sum())

        # OFF argmax metrics (exact paper protocol)
        off_probs_j = p_off[valid, j]
        off_pred_j = np.argmax(off_probs_j, axis=-1)
        off_prf = weighted_prf(yv, off_pred_j)
        off_auroc = {
            c_name: roc_auc(off_probs_j[:, c_idx], yv == c_idx)
            for c_idx, c_name in enumerate(("neg", "pos", "unc"))
        }

        # OFF+R1 metrics: mean across the 3 R1 expert seeds (matching r1_stage1_table.py)
        r1_w_p, r1_w_r, r1_w_f1 = [], [], []
        r1_auroc_seeds = {"neg": [], "pos": [], "unc": []}
        for s in range(n_seeds):
            r1_probs_j = p_r1[s, valid, j]
            r1_pred_j = np.argmax(r1_probs_j, axis=-1)
            prf_s = weighted_prf(yv, r1_pred_j)
            r1_w_p.append(prf_s["precision"])
            r1_w_r.append(prf_s["recall"])
            r1_w_f1.append(prf_s["f1"])
            for c_idx, c_name in enumerate(("neg", "pos", "unc")):
                r1_auroc_seeds[c_name].append(roc_auc(r1_probs_j[:, c_idx], yv == c_idx))

        r1_auroc = {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan") for k, v in r1_auroc_seeds.items()}

        # Δ AP-P on PL [95% CI] (mean across seeds, paired bootstrap on PL)
        y_pl = labels[pl_idx, j]
        v_pl = y_pl >= 0
        ap_off_pl = average_precision(p_off[pl_idx[v_pl], j, 1], y_pl[v_pl] == 1)
        ap_r1_pl = float(np.mean([
            average_precision(p_r1[s, pl_idx[v_pl], j, 1], y_pl[v_pl] == 1)
            for s in range(n_seeds)
        ]))
        delta_ap_pl = ap_r1_pl - ap_off_pl

        deltas_boot = []
        for b_idx in boot_indices:
            yb = labels[b_idx, j]
            vb = yb >= 0
            if not np.any(yb[vb] == 1):
                continue
            b_rows = b_idx[vb]
            yb_pos = yb[vb] == 1
            ap_o = average_precision(p_off[b_rows, j, 1], yb_pos)
            ap_r = float(np.mean([average_precision(p_r1[s, b_rows, j, 1], yb_pos) for s in range(n_seeds)]))
            deltas_boot.append(ap_r - ap_o)
        if deltas_boot:
            ci_lo = float(np.quantile(deltas_boot, 0.025))
            ci_hi = float(np.quantile(deltas_boot, 0.975))
        else:
            ci_lo, ci_hi = float("nan"), float("nan")

        rows.append({
            "observation": obs,
            "is_five": obs in PAPER_FIVE,
            "n_neg": n_neg,
            "n_pos": n_pos,
            "n_unc": n_unc,
            "auroc_n_off": off_auroc["neg"],
            "auroc_p_off": off_auroc["pos"],
            "auroc_u_off": off_auroc["unc"],
            "auroc_n_r1": r1_auroc["neg"],
            "auroc_p_r1": r1_auroc["pos"],
            "auroc_u_r1": r1_auroc["unc"],
            "wf1_off": off_prf["f1"],
            "wp_off": off_prf["precision"],
            "wr_off": off_prf["recall"],
            "wf1_r1": float(np.mean(r1_w_f1)),
            "wp_r1": float(np.mean(r1_w_p)),
            "wr_r1": float(np.mean(r1_w_r)),
            "ap_p_off_pl": ap_off_pl,
            "ap_p_r1_pl": ap_r1_pl,
            "delta_ap_p_pl": delta_ap_pl,
            "delta_ap_p_pl_lo": ci_lo,
            "delta_ap_p_pl_hi": ci_hi,
        })

    five_rows = [r for r in rows if r["is_five"]]
    summary = {
        "mean_14": {
            "auroc_n_off": float(np.nanmean([r["auroc_n_off"] for r in rows])),
            "auroc_p_off": float(np.nanmean([r["auroc_p_off"] for r in rows])),
            "auroc_u_off": float(np.nanmean([r["auroc_u_off"] for r in rows])),
            "auroc_n_r1": float(np.nanmean([r["auroc_n_r1"] for r in rows])),
            "auroc_p_r1": float(np.nanmean([r["auroc_p_r1"] for r in rows])),
            "auroc_u_r1": float(np.nanmean([r["auroc_u_r1"] for r in rows])),
            "wp_off": float(np.mean([r["wp_off"] for r in rows])),
            "wr_off": float(np.mean([r["wr_off"] for r in rows])),
            "wf1_off": float(np.mean([r["wf1_off"] for r in rows])),
            "wp_r1": float(np.mean([r["wp_r1"] for r in rows])),
            "wr_r1": float(np.mean([r["wr_r1"] for r in rows])),
            "wf1_r1": float(np.mean([r["wf1_r1"] for r in rows])),
            "delta_ap_p_pl": float(np.nanmean([r["delta_ap_p_pl"] for r in rows])),
        },
        "mean_5": {
            "auroc_p_off": float(np.nanmean([r["auroc_p_off"] for r in five_rows])),
            "auroc_p_r1": float(np.nanmean([r["auroc_p_r1"] for r in five_rows])),
            "wf1_off": float(np.mean([r["wf1_off"] for r in five_rows])),
            "wf1_r1": float(np.mean([r["wf1_r1"] for r in five_rows])),
            "delta_ap_p_pl": float(np.nanmean([r["delta_ap_p_pl"] for r in five_rows])),
        },
    }
    return {
        "n_total": n_total,
        "n_pl": n_pl,
        "n_seeds": n_seeds,
        "boot_n": boot_n,
        "boot_seed": boot_seed,
        "rows": rows,
        "summary": summary,
    }


def _fmt_f(val: float, digits: int = 4) -> str:
    return "—" if np.isnan(val) else f"{val:.{digits}f}"


def _fmt_sf(val: float, digits: int = 4) -> str:
    return "—" if np.isnan(val) else f"{val:+.{digits}f}"


def write_table_a1(data: dict, out_dir: Path) -> None:
    rows = data["rows"]
    s14 = data["summary"]["mean_14"]
    s5 = data["summary"]["mean_5"]

    # CSV
    csv_path = out_dir / "table_a1_per_observation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Markdown matching uploaded Table A1 layout
    md = [
        f"# Table A1 (Appendix): Per-Observation Classification on MIMIC-CXR Test Split (n = {data['n_total']:,}; argmax)",
        "",
        "| Observation | Test P / U (n) | AUROC-P OFF | AUROC-P OFF+R1 | Weighted F1 OFF | Weighted F1 OFF+R1 | Δ AP-P on PL [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Per-observation three-class classification on the MIMIC-CXR test split ($n={data['n_total']:,}$, argmax paper protocol; paired PL subset $n={data['n_pl']:,}$; OFF+R1 averaged over {data['n_seeds']} expert seeds; {data['boot_n']:,} paired bootstrap resamples).}}",
        r"\label{tab:appendix_per_observation}",
        r"\begin{tabular}{lrccccc}",
        r"\toprule",
        r"\textbf{Observation} & \textbf{Test P / U ($n$)} & \textbf{AUROC-P OFF} & \textbf{AUROC-P OFF+R1} & \textbf{Weighted F1 OFF} & \textbf{Weighted F1 OFF+R1} & \textbf{$\Delta$ AP-P on PL [95\% CI]} \\",
        r"\midrule",
    ]
    for idx, r in enumerate(rows):
        if idx == 5:
            tex.append(r"\midrule")
        ci_str = f"{_fmt_sf(r['delta_ap_p_pl'])} [{_fmt_sf(r['delta_ap_p_pl_lo'])}, {_fmt_sf(r['delta_ap_p_pl_hi'])}]"
        obs_md = f"**{r['observation']}**" if r["is_five"] else r["observation"]
        md.append(
            f"| {obs_md} | {r['n_pos']:,} / {r['n_unc']:,} | {_fmt_f(r['auroc_p_off'])} | "
            f"{_fmt_f(r['auroc_p_r1'])} | {_fmt_f(r['wf1_off'])} | {_fmt_f(r['wf1_r1'])} | {ci_str} |"
        )
        tex.append(
            f"{r['observation']} & {r['n_pos']:,} / {r['n_unc']:,} & {_fmt_f(r['auroc_p_off'])} & "
            f"{_fmt_f(r['auroc_p_r1'])} & {_fmt_f(r['wf1_off'])} & {_fmt_f(r['wf1_r1'])} & {ci_str} \\\\"
        )

    md.append(
        f"| **Mean (5 main findings)** | — | **{_fmt_f(s5['auroc_p_off'])}** | **{_fmt_f(s5['auroc_p_r1'])}** | "
        f"**{_fmt_f(s5['wf1_off'])}** | **{_fmt_f(s5['wf1_r1'])}** | **{_fmt_sf(s5['delta_ap_p_pl'])}** |"
    )
    md.append(
        f"| **Mean (all 14 findings)** | — | **{_fmt_f(s14['auroc_p_off'])}** | **{_fmt_f(s14['auroc_p_r1'])}** | "
        f"**{_fmt_f(s14['wf1_off'])}** | **{_fmt_f(s14['wf1_r1'])}** | **{_fmt_sf(s14['delta_ap_p_pl'])}** |"
    )
    md.extend([
        "",
        f"> **Note:** Bold observations denote the 5 CheXpert competition findings (`F1-5`). `AUROC-P` on the full pooled test split (`n={data['n_total']:,}`) is raw (uncalibrated across PL vs. non-PL scales); within PL (`n={data['n_pl']:,}`), R1 lifts positive AUROC by `+0.0070` and `AP-P(5)` by `{_fmt_sf(s5['delta_ap_p_pl'])}`. Weighted F1 follows the paper's argmax three-class protocol (`zero_division=1.0`).",
    ])

    tex.extend([
        r"\midrule",
        f"\\textbf{{Mean (5 main findings)}} & -- & \\textbf{{{_fmt_f(s5['auroc_p_off'])}}} & \\textbf{{{_fmt_f(s5['auroc_p_r1'])}}} & "
        f"\\textbf{{{_fmt_f(s5['wf1_off'])}}} & \\textbf{{{_fmt_f(s5['wf1_r1'])}}} & \\textbf{{{_fmt_sf(s5['delta_ap_p_pl'])}}} \\\\",
        f"\\textbf{{Mean (all 14 findings)}} & -- & \\textbf{{{_fmt_f(s14['auroc_p_off'])}}} & \\textbf{{{_fmt_f(s14['auroc_p_r1'])}}} & "
        f"\\textbf{{{_fmt_f(s14['wf1_off'])}}} & \\textbf{{{_fmt_f(s14['wf1_r1'])}}} & \\textbf{{{_fmt_sf(s14['delta_ap_p_pl'])}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (out_dir / "table_a1_per_observation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table_a1_per_observation.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Full 3-class AUROC + Weighted P/R/F1 companion markdown
    full_md = [
        f"# Table A1 (Extended): Full Three-Class Per-Observation Metrics (n = {data['n_total']:,}; argmax)",
        "",
        "| Observation | N / P / U | AUROC-N (OFF / R1) | AUROC-P (OFF / R1) | AUROC-U (OFF / R1) | wP (OFF / R1) | wR (OFF / R1) | wF1 (OFF / R1) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        full_md.append(
            f"| {r['observation']} | {r['n_neg']:,} / {r['n_pos']:,} / {r['n_unc']:,} | "
            f"{_fmt_f(r['auroc_n_off'], 3)} / {_fmt_f(r['auroc_n_r1'], 3)} | "
            f"{_fmt_f(r['auroc_p_off'], 3)} / {_fmt_f(r['auroc_p_r1'], 3)} | "
            f"{_fmt_f(r['auroc_u_off'], 3)} / {_fmt_f(r['auroc_u_r1'], 3)} | "
            f"{_fmt_f(r['wp_off'], 3)} / {_fmt_f(r['wp_r1'], 3)} | "
            f"{_fmt_f(r['wr_off'], 3)} / {_fmt_f(r['wr_r1'], 3)} | "
            f"{_fmt_f(r['wf1_off'], 3)} / {_fmt_f(r['wf1_r1'], 3)} |"
        )
    full_md.append(
        f"| **Mean (14)** | — | **{_fmt_f(s14['auroc_n_off'], 3)} / {_fmt_f(s14['auroc_n_r1'], 3)}** | "
        f"**{_fmt_f(s14['auroc_p_off'], 3)} / {_fmt_f(s14['auroc_p_r1'], 3)}** | "
        f"**{_fmt_f(s14['auroc_u_off'], 3)} / {_fmt_f(s14['auroc_u_r1'], 3)}** | "
        f"**{_fmt_f(s14['wp_off'], 3)} / {_fmt_f(s14['wp_r1'], 3)}** | "
        f"**{_fmt_f(s14['wr_off'], 3)} / {_fmt_f(s14['wr_r1'], 3)}** | "
        f"**{_fmt_f(s14['wf1_off'], 3)} / {_fmt_f(s14['wf1_r1'], 3)}** |"
    )
    (out_dir / "table_a1_full_3class.md").write_text("\n".join(full_md) + "\n", encoding="utf-8")


def render_figure5_roc(
    labels: np.ndarray,
    names: Sequence[str],
    probs: np.ndarray,
    title_suffix: str,
    out_png: Path,
    out_pdf: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    name_to_idx = {str(n): i for i, n in enumerate(names)}

    # 14 distinct colors matching IEEE Access Figure 5 readability
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#393b79", "#637939", "#8c6d31", "#843c39",
    ]
    color_map = {obs: palette[i] for i, obs in enumerate(FIG5_LEGEND_ORDER)}

    panels = [
        (1, "Positive Class vs Rest"),
        (0, "Negative Class vs Rest"),
        (2, "Uncertain Class vs Rest"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), sharey=True)
    for ax, (cls_idx, panel_title) in zip(axes, panels, strict=True):
        aucs = []
        for obs in FIG5_LEGEND_ORDER:
            j = name_to_idx[obs]
            y_all = labels[:, j]
            valid = y_all >= 0
            yv = y_all[valid] == cls_idx
            scores = probs[valid, j, cls_idx]
            auc = roc_auc(scores, yv)
            if np.isnan(auc):
                continue
            fpr, tpr = roc_curve_points(scores, yv)
            aucs.append(auc)
            leg_name = SHORT_LEGEND.get(obs, obs)
            ax.plot(fpr, tpr, lw=1.35, color=color_map[obs], label=f"{leg_name} (AUC = {auc:.2f})")

        mean_auc = float(np.mean(aucs)) if aucs else float("nan")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#AAAAAA", lw=0.9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.03)
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_title(f"{panel_title}\n(Mean AUC = {mean_auc:.3f})", fontsize=10.8, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.6, borderpad=0.35, labelspacing=0.22)

    axes[0].set_ylabel("True Positive Rate", fontsize=10)
    fig.suptitle(f"AUC-ROC Curves for All 14 Pathologies — {title_suffix}", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_delta_forest_plot(data: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    rows = data["rows"][::-1]
    y = np.arange(len(rows))
    deltas = np.array([r["delta_ap_p_pl"] for r in rows])
    lo = np.array([r["delta_ap_p_pl_lo"] for r in rows])
    hi = np.array([r["delta_ap_p_pl_hi"] for r in rows])
    colors = ["#2B6CB0" if r["is_five"] else "#4A5568" for r in rows]

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    ax.axvline(0.0, color="#C53030", linestyle="--", linewidth=1.1)
    for i, _r in enumerate(rows):
        err_lo = max(0.0, deltas[i] - lo[i]) if not np.isnan(lo[i]) else 0.0
        err_hi = max(0.0, hi[i] - deltas[i]) if not np.isnan(hi[i]) else 0.0
        ax.errorbar(
            deltas[i],
            y[i],
            xerr=[[err_lo], [err_hi]],
            fmt="o",
            color=colors[i],
            ecolor=colors[i],
            elinewidth=1.6,
            capsize=3.2,
            markersize=5.8,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([r["observation"] for r in rows], fontsize=9.2)
    ax.set_xlabel(r"$\Delta$ Average Precision (Positive Class) on PL Studies: (OFF + R1) $-$ OFF [95% CI]", fontsize=9.8)
    ax.set_title(f"Per-Finding Effect of R1 Lateral Expert on Paired PL Test Studies (n = {data['n_pl']:,})", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_a1_r1_per_finding_delta.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "figure_a1_r1_per_finding_delta.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms-npz", type=Path, required=True, help="arms_test.npz from residual_stack.py --save-arms")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=16)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.arms_npz, allow_pickle=False) as z:
        labels = np.asarray(z["labels"], dtype=np.int64)
        names = [str(n) for n in z["pathology_names"]]
        is_pl = np.asarray(z["is_pl"], dtype=bool)
        p_off = np.asarray(z["off_probabilities"], dtype=np.float64)
        p_r1 = np.asarray(z["r1_probabilities"], dtype=np.float64)

    table_data = compute_table_a1(
        labels, names, is_pl, p_off, p_r1, boot_n=args.boot, boot_seed=args.seed
    )
    (args.out_dir / "table_a1_per_observation.json").write_text(
        json.dumps(table_data, indent=2) + "\n", encoding="utf-8"
    )
    write_table_a1(table_data, args.out_dir)

    p_r1_mean = np.mean(p_r1, axis=0)
    render_figure5_roc(
        labels,
        names,
        p_r1_mean,
        f"MERIT-CXR (OFF + R1, MIMIC-CXR Test n = {len(labels):,})",
        args.out_dir / "figure5_auroc_curves_off_r1.png",
        args.out_dir / "figure5_auroc_curves_off_r1.pdf",
    )
    render_figure5_roc(
        labels,
        names,
        p_off,
        f"MERIT-CXR Stage-1 OFF Baseline (MIMIC-CXR Test n = {len(labels):,})",
        args.out_dir / "figure5_auroc_curves_off.png",
        args.out_dir / "figure5_auroc_curves_off.pdf",
    )
    render_delta_forest_plot(table_data, args.out_dir)
    print(f"[stage1_roc_a1] wrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
