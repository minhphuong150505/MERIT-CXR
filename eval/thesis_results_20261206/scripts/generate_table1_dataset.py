#!/usr/bin/env python3
"""Generate Table 1 (Dataset Multi-View Breakdown & CheXpert 3-Class Label Distribution).

Computes aggregate-only statistics (zero patient IDs or report text) from the processed
MIMIC-CXR-JPG manifests (Stage-1 full_allviews_v2 and Stage-2 full_allviews_v3) and the
official CheXpert label CSV. Outputs Markdown, CSV, LaTeX, JSON summary, and a summary chart.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

CHEXPERT_ORDER = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)

SHORT_LABEL = {
    "Enlarged Cardiomediastinum": "Enlarged Cardio",
}

FRONTAL_VIEWS = {"PA", "AP"}
LATERAL_VIEWS = {"LATERAL", "LL"}


def compute_split_and_label_stats(
    v2_dir: Path,
    v3_dir: Path | None,
    chexpert_csv: Path,
) -> dict:
    chex = pd.read_csv(chexpert_csv)
    chex_cols = ["subject_id", "study_id", *CHEXPERT_ORDER]
    chex = chex[chex_cols].drop_duplicates(subset=["subject_id", "study_id"])
    has_any = chex[list(CHEXPERT_ORDER)].notna().any(axis=1)
    chex_labelled = chex.loc[has_any].copy()

    splits_out: dict[str, dict] = {}
    labels_out: dict[str, dict] = {
        f: {"ignore": {}, "negative": {}, "image_ignore": {}} for f in CHEXPERT_ORDER
    }

    for sp in ("train", "val", "test"):
        df2 = pd.read_csv(
            v2_dir / f"{sp}.csv",
            usecols=["subject_id", "study_id", "ViewPosition", "target_valid"],
        )
        vp = df2["ViewPosition"].fillna("UNKNOWN").astype(str)
        n_images = int(len(df2))
        n_ap = int((vp == "AP").sum())
        n_pa = int((vp == "PA").sum())
        n_lat = int((vp == "LATERAL").sum())
        n_ll = int((vp == "LL").sum())
        n_other_img = int(n_images - (n_ap + n_pa + n_lat + n_ll))

        studies_df = df2[["subject_id", "study_id"]].drop_duplicates()
        n_studies = int(len(studies_df))
        has_front = vp.isin(FRONTAL_VIEWS).groupby(df2["study_id"]).any()
        has_lat = vp.isin(LATERAL_VIEWS).groupby(df2["study_id"]).any()
        pl_studies = int((has_front & has_lat).sum())
        frontal_only = int((has_front & ~has_lat).sum())
        lat_only = int((~has_front & has_lat).sum())
        other_studies = int((~has_front & ~has_lat).sum())

        s2_valid = None
        if v3_dir is not None and (v3_dir / f"{sp}.csv").is_file():
            df3 = pd.read_csv(v3_dir / f"{sp}.csv", usecols=["study_id", "target_valid"])
            s2_valid = int(df3.groupby("study_id")["target_valid"].any().sum())
        else:
            s2_valid = int(df2.groupby("study_id")["target_valid"].any().sum())

        merged_study = studies_df.merge(chex_labelled, on=["subject_id", "study_id"], how="inner")
        n_labelled = int(len(merged_study))
        n_unlabelled = int(n_studies - n_labelled)

        merged_img = df2[["subject_id", "study_id"]].merge(
            chex_labelled, on=["subject_id", "study_id"], how="inner"
        )

        splits_out[sp] = {
            "images": n_images,
            "ap_images": n_ap,
            "pa_images": n_pa,
            "frontal_images": n_ap + n_pa,
            "lateral_images": n_lat,
            "ll_images": n_ll,
            "lateral_total_images": n_lat + n_ll,
            "other_images": n_other_img,
            "studies": n_studies,
            "labelled_studies": n_labelled,
            "unlabelled_studies": n_unlabelled,
            "pl_studies": pl_studies,
            "frontal_only_studies": frontal_only,
            "lateral_only_studies": lat_only,
            "other_studies": other_studies,
            "stage2_valid_studies": s2_valid,
        }

        for finding in CHEXPERT_ORDER:
            col_s = merged_study[finding]
            p_s = int((col_s == 1.0).sum())
            n_s = int((col_s == 0.0).sum())
            u_s = int((col_s == -1.0).sum())
            blank_s = int(col_s.isna().sum())
            labels_out[finding]["ignore"][sp] = {"pos": p_s, "neg": n_s, "unc": u_s}
            labels_out[finding]["negative"][sp] = {"pos": p_s, "neg": n_s + blank_s, "unc": u_s}

            col_i = merged_img[finding]
            labels_out[finding]["image_ignore"][sp] = {
                "pos": int((col_i == 1.0).sum()),
                "neg": int((col_i == 0.0).sum()),
                "unc": int((col_i == -1.0).sum()),
            }

    return {"splits": splits_out, "labels": labels_out}


def write_views_tables(splits: dict, out_dir: Path) -> None:
    rows = []
    for sp in ("train", "val", "test"):
        s = splits[sp]
        pl_pct = 100.0 * s["pl_studies"] / max(s["studies"], 1)
        rows.append({
            "Split": sp.capitalize(),
            "Total Images": s["images"],
            "Frontal (PA+AP)": s["frontal_images"],
            "Lateral (LAT+LL)": s["lateral_total_images"],
            "Other Views": s["other_images"],
            "Total Studies": s["studies"],
            "Labelled Studies": s["labelled_studies"],
            "PL (Frontal+Lat)": f"{s['pl_studies']:,} ({pl_pct:.1f}%)",
            "Frontal-Only": s["frontal_only_studies"],
            "Stage-2 Valid FINDINGS": s["stage2_valid_studies"],
        })

    # CSV
    csv_path = out_dir / "table1_dataset_views.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Markdown
    md_lines = [
        "# Table 1a: MERIT-CXR Multi-View MIMIC-CXR-JPG Split & View Distribution",
        "",
        "| Split | Total Images | Frontal (PA+AP) | Lateral (LAT+LL) | Other Views | Total Studies | CheXpert Labelled | Paired PL (Frontal+Lat) | Frontal-Only | Stage-2 Valid `FINDINGS` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in ("train", "val", "test"):
        s = splits[sp]
        pl_pct = 100.0 * s["pl_studies"] / max(s["studies"], 1)
        md_lines.append(
            f"| {sp.capitalize()} | {s['images']:,} | {s['frontal_images']:,} | {s['lateral_total_images']:,} | "
            f"{s['other_images']:,} | {s['studies']:,} | {s['labelled_studies']:,} | "
            f"{s['pl_studies']:,} ({pl_pct:.1f}%) | {s['frontal_only_studies']:,} | {s['stage2_valid_studies']:,} |"
        )
    tot_img = sum(splits[sp]["images"] for sp in ("train", "val", "test"))
    tot_f = sum(splits[sp]["frontal_images"] for sp in ("train", "val", "test"))
    tot_l = sum(splits[sp]["lateral_total_images"] for sp in ("train", "val", "test"))
    tot_o = sum(splits[sp]["other_images"] for sp in ("train", "val", "test"))
    tot_st = sum(splits[sp]["studies"] for sp in ("train", "val", "test"))
    tot_lb = sum(splits[sp]["labelled_studies"] for sp in ("train", "val", "test"))
    tot_pl = sum(splits[sp]["pl_studies"] for sp in ("train", "val", "test"))
    tot_fo = sum(splits[sp]["frontal_only_studies"] for sp in ("train", "val", "test"))
    tot_s2 = sum(splits[sp]["stage2_valid_studies"] for sp in ("train", "val", "test"))
    md_lines.append(
        f"| **Total** | **{tot_img:,}** | **{tot_f:,}** | **{tot_l:,}** | **{tot_o:,}** | "
        f"**{tot_st:,}** | **{tot_lb:,}** | **{tot_pl:,} ({100.0 * tot_pl / max(tot_st, 1):.1f}%)** | "
        f"**{tot_fo:,}** | **{tot_s2:,}** |"
    )
    md_lines.extend([
        "",
        "> **Note on PL indexing:** Raw study presence counts (`PA/AP` + `LATERAL/LL`) give `103,239 / 800 / 1,199` studies (train/val/test). Under `build_study_index` (`anchor_priority=[PA, AP, lateral]`, `max_aux_views=1`), paired PL counts are `103,062 / 797 / 1,196`.",
    ])
    (out_dir / "table1_dataset_views.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{MERIT-CXR multi-view MIMIC-CXR-JPG split statistics (images and studies, zero patient overlap across splits).}",
        r"\label{tab:dataset_views}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Split & Images & Frontal & Lateral & Other & Studies & Labelled & Paired PL & Frontal-Only & Stage-2 Valid \\",
        r"\midrule",
    ]
    for sp in ("train", "val", "test"):
        s = splits[sp]
        pl_pct = 100.0 * s["pl_studies"] / max(s["studies"], 1)
        tex_lines.append(
            f"{sp.capitalize()} & {s['images']:,} & {s['frontal_images']:,} & {s['lateral_total_images']:,} & "
            f"{s['other_images']:,} & {s['studies']:,} & {s['labelled_studies']:,} & "
            f"{s['pl_studies']:,} ({pl_pct:.1f}\\%) & {s['frontal_only_studies']:,} & {s['stage2_valid_studies']:,} \\\\"
        )
    tex_lines.extend([
        r"\midrule",
        f"\\textbf{{Total}} & \\textbf{{{tot_img:,}}} & \\textbf{{{tot_f:,}}} & \\textbf{{{tot_l:,}}} & "
        f"\\textbf{{{tot_o:,}}} & \\textbf{{{tot_st:,}}} & \\textbf{{{tot_lb:,}}} & "
        f"\\textbf{{{tot_pl:,} ({100.0 * tot_pl / max(tot_st, 1):.1f}\\%)}} & \\textbf{{{tot_fo:,}}} & \\textbf{{{tot_s2:,}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (out_dir / "table1_dataset_views.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def write_label_tables(labels: dict, out_dir: Path) -> None:
    def _build_md_and_tex(mode: str, title: str, caption: str, label_tag: str) -> tuple[str, str, list[dict]]:
        rows = []
        md = [
            f"## {title}",
            "",
            "| Class | Train P | Train N | Train U | Test P | Test N | Test U | Val P | Val N | Val U |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        tex = [
            r"\begin{table}[t]",
            r"\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label_tag}}}",
            r"\begin{tabular}{l|rrr|rrr|rrr}",
            r"\toprule",
            r"\multirow{2}{*}{\textbf{Class}} & \multicolumn{3}{c|}{\textbf{Train}} & \multicolumn{3}{c|}{\textbf{Test}} & \multicolumn{3}{c}{\textbf{Val}} \\",
            r" & \textbf{P} & \textbf{N} & \textbf{U} & \textbf{P} & \textbf{N} & \textbf{U} & \textbf{P} & \textbf{N} & \textbf{U} \\",
            r"\midrule",
        ]
        for finding in CHEXPERT_ORDER:
            disp = SHORT_LABEL.get(finding, finding)
            tr = labels[finding][mode]["train"]
            te = labels[finding][mode]["test"]
            va = labels[finding][mode]["val"]
            rows.append({
                "Class": finding,
                "Mode": mode,
                "Train_P": tr["pos"], "Train_N": tr["neg"], "Train_U": tr["unc"],
                "Test_P": te["pos"], "Test_N": te["neg"], "Test_U": te["unc"],
                "Val_P": va["pos"], "Val_N": va["neg"], "Val_U": va["unc"],
            })
            md.append(
                f"| {disp} | {tr['pos']:,} | {tr['neg']:,} | {tr['unc']:,} | "
                f"{te['pos']:,} | {te['neg']:,} | {te['unc']:,} | "
                f"{va['pos']:,} | {va['neg']:,} | {va['unc']:,} |"
            )
            tex.append(
                f"{disp} & {tr['pos']:,} & {tr['neg']:,} & {tr['unc']:,} & "
                f"{te['pos']:,} & {te['neg']:,} & {te['unc']:,} & "
                f"{va['pos']:,} & {va['neg']:,} & {va['unc']:,} \\\\"
            )
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        return "\n".join(md), "\n".join(tex), rows

    md_ign, tex_ign, rows_ign = _build_md_and_tex(
        "ignore",
        "Table 1b-1: Study-Level CheXpert Labels (Original Labels, Blank Ignored)",
        "Number of MIMIC-CXR-JPG studies for each CheXpert label (original labels, blanks excluded; P: Positive, N: Negative, U: Uncertain).",
        "tab:label_dist_study_ignore",
    )
    md_neg, tex_neg, rows_neg = _build_md_and_tex(
        "negative",
        "Table 1b-2: Study-Level CheXpert Labels Used in Training (Blank Treated as Negative)",
        "Number of MIMIC-CXR-JPG studies for each label under MERIT-CXR training policy (blanks mapped to Negative; P: Positive, N: Negative, U: Uncertain).",
        "tab:label_dist_study_negative",
    )
    md_img, tex_img, rows_img = _build_md_and_tex(
        "image_ignore",
        "Table 1b-3: Image-Level CheXpert Labels Across All Views (Original Labels, Blank Ignored)",
        "Number of MIMIC-CXR-JPG images across all views (including lateral) for each label (P: Positive, N: Negative, U: Uncertain).",
        "tab:label_dist_image_ignore",
    )

    full_md = "\n\n".join([
        "# Table 1b: MIMIC-CXR-JPG Label Distribution (MERIT-CXR Multi-View)",
        md_ign,
        md_neg,
        md_img,
    ]) + "\n"
    (out_dir / "table1_label_distribution.md").write_text(full_md, encoding="utf-8")
    (out_dir / "table1_label_distribution.tex").write_text(
        "\n\n".join([tex_ign, tex_neg, tex_img]) + "\n", encoding="utf-8"
    )

    all_rows = rows_ign + rows_neg + rows_img
    with (out_dir / "table1_label_distribution.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)


def render_table1_figure(summary: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    splits = summary["splits"]
    labels = summary["labels"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Left panel: Study view composition (%) across Train / Val / Test
    sp_names = ["Train", "Val", "Test"]
    sp_keys = ["train", "val", "test"]
    pl_pct = [100.0 * splits[k]["pl_studies"] / max(splits[k]["studies"], 1) for k in sp_keys]
    fo_pct = [100.0 * splits[k]["frontal_only_studies"] / max(splits[k]["studies"], 1) for k in sp_keys]
    oth_pct = [
        100.0 * (splits[k]["lateral_only_studies"] + splits[k]["other_studies"]) / max(splits[k]["studies"], 1)
        for k in sp_keys
    ]

    x = np.arange(len(sp_names))
    width = 0.55
    b1 = ax1.bar(x, pl_pct, width, label="Paired Frontal + Lateral (PL)", color="#2B6CB0")
    b2 = ax1.bar(x, fo_pct, width, bottom=pl_pct, label="Frontal-Only (PA/AP)", color="#90CDF4")
    ax1.bar(
        x,
        oth_pct,
        width,
        bottom=np.array(pl_pct) + np.array(fo_pct),
        label="Lateral-Only / Other",
        color="#CBD5E0",
    )
    for idx in range(len(sp_names)):
        ax1.text(x[idx], pl_pct[idx] / 2, f"{pl_pct[idx]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax1.text(x[idx], pl_pct[idx] + fo_pct[idx] / 2, f"{fo_pct[idx]:.1f}%", ha="center", va="center", color="#1A365D", fontweight="bold", fontsize=9.5)
        ax1.text(x[idx], 102, f"n={splits[sp_keys[idx]]['studies']:,}", ha="center", va="bottom", fontsize=8.8, color="#333333")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sp_names, fontsize=10)
    ax1.set_ylim(0, 113)
    ax1.set_ylabel("Share of Studies (%)", fontsize=10)
    ax1.set_title("(a) Study View Composition (Multi-View)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    _ = (b1, b2)

    # Right panel: Train study counts (Positive vs Uncertain, original labels) sorted by Positive
    order = sorted(CHEXPERT_ORDER, key=lambda f: labels[f]["ignore"]["train"]["pos"])
    y = np.arange(len(order))
    pos_vals = [labels[f]["ignore"]["train"]["pos"] for f in order]
    unc_vals = [labels[f]["ignore"]["train"]["unc"] for f in order]
    neg_exp = [labels[f]["ignore"]["train"]["neg"] for f in order]
    disp = [SHORT_LABEL.get(f, f) for f in order]

    ax2.barh(y, pos_vals, height=0.65, label="Positive (P)", color="#2F855A")
    ax2.barh(y, unc_vals, height=0.65, left=pos_vals, label="Uncertain (U)", color="#DD6B20")
    ax2.barh(y, neg_exp, height=0.65, left=np.array(pos_vals) + np.array(unc_vals), label="Explicit Negative (N)", color="#718096")
    ax2.set_yticks(y)
    ax2.set_yticklabels(disp, fontsize=8.8)
    ax2.set_xlabel("Number of Train Studies (Original CheXpert Mentions)", fontsize=10)
    ax2.set_title("(b) Train-Split Finding Mentions (P / U / Explicit N)", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "table1_view_and_label_distribution.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "table1_view_and_label_distribution.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-dir", type=Path, required=True, help="Stage-1 full_allviews_v2 directory")
    ap.add_argument("--v3-dir", type=Path, default=None, help="Stage-2 full_allviews_v3 directory")
    ap.add_argument("--chexpert-csv", type=Path, required=True, help="mimic-cxr-2.0.0-chexpert.csv(.gz)")
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_split_and_label_stats(args.v2_dir, args.v3_dir, args.chexpert_csv)
    (args.out_dir / "table1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_views_tables(summary["splits"], args.out_dir)
    write_label_tables(summary["labels"], args.out_dir)
    render_table1_figure(summary, args.out_dir)
    print(f"[table1] wrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
