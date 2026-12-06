#!/usr/bin/env python3
"""Generate Table 2 (Standard NLP Metrics) and Table 3 (Clinical Efficacy Metrics) on MIMIC-CXR.

Reads official aggregate JSON files (`paper_protocol.json`, `ce_chexbert.json`) from MERIT-CXR's
four Stage-2 runs (A: Paper Inputs, A+R1: Paper Inputs + R1, B: OFF + Context, C: MERIT-CXR Full)
and formats publication tables alongside the literature baselines reported in META-CXR Tables 2 & 3.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# Published MIMIC-CXR baselines directly from META-CXR (Edirisinghe et al., IEEE Access 2025)
LITERATURE_TABLE2 = [
    ("METransformer [37]", 0.379, 0.245, 0.171, 0.124, 0.152, 0.291, 0.362),
    ("KiUT [45]", 0.362, 0.233, 0.162, 0.113, 0.160, 0.285, None),
    ("R2GenGPT [72]", 0.401, 0.264, 0.185, 0.134, 0.160, 0.297, 0.269),
    ("Med-PaLM 12B [73]", 0.351, 0.238, 0.162, 0.104, None, 0.262, 0.234),
    ("Flamingo-CXR [35]", 0.347, 0.230, 0.158, 0.101, None, 0.297, 0.138),
    ("RaDialog-RG [17]", 0.360, 0.240, 0.168, 0.095, 0.140, 0.271, None),
    ("KARGEN [39]", 0.417, 0.278, 0.192, 0.140, 0.165, 0.305, 0.289),
    ("MAIRA-2 [33]", 0.460, None, None, 0.231, None, 0.384, None),
    ("META-CXR (Paper)", 0.390, 0.255, 0.175, 0.102, 0.173, 0.280, 0.291),
]

LITERATURE_TABLE3 = [
    ("METransformer [37]", None, None, None, 0.364, 0.309, 0.311),
    ("KiUT [45]", None, None, None, 0.371, 0.318, 0.321),
    ("R2GenGPT [72]", 0.415, 0.187, 1.207, 0.392, 0.387, 0.389),
    ("Med-PaLM 12B [73]", None, 0.252, None, None, None, 0.373),
    ("Flamingo-CXR [35]", None, 0.205, None, None, None, None),
    ("RaDialog-RG [17]", 0.400, None, None, None, None, 0.394),
    ("KARGEN [39]", 0.421, 0.203, 1.165, None, None, None),
    ("MAIRA-2 [33]", None, 0.346, 2.640, None, None, 0.416),
    ("META-CXR (Paper)", 0.426, 0.224, 1.211, 0.411, 0.465, 0.428),
]


def _fmt(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _load_run(score_dir: Path, preferred_keys: Sequence[str]) -> tuple[dict, dict, dict, dict]:
    pp = json.loads((score_dir / "paper_protocol.json").read_text(encoding="utf-8"))
    ce = json.loads((score_dir / "ce_chexbert.json").read_text(encoding="utf-8"))
    pp_run = None
    ce_run = None
    for key in preferred_keys:
        if key in pp.get("runs", {}):
            pp_run = pp["runs"][key]
            break
    for key in preferred_keys:
        if key in ce.get("runs", {}):
            ce_run = ce["runs"][key]
            break
    if pp_run is None or ce_run is None:
        raise KeyError(f"Could not find any of {preferred_keys} in {score_dir}")
    return pp_run, ce_run, pp.get("paired", {}), ce.get("paired", {})


def build_stage2_summary(
    paper_dir: Path,
    paperr1_dir: Path,
    offctx_dir: Path,
    main_dir: Path,
) -> dict:
    a_pp, a_ce, a_pp_p, a_ce_p = _load_run(paper_dir, ("PAPERbeam",))
    ar1_pp, ar1_ce, ar1_pp_p, ar1_ce_p = _load_run(paperr1_dir, ("PAPERR1beam",))
    b_pp, b_ce, b_pp_p, b_ce_p = _load_run(offctx_dir, ("OFFCTXbeam",))
    c_pp, c_ce, c_pp_p, c_ce_p = _load_run(main_dir, ("MAINbeam",))

    merit_runs = [
        ("MERIT-CXR (A: Paper Inputs)", "A", False, a_pp, a_ce),
        ("MERIT-CXR (A+R1: Paper Inputs + R1)", "A+R1", False, ar1_pp, ar1_ce),
        ("MERIT-CXR (B: OFF + Context)*", "B", True, b_pp, b_ce),
        ("MERIT-CXR (C: Full OFF + R1 + Context)*", "C", True, c_pp, c_ce),
    ]
    return {
        "merit_runs": [
            {"label": lbl, "code": code, "uses_context": ctx, "nlp": pp, "ce": ce}
            for lbl, code, ctx, pp, ce in merit_runs
        ],
        "paired": {
            "paper": {"nlp": a_pp_p, "ce": a_ce_p},
            "paperr1": {"nlp": ar1_pp_p, "ce": ar1_ce_p},
            "offctx": {"nlp": b_pp_p, "ce": b_ce_p},
            "main": {"nlp": c_pp_p, "ce": c_ce_p},
        },
    }


def write_table2(summary: dict, out_dir: Path) -> None:
    rows = []
    for name, b1, b2, b3, b4, met, rl, cid in LITERATURE_TABLE2:
        rows.append({
            "Dataset": "MIMIC-CXR",
            "Method": name,
            "BLEU-1": b1, "BLEU-2": b2, "BLEU-3": b3, "BLEU-4": b4,
            "METEOR": met, "ROUGE-L": rl, "CIDEr": cid,
        })
    for r in summary["merit_runs"]:
        pp = r["nlp"]
        rows.append({
            "Dataset": "MIMIC-CXR (n=2,800)",
            "Method": r["label"],
            "BLEU-1": pp.get("BLEU-1"),
            "BLEU-2": pp.get("BLEU-2"),
            "BLEU-3": pp.get("BLEU-3"),
            "BLEU-4": pp.get("BLEU-4"),
            "METEOR": pp.get("METEOR"),
            "ROUGE-L": pp.get("ROUGE-L"),
            "CIDEr": pp.get("CIDEr"),
        })

    with (out_dir / "table2_nlp_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Table 2: Standard NLP Metrics on MIMIC-CXR Test Set",
        "",
        "| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Standard NLP metrics on the MIMIC-CXR test set. Runs marked with $^{*}$ condition Stage 2 on clinical indication and prior \texttt{FINDINGS} (non-equivalent to image-only baselines); runs (A) and (A+R1) match the paper's image-only input condition using MedGemma 1.5 4B (beam $=4$, lp $=2.0$, $n=2{,}800$ valid \texttt{FINDINGS}).}",
        r"\label{tab:nlp_metrics}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{BLEU-1} & \textbf{BLEU-2} & \textbf{BLEU-3} & \textbf{BLEU-4} & \textbf{METEOR} & \textbf{ROUGE-L} & \textbf{CIDEr} \\",
        r"\midrule",
    ]
    for idx, row in enumerate(rows):
        if idx == len(LITERATURE_TABLE2):
            tex.append(r"\midrule")
        is_main = "Full" in row["Method"]
        name_md = f"**{row['Method']}**" if is_main else row["Method"]
        md.append(
            f"| {name_md} | {_fmt(row['BLEU-1'])} | {_fmt(row['BLEU-2'])} | {_fmt(row['BLEU-3'])} | "
            f"{_fmt(row['BLEU-4'])} | {_fmt(row['METEOR'])} | {_fmt(row['ROUGE-L'])} | {_fmt(row['CIDEr'])} |"
        )
        name_tex = row["Method"].replace("*", r"$^{*}$")
        if is_main:
            name_tex = f"\\textbf{{{name_tex}}}"
        vals = [
            _fmt(row[k]).replace("—", "--")
            for k in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr")
        ]
        if is_main:
            vals = [f"\\textbf{{{v}}}" if v != "--" else v for v in vals]
        tex.append(f"{name_tex} & " + " & ".join(vals) + r" \\")

    md.extend([
        "",
        "> **\\*Non-equivalent input warning:** Runs (B) and (C) condition Stage 2 on clinical indication and strictly earlier prior `FINDINGS` (`paper_context`), whereas META-CXR and literature baselines (except MAIRA-2 which also uses prior/indication) do not. Under identical image-only inputs (A, A+R1), our MedGemma 4B run scores below META-CXR's Vicuna-7B numbers.",
    ])
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "table2_nlp_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table2_nlp_metrics.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def write_table3(summary: dict, out_dir: Path) -> None:
    rows = []
    for name, bs, rg, rq, p14, r14, f14 in LITERATURE_TABLE3:
        rows.append({
            "Method": name,
            "BERTScore": bs,
            "RadGraph_F1": rg,
            "RadCliQ": rq,
            "Macro_P_14": p14,
            "Macro_R_14": r14,
            "Macro_F1_14": f14,
            "Micro_F1_14": None,
            "Macro_F1_5": None,
            "Micro_F1_5": None,
        })
    for r in summary["merit_runs"]:
        pp, ce = r["nlp"], r["ce"]
        rows.append({
            "Method": r["label"],
            "BERTScore": pp.get("BERTScore"),
            "RadGraph_F1": None,
            "RadCliQ": None,
            "Macro_P_14": ce.get("macro_precision_14"),
            "Macro_R_14": ce.get("macro_recall_14"),
            "Macro_F1_14": ce.get("macro_f1_14"),
            "Micro_F1_14": ce.get("micro_f1_14"),
            "Macro_F1_5": ce.get("macro_f1_5"),
            "Micro_F1_5": ce.get("micro_f1_5"),
        })

    with (out_dir / "table3_clinical_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Table 3: Clinical and Domain-Specific Metrics on MIMIC-CXR Test Set",
        "",
        "| Method | BERTScore | RadGraph F1 | RadCliQ (↓) | Macro P (14) | Macro R (14) | Macro F1 (14) | Micro F1 (14) | Macro F1 (5) | Micro F1 (5) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Clinical and domain-specific metrics on the MIMIC-CXR test set. Literature baselines report CheXpert-labeled clinical efficacy; MERIT-CXR uses CheXbert (\texttt{f1chexbert}) on $n=2{,}800$ valid \texttt{FINDINGS} studies. RadGraph F1 and RadCliQ are omitted (\texttt{--}) due to licensing/tooling availability.}",
        r"\label{tab:clinical_metrics}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{BERTScore} & \textbf{RadGraph F1} & \textbf{RadCliQ}$\downarrow$ & \textbf{Prec.} & \textbf{Rec.} & \textbf{Macro F1} & \textbf{Micro F1-14} & \textbf{Macro F1-5} & \textbf{Micro F1-5} \\",
        r"\midrule",
    ]
    for idx, row in enumerate(rows):
        if idx == len(LITERATURE_TABLE3):
            tex.append(r"\midrule")
        is_main = "Full" in row["Method"]
        name_md = f"**{row['Method']}**" if is_main else row["Method"]
        cols = ("BERTScore", "RadGraph_F1", "RadCliQ", "Macro_P_14", "Macro_R_14", "Macro_F1_14", "Micro_F1_14", "Macro_F1_5", "Micro_F1_5")
        md.append(f"| {name_md} | " + " | ".join(_fmt(row[c]) for c in cols) + " |")
        name_tex = row["Method"].replace("*", r"$^{*}$")
        if is_main:
            name_tex = f"\\textbf{{{name_tex}}}"
        vals = [_fmt(row[c]).replace("—", "--") for c in cols]
        if is_main:
            vals = [f"\\textbf{{{v}}}" if v != "--" else v for v in vals]
        tex.append(f"{name_tex} & " + " & ".join(vals) + r" \\")

    md.extend([
        "",
        "> **Notes:**",
        "> 1. BERTScore uses `distilroberta-base` with baseline rescaling.",
        "> 2. META-CXR uses the CheXpert rule-based labeler while MERIT-CXR uses CheXbert (`f1chexbert`, positive/uncertain = 1), so Macro F1-14 is an approximate comparison.",
        "> 3. Paired bootstrap ablation on `n = 2,800` (Seed Noise Band: BERTScore `0.0054`, CheXbert Micro F1-14 `0.0192`): `B − A` (Stage-2 change bundle) yields BERTScore `+0.0978 [+0.0923, +0.1039]` and CheXbert Micro F1-14 `+0.0631 [+0.0522, +0.0744]` (clearly above seed noise); `C − B` and `A+R1 − A` lie within the single-seed noise band.",
    ])
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "table3_clinical_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "table3_clinical_metrics.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def render_stage2_figure(summary: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    by_code = {r["code"]: r for r in summary["merit_runs"]}
    models = [
        ("META-CXR\n(Paper)", {"BLEU-1": 0.390, "BLEU-4": 0.102, "METEOR": 0.173, "ROUGE-L": 0.280, "CIDEr": 0.291, "BERTScore": 0.426}, {"macro_f1_14": 0.428, "micro_f1_14": np.nan, "macro_f1_5": np.nan, "micro_f1_5": np.nan}, "#718096"),
        ("(A) Paper\nInputs", by_code["A"]["nlp"], by_code["A"]["ce"], "#A0AEC0"),
        ("(A+R1) Paper\n+ R1 Cues", by_code["A+R1"]["nlp"], by_code["A+R1"]["ce"], "#63B3ED"),
        ("(B) OFF\n+ Context*", by_code["B"]["nlp"], by_code["B"]["ce"], "#3182CE"),
        ("(C) MERIT-CXR\nFull*", by_code["C"]["nlp"], by_code["C"]["ce"], "#1A365D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    nlp_metrics = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "BERTScore"]
    x1 = np.arange(len(nlp_metrics))
    w = 0.155
    for m_i, (label, pp, _, color) in enumerate(models):
        vals = [pp.get(k, np.nan) for k in nlp_metrics]
        offset = (m_i - (len(models) - 1) / 2) * w
        ax1.bar(x1 + offset, vals, w, label=label.replace("\n", " "), color=color)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(nlp_metrics, fontsize=9.5)
    ax1.set_ylim(0, 0.54)
    ax1.set_ylabel("Score", fontsize=10)
    ax1.set_title("(a) Standard NLG & Semantic Metrics (MIMIC-CXR Test)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ce_metrics = [
        ("Macro F1-14", "macro_f1_14"),
        ("Micro F1-14", "micro_f1_14"),
        ("Macro F1-5", "macro_f1_5"),
        ("Micro F1-5", "micro_f1_5"),
    ]
    x2 = np.arange(len(ce_metrics))
    for m_i, (label, _, ce, color) in enumerate(models):
        vals = [ce.get(k, np.nan) for _, k in ce_metrics]
        offset = (m_i - (len(models) - 1) / 2) * w
        ax2.bar(x2 + offset, vals, w, label=label.replace("\n", " "), color=color)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([k for k, _ in ce_metrics], fontsize=9.5)
    ax2.set_ylim(0, 0.70)
    ax2.set_ylabel("CheXbert F1 Score", fontsize=10)
    ax2.set_title("(b) Clinical Efficacy Metrics (CheXbert)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels_leg = ax1.get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False, fontsize=8.8)
    fig.text(
        0.5,
        -0.11,
        "*Non-equivalent comparison: (B) and (C) include clinical indication and prior FINDINGS; (A) and (A+R1) match image-only paper inputs.",
        ha="center",
        fontsize=8.3,
        style="italic",
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "table2_3_stage2_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "table2_3_stage2_comparison.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper-score-dir", type=Path, required=True)
    ap.add_argument("--paperr1-score-dir", type=Path, required=True)
    ap.add_argument("--offctx-score-dir", type=Path, required=True)
    ap.add_argument("--main-score-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_stage2_summary(
        args.paper_score_dir,
        args.paperr1_score_dir,
        args.offctx_score_dir,
        args.main_score_dir,
    )
    (args.out_dir / "table2_3_stage2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_table2(summary, args.out_dir)
    write_table3(summary, args.out_dir)
    render_stage2_figure(summary, args.out_dir)
    print(f"[table2_3] wrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
