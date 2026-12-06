#!/usr/bin/env python3
"""Generate Algorithm 1 (Inference Process of MERIT-CXR) in LaTeX, Markdown, PNG, and PDF.

Updates the original META-CXR Algorithm 1 to reflect MERIT-CXR's complete inference flow:
- Frontal (PA/AP) + optional Lateral radiograph (paired frontal+lateral PL studies)
- Optional clinical indication and strictly earlier prior FINDINGS report
- R1 Lateral Expert (MedCLIP-Swin + LoRA) with output-level residual stacking on PL studies
- Validation-fitted three-class severity cutpoints for Stage-2 abnormality cues
- MedGemma 1.5 4B (4-bit NF4 + QLoRA) with beam search (beam=4, length_penalty=2.0)
- MHCAC stacked cross-attention map extraction for interpretability
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

ALGORITHM_TEX = r"""\begin{algorithm}[t]
\caption{Inference Process of MERIT-CXR}
\label{alg:merit_cxr_inference}
\begin{algorithmic}[1]
\REQUIRE Frontal chest radiograph $\mathbf{X}_{\mathrm{front}}$, optional lateral radiograph $\mathbf{X}_{\mathrm{lat}}$, optional clinical indication $\mathbf{I}$ and prior \texttt{FINDINGS} $\mathbf{R}_{\mathrm{prior}}$
\ENSURE Generated \texttt{FINDINGS} report $\mathbf{R}$, three-class abnormality predictions $\mathbf{F} \in \{\mathrm{N}, \mathrm{P}, \mathrm{U}\}^{14}$, attention maps $\mathbf{A}$
\STATE \textbf{Step 1: Multi-Backbone Visual Feature Extraction (Frontal)}
\STATE $\mathbf{V} \leftarrow$ Extract and project 296 shared visual tokens (1408-d) from $\mathbf{X}_{\mathrm{front}}$ via BioViL-T (448), PubMedCLIP (224), and MedCLIP-Swin (224)
\STATE \textbf{Step 2: Visual Token Compression via META-Former}
\STATE $\mathbf{Q}_M \leftarrow$ Cross-attend $\mathbf{V}$ with 32 learned query embeddings via META-Former (Q-Former)
\STATE \textbf{Step 3: Frontal Three-Class Abnormality Classification via MHCAC (OFF)}
\STATE $\mathbf{E}' \leftarrow$ Extract generalized abnormality features from $\mathbf{V}$ using 8 common expert tokens $\mathbf{E}_{\mathrm{common}}$
\STATE $\mathbf{P} \leftarrow$ Extract 14 finding-specific representations from $\mathbf{E}'$ using specialized expert tokens $\mathbf{Q}$
\STATE $\mathbf{p}^{\mathrm{OFF}} \leftarrow \mathrm{softmax}(\mathrm{MLP}(\mathbf{P})) \in \Delta_3^{14}$ \COMMENT{Negative / Positive / Uncertain probabilities}
\STATE \textbf{Step 4: Output-Level R1 Lateral Expert Residual Stacking (PL Studies Only)}
\IF{$\mathbf{X}_{\mathrm{lat}}$ is available (paired frontal+lateral study)}
    \STATE $\mathbf{p}^{\mathrm{lat}} \leftarrow$ Predict 3-class probabilities from $\mathbf{X}_{\mathrm{lat}}$ using MedCLIP-Swin + LoRA lateral expert (mean over 3 seeds $\times$ 2 folds)
    \STATE $\mathbf{z}_f \leftarrow \log \mathbf{p}_f^{\mathrm{OFF}} + a_f \log \mathbf{p}_f^{\mathrm{lat}} + \mathbf{b}_f,\quad 0 \le a_f \le 3,\; f \in \{1,\dots,14\}$
    \STATE $\mathbf{p} \leftarrow \mathrm{softmax}(\mathbf{z})$
\ELSE
    \STATE $\mathbf{p} \leftarrow \mathbf{p}^{\mathrm{OFF}}$ \COMMENT{Non-PL studies remain bit-identical to OFF}
\ENDIF
\STATE $\mathbf{F}_{\mathrm{argmax}} \leftarrow \arg\max_c \mathbf{p}_{f,c}$ \COMMENT{Stage-1 evaluation under paper protocol}
\STATE $\mathbf{F}_{\mathrm{cue}} \leftarrow$ Apply validation-fitted severity cutpoints $(t_{1,f}, t_{2,f})$ to $\mathbf{p}$ \COMMENT{Stage-2 P/N/U cues}
\STATE \textbf{Step 5: Context- and Abnormality-Guided Soft Prompt Construction}
\STATE $\mathbf{S} \leftarrow$ Concatenate linear-projected visual tokens $W_{\mathrm{proj}}\mathbf{Q}_M$ with structured prompt containing $\mathbf{F}_{\mathrm{cue}}$, indication $\mathbf{I}$, and prior \texttt{FINDINGS} $\mathbf{R}_{\mathrm{prior}}$
\STATE \textbf{Step 6: Radiology Report Generation via MedGemma 1.5 4B (QLoRA)}
\STATE $\mathbf{R} \leftarrow$ Generate \texttt{FINDINGS} report from $\mathbf{S}$ via 4-bit NF4 MedGemma 1.5 4B + LoRA (beam $= 4$, length penalty $= 2.0$, max 256 tokens)
\STATE \textbf{Step 7: Attention Map Extraction}
\STATE $\mathbf{A} \leftarrow$ Retrieve and stack 6-layer cross-attention maps from MHCAC for visual interpretability
\RETURN $\mathbf{R}, \mathbf{F}_{\mathrm{argmax}}, \mathbf{A}$
\end{algorithmic}
\end{algorithm}
"""

ALGORITHM_MD = """# Algorithm 1: Inference Process of MERIT-CXR

**Require:** Frontal chest radiograph **X**_front, optional lateral radiograph **X**_lat, optional clinical indication **I** and strictly earlier prior `FINDINGS` **R**_prior
**Ensure:** Generated `FINDINGS` report **R**, three-class abnormality predictions **F** ∈ {Negative, Positive, Uncertain}^14, stacked attention maps **A**

1. **Step 1: Multi-Backbone Visual Feature Extraction (Frontal)**
2. **V** ← Extract and project 296 shared visual tokens (1408-d) from **X**_front using BioViL-T (448), PubMedCLIP (224), and MedCLIP-Swin (224)
3. **Step 2: Visual Token Compression via META-Former**
4. **Q**_M ← Cross-attend visual tokens **V** with 32 learned query embeddings via META-Former (Q-Former)
5. **Step 3: Frontal Three-Class Abnormality Classification via MHCAC (OFF)**
6. **E′** ← Extract generalized abnormality features from **V** using 8 common expert tokens **E**_common
7. **P** ← Extract 14 finding-specific pooled representations from **E′** using specialized expert tokens **Q**
8. **p**^OFF ← softmax(MLP(**P**)) ∈ Δ_3^14 *(3-class probabilities: Negative / Positive / Uncertain)*
9. **Step 4: Output-Level R1 Lateral Expert Residual Stacking (Paired Frontal+Lateral Studies Only)**
10. **if** **X**_lat is present (PL study) **then**
11. &nbsp;&nbsp;&nbsp;&nbsp;**p**^lat ← Predict 3-class probabilities from **X**_lat via MedCLIP-Swin + LoRA lateral expert (3 seeds × 2 folds)
12. &nbsp;&nbsp;&nbsp;&nbsp;**z**_f ← log **p**_f^OFF + *a*_f log **p**_f^lat + **b**_f, with 0 ≤ *a*_f ≤ 3 fitted on validation PL
13. &nbsp;&nbsp;&nbsp;&nbsp;**p** ← softmax(**z**)
14. **else**
15. &nbsp;&nbsp;&nbsp;&nbsp;**p** ← **p**^OFF *(single-view / non-PL studies remain bit-identical to OFF)*
16. **end if**
17. **F**_argmax ← argmax_c **p**_{f,c} *(Stage-1 paper-protocol classification)*; **F**_cue ← apply validation cutpoints (*t*_{1,f}, *t*_{2,f}) to **p** *(Stage-2 cues)*
18. **Step 5: Context- and Abnormality-Guided Soft Prompt Construction**
19. **S** ← Integrate linearly projected visual tokens *W*_proj **Q**_M with calibrated P/N/U cues **F**_cue, clinical indication **I**, and prior `FINDINGS` **R**_prior
20. **Step 6: Radiology Report Generation via MedGemma 1.5 4B (4-bit NF4 + QLoRA)**
21. **R** ← Generate `FINDINGS` report from **S** via MedGemma 1.5 4B QLoRA (beam search = 4, length penalty = 2.0)
22. **Step 7: Attention Map Extraction**
23. **A** ← Retrieve and stack 6-layer MHCAC cross-attention maps for visual interpretability
24. **return** **R**, **F**_argmax, **A**
"""

RENDER_LINES: list[tuple[str, str, float, bool]] = [
    ("", r"$\mathbf{Require:}$ Frontal radiograph $\mathbf{X}_{\mathrm{front}}$, optional lateral $\mathbf{X}_{\mathrm{lat}}$, optional indication $\mathbf{I}$ & prior $\mathbf{R}_{\mathrm{prior}}$", 0.0, False),
    ("", r"$\mathbf{Ensure:}$ Generated $\mathrm{FINDINGS}$ report $\mathbf{R}$, 3-class findings $\mathbf{F} \in \{\mathrm{N,P,U}\}^{14}$, attention maps $\mathbf{A}$", 0.0, False),
    ("1:", r"$\mathbf{Step\ 1:\ Multi\text{-}Backbone\ Visual\ Feature\ Extraction\ (Frontal)}$", 0.0, True),
    ("2:", r"$\mathbf{V} \leftarrow$ Extract 296 shared visual tokens (1408-d) from $\mathbf{X}_{\mathrm{front}}$ via BioViL-T, PubMedCLIP, MedCLIP-Swin", 0.025, False),
    ("3:", r"$\mathbf{Step\ 2:\ Visual\ Token\ Compression\ via\ META\text{-}Former}$", 0.0, True),
    ("4:", r"$\mathbf{Q}_M \leftarrow$ Cross-attend $\mathbf{V}$ with 32 learned query embeddings via META-Former (Q-Former)", 0.025, False),
    ("5:", r"$\mathbf{Step\ 3:\ Frontal\ Three\text{-}Class\ Classification\ via\ MHCAC\ (OFF)}$", 0.0, True),
    ("6:", r"$\mathbf{E}' \leftarrow$ Extract generalized features from $\mathbf{V}$ using 8 common expert tokens $\mathbf{E}_{\mathrm{common}}$", 0.025, False),
    ("7:", r"$\mathbf{P} \leftarrow$ Extract 14 finding-specific pooled representations from $\mathbf{E}'$ via specialized tokens $\mathbf{Q}$", 0.025, False),
    ("8:", r"$\mathbf{p}^{\mathrm{OFF}} \leftarrow \mathrm{softmax}(\mathrm{MLP}(\mathbf{P})) \in \Delta_3^{14}$  (Negative / Positive / Uncertain)", 0.025, False),
    ("9:", r"$\mathbf{Step\ 4:\ Output\text{-}Level\ R1\ Lateral\ Expert\ Residual\ Stacking\ (PL\ Studies\ Only)}$", 0.0, True),
    ("10:", r"$\mathbf{if}$ lateral view $\mathbf{X}_{\mathrm{lat}}$ is available (paired frontal+lateral study) $\mathbf{then}$", 0.025, False),
    ("11:", r"$\mathbf{p}^{\mathrm{lat}} \leftarrow$ Predict 3-class probs from $\mathbf{X}_{\mathrm{lat}}$ via MedCLIP-Swin + LoRA expert (3 seeds $\times$ 2 folds)", 0.055, False),
    ("12:", r"$\mathbf{z}_f \leftarrow \log \mathbf{p}_f^{\mathrm{OFF}} + a_f \log \mathbf{p}_f^{\mathrm{lat}} + \mathbf{b}_f\;\;(0 \leq a_f \leq 3);\quad \mathbf{p} \leftarrow \mathrm{softmax}(\mathbf{z})$", 0.055, False),
    ("13:", r"$\mathbf{else}\;\;\mathbf{p} \leftarrow \mathbf{p}^{\mathrm{OFF}}$  (non-PL studies remain bit-identical to OFF)", 0.025, False),
    ("14:", r"$\mathbf{F}_{\mathrm{argmax}} \leftarrow \arg\max_c \mathbf{p}_{f,c}$  (Stage-1 scoring);    $\mathbf{F}_{\mathrm{cue}} \leftarrow$ val-calibrated cutpoints on $\mathbf{p}$", 0.025, False),
    ("15:", r"$\mathbf{Step\ 5:\ Context\text{-}\ and\ Abnormality\text{-}Guided\ Soft\ Prompt\ Construction}$", 0.0, True),
    ("16:", r"$\mathbf{S} \leftarrow$ Integrate projected $\mathbf{Q}_M$, calibrated cues $\mathbf{F}_{\mathrm{cue}}$, clinical indication $\mathbf{I}$, and prior $\mathbf{R}_{\mathrm{prior}}$", 0.025, False),
    ("17:", r"$\mathbf{Step\ 6:\ Radiology\ Report\ Generation\ via\ MedGemma\ 1.5\ 4B\ (QLoRA)}$", 0.0, True),
    ("18:", r"$\mathbf{R} \leftarrow$ Generate $\mathrm{FINDINGS}$ from $\mathbf{S}$ via 4-bit NF4 MedGemma 1.5 4B + LoRA (beam = 4, lp = 2.0)", 0.025, False),
    ("19:", r"$\mathbf{Step\ 7:\ Attention\ Map\ Extraction}$", 0.0, True),
    ("20:", r"$\mathbf{A} \leftarrow$ Retrieve and stack 6-layer cross-attention maps from MHCAC for interpretability", 0.025, False),
    ("21:", r"$\mathbf{return}\;\;\mathbf{R},\; \mathbf{F}_{\mathrm{argmax}},\; \mathbf{A}$", 0.0, False),
]


def render_algorithm_figure(out_png: Path, out_pdf: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["mathtext.fontset"] = "cm"

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top_y = 0.965
    header_y = 0.932
    rule2_y = 0.902
    bottom_y = 0.035

    ax.plot([0.02, 0.98], [top_y, top_y], color="black", linewidth=1.6)
    ax.text(
        0.025,
        header_y,
        r"$\mathbf{Algorithm\ 1}$  Inference Process of MERIT-CXR",
        fontsize=12.5,
        va="center",
        ha="left",
        color="#111111",
    )
    ax.plot([0.02, 0.98], [rule2_y, rule2_y], color="black", linewidth=0.9)

    y = 0.872
    step_y = 0.0355
    for lineno, text, indent, is_step in RENDER_LINES:
        if lineno:
            ax.text(0.052, y, lineno, fontsize=9.2, va="center", ha="right", color="#444444")
        x_text = (0.025 if not lineno else 0.068) + indent
        ax.text(
            x_text,
            y,
            text,
            fontsize=9.6 if not is_step else 9.8,
            va="center",
            ha="left",
            color="#111111",
        )
        y -= step_y

    ax.plot([0.02, 0.98], [bottom_y, bottom_y], color="black", linewidth=1.3)
    fig.tight_layout(pad=0.25)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "algorithm1_merit_cxr.tex").write_text(ALGORITHM_TEX.strip() + "\n", encoding="utf-8")
    (args.out_dir / "algorithm1_merit_cxr.md").write_text(ALGORITHM_MD.strip() + "\n", encoding="utf-8")
    render_algorithm_figure(
        args.out_dir / "algorithm1_merit_cxr.png",
        args.out_dir / "algorithm1_merit_cxr.pdf",
    )
    print(f"[algorithm1] wrote outputs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
