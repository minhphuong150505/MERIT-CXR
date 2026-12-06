<div align="center">

# MERIT-CXR

**M**ulti-view **E**xpert-token **R**eporting with **I**ndication and **T**emporal context

*Three-class chest X-ray abnormality classification and abnormality-guided FINDINGS report generation*
*Built upon [META-CXR](https://doi.org/10.1109/ACCESS.2025.3606961) (Edirisinghe et al., IEEE Access, 2025)*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)](environments/stage1.lock.txt)
[![LLM](https://img.shields.io/badge/LLM-MedGemma%201.5%204B-4285F4)](configs/models/medgemma_qlora.yaml)
[![Dataset](https://img.shields.io/badge/Dataset-MIMIC--CXR--JPG-2E7D32)](docs/guides/installation.md)
[![CI](https://img.shields.io/badge/CI-CPU%20Quality%20Gates-2E7D32)](.github/workflows/ci.yml)

**Live demo: [merit-cxr.vercel.app](https://merit-cxr.vercel.app/)** (illustrative cases and GPU-backed upload when available)

[![Demo](https://img.shields.io/badge/Demo-merit--cxr.vercel.app-0F5257?logo=vercel&logoColor=white)](https://merit-cxr.vercel.app/)

[Overview](#1-overview) · [Contributions](#2-research-contributions) · [Architecture](#3-architecture) · [Results](#5-main-research-results) · [Installation](#7-installation) · [Quick Start](#8-quick-start) · [Structure](#12-repository-structure) · [Limitations](#14-known-limitations) · [License](#17-license) · [Ethics](#18-ethics--responsible-use)

</div>

> [!IMPORTANT]
> **Research code only — not a medical device.** Outputs of MERIT-CXR must not be used for clinical diagnosis, triage, or treatment decisions. See [`ETHICS.md`](ETHICS.md).

---

## 1. Overview

**MERIT-CXR** (**M**ulti-view **E**xpert-token **R**eporting with **I**ndication and **T**emporal context) is a two-stage vision–language research framework for chest X-ray analysis on MIMIC-CXR-JPG:

1. **Stage 1 — Three-Class Abnormality Classification & Visual Token Compression**: Classifies all 14 CheXpert findings as **Negative (0)**, **Positive (1)**, or **Uncertain (2)** using three frozen/selectively-unfrozen vision backbones (`BioViL-T`, `PubMedCLIP`, `MedCLIP-Swin`), **META-Former** (32 query visual tokens), and **MHCAC** (Multi-Head Cross-Attention Classifier).
2. **R1 Lateral Expert (Output-Level Fusion)**: Incorporates lateral radiographs on paired frontal+lateral (`PL`) studies via a separate `MedCLIP-Swin + LoRA` lateral expert fused at the output log-probability level (`z_f = log p_f^OFF + a_f log p_f^lateral + b_f`), leaving single-view studies bit-identical to the frontal model (`OFF`).
3. **Stage 2 — Abnormality- & Context-Guided Report Generation**: Fine-tunes `google/medgemma-1.5-4b-it` (4-bit NF4 + QLoRA) to generate the `FINDINGS` section conditioned on the 32 projected visual tokens, calibrated abnormality cues, clinical indication, and the patient's previous study `FINDINGS`.

---

## 2. Research Contributions

MERIT-CXR extends META-CXR with five concrete engineering and modeling contributions:

| Component | META-CXR (Original Paper) | MERIT-CXR |
|---|---|---|
| **Language model** | Vicuna-7B (8-bit) | **MedGemma 1.5 4B** (4-bit NF4 + QLoRA on language tower) |
| **Lateral view fusion** | Single view only | **R1 Lateral Expert** (`MedCLIP-Swin + LoRA`) via prediction-level log-prob residual stacking on `PL` studies |
| **Clinical & temporal context** | None | **Clinical indication** + strictly earlier **prior `FINDINGS`** (with day delta) |
| **Stage-2 cue training & calibration** | Predicted cues + Eq. 22 ROC thresholds | **Oracle mix** (80% ground-truth / 20% predicted cues during training) + validation-fitted three-class **severity cutpoints** |
| **Stage-1 alignment & evaluation** | BLIP-2 ITC + point estimates | **SigLIP-style ITC + GradCache** (batch 128 in 16 GB VRAM), cleaned `FINDINGS` targets, **95% paired bootstrap CIs**, and **seed-noise bands** |

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph IN["Study Inputs"]
        F["Frontal Radiograph (PA / AP)"]
        L["Lateral Radiograph (if present)"]
        C["Clinical Indication + Prior FINDINGS"]
    end

    subgraph S1["Stage 1 · Representation & 3-Class Classification"]
        E["BioViL-T (448) · PubMedCLIP (224) · MedCLIP-Swin (224)<br/>296 Shared Visual Tokens × 1408-d"]
        Q["META-Former (Q-Former)<br/>32 Visual Tokens"]
        M["MHCAC (6 layers, 8 common + 14 expert tokens)<br/>14 CheXpert Findings × 3 Classes (N / P / U)"]
        X["R1 Lateral Expert<br/>MedCLIP-Swin + LoRA"]
        R["R1 Output Residual Stacking<br/>z_f = log p_OFF + a_f log p_lat + b_f (0 <= a_f <= 3)"]
    end

    subgraph S2["Stage 2 · Report Generation"]
        P["Abnormality- & Context-Guided Prompt<br/>32 Projected Visual Tokens + Calibrated P/N/U Cues + Context"]
        G["MedGemma 1.5 4B<br/>4-bit NF4 + QLoRA (beam=4, lp=2.0)"]
    end

    F --> E
    E --> Q
    E --> M
    L --> X
    M --> R
    X --> R
    R --> O1["3-Class Predictions (14 × 3)"]
    R -->|"Val-calibrated cues"| P
    Q -->|"Linear visual projector"| P
    C --> P
    P --> G
    G --> O2["Generated FINDINGS Report"]

    classDef out fill:#d7f0dd,stroke:#2e7d32,color:#111
    classDef new fill:#ffd9a0,stroke:#c77700,color:#111
    class O1,O2 out
    class L,C,X,R new
```

*Orange blocks highlight MERIT-CXR additions over META-CXR; green blocks mark final outputs. Feature-level multi-view `ViewFusionModule` is retained in `src/merit_cxr/models/fusion/view_fusion.py` as a separate research ablation and is distinct from prediction-level R1 (`src/merit_cxr/models/fusion/r1.py`).*

### Pipeline Execution Flow

```mermaid
flowchart LR
    A["1. preprocess<br/>Study-level CSVs"] --> B["2. train stage1<br/>Phases 1a -> 1b -> 1c (OFF)"]
    B --> C["3. calibrate<br/>Val cutpoints / Eq. 22"]
    C --> D["4. train lateral<br/>Swin+LoRA + R1 fit"]
    D --> E["5. train stage2<br/>MedGemma 4B QLoRA"]
    E --> F["6. generate & evaluate<br/>NLG + CheXbert + Bootstrap"]
```

---

## 4. Relationship with META-CXR

MERIT-CXR builds directly on the ideas, overall architecture, and initial codebase of:

> D. Edirisinghe, W. Nimalsiri, M. Hennayake, D. Meedeniya, and G. Lim,
> **"Chest X-Ray Report Generation Using Abnormality Guided Vision Language Model,"**
> *IEEE Access*, vol. 13, pp. 157651–157673, 2025.
> [Paper (DOI)](https://doi.org/10.1109/ACCESS.2025.3606961) · [Upstream Code](https://github.com/DasithEdirisinghe/META-CXR)

MERIT-CXR is an **independent research extension**, not an official release of the META-CXR authors. Vendored upstream Salesforce LAVIS code lives in [`third_party/lavis/`](third_party/lavis/) under its original BSD-3-Clause license ([`third_party/README.md`](third_party/README.md)).

---

## 5. Main Research Results

All numbers below are evaluated on the official **MIMIC-CXR-JPG test split**. Brackets `[low, high]` report 95% study-level bootstrap confidence intervals.

### 5.1 Stage 1 — Three-Class Classification (Test `n = 3,269`, Paper Protocol: Argmax)

| Metric | META-CXR (Paper) | OFF (No R1) | **MERIT-CXR (OFF + R1)** |
|---|:---:|:---:|:---:|
| Weighted Precision (14 findings) | **0.87** | 0.846 | 0.838 `[0.834, 0.843]` |
| Weighted Recall (14 findings) | 0.78 | 0.781 | **0.801** `[0.797, 0.805]` |
| Weighted F1 (14 findings) | 0.73 | 0.774 | **0.793** `[0.789, 0.797]` |
| Mean Weighted F1-5 | **0.701** | 0.656 | 0.692 `[0.684, 0.701]` |
| AUROC — Negative | — | 0.777 | 0.769 |
| AUROC — Positive | — | 0.786 | 0.777 |
| AUROC — Uncertain | — | 0.645 | 0.666 |

- **Interpretation**: R1 lifts weighted F1 by **+0.019** `[+0.017, +0.021]` and F1-5 by **+0.037** `[+0.033, +0.041]` over OFF, primarily via a precision-for-recall trade-off rather than a pooled positive AUROC gain. Detailed report: [`docs/results/stage1_argmax_report_2026-11-27.md`](docs/results/stage1_argmax_report_2026-11-27.md).

### 5.2 Stage 2 — Report Generation (Test `n = 2,800` valid `FINDINGS`, Beam Search 4 / lp 2.0)

> [!WARNING]
> **Non-equivalent comparison with META-CXR.** MERIT-CXR (B and C) conditions Stage 2 on clinical indication and prior study `FINDINGS`, whereas META-CXR does not. Under the paper's input configuration **(A, A+R1)** without clinical context, our MedGemma 4B run scores **lower** than the published META-CXR numbers. Do not interpret (C) vs. META-CXR as proof of a stronger visual channel.

| Metric | META-CXR (Paper) | (A) Paper Inputs (`a_paper_inputs`) | (A+R1) Paper Inputs + R1 Cues (`a_paper_r1`) | (B) OFF + Context (`b_off_context`) | **(C) MERIT-CXR Full (`c_r1_context`)** |
|---|:---:|:---:|:---:|:---:|:---:|
| BLEU-1 | 0.390 | 0.363 | 0.371 | 0.441 | **0.442** |
| BLEU-4 | 0.102 | 0.100 | 0.104 | 0.195 | **0.196** |
| METEOR | 0.173 | 0.143 | 0.145 | 0.193 | **0.194** |
| ROUGE-L | 0.280 | 0.268 | 0.269 | 0.357 | **0.358** |
| CIDEr | 0.291 | 0.160 | 0.146 | 0.431 | **0.437** |
| BERTScore (`distilroberta-base`, rescaled) | 0.426 | 0.371 | 0.375 | 0.469 | **0.471** |
| CheXbert Micro F1-14 | — | 0.493 | 0.499 | 0.556 | **0.565** |
| CheXbert Macro F1-14 | 0.428\* | 0.318 | 0.324 | 0.427 | 0.427 |
| CheXbert Micro F1-5 | — | 0.543 | 0.548 | 0.599 | **0.607** |
| CheXbert Macro F1-5 | — | 0.475 | 0.480 | 0.536 | 0.536 |

<sub>\*Paper uses the CheXpert labeler; MERIT-CXR uses CheXbert (`f1chexbert`), so macro F1-14 is an approximate comparison.</sub>

**Paired Ablation Breakdown (`n = 2,800`, Seed Noise Band: BERTScore `0.0054`, CheXbert Micro F1-14 `0.0192`)**:

| Comparison | BERTScore Delta | CheXbert Micro F1-14 Delta | Conclusion |
|---|:---:|:---:|---|
| Stage-2 change bundle (`B − A`) | **+0.098** `[+0.092, +0.104]` | **+0.063** `[+0.052, +0.074]` | Clear gain, far above seed noise (measured as a bundle) |
| Adding R1 cues (`C − B`) | +0.002 `[-0.001, +0.005]` | +0.008 `[+0.001, +0.016]` | Within single-seed noise band; not claimed as an NLG improvement |
| Adding R1 cues without context (`A+R1 − A`) | +0.004 `[+0.001, +0.007]` | +0.006 `[-0.001, +0.014]` | Within single-seed noise band; not claimed as an NLG improvement |

### 5.3 Feature-Level View Fusion (Ablation)

Feature-level multi-view fusion (`configs/experiments/view_fusion.yaml`) is preserved for ongoing research. Across evaluated seeds, turning feature-level fusion ON has not yet consistently beaten OFF; therefore the reported MERIT-CXR main pipeline uses `OFF + R1`.

---

## 6. Dataset Requirements & Privacy

MERIT-CXR uses the official study-level splits of **MIMIC-CXR-JPG** (`222,758` train / `1,808` val / `3,269` test studies; `2,800` test studies with valid `FINDINGS`; zero patient overlap across splits).

> [!CAUTION]
> **PhysioNet DUA Compliance:** MIMIC-CXR-JPG is credentialed data. This repository contains **zero** radiographs, raw clinical reports, split CSVs, feature caches, patient-level predictions, or model checkpoints. Obtain access via [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/) and accept the [MedGemma license](https://huggingface.co/google/medgemma-1.5-4b-it) on Hugging Face. Never commit derived artifacts.

---

## 7. Installation

See [`docs/guides/installation.md`](docs/guides/installation.md) for full CUDA/RTX-50 and CheXbert environment details.

```bash
git clone https://github.com/minhphuong150505/MERIT-CXR.git
cd MERIT-CXR

python3.11 -m venv .venv
source .venv/bin/activate

# 1. Install PyTorch matching your GPU/CUDA driver (e.g., cu129 for RTX 50-series)
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu129

# 2. Install locked Stage-1 + Stage-2 dependencies
pip install -r environments/stage2.lock.txt

# 3. Install MERIT-CXR package and unified CLI
pip install --no-deps --no-build-isolation -e .

# 4. Configure private local paths (git-ignored)
cp configs/paths.example.yaml configs/paths.yaml
cp .env.example .env
```

---

## 8. Quick Start

Verify installation, CLI, and CPU quality gates without a GPU or dataset:

```bash
python -m merit_cxr --help
python -m merit_cxr train stage2 --config configs/experiments/c_r1_context.yaml --dry-run
make check
```

Full walkthrough: [`docs/guides/quickstart.md`](docs/guides/quickstart.md).

---

## 9. Training

```bash
# 1. Preprocess MIMIC-CXR-JPG into study-level train/val/test CSVs
python -m merit_cxr preprocess --config configs/data/mimic_cxr.yaml -- \
  --raw-dir /path/to/mimic-cxr-jpg \
  --reports-root /path/to/mimic-cxr-reports/files \
  --output-dir /path/to/mimic-cxr-jpg/processed/full_allviews_v2

# 2. Train Stage 1 (OFF baseline, phases 1a -> 1b -> 1c)
for ph in phase1a phase1b phase1c; do
  python -m merit_cxr train stage1 \
    --config configs/experiments/c_r1_context.yaml \
    --phase "$ph" \
    --runtime-dir /path/to/runtime
done

# 3. Fit validation-only severity cutpoints (for Stage-2 cues) or Eq. 22 thresholds
python -m merit_cxr calibrate -- \
  --rule cutpoints --predictions /path/to/val_predictions.npz --output /path/to/cutpoints.json

# 4. Train R1 Lateral Expert (MedCLIP-Swin + LoRA) & fit R1 residual stacker
python -m merit_cxr train lateral --config configs/training/lateral.yaml --step expert -- --help
python -m merit_cxr train lateral --config configs/training/lateral.yaml --step fit-fusion -- --help

# 5. Train Stage 2 (MedGemma 1.5 4B QLoRA) — choose preset A, B, or C
python -m merit_cxr train stage2 \
  --config configs/experiments/c_r1_context.yaml \
  --runtime-dir /path/to/runtime
```

Detailed training instructions and legacy command equivalents: [`docs/guides/training.md`](docs/guides/training.md) and [`docs/migrations/path_mapping.md`](docs/migrations/path_mapping.md).

---

## 10. Inference

```bash
# Stage-1 evaluate-only classification predictions
python -m merit_cxr predict \
  --config configs/inference/stage1.yaml \
  --checkpoint /path/to/checkpoint_best.pth \
  --output-dir /path/to/runtime/predictions/stage1

# Stage-2 report generation (beam 4, length penalty 2.0)
python -m merit_cxr generate \
  --config configs/experiments/c_r1_context.yaml -- \
  --adapter /path/to/stage2_adapter \
  --stage1-checkpoint /path/to/stage1_checkpoint_best.pth \
  --output-dir /path/to/runtime/predictions/stage2
```

See [`docs/guides/inference.md`](docs/guides/inference.md).

---

## 11. Evaluation

```bash
# Stage-1 three-class paper-protocol evaluation (argmax + paired bootstrap)
python -m merit_cxr evaluate classification -- \
  --predictions /path/to/test_predictions.npz \
  --output-dir /path/to/runtime/metrics/stage1

# Stage-2 NLG evaluation (BLEU, METEOR, ROUGE-L, CIDEr, BERTScore)
python -m merit_cxr evaluate reporting -- \
  --predictions /path/to/generated_test.jsonl \
  --metrics bleu,rouge,meteor,cider,bertscore \
  --bootstrap-samples 1000 \
  --output-dir /path/to/runtime/metrics/stage2

# Stage-2 CheXbert Clinical Efficacy (isolated CheXbert environment)
python -m merit_cxr evaluate chexbert -- --predictions /path/to/generated_test.jsonl
```

See [`docs/guides/evaluation.md`](docs/guides/evaluation.md).

---

## 12. Repository Structure

```text
MERIT-CXR/
├── README.md                  # Public project overview & results
├── AGENTS.md                  # AI coding agent handbook
├── CONTRIBUTING.md            # Contribution & privacy rules
├── CHANGELOG.md               # Versioned engineering changelog
├── pyproject.toml             # Installable `merit-cxr` package, Ruff, Pyright, Pytest
├── Makefile                   # Developer & CI targets
├── .github/workflows/ci.yml   # CPU CI quality gates
├── configs/                   # Hierarchical configs & experiment presets (A, B, C, View Fusion)
├── environments/              # Locked Stage-1, Stage-2, and CheXbert environments
├── src/merit_cxr/             # Authoritative Python package
│   ├── cli/                   # Unified CLI (preprocess, train, predict, calibrate, generate, evaluate)
│   ├── data/                  # Labels, manifests, clinical/temporal context, preprocessing, transforms
│   ├── models/                # Encoders, META-Former, MHCAC, R1 & View Fusion, MedGemma reporting
│   ├── training/              # Stage-1 3-phase, R1 expert/stacker, Stage-2 QLoRA, losses, GradCache
│   ├── cues/                  # Val calibration, 3-class cue rules, R1 cue override builder
│   ├── prompts/               # Stdlib-only PromptBuilder + paper/context templates
│   ├── inference/             # Feature extraction, classification, report generation
│   ├── evaluation/            # 3-class metrics, NLG, CheXbert, bootstrap, tables
│   ├── explainability/        # Attention capture, rollout, projection, attribution
│   ├── safety/                # Claim parsing, verification, reconciliation
│   └── runtime/               # Lazy config, atomic checkpoints, run manifests, cache validation
├── third_party/lavis/         # Vendored Salesforce LAVIS fork (BSD-3-Clause, untouched style)
├── scripts/                   # Shell launchers & backward-compatible CLI wrappers
├── tests/                     # unit/, integration/, regression/, smoke/, fixtures/ + legacy suite
├── docs/                      # architecture/, guides/, experiments/, results/, migrations/, handoff/
└── demo/                      # Demo website: Next.js (web/, Vercel) + FastAPI (api/, Railway)
```

Full map: [`docs/architecture/code_map.md`](docs/architecture/code_map.md).

---

### Demo website

Live at **https://merit-cxr.vercel.app/**. [`demo/`](demo/README.md) holds the demo site: a Next.js frontend for Vercel and a FastAPI backend for Railway.
The site serves six illustrative cases and benchmark tables. Uploads become available when the training-machine
The GPU service requires passing local view and orientation checks, plus Sonnet review with uploader consent before report generation. See [the demo guide](demo/README.md) and the [GPU setup](demo/gpu/README.md#sonnet-review).

---

## 13. Reproducibility

Every run initialized with `--runtime-dir` creates `<runtime_dir>/runs/<experiment>__<seed>__<run_id>/` containing:
- `config.resolved.yaml`: exact merged configuration with CLI overrides applied.
- `manifest.json`: Git commit hash, random seed, dataset/split metadata, checkpoint references, prompt version, calibration references, Python/PyTorch/Transformers versions.
- Subdirectories for `checkpoints/`, `adapters/`, `calibration/`, `predictions/`, `metrics/`, and `logs/`.

See [`docs/guides/reproducibility.md`](docs/guides/reproducibility.md).

---

## 14. Known Limitations

1. **Non-equivalent Stage-2 comparison**: Clinical indication and prior `FINDINGS` are provided to MERIT-CXR (B/C) but not to META-CXR; under matched inputs (A), MedGemma 4B scores below the published META-CXR results.
2. **R1 vs. ensemble effect**: R1 improves Stage-1 weighted F1 (+0.019) and F1-5 (+0.037) primarily by shifting precision toward recall without increasing pooled positive AUROC; its downstream Stage-2 effect lies within single-seed noise both with context (`C − B`) and under the paper's inputs without context (`A+R1 − A`).
3. **META-Former soft-token collapse**: Probing shows the 32 Q-Former visual tokens collapse toward high pairwise cosine similarity (`~0.9995`), though permutation probes confirm Stage 2 still relies on visual information carried by those tokens.
4. **Feature-level View Fusion**: Early multi-view token fusion has not yet demonstrated reliable cross-seed gains over OFF.
5. **Single-seed full runs**: Full MIMIC-CXR Stage-2 runs are single-seed due to 16 GB single-GPU compute constraints; seed-noise bands were measured separately on pilot/multi-seed checks.
6. **External validation**: Reported results are on MIMIC-CXR-JPG only; cross-hospital clinical generalization has not been validated.

---

## 15. Citation

If you use MERIT-CXR in your research, please cite both this repository and the original META-CXR paper:

```bibtex
@article{edirisinghe2025metacxr,
  title   = {Chest X-Ray Report Generation Using Abnormality Guided Vision Language Model},
  author  = {Edirisinghe, Dasith and Nimalsiri, W. and Hennayake, M. and Meedeniya, D. and Lim, G.},
  journal = {IEEE Access},
  volume  = {13},
  pages   = {157651--157673},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3606961}
}

@software{meritcxr2026,
  title   = {MERIT-CXR: Multi-view Expert-token Reporting with Indication and Temporal Context},
  author  = {Nguyen, Minh Phuong and Le, Nguyen Gia Han},
  year    = {2026},
  url     = {https://github.com/minhphuong150505/MERIT-CXR}
}
```

## 16. Acknowledgements

MERIT-CXR builds on open-source contributions from [META-CXR](https://github.com/DasithEdirisinghe/META-CXR), [Salesforce LAVIS](https://github.com/salesforce/LAVIS) (BSD-3-Clause), [Microsoft BioViL-T (`hi-ml`)](https://github.com/microsoft/hi-ml) (MIT), [PubMedCLIP](https://huggingface.co/flaviagiammarino/pubmed-clip-vit-base-patch32), [MedCLIP](https://github.com/RyanWangZf/MedCLIP), [Google MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it), and PhysioNet [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/). Upstream licenses and copyright attributions are preserved verbatim.

## 17. License

The original MERIT-CXR code is released under the [MIT License](LICENSE).
© 2026 Nguyen Minh Phuong, Le Nguyen Gia Han, Duong Phi Long, and University of Information Technology, Vietnam National University Ho Chi Minh City (UIT, VNU-HCM).

The MIT License does **not** extend to third-party components. Each keeps its own terms; the full list is in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The main ones:

| Component | Terms |
|---|---|
| Salesforce LAVIS (`third_party/lavis/`) | BSD-3-Clause |
| BioViL-T / `hi-ml` (`src/merit_cxr/models/encoders/biovil_t/`) | MIT (Microsoft) |
| Code derived from [META-CXR](https://github.com/DasithEdirisinghe/META-CXR) | No upstream license; all rights remain with the META-CXR authors |
| MedGemma 1.5 4B (downloaded at run time) | [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy) |
| CheXbert labeler weights | Stanford research license; commercial use needs a license from Stanford |
| MIMIC-CXR / MIMIC-CXR-JPG / MS-CXR | PhysioNet Credentialed Health Data License 1.5.0 and Data Use Agreement; never redistributed |
| CheXmask | CC BY 4.0 |

## 18. Ethics & Responsible Use

[`ETHICS.md`](ETHICS.md) covers:

- **Intended use:** research only; any clinical use is excluded, also by MedGemma's HAI-DEF terms.
- **Safety limitations:** the known limitations that matter for safety, including that no subgroup or fairness analysis has been done.
- **Data governance:** credentialed access only, no redistribution of data or derivatives (including trained checkpoints), no re-identification, and local processing only, following PhysioNet's [guidance on MIMIC data with LLMs and online services](https://physionet.org/news/post/llm-responsible-use).
- **Reporting:** the practice used for all reported results.

## 19. Authors & Supervision

- **Authors:** Nguyen Minh Phuong (Nguyễn Minh Phương), Le Nguyen Gia Han (Lê Nguyễn Gia Hân)
- **Supervisor:** MSc. Duong Phi Long
- **Institution:** University of Information Technology (UIT), Vietnam National University Ho Chi Minh City (VNU-HCM)
