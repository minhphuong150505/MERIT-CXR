# Third-Party Notices

MERIT-CXR builds on code, pretrained models and datasets released by others. This file lists each one, the license or
terms it comes under, and what this repository does with it. The project's own license (see [`LICENSE`](LICENSE)) covers
only the code written for MERIT-CXR. **It does not relicense any component listed here.**

Licenses were checked on 2026-12-05 against each upstream source (GitHub license API, Hugging Face model cards and
PhysioNet project pages). Upstream terms can change; the upstream page is authoritative.

## 1. Code included in this repository

| Component | Upstream | License | Where it lives here | Notes |
|---|---|---|---|---|
| Salesforce LAVIS (BLIP-2, Q-Former, runners, datasets) | [salesforce/LAVIS](https://github.com/salesforce/LAVIS) | BSD-3-Clause, © 2022 Salesforce, Inc. | `third_party/lavis/` | Full license text kept in [`third_party/lavis/LICENSE.txt`](third_party/lavis/LICENSE.txt). Files were modified by the META-CXR authors and by this project. |
| HuggingFace / EleutherAI LLaMA modeling code | [huggingface/transformers](https://github.com/huggingface/transformers) | Apache-2.0 | `third_party/lavis/models/blip2_models/modeling_llama_imgemb.py` | Original header kept. Modified to inject image embeddings. Legacy Vicuna path; no caller in the main pipeline. |
| BioViL-T image encoder (`hi-ml-multimodal`) | [microsoft/hi-ml](https://github.com/microsoft/hi-ml) | MIT, © Microsoft Corporation | `src/merit_cxr/models/encoders/biovil_t/` (and shims in `biovil_t/`) | File headers say "See LICENSE in the repo root". That refers to **hi-ml's** license, copied verbatim to [`src/merit_cxr/models/encoders/biovil_t/LICENSE`](src/merit_cxr/models/encoders/biovil_t/LICENSE). |
| META-CXR (Edirisinghe et al., IEEE Access 2025) | [DasithEdirisinghe/META-CXR](https://github.com/DasithEdirisinghe/META-CXR) | **No license file in the upstream repository** (checked at commit `e97d709`, 2025-09-15) | See below | Without a license, the authors keep all rights to their code. These parts are included for academic research with attribution. **They are not covered by this project's `LICENSE`.** Reuse beyond that needs the META-CXR authors' permission. |
| MedCLIP wrapper code | [RyanWangZf/MedCLIP](https://github.com/RyanWangZf/MedCLIP) | No license file; `setup.py` declares "BSD License" | `vision_encoders/medclip/medclip.py` (reached via META-CXR) | Weights: see section 2. |

**Files with substantial META-CXR-authored content.** Line overlap with upstream META-CXR at `e97d709` was measured on
2026-12-05. The files below contain code written by the META-CXR authors and later modified or extended by MERIT-CXR:

- `src/merit_cxr/models/mhcac/classifier.py`: MHCAC, about 30 % of non-trivial lines shared.
- `src/merit_cxr/training/losses/stage1_losses.py`: about 32 %.
- `src/merit_cxr/models/encoders/pubmedclip.py`: about 31 %.
- `third_party/lavis/data/ReportDataset.py`: about 37 %.
- `third_party/lavis/runners/runner_base.py`, `third_party/lavis/tasks/base_task.py`, `third_party/lavis/common/optims.py`: LAVIS files as modified by META-CXR.
- `vision_encoders/medclip/medclip.py`: about 95 %.
- `third_party/lavis/models/blip2_models/blip2_qformer.py`: LAVIS file, heavily rewritten.

The remaining content of these files was written for MERIT-CXR.

## 2. Pretrained models (downloaded at run time, not redistributed)

No model weights are stored in this repository (`.gitignore` blocks `*.pth`, `*.safetensors`, `checkpoints/**`).

| Model | Source | License / terms | Used for |
|---|---|---|---|
| MedGemma 1.5 4B-it | [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) (gated) | [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) and [Prohibited Use Policy](https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy) | Stage-2 report generator (4-bit QLoRA) |
| BLIP-2 pretrained Q-Former (`blip2_pretrained.pth`) | Salesforce LAVIS model zoo | BSD-3-Clause (LAVIS) | Q-Former initialisation |
| BioViL-T | [microsoft/BiomedVLP-BioViL-T](https://huggingface.co/microsoft/BiomedVLP-BioViL-T) | MIT | Stage-1 image encoder |
| CXR-BERT specialized | [microsoft/BiomedVLP-CXR-BERT-specialized](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized) | MIT | Hosts the BioViL (non-temporal) image-weights file that `get_biovil_image_encoder` downloads; the text model is not used |
| PubMedCLIP ViT-B/32 | [flaviagiammarino/pubmed-clip-vit-base-patch32](https://huggingface.co/flaviagiammarino/pubmed-clip-vit-base-patch32) | MIT | Stage-1 image encoder |
| MedCLIP Swin-Tiny | [RyanWangZf/MedCLIP](https://github.com/RyanWangZf/MedCLIP) | No license file; package metadata says BSD | Stage-1 image encoder; R1 lateral expert (LoRA) |
| ResNet-50 ImageNet weights | torchvision | BSD-3-Clause | BioViL-T backbone initialisation |
| RAD-DINO (optional) | [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) | MIT | Optional encoder and probes; off in the main pipeline |
| MedSigLIP-448 (probe only) | [google/medsiglip-448](https://huggingface.co/google/medsiglip-448) (gated) | Health AI Developer Foundations Terms of Use | One frozen-encoder probe (2026-10-31); not in the pipeline |
| distilroberta-base | [distilbert/distilroberta-base](https://huggingface.co/distilbert/distilroberta-base) | Apache-2.0 | BERTScore (paper-protocol setting) |
| CheXbert labeler weights | [stanfordmlgroup/CheXbert](https://github.com/stanfordmlgroup/CheXbert) | Stanford research license (`LICENSE.pdf` in that repo); commercial use needs a license from Stanford | Clinical-efficacy scoring (CheXbert micro / macro F1) |
| Vicuna-7B v1.3 | [lmsys/vicuna-7b-v1.3](https://huggingface.co/lmsys/vicuna-7b-v1.3) | No license field on the model card; LLaMA-based | Named only in legacy code with no caller; not used |

**MedGemma / HAI-DEF obligations.** Fine-tuned Stage-2 adapters are "Model Derivatives" under the HAI-DEF Terms. They are
not distributed from this repository. They also could not be, because they were trained on credentialed MIMIC-CXR data
(section 3). If a derivative is ever shared, the HAI-DEF Terms require three things:
- the Section 3.2 use restrictions must be part of the governing terms;
- modified files must carry a modification notice;
- a `Notice` text file must accompany the release, reading: *"HAI-DEF is provided under and subject to the Health AI
  Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms"*.

## 3. Datasets (credentialed or attributed; never redistributed)

| Dataset | Source | License / terms | Used for |
|---|---|---|---|
| MIMIC-CXR-JPG and MIMIC-CXR reports | [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/) | [PhysioNet Credentialed Health Data License 1.5.0](https://physionet.org/content/mimic-cxr-jpg/view-license/2.1.0/) and [Data Use Agreement 1.5.0](https://physionet.org/content/mimic-cxr-jpg/view-dua/2.1.0/) | All training and evaluation |
| MS-CXR | [PhysioNet](https://physionet.org/content/ms-cxr/) | PhysioNet Credentialed Health Data License 1.5.0 and DUA 1.5.0 | Bounding boxes for the (retired) explanation loss |
| CheXmask | [PhysioNet](https://physionet.org/content/chexmask-cxr-segmentation-data/) | CC BY 4.0 (dataset). The separate code repository [ngaggion/CheXmask-Database](https://github.com/ngaggion/CheXmask-Database) is GPL-3.0 and is **not** included here. | Lung masks for the (retired) explanation loss and crop audit |
| CheXpert validation set | [Stanford ML Group](https://stanfordmlgroup.github.io/competitions/chexpert/) | CheXpert Dataset Research Use Agreement | Prepared for the paper's Table 4 cross-domain check; not run yet |

None of these datasets, and no derivative of them, is in this repository. That covers images, report text, split CSVs,
feature caches, predictions, masks and checkpoints. See [`ETHICS.md`](ETHICS.md) for the data-handling rules.

## 4. Python dependencies

Python packages installed from `environments/*.lock.txt` (PyTorch, Transformers, PEFT, bitsandbytes, timm, scikit-learn,
pycocoevalcap, bert-score, nltk, ...) are used under their own licenses and are not vendored here.
`pycocoevalcap` comes from the COCO caption evaluation code (BSD-style, © 2015 Xinlei Chen, Hao Fang, Tsung-Yi Lin,
Ramakrishna Vedantam).

## 5. Demo website (`demo/`)

The demo website (added 2026-12-05) installs these at build or run time; none is vendored. The lock file is
`demo/web/pnpm-lock.yaml`; transitive dependencies keep their own licenses.

| Component | License | Used by |
|---|---|---|
| [Next.js](https://github.com/vercel/next.js) | MIT | `demo/web` framework |
| [React / React DOM](https://github.com/facebook/react) | MIT | `demo/web` |
| [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss) (and `@tailwindcss/turbopack`) | MIT | `demo/web` styling |
| [TypeScript](https://github.com/microsoft/TypeScript) | Apache-2.0 | `demo/web` build only |
| [ESLint](https://github.com/eslint/eslint), `eslint-config-next` | MIT | `demo/web` lint only |
| [Fraunces](https://github.com/undercasetype/Fraunces) font | SIL Open Font License 1.1 | headings; served through `next/font/google` |
| [Geist and Geist Mono](https://github.com/vercel/geist-font) fonts | SIL Open Font License 1.1 | body text and numbers; served through `next/font/google` |
| [FastAPI](https://github.com/fastapi/fastapi) | MIT | `demo/api` |
| [Starlette](https://github.com/encode/starlette) | BSD-3-Clause | `demo/api` (via FastAPI) |
| [Pydantic](https://github.com/pydantic/pydantic) | MIT | `demo/api` schemas |
| [Uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause | `demo/api` server |
| [HTTPX](https://github.com/encode/httpx) | BSD-3-Clause | `demo/api` remote-mode proxy and tests |
| [python-multipart](https://github.com/Kludex/python-multipart) | Apache-2.0 | `demo/api` upload parsing |

The icons and the drawn chest placeholder are original SVG written for this project. The demo contains **no** MIMIC-CXR
image, report text or identifier, and no model weights.

### Open-licensed demo radiographs (`demo/web/public/cases/`)

The six static demonstration radiographs in `demo/web/public/cases/` are de-identified educational images sourced from
Wikimedia Commons under open licenses (independent of MIMIC-CXR) and keep their original licenses below:

| File | Author | License | Source |
|---|---|---|---|
| `clear-chest.jpg` | Mikael Häggström | CC0 1.0 | [Normal posteroanterior (PA) chest radiograph (X-ray).jpg](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg) |
| `effusion-basal.jpg` | Hellerhoff | CC BY-SA 4.0 | [Einseitiger Pleuraerguss in der Bettlunge 80M - CR ap - 001.jpg](https://commons.wikimedia.org/wiki/File:Einseitiger_Pleuraerguss_in_der_Bettlunge_80M_-_CR_ap_-_001.jpg) |
| `devices-edema.jpg` | Frank Gaillard & Jeremy Jones | CC BY-SA 3.0 | [AP portable CXR of a patient in acute pulmonary oedema.jpg](https://commons.wikimedia.org/wiki/File:AP_portable_CXR_of_a_patient_in_acute_pulmonary_oedema.jpg) |
| `chf-edema.jpg` | Mikael Häggström | CC0 1.0 | [Chest radiograph of a lung with Kerley B lines.jpg](https://commons.wikimedia.org/wiki/File:Chest_radiograph_of_a_lung_with_Kerley_B_lines.jpg) |
| `lobar-pneumonia.jpg` | Mikael Häggström | CC0 1.0 | [Chest radiograph in influensa and H influenzae, posteroanterior.jpg](https://commons.wikimedia.org/wiki/File:Chest_radiograph_in_influensa_and_H_influenzae,_posteroanterior.jpg) |
| `pneumothorax-apical.jpg` | Mikael Häggström | CC0 1.0 | [X-ray subtle pneumothorax in inspiration.jpg](https://commons.wikimedia.org/wiki/File:X-ray_subtle_pneumothorax_in_inspiration.jpg) |
