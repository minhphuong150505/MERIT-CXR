# Installation Guide

## Prerequisites

- **OS**: Linux (tested on Ubuntu / NVIDIA CUDA 12.x)
- **Python**: 3.10 or 3.11 (3.11 recommended)
- **GPU**: 1 × 16 GB NVIDIA GPU (all published runs were trained on an RTX 5060 Ti 16 GB)
- **Data access**: Approved PhysioNet [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) credentialed mirror
- **Model access**: Accepted [MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it) terms on Hugging Face + MedCLIP Swin-Tiny weights (`pytorch_model.bin`)

## 1. Stage 1 & Stage 2 Training Environment

Install PyTorch matching your GPU architecture first (RTX 50-series `sm_120` requires PyTorch 2.9+ / CUDA 12.9; Ampere/Hopper GPUs can use PyTorch 2.5+ / CUDA 12.4):

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# Example for RTX 50-series (sm_120):
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu129

# Locked Stage-1 + Stage-2 dependencies (no torch pin conflict):
pip install -r environments/stage2.lock.txt

# Install MERIT-CXR in editable mode
pip install --no-deps --no-build-isolation -e .
```

## 2. Isolated CheXbert Clinical Efficacy Environment

CheXbert (`f1chexbert`) pins older `transformers` and must live in a separate virtualenv:

```bash
python3.11 -m venv .venv-chexbert
source .venv-chexbert/bin/activate
pip install -r environments/chexbert.lock.txt
pip install --no-deps --no-build-isolation -e .
```

## 3. CPU-Only Development & Testing Environment

```bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r environments/stage1.lock.txt
pip install peft==0.15.2 accelerate==1.8.1 ruff
pip install --no-deps --no-build-isolation -e .
```

## 4. Machine Paths & Authentication

```bash
cp configs/paths.example.yaml configs/paths.yaml   # edit local MIMIC-CXR & runtime paths (git-ignored)
cp .env.example .env                               # optional HF_TOKEN / WANDB_MODE (git-ignored)
huggingface-cli login
```

Verify your workstation before launching a GPU run:

```bash
bash scripts/preflight.sh 1
```
