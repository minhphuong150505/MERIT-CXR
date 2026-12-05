# Third-Party Code

This directory holds vendored upstream research code that MERIT-CXR depends on directly.
Upstream licensing, copyright notices, and original code style are intentionally preserved
to keep diffs against upstream readable.

## `lavis/`

- **Upstream**: [Salesforce LAVIS](https://github.com/salesforce/LAVIS) (BLIP-2 / Q-Former,
  registry, runners, tasks, common utilities), originally adapted by
  [META-CXR](https://github.com/DasithEdirisinghe/META-CXR) (Edirisinghe et al., IEEE Access 2025).
- **License**: BSD-3-Clause — see [`lavis/LICENSE.txt`](lavis/LICENSE.txt).
- **MERIT-CXR extensions**:
  - `models/blip2_models/blip2_qformer.py`: multi-encoder visual streams (BioViL-T, PubMedCLIP,
    MedCLIP-Swin), optional early `ViewFusionModule`, `SharedVisualTokenProjector`, 3-class MHCAC,
    SigLIP-style ITC + GradCache, and three-phase training hooks.
  - `data/ReportDataset.py`, `data/chexpert_labels.py`, `data/mimic_cxr_utils.py`: study-level
    MIMIC-CXR-JPG loading, 3-class CheXpert label encoding (`blank_label_policy`), and explanation
    mask alignment.
- **Import policy**: Stage-2 native code (`medgemma_direct`) MUST NOT import `third_party/lavis`
  or `model.lavis`. All Stage-2 access to LAVIS goes lazily through `merit_cxr.runtime.lavis_bridge`
  / `merit_cxr.models.stage1`. Do not reformat `third_party/lavis` for lint/style purposes.

## Related External Components

- **BioViL-T** (`src/merit_cxr/models/encoders/biovil_t/`): adapted from Microsoft Health
  Futures (`hi-ml` / BioViL-T, MIT License). Original copyright headers are preserved in each file.
