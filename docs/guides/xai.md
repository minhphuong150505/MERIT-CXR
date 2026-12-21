# Explainable AI (XAI) Guide for MERIT-CXR

MERIT-CXR's Explainable AI layer operates strictly as an **independent observer**:
it never alters Stage-1 predictions, R1 fusion probabilities, or Stage-2 generated `FINDINGS` reports, and if XAI fails, the original inference output remains intact.

---

## 1. XAI Methodology

### Stage 1 — Class-Specific Grad-CAM (Frontal MHCAC & Lateral R1 Expert)

For any of the **14 CheXpert findings** and any of the **three classes** (`negative`, `positive`, `uncertain`), MERIT-CXR computes the target-class margin objective:

$$S_c = z_c - \max_{j \neq c} z_j$$

- **Frontal Stage-1 (`view="frontal"`)**:
  - Frozen vision encoders (`BioViL-T`, `PubMedCLIP`, `MedCLIP-Swin`) run under `torch.no_grad()` to avoid allocating encoder backward graphs.
  - `SharedVisualTokens.tokens` is detached with `requires_grad=True` and passed through MHCAC with `capture_streams=True` inside `torch.enable_grad()` (never `torch.inference_mode()`).
  - One `torch.autograd.grad(outputs=S_c, inputs=captured_streams, retain_graph=False, create_graph=False)` pass computes gradients for all active spatial visual streams without writing parameter `.grad` buffers.
  - Each stream's Grad-CAM is projected back onto the original radiograph's aspect-preserving canvas via its exact preprocessing inverse:
    - `biovil` (`14×14`): `Stage1CropGeometry` (`Resize(512)` → `CenterCrop(448)` inverse)
    - `pubmedclip` (`7×7`, excluding 1 CLS token): `Stage1CropGeometry(224, 224)` for `native` or `Stage1CropGeometry(512, 448)` for `biovil_tensor`
    - `swin` (`7×7`, excluding 1 pooled token): `PadToSquareGeometry` (`pad_to_square` → resize `224×224` inverse)
  - Constant or zero-sensitivity maps stay all-zero (`normalize_map` never stretches flat maps or fabricates heatmaps).
  - Model state (`training`, `capture_streams`, `_last_cam_streams`) is always restored in `finally`.

- **Lateral Expert (`view="lateral"`, when a lateral image is uploaded)**:
  - Runs the MedCLIP-Swin + LoRA encoder under `torch.no_grad()`, detaches the 49 (`7×7`) spatial patch tokens with `requires_grad=True`, differentiates $S_c$ through each fold's attention probe, averages normalized CAMs across ensemble folds/seeds, and unpads back to the original lateral aspect ratio via `PadToSquareGeometry`.

> **Interpretation caveat:** Grad-CAM maps indicate **model gradient sensitivity** for the selected three-class margin, not definitive anatomical pathology boundaries.

### R1 Output-Level Fusion Impact

When a paired lateral radiograph is uploaded, `POST /api/analyze` includes `r1_fusion`:
- Exact Stage-1 frontal (`OFF`) three-class probabilities
- Exact lateral expert (`Swin-LoRA`) three-class probabilities
- Exact final R1 fused three-class probabilities (`r1_apply_params`)
- Per-class probability deltas (`fused - frontal`) and before/after argmax labels

> **Interpretation caveat:** A probability shift after R1 residual stacking shows how the output-level stacker adjusted the prediction; it is **not** a causal explanation of model reasoning.

### Stage 2 — Sentence-Level Report Alignment & Q-Former Cross-Attention

- **Textual Alignment (enabled on Live Inference)**:
  - Reuses `merit_cxr.explainability.sentence_attribution` (`ExtendedLexiconSentenceLabeler` / `lexicon_v2`) via `merit_cxr.explainability.report_alignment.align_report_sentences`.
  - Extracts per-sentence mentions, clause-aware polarities (`positive`, `negative`, `uncertain`), and taxonomy tier (`chexpert_14` vs `extended`).
  - Compares only `chexpert_14` mentions against Stage-1 predictions (`Consistent` / `Inconsistent`). Mentions in `extended` or unmatched sentences are explicitly labeled `Not verifiable` and never treated as classifier-verified.
  - Lexical alignment is **not** proof of visual grounding.
- **Q-Former Spatial Sentence Attribution (`merit_cxr.explainability.qformer_attribution`)**:
  - Implements hook-based Q-Former cross-attention capture (`capture_qformer_cross_attention`) and the full soft-token → visual-patch → original-radiograph mapping (`map_soft_tokens_to_visual_tokens`, `project_qformer_visual_attribution`, `attribute_qformer_sentence`).
  - Calling `qformer_cross_attention()` without live Stage-1 cross-attention weights still raises `QFormerCrossAttentionUnavailable`.
  - **Disabled in the public UI** (`spatial_grounding_available: false`) until the Q-Former + MedGemma pipeline passes real-GPU image-ablation and Adebayo weight-randomization gates.

---

## 2. API Contracts

### `POST /api/explain` (Railway Demo API) → `POST /explain` (GPU Server)

**Headers**
- `X-External-Review-Consent: 1` (required when external image review is enabled on the GPU server)
- `Authorization: Bearer <token>` (added server-to-server by Railway; never exposed to the browser)

**Multipart Form Fields**
- `file` *(required)*: PNG/JPEG frontal chest X-ray (≤ 10 MB)
- `file_rotation` *(optional, default `"0"`)*: `"0" | "90" | "180" | "270"`
- `lateral` *(optional)*: PNG/JPEG lateral chest X-ray (≤ 10 MB; required when `view="lateral"`)
- `lateral_rotation` *(optional, default `"0"`)*: `"0" | "90" | "180" | "270"`
- `finding` *(required)*: one of the 14 canonical CheXpert finding names
- `target_class` *(optional, default `"positive"`)*: `"positive" | "negative" | "uncertain"`
- `view` *(optional, default `"frontal"`)*: `"frontal" | "lateral"`

**Response (`200 OK`)**
```json
{
  "status": "success",
  "schema_version": "1.0",
  "finding": "Pleural Effusion",
  "target_class": "positive",
  "predicted_class": "positive",
  "method": "grad_cam",
  "view": "frontal",
  "score": 0.87,
  "class_margin": 1.92,
  "probabilities": {"negative": 0.08, "positive": 0.87, "uncertain": 0.05},
  "heatmap_png_base64": "<compact RGBA PNG base64>",
  "width": 448,
  "height": 374,
  "streams_used": ["biovil", "pubmedclip", "swin"],
  "model_version": "merit-cxr-v1",
  "xai_version": "1.0"
}
```

**Protection & Privacy**
- Uploaded images and generated heatmaps are never written to disk or logged.
- Client filenames are stripped before forwarding from Railway to the GPU service.
- `/api/analyze` retains its strict **3 uploads/minute/IP** Redis sliding-window quota.
- `/api/explain` uses a separate Redis quota (`MERIT_EXPLAIN_QUOTA_PER_MINUTE`, default `30`/min/IP) plus client-side per-study caching and request cancellation (`AbortController`).
- The GPU server enforces single-flight concurrency via an `asyncio.Lock` (`503 gpu_busy` when occupied).

---

## 3. GPU Verification & Deployment

Before enabling public XAI on the RTX 5060 Ti server, run the GPU benchmark & sanity harness with approved de-identified research images:

```bash
python scripts/benchmark_live_xai.py \
  --frontal /path/to/approved_frontal_a.jpg \
  --alt-frontal /path/to/approved_frontal_b.jpg \
  --lateral /path/to/approved_lateral.jpg \
  --runs 5 --output /tmp/xai_gpu_benchmark.json
```

Verify:
1. `prediction_invariant == true` and `report_invariant == true`
2. `image_substitution_changed == true` and `weight_randomization_changed == true`
3. Peak VRAM stays safely within the 16 GB budget and p95 latency stays below `MERIT_EXPLAIN_TIMEOUT` (default 30s).

### Deployment Checklist
1. **GPU Server (`~/merit-cxr-live`)**: pull branch, restart `systemctl --user restart merit-cxr-inference`, confirm `/readyz` and `/explain` via Funnel (`tailscale funnel status`).
2. **Railway (`demo/api`)**: deploy updated API; optionally tune `MERIT_EXPLAIN_TIMEOUT` (default `30`) and `MERIT_EXPLAIN_QUOTA_PER_MINUTE` (default `30`). Existing `MERIT_INFERENCE_URL`, `MERIT_INFERENCE_TOKEN`, `REDIS_URL`, and `MERIT_TRUST_RAILWAY_IP=1` require no breaking changes.
3. **Vercel (`demo/web`)**: deploy updated frontend; `MERIT_API_ORIGIN` points the same-origin `/api/*` rewrite at the Railway API (it replaced `NEXT_PUBLIC_API_BASE_URL` with the invite gate).
