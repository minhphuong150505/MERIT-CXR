# GPU inference service

The demo API on Railway forwards the request to a loopback FastAPI process on the training machine via Tailscale Funnel. The inference API requires the same server-to-server bearer token configured on Railway. The frontend receives public readiness only. Keep the admin dashboard protected by Vercel Authentication.

## Pretrained view guard

The pretrained option uses BiomedCLIP to score chest X-ray modality and CXR-View to decide frontal or lateral geometry. Both run on CPU. CXR-View has three projection outputs, so an oblique example can still receive a frontal or lateral score. Include a separate oblique evaluation group when calibrating. CXR-View is released for non-commercial research use.

- Use [BiomedCLIP revision 9f341de](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/tree/9f341de24bfb00180f1b847274256e9b65a3a32e) for the checkpoint, OpenCLIP config and tokenizer files. Under its local `biomedclip/text/` directory, use `config.json` from [BiomedBERT revision d673b88](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract/tree/d673b8835373c6fa116d6d8006b33d48734e305d). The BiomedCLIP checkpoint contains the text weights.
- Put [CXR-View revision 89d936f](https://github.com/circ-ml/CXR-View/tree/89d936f9dfb8ddc6cece2f9a765d9b434d5c4400) `models/CXR_View_Predictor.pth` next to the local `biomedclip/` directory. The inference path loads local weights and does not download on startup.
- Install the OpenCLIP adapter into the prepared GPU environment with `.venv/bin/python -m pip install --no-deps open_clip_torch==3.2.0`. The existing CUDA environment provides Torch, Transformers, torchvision, timm and the other shared dependencies.

Reuse the manifest format below with independent `val` and `test` groups. Use a holdout source independent of checkpoint training for the release decision. A pilot on MIMIC-CXR can check integration and known-view coverage because CXR-View was developed using MIMIC-CXR among its source datasets. The evaluator selects thresholds on validation and reports one-sided 95% upper bounds for wrong accepts by source group on test. To pass, every view group must meet the 1% wrong-accept upper bound and the 10% missed-source limit.

```bash
OMP_NUM_THREADS=4 python -m merit_cxr.training.pretrained_view_guard \
  --manifest "$VIEW_MANIFEST" --assets "$PRETRAINED_GUARD_DIR" --report "$GUARD_REPORT"
```

Set `MERIT_PRETRAINED_GUARD_DIR` and `MERIT_PRETRAINED_GUARD_REPORT` after reviewing the report. The service requires a passing report and checks that its hashes match the installed weights and tokenizer. Keep inference paused through calibration and public upload verification.

## Locally trained view guard

Use a local CSV with header `path,view,group,split`. Supported view codes are `AP`, `PA`, `LL`, `LATERAL`, `OBLIQUE`, `NON_CXR`, and `OTHER_RADIOGRAPH`. Each split needs frontal, lateral and all three types of negatives. Group records by patient or original source before splitting. The service reads `validation-report.json` alongside the checkpoint set in `MERIT_VIEW_GUARD`. The report binds the tested checkpoint by SHA-256. Keep the CSV, checkpoint and input files on approved storage.

Both guard options require all six holdout groups. Each group needs an exact one-sided 95% upper bound on wrong acceptance of at most 1%. Each supported view also needs a missed-source rate of at most 10%. A report with a failed gate can document a research comparison while upload stays paused.

```bash
python -m merit_cxr.training.view_guard --manifest "$VIEW_MANIFEST" --output "$VIEW_OUTPUT"
```

## Upright orientation

For either view guard, set `MERIT_ORIENTATION_GUARD` to the orientation MobileNet checkpoint and `MERIT_ORIENTATION_GUARD_REPORT` to its passing report. Use the same private CSV format with correctly oriented frontal and lateral images grouped by patient in `val` and `test`. The evaluator scores the original and three right-angle rotations, chooses the margin on validation, and checks the test data for upright AP, PA and lateral recall and wrong acceptance of rotations. It counts a patient once in the rotated group across angles and views.

```bash
OMP_NUM_THREADS=4 python -m merit_cxr.training.orientation_guard \
  --manifest "$ORIENTATION_MANIFEST" --checkpoint "$ORIENTATION_CHECKPOINT" --report "$ORIENTATION_REPORT"
```

EXIF and the uploader's selected rotation are applied before the model checks. When the view passes but the supplied orientation fails, the API asks the uploader to rotate that image in the corresponding slot. The test report binds the orientation checkpoint by SHA-256. Active inference always requires a passing orientation report. The default deployment also requires a passing projection report.

## Sonnet review

Set `MERIT_SONNET_REVIEW_URL` to the HTTPS base URL of the approved OpenAI-compatible gateway. Set `MERIT_SONNET_REVIEW_API_KEY` in the private service environment file. Both values are required for active inference. Keep the credential out of the frontend and Railway, which forwards only the upload and the consent header to the training machine.

Set `MERIT_IMAGE_REVIEW_PROVIDER` to the name of the provider behind that gateway, exactly as the host is configured; do not guess it. `/readyz` reports it, Railway passes it on in `/api/status`, and the upload form names it in the consent text. The service refuses to start live inference without it (it starts only with `MERIT_INFERENCE_PAUSED=1`).

The upload form requests consent for external review. Both images must pass the local view and orientation checks before the service sends each normalized image, encoded without metadata, to `claude-sonnet-5-5`. Remove visible identifiers before upload. The model must confirm the requested view and upright orientation. A gateway error or invalid response stops report generation. The public demo returns the generated draft directly as research output.

Set `MERIT_EXTERNAL_IMAGE_REVIEW=0` to switch this review off. The local view and orientation guards still run, no pixels are sent to a gateway, the gateway and provider variables are ignored, and `/readyz` reports `"image_review": "local"` so the consent text says so. The review was also the check for oblique views, so with `MERIT_PUBLIC_RESEARCH_PILOT=1` more oblique images can pass. The default is `1`.

## Public research pilot

Set `MERIT_PUBLIC_RESEARCH_PILOT=1` only for the approved research demo using the pretrained guard. It uses the provisional BiomedCLIP and CXR-View thresholds of 0.90, which can admit oblique views. Keep the orientation report configured, and the Sonnet review and consent unless the external review is switched off. Deploy the consent-enabled frontend and API before unpausing the GPU service. Set the pilot variable to 0 to restore the projection holdout requirement.

## Model artifacts

Use an OFF Stage-1 config and checkpoint and the matching Stage-2 adapter with `img_proj.pt`. Set the prompt style that the adapter used for training. The R1 recipe is the validation artifact with the `names`, `A`, `B`, `off_cut`, and `r1_cut` arrays. The service reads only those arrays. The private folds JSON contains an array of two-path arrays in the same seed order as the R1 recipe. Each pair contains the two `L_lora` folds for one seed. Checkpoint selection and calibration follow the repository's validation protocol.

## Install on the machine

Place a checkout at `~/merit-cxr-live` and use its `.venv` for a CUDA-compatible Stage-1/Stage-2 environment. Install additional HTTP/telemetry dependencies in that environment and populate the environment file with checked model paths. Restrict the environment file to the service account. Set `MERIT_CXR_PATHS_CONFIG` to the existing private machine configuration when it is stored outside the checkout. Keep `MERIT_INFERENCE_PAUSED=1` while verifying artifacts. After reviewing the held-out view-guard results and the end-to-end smoke test, set it to `0` and restart the service.

```bash
cd ~/merit-cxr-live
.venv/bin/python -m pip install -r demo/gpu/requirements.txt
install -d -m 0700 ~/.config/merit-cxr ~/.config/systemd/user
install -m 0644 demo/gpu/merit-cxr-inference.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now merit-cxr-inference
tailscale funnel --bg --https=8443 127.0.0.1:8011
tailscale funnel status
```

For automatic start before login, a host administrator enables lingering for the service account with `loginctl enable-linger`. Funnel uses HTTPS port 8443 and local port 8011; inspect existing routes before choosing ports. A reserved listener on 443 can continue to serve its own application.

Use `systemctl --user stop merit-cxr-inference` before a training job that needs the GPU. Start it again after training. The public site checks readiness and can continue serving examples during the pause. The dashboard retains its last hardware sample and Railway continues measuring uploads. Inspect initialization using `journalctl --user -u merit-cxr-inference` and hardware with `nvidia-smi`.

## On-demand XAI (`POST /explain`)

The GPU service also exposes `POST /explain` behind the same bearer token, consent header (`X-External-Review-Consent: 1`), input view/orientation guardrails, and single-flight GPU lock (`503 gpu_busy`). It computes class-specific Grad-CAM for one finding and one three-class target at a time without modifying normal inference predictions or persisting images/heatmaps. Before enabling public XAI, run `scripts/benchmark_live_xai.py` with approved research images to confirm prediction invariance, sanity checks, peak VRAM, and latency (see `docs/guides/xai.md`).
