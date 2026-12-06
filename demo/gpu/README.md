# GPU inference service

The demo API on Railway forwards the request to a loopback FastAPI process on the training machine via Tailscale Funnel. The inference API requires the same server-to-server bearer token configured on Railway. The frontend receives public readiness only. Keep the admin dashboard protected by Vercel Authentication.

## View guard checkpoint

Use a credentialed local CSV with header `path,view,group,split`. Supported view codes are `AP`, `PA`, `LL`, `LATERAL`, `OBLIQUE`, `NON_CXR`, and `OTHER_RADIOGRAPH`. Each split needs frontal, lateral and all three types of negatives. Group records by patient or original source before splitting. Select the operating thresholds on validation and review the held-out counts grouped by view before setting `MERIT_VIEW_GUARD`. Keep the CSV, checkpoint and input files on approved storage.

```bash
python -m merit_cxr.training.view_guard --manifest "$VIEW_MANIFEST" --output "$VIEW_OUTPUT"
```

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
