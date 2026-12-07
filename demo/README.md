# MERIT-CXR demo website

A public demo of MERIT-CXR: a Next.js frontend (`web/`, for Vercel) and a small FastAPI backend
(`api/`, for Railway).

> **Research prototype, not a medical device.** Nothing on this site is for clinical use.

## What it does, and what it does not

- **Illustrative mode (default).** The API serves six illustrative cases with de-identified,
  open-licensed educational radiographs from Wikimedia Commons (see `THIRD_PARTY_NOTICES.md`),
  generic findings text and chosen three-class labels. Uploads return HTTP 503.
- **Remote mode.** The GPU service on the training machine processes one frontal AP/PA image and an
  optional LL/LATERAL image. PNG/JPEG uploads are limited to 10 MB each. Uploads require model
  readiness and local and Sonnet image review before inference. The demo returns the model draft as research output.
  Railway applies the three-uploads-per-IP limit over a rolling minute using Redis.
- **Monitoring.** A separate deployment of `web/` exposes `/monitor` with Vercel Authentication.
  The dashboard uses private Railway telemetry and retains access to upload statistics while the
  training machine is offline.
- **Three classes, never binary.** Every CheXpert finding is shown as Positive, Negative or
  Uncertain, with an icon and the word, so the label does not depend on colour.
- **No MIMIC-CXR data.** No radiograph, report text or identifier from MIMIC-CXR may be added to
  `demo/` (PhysioNet DUA; this repository is public). The benchmark numbers on the Results page are
  copied verbatim from the project's reported results, each with its caveat.

## Run locally

Requirements: Python 3.11+, Node 20+ and pnpm.

```bash
# 1. API on http://localhost:8000
cd demo/api
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --reload --port 8000

# 2. Web on http://localhost:3000 (second terminal)
cd demo/web
cp .env.example .env.local          # NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
pnpm install
pnpm dev
```

Open <http://localhost:3000/demo> to choose a demo. Use `/demo/cases?case=effusion-basal`
to share a specific illustrative case. `/demo/live` has the upload form and GPU status.
Existing `/demo?case=...` links continue to open the corresponding case.

Checks:

```bash
cd demo/api && .venv/bin/python -m pytest && .venv/bin/ruff check .
cd demo/web && pnpm lint && pnpm build
```

`api/tests/test_metrics_sync.py` fails if `api/app/metrics.py` and `web/lib/metrics.json` stop
matching. Change a number in both places, and only after the source record changes.

## API

| Method | Path | Answer |
|---|---|---|
| GET | `/healthz` | `{"status": "ok", "mode": ...}` |
| GET | `/api/status` | mode, whether live inference is on, upload limits |
| GET | `/api/cases` | the 6 illustrative case summaries (with open-licensed image paths & credits) |
| GET | `/api/cases/{id}` | one case: 14 three-class findings + FINDINGS text; 404 if unknown |
| GET | `/api/metrics` | the Stage-1 and Stage-2 tables with their caveats |
| POST | `/api/analyze` | Multipart `file`, optional `lateral`, and optional `file_rotation` and `lateral_rotation` (0/90/180/270). Returns 14 three-class findings, generated `FINDINGS`, optional `r1_fusion` breakdown, and sentence-level `report_attribution`. |
| POST | `/api/explain` | On-demand class-specific Grad-CAM (`finding`, `target_class`, `view`, plus uploaded image(s) and rotations). Separate Redis quota (`MERIT_EXPLAIN_QUOTA_PER_MINUTE`). Returns compact RGBA PNG base64; never persists images or heatmaps. |
| GET | `/api/monitor` | Bearer-authenticated aggregate request and hardware telemetry. |

Interactive docs: <http://localhost:8000/docs>.

### Environment variables

| Variable | Service | Default | Meaning |
|---|---|---|---|
| `MERIT_DEMO_MODE` | api | `illustrative` | `illustrative` or `remote` |
| `MERIT_INFERENCE_URL` | api | — | GPU inference endpoint, required in `remote` mode |
| `MERIT_INFERENCE_TIMEOUT` | api | `60` | seconds for `/api/analyze` |
| `MERIT_EXPLAIN_TIMEOUT` | api | `30` | seconds for `/api/explain` |
| `MERIT_EXPLAIN_QUOTA_PER_MINUTE` | api | `30` | per-IP sliding-window limit for `/api/explain` (independent of `/api/analyze`'s 3/min upload quota) |
| `ALLOWED_ORIGINS` | api | `http://localhost:3000,http://127.0.0.1:3000` | comma-separated CORS origins |
| `PORT` | api | `8000` | set by Railway |
| `NEXT_PUBLIC_API_BASE_URL` | web | `http://localhost:8000` | public URL of the API (inlined at build time) |

## Deploy

See [the GPU service instructions](gpu/README.md) for running the model and configuring Funnel.
Deploy `api/` to Railway and `web/` to Vercel using their existing project roots.

- On Railway, configure `REDIS_URL` from the private Redis service, `MERIT_INFERENCE_URL` ending
  in `/analyze`, `MERIT_INFERENCE_TOKEN`, and `MERIT_MONITOR_TOKEN`. Confirm that Railway's edge
  replaces the client-IP header before enabling `MERIT_TRUST_RAILWAY_IP=1`. Set
  `MERIT_DEMO_MODE=remote` to allow uploads when the GPU is ready.
- On the public Vercel project, configure `NEXT_PUBLIC_API_BASE_URL` to the Railway API and add
  the public Vercel origin to `ALLOWED_ORIGINS` on Railway.
- Create a separate Vercel project from `web/` and set Vercel Authentication to **All
  Deployments** before deploying with `MERIT_DASHBOARD_ENABLED=1`. Configure
  `MERIT_MONITOR_API_URL` to the Railway base URL and `MERIT_MONITOR_TOKEN` to the matching
  Railway secret. Open `/monitor` after signing in.

## Design notes

Warm off-white paper (`#faf8f4`), near-black ink, one deep-teal accent (`#0f5257`), Fraunces for
headings, Geist and Geist Mono for text and numbers. Every text/background pair is at least
4.5:1 (WCAG AA). The layout follows Mobbin references noted in
`docs/handoff/plan-2026-12-05-demo-website.md`: a split hero with a stacked product panel, numbered
"how it works" steps, a dashed drop-zone beside a result panel, and horizontal metric bars with
tabs and a plain table under each chart. Motion is turned off under `prefers-reduced-motion`.

Licenses of the frameworks and fonts: see `THIRD_PARTY_NOTICES.md`, section 5.
