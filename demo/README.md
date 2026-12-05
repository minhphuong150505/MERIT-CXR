# MERIT-CXR demo website

A public demo of MERIT-CXR: a Next.js frontend (`web/`, for Vercel) and a small FastAPI backend
(`api/`, for Railway).

> **Research prototype, not a medical device.** Nothing on this site is for clinical use.

## What it does, and what it does not

- **Illustrative mode (default, what Railway runs).** The API serves six illustrative cases paired
  with de-identified, open-licensed educational chest radiographs from Wikimedia Commons (CC0 1.0
  and CC BY-SA 3.0 / 4.0; see `THIRD_PARTY_NOTICES.md`), generic textbook findings text, and chosen
  three-class labels. They are **not model output and not MIMIC-CXR.** `POST /api/analyze` answers
  **HTTP 503**, because MERIT-CXR needs a GPU (MedGemma 1.5 4B and three vision encoders) and
  Railway has none. The repository also has no single-image inference entry point yet.
- **Remote mode.** With `MERIT_DEMO_MODE=remote`, `POST /api/analyze` checks the upload (PNG or
  JPEG, at most 10 MB, type checked by magic bytes) and forwards it to `MERIT_INFERENCE_URL`. The
  answer must match the `AnalyzeResult` schema: 14 findings, each `positive`, `negative` or
  `uncertain`. Anything else returns 502, a timeout returns 504. **The GPU service itself is not
  part of this repository.**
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

Open <http://localhost:3000/demo> and pick a case, or deep-link one:
`/demo?case=effusion-basal`.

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
| POST | `/api/analyze` | multipart `file`; 503 in illustrative mode, see remote mode above |

Interactive docs: <http://localhost:8000/docs>.

### Environment variables

| Variable | Service | Default | Meaning |
|---|---|---|---|
| `MERIT_DEMO_MODE` | api | `illustrative` | `illustrative` or `remote` |
| `MERIT_INFERENCE_URL` | api | — | GPU inference endpoint, required in `remote` mode |
| `MERIT_INFERENCE_TIMEOUT` | api | `60` | seconds |
| `ALLOWED_ORIGINS` | api | `http://localhost:3000,http://127.0.0.1:3000` | comma-separated CORS origins |
| `PORT` | api | `8000` | set by Railway |
| `NEXT_PUBLIC_API_BASE_URL` | web | `http://localhost:8000` | public URL of the API (inlined at build time) |

## Deploy

Neither service has been deployed from this repository yet. These are the steps.

### API on Railway

1. Create a Railway project and add a service from this GitHub repository.
2. In the service settings set **Root Directory** to `demo/api`. Railway then reads
   `demo/api/railway.json` (Dockerfile build, health check on `/healthz`).
3. Variables: `MERIT_DEMO_MODE=illustrative` and `ALLOWED_ORIGINS=https://<your-app>.vercel.app`.
4. Under Networking, generate a public domain and note the URL.

With the CLI instead: `cd demo/api && railway init && railway up`, then set the same variables
with `railway variables --set KEY=VALUE`.

### Web on Vercel

1. Import the repository in Vercel and set **Root Directory** to `demo/web`. The framework preset
   is detected as Next.js.
2. Environment variable: `NEXT_PUBLIC_API_BASE_URL=https://<your-api>.up.railway.app` (no trailing
   slash). It is inlined at build time, so redeploy after changing it.
3. `package.json` pins `pnpm@12.11.2` in `packageManager`. If the build cannot find that pnpm
   version, set `ENABLE_EXPERIMENTAL_COREPACK=1` in the Vercel project.
4. Deploy, then put the final Vercel URL into the API's `ALLOWED_ORIGINS`.

With the CLI instead: `cd demo/web && vercel link && vercel env add NEXT_PUBLIC_API_BASE_URL && vercel --prod`.

## Design notes

Warm off-white paper (`#faf8f4`), near-black ink, one deep-teal accent (`#0f5257`), Fraunces for
headings, Geist and Geist Mono for text and numbers. Every text/background pair is at least
4.5:1 (WCAG AA). The layout follows Mobbin references noted in
`docs/handoff/plan-2026-12-05-demo-website.md`: a split hero with a stacked product panel, numbered
"how it works" steps, a dashed drop-zone beside a result panel, and horizontal metric bars with
tabs and a plain table under each chart. Motion is turned off under `prefers-reduced-motion`.

Licenses of the frameworks and fonts: see `THIRD_PARTY_NOTICES.md`, section 5.
