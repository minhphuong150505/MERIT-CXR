# Plan 2026-12-05 — MERIT-CXR demo website (Next.js on Vercel + FastAPI on Railway)

Planner: Claude (this checkout). Executor: a Claude sub-agent, same checkout, branch `feat/demo-website`.
User request (2026-12-05): a product demo site, Next.js frontend + FastAPI backend, deployed on Vercel and
Railway, visual design researched on Mobbin.

## 0. Hard constraints (read first)

1. **No MIMIC-CXR data anywhere in `demo/`** — no radiographs, report text, `subject_id` / `study_id` /
   `dicom_id`, prediction rows. PhysioNet DUA; this repo is public. Sample cases are ILLUSTRATIVE: a neutral
   placeholder image (SVG/gradient drawn in code, or a clearly-labelled silhouette) and hand-written,
   generic findings text marked "Illustrative example — not model output".
2. **Railway has no GPU and the repo has no single-image inference entrypoint** (`merit_cxr.inference` is
   split-level, evaluate-only). So the API ships two modes, chosen by env `MERIT_DEMO_MODE`:
   - `illustrative` (default, what Railway runs): `/api/cases` and `/api/cases/{id}` serve the bundled
     illustrative cases; `POST /api/analyze` returns **HTTP 503** with a JSON body explaining live
     inference is not deployed.
   - `remote`: `POST /api/analyze` forwards the upload to `MERIT_INFERENCE_URL` (a future GPU service) with
     a timeout, and validates the response against the same pydantic schema. Do NOT implement the GPU
     service itself.
   Do not import `merit_cxr`, torch or LAVIS in `demo/api`.
3. **Three classes, never binary.** Every finding is shown as Positive / Negative / Uncertain (14 CheXpert
   findings). No "present/absent" toggle, no binary score.
4. **Not a medical device.** A persistent banner + a disclaimer on the try-it page: research prototype, not
   for clinical use, do not upload identifiable patient images. Link `ETHICS.md` on GitHub.
5. **Numbers on the site are copied verbatim from this table** (source: `CLAUDE.md`, D-030/D-031) and each
   block carries its caveat. Do not invent, round differently or add numbers.

   Stage 1, MIMIC-CXR test n=3,269, argmax (paper protocol), weighted P / R / F1 and mean F1 over 5 findings:
   | Model | wP | wR | wF1 | F1-5 |
   |---|---|---|---|---|
   | OFF (baseline) | 0.846 | 0.781 | 0.774 | 0.656 |
   | OFF + R1 (MERIT-CXR) | 0.838 | 0.801 | 0.793 | 0.692 |
   Caveat: "wF1 +0.0190 [+0.0171, +0.0209] vs OFF; mostly a precision-for-recall shift; pooled AUROC does not rise."

   Stage 2, MIMIC-CXR test n=2,800, beam 4 / length penalty 2:
   | Model | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 |
   |---|---|---|---|---|---|---|---|
   | META-CXR paper (reported) | 0.390 | 0.102 | 0.173 | 0.280 | 0.291 | 0.426 | — |
   | MERIT-CXR main pipeline | 0.442 | 0.196 | 0.194 | 0.358 | 0.437 | 0.471 | 0.5645 |
   Caveat (must be visible, not a footnote): "Not the paper's conditions — MERIT-CXR also reads the
   indication and the previous study's FINDINGS. One seed."

6. Do not deploy, do not push, do not create Railway/Vercel projects — those need the user's accounts.
   Prepare the config and the README so the user can do it in a few commands.

## 1. Layout

```
demo/
  README.md            how to run locally + deploy (Railway, Vercel), env vars
  api/                 FastAPI, Python 3.11+, own requirements.txt (fastapi, uvicorn[standard], pydantic>=2,
                       httpx, python-multipart; pytest + httpx for tests)
    app/main.py        app, CORS from env ALLOWED_ORIGINS (comma list), /healthz
    app/schemas.py     Finding{name, label: Literal["positive","negative","uncertain"], score: float|None},
                       CaseSummary, CaseDetail{findings[14], report_findings: str, illustrative: bool}, AnalyzeResult
    app/cases.py       3 illustrative cases (data in code or app/data/cases.json)
    app/routes.py      GET /api/cases, GET /api/cases/{id}, POST /api/analyze, GET /api/metrics (the tables above)
    tests/             pytest: health, list/detail, 404, analyze 503 in illustrative mode, upload size/type
                       limits (10 MB, png/jpeg only), remote mode with httpx mocked
    Dockerfile         python:3.11-slim, non-root user, `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}`
    railway.json       builder DOCKERFILE, healthcheckPath /healthz
  web/                 Next.js (App Router, TypeScript, Tailwind v4, pnpm), lint + build clean
    .env.example       NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
    app/page.tsx       landing
    app/demo/page.tsx  try-it
    app/results/page.tsx  benchmarks
    app/about/page.tsx    method + team + license + ethics
```

Add `demo/` to the root `.gitignore` rules where needed (`node_modules`, `.next`, `.venv`), and to ruff's
`extend-exclude` ONLY if `ruff check demo/api` cannot be made clean (prefer making it clean).

## 2. Design direction (from Mobbin, 2026-12-05)

References the planner looked at:
- Hero / tone — Amigo (healthcare AI): https://mobbin.com/sites/sections/e07ba966-7fda-4699-b107-2147745a8d81 ;
  Lassie: https://mobbin.com/sites/sections/926d3a62-6a96-40d0-9c46-4965679df3c7 ;
  Ease (split hero, product cards on a soft panel): https://mobbin.com/sites/sections/be6d28f4-b46f-4c3b-abe7-008205758f55
- Upload — Relevance AI dashed drop-zone: https://mobbin.com/screens/02fe39fc-1f61-429a-bd80-fadce8f3677f ;
  Chatbase (drop-zone + right summary panel): https://mobbin.com/screens/3a906743-2c8e-4f54-8f81-91eb82cc93f0
- Benchmarks — Aside horizontal bars with tabs: https://mobbin.com/sites/sections/4f0a6897-50b7-4b01-a168-b355fb8421e3 ;
  Manus grouped bars with footnotes: https://mobbin.com/sites/sections/8c5370ca-c779-41fb-9c7d-ecbf95db7147 ;
  Intercom big-number stat cards: https://mobbin.com/sites/sections/4828f7cd-1e1f-45b9-8b30-0d62659fddf7

Translate into:
- **Palette:** warm off-white background (#FAF8F4-ish), near-black text, ONE clinical accent (deep teal,
  e.g. #0F5257) for primary actions; label colours for P / N / U chips that pass WCAG AA and are also
  distinguishable without colour (icon + text: "Positive", "Negative", "Uncertain"). No purple gradients.
- **Type:** editorial serif for headings (Fraunces or Instrument Serif via `next/font/google`, OFL),
  Inter / Geist for body, monospace for metric numbers.
- **Landing:** sticky minimal nav (Demo, Results, About, GitHub); hero = serif headline
  ("Chest X-ray reports, grounded in findings" or similar, no clinical claims), one-line sub, primary CTA
  "Try the demo", secondary "Read the results"; to the right a soft panel showing a stylised pipeline card
  stack (Image -> Stage 1: 14 findings x P/N/U -> Stage 2: FINDINGS report), à la Ease. Then a 3-step
  "How it works" (Amigo's numbered steps), a stat strip with 2–3 numbers from the table (with caveat),
  and a footer with license (MIT), UIT (VNU-HCM), team.
- **Demo page:** two-column. Left: case picker (the 3 illustrative cases as cards) + dashed drop-zone
  (disabled state with the 503 explanation when the API reports illustrative mode). Right: result panel —
  image viewer on top, a 14-row findings table with P/N/U chips (sortable, Positive first), and the
  generated FINDINGS paragraph in a document-like card with a "Illustrative" badge. Loading skeletons,
  error state, empty state.
- **Results page:** Stage-1 and Stage-2 tables as Aside-style horizontal bars with a metric tab switcher,
  plus a plain accessible `<table>` under each chart; caveats in visible text right under each chart.
- Responsive down to 375 px; keyboard focus rings; `prefers-reduced-motion` respected; Lighthouse
  accessibility >= 95 locally if available.

## 3. Repo bookkeeping (same commit series)

- `README.md`: a short "Demo website" section pointing to `demo/README.md` (English).
- `CLAUDE.md`: a short bullet under "What this checkout is": `demo/` exists, illustrative mode only,
  no GPU inference, no MIMIC data allowed in it.
- `struct/`: add `struct/project/demo/_index.md` (what it is, API endpoints, modes, constraint 1) and a line
  in `struct/HOME.md` source tree. No patient data.
- `THIRD_PARTY_NOTICES.md`: Next.js (MIT), FastAPI (MIT), Tailwind (MIT), fonts used (OFL), any other
  runtime dependency added.

## 4. Done means

- `cd demo/api && python -m pytest -q` passes; `ruff check demo/api` clean.
- `cd demo/web && pnpm install && pnpm lint && pnpm build` passes.
- Both run together locally (`uvicorn` on 8000, `pnpm dev` on 3000) and the demo page renders an
  illustrative case end to end (verify with `curl` on the API and the build output; a screenshot via
  Playwright is a bonus, not required).
- `git grep -nE "subject_id|study_id|dicom_id|p1[0-9]/p[0-9]{8}" -- demo` returns nothing.
- Commits on branch `feat/demo-website`, NOT pushed, NOT merged.

## Execution report

Executor: Claude sub-agent, 2026-12-05, same checkout, branch `feat/demo-website` (from `main` at `cc0ca2a`).
Not pushed, not merged, nothing deployed, no Railway/Vercel project created.

### Commits

1. `demo/api: FastAPI service ...` — app, schemas, 3 illustrative cases, metrics, Dockerfile, railway.json, tests;
   root `.gitignore` gained the `demo/` build/venv rules.
2. `demo/web: Next.js demo site ...` — landing, `/demo`, `/results`, `/about`, components, `lib/metrics.json`.
3. `docs: ...` — `demo/README.md`, README "Demo website" subsection + tree line, CLAUDE.md bullet under
   "What this checkout is", `struct/project/demo/_index.md` + `struct/HOME.md` tree line, THIRD_PARTY_NOTICES §5.
4. this report.

### Commands and results

| Check | Result |
|---|---|
| `cd demo/api && .venv/bin/python -m pytest -q` (venv: `python3.11 -m venv demo/api/.venv`, gitignored) | **21 passed** (health, status, list/detail, 404, metrics, 503 in illustrative mode, CORS, settings, remote: 413, 415 x3, forward + validate, invalid label -> 502, 13 findings -> 502, upstream 500 -> 502, timeout -> 504; plus web/API metrics sync) |
| `ruff check demo/api` (ruff 0.17.6 from the demo venv; local `demo/api/ruff.toml` extends the root config and only adds `known-first-party = ["app"]`) | All checks passed. No `--fix` run; root `extend-exclude` untouched |
| `cd demo/web && pnpm install && pnpm lint && pnpm build` (Next.js 16.5.0, React 19.3.1, Tailwind 4.3.3, pnpm 12.11.2, node 24.15) | lint clean, build clean, all 5 routes static |
| `docker build demo/api` + `docker run` | `/healthz` 200, `POST /api/analyze` 503, runs as uid 10001 (non-root). Image removed afterwards |
| uvicorn :8000 + `pnpm start` :3000 together | `curl /api/cases` OK, CORS header for `http://localhost:3000` present, `/demo` 200 |
| Headless Chrome screenshots (Playwright MCP bridge was not available) | 1366 px: `/`, `/demo` (empty state), `/demo?case=effusion-basal` (case fetched from the API, 14 P/N/U chips, Positive first, FINDINGS card with "Illustrative" badge), `/results`, `/about`; 375 px: `/`, `/demo?case=devices-edema`. One layout bug found and fixed (case cards overflowed the left column) |
| Lighthouse 12 accessibility (`pnpm dlx lighthouse@12`, headless Chrome) | 100 on `/`, `/demo`, `/demo?case=effusion-basal`, `/results`, `/about` |
| Contrast of every palette text/background pair (computed) | 5.8:1 to 9.9:1, all >= WCAG AA |
| `git grep -nE "subject_id\|study_id\|dicom_id\|p1[0-9]/p[0-9]{8}" -- demo` | no match |

### Deviations / additions to the plan (small)

- Added `GET /api/status` so the frontend knows the mode (drop-zone disabled with the API's own 503 explanation in
  illustrative mode; "API unreachable" message if the API is down).
- Each metric column carries `decimals` (3, or 4 for CheXbert micro F1-14) so 0.390 renders as 0.390 and 0.5645 as
  0.5645; values are the plan's table verbatim. The numbers live in `demo/api/app/metrics.py` and
  `demo/web/lib/metrics.json`; `tests/test_metrics_sync.py` fails on drift (skipped inside the Docker image).
- Illustrative cases carry `score: null` (no invented probabilities).
- `/demo?case=<id>` deep link; upload in remote mode needs a consent checkbox ("no identifiable patient information").
- Fonts: Fraunces (headings) + Geist / Geist Mono (scaffold default), all OFL via `next/font/google`. No icon library;
  icons are inline SVG. The X-ray stand-in is a drawn SVG captioned "Illustrative drawing — not a radiograph".
- `create-next-app` wrote `demo/web/AGENTS.md` (Next.js agent rules); kept, since `next dev` re-creates it.

### Not verified

- The remote-mode upload path in a real browser (covered only by the API tests with a mocked `httpx` transport;
  no GPU inference service exists).
- Railway and Vercel builds themselves. Possible snag: `packageManager: pnpm@12.11.2` — if Vercel cannot provide that
  pnpm, set `ENABLE_EXPERIMENTAL_COREPACK=1` (noted in `demo/README.md`).
- Font rendering offline: `next build` fetched the Google fonts over the network.

### Open issues

- `fastapi.testclient` prints a deprecation warning (Starlette suggests `httpx2`); harmless today.
- Deploy steps for the user are in `demo/README.md` ("Deploy").
