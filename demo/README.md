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
  **Live inference is invite-only** (see [Access to the live demo](#access-to-the-live-demo)).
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
cp .env.example .env.local          # MERIT_API_ORIGIN=http://localhost:8000 (rewrite target)
pnpm install
pnpm dev
```

Open <http://localhost:3000/demo> to choose a demo. Use `/demo/cases?case=effusion-basal`
to share a specific illustrative case. `/demo/live` asks for an invite code, then the research-use
terms, and only then shows the upload form. Public pages link to it only through a small
"Have an invite code?" line.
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
| GET | `/api/session` | `{active, terms_version, terms_accepted, expires_at}` for the current cookie. |
| POST | `/api/session` | `{"code": ...}` -> sets the session cookie. 401 `invalid_invite` (same answer for unknown, expired and revoked codes), 429 when rate limited. |
| POST | `/api/session/terms` | `{"version": ..., "accepted": true}` records consent to the current terms version. |
| DELETE | `/api/session` | Ends the session. |

In remote mode `/api/analyze` and `/api/explain` answer 401 without a valid session (missing,
forged, expired, or its invite revoked/expired) and 403 `terms_required` before the terms are
accepted. `/api/status` never returns `MERIT_INFERENCE_URL`; it returns `image_review_provider` as
reported by the GPU, and reports live inference off when the GPU names none.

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
| `REDIS_URL` | api | — | required in `remote` mode: quotas, invites, sessions |
| `MERIT_SESSION_SECRET` | api | — | required in `remote` mode, >= 32 random chars: signs session cookies |
| `MERIT_INVITE_PEPPER` | api | — | required in `remote` mode, >= 32 random chars, different from the session secret: HMAC key for invite codes |
| `MERIT_IMAGE_REVIEW_PROVIDER` | gpu | — | name of the image-review provider, shown in the consent text; the GPU service refuses to go live without it |
| `MERIT_EXTERNAL_IMAGE_REVIEW` | gpu | `1` | `0` switches the external (Sonnet) image review off: only the local guards run and no provider name is needed |
| `MERIT_API_ORIGIN` | web | `http://localhost:8000` | server-side rewrite target for `/api/*` (read at build time). Replaces `NEXT_PUBLIC_API_BASE_URL`, which is no longer read |

Generate the two API secrets with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Changing `MERIT_SESSION_SECRET` ends every session; changing `MERIT_INVITE_PEPPER` invalidates every
invite code.

## Deploy

See [the GPU service instructions](gpu/README.md) for running the model and configuring Funnel.
Deploy `api/` to Railway and `web/` to Vercel using their existing project roots.

- On Railway, configure `REDIS_URL` from the private Redis service, `MERIT_INFERENCE_URL` ending
  in `/analyze`, `MERIT_INFERENCE_TOKEN`, and `MERIT_MONITOR_TOKEN`. Confirm that Railway's edge
  replaces the client-IP header before enabling `MERIT_TRUST_RAILWAY_IP=1`. Set
  `MERIT_DEMO_MODE=remote` to allow uploads when the GPU is ready.
- Also set `MERIT_SESSION_SECRET` and `MERIT_INVITE_PEPPER` on Railway; remote mode refuses to
  start without them. Set `MERIT_IMAGE_REVIEW_PROVIDER` on the GPU machine.
- On the public Vercel project, configure `MERIT_API_ORIGIN` to the Railway API origin and
  redeploy (it is read at build time). The browser then only talks to the Vercel origin.
- Create a separate Vercel project from `web/` and set Vercel Authentication to **All
  Deployments** before deploying with `MERIT_DASHBOARD_ENABLED=1`. Configure
  `MERIT_MONITOR_API_URL` to the Railway base URL and `MERIT_MONITOR_TOKEN` to the matching
  Railway secret. Open `/monitor` after signing in.

### Private copy on the training machine

Since 2026-12-30 the training machine also runs the whole demo in `~/merit-cxr-demo-local`
(`docker-compose.yml`: Redis 6390, API 8012, web 3100, all on 127.0.0.1), published by
`tailscale serve --https=8444` to the tailnet only. Never enable Funnel for 8444. It still needs an
invite code: `docker compose exec api python -m app.invites create --label <slug>`. After a change,
pull `repo/`, rebuild `api` and run the web build again (`MERIT_API_ORIGIN=http://127.0.0.1:8012`).

## Access to the live demo

The live model was trained on MIMIC-CXR (PhysioNet credentialed access) and its report generator is
built on MedGemma (HAI-DEF terms), so it is not public. Only people holding a personal invite code
can use it: the advisor and committee, team members and reviewers.

**Invite codes.** Run the CLI wherever `REDIS_URL` and `MERIT_INVITE_PEPPER` point at the
production values (for example `railway run`):

```bash
cd demo/api
.venv/bin/python -m app.invites create --label reviewer-1 --expires-days 30   # prints the code ONCE
.venv/bin/python -m app.invites list                                           # id, label, status, usage; never codes
.venv/bin/python -m app.invites revoke <id>
```

Labels are lowercase slugs (`advisor`, `committee-2`, `reviewer-1`); never put a real name in one,
since reviewers may be anonymous. Redis stores only `HMAC-SHA256(pepper, code)`, the label, the
creation and expiry times, a revoked flag and per-label usage counts (`analyze`, `explain`). No raw
code, no client IP (rate-limit keys are HMACs of the address) and no image is stored. Send each code
to its holder over a private channel.

**Sessions.** `POST /api/session` exchanges a code for an `__Host-merit_session` cookie: `HttpOnly`,
`Secure`, `SameSite=Strict`, `Path=/`, at most 8 hours and never past the invite's expiry, signed
with `MERIT_SESSION_SECRET` and backed by a Redis record, so revoking the invite ends its sessions at
once. Attempts are limited to 10 per client IP per 15 minutes, plus a global ceiling of 200 failed
attempts per 15 minutes against distributed guessing. Before the first upload the user accepts the
research-use terms (no clinical use, no identifiable images, links to the HAI-DEF Terms of Use and
Prohibited Use Policy); the session records the terms version and the time of consent.

**Why a same-origin rewrite.** `next.config.ts` rewrites `/api/*` to `MERIT_API_ORIGIN`, so the
cookie is first-party to the Vercel domain and `SameSite=Strict` holds. A cross-site cookie set by
Railway would need `SameSite=None` and is blocked by browsers that drop third-party cookies. Local
route handlers (`/api/ops`) still win over the rewrite. Behind the rewrite every request reaches
Railway from Vercel's egress, so with `MERIT_TRUST_RAILWAY_IP=1` the API keys its limits on the first
address in `X-Vercel-Forwarded-For`. A caller who bypasses Vercel can forge that header, which is why
the global failure ceiling exists. The cookie needs HTTPS: on plain `http://localhost` browsers
refuse `Secure` `__Host-` cookies, except Chrome and Firefox, which treat localhost as secure.

**Why not Vercel Authentication.** The site runs on the Vercel Hobby plan, where Vercel
Authentication is meant for the owner's own deployments (by our reading of Vercel's plan docs, it
does not cover the production domain there) and admits Vercel accounts, not named external
reviewers. Shareable Links grant access to anyone who holds the URL, cannot be issued per person,
cannot be revoked one at a time and carry no labels. The gate therefore lives in `demo/api`, where
every live request is checked.

**Research-only output.** Live findings tables and reports carry "RESEARCH OUTPUT – NOT FOR
CLINICAL USE"; the API burns the same label into every Grad-CAM PNG (pixels and a PNG text chunk).
The page offers no copy, download or PDF action and disables text selection on generated reports.
The consent sentence names the provider from `MERIT_IMAGE_REVIEW_PROVIDER` and says that only
normalized pixels, without file metadata, are sent to it.

## Design notes

Warm off-white paper (`#faf8f4`), near-black ink, one deep-teal accent (`#0f5257`), Fraunces for
headings, Geist and Geist Mono for text and numbers. Every text/background pair is at least
4.5:1 (WCAG AA). The layout follows Mobbin references noted in
`docs/handoff/plan-2026-12-05-demo-website.md`: a split hero with a stacked product panel, numbered
"how it works" steps, a dashed drop-zone beside a result panel, and horizontal metric bars with
tabs and a plain table under each chart. Motion is turned off under `prefers-reduced-motion`.

Licenses of the frameworks and fonts: see `THIRD_PARTY_NOTICES.md`, section 5.
