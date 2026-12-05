> Source: `demo/` (2 ứng dụng: `api/`, `web/`)

> Status: ✅ ACTIVE (chế độ illustrative) · chưa deploy
> Last verified against source: 2026-12-05 · branch `feat/demo-website`

# `demo/`

## Purpose

Website demo công khai của MERIT-CXR: frontend Next.js (`demo/web`, cho Vercel) và backend FastAPI
(`demo/api`, cho Railway). Hướng dẫn chạy và deploy: [`demo/README.md`](../../../demo/README.md).
Kế hoạch gốc: `docs/handoff/plan-2026-12-05-demo-website.md`.

**Không chạy mô hình.** `demo/api` không import `merit_cxr`, torch hay LAVIS; nó độc lập hoàn toàn với
Stage 1 / Stage 2. Xóa `demo/` không làm thay đổi pipeline.

## Ràng buộc bắt buộc

1. **Không có dữ liệu MIMIC-CXR nào trong `demo/`** — không ảnh X-quang, không text báo cáo, không
   `subject_id` / `study_id` / `dicom_id`, không dòng dự đoán (PhysioNet DUA, repo public). Ba ca mẫu là
   **minh họa**: ảnh vẽ bằng SVG (`web/components/xray-placeholder.tsx`), text viết tay chung chung, gắn nhãn
   "Illustrative example — not model output".
2. **Ba lớp, không nhị phân (D-023):** mọi finding là `positive` / `negative` / `uncertain`; schema
   (`api/app/schemas.py`) từ chối nhãn khác và đòi đủ đúng 14 finding CheXpert.
3. **Số liệu chép nguyên văn** (D-030 / D-031) kèm caveat; nằm hai nơi, `api/app/metrics.py` và
   `web/lib/metrics.json`, được `api/tests/test_metrics_sync.py` ghim bằng nhau.
4. Banner "Research prototype — not a medical device" trên mọi trang.

## Hai chế độ (`MERIT_DEMO_MODE`)

| Mode | `POST /api/analyze` |
|---|---|
| `illustrative` (mặc định, chạy trên Railway) | 503 + JSON giải thích; không đọc, không lưu, không chuyển tiếp file |
| `remote` | kiểm tra file (PNG/JPEG theo magic bytes, ≤ 10 MB → 415 / 413), chuyển tới `MERIT_INFERENCE_URL`, validate câu trả lời theo `AnalyzeResult` (sai → 502, timeout → 504). Dịch vụ GPU đó **chưa tồn tại** |

## API endpoints (`api/app/routes.py`)

| Method | Path | |
|---|---|---|
| GET | `/healthz` | health check của Railway |
| GET | `/api/status` | mode, có live inference không, giới hạn upload |
| GET | `/api/cases`, `/api/cases/{id}` | 3 ca minh họa; 404 nếu không có |
| GET | `/api/metrics` | bảng Stage 1 / Stage 2 + caveat |
| POST | `/api/analyze` | xem bảng mode |

## Children

| Đường dẫn | Vai trò |
|---|---|
| `api/app/main.py` | `create_app(settings)`, CORS từ `ALLOWED_ORIGINS`, `/healthz` |
| `api/app/config.py` | `Settings.from_env()` |
| `api/app/schemas.py` | `Finding`, `CaseSummary`, `CaseDetail`, `AnalyzeResult`, `StatusResponse` |
| `api/app/cases.py` | 3 ca minh họa viết tay |
| `api/app/metrics.py` | số liệu hiển thị |
| `api/tests/` | 21 test pytest (CPU, không cần data) |
| `api/Dockerfile`, `api/railway.json` | python:3.11-slim, user không phải root, health check `/healthz` |
| `web/app/` | trang `/`, `/demo` (hỗ trợ `?case=<id>`), `/results`, `/about` |
| `web/components/` | chip P/N/U (màu + icon + chữ), bảng finding sắp xếp được, biểu đồ thanh có tab, drop-zone |
| `web/lib/api.ts` | client gọi `NEXT_PUBLIC_API_BASE_URL` |

## Callers / callees

Không module nào trong `src/merit_cxr/` gọi `demo/`, và `demo/` không gọi module nào của repo.
