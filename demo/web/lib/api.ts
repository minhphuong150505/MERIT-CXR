import type { Finding } from "./findings";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

export type DemoStatus = {
  mode: "illustrative" | "remote";
  live_inference: boolean;
  message: string;
  max_upload_mb: number;
  accepted_types: string[];
};

export type CaseSummary = {
  id: string;
  title: string;
  subtitle: string;
  view: string;
  illustrative: boolean;
  image_url?: string | null;
  image_credit?: string | null;
  image_source_url?: string | null;
};

export type CaseDetail = CaseSummary & {
  findings: Finding[];
  report_findings: string;
  note: string;
};

export type UploadView = { file: File; rotation: number };
export type UploadStudy = { frontal: UploadView; lateral?: UploadView; externalReviewConsent: boolean };

export type AnalyzeResult = {
  findings: Finding[];
  report_findings: string;
  model_version: string | null;
  illustrative: boolean;
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
    readonly code?: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, { ...init, cache: "no-store" });
  } catch {
    throw new ApiError(
      `Could not reach the demo API at ${API_BASE_URL}. Is it running?`,
      null,
      "network",
    );
  }
  if (!response.ok) {
    let detail = `The demo API answered HTTP ${response.status}.`;
    let code: string | undefined;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
      if (typeof body?.error === "string") code = body.error;
    } catch {
      /* body was not JSON; keep the generic message */
    }
    throw new ApiError(detail, response.status, code);
  }
  return (await response.json()) as T;
}

export const api = {
  status: (signal?: AbortSignal) => request<DemoStatus>("/api/status", { signal }),
  cases: (signal?: AbortSignal) => request<CaseSummary[]>("/api/cases", { signal }),
  case: (id: string, signal?: AbortSignal) =>
    request<CaseDetail>(`/api/cases/${encodeURIComponent(id)}`, { signal }),
  analyze: (study: UploadStudy, signal?: AbortSignal) => {
    const body = new FormData();
    body.append("file", study.frontal.file);
    body.append("file_rotation", String(study.frontal.rotation));
    if (study.lateral) {
      body.append("lateral", study.lateral.file);
      body.append("lateral_rotation", String(study.lateral.rotation));
    }
    const headers = study.externalReviewConsent ? { "X-External-Review-Consent": "1" } : undefined;
    return request<AnalyzeResult>("/api/analyze", { method: "POST", body, headers, signal });
  },
};
