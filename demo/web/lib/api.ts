import type { Finding, FindingProbabilities, Label } from "./findings";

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

export type R1FindingImpact = {
  name: string;
  frontal_label: Label;
  lateral_label: Label;
  fused_label: Label;
  frontal_score: number;
  lateral_score: number;
  fused_score: number;
  frontal_probabilities: FindingProbabilities;
  lateral_probabilities: FindingProbabilities;
  fused_probabilities: FindingProbabilities;
  delta_probabilities: FindingProbabilities;
  label_changed: boolean;
  max_abs_delta: number;
};

export type R1FusionImpact = {
  available: boolean;
  method: string;
  num_label_changes: number;
  findings: R1FindingImpact[];
  note: string;
};

export type AlignmentStatus = "consistent" | "inconsistent" | "not_verifiable";

export type SentenceMention = {
  finding: string;
  polarity: Label;
  tier: "chexpert_14" | "extended";
  stage1_label: Label | null;
  stage1_score: number | null;
  stage1_probabilities?: FindingProbabilities | null;
  alignment: AlignmentStatus;
};

export type SentenceAlignmentRecord = {
  index: number;
  text: string;
  char_start: number;
  char_end: number;
  alignment: AlignmentStatus;
  has_chexpert14: boolean;
  has_extended: boolean;
  mentions: SentenceMention[];
};

export type ReportAttribution = {
  labeler: string;
  lexicon_version: string;
  lexicon_hash: string;
  lexicon_labels?: string | null;
  parse_coverage: number;
  num_sentences: number;
  num_labelled_sentences: number;
  summary: Record<AlignmentStatus, number>;
  sentences: SentenceAlignmentRecord[];
  spatial_grounding_available: boolean;
  note: string;
};

export type AnalyzeResult = {
  findings: Finding[];
  report_findings: string;
  model_version: string | null;
  illustrative: boolean;
  r1_fusion?: R1FusionImpact | null;
  report_attribution?: ReportAttribution | null;
};

export type ExplainView = "frontal" | "lateral";

export type ExplainRequest = {
  study: UploadStudy;
  finding: string;
  targetClass: Label;
  view: ExplainView;
};

export type ExplainResponse = {
  status: "success";
  schema_version: string;
  finding: string;
  target_class: Label;
  predicted_class: Label;
  method: string;
  view: ExplainView;
  score: number;
  class_margin: number;
  probabilities?: FindingProbabilities | null;
  heatmap_png_base64: string;
  width: number;
  height: number;
  streams_used?: string[] | null;
  model_version: string | null;
  xai_version: string;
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
  explain: async (req: ExplainRequest, signal?: AbortSignal): Promise<ExplainResponse> => {
    const body = new FormData();
    body.append("file", req.study.frontal.file);
    body.append("file_rotation", String(req.study.frontal.rotation));
    if (req.study.lateral) {
      body.append("lateral", req.study.lateral.file);
      body.append("lateral_rotation", String(req.study.lateral.rotation));
    }
    body.append("finding", req.finding);
    body.append("target_class", req.targetClass);
    body.append("view", req.view);
    const headers = req.study.externalReviewConsent ? { "X-External-Review-Consent": "1" } : undefined;
    const payload = await request<ExplainResponse>("/api/explain", {
      method: "POST",
      body,
      headers,
      signal,
    });
    const valid =
      payload &&
      payload.status === "success" &&
      typeof payload.heatmap_png_base64 === "string" &&
      payload.heatmap_png_base64.length > 0 &&
      typeof payload.width === "number" &&
      payload.width > 0 &&
      typeof payload.height === "number" &&
      payload.height > 0 &&
      typeof payload.score === "number" &&
      Number.isFinite(payload.score) &&
      typeof payload.class_margin === "number" &&
      Number.isFinite(payload.class_margin);
    if (!valid) {
      throw new ApiError(
        "The explanation service returned an invalid heatmap payload.",
        502,
        "invalid_explanation",
      );
    }
    return payload;
  },
};
