import type { AlignmentStatus, ApiError, ExplainView, R1FindingImpact, R1FusionImpact } from "./api";
import type { Finding, Label } from "./findings";

function isApiError(err: unknown): err is ApiError {
  return (
    err instanceof Error &&
    err.name === "ApiError" &&
    "status" in err
  );
}

export type HeatmapViewMode = "original" | "heatmap" | "overlay";

export const VIEW_MODES: readonly HeatmapViewMode[] = ["original", "heatmap", "overlay"] as const;
export const TARGET_CLASSES: readonly Label[] = ["positive", "uncertain", "negative"] as const;
export const DEFAULT_OPACITY = 0.65;

export const ALIGNMENT_META: Record<
  AlignmentStatus,
  { label: string; description: string; badgeClass: string }
> = {
  consistent: {
    label: "Consistent",
    description: "Text polarity matches the Stage-1 predicted class for CheXpert-14.",
    badgeClass: "bg-neg-bg text-neg ring-neg-line",
  },
  inconsistent: {
    label: "Inconsistent",
    description: "Text polarity differs from the Stage-1 predicted class for at least one CheXpert-14 mention.",
    badgeClass: "bg-pos-bg text-pos ring-pos-line",
  },
  not_verifiable: {
    label: "Not verifiable",
    description: "No CheXpert-14 mention matched, or mentions belong to the extended taxonomy without a Stage-1 classifier.",
    badgeClass: "bg-paper-2 text-ink-2 ring-line-strong",
  },
};

export function explanationCacheKey(finding: string, targetClass: Label, view: ExplainView): string {
  return `${finding}::${targetClass}::${view}`;
}

export function clampOpacity(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_OPACITY;
  return Math.max(0, Math.min(1, value));
}

export function defaultTargetClass(finding: Finding): Label {
  return finding.label;
}

export function formatSignedDelta(delta: number): string {
  if (!Number.isFinite(delta) || Math.abs(delta) < 0.005) return "0.00";
  return `${delta > 0 ? "+" : ""}${delta.toFixed(2)}`;
}

export function getR1FindingImpact(
  r1Fusion: R1FusionImpact | null | undefined,
  findingName: string | null | undefined,
): R1FindingImpact | null {
  if (!r1Fusion || !r1Fusion.available || !findingName) return null;
  return r1Fusion.findings.find((item) => item.name === findingName) ?? null;
}

export function explainErrorMessage(err: unknown): string {
  if (isApiError(err)) {
    if (err.code === "network") {
      return "The demo API or GPU service could not be reached (offline). Your findings and report remain available.";
    }
    if (err.status === 429 || err.code === "rate_limited") {
      return `${err.message} Rate limit protects the GPU — please wait briefly before requesting another heatmap.`;
    }
    if (err.code === "gpu_busy") {
      return "The GPU is busy processing another request. Please try again in a few seconds.";
    }
    if (err.code === "invalid_explanation" || err.code === "invalid_explanation_response") {
      return "The explanation service returned an invalid payload. Your findings and report remain unaffected.";
    }
    if (err.code === "explanation_unavailable" || err.code === "live_inference_unavailable") {
      return "On-demand explanation is currently unavailable on the GPU service.";
    }
    return err.message;
  }
  return "Could not generate an explanation right now. Your findings and report remain available.";
}
