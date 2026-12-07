"use client";

import type { ExplainResponse, ExplainView, R1FusionImpact } from "@/lib/api";
import type { Finding, Label } from "@/lib/findings";
import type { HeatmapViewMode } from "@/lib/xai";
import { Alert, Refresh } from "../icons";
import { FindingExplanation } from "./finding-explanation";
import { HeatmapControls } from "./heatmap-controls";
import { HeatmapViewer } from "./heatmap-viewer";
import { R1ImpactPanel } from "./r1-impact-panel";

export function ExplanationPanel({
  illustrative,
  findings,
  selectedFinding,
  onSelectFinding,
  targetClass,
  onTargetClassChange,
  view,
  onViewChange,
  mode,
  onModeChange,
  opacity,
  onOpacityChange,
  onReset,
  frontalUrl,
  frontalRotation,
  lateralUrl,
  lateralRotation,
  explanation,
  loading,
  error,
  onRetry,
  r1Fusion,
}: {
  illustrative: boolean;
  findings: Finding[];
  selectedFinding: Finding | null;
  onSelectFinding?: (finding: Finding) => void;
  targetClass: Label;
  onTargetClassChange: (cls: Label) => void;
  view: ExplainView;
  onViewChange: (view: ExplainView) => void;
  mode: HeatmapViewMode;
  onModeChange: (mode: HeatmapViewMode) => void;
  opacity: number;
  onOpacityChange: (opacity: number) => void;
  onReset: () => void;
  frontalUrl: string | null;
  frontalRotation: number;
  lateralUrl: string | null;
  lateralRotation: number;
  explanation: ExplainResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  r1Fusion?: R1FusionImpact | null;
}) {
  if (illustrative) {
    return (
      <section
        aria-labelledby="xai-heading"
        className="rounded-xl border border-line bg-surface p-5 sm:p-6"
      >
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
          Explainable AI
        </p>
        <h3 id="xai-heading" className="mt-1 font-display text-xl font-medium text-ink">
          Visual attribution unavailable for illustrative cases
        </h3>
        <p className="mt-3 rounded-lg bg-unc-bg px-3.5 py-2.5 text-sm leading-6 text-unc ring-1 ring-inset ring-unc-line">
          Illustrative case — not model output. No model-generated Grad-CAM heatmap is available
          here, and MERIT-CXR never fabricates synthetic heatmaps for example cases. Use Live
          inference with an uploaded radiograph to generate on-demand Grad-CAM maps.
        </p>
      </section>
    );
  }

  const hasLateral = Boolean(lateralUrl);
  const activeUrl = view === "lateral" && lateralUrl ? lateralUrl : frontalUrl;
  const activeRotation = view === "lateral" && lateralUrl ? lateralRotation : frontalRotation;
  const highlighted = findings.filter((f) => f.label !== "negative").slice(0, 6);

  return (
    <section
      aria-labelledby="xai-heading"
      className="space-y-5 rounded-xl border border-line bg-surface p-5 shadow-card sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent-ink">
            Explainable AI
          </p>
          <h3 id="xai-heading" className="mt-1 font-display text-xl font-medium text-ink">
            {selectedFinding
              ? `Class-specific Grad-CAM — ${selectedFinding.name}`
              : "Inspect classifier visual sensitivity"}
          </h3>
        </div>
        <span className="rounded-full bg-paper-2 px-2.5 py-1 text-xs font-medium text-ink-2">
          On-demand · independent observer
        </span>
      </div>

      {!selectedFinding ? (
        <div className="rounded-xl border border-dashed border-line-strong bg-paper/60 p-6 text-center">
          <p className="font-display text-lg font-medium text-ink">
            Select any of the 14 findings above to compute its Grad-CAM map
          </p>
          <p className="mx-auto mt-1.5 max-w-lg text-xs leading-5 text-ink-2">
            Explanations run on demand for one finding and one target class (Positive, Uncertain, or
            Negative) at a time without altering your original predictions or report.
          </p>
          {highlighted.length > 0 && onSelectFinding ? (
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {highlighted.map((item) => (
                <button
                  key={item.name}
                  type="button"
                  onClick={() => onSelectFinding(item)}
                  className="rounded-full bg-accent-soft px-3 py-1 text-xs font-semibold text-accent-ink ring-1 ring-inset ring-accent/25 transition-colors hover:bg-accent hover:text-white"
                >
                  Explain {item.name}
                </button>
              ))}
            </div>
          ) : null}
        </div>
      ) : (
        <div className="space-y-4">
          <HeatmapControls
            mode={mode}
            onModeChange={onModeChange}
            opacity={opacity}
            onOpacityChange={onOpacityChange}
            targetClass={targetClass}
            onTargetClassChange={onTargetClassChange}
            view={view}
            onViewChange={onViewChange}
            hasLateral={hasLateral}
            onReset={onReset}
            disabled={loading}
          />

          {error ? (
            <div
              role="alert"
              className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-pos-line bg-pos-bg p-4 text-pos"
            >
              <div className="flex items-start gap-2.5">
                <Alert className="mt-0.5 size-4 shrink-0" />
                <div className="text-xs leading-5">
                  <p className="font-semibold">Explanation could not be generated</p>
                  <p className="mt-0.5">{error}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={onRetry}
                className="inline-flex items-center gap-1.5 rounded-md bg-surface px-3 py-1.5 text-xs font-semibold text-ink ring-1 ring-line-strong hover:ring-ink-2"
              >
                <Refresh className="size-3.5" />
                Retry
              </button>
            </div>
          ) : null}

          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] xl:items-start">
            <HeatmapViewer
              imageUrl={activeUrl}
              rotation={activeRotation}
              explanation={explanation}
              mode={mode}
              opacity={opacity}
              loading={loading}
              viewLabel={view === "lateral" ? "Lateral" : "Frontal"}
            />

            {explanation ? (
              <FindingExplanation explanation={explanation} />
            ) : (
              <div className="rounded-xl border border-line bg-paper/60 p-4 text-xs leading-5 text-ink-2">
                {loading
                  ? "Running on-demand class-specific Grad-CAM on the GPU service…"
                  : "Explanation metadata will appear here once the heatmap is generated."}
              </div>
            )}
          </div>
        </div>
      )}

      {r1Fusion && r1Fusion.available ? (
        <R1ImpactPanel
          r1Fusion={r1Fusion}
          selectedFinding={selectedFinding?.name ?? null}
          onSelectFindingName={
            onSelectFinding
              ? (name) => {
                  const found = findings.find((f) => f.name === name);
                  if (found) onSelectFinding(found);
                }
              : undefined
          }
        />
      ) : null}
    </section>
  );
}
