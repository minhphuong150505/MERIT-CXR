"use client";

import type { ExplainResponse } from "@/lib/api";
import { LABEL_TEXT } from "@/lib/findings";
import { LabelChip } from "../label-chip";

export function FindingExplanation({ explanation }: { explanation: ExplainResponse }) {
  const methodLabel =
    explanation.method === "grad_cam" ? "Class-specific Grad-CAM" : explanation.method;
  const viewLabel =
    explanation.view === "lateral"
      ? "Lateral (R1 Swin-LoRA expert)"
      : "Frontal (Stage-1 MHCAC)";

  return (
    <div className="rounded-xl border border-line bg-paper/60 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-3">
        <div>
          <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">
            Selected finding
          </p>
          <p className="mt-0.5 font-display text-xl font-medium text-ink">
            {explanation.finding}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted">Predicted</span>
          <LabelChip label={explanation.predicted_class} size="sm" />
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs sm:grid-cols-3">
        <div>
          <dt className="text-muted">Target class</dt>
          <dd className="mt-0.5 font-semibold text-ink">
            {LABEL_TEXT[explanation.target_class]}
          </dd>
        </div>
        <div>
          <dt className="text-muted">Target class score</dt>
          <dd className="mt-0.5 font-mono font-semibold text-ink tabular">
            {explanation.score.toFixed(3)}
          </dd>
        </div>
        <div>
          <dt className="text-muted">Class margin (S_c)</dt>
          <dd className="mt-0.5 font-mono font-semibold text-ink tabular">
            {explanation.class_margin >= 0 ? "+" : ""}
            {explanation.class_margin.toFixed(2)}
          </dd>
        </div>
        <div>
          <dt className="text-muted">Method</dt>
          <dd className="mt-0.5 font-medium text-ink">{methodLabel}</dd>
        </div>
        <div>
          <dt className="text-muted">View</dt>
          <dd className="mt-0.5 font-medium text-ink">{viewLabel}</dd>
        </div>
        <div>
          <dt className="text-muted">Version</dt>
          <dd className="mt-0.5 font-mono text-ink-2">
            {explanation.model_version ?? "live"} · XAI v{explanation.xai_version}
          </dd>
        </div>
      </dl>

      {explanation.streams_used && explanation.streams_used.length > 0 ? (
        <p className="mt-3 text-[0.72rem] text-muted">
          Visual streams:{" "}
          <span className="font-mono text-ink-2">{explanation.streams_used.join(", ")}</span>
        </p>
      ) : null}

      <p className="mt-3 border-t border-dashed border-line-strong pt-3 text-xs leading-5 text-ink-2">
        Grad-CAM differentiates the three-class margin{" "}
        <span className="font-mono">S_c = z_c − max(z_j, j ≠ c)</span> with respect to visual
        patch activations and projects the result back to the original radiograph aspect ratio.{" "}
        <span className="font-medium text-ink">
          Attribution maps show model sensitivity, not definitive pathology boundaries.
        </span>
      </p>
    </div>
  );
}
