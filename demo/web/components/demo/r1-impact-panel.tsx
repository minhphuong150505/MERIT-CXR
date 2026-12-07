"use client";

import type { R1FusionImpact } from "@/lib/api";
import { LABEL_TEXT, type Label } from "@/lib/findings";
import { formatSignedDelta, getR1FindingImpact } from "@/lib/xai";
import { LabelChip } from "../label-chip";

const CLASSES: readonly Label[] = ["positive", "uncertain", "negative"] as const;

export function R1ImpactPanel({
  r1Fusion,
  selectedFinding,
  onSelectFindingName,
}: {
  r1Fusion: R1FusionImpact;
  selectedFinding: string | null;
  onSelectFindingName?: (findingName: string) => void;
}) {
  const active =
    getR1FindingImpact(r1Fusion, selectedFinding) ??
    r1Fusion.findings.find((item) => item.label_changed) ??
    r1Fusion.findings[0];

  const shifted = r1Fusion.findings.filter((item) => item.label_changed);

  return (
    <section
      aria-labelledby="r1-fusion-heading"
      className="rounded-xl border border-line bg-surface p-5 shadow-card"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-3.5">
        <div>
          <p className="text-[0.7rem] font-semibold uppercase tracking-[0.16em] text-accent-ink">
            Output-level multi-view fusion
          </p>
          <h4 id="r1-fusion-heading" className="mt-1 font-display text-lg font-medium text-ink">
            R1 lateral fusion impact
          </h4>
        </div>
        <span className="rounded-full bg-paper-2 px-2.5 py-1 font-mono text-xs font-medium text-ink-2">
          {r1Fusion.num_label_changes === 0
            ? "0 class changes"
            : `${r1Fusion.num_label_changes} class ${r1Fusion.num_label_changes === 1 ? "change" : "changes"}`}
        </span>
      </div>

      {shifted.length > 0 && onSelectFindingName ? (
        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-muted">Shifted by R1:</span>
          {shifted.map((item) => (
            <button
              key={item.name}
              type="button"
              onClick={() => onSelectFindingName(item.name)}
              className={`rounded-full px-2.5 py-0.5 font-medium ring-1 ring-inset transition-colors ${
                active?.name === item.name
                  ? "bg-accent text-white ring-accent"
                  : "bg-accent-soft text-accent-ink ring-accent/25 hover:bg-accent/15"
              }`}
            >
              {item.name}
            </button>
          ))}
        </div>
      ) : null}

      {active ? (
        <div className="mt-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-ink">{active.name}</p>
            {active.label_changed ? (
              <span className="rounded-full bg-unc-bg px-2.5 py-0.5 text-xs font-semibold text-unc ring-1 ring-inset ring-unc-line">
                Predicted class shifted: {LABEL_TEXT[active.frontal_label]} →{" "}
                {LABEL_TEXT[active.fused_label]}
              </span>
            ) : (
              <span className="rounded-full bg-paper-2 px-2.5 py-0.5 text-xs font-medium text-ink-2">
                Predicted class unchanged ({LABEL_TEXT[active.fused_label]})
              </span>
            )}
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border border-line bg-paper/60 p-3">
              <p className="text-[0.68rem] font-semibold uppercase tracking-[0.12em] text-muted">
                1. Frontal Stage-1 (OFF)
              </p>
              <div className="mt-2 flex items-center justify-between gap-2">
                <LabelChip label={active.frontal_label} size="sm" />
                <span className="font-mono text-xs font-semibold text-ink tabular">
                  {active.frontal_score.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-line bg-paper/60 p-3">
              <p className="text-[0.68rem] font-semibold uppercase tracking-[0.12em] text-muted">
                2. Lateral expert
              </p>
              <div className="mt-2 flex items-center justify-between gap-2">
                <LabelChip label={active.lateral_label} size="sm" />
                <span className="font-mono text-xs font-semibold text-ink tabular">
                  {active.lateral_score.toFixed(2)}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-accent/35 bg-accent-soft/45 p-3">
              <p className="text-[0.68rem] font-semibold uppercase tracking-[0.12em] text-accent-ink">
                3. Final R1 fused
              </p>
              <div className="mt-2 flex items-center justify-between gap-2">
                <LabelChip label={active.fused_label} size="sm" />
                <span className="font-mono text-xs font-semibold text-ink tabular">
                  {active.fused_score.toFixed(2)}
                </span>
              </div>
            </div>
          </div>

          <div className="overflow-x-auto rounded-lg border border-line">
            <table className="w-full text-xs">
              <thead className="bg-paper-2/70 text-[0.68rem] uppercase tracking-[0.12em] text-muted">
                <tr>
                  <th scope="col" className="px-3 py-2 text-left font-semibold">Class</th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">Before (Frontal)</th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">Lateral expert</th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">After (R1)</th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">Change (Δ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {CLASSES.map((cls) => {
                  const before = active.frontal_probabilities[cls];
                  const lat = active.lateral_probabilities[cls];
                  const after = active.fused_probabilities[cls];
                  const delta = active.delta_probabilities[cls];
                  return (
                    <tr key={cls}>
                      <th scope="row" className="px-3 py-2 text-left font-medium text-ink">
                        {LABEL_TEXT[cls]}
                      </th>
                      <td className="px-3 py-2 text-right font-mono text-ink-2 tabular">
                        {before.toFixed(3)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-ink-2 tabular">
                        {lat.toFixed(3)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono font-semibold text-ink tabular">
                        {after.toFixed(3)}
                      </td>
                      <td
                        className={`px-3 py-2 text-right font-mono font-semibold tabular ${
                          delta > 0.005
                            ? "text-accent-ink"
                            : delta < -0.005
                              ? "text-pos"
                              : "text-muted"
                        }`}
                      >
                        {formatSignedDelta(delta)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      <p className="mt-4 border-t border-dashed border-line-strong pt-3 text-xs leading-5 text-muted">
        {r1Fusion.note}
      </p>
    </section>
  );
}
