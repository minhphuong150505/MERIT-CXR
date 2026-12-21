"use client";

import { useMemo, useState } from "react";

import { countLabels, type Finding, LABEL_TEXT, sortFindings } from "@/lib/findings";
import { RESEARCH_OUTPUT_LABEL } from "@/lib/live-gate";
import { Sort } from "./icons";
import { LabelChip } from "./label-chip";

type SortKey = "label" | "name";

export function FindingsTable({
  findings,
  caption,
  selectedFinding = null,
  onSelectFinding,
  researchOutput = false,
}: {
  findings: Finding[];
  caption: string;
  selectedFinding?: string | null;
  onSelectFinding?: (finding: Finding) => void;
  /** Model output from the live demo: carries the not-for-clinical-use label. */
  researchOutput?: boolean;
}) {
  const [sortBy, setSortBy] = useState<SortKey>("label");
  const rows = useMemo(() => sortFindings(findings, sortBy), [findings, sortBy]);
  const counts = countLabels(findings);
  const hasScores = findings.some((f) => f.score !== null);
  const interactive = typeof onSelectFinding === "function";

  const header = (key: SortKey, text: string, align = "text-left") => (
    <th scope="col" aria-sort={sortBy === key ? "ascending" : "none"} className={`px-4 py-2.5 ${align}`}>
      <button
        type="button"
        onClick={() => setSortBy(key)}
        className={`inline-flex items-center gap-1.5 rounded text-xs font-semibold uppercase tracking-[0.12em] ${
          sortBy === key ? "text-ink" : "text-muted hover:text-ink"
        }`}
      >
        {text}
        <Sort className={`size-3.5 ${sortBy === key ? "opacity-100" : "opacity-50"}`} />
        <span className="sr-only">{sortBy === key ? "(sorted)" : "(sort by this column)"}</span>
      </button>
    </th>
  );

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-surface">
      {researchOutput ? (
        <p className="border-b border-line bg-ink px-4 py-1.5 text-center text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-paper">
          {RESEARCH_OUTPUT_LABEL}
        </p>
      ) : null}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3">
        <div>
          <p className="text-sm font-semibold text-ink">14 findings</p>
          {interactive ? (
            <p className="mt-0.5 text-xs text-muted">
              Select a finding to inspect its on-demand Grad-CAM explanation below.
            </p>
          ) : null}
        </div>
        <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted">
          {(["positive", "uncertain", "negative"] as const).map((l) => (
            <span key={l}>
              <span className="font-mono font-semibold text-ink tabular">{counts[l]}</span> {LABEL_TEXT[l]}
            </span>
          ))}
        </p>
      </div>
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead className="bg-paper-2/60">
          <tr>
            {header("name", "Finding")}
            {header("label", "Class", "text-right")}
            {hasScores ? (
              <th scope="col" className="px-4 py-2.5 text-right text-xs font-semibold uppercase tracking-[0.12em] text-muted">
                Score
              </th>
            ) : null}
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map((f) => {
            const isSelected = interactive && selectedFinding === f.name;
            return (
              <tr
                key={f.name}
                onClick={interactive ? () => onSelectFinding(f) : undefined}
                className={`${
                  isSelected
                    ? "bg-accent-soft/60"
                    : f.label === "negative"
                      ? ""
                      : "bg-paper/50"
                } ${interactive ? "cursor-pointer transition-colors hover:bg-accent-soft/35" : ""}`}
              >
                <th
                  scope="row"
                  className={`px-4 py-2.5 text-left font-normal ${
                    isSelected
                      ? "border-l-[3px] border-l-accent pl-[13px] font-semibold text-accent-ink"
                      : f.label === "negative"
                        ? "text-ink-2"
                        : "font-medium text-ink"
                  }`}
                >
                  {interactive ? (
                    <button
                      type="button"
                      aria-pressed={isSelected}
                      onClick={(event) => {
                        event.stopPropagation();
                        onSelectFinding(f);
                      }}
                      className="flex w-full items-center justify-between gap-2 text-left"
                    >
                      <span>{f.name}</span>
                      <span
                        className={`text-[0.68rem] font-semibold uppercase tracking-[0.1em] ${
                          isSelected ? "text-accent-ink" : "text-muted opacity-0 transition-opacity group-hover:opacity-100"
                        }`}
                      >
                        {isSelected ? "Selected" : ""}
                      </span>
                    </button>
                  ) : (
                    f.name
                  )}
                </th>
                <td className="px-4 py-2 text-right">
                  <LabelChip label={f.label} size="sm" />
                </td>
                {hasScores ? (
                  <td className="px-4 py-2 text-right font-mono text-xs text-ink-2 tabular">
                    {f.score === null ? "—" : f.score.toFixed(2)}
                  </td>
                ) : null}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function FindingsTableSkeleton() {
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-surface" aria-hidden>
      <div className="border-b border-line px-4 py-3">
        <div className="skeleton h-4 w-28" />
      </div>
      <div className="divide-y divide-line">
        {Array.from({ length: 7 }, (_, i) => (
          <div key={i} className="flex items-center justify-between px-4 py-3">
            <div className="skeleton h-3.5" style={{ width: `${40 + ((i * 13) % 30)}%` }} />
            <div className="skeleton h-5 w-20 rounded-full" />
          </div>
        ))}
      </div>
    </div>
  );
}
