"use client";

import { useState } from "react";

import type { ReportAttribution as ReportAttributionData } from "@/lib/api";
import { LABEL_TEXT } from "@/lib/findings";
import { ALIGNMENT_META } from "@/lib/xai";
import { LabelChip } from "../label-chip";

export function ReportAttribution({
  attribution,
  illustrative,
  onInspectFinding,
}: {
  attribution: ReportAttributionData | null | undefined;
  illustrative: boolean;
  onInspectFinding?: (findingName: string) => void;
}) {
  const [selectedIndex, setSelectedIndex] = useState<number>(0);

  if (illustrative) {
    return (
      <section
        aria-labelledby="report-xai-heading"
        className="rounded-xl border border-line bg-surface p-5 sm:p-6"
      >
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
          Report explainability
        </p>
        <h3 id="report-xai-heading" className="mt-1 font-display text-xl font-medium text-ink">
          Sentence-level alignment
        </h3>
        <p className="mt-3 rounded-lg bg-unc-bg px-3.5 py-2.5 text-xs leading-5 text-unc ring-1 ring-inset ring-unc-line">
          Illustrative case — not model output. Sentence-level report alignment is only computed for
          live model outputs.
        </p>
      </section>
    );
  }

  if (!attribution || attribution.sentences.length === 0) {
    return (
      <section
        aria-labelledby="report-xai-heading"
        className="rounded-xl border border-line bg-surface p-5 sm:p-6"
      >
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
          Report explainability
        </p>
        <h3 id="report-xai-heading" className="mt-1 font-display text-xl font-medium text-ink">
          Sentence-level alignment
        </h3>
        <p className="mt-2 text-sm text-ink-2">
          Sentence-level alignment metadata is unavailable for this report. The generated FINDINGS
          text below remains unaffected.
        </p>
      </section>
    );
  }

  const clampedIndex =
    selectedIndex >= 0 && selectedIndex < attribution.sentences.length ? selectedIndex : 0;
  const active = attribution.sentences[clampedIndex];

  return (
    <section
      aria-labelledby="report-xai-heading"
      // select-none: the generated report's sentences are not meant to be copied out (HAI-DEF terms).
      className="select-none rounded-xl border border-line bg-surface p-5 shadow-card sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent-ink">
            Report explainability
          </p>
          <h3 id="report-xai-heading" className="mt-1 font-display text-xl font-medium text-ink">
            Sentence-level finding alignment
          </h3>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          {(["consistent", "inconsistent", "not_verifiable"] as const).map((status) => (
            <span
              key={status}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-medium ring-1 ring-inset ${ALIGNMENT_META[status].badgeClass}`}
            >
              <span className="font-mono font-semibold tabular">
                {attribution.summary[status] ?? 0}
              </span>
              {ALIGNMENT_META[status].label}
            </span>
          ))}
        </div>
      </div>

      <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <div className="space-y-2" role="listbox" aria-label="Report sentences">
          {attribution.sentences.map((sentence, idx) => {
            const selected = idx === clampedIndex;
            const meta = ALIGNMENT_META[sentence.alignment];
            return (
              <button
                key={`${sentence.index}-${sentence.char_start}`}
                type="button"
                role="option"
                aria-selected={selected}
                onClick={() => setSelectedIndex(idx)}
                className={`block w-full rounded-lg border px-3.5 py-2.5 text-left transition-colors ${
                  selected
                    ? "border-accent bg-accent-soft/45 ring-1 ring-accent/25"
                    : "border-line bg-paper/50 hover:border-line-strong hover:bg-paper"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="font-mono text-[0.7rem] text-muted tabular">
                    S{idx + 1}
                  </span>
                  <span
                    className={`shrink-0 rounded-full px-2 py-0.5 text-[0.68rem] font-semibold ring-1 ring-inset ${meta.badgeClass}`}
                  >
                    {meta.label}
                  </span>
                </div>
                <p className="mt-1.5 text-sm leading-6 text-ink">{sentence.text}</p>
              </button>
            );
          })}
        </div>

        <div className="rounded-xl border border-line bg-paper/65 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">
              Sentence S{clampedIndex + 1} analysis
            </p>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${ALIGNMENT_META[active.alignment].badgeClass}`}
            >
              {ALIGNMENT_META[active.alignment].label}
            </span>
          </div>

          <blockquote className="mt-3 border-l-2 border-accent pl-3 font-display text-base leading-6 text-ink">
            {active.text}
          </blockquote>

          <div className="mt-4 space-y-2.5">
            <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">
              Extracted findings ({active.mentions.length})
            </p>
            {active.mentions.length === 0 ? (
              <p className="rounded-lg border border-dashed border-line-strong bg-surface p-3 text-xs leading-5 text-ink-2">
                No finding from the CheXpert-14 or extended lexicon matched this sentence. It is
                retained as <span className="font-semibold">Not verifiable</span> rather than
                dropped.
              </p>
            ) : (
              <ul className="space-y-2">
                {active.mentions.map((mention, mIdx) => {
                  const isChexpert = mention.tier === "chexpert_14";
                  const mentionMeta = ALIGNMENT_META[mention.alignment];
                  return (
                    <li
                      key={`${mention.finding}-${mIdx}`}
                      className="rounded-lg border border-line bg-surface p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-ink">{mention.finding}</span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[0.68rem] font-semibold ring-1 ring-inset ${
                            isChexpert
                              ? "bg-accent-soft text-accent-ink ring-accent/25"
                              : "bg-paper-2 text-ink-2 ring-line-strong"
                          }`}
                        >
                          {isChexpert ? "CheXpert-14" : "Extended taxonomy"}
                        </span>
                      </div>

                      <div className="mt-2.5 grid grid-cols-2 gap-2">
                        <div>
                          <span className="block text-[0.68rem] text-muted">Text polarity</span>
                          <div className="mt-1">
                            <LabelChip label={mention.polarity} size="sm" />
                          </div>
                        </div>
                        <div>
                          <span className="block text-[0.68rem] text-muted">Stage-1 prediction</span>
                          <div className="mt-1 flex items-center gap-1.5">
                            {mention.stage1_label ? (
                              <>
                                <LabelChip label={mention.stage1_label} size="sm" />
                                {mention.stage1_score !== null ? (
                                  <span className="font-mono text-[0.7rem] text-ink-2 tabular">
                                    {mention.stage1_score.toFixed(2)}
                                  </span>
                                ) : null}
                              </>
                            ) : (
                              <span className="text-muted">Not in Stage-1 head</span>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-2">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[0.68rem] font-semibold ring-1 ring-inset ${mentionMeta.badgeClass}`}
                        >
                          {mentionMeta.label}
                          {!isChexpert ? " · not classifier-verified" : ""}
                        </span>
                        {isChexpert && onInspectFinding ? (
                          <button
                            type="button"
                            onClick={() => onInspectFinding(mention.finding)}
                            className="font-semibold text-accent underline decoration-accent/40 underline-offset-2 hover:text-accent-hover"
                          >
                            Inspect Grad-CAM →
                          </button>
                        ) : null}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          <div className="mt-4 rounded-lg border border-dashed border-line-strong bg-surface/80 p-3 text-[0.72rem] leading-5 text-ink-2">
            <p className="font-semibold text-ink">Spatial sentence heatmaps: Disabled</p>
            <p className="mt-0.5">
              Sentence-level Q-Former cross-attention heatmaps remain disabled pending GPU image
              ablation and weight-randomization validation. Use Stage-1 finding Grad-CAM above to
              inspect spatial classifier sensitivity for CheXpert-14 findings.
            </p>
          </div>

          <p className="mt-3 text-[0.7rem] leading-4 text-muted">
            {attribution.note} Coverage:{" "}
            <span className="font-mono text-ink-2 tabular">
              {Math.round(attribution.parse_coverage * 100)}%
            </span>{" "}
            ({attribution.labeler}, hash <span className="font-mono">{attribution.lexicon_hash}</span>
            ). Polarity options: {LABEL_TEXT.positive}, {LABEL_TEXT.uncertain}, {LABEL_TEXT.negative}.
          </p>
        </div>
      </div>
    </section>
  );
}
