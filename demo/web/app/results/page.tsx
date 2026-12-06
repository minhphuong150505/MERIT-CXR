import type { Metadata } from "next";
import type { ReactNode } from "react";

import { Info } from "@/components/icons";
import { MetricChart } from "@/components/metric-chart";
import { MetricTable } from "@/components/metric-table";
import { METRICS, type MetricTable as Table, type Stage2Ablation } from "@/lib/metrics";

export const metadata: Metadata = {
  title: "Results",
  description: "MERIT-CXR results on the MIMIC-CXR test split, with their caveats.",
};

function Caveat({ children }: { children: ReactNode }) {
  return (
    <p className="flex gap-3 rounded-xl border border-unc-line bg-unc-bg px-4 py-3 text-sm leading-6 text-unc">
      <Info className="mt-1 size-4 shrink-0" />
      <span>{children}</span>
    </p>
  );
}

function AblationTable({ ablation }: { ablation: Stage2Ablation }) {
  return (
    <div className="mt-4 min-w-0">
      <div className="mb-3">
        <h3 className="font-display text-xl font-medium text-ink">{ablation.title}</h3>
        <p className="mt-1 font-mono text-xs text-muted">{ablation.subtitle}</p>
      </div>
      <div className="hidden overflow-hidden rounded-xl border border-line bg-surface md:block">
        <table className="w-full table-fixed text-sm">
          <caption className="sr-only">
            {ablation.title}. {ablation.subtitle}.
          </caption>
          <colgroup>
            <col style={{ width: "24%" }} />
            <col style={{ width: "20%" }} />
            <col style={{ width: "22%" }} />
            <col style={{ width: "34%" }} />
          </colgroup>
          <thead className="bg-paper-2/60">
            <tr>
              <th scope="col" className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-[0.1em] text-muted">
                Comparison
              </th>
              <th scope="col" className="px-3 py-3 text-right text-xs font-semibold tracking-[0.04em] text-muted">
                BERTScore Delta
              </th>
              <th scope="col" className="px-3 py-3 text-right text-xs font-semibold tracking-[0.04em] text-muted">
                CheXbert Micro F1-14 Delta
              </th>
              <th scope="col" className="px-4 py-3 text-left text-xs font-semibold uppercase tracking-[0.1em] text-muted">
                Conclusion
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {ablation.rows.map((row) => (
              <tr key={row.comparison}>
                <th scope="row" className="px-4 py-3 text-left font-medium text-ink">
                  {row.comparison}
                </th>
                <td className="px-3 py-3 text-right font-mono text-xs tabular text-ink sm:text-sm">
                  {row.bertscore_delta}
                </td>
                <td className="px-3 py-3 text-right font-mono text-xs tabular text-ink sm:text-sm">
                  {row.chexbert_micro_f1_14_delta}
                </td>
                <td className="px-4 py-3 text-ink-2">{row.conclusion}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid gap-3 md:hidden">
        {ablation.rows.map((row) => (
          <article key={row.comparison} className="rounded-xl border border-line bg-surface p-4">
            <h4 className="text-sm font-semibold text-ink">{row.comparison}</h4>
            <dl className="mt-3 space-y-1.5 border-t border-line pt-3 text-xs">
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-muted">BERTScore Delta</dt>
                <dd className="font-mono tabular text-ink">{row.bertscore_delta}</dd>
              </div>
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-muted">CheXbert Micro F1-14 Delta</dt>
                <dd className="font-mono tabular text-ink">{row.chexbert_micro_f1_14_delta}</dd>
              </div>
            </dl>
            <p className="mt-3 text-xs leading-5 text-ink-2">{row.conclusion}</p>
          </article>
        ))}
      </div>
    </div>
  );
}

function Block({
  id,
  table,
  highlight,
  intro,
  children,
}: {
  id: string;
  table: Table;
  highlight: string;
  intro: string;
  children?: ReactNode;
}) {
  return (
    <section aria-labelledby={id} className="scroll-mt-24">
      <div className="max-w-3xl">
        <h2 id={id} className="font-display text-3xl font-medium text-ink">{table.title}</h2>
        <p className="mt-2 text-ink-2">{intro}</p>
        <p className="mt-2 font-mono text-xs text-muted">
          {table.split} · {table.protocol}
        </p>
      </div>
      <div className="mt-6 flex flex-col gap-4">
        <MetricChart table={table} highlight={highlight} />
        <Caveat>
          <strong className="font-semibold">Caveat.</strong> {table.caveat}
        </Caveat>
        <MetricTable table={table} highlight={highlight} />
        {children}
      </div>
    </section>
  );
}

export default function ResultsPage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-20 pt-10 sm:px-8 md:pt-14">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">Results</p>
        <h1 className="mt-3 font-display text-4xl font-medium text-ink sm:text-5xl">What was measured</h1>
        <p className="mt-4 text-lg leading-8 text-ink-2">
          Numbers as reported by the project, each with the caveat that comes with it. MERIT-CXR rows come
          from one training run each on the MIMIC-CXR test split. They are not a clinical validation.
        </p>
      </header>
      <div className="mt-14 space-y-20">
        <Block
          id="stage1"
          table={METRICS.stage1}
          highlight="OFF + R1 (MERIT-CXR)"
          intro="Each of the 14 CheXpert findings is scored as Negative, Positive or Uncertain. OFF is the frontal-only Stage-1 model; R1 adds a lateral-view expert at the output for studies that have a lateral image."
        />
        <Block
          id="stage2"
          table={METRICS.stage2}
          highlight="(C) MERIT-CXR Full (c_r1_context)"
          intro="Generated FINDINGS sections compared across the configurations from the README: the published META-CXR paper, (A) paper inputs without clinical context, (A+R1) the same paper inputs with R1 lateral-expert cues, (B) OFF with clinical indication, prior FINDINGS and the Stage-2 training bundle, and (C) adding R1 lateral-expert cues on top."
        >
          <AblationTable ablation={METRICS.stage2_ablation} />
        </Block>
      </div>
    </div>
  );
}
