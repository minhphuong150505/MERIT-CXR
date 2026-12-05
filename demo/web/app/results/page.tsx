import type { Metadata } from "next";
import type { ReactNode } from "react";

import { Info } from "@/components/icons";
import { MetricChart } from "@/components/metric-chart";
import { MetricTable } from "@/components/metric-table";
import { METRICS, type MetricTable as Table } from "@/lib/metrics";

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

function Block({ id, table, highlight, intro }: { id: string; table: Table; highlight: string; intro: string }) {
  return (
    <section aria-labelledby={id} className="scroll-mt-24">
      <div className="max-w-3xl">
        <h2 id={id} className="font-display text-3xl font-medium text-ink">{table.title}</h2>
        <p className="mt-2 text-ink-2">{intro}</p>
        <p className="mt-2 font-mono text-xs text-muted">
          {table.split} · {table.protocol}
        </p>
      </div>
      <div className="mt-6 grid gap-4">
        <MetricChart table={table} highlight={highlight} />
        <Caveat>
          <strong className="font-semibold">Caveat.</strong> {table.caveat}
        </Caveat>
        <MetricTable table={table} highlight={highlight} />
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
          highlight="MERIT-CXR main pipeline"
          intro="Generated FINDINGS sections compared with the radiologist's text. CheXbert micro F1-14 measures whether the 14 findings mentioned in the generated text agree with the reference."
        />
      </div>
    </div>
  );
}
