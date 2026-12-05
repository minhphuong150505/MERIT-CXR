import Link from "next/link";

import { ArrowRight } from "@/components/icons";
import { LabelChip } from "@/components/label-chip";
import { PipelineStack } from "@/components/pipeline-stack";
import { formatMetric, METRICS, metricValue } from "@/lib/metrics";

const S1 = METRICS.stage1;
const S2 = METRICS.stage2;
const OURS_S1 = "OFF + R1 (MERIT-CXR)";
const BASE_S1 = "OFF (baseline)";
const OURS_S2 = "(C) MERIT-CXR Full (c_r1_context)";
const PAPER_S2 = "META-CXR (Paper)";

const STEPS = [
  {
    n: "01",
    title: "Read the study",
    body: "Three frozen image encoders (BioViL-T, PubMedCLIP, MedCLIP-Swin) read the frontal image. When a lateral view exists, a separate lateral expert adds its evidence at the output.",
  },
  {
    n: "02",
    title: "Classify 14 findings",
    body: "Every CheXpert finding gets one of three classes — Positive, Negative or Uncertain. Uncertain is a real answer, never folded into yes or no.",
  },
  {
    n: "03",
    title: "Write the FINDINGS",
    body: "MedGemma 1.5 4B, fine-tuned with QLoRA, drafts the FINDINGS section from visual tokens, the Stage-1 cues, the indication and the previous study.",
  },
];

export default function Home() {
  const stats = [
    {
      value: formatMetric(metricValue(S1, OURS_S1, "wF1"), 3),
      label: "Weighted F1, Stage 1",
      compare: `OFF baseline ${formatMetric(metricValue(S1, BASE_S1, "wF1"), 3)}`,
    },
    {
      value: formatMetric(metricValue(S1, OURS_S1, "F1-5"), 3),
      label: "Mean F1 over 5 findings",
      compare: `OFF baseline ${formatMetric(metricValue(S1, BASE_S1, "F1-5"), 3)}`,
    },
    {
      value: formatMetric(metricValue(S2, OURS_S2, "BERTScore"), 3),
      label: "BERTScore, Stage 2",
      compare: `META-CXR paper ${formatMetric(metricValue(S2, PAPER_S2, "BERTScore"), 3)}`,
    },
  ];

  return (
    <>
      {/* Hero */}
      <section className="mx-auto grid max-w-6xl items-center gap-12 px-5 pb-16 pt-12 sm:px-8 md:pt-20 lg:grid-cols-[1.05fr_1fr] lg:gap-16">
        <div className="min-w-0">
          <p className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs font-medium text-ink-2">
            <span className="size-1.5 rounded-full bg-accent" aria-hidden />
            Research prototype · UIT, VNU-HCM
          </p>
          <h1 className="mt-6 font-display text-[2.6rem] font-medium leading-[1.05] text-ink sm:text-6xl">
            Chest X-ray reports, <em className="font-normal text-accent">grounded</em> in findings.
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-8 text-ink-2">
            MERIT-CXR first classifies 14 findings as Positive, Negative or Uncertain, then writes the
            FINDINGS section of a report from what it found.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              href="/demo"
              className="inline-flex items-center gap-2 rounded-lg bg-accent px-5 py-3 text-sm font-semibold text-paper shadow-sm transition-colors hover:bg-accent-hover"
            >
              Try the demo <ArrowRight className="size-4" />
            </Link>
            <Link
              href="/results"
              className="inline-flex items-center gap-2 rounded-lg border border-line-strong bg-surface px-5 py-3 text-sm font-semibold text-ink transition-colors hover:border-ink-2"
            >
              Read the results
            </Link>
          </div>
          <div className="mt-10 flex flex-wrap items-center gap-2 text-sm text-muted">
            <span>Every finding is one of</span>
            <LabelChip label="positive" size="sm" />
            <LabelChip label="negative" size="sm" />
            <LabelChip label="uncertain" size="sm" />
          </div>
        </div>
        <PipelineStack />
      </section>

      {/* How it works */}
      <section aria-labelledby="how" className="border-y border-line bg-surface">
        <div className="mx-auto max-w-6xl px-5 py-16 sm:px-8 md:py-20">
          <div className="max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">How it works</p>
            <h2 id="how" className="mt-3 font-display text-3xl font-medium text-ink sm:text-4xl">
              Two stages, one study at a time.
            </h2>
          </div>
          <ol className="mt-12 grid gap-px overflow-hidden rounded-2xl border border-line bg-line md:grid-cols-3">
            {STEPS.map((s) => (
              <li key={s.n} className="bg-surface p-6 sm:p-8">
                <p className="font-mono text-sm text-accent">{s.n}</p>
                <h3 className="mt-4 font-display text-xl font-medium text-ink">{s.title}</h3>
                <p className="mt-3 text-[0.95rem] leading-7 text-ink-2">{s.body}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Stat strip */}
      <section aria-labelledby="numbers" className="mx-auto max-w-6xl px-5 py-16 sm:px-8 md:py-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">Reported results</p>
            <h2 id="numbers" className="mt-3 font-display text-3xl font-medium text-ink sm:text-4xl">
              Measured on the MIMIC-CXR test split.
            </h2>
          </div>
          <Link href="/results" className="inline-flex items-center gap-1.5 text-sm font-semibold text-accent hover:underline">
            All numbers and caveats <ArrowRight className="size-4" />
          </Link>
        </div>
        <dl className="mt-10 grid gap-4 md:grid-cols-3">
          {stats.map((s) => (
            <div key={s.label} className="rounded-2xl border border-line bg-surface p-6 shadow-card">
              <dt className="text-sm text-muted">{s.label}</dt>
              <dd className="mt-3 font-mono text-5xl font-medium tracking-tight text-ink tabular">{s.value}</dd>
              <dd className="mt-3 text-sm text-ink-2">{s.compare}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-6 grid gap-3 text-sm leading-6 text-ink-2 md:grid-cols-2">
          <p className="rounded-xl border border-unc-line bg-unc-bg/60 p-4">
            <span className="font-semibold text-ink">Stage 1</span> — {S1.split}, {S1.protocol}. {S1.caveat}
          </p>
          <p className="rounded-xl border border-unc-line bg-unc-bg/60 p-4">
            <span className="font-semibold text-ink">Stage 2</span> — {S2.split}, {S2.protocol}. {S2.caveat}
          </p>
        </div>
      </section>

      {/* Closing CTA */}
      <section className="mx-auto max-w-6xl px-5 pb-20 sm:px-8">
        <div className="relative overflow-hidden rounded-3xl bg-accent px-6 py-12 text-paper sm:px-12">
          <div aria-hidden className="pointer-events-none absolute -right-24 -top-24 size-72 rounded-full bg-white/5" />
          <h2 className="max-w-xl font-display text-3xl font-medium sm:text-4xl">
            See what a three-class reading looks like.
          </h2>
          <p className="mt-4 max-w-xl text-paper/85">
            The public demo shows illustrative cases. Live inference needs a GPU and is not deployed here.
          </p>
          <Link
            href="/demo"
            className="mt-8 inline-flex items-center gap-2 rounded-lg bg-paper px-5 py-3 text-sm font-semibold text-accent-ink transition-colors hover:bg-white"
          >
            Open the demo <ArrowRight className="size-4" />
          </Link>
        </div>
      </section>
    </>
  );
}
