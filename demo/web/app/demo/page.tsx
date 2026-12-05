import type { Metadata } from "next";
import { Suspense } from "react";

import { CasePickerSkeleton } from "@/components/demo/case-picker";
import { DemoWorkbench } from "@/components/demo/demo-workbench";
import { ETHICS_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "Demo",
  description: "Explore illustrative MERIT-CXR cases: 14 findings, each Positive, Negative or Uncertain, and a FINDINGS paragraph.",
};

export default function DemoPage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-20 pt-10 sm:px-8 md:pt-14">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">Demo</p>
        <h1 className="mt-3 font-display text-4xl font-medium text-ink sm:text-5xl">Try MERIT-CXR</h1>
        <p className="mt-4 text-lg leading-8 text-ink-2">
          Pick a case to see how the output reads: every one of the 14 CheXpert findings is Positive,
          Negative or Uncertain, followed by a FINDINGS paragraph.
        </p>
      </header>
      <aside
        aria-label="Disclaimer"
        className="mt-8 rounded-xl border border-unc-line bg-unc-bg px-5 py-4 text-sm leading-6 text-unc"
      >
        <strong className="font-semibold">Before you start.</strong> This is a research prototype, not a
        medical device, and nothing here is for clinical use. The cases below pair de-identified,
        open-licensed educational radiographs from Wikimedia Commons (not MIMIC-CXR) with illustrative
        textbook findings and labels — not live model output. Do not upload identifiable patient
        images.{" "}
        <a href={ETHICS_URL} className="font-semibold underline underline-offset-2 hover:no-underline">
          Ethics statement
        </a>
        .
      </aside>
      <div className="mt-10">
        <Suspense fallback={<div className="max-w-[22rem]"><CasePickerSkeleton /></div>}>
          <DemoWorkbench />
        </Suspense>
      </div>
    </div>
  );
}
