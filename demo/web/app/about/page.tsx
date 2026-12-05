import type { Metadata } from "next";

import { ArrowRight } from "@/components/icons";
import { ETHICS_URL, LICENSE_URL, META_CXR_DOI, NOTICES_URL, REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "About",
  description: "How MERIT-CXR works, who built it, its license and its intended use.",
};

const METHOD = [
  {
    title: "Stage 1 — three-class classification",
    body: "BioViL-T, PubMedCLIP and MedCLIP-Swin encode the frontal image. A META-Former compresses the image into 32 query tokens and the MHCAC classifier gives each of the 14 CheXpert findings one of three classes: Negative, Positive or Uncertain.",
  },
  {
    title: "R1 — lateral expert at the output",
    body: "For studies with a frontal and a lateral image, a separate MedCLIP-Swin + LoRA expert reads the lateral view and its log-probabilities are added to the frontal model's at the output. Single-view studies keep the frontal model's prediction unchanged.",
  },
  {
    title: "Stage 2 — FINDINGS generation",
    body: "MedGemma 1.5 4B, fine-tuned with 4-bit QLoRA, writes the FINDINGS section from the projected visual tokens, the Stage-1 findings as cues, the clinical indication and the FINDINGS of the patient's previous study.",
  },
];

const TEAM = [
  { name: "Nguyen Minh Phuong", role: "Author" },
  { name: "Le Nguyen Gia Han", role: "Author" },
  { name: "MSc. Duong Phi Long", role: "Supervisor" },
];

export default function AboutPage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pb-20 pt-10 sm:px-8 md:pt-14">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">About</p>
        <h1 className="mt-3 font-display text-4xl font-medium text-ink sm:text-5xl">
          Multi-view Expert-token Reporting with Indication and Temporal context
        </h1>
        <p className="mt-4 text-lg leading-8 text-ink-2">
          MERIT-CXR is a two-stage research system for chest X-rays, built on{" "}
          <a href={META_CXR_DOI} className="font-medium text-accent underline underline-offset-2 hover:no-underline">
            META-CXR
          </a>{" "}
          (Edirisinghe et al., IEEE Access 2025) and trained on MIMIC-CXR-JPG.
        </p>
      </header>

      <section aria-labelledby="method" className="mt-14">
        <h2 id="method" className="font-display text-3xl font-medium text-ink">Method</h2>
        <ol className="mt-6 grid gap-4 md:grid-cols-3">
          {METHOD.map((m, i) => (
            <li key={m.title} className="rounded-2xl border border-line bg-surface p-6 shadow-card">
              <p className="font-mono text-sm text-accent">{String(i + 1).padStart(2, "0")}</p>
              <h3 className="mt-3 font-display text-xl font-medium text-ink">{m.title}</h3>
              <p className="mt-3 text-[0.95rem] leading-7 text-ink-2">{m.body}</p>
            </li>
          ))}
        </ol>
      </section>

      <div className="mt-16 grid gap-10 md:grid-cols-2">
        <section aria-labelledby="team">
          <h2 id="team" className="font-display text-3xl font-medium text-ink">Team</h2>
          <ul className="mt-6 divide-y divide-line rounded-2xl border border-line bg-surface">
            {TEAM.map((p) => (
              <li key={p.name} className="flex items-center justify-between gap-4 px-5 py-4">
                <span className="font-medium text-ink">{p.name}</span>
                <span className="text-sm text-muted">{p.role}</span>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-sm leading-6 text-ink-2">
            University of Information Technology (UIT), Vietnam National University Ho Chi Minh City
            (VNU-HCM).
          </p>
        </section>

        <section aria-labelledby="terms">
          <h2 id="terms" className="font-display text-3xl font-medium text-ink">License &amp; ethics</h2>
          <div className="mt-6 space-y-4 text-[0.95rem] leading-7 text-ink-2">
            <p>
              MERIT-CXR&apos;s own code is released under the{" "}
              <a href={LICENSE_URL} className="font-medium text-accent underline underline-offset-2 hover:no-underline">MIT License</a>.
              It does not cover third-party parts, which keep their own terms — see the{" "}
              <a href={NOTICES_URL} className="font-medium text-accent underline underline-offset-2 hover:no-underline">third-party notices</a>.
            </p>
            <p>
              MIMIC-CXR is credentialed PhysioNet data. No image, report or identifier from it appears on
              this site, and no trained checkpoint is distributed. The demo cases pair de-identified,
              open-licensed Wikimedia Commons radiographs with illustrative textbook text.
            </p>
            <p className="rounded-xl border border-unc-line bg-unc-bg px-4 py-3 text-sm text-unc">
              <strong className="font-semibold">Research use only.</strong> MERIT-CXR is not a medical device
              and must not be used for diagnosis, triage or treatment decisions.
            </p>
          </div>
          <div className="mt-6 flex flex-wrap gap-3">
            <a href={ETHICS_URL} className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-semibold text-paper hover:bg-accent-hover">
              Ethics statement <ArrowRight className="size-4" />
            </a>
            <a href={REPO_URL} className="inline-flex items-center gap-2 rounded-lg border border-line-strong bg-surface px-4 py-2.5 text-sm font-semibold text-ink hover:border-ink-2">
              Source code
            </a>
          </div>
        </section>
      </div>
    </div>
  );
}
