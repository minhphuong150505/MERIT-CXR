import { LabelChip } from "./label-chip";
import { ArrowDown } from "./icons";
import { XrayPlaceholder } from "./xray-placeholder";

/** Hero visual: Image -> Stage 1 (14 findings x P/N/U) -> Stage 2 (FINDINGS report). */
export function PipelineStack() {
  return (
    <div className="relative min-w-0 rounded-[1.75rem] border border-line bg-paper-2 p-4 sm:p-6">
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 rounded-[1.75rem] bg-[radial-gradient(circle_at_80%_0%,rgb(15_82_87/0.10),transparent_55%)]"
      />
      <ol className="relative flex flex-col gap-2.5" aria-label="How a study flows through MERIT-CXR">
        <li className="rounded-2xl border border-line bg-surface p-3 shadow-card">
          <div className="flex items-center gap-3">
            <XrayPlaceholder variant="effusion-basal" className="size-16 shrink-0 rounded-lg" showCaption={false} />
            <div className="min-w-0">
              <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">Input</p>
              <p className="text-sm font-medium text-ink">Frontal image, lateral view when present</p>
              <p className="mt-0.5 text-xs text-muted">Three frozen encoders read the study</p>
            </div>
          </div>
        </li>
        <li aria-hidden className="flex justify-center text-muted"><ArrowDown className="size-4" /></li>
        <li className="rounded-2xl border border-line bg-surface p-4 shadow-card sm:ml-6">
          <div className="flex items-baseline justify-between gap-3">
            <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">Stage 1</p>
            <p className="font-mono text-[0.7rem] text-muted">14 findings × 3 classes</p>
          </div>
          <ul className="mt-3 space-y-2 text-sm">
            <li className="flex items-center justify-between gap-3"><span>Pleural Effusion</span><LabelChip label="positive" size="sm" /></li>
            <li className="flex items-center justify-between gap-3"><span>Atelectasis</span><LabelChip label="uncertain" size="sm" /></li>
            <li className="flex items-center justify-between gap-3"><span>Pneumothorax</span><LabelChip label="negative" size="sm" /></li>
          </ul>
        </li>
        <li aria-hidden className="flex justify-center text-muted"><ArrowDown className="size-4" /></li>
        <li className="rounded-2xl border border-line bg-surface p-4 shadow-lift sm:ml-12">
          <div className="flex items-baseline justify-between gap-3">
            <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">Stage 2</p>
            <p className="font-mono text-[0.7rem] text-muted">MedGemma 1.5 4B · QLoRA</p>
          </div>
          <p className="mt-2 font-display text-[0.95rem] leading-6 text-ink-2">
            <span className="font-semibold not-italic text-ink">FINDINGS: </span>
            Small right pleural effusion. Adjacent basal opacity may reflect atelectasis…
          </p>
          <p className="mt-2 text-[0.7rem] text-muted">Illustrative example — not model output</p>
        </li>
      </ol>
    </div>
  );
}
