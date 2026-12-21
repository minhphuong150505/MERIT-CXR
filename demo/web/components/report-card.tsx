import { RESEARCH_OUTPUT_LABEL } from "@/lib/live-gate";

export function ReportCard({
  text,
  illustrative,
  modelVersion,
}: {
  text: string;
  illustrative: boolean;
  modelVersion?: string | null;
}) {
  return (
    // select-none: a generated report is not meant to be copied out of the page (HAI-DEF terms).
    <article className={`relative rounded-xl border border-line bg-surface p-6 shadow-card sm:p-8${illustrative ? "" : " select-none"}`}>
      {illustrative ? null : (
        <p className="-mx-6 -mt-6 mb-5 rounded-t-xl bg-ink px-4 py-1.5 text-center text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-paper sm:-mx-8 sm:-mt-8">
          {RESEARCH_OUTPUT_LABEL}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-dashed border-line-strong pb-4">
        <h3 className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">Report — FINDINGS</h3>
        {illustrative ? (
          <span className="rounded-full bg-unc-bg px-2.5 py-1 text-xs font-semibold text-unc ring-1 ring-inset ring-unc-line">
            Illustrative — not model output
          </span>
        ) : (
          <span className="rounded-full bg-accent-soft px-2.5 py-1 text-xs font-semibold text-accent-ink">
            Generated{modelVersion ? ` · ${modelVersion}` : ""}
          </span>
        )}
      </div>
      <p className="mt-5 font-display text-[1.075rem] leading-8 text-ink">{text}</p>
      <p className="mt-6 text-xs leading-5 text-muted">
        {illustrative
          ? "Hand-written illustration of the output format. Not reviewed by a radiologist and not for clinical use."
          : "Research output. Not reviewed by a radiologist and not for clinical use."}
      </p>
    </article>
  );
}
