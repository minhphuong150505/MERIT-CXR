import type { CaseSummary } from "@/lib/api";
import { XrayPlaceholder } from "../xray-placeholder";

export function CasePicker({
  cases,
  selectedId,
  onSelect,
}: {
  cases: CaseSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <ul className="grid grid-cols-1 gap-3" aria-label="Illustrative cases">
      {cases.map((c) => {
        const selected = c.id === selectedId;
        return (
          <li key={c.id}>
            <button
              type="button"
              onClick={() => onSelect(c.id)}
              aria-pressed={selected}
              className={`group flex w-full min-w-0 items-center gap-3 rounded-xl border p-2.5 text-left transition-all ${
                selected
                  ? "border-accent bg-accent-soft/60 shadow-card ring-1 ring-accent"
                  : "border-line bg-surface hover:-translate-y-px hover:border-line-strong hover:shadow-card"
              }`}
            >
              {c.image_url ? (
                // eslint-disable-next-line @next/next/no-img-element -- static open-license radiograph in public/cases
                <img
                  src={c.image_url}
                  alt={`Chest radiograph thumbnail for ${c.title}`}
                  className="size-14 shrink-0 rounded-lg bg-[#14191a] object-cover"
                />
              ) : (
                <XrayPlaceholder variant={c.id} className="size-14 shrink-0 rounded-lg" showCaption={false} />
              )}
              <span className="min-w-0 flex-1">
                <span className="block truncate font-medium text-ink">{c.title}</span>
                <span className="mt-0.5 block truncate text-sm text-ink-2">{c.subtitle}</span>
                <span className="mt-1.5 inline-block rounded bg-paper-2 px-1.5 py-0.5 text-[0.7rem] font-medium text-muted">
                  {c.image_url ? "Open CXR · Illustrative" : "Illustrative"}
                </span>
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

export function CasePickerSkeleton() {
  return (
    <ul className="grid grid-cols-1 gap-3" aria-hidden>
      {Array.from({ length: 3 }, (_, i) => (
        <li key={i} className="flex items-center gap-4 rounded-xl border border-line bg-surface p-3">
          <div className="skeleton size-16 rounded-lg" />
          <div className="flex-1 space-y-2">
            <div className="skeleton h-4 w-1/2" />
            <div className="skeleton h-3 w-3/4" />
          </div>
        </li>
      ))}
    </ul>
  );
}
