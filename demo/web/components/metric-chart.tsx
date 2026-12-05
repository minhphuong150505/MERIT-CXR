"use client";

import { type KeyboardEvent, useId, useState } from "react";

import { formatMetric, type MetricTable } from "@/lib/metrics";

/**
 * Horizontal bars for one metric at a time, with a tab switcher. The scale is fixed at 0..1 so
 * bars are never exaggerated. A plain <table> with every number sits under the chart (MetricTable).
 */
export function MetricChart({ table, highlight }: { table: MetricTable; highlight: string }) {
  const [active, setActive] = useState(table.columns[table.columns.length > 4 ? 5 : 2].key);
  const baseId = useId();
  const column = table.columns.find((c) => c.key === active) ?? table.columns[0];

  function onKeyDown(e: KeyboardEvent<HTMLButtonElement>, index: number) {
    const n = table.columns.length;
    let next = -1;
    if (e.key === "ArrowRight") next = (index + 1) % n;
    if (e.key === "ArrowLeft") next = (index - 1 + n) % n;
    if (e.key === "Home") next = 0;
    if (e.key === "End") next = n - 1;
    if (next >= 0) {
      e.preventDefault();
      setActive(table.columns[next].key);
      document.getElementById(`${baseId}-tab-${next}`)?.focus();
    }
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-5 shadow-card sm:p-7">
      <div role="tablist" aria-label="Metric" className="-mx-1 flex gap-1 overflow-x-auto pb-1">
        {table.columns.map((c, i) => {
          const selected = c.key === active;
          return (
            <button
              key={c.key}
              id={`${baseId}-tab-${i}`}
              role="tab"
              type="button"
              aria-selected={selected}
              aria-controls={`${baseId}-panel`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setActive(c.key)}
              onKeyDown={(e) => onKeyDown(e, i)}
              className={`shrink-0 rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors ${
                selected ? "bg-ink text-paper" : "text-ink-2 hover:bg-paper-2 hover:text-ink"
              }`}
            >
              {c.key}
            </button>
          );
        })}
      </div>
      <div
        id={`${baseId}-panel`}
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${table.columns.indexOf(column)}`}
        className="mt-6"
      >
        <p className="text-sm text-muted">{column.label} · higher is better · scale 0 to 1</p>
        <ul className="mt-5 space-y-5">
          {table.rows.map((row) => {
            const value = row.values[column.key];
            const ours = row.model === highlight;
            return (
              <li key={row.model}>
                <div className="flex items-baseline justify-between gap-4">
                  <span className={`text-sm ${ours ? "font-semibold text-ink" : "text-ink-2"}`}>{row.model}</span>
                  <span className={`font-mono text-lg tabular ${ours ? "font-semibold text-accent-ink" : "text-ink-2"}`}>
                    {formatMetric(value, column.decimals)}
                  </span>
                </div>
                <div className="mt-2 h-3 overflow-hidden rounded-full bg-paper-2" aria-hidden>
                  {value === null ? (
                    <div className="h-full w-full bg-[repeating-linear-gradient(45deg,transparent,transparent_6px,rgb(0_0_0/0.06)_6px,rgb(0_0_0/0.06)_12px)]" />
                  ) : (
                    <div
                      className={`h-full rounded-full transition-[width] duration-500 ease-out ${ours ? "bg-accent" : "bg-line-strong"}`}
                      style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }}
                    />
                  )}
                </div>
                {value === null ? <p className="mt-1.5 text-xs text-muted">Not reported</p> : null}
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}
