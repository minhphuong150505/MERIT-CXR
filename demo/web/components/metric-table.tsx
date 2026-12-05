import { formatMetric, type MetricTable as Table } from "@/lib/metrics";

export function MetricTable({ table, highlight }: { table: Table; highlight: string }) {
  const wide = table.columns.length > 5;
  const tableBreak = wide ? "hidden lg:block" : "hidden sm:block";
  const cardsBreak = wide ? "grid gap-3 sm:grid-cols-2 lg:hidden" : "grid gap-3 sm:hidden";
  const cellPad = wide ? "px-1.5 py-2.5" : "px-4 py-3";
  const modelPad = wide ? "py-2.5 pl-3 pr-2" : "px-4 py-3";
  const modelColPct = wide ? 22 : 36;
  const metricColPct = (100 - modelColPct) / table.columns.length;

  return (
    <div className="min-w-0 max-w-full">
      {/* Desktop / wide viewport: fixed-layout table guaranteed never to exceed 100% width */}
      <div className={`${tableBreak} overflow-hidden rounded-xl border border-line bg-surface`}>
        <table className={`w-full table-fixed ${wide ? "text-xs" : "text-sm"}`}>
          <caption className="sr-only">
            {table.title}. {table.split}, {table.protocol}.
          </caption>
          <colgroup>
            <col style={{ width: `${modelColPct}%` }} />
            {table.columns.map((c) => (
              <col key={c.key} style={{ width: `${metricColPct}%` }} />
            ))}
          </colgroup>
          <thead className="bg-paper-2/60">
            <tr>
              <th
                scope="col"
                className={`${modelPad} text-left text-[0.7rem] font-semibold uppercase tracking-[0.08em] text-muted`}
              >
                Model
              </th>
              {table.columns.map((c) => (
                <th
                  key={c.key}
                  scope="col"
                  title={c.label}
                  className={`${cellPad} break-words align-bottom text-right text-[0.68rem] font-semibold leading-tight text-muted`}
                >
                  {c.key}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {table.rows.map((row) => {
              const ours = row.model === highlight;
              return (
                <tr key={row.model} className={ours ? "bg-accent-soft/50" : ""}>
                  <th
                    scope="row"
                    className={`${modelPad} break-words text-left leading-snug ${ours ? "font-semibold text-ink" : "font-normal text-ink-2"}`}
                  >
                    {row.model}
                  </th>
                  {table.columns.map((c) => (
                    <td
                      key={c.key}
                      className={`${cellPad} text-right font-mono tabular ${ours ? "font-semibold text-ink" : "text-ink-2"}`}
                    >
                      {row.values[c.key] === null ? (
                        <>
                          <span aria-hidden>—</span>
                          <span className="sr-only">not reported</span>
                        </>
                      ) : (
                        formatMetric(row.values[c.key], c.decimals)
                      )}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Mobile / narrow viewport: stacked cards so the page never scrolls horizontally */}
      <div className={cardsBreak}>
        {table.rows.map((row) => {
          const ours = row.model === highlight;
          return (
            <article
              key={row.model}
              className={`rounded-xl border p-4 ${
                ours ? "border-accent/40 bg-accent-soft/40" : "border-line bg-surface"
              }`}
            >
              <h3 className={`text-sm leading-snug ${ours ? "font-semibold text-ink" : "font-medium text-ink"}`}>
                {row.model}
              </h3>
              <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 border-t border-line pt-3 text-xs">
                {table.columns.map((c) => (
                  <div key={c.key} className="flex items-baseline justify-between gap-2">
                    <dt className="text-muted" title={c.label}>
                      {c.key}
                    </dt>
                    <dd className={`font-mono tabular ${ours ? "font-semibold text-ink" : "text-ink-2"}`}>
                      {formatMetric(row.values[c.key], c.decimals)}
                    </dd>
                  </div>
                ))}
              </dl>
            </article>
          );
        })}
      </div>

      {table.footnote ? <p className="mt-2.5 text-xs leading-5 text-muted">{table.footnote}</p> : null}
    </div>
  );
}
