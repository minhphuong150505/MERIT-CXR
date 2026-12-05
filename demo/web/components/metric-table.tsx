import { formatMetric, type MetricTable as Table } from "@/lib/metrics";

export function MetricTable({ table, highlight }: { table: Table; highlight: string }) {
  return (
    <div>
      <div className="overflow-x-auto rounded-xl border border-line bg-surface">
        <table className="w-full min-w-[36rem] text-sm">
          <caption className="sr-only">
            {table.title}. {table.split}, {table.protocol}.
          </caption>
          <thead className="bg-paper-2/60">
            <tr>
              <th scope="col" className="whitespace-nowrap px-4 py-3 text-left text-xs font-semibold uppercase tracking-[0.12em] text-muted">
                Model
              </th>
              {table.columns.map((c) => (
                <th
                  key={c.key}
                  scope="col"
                  title={c.label}
                  className="whitespace-nowrap px-4 py-3 text-right text-xs font-semibold tracking-[0.04em] text-muted"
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
                    className={`whitespace-nowrap px-4 py-3 text-left ${ours ? "font-semibold text-ink" : "font-normal text-ink-2"}`}
                  >
                    {row.model}
                  </th>
                  {table.columns.map((c) => (
                    <td
                      key={c.key}
                      className={`whitespace-nowrap px-4 py-3 text-right font-mono tabular ${ours ? "font-semibold text-ink" : "text-ink-2"}`}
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
      {table.footnote ? <p className="mt-2.5 text-xs leading-5 text-muted">{table.footnote}</p> : null}
    </div>
  );
}
