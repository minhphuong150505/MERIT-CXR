import raw from "./metrics.json";

/**
 * Benchmark numbers, copied verbatim from the project's reported results.
 * demo/api/app/metrics.py holds the same data; demo/api/tests/test_metrics_sync.py
 * fails if the two copies differ.
 */
export type MetricColumn = { key: string; label: string; decimals: number };
export type MetricRow = { model: string; values: Record<string, number | null> };
export type MetricTable = {
  title: string;
  split: string;
  protocol: string;
  columns: MetricColumn[];
  rows: MetricRow[];
  caveat: string;
  footnote?: string;
};
export type AblationRow = {
  comparison: string;
  bertscore_delta: string;
  chexbert_micro_f1_14_delta: string;
  conclusion: string;
};
export type Stage2Ablation = {
  title: string;
  subtitle: string;
  rows: AblationRow[];
};

export const METRICS = raw as {
  stage1: MetricTable;
  stage2: MetricTable;
  stage2_ablation: Stage2Ablation;
};

export function formatMetric(value: number | null, decimals: number): string {
  return value === null ? "—" : value.toFixed(decimals);
}

export function metricValue(table: MetricTable, model: string, key: string): number | null {
  const row = table.rows.find((r) => r.model === model);
  if (!row) throw new Error(`No row ${model}`);
  return row.values[key] ?? null;
}
