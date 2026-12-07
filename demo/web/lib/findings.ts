export type Label = "positive" | "negative" | "uncertain";

export type FindingProbabilities = Record<Label, number>;

export type Finding = {
  name: string;
  label: Label;
  score: number | null;
  probabilities?: FindingProbabilities | null;
};

/** Display order when sorting by label: Positive first, then Uncertain, then Negative. */
export const LABEL_ORDER: Record<Label, number> = { positive: 0, uncertain: 1, negative: 2 };

export const LABEL_TEXT: Record<Label, string> = {
  positive: "Positive",
  negative: "Negative",
  uncertain: "Uncertain",
};

export function sortFindings(findings: Finding[], by: "label" | "name"): Finding[] {
  return [...findings].sort((a, b) =>
    by === "label"
      ? LABEL_ORDER[a.label] - LABEL_ORDER[b.label] || a.name.localeCompare(b.name)
      : a.name.localeCompare(b.name),
  );
}

export function countLabels(findings: Finding[]): Record<Label, number> {
  const counts: Record<Label, number> = { positive: 0, negative: 0, uncertain: 0 };
  for (const f of findings) counts[f.label] += 1;
  return counts;
}
