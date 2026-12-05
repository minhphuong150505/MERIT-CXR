import type { CaseDetail, CaseSummary } from "./api";
import raw from "./cases.json";

/**
 * Static mirror of the six illustrative open-licensed Wikimedia Commons cases from
 * demo/api/app/cases.py (verified in lockstep by demo/api/tests/test_cases_sync.py).
 *
 * Used to enrich or fall back when the remote Railway API is temporarily unreachable or
 * still serving an older deployment without image_url / the full 6-case catalog.
 */
export const STATIC_CASE_DETAILS: readonly CaseDetail[] = raw as CaseDetail[];

const BY_ID = new Map<string, CaseDetail>(STATIC_CASE_DETAILS.map((c) => [c.id, c]));

export const STATIC_CASE_SUMMARIES: readonly CaseSummary[] = STATIC_CASE_DETAILS.map((c) => ({
  id: c.id,
  title: c.title,
  subtitle: c.subtitle,
  view: c.view,
  illustrative: c.illustrative,
  image_url: c.image_url,
  image_credit: c.image_credit,
  image_source_url: c.image_source_url,
}));

export function staticCaseDetail(id: string): CaseDetail | null {
  return BY_ID.get(id) ?? null;
}

/**
 * Prefer live API summaries when up to date, otherwise fill missing open-CXR metadata
 * and any newly added cases from the synced static catalog.
 */
export function resolveCaseSummaries(apiCases: CaseSummary[] | null): CaseSummary[] {
  if (!apiCases || apiCases.length === 0) return [...STATIC_CASE_SUMMARIES];
  const byId = new Map(apiCases.map((c) => [c.id, c]));
  const merged: CaseSummary[] = [];
  for (const fallback of STATIC_CASE_SUMMARIES) {
    const live = byId.get(fallback.id);
    if (live && live.image_url) {
      merged.push(live);
    } else if (live) {
      // Live API is running an older build without open-CXR metadata: keep our synced case.
      merged.push(fallback);
    } else {
      merged.push(fallback);
    }
    byId.delete(fallback.id);
  }
  for (const extra of byId.values()) {
    merged.push(extra);
  }
  return merged;
}

export function resolveCaseDetail(id: string, live: CaseDetail | null): CaseDetail | null {
  const fallback = staticCaseDetail(id);
  if (live && live.image_url) return live;
  return fallback ?? live;
}
