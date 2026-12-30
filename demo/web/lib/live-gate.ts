// The live demo is invite-only (PhysioNet DUA for the MIMIC-CXR-derived model, HAI-DEF terms for
// MedGemma). These helpers decide what /demo/live may render; they hold no secret and do no I/O.

export type SessionState = {
  active: boolean;
  terms_version: string;
  terms_accepted: boolean;
  expires_at?: number | null;
};

/** `undefined` = still asking the API; `null` = the API could not be reached. */
export type LiveGateView = "loading" | "unavailable" | "invite" | "terms" | "upload";

export function liveGateView(session: SessionState | null | undefined): LiveGateView {
  if (session === undefined) return "loading";
  if (session === null) return "unavailable";
  if (!session.active) return "invite";
  if (!session.terms_accepted) return "terms";
  return "upload";
}

export const RESEARCH_OUTPUT_LABEL = "RESEARCH OUTPUT – NOT FOR CLINICAL USE";

export const HAI_DEF_TERMS_URL = "https://developers.google.com/health-ai-developer-foundations/terms";
export const HAI_DEF_PROHIBITED_USE_URL =
  "https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy";

/** Every statement the user must accept, in order. The API records the version, not the text. */
export const TERMS_POINTS = [
  "I will use this demo for research and evaluation only.",
  "I will not use any output for diagnosis, treatment, triage or screening of any person.",
  "I will upload only images with every identifying detail removed (no names, IDs, dates or burnt-in text).",
  "I will not share my invite code or this session with anyone.",
] as const;

/** Consent sentence: names the configured provider, or (null) says the review is local. Never guessed. */
export function reviewConsentText(provider: string | null, withLateral: boolean): string {
  return (
    "I confirm the images contain no identifiable patient information" +
    (withLateral ? " and come from the same exam" : "") +
    (provider
      ? `. I agree that normalized image pixels, without file metadata, may be sent to ${provider} to ` +
        "check the view and orientation."
      : ". The view and orientation are checked by this service's own models; images are not sent to " +
        "an external review service.") +
    " The output is for research only."
  );
}
