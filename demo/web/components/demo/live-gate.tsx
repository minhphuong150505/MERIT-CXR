"use client";

import Link from "next/link";
import { type FormEvent, useCallback, useEffect, useId, useRef, useState } from "react";

import { api, ApiError } from "@/lib/api";
import {
  HAI_DEF_PROHIBITED_USE_URL,
  HAI_DEF_TERMS_URL,
  liveGateView,
  type SessionState,
  TERMS_POINTS,
} from "@/lib/live-gate";
import { Alert, Lock } from "../icons";
import { LiveWorkbench } from "./demo-workbench";

const panel = "mx-auto max-w-lg rounded-2xl border border-line bg-surface p-6 shadow-card sm:p-8";

function errorText(err: unknown, fallback: string): string {
  return err instanceof ApiError && err.status !== null ? err.message : fallback;
}

/**
 * /demo/live renders the upload form only for an invited session that has accepted the current
 * research-use terms. Until the API answers, nothing upload-related is rendered, so the
 * server-rendered HTML never contains a file input.
 */
export function LiveGate() {
  const [session, setSession] = useState<SessionState | null>();

  const refresh = useCallback(() => {
    api.session().catch(() => null).then(setSession);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api.session(controller.signal).catch(() => null).then((latest) => {
      if (!controller.signal.aborted) setSession(latest);
    });
    return () => controller.abort();
  }, []);

  async function signOut() {
    await api.endSession().catch(() => undefined);
    setSession((current) => current && { ...current, active: false, terms_accepted: false });
  }

  const view = liveGateView(session);
  if (view === "loading") {
    return <p className="text-sm text-muted" aria-live="polite">Checking your invitation…</p>;
  }
  if (view === "unavailable") {
    return (
      <p role="alert" className="flex gap-2 rounded-xl bg-paper-2 p-4 text-sm text-ink-2">
        <Lock className="mt-0.5 size-4 shrink-0" /> The demo API could not be reached. Try again later.
      </p>
    );
  }
  if (view === "invite" || !session) return <InviteForm onSession={setSession} />;
  if (view === "terms") {
    return <TermsDialog version={session.terms_version} onAccepted={setSession} onSignOut={signOut} />;
  }
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-paper-2/60 px-4 py-2.5 text-xs text-ink-2">
        <span>
          Invited session
          {session.expires_at
            ? ` · ends ${new Date(session.expires_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`
            : ""}
        </span>
        <button type="button" onClick={signOut} className="font-semibold text-accent hover:underline">
          Sign out
        </button>
      </div>
      <LiveWorkbench onAuthError={refresh} />
    </div>
  );
}

function InviteForm({ onSession }: { onSession: (session: SessionState) => void }) {
  const inputId = useId();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string>();

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!code.trim() || busy) return;
    setBusy(true);
    setProblem(undefined);
    try {
      onSession(await api.openSession(code.trim()));
    } catch (err) {
      setProblem(errorText(err, "The demo API could not be reached. Try again later."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className={panel} aria-labelledby={`${inputId}-title`}>
      <p id={`${inputId}-title`} className="flex items-center gap-2 font-display text-2xl font-medium text-ink">
        <Lock className="size-5 shrink-0" /> Invited users only
      </p>
      <p className="mt-3 text-sm leading-6 text-ink-2">
        The live demo is available by invitation only. The model was trained on credentialed-access data and
        cannot be offered publicly. The <Link href="/demo/cases" className="font-semibold text-accent underline underline-offset-2">illustrative cases</Link> are open to everyone.
      </p>
      <label htmlFor={inputId} className="mt-5 block text-sm font-semibold text-ink">Invite code</label>
      <input id={inputId} name="invite-code" value={code} onChange={(event) => setCode(event.target.value)}
        autoComplete="off" autoCapitalize="none" spellCheck={false} maxLength={128} required
        className="mt-2 w-full rounded-lg border border-line-strong bg-paper px-3 py-2 font-mono text-sm text-ink" />
      {problem ? (
        <p role="alert" className="mt-3 flex items-center gap-1.5 text-sm text-pos">
          <Alert className="size-4 shrink-0" /> {problem}
        </p>
      ) : null}
      <button type="submit" disabled={busy || !code.trim()}
        className="mt-5 rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white disabled:opacity-50">
        {busy ? "Checking…" : "Continue"}
      </button>
    </form>
  );
}

function TermsDialog({ version, onAccepted, onSignOut }: {
  version: string;
  onAccepted: (session: SessionState) => void;
  onSignOut: () => void;
}) {
  const titleId = useId();
  const checkId = useId();
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string>();
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), []);

  async function accept() {
    setBusy(true);
    setProblem(undefined);
    try {
      onAccepted(await api.acceptTerms(version));
    } catch (err) {
      setProblem(errorText(err, "The demo API could not be reached. Try again later."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 grid place-items-center overflow-y-auto bg-ink/60 p-4">
      <div role="dialog" aria-modal="true" aria-labelledby={titleId} className={`${panel} w-full`}>
        <h2 id={titleId} ref={heading} tabIndex={-1} className="font-display text-2xl font-medium text-ink">
          Research use only
        </h2>
        <p className="mt-2 text-sm leading-6 text-ink-2">
          MERIT-CXR is a research prototype, not a medical device. Its report generator is built on MedGemma
          and is subject to the Health AI Developer Foundations terms, which prohibit clinical use.
        </p>
        <ul className="mt-4 list-disc space-y-1.5 pl-5 text-sm leading-6 text-ink">
          {TERMS_POINTS.map((point) => <li key={point}>{point}</li>)}
        </ul>
        <p className="mt-4 text-sm text-ink-2">
          Read the{" "}
          <a href={HAI_DEF_TERMS_URL} target="_blank" rel="noreferrer" className="font-semibold text-accent underline underline-offset-2">
            HAI-DEF Terms of Use
          </a>{" "}and the{" "}
          <a href={HAI_DEF_PROHIBITED_USE_URL} target="_blank" rel="noreferrer" className="font-semibold text-accent underline underline-offset-2">
            HAI-DEF Prohibited Use Policy
          </a>.
        </p>
        <div className="mt-5 flex items-start gap-2.5">
          <input id={checkId} type="checkbox" checked={agreed} onChange={(event) => setAgreed(event.target.checked)}
            className="mt-0.5 size-4 shrink-0 accent-[#0f5257]" />
          <label htmlFor={checkId} className="text-sm leading-5 text-ink">
            I have read and accept these terms (version {version}).
          </label>
        </div>
        {problem ? <p role="alert" className="mt-3 text-sm text-pos">{problem}</p> : null}
        <div className="mt-6 flex flex-wrap gap-3">
          <button type="button" onClick={accept} disabled={!agreed || busy}
            className="rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white disabled:opacity-50">
            {busy ? "Saving…" : "Accept and continue"}
          </button>
          <button type="button" onClick={onSignOut}
            className="rounded-lg px-4 py-2 text-sm font-semibold text-ink-2 ring-1 ring-line-strong hover:text-ink">
            Decline and sign out
          </button>
        </div>
      </div>
    </div>
  );
}
