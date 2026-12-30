"use client";

import { useEffect, useId, useState } from "react";

import type { DemoStatus, UploadStudy, UploadView } from "@/lib/api";
import { reviewConsentText } from "@/lib/live-gate";
import { Lock, Refresh, Upload } from "../icons";

const ACCEPT = ["image/png", "image/jpeg"];

export type DropZoneState =
  | { kind: "loading" }
  | { kind: "unreachable" }
  | { kind: "ready"; status: DemoStatus };

function ViewInput({
  label, view, disabled, maxMb, onChange,
}: {
  label: string;
  view?: UploadView;
  disabled: boolean;
  maxMb: number;
  onChange: (view?: UploadView) => void;
}) {
  const inputId = useId();
  const [preview, setPreview] = useState<string>();
  const [problem, setProblem] = useState<string>();
  useEffect(() => () => {
    if (preview) URL.revokeObjectURL(preview);
  }, [preview]);

  function select(file?: File) {
    if (!file || disabled) return;
    if (!ACCEPT.includes(file.type) || file.size > maxMb * 1024 * 1024) {
      setProblem(`Choose a PNG or JPEG up to ${maxMb} MB.`);
      return;
    }
    setProblem(undefined);
    setPreview(URL.createObjectURL(file));
    onChange({ file, rotation: 0 });
  }

  return (
    <div className="rounded-xl border border-line bg-surface p-3">
      <label htmlFor={inputId} className="block text-sm font-semibold text-ink">{label}</label>
      <label htmlFor={inputId} onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          select(event.dataTransfer.files[0]);
        }}
        className="mt-2 grid min-h-24 cursor-pointer place-items-center overflow-hidden rounded-lg border border-dashed border-line-strong bg-paper-2 text-xs text-ink-2">
        {preview && view ? (
          // eslint-disable-next-line @next/next/no-img-element -- preview uses a local object URL
          <img src={preview} alt={label} className="size-24 object-contain"
            style={{ transform: `rotate(${view.rotation}deg)` }} />
        ) : <span className="flex items-center gap-2"><Upload className="size-4" /> Choose or drop an image</span>}
      </label>
      <input id={inputId} type="file" accept={ACCEPT.join(",")} className="sr-only" disabled={disabled}
        onChange={(event) => {
          select(event.target.files?.[0]);
          event.target.value = "";
        }} />
      {view ? (
        <div className="mt-2 flex justify-between gap-2 text-xs font-medium text-accent">
          <button type="button" disabled={disabled}
            onClick={() => onChange({ ...view, rotation: (view.rotation + 90) % 360 })}
            className="inline-flex items-center gap-1">
            <Refresh className="size-3" /> Rotate 90°
          </button>
          <button type="button" disabled={disabled} onClick={() => { setPreview(undefined); onChange(); }}>Remove</button>
        </div>
      ) : null}
      {problem ? <p role="alert" className="mt-2 text-xs text-pos">{problem}</p> : null}
    </div>
  );
}

export function DropZone({
  state, busy, onFile,
}: {
  state: DropZoneState;
  busy: boolean;
  onFile: (study: UploadStudy) => void;
}) {
  const consentId = useId();
  const [frontal, setFrontal] = useState<UploadView>();
  const [lateral, setLateral] = useState<UploadView>();
  const [consent, setConsent] = useState(false);
  // The API reports live only when the GPU names its review provider or states that review is local.
  const provider = state.kind === "ready" ? state.status.image_review_provider : null;
  const localReview = state.kind === "ready" && !provider && state.status.image_review_local === true;
  const live = state.kind === "ready" && state.status.live_inference && (Boolean(provider) || localReview);
  const maxMb = state.kind === "ready" ? state.status.max_upload_mb : 10;
  const message = state.kind === "ready" ? state.status.message
    : state.kind === "loading" ? "Checking whether live inference is available…"
    : "The demo API could not be reached, so uploads are unavailable.";

  return (
    <form onSubmit={(event) => {
      event.preventDefault();
      if (live && consent && frontal && !busy) onFile({ frontal, lateral, externalReviewConsent: consent && Boolean(provider) });
    }} className="space-y-3">
      {live ? null : (
        <p className="flex gap-2 rounded-xl bg-paper-2 p-3 text-sm text-ink-2" aria-live="polite">
          <Lock className="mt-0.5 size-4 shrink-0" /> {message}
        </p>
      )}
      <p className="text-xs text-muted">PNG or JPEG, up to {maxMb} MB per image.</p>
      <ViewInput label="Frontal chest X-ray (required)" view={frontal} onChange={(view) => { setFrontal(view); setConsent(false); }}
        maxMb={maxMb} disabled={!live || busy} />
      <ViewInput label="Lateral chest X-ray (optional)" view={lateral} onChange={(view) => { setLateral(view); setConsent(false); }}
        maxMb={maxMb} disabled={!live || busy} />
      <div className="flex items-start gap-2.5">
        <input id={consentId} type="checkbox" checked={consent}
          onChange={(event) => setConsent(event.target.checked)} disabled={!live || busy}
          className="mt-0.5 size-4 shrink-0 accent-[#0f5257]" />
        <label htmlFor={consentId} className="text-xs leading-5 text-ink-2">
          {provider || localReview
            ? reviewConsentText(provider ?? null, Boolean(lateral))
            : "Uploads are unavailable until the GPU service names its image review provider."}
        </label>
      </div>
      <button type="submit" disabled={!live || !consent || !frontal || busy}
        className="rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white disabled:opacity-50">
        {busy ? "Analysing…" : "Generate report"}
      </button>
    </form>
  );
}
