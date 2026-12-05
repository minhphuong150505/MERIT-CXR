"use client";

import { useId, useRef, useState } from "react";

import type { DemoStatus } from "@/lib/api";
import { Lock, Upload } from "../icons";

const ACCEPT = ["image/png", "image/jpeg"];

export type DropZoneState =
  | { kind: "loading" }
  | { kind: "unreachable" }
  | { kind: "ready"; status: DemoStatus };

export function DropZone({
  state,
  busy,
  onFile,
}: {
  state: DropZoneState;
  busy: boolean;
  onFile: (file: File) => void;
}) {
  const inputId = useId();
  const consentId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [consent, setConsent] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const live = state.kind === "ready" && state.status.live_inference;
  const maxMb = state.kind === "ready" ? state.status.max_upload_mb : 10;
  const enabled = live && consent && !busy;

  function accept(file: File | undefined) {
    if (!file) return;
    if (!ACCEPT.includes(file.type)) {
      setProblem("Only PNG and JPEG images are accepted.");
      return;
    }
    if (file.size > maxMb * 1024 * 1024) {
      setProblem(`The upload limit is ${maxMb} MB.`);
      return;
    }
    setProblem(null);
    onFile(file);
  }

  if (!live) {
    const message =
      state.kind === "loading"
        ? "Checking whether live inference is available…"
        : state.kind === "unreachable"
          ? "The demo API could not be reached, so uploads are unavailable."
          : state.status.message;
    return (
      <div
        className="rounded-xl border-2 border-dashed border-line-strong bg-paper-2/50 p-6 text-center"
        aria-disabled="true"
      >
        <span className="mx-auto grid size-11 place-items-center rounded-full bg-surface text-muted ring-1 ring-line">
          <Lock className="size-5" />
        </span>
        <p className="mt-3 text-sm font-semibold text-ink">Upload is turned off</p>
        <p className="mx-auto mt-1.5 max-w-sm text-sm leading-6 text-ink-2" aria-live="polite">
          {message}
        </p>
      </div>
    );
  }

  return (
    <div>
      <label
        htmlFor={inputId}
        onDragOver={(e) => {
          e.preventDefault();
          if (enabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (enabled) accept(e.dataTransfer.files?.[0]);
        }}
        className={`block rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
          !enabled
            ? "cursor-not-allowed border-line-strong bg-paper-2/50 opacity-70"
            : dragging
              ? "cursor-copy border-accent bg-accent-soft"
              : "cursor-pointer border-line-strong bg-surface hover:border-accent"
        }`}
      >
        <span className="mx-auto grid size-11 place-items-center rounded-full bg-accent-soft text-accent">
          <Upload className="size-5" />
        </span>
        <span className="mt-3 block text-sm font-semibold text-ink">
          {busy ? "Analysing…" : "Drop a de-identified chest X-ray, or click to choose"}
        </span>
        <span className="mt-1 block text-xs text-muted">PNG or JPEG, up to {maxMb} MB</span>
        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept={ACCEPT.join(",")}
          className="sr-only"
          disabled={!enabled}
          onChange={(e) => {
            accept(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </label>
      <div className="mt-3 flex items-start gap-2.5">
        <input
          id={consentId}
          type="checkbox"
          checked={consent}
          onChange={(e) => setConsent(e.target.checked)}
          className="mt-0.5 size-4 accent-[#0f5257]"
        />
        <label htmlFor={consentId} className="text-xs leading-5 text-ink-2">
          I confirm the image contains no identifiable patient information and I understand the
          output is not for clinical use.
        </label>
      </div>
      {problem ? (
        <p role="alert" className="mt-2 text-sm font-medium text-pos">
          {problem}
        </p>
      ) : null}
    </div>
  );
}
