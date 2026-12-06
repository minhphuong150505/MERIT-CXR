"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import {
  type AnalyzeResult,
  api,
  ApiError,
  type CaseDetail,
  type CaseSummary,
  type DemoStatus,
  type UploadStudy,
} from "@/lib/api";
import { resolveCaseDetail, resolveCaseSummaries, staticCaseDetail } from "@/lib/cases";
import { FindingsTable, FindingsTableSkeleton } from "../findings-table";
import { Alert, Refresh } from "../icons";
import { ReportCard } from "../report-card";
import { XrayPlaceholder } from "../xray-placeholder";
import { CasePicker, CasePickerSkeleton } from "./case-picker";
import { DropZone, type DropZoneState } from "./drop-zone";

type Boot =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; cases: CaseSummary[]; status: DemoStatus | null };

type Selection =
  | { kind: "none" }
  | { kind: "case"; id: string; detail?: CaseDetail; error?: string }
  | { kind: "upload"; name: string; url: string; rotation: number; result?: AnalyzeResult; error?: string };

function messageOf(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  return "Something went wrong while talking to the demo API.";
}

export function DemoWorkbench() {
  const [boot, setBoot] = useState<Boot>({ kind: "loading" });
  const [reloadKey, setReloadKey] = useState(0);
  // `?case=<id>` deep-links to an illustrative case.
  const initialCase = useSearchParams().get("case");
  const [selection, setSelection] = useState<Selection>(() =>
    initialCase ? { kind: "case", id: initialCase } : { kind: "none" },
  );
  const resultRef = useRef<HTMLHeadingElement>(null);
  const requestRef = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      api.cases(controller.signal).catch(() => null),
      api.status(AbortSignal.any([controller.signal, AbortSignal.timeout(4000)])).catch(() => null),
    ])
      .then(([cases, status]) => {
        if (!controller.signal.aborted) {
          setBoot({ kind: "ready", cases: resolveCaseSummaries(cases), status });
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) setBoot({ kind: "error", message: messageOf(err) });
      });
    return () => controller.abort();
  }, [reloadKey]);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(4000)]);
      const status = await api.status(signal).catch(() => null);
      if (!controller.signal.aborted) {
        setBoot((current) => current.kind === "ready" ? { ...current, status } : current);
        timer = setTimeout(refresh, 5000);
      }
    };
    timer = setTimeout(refresh, 5000);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [reloadKey]);

  useEffect(() => {
    if (!initialCase) return;
    const ticket = ++requestRef.current;
    api
      .case(initialCase)
      .then((detail) => {
        if (ticket === requestRef.current) {
          const resolved = resolveCaseDetail(initialCase, detail);
          if (resolved) setSelection({ kind: "case", id: initialCase, detail: resolved });
        }
      })
      .catch((err) => {
        if (ticket === requestRef.current) {
          const fallback = staticCaseDetail(initialCase);
          if (fallback) {
            setSelection({ kind: "case", id: initialCase, detail: fallback });
          } else {
            setSelection({ kind: "case", id: initialCase, error: messageOf(err) });
          }
        }
      });
    // Only on first render: later selections go through selectCase.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Object URL of the current upload, released when it is replaced or on unmount.
  const uploadUrlRef = useRef<string | null>(null);
  function swapUploadUrl(next: string | null) {
    if (uploadUrlRef.current) URL.revokeObjectURL(uploadUrlRef.current);
    uploadUrlRef.current = next;
  }
  useEffect(
    () => () => {
      if (uploadUrlRef.current) URL.revokeObjectURL(uploadUrlRef.current);
    },
    [],
  );

  function revealResult() {
    if (typeof window !== "undefined" && window.matchMedia("(max-width: 1023px)").matches) {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    resultRef.current?.focus({ preventScroll: true });
  }

  function selectCase(id: string) {
    const ticket = ++requestRef.current;
    swapUploadUrl(null);
    const local = staticCaseDetail(id);
    setSelection(local ? { kind: "case", id, detail: local } : { kind: "case", id });
    window.history.replaceState(null, "", `?case=${encodeURIComponent(id)}`);
    if (local) revealResult();
    api
      .case(id)
      .then((detail) => {
        if (ticket !== requestRef.current) return;
        const resolved = resolveCaseDetail(id, detail);
        if (resolved) setSelection({ kind: "case", id, detail: resolved });
        if (!local) revealResult();
      })
      .catch((err) => {
        if (ticket === requestRef.current && !local) {
          setSelection({ kind: "case", id, error: messageOf(err) });
        }
      });
  }

  function analyze(study: UploadStudy) {
    const { file, rotation } = study.frontal;
    const ticket = ++requestRef.current;
    const url = URL.createObjectURL(file);
    swapUploadUrl(url);
    window.history.replaceState(null, "", window.location.pathname);
    setSelection({ kind: "upload", name: file.name, url, rotation });
    api
      .analyze(study)
      .then((result) => {
        if (ticket !== requestRef.current) return;
        setSelection({ kind: "upload", name: file.name, url, rotation, result });
        revealResult();
      })
      .catch((err) => {
        if (ticket === requestRef.current)
          setSelection({ kind: "upload", name: file.name, url, rotation, error: messageOf(err) });
      });
  }

  function retryBoot() {
    setBoot({ kind: "loading" });
    setReloadKey((k) => k + 1);
  }

  const dropState: DropZoneState =
    boot.kind === "loading"
      ? { kind: "loading" }
      : boot.kind === "ready" && boot.status
        ? { kind: "ready", status: boot.status }
        : { kind: "unreachable" };

  const busy =
    selection.kind === "upload" && !selection.result && !selection.error;

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] lg:gap-10">
      {/* Left: inputs */}
      <section aria-labelledby="inputs" className="min-w-0 space-y-8">
        <div>
          <h2 id="inputs" className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
            1 · Pick an illustrative case
          </h2>
          <div className="mt-4" aria-busy={boot.kind === "loading"}>
            {boot.kind === "loading" ? (
              <CasePickerSkeleton />
            ) : boot.kind === "error" ? (
              <div role="alert" className="rounded-xl border border-pos-line bg-pos-bg p-4 text-sm text-pos">
                <p className="flex items-center gap-2 font-semibold">
                  <Alert className="size-4" /> Cases could not be loaded
                </p>
                <p className="mt-1.5 leading-6">{boot.message}</p>
                <button
                  type="button"
                  onClick={retryBoot}
                  className="mt-3 inline-flex items-center gap-1.5 rounded-md bg-surface px-3 py-1.5 text-sm font-semibold text-ink ring-1 ring-line-strong hover:ring-ink-2"
                >
                  <Refresh className="size-4" /> Try again
                </button>
              </div>
            ) : (
              <CasePicker
                cases={boot.cases}
                selectedId={selection.kind === "case" ? selection.id : null}
                onSelect={selectCase}
              />
            )}
          </div>
        </div>
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">2 · Or upload an image</h2>
          <div className="mt-4">
            <DropZone state={dropState} busy={busy} onFile={analyze} />
          </div>
        </div>
      </section>

      {/* Right: result */}
      <section aria-labelledby="result" aria-live="polite" className="min-w-0">
        <h2 id="result" ref={resultRef} tabIndex={-1} className="sr-only">
          Result
        </h2>
        <ResultPanel selection={selection} onRetryCase={selectCase} />
      </section>
    </div>
  );
}

function ResultPanel({
  selection,
  onRetryCase,
}: {
  selection: Selection;
  onRetryCase: (id: string) => void;
}) {
  if (selection.kind === "none") {
    return (
      <div className="grid min-h-[28rem] place-items-center rounded-2xl border border-dashed border-line-strong bg-paper-2/40 p-8 text-center">
        <div className="max-w-sm">
          <XrayPlaceholder variant="clear-chest" className="mx-auto size-28 rounded-2xl opacity-80" showCaption={false} />
          <p className="mt-6 font-display text-2xl text-ink">Nothing to show yet</p>
          <p className="mt-2 text-sm leading-6 text-ink-2">
            Choose one of the illustrative cases to see how MERIT-CXR presents 14 findings and a
            FINDINGS paragraph.
          </p>
        </div>
      </div>
    );
  }

  const error = selection.error;
  if (error) {
    return (
      <div role="alert" className="rounded-2xl border border-pos-line bg-pos-bg p-6 text-pos">
        <p className="flex items-center gap-2 font-semibold">
          <Alert className="size-5" />
          {selection.kind === "upload" ? "The image could not be analysed" : "The case could not be loaded"}
        </p>
        <p className="mt-2 text-sm leading-6">{error}</p>
        {selection.kind === "case" ? (
          <button
            type="button"
            onClick={() => onRetryCase(selection.id)}
            className="mt-4 inline-flex items-center gap-1.5 rounded-md bg-surface px-3 py-1.5 text-sm font-semibold text-ink ring-1 ring-line-strong hover:ring-ink-2"
          >
            <Refresh className="size-4" /> Try again
          </button>
        ) : null}
      </div>
    );
  }

  const data = selection.kind === "case" ? selection.detail : selection.result;
  const title = selection.kind === "case" ? selection.detail?.title : selection.name;

  return (
    <div className="space-y-6" aria-busy={!data}>
      <div className="grid gap-6 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        {selection.kind === "upload" ? (
          <div className="aspect-square overflow-hidden rounded-xl bg-black">
            {/* eslint-disable-next-line @next/next/no-img-element -- local object URL for the preview */}
            <img src={selection.url} alt="Uploaded frontal view" className="size-full object-contain"
              style={{ transform: `rotate(${selection.rotation}deg)` }} />
          </div>
        ) : selection.detail?.image_url ? (
          <figure className="overflow-hidden rounded-xl border border-line bg-[#14191a]">
            {/* eslint-disable-next-line @next/next/no-img-element -- static open-license radiograph in public/cases */}
            <img
              src={selection.detail.image_url}
              alt={`Open-licensed chest radiograph for ${selection.detail.title}`}
              className="aspect-square w-full object-contain"
            />
            {selection.detail.image_credit ? (
              <figcaption className="border-t border-white/10 bg-[#14191a] px-3 py-2 text-[0.7rem] leading-4 text-white/80">
                {selection.detail.image_source_url ? (
                  <a
                    href={selection.detail.image_source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="underline decoration-white/40 underline-offset-2 hover:text-white"
                  >
                    {selection.detail.image_credit}
                  </a>
                ) : (
                  selection.detail.image_credit
                )}
              </figcaption>
            ) : null}
          </figure>
        ) : (
          <XrayPlaceholder variant={selection.id} className="aspect-square w-full" />
        )}
        <div className="flex flex-col justify-center">
          {data ? (
            <>
              <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
                {selection.kind === "case" ? "Illustrative case" : "Your upload"}
              </p>
              <p className="mt-2 font-display text-3xl font-medium text-ink">{title}</p>
              {selection.kind === "case" && selection.detail ? (
                <>
                  <p className="mt-1 text-ink-2">{selection.detail.subtitle}</p>
                  <p className="mt-4 text-sm text-muted">{selection.detail.view}</p>
                  <p className="mt-4 rounded-lg bg-unc-bg px-3 py-2 text-sm font-medium text-unc ring-1 ring-inset ring-unc-line">
                    {selection.detail.note}
                  </p>
                </>
              ) : null}
            </>
          ) : (
            <div className="space-y-3" aria-hidden>
              <div className="skeleton h-3 w-24" />
              <div className="skeleton h-8 w-2/3" />
              <div className="skeleton h-4 w-1/2" />
              <div className="skeleton mt-4 h-9 w-full" />
            </div>
          )}
        </div>
      </div>
      {data ? (
        <>
          <FindingsTable
            findings={data.findings}
            caption={`Fourteen findings for ${title ?? "this study"}, each Positive, Negative or Uncertain`}
          />
          <ReportCard
            text={data.report_findings}
            illustrative={data.illustrative}
            modelVersion={"model_version" in data ? data.model_version : null}
          />
        </>
      ) : (
        <>
          <FindingsTableSkeleton />
          <div className="rounded-xl border border-line bg-surface p-6" aria-hidden>
            <div className="skeleton h-3 w-36" />
            <div className="mt-5 space-y-2.5">
              <div className="skeleton h-4 w-full" />
              <div className="skeleton h-4 w-11/12" />
              <div className="skeleton h-4 w-4/5" />
            </div>
          </div>
          <p className="sr-only">Loading…</p>
        </>
      )}
    </div>
  );
}
