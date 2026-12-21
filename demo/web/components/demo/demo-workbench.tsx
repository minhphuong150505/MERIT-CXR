"use client";

import { useSearchParams } from "next/navigation";
import { type ReactNode, type RefObject, useCallback, useEffect, useRef, useState } from "react";

import {
  type AnalyzeResult,
  api,
  ApiError,
  type CaseDetail,
  type DemoStatus,
  type ExplainResponse,
  type ExplainView,
  type UploadStudy,
} from "@/lib/api";
import { resolveCaseDetail, resolveCaseSummaries, staticCaseDetail } from "@/lib/cases";
import type { Finding, Label } from "@/lib/findings";
import {
  DEFAULT_OPACITY,
  defaultTargetClass,
  explainErrorMessage,
  explanationCacheKey,
  type HeatmapViewMode,
} from "@/lib/xai";
import { FindingsTable, FindingsTableSkeleton } from "../findings-table";
import { Alert, Refresh } from "../icons";
import { ReportCard } from "../report-card";
import { XrayPlaceholder } from "../xray-placeholder";
import { CasePicker } from "./case-picker";
import { DropZone, type DropZoneState } from "./drop-zone";
import { ExplanationPanel } from "./explanation-panel";
import { ReportAttribution } from "./report-attribution";

type Selection =
  | { kind: "none" }
  | { kind: "case"; id: string; detail?: CaseDetail; error?: string }
  | {
      kind: "upload";
      name: string;
      url: string;
      rotation: number;
      lateralUrl?: string;
      lateralRotation?: number;
      study: UploadStudy;
      result?: AnalyzeResult;
      error?: string;
    };

function messageOf(err: unknown): string {
  return err instanceof ApiError ? err.message : "Something went wrong while talking to the demo API.";
}

function revealResult(heading: HTMLHeadingElement | null) {
  if (window.matchMedia("(max-width: 1023px)").matches) {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    heading?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
  }
  heading?.focus({ preventScroll: true });
}

function Workbench({ title, heading, inputs, result }: {
  title: string;
  heading: RefObject<HTMLHeadingElement | null>;
  inputs: ReactNode;
  result: ReactNode;
}) {
  return (
    <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] lg:gap-10">
      <section aria-labelledby="inputs" className="min-w-0">
        <h2 id="inputs" className="mb-4 font-display text-2xl font-medium text-ink">{title}</h2>
        {inputs}
      </section>
      <section aria-labelledby="result" aria-live="polite" className="min-w-0">
        <h2 id="result" ref={heading} tabIndex={-1}
          className="mb-4 scroll-mt-20 font-display text-2xl font-medium text-ink">
          Findings and report
        </h2>
        {result}
      </section>
    </div>
  );
}

export function CasesWorkbench() {
  const [cases, setCases] = useState(() => resolveCaseSummaries(null));
  const [resolved, setResolved] = useState<{ id: string; detail?: CaseDetail; error?: string }>();
  const [retry, setRetry] = useState(0);
  const heading = useRef<HTMLHeadingElement>(null);
  const id = useSearchParams().get("case") || cases[0].id;
  const fallback = staticCaseDetail(id);
  const current = resolved?.id === id ? resolved : undefined;
  const selection: Selection = {
    kind: "case", id, detail: current?.detail ?? fallback ?? undefined, error: current?.error,
  };

  useEffect(() => {
    const controller = new AbortController();
    api.cases(controller.signal).then((response) => {
      if (!controller.signal.aborted) setCases(resolveCaseSummaries(response));
    }).catch(() => { /* Keep the illustrative catalog available offline. */ });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api.case(id, controller.signal).then((detail) => {
      const value = resolveCaseDetail(id, detail);
      if (!controller.signal.aborted && value) setResolved({ id, detail: value });
    }).catch((err: unknown) => {
      if (!controller.signal.aborted && !staticCaseDetail(id)) {
        setResolved({ id, error: err instanceof ApiError && err.status === 404
          ? "This illustrative case could not be found. Choose another case from the list."
          : messageOf(err) });
      }
    });
    return () => controller.abort();
  }, [id, retry]);

  function selectCase(next: string) {
    window.history.replaceState(null, "", `/demo/cases?case=${encodeURIComponent(next)}`);
    revealResult(heading.current);
  }

  return (
    <Workbench title="Choose a case" heading={heading}
      inputs={<CasePicker cases={cases} selectedId={id} onSelect={selectCase} />}
      result={<ResultPanel key={id} selection={selection} onRetryCase={() => {
        setResolved(undefined);
        setRetry((n) => n + 1);
      }} />}
    />
  );
}

export function LiveWorkbench({ onAuthError }: { onAuthError?: () => void } = {}) {
  const [status, setStatus] = useState<DemoStatus | null>();
  const [selection, setSelection] = useState<Selection>({ kind: "none" });
  const heading = useRef<HTMLHeadingElement>(null);
  const urlRef = useRef<string | null>(null);
  const lateralUrlRef = useRef<string | null>(null);
  const uploadRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(4000)]);
      const latest = await api.status(signal).catch(() => null);
      if (controller.signal.aborted) return;
      setStatus(latest);
      timer = setTimeout(refresh, 5000);
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
      uploadRef.current?.abort();
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
      if (lateralUrlRef.current) URL.revokeObjectURL(lateralUrlRef.current);
    };
  }, []);

  function analyze(study: UploadStudy) {
    uploadRef.current?.abort();
    const request = new AbortController();
    uploadRef.current = request;
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    if (lateralUrlRef.current) URL.revokeObjectURL(lateralUrlRef.current);
    const url = URL.createObjectURL(study.frontal.file);
    urlRef.current = url;
    const lateralUrl = study.lateral ? URL.createObjectURL(study.lateral.file) : undefined;
    lateralUrlRef.current = lateralUrl ?? null;

    const next: Selection = {
      kind: "upload",
      name: study.frontal.file.name,
      url,
      rotation: study.frontal.rotation,
      lateralUrl,
      lateralRotation: study.lateral?.rotation,
      study,
    };
    setSelection(next);
    api.analyze(study, request.signal).then((result) => {
      if (request.signal.aborted) return;
      setSelection({ ...next, result });
      revealResult(heading.current);
    }).catch((err: unknown) => {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) onAuthError?.();
      if (!request.signal.aborted) {
        setSelection({ ...next, error: messageOf(err) });
        revealResult(heading.current);
      }
    });
  }

  const dropState: DropZoneState = status === undefined ? { kind: "loading" }
    : status ? { kind: "ready", status } : { kind: "unreachable" };
  const busy = selection.kind === "upload" && !selection.result && !selection.error;
  const resultKey = selection.kind === "upload" ? selection.url : "none";
  return (
    <Workbench title="Upload images" heading={heading}
      inputs={<DropZone state={dropState} busy={busy} onFile={analyze} />}
      result={<ResultPanel key={resultKey} selection={selection} />}
    />
  );
}

function ResultPanel({
  selection,
  onRetryCase,
}: {
  selection: Selection;
  onRetryCase?: (id: string) => void;
}) {
  const [selectedFinding, setSelectedFinding] = useState<Finding | null>(null);
  const [targetClass, setTargetClass] = useState<Label>("positive");
  const [view, setView] = useState<ExplainView>("frontal");
  const [mode, setMode] = useState<HeatmapViewMode>("overlay");
  const [opacity, setOpacity] = useState<number>(DEFAULT_OPACITY);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState<boolean>(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  const cacheRef = useRef<Map<string, ExplainResponse>>(new Map());
  const explainAbortRef = useRef<AbortController | null>(null);
  const xaiAnchorRef = useRef<HTMLDivElement>(null);

  useEffect(() => () => {
    explainAbortRef.current?.abort();
  }, []);

  const requestExplanation = useCallback(
    (
      finding: Finding,
      cls: Label,
      nextView: ExplainView,
      options?: { bypassCache?: boolean },
    ) => {
      if (selection.kind !== "upload" || !selection.result) return;
      const bypassCache = Boolean(options?.bypassCache);
      const resolvedView: ExplainView = nextView === "lateral" && !selection.lateralUrl ? "frontal" : nextView;
      const cacheKey = explanationCacheKey(finding.name, cls, resolvedView);

      explainAbortRef.current?.abort();
      setExplainError(null);

      if (!bypassCache) {
        const cached = cacheRef.current.get(cacheKey);
        if (cached) {
          setExplanation(cached);
          setExplainLoading(false);
          return;
        }
      }

      const controller = new AbortController();
      explainAbortRef.current = controller;
      setExplainLoading(true);
      api
        .explain(
          {
            study: selection.study,
            finding: finding.name,
            targetClass: cls,
            view: resolvedView,
          },
          controller.signal,
        )
        .then((response) => {
          if (controller.signal.aborted) return;
          cacheRef.current.set(cacheKey, response);
          setExplanation(response);
          setExplainLoading(false);
        })
        .catch((err: unknown) => {
          if (controller.signal.aborted) return;
          setExplainLoading(false);
          setExplainError(explainErrorMessage(err));
        });
    },
    [selection],
  );

  const handleSelectFinding = useCallback(
    (finding: Finding) => {
      const nextClass = defaultTargetClass(finding);
      setSelectedFinding(finding);
      setTargetClass(nextClass);
      setMode((prev) => (prev === "original" ? "overlay" : prev));
      requestExplanation(finding, nextClass, view);
    },
    [requestExplanation, view],
  );

  const handleTargetClassChange = useCallback(
    (nextClass: Label) => {
      setTargetClass(nextClass);
      if (selectedFinding) {
        requestExplanation(selectedFinding, nextClass, view);
      }
    },
    [requestExplanation, selectedFinding, view],
  );

  const handleViewChange = useCallback(
    (nextView: ExplainView) => {
      setView(nextView);
      if (selectedFinding) {
        requestExplanation(selectedFinding, targetClass, nextView);
      }
    },
    [requestExplanation, selectedFinding, targetClass],
  );

  const handleResetView = useCallback(() => {
    setMode("overlay");
    setOpacity(DEFAULT_OPACITY);
    setView("frontal");
    if (selectedFinding) {
      const defaultCls = defaultTargetClass(selectedFinding);
      setTargetClass(defaultCls);
      requestExplanation(selectedFinding, defaultCls, "frontal");
    }
  }, [requestExplanation, selectedFinding]);

  const handleRetryExplain = useCallback(() => {
    if (selectedFinding) {
      requestExplanation(selectedFinding, targetClass, view, { bypassCache: true });
    }
  }, [requestExplanation, selectedFinding, targetClass, view]);

  if (selection.kind === "none") {
    return (
      <div className="grid min-h-[28rem] place-items-center rounded-2xl border border-dashed border-line-strong bg-paper-2/40 p-8 text-center">
        <div className="max-w-sm">
          <XrayPlaceholder variant="clear-chest" className="mx-auto size-28 rounded-2xl opacity-80" showCaption={false} />
          <p className="mt-6 font-display text-2xl text-ink">Your report will appear here</p>
          <p className="mt-2 text-sm leading-6 text-ink-2">
            Submit an image to see its predicted findings, interactive Grad-CAM explanations, and report.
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
        {selection.kind === "case" && onRetryCase ? (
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
  const isLiveResult = selection.kind === "upload" && Boolean(selection.result);

  return (
    <div className="space-y-6" aria-busy={!data}>
      <div className="grid gap-6 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        {selection.kind === "upload" ? (
          <div className="space-y-2">
            <div className="aspect-square overflow-hidden rounded-xl bg-black">
              {/* eslint-disable-next-line @next/next/no-img-element -- local object URL for the preview */}
              <img src={selection.url} alt="Uploaded frontal view" className="size-full object-contain"
                style={{ transform: `rotate(${selection.rotation}deg)` }} />
            </div>
            {selection.lateralUrl ? (
              <div className="flex items-center gap-2.5 rounded-lg border border-line bg-surface p-2">
                <div className="size-12 shrink-0 overflow-hidden rounded-md bg-black">
                  {/* eslint-disable-next-line @next/next/no-img-element -- local object URL for the preview */}
                  <img
                    src={selection.lateralUrl}
                    alt="Uploaded lateral view"
                    className="size-full object-contain"
                    style={{ transform: `rotate(${selection.lateralRotation ?? 0}deg)` }}
                  />
                </div>
                <div className="min-w-0 text-xs">
                  <p className="font-semibold text-ink">Lateral view attached</p>
                  <p className="text-muted">R1 output-level fusion active</p>
                </div>
              </div>
            ) : null}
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
            selectedFinding={isLiveResult ? selectedFinding?.name ?? null : null}
            onSelectFinding={isLiveResult ? handleSelectFinding : undefined}
            researchOutput={!data.illustrative}
          />

          <div ref={xaiAnchorRef} className="scroll-mt-20">
            <ExplanationPanel
              illustrative={data.illustrative}
              findings={data.findings}
              selectedFinding={selectedFinding}
              onSelectFinding={isLiveResult ? handleSelectFinding : undefined}
              targetClass={targetClass}
              onTargetClassChange={handleTargetClassChange}
              view={view}
              onViewChange={handleViewChange}
              mode={mode}
              onModeChange={setMode}
              opacity={opacity}
              onOpacityChange={setOpacity}
              onReset={handleResetView}
              frontalUrl={selection.kind === "upload" ? selection.url : null}
              frontalRotation={selection.kind === "upload" ? selection.rotation : 0}
              lateralUrl={selection.kind === "upload" ? selection.lateralUrl ?? null : null}
              lateralRotation={selection.kind === "upload" ? selection.lateralRotation ?? 0 : 0}
              explanation={explanation}
              loading={explainLoading}
              error={explainError}
              onRetry={handleRetryExplain}
              r1Fusion={"r1_fusion" in data ? data.r1_fusion : null}
            />
          </div>

          <ReportAttribution
            attribution={"report_attribution" in data ? data.report_attribution : null}
            illustrative={data.illustrative}
            onInspectFinding={
              isLiveResult
                ? (findingName) => {
                    const match = data.findings.find((item) => item.name === findingName);
                    if (match) {
                      handleSelectFinding(match);
                      const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
                      xaiAnchorRef.current?.scrollIntoView({
                        behavior: reduced ? "auto" : "smooth",
                        block: "start",
                      });
                    }
                  }
                : undefined
            }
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
