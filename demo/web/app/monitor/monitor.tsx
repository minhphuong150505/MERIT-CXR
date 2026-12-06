"use client";

import { useEffect, useState } from "react";

type Traffic = {
  at: number;
  requests: number;
  success?: number;
  rate_limited?: number;
  guardrail?: number;
  unavailable?: number;
  error?: number;
  duration_ms?: number;
};

type GPU = {
  index: number;
  utilization_percent: number;
  vram_used_mb: number;
  vram_total_mb: number;
  temperature_c?: number;
};

type Snapshot = {
  as_of: number;
  gpu: {
    state: string;
    last_sample_at: number | null;
    cpu_percent?: number;
    ram_percent?: number;
    gpus?: GPU[];
  };
  traffic: Traffic[];
};

const card = "rounded-xl border border-line bg-surface p-5";
const num = new Intl.NumberFormat("en");
const date = new Intl.DateTimeFormat("en", { dateStyle: "short", timeStyle: "medium" });

function Value({ label, value }: { label: string; value: string | number }) {
  return <div className={card}>
    <dt className="text-xs font-medium text-muted">{label}</dt>
    <dd className="mt-2 font-mono text-xl font-semibold text-ink">{value}</dd>
  </div>;
}

function percentage(value?: number) {
  return value == null ? "—" : `${value}%`;
}

export function Monitor() {
  const [snapshot, setSnapshot] = useState<Snapshot>();
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const response = await fetch("/api/ops", {
          cache: "no-store", signal: AbortSignal.any([controller.signal, AbortSignal.timeout(6000)]),
        });
        if (!response.ok) throw new Error("monitoring unavailable");
        const data: Snapshot = await response.json();
        if (!controller.signal.aborted) {
          setSnapshot(data);
          setError(false);
        }
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 2000);
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, []);

  const traffic = snapshot?.traffic ?? [];
  const gpu = snapshot?.gpu;
  const totals = traffic.reduce((sum, row) => ({
    requests: sum.requests + row.requests,
    success: sum.success + (row.success ?? 0),
    limited: sum.limited + (row.rate_limited ?? 0),
    guardrail: sum.guardrail + (row.guardrail ?? 0),
    failed: sum.failed + (row.unavailable ?? 0) + (row.error ?? 0),
    duration: sum.duration + (row.duration_ms ?? 0),
  }), { requests: 0, success: 0, limited: 0, guardrail: 0, failed: 0, duration: 0 });
  const minute = Math.floor((snapshot?.as_of ?? 0) / 60) * 60;
  const byMinute = new Map(traffic.map((row) => [row.at, row.requests]));
  const recent = Array.from({ length: 60 }, (_, index) => {
    const at = minute - (59 - index) * 60;
    return { at, count: byMinute.get(at) ?? 0 };
  });
  const peak = Math.max(0, ...recent.map(({ count }) => count));

  return (
    <main className="mx-auto min-h-screen max-w-6xl space-y-8 px-5 py-10 lg:px-10">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="font-display text-4xl text-ink">Inference monitor</h1>
        <p className="rounded-full border border-line-strong px-3 py-1 text-sm font-medium capitalize"
          aria-live="polite">{error ? "Data delayed" : gpu?.state ?? "Connecting"}</p>
      </header>
      {error ? <p role="alert" className="text-sm text-pos">
        Monitoring is temporarily unavailable. Previously received data may be stale.
      </p> : null}

      <section aria-labelledby="traffic" className="space-y-4">
        <h2 id="traffic" className="font-display text-2xl">Traffic · Last 24 hours</h2>
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <Value label="Uploads" value={snapshot ? num.format(totals.requests) : "—"} />
          <Value label="Reports returned" value={snapshot ? num.format(totals.success) : "—"} />
          <Value label="Rejected uploads" value={snapshot ? num.format(totals.guardrail) : "—"} />
          <Value label="Rate limited" value={snapshot ? num.format(totals.limited) : "—"} />
          <Value label="Failures" value={snapshot ? num.format(totals.failed) : "—"} />
          <Value label="Average response" value={totals.requests ? `${Math.round(totals.duration / totals.requests)} ms` : "—"} />
        </dl>
        {snapshot ? <figure className={card}>
          <figcaption className="mb-3 text-xs font-medium text-muted">Uploads per minute · Last hour</figcaption>
          <div className="flex h-28 items-end gap-px" role="img" aria-label={`Peak ${peak} uploads per minute`}>
            {recent.map(({ at, count }) => (
              <div key={at} title={`${date.format(at * 1000)} · ${count}`}
                className="flex-1 rounded-t-sm bg-accent"
                style={{ height: `${count ? Math.max(3, count / peak * 100) : 0}%` }} />
            ))}
          </div>
          <div className="mt-2 flex justify-between text-xs text-muted"><span>60 min ago</span><span>Now</span></div>
        </figure> : null}
      </section>

      <section aria-labelledby="hardware" className="space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="hardware" className="font-display text-2xl">Training machine</h2>
          <p className="text-xs text-muted">
            {gpu?.last_sample_at ? `Last hardware sample ${date.format(gpu.last_sample_at * 1000)}` : "Awaiting hardware sample"}
          </p>
        </div>
        <dl className="grid grid-cols-2 gap-3">
          <Value label="CPU" value={percentage(gpu?.cpu_percent)} />
          <Value label="RAM" value={percentage(gpu?.ram_percent)} />
        </dl>
        {gpu?.gpus?.map((device) => (
          <div key={device.index}>
            <h3 className="mb-2 text-sm font-semibold">GPU {device.index}</h3>
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              <Value label="GPU utilization" value={percentage(device.utilization_percent)} />
              <Value label="VRAM" value={`${num.format(device.vram_used_mb)} / ${num.format(device.vram_total_mb)} MiB`} />
              <Value label="Temperature" value={device.temperature_c == null ? "—" : `${device.temperature_c} °C`} />
            </dl>
          </div>
        ))}
      </section>
    </main>
  );
}
