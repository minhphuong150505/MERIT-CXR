"use client";

import type { ExplainView } from "@/lib/api";
import { LABEL_TEXT, type Label } from "@/lib/findings";
import {
  clampOpacity,
  type HeatmapViewMode,
  TARGET_CLASSES,
  VIEW_MODES,
} from "@/lib/xai";
import { Refresh } from "../icons";

const MODE_LABELS: Record<HeatmapViewMode, string> = {
  original: "Original",
  heatmap: "Heatmap",
  overlay: "Overlay",
};

export function HeatmapControls({
  mode,
  onModeChange,
  opacity,
  onOpacityChange,
  targetClass,
  onTargetClassChange,
  view,
  onViewChange,
  hasLateral,
  onReset,
  disabled = false,
}: {
  mode: HeatmapViewMode;
  onModeChange: (mode: HeatmapViewMode) => void;
  opacity: number;
  onOpacityChange: (opacity: number) => void;
  targetClass: Label;
  onTargetClassChange: (targetClass: Label) => void;
  view: ExplainView;
  onViewChange: (view: ExplainView) => void;
  hasLateral: boolean;
  onReset: () => void;
  disabled?: boolean;
}) {
  const safeOpacity = clampOpacity(opacity);

  return (
    <div className="space-y-4 rounded-xl border border-line bg-paper/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">
            Display mode
          </p>
          <div
            role="group"
            aria-label="Heatmap display mode"
            className="mt-1.5 inline-flex rounded-lg border border-line bg-surface p-0.5"
          >
            {VIEW_MODES.map((item) => {
              const active = mode === item;
              return (
                <button
                  key={item}
                  type="button"
                  disabled={disabled}
                  aria-pressed={active}
                  onClick={() => onModeChange(item)}
                  className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    active
                      ? "bg-accent text-white"
                      : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                  }`}
                >
                  {MODE_LABELS[item]}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">
            Radiograph view
          </p>
          <div
            role="tablist"
            aria-label="Radiograph view"
            className="mt-1.5 inline-flex rounded-lg border border-line bg-surface p-0.5"
          >
            {(["frontal", "lateral"] as const).map((tab) => {
              const active = view === tab;
              const tabDisabled = disabled || (tab === "lateral" && !hasLateral);
              return (
                <button
                  key={tab}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  disabled={tabDisabled}
                  title={
                    tab === "lateral" && !hasLateral
                      ? "Upload a lateral chest X-ray to inspect lateral expert Grad-CAM"
                      : undefined
                  }
                  onClick={() => onViewChange(tab)}
                  className={`rounded-md px-3 py-1.5 text-xs font-semibold capitalize transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                    active
                      ? "bg-accent text-white"
                      : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                  }`}
                >
                  {tab}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <div className="grid gap-4 border-t border-line pt-3.5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] sm:items-end">
        <div>
          <p className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted">
            Target class (3-class margin)
          </p>
          <div
            role="group"
            aria-label="Target class for Grad-CAM"
            className="mt-1.5 inline-flex rounded-lg border border-line bg-surface p-0.5"
          >
            {TARGET_CLASSES.map((cls) => {
              const active = targetClass === cls;
              return (
                <button
                  key={cls}
                  type="button"
                  disabled={disabled}
                  aria-pressed={active}
                  onClick={() => onTargetClassChange(cls)}
                  className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-colors disabled:opacity-50 ${
                    active
                      ? "bg-accent-soft text-accent-ink ring-1 ring-inset ring-accent/30"
                      : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                  }`}
                >
                  {LABEL_TEXT[cls]}
                </button>
              );
            })}
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs">
            <label
              htmlFor="xai-opacity-slider"
              className="text-[0.7rem] font-semibold uppercase tracking-[0.14em] text-muted"
            >
              Overlay opacity
            </label>
            <span className="font-mono text-xs font-semibold text-ink tabular">
              {Math.round(safeOpacity * 100)}%
            </span>
          </div>
          <input
            id="xai-opacity-slider"
            type="range"
            min={0}
            max={100}
            step={5}
            disabled={disabled || mode !== "overlay"}
            value={Math.round(safeOpacity * 100)}
            onChange={(event) => onOpacityChange(clampOpacity(Number(event.target.value) / 100))}
            className="mt-2 h-1.5 w-full cursor-pointer accent-[#0f5257] disabled:cursor-not-allowed disabled:opacity-40"
          />
        </div>

        <button
          type="button"
          disabled={disabled}
          onClick={onReset}
          className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-line-strong bg-surface px-3 py-1.5 text-xs font-semibold text-ink transition-colors hover:border-ink-2 hover:bg-paper-2 disabled:opacity-50"
        >
          <Refresh className="size-3.5" />
          Reset view
        </button>
      </div>
    </div>
  );
}
