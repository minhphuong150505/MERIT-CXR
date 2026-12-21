"use client";

import { useEffect, useRef, useState } from "react";

import type { ExplainResponse } from "@/lib/api";
import { clampOpacity, type HeatmapViewMode } from "@/lib/xai";

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Image load failed"));
    img.src = src;
  });
}

export function HeatmapViewer({
  imageUrl,
  rotation,
  explanation,
  mode,
  opacity,
  loading,
  viewLabel,
}: {
  imageUrl: string | null;
  rotation: number;
  explanation: ExplainResponse | null;
  mode: HeatmapViewMode;
  opacity: number;
  loading: boolean;
  viewLabel: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [zeroSensitivity, setZeroSensitivity] = useState(false);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [aspectRatio, setAspectRatio] = useState<number>(1);

  useEffect(() => {
    let cancelled = false;
    const canvas = canvasRef.current;
    if (!canvas || !imageUrl) return;

    async function draw() {
      setRenderError(null);
      try {
        const baseImg = await loadImage(imageUrl as string);
        if (cancelled) return;

        const normRot = ((rotation % 360) + 360) % 360;
        const swap = normRot === 90 || normRot === 270;
        const rotW = swap ? baseImg.naturalHeight : baseImg.naturalWidth;
        const rotH = swap ? baseImg.naturalWidth : baseImg.naturalHeight;
        if (rotW <= 0 || rotH <= 0) return;

        // Render at high crispness up to 896px on the long edge while preserving exact aspect ratio.
        const maxSide = 896;
        const scale = Math.min(1, maxSide / Math.max(rotW, rotH));
        const canvasW = Math.max(1, Math.round(rotW * scale));
        const canvasH = Math.max(1, Math.round(rotH * scale));
        setAspectRatio(canvasW / canvasH);

        const targetCanvas = canvasRef.current;
        if (!targetCanvas) return;
        targetCanvas.width = canvasW;
        targetCanvas.height = canvasH;
        const ctx = targetCanvas.getContext("2d");
        if (!ctx) return;

        ctx.clearRect(0, 0, canvasW, canvasH);
        ctx.fillStyle = "#14191a";
        ctx.fillRect(0, 0, canvasW, canvasH);

        if (mode !== "heatmap") {
          ctx.save();
          ctx.translate(canvasW / 2, canvasH / 2);
          ctx.rotate((normRot * Math.PI) / 180);
          const drawW = swap ? canvasH : canvasW;
          const drawH = swap ? canvasW : canvasH;
          ctx.drawImage(baseImg, -drawW / 2, -drawH / 2, drawW, drawH);
          ctx.restore();
        }

        if (explanation && mode !== "original") {
          const heatImg = await loadImage(
            `data:image/png;base64,${explanation.heatmap_png_base64}`,
          );
          if (cancelled) return;

          // Detect an honest zero-attribution map (all-zero alpha) without fabricating color.
          const probe = document.createElement("canvas");
          probe.width = Math.min(heatImg.naturalWidth, 64);
          probe.height = Math.min(heatImg.naturalHeight, 64);
          const pctx = probe.getContext("2d");
          if (pctx) {
            pctx.drawImage(heatImg, 0, 0, probe.width, probe.height);
            const pixels = pctx.getImageData(0, 0, probe.width, probe.height).data;
            let maxAlpha = 0;
            for (let i = 3; i < pixels.length; i += 4) {
              if (pixels[i] > maxAlpha) maxAlpha = pixels[i];
            }
            // The API burns an opaque label band into the PNG, so prefer its pre-label measurement.
            setZeroSensitivity(explanation.zero_attribution ?? maxAlpha === 0);
          }

          ctx.save();
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = "high";
          ctx.globalAlpha = mode === "heatmap" ? 1.0 : clampOpacity(opacity);
          ctx.drawImage(heatImg, 0, 0, canvasW, canvasH);
          ctx.restore();
        } else {
          setZeroSensitivity(false);
        }
      } catch {
        if (!cancelled) {
          setRenderError("Could not render the radiograph or attribution map on canvas.");
        }
      }
    }

    void draw();
    return () => {
      cancelled = true;
    };
  }, [imageUrl, rotation, explanation, mode, opacity]);

  return (
    <div className="space-y-3">
      <div className="relative flex min-h-[18rem] items-center justify-center overflow-hidden rounded-xl border border-line bg-[#14191a] p-2 sm:min-h-[24rem]">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={
            explanation
              ? `${viewLabel} radiograph showing ${mode} Grad-CAM for ${explanation.finding} (${explanation.target_class})`
              : `${viewLabel} radiograph preview`
          }
          className="block max-h-[30rem] max-w-full rounded-lg object-contain"
          style={{ aspectRatio: `${aspectRatio}` }}
        />

        {loading ? (
          <div
            role="status"
            aria-live="polite"
            className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#14191a]/75 backdrop-blur-[1px]"
          >
            <span className="size-7 animate-spin rounded-full border-2 border-white/30 border-t-white" />
            <p className="text-xs font-medium tracking-wide text-white">
              Computing class-specific Grad-CAM…
            </p>
          </div>
        ) : null}
      </div>

      {renderError ? (
        <p role="alert" className="rounded-lg border border-pos-line bg-pos-bg px-3 py-2 text-xs text-pos">
          {renderError}
        </p>
      ) : null}

      {zeroSensitivity && explanation && mode !== "original" ? (
        <p className="rounded-lg border border-unc-line bg-unc-bg px-3 py-2 text-xs text-unc">
          No positive Grad-CAM sensitivity was detected for{" "}
          <span className="font-semibold">{explanation.finding}</span> ({explanation.target_class}).
          Zero-attribution maps are left blank rather than rescaled.
        </p>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2 text-[0.72rem] text-muted">
        <div className="flex items-center gap-2">
          <span>Low sensitivity</span>
          <span
            aria-hidden
            className="inline-block h-2 w-28 rounded-full"
            style={{
              background:
                "linear-gradient(90deg, #0f172a 0%, #3e206c 22%, #942a60 48%, #db582c 72%, #f8a620 88%, #fcf5b6 100%)",
            }}
          />
          <span>High sensitivity</span>
        </div>
        {explanation ? (
          <span className="font-mono tabular">
            {explanation.width} × {explanation.height} px
          </span>
        ) : null}
      </div>
    </div>
  );
}
