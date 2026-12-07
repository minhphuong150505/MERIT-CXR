import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { api, ApiError } from "../lib/api.ts";
import {
  clampOpacity,
  defaultTargetClass,
  explainErrorMessage,
  explanationCacheKey,
  formatSignedDelta,
  getR1FindingImpact,
  TARGET_CLASSES,
  VIEW_MODES,
} from "../lib/xai.ts";

const VALID_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

test("api.explain sends multipart fields, rotations, view, target class and consent header", async (t) => {
  t.mock.method(globalThis, "fetch", async (url, request) => {
    assert.ok(String(url).endsWith("/api/explain"));
    assert.equal(request.method, "POST");
    assert.equal(request.headers["X-External-Review-Consent"], "1");
    assert.ok(request.body.get("file") instanceof File);
    assert.ok(request.body.get("lateral") instanceof File);
    assert.equal(request.body.get("file_rotation"), "90");
    assert.equal(request.body.get("lateral_rotation"), "180");
    assert.equal(request.body.get("finding"), "Pleural Effusion");
    assert.equal(request.body.get("target_class"), "uncertain");
    assert.equal(request.body.get("view"), "lateral");
    return Response.json({
      status: "success",
      schema_version: "1.0",
      finding: "Pleural Effusion",
      target_class: "uncertain",
      predicted_class: "positive",
      method: "grad_cam",
      view: "lateral",
      score: 0.42,
      class_margin: -0.35,
      heatmap_png_base64: VALID_PNG_B64,
      width: 448,
      height: 448,
      model_version: "merit-v1",
      xai_version: "1.0",
    });
  });

  const jpeg = new File(["test"], "study.jpg", { type: "image/jpeg" });
  const result = await api.explain({
    study: {
      frontal: { file: jpeg, rotation: 90 },
      lateral: { file: jpeg, rotation: 180 },
      externalReviewConsent: true,
    },
    finding: "Pleural Effusion",
    targetClass: "uncertain",
    view: "lateral",
  });
  assert.equal(result.finding, "Pleural Effusion");
  assert.equal(result.target_class, "uncertain");
  assert.equal(result.view, "lateral");
  assert.equal(result.width, 448);
});

test("api.explain rejects malformed explanation payloads", async (t) => {
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({ status: "success", finding: "Edema", heatmap_png_base64: "", width: 0, height: 0 }),
  );
  const png = new File(["test"], "x.png", { type: "image/png" });
  await assert.rejects(
    () =>
      api.explain({
        study: { frontal: { file: png, rotation: 0 }, externalReviewConsent: true },
        finding: "Edema",
        targetClass: "positive",
        view: "frontal",
      }),
    (err) => err instanceof ApiError && err.code === "invalid_explanation",
  );
});

test("xai pure helpers cover all three classes, caching, opacity clamping, and R1 lookup", () => {
  assert.deepEqual(TARGET_CLASSES, ["positive", "uncertain", "negative"]);
  assert.deepEqual(VIEW_MODES, ["original", "heatmap", "overlay"]);
  assert.equal(
    explanationCacheKey("Pleural Effusion", "positive", "frontal"),
    "Pleural Effusion::positive::frontal",
  );
  assert.equal(clampOpacity(-0.5), 0);
  assert.equal(clampOpacity(1.4), 1);
  assert.equal(clampOpacity(0.65), 0.65);
  assert.equal(clampOpacity(Number.NaN), 0.65);

  assert.equal(defaultTargetClass({ name: "Edema", label: "uncertain", score: 0.55 }), "uncertain");
  assert.equal(formatSignedDelta(0.184), "+0.18");
  assert.equal(formatSignedDelta(-0.042), "-0.04");
  assert.equal(formatSignedDelta(0), "0.00");

  const r1 = {
    available: true,
    method: "r1_log_prob_residual_stacking",
    num_label_changes: 1,
    note: "Not a causal explanation.",
    findings: [
      {
        name: "Pleural Effusion",
        frontal_label: "negative",
        lateral_label: "positive",
        fused_label: "positive",
        frontal_score: 0.6,
        lateral_score: 0.9,
        fused_score: 0.78,
        frontal_probabilities: { negative: 0.6, positive: 0.3, uncertain: 0.1 },
        lateral_probabilities: { negative: 0.05, positive: 0.9, uncertain: 0.05 },
        fused_probabilities: { negative: 0.15, positive: 0.78, uncertain: 0.07 },
        delta_probabilities: { negative: -0.45, positive: 0.48, uncertain: -0.03 },
        label_changed: true,
        max_abs_delta: 0.48,
      },
    ],
  };
  assert.equal(getR1FindingImpact(r1, "Pleural Effusion")?.label_changed, true);
  assert.equal(getR1FindingImpact(r1, "Cardiomegaly"), null);
  assert.equal(getR1FindingImpact(null, "Pleural Effusion"), null);
});

test("explainErrorMessage distinguishes offline, rate limited, busy, and invalid responses", () => {
  assert.match(explainErrorMessage(new ApiError("network", null, "network")), /offline|reach/i);
  assert.match(explainErrorMessage(new ApiError("slow", 429, "rate_limited")), /rate|shortly|wait/i);
  assert.match(explainErrorMessage(new ApiError("busy", 503, "gpu_busy")), /busy|another/i);
  assert.match(
    explainErrorMessage(new ApiError("bad", 502, "invalid_explanation")),
    /invalid/i,
  );
});

test("XAI components enforce illustrative restrictions, canvas rendering, and page hierarchy", () => {
  const workbench = readFileSync(new URL("../components/demo/demo-workbench.tsx", import.meta.url), "utf8");
  const panel = readFileSync(new URL("../components/demo/explanation-panel.tsx", import.meta.url), "utf8");
  const viewer = readFileSync(new URL("../components/demo/heatmap-viewer.tsx", import.meta.url), "utf8");
  const attribution = readFileSync(new URL("../components/demo/report-attribution.tsx", import.meta.url), "utf8");

  // Canvas-based viewer (no CSS filter heatmap fabrication)
  assert.match(viewer, /<canvas\b/);
  // Illustrative cases never fabricate model XAI
  assert.match(panel, /not model output/i);
  // Sentence attribution never fabricates spatial heatmaps
  assert.match(attribution, /disabled|not available|pending/i);
  assert.match(attribution, /extended/i);
  // Page hierarchy: FindingsTable -> ExplanationPanel -> ReportAttribution -> ReportCard
  const idxFindings = workbench.indexOf("<FindingsTable");
  const idxExplain = workbench.indexOf("<ExplanationPanel");
  const idxAttr = workbench.indexOf("<ReportAttribution");
  const idxReport = workbench.indexOf("<ReportCard");
  assert.ok(idxFindings > 0 && idxExplain > idxFindings && idxAttr > idxExplain && idxReport > idxAttr);
});
