import assert from "node:assert/strict";
import test from "node:test";

import { api } from "../lib/api.ts";
import { liveGateView, reviewConsentText } from "../lib/live-gate.ts";

test("the upload form is reachable only with an active session that accepted the terms", () => {
  assert.equal(liveGateView(undefined), "loading");
  assert.equal(liveGateView(null), "unavailable");
  assert.equal(liveGateView({ active: false, terms_version: "v", terms_accepted: false }), "invite");
  assert.equal(liveGateView({ active: true, terms_version: "v", terms_accepted: false }), "terms");
  assert.equal(liveGateView({ active: true, terms_version: "v", terms_accepted: true }), "upload");
});

test("consent names the configured review provider and says only normalized pixels leave", () => {
  const text = reviewConsentText("Example Review Service", true);
  assert.match(text, /sent to Example Review Service/);
  assert.match(text, /normalized image pixels, without file metadata/);
  assert.match(text, /same exam/);
  assert.doesNotMatch(text, /an external AI service/);
});

test("consent says nothing leaves for review when the review is local", () => {
  const text = reviewConsentText(null, false);
  assert.match(text, /not sent to an external review service/);
  assert.match(text, /no identifiable patient information/);
  assert.doesNotMatch(text, /may be sent|null/);
});

test("session calls are same-origin JSON requests with credentials", async (t) => {
  const seen = [];
  t.mock.method(globalThis, "fetch", async (url, request) => {
    seen.push([url, request.method ?? "GET", request.credentials, request.body ?? null]);
    if (request.method === "DELETE") return new Response(null, { status: 204 });
    return Response.json({ active: true, terms_version: "v", terms_accepted: false });
  });
  await api.session();
  await api.openSession("synthetic-code");
  await api.acceptTerms("v");
  assert.equal(await api.endSession(), undefined);
  assert.deepEqual(seen.map(([url]) => url), ["/api/session", "/api/session", "/api/session/terms", "/api/session"]);
  assert.ok(seen.every(([, , credentials]) => credentials === "same-origin"));
  assert.deepEqual(JSON.parse(seen[1][3]), { code: "synthetic-code" });
  assert.deepEqual(JSON.parse(seen[2][3]), { version: "v", accepted: true });
});
