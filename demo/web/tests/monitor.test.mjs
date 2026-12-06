import assert from "node:assert/strict";
import test from "node:test";

import { GET } from "../app/api/ops/route.ts";

test("public site cannot proxy private telemetry", async () => {
  delete process.env.MERIT_DASHBOARD_ENABLED;
  assert.equal((await GET(new Request("https://monitor.example/api/ops"))).status, 404);
});

test("dashboard fetches protected telemetry without exposing the token", async (t) => {
  process.env.MERIT_DASHBOARD_ENABLED = "1";
  process.env.MERIT_MONITOR_API_URL = "https://railway.example";
  process.env.MERIT_MONITOR_TOKEN = "fixture-monitor-token";
  t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.equal(url, "https://railway.example/api/monitor");
    assert.equal(options.headers.Authorization, "Bearer fixture-monitor-token");
    return Response.json({ gpu: { state: "offline" }, traffic: [] });
  });
  const response = await GET(new Request("https://monitor.example/api/ops"));
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.equal((await response.json()).gpu.state, "offline");
});
