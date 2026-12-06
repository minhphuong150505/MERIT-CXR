import assert from "node:assert/strict";
import test from "node:test";

import { api } from "../lib/api.ts";

test("upload sends distinct views and their selected rotations", async (t) => {
  t.mock.method(globalThis, "fetch", async (_url, request) => {
    assert.ok(request.body.get("file") instanceof File);
    assert.ok(request.body.get("lateral") instanceof File);
    assert.equal(request.body.get("file_rotation"), "90");
    assert.equal(request.body.get("lateral_rotation"), "270");
    assert.equal(new Headers(request.headers).get("X-External-Review-Consent"), "1");
    return Response.json({});
  });
  const jpeg = new File(["test"], "synthetic.jpg", { type: "image/jpeg" });
  await api.analyze({ frontal: { file: jpeg, rotation: 90 }, lateral: { file: jpeg, rotation: 270 },
    externalReviewConsent: true });
});
