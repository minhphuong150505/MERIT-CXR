import assert from "node:assert/strict";
import test from "node:test";

const origin = process.env.DEMO_TEST_ORIGIN;

test("Demo chooser links to two independent routes", { skip: !origin }, async () => {
  const response = await fetch(new URL("/demo", origin));
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /href="\/demo\/cases"/);
  assert.match(html, /href="\/demo\/live"/);
  assert.doesNotMatch(html, /type="file"/);
});

test("Cases and Live inference render different workflows", { skip: !origin }, async () => {
  const [cases, live] = await Promise.all(
    ["/demo/cases", "/demo/live"].map((path) => fetch(new URL(path, origin))),
  );
  assert.equal(cases.status, 200);
  assert.equal(live.status, 200);
  const [caseHtml, liveHtml] = await Promise.all([cases.text(), live.text()]);
  assert.match(caseHtml, /Illustrative cases/);
  assert.doesNotMatch(caseHtml, /type="file"/);
  assert.match(liveHtml, /Live inference/);
  assert.doesNotMatch(liveHtml, /Open-licensed chest radiograph for/);
});
