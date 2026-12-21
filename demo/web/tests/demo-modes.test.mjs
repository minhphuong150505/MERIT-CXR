import assert from "node:assert/strict";
import test from "node:test";

const origin = process.env.DEMO_TEST_ORIGIN;

test("Demo chooser offers the illustrative cases and only a small invite line for live", { skip: !origin }, async () => {
  const response = await fetch(new URL("/demo", origin));
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /href="\/demo\/cases"/);
  assert.match(html, /Have an invite code\?/);
  assert.equal(html.match(/href="\/demo\/live"/g)?.length, 1);
  assert.doesNotMatch(html, /Open upload/);
  assert.doesNotMatch(html, /type="file"/);
});

test("Live page without a session renders no upload form", { skip: !origin }, async () => {
  const response = await fetch(new URL("/demo/live", origin));
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.doesNotMatch(html, /type="file"/);
  assert.doesNotMatch(html, /Generate report/);
  assert.match(html, /Checking your invitation/);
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
