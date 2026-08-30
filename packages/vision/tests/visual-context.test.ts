/**
 * Tests for the toVisualContext() adapter — the Role 4 → Role 5 wire boundary.
 *
 * These assert the contract, not the implementation: `v_N` ids, `[x,y,w,h]`
 * device-pixel geometry, no selectors anywhere, `text` only on text elements,
 * `el_N` for DOM ids, and a reading order that is reproducible run to run. A
 * downstream role reads this output, so a silent shape change here breaks
 * somebody else's code — hence validateVisualContext() and these tests.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  toVisualContext,
  toVisualElements,
  validateVisualContext,
  visualId,
  parseVisualId,
  VISUAL_ID_PREFIX,
  type VisualContext,
} from "../src/visual-context.js";
import { summarizeScreen } from "../src/screen-state.js";
import type { VisionDetection } from "../../shared/interop.js";

function t(text: string, x: number, y: number, h = 24, w?: number): VisionDetection {
  return {
    type: "text",
    text,
    bbox: [x, y, w ?? Math.max(20, text.length * 10), h],
    confidence: 0.9,
    source: "ocr",
  };
}

const LOGIN: VisionDetection[] = [
  t("Sign in to your account", 250, 60, 34),
  t("Username", 250, 100, 22),
  t("example user", 262, 138, 24),
  t("Password", 250, 200, 22),
  t("Log in", 360, 314, 26),
];

const FRAME = { width: 800, height: 600 };

function ctx(
  dets: VisionDetection[] = LOGIN,
  options: Parameters<typeof toVisualContext>[1] = {}
): VisualContext {
  return toVisualContext(dets, { frame: FRAME, ...options });
}

// --- ids -------------------------------------------------------------------

test("visualId / parseVisualId round-trip", () => {
  assert.equal(visualId(0), "v_0");
  assert.equal(visualId(41), "v_41");
  assert.equal(parseVisualId("v_41"), 41);
});

test("parseVisualId rejects anything that is not a v_N id", () => {
  for (const bad of ["el_3", "v_", "v_-1", "v_1.5", "v_x", "", "3", "V_3", "v_ 7 ", "v_07"]) {
    assert.equal(parseVisualId(bad), null, `accepted ${JSON.stringify(bad)}`);
  }
});

test("every element id is v_N, contiguous, and unique", () => {
  // Ids start at v_1 by default (startIndex), so v_0 is reserved/unused.
  const c = ctx();
  const ids = c.elements.map((e) => e.id);
  assert.ok(ids.length > 0, "expected some elements");
  assert.deepEqual(ids, ids.map((_, i) => `${VISUAL_ID_PREFIX}${i + 1}`));
  assert.equal(new Set(ids).size, ids.length);
});

test("startIndex offsets ids so two frames can share one id space", () => {
  const c = ctx(LOGIN, { startIndex: 100 });
  assert.equal(c.elements[0].id, "v_100");
  assert.equal(parseVisualId(c.elements[1].id), 101);
});

test("ids are deterministic across runs on identical input", () => {
  const a = ctx();
  const b = ctx();
  assert.deepEqual(
    a.elements.map((e) => [e.id, e.type, e.bbox.join(",")]),
    b.elements.map((e) => [e.id, e.type, e.bbox.join(",")])
  );
});

test("ids are stable when detections arrive in a different order", () => {
  // Reading order must be a function of geometry, not of array position, or
  // Role 5's references break whenever OCR reorders its output.
  const forward = ctx(LOGIN);
  const reversed = ctx([...LOGIN].reverse());
  assert.deepEqual(
    forward.elements.map((e) => `${e.id}:${e.text ?? ""}`),
    reversed.elements.map((e) => `${e.id}:${e.text ?? ""}`)
  );
});

// --- geometry / contract ---------------------------------------------------

test("every bbox is a 4-tuple of finite non-negative numbers", () => {
  for (const e of ctx().elements) {
    assert.equal(e.bbox.length, 4, `${e.id} bbox arity`);
    for (const n of e.bbox) {
      assert.ok(Number.isFinite(n), `${e.id} has a non-finite bbox value`);
      assert.ok(n >= 0, `${e.id} has a negative bbox value`);
    }
    assert.ok(e.bbox[2] > 0 && e.bbox[3] > 0, `${e.id} has zero extent`);
  }
});

test("elements are ordered top-to-bottom then left-to-right", () => {
  const els = ctx().elements;
  for (let i = 1; i < els.length; i++) {
    const [px, py] = els[i - 1].bbox;
    const [x, y] = els[i].bbox;
    assert.ok(y > py || (y === py && x >= px), `${els[i - 1].id} -> ${els[i].id} out of order`);
  }
});

test("no element carries a CSS selector under any key", () => {
  // The contract says ids, never selectors. This walks the serialized context so
  // it also catches a selector smuggled in by a future field.
  const json = JSON.stringify(ctx());
  assert.ok(!/"selector"/.test(json), "found a selector key");
  assert.ok(!/[#.][a-zA-Z][-\w]*\s*>\s*/.test(json), "found selector-like syntax");
});

test("text is present only on text elements", () => {
  for (const e of ctx().elements) {
    if (e.type === "text") assert.equal(typeof e.text, "string", `${e.id} text missing`);
    else assert.equal(e.text, undefined, `${e.id} (${e.type}) carries text`);
  }
});

test("elementId, when present, is el_N", () => {
  const c = ctx(LOGIN, { resolveElementId: (el) => `el_${parseVisualId(el.id)}` });
  const withDom = c.elements.filter((e) => e.elementId !== undefined);
  assert.ok(withDom.length > 0, "resolveElementId was never consulted");
  for (const e of withDom) assert.match(e.elementId!, /^el_\d+$/);
});

test("resolveElementId returning undefined leaves the slot absent, not null", () => {
  const c = ctx(LOGIN, { resolveElementId: () => undefined });
  for (const e of c.elements) {
    assert.ok(!("elementId" in e) || e.elementId === undefined, `${e.id} got a null-ish id`);
  }
});

// --- content ---------------------------------------------------------------

test("the context carries the same page-type verdict as the ScreenState", () => {
  const state = summarizeScreen(LOGIN, { frame: FRAME });
  const c = ctx();
  assert.equal(c.pageType, state.pageType);
  assert.equal(c.pageTypeSource, state.pageTypeSource);
  assert.equal(c.pageTypeConfidence, state.pageTypeConfidence);
});

test("a ViT prior reaches the context, source and model included", () => {
  const c = ctx(LOGIN, {
    vitPrior: { scores: { dashboard: 0.95 }, model: "test/model", weight: 1 },
  });
  assert.equal(c.pageType, "dashboard");
  assert.equal(c.pageTypeSource, "fused");
  assert.equal(c.pageTypeModel, "test/model");
});

test("counts and wordCount agree with the elements actually emitted", () => {
  const c = ctx();
  const byType = new Map<string, number>();
  for (const e of c.elements) byType.set(e.type, (byType.get(e.type) ?? 0) + 1);
  for (const [type, n] of byType) {
    assert.equal(c.counts[type as keyof typeof c.counts], n, `count for ${type}`);
  }
  const words = c.elements
    .filter((e) => e.type === "text")
    .reduce((a, e) => a + (e.text ?? "").trim().split(/\s+/).filter(Boolean).length, 0);
  assert.equal(c.wordCount, words);
});

test("interactiveIds reference elements that exist in this context", () => {
  const c = ctx();
  const ids = new Set(c.elements.map((e) => e.id));
  for (const id of c.interactiveIds) assert.ok(ids.has(id), `dangling id ${id}`);
});

test("facts are copied through unmodified — Role 4 states, never judges", () => {
  const state = summarizeScreen(LOGIN, { frame: FRAME });
  assert.deepEqual(ctx().facts, state.facts);
});

test("the context contains no redaction verdict of any kind", () => {
  // Role boundary: "what is visually present", never "what is sensitive".
  // Note `sensitive_candidate` is a legitimate detection *type* from the shared
  // contract — it says "a face-like region is here", not "redact this". The
  // words below are the ones that would constitute a verdict.
  const json = JSON.stringify(ctx());
  for (const forbidden of ["redact", "\\bmask", "\\ballow", "\\bdeny", "\\bblock"]) {
    assert.ok(!new RegExp(forbidden, "i").test(json), `context mentions "${forbidden}"`);
  }
});

test("an empty detection list yields a valid, empty context rather than throwing", () => {
  const c = ctx([]);
  assert.deepEqual(c.elements, []);
  assert.deepEqual(c.interactiveIds, []);
  assert.equal(c.wordCount, 0);
  assert.equal(c.pageType, "unknown");
  assert.deepEqual(validateVisualContext(c), []);
});

// --- toVisualElements ------------------------------------------------------

test("toVisualElements emits one element per detection", () => {
  const screen = summarizeScreen(LOGIN, { frame: FRAME });
  assert.equal(toVisualElements(LOGIN, { screen }).length, LOGIN.length);
});

test("toVisualElements takes roles from the ScreenState when given one", () => {
  const screen = summarizeScreen(LOGIN, { frame: FRAME });
  const withRoles = toVisualElements(LOGIN, { screen });
  const without = toVisualElements(LOGIN);
  assert.equal(withRoles.length, without.length);
  assert.ok(
    withRoles.some((e, i) => e.role !== without[i].role),
    "a ScreenState should refine at least one role beyond the type-only default"
  );
});

test("toVisualElements preserves confidence and source from the detection", () => {
  const els = toVisualElements(LOGIN, { screen: summarizeScreen(LOGIN, { frame: FRAME }) });
  for (const e of els) {
    assert.ok(e.confidence >= 0 && e.confidence <= 1, `${e.id} confidence ${e.confidence}`);
    assert.equal(e.source, "ocr", `${e.id} source drifted to ${e.source}`);
  }
});

// --- validateVisualContext -------------------------------------------------

test("validateVisualContext passes a context the adapter produced", () => {
  assert.deepEqual(validateVisualContext(ctx()), []);
});

test("validateVisualContext catches a duplicate id", () => {
  const c = ctx();
  c.elements[1].id = c.elements[0].id;
  assert.ok(validateVisualContext(c).some((p) => /duplicate/i.test(p)));
});

test("validateVisualContext catches a malformed id", () => {
  const c = ctx();
  c.elements[0].id = "elem-0";
  assert.ok(validateVisualContext(c).some((p) => /elem-0/.test(p)));
});

test("validateVisualContext catches a bad bbox", () => {
  const c = ctx();
  (c.elements[0] as { bbox: number[] }).bbox = [1, 2, 3];
  assert.ok(validateVisualContext(c).some((p) => /bbox/i.test(p)));
});

test("validateVisualContext catches text on a non-text element", () => {
  const c = ctx();
  const nonText = { ...c.elements[0], type: "face" as const, text: "leaked" };
  c.elements[0] = nonText;
  assert.ok(validateVisualContext(c).some((p) => /text/i.test(p)));
});

test("validateVisualContext catches an interactiveId with no element", () => {
  const c = ctx();
  c.interactiveIds = [...c.interactiveIds, "v_9999"];
  assert.ok(validateVisualContext(c).some((p) => /v_9999/.test(p)));
});

test("validateVisualContext catches a malformed elementId", () => {
  const c = ctx();
  c.elements[0].elementId = "#login > input";
  assert.ok(validateVisualContext(c).some((p) => /el_/.test(p)));
});
