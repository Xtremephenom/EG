/**
 * Static guards on benchmarks/vision-demo.html — the interactive demo.
 *
 * WHY THIS FILE EXISTS. The demo is the page a judge will actually touch, and it
 * is ~640 lines of inline module script that nothing compiles. The failure mode
 * is not a red test: a typo'd import name or a renamed contract field throws once
 * at module evaluation (blank page) or silently renders "—" forever (worse — it
 * looks like the pipeline found nothing). These checks are structural, need no
 * browser and no bundle, and fail on exactly that class of mistake.
 *
 * They also pin the two properties that keep the demo from contaminating the
 * evidence system, because those are promises about ABSENCE and absence is what
 * rots quietly: the page has no persistence path of any kind, and it never calls
 * its own numbers a benchmark.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as api from "../src/index.js";
import { summarizeScreen } from "../src/screen-state.js";
import { toVisualContext } from "../src/visual-context.js";
import type { VisionDetection } from "../../shared/interop.js";

const DEMO = fileURLToPath(
  new URL("../benchmarks/vision-demo.html", import.meta.url)
);
const html = readFileSync(DEMO, "utf8");

const OPEN = '<script type="module">';

/** The inline module script body, i.e. everything the browser runs. */
function moduleScript(): string {
  const open = html.indexOf(OPEN);
  assert.ok(open >= 0, "vision-demo.html must contain an inline module script");
  const start = open + OPEN.length;
  const end = html.indexOf("</script>", start);
  assert.ok(end > start, "the inline module script must be closed");
  return html.slice(start, end);
}

/** The names the demo pulls out of the built browser bundle. */
function bundleImports(): string[] {
  const m = /import\s*\{([^}]*)\}\s*from\s*"\.\/dist\/vision-browser\.js"/.exec(
    moduleScript()
  );
  assert.ok(m, "the demo must import from ./dist/vision-browser.js");
  return m![1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

// The four VisionDetectionType values. Mirrored by hand because interop.ts
// exports the union as a TYPE — there is no runtime array to iterate — and a
// fifth type arriving must not render as an unlabelled grey box.
const DETECTION_TYPES = ["text", "ui_element", "face", "sensitive_candidate"];

test("every name the demo imports is a real export of src/index.ts", () => {
  const names = bundleImports();
  assert.ok(names.length > 0, "expected at least one imported name");
  for (const name of names) {
    assert.ok(
      name in (api as Record<string, unknown>),
      `vision-demo.html imports "${name}", which src/index.ts does not export`
    );
  }
});

test("the inline module script parses", () => {
  // Strip the bundle import (a module-only statement) and hand the rest to the
  // JS parser. A stray bracket fails here instead of on a blank page.
  const body = moduleScript().replace(
    /import\s*\{[^}]*\}\s*from\s*"\.\/dist\/vision-browser\.js";/,
    ""
  );
  assert.doesNotThrow(() => new Function(body), "the demo script must parse");
});

test("the demo runs the shipped pipeline and nothing of its own", () => {
  const body = moduleScript();
  // The four real entry points, in the order the page advertises them.
  for (const call of [
    "createDefaultPipeline(",
    ".perceive(",
    "summarizeScreen(",
    "toVisualContext(",
    "validateVisualContext(",
  ]) {
    assert.ok(body.includes(call), `the demo must call ${call}`);
  }
  // A second inference path would mean the page can disagree with the
  // benchmarks. The bundle may load these lazily; the DEMO may not import them.
  for (const forbidden of ["@huggingface/transformers", "tesseract.js", "@mediapipe/tasks-vision"]) {
    assert.ok(
      !new RegExp(`import[^;]*["']${forbidden.replace(/[/.]/g, "\\$&")}["']`).test(body),
      `the demo must not import ${forbidden} directly — the pipeline owns model loading`
    );
  }
  // Face detection must come from the shipped MediaPipe adapter, and the
  // small-head recovery pass from the shipped candidate derivation.
  assert.match(body, /createMediaPipeFaceDetector\(/);
  assert.match(body, /faceCandidatesFromDetections\(/);
  assert.match(body, /faceROI:\s*\{\s*candidates,\s*cropper: cropRegion\s*\}/);
});

test("the demo has no persistence path at all", () => {
  // The point is not that saving is discouraged — it is that the code to save
  // does not exist, so an exploratory screenshot, recognized text or face
  // geometry CANNOT become a repository artifact by accident.
  for (const hook of [
    "showSaveFilePicker",
    "msSaveBlob",
    "toDataURL",
    "toBlob",
    "localStorage",
    "sessionStorage",
    "indexedDB",
    "sendBeacon",
    "XMLHttpRequest",
    "WebSocket",
    "requestFileSystem",
  ]) {
    assert.ok(!html.includes(hook), `vision-demo.html must not reference ${hook}`);
  }
  assert.ok(!/\bdownload\s*=/.test(html), "no download attribute may exist");
  assert.ok(!/\.download\b/.test(html), "no anchor download assignment may exist");
  // One fetch, one target: the synthetic fixture the repository already ships.
  const fetches = [...html.matchAll(/fetch\(([^)]*)\)/g)].map((m) => m[1]!.trim());
  assert.deepEqual(fetches, ["path"], "the only fetch must be the bundled fixture");
  assert.match(moduleScript(), /const path = "\.\.\/tests\/test-image\.png";/);
  assert.ok(
    !/method:\s*["'](POST|PUT|PATCH)["']/i.test(html),
    "the demo must not send anything anywhere"
  );
});

test("the demo never calls its own numbers a benchmark", () => {
  assert.ok(
    !/official\s+benchmark/i.test(html),
    'vision-demo.html must never contain "official benchmark"'
  );
  assert.match(html, /not a benchmark/i, "the run panel must be labelled as not a benchmark");
  assert.match(html, /Current run/, 'the timing panel must be headed "Current run"');
  // Honest about the network: the image stays local, the WEIGHTS do not.
  assert.match(html, /downloads model weights/i);
  assert.ok(
    !/no network requests/i.test(html) && !/zero network requests/i.test(html),
    "the demo must not claim there are no network requests"
  );
  // Role 4 is the eye; Role 5 owns the verdict. The page must say so.
  assert.match(html, /Role 5/);
  assert.match(html, /detection type<\/i>, not a verdict/);
});

test("every VisionDetectionType has a colour and a CSS class", () => {
  for (const t of DETECTION_TYPES) {
    assert.ok(
      new RegExp(`\\b${t}: "#[0-9a-f]{6}"`).test(html),
      `TYPE_COLOR is missing an entry for ${t}`
    );
    assert.ok(html.includes(`.c-${t} `), `CSS is missing .c-${t}`);
    assert.ok(html.includes(`.bg-${t} `), `CSS is missing .bg-${t}`);
  }
});

// --------------------------------------------------------------------------
// The panels are bound to the REAL contract, in both directions.
//
// A stale demo does not crash: it renders an empty row forever, which reads as
// "the pipeline found nothing" rather than "this page is out of date". So every
// field the panels display is checked to exist on an object the shipped
// functions actually produced, and the demo source is checked to read it.
// --------------------------------------------------------------------------

const FRAME = { width: 800, height: 600 };
const DETECTIONS: VisionDetection[] = [
  { type: "text", bbox: [10, 10, 220, 24], confidence: 0.95, source: "ocr", text: "Account summary" },
  { type: "text", bbox: [10, 48, 90, 18], confidence: 0.91, source: "ocr", text: "Password" },
  { type: "text", bbox: [10, 90, 300, 18], confidence: 0.88, source: "ocr", text: "Sign in" },
  { type: "ui_element", bbox: [330, 42, 120, 32], confidence: 0.8, source: "vision" },
  { type: "face", bbox: [600, 20, 60, 60], confidence: 0.99, source: "vision" },
];
const screen = summarizeScreen(DETECTIONS, {
  frame: FRAME,
  // Supplied so pageTypeModel — an optional field the panel shows — is populated.
  vitPrior: { scores: { dashboard: 0.9 }, model: "test/vit", weight: 0.75 },
});
const context = toVisualContext(DETECTIONS, {
  frame: FRAME,
  screen,
  resolveElementId: () => "el_1", // populates the optional elementId the panel shows
});

test("the Screen state panel reads only fields ScreenState really has", () => {
  const body = moduleScript();
  for (const key of [
    "pageType", "pageTypeConfidence", "pageTypeSource", "pageTypeModel",
    "pageTypeScores", "summary", "wordCount", "headings", "interactiveElements",
    "counts", "facts",
  ]) {
    assert.ok(key in screen, `ScreenState no longer has "${key}" — the panel would render nothing`);
    assert.ok(body.includes(`s.${key}`), `the Screen state panel stopped reading s.${key}`);
  }
  for (const key of ["total", "text", "ui", "face", "sensitiveCandidate"]) {
    assert.ok(key in screen.counts, `ScreenState.counts no longer has "${key}"`);
    assert.ok(body.includes(`s.counts.${key}`), `the panel stopped reading s.counts.${key}`);
  }
  for (const key of [
    "hasTextInput", "hasPasswordField", "hasSubmitAction", "hasFaces", "hasTabularData",
  ]) {
    assert.ok(key in screen.facts, `ScreenFacts no longer has "${key}"`);
    assert.ok(body.includes(`f.${key}`), `the panel stopped reading f.${key}`);
  }
});

test("the Visual context panel reads only fields VisualContext really has", () => {
  const body = moduleScript();
  for (const key of [
    "frame", "pageType", "pageTypeConfidence", "pageTypeSource",
    "elements", "interactiveIds", "wordCount",
  ]) {
    assert.ok(key in context, `VisualContext no longer has "${key}"`);
    assert.ok(body.includes(`c.${key}`), `the Visual context panel stopped reading c.${key}`);
  }
  // `degraded` is absent on a healthy frame, so it cannot be checked with `in`.
  // A typed probe makes `npm run typecheck` the guard instead: the fields the
  // panel prints off each entry have to keep existing.
  const probe: NonNullable<typeof context.degraded> = [
    { stage: "ocr", reason: "timeout", message: "example", timeoutMs: 1 },
  ];
  assert.equal(probe[0]!.stage, "ocr");
  for (const key of ["stage", "reason", "message", "timeoutMs"]) {
    assert.ok(body.includes(`d.${key}`), `the degraded list stopped reading d.${key}`);
  }
});

test("the detection list and overlay read only fields VisualElement really has", () => {
  const body = moduleScript();
  const el = context.elements[0]!;
  for (const key of ["id", "type", "role", "bbox", "confidence", "source", "text", "elementId"]) {
    assert.ok(key in el, `VisualElement no longer has "${key}"`);
    assert.ok(body.includes(`e.${key}`), `the detection list stopped reading e.${key}`);
  }
  // The overlay addresses boxes by the v_N id and by nothing else — never a
  // CSS selector, and never a positional index the two views could disagree on.
  assert.match(body, /data-id="' \+ e\.id \+ '"/);
  assert.match(body, /byId\.get\(/);
  assert.ok(
    !/querySelector\((["'`])[^"'`]*(#shot|\.plate)/.test(body),
    "the overlay must not address the image by selector geometry"
  );
  // Every element the pipeline produced is drawn: 1:1 with detections.
  assert.equal(context.elements.length, DETECTIONS.length);
});

test("the demo's import map matches the harness that is known to load", () => {
  // Same bundle, same lazy dynamic imports. If verification.html gains a bare
  // specifier and the demo does not, the demo throws at model load — in the
  // browser, where no Node test runs.
  const keysOf = (source: string): string[] => {
    const m = /<script type="importmap">([\s\S]*?)<\/script>/.exec(source);
    assert.ok(m, "expected an import map");
    return Object.keys(JSON.parse(m![1]!).imports).sort();
  };
  const harness = readFileSync(
    fileURLToPath(new URL("../benchmarks/verification.html", import.meta.url)),
    "utf8"
  );
  assert.deepEqual(keysOf(html), keysOf(harness));
});

test("the local server still points at the demo", () => {
  // The demo is only reachable over serve.mjs (it fetches ../tests/), so the
  // link on the synthesized index is part of the feature, not decoration.
  const serve = readFileSync(
    fileURLToPath(new URL("../benchmarks/serve.mjs", import.meta.url)),
    "utf8"
  );
  assert.match(serve, /\/benchmarks\/vision-demo\.html/);
  assert.match(serve, /server\.listen\(PORT, "127\.0\.0\.1"/);
  // And the bind address stays local: no auth exists on this server. The file's
  // own comment names 0.0.0.0 as the thing not to do, so only a quoted literal
  // (i.e. an actual bind) counts as a regression.
  assert.ok(
    !/["']0\.0\.0\.0["']/.test(serve),
    "serve.mjs must not bind 0.0.0.0"
  );
});

