/**
 * Static guards on benchmarks/verification.html — the page that produces every
 * browser cell in benchmarks/results/.
 *
 * WHY THIS FILE EXISTS. That harness is ~1,000 lines of inline module script, and
 * it is the only thing that can close R4/R7/R14: no Node test can prove MediaPipe
 * loaded in Firefox. But nothing compiled it. A typo'd import name or a stray
 * bracket does not fail a build — it throws once at module evaluation, the page
 * renders blank, and the operator concludes the tooling is broken rather than that
 * one identifier is wrong. These checks are cheap, need no browser, and fail on
 * exactly that class of mistake.
 *
 * They are deliberately structural: no DOM, no network, no bundle. The harness
 * imports from ./dist/vision-browser.js, which esbuild builds from
 * benchmarks/browser/entry.ts = `export * from src/index.js` plus the `verify` and
 * `bench` namespaces — so the export surface is checkable directly against src/.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as api from "../src/index.js";

const HARNESS = fileURLToPath(
  new URL("../benchmarks/verification.html", import.meta.url)
);
const html = readFileSync(HARNESS, "utf8");

/** The inline `<script type="module">` body, i.e. everything the browser runs. */
function moduleScript(): string {
  const open = html.indexOf('<script type="module">');
  assert.ok(open >= 0, "verification.html must contain an inline module script");
  const start = open + '<script type="module">'.length;
  const end = html.indexOf("</script>", start);
  assert.ok(end > start, "the inline module script must be closed");
  return html.slice(start, end);
}

/** The named imports the harness pulls out of the built bundle. */
function bundleImports(): string[] {
  const m = /import\s*\{([^}]*)\}\s*from\s*"\.\/dist\/vision-browser\.js"/.exec(
    moduleScript()
  );
  assert.ok(m, "the harness must import from ./dist/vision-browser.js");
  return m![1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

test("every name the harness imports is really exported by the bundle", () => {
  // entry.ts re-exports src/index.js plus two namespaces; anything else has to be
  // a real public export. A name that is not is a blank page at runtime.
  const namespaces = new Set(["verify", "bench"]);
  const missing = bundleImports().filter(
    (name) => !namespaces.has(name) && !(name in api)
  );
  assert.deepEqual(
    missing,
    [],
    `verification.html imports names the bundle does not export: ${missing.join(", ")}`
  );
});

test("the harness's inline module script parses", () => {
  // Strip the one module-only construct (the bundle import) and parse the rest.
  // `new Function` compiles without executing, so no DOM is touched.
  const body = moduleScript().replace(
    /import\s*\{[^}]*\}\s*from\s*"\.\/dist\/vision-browser\.js";/,
    ""
  );
  assert.ok(!/^\s*(import|export)\s/m.test(body), "no other module syntax to strip");
  // Throws SyntaxError with a line number if the harness is malformed.
  new Function(body);
});

test("the harness still runs the face crop pass, through the shipped pipeline", () => {
  // The measured fact this wiring exists for: a full-frame BlazeFace pass reports
  // count 0 on a frame where the object detectors find the same person at 0.995+,
  // because the head is a few pixels across once 1920x1080 is resized to ~128x128.
  // If a future edit drops any of these, the browser evidence silently reverts to a
  // full-frame-only count and `face.count: 0` goes back to being ambiguous. That is
  // a regression a reviewer cannot see in a screenshot, so it is asserted here.
  const s = moduleScript();
  // The production path, not a re-implementation: this page must verify src/.
  assert.match(s, /new VisionPipeline\(\{\s*faceDetector: mp\.detector\s*\}\)/);
  assert.match(s, /faceCandidatesFromDetections\(/);
  assert.match(s, /faceROI:\s*\{\s*candidates,\s*cropper: cropRegion\s*\}/);
  // The crop itself, at the requested magnification.
  assert.match(s, /function cropRegion\(/);
  assert.match(s, /drawImage\(input, x, y, w, h, 0, 0, out\.width, out\.height\)/);
  // And the numbers that make the count legible rather than caveated.
  for (const field of [
    "faceRoiRecovered",
    "faceRoiScale",
    "faceRoiPlan",
    "faceRoiSkippedReason",
  ]) {
    assert.match(s, new RegExp(`res\\.${field}`), `${field} must reach evidence`);
  }
});

test("candidate head regions are never placed on the serialized evidence object", () => {
  // `evidence` is what buildVerificationReport reads and the operator downloads.
  // The candidates are head rectangles on the operator's own image, so they live in
  // a module-scoped variable; the crop pass consumes them and only counts survive.
  const s = moduleScript();
  assert.match(s, /^\s*let faceCandidateCache = null;/m);
  assert.ok(
    !/evidence\.\w*[Cc]andidate/.test(s),
    "candidate geometry must not be assigned onto `evidence`"
  );
  assert.ok(
    !/faceCandidateCache\s*=\s*[^;]*evidence/.test(s),
    "the cache must not be aliased through `evidence`"
  );
  // Swapping the image must invalidate them: a head region from the previous
  // image would crop a rectangle of this one that no detector ever proposed.
  assert.match(s, /faceCandidateCache = null;\s*$/m);
});
