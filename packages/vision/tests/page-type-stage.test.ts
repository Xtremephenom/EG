/**
 * The ViT page-type stage inside perceive(), plus the browser-cleanliness guard.
 *
 * The classifier is stubbed here (a fake PageTypeClassifier), because what needs
 * testing is the *wiring*: that the stage is optional, that it is timed, that it
 * runs concurrently rather than serially, and above all that a classifier
 * failure degrades to the OCR heuristic instead of taking perceive() down. Real
 * inference is exercised by benchmarks/vit-eval.ts against real images.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, extname } from "node:path";
import { fileURLToPath } from "node:url";
import { VisionPipeline } from "../src/perception.js";
import type { Recognizer } from "../src/ocr.js";
import type { PageTypeClassifier, PageTypeClassification } from "../src/vit-classifier.js";
import { VIT_PAGE_TYPES } from "../src/vit-classifier.js";
import type { PageType } from "../src/screen-state.js";

const SRC_DIR = fileURLToPath(new URL("../src", import.meta.url));

const recognizerWith = (text: string): Recognizer =>
  async () => ({ lines: [{ text, confidence: 0.9, bbox: [10, 10, 80, 20], words: [] }] });

/** A classifier that answers instantly with a fixed verdict. */
function fakeClassifier(
  pageType: Exclude<PageType, "unknown">,
  confidence = 0.95,
  topSimilarity = 0.3,
  opts: { delayMs?: number; fail?: boolean } = {}
): PageTypeClassifier {
  const scores: Record<string, number> = {};
  const similarities: Record<string, number> = {};
  for (const t of VIT_PAGE_TYPES) {
    scores[t] = t === pageType ? confidence : (1 - confidence) / (VIT_PAGE_TYPES.length - 1);
    similarities[t] = t === pageType ? topSimilarity : topSimilarity * 0.5;
  }
  return {
    model: "test/fake",
    backend: "cpu",
    dtype: "fp32",
    async classify(): Promise<PageTypeClassification> {
      if (opts.delayMs) await new Promise((r) => setTimeout(r, opts.delayMs));
      if (opts.fail) throw new Error("model exploded");
      return {
        pageType,
        confidence,
        scores: scores as PageTypeClassification["scores"],
        similarities: similarities as PageTypeClassification["similarities"],
        model: "test/fake",
        backend: "cpu",
        dtype: "fp32",
        latencyMs: opts.delayMs ?? 1,
      };
    },
    async dispose() {},
  } as PageTypeClassifier;
}

// --- the stage -------------------------------------------------------------

test("with no classifier configured there is no prior and vitMs is 0", async () => {
  const p = new VisionPipeline({ recognizer: recognizerWith("hello") });
  const res = await p.perceive("screen.png");
  assert.equal(res.pageTypePrior, undefined);
  assert.equal(res.pageTypeClassification, undefined);
  assert.equal(res.timings.vitMs, 0);
});

test("a configured classifier contributes a prior and a timing", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hello"),
    pageTypeClassifier: fakeClassifier("dashboard"),
  });
  const res = await p.perceive("screen.png");
  assert.equal(res.pageTypePrior?.scores.dashboard, 0.95);
  assert.equal(res.pageTypeClassification?.pageType, "dashboard");
  assert.equal(res.pageTypeClassification?.model, "test/fake");
  assert.ok(res.timings.vitMs >= 0);
});

test("pageType: false skips the stage even when a classifier is configured", async () => {
  let called = 0;
  const cls = fakeClassifier("dashboard");
  const spy: PageTypeClassifier = { ...cls, classify: (i) => (called++, cls.classify(i)) };
  const p = new VisionPipeline({ recognizer: recognizerWith("hi"), pageTypeClassifier: spy });

  const off = await p.perceive("screen.png", { pageType: false });
  assert.equal(called, 0);
  assert.equal(off.pageTypePrior, undefined);
  assert.equal(off.timings.vitMs, 0);

  await p.perceive("screen.png");
  assert.equal(called, 1, "the stage should be on by default");
});

test("the prior carries the configured fusion weight through to the caller", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hi"),
    pageTypeClassifier: fakeClassifier("table"),
  });
  const res = await p.perceive("screen.png", { pageTypeWeight: 0.25 });
  assert.equal(res.pageTypePrior?.weight, 0.25);
});

test("the abstain gate is enforced inside perceive, not just in the harness", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hi"),
    // Low similarity: the classifier has an opinion but nothing on screen
    // actually resembles a prompt.
    pageTypeClassifier: fakeClassifier("table", 0.4, 0.15),
  });
  const res = await p.perceive("screen.png");
  assert.deepEqual(res.pageTypePrior?.scores, {}, "a weak match must abstain");
  assert.equal(
    res.pageTypeClassification?.pageType,
    "table",
    "the raw classification is still reported for diagnostics"
  );
});

test("a per-call similarity floor can loosen or tighten the gate", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hi"),
    pageTypeClassifier: fakeClassifier("table", 0.4, 0.15),
  });
  const loose = await p.perceive("screen.png", { pageTypeMinSimilarity: 0.1 });
  assert.equal(loose.pageTypePrior?.scores.table, 0.4);
  const tight = await p.perceive("screen.png", { pageTypeMinSimilarity: 0.9 });
  assert.deepEqual(tight.pageTypePrior?.scores, {});
});

test("a classifier failure never fails perceive — detections still come back", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hello world"),
    pageTypeClassifier: fakeClassifier("table", 0.9, 0.3, { fail: true }),
  });
  const res = await p.perceive("screen.png");
  assert.equal(res.detections.length, 1);
  assert.equal(res.pageTypePrior, undefined, "no prior on failure");
  assert.ok(res.timings.vitMs >= 0);
});

test("the ViT runs concurrently with OCR rather than after it", async () => {
  // Both stages sleep 60ms. Serial would be >=120ms; concurrent stays near 60ms.
  const slowRecognizer: Recognizer = async () => {
    await new Promise((r) => setTimeout(r, 60));
    return { lines: [{ text: "hi", confidence: 0.9, bbox: [0, 0, 10, 10], words: [] }] };
  };
  const p = new VisionPipeline({
    recognizer: slowRecognizer,
    pageTypeClassifier: fakeClassifier("grid", 0.9, 0.3, { delayMs: 60 }),
  });
  const res = await p.perceive("screen.png");
  assert.ok(
    res.timings.totalMs < 110,
    `totalMs ${res.timings.totalMs} suggests the stages ran serially`
  );
});

test("timings expose every stage separately so metric 5 can be attributed", async () => {
  const p = new VisionPipeline({
    recognizer: recognizerWith("hi"),
    pageTypeClassifier: fakeClassifier("article"),
  });
  const { timings } = await p.perceive("screen.png");
  for (const k of ["visionMs", "ocrMs", "faceMs", "vitMs", "totalMs"] as const) {
    assert.equal(typeof timings[k], "number", `${k} missing`);
    assert.ok(timings[k] >= 0, `${k} negative`);
  }
});

// --- browser-cleanliness guard --------------------------------------------

function tsFilesUnder(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) out.push(...tsFilesUnder(full));
    else if (extname(entry) === ".ts") out.push(full);
  }
  return out;
}

/**
 * Strip comments before scanning for imports. Several modules explain in prose
 * why they avoid `node:` builtins, and a guard that flagged its own rationale
 * would be useless.
 */
function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");
}

/** Real import/require statements only: line-anchored, comments removed. */
function importedModules(src: string): string[] {
  const code = stripComments(src);
  const out: string[] = [];
  const patterns = [
    /^\s*(?:import|export)\b[^;\n]*?\bfrom\s+["']([^"']+)["']/gm,
    /^\s*import\s+["']([^"']+)["']/gm,
    /\brequire\(\s*["']([^"']+)["']\s*\)/g,
    /\bimport\(\s*["']([^"']+)["']\s*\)/g,
  ];
  for (const re of patterns) {
    for (const m of code.matchAll(re)) out.push(m[1]);
  }
  return out;
}

test("no file in src/ imports a node: builtin", () => {
  // Role 2 bundles src/ into a browser extension. A single `node:` import means
  // they need an alias or a shim, which is our problem to avoid, not theirs to
  // discover. src/clock.ts exists precisely so this stays true.
  const offenders: string[] = [];
  for (const file of tsFilesUnder(SRC_DIR)) {
    const bad = importedModules(readFileSync(file, "utf8")).filter((m) =>
      m.startsWith("node:")
    );
    if (bad.length) offenders.push(`${file.slice(SRC_DIR.length + 1)} -> ${bad.join(", ")}`);
  }
  assert.deepEqual(offenders, [], `node: imports found in src/: ${offenders.join("; ")}`);
});

test("no file in src/ imports a bare node builtin either", () => {
  // The prefix-less spellings ("fs", "path") are just as fatal to a browser
  // bundle as "node:fs", and easier to write by accident.
  const BUILTINS = new Set([
    "fs", "path", "os", "url", "crypto", "http", "https", "zlib", "stream",
    "child_process", "worker_threads", "perf_hooks", "util", "buffer", "process",
  ]);
  const offenders: string[] = [];
  for (const file of tsFilesUnder(SRC_DIR)) {
    const bad = importedModules(readFileSync(file, "utf8")).filter((m) => BUILTINS.has(m));
    if (bad.length) offenders.push(`${file.slice(SRC_DIR.length + 1)} -> ${bad.join(", ")}`);
  }
  assert.deepEqual(offenders, [], `bare builtin imports in src/: ${offenders.join("; ")}`);
});

test("no file in src/ imports from benchmarks/", () => {
  // Dev tooling must not become a shipped dependency.
  const offenders: string[] = [];
  for (const file of tsFilesUnder(SRC_DIR)) {
    const bad = importedModules(readFileSync(file, "utf8")).filter((m) =>
      m.includes("benchmarks/")
    );
    if (bad.length) offenders.push(file.slice(SRC_DIR.length + 1));
  }
  assert.deepEqual(offenders, [], `benchmarks/ imports in src/: ${offenders.join(", ")}`);
});

test("the guard actually detects a node: import when one is present", () => {
  // A guard that cannot fail is not a guard. This pins the detector itself.
  assert.deepEqual(importedModules(`import { x } from "node:fs";`), ["node:fs"]);
  assert.deepEqual(importedModules(`const p = require("node:path");`), ["node:path"]);
  assert.deepEqual(importedModules(`await import("node:os");`), ["node:os"]);
  assert.deepEqual(importedModules(`/* import x from "node:fs" */`), []);
  assert.deepEqual(importedModules(`// import x from "node:fs"`), []);
  assert.deepEqual(importedModules(` * ... from "node:perf_hooks" in prose`), []);
});
