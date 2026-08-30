/**
 * Unit tests for the pure verification logic (benchmarks/browser/verify-core.ts).
 *
 * These lock the HONESTY CONTRACT the browser tools rely on:
 *  - detection serialization mirrors the real VisionDetection[] (Tool 1);
 *  - the sweep knee is the cheapest resolution at (near-)best accuracy;
 *  - the browser matrix never lets Chrome imply Firefox, or WebGPU imply WASM;
 *  - the requirement matrix is PASS only with real evidence, and the final
 *    status is a conservative roll-up (never optimistic).
 *
 * Runs under `npm test` (tsx --test). No DOM, no network, no model.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import type { VisionDetection } from "../../shared/interop.js";
import {
  summarizeDetections,
  validateDetections,
  buildRunHistoryEntry,
  computeKnee,
  detectBrowser,
  deriveBrowserMatrix,
  buildRequirementMatrix,
  computeFinalStatus,
  buildVerificationReport,
  buildCellArtifacts,
  compareWorkloads,
  sameWorkload,
  describeWorkload,
  workloadLabel,
  persistableImage,
  isSupersededFixture,
  DEFAULT_FIXTURE,
  readSavedBrowserCells,
  readModelCandidates,
  formatModelCandidate,
  modelSweepFinding,
  detectorFindings,
  detectorAgreement,
  candidateResolutions,
  summarizeSimilarity,
  summarizeOcrPages,
  NEXT_STEPS,
  nextStepsFor,
  HOLDOUT_MIN_PAGES,
  buildImageAudit,
  isImagePath,
  isAllowlistedImage,
  matchesImageGlob,
  ALLOWED_COMMITTED_IMAGES,
  IMAGE_EXTENSIONS,
  normalizeEol,
  dominantEol,
  withEolOf,
  type VerificationEvidence,
  type RequirementRow,
  type ReqStatus,
  type ArtifactRef,
  type ImageAudit,
  type LiveVitEvidence,
  type VitAblationArtifact,
  type GeneralizationArtifact,
  type BrowserCellArtifact,
  type RoiBenchArtifact,
  type NodeBenchArtifact,
  type BrowserMatrixRow,
} from "../benchmarks/browser/verify-core.js";

// --- fixtures --------------------------------------------------------------

const DETS: VisionDetection[] = [
  { type: "text", bbox: [10, 20, 100, 16], confidence: 0.96, source: "ocr", text: "Username", spans: [{ text: "Username", bbox: [10, 20, 100, 16] }] },
  { type: "text", bbox: [10, 60, 80, 16], confidence: 0.9, source: "ocr", text: "Password" },
  { type: "ui_element", bbox: [10, 100, 120, 30], confidence: 0.5, source: "vision" },
  { type: "face", bbox: [200, 40, 48, 48], confidence: 0.8, source: "vision" },
];

function ref<T>(data: T): ArtifactRef<T> {
  return { path: "benchmarks/results/x.json", exists: true, mtimeMs: 1, data };
}

/**
 * An artifact that has not been produced yet, in the shape `evidence:collect`
 * actually writes it: the KEY is always present, with `exists: false`.
 *
 * This distinction is load-bearing. `undefined` and `{exists:false}` behave
 * differently under `??`, so a matrix row that reads two artifacts with
 * nullish-coalescing looks correct against a fixture that omits the key and
 * still misreports against the real manifest.
 */
function missing<T>(name: string): ArtifactRef<T> {
  return {
    path: `benchmarks/results/${name}.json`,
    exists: false,
    mtimeMs: null,
    data: null,
    error: "file not found",
  };
}

const FULL_ARTIFACTS: NonNullable<VerificationEvidence["artifacts"]> = {
  contextEval: ref({
    pages: 6,
    pageTypeAccuracy: 1,
    meanFactAccuracy: 0.9667,
    meanInteractiveRecall: 0.8889,
    meanKeyTextRecall: 0.9246,
    metric1Score: 0.9544,
  }),
  ocrEval: ref({ overall: { precision: 1, recall: 0.9592, f1: 0.9792 }, meanCER: 0.1576 }),
  sweep: ref({
    points: [
      { scale: 0.5, metric1Score: 0.7762, latencyMsMedian: 50.2, peakHeapMB: 12.7 },
      { scale: 0.75, metric1Score: 0.9544, latencyMsMedian: 62.47, peakHeapMB: 12.5 },
      { scale: 1, metric1Score: 0.9544, latencyMsMedian: 81.97, peakHeapMB: 13.3 },
      { scale: 1.5, metric1Score: 0.9544, latencyMsMedian: 123.39, peakHeapMB: 12 },
    ],
  }),
  nodeBench: ref({
    model: "Xenova/yolos-tiny",
    backend: "cpu",
    modelSizeMB: 25,
    resource: { heapMB: 34, peakHeapMB: 41.7, cpuPercent: 482.2, gpuMemMB: null },
  }),
  /**
   * A repository whose images are all accounted for. Part of FULL_ARTIFACTS
   * because "everything measured" has to include the image inventory: without it
   * R12 is an unchecked claim, and the whole point of the audit is that unchecked
   * is not a pass.
   */
  imageAudit: {
    source: "git",
    allowlist: ALLOWED_COMMITTED_IMAGES,
    trackedCount: 7,
    historyCount: 7,
    findings: [],
  },
};

const NODE_RUNTIME = { browser: "node", webgpuPresent: false };

/**
 * benchmarks/results/vit-ablation.json, trimmed to the fields the matrix reads.
 * The numbers are the measured ones; `ocrBlindHeuristic: 0` / `ocrBlindVit: 1`
 * is the pair R14 exists to check, so it is reproduced exactly.
 */
const VIT_ABLATION: VitAblationArtifact = {
  model: "Xenova/mobileclip_s0",
  backend: "cpu",
  dtype: "fp32",
  runtime: "node v24.18.0 win32/x64",
  modelLoadMs: 414,
  pageCount: 6,
  config: { fusionWeight: 0.75, minSimilarity: 0.2, minConfidence: 0.35 },
  latency: { perImageMedianMs: 37 },
  textBank: { model: "Xenova/mobileclip_s0", prompts: 21, dim: 512 },
  conditions: {
    heuristic: { pages: 6, pageTypeAccuracy: 1, metric1Score: 0.9544 },
    vit: { pages: 6, pageTypeAccuracy: 1, metric1Score: 0.9544 },
    fused: { pages: 6, pageTypeAccuracy: 1, metric1Score: 0.9544 },
  },
  pageTypeAccuracy: { heuristic: 1, vit: 1, fused: 1, ocrBlindHeuristic: 0, ocrBlindVit: 1 },
};

/** benchmarks/results/stress-eval.json — authored by us, hence the weaker claim. */
const STRESS: GeneralizationArtifact = {
  provenance: "adversarial-synthetic",
  model: "Xenova/mobileclip_s0",
  runtime: "node v24.18.0 win32/x64",
  pageCount: 7,
  abstainedCount: 1,
  config: { fusionWeight: 0.75, minSimilarity: 0.2, minConfidence: 0.35 },
  conditions: {
    heuristic: { pageTypeAccuracy: 0.1429, metric1Score: 0.5795 },
    vit: { pageTypeAccuracy: 1, metric1Score: 0.8795 },
    fused: { pageTypeAccuracy: 1, metric1Score: 0.8795 },
  },
  pageTypeAccuracy: { heuristic: 0.1429, vitRaw: 0.8571, vit: 1, fused: 1 },
};

/** A live in-browser ViT run: accepted by the gate, WebGPU, fp16. */
const LIVE_VIT: LiveVitEvidence = {
  ran: true,
  model: "Xenova/mobileclip_s0",
  backend: "webgpu",
  backendRequested: "auto",
  dtype: "fp16",
  modelLoadMs: 900,
  firstInferenceMs: 120,
  warm: { averageMs: 22, medianMs: 21, p95Ms: 30, count: 5 },
  pageType: "login",
  rawPageType: "login",
  confidence: 0.9985,
  topSimilarity: 0.3244,
  abstained: false,
  minSimilarity: 0.2,
  fusionWeight: 0.75,
  ocrBlindPageType: "login",
  ranAt: "2026-08-28T00:00:00.000Z",
};

// --- summarizeDetections ---------------------------------------------------

test("summarizeDetections mirrors the merged VisionDetection[]", () => {
  const s = summarizeDetections(DETS);
  assert.equal(s.total, 4);
  assert.equal(s.countsByType.text, 2);
  assert.equal(s.countsByType.ui_element, 1);
  assert.equal(s.countsByType.face, 1);
  assert.equal(s.countsBySource.ocr, 2);
  assert.equal(s.countsBySource.vision, 2);
  assert.equal(s.withText, 2);
  assert.equal(s.withSpans, 1);
  assert.equal(s.rows[0].bboxLabel, "x=10 y=20 w=100 h=16");
  assert.equal(s.rows[0].text, "Username");
  assert.equal(s.rows[2].text, null); // ui_element has no text
  assert.ok(s.confidence && s.confidence.max === 0.96 && s.confidence.min === 0.5);
});

test("summarizeDetections handles the empty case without inventing data", () => {
  const s = summarizeDetections([]);
  assert.equal(s.total, 0);
  assert.equal(s.confidence, null);
  assert.deepEqual(s.rows, []);
});

// --- validateDetections (Tool 1 section I) ---------------------------------

test("validateDetections passes a clean VisionDetection[] against the interop contract", () => {
  const v = validateDetections(DETS);
  assert.equal(v.total, 4);
  assert.equal(v.schemaOk, true);
  assert.equal(v.malformedBBox, 0);
  assert.equal(v.degenerateBBox, 0);
  assert.equal(v.invalidConfidence, 0);
  assert.equal(v.invalidType, 0);
  assert.equal(v.invalidSource, 0);
  assert.deepEqual(v.issues, []);
});

test("validateDetections counts malformed bbox / bad confidence / bad type / bad source and fails the schema", () => {
  const bad = [
    { type: "text", bbox: [1, 2, 3], confidence: 0.5, source: "ocr" }, // 3-element bbox
    { type: "text", bbox: [0, 0, 10, 10], confidence: 1.5, source: "ocr" }, // conf > 1
    { type: "banana", bbox: [0, 0, 10, 10], confidence: 0.5, source: "ocr" }, // bad type
    { type: "text", bbox: [0, 0, 10, 10], confidence: 0.5, source: "telepathy" }, // bad source
  ] as unknown as VisionDetection[];
  const v = validateDetections(bad);
  assert.equal(v.total, 4);
  assert.equal(v.schemaOk, false);
  assert.equal(v.malformedBBox, 1);
  assert.equal(v.invalidConfidence, 1);
  assert.equal(v.invalidType, 1);
  assert.equal(v.invalidSource, 1);
  assert.equal(v.issues.length, 4);
});

test("validateDetections reports a zero-area bbox as degenerate but keeps the schema OK (matches geometry.ts)", () => {
  const dets = [
    { type: "text", bbox: [10, 10, 0, 16], confidence: 0.9, source: "ocr" },
  ] as VisionDetection[];
  const v = validateDetections(dets);
  assert.equal(v.degenerateBBox, 1);
  assert.equal(v.malformedBBox, 0);
  assert.equal(v.schemaOk, true); // zero-area is structurally valid, only surfaced
});

// --- buildRunHistoryEntry (Tool 1 section J) -------------------------------

test("buildRunHistoryEntry records metadata only — no pixels — and rounds total time", () => {
  const entry = buildRunHistoryEntry({
    timestamp: "2026-08-26T00:00:00.000Z",
    imageName: "login.png",
    imageWidth: 800,
    imageHeight: 600,
    backend: "webgpu",
    options: { vision: true, ocr: true, faces: false },
    detectionCount: 29,
    totalMs: 355.6789,
  });
  assert.equal(entry.timestamp, "2026-08-26T00:00:00.000Z");
  assert.equal(entry.imageName, "login.png");
  assert.equal(entry.imageWidth, 800);
  assert.equal(entry.backend, "webgpu");
  assert.deepEqual(entry.options, { vision: true, ocr: true, faces: false });
  assert.equal(entry.detectionCount, 29);
  assert.equal(entry.totalMs, 355.68); // rounded to 2dp
  // no raw image data smuggled into the record
  assert.ok(!Object.prototype.hasOwnProperty.call(entry, "image"));
  assert.ok(!Object.prototype.hasOwnProperty.call(entry, "dataUrl"));
});

test("buildRunHistoryEntry tolerates a missing/unnamed image without inventing data", () => {
  const entry = buildRunHistoryEntry({
    timestamp: "2026-08-26T00:00:00.000Z",
    options: { vision: true, ocr: false, faces: false },
    detectionCount: 0,
    totalMs: 12,
  });
  assert.equal(entry.imageName, null);
  assert.equal(entry.imageWidth, null);
  assert.equal(entry.imageHeight, null);
  assert.equal(entry.backend, null);
  assert.equal(entry.detectionCount, 0);
});

// --- computeKnee -----------------------------------------------------------

test("computeKnee picks the cheapest resolution at (near-)best accuracy", () => {
  const knee = computeKnee(FULL_ARTIFACTS.sweep!.data!.points);
  assert.ok(knee);
  assert.equal(knee!.scale, 0.75); // 0.75x reaches 0.9544, same as 1x/1.5x but cheaper
});

test("computeKnee returns null for an empty sweep", () => {
  assert.equal(computeKnee([]), null);
});

// --- detectBrowser ---------------------------------------------------------

test("detectBrowser classifies UA strings", () => {
  assert.equal(detectBrowser("Mozilla/5.0 ... Chrome/120 Safari/537"), "chrome");
  assert.equal(detectBrowser("Mozilla/5.0 ... Firefox/121"), "firefox");
  assert.equal(detectBrowser("Mozilla/5.0 ... Chrome/120 Edg/120"), "edge");
  assert.equal(detectBrowser("Mozilla/5.0 ... Version/17 Safari/605"), "safari");
  assert.equal(detectBrowser(""), "unknown");
});

test("detectBrowser does not hand out the Chrome label to embedded Chromium", () => {
  // An Electron shell reports Chrome/<version> AND Safari/537 in its UA, so the
  // obvious check calls it Chrome and the matrix claims a browser nobody opened.
  const electron =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) " +
    "Claude/1.37937.3 Chrome/148.0.7778.280 Electron/42.10.0 Safari/537.36 MSIX";
  assert.equal(detectBrowser(electron), "chromium-embedded");
  assert.equal(
    detectBrowser("Mozilla/5.0 (Linux; Android 14; wv) AppleWebKit/537.36 Chrome/120 Safari/537"),
    "chromium-embedded"
  );
  // Real Chrome is unaffected.
  assert.equal(
    detectBrowser("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/148 Safari/537.36"),
    "chrome"
  );
});

// --- deriveBrowserMatrix ---------------------------------------------------

test("browser matrix is all NOT_VERIFIED without evidence", () => {
  const m = deriveBrowserMatrix({ runtime: NODE_RUNTIME });
  assert.equal(m.length, 4);
  assert.ok(m.every((c) => c.status === "NOT_VERIFIED" && c.provenance === "manual-pending"));
});

test("a live Chrome+WebGPU run fills ONLY that cell (no Chrome→Firefox, no WebGPU→WASM leakage)", () => {
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    vision: { ran: true, backend: "webgpu", warm: { averageMs: 720, medianMs: 700, p95Ms: 800, count: 5 }, detectionCount: 3 },
  });
  const cell = (b: string, be: string) => m.find((c) => c.browser === b && c.backend === be)!;
  assert.equal(cell("chrome", "webgpu").status, "PASS");
  assert.equal(cell("chrome", "webgpu").provenance, "live-session");
  assert.equal(cell("chrome", "wasm").status, "NOT_VERIFIED"); // WebGPU does not prove WASM
  assert.equal(cell("firefox", "webgpu").status, "NOT_VERIFIED"); // Chrome does not prove Firefox
  assert.equal(cell("firefox", "wasm").status, "NOT_VERIFIED");
});

test("accumulated live runs prove multiple cells in one session without cross-cell leakage", () => {
  // One session: Chrome WebGPU first, then Chrome WASM. `vision` holds only the
  // latest run (WASM), but `liveVisionRuns` accumulates both so the earlier
  // WebGPU cell is not erased when the WASM run overwrites `vision`.
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    vision: { ran: true, backend: "wasm", warm: { averageMs: 6100, medianMs: 6100, p95Ms: 6200, count: 5 }, detectionCount: 1 },
    liveVisionRuns: [
      { browser: "chrome", backend: "webgpu", medianMs: 540, detectionCount: 1, ranAt: "2026-08-26T00:00:00.000Z" },
      { browser: "chrome", backend: "wasm", medianMs: 6100, detectionCount: 1, ranAt: "2026-08-26T00:01:00.000Z" },
    ],
  });
  const cell = (b: string, be: string) => m.find((c) => c.browser === b && c.backend === be)!;
  assert.equal(cell("chrome", "webgpu").status, "PASS"); // earlier run not erased by the later one
  assert.equal(cell("chrome", "webgpu").provenance, "live-session");
  assert.equal(cell("chrome", "wasm").status, "PASS");
  assert.equal(cell("chrome", "wasm").provenance, "live-session");
  // Two Chrome cells filled still never implies anything about Firefox.
  assert.equal(cell("firefox", "webgpu").status, "NOT_VERIFIED");
  assert.equal(cell("firefox", "wasm").status, "NOT_VERIFIED");
});

test("one physical run is never reported twice, even though it lands in two places", () => {
  // The real evidence shape: the harness records the latest run in `vision` /
  // `pageTypeVit` AND appends it to the accumulator. Both entries describe the
  // SAME measurement with slightly different strings, so a text-equality dedupe
  // lets it through and the cell reads like two independent runs. It must not.
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    vision: {
      ran: true, backend: "webgpu", model: "Xenova/detr-resnet-50",
      warm: { averageMs: 560, medianMs: 540.3999999910593, p95Ms: 600, count: 5 },
      detectionCount: 1, ranAt: "2026-08-28T12:00:00.000Z",
    },
    liveVisionRuns: [
      { browser: "chrome", backend: "webgpu", model: "Xenova/detr-resnet-50", medianMs: 540.3999999910593, detectionCount: 1, ranAt: "2026-08-28T12:00:00.000Z" },
    ],
    pageTypeVit: { ...LIVE_VIT, warm: { averageMs: 22, medianMs: 54.3999999910593, p95Ms: 30, count: 5 }, ranAt: "2026-08-28T12:02:20.894Z" },
    liveVitRuns: [
      { browser: "chrome", backend: "webgpu", model: "Xenova/mobileclip_s0", medianMs: 54.3999999910593, pageType: "login", ranAt: "2026-08-28T12:02:20.894Z" },
    ],
  });
  const d = m.find((c) => c.browser === "chrome" && c.backend === "webgpu")!.detail;
  assert.equal(d.match(/live ViT/g)?.length, 1, `ViT counted twice: ${d}`);
  assert.equal(d.match(/live detector/g)?.length, 1, `detector counted twice: ${d}`);
  // The surviving string is the richer one — the dtype is the whole reason to
  // prefer the latest-run entry over the accumulator entry.
  assert.match(d, /live ViT \(Xenova\/mobileclip_s0 fp16\)/);
  // performance.now() deltas are floats; the matrix is read by humans.
  assert.match(d, /warm median 54\.4ms/);
  assert.match(d, /warm median 540\.4ms/);
  assert.ok(!/54\.3999/.test(d), `raw float leaked into the matrix: ${d}`);
});

test("an embedded-Chromium run reports PARTIAL on the Chrome row and never PASS", () => {
  // This is the shape of a run inside an Electron host: real WebGPU, real ONNX
  // graph, wrong label. The measurement must survive without becoming a Chrome
  // claim — and it must not leak onto the WASM cell or into Firefox or R2.
  const ev: VerificationEvidence = {
    runtime: { browser: "chromium-embedded", webgpuPresent: true },
    pageTypeVit: LIVE_VIT,
    liveVitRuns: [
      { browser: "chromium-embedded", backend: "webgpu", model: "Xenova/mobileclip_s0", dtype: "fp16", medianMs: 39.9, pageType: "form" },
    ],
  };
  const m = deriveBrowserMatrix(ev);
  const cell = (b: string, be: string) => m.find((c) => c.browser === b && c.backend === be)!;
  const cw = cell("chrome", "webgpu");
  assert.equal(cw.status, "PARTIAL");
  assert.equal(cw.provenance, "live-session");
  assert.match(cw.detail, /embedded Chromium/);
  assert.match(cw.detail, /NOT Chrome itself/);
  assert.match(cw.detail, /Xenova\/mobileclip_s0 fp16/);
  // The provider that actually ran is the only one mentioned; wasm stays blank.
  assert.equal(cell("chrome", "wasm").status, "NOT_VERIFIED");
  assert.equal(cell("firefox", "webgpu").status, "NOT_VERIFIED");
  assert.equal(cell("firefox", "wasm").status, "NOT_VERIFIED");
  // R2 needs both browsers PASS; a PARTIAL Chrome row is not a measured Chrome.
  const r2 = buildRequirementMatrix(ev).find((r) => r.id === "R2")!;
  assert.equal(r2.status, "NOT_VERIFIED");
  assert.match(r2.evidence, /Chrome: not measured/);
});

test("a real Chrome run outranks an embedded one for the same cell", () => {
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    liveVitRuns: [
      { browser: "chromium-embedded", backend: "webgpu", model: "Xenova/mobileclip_s0", medianMs: 39.9, pageType: "form" },
      { browser: "chrome", backend: "webgpu", model: "Xenova/mobileclip_s0", dtype: "fp16", medianMs: 41.2, pageType: "form" },
    ],
  });
  const cw = m.find((c) => c.browser === "chrome" && c.backend === "webgpu")!;
  assert.equal(cw.status, "PASS");
  assert.ok(!/embedded/.test(cw.detail), `embedded caveat kept on a real PASS: ${cw.detail}`);
  assert.match(cw.detail, /warm median 41\.2ms/);
});

test("a saved embedded-Chromium cell survives a reload as PARTIAL, still not Chrome", () => {
  const m = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        {
          path: "benchmarks/results/browser-chromium-embedded-webgpu.json",
          exists: true,
          mtimeMs: 1,
          data: {
            runtime: "chromium-embedded",
            backend: "webgpu",
            vit: { model: "Xenova/mobileclip_s0", dtype: "fp16", warmMedianMs: 39.9 },
          },
        },
      ],
    },
  });
  const cw = m.find((c) => c.browser === "chrome" && c.backend === "webgpu")!;
  assert.equal(cw.status, "PARTIAL");
  assert.equal(cw.provenance, "artifact");
  assert.match(cw.detail, /NOT Chrome itself/);
  assert.match(cw.detail, /ViT Xenova\/mobileclip_s0 fp16, warm median 39\.9ms/);
  assert.equal(m.find((c) => c.browser === "chrome" && c.backend === "wasm")!.status, "NOT_VERIFIED");
  assert.equal(m.find((c) => c.browser === "firefox" && c.backend === "webgpu")!.status, "NOT_VERIFIED");
});

test("a saved Firefox+WASM artifact fills that cell as artifact-provenance", () => {
  const m = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        { path: "benchmarks/results/browser-firefox-bench.json", exists: true, mtimeMs: 1, data: { runtime: "firefox", backend: "wasm" } },
      ],
    },
  });
  const ff = m.find((c) => c.browser === "firefox" && c.backend === "wasm")!;
  assert.equal(ff.status, "PASS");
  assert.equal(ff.provenance, "artifact");
});

test("a saved cell artifact names the models it measured, not just its path", () => {
  // The point of saving cells is that the proof outlives the tab. A cell that
  // reads only "artifact: <path>" tells a reader nothing about what ran, so the
  // measured models are carried through when the file records them.
  const m = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        {
          path: "benchmarks/results/browser-firefox-wasm.json",
          exists: true,
          mtimeMs: 1,
          data: {
            runtime: "firefox",
            backend: "wasm",
            detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 6100.44 },
            vit: { model: "Xenova/mobileclip_s0", dtype: "fp32", warmMedianMs: 242.94 },
          },
        },
      ],
    },
  });
  const ff = m.find((c) => c.browser === "firefox" && c.backend === "wasm")!;
  assert.equal(ff.status, "PASS");
  assert.equal(ff.provenance, "artifact");
  assert.match(ff.detail, /browser-firefox-wasm\.json/);
  assert.match(ff.detail, /detector Xenova\/detr-resnet-50, warm median 6100\.4ms/);
  assert.match(ff.detail, /ViT Xenova\/mobileclip_s0 fp32, warm median 242\.9ms/);
  // Still only this cell — an artifact never spreads to its siblings.
  assert.equal(m.find((c) => c.browser === "firefox" && c.backend === "webgpu")!.status, "NOT_VERIFIED");
  assert.equal(m.find((c) => c.browser === "chrome" && c.backend === "wasm")!.status, "NOT_VERIFIED");
});

// --- requirement matrix + final status -------------------------------------

function byId(rows: RequirementRow[]): Record<string, ReqStatus> {
  return Object.fromEntries(rows.map((r) => [r.id, r.status]));
}

test("full artifacts but no live browser/face → conservative PARTIALLY_VERIFIED", () => {
  const ev: VerificationEvidence = { runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS };
  const rows = buildRequirementMatrix(ev);
  const s = byId(rows);
  // scored/structural requirements PASS on real evidence
  assert.equal(s.R3, "PASS"); // metric 1 artifact
  assert.equal(s.R6, "PASS"); // sweep artifact
  assert.equal(s.R8, "PASS"); // context-eval corpus
  assert.equal(s.R10, "PASS"); // role boundary
  assert.equal(s.R11, "PASS"); // swappable
  assert.equal(s.R12, "PASS"); // PII-safe
  // browser/GPU/face NOT claimed
  assert.equal(s.R1, "PARTIAL"); // no live browser backend
  assert.equal(s.R2, "NOT_VERIFIED"); // neither browser measured
  assert.equal(s.R4, "PARTIAL"); // live BlazeFace not run
  assert.equal(s.R9, "NOT_VERIFIED"); // no in-browser run
  assert.equal(computeFinalStatus(rows), "PARTIALLY_VERIFIED");
});

test("R12 names the one committed fixture instead of claiming a policy", () => {
  // This row PASSed for a while on the sentence "eval corpus is synthetic" while
  // the image the dashboard actually benchmarks against was a real screenshot of
  // the operator's browser, complete with an account handle and a balance — a
  // separate file the corpus claim never covered. A claim a reader cannot check
  // is what let that sit; naming the file and its size is what makes R12 falsifiable
  // by opening it. If the fixture is replaced, DEFAULT_FIXTURE moves and so does
  // this row, together.
  const r12 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: FULL_ARTIFACTS,
  }).find((r) => r.id === "R12")!;
  assert.equal(r12.status, "PASS");
  assert.match(r12.evidence, /tests\/test-image\.png, 1920×1080/);
  assert.match(r12.evidence, /synthetic citizen-services dashboard/);
  // Both halves have to be said: PII-shaped is what makes it a fair workload for a
  // redaction pipeline, PII-free is what makes it committable.
  assert.match(r12.evidence, /PII-SHAPED on purpose/);
  assert.match(r12.evidence, /PII-FREE in fact/);
  assert.match(r12.evidence, /never persists face boxes/);
  assert.match(r12.evidence, /drops its filename/);
  // And the row now says WHERE it looked, because naming the fixture was still not
  // enough on its own: see the audit tests below.
  assert.match(r12.source, /imageAudit/);
});

// --- R12: the committed-image audit ----------------------------------------
//
// Naming the fixture made R12 falsifiable. It did not make it FALSIFIED — the row
// still read a hardcoded PASS while `git ls-files` held packages/vision/{src,tests}/
// test-screen.png, a real 1920x1020 screenshot of the operator's browser session
// (account handle, balance, open mail tabs), because nothing in the tooling ever
// asked git what it was carrying. That is this project's defect class landing on the
// one row where being wrong is a privacy incident and not a bad number, so the
// status is now computed from an inventory. These tests are the inventory's
// contract.

const auditWith = (over: Partial<ImageAudit> = {}): ImageAudit => ({
  source: "git",
  allowlist: ALLOWED_COMMITTED_IMAGES,
  trackedCount: 7,
  historyCount: 7,
  findings: [],
  ...over,
});

const r12For = (audit?: ImageAudit): RequirementRow =>
  buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, imageAudit: audit },
  }).find((r) => r.id === "R12")!;

test("R12 is PARTIAL, not PASS, when no image audit was taken", () => {
  // The exact failure being fixed: with nothing to check against, the honest
  // answer is "not checked", and "not checked" is never a pass. A missing audit
  // is also the shape an OLD manifest has, so this is the path a stale
  // benchmarks/results/verification-manifest.json takes.
  const r12 = r12For(undefined);
  assert.equal(r12.status, "PARTIAL");
  assert.match(r12.evidence, /NOT CHECKED THIS RUN/);
  assert.match(r12.evidence, /npm run evidence:collect/);
  // The policy is still described — a PARTIAL says what is unproven, not nothing.
  assert.match(r12.evidence, /synthetic citizen-services dashboard/);
});

test("R12 is PARTIAL when git could not be asked, and says so instead of passing", () => {
  const r12 = r12For(
    auditWith({ source: "unavailable", error: "git not on PATH", trackedCount: 0, historyCount: 0 })
  );
  assert.equal(r12.status, "PARTIAL");
  assert.match(r12.evidence, /NOT CHECKED/);
  assert.match(r12.evidence, /git not on PATH/);
});

test("R12 drops to NOT_VERIFIED when a non-allowlisted image is tracked at HEAD", () => {
  // The real finding, in the shape collect-evidence produced it.
  const r12 = r12For(
    auditWith({
      trackedCount: 10,
      historyCount: 10,
      findings: [
        { path: "packages/vision/src/test-screen.png", where: "head", addedIn: ["93cb444"] },
        { path: "packages/vision/tests/test-screen.png", where: "head", addedIn: ["93cb444"] },
      ],
    })
  );
  assert.equal(r12.status, "NOT_VERIFIED");
  assert.match(r12.evidence, /POLICY VIOLATED IN THE WORKING REPOSITORY/);
  // Both paths and the commit, so the reader can open the blob rather than take
  // the row's word for it.
  assert.match(r12.evidence, /packages\/vision\/src\/test-screen\.png \(added 93cb444\)/);
  assert.match(r12.evidence, /packages\/vision\/tests\/test-screen\.png/);
  assert.match(r12.evidence, /2 committed image\(s\)/);
});

test("R12 stays PARTIAL for a history-only image: deleting a blob does not un-commit it", () => {
  // The state the repo is in after `git rm` and a commit. Tempting to call it
  // clean — the working tree IS clean — but every clone still fetches the object,
  // so "no real PII is committed" remains false and the row must not read PASS.
  const r12 = r12For(
    auditWith({
      findings: [
        { path: "packages/vision/tests/test-screen.png", where: "history", addedIn: ["93cb444"] },
      ],
    })
  );
  assert.equal(r12.status, "PARTIAL");
  assert.match(r12.evidence, /CLEAN AT HEAD, NOT CLEAN IN HISTORY/);
  assert.match(r12.evidence, /Deleting a blob does not un-commit it/);
  assert.match(r12.evidence, /git filter-repo/);
});

test("R12 caps at PARTIAL when the fixture it names is not actually committed", () => {
  // The mirror-image false claim: nothing unsafe is in the repo, but the row's own
  // prose says the synthetic fixture is committed and git does not have it, so a
  // fresh clone cannot run the node bench or the dashboard at all.
  const r12 = r12For(
    auditWith({ missingAllowlisted: ["packages/vision/tests/test-image.png"] })
  );
  assert.equal(r12.status, "PARTIAL");
  assert.match(r12.evidence, /NOT ACTUALLY COMMITTED/);
  assert.match(r12.evidence, /packages\/vision\/tests\/test-image\.png/);
  assert.match(r12.evidence, /fresh clone/);
});

test("R12 keeps uncommitted working-tree images out of the row entirely", () => {
  // A loose screenshot in the repo root is one `git add .` from being a finding,
  // so the audit records it and `evidence:collect` prints it. It stays out of the
  // ROW because this evidence string is generated into committed docs: routing one
  // operator's scratch file into docs/vision/role4-status.md would make
  // `status:doc --check` fail on a teammate's machine over something that is not
  // in the repository at all. The row is a claim about what git carries.
  const r12 = r12For(auditWith({ untracked: ["scratch-shot.jpg"] }));
  assert.equal(r12.status, "PASS");
  assert.ok(!r12.evidence.includes("scratch-shot.jpg"));
  // Still reachable — it is a typed field on the audit, not a dropped observation.
  const audit = buildImageAudit({
    tracked: ["packages/vision/tests/test-image.png"],
    added: [],
    untracked: ["scratch-shot.jpg"],
  });
  assert.deepEqual(audit.untracked, ["scratch-shot.jpg"]);
});

test("R12 PASSes only when the inventory is clean, and reports what it counted", () => {
  const r12 = r12For(auditWith({ trackedCount: 9, historyCount: 9 }));
  assert.equal(r12.status, "PASS");
  assert.match(r12.evidence, /CHECKED: 9 image\(s\) tracked at HEAD and 9 ever committed/);
  assert.match(r12.evidence, /bench\/context-eval\/pages\/\*\.png/);
});

test("R12 appears in NEXT_STEPS, so an open row tells a human what to do about it", () => {
  const rows = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      imageAudit: auditWith({
        findings: [{ path: "shot.png", where: "head", addedIn: ["abc1234"] }],
      }),
    },
  });
  const steps = nextStepsFor(rows);
  assert.ok(steps.includes(NEXT_STEPS.R12));
  assert.match(NEXT_STEPS.R12, /evidence:collect/);
  assert.match(NEXT_STEPS.R12, /filter-repo/);
  // Clean audit → the step is gone, rather than a permanent instruction nobody
  // can satisfy.
  assert.ok(!nextStepsFor(buildRequirementMatrix({ runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS })).includes(NEXT_STEPS.R12));
});

test("buildImageAudit separates tracked from deleted-but-committed, and dedupes commits", () => {
  const audit = buildImageAudit({
    tracked: [
      "bench/context-eval/pages/login-form.png",
      "packages/vision/tests/test-image.png",
      "packages/vision/tests/test-screen.png",
      "docs/notes.md", // not an image: ignored entirely
    ],
    added: [
      { path: "packages/vision/tests/test-screen.png", commit: "93cb444" },
      { path: "packages/vision/tests/test-screen.png", commit: "93cb444" }, // same add, twice
      { path: "old/deleted-shot.png", commit: "aaa1111" },
      { path: "old/deleted-shot.png", commit: "bbb2222" }, // added, removed, added again
      { path: "README.md", commit: "ccc3333" },
    ],
  });
  assert.equal(audit.source, "git");
  assert.equal(audit.trackedCount, 3); // the .md is not counted
  assert.equal(audit.historyCount, 4); // 3 tracked + the deleted one
  assert.deepEqual(
    audit.findings.map((f) => [f.path, f.where, f.addedIn.join("+")]),
    [
      ["old/deleted-shot.png", "history", "aaa1111+bbb2222"],
      ["packages/vision/tests/test-screen.png", "head", "93cb444"],
    ]
  );
  assert.equal(audit.untracked, undefined); // absent, not an empty array
  assert.equal(audit.missingAllowlisted, undefined); // the fixture IS tracked here
});

test("buildImageAudit reports an exact allowlist entry that is missing, but not an unmatched glob", () => {
  // `bench/context-eval/pages/*.png` matching nothing means "corpus not rendered
  // yet", which is not a claim about a specific file; the fixture entry names one
  // exact path, and a missing exact path IS a false claim.
  const audit = buildImageAudit({ tracked: [], added: [] });
  assert.deepEqual(audit.missingAllowlisted, [`packages/vision/tests/${DEFAULT_FIXTURE.name}`]);
  assert.deepEqual(audit.findings, []);
});

test("buildImageAudit only reports untracked images the allowlist does not cover", () => {
  const audit = buildImageAudit({
    tracked: ["bench/context-eval/pages/article.png", "packages/vision/tests/test-image.png"],
    added: [],
    untracked: [
      "33c2afb6.jpg", // a screenshot dropped in the repo root
      "bench/context-eval/pages/settings.png", // regenerated corpus, allowlisted
      "notes.txt", // not an image
    ],
  });
  assert.deepEqual(audit.untracked, ["33c2afb6.jpg"]);
  assert.deepEqual(audit.findings, []);
});

test("the allowlist is an allowlist: a new image is a finding, not a silent pass", () => {
  // The property that makes this a check at all. A denylist would have to have
  // anticipated `test-screen.png`; an allowlist only has to not mention it.
  const audit = buildImageAudit({
    tracked: ["packages/vision/tests/test-image.png", "packages/vision/assets/hero-shot.png"],
    added: [{ path: "packages/vision/assets/hero-shot.png", commit: "deadbee" }],
  });
  assert.deepEqual(audit.findings, [
    { path: "packages/vision/assets/hero-shot.png", where: "head", addedIn: ["deadbee"] },
  ]);
});

test("image globs match one segment only, so an allowlist entry cannot widen silently", () => {
  assert.ok(matchesImageGlob("bench/context-eval/pages/a.png", "bench/context-eval/pages/*.png"));
  // A nested directory is NOT covered by a single-segment glob.
  assert.ok(!matchesImageGlob("bench/context-eval/pages/sub/a.png", "bench/context-eval/pages/*.png"));
  // Anchored at both ends: no prefix or suffix smuggling.
  assert.ok(!matchesImageGlob("x/bench/context-eval/pages/a.png", "bench/context-eval/pages/*.png"));
  assert.ok(!matchesImageGlob("bench/context-eval/pages/a.png.bak", "bench/context-eval/pages/*.png"));
  // A dot in the pattern is a literal dot, not "any character".
  assert.ok(!matchesImageGlob("packages/vision/tests/testXimage.png", "packages/vision/tests/test-image.png"));
});

test("isImagePath covers the formats a screenshot actually arrives as, case-insensitively", () => {
  for (const ext of IMAGE_EXTENSIONS) {
    assert.ok(isImagePath(`shot${ext}`), ext);
    assert.ok(isImagePath(`SHOT${ext.toUpperCase()}`), ext);
  }
  assert.ok(isImagePath("a/b/Screenshot 2026-08-30 at 20.05.11.PNG"));
  assert.ok(!isImagePath("packages/vision/src/perception.ts"));
  assert.ok(!isImagePath("notes.md"));
  // The two allowlist shapes, at the boundary between them.
  assert.ok(isAllowlistedImage("bench/context-eval/pages/dashboard.png"));
  assert.ok(!isAllowlistedImage("packages/vision/src/test-screen.png"));
});

test("R3/R6/R8 are NOT_VERIFIED when their artifacts are absent (no PASS-by-file-existence)", () => {
  const rows = buildRequirementMatrix({ runtime: NODE_RUNTIME });
  const s = byId(rows);
  assert.equal(s.R3, "NOT_VERIFIED");
  assert.equal(s.R6, "NOT_VERIFIED");
  assert.equal(s.R8, "NOT_VERIFIED");
});

test("a live Chrome+WebGPU run under 2s flips R1 to PASS and R9 to at least PARTIAL", () => {
  const ev: VerificationEvidence = {
    runtime: { browser: "chrome", webgpuPresent: true },
    vision: { ran: true, backend: "webgpu", model: "Xenova/detr-resnet-50", warm: { averageMs: 740, medianMs: 720, p95Ms: 900, count: 5 }, detectionCount: 2 },
    artifacts: FULL_ARTIFACTS,
  };
  const s = byId(buildRequirementMatrix(ev));
  assert.equal(s.R1, "PASS");
  assert.notEqual(s.R9, "NOT_VERIFIED"); // some in-browser evidence now exists
});

test("live MediaPipe face run flips R4 to PASS; person-proxy alone does not", () => {
  const withFace: VerificationEvidence = {
    runtime: { browser: "chrome", webgpuPresent: true },
    face: { attempted: true, available: true, detector: "MediaPipe BlazeFace (short-range)", count: 1 },
    artifacts: FULL_ARTIFACTS,
  };
  assert.equal(byId(buildRequirementMatrix(withFace)).R4, "PASS");
  // no live face → PARTIAL (structural), never PASS
  assert.equal(byId(buildRequirementMatrix({ runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS })).R4, "PARTIAL");
});

test("a LIVE face run in embedded Chromium does not close R4 either", () => {
  // The dashboard and the CLI must not disagree off one piece of evidence. A saved
  // embedded cell is excluded from provenCells, so if the live path counted the
  // same run as PASS, clicking "Live face" in an Electron shell would show R4 PASS
  // in the page and PARTIAL from `verify:matrix` after saving — indistinguishable
  // from the save having lost the face block.
  const embeddedLive: VerificationEvidence = {
    runtime: { browser: "chromium-embedded", webgpuPresent: true },
    face: { attempted: true, available: true, detector: "MediaPipe BlazeFace (short-range)", count: 2 },
    artifacts: FULL_ARTIFACTS,
  };
  const row = buildRequirementMatrix(embeddedLive).find((r) => r.id === "R4")!;
  assert.equal(row.status, "PARTIAL");
  // Reported, not dropped: the run does prove the WASM/GPU face path executes in Blink.
  assert.match(row.evidence, /embedded Chromium/i);
  assert.match(row.evidence, /2 box\(es\)/);
  assert.match(row.evidence, /capture in a real browser/i);
  assert.match(row.source, /embedded-Chromium live run/);
  // The identical run in Chrome is what closes it.
  assert.equal(
    byId(buildRequirementMatrix({ ...embeddedLive, runtime: { browser: "chrome", webgpuPresent: true } })).R4,
    "PASS"
  );
});

test("a LIVE model run in embedded Chromium does not close R1, R9 or R13", () => {
  // Same rule as R4, applied to the other browser-only rows. The probe that found
  // this fed exactly this evidence and got R1 PASS / R13 PASS from the page while
  // the saved-cell path (tests above) reads PARTIAL for both.
  const embeddedLive: VerificationEvidence = {
    runtime: { browser: "chromium-embedded", webgpuPresent: true },
    vision: {
      ran: true,
      backend: "webgpu",
      model: "Xenova/detr-resnet-50",
      warm: { averageMs: 940, medianMs: 910, p95Ms: 1010, count: 5 },
      detectionCount: 1,
    },
    pageTypeVit: {
      ran: true,
      backend: "webgpu",
      model: "Xenova/mobileclip_s0",
      dtype: "fp16",
      modelLoadMs: 610,
      warm: { averageMs: 180, medianMs: 175.7, p95Ms: 210, count: 5 },
    },
    liveResource: { exposed: true, jsHeapUsedMB: 37.5 },
    artifacts: { ...FULL_ARTIFACTS, vitEval: ref(VIT_ABLATION) },
  };
  const rows = buildRequirementMatrix(embeddedLive);
  const s = byId(rows);
  assert.equal(s.R1, "PARTIAL");
  assert.equal(s.R9, "NOT_VERIFIED");
  assert.equal(s.R13, "PARTIAL");

  // Reported, never silently dropped — in each row's own terms.
  const r1 = rows.find((r) => r.id === "R1")!;
  assert.match(r1.evidence, /Ran live in embedded Chromium/);
  assert.match(r1.evidence, /Xenova\/detr-resnet-50/);
  assert.match(r1.source, /embedded-Chromium live run/);

  const r13 = rows.find((r) => r.id === "R13")!;
  // R13 gets a ViT-specific note: "DETR ran in Electron" is not evidence for it.
  assert.match(r13.evidence, /CLIP vision tower DID run live in embedded Chromium/);
  assert.match(r13.evidence, /175\.7ms/);
  assert.ok(!/detr-resnet-50/i.test(r13.evidence));
  assert.match(r13.source, /embedded-Chromium live run/);

  // The identical run in real Chrome is what closes R1 and R13.
  const asChrome = byId(
    buildRequirementMatrix({ ...embeddedLive, runtime: { browser: "chrome", webgpuPresent: true } })
  );
  assert.equal(asChrome.R1, "PASS");
  assert.equal(asChrome.R13, "PASS");
});

test("an embedded live heap is reported for R7 but does not count as the browser heap", () => {
  const r7 = buildRequirementMatrix({
    runtime: { browser: "chromium-embedded", webgpuPresent: true },
    liveResource: { exposed: true, jsHeapUsedMB: 37.5 },
    artifacts: FULL_ARTIFACTS,
  }).find((r) => r.id === "R7")!;
  assert.match(r7.evidence, /Browser JS heap not measured/);
  assert.match(r7.evidence, /Embedded Chromium did report a live JS heap of 37\.5MB/);
  assert.match(r7.evidence, /reported but not counted/);
  // In a real browser the same sample is the measurement.
  const inChrome = buildRequirementMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    liveResource: { exposed: true, jsHeapUsedMB: 37.5 },
    artifacts: FULL_ARTIFACTS,
  }).find((r) => r.id === "R7")!;
  assert.match(inChrome.evidence, /Browser JS heap 37\.5MB \(live this session in chrome\)/);
});

test("R16's live abstain observation survives an embedded run", () => {
  // R16 is a claim about the gate, not about which browser ran it, so the live
  // observation is reported even from an Electron shell.
  const r16 = buildRequirementMatrix({
    runtime: { browser: "chromium-embedded", webgpuPresent: true },
    pageTypeVit: {
      ran: true,
      backend: "webgpu",
      model: "Xenova/mobileclip_s0",
      topSimilarity: 0.31,
      minSimilarity: 0.2,
      abstained: false,
    },
    artifacts: FULL_ARTIFACTS,
  }).find((r) => r.id === "R16")!;
  assert.match(r16.evidence, /Live this session: topSimilarity 0\.31 vs floor 0\.2 — accepted/);
});

test("computeFinalStatus is conservative", () => {
  const mk = (status: ReqStatus): RequirementRow => ({ id: "x", requirement: "", status, evidence: "", source: "" });
  assert.equal(computeFinalStatus([mk("PASS"), mk("PASS")]), "VERIFIED");
  assert.equal(computeFinalStatus([mk("PASS"), mk("PARTIAL")]), "PARTIALLY_VERIFIED");
  assert.equal(computeFinalStatus([mk("NOT_VERIFIED"), mk("PARTIAL")]), "NOT_VERIFIED");
  assert.equal(computeFinalStatus([mk("PASS"), mk("NOT_APPLICABLE")]), "VERIFIED"); // NA excluded
  assert.equal(computeFinalStatus([]), "NOT_VERIFIED");
});

// --- ViT page-type evidence (R13–R16) --------------------------------------
// The problem statement asks for a local ViT reading the screen, so these rows
// carry the strongest claim on the dashboard — and therefore need the strictest
// tests. Each one checks that the claim degrades when the evidence does.

test("a live ViT run proves its own browser+backend cell and nothing else", () => {
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    pageTypeVit: LIVE_VIT,
  });
  const cell = (b: string, be: string) => m.find((c) => c.browser === b && c.backend === be)!;
  assert.equal(m.length, 4);
  assert.equal(cell("chrome", "webgpu").status, "PASS");
  assert.equal(cell("chrome", "webgpu").provenance, "live-session");
  assert.match(cell("chrome", "webgpu").detail!, /live ViT/);
  assert.equal(cell("chrome", "wasm").status, "NOT_VERIFIED"); // WebGPU ≠ WASM
  assert.equal(cell("firefox", "webgpu").status, "NOT_VERIFIED"); // Chrome ≠ Firefox
  assert.equal(cell("firefox", "wasm").status, "NOT_VERIFIED");
});

test("both models proving one cell are both named, not one silently dropped", () => {
  const m = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    vision: { ran: true, backend: "webgpu", model: "Xenova/detr-resnet-50", warm: { averageMs: 720, medianMs: 700, p95Ms: 800, count: 5 }, detectionCount: 3 },
    pageTypeVit: LIVE_VIT,
  });
  const detail = m.find((c) => c.browser === "chrome" && c.backend === "webgpu")!.detail!;
  assert.match(detail, /live detector/);
  assert.match(detail, /live ViT/);
  assert.equal(m.length, 4); // extra models fill cells, they never add rows
});

test("a Node ViT run proves no browser cell — cpu is not a browser backend", () => {
  const m = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    pageTypeVit: { ...LIVE_VIT, backend: "cpu", dtype: "fp32" },
  });
  assert.ok(m.every((c) => c.status === "NOT_VERIFIED"));
});

test("R13 needs a live in-browser run; the Node artifact alone caps it at PARTIAL", () => {
  const artifacts = { ...FULL_ARTIFACTS, vitEval: ref(VIT_ABLATION) };
  // Artifact only → PARTIAL, and the evidence says so out loud.
  const nodeOnly = buildRequirementMatrix({ runtime: NODE_RUNTIME, artifacts });
  const r13 = nodeOnly.find((r) => r.id === "R13")!;
  assert.equal(r13.status, "PARTIAL");
  assert.match(r13.evidence, /Node-only/);
  // Nothing at all → NOT_VERIFIED, never PARTIAL-by-implementation.
  assert.equal(byId(buildRequirementMatrix({ runtime: NODE_RUNTIME })).R13, "NOT_VERIFIED");
  // Live in-browser → PASS.
  const live = buildRequirementMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    pageTypeVit: LIVE_VIT,
    artifacts,
  });
  const liveR13 = live.find((r) => r.id === "R13")!;
  assert.equal(liveR13.status, "PASS");
  assert.match(liveR13.evidence, /text tower is never downloaded/); // the metric-4 claim
});

test("R14 PASSes on the OCR-blind gap and drops to PARTIAL without that condition", () => {
  const withBlind = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, vitEval: ref(VIT_ABLATION) },
  }).find((r) => r.id === "R14")!;
  assert.equal(withBlind.status, "PASS"); // heuristic 0 vs ViT 1 with text withheld
  assert.match(withBlind.evidence, /0/);
  // Same artifact, OCR-blind condition missing → the claim is not made.
  const noBlind = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: {
        ...FULL_ARTIFACTS,
        vitEval: ref({ ...VIT_ABLATION, pageTypeAccuracy: { heuristic: 1, vit: 1, fused: 1 } }),
      },
    })
  );
  assert.equal(noBlind.R14, "PARTIAL");
  // A tie must not PASS either: "contributes independently" means it wins.
  const tied = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: {
        ...FULL_ARTIFACTS,
        vitEval: ref({
          ...VIT_ABLATION,
          pageTypeAccuracy: { ...VIT_ABLATION.pageTypeAccuracy, ocrBlindHeuristic: 1, ocrBlindVit: 1 },
        }),
      },
    })
  );
  assert.equal(tied.R14, "PARTIAL");
});

test("R15 stays PARTIAL on a self-authored corpus; only captured pages PASS", () => {
  const stressOnly = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, stressEval: ref(STRESS) },
  }).find((r) => r.id === "R15")!;
  assert.equal(stressOnly.status, "PARTIAL");
  assert.match(stressOnly.evidence, /NOT real-world distribution/);
  assert.match(stressOnly.evidence, /adversarial-synthetic/);
  // A holdout file whose provenance is still self-authored must NOT be promoted:
  // the label is what carries the claim, not the filename.
  assert.equal(
    byId(
      buildRequirementMatrix({
        runtime: NODE_RUNTIME,
        artifacts: {
          ...FULL_ARTIFACTS,
          stressEval: ref(STRESS),
          holdoutEval: ref({ ...STRESS, provenance: "adversarial-synthetic" }),
        },
      })
    ).R15,
    "PARTIAL"
  );
  // Third-party-captured pages earn PASS — but only enough of them. STRESS has
  // 7 pages, one below the floor, so the tag alone must not promote it.
  const tooFew = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: {
        ...FULL_ARTIFACTS,
        stressEval: ref(STRESS),
        holdoutEval: ref({ ...STRESS, provenance: "third-party-captured" }),
      },
    })
  );
  assert.equal(tooFew.R15, "PARTIAL");
  assert.equal(
    byId(
      buildRequirementMatrix({
        runtime: NODE_RUNTIME,
        artifacts: {
          ...FULL_ARTIFACTS,
          stressEval: ref(STRESS),
          holdoutEval: ref({
            ...STRESS,
            provenance: "third-party-captured",
            pageCount: HOLDOUT_MIN_PAGES,
          }),
        },
      })
    ).R15,
    "PASS"
  );
  assert.equal(byId(buildRequirementMatrix({ runtime: NODE_RUNTIME })).R15, "NOT_VERIFIED");
});

test("a too-small held-out set is reported as a number, not as a generalization result", () => {
  const thin = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      holdoutEval: ref({ ...STRESS, provenance: "third-party-captured", pageCount: 2 }),
    },
  }).find((r) => r.id === "R15")!;
  assert.equal(thin.status, "PARTIAL");
  // The number is still shown — withholding it would be its own dishonesty.
  assert.match(thin.evidence, /third-party-captured/);
  assert.match(thin.evidence, /only 2 page\(s\)/);
  assert.match(thin.evidence, new RegExp(`${HOLDOUT_MIN_PAGES}-page floor`));
  // And it must not borrow the self-authored caveat, which would misdescribe it.
  assert.ok(!/Authored by this team/.test(thin.evidence));
  // With no stress artifact at all, a thin holdout set still beats nothing.
  const thinAlone = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      holdoutEval: ref({ ...STRESS, provenance: "third-party-captured", pageCount: 1 }),
    },
  }).find((r) => r.id === "R15")!;
  assert.equal(thinAlone.status, "PARTIAL");
});

// --- Regression: an uncaptured artifact must not erase a captured one -------
// evidence:collect always writes a holdoutEval KEY, with exists:false until
// pages are captured. R15 selected `holdoutEval ?? stressEval`, and an
// {exists:false} ref is truthy, so the row picked the empty one and reported
// "No generalization artifact loaded" while stress-eval.json sat on disk —
// silently dropping the strongest generalization evidence Role 4 has (metric 1
// 0.5795 -> 0.8795 on the adversarial corpus). Every fixture above omits the
// key entirely, where `??` behaves correctly, which is how it went unseen.

test("R15 reports the stress corpus when holdoutEval exists but is uncaptured", () => {
  const row = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      stressEval: ref(STRESS),
      holdoutEval: missing<GeneralizationArtifact>("holdout-eval"),
    },
  }).find((r) => r.id === "R15")!;
  assert.equal(row.status, "PARTIAL");
  assert.match(row.evidence, /7 pages/);
  assert.match(row.evidence, /adversarial-synthetic/);
  assert.match(row.evidence, /0\.5795/);
  assert.match(row.evidence, /0\.8795/);
  assert.ok(
    !/No generalization artifact/.test(row.evidence),
    "an uncaptured holdout ref must not hide the stress result"
  );
  // A captured holdout set still takes precedence over the stress run.
  const captured = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      stressEval: ref(STRESS),
      holdoutEval: ref({
        ...STRESS,
        provenance: "third-party-captured",
        pageCount: HOLDOUT_MIN_PAGES,
      }),
    },
  }).find((r) => r.id === "R15")!;
  assert.equal(captured.status, "PASS");
  assert.match(captured.evidence, /third-party-captured/);
});

test("an uncaptured artifact ref reads as absent across every row", () => {
  // The same {exists:false} shape reaches R3/R6/R14 too; each must degrade to
  // its no-artifact status rather than treating the empty ref as data.
  const rows = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: {
        contextEval: missing("results"),
        sweep: missing("sweep"),
        vitEval: missing("vit-ablation"),
        stressEval: missing("stress-eval"),
        holdoutEval: missing("holdout-eval"),
      },
    })
  );
  assert.equal(rows.R3, "NOT_VERIFIED");
  assert.equal(rows.R6, "NOT_VERIFIED");
  assert.equal(rows.R14, "NOT_VERIFIED");
  assert.equal(rows.R15, "NOT_VERIFIED");
});

test("R16 PASSes only once the abstain gate is observed firing on a corpus", () => {
  const fired = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, stressEval: ref(STRESS) },
  }).find((r) => r.id === "R16")!;
  assert.equal(fired.status, "PASS");
  assert.match(fired.evidence, /1\/7/);
  // Implemented-and-unit-tested is structural evidence, not a PASS.
  const neverFired = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: { ...FULL_ARTIFACTS, stressEval: ref({ ...STRESS, abstainedCount: 0 }) },
    })
  );
  assert.equal(neverFired.R16, "PARTIAL");
  assert.equal(byId(buildRequirementMatrix({ runtime: NODE_RUNTIME })).R16, "PARTIAL");
});

test("R16 reports the live gate decision even when no corpus artifact exists", () => {
  const row = buildRequirementMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    pageTypeVit: { ...LIVE_VIT, abstained: true, pageType: null, topSimilarity: 0.157 },
  }).find((r) => r.id === "R16")!;
  assert.match(row.evidence, /0\.157/);
  assert.match(row.evidence, /abstained/);
});

test("a live ViT run alone satisfies R1 — either local model proves the runtime", () => {
  // No detector run at all: the ViT is the model metric 1 depends on, so its
  // in-browser execution is the runtime proof, and R9 must agree with R1.
  const rows = buildRequirementMatrix({
    runtime: { browser: "chrome", webgpuPresent: true },
    pageTypeVit: LIVE_VIT,
    artifacts: FULL_ARTIFACTS,
  });
  const s = byId(rows);
  assert.equal(s.R1, "PASS");
  assert.notEqual(s.R9, "NOT_VERIFIED");
  assert.match(rows.find((r) => r.id === "R1")!.evidence, /mobileclip/);
});

test("report splits the ViT run from the detector and generalization by provenance", () => {
  const report = buildVerificationReport(
    {
      runtime: { browser: "chrome", webgpuPresent: true },
      pageTypeVit: LIVE_VIT,
      artifacts: { ...FULL_ARTIFACTS, vitEval: ref(VIT_ABLATION), stressEval: ref(STRESS) },
    },
    "2026-08-28T00:00:00.000Z"
  );
  assert.equal(report.liveSession.pageTypeVit.provenance, "live-session");
  assert.equal(report.liveSession.pageTypeVit.data?.rawPageType, "login");
  assert.equal(report.liveSession.vision.data, null); // detector never ran
  assert.equal(report.artifacts.vitAblation.corpus, "development");
  assert.equal(report.artifacts.generalization.adversarialSynthetic?.provenance, "adversarial-synthetic");
  assert.equal(report.artifacts.generalization.thirdPartyCaptured, null);
  assert.match(report.artifacts.generalization.note, /NOT real-world distribution/);
  assert.equal(report.finalStatus, "PARTIALLY_VERIFIED"); // R4/R5/R7 unreachable from these artifacts
});

test("an abstained live ViT run reports the argmax and the null decision separately", () => {
  const report = buildVerificationReport(
    {
      runtime: { browser: "chrome", webgpuPresent: true },
      pageTypeVit: { ...LIVE_VIT, abstained: true, pageType: null, rawPageType: "table", topSimilarity: 0.157 },
    },
    "2026-08-28T00:00:00.000Z"
  );
  const v = report.liveSession.pageTypeVit.data!;
  assert.equal(v.pageType, null); // the decision
  assert.equal(v.rawPageType, "table"); // what the model said, kept visible
  assert.equal(v.abstained, true);
});

// --- report ----------------------------------------------------------------

test("buildVerificationReport is well-formed and never overclaims", () => {
  const ev: VerificationEvidence = { runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS };
  const report = buildVerificationReport(ev, "2026-08-26T00:00:00.000Z");
  assert.equal(report.role, 4);
  assert.equal(report.generatedAt, "2026-08-26T00:00:00.000Z");
  // metric-1 corpus lives under artifacts.contextEval and is dev-only, never held-out
  assert.equal(report.artifacts.contextEval.corpus, "development");
  assert.equal(report.artifacts.contextEval.heldOutEvaluated, false);
  assert.equal(report.artifacts.contextEval.provenance, "artifact");
  assert.equal(report.liveSession.faceDetection.liveMediaPipeVerified, false); // no live face
  assert.equal(report.liveSession.faceDetection.provenance, "not-available");
  // ROI is structural, never claims a measured latency win, never enabled in perceive()
  assert.equal(report.liveSession.roi.enabledInDefaultPerceive, false);
  assert.equal(report.liveSession.roi.provenance, "structural");
  // GPU memory is not exposed under Node
  assert.equal(report.liveSession.resources.gpuMemoryMB, null);
  // sweep knee is computed into the artifacts block
  assert.ok(report.artifacts.sweep.knee && report.artifacts.sweep.knee.scale === 0.75);
  assert.equal(report.browserMatrix.length, 4);
  assert.equal(report.finalStatus, "PARTIALLY_VERIFIED");
  assert.ok(report.disclaimers.length >= 5);
  // the report must not carry raw detections or top-level live blocks
  assert.ok(!Object.prototype.hasOwnProperty.call(report, "detections"));
  assert.ok(!Object.prototype.hasOwnProperty.call(report, "vision"));
});

test("report separates live-session evidence from on-disk artifacts", () => {
  const ev: VerificationEvidence = {
    runtime: { browser: "chrome", webgpuPresent: true },
    image: { provided: true, name: "shot.png", width: 800, height: 600, source: "user-local" },
    vision: { ran: true, backend: "webgpu", dtype: "fp16", model: "Xenova/detr-resnet-50", warm: { averageMs: 360, medianMs: 355, p95Ms: 400, count: 3 }, detectionCount: 1, ranAt: "2026-08-26T00:00:00.000Z" },
    ocr: { ran: true, detectionCount: 28, wordCount: 40, spanCount: 40, confidence: { mean: 0.9, min: 0.6, max: 0.99 }, latencyMs: 120, sampleText: "SECRET TEXT SHOULD NOT LEAK" },
    screenState: { ran: true, pageType: "login", pageTypeConfidence: 0.8, summary: "a login form", counts: { total: 29, text: 28, face: 0, ui: 1, sensitiveCandidate: 0 }, wordCount: 40, headingCount: 1, interactiveCount: 1, facts: { hasTextInput: true, hasPasswordField: true, hasSubmitAction: true, hasFaces: false, hasTabularData: false } },
    roi: { ran: true, enabledInDefaultPerceive: false, candidateCount: 28, framePixels: 480000, pixelsProcessed: 120000, coverage: 0.25, savedFraction: 0.75, regionCount: 4, fullFrame: false, planMs: 0.4 },
    artifacts: FULL_ARTIFACTS,
  };
  const report = buildVerificationReport(ev, "2026-08-26T00:00:00.000Z");

  // image dimensions are carried; pixels are not (the image block has no data URL / buffer)
  assert.equal(report.image.provided, true);
  assert.equal(report.image.name, "shot.png");
  assert.equal(report.image.width, 800);
  assert.equal(report.image.source, "user-local");

  // live vision is present with live-session provenance
  assert.equal(report.liveSession.vision.provenance, "live-session");
  assert.equal(report.liveSession.vision.data!.backend, "webgpu");

  // live OCR carries aggregate counts but NEVER the recognized text
  assert.equal(report.liveSession.ocr.provenance, "live-session");
  assert.equal(report.liveSession.ocr.ran, true);
  assert.equal(report.liveSession.ocr.detectionCount, 28);
  assert.equal(report.liveSession.ocr.recognizedTextIncluded, false);
  const ocrJson = JSON.stringify(report.liveSession.ocr);
  assert.ok(!/SECRET TEXT/.test(ocrJson));
  assert.ok(!/sampleText/.test(ocrJson));

  // live screen-state is explicitly NOT a metric-1 score
  assert.equal(report.liveSession.screenState.provenance, "live-session");
  assert.equal(report.liveSession.screenState.isMetric1Score, false);
  assert.equal(report.liveSession.screenState.pageType, "login");

  // live ROI ran on real candidate geometry, still structural about being in perceive()
  assert.equal(report.liveSession.roi.provenance, "live-session");
  assert.equal(report.liveSession.roi.enabledInDefaultPerceive, false);
  assert.equal(report.liveSession.roi.measured!.coverage, 0.25);

  // the whole report never leaks recognized text
  assert.ok(!/SECRET TEXT/.test(JSON.stringify(report)));
});

test("report marks face verified only after a live MediaPipe run", () => {
  const ev: VerificationEvidence = {
    runtime: { browser: "chrome", webgpuPresent: true },
    face: { attempted: true, available: true, count: 2, detector: "MediaPipe BlazeFace (short-range)" },
    artifacts: FULL_ARTIFACTS,
  };
  const report = buildVerificationReport(ev, "2026-08-26T00:00:00.000Z");
  assert.equal(report.liveSession.faceDetection.liveMediaPipeVerified, true);
  assert.equal(report.liveSession.faceDetection.provenance, "live-session");
});

test("the report carries face COUNTS and the crop-pass aggregate, never face boxes", () => {
  // A face box on a real photo says where a real person is. The overlay needs it;
  // a file the user can hand to anyone must not have it. The detail block is
  // therefore a projection of LiveFaceEvidence rather than the evidence itself —
  // this test is what stops that becoming a comment nobody enforces.
  const ev: VerificationEvidence = {
    runtime: { browser: "chrome", webgpuPresent: true },
    face: {
      attempted: true,
      available: true,
      count: 1,
      detector: "MediaPipe BlazeFace (short-range)",
      boxes: [{ bbox: [876, 300, 138, 150], confidence: 0.91 }],
      roi: {
        attempted: true,
        candidateCount: 1,
        regionCount: 1,
        scale: 1,
        pixelsProcessed: 36828,
        framePixels: 2073600,
        fullFrameCount: 0,
        mergedCount: 1,
        recovered: 1,
        ms: 41.5,
        skippedReason: null,
        error: null,
      },
    },
    artifacts: FULL_ARTIFACTS,
  };
  const report = buildVerificationReport(ev, "2026-08-26T00:00:00.000Z");
  const detail = report.liveSession.faceDetection.detail!;

  // What survives: the numbers a reviewer needs.
  assert.equal(detail.count, 1);
  assert.equal(detail.available, true);
  assert.equal(detail.detector, "MediaPipe BlazeFace (short-range)");
  assert.equal(detail.roi!.recovered, 1);
  assert.equal(detail.roi!.pixelsProcessed, 36828);

  // What does not: the geometry, and the guarantee is a readable field.
  assert.equal(detail.boxesIncluded, false);
  assert.ok(!Object.prototype.hasOwnProperty.call(detail, "boxes"));
  // Whole-report sweep, so a second copy anywhere else would fail too. The key
  // form is matched rather than the bare word: R12's evidence prose legitimately
  // says "never persists face boxes", and that sentence is the point, not a leak.
  const json = JSON.stringify(report);
  assert.ok(!/"boxes"\s*:/.test(json), "no boxes key anywhere in the report");
  assert.ok(!/876\s*,\s*300/.test(json), "no face coordinates in the report");
  assert.ok(!/\[876/.test(json) && !/0\.91\b/.test(json));
});

test("a skipped or failed crop pass is reported as such, not dropped", () => {
  // `recovered: undefined` with a reason is a different claim from `recovered: 0`,
  // and R4's prose branches on exactly that. Both have to reach the file.
  const withReason = buildVerificationReport(
    {
      runtime: { browser: "firefox", webgpuPresent: false },
      face: {
        attempted: true,
        available: true,
        count: 0,
        roi: { attempted: true, skippedReason: "no-candidates" },
      },
    },
    "2026-08-26T00:00:00.000Z"
  );
  assert.equal(withReason.liveSession.faceDetection.detail!.roi!.skippedReason, "no-candidates");
  assert.equal(withReason.liveSession.faceDetection.detail!.roi!.recovered, undefined);

  // An older capture with no crop pass at all keeps `roi: null` rather than being
  // silently presented as a pass that recovered nothing.
  const withoutRoi = buildVerificationReport(
    {
      runtime: { browser: "firefox", webgpuPresent: false },
      face: { attempted: true, available: true, count: 0 },
    },
    "2026-08-26T00:00:00.000Z"
  );
  assert.equal(withoutRoi.liveSession.faceDetection.detail!.roi, null);
});

test("report degrades gracefully with no live evidence (all live blocks not-available)", () => {
  const report = buildVerificationReport({ runtime: NODE_RUNTIME }, "2026-08-26T00:00:00.000Z");
  assert.equal(report.image.provided, false);
  assert.equal(report.image.source, "none");
  assert.equal(report.liveSession.vision.provenance, "not-available");
  assert.equal(report.liveSession.vision.data, null);
  assert.equal(report.liveSession.ocr.ran, false);
  assert.equal(report.liveSession.ocr.provenance, "not-available");
  assert.equal(report.liveSession.screenState.ran, false);
  assert.equal(report.artifacts.contextEval.provenance, "not-available");
  assert.equal(report.artifacts.contextEval.corpus, "development"); // honesty label survives absence
  assert.equal(report.artifacts.sweep.knee, null);
  // R10/R11/R12 are structural PASS (role boundary / swappable / PII-safe), so the
  // conservative roll-up is PARTIALLY_VERIFIED even with zero live/artifact evidence —
  // never a full VERIFIED.
  assert.equal(report.finalStatus, "PARTIALLY_VERIFIED");
  assert.notEqual(report.finalStatus, "VERIFIED");
});

// --- saved cells as durable evidence for the requirement rows ---------------
// A saved cell is a live measurement written down. The rows that need a model
// running in a page must read it — the dashboard used to say "Chrome: measured"
// beside "no in-browser inference measured in this session", which is a
// contradiction, not caution. What must NOT widen is the BAR: a cell proves its
// own browser and its own execution provider and nothing else.

/** Builder for a saved `role4-browser-cell` ref, so the tests stay readable. */
function cell(
  browser: string,
  backend: string,
  extra: Partial<BrowserCellArtifact> = {}
): ArtifactRef<BrowserCellArtifact> {
  return {
    path: `benchmarks/results/browser-${browser}-${backend}.json`,
    exists: true,
    mtimeMs: 1,
    data: {
      kind: "role4-browser-cell",
      runtime: browser,
      backend,
      provenance: "live-session",
      detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 900, detectionCount: 0 },
      resource: { exposed: browser === "chrome", jsHeapUsedMB: browser === "chrome" ? 126.6 : null },
      ...extra,
    },
  };
}

const REAL_CELLS: ArtifactRef<BrowserCellArtifact>[] = [
  cell("chrome", "webgpu", {
    detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 907.6, detectionCount: 0 },
    vit: { model: "Xenova/mobileclip_s0", dtype: "fp16", warmMedianMs: 73.8, pageType: "table" },
  }),
  cell("chrome", "wasm", {
    detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 7252.8, detectionCount: 0 },
  }),
  cell("firefox", "webgpu", {
    detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 1509, detectionCount: 0 },
    vit: { model: "Xenova/mobileclip_s0", dtype: "fp16", warmMedianMs: 101, pageType: "table" },
    resource: { exposed: false, jsHeapUsedMB: null },
  }),
  cell("firefox", "wasm", {
    detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 6973, detectionCount: 0 },
    resource: { exposed: false, jsHeapUsedMB: null },
  }),
];

test("saved cells carry R1/R9/R13 exactly as a live run would", () => {
  const s = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: { ...FULL_ARTIFACTS, vitEval: ref(VIT_ABLATION), browserBenches: REAL_CELLS },
    })
  );
  assert.equal(s.R1, "PASS");
  assert.equal(s.R9, "PASS");
  assert.equal(s.R13, "PASS");
  // …but never R4: no cell recorded a face block, and no Node run can.
  assert.equal(s.R4, "PARTIAL");
});

test("R9 judges the best configuration per browser and still prints the over-budget cells", () => {
  const r9 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, browserBenches: REAL_CELLS },
  }).find((r) => r.id === "R9")!;
  assert.equal(r9.status, "PASS");
  // min across cells (a browser needs one configuration that meets the bar)…
  assert.match(r9.evidence, /chrome 907\.6ms, firefox 1509\.0ms/);
  // …and the WASM cost is stated, not dropped.
  assert.match(r9.evidence, /7252\.8ms \(over budget\)/);
  assert.match(r9.evidence, /6973\.0ms \(over budget\)/);
  assert.match(r9.evidence, /over budget and are printed rather than dropped/);
});

test("R9 takes the MAX within a cell, so a cheap ViT cannot hide an expensive detector", () => {
  const slowDetector = [
    cell("chrome", "webgpu", {
      detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 3400 },
      vit: { model: "Xenova/mobileclip_s0", dtype: "fp16", warmMedianMs: 40 },
    }),
    cell("firefox", "webgpu", { detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 1200 } }),
  ];
  const r9 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, browserBenches: slowDetector },
  }).find((r) => r.id === "R9")!;
  assert.equal(r9.status, "PARTIAL");
  assert.match(r9.evidence, /chrome 3400\.0ms/);
  assert.match(r9.evidence, /not met in one or both browsers/);
});

test("WASM-only cells keep R9 at PARTIAL — coverage is not latency", () => {
  const wasmOnly = [
    cell("chrome", "wasm", { detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 7252.8 } }),
    cell("firefox", "wasm", { detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 6973 } }),
  ];
  const s = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: { ...FULL_ARTIFACTS, browserBenches: wasmOnly },
    })
  );
  assert.equal(s.R1, "PASS"); // the pipeline did run in both browsers
  assert.equal(s.R2, "PASS"); // both browsers measured
  assert.equal(s.R9, "PARTIAL"); // …but nothing met the 2s budget
});

test("embedded-Chromium cells prove nothing for the requirement rows", () => {
  const rows = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      vitEval: ref(VIT_ABLATION),
      browserBenches: [
        cell("chromium-embedded", "webgpu", {
          vit: { model: "Xenova/mobileclip_s0", dtype: "fp16", warmMedianMs: 39.9 },
          face: { attempted: true, available: true, detector: "MediaPipe BlazeFace", count: 1 },
        }),
      ],
    },
  });
  const s = byId(rows);
  assert.equal(s.R1, "PARTIAL");
  assert.equal(s.R9, "NOT_VERIFIED");
  assert.equal(s.R13, "PARTIAL"); // falls back to the Node artifact, not the embedded cell
  assert.equal(s.R4, "PARTIAL"); // an embedded face run is not a Chrome face run
  // The capture is still reported — dropping it silently would be its own dishonesty.
  assert.match(rows.find((r) => r.id === "R1")!.evidence, /embedded-Chromium capture/);
});

test("a saved cell with a face block is what closes R4", () => {
  const rows = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      browserBenches: [
        cell("firefox", "webgpu", {
          face: { attempted: true, available: true, detector: "MediaPipe BlazeFace (short-range)", count: 2 },
        }),
      ],
    },
  });
  const r4 = rows.find((r) => r.id === "R4")!;
  assert.equal(r4.status, "PASS");
  assert.match(r4.evidence, /MediaPipe BlazeFace \(short-range\)/);
  assert.match(r4.evidence, /2 face box\(es\)/);
  assert.match(r4.evidence, /saved firefox\/webgpu cell/);
  // The row states the contract (type:"face" with a bbox for Role 5) but the
  // boxes themselves are never persisted — see the buildCellArtifacts tests.
  assert.match(r4.evidence, /Boxes themselves are not persisted/);
  assert.equal(r4.status, "PASS");
  // With a real detection there is nothing to disclaim about the count.
  assert.ok(!/matched nothing on the image/.test(r4.evidence));
  assert.ok(!/miss worth re-running/.test(r4.evidence));
});

test("a zero-count face run closes R4 but says what it does and does not prove", () => {
  // 0 boxes still proves the part no test can — BlazeFace loading and executing in
  // the page — and must not be dressed up as more. It must also not be explained
  // away: the default fixture (tests/test-image.png) is a dashboard WITH synthetic
  // portraits on it, so on that input a 0 is a miss, not the expected answer. The
  // previous fixture had no face at all and the row used to hard-code "0 is the
  // correct answer for an image with no face in it" — a sentence that would have
  // survived the fixture swap and quietly become false.
  const r4 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      browserBenches: [
        cell("chrome", "webgpu", {
          face: { attempted: true, available: true, detector: "MediaPipe BlazeFace (short-range)", count: 0 },
        }),
      ],
    },
  }).find((r) => r.id === "R4")!;
  assert.equal(r4.status, "PASS");
  assert.match(r4.evidence, /0 face box\(es\)/);
  assert.match(r4.evidence, /LOADS AND RUNS client-side/);
  assert.match(r4.evidence, /carried by unit tests \(tests\/face-detection\.test\.ts\)/);
  assert.match(r4.evidence, /does contain synthetic portraits/);
  assert.match(r4.evidence, /miss worth re-running/);
  // The claim it must never make again.
  assert.equal(/0 is the correct answer/.test(r4.evidence), false);
});

test("a face block that only ATTEMPTED does not close R4", () => {
  const r4 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      browserBenches: [
        cell("chrome", "webgpu", {
          face: { attempted: true, available: false, count: 0, error: "WASM fetch blocked" },
        }),
      ],
    },
  }).find((r) => r.id === "R4")!;
  assert.equal(r4.status, "PARTIAL");
  assert.match(r4.evidence, /person-proxy is NOT BlazeFace/);
});

// --- R5: the ROI latency claim is measured or it is not made ----------------

/** roi-bench.json as the runner writes it, trimmed to the fields R5 reads. */
const ROI_BENCH: RoiBenchArtifact = {
  kind: "role4-roi-bench",
  runtime: "node v24.18.0",
  platform: "win32/x64",
  runsPerCondition: 3,
  candidateSource: "ocr + heuristic candidate boxes",
  aggregates: [
    { stage: "detector", scenario: "roi-all", latencyRatio: 2.323, pixelRatio: 0.148, wins: false },
    { stage: "detector", scenario: "roi-changed", latencyRatio: 0.165, pixelRatio: 0.045, wins: true },
    { stage: "ocr", scenario: "roi-all", latencyRatio: 0.935, pixelRatio: 0.148, wins: true },
  ],
  anyWin: true,
  verdict: "ROI wins on the temporal case; per-region routing loses on the detector",
};

test("R5 PASSes only on a measured win, and names the losing scenario too", () => {
  const r5 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, roiBench: ref(ROI_BENCH) },
  }).find((r) => r.id === "R5")!;
  assert.equal(r5.status, "PASS");
  assert.match(r5.evidence, /Wins: /);
  assert.match(r5.evidence, /detector\/roi-changed 6\.06x faster at 4\.5% of the pixels/);
  // The row that costs more is stated with the mechanism, not omitted.
  assert.match(r5.evidence, /Costs MORE: detector\/roi-all 2\.323x SLOWER at 14\.8% of the pixels/);
  assert.match(r5.evidence, /normalizes the SHORTEST edge/);
});

test("R5 stays PARTIAL when nothing was measured, or when nothing won", () => {
  const noBench = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, roiBench: missing<RoiBenchArtifact>("roi-bench") },
  }).find((r) => r.id === "R5")!;
  assert.equal(noBench.status, "PARTIAL");
  assert.match(noBench.evidence, /no latency win is claimed/);

  // A bench that ran and found no win must not be read as a win.
  const lost = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      roiBench: ref({
        ...ROI_BENCH,
        anyWin: false,
        aggregates: [
          { stage: "detector", scenario: "roi-all", latencyRatio: 2.323, pixelRatio: 0.148, wins: false },
        ],
      }),
    },
  }).find((r) => r.id === "R5")!;
  assert.equal(lost.status, "PARTIAL");
  assert.match(lost.evidence, /the latency claim is not made/);
  assert.match(lost.evidence, /Costs MORE/);
});

// --- R7: four measurables, and the one that is not measurable anywhere ------

test("R7 needs a browser JS heap, and a saved Chrome cell supplies it", () => {
  const withoutHeap = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: FULL_ARTIFACTS,
  }).find((r) => r.id === "R7")!;
  assert.equal(withoutHeap.status, "PARTIAL");
  assert.match(withoutHeap.evidence, /Browser JS heap not measured \(not measured\)/);
  assert.match(withoutHeap.evidence, /Missing: browserHeap\./);

  const withHeap = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, browserBenches: REAL_CELLS },
  }).find((r) => r.id === "R7")!;
  assert.equal(withHeap.status, "PASS");
  assert.match(withHeap.evidence, /Browser JS heap 126\.6MB \(saved chrome\/webgpu cell\)/);
  // GPU bytes-in-use is stated as unqueryable rather than quietly omitted.
  assert.match(withHeap.evidence, /GPU memory IN USE is not queryable from any browser API/);
  assert.match(withHeap.source, /GPU bytes-in-use: not exposed by any runtime/);
  assert.ok(!/Missing:/.test(withHeap.evidence));
});

test("R7 does not accept a Firefox cell as a heap sample (exposed:false)", () => {
  const r7 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      browserBenches: [
        cell("firefox", "webgpu", { resource: { exposed: false, jsHeapUsedMB: null } }),
      ],
    },
  }).find((r) => r.id === "R7")!;
  assert.equal(r7.status, "PARTIAL");
  assert.match(r7.evidence, /needs a Chromium-family run/);
});

test("R7 reports NOT_VERIFIED only when nothing at all was sampled", () => {
  const r7 = buildRequirementMatrix({ runtime: NODE_RUNTIME }).find((r) => r.id === "R7")!;
  assert.equal(r7.status, "NOT_VERIFIED");
  assert.match(r7.evidence, /No Node resource sample on disk/);
});

// --- buildCellArtifacts: the writer and the reader are one unit -------------
// verification.html used to build these files with its own inline copy of this
// logic, so the shape could drift from what readSavedBrowserCells parses and the
// drift would only appear as a silently-dropped cell days later.

const SESSION: VerificationEvidence = {
  runtime: { browser: "chrome", webgpuPresent: true, userAgent: "UA/1" },
  liveVisionRuns: [
    { browser: "chrome", backend: "webgpu", model: "Xenova/detr-resnet-50", medianMs: 907.6, detectionCount: 3, ranAt: "2026-08-29T10:00:00.000Z" },
    { browser: "chrome", backend: "cpu", model: "Xenova/detr-resnet-50", medianMs: 7252.8, detectionCount: 3 },
  ],
  liveVitRuns: [
    { browser: "chrome", backend: "webgpu", model: "Xenova/mobileclip_s0", dtype: "fp16", medianMs: 73.8, pageType: "table" },
  ],
  face: {
    attempted: true,
    available: true,
    detector: "MediaPipe BlazeFace (short-range)",
    count: 1,
    boxes: [{ bbox: [10, 10, 40, 40], confidence: 0.91 }],
  },
  roi: { ran: true, enabledInDefaultPerceive: false, regionCount: 4, coverage: 0.148, savedFraction: 0.852, fullFrame: false, planMs: 0.4 },
  liveResource: { exposed: true, jsHeapUsedMB: 126.6 },
};

test("buildCellArtifacts writes one file per cell, named after the cell", () => {
  const files = buildCellArtifacts(SESSION, "2026-08-29T10:05:00.000Z", "UA/1");
  assert.deepEqual(
    files.map((f) => f.file).sort(),
    ["browser-chrome-wasm.json", "browser-chrome-webgpu.json"]
  );
  // A "cpu" execution provider is the WASM cell under a different transformers.js
  // build, and must land in the WASM cell rather than inventing a third one.
  const wasm = files.find((f) => f.file === "browser-chrome-wasm.json")!.data;
  assert.equal(wasm.backend, "wasm");
  assert.equal(wasm.detector?.warmMedianMs, 7252.8);
  assert.equal(wasm.vit, null);
  assert.equal(wasm.kind, "role4-browser-cell");
});

test("buildCellArtifacts round-trips through readSavedBrowserCells", () => {
  const files = buildCellArtifacts(SESSION, "2026-08-29T10:05:00.000Z", "UA/1");
  const parsed = readSavedBrowserCells({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: files.map((f) => ({
        path: `benchmarks/results/${f.file}`,
        exists: true,
        mtimeMs: 1,
        data: f.data,
      })),
    },
  });
  assert.deepEqual(
    parsed.map((c) => `${c.browser}/${c.backend}`).sort(),
    ["chrome/wasm", "chrome/webgpu"]
  );
  assert.ok(parsed.every((c) => !c.embedded));

  // …and those parsed cells then carry the rows, which is the whole point.
  const s = byId(
    buildRequirementMatrix({
      runtime: NODE_RUNTIME,
      artifacts: {
        ...FULL_ARTIFACTS,
        browserBenches: files.map((f) => ({
          path: `benchmarks/results/${f.file}`,
          exists: true,
          mtimeMs: 1,
          data: f.data,
        })),
      },
    })
  );
  assert.equal(s.R1, "PASS");
  assert.equal(s.R4, "PASS"); // the face block survived the write
  assert.equal(s.R7, "PASS"); // so did the JS heap
  assert.equal(s.R13, "PASS");
  assert.equal(s.R9, "PARTIAL"); // one browser only — coverage is not satisfiable from one tab
});

test("buildCellArtifacts never writes face boxes", () => {
  const files = buildCellArtifacts(SESSION, "2026-08-29T10:05:00.000Z", "UA/1");
  const face = files[0].data.face!;
  assert.equal(face.detector, "MediaPipe BlazeFace (short-range)");
  assert.equal(face.count, 1);
  assert.ok(!("boxes" in face), "face boxes must never be persisted");
  assert.ok(!JSON.stringify(files).includes("bbox"));
});

test("buildCellArtifacts never pins a session-scoped block to a foreign browser", () => {
  // A Chrome tab can accumulate a Firefox cell only by importing one; either way
  // `ev.face`/`ev.roi` belong to THIS tab and must not travel to the other cell.
  const mixed: VerificationEvidence = {
    ...SESSION,
    liveVisionRuns: [
      { browser: "chrome", backend: "webgpu", model: "Xenova/detr-resnet-50", medianMs: 900 },
      { browser: "firefox", backend: "webgpu", model: "Xenova/detr-resnet-50", medianMs: 1509 },
    ],
    liveVitRuns: [],
  };
  const files = buildCellArtifacts(mixed, "2026-08-29T10:05:00.000Z", "UA/1");
  const chrome = files.find((f) => f.file === "browser-chrome-webgpu.json")!.data;
  const firefox = files.find((f) => f.file === "browser-firefox-webgpu.json")!.data;
  assert.equal(chrome.face?.available, true);
  assert.equal(chrome.roi?.ran, true);
  assert.equal(firefox.face, null);
  assert.equal(firefox.roi, null);
  // The JS heap is session-scoped too: performance.memory is a property of THIS
  // tab, so writing it onto the Firefox cell would hand R7 a number Firefox
  // cannot produce (it has no performance.memory at all).
  assert.equal(chrome.resource?.jsHeapUsedMB, 126.6);
  assert.equal(firefox.resource, null);
  // Consequently the Firefox cell cannot close R4 — only the Chrome one can.
  const r4 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      browserBenches: [
        { path: "benchmarks/results/browser-firefox-webgpu.json", exists: true, mtimeMs: 1, data: firefox },
      ],
    },
  }).find((r) => r.id === "R4")!;
  assert.equal(r4.status, "PARTIAL");
});

// --- workload provenance: which image the latency was measured on -----------
// verification.html lets the operator load any local image, and the cell file
// used to record only the timings. Two cells captured on different images then
// divided into a "WebGPU is 8× faster than WASM" ratio is an image change
// reported as a backend speedup, with nothing on disk able to contradict it.
// (The four 2026-08-28 captures were in fact taken on a user-local image.)

const DEFAULT_IMG = {
  source: "default-synthetic" as const,
  name: "test-image.png",
  width: 1920,
  height: 1080,
};
/**
 * The fixture the repo shipped BEFORE test-image.png. Kept as a fixture of its
 * own because a saved cell that names it is the realistic staleness case: the run
 * was real, the numbers are real, and the image behind them is gone.
 */
const OLD_IMG = {
  source: "default-synthetic" as const,
  name: "test-screen.png",
  width: 1920,
  height: 1020,
};
const LOCAL_IMG = {
  source: "user-local" as const,
  name: "scan of my PAN card.png",
  width: 3840,
  height: 1682,
};

test("compareWorkloads is three-valued: unrecorded is not the same as same", () => {
  assert.equal(compareWorkloads(DEFAULT_IMG, { ...DEFAULT_IMG }), "same");
  assert.equal(compareWorkloads(DEFAULT_IMG, LOCAL_IMG), "different");
  // Same source, different pixels — still a different workload.
  assert.equal(
    compareWorkloads(DEFAULT_IMG, { ...DEFAULT_IMG, width: 960, height: 510 }),
    "different"
  );
  // The whole point: absence must never read as agreement.
  assert.equal(compareWorkloads(DEFAULT_IMG, null), "unrecorded");
  assert.equal(compareWorkloads(undefined, undefined), "unrecorded");
  assert.equal(compareWorkloads(DEFAULT_IMG, { width: 1920, height: 1080 }), "unrecorded");
  // The name is deliberately excluded: it is stripped from user-local records, so
  // comparing it would report every pair of real captures as "different".
  assert.equal(
    sameWorkload({ ...LOCAL_IMG, name: null }, { ...LOCAL_IMG, name: "other.png" }),
    true
  );
});

test("isSupersededFixture flags a default cell measured on a fixture the repo no longer has", () => {
  // DEFAULT_FIXTURE is the file on disk right now. A cell agreeing with it is
  // current; one naming the previous fixture is not, and must say so rather than
  // being labelled "the default" and read as reproducible.
  assert.equal(DEFAULT_FIXTURE.name, "test-image.png");
  assert.equal(isSupersededFixture(DEFAULT_IMG), false);
  assert.equal(isSupersededFixture(OLD_IMG), true);
  // Name alone is enough — a rename with identical dimensions is still a swap.
  assert.equal(
    isSupersededFixture({ ...DEFAULT_IMG, name: "something-else.png" }),
    true
  );
  // Dimensions alone are enough — a cell that recorded no name still gets caught.
  assert.equal(
    isSupersededFixture({ source: "default-synthetic", width: 1920, height: 1020 }),
    true
  );
  // Neither recorded: nothing to compare, so no claim either way.
  assert.equal(isSupersededFixture({ source: "default-synthetic" }), false);
  // A user-local image is outside the repo by definition — the repo cannot
  // supersede it, and calling it stale would be nonsense.
  assert.equal(isSupersededFixture(LOCAL_IMG), false);
  assert.equal(isSupersededFixture(null), false);
  assert.equal(isSupersededFixture(undefined), false);
});

test("describeWorkload never claims a default that was not recorded", () => {
  assert.match(
    describeWorkload(DEFAULT_IMG),
    /the default synthetic dashboard \(test-image\.png, 1920×1080\)/
  );
  assert.match(describeWorkload(LOCAL_IMG), /user-local image \(3840×1682\)/);
  assert.equal(describeWorkload(null), "input not recorded");
  assert.equal(describeWorkload(undefined), "input not recorded");
  assert.match(describeWorkload({ source: "user-local" }), /dimensions not recorded/);
});

test("describeWorkload says so when the default fixture has been replaced", () => {
  // Not a downgrade — the run happened. But "the default fixture" would imply the
  // number can be reproduced from this repo, and it cannot until a re-capture.
  const s = describeWorkload(OLD_IMG);
  assert.match(s, /superseded default fixture/);
  assert.match(s, /test-screen\.png, 1920×1020/);
  assert.match(s, /the current default is test-image\.png at 1920×1080/);
  assert.match(s, /re-capture/);
  // And the current fixture must never pick up that language.
  assert.equal(/superseded/.test(describeWorkload(DEFAULT_IMG)), false);
});

test("workloadLabel leads with SUPERSEDED so a truncation cannot hide it", () => {
  // The short form exists because the long one is what a fixed-width table cell
  // throws away first, and the clause it threw away was the staleness warning.
  // So the flag goes FIRST: even a brutal cut leaves it visible.
  const stale = workloadLabel(OLD_IMG);
  assert.ok(stale.startsWith("SUPERSEDED"), stale);
  assert.match(stale, /test-screen\.png 1920×1020/);
  assert.match(stale, /current default is test-image\.png 1920×1080/);
  // Short enough to sit in a column next to the evidence string.
  assert.ok(stale.length < 100, `label is ${stale.length} chars: ${stale}`);
  assert.equal(workloadLabel(DEFAULT_IMG), "default fixture test-image.png 1920×1080");
  assert.equal(workloadLabel(LOCAL_IMG), "user-local 3840×1682");
  assert.equal(workloadLabel(null), "not recorded");
  assert.equal(workloadLabel(undefined), "not recorded");
  assert.equal(workloadLabel({ source: "user-local" }), "user-local dims?");
  // And the current fixture must never pick up the stale wording.
  assert.equal(/SUPERSEDED/.test(workloadLabel(DEFAULT_IMG)), false);
});

test("a matrix row carries its workload as a field, not only inside the detail prose", () => {
  // Regression: the four saved cells were measured on the previous fixture and
  // said so at the END of their evidence string, which the generated doc table
  // truncated at 180 chars — so four caveated PASS rows rendered as clean ones.
  // The field is the fix: a column cannot be truncated away.
  const rows = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        {
          path: "benchmarks/results/browser-chrome-webgpu.json",
          exists: true,
          mtimeMs: 1,
          data: {
            runtime: "chrome",
            backend: "webgpu",
            detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 811.7 },
            image: OLD_IMG,
          },
        },
        {
          path: "benchmarks/results/browser-firefox-wasm.json",
          exists: true,
          mtimeMs: 1,
          data: {
            runtime: "firefox",
            backend: "wasm",
            detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 7997 },
            image: DEFAULT_IMG,
          },
        },
      ],
    },
  });
  const chromeGpu = rows.find((r) => r.browser === "chrome" && r.backend === "webgpu")!;
  assert.equal(chromeGpu.status, "PASS"); // a replaced image does not un-execute a graph
  assert.equal(chromeGpu.supersededWorkload, true);
  assert.ok(chromeGpu.workload.startsWith("SUPERSEDED"), chromeGpu.workload);

  const ffWasm = rows.find((r) => r.browser === "firefox" && r.backend === "wasm")!;
  assert.equal(ffWasm.status, "PASS");
  assert.equal(ffWasm.supersededWorkload, false);
  assert.equal(ffWasm.workload, "default fixture test-image.png 1920×1080");

  // An unproven cell has no workload to name, and must not read as a measurement
  // that forgot its input.
  const unproven = rows.find((r) => r.browser === "chrome" && r.backend === "wasm")!;
  assert.equal(unproven.status, "NOT_VERIFIED");
  assert.equal(unproven.workload, "not measured");
  assert.equal(unproven.supersededWorkload, false);
});

test("a live cell names the image that run measured, per run and not per session", () => {
  // The picker can change between two runs in one tab, so a session-scoped image
  // would label the WASM cell with the WebGPU cell's workload.
  const rows = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true, userAgent: "Chrome/126" },
    liveVisionRuns: [
      { browser: "chrome", backend: "webgpu", model: "m", medianMs: 100, image: DEFAULT_IMG },
      { browser: "chrome", backend: "wasm", model: "m", medianMs: 900, image: LOCAL_IMG },
    ],
  });
  const gpu = rows.find((r) => r.browser === "chrome" && r.backend === "webgpu")!;
  const wasm = rows.find((r) => r.browser === "chrome" && r.backend === "wasm")!;
  assert.equal(gpu.workload, "default fixture test-image.png 1920×1080");
  assert.equal(wasm.workload, "user-local 3840×1682");
  // Which is the whole point: 900/100 is not a backend ratio here.
  assert.equal(compareWorkloads(DEFAULT_IMG, LOCAL_IMG), "different");
});

test("a cell proved by two runs on two different images says MIXED INPUTS", () => {
  // Detector on one image, ViT on another, same cell. Both runs are real, so the
  // cell is PASS — but nothing in it may be divided by anything else in it.
  const rows = deriveBrowserMatrix({
    runtime: { browser: "firefox", webgpuPresent: true, userAgent: "Firefox/128" },
    liveVisionRuns: [
      { browser: "firefox", backend: "webgpu", model: "detr", medianMs: 100, image: DEFAULT_IMG },
    ],
    liveVitRuns: [
      { browser: "firefox", backend: "webgpu", model: "clip", medianMs: 20, image: LOCAL_IMG },
    ],
  });
  const cell = rows.find((r) => r.browser === "firefox" && r.backend === "webgpu")!;
  assert.equal(cell.status, "PASS");
  assert.match(cell.workload, /^MIXED INPUTS —/);
  assert.match(cell.workload, /default fixture test-image\.png 1920×1080/);
  assert.match(cell.workload, /user-local 3840×1682/);
  assert.equal(cell.supersededWorkload, false);
});

test("a cell whose runs never recorded an image reads as not recorded, not as the default", () => {
  const rows = deriveBrowserMatrix({
    runtime: { browser: "chrome", webgpuPresent: true, userAgent: "Chrome/126" },
    liveVisionRuns: [{ browser: "chrome", backend: "webgpu", model: "detr", medianMs: 100 }],
  });
  const cell = rows.find((r) => r.browser === "chrome" && r.backend === "webgpu")!;
  assert.equal(cell.status, "PASS");
  assert.equal(cell.workload, "not recorded");
  assert.equal(cell.supersededWorkload, false);
});

test("persistableImage keeps the default's filename and drops a local one", () => {
  // A user-local filename is the operator's own text, and these files are meant
  // to be committable. Source + dimensions carry the comparability argument.
  assert.deepEqual(persistableImage(LOCAL_IMG), {
    source: "user-local",
    name: null,
    width: 3840,
    height: 1682,
  });
  assert.deepEqual(persistableImage(DEFAULT_IMG), {
    source: "default-synthetic",
    name: "test-image.png",
    width: 1920,
    height: 1080,
  });
  assert.equal(persistableImage(null), null);
  assert.equal(persistableImage({ width: 10, height: 10 }), null);
});

test("buildCellArtifacts records the workload per cell, and strips a local name", () => {
  const files = buildCellArtifacts(
    {
      ...SESSION,
      liveVisionRuns: [
        { browser: "chrome", backend: "webgpu", model: "M", medianMs: 900, image: DEFAULT_IMG },
        { browser: "chrome", backend: "wasm", model: "M", medianMs: 7200, image: LOCAL_IMG },
      ],
      liveVitRuns: [],
    },
    "2026-08-29T10:05:00.000Z",
    "UA/1"
  );
  const gpu = files.find((f) => f.file === "browser-chrome-webgpu.json")!.data;
  const wasm = files.find((f) => f.file === "browser-chrome-wasm.json")!.data;
  assert.deepEqual(gpu.image, DEFAULT_IMG);
  assert.equal(wasm.image?.name, null, "a user-local filename must not reach the artifact");
  assert.equal(wasm.image?.width, 3840);
  // And the two cells are then visibly non-comparable, which is the entire point.
  assert.equal(compareWorkloads(gpu.image, wasm.image), "different");
  // No pixels came along for the ride.
  assert.equal(JSON.stringify(files).includes("data:image"), false);
});

test("buildCellArtifacts records a mid-session image switch instead of hiding it", () => {
  const files = buildCellArtifacts(
    {
      ...SESSION,
      liveVisionRuns: [
        { browser: "chrome", backend: "webgpu", model: "M", medianMs: 900, image: DEFAULT_IMG },
      ],
      // Same cell, but the picker was changed before the ViT run.
      liveVitRuns: [
        { browser: "chrome", backend: "webgpu", model: "V", dtype: "fp16", medianMs: 74, image: LOCAL_IMG },
      ],
    },
    "t",
    "UA"
  );
  const gpu = files[0].data;
  assert.equal(gpu.image?.source, "default-synthetic", "the detector run defines the cell");
  assert.equal(gpu.vit?.image?.source, "user-local");
  assert.equal(gpu.vit?.image?.name, null);
});

test("a ViT-only cell takes its workload from the ViT run", () => {
  const files = buildCellArtifacts(
    {
      ...SESSION,
      liveVisionRuns: [],
      liveVitRuns: [
        { browser: "chrome", backend: "webgpu", model: "V", dtype: "fp16", medianMs: 74, image: DEFAULT_IMG },
      ],
    },
    "t",
    "UA"
  );
  assert.equal(files[0].data.image?.source, "default-synthetic");
  assert.equal(files[0].data.vit?.image, undefined, "no redundant copy when they agree");
});

test("a legacy cell with no image reports the workload as unrecorded, never as the default", () => {
  const rows = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        {
          path: "benchmarks/results/browser-chrome-webgpu.json",
          exists: true,
          mtimeMs: 1,
          data: {
            runtime: "chrome",
            backend: "webgpu",
            detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 907.6 },
          },
        },
      ],
    },
  });
  const row = rows.find((r) => r.browser === "chrome" && r.backend === "webgpu")!;
  assert.equal(row.status, "PASS", "a missing workload does not invalidate the cell");
  assert.match(row.detail, /on input not recorded/);
  assert.equal(/test-image/.test(row.detail), false);
  assert.equal(/test-screen/.test(row.detail), false);
});

test("a cell measured on the previous fixture stays PASS but is labelled superseded", () => {
  // The distinction the matrix has to keep: the run is evidence that this
  // browser+backend executes a real ONNX graph, and replacing an image does not
  // un-execute it. What the swap costs is reproducibility of the NUMBER, so the
  // status holds and the detail carries the caveat.
  const rows = deriveBrowserMatrix({
    runtime: NODE_RUNTIME,
    artifacts: {
      browserBenches: [
        {
          exists: true,
          path: "results/browser-chrome-webgpu.json",
          data: {
            runtime: "chrome",
            backend: "webgpu",
            detector: { model: "Xenova/detr-resnet-50", warmMedianMs: 811.7 },
            image: OLD_IMG,
          },
        },
      ],
    },
  });
  const row = rows.find((r) => r.browser === "chrome" && r.backend === "webgpu")!;
  assert.equal(row.status, "PASS", "a fixture swap does not un-run the model");
  assert.match(row.detail, /superseded default fixture/);
  assert.match(row.detail, /test-screen\.png, 1920×1020/);
  assert.match(row.detail, /the current default is test-image\.png/);
});

test("buildCellArtifacts is pure: no clock, no navigator", () => {
  const a = buildCellArtifacts(SESSION, "2026-08-29T10:05:00.000Z", "UA/1");
  const b = buildCellArtifacts(SESSION, "2026-08-29T10:05:00.000Z", "UA/1");
  assert.deepEqual(a, b);
  assert.equal(a[0].data.capturedAt, "2026-08-29T10:05:00.000Z");
  assert.equal(a[0].data.userAgent, "UA/1");
  // A run with no browser or no backend is dropped rather than written to a
  // cell named "browser-undefined-.json".
  assert.equal(
    buildCellArtifacts(
      { runtime: NODE_RUNTIME, liveVisionRuns: [{ browser: "", backend: "webgpu" }] },
      "t",
      "UA"
    ).length,
    0
  );
});

// --- the model-size axis of the sweep (R6/R7) -------------------------------
// The PS asks for size/heap/CPU/GPU "for every candidate" and for accuracy
// plotted against latency and resource use. A single primary bench cannot answer
// "how small can this get", so the candidates are read side by side — same
// machine, same screenshot, one node-*.json per (model, dtype).

/** The four measured candidates, deliberately NOT in size order on input. */
function nodeRef(
  model: string,
  dtype: string,
  sizeMB: number,
  medianMs: number,
  peakHeapMB: number,
  cpuPercent: number,
  detectionCountAvg: number,
  extras: Partial<NodeBenchArtifact> = {}
): ArtifactRef<NodeBenchArtifact> {
  const slug = `${model.split("/").pop()}-${dtype}`;
  return {
    path: `benchmarks/results/node-${slug}.json`,
    exists: true,
    mtimeMs: 1,
    data: {
      model,
      dtype,
      backend: "cpu",
      modelSizeMB: sizeMB,
      detectionCountAvg,
      warm: { medianMs, count: 5 },
      resource: { peakHeapMB, cpuPercent, gpuMemMB: null },
      ...extras,
    },
  };
}

const CANDIDATES: Array<ArtifactRef<NodeBenchArtifact>> = [
  nodeRef("Xenova/detr-resnet-50", "fp32", 159.1, 749.87, 38, 557.1, 1),
  nodeRef("Xenova/yolos-tiny", "q8", 9.2, 1219.37, 44.7, 478.1, 0),
  nodeRef("Xenova/detr-resnet-50", "q8", 41.1, 938.27, 32.7, 563.1, 1),
  nodeRef("Xenova/yolos-tiny", "fp32", 25, 1232.56, 41.7, 482.2, 0),
];

test("readModelCandidates sorts by size, dedupes by model+dtype, skips absences", () => {
  const cands = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: {
      ...FULL_ARTIFACTS,
      nodeBenches: [
        ...CANDIDATES,
        // A second file for a (model, dtype) already seen — evidence:collect globs
        // the directory, so a renamed copy must not become a fifth "candidate".
        nodeRef("Xenova/yolos-tiny", "q8", 9.2, 5000, 44.7, 478.1, 0),
        missing<NodeBenchArtifact>("node-absent"),
      ],
    },
  });
  assert.deepEqual(
    cands.map((c) => `${c.model.split("/").pop()}/${c.dtype}`),
    ["yolos-tiny/q8", "yolos-tiny/fp32", "detr-resnet-50/q8", "detr-resnet-50/fp32"]
  );
  assert.equal(cands[0].warmMedianMs, 1219.37); // the first file wins, not the 5000ms copy
  assert.equal(cands[0].sizeMB, 9.2);
  assert.equal(cands[3].peakHeapMB, 38);
  // GPU bytes-in-use is null on every row because no runtime exposes it.
  assert.ok(cands.every((c) => c.gpuMemMB === null));
});

test("readModelCandidates reads nothing rather than guessing", () => {
  assert.deepEqual(readModelCandidates({ runtime: NODE_RUNTIME }), []);
  assert.deepEqual(
    readModelCandidates({ runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS }),
    []
  );
});

test("modelSweepFinding never reads size order as latency order", () => {
  const cands = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: CANDIDATES },
  });
  const finding = modelSweepFinding(cands)!;
  // 17.29x of bytes (9.2MB → 159.1MB) and the BIGGEST net is the FASTEST one, so
  // the size↔latency direction is stated in words rather than as a <1 ratio that
  // would read like a slowdown.
  assert.match(finding, /Size spans 17\.29x \(9\.2MB yolos-tiny q8 → 159\.1MB detr-resnet-50 fp32\)/);
  assert.match(finding, /the LARGEST candidate is 1\.63x FASTER than the smallest \(749\.9ms vs 1219\.4ms\)/);
  assert.match(
    finding,
    /Fastest overall detr-resnet-50 fp32 at 749\.9ms, slowest yolos-tiny fp32 at 1232\.6ms — a 1\.64x latency spread/
  );
  assert.match(finding, /Peak heap stays in 32\.7–44\.7MB\./);
  // The fp32-vs-q8 claim is made only within one architecture, where it is a
  // controlled change; detr q8 being SLOWER is the whole point.
  assert.match(finding, /detr-resnet-50 q8 is 1\.25x SLOWER than fp32 \(938\.3ms vs 749\.9ms\) at 3\.87x less size/);
  assert.match(finding, /yolos-tiny q8 is 1\.01x faster than fp32 \(1219\.4ms vs 1232\.6ms\) at 2\.72x less size/);
  assert.match(finding, /quantisation buys download size, not speed, and architecture beats size/);
});

test("summarizeSimilarity brackets the abstain floor from both page shapes", () => {
  // vit-ablation.json shape: nested under `vit`, with an explicit `correct` flag.
  const nested = summarizeSimilarity([
    { image: "login-form.png", vit: { topSimilarity: 0.3244, correct: true, abstained: false } },
    { image: "article.png", vit: { topSimilarity: 0.2286, correct: true, abstained: false } },
  ])!;
  assert.equal(nested.scored, 2);
  assert.equal(nested.tightestCorrect, 0.2286);
  assert.equal(nested.tightestCorrectPage, "article.png");
  // No page abstained, so there is no lower bound to report — and inventing one
  // (0, say) would fabricate headroom the corpus never measured.
  assert.equal(nested.highestAbstained, undefined);
  assert.equal(nested.highestAbstainedPage, undefined);

  // stress-eval.json / holdout-eval.json shape: flat `vit*` fields, no flag.
  const flat = summarizeSimilarity([
    {
      image: "stress-two-column.png",
      expected: "article",
      vitRawPageType: "article",
      vitTopSimilarity: 0.224,
      vitAbstained: false,
    },
    {
      image: "stress-sparse.png",
      expected: "unknown",
      vitRawPageType: "table",
      vitPageType: "unknown",
      vitTopSimilarity: 0.1567,
      vitAbstained: true,
    },
  ])!;
  assert.equal(flat.tightestCorrect, 0.224);
  assert.equal(flat.tightestCorrectPage, "stress-two-column.png");
  assert.equal(flat.highestAbstained, 0.1567);
  assert.equal(flat.highestAbstainedPage, "stress-sparse.png");
});

test("summarizeSimilarity scores the RAW answer, so an abstention cannot pass as correct", () => {
  // The gated answer on stress-sparse.png is `unknown`, which equals `expected` —
  // scoring against it would count a withdrawn page as the tightest correct call
  // and drag the reported margin below the floor it is meant to justify.
  const m = summarizeSimilarity([
    {
      image: "stress-sparse.png",
      expected: "unknown",
      vitRawPageType: "table",
      vitPageType: "unknown",
      vitTopSimilarity: 0.1567,
      vitAbstained: true,
    },
  ])!;
  assert.equal(m.tightestCorrect, undefined);
  assert.equal(m.highestAbstained, 0.1567);

  // A wrong non-abstaining call is neither bound: it is not a correct call, and
  // the gate did not withdraw from it.
  const wrong = summarizeSimilarity([
    {
      image: "decoy.png",
      expected: "login",
      vitRawPageType: "grid",
      vitTopSimilarity: 0.31,
      vitAbstained: false,
    },
  ])!;
  assert.equal(wrong.scored, 1);
  assert.equal(wrong.tightestCorrect, undefined);
  assert.equal(wrong.highestAbstained, undefined);
});

test("summarizeSimilarity reports nothing rather than zero when there is nothing to read", () => {
  assert.equal(summarizeSimilarity(undefined), undefined);
  assert.equal(summarizeSimilarity([]), undefined);
  // A page with no similarity reading at all (an older artifact, or a run with the
  // ViT disabled) must not count toward `scored`.
  assert.equal(summarizeSimilarity([{ image: "a.png" }, { image: "b.png", vit: {} }]), undefined);
  assert.equal(
    summarizeSimilarity([{ image: "a.png", vitTopSimilarity: Number.NaN }]),
    undefined
  );
});

test("summarizeOcrPages flattens both page shapes and carries scores only", () => {
  const rows = summarizeOcrPages([
    // The shape ocr-eval.json actually writes: scores nested under `prf`, CER beside it.
    { image: "login-form.png", prf: { precision: 1, recall: 0.846, f1: 0.917 }, cer: 0.096 },
    // A flat row (older artifact) must read the same way rather than being dropped.
    { id: "settings.png", precision: 1, recall: 0.714, f1: 0.833, cer: 0.217 },
  ])!;
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0], {
    image: "login-form.png",
    f1: 0.917,
    recall: 0.846,
    precision: 1,
    cer: 0.096,
  });
  assert.equal(rows[1]!.image, "settings.png");
  assert.equal(rows[1]!.f1, 0.833);
  assert.equal(rows[1]!.cer, 0.217);
  // The point of the summary: the ground-truth and recognized text on the eval row
  // do not survive into what gets committed to the manifest.
  const withText = summarizeOcrPages([
    { image: "a.png", prf: { f1: 1 }, cer: 0, expectedText: "SECRET", recognizedText: "SECRET" },
  ])!;
  assert.deepEqual(Object.keys(withText[0]!).sort(), ["cer", "f1", "image", "precision", "recall"]);
  assert.equal((withText[0] as unknown as Record<string, unknown>).expectedText, undefined);
});

test("summarizeOcrPages reports nothing rather than an empty table", () => {
  assert.equal(summarizeOcrPages(undefined), undefined);
  assert.equal(summarizeOcrPages([]), undefined);
  // No filename means no row to render: an unlabelled page cannot be put in a
  // column headed "page".
  assert.equal(summarizeOcrPages([{ prf: { f1: 1 } }, { image: 7, cer: 0 }]), undefined);
  // A row that exists but has unreadable scores still renders — `fx()` prints "—"
  // per cell, which is honest; dropping the page would hide it from the table.
  const partial = summarizeOcrPages([{ image: "a.png", prf: { f1: Number.NaN } }])!;
  assert.equal(partial.length, 1);
  assert.equal(partial[0]!.f1, undefined);
  assert.equal(partial[0]!.cer, undefined);
});

test("modelSweepFinding stays silent on a single point, and on unsized ones", () => {
  const cands = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: CANDIDATES },
  });
  // One candidate is a baseline, not a sweep — and saying "sweep" would overclaim.
  assert.equal(modelSweepFinding(cands.slice(0, 1)), null);
  assert.equal(modelSweepFinding([]), null);
  assert.equal(
    modelSweepFinding(cands.slice(0, 2).map((c) => ({ ...c, sizeMB: null }))),
    null
  );
  // Two candidates of one architecture still get the fp32/q8 line; two of
  // different architectures with no matching pair get no quantisation claim.
  const pair = modelSweepFinding(cands.filter((c) => c.model.includes("detr")))!;
  assert.match(pair, /detr-resnet-50 q8 is 1\.25x SLOWER than fp32/);
  const noPair = modelSweepFinding(cands.filter((c) => c.dtype === "q8"))!;
  assert.ok(!/fp32 vs q8/.test(noPair));
  assert.match(noPair, /Size spans 4\.47x/); // 41.1 / 9.2
});

test("formatModelCandidate prints all four resource axes, GPU included as n/a", () => {
  const [smallest] = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: CANDIDATES },
  });
  assert.equal(
    formatModelCandidate(smallest),
    "Xenova/yolos-tiny q8 — 9.2MB, warm 1219.4ms, peak heap 44.7MB, CPU 478.1%, GPU n/a, 0 det/frame"
  );
});

// ---------------------------------------------------------------------------
// What each detector FINDS. The hand-written version of this claim quoted a
// whole-frame `cell phone` and silently became false when the fixture changed.
// ---------------------------------------------------------------------------

/** The four candidates as they measure on the committed 1920×1080 dashboard. */
const FIXTURE_CANDIDATES: Array<ArtifactRef<NodeBenchArtifact>> = [
  nodeRef("Xenova/detr-resnet-50", "fp32", 159.1, 961.09, 38.2, 547.9, 1, {
    resolution: [1920, 1080],
    topDetection: {
      type: "sensitive_candidate",
      confidence: 0.9969,
      bbox: [313, 312, 138, 150],
    },
  }),
  nodeRef("Xenova/yolos-tiny", "q8", 9.2, 1353.75, 37.9, 500, 1, {
    resolution: [1920, 1080],
    topDetection: {
      type: "sensitive_candidate",
      confidence: 0.9997,
      bbox: [320, 329, 170, 125],
    },
  }),
];

test("readModelCandidates carries the resolution and the top detection through", () => {
  const cands = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: FIXTURE_CANDIDATES },
  });
  const detr = cands.find((c) => c.model.includes("detr"))!;
  assert.deepEqual(detr.resolution, [1920, 1080]);
  assert.equal(detr.topDetection?.type, "sensitive_candidate");
  assert.equal(detr.topDetection?.confidence, 0.9969);
  assert.deepEqual(detr.topDetection?.bbox, [313, 312, 138, 150]);
});

test("a candidate with no topDetection reads as null, not as an empty finding", () => {
  const [c] = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: [nodeRef("Xenova/yolos-tiny", "q8", 9.2, 1219, 44, 478, 0)] },
  });
  assert.equal(c.topDetection, null);
  assert.equal(c.resolution, null);
  assert.deepEqual(detectorFindings([c]), []);
  assert.equal(detectorAgreement([]), null);
});

test("detectorFindings reports each find with its share of the frame", () => {
  const findings = detectorFindings(
    readModelCandidates({ runtime: NODE_RUNTIME, artifacts: { nodeBenches: FIXTURE_CANDIDATES } })
  );
  assert.equal(findings.length, 2);
  const detr = findings.find((f) => f.model === "detr-resnet-50")!;
  // 138 * 150 = 20,700 px of 1920 * 1080 = 2,073,600 → 1.0%. A ~1% box is a
  // localized object; the previous fixture's 96% box was the display itself.
  assert.equal(detr.framePercent, 1);
  assert.ok(
    findings.every((f) => f.framePercent !== null && f.framePercent < 5),
    "every box must be a small fraction of the frame, not the frame"
  );
  assert.equal(detr.bboxOmitted, null);
});

test("detectorAgreement states agreement, the confidence range and the frame share", () => {
  const findings = detectorFindings(
    readModelCandidates({ runtime: NODE_RUNTIME, artifacts: { nodeBenches: FIXTURE_CANDIDATES } })
  );
  const s = detectorAgreement(findings)!;
  assert.match(s, /All 2 candidates report the same top-detection type/);
  assert.match(s, /sensitive_candidate/);
  assert.match(s, /0\.9969–0\.9997 confidence/);
  // Both boxes round to 1.0% here, so a single figure is the honest rendering.
  assert.match(s, /Each box covers 1% of the frame\./);
});

test("detectorAgreement reports a range once the frame shares actually differ", () => {
  const s = detectorAgreement(
    detectorFindings(
      readModelCandidates({
        runtime: NODE_RUNTIME,
        artifacts: {
          nodeBenches: [
            ...FIXTURE_CANDIDATES,
            nodeRef("Xenova/detr-resnet-50", "q8", 41.1, 1044.41, 41.7, 500, 1, {
              resolution: [1920, 1080],
              topDetection: {
                type: "sensitive_candidate",
                confidence: 0.9953,
                bbox: [308, 302, 158, 168],
              },
            }),
          ],
        },
      })
    )
  )!;
  assert.match(s, /All 3 candidates/);
  assert.match(s, /Each box covers 1–1\.3% of the frame\./);
});

test("detectorAgreement says DISAGREE rather than papering over a split", () => {
  const findings = detectorFindings(
    readModelCandidates({
      runtime: NODE_RUNTIME,
      artifacts: {
        nodeBenches: [
          FIXTURE_CANDIDATES[0],
          nodeRef("Xenova/yolos-tiny", "q8", 9.2, 1353, 37.9, 500, 1, {
            resolution: [1920, 1080],
            topDetection: { type: "ui_element", confidence: 0.71, bbox: [0, 0, 1920, 1080] },
          }),
        ],
      },
    })
  );
  const s = detectorAgreement(findings)!;
  assert.match(s, /DISAGREE/);
  assert.match(s, /`sensitive_candidate`, `ui_element`/);
});

test("a malformed or degenerate bbox reads as no box instead of rendering NaN", () => {
  const cands = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: {
      nodeBenches: [
        nodeRef("Xenova/detr-resnet-50", "fp32", 159.1, 900, 38, 500, 1, {
          resolution: [1920, 1080],
          // Zero area: a point, not a region.
          topDetection: { type: "sensitive_candidate", confidence: 0.9, bbox: [10, 10, 0, 0] },
        }),
        nodeRef("Xenova/yolos-tiny", "q8", 9.2, 1000, 37, 500, 1, {
          resolution: [1920, 1080],
          // Wrong types where numbers belong.
          topDetection: {
            type: "sensitive_candidate",
            confidence: 0.9,
            bbox: ["a", 1, 2, 3] as unknown as [number, number, number, number],
          },
        }),
      ],
    },
  });
  for (const c of cands) {
    assert.equal(c.topDetection?.bbox, undefined);
  }
  const findings = detectorFindings(cands);
  assert.ok(
    findings.every((f) => f.bbox === null && f.framePercent === null),
    "a bad box must not become a percentage"
  );
});

test("a bbox measured on an operator-supplied image is withheld, with the reason", () => {
  const [c] = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: {
      nodeBenches: [
        nodeRef("Xenova/detr-resnet-50", "fp32", 159.1, 900, 38, 500, 1, {
          resolution: [4032, 3024],
          topDetection: {
            type: "sensitive_candidate",
            confidence: 0.99,
            bboxOmitted: "non-default image: a box on an operator-supplied image can locate a real person in it",
          },
        }),
      ],
    },
  });
  const [f] = detectorFindings([c]);
  assert.equal(f.bbox, null);
  assert.equal(f.framePercent, null);
  assert.match(f.bboxOmitted!, /can locate a real person/);
});

test("candidateResolutions collapses agreeing rows and exposes a mix", () => {
  const same = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: { nodeBenches: FIXTURE_CANDIDATES },
  });
  assert.deepEqual(candidateResolutions(same), ["1920×1080"]);
  const mixed = readModelCandidates({
    runtime: NODE_RUNTIME,
    artifacts: {
      nodeBenches: [
        FIXTURE_CANDIDATES[0],
        nodeRef("Xenova/yolos-tiny", "fp32", 25, 1232.56, 41.7, 482.2, 0, {
          resolution: [1920, 1020],
        }),
      ],
    },
  });
  assert.equal(candidateResolutions(mixed).length, 2);
  assert.deepEqual(candidateResolutions([]), []);
});

test("modelSweepFinding names the shared input before dividing any latencies", () => {
  const s = modelSweepFinding(
    readModelCandidates({ runtime: NODE_RUNTIME, artifacts: { nodeBenches: FIXTURE_CANDIDATES } })
  )!;
  assert.match(s, /^All 2 rows were measured on the same 1920×1080 input\./);
  assert.equal(/WORKLOAD MISMATCH/.test(s), false);
});

test("modelSweepFinding refuses to let a stale row pass as a backend result", () => {
  // Exactly the state the repo was in after the fixture swap: one candidate still
  // measured on the 1920×1020 image the repo no longer ships. The ratio is still
  // printed - it is a real division of two real numbers - but it is labelled.
  const s = modelSweepFinding(
    readModelCandidates({
      runtime: NODE_RUNTIME,
      artifacts: {
        nodeBenches: [
          FIXTURE_CANDIDATES[0],
          nodeRef("Xenova/yolos-tiny", "fp32", 25, 1232.56, 41.7, 482.2, 0, {
            resolution: [1920, 1020],
          }),
        ],
      },
    })
  )!;
  assert.match(s, /^WORKLOAD MISMATCH/);
  assert.match(s, /1920×1020/);
  assert.match(s, /1920×1080/);
  assert.match(s, /npm run bench:node/);
});

test("modelSweepFinding admits when no row records its input at all", () => {
  const s = modelSweepFinding(
    readModelCandidates({ runtime: NODE_RUNTIME, artifacts: { nodeBenches: CANDIDATES } })
  )!;
  assert.match(s, /^The artifacts record no input resolution/);
  assert.match(s, /unchecked assumption/);
});

test("R6 covers both sweep axes and names every model candidate", () => {
  const r6 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, nodeBenches: CANDIDATES },
  }).find((r) => r.id === "R6")!;
  assert.equal(r6.status, "PASS");
  assert.match(r6.requirement, /resolution \+ model size/);
  assert.match(r6.evidence, /Resolution sweep with 4 points \+ knee/);
  assert.match(r6.evidence, /Model-size sweep: 4 candidates on one machine and one image/);
  assert.match(r6.evidence, /Xenova\/yolos-tiny q8 9\.2MB\/1219\.4ms/);
  assert.match(r6.evidence, /Xenova\/detr-resnet-50 fp32 159\.1MB\/749\.9ms/);
  assert.match(r6.evidence, /Size spans 17\.29x/);
  assert.match(r6.source, /4 node-\*\.json candidates/);
});

test("R6 says the model axis is a single baseline when it is one", () => {
  const r6 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, nodeBenches: [CANDIDATES[0]] },
  }).find((r) => r.id === "R6")!;
  assert.equal(r6.status, "PASS"); // the resolution sweep is what R6 requires
  assert.match(r6.evidence, /Model-size sweep limited to a single Node candidate/);
  assert.ok(!/Size spans/.test(r6.evidence));
  assert.ok(!/node-\*\.json candidates/.test(r6.source));
});

test("R7 reports every candidate, not just the primary bench", () => {
  const r7 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, nodeBenches: CANDIDATES, browserBenches: REAL_CELLS },
  }).find((r) => r.id === "R7")!;
  assert.equal(r7.status, "PASS");
  assert.match(r7.evidence, /All 4 candidates, same machine and image:/);
  assert.match(r7.evidence, /Xenova\/detr-resnet-50 q8 — 41\.1MB, warm 938\.3ms, peak heap 32\.7MB, CPU 563\.1%, GPU n\/a, 1 det\/frame/);
  assert.match(r7.source, /4 node-\*\.json candidates/);
  // The primary bench line is still there — the candidate table adds, not replaces.
  assert.match(r7.evidence, /Node: modelSizeMB 25, peakHeapMB 41\.7, cpu% 482\.2/);
  // …and the Node table is never implied to be a browser measurement. "on both
  // browsers" is answered by naming which candidate ran in which cell, with the
  // reason the other three numbers cannot follow it into a page.
  assert.match(
    r7.evidence,
    /Xenova\/detr-resnet-50 in chrome\/wasm, chrome\/webgpu, firefox\/wasm, firefox\/webgpu/
  );
  assert.match(r7.evidence, /CPU share is not exposed at all/);
  assert.match(r7.evidence, /is the Node sweep, not a browser measurement/);
});

test("R7 makes no browser-candidate claim with no saved cells", () => {
  const r7 = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, nodeBenches: CANDIDATES },
  }).find((r) => r.id === "R7")!;
  assert.ok(!/In a browser, where only JS heap is readable/.test(r7.evidence));
  assert.match(r7.evidence, /All 4 candidates, same machine and image:/);
});

test("the report carries the candidate table with its own provenance", () => {
  const report = buildVerificationReport(
    { runtime: NODE_RUNTIME, artifacts: { ...FULL_ARTIFACTS, nodeBenches: CANDIDATES } },
    "2026-08-29T00:00:00.000Z"
  );
  const mc = report.artifacts.modelCandidates;
  assert.equal(mc.provenance, "artifact");
  assert.equal(mc.count, 4);
  assert.equal(mc.rows[0].sizeMB, 9.2); // smallest first, as printed
  assert.match(mc.finding!, /quantisation buys download size, not speed/);
  assert.match(mc.note, /no runtime exposes GPU bytes-in-use/);

  const none = buildVerificationReport(
    { runtime: NODE_RUNTIME, artifacts: FULL_ARTIFACTS },
    "2026-08-29T00:00:00.000Z"
  ).artifacts.modelCandidates;
  assert.equal(none.provenance, "not-available");
  assert.equal(none.count, 0);
  assert.equal(none.finding, null);
  assert.deepEqual(none.rows, []);
});

// --- next steps ------------------------------------------------------------
//
// nextStepsFor() is the single source of the "what do I do now" guidance for two
// callers (the verify:matrix footer and the generated docs/vision/role4-status.md
// section 13). The failure mode these tests exist to prevent is a stale
// instruction: telling someone to capture holdout pages after they captured
// them. So the contract under test is that every string is derived from an open
// row, never from a list someone typed.

function stepRow(id: string, status: ReqStatus): RequirementRow {
  return { id, requirement: `requirement ${id}`, status, evidence: "", source: "" };
}

function stepCell(status: ReqStatus): BrowserMatrixRow {
  return {
    browser: "firefox",
    backend: "webgpu",
    status,
    provenance: "not-available",
    detail: "",
    workload: "not measured",
    supersededWorkload: false,
  };
}

test("nextStepsFor returns nothing when every row passes", () => {
  const rows = ["R1", "R4", "R15"].map((id) => stepRow(id, "PASS"));
  assert.deepEqual(nextStepsFor(rows), []);
  assert.deepEqual(nextStepsFor(rows, [stepCell("PASS")]), []);
});

test("nextStepsFor skips NOT_APPLICABLE as well as PASS", () => {
  const rows = [stepRow("R15", "NOT_APPLICABLE"), stepRow("R16", "PASS")];
  assert.deepEqual(nextStepsFor(rows), []);
});

test("nextStepsFor emits one step per open row, in row order", () => {
  const steps = nextStepsFor([
    stepRow("R5", "NOT_VERIFIED"),
    stepRow("R3", "PARTIAL"),
    stepRow("R16", "NOT_VERIFIED"),
  ]);
  assert.deepEqual(steps, ["npm run roi:bench", "npm run context:eval", "npm run stress:eval"]);
});

test("nextStepsFor de-duplicates rows that share one instruction", () => {
  // R1/R2/R9/R13 are all closed by the same single browser capture, and R3/R8 by
  // the same eval. Four identical lines in the footer would read as four jobs.
  const steps = nextStepsFor(
    ["R1", "R2", "R9", "R13", "R3", "R8"].map((id) => stepRow(id, "NOT_VERIFIED"))
  );
  assert.equal(steps.length, 2);
  assert.equal(steps[0], NEXT_STEPS.R1);
  assert.equal(steps[1], "npm run context:eval");
});

test("nextStepsFor adds the browser capture when a cell is open but every row passes", () => {
  // The rows can all be PASS off saved Chrome artifacts while a Firefox cell is
  // still empty. Without this branch the footer would say "nothing to do".
  const rows = [stepRow("R1", "PASS"), stepRow("R9", "PASS")];
  assert.deepEqual(nextStepsFor(rows, [stepCell("PASS"), stepCell("NOT_VERIFIED")]), [
    NEXT_STEPS.R1,
  ]);
});

test("nextStepsFor does not repeat the capture step it already emitted for a row", () => {
  const steps = nextStepsFor([stepRow("R2", "NOT_VERIFIED")], [stepCell("PARTIAL")]);
  assert.deepEqual(steps, [NEXT_STEPS.R1]);
});

test("an open row with no mapped instruction contributes no blank line", () => {
  assert.deepEqual(nextStepsFor([stepRow("R10", "NOT_VERIFIED")]), []);
});

test("R4's step names the browser-only step, since no Node run can close it", () => {
  const [step] = nextStepsFor([stepRow("R4", "PARTIAL")]);
  assert.match(step, /Live face \(MediaPipe\)/);
  assert.match(step, /no Node run can ever do/);
  // 0 boxes closing the row is the part people get wrong; keep it in the guidance.
  assert.match(step, /0 boxes/);
});

test("R15's step quotes the same page floor the matrix enforces", () => {
  const [step] = nextStepsFor([stepRow("R15", "PARTIAL")]);
  assert.match(step, new RegExp(`${HOLDOUT_MIN_PAGES} third-party pages`));
});

test("the live matrix and its next steps agree — no step for a PASS row", () => {
  const rows = buildRequirementMatrix({
    runtime: NODE_RUNTIME,
    artifacts: { ...FULL_ARTIFACTS, nodeBenches: CANDIDATES },
  });
  const steps = nextStepsFor(rows);
  for (const r of rows) {
    if (r.status !== "PASS" || !NEXT_STEPS[r.id]) continue;
    assert.ok(
      !steps.includes(NEXT_STEPS[r.id]),
      `${r.id} is PASS but its instruction is still being printed`
    );
  }
});

// --- line endings: the staleness gate must judge content, not encoding -------
//
// `core.autocrlf=true` (this repo, and the Windows default) means git stores LF
// and checks out CRLF, while `status:doc` writes LF. Before these helpers existed,
// `status:doc --check` on a FRESH CLONE reported all five generated docs as STALE
// at line 1 and told the reader to run `evidence:collect`, which cannot fix an
// encoding difference — so gate step 6/7 failed for every teammate who cloned on
// Windows, and the real staleness signal became noise. Reproduced before fixing.

test("normalizeEol makes a CRLF checkout equal to the LF the generator wrote", () => {
  const generated = "# Title\n\nline one\nline two\n";
  const checkedOut = generated.replace(/\n/g, "\r\n");
  assert.notEqual(checkedOut, generated); // the bytes really do differ
  assert.equal(normalizeEol(checkedOut), generated);
  assert.equal(normalizeEol(generated), generated); // idempotent on LF
  assert.equal(normalizeEol(normalizeEol(checkedOut)), generated);
});

test("normalizeEol leaves a lone CR and real content alone", () => {
  // Only CRLF pairs are collapsed: a bare \r inside a line is content, and
  // stripping it would edit the document while claiming to compare it.
  assert.equal(normalizeEol("a\rb"), "a\rb");
  assert.equal(normalizeEol("a\r\r\nb"), "a\r\nb"); // the pair goes, the extra CR stays
  assert.equal(normalizeEol(""), "");
});

test("normalizeEol does not hide a genuine difference", () => {
  // The half that matters: the gate exists to catch a hand-typed number. A fix
  // for the encoding false-alarm that also swallowed this would be worse than the
  // bug, so it is asserted rather than assumed.
  const want = "**As of 2026-08-30:** 15 PASS · 1 PARTIAL\n";
  const drifted = "**As of 2026-08-30:** 14 PASS · 1 PARTIAL\r\n";
  assert.notEqual(normalizeEol(drifted), want);
});

test("dominantEol reads the style the file on disk actually uses", () => {
  assert.equal(dominantEol("a\nb\nc\n"), "\n");
  assert.equal(dominantEol("a\r\nb\r\nc\r\n"), "\r\n");
  // A file with no newline at all, and an empty one: the generator's own form.
  assert.equal(dominantEol("single line"), "\n");
  assert.equal(dominantEol(""), "\n");
  // Mixed: majority wins, and a tie resolves to LF rather than converting a file
  // nobody asked to convert.
  assert.equal(dominantEol("a\r\nb\r\nc\n"), "\r\n");
  assert.equal(dominantEol("a\r\nb\n"), "\n");
});

test("withEolOf preserves the checked-out style, so a rewrite is not a change", () => {
  const content = "line one\nline two\n";
  assert.equal(withEolOf(content, "old\r\ntext\r\n"), "line one\r\nline two\r\n");
  assert.equal(withEolOf(content, "old\ntext\n"), content);
  // A file that does not exist yet gets LF — the form status:doc renders in.
  assert.equal(withEolOf(content, null), content);
  // Round trip: what is written back always normalizes to what was compared.
  for (const existing of ["x\r\ny\r\n", "x\ny\n", null]) {
    assert.equal(normalizeEol(withEolOf(content, existing)), content);
  }
});
