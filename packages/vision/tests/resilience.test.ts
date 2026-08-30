/**
 * Resilience: what Role 4 does when the input and the environment are REALISTIC
 * rather than ideal.
 *
 * The happy-path tests live next door (perception.test.ts, vision-engine.test.ts)
 * and assume every stage answers. These cover what a real session actually
 * produces — an OCR worker that dies mid-run, a MediaPipe bundle that 404s
 * behind a proxy, a WebGPU device lost when a laptop switches GPUs, a stage that
 * never returns, a 1x1 frame, a page with no text at all — and assert the one
 * property that matters for metric 1: the frame is still DELIVERED, and it says
 * what is missing from it. An empty answer and an unanswered question must never
 * look the same to Role 5.
 *
 * The last two groups are about a session rather than a bad frame. TEARDOWN: a
 * benchmark loads one model and exits, so no measurement it takes can show a leak;
 * a real tab navigates, re-initializes, and demotes backends. Each of those
 * replaces a live ONNX session, and a replaced session that nothing can reach again
 * is a metric-4 cost that only shows up in a long session. SHAPE: a real page is
 * dense (hundreds of OCR lines, not one) and a real agent loop overlaps frames, so
 * the per-frame guarantees above are re-asserted at that shape rather than assumed
 * to scale.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { VisionPipeline, type StageFailure } from "../src/perception.js";
import {
  VisionEngine,
  type Detector,
  type ResolvedBackend,
} from "../src/vision-engine.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { createDefaultPipeline } from "../src/index.js";
import type { ImageEmbedder } from "../src/vit-classifier.js";
import {
  perceptionToVisualContext,
  toVisualContext,
  validateVisualContext,
  type VisualContext,
} from "../src/visual-context.js";
import type { Recognizer } from "../src/ocr.js";
import type { RawVisionDetection } from "../src/vision-adapter.js";
import type { FaceDetector } from "../src/face-detection.js";
import type { BBox } from "../../shared/interop.js";

const LAPTOP: RawVisionDetection[] = [
  { label: "laptop", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 20, ymax: 10 } },
];

const okEngine = () =>
  new VisionEngine({ createDetector: async () => async () => LAPTOP });

/** An engine that LOADS fine and then fails at inference — "device lost". */
const throwingEngine = (message: string) =>
  new VisionEngine({
    createDetector: async () => async () => {
      throw new Error(message);
    },
  });

const okRecognizer = (text = "hello"): Recognizer => async () => ({
  lines: [{ text, confidence: 0.9, bbox: [10, 200, 80, 20] as BBox, words: [] }],
});

const throwingFaces: FaceDetector = async () => {
  throw new Error("mediapipe wasm bundle 404");
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const FRAME = { width: 1000, height: 1000 };

// --- F1: per-stage failure isolation ---------------------------------------

test("a failing vision stage degrades the frame instead of discarding it", async () => {
  const engine = throwingEngine("GPUDevice was lost");
  await engine.initialize();
  const pipeline = new VisionPipeline({
    engine,
    recognizer: okRecognizer("account number"),
  });

  const res = await pipeline.perceive("screen.png");

  // The OCR text survived: one bad stage no longer costs the whole frame.
  assert.deepEqual(
    res.detections.map((d) => d.type),
    ["text"]
  );
  assert.equal(res.stageFailures.length, 1);
  assert.equal(res.stageFailures[0].stage, "vision");
  assert.equal(res.stageFailures[0].reason, "error");
  assert.match(res.stageFailures[0].message, /GPUDevice was lost/);
  assert.equal(res.stageFailures[0].timeoutMs, undefined);
  // A failed stage still reports the ms it burned: a 0 here would hide exactly
  // the cost the caller needs to see.
  assert.ok(Number.isFinite(res.timings.visionMs));
});

test("a failing OCR stage leaves the vision boxes intact", async () => {
  const engine = okEngine();
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: async () => {
      throw new Error("worker terminated");
    },
  }).perceive("screen.png");

  assert.deepEqual(
    res.detections.map((d) => d.type),
    ["ui_element"]
  );
  assert.deepEqual(
    res.stageFailures.map((f) => f.stage),
    ["ocr"]
  );
});

test("a failing face stage is recorded and the rest of the frame survives", async () => {
  const engine = okEngine();
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: okRecognizer(),
    faceDetector: throwingFaces,
  }).perceive("screen.png");

  assert.equal(res.detections.length, 2);
  assert.deepEqual(
    res.stageFailures.map((f) => f.stage),
    ["face"]
  );
  assert.match(res.stageFailures[0].message, /404/);
});

test("a healthy frame reports an empty stageFailures, not a missing one", async () => {
  const engine = okEngine();
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: okRecognizer(),
  }).perceive("screen.png");
  assert.deepEqual(res.stageFailures, []);
});

test("every stage failing still yields a frame, with one failure each", async () => {
  const engine = throwingEngine("boom-vision");
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: async () => {
      throw new Error("boom-ocr");
    },
    faceDetector: throwingFaces,
    pageTypeClassifier: {
      model: "fake-clip",
      backend: "cpu",
      dtype: "fp32",
      classify: async () => {
        throw new Error("boom-vit");
      },
    },
  }).perceive("screen.png");

  assert.deepEqual(res.detections, []);
  assert.deepEqual(res.stageFailures.map((f) => f.stage).sort(), [
    "face",
    "ocr",
    "pageType",
    "vision",
  ]);
  assert.equal(res.pageTypePrior, undefined);
  // The one thing an all-stages-down frame must never resemble: a clean,
  // genuinely empty screen. That distinction is this array's whole job.
  assert.equal(res.stageFailures.length, 4);
});

test("a stage that throws a non-Error is still reported", async () => {
  const res = await new VisionPipeline({
    recognizer: async () => {
      throw "just a string";
    },
  }).perceive("screen.png");
  assert.equal(res.stageFailures[0].message, "just a string");
  assert.equal(res.stageFailures[0].reason, "error");
});

// --- F3: latency budgets ----------------------------------------------------

test("a stage over its budget is recorded as a timeout and contributes nothing", async () => {
  const engine = okEngine();
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: async () => {
      await sleep(80);
      return { lines: [] };
    },
  }).perceive("screen.png", { stageTimeoutMs: 5 });

  assert.deepEqual(
    res.detections.map((d) => d.type),
    ["ui_element"]
  );
  assert.equal(res.stageFailures.length, 1);
  assert.equal(res.stageFailures[0].stage, "ocr");
  assert.equal(res.stageFailures[0].reason, "timeout");
  assert.equal(res.stageFailures[0].timeoutMs, 5);
  assert.match(res.stageFailures[0].message, /5 ms budget/);
});

test("a per-stage budget applies only to the stage it names", async () => {
  const engine = okEngine();
  await engine.initialize();
  const slowOcr: Recognizer = async () => {
    await sleep(40);
    return {
      lines: [{ text: "slow", confidence: 0.9, bbox: [0, 0, 10, 10] as BBox, words: [] }],
    };
  };
  // The budget names a stage that is not even configured here: nothing may be cut.
  const res = await new VisionPipeline({ engine, recognizer: slowOcr }).perceive(
    "screen.png",
    { stageTimeoutMs: { face: 1 } }
  );
  assert.deepEqual(res.stageFailures, []);
  assert.equal(res.detections.length, 2);
  assert.ok(res.timings.ocrMs >= 30);
});

test("a non-positive or non-finite budget means no budget", async () => {
  const slow = (): Recognizer => async () => {
    await sleep(20);
    return { lines: [] };
  };
  for (const budget of [0, -5, Number.NaN, Number.POSITIVE_INFINITY]) {
    const res = await new VisionPipeline({ recognizer: slow() }).perceive("s.png", {
      stageTimeoutMs: budget,
    });
    assert.deepEqual(res.stageFailures, [], `budget ${budget} should be ignored`);
  }
});

// --- F2: runtime backend demotion ------------------------------------------
// initialize() already falls back when the model cannot LOAD. These cover the
// case that only realistic use produces: the load succeeded and the DEVICE dies
// afterwards.

/** A factory whose detectors fail inference on the listed backends. */
function backendFactory(failOn: ResolvedBackend[], message = "GPUDevice lost") {
  const calls: Array<{ backend: ResolvedBackend; dtype: string }> = [];
  const createDetector = async (r: {
    backend: ResolvedBackend;
    dtype: string;
  }): Promise<Detector> => {
    calls.push({ backend: r.backend, dtype: r.dtype });
    return async () => {
      if (failOn.includes(r.backend)) throw new Error(message);
      return LAPTOP;
    };
  };
  return { calls, createDetector };
}

test("a lost WebGPU device demotes to WASM, and the result names the backend that answered", async () => {
  const { calls, createDetector } = backendFactory(["webgpu"]);
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu",
    createDetector,
  });
  assert.equal(await engine.initialize(), "webgpu");

  const res = await engine.detect("screen.png");

  assert.equal(res.backend, "wasm"); // never the backend that failed
  assert.equal(res.demotedFrom, "webgpu");
  assert.equal(res.detections.length, 1);
  assert.equal(engine.resolvedBackend, "wasm");
  assert.deepEqual(engine.backendDemotion, {
    from: "webgpu",
    to: "wasm",
    dtype: "fp32",
    reason: "GPUDevice lost",
  });
  // fp16 existed for WebGPU; carrying it onto WASM is how a "fallback" fails twice.
  assert.deepEqual(calls, [
    { backend: "webgpu", dtype: "fp16" },
    { backend: "wasm", dtype: "fp32" },
  ]);
});

test("only one demotion is attempted: a second failure is reported, not retried forever", async () => {
  const { calls, createDetector } = backendFactory(["webgpu", "wasm"]);
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu",
    createDetector,
  });
  await engine.initialize();

  // The ORIGINAL error is what surfaces — not a misleading second one from the
  // rescue attempt.
  await assert.rejects(
    () => engine.detect("screen.png"),
    /Inference failed on backend "webgpu"/
  );
  assert.equal(calls.length, 2); // load + exactly one demotion attempt
  assert.equal(engine.backendDemotion, null); // the retry failed: nothing to claim
  assert.equal(engine.resolvedBackend, "webgpu");

  await assert.rejects(() => engine.detect("screen.png"), /Inference failed/);
  assert.equal(calls.length, 2); // and it does not reload the model every frame
});

test("a WASM failure does not demote — there is nowhere safer to go", async () => {
  const { calls, createDetector } = backendFactory(["wasm"]);
  const engine = new VisionEngine({ resolveBackend: async () => "wasm", createDetector });
  await engine.initialize();
  await assert.rejects(
    () => engine.detect("screen.png"),
    /Inference failed on backend "wasm"/
  );
  assert.equal(calls.length, 1);
  assert.equal(engine.backendDemotion, null);
});

test("an explicitly configured dtype survives the demotion", async () => {
  const { calls, createDetector } = backendFactory(["webgpu"]);
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu",
    createDetector,
    dtype: "q8",
  });
  await engine.initialize();
  await engine.detect("screen.png");
  assert.deepEqual(
    calls.map((c) => c.dtype),
    ["q8", "q8"]
  );
  assert.equal(engine.resolvedDtype, "q8");
});

test("concurrent initialize() calls share one model load", async () => {
  let loads = 0;
  const engine = new VisionEngine({
    createDetector: async () => {
      loads += 1;
      await sleep(10);
      return async () => LAPTOP;
    },
  });
  const backends = await Promise.all([
    engine.initialize(),
    engine.initialize(),
    engine.initialize(),
  ]);
  // Three concurrent frames must not each pull a 159 MB model (metric 4).
  assert.equal(loads, 1);
  assert.deepEqual(backends, ["cpu", "cpu", "cpu"]);
  // A later, deliberate re-initialize still reloads — the memo is per-flight,
  // not a permanent cache.
  await engine.initialize();
  assert.equal(loads, 2);
});

// --- F5: the OCR worker is genuinely lazy ----------------------------------

test("the tesseract recognizer creates nothing until used, and refuses use after terminate", async () => {
  // Construction is pure bookkeeping now: no worker, no CDN fetch, no network.
  // If it were still eager, this test could not run offline at all.
  const { recognizer, terminate } = await createTesseractRecognizer();
  await terminate(); // a no-op, because nothing was ever created
  await assert.rejects(() => recognizer("screen.png"), /was terminated/);
});

// --- F6: teardown releases what a real session actually holds ----------------
//
// A bench run loads once and exits, so nothing it measures can show a leak. A real
// session navigates, re-initializes, and demotes backends — and every one of those
// used to drop an ONNX session that no code path could reach again. These tests
// assert the handles are reachable and that a teardown does not stop at the first
// component that refuses to go quietly.

/** A detector that records whether it was disposed, and how often. */
function countingDetector(detections = LAPTOP) {
  const calls = { dispose: 0 };
  const detector: Detector = async () => detections;
  detector.dispose = async () => {
    calls.dispose += 1;
  };
  return { detector, calls };
}

test("VisionEngine.dispose releases the detector and leaves the engine reloadable", async () => {
  const first = countingDetector();
  const second = countingDetector();
  let nth = 0;
  const engine = new VisionEngine({
    createDetector: async () => (nth++ === 0 ? first.detector : second.detector),
  });

  await engine.initialize();
  assert.equal(engine.isInitialized(), true);
  await engine.dispose();

  assert.equal(first.calls.dispose, 1);
  // Cleared, not dead: dispose() is a return to the pre-initialize state, so a
  // caller that disposes on navigation and comes back gets a normal fresh load.
  assert.equal(engine.isInitialized(), false);
  assert.equal(engine.resolvedBackend, null);
  assert.equal(engine.resolvedDtype, null);
  await assert.rejects(() => engine.detect("screen.png"), /before initialize/);

  await engine.initialize();
  assert.equal(engine.isInitialized(), true);
  assert.equal(second.calls.dispose, 0);
});

test("dispose is idempotent, and harmless on an engine that never loaded", async () => {
  const { detector, calls } = countingDetector();
  const engine = new VisionEngine({ createDetector: async () => detector });
  await engine.dispose(); // never initialized
  assert.equal(calls.dispose, 0);
  await engine.initialize();
  await engine.dispose();
  await engine.dispose();
  // The second call finds nothing loaded rather than disposing the same session
  // twice — freeing an already-freed WebGPU buffer is not a benign operation.
  assert.equal(calls.dispose, 1);
});

test("re-initializing frees the session it replaces, but only once the new one loads", async () => {
  const first = countingDetector();
  const { detector: replacement, calls: secondCalls } = countingDetector();
  let nth = 0;
  const engine = new VisionEngine({
    createDetector: async () => {
      nth += 1;
      if (nth === 2) throw new Error("network died mid-reload");
      return nth === 1 ? first.detector : replacement;
    },
  });

  await engine.initialize();
  // A reload that fails must leave the WORKING detector working: freeing it here
  // would turn a failed refresh into a dead engine.
  await assert.rejects(() => engine.initialize(), /network died/);
  assert.equal(first.calls.dispose, 0);
  assert.equal(engine.isInitialized(), true);
  assert.deepEqual((await engine.detect("screen.png")).detections.length, 1);

  await engine.initialize();
  assert.equal(first.calls.dispose, 1);
  assert.equal(secondCalls.dispose, 0);
});

test("a demotion frees the WebGPU session it walked away from", async () => {
  // The realistic path: WebGPU loads, the device is lost at inference, WASM takes
  // over. The dead session still holds its buffers until someone releases it.
  const dead = countingDetector();
  dead.detector = Object.assign(
    async () => {
      throw new Error("device lost");
    },
    { dispose: dead.detector.dispose }
  ) as Detector;
  const live = countingDetector();
  const backends: ResolvedBackend[] = [];
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu",
    createDetector: async ({ backend }) => {
      backends.push(backend);
      return backend === "webgpu" ? dead.detector : live.detector;
    },
  });

  await engine.initialize();
  const res = await engine.detect("screen.png");
  assert.deepEqual(backends, ["webgpu", "wasm"]);
  assert.equal(res.backend, "wasm");
  assert.equal(dead.calls.dispose, 1);
  assert.equal(live.calls.dispose, 0);
});

test("a detector whose dispose throws does not break the demotion that replaced it", async () => {
  // A lost device can make its own teardown fail. The frame still has to land.
  const angry: Detector = Object.assign(
    async () => {
      throw new Error("device lost");
    },
    {
      dispose: async () => {
        throw new Error("cannot free a destroyed device");
      },
    }
  );
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu",
    createDetector: async ({ backend }) =>
      backend === "webgpu" ? angry : async () => LAPTOP,
  });
  await engine.initialize();
  const res = await engine.detect("screen.png");
  assert.equal(res.backend, "wasm");
  assert.equal(res.detections.length, 1);
  assert.equal(engine.backendDemotion?.to, "wasm");
});

test("a plain function is still a valid Detector — dispose is optional", async () => {
  // Every DI fake in this suite is a bare async function. If dispose were required
  // the seam would only accept the production detector, which is the opposite of
  // what it is for.
  const engine = new VisionEngine({ createDetector: async () => async () => LAPTOP });
  await engine.initialize();
  await engine.dispose();
  assert.equal(engine.isInitialized(), false);
});

test("createDefaultPipeline's dispose releases every component it loaded", async () => {
  const freed: string[] = [];
  const detector: Detector = Object.assign(async () => LAPTOP, {
    dispose: async () => void freed.push("vision"),
  });
  const embedder: ImageEmbedder = Object.assign(
    async () => new Array(512).fill(0.1),
    { dispose: async () => void freed.push("pageType") }
  );

  const { pipeline, dispose } = await createDefaultPipeline({
    engine: { createDetector: async () => detector },
    // Lazy by construction, so no worker and no network here (see F5).
    enableOcr: true,
    pageType: { createEmbedder: async () => embedder },
  });
  assert.ok(pipeline);

  await dispose();
  // Both model sessions, not just the OCR worker. This is the regression: for a
  // while `dispose` WAS the OCR terminate function, so a caller doing the right
  // thing still held the detector and the vision tower.
  assert.deepEqual(freed.sort(), ["pageType", "vision"]);
  await dispose(); // idempotent
  assert.deepEqual(freed.sort(), ["pageType", "vision"]);
});

test("one component refusing to release does not strand the others", async () => {
  const freed: string[] = [];
  const detector: Detector = Object.assign(async () => LAPTOP, {
    dispose: async () => {
      throw new Error("cannot free a destroyed device");
    },
  });
  const embedder: ImageEmbedder = Object.assign(
    async () => new Array(512).fill(0.1),
    { dispose: async () => void freed.push("pageType") }
  );

  const { dispose } = await createDefaultPipeline({
    engine: { createDetector: async () => detector },
    enableOcr: false,
    pageType: { createEmbedder: async () => embedder },
  });

  // The failure is reported — silently swallowing it would make a leak invisible —
  // but the ViT was still released, and the error says which component failed.
  await assert.rejects(dispose, (err: Error) => {
    assert.match(err.message, /could not release every component/);
    assert.match(err.message, /vision: cannot free a destroyed device/);
    return true;
  });
  assert.deepEqual(freed, ["pageType"]);
});

// --- the degradation signal reaches the agent-facing payload -----------------

test("perceptionToVisualContext carries the stage failures into context.degraded", async () => {
  const engine = throwingEngine("device lost");
  await engine.initialize();
  const result = await new VisionPipeline({
    engine,
    recognizer: okRecognizer("Aadhaar"),
  }).perceive("screen.png", { frame: FRAME });

  const context = perceptionToVisualContext(result, { frame: FRAME });
  assert.deepEqual(context.degraded?.map((f) => f.stage), ["vision"]);
  assert.deepEqual(validateVisualContext(context), []);

  // Copied, not aliased: whoever holds the context cannot rewrite the
  // PerceptionResult's record of what went wrong.
  context.degraded![0].message = "tampered";
  assert.notEqual(result.stageFailures[0].message, "tampered");
});

test("a healthy frame leaves context.degraded absent", async () => {
  const engine = okEngine();
  await engine.initialize();
  const result = await new VisionPipeline({
    engine,
    recognizer: okRecognizer(),
  }).perceive("screen.png", { frame: FRAME });
  const context = perceptionToVisualContext(result, { frame: FRAME });
  assert.equal(context.degraded, undefined);
  assert.deepEqual(validateVisualContext(context), []);
});

test("validateVisualContext rejects a degraded field that asserts nothing", () => {
  const base = toVisualContext([]);
  assert.deepEqual(validateVisualContext(base), []);

  const empty: VisualContext = { ...base, degraded: [] as StageFailure[] };
  assert.match(
    validateVisualContext(empty).join(" "),
    /degraded is present but empty/
  );

  const bogus = {
    ...base,
    degraded: [{ stage: "typo", reason: "error", message: "x" }],
  } as unknown as VisualContext;
  assert.match(validateVisualContext(bogus).join(" "), /unknown stage "typo"/);

  const malformed = {
    ...base,
    degraded: [{ stage: "ocr", reason: "nope", message: "" }],
  } as unknown as VisualContext;
  const problems = validateVisualContext(malformed).join(" ");
  assert.match(problems, /reason must be/);
  assert.match(problems, /missing message/);
});

// --- degenerate frames ------------------------------------------------------
// Real screenshots are not always 1920x1080. A 1px sliver, a 10000px-wide
// stitched capture and a canvas page with no text at all must all produce a
// VALID VisualContext — NaN in a bbox would reach the agent as `null` after
// JSON.stringify, which is the quietest possible way to be wrong.

test("a 1x1 frame produces a valid, empty VisualContext instead of NaN", async () => {
  const frame = { width: 1, height: 1 };
  const res = await new VisionPipeline({
    recognizer: okRecognizer("clipped"), // its bbox lies entirely outside a 1x1 frame
  }).perceive("screen.png", { frame });

  const context = perceptionToVisualContext(res, { frame });
  assert.deepEqual(validateVisualContext(context), []);
  assert.equal(context.elements.length, 0);
  assert.equal(context.wordCount, 0);
  assert.ok(Number.isFinite(context.pageTypeConfidence));
  // NaN and Infinity both serialize to `null`, so this is the NaN check.
  assert.ok(!JSON.stringify(context).includes("null"));
});

test("an extreme aspect ratio still clamps to valid geometry", async () => {
  const frame = { width: 10000, height: 1 };
  const res = await new VisionPipeline({}).perceive("screen.png", {
    frame,
    domHints: [
      { type: "text", bbox: [9990, 0, 100, 5], confidence: 0.7, text: "edge" },
      { type: "ui_element", bbox: [-50, -50, 10, 10] },
    ],
  });

  const context = perceptionToVisualContext(res, { frame });
  assert.deepEqual(validateVisualContext(context), []);
  for (const el of context.elements) {
    assert.ok(el.bbox.every((n) => Number.isFinite(n)));
    assert.ok(el.bbox[0] >= 0 && el.bbox[1] >= 0);
    assert.ok(el.bbox[0] + el.bbox[2] <= frame.width);
    assert.ok(el.bbox[1] + el.bbox[3] <= frame.height);
  }
});

test("a page with no text at all is a valid unknown page, not a crash", () => {
  const context = toVisualContext([], { frame: { width: 1920, height: 1080 } });
  assert.deepEqual(validateVisualContext(context), []);
  assert.equal(context.pageType, "unknown");
  assert.equal(context.wordCount, 0);
  assert.deepEqual(context.headings, []);
  assert.deepEqual(context.interactiveIds, []);
});

test("OCR lines with non-finite geometry are dropped, not propagated", async () => {
  const junk: Recognizer = async () => ({
    lines: [
      { text: "ok", confidence: 0.9, bbox: [10, 10, 50, 12] as BBox, words: [] },
      { text: "nan", confidence: 0.9, bbox: [Number.NaN, 0, 10, 10] as BBox, words: [] },
      {
        text: "inf",
        confidence: 0.9,
        bbox: [0, 0, Number.POSITIVE_INFINITY, 10] as BBox,
        words: [],
      },
      { text: "", confidence: 0.9, bbox: [0, 30, 10, 10] as BBox, words: [] },
    ],
  });
  const frame = { width: 500, height: 500 };
  const res = await new VisionPipeline({ recognizer: junk }).perceive("screen.png", {
    frame,
  });

  const context = perceptionToVisualContext(res, { frame });
  assert.deepEqual(validateVisualContext(context), []);
  const texts = context.elements.map((e) => e.text ?? "");
  assert.ok(texts.includes("ok"));
  assert.ok(!texts.includes("nan"));
  assert.ok(!texts.includes("inf"));
  assert.deepEqual(res.stageFailures, []); // junk is data, not a stage failure
});

test("DOM hints with junk geometry are dropped, not clamped into plausible boxes", async () => {
  const frame = { width: 500, height: 500 };
  const res = await new VisionPipeline({}).perceive("screen.png", {
    frame,
    domHints: [
      { type: "ui_element", bbox: [10, 10, 40, 20] }, // the only survivor
      { type: "ui_element", bbox: [0, 0, Number.POSITIVE_INFINITY, 10] },
      { type: "ui_element", bbox: [Number.NaN, 0, 10, 10] },
      { type: "ui_element", bbox: [0, 0, -30, 10] },
      { type: "ui_element", bbox: null as unknown as BBox }, // a JSON round-trip
      { type: "ui_element", bbox: [0, 0, 10] as unknown as BBox },
    ],
  });

  assert.equal(res.detections.length, 1);
  assert.deepEqual(res.detections[0].bbox, [10, 10, 40, 20]);
  const context = perceptionToVisualContext(res, { frame });
  assert.deepEqual(validateVisualContext(context), []);
});

// --- F7: the shape of a real page, not a fixture -----------------------------
//
// The fixture is one screenshot with a handful of elements. Two things about real
// input are different in kind rather than degree: a dense page produces HUNDREDS
// of OCR lines instead of one, and an agent loop produces OVERLAPPING perceive()
// calls instead of a neat sequence. Neither is a failure mode — both are the
// normal case — so what is asserted here is that the guarantees the rest of this
// file establishes for one sparse frame still hold at that shape.

/** N table-ish text lines laid out in columns, the way a data page reads. */
function denseLines(n: number, frame = { width: 1920, height: 1080 }): Recognizer {
  const perRow = 6;
  const lines = Array.from({ length: n }, (_, i) => ({
    text: `Account ${i} balance 1,234.00`,
    confidence: 0.8,
    bbox: [
      40 + (i % perRow) * 300,
      // Wraps within the frame so nothing is clamped away: this is about count,
      // not about geometry, which the degenerate-frame group already covers.
      60 + ((Math.floor(i / perRow) * 22) % (frame.height - 100)),
      240,
      18,
    ] as BBox,
    words: [],
  }));
  return async () => ({ lines });
}

test("a dense page keeps every line it recognized, and still validates", async () => {
  // A full-page capture's worth of lines. The post-inference tail is O(n^2) in the
  // dedupe pass and measures in the tens of milliseconds here — small next to the
  // 700-6000 ms the inference itself costs on the recorded cells, which is why
  // there is no element cap. A cap would silently drop elements the agent then
  // could not address, and a silent drop is the one thing this suite exists to
  // stop; if a cap is ever needed it has to arrive as a named, reported reason.
  const n = 2000;
  const frame = { width: 1920, height: 1080 };
  const engine = okEngine();
  await engine.initialize();
  const res = await new VisionPipeline({
    engine,
    recognizer: denseLines(n, frame),
  }).perceive("dense.png", { frame });

  assert.deepEqual(res.stageFailures, []);
  const texts = res.detections.filter((d) => d.type === "text");
  assert.equal(texts.length, n); // nothing thinned on the way through
  assert.ok(res.detections.some((d) => d.type === "ui_element"));

  const context = perceptionToVisualContext(res, { frame });
  assert.deepEqual(validateVisualContext(context), []);
  // Ids stay contiguous and unique at this size — the agent addresses elements by
  // them, so a collision at scale would be a wrong click, not a slow frame.
  assert.equal(context.elements.length, res.detections.length);
  assert.equal(new Set(context.elements.map((e) => e.id)).size, context.elements.length);
  assert.equal(context.elements[0].id, "v_1");
  assert.equal(context.elements.at(-1)!.id, `v_${context.elements.length}`);
  // Every interactive id resolves, and the counts describe what was emitted.
  const ids = new Set(context.elements.map((e) => e.id));
  assert.ok(context.interactiveIds.every((id) => ids.has(id)));
  assert.equal(context.counts.text, n);
});

test("overlapping perceive() calls do not contaminate each other's report", async () => {
  // An agent loop that fires the next frame before the last one resolves. perceive()
  // keeps all of its state per-call, and this is what says so: two frames in flight,
  // one of them with a failing OCR stage, and each result must carry only its own
  // failures, its own timings and its own skip reasons.
  const engine = new VisionEngine({
    createDetector: async () => async (input: unknown) => {
      await sleep(input === "slow.png" ? 25 : 1);
      return LAPTOP;
    },
  });
  await engine.initialize();
  const pipeline = new VisionPipeline({
    engine,
    // Keyed on the input so exactly one of the two frames loses its OCR.
    recognizer: async (input: unknown) => {
      if (input === "slow.png") throw new Error("worker died mid-frame");
      return { lines: [{ text: "ok", confidence: 0.9, bbox: [10, 20, 80, 20] as BBox, words: [] }] };
    },
  });

  const [slow, quick] = await Promise.all([
    // The slow frame also asks for ROI without extents, so its skip reason is
    // distinguishable from the other's absence of one.
    pipeline.perceive("slow.png", { roi: { candidates: [[1, 1, 5, 5]], cropper: (i) => i } }),
    pipeline.perceive("quick.png", { frame: FRAME }),
  ]);

  assert.equal(slow.stageFailures.length, 1);
  assert.equal(slow.stageFailures[0].stage, "ocr");
  assert.equal(slow.roiSkippedReason, "no-frame");
  assert.equal(slow.detections.filter((d) => d.type === "text").length, 0);

  assert.deepEqual(quick.stageFailures, []);
  assert.equal(quick.roiSkippedReason, undefined);
  assert.equal(quick.detections.filter((d) => d.type === "text").length, 1);
  // Both still got a vision answer, from the one shared engine.
  assert.ok(slow.detections.some((d) => d.type === "ui_element"));
  assert.ok(quick.detections.some((d) => d.type === "ui_element"));
  assert.equal(slow.backend, "cpu");
  assert.equal(quick.backend, "cpu");
});

