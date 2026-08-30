import { test } from "node:test";
import assert from "node:assert/strict";
import {
  VisionEngine,
  detectBackend,
  fallbackOrder,
  initializeVision,
  detectVision,
  isVisionInitialized,
  type Detector,
} from "../src/vision-engine.js";
import type { RawVisionDetection } from "../src/vision-adapter.js";
import { computeResizeTransform } from "../src/preprocessing.js";

// A fake detector factory that returns fixed raw detections and records the
// resolved backend/dtype it was asked to build for.
function fakeFactory(
  raw: RawVisionDetection[],
  seen?: { backend?: string; dtype?: string }
) {
  return async (resolved: { backend: string; dtype: string }): Promise<Detector> => {
    if (seen) {
      seen.backend = resolved.backend;
      seen.dtype = resolved.dtype;
    }
    return async () => raw;
  };
}

const personRaw: RawVisionDetection[] = [
  { label: "person", score: 0.97, box: { xmin: 10, ymin: 20, xmax: 110, ymax: 220 } },
];

test("detectBackend returns cpu under Node", async () => {
  assert.equal(await detectBackend("auto"), "cpu");
  assert.equal(await detectBackend("webgpu"), "cpu");
});

test("fallbackOrder puts wasm after webgpu, single-entry otherwise", () => {
  assert.deepEqual(fallbackOrder("webgpu"), ["webgpu", "wasm"]);
  assert.deepEqual(fallbackOrder("wasm"), ["wasm"]);
  assert.deepEqual(fallbackOrder("cpu"), ["cpu"]);
});

test("initialize builds a detector and reports the backend + dtype", async () => {
  const seen: { backend?: string; dtype?: string } = {};
  const engine = new VisionEngine({ createDetector: fakeFactory(personRaw, seen) });
  const backend = await engine.initialize();
  assert.equal(backend, "cpu");
  assert.equal(seen.backend, "cpu");
  assert.equal(seen.dtype, "fp32"); // cpu default dtype
  assert.ok(engine.isInitialized());
});

test("detect returns validated detections plus timing/backend/model", async () => {
  const engine = new VisionEngine({ createDetector: fakeFactory(personRaw) });
  await engine.initialize();
  const result = await engine.detect("image.png");
  assert.equal(result.detections.length, 1);
  assert.equal(result.detections[0].type, "sensitive_candidate");
  assert.deepEqual(result.detections[0].bbox, [10, 20, 100, 200]);
  assert.equal(result.backend, "cpu");
  assert.equal(result.model, "Xenova/detr-resnet-50");
  assert.equal(typeof result.inferenceMs, "number");
  assert.ok(result.inferenceMs >= 0);
});

test("detect before initialize throws an actionable error", async () => {
  const engine = new VisionEngine({ createDetector: fakeFactory(personRaw) });
  await assert.rejects(() => engine.detect("x.png"), /initialize\(\)/);
});

test("detect rejects empty input", async () => {
  const engine = new VisionEngine({ createDetector: fakeFactory(personRaw) });
  await engine.initialize();
  await assert.rejects(() => engine.detect(""), /empty\/invalid input/);
});

test("initialize throws an actionable error when every backend fails", async () => {
  const engine = new VisionEngine({
    createDetector: async () => {
      throw new Error("boom-load");
    },
  });
  await assert.rejects(() => engine.initialize(), /failed to initialize on all backends/);
  await assert.rejects(() => engine.initialize(), /boom-load/);
});

test("webgpu init failure falls back to wasm (shared pipeline, no dup logic)", async () => {
  const built: string[] = [];
  const engine = new VisionEngine({
    resolveBackend: async () => "webgpu", // simulate a browser with WebGPU
    createDetector: async (r) => {
      built.push(r.backend);
      if (r.backend === "webgpu") throw new Error("webgpu device lost");
      return async () => personRaw;
    },
  });
  const backend = await engine.initialize();
  assert.equal(backend, "wasm");
  assert.deepEqual(built, ["webgpu", "wasm"]); // tried webgpu first, then wasm
  const result = await engine.detect("x.png");
  assert.equal(result.backend, "wasm");
  assert.equal(result.detections.length, 1);
});

test("inference errors are surfaced, not swallowed", async () => {
  const engine = new VisionEngine({
    createDetector: async () => async () => {
      throw new Error("onnx runtime exploded");
    },
  });
  await engine.initialize();
  await assert.rejects(() => engine.detect("x.png"), /Inference failed/);
  await assert.rejects(() => engine.detect("x.png"), /onnx runtime exploded/);
});

test("detect applies a coordinate transform back to screen pixels", async () => {
  // Detector emits a box in 640x640 processed space; engine maps it back.
  const t = computeResizeTransform(
    { width: 1280, height: 640 },
    { width: 640, height: 640 },
    "letterbox"
  );
  const raw: RawVisionDetection[] = [
    { label: "person", score: 0.9, box: { xmin: 100, ymin: 200, xmax: 200, ymax: 300 } },
  ];
  const engine = new VisionEngine({ createDetector: fakeFactory(raw) });
  await engine.initialize();
  const result = await engine.detect("x.png", { transform: t });
  const [x, y, w, h] = result.detections[0].bbox;
  // scale = 640/1280 = 0.5, so extents double when mapped back.
  assert.ok(Math.abs(w - 200) < 2 && Math.abs(h - 200) < 2);
  assert.ok(x >= 0 && y >= 0 && x + w <= 1280 && y + h <= 640);
});

test("singleton API: initializeVision / detectVision / isVisionInitialized", async () => {
  assert.equal(
    await initializeVision({ createDetector: fakeFactory(personRaw) }),
    "cpu"
  );
  assert.ok(isVisionInitialized());
  const result = await detectVision("x.png");
  assert.equal(result.detections.length, 1);
  assert.equal(result.detections[0].type, "sensitive_candidate");
});
