import { test } from "node:test";
import assert from "node:assert/strict";
import {
  summarizeTimings,
  summarizeConfidence,
  buildReport,
  timeRuns,
} from "../benchmarks/bench-core.js";

test("summarizeTimings computes avg/median/min/max/p95/stddev", () => {
  const s = summarizeTimings([10, 20, 30, 40, 50]);
  assert.equal(s.count, 5);
  assert.equal(s.averageMs, 30);
  assert.equal(s.medianMs, 30);
  assert.equal(s.minMs, 10);
  assert.equal(s.maxMs, 50);
  assert.ok(Math.abs(s.stdDevMs - Math.sqrt(200)) < 0.01);
});

test("summarizeTimings median for even count averages the middle two", () => {
  assert.equal(summarizeTimings([10, 20, 30, 40]).medianMs, 25);
});

test("summarizeTimings ignores non-finite values", () => {
  const s = summarizeTimings([10, NaN, 20, Infinity]);
  assert.equal(s.count, 2);
  assert.equal(s.averageMs, 15);
});

test("summarizeTimings handles empty input safely", () => {
  const s = summarizeTimings([]);
  assert.equal(s.count, 0);
  assert.equal(s.averageMs, 0);
});

test("summarizeConfidence returns mean/min/max or undefined", () => {
  assert.deepEqual(summarizeConfidence([0.5, 1.0, 0.0]), { mean: 0.5, min: 0, max: 1 });
  assert.equal(summarizeConfidence([]), undefined);
});

test("summarizeConfidence keeps 4dp so a near-certain score is not published as 1", () => {
  // Real measurement: DETR on the committed fixture scores 0.9969. At 2dp that
  // published as {mean:1,min:1,max:1} - a stronger claim than the model made.
  const s = summarizeConfidence([0.9969, 0.9953, 0.9997]);
  assert.equal(s?.min, 0.9953);
  assert.equal(s?.max, 0.9997);
  assert.ok(s !== undefined && s.mean < 1, `mean must stay below 1, got ${s?.mean}`);
  assert.equal(s?.mean, 0.9973);
});

test("buildReport assembles the full structured schema", () => {
  const r = buildReport({
    model: "Xenova/detr-resnet-50",
    dtype: "fp16",
    backend: "webgpu",
    runtime: "chrome",
    resolution: [1920, 1080],
    timestamp: "2026-01-01T00:00:00.000Z",
    modelLoadMs: 2809.8,
    firstInferenceMs: 900,
    warmTimes: [724.5, 697.1, 730.7, 710.2, 705.0],
    detectionCounts: [3, 3, 4, 3, 3],
    confidences: [0.9, 0.8, 0.95],
    topDetection: { type: "sensitive_candidate", confidence: 0.9969, bbox: [313, 312, 138, 150] },
    memory: { usedMB: 89.9, totalMB: 99.02 },
    modelSizeBytes: 167_000_000,
  });
  assert.equal(r.model, "Xenova/detr-resnet-50");
  assert.equal(r.backend, "webgpu");
  assert.equal(r.runtime, "chrome");
  assert.deepEqual(r.resolution, [1920, 1080]);
  assert.equal(r.warm.count, 5);
  assert.ok(r.warm.averageMs > 690 && r.warm.averageMs < 740);
  assert.equal(r.detectionCountAvg, 3.2);
  assert.equal(r.confidence?.mean, 0.8833);
  assert.equal(r.topDetection?.type, "sensitive_candidate");
  assert.deepEqual(r.topDetection?.bbox, [313, 312, 138, 150]);
  assert.equal(r.memory?.usedMB, 89.9);
  // report must be JSON-serializable
  assert.doesNotThrow(() => JSON.stringify(r));
});

test("timeRuns times warmup + warm runs using an injected clock", async () => {
  // Deterministic fake clock advancing 5ms per read.
  let t = 0;
  const now = () => (t += 5);
  const { firstMs, warmTimes } = await timeRuns(async () => {}, {
    warmup: 1,
    runs: 3,
    now,
  });
  assert.equal(firstMs, 5);
  assert.equal(warmTimes.length, 3);
  assert.ok(warmTimes.every((w) => w === 5));
});
