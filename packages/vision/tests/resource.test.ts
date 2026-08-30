import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  bytesToMB,
  modelFileForDtype,
  measureModelSizeBytes,
  ResourceMonitor,
} from "../benchmarks/resource.js";

test("bytesToMB converts and rounds", () => {
  assert.equal(bytesToMB(1024 * 1024), 1);
  assert.equal(bytesToMB(1.5 * 1024 * 1024), 1.5);
  assert.equal(bytesToMB(166789212), 159.1);
});

test("modelFileForDtype maps dtypes to transformers.js filenames", () => {
  assert.equal(modelFileForDtype("fp32"), "model.onnx");
  assert.equal(modelFileForDtype("fp16"), "model_fp16.onnx");
  assert.equal(modelFileForDtype("q8"), "model_quantized.onnx");
  assert.equal(modelFileForDtype("FP16"), "model_fp16.onnx"); // case-insensitive
  assert.equal(modelFileForDtype("weird"), "model.onnx"); // fallback
});

test("measureModelSizeBytes reads the dtype-specific file from a cache fixture", () => {
  const cache = mkdtempSync(join(tmpdir(), "rdx-cache-"));
  try {
    const onnxDir = join(cache, "Xenova", "demo-model", "onnx");
    mkdirSync(onnxDir, { recursive: true });
    writeFileSync(join(onnxDir, "model.onnx"), Buffer.alloc(2048));
    writeFileSync(join(onnxDir, "model_fp16.onnx"), Buffer.alloc(1024));

    assert.equal(measureModelSizeBytes("Xenova/demo-model", "fp32", cache), 2048);
    assert.equal(measureModelSizeBytes("Xenova/demo-model", "fp16", cache), 1024);
  } finally {
    rmSync(cache, { recursive: true, force: true });
  }
});

test("measureModelSizeBytes sums external data siblings", () => {
  const cache = mkdtempSync(join(tmpdir(), "rdx-cache-"));
  try {
    const onnxDir = join(cache, "big", "onnx");
    mkdirSync(onnxDir, { recursive: true });
    writeFileSync(join(onnxDir, "model.onnx"), Buffer.alloc(100));
    writeFileSync(join(onnxDir, "model.onnx_data"), Buffer.alloc(900));
    assert.equal(measureModelSizeBytes("big", "fp32", cache), 1000);
  } finally {
    rmSync(cache, { recursive: true, force: true });
  }
});

test("measureModelSizeBytes falls back to the largest onnx when dtype file is absent", () => {
  const cache = mkdtempSync(join(tmpdir(), "rdx-cache-"));
  try {
    const onnxDir = join(cache, "only-quant", "onnx");
    mkdirSync(onnxDir, { recursive: true });
    writeFileSync(join(onnxDir, "model_quantized.onnx"), Buffer.alloc(500));
    // Asking for fp32 (model.onnx) which does not exist -> fallback to largest.
    assert.equal(measureModelSizeBytes("only-quant", "fp32", cache), 500);
  } finally {
    rmSync(cache, { recursive: true, force: true });
  }
});

test("measureModelSizeBytes returns undefined when nothing is cached", () => {
  assert.equal(measureModelSizeBytes("does/not-exist", "fp32", tmpdir()), undefined);
});

test("ResourceMonitor produces a finite, contract-shaped sample", async () => {
  const m = new ResourceMonitor();
  m.start();
  // Do a little work so CPU time is nonzero.
  let x = 0;
  for (let i = 0; i < 1e6; i++) x += i;
  m.sample();
  const s = m.finish();
  assert.ok(x >= 0); // keep the loop from being optimized away
  assert.ok(Number.isFinite(s.heapMB) && s.heapMB > 0);
  assert.ok(Number.isFinite(s.peakHeapMB) && s.peakHeapMB > 0);
  assert.ok(Number.isFinite(s.rssMB) && s.rssMB > 0);
  assert.ok(Number.isFinite(s.cpuPercent) && s.cpuPercent >= 0);
  assert.equal(s.gpuMemMB, null); // Node: no GPU
  assert.ok(s.peakHeapMB >= s.heapMB - 1e-9 || s.peakHeapMB > 0);
});
