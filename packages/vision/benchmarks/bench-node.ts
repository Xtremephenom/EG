/**
 * Node-side latency/resource benchmark for the local vision model.
 *
 * Runs the real transformers.js model under Node (onnxruntime CPU EP) and
 * writes a structured JSON report to benchmarks/results/. This is the Node
 * baseline; the authoritative browser WebGPU numbers come from
 * benchmarks/browser-bench.html. Run on demand (downloads the model on first
 * use):
 *
 *   npm run bench:node
 *   MODEL=Xenova/yolos-tiny DTYPE=fp32 RUNS=8 npm run bench:node
 *
 * Uses synthetic / non-PII imagery only (§28).
 */

import { performance } from "node:perf_hooks";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { VisionEngine } from "../src/vision-engine.js";
import { buildReport, timeRuns, type Runtime, type TopDetection } from "./bench-core.js";
import { ResourceMonitor, measureModelSizeBytes } from "./resource.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = resolve(HERE, "..");

/** Minimal PNG dimension reader (IHDR width/height at bytes 16..24). */
function pngSize(buf: Buffer): [number, number] | null {
  const isPng =
    buf.length > 24 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47;
  if (!isPng) return null;
  return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
}

/**
 * Minimal JPEG dimension reader: walk the marker chain to the first SOFn.
 *
 * Here because the previous reader returned [0, 0] for anything that was not a
 * PNG, and a `resolution: [0, 0]` in a published artifact is worse than a crash —
 * it looks like a measurement. `IMAGE=` can point anywhere, and an image whose
 * extension disagrees with its bytes is a real thing that happens.
 */
function jpegSize(buf: Buffer): [number, number] | null {
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return null;
  let i = 2;
  while (i < buf.length - 9) {
    if (buf[i] !== 0xff) {
      i++;
      continue;
    }
    const marker = buf[i + 1]!;
    // Standalone markers carry no length field.
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
      i += 2;
      continue;
    }
    const len = buf.readUInt16BE(i + 2);
    // SOF0..SOF15 except DHT (0xC4), JPG (0xC8) and DAC (0xCC).
    const isSof =
      marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSof) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
    if (len < 2) return null;
    i += 2 + len;
  }
  return null;
}

/** Pixel dimensions of the benchmark input, or [0, 0] if the format is unknown. */
function imageSize(path: string): [number, number] {
  try {
    const buf = readFileSync(path);
    return pngSize(buf) ?? jpegSize(buf) ?? [0, 0];
  } catch {
    return [0, 0];
  }
}

/**
 * Shape the highest-confidence detection for the artifact.
 *
 * The bbox is withheld unless the benchmark ran on the committed synthetic
 * fixture. With IMAGE= the operator can point this at anything, including a real
 * photograph, and a persisted box around a person in a real photo is exactly the
 * claim this package never writes to disk (see R12). Withholding it explicitly
 * beats withholding it silently.
 */
function describeTopDetection(
  top: { type: string; confidence: number; bbox: [number, number, number, number] } | null,
  isDefaultFixture: boolean
): TopDetection | undefined {
  if (!top) return undefined;
  const base = {
    type: top.type,
    confidence: Math.round(top.confidence * 10000) / 10000,
  };
  return isDefaultFixture
    ? { ...base, bbox: top.bbox }
    : {
        ...base,
        bboxOmitted:
          "non-default image: a box on an operator-supplied image can locate a real person in it",
      };
}

async function main() {
  const model = process.env.MODEL ?? "Xenova/detr-resnet-50";
  const dtype = process.env.DTYPE ?? "fp32";
  const runs = Number(process.env.RUNS ?? 5);
  const warmup = Number(process.env.WARMUP ?? 1);
  // The one committed fixture: a synthetic citizen-services dashboard. Named
  // once so the default and the "is this the default?" test below cannot drift.
  const defaultImage = resolve(PKG, "tests", "test-image.png");
  const image = process.env.IMAGE ?? defaultImage;

  if (!existsSync(image)) {
    throw new Error(`Benchmark image not found: ${image}`);
  }

  const resolution = imageSize(image);
  console.log(`[bench:node] model=${model} dtype=${dtype} runs=${runs}`);
  console.log(`[bench:node] image=${image} resolution=${resolution.join("x")}`);

  const engine = new VisionEngine({ model, dtype, device: "cpu" });

  const loadStart = performance.now();
  const backend = await engine.initialize();
  const modelLoadMs = performance.now() - loadStart;
  console.log(`[bench:node] backend=${backend} loaded in ${modelLoadMs.toFixed(1)}ms`);

  const detectionCounts: number[] = [];
  const confidences: number[] = [];
  // Highest-confidence detection across every run, so the artifact answers
  // "what does this model actually find on this fixture?" instead of leaving
  // that to hand-written prose that can go stale when the fixture changes.
  let top: { type: string; confidence: number; bbox: [number, number, number, number] } | null =
    null;
  const monitor = new ResourceMonitor();
  const run = async () => {
    const res = await engine.detect(image);
    detectionCounts.push(res.detections.length);
    for (const d of res.detections) {
      confidences.push(d.confidence);
      if (!top || d.confidence > top.confidence) {
        top = { type: d.type, confidence: d.confidence, bbox: d.bbox };
      }
    }
    monitor.sample();
  };

  monitor.start();
  const { firstMs, warmTimes } = await timeRuns(run, {
    warmup,
    runs,
    now: () => performance.now(),
  });
  const resource = monitor.finish();
  const modelSizeBytes = measureModelSizeBytes(model, dtype);
  if (modelSizeBytes == null) {
    console.log(
      `[bench:node] model size not found in cache for ${model}/${dtype} (reported as null)`
    );
  }

  const report = buildReport({
    model,
    dtype,
    backend,
    runtime: "node" as Runtime,
    resolution,
    timestamp: new Date().toISOString(),
    notes: `Node onnxruntime CPU EP; ${process.platform}/${process.arch}; node ${process.version}`,
    modelLoadMs,
    firstInferenceMs: firstMs,
    warmTimes,
    detectionCounts,
    confidences,
    topDetection: describeTopDetection(top, resolve(image) === defaultImage),
    resource,
    modelSizeBytes,
  });

  const outDir = join(PKG, "benchmarks", "results");
  mkdirSync(outDir, { recursive: true });
  const safe = model.replace(/[^a-z0-9]+/gi, "-").toLowerCase();
  const outFile = join(outDir, `node-${safe}-${dtype}.json`);
  writeFileSync(outFile, JSON.stringify(report, null, 2));

  console.log("\n===== BENCH REPORT =====");
  console.log(JSON.stringify(report, null, 2));
  console.log(`\n[bench:node] wrote ${outFile}`);
}

main().catch((err) => {
  console.error("[bench:node] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
