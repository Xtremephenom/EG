/**
 * ROI routing benchmark — does region-of-interest routing actually buy anything?
 *
 * Role 4 spec: "Region-of-interest routing: never run the full model on the full
 * page every frame. Your latency and resource budgets are won here." That is a
 * claim, and until it is measured it stays a claim. This harness measures it, per
 * stage, and reports the SIGN of the result rather than assuming it:
 *
 *   full-frame   one pass over the whole page (the thing ROI must beat)
 *   roi-all      every labelled candidate region, planned via planRegions()
 *   roi-changed  ONE changed region — the temporal case the spec describes
 *                ("not the full page every frame")
 *
 * across two stages: the object detector (transformers.js/ONNX) and OCR
 * (tesseract.js). The two behave very differently and both results are reported:
 *
 *   - OCR cost scales with pixels, so fewer pixels is straightforwardly cheaper.
 *   - The detector's image processor does NOT resize to a fixed square: it
 *     normalizes the SHORTEST edge (yolos-tiny 512/1333, detr-resnet-50
 *     800/1333). A wide, short crop is therefore UPSCALED — a 300x120 crop
 *     becomes 1280x512 (~655k px) while the 800x600 page becomes 683x512
 *     (~350k px). ROI can cost strictly MORE than the full frame here. That is
 *     measured below, not hidden.
 *
 * Candidates come from the corpus ground-truth text boxes, not from a live OCR
 * pass, on purpose: it isolates the cost of ROUTING from the noise of the signal
 * that produced the candidates. At runtime the same role is played by OCR
 * clusters, DOM hints, or a frame-difference mask.
 *
 * Node/CPU only. Browser WebGPU ratios will differ (kernel launch overhead and
 * upload cost per crop are not the same), which is stated in the artifact.
 * Synthetic, non-PII imagery only (§28).
 *
 *   npm run roi:bench
 *   RUNS=5 STAGES=ocr PAGES=login-form.png npm run roi:bench
 */

import { performance } from "node:perf_hooks";
import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { VisionEngine } from "../src/vision-engine.js";
import { planRegions, type ROIPlan } from "../src/roi.js";
import { computeCropTransform } from "../src/preprocessing.js";
import { area, type Frame } from "../src/geometry.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { ResourceMonitor, measureModelSizeBytes, bytesToMB } from "./resource.js";
import type { BBox } from "../../shared/interop.js";
import type { GroundTruth } from "./generate-corpus.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = resolve(HERE, "..");
const CORPUS_DIR = resolve(HERE, "corpus");
const RESULTS_DIR = resolve(HERE, "results");

type Stage = "detector" | "ocr";
type Scenario = "full-frame" | "roi-all" | "roi-changed";
const SCENARIOS: Scenario[] = ["full-frame", "roi-all", "roi-changed"];

interface ScenarioResult {
  scenario: Scenario;
  /** Crops actually run (1 for full-frame, or when the plan collapsed). */
  regionCount: number;
  /** True when planRegions() decided ROI was not worth it for this page. */
  collapsedToFullFrame: boolean;
  framePixels: number;
  pixelsProcessed: number;
  coverage: number;
  /** Cost of producing the crop bitmaps (0 for full-frame). */
  cropMs: number;
  /** Cost of the model/OCR itself, summed over the crops. */
  stageMs: number;
  totalMs: number;
  detectionCount: number;
  runs: number;
}

interface StageTiming {
  cropMs: number;
  stageMs: number;
  detectionCount: number;
}

const median = (xs: number[]): number => {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
};

const round = (n: number, d = 1): number => {
  const f = 10 ** d;
  return Math.round(n * f) / f;
};

/**
 * "One region changed since the last frame": the largest labelled region,
 * tie-broken top-left-first so the choice is deterministic and reproducible
 * rather than dependent on label order.
 */
function changedRegion(candidates: BBox[]): BBox[] {
  let best: BBox | null = null;
  for (const b of candidates) {
    if (!best) {
      best = b;
      continue;
    }
    const d = area(b) - area(best);
    if (d > 0 || (d === 0 && (b[1] < best[1] || (b[1] === best[1] && b[0] < best[0])))) {
      best = b;
    }
  }
  return best ? [best] : [];
}

/**
 * The plan a scenario executes. `full-frame` is expressed as a one-region plan
 * covering the whole frame so the pixel accounting downstream is identical for
 * every scenario and needs no special-casing.
 */
function planFor(scenario: Scenario, candidates: BBox[], frame: Frame): ROIPlan {
  const framePixels = frame.width * frame.height;
  if (scenario === "full-frame") {
    return {
      regions: [[0, 0, frame.width, frame.height]],
      fullFrame: true,
      pixelsProcessed: framePixels,
      framePixels,
      coverage: 1,
    };
  }
  const chosen = scenario === "roi-all" ? candidates : changedRegion(candidates);
  return planRegions(chosen, frame);
}

/** Inclusive crop bounds for RawImage.crop() from a [x,y,w,h] region. */
const cropBox = (r: BBox): [number, number, number, number] => [
  Math.round(r[0]),
  Math.round(r[1]),
  Math.round(r[0] + r[2]) - 1,
  Math.round(r[1] + r[3]) - 1,
];

/**
 * One detector pass over a plan. Crop cost and model cost are timed separately:
 * under Node a crop goes through sharp (decode-free extract on raw pixels), in
 * the browser it is a canvas drawImage, and neither should be smuggled into the
 * model number.
 */
async function runDetector(
  engine: VisionEngine,
  full: any,
  plan: ROIPlan,
  frame: Frame
): Promise<StageTiming> {
  let cropMs = 0;
  let stageMs = 0;
  let detectionCount = 0;
  for (const region of plan.regions) {
    let source: unknown = full;
    if (!plan.fullFrame) {
      const c0 = performance.now();
      source = await full.crop(cropBox(region));
      cropMs += performance.now() - c0;
    }
    const s0 = performance.now();
    const res = await engine.detect(source, {
      transform: plan.fullFrame ? undefined : computeCropTransform(frame, region),
      clampFrame: frame,
    });
    stageMs += performance.now() - s0;
    detectionCount += res.detections.length;
  }
  return { cropMs, stageMs, detectionCount };
}

/**
 * One OCR pass over a plan, through the production recognizeText() path so the
 * inverse box mapping is exercised too (a crop's words must come back in screen
 * pixels, not crop pixels).
 */
async function runOcr(
  recognizer: Parameters<typeof recognizeText>[0],
  full: any,
  fullPng: Buffer,
  plan: ROIPlan,
  frame: Frame
): Promise<StageTiming> {
  let cropMs = 0;
  let stageMs = 0;
  let detectionCount = 0;
  for (const region of plan.regions) {
    let source: unknown = fullPng;
    if (!plan.fullFrame) {
      const c0 = performance.now();
      const cropped = await full.crop(cropBox(region));
      source = await cropped.toSharp().png().toBuffer();
      cropMs += performance.now() - c0;
    }
    const s0 = performance.now();
    const dets = await recognizeText(recognizer, source, {
      transform: plan.fullFrame ? undefined : computeCropTransform(frame, region),
      clampFrame: frame,
    });
    stageMs += performance.now() - s0;
    detectionCount += dets.length;
  }
  return { cropMs, stageMs, detectionCount };
}

/**
 * Warm up, then time `runs` iterations. The row reports the MEDIAN RUN rather
 * than independent medians of each part, so cropMs + stageMs always equals the
 * totalMs printed beside them.
 */
async function timeScenario(
  scenario: Scenario,
  plan: ROIPlan,
  run: () => Promise<StageTiming>,
  runs: number,
  warmup: number,
  monitor: ResourceMonitor
): Promise<ScenarioResult> {
  for (let i = 0; i < warmup; i++) await run();
  const samples: Array<StageTiming & { totalMs: number }> = [];
  for (let i = 0; i < runs; i++) {
    const t = await run();
    samples.push({ ...t, totalMs: t.cropMs + t.stageMs });
    monitor.sample();
  }
  const mid = [...samples].sort((a, b) => a.totalMs - b.totalMs)[
    Math.floor(samples.length / 2)
  ];
  return {
    scenario,
    regionCount: plan.regions.length,
    collapsedToFullFrame: plan.fullFrame && scenario !== "full-frame",
    framePixels: plan.framePixels,
    pixelsProcessed: plan.pixelsProcessed,
    coverage: round(plan.coverage, 4),
    cropMs: round(mid.cropMs, 2),
    stageMs: round(mid.stageMs, 2),
    totalMs: round(mid.totalMs, 2),
    detectionCount: mid.detectionCount,
    runs,
  };
}

interface PageResult {
  image: string;
  frame: [number, number];
  candidateCount: number;
  detector?: ScenarioResult[];
  ocr?: ScenarioResult[];
}

interface AggregateRow {
  stage: Stage;
  scenario: Scenario;
  pages: number;
  medianTotalMs: number;
  medianStageMs: number;
  meanCoverage: number;
  /** scenario / full-frame. <1 means ROI is faster. null for the baseline. */
  latencyRatio: number | null;
  pixelRatio: number | null;
  /** True only when ROI processes fewer pixels AND finishes sooner. */
  wins: boolean;
  note: string;
}

/**
 * The honest one-line verdict for a row. It names the direction of the result,
 * and for the detector it names the mechanism when ROI loses, because "ROI is
 * slower" without "the processor upscales small crops" reads like a bug.
 */
function noteFor(
  stage: Stage,
  scenario: Scenario,
  latencyRatio: number | null,
  pixelRatio: number | null,
  rows: ScenarioResult[]
): string {
  if (scenario === "full-frame") return "baseline: one pass over the whole page";
  const parts: string[] = [];
  const collapsed = rows.filter((r) => r.collapsedToFullFrame).length;
  if (collapsed > 0) {
    parts.push(
      `${collapsed}/${rows.length} page(s) collapsed to a full-frame pass (planned coverage > maxCoverage)`
    );
  }
  if (latencyRatio === null) parts.push("no baseline to compare against");
  else if (latencyRatio < 1) parts.push(`${round(1 / latencyRatio, 2)}x faster than full-frame`);
  else if (latencyRatio > 1) parts.push(`${round(latencyRatio, 2)}x SLOWER than full-frame`);
  else parts.push("indistinguishable from full-frame");
  if (pixelRatio !== null) parts.push(`${round(pixelRatio * 100, 1)}% of the pixels`);
  if (stage === "detector" && latencyRatio !== null && latencyRatio >= 1) {
    parts.push(
      "expected for this stage: the image processor normalizes the SHORTEST edge, so a small wide crop is UPSCALED to more pixels than the downscaled full frame"
    );
  }
  return parts.join("; ");
}

/** Per-(stage, scenario) roll-up across pages. Ratios are vs. full-frame. */
function aggregate(pages: PageResult[], stage: Stage): AggregateRow[] {
  const per = (s: Scenario): ScenarioResult[] =>
    pages
      .map((p) => (p[stage] ?? []).find((r) => r.scenario === s))
      .filter((r): r is ScenarioResult => !!r);

  const base = per("full-frame");
  const baseTotal = median(base.map((r) => r.totalMs));
  const basePixels = median(base.map((r) => r.pixelsProcessed));

  const rows: AggregateRow[] = [];
  for (const scenario of SCENARIOS) {
    const rs = per(scenario);
    if (rs.length === 0) continue;
    const medianTotalMs = median(rs.map((r) => r.totalMs));
    const pixels = median(rs.map((r) => r.pixelsProcessed));
    const isBase = scenario === "full-frame";
    const latencyRatio =
      isBase || baseTotal <= 0 ? null : round(medianTotalMs / baseTotal, 3);
    const pixelRatio =
      isBase || basePixels <= 0 ? null : round(pixels / basePixels, 3);
    rows.push({
      stage,
      scenario,
      pages: rs.length,
      medianTotalMs: round(medianTotalMs, 2),
      medianStageMs: round(median(rs.map((r) => r.stageMs)), 2),
      meanCoverage: round(rs.reduce((s, r) => s + r.coverage, 0) / rs.length, 4),
      latencyRatio,
      pixelRatio,
      // Both conditions, deliberately: a row that got faster while processing
      // MORE pixels is noise, not a routing win.
      wins:
        latencyRatio !== null &&
        pixelRatio !== null &&
        latencyRatio < 1 &&
        pixelRatio < 1,
      note: noteFor(stage, scenario, latencyRatio, pixelRatio, rs),
    });
  }
  return rows;
}

async function main(): Promise<void> {
  const runs = Math.max(1, Number(process.env.RUNS ?? 3));
  const warmup = Math.max(0, Number(process.env.WARMUP ?? 1));
  const model = process.env.MODEL ?? "Xenova/yolos-tiny";
  const dtype = process.env.DTYPE ?? "fp32";
  const stages = (process.env.STAGES ?? "detector,ocr")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean) as Stage[];
  const only = (process.env.PAGES ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const gtPath = join(CORPUS_DIR, "ground-truth.json");
  if (!existsSync(gtPath)) {
    throw new Error(
      `Ground truth not found at ${gtPath}. Run "npm run corpus:gen" first.`
    );
  }
  const truth: GroundTruth[] = JSON.parse(readFileSync(gtPath, "utf8"));
  const corpus = only.length ? truth.filter((g) => only.includes(g.image)) : truth;
  if (corpus.length === 0) {
    throw new Error(`No corpus page matched PAGES="${process.env.PAGES}"`);
  }

  // Loaded lazily so `--help`-ish misuse (bad PAGES) fails before a model download.
  const { RawImage } = await import("@huggingface/transformers");

  let engine: VisionEngine | undefined;
  let backend = "n/a";
  if (stages.includes("detector")) {
    engine = new VisionEngine({ model, dtype, device: "cpu" });
    backend = await engine.initialize();
  }

  let recognizer: Parameters<typeof recognizeText>[0] | undefined;
  let terminate: () => Promise<void> = async () => {};
  if (stages.includes("ocr")) {
    const t = await createTesseractRecognizer({ lang: "eng" });
    recognizer = t.recognizer;
    terminate = t.terminate;
  }

  const monitor = new ResourceMonitor();
  monitor.start();
  const pages: PageResult[] = [];

  try {
    for (const gt of corpus) {
      const imgPath = join(CORPUS_DIR, gt.image);
      if (!existsSync(imgPath)) {
        console.warn(`[roi-bench] ${gt.image} missing on disk; skipping`);
        continue;
      }
      const frame: Frame = { width: gt.size[0], height: gt.size[1] };
      const candidates: BBox[] = gt.texts.map((t) => t.bbox);
      // Decoded once per page and shared by every scenario: the thing being
      // measured is crop + inference, not PNG decode.
      const full = await RawImage.read(imgPath);
      const fullPng = await sharp(imgPath).png().toBuffer();

      const result: PageResult = {
        image: gt.image,
        frame: [frame.width, frame.height],
        candidateCount: candidates.length,
      };

      for (const stage of stages) {
        const out: ScenarioResult[] = [];
        for (const scenario of SCENARIOS) {
          const plan = planFor(scenario, candidates, frame);
          const run =
            stage === "detector"
              ? () => runDetector(engine!, full, plan, frame)
              : () => runOcr(recognizer!, full, fullPng, plan, frame);
          const r = await timeScenario(scenario, plan, run, runs, warmup, monitor);
          out.push(r);
          console.log(
            `[roi-bench] ${gt.image} ${stage}/${scenario}: ${r.totalMs}ms ` +
              `(crop ${r.cropMs} + stage ${r.stageMs}) regions=${r.regionCount} ` +
              `coverage=${r.coverage} dets=${r.detectionCount}` +
              (r.collapsedToFullFrame ? " [plan collapsed to full frame]" : "")
          );
        }
        result[stage] = out;
      }
      pages.push(result);
    }
  } finally {
    await terminate();
  }

  const resource = monitor.finish();
  const modelBytes = stages.includes("detector")
    ? measureModelSizeBytes(model, dtype)
    : undefined;

  const aggregates = stages.flatMap((s) => aggregate(pages, s));
  const winners = aggregates.filter((r) => r.wins).map((r) => `${r.stage}/${r.scenario}`);
  const anyWin = winners.length > 0;

  const artifact = {
    kind: "role4-roi-bench",
    generatedAt: new Date().toISOString(),
    runtime: `node ${process.version}`,
    platform: `${process.platform}/${process.arch}`,
    backend,
    model: stages.includes("detector") ? model : null,
    dtype: stages.includes("detector") ? dtype : null,
    modelSizeMB: modelBytes ? bytesToMB(modelBytes) : null,
    stages,
    scenarios: SCENARIOS,
    runsPerCondition: runs,
    warmupRuns: warmup,
    planDefaults: { padding: 16, mergeIoU: 0.1, maxRegions: 8, maxCoverage: 0.6 },
    candidateSource: "corpus ground-truth text boxes (not a live coarse pass)",
    pages,
    aggregates,
    anyWin,
    winners,
    verdict: anyWin
      ? `ROI routing measurably reduces latency for: ${winners.join(", ")}`
      : "no measured latency win for ROI routing in this configuration",
    resource,
    caveats: [
      "Candidate regions come from labelled ground truth. At runtime the same role is played by OCR clusters, DOM hints, or a frame-difference mask, and producing those candidates is not free.",
      `Node/CPU only (backend=${backend}). Browser WebGPU ratios will differ: per-crop texture upload and kernel-launch overhead exist there and not here.`,
      "Under Node a crop is a sharp extract, plus a PNG encode for the OCR arm. In the browser it is a canvas drawImage with no encode, so cropMs here is an upper bound on the browser's crop cost.",
      "The detector's image processor normalizes the SHORTEST edge (yolos-tiny 512/1333, detr-resnet-50 800/1333), so a small wide crop is upscaled and can cost MORE than the downscaled full frame. Both signs are reported.",
      "roi-changed re-runs one region, the temporal case the spec describes. It is a latency measurement, not an accuracy claim: detections outside the changed region are carried over, not recomputed.",
      "Synthetic, non-PII corpus. No pixels and no recognized OCR text are stored in this artifact.",
    ],
  };

  mkdirSync(RESULTS_DIR, { recursive: true });
  const outPath = join(RESULTS_DIR, "roi-bench.json");
  writeFileSync(outPath, `${JSON.stringify(artifact, null, 2)}\n`, "utf8");

  console.log(`\n[roi-bench] ---- aggregate over ${pages.length} page(s), median run ----`);
  for (const r of aggregates) {
    const lat = r.latencyRatio === null ? "baseline" : `${r.latencyRatio}x latency`;
    const px = r.pixelRatio === null ? "" : `, ${r.pixelRatio}x pixels`;
    console.log(
      `  ${r.stage.padEnd(8)} ${r.scenario.padEnd(11)} ` +
        `${String(r.medianTotalMs).padStart(9)}ms  ${lat}${px}  ${r.wins ? "WIN" : "—"}`
    );
    console.log(`      ${r.note}`);
  }
  console.log(`\n[roi-bench] verdict: ${artifact.verdict}`);
  console.log(
    `[roi-bench] peak heap ${resource.peakHeapMB}MB, rss ${resource.rssMB}MB, cpu ${resource.cpuPercent}%`
  );
  console.log(`[roi-bench] wrote ${outPath}`);
}

main().catch((err) => {
  console.error("[roi-bench] failed:", err);
  process.exit(1);
});
