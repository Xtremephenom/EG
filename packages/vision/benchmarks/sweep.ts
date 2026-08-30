/**
 * Resolution sweep (Role 4 spec: "sweep model sizes and resolutions, plot
 * accuracy against latency and resource use, and present the curve").
 *
 * Varies the input resolution — the knob Role 4 controls via downscaling / ROI
 * routing — and at each scale measures the two metrics Role 4 owns and drives:
 *   - metric 1: visual-context accuracy (from context-eval scoring)
 *   - metric 4: client resource use (peak heap) + latency
 * then writes the curve as SVG. This ties accuracy directly to cost, which is
 * the slide.
 *
 *   npx tsx benchmarks/sweep.ts
 *   SCALES=0.5,1.0,1.5 npx tsx benchmarks/sweep.ts
 *
 * Honest scope: on synthetic browser UI the COCO object detector contributes ~0
 * (needs photo texture), so the accuracy axis is carried by OCR + the
 * screen-state reasoner — exactly the resolution-sensitive part. Model-size /
 * dtype sweeps for the object detector (latency + resource + model size) are
 * emitted separately by bench-node.ts across models. Synthetic / non-PII (§28).
 */

import sharp from "sharp";
import { readFileSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { buildSvg, CORPUS } from "./generate-corpus.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { summarizeScreen, tokenize } from "../src/screen-state.js";
import {
  scorePage,
  aggregate,
  type ContextLabel,
  type PageScore,
} from "./context-eval-core.js";
import { ResourceMonitor } from "./resource.js";
import { buildScatterSVG, type Series } from "./plot.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = resolve(HERE, "..");
const REPO_ROOT = resolve(PKG, "..", "..");
const EVAL_DIR = join(REPO_ROOT, "bench", "context-eval");
const RESULTS_DIR = join(PKG, "benchmarks", "results");
const TMP_DIR = join(RESULTS_DIR, ".sweep-tmp");

interface SweepPoint {
  scale: number;
  width: number;
  height: number;
  resolution: string;
  metric1Score: number;
  pageTypeAccuracy: number;
  meanKeyTextRecall: number;
  latencyMsMean: number;
  latencyMsMedian: number;
  peakHeapMB: number;
}

function median(xs: number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
const round2 = (n: number) => Math.round(n * 100) / 100;

async function main() {
  const scales = (process.env.SCALES ?? "0.5,0.75,1.0,1.25,1.5")
    .split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isFinite(n) && n > 0);

  const labels: ContextLabel[] = JSON.parse(
    readFileSync(join(EVAL_DIR, "ground-truth.json"), "utf8")
  );
  const specs = labels.map((l) => {
    const spec = CORPUS.find((s) => s.name === l.image.replace(/\.png$/, ""));
    if (!spec) throw new Error(`No corpus page for ${l.image}`);
    return { label: l, spec };
  });

  console.log(`[sweep] scales=${scales.join(",")} pages=${labels.length}`);
  mkdirSync(TMP_DIR, { recursive: true });
  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const points: SweepPoint[] = [];
  try {
    for (const scale of scales) {
      const monitor = new ResourceMonitor();
      const latencies: number[] = [];
      const scores: PageScore[] = [];
      monitor.start();

      for (const { label, spec } of specs) {
        const w = Math.round(spec.width * scale);
        const h = Math.round(spec.height * scale);
        const png = await sharp(Buffer.from(buildSvg(spec)))
          .resize(w, h)
          .png()
          .toBuffer();
        const imgPath = join(TMP_DIR, `${spec.name}@${scale}.png`);
        writeFileSync(imgPath, png);

        const t0 = performance.now();
        const dets = await recognizeText(recognizer, imgPath, {
          clampFrame: { width: w, height: h },
        });
        const state = summarizeScreen(dets, { frame: { width: w, height: h } });
        latencies.push(performance.now() - t0);

        const recognizedTokens = dets.flatMap((d) => tokenize(d.text ?? ""));
        scores.push(scorePage(label, state, recognizedTokens));
        monitor.sample();
      }

      const res = monitor.finish();
      const agg = aggregate(scores);
      const w0 = Math.round(specs[0].spec.width * scale);
      const h0 = Math.round(specs[0].spec.height * scale);
      const point: SweepPoint = {
        scale,
        width: w0,
        height: h0,
        resolution: `${scale}x`,
        metric1Score: agg.metric1Score,
        pageTypeAccuracy: agg.pageTypeAccuracy,
        meanKeyTextRecall: agg.meanKeyTextRecall,
        latencyMsMean: round2(latencies.reduce((s, v) => s + v, 0) / latencies.length),
        latencyMsMedian: round2(median(latencies)),
        peakHeapMB: res.peakHeapMB,
      };
      points.push(point);
      console.log(
        `[sweep] ${scale}x: metric1=${point.metric1Score} pageType=${point.pageTypeAccuracy}` +
          ` latency=${point.latencyMsMean}ms peakHeap=${point.peakHeapMB}MB`
      );
    }
  } finally {
    await terminate();
    rmSync(TMP_DIR, { recursive: true, force: true });
  }

  mkdirSync(RESULTS_DIR, { recursive: true });
  const report = {
    metric: "resolution sweep — metric 1 (accuracy) vs latency + resource (metric 4)",
    engine: "tesseract.js + screen-state",
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    note:
      "Accuracy carried by OCR + screen-state on synthetic UI (object detector " +
      "~0 on rendered widgets). Single pass per page per scale; first scale " +
      "includes model warm-up.",
    scales,
    points,
  };
  writeFileSync(join(RESULTS_DIR, "sweep.json"), JSON.stringify(report, null, 2));

  // Curve 1: accuracy vs latency.
  const latencySeries: Series[] = [
    {
      name: "resolution sweep",
      color: "#2563eb",
      points: points.map((p) => ({
        x: p.latencyMsMean,
        y: p.metric1Score,
        label: p.resolution,
      })),
    },
  ];
  writeFileSync(
    join(RESULTS_DIR, "sweep-accuracy-vs-latency.svg"),
    buildScatterSVG(latencySeries, {
      title: "Metric 1 accuracy vs latency (resolution sweep)",
      xLabel: "mean latency per page (ms)",
      yLabel: "metric 1 score",
      yMin: 0,
      yMax: 1,
    })
  );

  // Curve 2: accuracy vs resource (peak heap).
  const heapSeries: Series[] = [
    {
      name: "resolution sweep",
      color: "#16a34a",
      points: points.map((p) => ({
        x: p.peakHeapMB,
        y: p.metric1Score,
        label: p.resolution,
      })),
    },
  ];
  writeFileSync(
    join(RESULTS_DIR, "sweep-accuracy-vs-resource.svg"),
    buildScatterSVG(heapSeries, {
      title: "Metric 1 accuracy vs peak heap (resolution sweep)",
      xLabel: "peak heap (MB)",
      yLabel: "metric 1 score",
      yMin: 0,
      yMax: 1,
    })
  );

  console.log("\n===== SWEEP SUMMARY =====");
  for (const p of points) {
    console.log(
      `${p.resolution.padEnd(6)} ${p.width}x${p.height}  metric1=${p.metric1Score}  ` +
        `latency=${p.latencyMsMean}ms  peakHeap=${p.peakHeapMB}MB`
    );
  }
  console.log(`Wrote sweep.json + 2 SVG curves to ${RESULTS_DIR}`);
}

main().catch((err) => {
  console.error("[sweep] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
