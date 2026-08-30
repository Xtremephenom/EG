/**
 * OCR / visual-context accuracy evaluation (§25).
 *
 * Runs the local Tesseract recognizer over the synthetic corpus and scores
 * recognized text against ground truth (token precision/recall/F1 + full-text
 * CER). Writes a machine-readable report to benchmarks/results/ocr-eval.json.
 *
 *   npm run corpus:gen   # once, to (re)generate the corpus
 *   tsx benchmarks/ocr-eval.ts
 *
 * Synthetic, non-PII data only (§28). First run downloads the eng traineddata
 * + WASM core via tesseract.js; subsequent runs are offline-cacheable.
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { tokenize, prf, cer, aggregatePRF, type PRF } from "./text-eval.js";
import type { GroundTruth } from "./generate-corpus.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const CORPUS_DIR = resolve(HERE, "corpus");
const RESULTS_DIR = resolve(HERE, "results");

interface PageResult {
  image: string;
  detections: number;
  meanConfidence: number;
  prf: PRF;
  cer: number;
}

async function main() {
  const gtPath = join(CORPUS_DIR, "ground-truth.json");
  if (!existsSync(gtPath)) {
    throw new Error(
      `Ground truth not found at ${gtPath}. Run "npm run corpus:gen" first.`
    );
  }
  const groundTruth: GroundTruth[] = JSON.parse(readFileSync(gtPath, "utf8"));

  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const pages: PageResult[] = [];
  const pairs: Array<{ expected: string[]; actual: string[] }> = [];
  const start = performance.now();

  try {
    for (const gt of groundTruth) {
      const imgPath = join(CORPUS_DIR, gt.image);
      const dets = await recognizeText(recognizer, imgPath, {
        clampFrame: { width: gt.size[0], height: gt.size[1] },
      });

      const expected = gt.texts.flatMap((t) => tokenize(t.text));
      const actual = dets.flatMap((d) => tokenize(d.text ?? ""));
      pairs.push({ expected, actual });

      const expectedText = gt.texts.map((t) => t.text).join(" ");
      const actualText = dets.map((d) => d.text).join(" ");

      const confidences = dets.map((d) => d.confidence);
      const meanConf = confidences.length
        ? confidences.reduce((s, v) => s + v, 0) / confidences.length
        : 0;

      pages.push({
        image: gt.image,
        detections: dets.length,
        meanConfidence: Math.round(meanConf * 100) / 100,
        prf: prf(expected, actual),
        cer: cer(expectedText, actualText),
      });
      console.log(
        `[ocr-eval] ${gt.image}: F1=${pages[pages.length - 1].prf.f1} recall=${pages[pages.length - 1].prf.recall} dets=${dets.length}`
      );
    }
  } finally {
    await terminate();
  }

  const elapsedMs = performance.now() - start;
  const overall = aggregatePRF(pairs);
  const report = {
    engine: "tesseract.js",
    lang: "eng",
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    pages,
    overall,
    meanCER: Math.round((pages.reduce((s, p) => s + p.cer, 0) / pages.length) * 10000) / 10000,
    elapsedMs: Math.round(elapsedMs),
  };

  mkdirSync(RESULTS_DIR, { recursive: true });
  const outFile = join(RESULTS_DIR, "ocr-eval.json");
  writeFileSync(outFile, JSON.stringify(report, null, 2));

  console.log("\n===== OCR EVAL SUMMARY =====");
  console.log(
    `Overall  precision=${overall.precision}  recall=${overall.recall}  F1=${overall.f1}  meanCER=${report.meanCER}`
  );
  console.log(`Wrote ${outFile}`);
}

main().catch((err) => {
  console.error("[ocr-eval] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
