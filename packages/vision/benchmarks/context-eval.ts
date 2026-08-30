/**
 * Context-eval runner (metric 1 — accuracy of visual context from screen).
 *
 * Renders the synthetic labelled pages, runs the local OCR pipeline +
 * screen-state reasoner over each, scores the resulting ScreenState against the
 * ground-truth answers, and writes bench/context-eval/results.json plus a
 * summary. This is the highest-weight Role 4 metric ("nothing else matters as
 * much").
 *
 *   npx tsx benchmarks/context-eval.ts
 *
 * The labelled pages + scoring live at the repo root (bench/context-eval/, a
 * shared artifact with the Evaluation Engineer); the runner lives here so the
 * vision + OCR dependencies resolve. Synthetic / non-PII data only (§28); the
 * recognized text is scored but never logged verbatim.
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { CORPUS, renderPage } from "./generate-corpus.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { summarizeScreen, tokenize } from "../src/screen-state.js";
import {
  scorePage,
  aggregate,
  type ContextLabel,
  type PageScore,
} from "./context-eval-core.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..", "..", "..");
const EVAL_DIR = join(REPO_ROOT, "bench", "context-eval");
const PAGES_DIR = join(EVAL_DIR, "pages");

/** Render each labelled page from the shared synthetic corpus (deterministic). */
async function ensurePages(labels: ContextLabel[]): Promise<Map<string, string>> {
  mkdirSync(PAGES_DIR, { recursive: true });
  const paths = new Map<string, string>();
  for (const label of labels) {
    const name = label.image.replace(/\.png$/, "");
    const spec = CORPUS.find((s) => s.name === name);
    if (!spec) {
      throw new Error(
        `No corpus page named "${name}" for label ${label.image}. ` +
          `Labels must match packages/vision/benchmarks/generate-corpus.ts.`
      );
    }
    const png = await renderPage(spec);
    const out = join(PAGES_DIR, label.image);
    writeFileSync(out, png);
    paths.set(label.image, out);
  }
  return paths;
}

async function main() {
  const gtPath = join(EVAL_DIR, "ground-truth.json");
  const labels: ContextLabel[] = JSON.parse(readFileSync(gtPath, "utf8"));
  console.log(`[context-eval] ${labels.length} labelled pages from ${gtPath}`);

  const pagePaths = await ensurePages(labels);
  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const scores: PageScore[] = [];
  const start = performance.now();
  try {
    for (const label of labels) {
      const spec = CORPUS.find((s) => s.name === label.image.replace(/\.png$/, ""))!;
      const imgPath = pagePaths.get(label.image)!;
      const dets = await recognizeText(recognizer, imgPath, {
        clampFrame: { width: spec.width, height: spec.height },
      });
      const state = summarizeScreen(dets, {
        frame: { width: spec.width, height: spec.height },
      });
      const recognizedTokens = dets.flatMap((d) => tokenize(d.text ?? ""));
      const score = scorePage(label, state, recognizedTokens);
      scores.push(score);
      console.log(
        `[context-eval] ${label.image}: type ${score.predictedPageType}` +
          `${score.pageTypeCorrect ? "✓" : `✗(want ${score.expectedPageType})`}` +
          ` facts=${score.factAccuracy} interactive=${score.interactiveRecall}` +
          ` keyText=${score.keyTextRecall} score=${score.score}`
      );
    }
  } finally {
    await terminate();
  }
  const elapsedMs = performance.now() - start;

  const summary = aggregate(scores);
  const report = {
    metric: "visual-context-accuracy (metric 1)",
    engine: "tesseract.js + screen-state",
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    note:
      "OCR-carried on synthetic UI: the COCO object detector contributes ~0 on " +
      "rendered widgets (needs photo texture). Faces/objects are exercised in " +
      "tests/face-detection.*.",
    summary,
    pages: scores,
    elapsedMs: Math.round(elapsedMs),
  };

  mkdirSync(EVAL_DIR, { recursive: true });
  const outFile = join(EVAL_DIR, "results.json");
  writeFileSync(outFile, JSON.stringify(report, null, 2));

  console.log("\n===== CONTEXT-EVAL SUMMARY (metric 1) =====");
  console.log(
    `pages=${summary.pages}  pageType=${summary.pageTypeAccuracy}  ` +
      `facts=${summary.meanFactAccuracy}  interactive=${summary.meanInteractiveRecall}  ` +
      `keyText=${summary.meanKeyTextRecall}`
  );
  console.log(`METRIC 1 SCORE = ${summary.metric1Score}`);
  console.log(`Wrote ${outFile}`);
}

main().catch((err) => {
  console.error("[context-eval] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
