/**
 * ViT ablation: does the image model actually contribute to metric 1?
 *
 *   npm run vit:eval                     # heuristic vs ViT vs fused, + weight sweep
 *   VIT_MODEL=Xenova/clip-vit-base-patch32 npm run vit:eval
 *   VIT_DTYPE=q8 npm run vit:eval        # reproduce the quantization collapse
 *
 * This exists because "we added a ViT" is not a claim, it is a hypothesis. The
 * harness scores three configurations over the same labelled pages with the same
 * scorer used for the headline metric-1 number:
 *
 *   heuristic  — OCR + screen-state only (the previous system)
 *   vit        — the image model deciding page type alone (fusion weight 1.0)
 *   fused      — both, blended (the shipped configuration)
 *
 * and additionally reports an OCR-blind condition, which is the point of the
 * whole exercise: with the text detections withheld the heuristic has nothing to
 * work from, and only a model that reads pixels can still answer. That is the
 * canvas/WebGL case the problem statement cares about, and it is where OCR-only
 * systems return "unknown".
 *
 * Writes benchmarks/results/vit-ablation.json.
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { CORPUS, renderPage } from "./generate-corpus.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { summarizeScreen, tokenize, type PageType } from "../src/screen-state.js";
import {
  createClipPageTypeClassifier,
  toPageTypePrior,
  DEFAULT_VIT_MODEL,
  DEFAULT_VIT_MIN_SIMILARITY,
  DEFAULT_VIT_MIN_CONFIDENCE,
  type PageTypeClassification,
} from "../src/vit-classifier.js";
import { DEFAULT_VIT_FUSION_WEIGHT } from "../src/screen-state.js";
import { PAGE_TYPE_TEXT_BANK } from "../src/data/page-type-embeddings.js";
import {
  scorePage,
  aggregate,
  type ContextLabel,
  type PageScore,
} from "./context-eval-core.js";
import type { VisionDetection } from "../../shared/interop.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..", "..", "..");
const EVAL_DIR = join(REPO_ROOT, "bench", "context-eval");
const RESULTS_DIR = join(HERE, "results");

/** Fusion weights to sweep. 0 = heuristic only, 1 = ViT only. */
const WEIGHTS = (process.env.WEIGHTS ?? "0,0.25,0.5,0.75,1")
  .split(",")
  .map((s) => Number(s.trim()))
  .filter((n) => Number.isFinite(n) && n >= 0 && n <= 1);

interface PerPage {
  image: string;
  expected: PageType;
  heuristic: { pageType: PageType; score: number; source: string };
  vit: {
    pageType: PageType;
    confidence: number;
    correct: boolean;
    latencyMs: number;
    topSimilarity: number;
    /** True when the similarity/confidence gate rejected the answer. */
    abstained: boolean;
  };
  fused: { pageType: PageType; score: number; source: string };
  /** ViT decision with the OCR text detections withheld. */
  ocrBlind: { heuristicPageType: PageType; vitPageType: PageType; vitCorrect: boolean };
}

async function main(): Promise<void> {
  const model = process.env.VIT_MODEL ?? DEFAULT_VIT_MODEL;
  const dtype = process.env.VIT_DTYPE;

  const labels: ContextLabel[] = JSON.parse(
    readFileSync(join(EVAL_DIR, "ground-truth.json"), "utf8")
  );
  console.log(`[vit-eval] ${labels.length} labelled pages; model=${model} dtype=${dtype ?? "auto"}`);

  if (model !== PAGE_TYPE_TEXT_BANK.model) {
    throw new Error(
      `The committed text bank is for "${PAGE_TYPE_TEXT_BANK.model}". To evaluate ` +
        `"${model}", build its bank first:  MODEL=${model} npm run vit:embeddings`
    );
  }

  const loadStart = performance.now();
  const classifier = await createClipPageTypeClassifier({
    model,
    ...(dtype ? { dtype } : {}),
    textBank: PAGE_TYPE_TEXT_BANK,
  });
  const loadMs = performance.now() - loadStart;
  console.log(
    `[vit-eval] vision tower loaded in ${Math.round(loadMs)}ms ` +
      `(${classifier.backend}/${classifier.dtype})`
  );

  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const pages: PerPage[] = [];
  const heuristicScores: PageScore[] = [];
  const vitScores: PageScore[] = [];
  const fusedScores: PageScore[] = [];
  const byWeight = new Map<number, PageScore[]>(WEIGHTS.map((w) => [w, []]));
  const latencies: number[] = [];

  try {
    for (const label of labels) {
      const name = label.image.replace(/\.png$/, "");
      const spec = CORPUS.find((s) => s.name === name);
      if (!spec) throw new Error(`no corpus page "${name}" for label ${label.image}`);
      const imgPath = join(EVAL_DIR, "pages", label.image);
      writeFileSync(imgPath, await renderPage(spec));

      const frame = { width: spec.width, height: spec.height };
      const dets: VisionDetection[] = await recognizeText(recognizer, imgPath, {
        clampFrame: frame,
      });
      const recognizedTokens = dets.flatMap((d) => tokenize(d.text ?? ""));

      // The one model call. Everything below reuses this single classification,
      // so the weight sweep costs no extra inference. The prior goes through the
      // SHIPPED gate (toPageTypePrior) so this harness measures the shipped
      // behaviour, abstention included — not the raw classifier.
      const cls: PageTypeClassification = await classifier.classify(imgPath);
      latencies.push(cls.latencyMs);
      const prior = toPageTypePrior(cls, { model: cls.model });
      const abstained = Object.keys(prior.scores).length === 0;

      const heuristicState = summarizeScreen(dets, { frame });
      const vitState = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: 1 } });
      const fusedState = summarizeScreen(dets, {
        frame,
        vitPrior: { ...prior, weight: DEFAULT_VIT_FUSION_WEIGHT },
      });

      heuristicScores.push(scorePage(label, heuristicState, recognizedTokens));
      vitScores.push(scorePage(label, vitState, recognizedTokens));
      fusedScores.push(scorePage(label, fusedState, recognizedTokens));

      for (const w of WEIGHTS) {
        const s = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: w } });
        byWeight.get(w)!.push(scorePage(label, s, recognizedTokens));
      }

      // OCR-blind: keep only non-text detections (here: none), so the heuristic
      // is starved exactly as it would be on a canvas-rendered app.
      const blindDets = dets.filter((d) => d.type !== "text");
      const blindHeuristic = summarizeScreen(blindDets, { frame });
      const blindVit = summarizeScreen(blindDets, {
        frame,
        vitPrior: { ...prior, weight: DEFAULT_VIT_FUSION_WEIGHT },
      });

      const expected = label.pageType as PageType;
      pages.push({
        image: label.image,
        expected,
        heuristic: {
          pageType: heuristicState.pageType,
          score: heuristicScores[heuristicScores.length - 1].score,
          source: heuristicState.pageTypeSource,
        },
        vit: {
          pageType: cls.pageType,
          confidence: round(cls.confidence),
          correct: cls.pageType === expected,
          latencyMs: Math.round(cls.latencyMs),
          topSimilarity: round(cls.similarities[cls.pageType] ?? 0),
          abstained,
        },
        fused: {
          pageType: fusedState.pageType,
          score: fusedScores[fusedScores.length - 1].score,
          source: fusedState.pageTypeSource,
        },
        ocrBlind: {
          heuristicPageType: blindHeuristic.pageType,
          vitPageType: blindVit.pageType,
          vitCorrect: blindVit.pageType === expected,
        },
      });

      const p = pages[pages.length - 1];
      console.log(
        `[vit-eval] ${label.image.padEnd(20)} want=${expected.padEnd(9)} ` +
          `heur=${p.heuristic.pageType.padEnd(9)} vit=${p.vit.pageType.padEnd(9)}` +
          `(${p.vit.confidence.toFixed(2)}, ${p.vit.latencyMs}ms) ` +
          `fused=${p.fused.pageType.padEnd(9)} blind:heur=${p.ocrBlind.heuristicPageType.padEnd(
            9
          )} blind:vit=${p.ocrBlind.vitPageType}`
      );
    }
  } finally {
    await terminate();
  }

  const sorted = [...latencies].sort((a, b) => a - b);
  const report = {
    metric: "metric-1 ablation: OCR heuristic vs ViT vs fused",
    model,
    backend: classifier.backend,
    dtype: classifier.dtype,
    textBank: {
      model: PAGE_TYPE_TEXT_BANK.model,
      prompts: PAGE_TYPE_TEXT_BANK.embeddings.length,
      dim: PAGE_TYPE_TEXT_BANK.dim,
      note:
        "Pre-computed offline; the CLIP text tower is never downloaded or run " +
        "on the client.",
    },
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    modelLoadMs: Math.round(loadMs),
    config: {
      fusionWeight: DEFAULT_VIT_FUSION_WEIGHT,
      minSimilarity: DEFAULT_VIT_MIN_SIMILARITY,
      minConfidence: DEFAULT_VIT_MIN_CONFIDENCE,
      note:
        "minSimilarity is the abstain gate and the one hand-calibrated number " +
        "in this path; fusionWeight is argued from failure-mode asymmetry, not " +
        "fitted (the sweep below is flat on this corpus). See screen-state.ts.",
    },
    latency: {
      perImageMedianMs: Math.round(sorted[Math.floor(sorted.length / 2)] ?? 0),
      perImageMinMs: Math.round(sorted[0] ?? 0),
      perImageMaxMs: Math.round(sorted[sorted.length - 1] ?? 0),
    },
    conditions: {
      heuristic: aggregate(heuristicScores),
      vit: aggregate(vitScores),
      fused: aggregate(fusedScores),
    },
    pageTypeAccuracy: {
      heuristic: accuracy(pages, (p) => p.heuristic.pageType === p.expected),
      vit: accuracy(pages, (p) => p.vit.correct),
      fused: accuracy(pages, (p) => p.fused.pageType === p.expected),
      ocrBlindHeuristic: accuracy(
        pages,
        (p) => p.ocrBlind.heuristicPageType === p.expected
      ),
      ocrBlindVit: accuracy(pages, (p) => p.ocrBlind.vitCorrect),
    },
    weightSweep: WEIGHTS.map((w) => ({
      weight: w,
      ...aggregate(byWeight.get(w)!),
    })),
    pages,
    caveats: [
      "The corpus is self-authored and synthetic; see bench/holdout/ for the " +
        "held-out condition on pages this team did not create.",
      "The ViT is zero-shot — the prompts are generic English and no page in " +
        "this corpus was used to select or tune them.",
      "int8/q8 weights destroy CLIP embedding geometry (measured 1/6 page-type " +
        "accuracy vs 6/6 at fp32). Quantization is not automatically safe.",
      "The abstain floor (minSimilarity " +
        DEFAULT_VIT_MIN_SIMILARITY +
        ") is calibrated on 13 pages. Its tightest margin is article.png at top " +
        "similarity 0.229 — only 0.029 of headroom. Raising the floor would " +
        "start rejecting correct answers on prose-heavy pages.",
      "Every number here is from Node, not a browser. Node heap and the WASM " +
        "execution provider are not Chrome's WebGPU path; see " +
        "docs/vision/browser-verification.md.",
    ],
  };

  mkdirSync(RESULTS_DIR, { recursive: true });
  const outFile = join(RESULTS_DIR, "vit-ablation.json");
  writeFileSync(outFile, JSON.stringify(report, null, 2));

  console.log("\n===== ViT ABLATION =====");
  console.log(`model         ${model} (${classifier.backend}/${classifier.dtype})`);
  console.log(`per-image     median ${report.latency.perImageMedianMs}ms`);
  const t = report.pageTypeAccuracy;
  console.log(`page type     heuristic ${t.heuristic}  vit ${t.vit}  fused ${t.fused}`);
  console.log(
    `OCR-blind     heuristic ${t.ocrBlindHeuristic}  vit ${t.ocrBlindVit}   <-- the point`
  );
  console.log(
    `metric 1      heuristic ${report.conditions.heuristic.metric1Score}  ` +
      `vit ${report.conditions.vit.metric1Score}  fused ${report.conditions.fused.metric1Score}`
  );
  console.log(`Wrote ${outFile}`);
}

function accuracy(pages: PerPage[], pred: (p: PerPage) => boolean): number {
  if (!pages.length) return 0;
  return round(pages.filter(pred).length / pages.length);
}

function round(n: number): number {
  return Math.round(n * 10000) / 10000;
}

main().catch((err) => {
  console.error("[vit-eval] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
