/**
 * Stress-corpus runner — generalization check for metric 1.
 *
 *   npm run stress:eval          # heuristic vs ViT vs fused on adversarial pages
 *   npm run stress:eval -- --keep-pages
 *
 * Scores the adversarial pages (stress-corpus.ts) with the SAME scorer as the
 * headline metric-1 number, in the same three conditions as vit-eval.ts, so the
 * two files are directly comparable. A gap between the dev-corpus score and this
 * score is the honest measure of how much of metric 1 was vocabulary matching.
 *
 * Writes benchmarks/results/stress-eval.json.
 */

import { writeFileSync, mkdirSync, rmSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { renderPage, CORPUS } from "./generate-corpus.js";
import { STRESS_CORPUS, stressPageNames } from "./stress-corpus.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { summarizeScreen, tokenize, type PageType } from "../src/screen-state.js";
import {
  createClipPageTypeClassifier,
  toPageTypePrior,
  DEFAULT_VIT_MODEL,
  DEFAULT_VIT_MIN_SIMILARITY,
  DEFAULT_VIT_MIN_CONFIDENCE,
} from "../src/vit-classifier.js";
import { DEFAULT_VIT_FUSION_WEIGHT } from "../src/screen-state.js";
import { PAGE_TYPE_TEXT_BANK } from "../src/data/page-type-embeddings.js";
import { scorePage, aggregate, type PageScore } from "./context-eval-core.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const PAGES_DIR = join(HERE, "corpus", "stress");
const RESULTS_DIR = join(HERE, "results");

/**
 * Fusion weights reported for transparency. These are REPORTED, not tuned: the
 * shipped weight (DEFAULT_VIT_FUSION_WEIGHT) is argued from failure-mode
 * asymmetry in screen-state.ts, and picking the argmax of this sweep would spend
 * this corpus as a held-out set.
 */
const WEIGHTS = (process.env.WEIGHTS ?? "0,0.25,0.5,0.75,1")
  .split(",")
  .map((s) => Number(s.trim()))
  .filter((n) => Number.isFinite(n) && n >= 0 && n <= 1);

async function main(): Promise<void> {
  // Fail loudly if someone ever names a stress page after a dev-corpus page:
  // the two sets must stay disjoint or "held out" means nothing.
  const devNames = new Set(CORPUS.map((c) => c.name));
  const collisions = stressPageNames().filter((n) => devNames.has(n));
  if (collisions.length) {
    throw new Error(
      `stress pages collide with the dev corpus: ${collisions.join(", ")}. ` +
        `The stress set must be disjoint from the tuning set.`
    );
  }

  const keepPages = process.argv.includes("--keep-pages");
  const useVit = process.env.VIT !== "0";
  mkdirSync(PAGES_DIR, { recursive: true });

  console.log(`[stress-eval] ${STRESS_CORPUS.length} adversarial pages`);

  let classifier = null as Awaited<ReturnType<typeof createClipPageTypeClassifier>> | null;
  let loadMs = 0;
  if (useVit) {
    const s = performance.now();
    classifier = await createClipPageTypeClassifier({
      model: process.env.VIT_MODEL ?? DEFAULT_VIT_MODEL,
      ...(process.env.VIT_DTYPE ? { dtype: process.env.VIT_DTYPE } : {}),
      textBank: PAGE_TYPE_TEXT_BANK,
    });
    loadMs = performance.now() - s;
    console.log(
      `[stress-eval] ViT ready in ${Math.round(loadMs)}ms (${classifier.backend}/${classifier.dtype})`
    );
  }

  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const heuristicScores: PageScore[] = [];
  const vitScores: PageScore[] = [];
  const fusedScores: PageScore[] = [];
  const byWeight = new Map<number, PageScore[]>(WEIGHTS.map((w) => [w, []]));
  const rows: Record<string, unknown>[] = [];

  try {
    for (const page of STRESS_CORPUS) {
      const imgPath = join(PAGES_DIR, `${page.spec.name}.png`);
      writeFileSync(imgPath, await renderPage(page.spec));
      const frame = { width: page.spec.width, height: page.spec.height };

      const dets = await recognizeText(recognizer, imgPath, { clampFrame: frame });
      const tokens = dets.flatMap((d) => tokenize(d.text ?? ""));

      const heuristicState = summarizeScreen(dets, { frame });
      const hScore = scorePage(page.label, heuristicState, tokens);
      heuristicScores.push(hScore);

      let vitPageType: PageType | null = null;
      let vitConfidence = 0;
      let vitLatencyMs = 0;
      let vitTopSimilarity = 0;
      let abstained = false;
      let vitDecision: PageType = heuristicState.pageType;
      let fusedPageType = heuristicState.pageType;
      let fusedSource = heuristicState.pageTypeSource;
      let fScore = hScore;
      let vScore = hScore;

      if (classifier) {
        const cls = await classifier.classify(imgPath);
        vitPageType = cls.pageType;
        vitConfidence = cls.confidence;
        vitLatencyMs = cls.latencyMs;
        vitTopSimilarity = cls.similarities[cls.pageType] ?? 0;
        // Through the SHIPPED gate, so abstention is measured, not bypassed.
        const prior = toPageTypePrior(cls, { model: cls.model });
        abstained = Object.keys(prior.scores).length === 0;
        const vitState = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: 1 } });
        const fusedState = summarizeScreen(dets, {
          frame,
          vitPrior: { ...prior, weight: DEFAULT_VIT_FUSION_WEIGHT },
        });
        vScore = scorePage(page.label, vitState, tokens);
        fScore = scorePage(page.label, fusedState, tokens);
        vitDecision = vitState.pageType;
        fusedPageType = fusedState.pageType;
        fusedSource = fusedState.pageTypeSource;

        for (const w of WEIGHTS) {
          const s = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: w } });
          byWeight.get(w)!.push(scorePage(page.label, s, tokens));
        }
      }
      vitScores.push(vScore);
      fusedScores.push(fScore);

      rows.push({
        image: page.label.image,
        challenge: page.challenge,
        expected: page.label.pageType,
        heuristicPageType: heuristicState.pageType,
        heuristicScore: hScore.score,
        /** Raw classifier argmax, before the abstain gate. */
        vitRawPageType: vitPageType,
        /** What the classifier actually contributes after the gate (weight 1). */
        vitPageType: classifier ? vitDecision : null,
        vitConfidence: vitPageType ? round(vitConfidence) : null,
        vitTopSimilarity: vitPageType ? round(vitTopSimilarity) : null,
        vitAbstained: classifier ? abstained : null,
        vitLatencyMs: vitPageType ? Math.round(vitLatencyMs) : null,
        fusedPageType,
        fusedScore: fScore.score,
        fusedSource,
        factAccuracy: fScore.factAccuracy,
        keyTextRecall: fScore.keyTextRecall,
      });

      console.log(
        `[stress-eval] ${page.label.image.padEnd(26)} want=${String(page.label.pageType).padEnd(9)} ` +
          `heur=${heuristicState.pageType.padEnd(9)} ` +
          `vit=${String(classifier ? vitDecision : "-").padEnd(9)} fused=${fusedPageType}` +
          (abstained ? "  (abstained)" : "")
      );
    }
  } finally {
    await terminate();
    if (!keepPages) rmSync(PAGES_DIR, { recursive: true, force: true });
  }

  const report = {
    metric: "metric-1 generalization (adversarial synthetic)",
    provenance: "adversarial-synthetic",
    provenanceNote:
      "Pages authored by this team specifically to defeat the screen-state " +
      "lexicons: unseen vocabulary, unseen layouts, cross-class decoy words, and " +
      "one page whose correct answer is \"unknown\". Labels are declared by the " +
      "generator before any pipeline runs, so they cannot drift toward the " +
      "output. This measures generalization across wording and layout — it does " +
      "NOT measure real-world distribution. For that, see bench/holdout/.",
    model: classifier?.model ?? null,
    backend: classifier?.backend ?? null,
    dtype: classifier?.dtype ?? null,
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    modelLoadMs: Math.round(loadMs),
    config: classifier
      ? {
          fusionWeight: DEFAULT_VIT_FUSION_WEIGHT,
          minSimilarity: DEFAULT_VIT_MIN_SIMILARITY,
          minConfidence: DEFAULT_VIT_MIN_CONFIDENCE,
        }
      : null,
    conditions: {
      heuristic: aggregate(heuristicScores),
      ...(classifier
        ? { vit: aggregate(vitScores), fused: aggregate(fusedScores) }
        : {}),
    },
    pageTypeAccuracy: {
      heuristic: acc(rows, (r) => r.heuristicPageType === r.expected),
      ...(classifier
        ? {
            vitRaw: acc(rows, (r) => r.vitRawPageType === r.expected),
            vit: acc(rows, (r) => r.vitPageType === r.expected),
            fused: acc(rows, (r) => r.fusedPageType === r.expected),
          }
        : {}),
    },
    /**
     * Reported for transparency, NOT used to pick the shipped weight — see the
     * WEIGHTS comment above and DEFAULT_VIT_FUSION_WEIGHT in screen-state.ts.
     *
     * `pageTypeAccuracy` comes from `aggregate()`, which derives it from the same
     * `pageTypeCorrect` flag `scorePage()` already recorded. A second, hand-rolled
     * tally used to be spelled out here and was then silently overwritten by this
     * spread (TS2783) — identical value, but two computations of one number is how
     * they eventually disagree.
     */
    weightSweep: classifier
      ? WEIGHTS.map((w) => ({ weight: w, ...aggregate(byWeight.get(w)!) }))
      : [],
    pages: rows,
  };

  mkdirSync(RESULTS_DIR, { recursive: true });
  const outFile = join(RESULTS_DIR, "stress-eval.json");
  writeFileSync(outFile, JSON.stringify(report, null, 2));

  console.log("\n===== STRESS EVAL (generalization) =====");
  const a = report.pageTypeAccuracy as Record<string, number>;
  console.log(
    `page type     heuristic ${a.heuristic}` +
      (classifier ? `  vit ${a.vit}  fused ${a.fused}` : "")
  );
  const c = report.conditions as Record<string, { metric1Score: number }>;
  console.log(
    `metric 1      heuristic ${c.heuristic.metric1Score}` +
      (classifier ? `  vit ${c.vit.metric1Score}  fused ${c.fused.metric1Score}` : "")
  );
  if (classifier) {
    console.log("weight sweep  (reported, not tuned)");
    for (const w of report.weightSweep) {
      console.log(
        `  w=${String(w.weight).padEnd(5)} pageType ${String(w.pageTypeAccuracy).padEnd(7)} metric1 ${w.metric1Score}`
      );
    }
  }
  console.log(`Wrote ${outFile}`);
}

function acc(rows: Record<string, unknown>[], pred: (r: Record<string, unknown>) => boolean): number {
  if (!rows.length) return 0;
  return round(rows.filter(pred).length / rows.length);
}

function round(n: number): number {
  return Math.round(n * 10000) / 10000;
}

main().catch((err) => {
  console.error("[stress-eval] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
