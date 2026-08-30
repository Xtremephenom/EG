/**
 * Held-out corpus runner — the only metric-1 number scored on pages we did not
 * write (bench/holdout/, see its README).
 *
 *   npm run holdout:eval
 *   VIT=0 npm run holdout:eval     # OCR + heuristics only, no image model
 *
 * Same scorer and same three conditions as context-eval / stress-eval, so the
 * three numbers are directly comparable: dev corpus (ours) → adversarial
 * synthetic (ours, harder) → third-party captured (not ours). The last one is the
 * only one that supports a real-world claim, and it is the artifact R15 needs.
 *
 * Writes benchmarks/results/holdout-eval.json, tagged
 * `provenance: "third-party-captured"`. With no labelled pages present it exits 0
 * and writes NOTHING: an absent artifact keeps R15 at PARTIAL, which is the
 * honest state. Never fabricate this file.
 *
 * The tag alone does not earn R15 a PASS — the harness also requires
 * HOLDOUT_MIN_PAGES pages, because on a handful of pages one label swings
 * page-type accuracy by tens of points. Below the floor the score is written and
 * reported, and R15 says why it is not a generalization result.
 *
 * The report records a SHA-256 of labels.json. If a label is edited after seeing
 * a score, the hash moves — which is the whole reason it is in there.
 */

import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join, resolve, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import {
  summarizeScreen,
  tokenize,
  PAGE_TYPES,
  DEFAULT_VIT_FUSION_WEIGHT,
  type PageType,
} from "../src/screen-state.js";
import {
  createClipPageTypeClassifier,
  toPageTypePrior,
  DEFAULT_VIT_MODEL,
  DEFAULT_VIT_MIN_SIMILARITY,
  DEFAULT_VIT_MIN_CONFIDENCE,
} from "../src/vit-classifier.js";
import { PAGE_TYPE_TEXT_BANK } from "../src/data/page-type-embeddings.js";
import {
  scorePage,
  aggregate,
  FACT_KEYS,
  type ContextLabel,
  type PageScore,
} from "./context-eval-core.js";
// Single source of truth for the floor, shared with the harness that enforces it.
import { HOLDOUT_MIN_PAGES } from "./browser/verify-core.js";
import type { ScreenFacts } from "../src/screen-state.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..", "..", "..");
const HOLDOUT_DIR = join(REPO_ROOT, "bench", "holdout");
const PAGES_DIR = join(HOLDOUT_DIR, "pages");
const LABELS_FILE = join(HOLDOUT_DIR, "labels.json");
const RESULTS_DIR = join(HERE, "results");
const OUT_FILE = join(RESULTS_DIR, "holdout-eval.json");

const WEIGHTS = (process.env.WEIGHTS ?? "0,0.25,0.5,0.75,1")
  .split(",")
  .map((s) => Number(s.trim()))
  .filter((n) => Number.isFinite(n) && n >= 0 && n <= 1);

interface RawEntry {
  image?: string;
  labelled?: boolean;
  capturedFrom?: string | null;
  capturedAt?: string | null;
  width?: number | null;
  height?: number | null;
  pageType?: string | null;
  interactive?: string[];
  facts?: Record<string, boolean | null>;
  keyTexts?: string[];
}

interface Prepared {
  label: ContextLabel;
  file: string;
  frame: { width: number; height: number };
  capturedFrom: string | null;
  capturedAt: string | null;
}

/**
 * Turn a hand-written entry into a scorable label, or explain why it cannot be.
 * Strict on purpose: a page that is silently dropped for a typo'd page type
 * would quietly shrink the held-out set, and a page scored against a
 * half-written label would quietly deflate it. Both are worse than an error.
 */
function prepare(raw: RawEntry, index: number): Prepared | { skip: string } {
  const where = raw.image ? `"${raw.image}"` : `entry #${index}`;
  if (!raw.image) return { skip: `${where}: no "image"` };
  if (raw.labelled !== true) return { skip: `${where}: labelled is not true` };

  const file = join(PAGES_DIR, raw.image);
  if (!existsSync(file)) return { skip: `${where}: no such file in pages/` };

  if (!raw.pageType || !(PAGE_TYPES as readonly string[]).includes(raw.pageType)) {
    throw new Error(
      `${where}: pageType ${JSON.stringify(raw.pageType)} is not one of ${PAGE_TYPES.join(", ")}`
    );
  }
  const facts = raw.facts ?? {};
  const missing = FACT_KEYS.filter((k) => typeof facts[k] !== "boolean");
  if (missing.length) {
    throw new Error(`${where}: facts must be true/false, missing or null: ${missing.join(", ")}`);
  }
  const width = Number(raw.width);
  const height = Number(raw.height);
  if (!(width > 0 && height > 0)) {
    throw new Error(`${where}: width/height missing — re-run npm run holdout:label`);
  }
  if (!raw.capturedFrom) {
    throw new Error(
      `${where}: capturedFrom is required — a held-out page with no recorded source ` +
        `cannot be shown to be third-party. See bench/holdout/README.md.`
    );
  }

  return {
    label: {
      image: raw.image,
      pageType: raw.pageType as PageType,
      interactive: raw.interactive ?? [],
      facts: Object.fromEntries(FACT_KEYS.map((k) => [k, facts[k] as boolean])) as unknown as ScreenFacts,
      keyTexts: raw.keyTexts ?? [],
    },
    file,
    frame: { width, height },
    capturedFrom: raw.capturedFrom,
    capturedAt: raw.capturedAt ?? null,
  };
}

async function main(): Promise<void> {
  if (!existsSync(LABELS_FILE)) {
    console.log(`[holdout:eval] no ${rel(LABELS_FILE)} — nothing to score.`);
    console.log(`[holdout:eval] capture pages first: see ${rel(join(HOLDOUT_DIR, "README.md"))}`);
    return;
  }

  const labelsRaw = readFileSync(LABELS_FILE, "utf8");
  const labelsHash = createHash("sha256").update(labelsRaw).digest("hex");
  const entries: RawEntry[] = (JSON.parse(labelsRaw).pages ?? []) as RawEntry[];

  const prepared: Prepared[] = [];
  const skipped: string[] = [];
  for (const [i, raw] of entries.entries()) {
    const r = prepare(raw, i);
    if ("skip" in r) skipped.push(r.skip);
    else prepared.push(r);
  }

  if (!prepared.length) {
    console.log(`[holdout:eval] 0 labelled pages (${skipped.length} skipped).`);
    for (const s of skipped) console.log(`[holdout:eval]   - ${s}`);
    console.log(
      `[holdout:eval] writing nothing. R15 stays PARTIAL until third-party pages are captured — ` +
        `an absent artifact is honest, a fabricated one is not.`
    );
    return;
  }

  const useVit = process.env.VIT !== "0";
  console.log(`[holdout:eval] ${prepared.length} held-out page(s), ${skipped.length} skipped`);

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
      `[holdout:eval] ViT ready in ${Math.round(loadMs)}ms (${classifier.backend}/${classifier.dtype})`
    );
  }

  const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });

  const heuristicScores: PageScore[] = [];
  const vitScores: PageScore[] = [];
  const fusedScores: PageScore[] = [];
  const blindScores: PageScore[] = [];
  const byWeight = new Map<number, PageScore[]>(WEIGHTS.map((w) => [w, []]));
  const rows: Record<string, unknown>[] = [];
  const latencies: number[] = [];
  let abstainedCount = 0;

  try {
    for (const page of prepared) {
      const { label, file, frame } = page;
      const dets = await recognizeText(recognizer, file, { clampFrame: frame });
      const tokens = dets.flatMap((d) => tokenize(d.text ?? ""));

      const heuristicState = summarizeScreen(dets, { frame });
      const hScore = scorePage(label, heuristicState, tokens);
      heuristicScores.push(hScore);

      let vitRaw: PageType | null = null;
      let vitDecision: PageType = heuristicState.pageType;
      let fusedState = heuristicState;
      let vScore = hScore;
      let fScore = hScore;
      let bScore = scorePage(label, summarizeScreen([], { frame }), []);
      let abstained = false;
      let confidence = 0;
      let topSimilarity = 0;

      if (classifier) {
        const cls = await classifier.classify(file);
        vitRaw = cls.pageType;
        confidence = cls.confidence;
        topSimilarity = cls.similarities[cls.pageType] ?? 0;
        latencies.push(cls.latencyMs);

        // Through the SHIPPED gate: abstention is measured, never bypassed.
        const prior = toPageTypePrior(cls, { model: cls.model });
        abstained = Object.keys(prior.scores).length === 0;
        if (abstained) abstainedCount++;

        const vitState = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: 1 } });
        fusedState = summarizeScreen(dets, {
          frame,
          vitPrior: { ...prior, weight: DEFAULT_VIT_FUSION_WEIGHT },
        });
        vitDecision = vitState.pageType;
        vScore = scorePage(label, vitState, tokens);
        fScore = scorePage(label, fusedState, tokens);
        // OCR withheld entirely: the canvas/WebGL condition, and the answer to
        // "is this a vision model or OCR with extra steps?" on real pages.
        bScore = scorePage(label, summarizeScreen([], { frame, vitPrior: prior }), []);

        for (const w of WEIGHTS) {
          const s = summarizeScreen(dets, { frame, vitPrior: { ...prior, weight: w } });
          byWeight.get(w)!.push(scorePage(label, s, tokens));
        }
      }
      vitScores.push(vScore);
      fusedScores.push(fScore);
      blindScores.push(bScore);

      rows.push({
        image: label.image,
        capturedFrom: page.capturedFrom,
        capturedAt: page.capturedAt,
        frame: [frame.width, frame.height],
        expected: label.pageType,
        heuristicPageType: heuristicState.pageType,
        heuristicScore: hScore.score,
        vitRawPageType: vitRaw,
        vitPageType: classifier ? vitDecision : null,
        vitConfidence: vitRaw ? round(confidence) : null,
        vitTopSimilarity: vitRaw ? round(topSimilarity) : null,
        vitAbstained: classifier ? abstained : null,
        fusedPageType: fusedState.pageType,
        fusedScore: fScore.score,
        fusedSource: fusedState.pageTypeSource,
        ocrBlindPageType: classifier ? bScore.predictedPageType : null,
        factAccuracy: fScore.factAccuracy,
        interactiveRecall: fScore.interactiveRecall,
        keyTextRecall: fScore.keyTextRecall,
        ocrSpans: dets.length,
      });

      console.log(
        `[holdout:eval] ${label.image.slice(0, 30).padEnd(30)} want=${label.pageType.padEnd(9)} ` +
          `heur=${heuristicState.pageType.padEnd(9)} vit=${String(classifier ? vitDecision : "-").padEnd(9)} ` +
          `fused=${fusedState.pageType}${abstained ? "  (abstained)" : ""}`
      );
    }
  } finally {
    await terminate();
  }

  const sortedLat = [...latencies].sort((a, b) => a - b);
  const report = {
    metric: "metric-1 generalization (third-party captured)",
    provenance: "third-party-captured",
    provenanceNote:
      "Pages captured from software this team did not write (see bench/holdout/README.md for " +
      "the capture rules and each page's recorded source). Labels are hand-written from the " +
      "image before any pipeline runs; labelsSha256 below pins the label file, so a label " +
      "edited after seeing a score is visible across runs. Pages themselves are gitignored: " +
      "third-party screenshots are not ours to redistribute. This is the only metric-1 number " +
      "in this repo scored on a real-world distribution.",
    labelsFile: rel(LABELS_FILE),
    labelsSha256: labelsHash,
    sources: rows.map((r) => r.capturedFrom),
    model: classifier?.model ?? null,
    backend: classifier?.backend ?? null,
    dtype: classifier?.dtype ?? null,
    runtime: `node ${process.version} ${process.platform}/${process.arch}`,
    timestamp: new Date().toISOString(),
    modelLoadMs: Math.round(loadMs),
    pageCount: prepared.length,
    skippedCount: skipped.length,
    skipped,
    abstainedCount,
    config: classifier
      ? {
          fusionWeight: DEFAULT_VIT_FUSION_WEIGHT,
          minSimilarity: DEFAULT_VIT_MIN_SIMILARITY,
          minConfidence: DEFAULT_VIT_MIN_CONFIDENCE,
        }
      : null,
    latency: classifier
      ? {
          perImageMedianMs: sortedLat.length
            ? Math.round(sortedLat[Math.floor(sortedLat.length / 2)])
            : null,
        }
      : null,
    conditions: {
      heuristic: aggregate(heuristicScores),
      ...(classifier
        ? {
            vit: aggregate(vitScores),
            fused: aggregate(fusedScores),
            /** Pixels only, OCR withheld — not a headline number, a diagnostic. */
            ocrBlindVit: aggregate(blindScores),
          }
        : {}),
    },
    pageTypeAccuracy: {
      heuristic: acc(rows, (r) => r.heuristicPageType === r.expected),
      ...(classifier
        ? {
            vitRaw: acc(rows, (r) => r.vitRawPageType === r.expected),
            vit: acc(rows, (r) => r.vitPageType === r.expected),
            fused: acc(rows, (r) => r.fusedPageType === r.expected),
            ocrBlindVit: acc(rows, (r) => r.ocrBlindPageType === r.expected),
          }
        : {}),
    },
    /**
     * Reported for transparency, NOT used to pick the shipped weight — doing so
     * would turn the only generalization set into a tuning set.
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
  writeFileSync(OUT_FILE, JSON.stringify(report, null, 2));

  console.log("\n===== HOLDOUT EVAL (third-party captured) =====");
  const a = report.pageTypeAccuracy as Record<string, number>;
  const c = report.conditions as Record<string, { metric1Score: number }>;
  console.log(`pages         ${report.pageCount} (${report.skippedCount} skipped)`);
  console.log(
    `page type     heuristic ${a.heuristic}` +
      (classifier ? `  vit ${a.vit}  fused ${a.fused}  ocr-blind ${a.ocrBlindVit}` : "")
  );
  console.log(
    `metric 1      heuristic ${c.heuristic.metric1Score}` +
      (classifier ? `  vit ${c.vit.metric1Score}  fused ${c.fused.metric1Score}` : "")
  );
  if (classifier) console.log(`abstained     ${abstainedCount}/${report.pageCount}`);
  console.log(`Wrote ${rel(OUT_FILE)}`);
  if (prepared.length < HOLDOUT_MIN_PAGES) {
    console.log(
      `\n[holdout:eval] NOTE: ${prepared.length} page(s) is below the ${HOLDOUT_MIN_PAGES}-page floor R15 ` +
        `needs. The score above is real but too small to call generalization — one label swings it by ` +
        `tens of points. R15 will read PARTIAL and say so. Capture more (README asks for 12–20).`
    );
  }
  console.log(
    `Next: npm run evidence:collect  (${
      prepared.length >= HOLDOUT_MIN_PAGES ? "flips R15 to PASS" : "R15 stays PARTIAL until 8+ pages"
    })`
  );
}

function acc(
  rows: Record<string, unknown>[],
  pred: (r: Record<string, unknown>) => boolean
): number {
  if (!rows.length) return 0;
  return round(rows.filter(pred).length / rows.length);
}

function round(n: number): number {
  return Math.round(n * 10000) / 10000;
}

function rel(p: string): string {
  return relative(REPO_ROOT, p).replace(/\\/g, "/");
}

main().catch((err) => {
  console.error("[holdout:eval] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
