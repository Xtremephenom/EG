/**
 * Context-eval scoring core (metric 1 — accuracy of visual context from screen).
 *
 * Pure + deterministic: given a ground-truth label and the ScreenState the
 * vision pipeline produced for that page, compute how well Role 4 understood
 * the screen. Kept dependency-free (no OCR, no I/O) so it is unit-tested
 * directly with hand-built states, mirroring the bench-core / bench-node split.
 *
 * Metric 1 composite per page = weighted sum of four axes:
 *   - page-type correctness   (did we name the screen right?)
 *   - fact accuracy           (password field? submit? tabular? faces? input?)
 *   - interactive recall      (did we find the expected controls?)
 *   - key-text recall         (did OCR read the words that matter?)
 *
 * This is honest about its substrate: on synthetic browser UI the object
 * detector contributes ~0 (established empirically — DETR needs photo texture),
 * so screen understanding here is carried by OCR + the screen-state reasoner.
 */

import type { PageType, ScreenFacts, ScreenState } from "../src/screen-state.js";
import { tokenize } from "../src/screen-state.js";

/** One labelled page: the ground-truth answers about what is on it. */
export interface ContextLabel {
  image: string;
  pageType: PageType;
  /** Salient headings expected on the page (informational; not scored directly). */
  headings?: string[];
  /** Expected interactive controls, as normalized labels ("username", "log in"). */
  interactive?: string[];
  facts: ScreenFacts;
  /** Individual tokens OCR is expected to recognize (lowercase). */
  keyTexts: string[];
}

export const FACT_KEYS: (keyof ScreenFacts)[] = [
  "hasTextInput",
  "hasPasswordField",
  "hasSubmitAction",
  "hasFaces",
  "hasTabularData",
];

/** Metric-1 axis weights (sum to 1). */
export const WEIGHTS = {
  pageType: 0.35,
  facts: 0.25,
  interactive: 0.2,
  keyText: 0.2,
} as const;

export interface FactDetail {
  expected: boolean;
  predicted: boolean;
  correct: boolean;
}

export interface PageScore {
  image: string;
  expectedPageType: PageType;
  predictedPageType: PageType;
  pageTypeCorrect: boolean;
  pageTypeConfidence: number;
  factAccuracy: number;
  factDetail: Record<string, FactDetail>;
  interactiveRecall: number;
  matchedInteractive: string[];
  missedInteractive: string[];
  keyTextRecall: number;
  missedKeyTexts: string[];
  /** Weighted composite of the four axes, 0..1. */
  score: number;
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

/** Per-fact correctness and mean accuracy over the five boolean facts. */
export function scoreFacts(
  expected: ScreenFacts,
  predicted: ScreenFacts
): { accuracy: number; detail: Record<string, FactDetail> } {
  const detail: Record<string, FactDetail> = {};
  let correct = 0;
  for (const k of FACT_KEYS) {
    const e = expected[k];
    const p = predicted[k];
    const ok = e === p;
    if (ok) correct++;
    detail[k] = { expected: e, predicted: p, correct: ok };
  }
  return { accuracy: round4(correct / FACT_KEYS.length), detail };
}

/**
 * Fraction of expected interactive labels found among the predicted interactive
 * element texts. A label matches when all its tokens appear in some predicted
 * element's tokens (so "log in" matches a "Log in" button).
 */
export function scoreInteractive(
  expected: string[] | undefined,
  predictedTexts: string[]
): { recall: number; matched: string[]; missed: string[] } {
  const exp = expected ?? [];
  if (exp.length === 0) return { recall: 1, matched: [], missed: [] };
  const predTokenSets = predictedTexts.map((t) => new Set(tokenize(t)));
  const matched: string[] = [];
  const missed: string[] = [];
  for (const label of exp) {
    const labelTokens = tokenize(label);
    const found =
      labelTokens.length > 0 &&
      predTokenSets.some((set) => labelTokens.every((tok) => set.has(tok)));
    (found ? matched : missed).push(label);
  }
  return { recall: round4(matched.length / exp.length), matched, missed };
}

/** Fraction of expected key-text tokens present in the recognized token set. */
export function scoreKeyText(
  keyTexts: string[],
  recognizedTokens: string[]
): { recall: number; missed: string[] } {
  if (keyTexts.length === 0) return { recall: 1, missed: [] };
  const recognized = new Set(recognizedTokens.map((t) => t.toLowerCase()));
  const missed = keyTexts.filter((k) => !recognized.has(k.toLowerCase()));
  return {
    recall: round4((keyTexts.length - missed.length) / keyTexts.length),
    missed,
  };
}

/** Score one page's ScreenState against its ground-truth label. */
export function scorePage(
  label: ContextLabel,
  state: ScreenState,
  recognizedTokens: string[]
): PageScore {
  const pageTypeCorrect = state.pageType === label.pageType;
  const facts = scoreFacts(label.facts, state.facts);
  const predictedInteractiveTexts = state.interactiveElements
    .map((e) => e.text ?? "")
    .filter((t) => t.length > 0);
  const interactive = scoreInteractive(label.interactive, predictedInteractiveTexts);
  const keyText = scoreKeyText(label.keyTexts, recognizedTokens);

  const score =
    (pageTypeCorrect ? 1 : 0) * WEIGHTS.pageType +
    facts.accuracy * WEIGHTS.facts +
    interactive.recall * WEIGHTS.interactive +
    keyText.recall * WEIGHTS.keyText;

  return {
    image: label.image,
    expectedPageType: label.pageType,
    predictedPageType: state.pageType,
    pageTypeCorrect,
    pageTypeConfidence: state.pageTypeConfidence,
    factAccuracy: facts.accuracy,
    factDetail: facts.detail,
    interactiveRecall: interactive.recall,
    matchedInteractive: interactive.matched,
    missedInteractive: interactive.missed,
    keyTextRecall: keyText.recall,
    missedKeyTexts: keyText.missed,
    score: round4(score),
  };
}

export interface ContextEvalSummary {
  pages: number;
  pageTypeAccuracy: number;
  meanFactAccuracy: number;
  meanInteractiveRecall: number;
  meanKeyTextRecall: number;
  /** The headline metric-1 number: mean per-page composite score. */
  metric1Score: number;
}

/** Aggregate per-page scores into the metric-1 summary. */
export function aggregate(scores: PageScore[]): ContextEvalSummary {
  const n = scores.length;
  if (n === 0) {
    return {
      pages: 0,
      pageTypeAccuracy: 0,
      meanFactAccuracy: 0,
      meanInteractiveRecall: 0,
      meanKeyTextRecall: 0,
      metric1Score: 0,
    };
  }
  const mean = (f: (s: PageScore) => number) =>
    round4(scores.reduce((sum, s) => sum + f(s), 0) / n);
  return {
    pages: n,
    pageTypeAccuracy: mean((s) => (s.pageTypeCorrect ? 1 : 0)),
    meanFactAccuracy: mean((s) => s.factAccuracy),
    meanInteractiveRecall: mean((s) => s.interactiveRecall),
    meanKeyTextRecall: mean((s) => s.keyTextRecall),
    metric1Score: mean((s) => s.score),
  };
}
