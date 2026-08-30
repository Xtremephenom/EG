/**
 * Text-evaluation metrics for OCR / visual-context accuracy (§25).
 *
 * Pure and deterministic so it is unit-tested directly. Used by ocr-eval.ts to
 * score recognized text against synthetic ground truth. Multiset-based so
 * repeated words are counted correctly.
 */

/** Lowercase, split on non-alphanumeric, drop empties. */
export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/i)
    .filter((t) => t.length > 0);
}

export interface PRF {
  precision: number;
  recall: number;
  f1: number;
  truePositives: number;
  falsePositives: number;
  falseNegatives: number;
}

/** Multiset precision/recall/F1 of `actual` tokens against `expected` tokens. */
export function prf(expected: string[], actual: string[]): PRF {
  const expCount = new Map<string, number>();
  for (const t of expected) expCount.set(t, (expCount.get(t) ?? 0) + 1);

  let tp = 0;
  const remaining = new Map(expCount);
  for (const t of actual) {
    const n = remaining.get(t) ?? 0;
    if (n > 0) {
      tp++;
      remaining.set(t, n - 1);
    }
  }
  const fp = actual.length - tp;
  const fn = expected.length - tp;
  const precision = actual.length ? tp / actual.length : expected.length ? 0 : 1;
  const recall = expected.length ? tp / expected.length : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    truePositives: tp,
    falsePositives: fp,
    falseNegatives: fn,
  };
}

/** Levenshtein edit distance between two strings. */
export function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Array(n + 1);
  let curr = new Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    [prev, curr] = [curr, prev];
  }
  return prev[n];
}

/** Character error rate: edit distance normalized by reference length. */
export function cer(reference: string, hypothesis: string): number {
  const ref = reference.replace(/\s+/g, " ").trim();
  const hyp = hypothesis.replace(/\s+/g, " ").trim();
  if (ref.length === 0) return hyp.length === 0 ? 0 : 1;
  return round4(levenshtein(ref, hyp) / ref.length);
}

/** Aggregate PRF over many (expected, actual) token pairs (micro-average). */
export function aggregatePRF(pairs: Array<{ expected: string[]; actual: string[] }>): PRF {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  for (const { expected, actual } of pairs) {
    const r = prf(expected, actual);
    tp += r.truePositives;
    fp += r.falsePositives;
    fn += r.falseNegatives;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    truePositives: tp,
    falsePositives: fp,
    falseNegatives: fn,
  };
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}
