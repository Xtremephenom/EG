/**
 * Pure-core tests for the zero-shot page-type classifier.
 *
 * Everything here runs without downloading a model: the maths (normalization,
 * cosine, softmax, per-class aggregation), the text-bank validation, and the
 * abstain gate are all separable from inference. The one impure piece — loading
 * CLIP's vision tower — is covered by benchmarks/vit-eval.ts against real
 * images, because a unit test that stubs an ONNX session proves nothing.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  l2Normalize,
  dot,
  cosineSimilarity,
  softmaxWithScale,
  aggregateZeroShotScores,
  toPageTypePrior,
  validateTextBank,
  flattenPrompts,
  defaultVitDtypeFor,
  DEFAULT_VIT_MIN_SIMILARITY,
  DEFAULT_VIT_MIN_CONFIDENCE,
  VIT_PAGE_TYPES,
  PAGE_TYPE_PROMPTS,
  CLIP_LOGIT_SCALE,
  type TextEmbeddingBank,
  type ZeroShotResult,
} from "../src/vit-classifier.js";
import { PAGE_TYPES } from "../src/screen-state.js";

// --- l2Normalize -----------------------------------------------------------

test("l2Normalize returns a unit vector", () => {
  const v = l2Normalize([3, 4]);
  assert.equal(Math.hypot(...v).toFixed(10), "1.0000000000");
  assert.deepEqual(v, [0.6, 0.8]);
});

test("l2Normalize leaves a zero vector alone instead of dividing by zero", () => {
  assert.deepEqual(l2Normalize([0, 0, 0]), [0, 0, 0]);
});

test("l2Normalize is idempotent to within float rounding", () => {
  const once = l2Normalize([1, 2, 3, 4]);
  const twice = l2Normalize(once);
  once.forEach((x, i) => assert.ok(Math.abs(x - twice[i]) < 1e-15, `${x} vs ${twice[i]}`));
});

// --- dot / cosineSimilarity ------------------------------------------------

test("dot rejects mismatched dimensions rather than silently truncating", () => {
  assert.throws(() => dot([1, 2, 3], [1, 2]), /dimension/i);
});

test("cosineSimilarity is 1 for identical, -1 for opposed, 0 for orthogonal", () => {
  assert.equal(cosineSimilarity([1, 0], [1, 0]), 1);
  assert.equal(cosineSimilarity([1, 0], [-1, 0]), -1);
  assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
});

test("cosineSimilarity ignores magnitude", () => {
  const a = cosineSimilarity([1, 1], [2, 0]);
  const b = cosineSimilarity([50, 50], [0.01, 0]);
  assert.ok(Math.abs(a - b) < 1e-12, `${a} vs ${b}`);
});

// --- softmaxWithScale ------------------------------------------------------

test("softmaxWithScale produces a distribution summing to 1", () => {
  const p = softmaxWithScale([0.2, 0.25, 0.3], CLIP_LOGIT_SCALE);
  const sum = p.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9, `sum was ${sum}`);
  assert.ok(p[2] > p[1] && p[1] > p[0], "order must be preserved");
});

test("softmaxWithScale is numerically stable at CLIP's logit scale", () => {
  // Without max-subtraction exp(100 * 8) overflows to Infinity and every
  // probability becomes NaN. This is the whole reason for the shift.
  const p = softmaxWithScale([8, 1, -3], CLIP_LOGIT_SCALE);
  assert.ok(p.every(Number.isFinite), `non-finite: ${p.join(",")}`);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9);
});

test("softmaxWithScale on an empty input returns an empty distribution", () => {
  assert.deepEqual(softmaxWithScale([], CLIP_LOGIT_SCALE), []);
});

// --- aggregateZeroShotScores ----------------------------------------------

/** Orthonormal-ish basis so each class's prompts point in a distinct direction. */
function basisBank(dim = 8): TextEmbeddingBank {
  const embeddings = VIT_PAGE_TYPES.flatMap((pageType, i) =>
    // Two prompts per class, both along axis i, so the class mean is unambiguous.
    [0, 1].map((k) => {
      const vec = new Array(dim).fill(0);
      vec[i] = 1;
      // Perturb the second prompt slightly: real prompt ensembles are not
      // identical, and the mean must still land on the class axis.
      if (k === 1) vec[(i + 1) % dim] = 0.05;
      return { pageType, prompt: `p${i}-${k}`, vector: l2Normalize(vec) };
    })
  );
  return { model: "test/basis", dim, dtype: "fp32", embeddings };
}

function axisFor(pageType: string, dim = 8): number[] {
  const v = new Array(dim).fill(0);
  v[VIT_PAGE_TYPES.indexOf(pageType as (typeof VIT_PAGE_TYPES)[number])] = 1;
  return v;
}

test("aggregateZeroShotScores picks the class whose prompt mean is closest", () => {
  const bank = basisBank();
  for (const want of VIT_PAGE_TYPES) {
    const out = aggregateZeroShotScores(axisFor(want), bank);
    assert.equal(out.pageType, want, `expected ${want}, got ${out.pageType}`);
    assert.ok(out.confidence > 0.5, `confidence ${out.confidence} for ${want}`);
  }
});

test("aggregateZeroShotScores averages prompts per class rather than taking a max", () => {
  const dim = 8;
  const bank: TextEmbeddingBank = {
    model: "test/mean",
    dim,
    dtype: "fp32",
    embeddings: [
      // "login" gets one perfect prompt and one useless one -> mean 0.5.
      { pageType: "login", prompt: "a", vector: l2Normalize([1, 0, 0, 0, 0, 0, 0, 0]) },
      { pageType: "login", prompt: "b", vector: l2Normalize([0, 0, 0, 0, 0, 0, 0, 1]) },
      // "form" gets two consistent, slightly-worse prompts -> mean ~0.7.
      { pageType: "form", prompt: "c", vector: l2Normalize([0.7, 0.7, 0, 0, 0, 0, 0, 0]) },
      { pageType: "form", prompt: "d", vector: l2Normalize([0.7, 0.7, 0, 0, 0, 0, 0, 0]) },
    ],
  };
  const out = aggregateZeroShotScores([1, 0, 0, 0, 0, 0, 0, 0], bank);
  // Max-pooling would pick login (1.0 > 0.707). Mean-pooling picks form.
  assert.equal(out.pageType, "form");
  assert.ok(out.similarities.form! > out.similarities.login!);
});

test("aggregateZeroShotScores emits every class in a fixed order", () => {
  const out = aggregateZeroShotScores(axisFor("table"), basisBank());
  for (const t of VIT_PAGE_TYPES) {
    assert.equal(typeof out.scores[t], "number", `missing score for ${t}`);
    assert.equal(typeof out.similarities[t], "number", `missing similarity for ${t}`);
  }
});

test("aggregateZeroShotScores rejects an image embedding of the wrong dimension", () => {
  assert.throws(() => aggregateZeroShotScores([1, 2, 3], basisBank(8)), /dimension/i);
});

// --- the abstain gate ------------------------------------------------------

function result(pageType: string, topSim: number, confidence: number): ZeroShotResult {
  const scores: Record<string, number> = {};
  const similarities: Record<string, number> = {};
  for (const t of VIT_PAGE_TYPES) {
    scores[t] = t === pageType ? confidence : (1 - confidence) / (VIT_PAGE_TYPES.length - 1);
    similarities[t] = t === pageType ? topSim : topSim * 0.6;
  }
  return {
    pageType: pageType as ZeroShotResult["pageType"],
    confidence,
    scores: scores as ZeroShotResult["scores"],
    similarities: similarities as ZeroShotResult["similarities"],
  };
}

test("toPageTypePrior passes a confident, well-matched answer through", () => {
  const prior = toPageTypePrior(result("login", 0.28, 0.96), { model: "m", weight: 0.75 });
  assert.equal(prior.scores.login, 0.96);
  assert.equal(prior.model, "m");
  assert.equal(prior.weight, 0.75);
});

test("toPageTypePrior abstains when top similarity is below the floor", () => {
  // The measured stress-sparse case: confidence 0.389 clears the confidence gate
  // but similarity 0.157 does not. Only the similarity floor catches it, which is
  // exactly why the gate is not softmax-only.
  const prior = toPageTypePrior(result("table", 0.157, 0.389));
  assert.deepEqual(prior.scores, {});
  assert.ok(0.389 >= DEFAULT_VIT_MIN_CONFIDENCE, "guard: confidence gate would have passed");
});

test("toPageTypePrior abstains on a low-confidence tie even when similarity is high", () => {
  const prior = toPageTypePrior(result("form", 0.31, 0.2));
  assert.deepEqual(prior.scores, {});
});

test("toPageTypePrior thresholds are overridable", () => {
  const r = result("table", 0.157, 0.389);
  assert.deepEqual(toPageTypePrior(r, { minSimilarity: 0.1 }).scores.table, 0.389);
  assert.deepEqual(toPageTypePrior(r, { minSimilarity: 0.1, minConfidence: 0.9 }).scores, {});
});

test("the abstain floor sits below every similarity measured on a correct call", () => {
  // Lowest correct top-similarity observed across both corpora was article.png
  // at 0.2286 (benchmarks/results/vit-ablation.json). If someone raises the floor
  // past that, this test tells them they are about to reject correct answers.
  assert.ok(
    DEFAULT_VIT_MIN_SIMILARITY < 0.2286,
    `floor ${DEFAULT_VIT_MIN_SIMILARITY} would reject article.png (0.2286)`
  );
  assert.ok(
    DEFAULT_VIT_MIN_SIMILARITY > 0.157,
    `floor ${DEFAULT_VIT_MIN_SIMILARITY} would accept stress-sparse.png (0.157)`
  );
});

test("an abstaining prior leaves the heuristic in sole charge", () => {
  const prior = toPageTypePrior(result("table", 0.05, 0.9));
  assert.equal(Object.keys(prior.scores).length, 0);
});

// --- text bank validation --------------------------------------------------
// validateTextBank reports problems rather than throwing, so a caller can log
// all of them at once instead of fixing a generated file one error per run.

test("validateTextBank finds nothing wrong with the shape the builder emits", () => {
  assert.deepEqual(validateTextBank(basisBank()), []);
});

test("validateTextBank rejects a vector whose length disagrees with dim", () => {
  const bank = basisBank(8);
  bank.embeddings[0].vector = [1, 0, 0];
  const problems = validateTextBank(bank);
  assert.equal(problems.length, 1);
  assert.match(problems[0], /dim 3, expected 8/);
});

test("validateTextBank rejects an empty bank", () => {
  const problems = validateTextBank({ model: "m", dim: 4, dtype: "fp32", embeddings: [] });
  assert.ok(problems.some((p) => /no embeddings/.test(p)), problems.join("; "));
});

test("validateTextBank rejects a bank missing a page type", () => {
  const bank = basisBank();
  bank.embeddings = bank.embeddings.filter((e) => e.pageType !== "settings");
  const problems = validateTextBank(bank);
  assert.ok(problems.some((p) => p.includes("settings")), problems.join("; "));
});

test("validateTextBank catches a non-finite value and a duplicate prompt", () => {
  const bank = basisBank();
  bank.embeddings[0].vector[0] = Number.NaN;
  bank.embeddings[1].prompt = bank.embeddings[0].prompt;
  const problems = validateTextBank(bank);
  assert.ok(problems.some((p) => /non-finite/.test(p)), problems.join("; "));
  assert.ok(problems.some((p) => /duplicate/.test(p)), problems.join("; "));
});

test("validateTextBank rejects a non-positive dim", () => {
  const bank = basisBank();
  bank.dim = 0;
  assert.ok(validateTextBank(bank).some((p) => /positive integer/.test(p)));
});

test("the committed prompt bank passes validation", async () => {
  // Guards the generated file: if a rebuild ever emits a malformed bank, this
  // fails in unit tests instead of at model-load time on someone's laptop.
  const { PAGE_TYPE_TEXT_BANK } = await import("../src/data/page-type-embeddings.js");
  assert.deepEqual(validateTextBank(PAGE_TYPE_TEXT_BANK), []);
  assert.equal(PAGE_TYPE_TEXT_BANK.embeddings.length, flattenPrompts().length);
});

// --- prompts / dtype -------------------------------------------------------

test("flattenPrompts preserves the class of every prompt", () => {
  const flat = flattenPrompts();
  const total = Object.values(PAGE_TYPE_PROMPTS).reduce((a, p) => a + p.length, 0);
  assert.equal(flat.length, total);
  for (const { pageType, prompt } of flat) {
    assert.ok(
      PAGE_TYPE_PROMPTS[pageType].includes(prompt),
      `${prompt} attributed to the wrong class`
    );
  }
});

test("every classifiable page type has at least two prompts to ensemble", () => {
  for (const t of VIT_PAGE_TYPES) {
    assert.ok(
      (PAGE_TYPE_PROMPTS[t]?.length ?? 0) >= 2,
      `${t} has too few prompts for an ensemble`
    );
  }
});

test("VIT_PAGE_TYPES is the page-type list minus unknown", () => {
  // "unknown" is an abstention, not something a prompt can describe. If someone
  // adds a page type to screen-state.ts this fails until they add prompts too.
  assert.deepEqual(
    [...VIT_PAGE_TYPES].sort(),
    PAGE_TYPES.filter((t) => t !== "unknown").sort()
  );
});

test("defaultVitDtypeFor picks fp16 only on WebGPU", () => {
  // Measured: fp16 will not load on the Node CPU execution provider, and int8
  // collapses CLIP's embedding geometry. fp32 is the only safe CPU/WASM choice.
  assert.equal(defaultVitDtypeFor("webgpu"), "fp16");
  assert.equal(defaultVitDtypeFor("wasm"), "fp32");
  assert.equal(defaultVitDtypeFor("cpu"), "fp32");
});
