import { test } from "node:test";
import assert from "node:assert/strict";
import {
  tokenize,
  prf,
  levenshtein,
  cer,
  aggregatePRF,
} from "../benchmarks/text-eval.js";

test("tokenize lowercases and splits on non-alphanumeric", () => {
  assert.deepEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"]);
  assert.deepEqual(tokenize("  "), []);
});

test("prf: perfect match", () => {
  const r = prf(["a", "b", "c"], ["a", "b", "c"]);
  assert.equal(r.precision, 1);
  assert.equal(r.recall, 1);
  assert.equal(r.f1, 1);
});

test("prf: partial recall and precision", () => {
  // expected a b c ; actual a b x -> tp=2, fp=1, fn=1
  const r = prf(["a", "b", "c"], ["a", "b", "x"]);
  assert.equal(r.truePositives, 2);
  assert.equal(r.falsePositives, 1);
  assert.equal(r.falseNegatives, 1);
  assert.ok(Math.abs(r.precision - 2 / 3) < 1e-3);
  assert.ok(Math.abs(r.recall - 2 / 3) < 1e-3);
});

test("prf: multiset counts duplicates correctly", () => {
  // expected has two 'a'; actual has three 'a' -> tp=2, fp=1, fn=0
  const r = prf(["a", "a", "b"], ["a", "a", "a"]);
  assert.equal(r.truePositives, 2);
  assert.equal(r.falsePositives, 1);
  assert.equal(r.falseNegatives, 1); // 'b' missing
});

test("prf: empty expected and actual is perfect", () => {
  const r = prf([], []);
  assert.equal(r.precision, 1);
  assert.equal(r.recall, 1);
});

test("levenshtein basic distances", () => {
  assert.equal(levenshtein("kitten", "sitting"), 3);
  assert.equal(levenshtein("", "abc"), 3);
  assert.equal(levenshtein("same", "same"), 0);
});

test("cer normalizes whitespace and divides by reference length", () => {
  assert.equal(cer("hello", "hello"), 0);
  assert.equal(cer("hello", "hallo"), 0.2); // 1 sub / 5
  assert.equal(cer("", ""), 0);
  assert.equal(cer("", "x"), 1);
});

test("aggregatePRF micro-averages across pairs", () => {
  const r = aggregatePRF([
    { expected: ["a", "b"], actual: ["a", "b"] },
    { expected: ["c"], actual: ["x"] },
  ]);
  // total tp=2, fp=1, fn=1
  assert.equal(r.truePositives, 2);
  assert.equal(r.falsePositives, 1);
  assert.equal(r.falseNegatives, 1);
});
