import { test } from "node:test";
import assert from "node:assert/strict";
import {
  scoreFacts,
  scoreInteractive,
  scoreKeyText,
  scorePage,
  aggregate,
  WEIGHTS,
  type ContextLabel,
} from "../benchmarks/context-eval-core.js";
import { summarizeScreen, type ScreenState, type ScreenFacts } from "../src/screen-state.js";
import type { VisionDetection } from "../../shared/interop.js";

const ALL_FALSE: ScreenFacts = {
  hasTextInput: false,
  hasPasswordField: false,
  hasSubmitAction: false,
  hasFaces: false,
  hasTabularData: false,
};

// ---- scoreFacts ------------------------------------------------------------

test("scoreFacts: perfect match scores 1", () => {
  const facts: ScreenFacts = { ...ALL_FALSE, hasPasswordField: true, hasTextInput: true };
  const r = scoreFacts(facts, facts);
  assert.equal(r.accuracy, 1);
  assert.equal(r.detail.hasPasswordField.correct, true);
});

test("scoreFacts: one wrong out of five scores 0.8", () => {
  const expected: ScreenFacts = { ...ALL_FALSE, hasSubmitAction: true };
  const predicted: ScreenFacts = { ...ALL_FALSE, hasSubmitAction: false };
  const r = scoreFacts(expected, predicted);
  assert.equal(r.accuracy, 0.8);
  assert.equal(r.detail.hasSubmitAction.correct, false);
});

// ---- scoreInteractive ------------------------------------------------------

test("scoreInteractive: multi-word label matches a button's tokens", () => {
  const r = scoreInteractive(["log in", "username"], ["Log in", "Username"]);
  assert.equal(r.recall, 1);
  assert.deepEqual(r.missed, []);
});

test("scoreInteractive: partial recall reported with the misses", () => {
  const r = scoreInteractive(["username", "password"], ["Username"]);
  assert.equal(r.recall, 0.5);
  assert.deepEqual(r.missed, ["password"]);
});

test("scoreInteractive: no expected controls -> full marks", () => {
  assert.equal(scoreInteractive([], ["anything"]).recall, 1);
  assert.equal(scoreInteractive(undefined, []).recall, 1);
});

// ---- scoreKeyText ----------------------------------------------------------

test("scoreKeyText: recall of expected tokens against recognized set", () => {
  const r = scoreKeyText(["sign", "in", "password"], ["sign", "in", "to", "your"]);
  assert.equal(r.recall, 0.6667);
  assert.deepEqual(r.missed, ["password"]);
});

test("scoreKeyText: empty keyTexts -> full marks", () => {
  assert.equal(scoreKeyText([], ["x"]).recall, 1);
});

// ---- scorePage composite ---------------------------------------------------

function stateWith(overrides: Partial<ScreenState>): ScreenState {
  return {
    pageType: "unknown",
    pageTypeConfidence: 0,
    pageTypeSource: "heuristic",
    pageTypeScores: {
      login: 0,
      form: 0,
      table: 0,
      article: 0,
      dashboard: 0,
      grid: 0,
      settings: 0,
      unknown: 0,
    },
    summary: "",
    counts: { total: 0, text: 0, face: 0, ui: 0, sensitiveCandidate: 0 },
    wordCount: 0,
    headings: [],
    interactiveElements: [],
    facts: ALL_FALSE,
    elements: [],
    ...overrides,
  };
}

test("scorePage: everything correct -> composite 1.0", () => {
  const label: ContextLabel = {
    image: "x.png",
    pageType: "login",
    interactive: ["log in"],
    facts: { ...ALL_FALSE, hasPasswordField: true, hasSubmitAction: true, hasTextInput: true },
    keyTexts: ["sign", "in"],
  };
  const state = stateWith({
    pageType: "login",
    facts: label.facts,
    interactiveElements: [{ role: "button", bbox: [0, 0, 10, 10], confidence: 1, text: "Log in" }],
  });
  const s = scorePage(label, state, ["sign", "in"]);
  assert.equal(s.pageTypeCorrect, true);
  assert.equal(s.factAccuracy, 1);
  assert.equal(s.interactiveRecall, 1);
  assert.equal(s.keyTextRecall, 1);
  assert.equal(s.score, 1);
});

test("scorePage: wrong page type costs exactly its weight", () => {
  const label: ContextLabel = {
    image: "x.png",
    pageType: "login",
    interactive: [],
    facts: ALL_FALSE,
    keyTexts: [],
  };
  // Facts/interactive/keyText all perfect; only the page type is wrong.
  const state = stateWith({ pageType: "form", facts: ALL_FALSE });
  const s = scorePage(label, state, []);
  assert.equal(s.pageTypeCorrect, false);
  assert.equal(s.score, Math.round((1 - WEIGHTS.pageType) * 10000) / 10000);
});

// ---- aggregate -------------------------------------------------------------

test("aggregate averages the per-page axes", () => {
  const scores = [
    scorePage(
      { image: "a", pageType: "login", interactive: [], facts: ALL_FALSE, keyTexts: [] },
      stateWith({ pageType: "login" }),
      []
    ),
    scorePage(
      { image: "b", pageType: "table", interactive: [], facts: ALL_FALSE, keyTexts: [] },
      stateWith({ pageType: "form" }), // wrong
      []
    ),
  ];
  const agg = aggregate(scores);
  assert.equal(agg.pages, 2);
  assert.equal(agg.pageTypeAccuracy, 0.5);
  assert.equal(agg.meanFactAccuracy, 1);
});

test("aggregate of no pages is all-zero (no divide-by-zero)", () => {
  const agg = aggregate([]);
  assert.equal(agg.pages, 0);
  assert.equal(agg.metric1Score, 0);
});

// ---- integration: real classifier state scored against a login label -------

test("scorePage over a real summarizeScreen state (login) scores high", () => {
  const login: VisionDetection[] = [
    { type: "text", text: "Sign in to your account", bbox: [250, 60, 300, 34], confidence: 0.9, source: "ocr" },
    { type: "text", text: "Username", bbox: [250, 100, 120, 22], confidence: 0.9, source: "ocr" },
    { type: "text", text: "Password", bbox: [250, 200, 120, 22], confidence: 0.9, source: "ocr" },
    { type: "text", text: "Log in", bbox: [360, 314, 90, 26], confidence: 0.9, source: "ocr" },
  ];
  const state = summarizeScreen(login);
  const label: ContextLabel = {
    image: "login-form.png",
    pageType: "login",
    interactive: ["username", "password", "log in"],
    facts: { hasTextInput: true, hasPasswordField: true, hasSubmitAction: true, hasFaces: false, hasTabularData: false },
    keyTexts: ["sign", "in", "username", "password", "log"],
  };
  const recognized = login.flatMap((d) => (d.text ?? "").toLowerCase().split(/[^a-z0-9]+/).filter(Boolean));
  const s = scorePage(label, state, recognized);
  assert.equal(s.pageTypeCorrect, true);
  assert.equal(s.factAccuracy, 1);
  assert.equal(s.interactiveRecall, 1);
  assert.equal(s.keyTextRecall, 1);
  assert.equal(s.score, 1);
});
