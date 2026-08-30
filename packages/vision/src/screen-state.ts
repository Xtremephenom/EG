/**
 * Screen-state understanding (Role 4 spec, metric 1 — 25%, the largest weight).
 *
 *   VisionDetection[]  ->  ScreenState
 *   "what is on this page, what are the interactive elements, what is the
 *    current state."  This output IS metric 1.
 *
 * Pure and deterministic: a heuristic reasoner over the detections produced by
 * the perception pipeline (OCR text + vision boxes + faces + optional DOM
 * hints). No model, no I/O, no network — so it is unit-tested directly with
 * hand-built detection arrays, and scored end-to-end against labelled pages by
 * bench/context-eval/.
 *
 * Scope / role boundary (§2, §17): this reports what is visually present and
 * what kind of screen it is. It makes NO sensitivity or redaction decision —
 * `type:"face"` / `type:"sensitive_candidate"` detections are surfaced as
 * counts and evidence for Role 5, never as verdicts.
 *
 * The classifier is intentionally transparent: signals are named constants and
 * the page-type score is a small weighted sum, so it can be tuned against the
 * context-eval curve and explained on a slide rather than being a black box.
 */

import type { VisionDetection, BBox } from "../../shared/interop.js";
import type { Frame } from "./geometry.js";

/** Coarse page category. Deliberately small + generic (not corpus-specific). */
export type PageType =
  | "login"
  | "form"
  | "table"
  | "article"
  | "dashboard"
  | "grid"
  | "settings"
  | "unknown";

/**
 * Where the committed `pageType` came from.
 *  - "heuristic": OCR/geometry weighted sum only (no model prior supplied).
 *  - "vit":       the model prior decided it; the heuristic had no signal at all
 *                 (e.g. canvas-rendered UI where OCR returns nothing).
 *  - "fused":     both contributed, blended as a distribution.
 */
export type PageTypeSource = "heuristic" | "vit" | "fused";

/**
 * Default blend weight for an image-model page-type prior against the OCR
 * heuristic. 1 = the model alone decides, 0 = the heuristic alone.
 *
 * 0.75: the prior is the primary page-type signal, and the heuristic breaks
 * near-ties. This is argued from the two signals' failure modes rather than
 * fitted to a corpus — the heuristic is a fixed word list, so on wording it has
 * never seen it fails *confidently wrong* (measured on the adversarial corpus:
 * "article" for a data table, "login" for a preferences page). The classifier's
 * failure mode is low similarity to every prompt, which its abstain gate
 * catches, so it withdraws instead of misleading. A confidently-wrong signal
 * must not be able to outvote a gated one.
 *
 * The dev corpus cannot settle this: its weight sweep is flat (page type 6/6 at
 * every weight from 0 to 1). Tuning on the adversarial corpus would destroy it
 * as a held-out set. Both sweeps are reported in full in
 * benchmarks/results/{vit-ablation,stress-eval}.json so the choice is auditable.
 *
 * This weight only moves page type — 0.35 of metric 1. State facts, the
 * interactive inventory and key-text recall come from detections and are
 * unaffected.
 */
export const DEFAULT_VIT_FUSION_WEIGHT = 0.75;

/**
 * A page-type prior produced by an image model (see vit-classifier.ts).
 *
 * Deliberately a plain data structure: screen-state stays pure and has no idea
 * a ViT exists. The caller runs the model and hands the scores in, so this
 * module remains unit-testable and the fusion is explainable on a slide.
 */
export interface PageTypePrior {
  /** Per-type probability, 0..1. Missing types are treated as 0. */
  scores: Partial<Record<PageType, number>>;
  /** Model id, carried through for provenance/reporting. */
  model?: string;
  /** Blend weight for this prior, 0..1. Overrides SummarizeOptions.vitWeight. */
  weight?: number;
}

/** Semantic role assigned to a detection when building the inventory. */
export type ElementRole =
  | "heading"
  | "button"
  | "field-label"
  | "value"
  | "text"
  | "face"
  | "sensitive"
  | "ui";

export interface ScreenElement {
  role: ElementRole;
  bbox: BBox;
  confidence: number;
  /** Recognized text, when the source detection carried any. */
  text?: string;
}

/** Structured yes/no facts about the current screen state. */
export interface ScreenFacts {
  /** A text input / field label is present. */
  hasTextInput: boolean;
  /** A password / passcode / CVV field is present. */
  hasPasswordField: boolean;
  /** A submit-style primary action (log in, save, submit, continue…) is present. */
  hasSubmitAction: boolean;
  /** At least one face candidate is present. */
  hasFaces: boolean;
  /** The layout reads as a data table (aligned columns + a header row). */
  hasTabularData: boolean;
}

export interface ScreenState {
  pageType: PageType;
  /** Heuristic confidence in the page-type call, 0..1. */
  pageTypeConfidence: number;
  /**
   * Provenance of `pageType`. "heuristic" unless a model prior was supplied to
   * summarizeScreen — so existing callers keep the exact previous behaviour.
   */
  pageTypeSource: PageTypeSource;
  /**
   * The score distribution the decision was read off, for transparency and for
   * the ablation harness. Raw weighted sums on the heuristic path; a normalized
   * probability distribution on the fused path.
   */
  pageTypeScores: Record<PageType, number>;
  /** Model id behind the prior, when one was supplied. */
  pageTypeModel?: string;
  /** One-line human-readable summary of the screen. */
  summary: string;
  counts: {
    total: number;
    text: number;
    face: number;
    ui: number;
    sensitiveCandidate: number;
  };
  /** Total recognized words across all text detections. */
  wordCount: number;
  /** Salient (large) headings, in reading order. */
  headings: string[];
  /** Buttons, field labels and UI controls, in reading order. */
  interactiveElements: ScreenElement[];
  facts: ScreenFacts;
  /** Full classified inventory (every detection), in reading order. */
  elements: ScreenElement[];
}

export interface SummarizeOptions {
  /** Frame size; used only to normalize the summary. Optional. */
  frame?: Frame;
  /**
   * A text element is treated as a heading when its height is at least this
   * multiple of the median text height. Default 1.3.
   */
  headingHeightRatio?: number;
  /** Minimum page-type score to commit to a type; below this -> "unknown". Default 1.5. */
  minPageTypeScore?: number;
  /**
   * Optional page-type prior from an image model (vit-classifier.ts). When
   * omitted, page-type classification is byte-for-byte the previous
   * heuristic-only behaviour.
   */
  vitPrior?: PageTypePrior;
  /**
   * Blend weight for `vitPrior` when it does not carry its own.
   * Default DEFAULT_VIT_FUSION_WEIGHT (0.75).
   */
  vitWeight?: number;
  /**
   * On the fused path, minimum blended probability required to commit to a
   * page type; below this -> "unknown". Default 0.30.
   */
  minFusedConfidence?: number;
}

// --- Lexicons (lowercase). Exported so the heuristic is transparent/tunable. --

/** Primary submit-style actions -> button role AND hasSubmitAction. */
export const SUBMIT_ACTIONS = [
  "log in",
  "login",
  "sign in",
  "signin",
  "sign up",
  "signup",
  "submit",
  "save",
  "save changes",
  "continue",
  "update",
  "apply",
  "create account",
  "confirm",
  "next",
];

/** Secondary actions -> button role, but not a "submit". */
export const SECONDARY_ACTIONS = [
  "cancel",
  "export",
  "export report",
  "download",
  "search",
  "add",
  "edit",
  "delete",
  "remove",
  "back",
  "learn more",
];

/** Field-label nouns -> field-label role (implies a text input). */
export const FIELD_LABELS = [
  "username",
  "user name",
  "email",
  "e-mail",
  "password",
  "passcode",
  "pin",
  "cvv",
  "cvc",
  "name",
  "full name",
  "phone",
  "address",
  "search",
  "language",
  "notifications",
  "country",
  "city",
  "zip",
  "postal code",
];

/** Tokens that indicate a password-class secret field. */
export const SECRET_FIELDS = ["password", "passcode", "pin", "cvv", "cvc"];

/** Header words that suggest a data table. */
export const TABLE_HEADERS = [
  "item",
  "items",
  "quantity",
  "qty",
  "price",
  "total",
  "subtotal",
  "amount",
  "description",
  "date",
  "status",
  "invoice",
];

/** Words that suggest an analytics dashboard. */
export const DASHBOARD_WORDS = [
  "dashboard",
  "analytics",
  "revenue",
  "sessions",
  "users",
  "active users",
  "metrics",
  "overview",
  "performance",
  "impressions",
  "conversion",
];

/** Words that suggest a settings / preferences screen. */
export const SETTINGS_WORDS = [
  "settings",
  "preferences",
  "notifications",
  "privacy",
  "account",
  "language",
  "enabled",
  "disabled",
  "general",
];

/** Words that suggest a card / product grid. */
export const GRID_WORDS = [
  "products",
  "product",
  "featured",
  "gallery",
  "catalog",
  "collection",
];

/** Lowercase, split on non-alphanumeric, drop empties. Local copy (src must
 * not depend on benchmarks); kept consistent with benchmarks/text-eval.ts. */
export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/i)
    .filter((t) => t.length > 0);
}

function isNumericToken(t: string): boolean {
  // 12,400  1240  19.99  59  95%  $29  (currency/percent stripped)
  return /^[$£€]?\d[\d.,]*%?$/.test(t);
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

/** Count clusters of 1-D positions within `tol` of each other. */
function clusterCount(positions: number[], tol: number): number {
  if (positions.length === 0) return 0;
  const sorted = [...positions].sort((a, b) => a - b);
  let clusters = 1;
  let last = sorted[0];
  for (const p of sorted) {
    if (p - last > tol) {
      clusters++;
      last = p;
    }
  }
  return clusters;
}

interface Signals {
  // --- vocabulary: every word visible on screen, wherever it came from ---
  // A label riding on a non-text detection (Role 2's DomHint arrives as
  // { type: "ui_element", text: "Log in" }) is a word on the screen exactly like
  // an OCR line is. classifyElement already reads those labels to assign a
  // button role, so the lexicons here must see the same words — otherwise
  // hasSubmitAction reports false about a button the same pass just emitted.
  phrases: string[]; // lowercased full text of each text-carrying detection
  joined: string; // all phrases joined by " | "
  tokens: string[];
  tokenSet: Set<string>;
  // --- recognized-text quantities: OCR text lines only ---
  // Reported as counts.text and wordCount, so a DOM-supplied label must not
  // inflate them: they answer "how much text did we read off the pixels".
  textCount: number;
  wordCount: number;
  // --- layout signals: OCR text lines only, because only they have layout ---
  numericCount: number;
  numericLargeCount: number;
  tabularColumns: number;
  tabularRows: number;
  headerKeywordCount: number;
  fieldLabelCount: number;
  longLineCount: number; // text elements with >=5 tokens
  faceCount: number;
  uiCount: number;
  sensitiveCount: number;
}

/** Does any phrase contain the (multi-word) needle? */
function phraseHas(signals: Signals, needle: string): boolean {
  return signals.joined.includes(needle);
}

function computeSignals(
  detections: VisionDetection[],
  headingHeightRatio: number
): { signals: Signals; medianHeight: number } {
  const texts = detections.filter(
    (d) => d.type === "text" && typeof d.text === "string" && d.text.length > 0
  );
  const textPhrases = texts.map((d) => (d.text as string).toLowerCase().trim());

  // Labels carried by non-text detections join the vocabulary but not the
  // recognized-text counts. Deduped against the OCR lines so a fusion detection
  // that reproduces a text span cannot double-count a word.
  const seenPhrases = new Set(textPhrases);
  const labelPhrases: string[] = [];
  for (const d of detections) {
    if (d.type === "text") continue;
    const p = (d.text ?? "").toLowerCase().trim();
    if (!p || seenPhrases.has(p)) continue;
    seenPhrases.add(p);
    labelPhrases.push(p);
  }

  const phrases = [...textPhrases, ...labelPhrases];
  const tokens = phrases.flatMap((p) => tokenize(p));
  const tokenSet = new Set(tokens);

  const heights = texts.map((d) => d.bbox[3]).filter((h) => h > 0);
  const medHeight = median(heights);
  const largeThreshold = medHeight * 1.2;

  let numericCount = 0;
  let numericLargeCount = 0;
  for (const d of texts) {
    const toks = tokenize(d.text as string);
    for (const t of toks) {
      if (isNumericToken(t)) {
        numericCount++;
        if (d.bbox[3] >= largeThreshold) numericLargeCount++;
      }
    }
  }

  const lefts = texts.map((d) => d.bbox[0]);
  const tops = texts.map((d) => d.bbox[1]);
  const tabularColumns = clusterCount(lefts, 60);
  const tabularRows = clusterCount(tops, 20);

  const headerKeywordCount = TABLE_HEADERS.filter((h) =>
    h.includes(" ") ? phrases.some((p) => p.includes(h)) : tokenSet.has(h)
  ).length;

  const fieldLabelCount = FIELD_LABELS.filter((f) =>
    f.includes(" ") ? phrases.some((p) => p.includes(f)) : tokenSet.has(f)
  ).length;

  const longLineCount = texts.filter(
    (d) => tokenize(d.text as string).length >= 5
  ).length;

  const faceCount = detections.filter((d) => d.type === "face").length;
  const uiCount = detections.filter((d) => d.type === "ui_element").length;
  const sensitiveCount = detections.filter(
    (d) => d.type === "sensitive_candidate"
  ).length;

  const signals: Signals = {
    phrases,
    joined: phrases.join(" | "),
    tokens,
    tokenSet,
    textCount: textPhrases.length,
    wordCount: textPhrases.flatMap((p) => tokenize(p)).length,
    numericCount,
    numericLargeCount,
    tabularColumns,
    tabularRows,
    headerKeywordCount,
    fieldLabelCount,
    longLineCount,
    faceCount,
    uiCount,
    sensitiveCount,
  };
  // headingHeightRatio is applied by the caller when picking headings.
  void headingHeightRatio;
  return { signals, medianHeight: medHeight };
}

/** Weighted page-type scores from the signals. Returned for transparency/tests. */
export function scorePageTypes(signals: Signals): Record<PageType, number> {
  const has = (kw: string) =>
    kw.includes(" ") ? phraseHas(signals, kw) : signals.tokenSet.has(kw);

  const scores: Record<PageType, number> = {
    login: 0,
    form: 0,
    table: 0,
    article: 0,
    dashboard: 0,
    grid: 0,
    settings: 0,
    unknown: 0,
  };

  // login
  if (phraseHas(signals, "sign in") || phraseHas(signals, "log in") || has("login"))
    scores.login += 2;
  if (has("username") || has("email")) scores.login += 1;
  if (has("password")) scores.login += 1.5;

  // settings
  if (has("settings") || has("preferences")) scores.settings += 2;
  if (SETTINGS_WORDS.some((w) => (w.includes(" ") ? phraseHas(signals, w) : has(w))))
    scores.settings += 1;
  if (phraseHas(signals, "save changes") || has("enabled") || has("disabled"))
    scores.settings += 1;

  // table
  if (signals.tabularColumns >= 3 && signals.tabularRows >= 2) scores.table += 2;
  scores.table += Math.min(2, signals.headerKeywordCount);
  if (has("invoice") || has("receipt")) scores.table += 1;

  // dashboard
  if (signals.numericLargeCount >= 2) scores.dashboard += 2;
  if (DASHBOARD_WORDS.some((w) => (w.includes(" ") ? phraseHas(signals, w) : has(w))))
    scores.dashboard += 1;

  // grid
  if (GRID_WORDS.some((w) => has(w))) scores.grid += 2;
  const productMentions = signals.phrases.filter((p) => p.includes("product")).length;
  if (productMentions >= 2) scores.grid += 1;

  // article: lots of prose, little structure/interaction
  if (signals.longLineCount >= 3) scores.article += 2;
  if (
    signals.longLineCount >= 2 &&
    signals.numericCount === 0 &&
    signals.headerKeywordCount === 0 &&
    signals.fieldLabelCount === 0
  )
    scores.article += 0.5;

  // generic form: field labels + a submit, but not clearly login/settings
  if (
    signals.fieldLabelCount >= 2 &&
    SUBMIT_ACTIONS.some((a) => (a.includes(" ") ? phraseHas(signals, a) : has(a)))
  )
    scores.form += 2;
  else if (signals.fieldLabelCount >= 1) scores.form += 0.5;

  return scores;
}

/** Every PageType, in a fixed order. Exported so callers can build full records. */
export const PAGE_TYPES: readonly PageType[] = [
  "login",
  "form",
  "table",
  "article",
  "dashboard",
  "grid",
  "settings",
  "unknown",
] as const;

function emptyScores(): Record<PageType, number> {
  return {
    login: 0,
    form: 0,
    table: 0,
    article: 0,
    dashboard: 0,
    grid: 0,
    settings: 0,
    unknown: 0,
  };
}

/**
 * Turn raw weighted sums into a probability-like distribution (sum 1).
 *
 * Plain L1 normalization rather than a softmax: the heuristic scores are already
 * additive evidence counts, and softmax would need a temperature nobody can
 * justify from the data. Negative scores are clamped to 0. An all-zero input
 * (no evidence at all) stays all-zero — that is meaningful and must not be
 * turned into a uniform distribution.
 */
export function normalizePageTypeScores(
  scores: Partial<Record<PageType, number>>
): Record<PageType, number> {
  const out = emptyScores();
  let total = 0;
  for (const t of PAGE_TYPES) {
    const v = scores[t];
    const clamped = typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
    out[t] = clamped;
    total += clamped;
  }
  if (total === 0) return out;
  for (const t of PAGE_TYPES) out[t] = out[t] / total;
  return out;
}

/**
 * Blend a normalized heuristic distribution with a model prior.
 *
 *   fused[t] = (1 - w) * heuristic[t] + w * prior[t]
 *
 * Both sides are normalized first, so the result is itself a distribution and
 * the weight means exactly what it says. Pure, so the ablation in
 * benchmarks/vit-eval.ts can sweep `w` without touching a model.
 */
export function fusePageTypeScores(
  heuristic: Partial<Record<PageType, number>>,
  prior: Partial<Record<PageType, number>>,
  weight: number
): Record<PageType, number> {
  const w = Math.min(1, Math.max(0, Number.isFinite(weight) ? weight : 0));
  const h = normalizePageTypeScores(heuristic);
  const p = normalizePageTypeScores(prior);
  const hTotal = PAGE_TYPES.reduce((a, t) => a + h[t], 0);
  const pTotal = PAGE_TYPES.reduce((a, t) => a + p[t], 0);
  // If one side has no evidence, the other carries the decision alone rather
  // than being scaled down by a weight against nothing.
  const effective = hTotal === 0 ? 1 : pTotal === 0 ? 0 : w;
  const out = emptyScores();
  for (const t of PAGE_TYPES) out[t] = (1 - effective) * h[t] + effective * p[t];
  return out;
}

/** argmax + runner-up over a score record. Ties resolve by PAGE_TYPES order. */
export function topTwoPageTypes(scores: Record<PageType, number>): {
  type: PageType;
  best: number;
  second: number;
} {
  let type: PageType = "unknown";
  let best = 0;
  let second = 0;
  for (const t of PAGE_TYPES) {
    const score = scores[t];
    if (score > best) {
      second = best;
      best = score;
      type = t;
    } else if (score > second) {
      second = score;
    }
  }
  return { type, best, second };
}

/**
 * Does a phrase read as an action label?
 *
 * `exact` is an unambiguous match ("log in"). `partial` is the substring rule,
 * kept because OCR glues decoration onto a real button ("log in >", "+ add"),
 * but it is the rule that misfires: "welcome back" contains "back", "search
 * results" contains "search". The caller therefore gets the two answers apart
 * and only trusts `partial` when the element is not heading-sized.
 */
function actionMatch(phrase: string): { exact: boolean; partial: boolean } {
  const actions = [...SUBMIT_ACTIONS, ...SECONDARY_ACTIONS];
  const exact = actions.some((a) => a === phrase);
  if (exact) return { exact, partial: true };
  const partial =
    tokenize(phrase).length <= 3 && actions.some((a) => phrase.includes(a));
  return { exact, partial };
}

/**
 * The field-label lexicon deliberately does NOT get the same treatment.
 *
 * Measured: yielding a partial field-label match to salience costs interactive
 * recall on the tier-1 corpus at 0.75x capture scale (metric 1 0.9544 ->
 * 0.9433). At low resolution Tesseract merges "Notifications | Enabled" into one
 * line, and on a three-line page that merged row is the tallest thing on screen
 * — so a genuine field label gets read as a heading. Salience is a statistic
 * over the text lines present; with few lines it is noise, and a direct lexical
 * hit is the better evidence.
 *
 * The cost of leaving it alone: a heading-sized title that contains a field-label
 * noun ("Search results" contains "search") is classified `field-label` rather
 * than `heading`. Wrong, but wrong in the direction that keeps a real control
 * out of the headings list rather than putting a title into the control list,
 * and unlike the action case it is not measurably improvable here.
 */
function classifyElement(
  d: VisionDetection,
  medianHeight: number,
  headingHeightRatio: number
): ScreenElement {
  const base: ScreenElement = {
    role: "text",
    bbox: d.bbox,
    confidence: d.confidence,
  };
  if (typeof d.text === "string" && d.text.length) base.text = d.text;

  const phrase = (d.text ?? "").toLowerCase().trim();
  // Heading by salience (large text). Computed up front because it now
  // outranks a merely-partial action match.
  const headingSized =
    medianHeight > 0 && d.bbox[3] >= medianHeight * headingHeightRatio;

  if (d.type === "face") return { ...base, role: "face" };
  if (d.type === "sensitive_candidate") return { ...base, role: "sensitive" };
  if (d.type === "ui_element") {
    // If the UI element carries a label, try to refine it as a button. Same
    // action rule as text, so one word cannot mean two things in one pass; a
    // UI box is never a heading, so its size does not enter into it.
    const { exact, partial } = actionMatch(phrase);
    if (phrase && (exact || partial)) return { ...base, role: "button" };
    return { ...base, role: "ui" };
  }

  // text detection: refine into heading / button / field-label / value / text
  if (phrase) {
    const toks = tokenize(phrase);
    // A button is a short label. An exact lexicon hit is a button whatever its
    // size ("Log in" as a hero button is still a button). A substring hit only
    // wins when salience does not contradict it — otherwise the page title
    // "Welcome back" is filed as a control and lands in interactiveIds.
    const { exact, partial } = actionMatch(phrase);
    if (exact || (partial && !headingSized)) return { ...base, role: "button" };
    if (
      FIELD_LABELS.some((f) =>
        f.includes(" ") ? phrase.includes(f) : toks.includes(f)
      )
    )
      return { ...base, role: "field-label" };
    // A numeric run wins over salience on purpose: a dashboard KPI is rendered
    // larger than its caption and is a value, not a heading.
    if (toks.length && toks.every((t) => isNumericToken(t)))
      return { ...base, role: "value" };
  }
  if (headingSized) return { ...base, role: "heading" };
  return base;
}

/**
 * Demote a "heading" that is really the *value* of the field above it.
 *
 * Salience is the only heading signal available from OCR alone, and an input's
 * value is often rendered larger than the label above it: on the tier-1 login
 * page the labels are 13px tall and the typed value "example user" is 19px, so a
 * 1.3x median ratio files the value as a heading and it lands in
 * `ScreenState.headings` — visibly wrong output in the one field the agent reads
 * to answer "what is this page called?".
 *
 * Size cannot separate the two cases; *layout* can. A label-above-input pair is
 * vertically adjacent and left-aligned, which no page title is relative to a
 * field label. So a heading-sized run directly beneath a `field-label` that
 * starts at roughly the same x becomes `value` — semantically what it is.
 *
 * Deliberately narrow: it only ever rewrites heading -> value, and neither role
 * is read by the metric-1 scorer (page type and facts come from the lexicons,
 * interactive recall from button/field-label/ui, key text from the recognized
 * tokens). Verified: all four eval artifacts are bit-identical across this change.
 */
function demoteFieldValues(elements: ScreenElement[]): ScreenElement[] {
  const labels = elements.filter((e) => e.role === "field-label");
  if (labels.length === 0) return elements;

  return elements.map((e) => {
    if (e.role !== "heading") return e;
    const [x, y, , h] = e.bbox;
    const isFieldValue = labels.some((l) => {
      const [lx, ly, , lh] = l.bbox;
      const gap = y - (ly + lh);
      // Directly below (never overlapping), close, and left-aligned within one
      // line height — the geometry of an input under its label.
      return gap >= 0 && gap <= h * 1.5 && Math.abs(x - lx) <= h * 2;
    });
    return isFieldValue ? { ...e, role: "value" } : e;
  });
}

/**
 * Reduce raw detections to a structured ScreenState. This is the metric-1
 * output: page type + interactive-element inventory + current-state facts.
 */
export function summarizeScreen(
  detections: VisionDetection[],
  options: SummarizeOptions = {}
): ScreenState {
  const headingHeightRatio = options.headingHeightRatio ?? 1.3;
  const minScore = options.minPageTypeScore ?? 1.5;

  const { signals, medianHeight } = computeSignals(detections, headingHeightRatio);

  // Reading order: top-to-bottom, then left-to-right.
  const ordered = [...detections].sort(
    (a, b) => a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0]
  );
  const elements = demoteFieldValues(
    ordered.map((d) => classifyElement(d, medianHeight, headingHeightRatio))
  );

  const heuristicScores = scorePageTypes(signals);
  const prior = options.vitPrior;

  let pageType: PageType;
  let pageTypeConfidence: number;
  let pageTypeSource: PageTypeSource;
  let pageTypeScores: Record<PageType, number>;

  if (prior) {
    // Fused path: blend the two distributions, then commit on probability.
    const weight = prior.weight ?? options.vitWeight ?? DEFAULT_VIT_FUSION_WEIGHT;
    const heuristicTotal = PAGE_TYPES.reduce(
      (a, t) => a + Math.max(0, heuristicScores[t]),
      0
    );
    pageTypeScores = fusePageTypeScores(heuristicScores, prior.scores, weight);
    const { type, best } = topTwoPageTypes(pageTypeScores);
    const minFused = options.minFusedConfidence ?? 0.3;
    pageType = best >= minFused ? type : "unknown";
    pageTypeConfidence = Math.round(best * 100) / 100;
    // Be honest about which signal actually decided: with no OCR evidence at
    // all, the model is the sole author of the answer.
    pageTypeSource = heuristicTotal === 0 ? "vit" : "fused";
  } else {
    // Heuristic-only path — unchanged from before the ViT existed.
    pageTypeScores = heuristicScores;
    const { type, best, second } = topTwoPageTypes(heuristicScores);
    pageType = best < minScore ? "unknown" : type;
    pageTypeConfidence =
      best > 0 ? Math.round((best / (best + second + 1)) * 100) / 100 : 0;
    pageTypeSource = "heuristic";
  }

  const facts: ScreenFacts = {
    hasTextInput: signals.fieldLabelCount >= 1 || signals.uiCount >= 1,
    hasPasswordField: SECRET_FIELDS.some((s) => signals.tokenSet.has(s)),
    hasSubmitAction: SUBMIT_ACTIONS.some((a) =>
      a.includes(" ") ? phraseHas(signals, a) : signals.tokenSet.has(a)
    ),
    hasFaces: signals.faceCount > 0,
    // Tabular when aligned columns + a header word are visible, OR when several
    // distinct header words are present. The second path is robust to OCR line
    // segmentation, which often merges a table row into one line and destroys
    // the column geometry (observed on the invoice page under Tesseract).
    hasTabularData:
      (signals.tabularColumns >= 3 &&
        signals.tabularRows >= 2 &&
        signals.headerKeywordCount >= 1) ||
      signals.headerKeywordCount >= 3,
  };

  const headings = elements.filter((e) => e.role === "heading" && e.text).map((e) => e.text as string);
  const interactiveElements = elements.filter(
    (e) => e.role === "button" || e.role === "field-label" || e.role === "ui"
  );

  const counts = {
    total: detections.length,
    text: signals.textCount,
    face: signals.faceCount,
    ui: signals.uiCount,
    sensitiveCandidate: signals.sensitiveCount,
  };

  const summary = buildSummary(pageType, counts, facts, interactiveElements.length, signals.wordCount);

  return {
    pageType,
    pageTypeConfidence,
    pageTypeSource,
    pageTypeScores,
    ...(prior?.model ? { pageTypeModel: prior.model } : {}),
    summary,
    counts,
    wordCount: signals.wordCount,
    headings,
    interactiveElements,
    facts,
    elements,
  };
}

function buildSummary(
  pageType: PageType,
  counts: ScreenState["counts"],
  facts: ScreenFacts,
  interactiveCount: number,
  wordCount: number
): string {
  const label = pageType === "unknown" ? "page" : `${pageType} page`;
  const parts = [
    `${label} — ${counts.text} text region${counts.text === 1 ? "" : "s"}`,
    `${wordCount} word${wordCount === 1 ? "" : "s"}`,
    `${interactiveCount} interactive element${interactiveCount === 1 ? "" : "s"}`,
  ];
  const flags: string[] = [];
  if (facts.hasPasswordField) flags.push("password field");
  if (facts.hasSubmitAction) flags.push("submit action");
  if (facts.hasTabularData) flags.push("tabular data");
  if (counts.face) flags.push(`${counts.face} face candidate${counts.face === 1 ? "" : "s"}`);
  if (counts.sensitiveCandidate)
    flags.push(`${counts.sensitiveCandidate} sensitive candidate${counts.sensitiveCandidate === 1 ? "" : "s"}`);
  const tail = flags.length ? `; ${flags.join(", ")}` : "";
  return parts.join(", ") + tail;
}
