import { test } from "node:test";
import assert from "node:assert/strict";
import { summarizeScreen, type PageType } from "../src/screen-state.js";
import type { VisionDetection, BBox } from "../../shared/interop.js";

// Build a text detection. Height doubles as a salience/heading signal.
function t(text: string, x: number, y: number, h = 24, w?: number): VisionDetection {
  return {
    type: "text",
    text,
    bbox: [x, y, w ?? Math.max(20, text.length * 10), h],
    confidence: 0.9,
    source: "ocr",
  };
}
function face(bbox: BBox): VisionDetection {
  return { type: "face", bbox, confidence: 0.8, source: "vision" };
}

// --- Synthetic corpora (mirror benchmarks/generate-corpus.ts, non-PII) ------

const LOGIN: VisionDetection[] = [
  t("Sign in to your account", 250, 60, 34),
  t("Username", 250, 100, 22),
  t("example user", 262, 138, 24),
  t("Password", 250, 200, 22),
  t("Remember me", 250, 390, 22),
  t("Log in", 360, 314, 26),
];

const DASHBOARD: VisionDetection[] = [
  t("Analytics Dashboard", 40, 40, 34),
  t("Revenue", 60, 128, 24),
  t("12,400", 60, 168, 40),
  t("Active Users", 360, 128, 24),
  t("1,240", 360, 168, 40),
  t("Sessions", 660, 128, 24),
  t("8,910", 660, 168, 40),
  t("Export report", 40, 308, 24),
];

const INVOICE: VisionDetection[] = [
  t("Invoice 1042", 40, 48, 34),
  t("Item", 60, 132, 24),
  t("Quantity", 360, 132, 24),
  t("Price", 620, 132, 24),
  t("Widget", 60, 194, 24),
  t("3", 400, 194, 24),
  t("19.99", 620, 194, 24),
  t("Gadget", 60, 244, 24),
  t("1", 400, 244, 24),
  t("49.00", 620, 244, 24),
  t("Total", 60, 316, 34),
  t("108.97", 620, 316, 34),
];

const ARTICLE: VisionDetection[] = [
  t("The Quick Brown Fox", 40, 42, 34),
  t("Lorem ipsum dolor sit amet consectetur", 40, 118, 26),
  t("adipiscing elit sed do eiusmod tempor", 40, 158, 26),
  t("incididunt ut labore et dolore magna", 40, 198, 26),
  t("Ut enim ad minim veniam quis nostrud", 40, 278, 26),
  t("exercitation ullamco laboris nisi ut", 40, 318, 26),
];

const CARD_GRID: VisionDetection[] = [
  t("Featured Products", 40, 40, 34),
  t("Product Alpha", 60, 318, 26),
  t("29.00", 60, 355, 24),
  t("Product Beta", 350, 318, 26),
  t("39.00", 350, 355, 24),
  t("Product Gamma", 640, 318, 26),
  t("59.00", 640, 355, 24),
];

const SETTINGS: VisionDetection[] = [
  t("Settings", 40, 42, 34),
  t("Notifications", 40, 118, 26),
  t("Enabled", 512, 120, 24),
  t("Language", 40, 198, 26),
  t("English", 512, 200, 24),
  t("Save changes", 58, 312, 24),
];

const CASES: Array<{ name: PageType; dets: VisionDetection[] }> = [
  { name: "login", dets: LOGIN },
  { name: "dashboard", dets: DASHBOARD },
  { name: "table", dets: INVOICE },
  { name: "article", dets: ARTICLE },
  { name: "grid", dets: CARD_GRID },
  { name: "settings", dets: SETTINGS },
];

// --- Page-type classification ----------------------------------------------

for (const c of CASES) {
  test(`summarizeScreen classifies the ${c.name} page`, () => {
    const state = summarizeScreen(c.dets);
    assert.equal(
      state.pageType,
      c.name,
      `expected ${c.name}, got ${state.pageType} (confidence ${state.pageTypeConfidence})`
    );
    assert.ok(state.pageTypeConfidence > 0 && state.pageTypeConfidence <= 1);
  });
}

test("empty detections -> unknown page with zero confidence", () => {
  const state = summarizeScreen([]);
  assert.equal(state.pageType, "unknown");
  assert.equal(state.pageTypeConfidence, 0);
  assert.equal(state.counts.total, 0);
  assert.equal(state.wordCount, 0);
});

// --- Facts ------------------------------------------------------------------

test("login facts: password field, text input, submit action", () => {
  const f = summarizeScreen(LOGIN).facts;
  assert.equal(f.hasPasswordField, true);
  assert.equal(f.hasTextInput, true);
  assert.equal(f.hasSubmitAction, true);
  assert.equal(f.hasTabularData, false);
  assert.equal(f.hasFaces, false);
});

test("invoice facts: tabular data, no password", () => {
  const f = summarizeScreen(INVOICE).facts;
  assert.equal(f.hasTabularData, true);
  assert.equal(f.hasPasswordField, false);
});

test("article facts: no interactive elements, no tabular data", () => {
  const f = summarizeScreen(ARTICLE).facts;
  assert.equal(f.hasTextInput, false);
  assert.equal(f.hasSubmitAction, false);
  assert.equal(f.hasTabularData, false);
});

test("settings facts: submit action (save) + text inputs", () => {
  const f = summarizeScreen(SETTINGS).facts;
  assert.equal(f.hasSubmitAction, true);
  assert.equal(f.hasTextInput, true);
  assert.equal(f.hasPasswordField, false);
});

// --- Interactive inventory & headings ---------------------------------------

test("login interactive inventory includes fields and the submit button", () => {
  const state = summarizeScreen(LOGIN);
  const roles = state.interactiveElements.map((e) => e.role);
  assert.ok(roles.includes("field-label"), "expected a field-label");
  assert.ok(roles.includes("button"), "expected a button");
  // The username + password labels are both captured.
  const labelText = state.interactiveElements
    .filter((e) => e.role === "field-label")
    .map((e) => (e.text ?? "").toLowerCase());
  assert.ok(labelText.some((x) => x.includes("username")));
  assert.ok(labelText.some((x) => x.includes("password")));
  // "Log in" is the button.
  assert.ok(
    state.interactiveElements.some(
      (e) => e.role === "button" && (e.text ?? "").toLowerCase().includes("log in")
    )
  );
});

test("headings surface the salient title in reading order", () => {
  assert.deepEqual(summarizeScreen(LOGIN).headings, ["Sign in to your account"]);
  assert.deepEqual(summarizeScreen(ARTICLE).headings, ["The Quick Brown Fox"]);
});

test("dashboard values are classified as numeric values", () => {
  const state = summarizeScreen(DASHBOARD);
  const values = state.elements.filter((e) => e.role === "value");
  const valueText = values.map((e) => e.text);
  assert.ok(valueText.includes("12,400"));
  assert.ok(valueText.includes("8,910"));
});

// --- Faces / sensitive candidates flow through (evidence, not verdicts) -----

test("faces are counted and surfaced without any redaction verdict", () => {
  const dets: VisionDetection[] = [
    ...LOGIN,
    face([300, 300, 60, 60]),
    { type: "sensitive_candidate", bbox: [10, 10, 40, 40], confidence: 0.5, source: "vision" },
  ];
  const state = summarizeScreen(dets);
  assert.equal(state.counts.face, 1);
  assert.equal(state.counts.sensitiveCandidate, 1);
  assert.equal(state.facts.hasFaces, true);
  // The summary mentions the evidence but never asserts sensitivity.
  assert.match(state.summary, /face candidate/);
  assert.doesNotMatch(state.summary, /redact/i);
});

// --- Summary string ---------------------------------------------------------

test("summary is a single readable line naming the page type", () => {
  const s = summarizeScreen(LOGIN).summary;
  assert.match(s, /^login page —/);
  assert.match(s, /text region/);
  assert.match(s, /interactive element/);
  assert.match(s, /password field/);
});

// --- Robustness: order-independence -----------------------------------------

test("classification is independent of detection order", () => {
  const shuffled = [...INVOICE].reverse();
  assert.equal(summarizeScreen(shuffled).pageType, "table");
});

// --- Regression: salience outranks a partial action match -------------------
// The action lexicons are substring-matched, so a page title that merely
// contains an action word ("Welcome back" contains "back", "Search results"
// contains "search") used to be filed as a button — silently emptying
// `headings` and putting a non-interactive title into the interactive
// inventory, which is two of metric 1's four axes.

test("a heading-sized phrase containing an action word stays a heading", () => {
  for (const title of ["Welcome back", "Next steps"]) {
    const state = summarizeScreen([
      t(title, 40, 24, 34),
      t("Email", 40, 100, 22),
      t("Password", 40, 160, 22),
      t("Log in", 40, 220, 24),
    ]);
    assert.deepEqual(state.headings, [title], `${title} should be a heading`);
    const interactive = state.interactiveElements.map((e) => e.text);
    assert.ok(
      !interactive.includes(title),
      `${title} must not be in the interactive inventory`
    );
  }
});

test("the field-label lexicon does NOT yield to salience (measured limitation)", () => {
  // Deliberate asymmetry, documented in classifyElement: at 0.75x capture scale
  // Tesseract merges "Notifications | Enabled" into one line that is the tallest
  // on a three-line settings page, and letting salience win there cost tier-1
  // interactive recall (metric 1 0.9544 -> 0.9433). The price is this: a title
  // containing a field-label noun is filed as a field-label, not a heading.
  const state = summarizeScreen([
    t("Search results", 40, 24, 34),
    t("Item one", 40, 100, 22),
    t("Item two", 40, 140, 22),
  ]);
  assert.equal(
    state.elements.find((e) => e.text === "Search results")?.role,
    "field-label"
  );
  const merged = summarizeScreen([
    t("Settings", 40, 24, 20),
    t("Notifications Enabled", 40, 100, 26),
    t("Language English", 40, 140, 24),
  ]);
  assert.equal(
    merged.elements.find((e) => e.text === "Notifications Enabled")?.role,
    "field-label",
    "a merged OCR row is a field label, not a heading"
  );
});

test("an exact action match is a button at any size, including heading size", () => {
  // "Log in" as a hero button is genuinely a button — only the *partial* rule
  // yields to salience, or a login page whose title is its action breaks.
  const state = summarizeScreen([
    t("Log in", 40, 24, 40),
    t("Email", 40, 100, 22),
    t("Password", 40, 160, 22),
  ]);
  assert.deepEqual(state.headings, []);
  assert.ok(
    state.interactiveElements.some(
      (e) => e.role === "button" && e.text === "Log in"
    )
  );
});

test("a short partial action match is still a button at body size", () => {
  const state = summarizeScreen([
    t("Add to cart", 40, 200, 22),
    t("Search", 40, 240, 22),
    t("Product one", 40, 280, 22),
  ]);
  const buttons = state.elements
    .filter((e) => e.role === "button")
    .map((e) => e.text);
  assert.ok(buttons.includes("Add to cart"));
});

// --- Regression: labelled non-text detections carry vocabulary --------------
// Role 2 supplies DOM hints as { type: "ui_element", text: "Log in" } and
// perception fuses them in as detections. classifyElement reads that label to
// assign a button role, so the fact/page-type lexicons must read it too —
// otherwise one pass emits a button and reports hasSubmitAction: false.

test("a labelled ui_element sets hasSubmitAction, matching the role it is given", () => {
  const dets: VisionDetection[] = [
    t("Welcome back", 40, 24, 34),
    t("Email", 40, 100, 22),
    t("Password", 40, 160, 22),
    { type: "ui_element", text: "Log in", bbox: [40, 220, 90, 30], confidence: 0.8, source: "vision" },
  ];
  const state = summarizeScreen(dets);
  assert.equal(state.facts.hasSubmitAction, true);
  assert.ok(
    state.elements.some((e) => e.role === "button" && e.text === "Log in"),
    "the same label must produce a button role"
  );
  assert.equal(state.pageType, "login");
});

test("a labelled ui_element contributes to the page-type score", () => {
  const bare: VisionDetection[] = [
    { type: "ui_element", text: "Sign in", bbox: [40, 220, 90, 30], confidence: 0.8, source: "vision" },
    { type: "ui_element", text: "Password", bbox: [40, 160, 90, 30], confidence: 0.8, source: "vision" },
  ];
  const state = summarizeScreen(bare);
  assert.equal(state.pageType, "login");
  assert.equal(state.facts.hasPasswordField, true);
});

test("labels do not inflate the recognized-text counts", () => {
  // counts.text and wordCount answer "how much text did we read off the
  // pixels", so a DOM-supplied label must not be counted as recognized text.
  const withLabel: VisionDetection[] = [
    t("Email", 40, 100, 22),
    { type: "ui_element", text: "Log in", bbox: [40, 220, 90, 30], confidence: 0.8, source: "vision" },
  ];
  const state = summarizeScreen(withLabel);
  assert.equal(state.counts.text, 1);
  assert.equal(state.counts.ui, 1);
  assert.equal(state.counts.total, 2);
  assert.equal(state.wordCount, 1);
});

test("a fusion detection repeating a text span does not double-count its words", () => {
  const dets: VisionDetection[] = [
    t("Product one", 40, 100, 22),
    t("Product two", 40, 140, 22),
    {
      type: "sensitive_candidate",
      text: "product one",
      bbox: [40, 100, 110, 22],
      confidence: 0.5,
      source: "fusion",
    },
  ];
  const state = summarizeScreen(dets);
  assert.equal(state.counts.text, 2);
  assert.equal(state.wordCount, 4);
});

// --- Regression: an input's value is not a page heading ---------------------
// The heights above are hand-written; real OCR on the tier-1 login page returns
// [27, 13, 19, 13, 13], where the typed value "example user" (19) clears 1.3x the
// 13px median. It was therefore reported as a heading, and ScreenState.headings —
// the field an agent reads to answer "what page is this?" — read
// "Sign in to your account | example user". Size cannot separate a title from a
// field value; layout can.

test("a heading-sized value directly under a field label is a value, not a heading", () => {
  const state = summarizeScreen([
    t("Sign in to your account", 251, 59, 27),
    t("Username", 251, 97, 13),
    t("example user", 263, 135, 19),
    t("Password", 251, 197, 13),
    t("Remember me", 251, 387, 13),
  ]);
  assert.deepEqual(state.headings, ["Sign in to your account"]);
  assert.equal(
    state.elements.find((e) => e.text === "example user")?.role,
    "value",
    "a field's value is a value, not a heading"
  );
  // Demotion must not touch the interactive inventory.
  const roles = state.interactiveElements.map((e) => e.role);
  assert.ok(roles.includes("field-label"));
  assert.ok(!state.interactiveElements.some((e) => e.text === "example user"));
});

test("a heading far from any field label keeps its heading role", () => {
  const state = summarizeScreen([
    t("Account", 40, 24, 30),
    t("Email", 40, 100, 14),
    t("someone@example.com", 40, 130, 14),
    t("Phone", 40, 170, 14),
    t("Billing history", 40, 400, 30),
  ]);
  assert.deepEqual(state.headings, ["Account", "Billing history"]);
});

test("a heading-sized run beside (not under) a field label stays a heading", () => {
  // Settings pages put the value to the right of its label; only the
  // label-above-input geometry is a field value.
  const state = summarizeScreen([
    t("Notifications", 40, 118, 14),
    t("Enabled", 512, 120, 26),
    t("Item one", 40, 200, 14),
    t("Item two", 40, 240, 14),
  ]);
  assert.equal(
    state.elements.find((e) => e.text === "Enabled")?.role,
    "heading",
    "a value to the right of its label is not the label-above-input case"
  );
});
