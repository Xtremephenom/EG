/**
 * Adversarial stress corpus — a generalization test, not a second dev corpus.
 *
 *   npm run stress:eval
 *
 * WHY: the dev corpus (benchmarks/generate-corpus.ts) was written by the same
 * person who wrote the screen-state lexicons, so a good score on it is partly
 * unfalsifiable — the pages may simply contain the words the classifier looks
 * for. This corpus is built to break exactly that:
 *
 *  - VOCABULARY the lexicons do not contain. "Authenticate", "Proceed",
 *    "Commit changes", "Ledger", "Registered handle" — none of these are in
 *    SUBMIT_ACTIONS / FIELD_LABELS / TABLE_HEADERS / SETTINGS_WORDS. A page-type
 *    call that survives this is reading structure, not matching a word list.
 *  - GEOMETRY the dev corpus does not use: right-aligned forms, two-column
 *    articles, dark backgrounds, wide/narrow aspect ratios, dense small type.
 *  - DECOYS: a dashboard that mentions "settings", a table page containing the
 *    word "total" inside prose, an article with a stray button. These punish a
 *    classifier that fires on any single keyword.
 *
 * Labels come from the generator's *intent* — each spec declares what it is
 * before any pipeline runs — so labels cannot drift toward the output.
 *
 * HONEST FRAMING: these are still synthetic pages authored by this team. They
 * test generalization across vocabulary and layout, NOT the real-world
 * distribution. The real-world condition is bench/holdout/ (third-party pages
 * captured by hand); see docs/vision/eval-provenance.md for what each corpus can
 * and cannot support.
 */

import type { PageSpec, TextEl, RectEl } from "./generate-corpus.js";
import type { ContextLabel } from "./context-eval-core.js";
import type { PageType } from "../src/screen-state.js";

export interface StressPage {
  spec: PageSpec;
  label: ContextLabel;
  /** What this page is designed to defeat. Reported in the results file. */
  challenge: string;
}

/** Text helper: baseline y, left-aligned. */
function t(
  text: string,
  x: number,
  y: number,
  size: number,
  opts: { weight?: "normal" | "bold"; fill?: string } = {}
): TextEl {
  return { text, x, y, size, ...opts };
}

function r(x: number, y: number, w: number, h: number, fill: string, stroke?: string): RectEl {
  return stroke ? { x, y, w, h, fill, stroke } : { x, y, w, h, fill };
}

function label(
  image: string,
  pageType: PageType,
  facts: ContextLabel["facts"],
  extras: Partial<ContextLabel> = {}
): ContextLabel {
  return {
    image,
    pageType,
    facts,
    keyTexts: extras.keyTexts ?? [],
    ...(extras.headings ? { headings: extras.headings } : {}),
    ...(extras.interactive ? { interactive: extras.interactive } : {}),
  };
}

const NO_FACTS = {
  hasTextInput: false,
  hasPasswordField: false,
  hasSubmitAction: false,
  hasFaces: false,
  hasTabularData: false,
};

// ---------------------------------------------------------------------------
// 1. Login with none of the expected words, right-aligned, dark theme.
// ---------------------------------------------------------------------------
const authenticate: StressPage = {
  challenge:
    'login page that never says "log in", "sign in", "username" or "password" ' +
    "— uses Registered handle / Secret phrase / Authenticate, on a dark theme",
  spec: {
    name: "stress-authenticate",
    width: 720,
    height: 520,
    bg: "#12161c",
    rects: [
      r(360, 150, 300, 40, "#1e2530", "#39424f"),
      r(360, 220, 300, 40, "#1e2530", "#39424f"),
      r(360, 292, 300, 44, "#2f6f4f"),
    ],
    texts: [
      t("Restricted terminal", 360, 100, 26, { weight: "bold", fill: "#e8edf3" }),
      t("Registered handle", 360, 140, 13, { fill: "#9aa7b5" }),
      t("operator-4471", 372, 176, 15, { fill: "#dfe6ee" }),
      t("Secret phrase", 360, 210, 13, { fill: "#9aa7b5" }),
      t("••••••••••••", 372, 246, 15, { fill: "#dfe6ee" }),
      t("Authenticate", 452, 320, 16, { weight: "bold", fill: "#ffffff" }),
      t("Access is logged and audited.", 360, 380, 12, { fill: "#6d7a88" }),
    ],
  },
  label: label(
    "stress-authenticate.png",
    "login",
    { ...NO_FACTS, hasTextInput: true, hasPasswordField: true, hasSubmitAction: true },
    {
      headings: ["Restricted terminal"],
      interactive: ["authenticate", "registered handle", "secret phrase"],
      keyTexts: ["restricted", "terminal", "authenticate", "handle", "phrase"],
    }
  ),
};

// ---------------------------------------------------------------------------
// 2. Table with no standard header words, and prose decoys.
// ---------------------------------------------------------------------------
const ledger: StressPage = {
  challenge:
    'data table whose headers avoid item/qty/price/total/description; includes ' +
    'the decoy words "settings" and "dashboard" in a footnote',
  spec: {
    name: "stress-ledger",
    width: 900,
    height: 560,
    bg: "#ffffff",
    rects: [
      r(40, 88, 820, 32, "#eef1f5"),
      r(40, 152, 820, 1, "#dde3ea"),
      r(40, 190, 820, 1, "#dde3ea"),
      r(40, 228, 820, 1, "#dde3ea"),
      r(40, 266, 820, 1, "#dde3ea"),
      r(40, 304, 820, 1, "#dde3ea"),
    ],
    texts: [
      t("Consignment ledger 2031-B", 40, 64, 22, { weight: "bold" }),
      t("Reference", 52, 110, 13, { weight: "bold", fill: "#43505f" }),
      t("Consignee", 232, 110, 13, { weight: "bold", fill: "#43505f" }),
      t("Units", 452, 110, 13, { weight: "bold", fill: "#43505f" }),
      t("Tariff", 592, 110, 13, { weight: "bold", fill: "#43505f" }),
      t("Settled", 732, 110, 13, { weight: "bold", fill: "#43505f" }),
      t("CN-7741", 52, 144, 13),
      t("Northgate Depot", 232, 144, 13),
      t("18", 452, 144, 13),
      t("412.00", 592, 144, 13),
      t("412.00", 732, 144, 13),
      t("CN-7742", 52, 182, 13),
      t("Harbour Annex", 232, 182, 13),
      t("6", 452, 182, 13),
      t("139.50", 592, 182, 13),
      t("139.50", 732, 182, 13),
      t("CN-7743", 52, 220, 13),
      t("Vale Substation", 232, 220, 13),
      t("41", 452, 220, 13),
      t("980.25", 592, 220, 13),
      t("980.25", 732, 220, 13),
      t("CN-7744", 52, 258, 13),
      t("Northgate Depot", 232, 258, 13),
      t("2", 452, 258, 13),
      t("47.00", 592, 258, 13),
      t("47.00", 732, 258, 13),
      t("CN-7745", 52, 296, 13),
      t("Kelmore Yard", 232, 296, 13),
      t("27", 452, 296, 13),
      t("655.75", 592, 296, 13),
      t("655.75", 732, 296, 13),
      // Decoys: words that belong to other page types.
      t(
        "Rows are frozen after settlement. Adjust visibility in settings.",
        40,
        356,
        12,
        { fill: "#6b7683" }
      ),
      t("Return to dashboard for aggregate figures.", 40, 378, 12, { fill: "#6b7683" }),
    ],
  },
  label: label(
    "stress-ledger.png",
    "table",
    { ...NO_FACTS, hasTabularData: true },
    {
      headings: ["Consignment ledger 2031-B"],
      keyTexts: ["consignment", "ledger", "reference", "consignee", "tariff", "settled"],
    }
  ),
};

// ---------------------------------------------------------------------------
// 3. Two-column article, narrow measure, no headline styling cues.
// ---------------------------------------------------------------------------
const twoColumn: StressPage = {
  challenge:
    "two-column prose at small type with a stray action button and a numeric " +
    "figure caption — punishes a classifier that reads any button as a form",
  spec: {
    name: "stress-two-column",
    width: 860,
    height: 620,
    bg: "#fbfaf7",
    rects: [r(700, 552, 120, 36, "#e4e0d8", "#cdc7bb")],
    texts: [
      t("On the maintenance of orbital debris registries", 48, 56, 20, {
        weight: "bold",
      }),
      t("Filed by the standards committee, third session", 48, 80, 12, {
        fill: "#7a736a",
      }),
      ...twoColumnBody(),
      t("Figure 2 — decay envelope across 18 months", 48, 528, 11, { fill: "#7a736a" }),
      t("Print", 738, 576, 13),
    ],
  },
  label: label(
    "stress-two-column.png",
    "article",
    { ...NO_FACTS },
    {
      headings: ["On the maintenance of orbital debris registries"],
      keyTexts: ["orbital", "debris", "registries", "committee", "session"],
    }
  ),
};

function twoColumnBody(): TextEl[] {
  const left = [
    "The registry described in the preceding section",
    "is maintained as an append-only record. Each",
    "entry carries a provenance marker naming the",
    "observing station, and no entry is amended once",
    "it has been countersigned. Where a correction is",
    "required, a superseding entry is appended and",
    "the original retained for audit.",
    "",
    "Stations report on a rolling schedule. The",
    "committee has repeatedly declined to shorten the",
    "reporting interval, on the grounds that shorter",
    "intervals increase transcription error without",
    "improving the fidelity of the aggregate record.",
  ];
  const right = [
    "Consolidation happens quarterly. The consolidated",
    "record is circulated to member stations for",
    "objection, and objections must be lodged within",
    "thirty days of circulation. In practice fewer than",
    "two objections per quarter are received, most of",
    "them concerning transliteration of station names.",
    "",
    "The remainder of this note concerns the decay",
    "envelope, and in particular the treatment of",
    "fragments below the tracking threshold, which the",
    "registry records as a single aggregate mass rather",
    "than as individual entries. This convention is",
    "long-standing and is not revisited here.",
  ];
  const out: TextEl[] = [];
  left.forEach((line, i) => line && out.push(t(line, 48, 124 + i * 27, 12.5)));
  right.forEach((line, i) => line && out.push(t(line, 452, 124 + i * 27, 12.5)));
  return out;
}

// ---------------------------------------------------------------------------
// 4. Dashboard with no dashboard vocabulary and a table-ish grid of numbers.
// ---------------------------------------------------------------------------
const telemetry: StressPage = {
  challenge:
    'metrics overview that never says dashboard/overview/total/revenue/users; ' +
    "large figures arranged in cards, plus bar shapes",
  spec: {
    name: "stress-telemetry",
    width: 980,
    height: 560,
    bg: "#f4f6f9",
    rects: [
      r(40, 88, 210, 118, "#ffffff", "#e2e7ee"),
      r(270, 88, 210, 118, "#ffffff", "#e2e7ee"),
      r(500, 88, 210, 118, "#ffffff", "#e2e7ee"),
      r(730, 88, 210, 118, "#ffffff", "#e2e7ee"),
      r(40, 232, 900, 240, "#ffffff", "#e2e7ee"),
      r(80, 400, 40, 48, "#5b7fb8"),
      r(150, 366, 40, 82, "#5b7fb8"),
      r(220, 330, 40, 118, "#5b7fb8"),
      r(290, 388, 40, 60, "#5b7fb8"),
      r(360, 300, 40, 148, "#5b7fb8"),
      r(430, 344, 40, 104, "#5b7fb8"),
      r(500, 282, 40, 166, "#5b7fb8"),
      r(570, 356, 40, 92, "#5b7fb8"),
    ],
    texts: [
      t("Ground segment telemetry", 40, 62, 22, { weight: "bold" }),
      t("Downlink margin", 56, 116, 12, { fill: "#69748a" }),
      t("14.2 dB", 56, 158, 30, { weight: "bold" }),
      t("Pass yield", 286, 116, 12, { fill: "#69748a" }),
      t("97.4 %", 286, 158, 30, { weight: "bold" }),
      t("Queued frames", 516, 116, 12, { fill: "#69748a" }),
      t("38 471", 516, 158, 30, { weight: "bold" }),
      t("Reacquisitions", 746, 116, 12, { fill: "#69748a" }),
      t("11", 746, 158, 30, { weight: "bold" }),
      t("Frames accepted per pass, last eight passes", 64, 268, 13, { weight: "bold" }),
      t("Threshold 82 %", 64, 296, 11, { fill: "#69748a" }),
    ],
  },
  label: label(
    "stress-telemetry.png",
    "dashboard",
    { ...NO_FACTS },
    {
      headings: ["Ground segment telemetry"],
      keyTexts: ["telemetry", "downlink", "margin", "yield", "frames"],
    }
  ),
};

// ---------------------------------------------------------------------------
// 5. Settings page with unfamiliar wording and no toggles drawn as toggles.
// ---------------------------------------------------------------------------
const preferences: StressPage = {
  challenge:
    'preferences page avoiding settings/preferences/notifications/privacy/theme; ' +
    'includes the decoy phrase "sign in" inside a description sentence',
  spec: {
    name: "stress-preferences",
    width: 820,
    height: 600,
    bg: "#ffffff",
    rects: [
      r(40, 96, 740, 1, "#e6e9ee"),
      r(40, 168, 740, 1, "#e6e9ee"),
      r(40, 240, 740, 1, "#e6e9ee"),
      r(40, 312, 740, 1, "#e6e9ee"),
      r(40, 384, 740, 1, "#e6e9ee"),
      r(700, 116, 56, 26, "#4a7fd4"),
      r(700, 188, 56, 26, "#ced4dd"),
      r(700, 260, 56, 26, "#4a7fd4"),
      r(700, 332, 56, 26, "#ced4dd"),
      r(40, 468, 150, 40, "#2c3e56"),
    ],
    texts: [
      t("Operator options", 40, 66, 22, { weight: "bold" }),
      t("Audible alarm on link loss", 40, 128, 14),
      t("Sounds a chime when a downlink drops below margin.", 40, 150, 11, {
        fill: "#78818f",
      }),
      t("Retain raw frames", 40, 200, 14),
      t("Keeps unprocessed frames for thirty days.", 40, 222, 11, { fill: "#78818f" }),
      t("Condensed row height", 40, 272, 14),
      t("Fits more rows on screen at reduced legibility.", 40, 294, 11, {
        fill: "#78818f",
      }),
      t("Require re-approval each session", 40, 344, 14),
      t("You will be asked to sign in again after eight hours.", 40, 366, 11, {
        fill: "#78818f",
      }),
      t("Commit changes", 60, 494, 14, { weight: "bold", fill: "#ffffff" }),
    ],
  },
  label: label(
    "stress-preferences.png",
    "settings",
    { ...NO_FACTS, hasSubmitAction: true, hasTextInput: true },
    {
      headings: ["Operator options"],
      interactive: ["commit changes"],
      keyTexts: ["operator", "options", "audible", "alarm", "retain", "commit"],
    }
  ),
};

// ---------------------------------------------------------------------------
// 6. Product grid without commerce vocabulary, on a wide aspect ratio.
// ---------------------------------------------------------------------------
const CARD_TITLES = [
  "Plate 41 — basalt",
  "Plate 42 — gabbro",
  "Plate 43 — anorthosite",
  "Plate 44 — regolith",
  "Plate 45 — breccia",
  "Plate 46 — olivine",
  "Plate 47 — ilmenite",
  "Plate 48 — pyroxene",
];

const catalogue: StressPage = {
  challenge:
    "card grid with no add-to-cart/price/product/shop wording, wide viewport, " +
    "captions only — tests layout reading rather than keyword matching",
  spec: {
    name: "stress-catalogue",
    width: 1120,
    height: 520,
    bg: "#ffffff",
    rects: [
      ...gridCards(),
      r(40, 40, 4, 26, "#2c3e56"),
    ],
    texts: [
      t("Specimen plates, series IV", 60, 62, 20, { weight: "bold" }),
      ...gridCaptions(),
    ],
  },
  label: label(
    "stress-catalogue.png",
    "grid",
    { ...NO_FACTS },
    {
      headings: ["Specimen plates, series IV"],
      keyTexts: ["specimen", "plates", "series"],
    }
  ),
};

function gridCards(): RectEl[] {
  const out: RectEl[] = [];
  for (let i = 0; i < 8; i++) {
    const col = i % 4;
    const row = Math.floor(i / 4);
    const x = 40 + col * 268;
    const y = 100 + row * 208;
    out.push(r(x, y, 244, 132, "#eceef2", "#dfe3ea"));
  }
  return out;
}

function gridCaptions(): TextEl[] {
  const out: TextEl[] = [];
  CARD_TITLES.forEach((title, i) => {
    const col = i % 4;
    const row = Math.floor(i / 4);
    const x = 40 + col * 268;
    const y = 100 + row * 208;
    out.push(t(title, x, y + 156, 13, { weight: "bold" }));
    out.push(t("catalogued, 3 fragments", x, y + 176, 11, { fill: "#78818f" }));
  });
  return out;
}

// ---------------------------------------------------------------------------
// 7. A page that is genuinely none of the classes — must NOT be forced.
// ---------------------------------------------------------------------------
const sparse: StressPage = {
  challenge:
    "near-empty page with no structure — the correct answer is \"unknown\", so " +
    "this catches a classifier that always commits to something",
  spec: {
    name: "stress-sparse",
    width: 700,
    height: 400,
    bg: "#ffffff",
    rects: [],
    texts: [t("404", 316, 196, 44, { weight: "bold", fill: "#b7bec8" })],
  },
  label: label("stress-sparse.png", "unknown", { ...NO_FACTS }, { keyTexts: ["404"] }),
};

/** The stress corpus. Every page states what it is designed to defeat. */
export const STRESS_CORPUS: StressPage[] = [
  authenticate,
  ledger,
  twoColumn,
  telemetry,
  preferences,
  catalogue,
  sparse,
];

/** Guard: stress page names must never collide with the dev corpus. */
export function stressPageNames(): string[] {
  return STRESS_CORPUS.map((p) => p.spec.name);
}
