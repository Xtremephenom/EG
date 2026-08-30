/**
 * Scaffold label entries for captured held-out pages.
 *
 *   npm run holdout:label            # append a blank entry per unlabelled PNG
 *   npm run holdout:label -- --list  # report status, write nothing
 *
 * Deliberately dumb: it reads the PNG header for the frame size and writes an
 * entry with every answer left null. It does NOT run the pipeline, and that is
 * the point — a scaffolder that pre-filled `pageType` from the classifier would
 * anchor the human to the model's answer, and the corpus would stop being held
 * out the moment someone accepted a suggestion. See bench/holdout/README.md.
 *
 * Existing entries are never modified, so re-running is safe.
 */

import { readFileSync, writeFileSync, existsSync, readdirSync, mkdirSync } from "node:fs";
import { dirname, join, resolve, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { PAGE_TYPES } from "../src/screen-state.js";
import { FACT_KEYS } from "./context-eval-core.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, "..", "..", "..");
const HOLDOUT_DIR = join(REPO_ROOT, "bench", "holdout");
const PAGES_DIR = join(HOLDOUT_DIR, "pages");
const LABELS_FILE = join(HOLDOUT_DIR, "labels.json");

interface HoldoutEntry {
  image: string;
  labelled: boolean;
  capturedFrom: string | null;
  capturedAt: string | null;
  width: number | null;
  height: number | null;
  pageType: string | null;
  interactive: string[];
  facts: Record<string, boolean | null>;
  keyTexts: string[];
}

interface LabelsFile {
  version: number;
  note?: string;
  pages: HoldoutEntry[];
  /**
   * The allowed-values crib sheet written into the file for whoever labels by
   * hand. Declared here rather than cast in at the write site: `labels as
   * Record<string, unknown>` does not typecheck under `strict` (no index
   * signature), and casting through `unknown` to silence it would hide the fact
   * that this key is part of the on-disk shape.
   */
  _help?: Record<string, unknown>;
}

/**
 * Frame size from the PNG IHDR chunk: bytes 16..24 of a valid PNG, big-endian.
 * Cheaper and more honest than decoding the image, and it fails loudly on a file
 * that only pretends to be a PNG.
 */
function pngSize(file: string): { width: number; height: number } {
  const buf = readFileSync(file);
  const signature = "89504e470d0a1a0a";
  if (buf.length < 24 || buf.subarray(0, 8).toString("hex") !== signature) {
    throw new Error(`${file} is not a PNG (bad signature)`);
  }
  return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
}

function blankEntry(image: string, size: { width: number; height: number }): HoldoutEntry {
  return {
    image,
    // The eval skips anything still false, so a half-filled file cannot inflate
    // a score by contributing pages whose labels are all null.
    labelled: false,
    capturedFrom: null, // site or app the page came from — provenance, fill it in
    capturedAt: null, // YYYY-MM-DD
    width: size.width,
    height: size.height,
    pageType: null, // one of PAGE_TYPES (see _help below)
    interactive: [],
    facts: Object.fromEntries(FACT_KEYS.map((k) => [k, null])),
    keyTexts: [],
  };
}

function main(): void {
  const listOnly = process.argv.includes("--list");

  if (!existsSync(PAGES_DIR)) {
    // --list promises to write nothing, and mkdir is a write.
    if (!listOnly) mkdirSync(PAGES_DIR, { recursive: true });
    console.log(
      listOnly
        ? `[holdout:label] ${rel(PAGES_DIR)} does not exist yet — no pages captured.`
        : `[holdout:label] created ${rel(PAGES_DIR)} — capture pages into it first.`
    );
    console.log(`[holdout:label] see ${rel(join(HOLDOUT_DIR, "README.md"))} for what to capture.`);
    return;
  }

  const pngs = readdirSync(PAGES_DIR)
    .filter((f) => f.toLowerCase().endsWith(".png"))
    .sort();

  const labels: LabelsFile = existsSync(LABELS_FILE)
    ? (JSON.parse(readFileSync(LABELS_FILE, "utf8")) as LabelsFile)
    : { version: 1, pages: [] };
  labels.pages ??= [];

  const known = new Set(labels.pages.map((p) => p.image));
  const onDisk = new Set(pngs);
  const added: string[] = [];

  for (const png of pngs) {
    if (known.has(png)) continue;
    added.push(png);
    if (!listOnly) labels.pages.push(blankEntry(png, pngSize(join(PAGES_DIR, png))));
  }

  // Entries whose image is gone: report, never delete. pages/ is gitignored, so
  // a missing file usually means "on another machine", not "removed".
  const orphans = labels.pages.filter((p) => !onDisk.has(p.image)).map((p) => p.image);
  const ready = labels.pages.filter((p) => p.labelled === true);
  const pending = labels.pages.filter((p) => p.labelled !== true);

  if (!listOnly && added.length) {
    labels.note =
      labels.note ??
      "Hand-written labels for third-party-captured pages. See README.md. Label from the image BEFORE running holdout:eval.";
    labels._help = {
      pageType: [...PAGE_TYPES],
      facts: [...FACT_KEYS],
      interactive: "expected clickable controls, lowercase (\"log in\", \"search\")",
      keyTexts: "individual lowercase tokens OCR should read",
      labelled: "flip to true when the entry is complete; false entries are skipped",
    };
    writeFileSync(LABELS_FILE, JSON.stringify(labels, null, 2) + "\n");
  }

  console.log(`[holdout:label] ${pngs.length} png(s) in ${rel(PAGES_DIR)}`);
  if (added.length) {
    console.log(
      listOnly
        ? `[holdout:label] ${added.length} unlabelled: ${added.join(", ")}`
        : `[holdout:label] appended ${added.length} blank entr${added.length === 1 ? "y" : "ies"}: ${added.join(", ")}`
    );
  }
  if (orphans.length) {
    console.log(`[holdout:label] ${orphans.length} entr(ies) with no image on this machine: ${orphans.join(", ")}`);
  }
  console.log(`[holdout:label] ${ready.length} labelled, ${pending.length} pending`);
  if (pending.length) {
    console.log(`[holdout:label] edit ${rel(LABELS_FILE)} — fill each entry, then set "labelled": true`);
    console.log(`[holdout:label] label from the IMAGE, not from the pipeline output (see README.md rule 2)`);
  } else if (ready.length) {
    console.log(`[holdout:label] all labelled — run: npm run holdout:eval`);
  }
}

function rel(p: string): string {
  return relative(REPO_ROOT, p).replace(/\\/g, "/");
}

main();
