/**
 * Print the Role 4 requirement matrix (R1–R16) from the on-disk evidence.
 *
 *     npm run evidence:collect     # refresh the manifest first
 *     npm run verify:matrix
 *     npm run verify:matrix -- --full     # include every evidence/source string
 *     npm run verify:matrix -- --json     # machine-readable
 *
 * Why this exists: `buildRequirementMatrix()` is the honesty contract, but until
 * now the only way to read it was `npm run verify:build && npm run verify:serve`
 * and then open verification.html. A reviewer with a shell — or CI — could not
 * see it, and a status doc could only hand-copy statuses that then go stale.
 *
 * IMPORTANT — this prints the FLOOR, not the ceiling. It supplies no live
 * browser evidence, so every row that requires a model executing in a page is
 * carried entirely by SAVED CELL ARTIFACTS (results/browser-<browser>-<backend>.json,
 * written by verification.html's "Save browser cells"). With those on disk R1, R9,
 * R13 and the browser×backend cells read exactly what the dashboard would read;
 * without them they degrade to their artifact-only floor. R4 is the one row that
 * no Node run can reach at all — BlazeFace is browser-only and the Node
 * person-proxy is explicitly not BlazeFace — so it PASSes only once a saved cell
 * carries a face block. Rows can only improve, never degrade, when
 * verification.html is opened in a real browser. The same pure functions run in
 * both places, so nothing here can claim more than the dashboard would.
 */
import { readFileSync, existsSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import {
  buildRequirementMatrix,
  deriveBrowserMatrix,
  computeFinalStatus,
  nextStepsFor,
  HOLDOUT_MIN_PAGES,
  type VerificationEvidence,
  type RequirementRow,
  type ReqStatus,
} from "./browser/verify-core.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..", "..", "..");
const MANIFEST = path.resolve(HERE, "results", "verification-manifest.json");

const argv = process.argv.slice(2);
const asJson = argv.includes("--json");
const full = argv.includes("--full");

function rel(abs: string): string {
  return path.relative(REPO_ROOT, abs).split(path.sep).join("/");
}

if (!existsSync(MANIFEST)) {
  console.error(
    `[verify:matrix] no manifest at ${rel(MANIFEST)} — run: npm run evidence:collect`
  );
  process.exit(1);
}

let manifest: { artifacts?: VerificationEvidence["artifacts"] };
try {
  manifest = JSON.parse(readFileSync(MANIFEST, "utf8"));
} catch (err) {
  console.error(
    `[verify:matrix] manifest is not readable JSON: ${
      err instanceof Error ? err.message : String(err)
    }`
  );
  process.exit(1);
}

/**
 * Artifacts only. No `vision`/`pageTypeVit`/`face`/`liveResource` keys at all —
 * a fabricated live block here would silently promote R1/R9/R13 to PASS, which
 * is exactly the claim this tool must never make. `browser: "node"` is the
 * literal truth and is not one of the values deriveBrowserMatrix accepts.
 */
const evidence: VerificationEvidence = {
  runtime: {
    browser: "node",
    webgpuPresent: false,
    userAgent: `node ${process.version}`,
  },
  artifacts: manifest.artifacts,
};

const rows = buildRequirementMatrix(evidence);
const cells = deriveBrowserMatrix(evidence);
const finalStatus = computeFinalStatus(rows);

const count = (s: ReqStatus) => rows.filter((r) => r.status === s).length;

if (asJson) {
  console.log(
    JSON.stringify(
      {
        role: 4,
        kind: "role4-requirement-matrix",
        note: "Derived in Node from on-disk artifacts only — no live browser evidence. Rows requiring an in-page model run report their artifact-only floor.",
        source: rel(MANIFEST),
        manifestMtimeMs: statSync(MANIFEST).mtimeMs,
        holdoutMinPages: HOLDOUT_MIN_PAGES,
        finalStatus,
        summary: {
          pass: count("PASS"),
          partial: count("PARTIAL"),
          notVerified: count("NOT_VERIFIED"),
          total: rows.length,
        },
        requirements: rows,
        browserMatrix: cells,
      },
      null,
      2
    )
  );
  process.exit(0);
}

// --- human-readable -------------------------------------------------------

const chip: Record<string, string> = {
  PASS: "PASS        ",
  PARTIAL: "PARTIAL     ",
  NOT_VERIFIED: "NOT_VERIFIED",
  NOT_APPLICABLE: "N/A         ",
};

function wrap(text: string, width: number, indent: string): string {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    if (line && line.length + 1 + word.length > width) {
      out.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) out.push(line);
  return out.map((l, i) => (i === 0 ? l : indent + l)).join("\n");
}

console.log(`\n[verify:matrix] Role 4 requirement matrix — R1–R${rows.length}`);
console.log(`  source   ${rel(MANIFEST)}`);
console.log(
  `  scope    on-disk artifacts only (no live browser session): this is the FLOOR.`
);
console.log(
  `           Rows needing a model running in a page can only improve when`
);
console.log(`           benchmarks/verification.html is opened in a browser.\n`);

const REQ_WIDTH = 66;
// 2 leading spaces + 4-wide id column + 12-wide status chip + 1 space.
const REQ_INDENT = " ".repeat(19);
for (const r of rows) {
  console.log(
    `  ${r.id.padEnd(4)}${chip[r.status] ?? r.status} ${wrap(
      r.requirement,
      REQ_WIDTH,
      REQ_INDENT
    )}`
  );
  if (full) {
    const detailIndent = " ".repeat(11);
    console.log(
      `${detailIndent}evidence: ${wrap(r.evidence, 74, detailIndent + "          ")}`
    );
    console.log(
      `${detailIndent}source:   ${wrap(r.source, 74, detailIndent + "          ")}\n`
    );
  }
}

console.log(`\n  browser × backend cells (a cell is PASS only from that exact runtime):`);
for (const c of cells) {
  // The superseded marker rides on the status line, not only inside the wrapped
  // detail paragraph: a PASS whose numbers came from an image the repo no longer
  // ships has to be visible in the same glance as the PASS itself.
  console.log(
    `  ${`${c.browser}/${c.backend}`.padEnd(18)}${chip[c.status] ?? c.status} ${c.provenance}${
      c.supersededWorkload ? "  [superseded workload — re-capture]" : ""
    }`
  );
  console.log(`${" ".repeat(20)}${wrap(c.detail, 68, " ".repeat(20))}`);
}

console.log(
  `\n  ${count("PASS")} PASS · ${count("PARTIAL")} PARTIAL · ${count(
    "NOT_VERIFIED"
  )} NOT_VERIFIED  →  ${finalStatus}`
);

/**
 * The human action that closes each open row comes from `NEXT_STEPS` in
 * verify-core.ts — the same map the generated status page renders — so this
 * footer and that page can never disagree, and neither can keep telling you to
 * capture holdout pages you already captured.
 */
const open = rows.filter((r) => r.status !== "PASS");
if (open.length) {
  console.log(`  not yet PASS: ${open.map((r) => r.id).join(", ")}`);
  // The prefix goes OUTSIDE wrap(): wrap splits on /\s+/, so leading spaces
  // handed to it as part of the text are eaten and line 1 loses its indent.
  for (const s of nextStepsFor(rows, cells)) console.log(`  → ${wrap(s, 74, "      ")}`);
  console.log(`  → then: npm run evidence:collect && npm run verify:matrix`);
}
console.log("");
