/**
 * Evidence collector for the Role 4 verification dashboard (dev/evidence tooling).
 *
 * Consolidates the REAL on-disk benchmark artifacts — including the context-eval
 * results that live at the REPO ROOT (bench/context-eval/results.json), outside
 * this package — into one same-directory manifest:
 *
 *     benchmarks/results/verification-manifest.json
 *
 * Why: verification.html fetches artifacts with paths relative to its own URL.
 * The repo-root context-eval file is not reliably reachable that way across
 * different static-server roots, so we copy its NUMBERS (not raw images, not
 * recognized text) into the manifest here, in Node, where the filesystem is
 * available. Every entry is tagged with {path, exists, mtimeMs} provenance so the
 * dashboard can show exactly where each number came from and never fabricates.
 *
 *     npm run evidence:collect
 *
 * Normalizes each artifact to the shape benchmarks/browser/verify-core.ts reads.
 */
import { readFileSync, writeFileSync, statSync, existsSync, readdirSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import type {
  ContextEvalArtifact,
  OcrEvalArtifact,
  SweepArtifact,
  NodeBenchArtifact,
  VitAblationArtifact,
  GeneralizationArtifact,
  RoiBenchArtifact,
  BrowserCellArtifact,
  ArtifactRef,
  ImageAudit,
} from "./browser/verify-core.js";
// Pure, so they live in verify-core.ts with the rest of the derivations and are
// unit tested there rather than inside this side-effecting script.
import {
  summarizeSimilarity,
  summarizeOcrPages,
  buildImageAudit,
  IMAGE_EXTENSIONS,
} from "./browser/verify-core.js";


const HERE = path.dirname(fileURLToPath(import.meta.url)); // packages/vision/benchmarks
const PKG_ROOT = path.resolve(HERE, ".."); // packages/vision
const REPO_ROOT = path.resolve(HERE, "..", "..", ".."); // repo root
const RESULTS_DIR = path.resolve(HERE, "results");

/** Repo-relative, forward-slash display path (never leak an absolute machine path). */
function rel(abs: string): string {
  return path.relative(REPO_ROOT, abs).split(path.sep).join("/");
}

/** Read + JSON-parse a file into an ArtifactRef, applying an optional normalizer. */
function loadRef<T>(abs: string, normalize?: (raw: any) => T): ArtifactRef<T> {
  const ref: ArtifactRef<T> = { path: rel(abs), exists: false, mtimeMs: null, data: null, error: null };
  if (!existsSync(abs)) {
    ref.error = "file not found";
    return ref;
  }
  try {
    ref.exists = true;
    ref.mtimeMs = statSync(abs).mtimeMs;
    const raw = JSON.parse(readFileSync(abs, "utf8"));
    ref.data = (normalize ? normalize(raw) : (raw as T)) ?? null;
  } catch (err) {
    ref.error = err instanceof Error ? err.message : String(err);
  }
  return ref;
}

/** Flatten context-eval {summary, pages[]} into the flat ContextEvalArtifact. */
function normalizeContextEval(raw: any): ContextEvalArtifact {
  const s = raw?.summary ?? {};
  return {
    pages: s.pages ?? (Array.isArray(raw?.pages) ? raw.pages.length : 0),
    pageTypeAccuracy: s.pageTypeAccuracy ?? 0,
    meanFactAccuracy: s.meanFactAccuracy ?? 0,
    meanInteractiveRecall: s.meanInteractiveRecall ?? 0,
    meanKeyTextRecall: s.meanKeyTextRecall ?? 0,
    metric1Score: s.metric1Score ?? 0,
    // Per-page: id + score only (no ground-truth text copied into the manifest).
    perPage: Array.isArray(raw?.pages)
      ? raw.pages.map((p: any) => ({ id: p.image ?? p.id, score: p.score }))
      : undefined,
  };
}

function normalizeOcr(raw: any): OcrEvalArtifact {
  return {
    overall: raw?.overall ?? {},
    meanCER: raw?.meanCER,
    perPage: summarizeOcrPages(raw?.pages),
  };
}

function normalizeSweep(raw: any): SweepArtifact {
  return {
    engine: raw?.engine,
    runtime: raw?.runtime,
    points: Array.isArray(raw?.points)
      ? raw.points.map((p: any) => ({
          scale: p.scale,
          resolution: p.resolution,
          width: p.width,
          height: p.height,
          metric1Score: p.metric1Score,
          latencyMsMean: p.latencyMsMean,
          latencyMsMedian: p.latencyMsMedian,
          peakHeapMB: p.peakHeapMB,
        }))
      : [],
  };
}

function normalizeNodeBench(raw: any): NodeBenchArtifact {
  return {
    model: raw?.model,
    dtype: raw?.dtype,
    backend: raw?.backend,
    runtime: raw?.runtime,
    modelSizeMB: raw?.modelSizeMB,
    detectionCountAvg: raw?.detectionCountAvg,
    // Carried through so the generated tables can say WHICH input each row was
    // measured on and WHAT it found. Dropping these here is what let a row
    // measured on a replaced fixture sit in a side-by-side comparison unnoticed.
    resolution: raw?.resolution,
    topDetection: raw?.topDetection,
    warm: raw?.warm,
    resource: raw?.resource,
  };
}

/** Keep only the aggregate fields of a weight sweep — one row per weight. */
function normalizeWeightSweep(raw: any): VitAblationArtifact["weightSweep"] {
  return Array.isArray(raw)
    ? raw.map((p: any) => ({
        weight: p.weight,
        pageTypeAccuracy: p.pageTypeAccuracy,
        metric1Score: p.metric1Score,
      }))
    : undefined;
}

/**
 * vit-ablation.json → VitAblationArtifact.
 *
 * The per-page array is reduced to a count on purpose: the dashboard needs the
 * aggregates, and per-page rows carry expected page types (labels), which are
 * corpus ground truth and have no business being copied into a second file.
 */
function normalizeVitEval(raw: any): VitAblationArtifact {
  return {
    model: raw?.model,
    backend: raw?.backend,
    dtype: raw?.dtype,
    runtime: raw?.runtime,
    modelLoadMs: raw?.modelLoadMs,
    pageCount: Array.isArray(raw?.pages) ? raw.pages.length : raw?.conditions?.vit?.pages,
    config: raw?.config,
    latency: raw?.latency,
    textBank: raw?.textBank,
    conditions: raw?.conditions,
    pageTypeAccuracy: raw?.pageTypeAccuracy,
    weightSweep: normalizeWeightSweep(raw?.weightSweep),
    caveats: raw?.caveats,
    similarity: summarizeSimilarity(Array.isArray(raw?.pages) ? raw.pages : []),
  };
}

/**
 * stress-eval.json / holdout-eval.json → GeneralizationArtifact.
 *
 * `provenance` is copied verbatim and never defaulted: a missing provenance must
 * show as "unknown" in the dashboard, not silently inherit the stronger label.
 * `abstainedCount` is derived here because it is the one number that proves the
 * abstain gate actually fired on a corpus (R16).
 */
function normalizeGeneralization(raw: any): GeneralizationArtifact {
  const pages: any[] = Array.isArray(raw?.pages) ? raw.pages : [];
  return {
    provenance: raw?.provenance,
    provenanceNote: raw?.provenanceNote,
    model: raw?.model,
    backend: raw?.backend,
    dtype: raw?.dtype,
    runtime: raw?.runtime,
    pageCount: pages.length || raw?.conditions?.vit?.pages,
    abstainedCount: pages.filter((p) => p?.vitAbstained === true).length,
    // Carried so the report can cite the label pin: holdout-eval.json records the
    // SHA-256 of the label file it scored, which makes a post-scoring label edit
    // permanently visible in the diff instead of quietly improving the number.
    labelsFile: raw?.labelsFile,
    labelsSha256: raw?.labelsSha256,
    config: raw?.config,
    conditions: raw?.conditions,
    pageTypeAccuracy: raw?.pageTypeAccuracy,
    weightSweep: normalizeWeightSweep(raw?.weightSweep),
    similarity: summarizeSimilarity(pages),
  };
}

/**
 * roi-bench.json → RoiBenchArtifact.
 *
 * The per-page rows are dropped and only the aggregates kept: the requirement
 * matrix reads `anyWin` plus the per-(stage, scenario) ratios, and the caveats
 * that qualify them. Copying six pages × two stages × three scenarios of raw
 * timings into a second file would add bulk, not evidence.
 */
function normalizeRoiBench(raw: any): RoiBenchArtifact {
  return {
    kind: raw?.kind,
    generatedAt: raw?.generatedAt,
    runtime: raw?.runtime,
    platform: raw?.platform,
    backend: raw?.backend,
    model: raw?.model,
    dtype: raw?.dtype,
    modelSizeMB: raw?.modelSizeMB,
    stages: raw?.stages,
    runsPerCondition: raw?.runsPerCondition,
    candidateSource: raw?.candidateSource,
    aggregates: Array.isArray(raw?.aggregates) ? raw.aggregates : [],
    anyWin: raw?.anyWin === true,
    winners: Array.isArray(raw?.winners) ? raw.winners : [],
    verdict: raw?.verdict,
    resource: raw?.resource,
    caveats: raw?.caveats,
  };
}

// --- gather ---------------------------------------------------------------

const contextEval = loadRef<ContextEvalArtifact>(
  path.resolve(REPO_ROOT, "bench", "context-eval", "results.json"),
  normalizeContextEval
);
const ocrEval = loadRef<OcrEvalArtifact>(
  path.resolve(RESULTS_DIR, "ocr-eval.json"),
  normalizeOcr
);
const sweep = loadRef<SweepArtifact>(
  path.resolve(RESULTS_DIR, "sweep.json"),
  normalizeSweep
);
const vitEval = loadRef<VitAblationArtifact>(
  path.resolve(RESULTS_DIR, "vit-ablation.json"),
  normalizeVitEval
);
const stressEval = loadRef<GeneralizationArtifact>(
  path.resolve(RESULTS_DIR, "stress-eval.json"),
  normalizeGeneralization
);
// Third-party-captured pages. Absent by design until someone captures them —
// R15 stays PARTIAL while this is missing rather than borrowing the stress run's
// numbers, so the gap stays visible in the dashboard.
const holdoutEval = loadRef<GeneralizationArtifact>(
  path.resolve(RESULTS_DIR, "holdout-eval.json"),
  normalizeGeneralization
);
// Measured ROI cost/benefit. R5's status is read from this file's `anyWin` and
// from nothing else: absent it, the ROI latency claim is simply not made.
const roiBench = loadRef<RoiBenchArtifact>(
  path.resolve(RESULTS_DIR, "roi-bench.json"),
  normalizeRoiBench
);

// All node-*.json benches; pick a primary (prefer one with a resource sample).
const resultFiles = existsSync(RESULTS_DIR) ? readdirSync(RESULTS_DIR) : [];
const nodeBenchRefs = resultFiles
  .filter((f) => f.startsWith("node-") && f.endsWith(".json"))
  .map((f) => loadRef<NodeBenchArtifact>(path.resolve(RESULTS_DIR, f), normalizeNodeBench));
const primaryNode =
  nodeBenchRefs.find((r) => r.data?.resource) ?? nodeBenchRefs[0] ?? {
    path: "benchmarks/results/node-*.json",
    exists: false,
    mtimeMs: null,
    data: null,
    error: "no node-*.json bench found",
  };

// Per-cell browser captures saved by verification.html ("Save browser cells").
// One file per (browser, backend) by construction, so a Chrome capture can never
// carry a Firefox cell with it.
const browserBenchRefs = resultFiles
  .filter((f) => f.startsWith("browser-") && f.endsWith(".json"))
  .map((f) => loadRef<BrowserCellArtifact>(path.resolve(RESULTS_DIR, f)));

// Sweep plot SVGs (section H prefers showing an existing curve).
const sweepSvgs = ["sweep-accuracy-vs-latency.svg", "sweep-accuracy-vs-resource.svg"].map(
  (name) => {
    const abs = path.resolve(RESULTS_DIR, name);
    return { path: rel(abs), relativeToHtml: `results/${name}`, exists: existsSync(abs) };
  }
);

// --- committed-image audit ------------------------------------------------
//
// R12 claims "every committed image is machine-generated". That sentence used to
// be prose with a hardcoded PASS beside it, and it stayed green while a real
// screenshot of the operator's browser session sat in `git ls-files`, because
// nothing ever looked. This is the looking: git is asked what the repository
// actually holds, verify-core.ts classifies it against the allowlist, and R12
// reads the answer. When git cannot answer, the audit says so and R12 drops to
// PARTIAL — an unchecked claim reported as unchecked, never as a pass.

const IMAGE_PATHSPECS = IMAGE_EXTENSIONS.map((ext) => `*${ext}`);

/** Run git in the repo root. Returns null when git is missing or errors. */
function git(args: string[]): string | null {
  const res = spawnSync("git", args, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    // A repo with a lot of history can exceed the default 1 MB pipe cap, and a
    // truncated inventory would UNDER-report findings — the one direction this
    // check must never fail in.
    maxBuffer: 64 * 1024 * 1024,
    windowsHide: true,
  });
  if (res.error || res.status !== 0) return null;
  return res.stdout;
}

/**
 * Inventory the repository's images. Two questions, because they have different
 * answers: what is tracked NOW (`ls-files`) and what was ever ADDED (`log
 * --diff-filter=A`, over all refs, renames off so every path that ever existed
 * shows up at that path). The second is what makes "I deleted it" insufficient.
 */
function collectImageAudit(): ImageAudit {
  const tracked = git(["ls-files", "-z", "--", ...IMAGE_PATHSPECS]);
  if (tracked === null) {
    return {
      source: "unavailable",
      error: "git ls-files failed (not a git checkout, or git not on PATH)",
      allowlist: [],
      trackedCount: 0,
      historyCount: 0,
      findings: [],
    };
  }
  const log = git([
    "log",
    "--all",
    "--no-renames",
    "--diff-filter=A",
    "--name-only",
    "--format=@@%h",
    "--",
    ...IMAGE_PATHSPECS,
  ]);
  if (log === null) {
    return {
      source: "unavailable",
      error: "git log --diff-filter=A failed; the HEAD inventory alone cannot show deleted-but-committed images",
      allowlist: [],
      trackedCount: 0,
      historyCount: 0,
      findings: [],
    };
  }
  // `@@<short hash>` marks a commit; every other non-empty line is a path it added.
  const added: Array<{ path: string; commit: string }> = [];
  let commit = "";
  for (const line of log.split("\n")) {
    const text = line.trim();
    if (!text) continue;
    if (text.startsWith("@@")) {
      commit = text.slice(2);
      continue;
    }
    added.push({ path: text, commit });
  }
  // Uncommitted and unignored: reported, never counted (see ImageAudit.untracked).
  const others = git(["ls-files", "-z", "--others", "--exclude-standard", "--", ...IMAGE_PATHSPECS]);
  return buildImageAudit({
    tracked: tracked.split("\0").filter(Boolean),
    added,
    untracked: (others ?? "").split("\0").filter(Boolean),
  });
}

const imageAudit = collectImageAudit();

const manifest = {
  role: 4,
  kind: "role4-verification-manifest",
  note: "Consolidated on-disk evidence for verification.html. Dev/evidence tooling; contains metrics only — no raw images, no recognized OCR text.",
  repoRootName: path.basename(REPO_ROOT),
  artifacts: {
    contextEval,
    ocrEval,
    sweep,
    vitEval,
    stressEval,
    holdoutEval,
    roiBench,
    nodeBench: primaryNode,
    nodeBenches: nodeBenchRefs,
    browserBenches: browserBenchRefs,
    sweepSvgs,
    imageAudit,
  },
};

const outfile = path.resolve(RESULTS_DIR, "verification-manifest.json");
writeFileSync(outfile, JSON.stringify(manifest, null, 2) + "\n", "utf8");

// --- report ---------------------------------------------------------------
const tick = (r: { exists: boolean }) => (r.exists ? "✓" : "✗");
console.log(`[evidence:collect] wrote ${rel(outfile)}`);
console.log(`  ${tick(contextEval)} contextEval   ${contextEval.path}`);
console.log(`  ${tick(ocrEval)} ocrEval       ${ocrEval.path}`);
console.log(`  ${tick(sweep)} sweep         ${sweep.path}`);
console.log(`  ${tick(vitEval)} vitEval       ${vitEval.path}`);
console.log(`  ${tick(stressEval)} stressEval    ${stressEval.path} (${stressEval.data?.provenance ?? "—"})`);
console.log(`  ${tick(holdoutEval)} holdoutEval   ${holdoutEval.path} (${holdoutEval.data?.provenance ?? "not captured yet"})`);
console.log(`  ${tick(roiBench)} roiBench      ${roiBench.path} (${roiBench.data?.verdict ?? "not measured yet"})`);
console.log(`  ${tick(primaryNode)} nodeBench     ${primaryNode.path} (${nodeBenchRefs.length} total)`);
console.log(`  browserBenches: ${browserBenchRefs.length}; sweepSvgs: ${sweepSvgs.filter((s) => s.exists).length}/${sweepSvgs.length}`);
if (imageAudit.source !== "git") {
  console.log(`  ✗ imageAudit    NOT TAKEN — ${imageAudit.error} (R12 stays PARTIAL: the claim was not checked)`);
} else if (imageAudit.findings.length) {
  console.log(
    `  ✗ imageAudit    ${imageAudit.findings.length} non-allowlisted committed image(s) of ${imageAudit.historyCount} — R12 cannot read PASS:`
  );
  for (const f of imageAudit.findings) {
    console.log(
      `      ${f.where === "head" ? "tracked at HEAD" : "in history only"}: ${f.path}${
        f.addedIn.length ? ` (added ${f.addedIn.join(", ")})` : ""
      }`
    );
  }
  console.log(
    "      open each one: an image nobody rendered from code is an image whose contents nobody has cleared."
  );
} else {
  console.log(
    `  ✓ imageAudit    ${imageAudit.trackedCount} tracked, ${imageAudit.historyCount} ever committed, all allowlisted`
  );
}
if (imageAudit.missingAllowlisted?.length) {
  console.log(
    `  ! allowlisted image(s) NOT committed — a fresh clone has no fixture to bench against: ${imageAudit.missingAllowlisted.join(", ")}`
  );
}
if (imageAudit.untracked?.length) {
  console.log(
    `  i uncommitted images present and not ignored (one \`git add .\` from being committed): ${imageAudit.untracked.join(", ")}`
  );
}
if (!contextEval.exists) console.log("  ! context-eval missing — run: npm run context:eval");
if (!vitEval.exists) console.log("  ! vit ablation missing — run: npm run vit:eval");
if (!stressEval.exists) console.log("  ! stress eval missing — run: npm run stress:eval");
if (!roiBench.exists)
  console.log("  ! roi bench missing — run: npm run roi:bench (R5 stays PARTIAL without a measurement)");
if (!holdoutEval.exists)
  console.log("  i holdout eval absent — R15 (generalization) stays PARTIAL until third-party pages are captured");
