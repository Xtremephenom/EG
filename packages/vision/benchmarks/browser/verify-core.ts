/**
 * Pure logic for the Role 4 verification tools (dev/benchmark/evidence tooling —
 * NOT part of the shipped package).
 *
 * This module is deliberately free of DOM and Node APIs so that:
 *   - it bundles cleanly into the browser tools (vision-output.html /
 *     verification.html) via benchmarks/browser/entry.ts, and
 *   - the decision logic (detection serialization, sweep knee, browser matrix,
 *     requirement matrix, conservative final status, report assembly) is
 *     unit-tested under Node in tests/verify-core.test.ts.
 *
 * It mirrors the existing pure-core / IO-runner split in this package
 * (bench-core ↔ bench-node, context-eval-core ↔ context-eval). It imports types
 * from src/ and shared/ (erased at build time), plus the pure bbox validators
 * from src/geometry.ts so the Tool-1 schema check reuses PRODUCTION truth — the
 * exact same definition of a valid box the pipeline enforces before detections
 * leave Role 4. No inference / OCR / vision / ROI business logic is duplicated
 * here; the live checks in the HTML call the real production APIs directly.
 *
 * HONESTY CONTRACT (enforced by the functions below, asserted in tests):
 *   - A requirement is PASS only with real evidence — never because a file exists.
 *   - A browser/GPU requirement is never PASS from inference alone; it needs a
 *     live measurement in THIS session or a valid prior artifact that is shown.
 *   - The live MediaPipe/BlazeFace detector is never reported verified until it
 *     actually ran (rule 11). The Node person-proxy is never called BlazeFace.
 *   - The six context-eval pages are development data; they are never presented
 *     as held-out (rules 12/13).
 *   - The final status is computed conservatively from the matrix, not asserted.
 */

import type {
  VisionDetection,
  VisionDetectionType,
  DetectionSource,
  BBox,
} from "../../../shared/interop.js";
// Pure geometry validators (no DOM/Node deps). Reused — not re-implemented — so
// the schema check matches what perception.ts uses to gate detections.
import { isValidBBox, isDegenerate } from "../../src/geometry.js";
import type { TopDetection } from "../bench-core.js";

// ---------------------------------------------------------------------------
// Status + provenance vocabulary
// ---------------------------------------------------------------------------

/** Per-requirement verdict. The only values a requirement row may take. */
export type ReqStatus = "PASS" | "PARTIAL" | "NOT_VERIFIED" | "NOT_APPLICABLE";

/** Top-of-page Role 4 status, computed from the requirement matrix. */
export type FinalStatus = "VERIFIED" | "PARTIALLY_VERIFIED" | "NOT_VERIFIED";

/**
 * Where a piece of evidence came from. Used verbatim in the UI + report so a
 * reader always knows whether a number was measured now, loaded from disk, or is
 * merely structural (unit-test / code-shape) rather than a live measurement.
 */
export type Provenance =
  | "live-session" // measured in THIS browser session, just now
  | "artifact" // loaded from an on-disk artifact (path + mtime shown)
  | "structural" // code shape / unit test — not a live runtime measurement
  | "manual-pending" // requires a manual browser/GPU run that has not happened
  | "not-available"; // no evidence at all

// ---------------------------------------------------------------------------
// On-disk artifact shapes (produced by the existing benchmarks; consolidated by
// collect-evidence.ts). Kept minimal — only the fields the dashboard reads.
// ---------------------------------------------------------------------------

export interface ContextEvalArtifact {
  pages: number;
  pageTypeAccuracy: number;
  meanFactAccuracy: number;
  meanInteractiveRecall: number;
  meanKeyTextRecall: number;
  metric1Score: number;
  perPage?: Array<{ id?: string; image?: string; score?: number }>;
}

/**
 * One page's OCR score. Scores only — never the recognized text, and never the
 * expected text: a report that carried either would put page content into an
 * artifact that gets committed (§28 and the no-pixels/no-text rule).
 */
export interface OcrPageScore {
  image: string;
  f1?: number;
  recall?: number;
  precision?: number;
  cer?: number;
}

export interface OcrEvalArtifact {
  overall: {
    precision: number;
    recall: number;
    f1: number;
    truePositives?: number;
    falsePositives?: number;
    falseNegatives?: number;
  };
  meanCER?: number;
  /** Per-page scores, so the README's table can be generated instead of typed. */
  perPage?: OcrPageScore[];
}

export interface SweepPoint {
  scale: number;
  resolution?: string;
  width?: number;
  height?: number;
  metric1Score: number;
  latencyMsMean?: number;
  latencyMsMedian?: number;
  peakHeapMB?: number;
}

export interface SweepArtifact {
  engine?: string;
  runtime?: string;
  points: SweepPoint[];
}

export interface ResourceSample {
  heapMB?: number | null;
  peakHeapMB?: number | null;
  rssMB?: number | null;
  cpuPercent?: number | null;
  gpuMemMB?: number | null;
}

export interface NodeBenchArtifact {
  model: string;
  dtype?: string;
  backend?: string;
  runtime?: string;
  modelSizeMB?: number;
  detectionCountAvg?: number;
  /** [w, h] of the benchmarked image — what makes rows comparable, or not. */
  resolution?: [number, number];
  /** Highest-confidence detection of the run; bbox withheld for non-default inputs. */
  topDetection?: TopDetection;
  warm?: { medianMs?: number; averageMs?: number; p95Ms?: number; count?: number };
  resource?: ResourceSample;
}

/** Per-condition metric-1 scores, the shape shared by every page-type ablation. */
export interface PageTypeCondition {
  pages?: number;
  pageTypeAccuracy?: number;
  meanFactAccuracy?: number;
  meanInteractiveRecall?: number;
  meanKeyTextRecall?: number;
  metric1Score?: number;
}

/** One row of the fusion-weight sweep written by both ViT eval harnesses. */
export interface WeightSweepPoint {
  weight: number;
  pageTypeAccuracy?: number;
  metric1Score?: number;
}

/**
 * `vit-ablation.json` — heuristic vs ViT vs fused on the dev corpus.
 *
 * The field that carries the argument is `pageTypeAccuracy.ocrBlind*`: with OCR
 * text withheld the lexicon scores 0 and the image model still scores 1, which
 * is the measurement that answers "is the vision model doing real work, or is
 * this OCR with extra steps?".
 */
/**
 * Where the abstain threshold actually sits on a corpus, as two numbers: the
 * *tightest* similarity behind a correct non-abstaining call, and the *highest*
 * similarity on a page the gate withdrew from. The floor has to live between
 * them, so this pair is the whole calibration argument for
 * `DEFAULT_VIT_MIN_SIMILARITY` — and it is exactly the kind of figure that was
 * hand-typed wrong once (the tightest correct call is on the adversarial corpus,
 * not the dev one).
 *
 * Aggregates only, plus the image filename. No page carries its expected label
 * here: ground truth stays in the corpus, per `normalizeVitEval`.
 */
export interface SimilarityMargins {
  /** Lowest `topSimilarity` among pages the gate passed AND the model got right. */
  tightestCorrect?: number;
  tightestCorrectPage?: string;
  /** Highest `topSimilarity` among pages the gate withdrew from. */
  highestAbstained?: number;
  highestAbstainedPage?: string;
  /** Pages that contributed a similarity reading at all. */
  scored?: number;
}

export interface VitAblationArtifact {
  model: string;
  backend?: string;
  dtype?: string;
  runtime?: string;
  modelLoadMs?: number;
  pageCount?: number;
  config?: {
    fusionWeight?: number;
    minSimilarity?: number;
    minConfidence?: number;
    note?: string;
  };
  latency?: { perImageMedianMs?: number; perImageMinMs?: number; perImageMaxMs?: number };
  textBank?: { model?: string; prompts?: number; dim?: number; note?: string };
  conditions?: { heuristic?: PageTypeCondition; vit?: PageTypeCondition; fused?: PageTypeCondition };
  pageTypeAccuracy?: {
    heuristic?: number;
    vit?: number;
    fused?: number;
    /** Page-type accuracy with OCR text withheld — the canvas/WebGL condition. */
    ocrBlindHeuristic?: number;
    ocrBlindVit?: number;
  };
  weightSweep?: WeightSweepPoint[];
  caveats?: string[];
  similarity?: SimilarityMargins;
}

/**
 * `stress-eval.json` / `holdout-eval.json` — generalization beyond the corpus
 * the lexicons were written against.
 *
 * `provenance` is load-bearing and is rendered verbatim: "adversarial-synthetic"
 * pages are still authored by this team, so they measure generalization across
 * wording and layout, NOT real-world distribution. Only
 * "third-party-captured" earns the stronger claim.
 */
export interface GeneralizationArtifact {
  provenance?: string;
  provenanceNote?: string;
  model?: string;
  backend?: string;
  dtype?: string;
  runtime?: string;
  pageCount?: number;
  abstainedCount?: number;
  labelsFile?: string;
  /** SHA-256 of the label file, so a post-scoring label edit stays visible. */
  labelsSha256?: string;
  config?: { fusionWeight?: number; minSimilarity?: number; minConfidence?: number };
  conditions?: {
    heuristic?: PageTypeCondition;
    vit?: PageTypeCondition;
    fused?: PageTypeCondition;
    /**
     * The image model alone with OCR text withheld. On third-party pages this is
     * the strongest page-type row and the weakest composite row (interactive and
     * keyText recall are 0 by construction), so both numbers must be read
     * together — see R15's evidence.
     */
    ocrBlindVit?: PageTypeCondition;
  };
  pageTypeAccuracy?: {
    heuristic?: number;
    vitRaw?: number;
    vit?: number;
    fused?: number;
    ocrBlindVit?: number;
  };
  weightSweep?: WeightSweepPoint[];
  similarity?: SimilarityMargins;
}

/**
 * The image a measurement was taken on, reduced to what is safe to persist:
 * provenance, the file's own name, and dimensions. Never pixels, never a path.
 * Shared by the accumulated live runs and the saved cell so the workload travels
 * with the latency instead of living only in the operator's memory.
 */
export interface CellImageInfo {
  source?: "user-local" | "default-synthetic" | "none";
  name?: string | null;
  width?: number | null;
  height?: number | null;
}

/**
 * `results/browser-<runtime>-<backend>.json` — ONE (browser, backend) cell,
 * captured live in that browser by verification.html and saved to disk.
 *
 * This is the durable form of live browser evidence: it proves its own cell and
 * no other. A Chrome capture can never carry a Firefox cell (one file per cell,
 * by construction) and a WebGPU capture can never fill a WASM cell. Metrics
 * only — no pixels, no recognized OCR text.
 */
export interface BrowserCellArtifact {
  kind?: string;
  note?: string;
  /** "chrome" | "firefox" | "chromium-embedded" | … (from detectBrowser). */
  runtime?: string;
  /** Resolved execution provider: "webgpu" | "wasm" | "cpu". */
  backend?: string;
  provenance?: string;
  capturedAt?: string;
  userAgent?: string;
  webgpuPresent?: boolean;
  /**
   * The input the timings below were measured on: provenance + dimensions, never
   * pixels. Present because `verification.html` lets you load a local image, and
   * a latency measured on a 3840×1682 photo is not comparable with one measured
   * on the 1920×1080 default dashboard — yet nothing in the file used to say
   * which had been loaded, so a cross-cell ratio could silently divide two
   * different workloads and look perfectly valid.
   *
   * ABSENT means "not recorded" and never "the default": the four 2026-08-28
   * captures predate this field, and were in fact taken on a user-local image.
   */
  image?: CellImageInfo | null;
  detector?: {
    model?: string;
    warmMedianMs?: number;
    detectionCount?: number;
    ranAt?: string;
  } | null;
  vit?: {
    model?: string;
    dtype?: string;
    warmMedianMs?: number;
    pageType?: string | null;
    ranAt?: string;
    /**
     * Written ONLY when the ViT run measured a different image than the cell's
     * top-level `image` (i.e. the picker was changed mid-session). Absent means
     * "same workload as the cell", which is the normal case.
     */
    image?: CellImageInfo;
  } | null;
  /**
   * Face detection as it ran in that browser. Detector name + count only: face
   * boxes are never persisted, because a box on a real photo is a claim about a
   * real person's position in it.
   */
  face?: {
    attempted?: boolean;
    available?: boolean;
    detector?: string;
    count?: number;
    /**
     * The cropped second pass (see {@link FaceRoiEvidence}). Absent on cells saved
     * before the crop pass existed, and absent when no candidates were available
     * to drive it — which is why `attempted` is a field rather than an inference
     * from the numbers being zero.
     */
    roi?: FaceRoiEvidence | null;
    error?: string | null;
  } | null;
  /** The live ROI plan computed in that browser (geometry only). */
  roi?: {
    ran?: boolean;
    regionCount?: number;
    coverage?: number;
    savedFraction?: number;
    fullFrame?: boolean;
    planMs?: number;
  } | null;
  resource?: {
    exposed?: boolean;
    jsHeapUsedMB?: number | null;
    jsHeapTotalMB?: number | null;
    jsHeapLimitMB?: number | null;
  } | null;
}

/**
 * `roi-bench.json` — the measured cost/benefit of region-of-interest routing,
 * per stage and per scenario (benchmarks/roi-bench.ts).
 *
 * `anyWin` is the only thing R5 is allowed to read for its status: the ROI
 * latency claim is either measured or it is not made. A row `wins` only when it
 * processed FEWER pixels AND finished sooner than the full-frame baseline.
 */
export interface RoiBenchArtifact {
  kind?: string;
  generatedAt?: string;
  runtime?: string;
  platform?: string;
  backend?: string;
  model?: string | null;
  dtype?: string | null;
  modelSizeMB?: number | null;
  stages?: string[];
  runsPerCondition?: number;
  candidateSource?: string;
  aggregates?: Array<{
    stage?: string;
    scenario?: string;
    pages?: number;
    medianTotalMs?: number;
    medianStageMs?: number;
    meanCoverage?: number;
    latencyRatio?: number | null;
    pixelRatio?: number | null;
    wins?: boolean;
    note?: string;
  }>;
  anyWin?: boolean;
  winners?: string[];
  verdict?: string;
  resource?: { peakHeapMB?: number; rssMB?: number; cpuPercent?: number };
  caveats?: string[];
}

/** {path, mtime, exists} wrapper the collector attaches to every artifact. */
export interface ArtifactRef<T> {
  path: string;
  exists: boolean;
  mtimeMs?: number | null;
  data?: T | null;
  error?: string | null;
}

/** One image file in the repository that the PII policy did not account for. */
export interface CommittedImageFinding {
  /** Repo-relative path, exactly as git reports it. */
  path: string;
  /** "head": still tracked at the tip. "history": added earlier, deleted since. */
  where: "head" | "history";
  /** Short hashes of the commits that ADDED this path, newest first. */
  addedIn: string[];
}

/**
 * Inventory of every image the repository has ever committed, checked against the
 * paths the PII policy declares are machine-generated.
 *
 * WHY THIS IS A CHECK AND NOT A SENTENCE: R12 used to assert "every committed
 * image is machine-generated" in hand-written prose. That sentence stayed PASS
 * while a 1920x1020 screenshot of a real browser session — the author's own
 * account name, balance and open mail tabs — sat in `git ls-files`, because
 * nothing in the tooling ever looked. It is the defect class this whole harness
 * exists to catch, in the one row where being wrong is a privacy incident rather
 * than a bad number.
 *
 * DELETING IS NOT ENOUGH, which is why `history` is a separate verdict from
 * `head`: "no real PII committed" is a claim about what the repository contains,
 * and a blob added in an earlier commit is still fetched by every clone. A
 * history finding therefore caps R12 below PASS until it is either rewritten out
 * or consciously accepted.
 *
 * `source: "unavailable"` (no git, or a source export rather than a clone) means
 * the claim was NOT checked. That is reported as such and never as a pass.
 */
export interface ImageAudit {
  source: "git" | "unavailable";
  /** Why the inventory could not be taken, when source is "unavailable". */
  error?: string | null;
  /** Path globs treated as machine-generated, so the check reads as a check. */
  allowlist: string[];
  /** Image paths tracked at HEAD. */
  trackedCount: number;
  /** Distinct image paths ever added in history, including deleted ones. */
  historyCount: number;
  /** Everything not on the allowlist. Empty is the only PASS. */
  findings: CommittedImageFinding[];
  /**
   * Allowlist entries naming ONE exact file (no `*`) that is not tracked at HEAD.
   *
   * The mirror image of a finding, and just as much a false claim: R12's evidence
   * says the synthetic fixture IS committed, and a clone cannot run the node bench
   * or the dashboard without it. Not a privacy failure, so it caps the row at
   * PARTIAL rather than sinking it — but a row whose own prose names a file the
   * repository does not contain cannot read PASS.
   */
  missingAllowlisted?: string[];
  /**
   * Non-allowlisted images sitting in the working tree UNCOMMITTED and unignored.
   * Reported because a loose screenshot in the repo root is one `git add .` away
   * from being a finding, and deliberately does NOT affect R12's status: nothing
   * about a file git is not tracking is a claim about what the repo contains.
   *
   * Surfaced by `evidence:collect`'s footer rather than by R12's evidence prose,
   * because that prose is generated into committed docs: routing one operator's
   * scratch screenshot into docs/vision/role4-status.md would make
   * `status:doc --check` fail on a teammate's machine for a reason that has
   * nothing to do with the repository's contents.
   */
  untracked?: string[];
}


// ---------------------------------------------------------------------------
// Evidence bundle: what the HTML assembles from a live run + the manifest and
// hands to buildRequirementMatrix / buildVerificationReport. Every field is
// optional so partial evidence degrades gracefully to conservative statuses.
// ---------------------------------------------------------------------------

export interface RuntimeInfo {
  /** "chrome" | "firefox" | "edge" | "safari" | "unknown" | "node". */
  browser: string;
  webgpuPresent: boolean;
  secureContext?: boolean;
  userAgent?: string;
}

export interface LiveVisionEvidence {
  ran: boolean;
  backend?: string | null; // resolved: webgpu | wasm | cpu
  backendRequested?: string; // what the UI asked for: auto | webgpu | wasm
  dtype?: string;
  model?: string;
  modelLoadMs?: number;
  firstInferenceMs?: number;
  warm?: { averageMs: number; medianMs: number; p95Ms: number; count: number };
  detectionCount?: number;
  confidence?: { mean: number; min: number; max: number } | null;
  /** ISO timestamp of the run. Passed in so this module stays clock-free/pure. */
  ranAt?: string | null;
  error?: string | null;
}

/**
 * One accumulated live in-browser vision run, identified by browser+backend so
 * the tool can prove multiple matrix cells in a single session (e.g. Chrome
 * WebGPU AND Chrome WASM) without one run erasing the other. Each entry is a
 * real measurement; the matrix still never infers one cell from another.
 */
export interface LiveVisionCell {
  browser: string;
  backend: string; // resolved: webgpu | wasm | cpu
  /** Named so an accumulated-only cell still says which graph ran. */
  model?: string;
  medianMs?: number;
  detectionCount?: number;
  ranAt?: string;
  /**
   * The image THIS run measured. Per-run and not session-wide, because the image
   * picker can be changed between two runs in one session — so a session-scoped
   * copy would label the second cell with the first cell's workload.
   */
  image?: CellImageInfo;
}

/**
 * The face-ROI second pass as it ran in a browser: aggregate NUMBERS only.
 *
 * Geometry is deliberately absent. The candidates are head regions derived from
 * person boxes on a real image, and what the pass recovers are faces — persisting
 * either would persist a claim about where a real person is, the one thing this
 * harness never writes. Counts and pixel totals carry the claim without carrying
 * the subject.
 *
 * WHY THE ROW NEEDS THIS AT ALL: a full-frame BlazeFace pass reports `count: 0` on
 * a 1920x1080 frame that does contain a face, because the detector resizes its
 * input to ~128x128 and only the face's FRACTION of the image survives that. Zero
 * therefore has two completely different meanings — "no face on this screen" and
 * "a face too small for this framing" — and `recovered > 0` is what tells them
 * apart with a measurement instead of a caveat.
 */
export interface FaceRoiEvidence {
  /** Did the crop pass get as far as being attempted this session? */
  attempted: boolean;
  /** Candidate head regions handed to the planner. */
  candidateCount?: number;
  /** Crops the planner actually chose (after padding, merging and the cap). */
  regionCount?: number;
  /** Magnification each crop was rendered at. 1 = crop only, which is the default. */
  scale?: number;
  /** Screen px the crops cover; the real bill at the model is this times scale^2. */
  pixelsProcessed?: number;
  /** Frame area the crops came out of, so coverage is checkable rather than stated. */
  framePixels?: number;
  /** Faces the FULL-FRAME pass found, before any crop ran. */
  fullFrameCount?: number;
  /** Faces after the crop pass is unioned and deduped into the full-frame pass. */
  mergedCount?: number;
  /** mergedCount - fullFrameCount: faces the crop pass rescued. The headline. */
  recovered?: number;
  /** Wall-clock of the whole two-pass face stage (metric 5's share of the cost). */
  ms?: number;
  /** PerceptionResult.faceRoiSkippedReason, verbatim, when a precondition stopped it. */
  skippedReason?: string | null;
  error?: string | null;
}

export interface LiveFaceEvidence {
  /** Did we attempt to construct + run the live MediaPipe BlazeFace detector? */
  attempted: boolean;
  /** Did it construct and run without throwing? */
  available: boolean;
  detector?: string; // e.g. "MediaPipe BlazeFace (short-range)"
  count?: number;
  /**
   * Local overlay display ONLY — omitted from buildVerificationReport by
   * construction (see faceDetection.detail there). A box on a real photo is a
   * claim about where a real person is; it never reaches a file.
   */
  boxes?: Array<{ bbox: BBox; confidence: number }>;
  /** The cropped second pass, when candidates were available to drive it. */
  roi?: FaceRoiEvidence | null;
  error?: string | null;
}

export interface LiveResourceEvidence {
  jsHeapUsedMB?: number | null;
  jsHeapTotalMB?: number | null;
  jsHeapLimitMB?: number | null;
  /** True only when performance.memory exists (Chromium). */
  exposed: boolean;
}

/**
 * The one local image the tools operate on. Carries dimensions + provenance
 * (user-picked vs the default synthetic dashboard) but NEVER the pixels: raw
 * image data is never placed in evidence or the downloadable report.
 */
export interface ImageInfo {
  provided: boolean;
  name: string | null;
  width: number | null;
  height: number | null;
  source: "user-local" | "default-synthetic" | "none";
}

/**
 * A live OCR run via the REAL production path (perceive() with ocr-only).
 * `sampleText` is for on-screen display ONLY and is stripped from the report:
 * recognized text never leaves the device or lands in a committable artifact.
 */
export interface LiveOcrEvidence {
  ran: boolean;
  detectionCount?: number;
  wordCount?: number;
  spanCount?: number;
  confidence?: { mean: number; min: number; max: number } | null;
  latencyMs?: number;
  /** Local display only — omitted from buildVerificationReport by construction. */
  sampleText?: string | null;
  error?: string | null;
}

/** Booleans-only mirror of screen-state facts (no recognized text). */
export interface LiveScreenFacts {
  hasTextInput: boolean;
  hasPasswordField: boolean;
  hasSubmitAction: boolean;
  hasFaces: boolean;
  hasTabularData: boolean;
}

/**
 * A live screen-state summary from the REAL summarizeScreen() over this one
 * image's detections. This is NOT a metric-1 score — a single live image is not
 * the scored corpus (that stays under artifacts.contextEval, dev-corpus only).
 */
export interface LiveScreenStateEvidence {
  ran: boolean;
  pageType?: string;
  pageTypeConfidence?: number;
  summary?: string;
  counts?: {
    total: number;
    text: number;
    face: number;
    ui: number;
    sensitiveCandidate: number;
  };
  wordCount?: number;
  headingCount?: number;
  interactiveCount?: number;
  facts?: LiveScreenFacts;
  error?: string | null;
}

/**
 * A live ROI plan (planRegions) computed on this image's real candidate boxes.
 * The pixel math is real for THIS image; it is NOT a fabricated universal
 * saving, NOT a measured on-model latency win, and ROI is NOT wired into the
 * default perceive() path — hence `enabledInDefaultPerceive` is always false.
 */
export interface LiveRoiEvidence {
  ran: boolean;
  enabledInDefaultPerceive: false;
  candidateCount?: number;
  framePixels?: number;
  pixelsProcessed?: number;
  coverage?: number; // pixelsProcessed / framePixels (0..1)
  savedFraction?: number; // 1 - coverage
  regionCount?: number;
  fullFrame?: boolean; // did the plan collapse to a single full-frame pass?
  planMs?: number; // latency of planRegions itself (geometry only)
  note?: string;
  error?: string | null;
}

/**
 * A live in-browser run of the ViT page-type classifier — the genuine image
 * model the problem statement asks for, executing on the client.
 *
 * Two fields carry the argument and are deliberately separate:
 *
 *  - `rawPageType` is the classifier's pre-gate argmax. It is diagnostics only.
 *  - `pageType` is the post-gate decision, `null` when the abstain gate fired.
 *    Reporting only the argmax would hide the gate; reporting only the gated
 *    value would hide what the model actually said.
 *
 * `ocrBlindPageType` is the live version of the ablation's strongest row: the
 * same image classified with OCR text withheld, so a reader can see the image
 * model produce a page type with no text pipeline underneath it.
 */
export interface LiveVitEvidence {
  ran: boolean;
  model?: string;
  /** Resolved execution provider: webgpu | wasm | cpu. */
  backend?: string | null;
  /** What the UI asked for: auto | webgpu | wasm. */
  backendRequested?: string;
  dtype?: string;
  modelLoadMs?: number;
  firstInferenceMs?: number;
  warm?: { averageMs: number; medianMs: number; p95Ms: number; count: number };
  /** Post-gate verdict handed to summarizeScreen; null when abstained. */
  pageType?: string | null;
  /** Pre-gate argmax — diagnostics, never the decision. */
  rawPageType?: string;
  confidence?: number;
  topSimilarity?: number;
  abstained?: boolean;
  minSimilarity?: number;
  fusionWeight?: number;
  /** Page type from the OCR heuristic alone on this image, for comparison. */
  heuristicPageType?: string | null;
  /** Page type after fusing prior + heuristic, and who authored it. */
  fusedPageType?: string | null;
  fusedSource?: string;
  /** Page type from the prior alone, with OCR text withheld (canvas condition). */
  ocrBlindPageType?: string | null;
  /** Prompt bank actually loaded — proves the text tower was never downloaded. */
  textBank?: { model?: string; prompts?: number; dim?: number };
  /** ISO timestamp of the run. Passed in so this module stays clock-free/pure. */
  ranAt?: string | null;
  error?: string | null;
}

/**
 * One accumulated live ViT run, keyed by browser+backend, exactly like
 * LiveVisionCell. A ViT run counts as in-browser model evidence for its own
 * cell only — never for another browser and never for another backend.
 */
export interface LiveVitCell {
  browser: string;
  backend: string; // resolved: webgpu | wasm | cpu
  model?: string;
  /** fp16 vs fp32 changes the latency AND the accuracy claim — keep it. */
  dtype?: string;
  medianMs?: number;
  pageType?: string | null;
  ranAt?: string;
  /** The image THIS run measured — see LiveVisionCell.image. */
  image?: CellImageInfo;
}

export interface BrowserMatrixRow {
  browser: string; // "chrome" | "firefox"
  backend: string; // "webgpu" | "wasm"
  status: ReqStatus;
  provenance: Provenance;
  detail: string;
  /**
   * Which input the quoted latencies were measured on, short form
   * (`workloadLabel`). A separate field and not just a clause inside `detail`
   * because `detail` gets truncated to fit a table cell, and the clause it drops
   * first is this one — which is how four cells measured on a replaced fixture
   * rendered as unqualified PASS rows in a generated doc.
   */
  workload: string;
  /**
   * True when those numbers came from a default fixture the repo no longer ships.
   * The run was real, so the status is not downgraded; the number is no longer
   * reproducible from this repository, so it cannot be quoted silently either.
   */
  supersededWorkload: boolean;
}

export interface VerificationEvidence {
  runtime: RuntimeInfo;
  /** The one local image the live checks ran against (dimensions/provenance only). */
  image?: ImageInfo;
  vision?: LiveVisionEvidence;
  /** Every distinct live vision run this session (browser+backend), for the matrix. */
  liveVisionRuns?: LiveVisionCell[];
  ocr?: LiveOcrEvidence;
  screenState?: LiveScreenStateEvidence;
  roi?: LiveRoiEvidence;
  face?: LiveFaceEvidence;
  /** The live ViT page-type run (most recent). */
  pageTypeVit?: LiveVitEvidence;
  /** Every distinct live ViT run this session (browser+backend), for the matrix. */
  liveVitRuns?: LiveVitCell[];
  liveResource?: LiveResourceEvidence;
  /** Consolidated on-disk artifacts (from verification-manifest.json). */
  artifacts?: {
    contextEval?: ArtifactRef<ContextEvalArtifact>;
    ocrEval?: ArtifactRef<OcrEvalArtifact>;
    sweep?: ArtifactRef<SweepArtifact>;
    nodeBench?: ArtifactRef<NodeBenchArtifact>;
    /**
     * EVERY node-*.json bench, i.e. the model-size sweep: one entry per (model,
     * dtype) candidate measured on the same machine and image. The PS asks for
     * size/heap/CPU "for every candidate" and for the arithmetic on whether a
     * smaller model wins overall, so R6/R7 read the whole list, not just the
     * primary.
     */
    nodeBenches?: Array<ArtifactRef<NodeBenchArtifact>>;
    /** heuristic vs ViT vs fused on the dev corpus, incl. the OCR-blind rows. */
    vitEval?: ArtifactRef<VitAblationArtifact>;
    /** Adversarial-synthetic generalization run (still self-authored). */
    stressEval?: ArtifactRef<GeneralizationArtifact>;
    /** Third-party-captured pages, when a holdout run exists. */
    holdoutEval?: ArtifactRef<GeneralizationArtifact>;
    /** Measured ROI cost/benefit per stage — the only source for R5's status. */
    roiBench?: ArtifactRef<RoiBenchArtifact>;
    /** Saved per-cell browser captures (one file per browser+backend), if any. */
    browserBenches?: Array<ArtifactRef<BrowserCellArtifact>>;
    /**
     * Inventory of every image the repo has ever committed — the only source for
     * R12's status. Absent means the audit did not run, which is a PARTIAL, not
     * a pass.
     */
    imageAudit?: ImageAudit;
  };
  /** Test/typecheck outcomes, each tagged with how it was observed. */
  checks?: {
    unitTests?: CheckOutcome;
    integration?: CheckOutcome;
    typecheck?: CheckOutcome;
  };
}

export interface CheckOutcome {
  status: "pass" | "fail" | "unknown";
  detail?: string;
  provenance: Provenance;
}

// ---------------------------------------------------------------------------
// Detection serialization (Tool 1 core)
// ---------------------------------------------------------------------------

export interface DetectionRow {
  index: number;
  type: VisionDetectionType;
  source: DetectionSource;
  confidence: number;
  bbox: BBox;
  bboxLabel: string;
  /** Recognized text (local display only). null when the detection has none. */
  text: string | null;
  spanCount: number;
}

export interface DetectionSummary {
  total: number;
  rows: DetectionRow[];
  countsByType: Record<string, number>;
  countsBySource: Record<string, number>;
  withText: number;
  withSpans: number;
  confidence: { mean: number; min: number; max: number } | null;
}

const round2 = (n: number): number => Math.round(n * 100) / 100;
/** 4dp for 0..1 scores: 2dp turns a real 0.9969 into a flat, overclaiming "1". */
const round4 = (n: number): number => Math.round(n * 10000) / 10000;

function bboxLabel(b: BBox): string {
  return `x=${Math.round(b[0])} y=${Math.round(b[1])} w=${Math.round(
    b[2]
  )} h=${Math.round(b[3])}`;
}

/**
 * Turn the FINAL merged VisionDetection[] (exactly what perceive() returns and
 * Role 5 receives) into display rows + aggregate counts. Pure — no truncation of
 * the underlying data; `text` is passed through verbatim for the local table
 * (callers may elide long strings for display only).
 */
export function summarizeDetections(
  detections: VisionDetection[]
): DetectionSummary {
  const rows: DetectionRow[] = [];
  const countsByType: Record<string, number> = {};
  const countsBySource: Record<string, number> = {};
  const confs: number[] = [];
  let withText = 0;
  let withSpans = 0;

  detections.forEach((d, index) => {
    const text = typeof d.text === "string" && d.text.length ? d.text : null;
    const spanCount = Array.isArray(d.spans) ? d.spans.length : 0;
    if (text) withText++;
    if (spanCount > 0) withSpans++;
    countsByType[d.type] = (countsByType[d.type] ?? 0) + 1;
    countsBySource[d.source] = (countsBySource[d.source] ?? 0) + 1;
    if (Number.isFinite(d.confidence)) confs.push(d.confidence);
    rows.push({
      index,
      type: d.type,
      source: d.source,
      confidence: round2(d.confidence),
      bbox: d.bbox,
      bboxLabel: bboxLabel(d.bbox),
      text,
      spanCount,
    });
  });

  const confidence =
    confs.length > 0
      ? {
          mean: round2(confs.reduce((s, v) => s + v, 0) / confs.length),
          min: round2(Math.min(...confs)),
          max: round2(Math.max(...confs)),
        }
      : null;

  return {
    total: detections.length,
    rows,
    countsByType,
    countsBySource,
    withText,
    withSpans,
    confidence,
  };
}

// ---------------------------------------------------------------------------
// Detection schema validation (Tool 1 section I)
// ---------------------------------------------------------------------------

const VALID_TYPES: ReadonlySet<string> = new Set<VisionDetectionType>([
  "face",
  "text",
  "ui_element",
  "sensitive_candidate",
]);
const VALID_SOURCES: ReadonlySet<string> = new Set<DetectionSource>([
  "vision",
  "ocr",
  "fusion",
]);

export interface DetectionValidation {
  total: number;
  /** True iff no structural violations (malformed bbox / bad confidence / bad type / bad source). */
  schemaOk: boolean;
  malformedBBox: number;
  /** Zero-area boxes: structurally valid per geometry.ts, surfaced separately. */
  degenerateBBox: number;
  invalidConfidence: number;
  invalidType: number;
  invalidSource: number;
  issues: Array<{ index: number; problems: string[] }>;
}

/**
 * Validate a VisionDetection[] against the shared interop contract, reusing the
 * production bbox validators (isValidBBox / isDegenerate). Counts, per the spec,
 * malformed bboxes, out-of-range confidences, and invalid type/source values.
 * `schemaOk` is true only when there are zero structural violations. Degenerate
 * (zero-area) boxes are reported but do NOT fail the schema, matching what
 * perception.ts treats as structurally valid. Pure.
 */
export function validateDetections(
  detections: VisionDetection[]
): DetectionValidation {
  let malformedBBox = 0;
  let degenerateBBox = 0;
  let invalidConfidence = 0;
  let invalidType = 0;
  let invalidSource = 0;
  const issues: Array<{ index: number; problems: string[] }> = [];

  detections.forEach((d, index) => {
    const problems: string[] = [];
    if (!isValidBBox(d.bbox)) {
      malformedBBox++;
      problems.push("malformed bbox (not 4 finite numbers / negative extent)");
    } else if (isDegenerate(d.bbox)) {
      degenerateBBox++;
      problems.push("degenerate bbox (zero area)");
    }
    if (
      !(
        typeof d.confidence === "number" &&
        Number.isFinite(d.confidence) &&
        d.confidence >= 0 &&
        d.confidence <= 1
      )
    ) {
      invalidConfidence++;
      problems.push("confidence outside [0,1] or non-finite");
    }
    if (!VALID_TYPES.has(d.type as string)) {
      invalidType++;
      problems.push(`invalid type "${String(d.type)}"`);
    }
    if (!VALID_SOURCES.has(d.source as string)) {
      invalidSource++;
      problems.push(`invalid source "${String(d.source)}"`);
    }
    if (problems.length) issues.push({ index, problems });
  });

  const schemaOk =
    malformedBBox === 0 &&
    invalidConfidence === 0 &&
    invalidType === 0 &&
    invalidSource === 0;

  return {
    total: detections.length,
    schemaOk,
    malformedBBox,
    degenerateBBox,
    invalidConfidence,
    invalidType,
    invalidSource,
    issues,
  };
}

// ---------------------------------------------------------------------------
// Run history (Tool 1 section J) — in-memory only, NEVER persists raw images
// ---------------------------------------------------------------------------

export interface RunHistoryEntry {
  timestamp: string;
  imageName: string | null;
  imageWidth: number | null;
  imageHeight: number | null;
  backend: string | null;
  options: { vision: boolean; ocr: boolean; faces: boolean };
  detectionCount: number;
  totalMs: number;
}

/**
 * Normalize one Tool-1 run into a compact history record. By construction it
 * carries only the image NAME + dimensions (no pixels), the backend, the
 * enabled stages, the detection count and total time. Pure — the timestamp is
 * passed in by the caller.
 */
export function buildRunHistoryEntry(input: {
  timestamp: string;
  imageName?: string | null;
  imageWidth?: number | null;
  imageHeight?: number | null;
  backend?: string | null;
  options: { vision: boolean; ocr: boolean; faces: boolean };
  detectionCount: number;
  totalMs: number;
}): RunHistoryEntry {
  return {
    timestamp: input.timestamp,
    imageName: input.imageName ?? null,
    imageWidth: input.imageWidth ?? null,
    imageHeight: input.imageHeight ?? null,
    backend: input.backend ?? null,
    options: {
      vision: !!input.options.vision,
      ocr: !!input.options.ocr,
      faces: !!input.options.faces,
    },
    detectionCount: input.detectionCount,
    totalMs: Math.round(input.totalMs * 100) / 100,
  };
}

// ---------------------------------------------------------------------------
// Sweep knee (Tool 2 section H)
// ---------------------------------------------------------------------------

/**
 * The "knee": the smallest resolution scale whose metric-1 score reaches (within
 * a small tolerance) the best score in the sweep — i.e. the cheapest resolution
 * that is still as accurate as the best. Returns null for an empty sweep. Pure.
 */
export function computeKnee(
  points: SweepPoint[],
  tolerance = 0.005
): SweepPoint | null {
  const valid = points.filter((p) => Number.isFinite(p.metric1Score));
  if (valid.length === 0) return null;
  const best = Math.max(...valid.map((p) => p.metric1Score));
  const threshold = best - tolerance;
  const atOrAbove = valid.filter((p) => p.metric1Score >= threshold);
  return atOrAbove.reduce((lo, p) => (p.scale < lo.scale ? p : lo), atOrAbove[0]);
}

// ---------------------------------------------------------------------------
// Runtime detection (pure; the HTML passes navigator.userAgent + !!navigator.gpu)
// ---------------------------------------------------------------------------

/**
 * Which browser is this, for matrix purposes.
 *
 * `chromium-embedded` is separated from `chrome` on purpose. An Electron shell
 * or Android WebView reports `Chrome/<version>` in its UA and runs the same
 * Blink + Dawn stack, so a naive check calls it Chrome — and the matrix would
 * then claim a Chrome cell that nobody ever opened Chrome for. The measurement
 * is real and worth reporting; the label "Chrome" is not ours to hand out.
 * `deriveBrowserMatrix` downgrades these runs to PARTIAL rather than dropping
 * them, so the evidence survives without the overclaim.
 */
export function detectBrowser(userAgent: string): string {
  const ua = userAgent || "";
  // Embedded Chromium first: its UA also contains Chrome/ (and often Safari/).
  if (/Electron\//.test(ua) || /\bwv\b/.test(ua)) return "chromium-embedded";
  if (/Edg\//.test(ua)) return "edge";
  if (/Firefox\//.test(ua)) return "firefox";
  if (/Chrome\//.test(ua)) return "chrome";
  if (/Safari\//.test(ua)) return "safari";
  return "unknown";
}

/** Embedded-Chromium runtimes map onto the Chrome row, but never as PASS. */
const EMBEDDED_CHROMIUM = "chromium-embedded";

/**
 * transformers.js reports the WASM execution provider as "cpu" in some builds
 * and "wasm" in others. They are the same provider, and the matrix has one WASM
 * cell, so both normalize to "wasm". Anything else passes through unchanged so
 * an unexpected provider can never be silently folded into a cell it did not
 * run on.
 */
const normalizeBackend = (b: unknown): string =>
  b === "cpu" ? "wasm" : String(b ?? "");

/** Milliseconds for human display: `performance.now()` deltas are floats. */
const ms = (v: unknown): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(1) : "?";

/**
 * A saved per-cell browser capture, parsed and validated.
 *
 * `embedded` is kept as a flag rather than filtered out here so callers must
 * decide explicitly what to do with it. Every consumer in this file treats it
 * the same way: it can support a PARTIAL, and it can never prove a cell.
 */
export interface SavedBrowserCell {
  /** "chrome" | "firefox" | "chromium-embedded". */
  browser: string;
  /** "webgpu" | "wasm" (a "cpu" provider is normalized to "wasm"). */
  backend: string;
  embedded: boolean;
  path: string;
  data: BrowserCellArtifact;
}

/**
 * Parse `artifacts.browserBenches` into typed cells, dropping anything whose
 * runtime/backend is not one this matrix knows how to place. Pure; the single
 * reader of the saved-cell shape, so every requirement row that consumes browser
 * artifacts agrees on what counts as one.
 */
export function readSavedBrowserCells(
  ev: VerificationEvidence
): SavedBrowserCell[] {
  const out: SavedBrowserCell[] = [];
  for (const ref of ev.artifacts?.browserBenches ?? []) {
    if (!ref?.exists || !ref.data) continue;
    const d = ref.data;
    const browser = String(d.runtime ?? "").toLowerCase();
    const backend = normalizeBackend(String(d.backend ?? "").toLowerCase());
    const knownBrowser =
      browser === "chrome" || browser === "firefox" || browser === EMBEDDED_CHROMIUM;
    if (!knownBrowser) continue;
    if (backend !== "webgpu" && backend !== "wasm") continue;
    out.push({
      browser,
      backend,
      embedded: browser === EMBEDDED_CHROMIUM,
      path: ref.path,
      data: d,
    });
  }
  return out;
}

/** Human summary of which model graphs a saved cell actually measured. */
function cellModelsMeasured(cell: SavedBrowserCell): string[] {
  const measured: string[] = [];
  const det = cell.data.detector;
  const vit = cell.data.vit;
  if (det?.model) {
    measured.push(`detector ${det.model}, warm median ${ms(det.warmMedianMs)}ms`);
  }
  if (vit?.model) {
    measured.push(
      `ViT ${vit.model}${vit.dtype ? ` ${vit.dtype}` : ""}, warm median ${ms(
        vit.warmMedianMs
      )}ms`
    );
  }
  // A latency without its workload is as underspecified as a latency without its
  // backend, and this file's timings can come from any image the operator loaded.
  if (measured.length) measured.push(`on ${describeWorkload(cell.data.image)}`);
  return measured;
}

/** True when the cell measured at least one real ONNX graph. */
function cellRanAModel(cell: SavedBrowserCell): boolean {
  return !!cell.data.detector?.model || !!cell.data.vit?.model;
}

/**
 * The SLOWEST warm median in a cell, or null if it measured nothing.
 *
 * Max rather than min on purpose: a 74 ms ViT and a 908 ms detector from the same
 * capture are both "the model running in this browser", so a "warm under 2 s"
 * claim has to hold for the slower of them. Taking the min would let a cheap
 * classifier hide an expensive detector from the same run.
 */
function cellWarmMaxMs(cell: SavedBrowserCell): number | null {
  const xs = [cell.data.detector?.warmMedianMs, cell.data.vit?.warmMedianMs].filter(
    (v): v is number => typeof v === "number" && Number.isFinite(v)
  );
  return xs.length ? Math.max(...xs) : null;
}

// ---------------------------------------------------------------------------
// Browser matrix (Tool 2 section G) — Chrome/Firefox × WebGPU/WASM
// ---------------------------------------------------------------------------

const MATRIX_TARGETS: Array<{ browser: string; backend: string }> = [
  { browser: "chrome", backend: "webgpu" },
  { browser: "chrome", backend: "wasm" },
  { browser: "firefox", backend: "webgpu" },
  { browser: "firefox", backend: "wasm" },
];

/**
 * Build the 2×2 browser/backend matrix. A cell is PASS ONLY when there is a live
 * measurement for THAT EXACT browser+backend in this session, or a saved browser
 * bench artifact for it. Chrome evidence never fills a Firefox cell; a resolved
 * WebGPU backend fills only the WebGPU cell, never WASM (and vice-versa). Every
 * unproven cell is NOT_VERIFIED with provenance "manual-pending". Pure.
 *
 * Either local model counts as evidence for a cell: the object detector (DETR)
 * or the ViT page-type classifier. Both are real ONNX graphs on the same
 * execution provider, so either one executing proves that provider works in that
 * browser. The `detail` string always names which model was measured, so a
 * reader can tell a DETR-proven cell from a ViT-proven one; the matrix stays
 * exactly these four cells and never infers one from another.
 */
export function deriveBrowserMatrix(
  ev: VerificationEvidence
): BrowserMatrixRow[] {
  // Collect (browser, backend) pairs we have real evidence for.
  //
  // `kind` exists so one physical run cannot be counted twice: the latest run
  // lives in `ev.vision` / `ev.pageTypeVit` AND in the accumulated `live*Runs`
  // array. The richer latest-run entry is pushed first and duplicates of the
  // same (kind, browser, backend) are dropped, so a cell proved by both models
  // still names both, while the same model is never listed twice.
  const live: Array<{
    browser: string;
    backend: string;
    kind: "detector" | "vit";
    detail: string;
    /**
     * The input THIS run measured. Per-entry, because the picker can change
     * between two runs in one session — a session-scoped image would label the
     * second cell with the first cell's workload, which is the same mistake as
     * letting Chrome fill a Firefox cell.
     */
    image?: CellImageInfo | null;
  }> = [];

  /** Session-wide picker state, for the latest-run entries that carry no per-run copy. */
  const sessionImage: CellImageInfo | null = ev.image
    ? { source: ev.image.source, name: ev.image.name, width: ev.image.width, height: ev.image.height }
    : null;

  if (ev.vision?.ran && ev.vision.backend && ev.runtime?.browser) {
    const backend = normalizeBackend(ev.vision.backend);
    if (backend === "webgpu" || backend === "wasm") {
      live.push({
        browser: ev.runtime.browser,
        backend,
        kind: "detector",
        image: sessionImage,
        detail: `live detector (${
          ev.vision.model ?? "object model"
        }): warm median ${ms(ev.vision.warm?.medianMs)}ms, ${
          ev.vision.detectionCount ?? 0
        } detections${ev.vision.ranAt ? ` @ ${ev.vision.ranAt}` : ""}`,
      });
    }
  }
  // Accumulated live runs: lets one session prove several cells (e.g. Chrome
  // WebGPU AND Chrome WASM) without the latest run erasing the earlier one.
  // Each is still a real per-cell measurement — no cross-cell inference.
  for (const run of ev.liveVisionRuns ?? []) {
    const backend = normalizeBackend(run.backend);
    if ((backend === "webgpu" || backend === "wasm") && run.browser) {
      live.push({
        browser: run.browser,
        backend,
        kind: "detector",
        image: run.image ?? null,
        detail: `live detector (${
          run.model ?? "object model"
        }): warm median ${ms(run.medianMs)}ms, ${
          run.detectionCount ?? 0
        } detections${run.ranAt ? ` @ ${run.ranAt}` : ""}`,
      });
    }
  }
  // Live ViT page-type runs. This is the model metric 1 actually depends on, so
  // a cell it proved is at least as meaningful as a DETR-proved one.
  if (ev.pageTypeVit?.ran && ev.pageTypeVit.backend && ev.runtime?.browser) {
    const backend = normalizeBackend(ev.pageTypeVit.backend);
    if (backend === "webgpu" || backend === "wasm") {
      live.push({
        browser: ev.runtime.browser,
        backend,
        kind: "vit",
        image: sessionImage,
        detail: `live ViT (${ev.pageTypeVit.model ?? "page-type model"}${
          ev.pageTypeVit.dtype ? ` ${ev.pageTypeVit.dtype}` : ""
        }): warm median ${ms(ev.pageTypeVit.warm?.medianMs)}ms, pageType ${
          ev.pageTypeVit.pageType ?? "abstained"
        }${ev.pageTypeVit.ranAt ? ` @ ${ev.pageTypeVit.ranAt}` : ""}`,
      });
    }
  }
  for (const run of ev.liveVitRuns ?? []) {
    const backend = normalizeBackend(run.backend);
    if ((backend === "webgpu" || backend === "wasm") && run.browser) {
      live.push({
        browser: run.browser,
        backend,
        kind: "vit",
        image: run.image ?? null,
        detail: `live ViT (${run.model ?? "page-type model"}${
          run.dtype ? ` ${run.dtype}` : ""
        }): warm median ${ms(run.medianMs)}ms, pageType ${
          run.pageType ?? "abstained"
        }${run.ranAt ? ` @ ${run.ranAt}` : ""}`,
      });
    }
  }

  // Saved per-cell captures. Parsed by the shared reader so R1/R4/R7/R9/R13 and
  // this matrix cannot disagree about what counts as a cell artifact.
  const artifactPairs = readSavedBrowserCells(ev).map((cell) => {
    // Name what the artifact actually measured when it says so (our own saved
    // cells do; a third-party browser-bench.json may not). A path alone is a
    // weak claim — the reader cannot tell which graph ran.
    const measured = cellModelsMeasured(cell);
    return {
      browser: cell.browser,
      backend: cell.backend,
      image: cell.data.image ?? null,
      detail: measured.length
        ? `artifact: ${cell.path} (${measured.join("; ")})`
        : `artifact: ${cell.path}`,
    };
  });

  /**
   * The workload fields for a row, from whichever images its measurements name.
   *
   * A cell proved by two runs on two different inputs is reported as such rather
   * than adopting the first one's label — the mixed case is exactly what makes a
   * WebGPU-vs-WASM ratio drawn from that cell meaningless, and it has to be
   * visible for a reader to know not to draw it.
   */
  const workloadOf = (
    images: Array<CellImageInfo | null | undefined>
  ): { workload: string; supersededWorkload: boolean } => {
    const known = images.filter((i): i is CellImageInfo => !!i && !!i.source);
    if (!known.length) return { workload: "not recorded", supersededWorkload: false };
    const labels = [...new Set(known.map((i) => workloadLabel(i)))];
    const superseded = known.some((i) => isSupersededFixture(i));
    return {
      workload: labels.length === 1 ? labels[0] : `MIXED INPUTS — ${labels.join(" | ")}`,
      supersededWorkload: superseded,
    };
  };

  return MATRIX_TARGETS.map((cell) => {
    // Every live measurement for this cell, one entry per model — a cell proved
    // by both models should say so rather than silently reporting one of them.
    //
    // Dedupe on `kind`, NOT on the `detail` text: the same physical run reaches
    // this array twice (once as the latest run, once from the accumulator) with
    // two different strings, so text-equality dedupe would print it twice and
    // read like two independent measurements. First writer wins, and the richer
    // latest-run entry is pushed first, so the dtype-bearing string survives.
    const pick = (browser: string): Array<{ detail: string; image?: CellImageInfo | null }> => {
      const seen = new Set<string>();
      const out: Array<{ detail: string; image?: CellImageInfo | null }> = [];
      for (const l of live) {
        if (l.browser !== browser || l.backend !== cell.backend) continue;
        if (seen.has(l.kind)) continue;
        seen.add(l.kind);
        out.push({ detail: l.detail, image: l.image });
      }
      return out;
    };
    const details = pick(cell.browser);
    if (details.length) {
      return {
        ...cell,
        status: "PASS" as ReqStatus,
        provenance: "live-session" as Provenance,
        detail: details.map((d) => d.detail).join("; "),
        ...workloadOf(details.map((d) => d.image)),
      };
    }
    const artHit = artifactPairs.find(
      (a) => a.browser === cell.browser && a.backend === cell.backend
    );
    if (artHit) {
      return {
        ...cell,
        status: "PASS" as ReqStatus,
        provenance: "artifact" as Provenance,
        detail: artHit.detail,
        ...workloadOf([artHit.image]),
      };
    }
    // Embedded Chromium (Electron shell, WebView): the model really did execute
    // on this execution provider in a Blink engine, which is worth reporting —
    // but it is not Chrome, so it caps at PARTIAL and the cell stays unproven.
    // Only the Chrome row can receive it; Firefox has no embedded analogue here.
    if (cell.browser === "chrome") {
      const embedded = pick(EMBEDDED_CHROMIUM);
      const embeddedArt = artifactPairs.find(
        (a) => a.browser === EMBEDDED_CHROMIUM && a.backend === cell.backend
      );
      const what = embedded.length
        ? embedded.map((d) => d.detail).join("; ")
        : embeddedArt
          ? embeddedArt.detail
          : null;
      if (what) {
        return {
          ...cell,
          status: "PARTIAL" as ReqStatus,
          provenance: (embedded.length ? "live-session" : "artifact") as Provenance,
          detail:
            `ran in embedded Chromium (Electron/WebView), NOT Chrome itself — ` +
            `${what}. Same Blink+Dawn stack, so the ${cell.backend} path ` +
            `executed, but this cell needs a run in Chrome to PASS.`,
          ...workloadOf(
            embedded.length ? embedded.map((d) => d.image) : [embeddedArt?.image]
          ),
        };
      }
    }
    return {
      ...cell,
      status: "NOT_VERIFIED" as ReqStatus,
      provenance: "manual-pending" as Provenance,
      detail: "no live run or saved artifact for this browser+backend",
      // Nothing measured, so there is no workload to name — "not recorded" here
      // means "no measurement", not "a measurement that forgot its input".
      workload: "not measured",
      supersededWorkload: false,
    };
  });
}

// ---------------------------------------------------------------------------
// Model-size sweep (the candidate table R6/R7 read)
// ---------------------------------------------------------------------------

/** One measured (model, dtype) candidate from a node-*.json bench. */
export interface ModelCandidate {
  model: string;
  dtype: string;
  sizeMB: number | null;
  warmMedianMs: number | null;
  peakHeapMB: number | null;
  cpuPercent: number | null;
  gpuMemMB: number | null;
  detectionCountAvg: number | null;
  /**
   * [w, h] of the image this candidate was measured on. Present so the
   * side-by-side table can refuse to compare rows measured on different inputs:
   * putting four candidates in one table and dividing their latencies is a claim
   * that the workload was held constant, and until this field existed there was
   * no way to check it. A stale row survived a fixture swap exactly this way.
   */
  resolution: [number, number] | null;
  /**
   * Highest-confidence detection seen during the run. Lets prose about *what*
   * each detector finds be generated from disk instead of typed by hand once and
   * silently invalidated. `bbox` is absent for non-default images by policy.
   */
  topDetection: TopDetection | null;
  path: string;
}

/**
 * Every measured model candidate, smallest first.
 *
 * The PS asks for size/heap/CPU/GPU "for every candidate" and for the arithmetic
 * on whether a smaller model wins overall. That arithmetic needs the candidates
 * side by side on one machine and one image, which is exactly what the
 * node-*.json family is: same runner, same screenshot, one file per (model,
 * dtype). Pure — the caller supplies the refs.
 */
export function readModelCandidates(ev: VerificationEvidence): ModelCandidate[] {
  const seen = new Set<string>();
  const out: ModelCandidate[] = [];
  for (const ref of ev.artifacts?.nodeBenches ?? []) {
    if (!ref?.exists || !ref.data?.model) continue;
    const d = ref.data;
    const dtype = d.dtype ?? "?";
    const key = `${d.model}/${dtype}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const num = (v: unknown): number | null =>
      typeof v === "number" && Number.isFinite(v) ? v : null;
    out.push({
      model: d.model,
      dtype,
      sizeMB: num(d.modelSizeMB),
      warmMedianMs: num(d.warm?.medianMs),
      peakHeapMB: num(d.resource?.peakHeapMB),
      cpuPercent: num(d.resource?.cpuPercent),
      gpuMemMB: num(d.resource?.gpuMemMB),
      detectionCountAvg: num(d.detectionCountAvg),
      resolution: readResolution(d.resolution),
      topDetection: readTopDetection(d.topDetection),
      path: ref.path,
    });
  }
  return out.sort((a, b) => (a.sizeMB ?? Infinity) - (b.sizeMB ?? Infinity));
}

/** `[w, h]` if both are finite positive numbers, else null. Never partial. */
function readResolution(v: unknown): [number, number] | null {
  if (!Array.isArray(v) || v.length < 2) return null;
  const [w, h] = v;
  if (typeof w !== "number" || typeof h !== "number") return null;
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return null;
  return [w, h];
}

/**
 * Narrow a `topDetection` off disk. `bbox` is only accepted when it is a valid
 * non-degenerate box, so a malformed artifact reads as "no box recorded" rather
 * than rendering `[NaN, …]` into a document.
 */
function readTopDetection(v: unknown): TopDetection | null {
  if (!v || typeof v !== "object") return null;
  const d = v as Record<string, unknown>;
  if (typeof d.type !== "string" || typeof d.confidence !== "number") return null;
  if (!Number.isFinite(d.confidence)) return null;
  const out: TopDetection = { type: d.type, confidence: d.confidence };
  const box = d.bbox;
  if (isValidBBox(box) && !isDegenerate(box)) {
    out.bbox = [box[0], box[1], box[2], box[3]];
  }
  if (typeof d.bboxOmitted === "string") out.bboxOmitted = d.bboxOmitted;
  return out;
}

/**
 * The resolutions the candidate table is mixing. One entry = every row measured
 * the same workload, which is what licenses comparing them; more than one = the
 * table is comparing rows measured on different inputs and must say so.
 */
export function candidateResolutions(cands: ModelCandidate[]): string[] {
  const seen = new Set<string>();
  for (const c of cands) {
    if (c.resolution) seen.add(`${c.resolution[0]}×${c.resolution[1]}`);
  }
  return [...seen].sort();
}

/** One candidate's single strongest detection, with its share of the frame. */
export interface DetectorFinding {
  /** Short model name, e.g. `detr-resnet-50`. */
  model: string;
  dtype: string;
  /** Post-label-map type, e.g. `sensitive_candidate`. */
  type: string;
  confidence: number;
  bbox: [number, number, number, number] | null;
  bboxOmitted: string | null;
  /** Box area as a percentage of the frame; null when box or resolution is absent. */
  framePercent: number | null;
}

/**
 * What each detector candidate actually FINDS, straight off disk.
 *
 * This exists because the answer changed. The previous fixture produced a
 * whole-frame `cell phone`, that sentence was typed by hand into
 * docs/vision/model-selection.md, and swapping the fixture made it false without
 * making anything fail. Deriving it from `topDetection` means the claim moves when
 * the artifacts move.
 */
export function detectorFindings(cands: ModelCandidate[]): DetectorFinding[] {
  const out: DetectorFinding[] = [];
  for (const c of cands) {
    const t = c.topDetection;
    if (!t) continue;
    const px = c.resolution ? c.resolution[0] * c.resolution[1] : null;
    const boxArea = t.bbox ? t.bbox[2] * t.bbox[3] : null;
    out.push({
      model: c.model.split("/").pop() ?? c.model,
      dtype: c.dtype,
      type: t.type,
      confidence: t.confidence,
      bbox: t.bbox ?? null,
      bboxOmitted: t.bboxOmitted ?? null,
      framePercent:
        px !== null && boxArea !== null && px > 0
          ? Math.round((boxArea / px) * 1000) / 10
          : null,
    });
  }
  return out;
}

/**
 * One sentence on whether the candidates agree. Agreement across a wide size
 * range is the interesting result; disagreement would be, too. Returns null when
 * no artifact recorded a top detection, so the caller can omit the claim rather
 * than print an empty one.
 */
export function detectorAgreement(findings: DetectorFinding[]): string | null {
  if (!findings.length) return null;
  const types = [...new Set(findings.map((f) => f.type))].sort();
  const confs = findings.map((f) => f.confidence);
  const shares = findings
    .map((f) => f.framePercent)
    .filter((v): v is number => v !== null);
  const confRange =
    confs.length > 1
      ? `${round4(Math.min(...confs))}–${round4(Math.max(...confs))}`
      : `${round4(confs[0])}`;
  const shareClause = shares.length
    ? ` Each box covers ${
        shares.length > 1 && Math.min(...shares) !== Math.max(...shares)
          ? `${Math.min(...shares)}–${Math.max(...shares)}%`
          : `${shares[0]}%`
      } of the frame.`
    : ``;
  if (types.length === 1) {
    return (
      `All ${findings.length} candidates report the same top-detection type ` +
      `\`${types[0]}\` at ${confRange} confidence.${shareClause}`
    );
  }
  return (
    `The ${findings.length} candidates DISAGREE on the top-detection type ` +
    `(${types.map((t) => `\`${t}\``).join(", ")}) at ${confRange} confidence.${shareClause}`
  );
}

/** `model dtype — 9.2MB, warm 1219.4ms, peak heap 44.7MB, CPU 478.1%, 0 det/frame`. */
export function formatModelCandidate(c: ModelCandidate): string {
  return (
    `${c.model} ${c.dtype} — ${c.sizeMB ?? "?"}MB, warm ${ms(c.warmMedianMs)}ms, ` +
    `peak heap ${c.peakHeapMB ?? "?"}MB, CPU ${c.cpuPercent ?? "?"}%, ` +
    `GPU ${c.gpuMemMB ?? "n/a"}, ${c.detectionCountAvg ?? "?"} det/frame`
  );
}

/**
 * `ocr-eval.json` per-page rows → committable per-page scores.
 *
 * The eval writes `{image, prf: {precision, recall, f1}, cer}`; this flattens it
 * and drops everything else. Nothing here carries recognized or expected text —
 * only the image filename and its scores — which is what makes the README's OCR
 * table generatable at all.
 */
export function summarizeOcrPages(pages: unknown): OcrPageScore[] | undefined {
  if (!Array.isArray(pages)) return undefined;
  const rows = pages
    .map((raw: any): OcrPageScore | null => {
      const image = raw?.image ?? raw?.id;
      if (typeof image !== "string") return null;
      const prf = raw?.prf ?? raw;
      const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
      return {
        image,
        f1: num(prf?.f1),
        recall: num(prf?.recall),
        precision: num(prf?.precision),
        cer: num(raw?.cer),
      };
    })
    .filter((r): r is OcrPageScore => r !== null);
  return rows.length ? rows : undefined;
}

/**
 * Reduce a per-page eval array to the two similarity margins that bracket the
 * abstain floor: the tightest correct non-abstaining call and the highest
 * similarity the gate withdrew from. `DEFAULT_VIT_MIN_SIMILARITY` has to sit
 * between them, so this pair is the whole calibration argument — and quoting it
 * from memory is how the docs once named the wrong page *and* the wrong value.
 *
 * Two page shapes exist on disk and both are read here: `vit-ablation.json` nests
 * the classifier result under `vit` with a `correct` flag, while
 * `stress-eval.json` / `holdout-eval.json` flatten it into `vit*` fields with no
 * flag, where correctness is `vitRawPageType === expected`. The **raw** answer is
 * used on purpose: the gated answer inherits the heuristic's `unknown` when the
 * model abstains, so scoring against it would let an abstention launder itself
 * into a "correct call" and pull the tightest-margin number down to nonsense.
 *
 * Numbers and image filenames only — never the expected label, which stays in the
 * corpus (see `normalizeVitEval` in collect-evidence.ts for why).
 */
export function summarizeSimilarity(pages: unknown): SimilarityMargins | undefined {
  if (!Array.isArray(pages)) return undefined;
  const rows = pages
    .map((raw: any) => {
      const nested = raw?.vit && typeof raw.vit === "object" ? raw.vit : null;
      const similarity = nested ? nested.topSimilarity : raw?.vitTopSimilarity;
      if (typeof similarity !== "number" || !Number.isFinite(similarity)) return null;
      return {
        image: String(raw?.image ?? raw?.id ?? "?"),
        similarity,
        abstained: Boolean(nested ? nested.abstained : raw?.vitAbstained),
        correct: nested
          ? Boolean(nested.correct)
          : raw?.vitRawPageType !== undefined && raw.vitRawPageType === raw?.expected,
      };
    })
    .filter((r): r is { image: string; similarity: number; abstained: boolean; correct: boolean } =>
      r !== null
    );

  if (!rows.length) return undefined;

  const passed = rows.filter((r) => !r.abstained && r.correct);
  const withdrawn = rows.filter((r) => r.abstained);
  const tightest = passed.length
    ? passed.reduce((a, b) => (b.similarity < a.similarity ? b : a))
    : null;
  const highest = withdrawn.length
    ? withdrawn.reduce((a, b) => (b.similarity > a.similarity ? b : a))
    : null;

  return {
    scored: rows.length,
    tightestCorrect: tightest?.similarity,
    tightestCorrectPage: tightest?.image,
    highestAbstained: highest?.similarity,
    highestAbstainedPage: highest?.image,
  };
}

/**
 * The one paragraph the size sweep exists to produce: does paying for more bytes
 * buy anything? Returns null when fewer than two candidates were measured — a
 * one-row "sweep" is a baseline, and calling it a sweep would be the overclaim.
 *
 * Deliberately does NOT report a single "latency span" alongside the size span.
 * On the measured table the largest candidate is the FASTEST one, so a bare
 * `large/small` ratio comes out below 1 and reads like a slowdown. Size order and
 * latency order are different orders; conflating them is the exact error this
 * sentence exists to prevent. Instead: the size span, the direction of the
 * size↔latency relationship stated in words, the fastest and slowest candidates
 * by name, and the fp32-vs-q8 comparison taken WITHIN each architecture — the
 * only place where "smaller" is a controlled change rather than a different net.
 */
export function modelSweepFinding(cands: ModelCandidate[]): string | null {
  const sized = cands.filter((c) => c.sizeMB !== null && c.warmMedianMs !== null);
  if (sized.length < 2) return null;
  const name = (c: ModelCandidate) => `${c.model.split("/").pop() ?? c.model} ${c.dtype}`;

  const small = sized[0];
  const large = sized[sized.length - 1];
  const sizeX = round2(large.sizeMB! / small.sizeMB!);
  const ratio = large.warmMedianMs! / small.warmMedianMs!;
  const direction =
    ratio < 1
      ? `the LARGEST candidate is ${round2(1 / ratio)}x FASTER than the smallest`
      : `the largest candidate is ${round2(ratio)}x slower than the smallest`;

  const byLatency = [...sized].sort((a, b) => a.warmMedianMs! - b.warmMedianMs!);
  const fastest = byLatency[0];
  const slowest = byLatency[byLatency.length - 1];
  const latX = round2(slowest.warmMedianMs! / fastest.warmMedianMs!);

  // Quantisation, per architecture. Comparing a q8 net against a different
  // architecture's fp32 net measures the architecture, not the quantisation.
  const quant: string[] = [];
  for (const c of sized) {
    if (c.dtype !== "q8") continue;
    const fp = sized.find((o) => o.model === c.model && o.dtype === "fp32");
    if (!fp) continue;
    const r = c.warmMedianMs! / fp.warmMedianMs!;
    quant.push(
      `${c.model.split("/").pop() ?? c.model} q8 is ${round2(r < 1 ? 1 / r : r)}x ${
        r < 1 ? "faster" : "SLOWER"
      } than fp32 (${ms(c.warmMedianMs)}ms vs ${ms(fp.warmMedianMs)}ms) at ${round2(
        fp.sizeMB! / c.sizeMB!
      )}x less size`
    );
  }

  const heaps = cands.map((c) => c.peakHeapMB).filter((v): v is number => v !== null);
  const heapRange = heaps.length
    ? `${Math.min(...heaps)}–${Math.max(...heaps)}MB`
    : "not sampled";

  // Every ratio below divides two latencies, which is a claim that the input was
  // held constant. Now that the artifacts record their resolution, say which of
  // the three cases this table is in instead of assuming the good one. A stale
  // row measured on a replaced fixture sat in this table undetected once.
  const resolutions = candidateResolutions(cands);
  const workload =
    resolutions.length === 1
      ? `All ${sized.length} rows were measured on the same ${resolutions[0]} input.`
      : resolutions.length === 0
        ? `The artifacts record no input resolution, so every ratio below rests on the unchecked assumption that one workload was held constant.`
        : `WORKLOAD MISMATCH — these rows were measured on ${resolutions.length} different inputs (${resolutions.join(
            ", "
          )}), so the ratios below compare models AND images at once. Re-run \`npm run bench:node\` for every candidate on the current fixture before quoting them.`;

  return [
    workload,
    `Size spans ${sizeX}x (${small.sizeMB}MB ${name(small)} → ${large.sizeMB}MB ${name(
      large
    )}) and warm latency does not follow it: ${direction} (${ms(
      large.warmMedianMs
    )}ms vs ${ms(small.warmMedianMs)}ms).`,
    `Fastest overall ${name(fastest)} at ${ms(fastest.warmMedianMs)}ms, slowest ${name(
      slowest
    )} at ${ms(slowest.warmMedianMs)}ms — a ${latX}x latency spread across that ${sizeX}x size spread.`,
    `Peak heap stays in ${heapRange}.`,
    quant.length ? `Same architecture, fp32 vs q8: ${quant.join("; ")}.` : "",
    `So on the CPU execution provider bytes-on-disk are not the latency driver: quantisation buys download size, not speed, and architecture beats size.`,
    `The metric-1 corpus is OCR+ViT-carried (see R3/R14), so the detector choice is a metric-4 decision on this corpus rather than a metric-1 one.`,
  ]
    .filter(Boolean)
    .join(" ");
}

// ---------------------------------------------------------------------------
// Saving live cells to disk (the inverse of readSavedBrowserCells)
// ---------------------------------------------------------------------------

/** One file the dashboard offers for download: `browser-<browser>-<backend>.json`. */
export interface CellArtifactFile {
  file: string;
  data: BrowserCellArtifact;
}

/**
 * The in-repo default benchmark input, as it exists on disk RIGHT NOW.
 *
 * Recorded here so a saved cell can be checked against it: a cell that names a
 * different default fixture was measured on an image the repository no longer
 * contains, which makes its latency unreproducible even though the run itself
 * was real. `isSupersededFixture` is that check, and `describeWorkload` says so
 * in words rather than leaving the reader to compare dimensions by eye.
 *
 * Keep in sync with `tests/test-image.png` — a synthetic citizen-services
 * dashboard (see R12). If the fixture is replaced, update this and re-capture;
 * the saved cells will announce their own staleness until you do.
 */
export const DEFAULT_FIXTURE = {
  name: "test-image.png",
  width: 1920,
  height: 1080,
} as const;

/** Whether two cells' quoted latencies were measured on the same input. */
export type WorkloadMatch = "same" | "different" | "unrecorded";

/**
 * True when a recorded workload is the DEFAULT fixture — but a previous one.
 *
 * Only ever true for `default-synthetic`: a user-local image is out of the repo
 * by definition, so it is not something the repo can supersede. Name mismatch is
 * checked first (it is the strongest signal), then dimensions, so a cell that
 * recorded only one of the two is still caught.
 */
export function isSupersededFixture(img?: CellImageInfo | null): boolean {
  if (!img || img.source !== "default-synthetic") return false;
  if (typeof img.name === "string" && img.name !== DEFAULT_FIXTURE.name) return true;
  const w = img.width ?? null;
  const h = img.height ?? null;
  if (w === null || h === null) return false;
  return w !== DEFAULT_FIXTURE.width || h !== DEFAULT_FIXTURE.height;
}

/**
 * Comparability of two recorded workloads. Deliberately three-valued: "unrecorded"
 * is NOT "same". Collapsing the two is how a ratio between a 3840×1682 photo and
 * the 1920×1080 default dashboard gets published as a backend speedup.
 */
export function compareWorkloads(
  a?: CellImageInfo | null,
  b?: CellImageInfo | null
): WorkloadMatch {
  if (!a || !b) return "unrecorded";
  if (!a.source || !b.source) return "unrecorded";
  return sameWorkload(a, b) ? "same" : "different";
}

/**
 * Same input? Source and pixel dimensions only. The FILE NAME is deliberately not
 * compared: it is dropped from user-local captures (see `persistableImage`), so
 * requiring it to match would report every pair of real captures as "different".
 */
export function sameWorkload(a: CellImageInfo, b: CellImageInfo): boolean {
  return (
    a.source === b.source &&
    (a.width ?? null) === (b.width ?? null) &&
    (a.height ?? null) === (b.height ?? null)
  );
}

/** Human-readable workload, for evidence strings and generated tables. */
export function describeWorkload(img?: CellImageInfo | null): string {
  if (!img || !img.source) return "input not recorded";
  const dims =
    typeof img.width === "number" && typeof img.height === "number"
      ? `${img.width}×${img.height}`
      : "dimensions not recorded";
  if (img.source === "default-synthetic") {
    const name = img.name ?? DEFAULT_FIXTURE.name;
    // A run on a fixture that has since been replaced is still a real run, so it
    // is not downgraded — but it is no longer reproducible from this repository,
    // and saying "the default fixture" would imply it is.
    if (isSupersededFixture(img)) {
      return (
        `a superseded default fixture (${name}, ${dims}; the current default is ` +
        `${DEFAULT_FIXTURE.name} at ${DEFAULT_FIXTURE.width}×${DEFAULT_FIXTURE.height}, ` +
        `so re-capture to make this number reproducible)`
      );
    }
    return `the default synthetic dashboard (${name}, ${dims})`;
  }
  if (img.source === "user-local") return `user-local image (${dims})`;
  return `no image (${dims})`;
}

/**
 * Compact table-safe workload label, for a column rather than a sentence.
 *
 * `describeWorkload` is a clause meant to be read inside an evidence string; at
 * ~180 characters it is also the first thing a fixed-width table cell throws
 * away. That is not cosmetic: the supersession warning is the whole reason the
 * check exists, and truncating it turns a caveated PASS back into a clean one.
 * So the matrix carries the short form as its own field, and `SUPERSEDED` leads —
 * the flag has to survive even a brutal truncation.
 */
export function workloadLabel(img?: CellImageInfo | null): string {
  if (!img || !img.source) return "not recorded";
  const dims =
    typeof img.width === "number" && typeof img.height === "number"
      ? `${img.width}×${img.height}`
      : "dims?";
  if (img.source === "default-synthetic") {
    const name = img.name ?? DEFAULT_FIXTURE.name;
    return isSupersededFixture(img)
      ? `SUPERSEDED — ${name} ${dims}, current default is ${DEFAULT_FIXTURE.name} ${DEFAULT_FIXTURE.width}×${DEFAULT_FIXTURE.height}`
      : `default fixture ${name} ${dims}`;
  }
  if (img.source === "user-local") return `user-local ${dims}`;
  return `no image`;
}

/**
 * The committable subset of an image record. The file NAME survives only for the
 * in-repo default: a user-local filename is the operator's own text ("scan of my
 * PAN card.png" is the obvious failure), and these files are meant to be commit-
 * table. Source + dimensions carry the whole comparability argument without it.
 */
export function persistableImage(img?: CellImageInfo | null): CellImageInfo | null {
  if (!img || !img.source) return null;
  return {
    source: img.source,
    name: img.source === "default-synthetic" ? (img.name ?? null) : null,
    width: img.width ?? null,
    height: img.height ?? null,
  };
}

/**
 * Turn this session's live runs into one artifact per proven (browser, backend)
 * cell, in exactly the shape `readSavedBrowserCells` parses back.
 *
 * Live cells are the only evidence that any of this runs client-side, and they
 * live in a JS object that dies with the tab. Writing them out is what lets R1,
 * R4, R7, R9, R13 and the 2×2 matrix read the same measurement tomorrow.
 *
 * Deliberately ONE FILE PER CELL, not one combined file: a Chrome capture must
 * never be able to carry a Firefox cell with it, and the filename is the cell.
 *
 * `face` and `roi` are attached because they are the two live measurements that
 * were previously thrown away on reload — but face is attached only to cells
 * belonging to THIS browser, since `ev.face` is session-scoped and pinning it to
 * a foreign runtime would be the exact substitution the matrix forbids. Face
 * BOXES are never written: detector name and count only, because a box on a real
 * photo is a claim about a real person's position in it.
 *
 * Pure: the clock and the user agent are passed in, never read.
 */
export function buildCellArtifacts(
  ev: VerificationEvidence,
  capturedAt: string,
  userAgent: string
): CellArtifactFile[] {
  const cells = new Map<string, BrowserCellArtifact>();
  const at = (browser: string, backend: string): BrowserCellArtifact => {
    const key = `${browser}/${backend}`;
    let cell = cells.get(key);
    if (!cell) {
      cell = {
        kind: "role4-browser-cell",
        note:
          "One (browser, backend) cell, captured live in that browser by benchmarks/verification.html. " +
          "Metrics only: no raw image, no recognized OCR text, no face boxes. Proves this cell and no other.",
        // The field collect-evidence.ts / readSavedBrowserCells read.
        runtime: browser,
        backend,
        provenance: "live-session",
        capturedAt,
        userAgent,
        webgpuPresent: !!ev.runtime?.webgpuPresent,
        detector: null,
        vit: null,
        face: null,
        roi: null,
        // Session-scoped, like face/roi: filled in below for THIS browser's
        // cells only. performance.memory belongs to the tab that sampled it, and
        // R7 reads `resource.exposed` at face value — writing a Chromium heap
        // onto a Firefox cell would manufacture a number Firefox cannot produce.
        resource: null,
      };
      cells.set(key, cell);
    }
    return cell;
  };

  for (const r of ev.liveVisionRuns ?? []) {
    const backend = normalizeBackend(r.backend);
    if (!r.browser || !backend) continue;
    const cell = at(r.browser, backend);
    cell.detector = {
      model: r.model,
      warmMedianMs: r.medianMs,
      detectionCount: r.detectionCount,
      ranAt: r.ranAt,
    };
    // The detector run defines the cell's workload: its warm median is the number
    // the cross-cell WebGPU→WASM ratio divides, so that ratio's comparability has
    // to be readable off this field alone.
    const img = persistableImage(r.image);
    if (img) cell.image = img;
  }
  for (const r of ev.liveVitRuns ?? []) {
    const backend = normalizeBackend(r.backend);
    if (!r.browser || !backend) continue;
    const cell = at(r.browser, backend);
    cell.vit = {
      model: r.model,
      dtype: r.dtype,
      warmMedianMs: r.medianMs,
      // The gate decision, not the argmax: `null` means it abstained.
      pageType: r.pageType ?? null,
      ranAt: r.ranAt,
    };
    if (r.image) {
      const img = persistableImage(r.image);
      if (img) {
        if (!cell.image) cell.image = img;
        else if (!sameWorkload(cell.image, img)) cell.vit.image = img;
      }
    }
  }

  // Session-scoped blocks, written onto this browser's cells only.
  const thisBrowser = ev.runtime?.browser;
  for (const [key, cell] of cells) {
    if (!thisBrowser || !key.startsWith(`${thisBrowser}/`)) continue;
    cell.resource = ev.liveResource ?? null;
    if (ev.face?.attempted) {
      cell.face = {
        attempted: true,
        available: !!ev.face.available,
        detector: ev.face.detector,
        count: ev.face.count,
        // Copied field-by-field rather than spread, so a future geometry field on
        // the live evidence cannot ride along into a file on disk.
        roi: ev.face.roi?.attempted
          ? {
              attempted: true,
              candidateCount: ev.face.roi.candidateCount,
              regionCount: ev.face.roi.regionCount,
              scale: ev.face.roi.scale,
              pixelsProcessed: ev.face.roi.pixelsProcessed,
              framePixels: ev.face.roi.framePixels,
              fullFrameCount: ev.face.roi.fullFrameCount,
              mergedCount: ev.face.roi.mergedCount,
              recovered: ev.face.roi.recovered,
              ms: ev.face.roi.ms,
              skippedReason: ev.face.roi.skippedReason ?? null,
              error: ev.face.roi.error ?? null,
            }
          : null,
        error: ev.face.error ?? null,
      };
    }
    if (ev.roi?.ran) {
      cell.roi = {
        ran: true,
        regionCount: ev.roi.regionCount,
        coverage: ev.roi.coverage,
        savedFraction: ev.roi.savedFraction,
        fullFrame: ev.roi.fullFrame,
        planMs: ev.roi.planMs,
      };
    }
  }

  return [...cells.entries()].map(([key, data]) => ({
    file: `browser-${key.replace("/", "-")}.json`,
    data,
  }));
}

// ---------------------------------------------------------------------------
// Committed-image audit (the only source for R12's status)
// ---------------------------------------------------------------------------

/** Extensions treated as images by the audit. Lower-case, dot-prefixed. */
export const IMAGE_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".gif",
  ".webp",
  ".bmp",
  ".avif",
  ".tif",
  ".tiff",
  ".ico",
  ".svg",
];

/**
 * The images this repository's PII policy accounts for, as repo-relative paths.
 * `*` matches within one path segment.
 *
 * An ALLOWLIST rather than a denylist on purpose: the claim being checked is
 * "every committed image is machine-generated", and only an allowlist can be
 * wrong in the safe direction. A new image nobody thought about shows up as a
 * finding instead of slipping through a pattern that did not anticipate it.
 *
 * Both entries are things a reader can regenerate or open: the corpus renders
 * from `benchmarks/generate-corpus.ts`, and the fixture is the synthetic
 * dashboard R12's prose describes. `.svg` plots under benchmarks/results are
 * generated too, hence the third entry.
 */
export const ALLOWED_COMMITTED_IMAGES = [
  "bench/context-eval/pages/*.png",
  `packages/vision/tests/${DEFAULT_FIXTURE.name}`,
  "packages/vision/benchmarks/results/*.svg",
];

export function isImagePath(p: string): boolean {
  const lower = p.toLowerCase();
  return IMAGE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** Single-segment `*` glob match, anchored. No `**`, so a pattern cannot widen silently. */
export function matchesImageGlob(p: string, pattern: string): boolean {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, "[^/]*");
  return new RegExp(`^${escaped}$`).test(p);
}

export function isAllowlistedImage(
  p: string,
  allowlist: string[] = ALLOWED_COMMITTED_IMAGES
): boolean {
  return allowlist.some((pattern) => matchesImageGlob(p, pattern));
}

/**
 * Turn a git inventory into an {@link ImageAudit}. Pure, so the statuses R12 can
 * take are unit-tested without a repository.
 *
 * `tracked` is what `git ls-files` reports; `added` is every (path, commit) pair
 * `git log --diff-filter=A` reports. A path in `added` but not in `tracked` was
 * deleted since — still in the object store, so still committed, which is why it
 * is reported as `where: "history"` rather than dropped.
 */
export function buildImageAudit(input: {
  tracked: string[];
  added: Array<{ path: string; commit: string }>;
  untracked?: string[];
  allowlist?: string[];
}): ImageAudit {
  const allowlist = input.allowlist ?? ALLOWED_COMMITTED_IMAGES;
  const tracked = input.tracked.filter(isImagePath);
  const trackedSet = new Set(tracked);
  const addedByPath = new Map<string, string[]>();
  for (const { path, commit } of input.added) {
    if (!isImagePath(path)) continue;
    const list = addedByPath.get(path) ?? [];
    if (!list.includes(commit)) list.push(commit);
    addedByPath.set(path, list);
  }
  // Union: a shallow clone can hold a file whose ADD commit is not present, and
  // the file is no less committed for that.
  const everCommitted = [...new Set([...trackedSet, ...addedByPath.keys()])].sort();
  const findings: CommittedImageFinding[] = everCommitted
    .filter((p) => !isAllowlistedImage(p, allowlist))
    .map((p) => ({
      path: p,
      where: trackedSet.has(p) ? ("head" as const) : ("history" as const),
      addedIn: addedByPath.get(p) ?? [],
    }));
  const untracked = (input.untracked ?? [])
    .filter(isImagePath)
    .filter((p) => !isAllowlistedImage(p, allowlist))
    .sort();
  // Exact entries only: a glob that matches nothing may just mean "no plots
  // generated yet", which is not a claim about a specific file.
  const missingAllowlisted = allowlist
    .filter((pattern) => !pattern.includes("*"))
    .filter((pattern) => !trackedSet.has(pattern))
    .sort();
  return {
    source: "git",
    allowlist,
    trackedCount: tracked.length,
    historyCount: everCommitted.length,
    findings,
    ...(missingAllowlisted.length ? { missingAllowlisted } : {}),
    ...(untracked.length ? { untracked } : {}),
  };
}

// ---------------------------------------------------------------------------
// Requirement matrix (Tool 2 section J) — the heart of the honesty contract
// ---------------------------------------------------------------------------

export interface RequirementRow {
  id: string;
  requirement: string;
  status: ReqStatus;
  evidence: string;
  /** Human label for where the evidence came from. */
  source: string;
}

const has = <T>(ref: ArtifactRef<T> | undefined): ref is ArtifactRef<T> =>
  !!ref && ref.exists && !!ref.data;

/**
 * Held-out pages required before R15 (generalization) may read PASS.
 *
 * Third-party provenance is necessary but not sufficient: on two or three pages
 * a single label call swings page-type accuracy by 30-50 points, so a "PASS"
 * there would claim generalization from a sample that cannot show it.
 * bench/holdout/README.md asks for 12–20; this is the floor below which the
 * artifact is reported as a number but not accepted as a result.
 */
export const HOLDOUT_MIN_PAGES = 8;

/**
 * Build the Role 4 requirement matrix from evidence. Conservative by
 * construction: browser/GPU rows depend on live runs or artifacts, not on code
 * existence; face verification depends on the live MediaPipe detector actually
 * running; screen-state is scored on the DEVELOPMENT corpus and labelled as
 * such. Pure and deterministic — tests feed evidence and assert exact statuses.
 */
export function buildRequirementMatrix(
  ev: VerificationEvidence
): RequirementRow[] {
  const rows: RequirementRow[] = [];
  const ctx = ev.artifacts?.contextEval;
  const ocr = ev.artifacts?.ocrEval;
  const sweep = ev.artifacts?.sweep;
  const nodeBench = ev.artifacts?.nodeBench;
  const vitEval = ev.artifacts?.vitEval;
  const stressEval = ev.artifacts?.stressEval;
  const holdoutEval = ev.artifacts?.holdoutEval;

  const onBrowserEP = (b: unknown): boolean => b === "webgpu" || b === "wasm";
  /**
   * ONE embedded rule for the whole matrix, live and saved alike.
   *
   * An Electron/WebView shell is Blink + Dawn, so a local ONNX graph really does
   * execute there — worth reporting, and reported below. But it is not Chrome and
   * not Firefox, and the saved-cell path already refuses to let it carry a
   * browser row (`provenCells` filters `embedded`). Leaving the LIVE path
   * ungated made the same run read PASS in the dashboard and PARTIAL from
   * `verify:matrix` once saved — which looks exactly like the save having
   * dropped evidence, and is the harder bug to find of the two.
   */
  const liveEmbedded = ev.runtime?.browser === EMBEDDED_CHROMIUM;
  const liveVisionRan = !!ev.vision?.ran && onBrowserEP(ev.vision?.backend);
  const liveVitRan = !!ev.pageTypeVit?.ran && onBrowserEP(ev.pageTypeVit?.backend);
  const liveVisionBrowser = liveVisionRan && !liveEmbedded;
  const liveVitBrowser = liveVitRan && !liveEmbedded;
  /** Live embedded runs, phrased for the PARTIAL branch of the rows they cannot close. */
  const liveEmbeddedNote = ((): string => {
    if (!liveEmbedded) return "";
    const what: string[] = [];
    if (liveVisionRan) what.push(`${ev.vision?.model ?? "object model"} on "${ev.vision?.backend}"`);
    if (liveVitRan) what.push(`${ev.pageTypeVit?.model ?? "page-type ViT"} on "${ev.pageTypeVit?.backend}"`);
    if (!what.length) return "";
    return ` Ran live in embedded Chromium (Electron/WebView) this session: ${what.join(
      ", "
    )} — same Blink+Dawn stack, but not Chrome or Firefox, so it does not carry this row.`;
  })();
  /**
   * Either local ONNX model executing in the browser proves the runtime claim.
   * Kept as one flag so R1/R9 cannot disagree about what was measured, but the
   * evidence strings always name which model it was.
   */
  const liveModelBrowser = liveVisionBrowser || liveVitBrowser;
  const liveModelLabel = liveVisionBrowser
    ? `${ev.vision?.model ?? "object model"} on "${ev.vision?.backend}"`
    : `${ev.pageTypeVit?.model ?? "page-type ViT"} on "${ev.pageTypeVit?.backend}"`;
  const liveModelMedianMs = liveVisionBrowser
    ? ev.vision?.warm?.medianMs
    : ev.pageTypeVit?.warm?.medianMs;

  // ---- saved per-cell browser captures -----------------------------------
  // A saved cell is durable live evidence: it was measured in that browser, on
  // that execution provider, and it proves that cell and nothing else. These
  // rows read the SAME parsed cells the 2x2 matrix reads, so the dashboard can
  // never say "Chrome: measured" beside "no in-browser inference measured".
  //
  // Embedded Chromium is dropped here rather than downgraded: it can support a
  // PARTIAL in the matrix, but it must never stand in for Chrome in a
  // requirement row, so the requirement rows simply do not see it.
  const roiBench = ev.artifacts?.roiBench;
  const savedCells = readSavedBrowserCells(ev);
  const provenCells = savedCells.filter((c) => !c.embedded);
  const modelCells = provenCells.filter(cellRanAModel);
  const embeddedCells = savedCells.filter((c) => c.embedded && cellRanAModel(c));
  const cellLabel = (c: SavedBrowserCell): string =>
    `${c.browser}/${c.backend} ${ms(cellWarmMaxMs(c))}ms`;
  /** Cells for one browser, slowest-model-first ordering removed: sorted fastest first. */
  const cellsFor = (browser: string): SavedBrowserCell[] =>
    modelCells
      .filter((c) => c.browser === browser)
      .sort((a, b) => (cellWarmMaxMs(a) ?? Infinity) - (cellWarmMaxMs(b) ?? Infinity));
  /**
   * The best PROVEN configuration for a browser: the minimum over its cells of
   * that cell's slowest model. Min across cells because a browser only has to
   * have ONE configuration that meets the latency bar; max within a cell because
   * every model in that configuration has to meet it.
   */
  const bestCellFor = (browser: string): SavedBrowserCell | undefined =>
    cellsFor(browser).find((c) => cellWarmMaxMs(c) !== null);
  /**
   * Browser JS heap, from a run that can actually carry a browser claim.
   *
   * The live reading is gated on `!liveEmbedded` for the same reason
   * `provenCells` drops embedded cells: a `performance.memory` sample taken in an
   * Electron shell is a real Chromium number, but counting it live while
   * refusing the identical saved cell is the asymmetry that made the dashboard
   * and the CLI disagree. It is reported below instead — see
   * `embeddedJsHeapNote` — so nothing measured is thrown away.
   */
  const liveHeapUsable =
    !liveEmbedded &&
    !!ev.liveResource?.exposed &&
    typeof ev.liveResource.jsHeapUsedMB === "number";
  const browserJsHeapMB = ((): number | null => {
    if (liveHeapUsable) return ev.liveResource!.jsHeapUsedMB as number;
    for (const c of provenCells) {
      const r = c.data.resource;
      if (r?.exposed === true && typeof r.jsHeapUsedMB === "number") return r.jsHeapUsedMB;
    }
    return null;
  })();
  const browserJsHeapWhere = ((): string => {
    if (liveHeapUsable) return `live this session in ${ev.runtime?.browser ?? "this browser"}`;
    const c = provenCells.find((x) => x.data.resource?.exposed === true);
    return c ? `saved ${c.browser}/${c.backend} cell` : "not measured";
  })();
  /** Embedded heap samples: reported, never counted. */
  const embeddedJsHeapNote = ((): string => {
    const parts: string[] = [];
    if (
      liveEmbedded &&
      ev.liveResource?.exposed &&
      typeof ev.liveResource.jsHeapUsedMB === "number"
    ) {
      parts.push(
        ` Embedded Chromium did report a live JS heap of ${ev.liveResource.jsHeapUsedMB}MB this session — a real performance.memory reading on the same Blink stack, reported but not counted for this row, exactly as a saved embedded cell is not counted.`
      );
    }
    const embHeapCell = savedCells.find(
      (c) => c.embedded && c.data.resource?.exposed === true && typeof c.data.resource.jsHeapUsedMB === "number"
    );
    if (embHeapCell) {
      parts.push(
        ` An embedded-Chromium capture also carries a heap sample (${embHeapCell.data.resource!.jsHeapUsedMB}MB, ${embHeapCell.path}), reported and not counted.`
      );
    }
    return parts.join("");
  })();

  // R1 — local pipeline + WebGPU/WASM fallback.
  //
  // The bar is unchanged: one real in-browser execution of a local ONNX graph
  // proves the pipeline runs on a browser execution provider. What widens here is
  // the SOURCE — a saved cell is the same measurement, written down. Not
  // accepting it while the 2x2 matrix accepts it for the same cell was an
  // internal contradiction, not a stricter standard.
  const r1Eps = [...new Set(modelCells.map((c) => c.backend))].sort();
  const r1Browsers = [...new Set(modelCells.map((c) => c.browser))].sort();
  const r1Pass = liveModelBrowser || modelCells.length > 0;
  const r1Parts: string[] = [];
  if (liveModelBrowser) r1Parts.push(`Live in-browser run: ${liveModelLabel}.`);
  if (modelCells.length) {
    r1Parts.push(
      `Saved cell(s): ${r1Browsers.join(" + ")} on execution provider(s) ${r1Eps.join(
        " + "
      )} — ${modelCells.map(cellLabel).join(", ")} (slowest model per cell).`
    );
  }
  if (r1Pass) r1Parts.push("Fallback order WebGPU→WASM→CPU in vision-engine.ts.");
  rows.push({
    id: "R1",
    requirement:
      "Local vision pipeline (transformers.js/ONNX) with WebGPU EP + WASM fallback",
    status: r1Pass ? "PASS" : "PARTIAL",
    evidence: r1Pass
      ? r1Parts.join(" ")
      : `Engine + WebGPU→WASM→CPU resolution/fallback implemented and unit-tested; Node CPU path measured. No in-browser execution provider measured live or on disk.${liveEmbeddedNote}${
          embeddedCells.length
            ? ` ${embeddedCells.length} embedded-Chromium capture(s) exist (${embeddedCells
                .map(cellLabel)
                .join(", ")}) — same Blink+Dawn stack, but not Chrome or Firefox, so they do not carry this row.`
            : ""
        }`,
    source: r1Pass
      ? liveModelBrowser
        ? "live browser session"
        : `saved browser cell artifacts (${modelCells.map((c) => c.path).join(", ")})`
      : liveEmbedded && (liveVisionRan || liveVitRan)
        ? "embedded-Chromium live run (does not prove Chrome/Firefox); browser run manual-pending"
        : "code + unit tests (structural); browser run manual-pending",
  });

  // R2 — Chrome AND Firefox both measured
  const matrix = deriveBrowserMatrix(ev);
  const chromeOk = matrix.some(
    (m) => m.browser === "chrome" && m.status === "PASS"
  );
  const firefoxOk = matrix.some(
    (m) => m.browser === "firefox" && m.status === "PASS"
  );
  rows.push({
    id: "R2",
    requirement: "Runs and is measured in BOTH Chrome and Firefox",
    status:
      chromeOk && firefoxOk ? "PASS" : chromeOk || firefoxOk ? "PARTIAL" : "NOT_VERIFIED",
    evidence: `Chrome: ${chromeOk ? "measured" : "not measured"}; Firefox: ${
      firefoxOk ? "measured" : "not measured"
    }. Both required for PASS.`,
    source:
      chromeOk || firefoxOk
        ? "live session / saved browser artifacts"
        : "manual — open verification.html in each browser and save its cells",
  });

  // R3 — screen-state understanding = metric 1 (scored on DEV corpus)
  rows.push({
    id: "R3",
    requirement: "Screen-state understanding implemented and scored (metric 1)",
    status: has(ctx) ? "PASS" : "NOT_VERIFIED",
    evidence: has(ctx)
      ? `metric-1 composite ${ctx!.data!.metric1Score} over ${
          ctx!.data!.pages
        } DEVELOPMENT pages (page-type acc ${ctx!.data!.pageTypeAccuracy}). NOT a held-out set.`
      : "No context-eval artifact loaded.",
    source: has(ctx)
      ? `artifact ${ctx!.path} (development corpus)`
      : "manual — run npm run context:eval",
  });

  // R4 — candidate face detection feeding Role 5.
  //
  // The real detector is browser-only (MediaPipe BlazeFace via WASM), so the only
  // things that can carry this row are a live run in this tab or a saved cell that
  // recorded one. The Node person-proxy deliberately cannot: it is a `person`-class
  // object detection reshaped to a head box, useful as a reference implementation
  // and useless as proof that BlazeFace ran.
  //
  // The embedded-Chromium rule applies to the LIVE run too, not just to saved
  // cells. An Electron/WebView shell is Blink, so BlazeFace genuinely executes
  // there — but `provenCells` excludes embedded captures, so counting a live
  // embedded run as PASS would make the dashboard read PASS and the CLI read
  // PARTIAL off the very same evidence, which looks exactly like the save having
  // dropped something. Same rule in both directions, reported rather than ignored.
  const liveFaceRan = !!ev.face?.attempted && !!ev.face?.available;
  const liveFaceEmbedded = ev.runtime?.browser === EMBEDDED_CHROMIUM;
  const liveFace = liveFaceRan && !liveFaceEmbedded;
  const savedFaceCell = provenCells.find(
    (c) => c.data.face?.available === true && c.data.face?.attempted === true
  );
  // Embedded evidence, live or saved: never closes the row, always mentioned in it.
  const embeddedFaceCell = savedCells.find(
    (c) => c.embedded && c.data.face?.available === true && c.data.face?.attempted === true
  );
  const embeddedFaceNote =
    liveFaceRan && liveFaceEmbedded
      ? `BlazeFace loaded and executed live in embedded Chromium (Electron/WebView) — ${ev.face?.count ?? 0} box(es) — so the WASM/GPU face path runs in a Blink shell.`
      : embeddedFaceCell
        ? `An embedded-Chromium capture recorded a face block (${embeddedFaceCell.path}).`
        : "";
  const faceRan = liveFace || !!savedFaceCell;
  const faceDetectorName = liveFace
    ? "MediaPipe BlazeFace"
    : (savedFaceCell?.data.face?.detector ?? "browser face detector");
  const faceCount = liveFace ? (ev.face?.count ?? 0) : (savedFaceCell?.data.face?.count ?? 0);
  const faceWhere = liveFace
    ? "this session"
    : `saved ${savedFaceCell?.browser}/${savedFaceCell?.backend} cell`;
  // The crop pass, from whichever run is carrying the row. It is what turns a
  // `count: 0` from an unexplained absence into a measured one: a full-frame pass
  // that finds nothing AND a cropped pass over the person regions that also finds
  // nothing is evidence about the image; a full-frame 0 alone is evidence about
  // the framing. Read together, never separately.
  const faceRoi: FaceRoiEvidence | null | undefined = liveFace
    ? ev.face?.roi
    : savedFaceCell?.data.face?.roi;
  const faceRoiRan = !!faceRoi?.attempted && !faceRoi.skippedReason && !faceRoi.error;
  const faceRoiNote = !faceRoiRan
    ? faceRoi?.attempted
      ? `The cropped second pass did not run (${faceRoi.error ? `error: ${faceRoi.error}` : `skipped: ${faceRoi.skippedReason}`}), so this count is a full-frame count only.`
      : `No cropped second pass in this capture: a full-frame count alone cannot separate "no face" from "face too small for a ~128x128 input".`
    : faceRoi!.recovered
      ? `A cropped second pass over ${faceRoi!.candidateCount ?? 0} candidate region(s) — ${faceRoi!.regionCount ?? 0} crop(s), ${faceRoi!.pixelsProcessed ?? 0} of ${faceRoi!.framePixels ?? 0} px at scale ${faceRoi!.scale ?? 1} — RECOVERED ${faceRoi!.recovered} face(s) the full-frame pass missed (${faceRoi!.fullFrameCount ?? 0} -> ${faceRoi!.mergedCount ?? 0} in ${ms(faceRoi!.ms)} ms). That is the scale-induced miss measured and closed, not argued.`
      : `A cropped second pass over ${faceRoi!.candidateCount ?? 0} candidate region(s) (${faceRoi!.regionCount ?? 0} crop(s), ${faceRoi!.pixelsProcessed ?? 0} of ${faceRoi!.framePixels ?? 0} px) recovered nothing further, so this count is not a framing artifact.`;
  rows.push({
    id: "R4",
    requirement:
      "Candidate face detection producing boxes for the Privacy engine (Role 5)",
    status: faceRan ? "PASS" : "PARTIAL",
    evidence: faceRan
      ? [
          `${faceDetectorName} ran in a browser (${faceWhere}): ${faceCount} face box(es).`,
          // A zero count must not be dressed up as a detection, and it must not be
          // explained away either. What such a run does prove is the part no test
          // can: BlazeFace loaded and executed client-side in that browser. Saying
          // which half is carried by the capture and which by the tests is the
          // whole point of this row.
          //
          // Note the default fixture DOES contain synthetic portraits, so a 0 here
          // is a miss to investigate rather than the expected answer. That was not
          // true of the previous fixture, and hard-coding "0 is correct, the image
          // has no face" would have quietly survived the fixture change.
          faceCount === 0
            ? `0 boxes means the detector LOADS AND RUNS client-side but matched nothing on the image that was loaded; the box→detection conversion is carried by unit tests (tests/face-detection.test.ts). The default fixture (tests/${DEFAULT_FIXTURE.name}) does contain synthetic portraits, so treat a 0 as a miss worth re-running, not as "no face was present".`
            : "",
          faceRoiNote,
          `Emitted as type:"face" with a bbox and confidence for Role 5 to rule on; Role 4 never decides whether a face is redacted.`,
          `Boxes themselves are not persisted — a box on a real photo is a claim about a real person's position in it.`,
        ]
          .filter(Boolean)
          .join(" ")
      : [
          `Face stage implemented behind one injectable seam: Node person-proxy (reference) + MediaPipe glue are unit-tested, and the type:"face" contract is asserted.`,
          embeddedFaceNote,
          `No face run in Chrome or Firefox exists live or on disk (${savedCells.length} saved cell(s) checked), and the person-proxy is NOT BlazeFace, so this row stays PARTIAL until one capture in a real browser records a face block.`,
        ]
          .filter(Boolean)
          .join(" "),
    source: faceRan
      ? liveFace
        ? "live browser session (MediaPipe)"
        : `saved browser cell artifact (${savedFaceCell?.path})`
      : liveFaceRan && liveFaceEmbedded
        ? "embedded-Chromium live run (does not prove Chrome/Firefox); live BlazeFace manual-pending"
        : "code + unit tests (structural); live BlazeFace manual-pending",
  });

  // R5 — ROI routing.
  //
  // Status comes from the measured artifact's `anyWin` and from nothing else. The
  // spec asserts "your latency and resource budgets are won here"; that is a
  // claim about runtime cost, so it PASSes only when a benchmark shows a scenario
  // that processed FEWER pixels AND finished sooner than a full-frame pass. The
  // losing rows are named in the evidence too — an aggregate that reports only
  // its wins is an advertisement, not a measurement.
  const roiAgg = has(roiBench) ? (roiBench!.data!.aggregates ?? []) : [];
  const roiWon = has(roiBench) && roiBench!.data!.anyWin === true;
  const roiRow = (stage: string, scenario: string) =>
    roiAgg.find((a) => a.stage === stage && a.scenario === scenario);
  const roiFmt = (stage: string, scenario: string): string | null => {
    const a = roiRow(stage, scenario);
    if (!a || a.latencyRatio == null) return null;
    const dir =
      a.latencyRatio < 1
        ? `${round2(1 / a.latencyRatio)}x faster`
        : `${a.latencyRatio}x SLOWER`;
    return `${stage}/${scenario} ${dir} at ${
      a.pixelRatio == null ? "?" : `${round2(a.pixelRatio * 100)}%`
    } of the pixels`;
  };
  const roiWinners = roiAgg
    .filter((a) => a.wins === true)
    .map((a) => roiFmt(a.stage ?? "", a.scenario ?? ""))
    .filter((s): s is string => !!s);
  const roiLosers = roiAgg
    .filter((a) => a.wins !== true && a.latencyRatio != null && a.latencyRatio >= 1)
    .map((a) => roiFmt(a.stage ?? "", a.scenario ?? ""))
    .filter((s): s is string => !!s);
  rows.push({
    id: "R5",
    requirement:
      "Region-of-interest routing (avoid full-model-on-full-frame every frame)",
    status: roiWon ? "PASS" : "PARTIAL",
    evidence: has(roiBench)
      ? [
          `ROI geometry (pad→merge→clamp→cap→crops) implemented and opt-in via perceive({roi}); pixelsProcessed<framePixels asserted in unit tests.`,
          `Measured on ${roiBench!.data!.runtime ?? "node"}/${
            roiBench!.data!.platform ?? "?"
          }, ${roiBench!.data!.runsPerCondition ?? "?"} run(s) per condition, candidates from ${
            roiBench!.data!.candidateSource ?? "?"
          }.`,
          roiWinners.length
            ? `Wins: ${roiWinners.join("; ")}.`
            : `No scenario both processed fewer pixels and finished sooner, so the latency claim is not made.`,
          roiLosers.length
            ? `Costs MORE: ${roiLosers.join(
                "; "
              )} — the detector's image processor normalizes the SHORTEST edge (yolos-tiny 512/1333), so a small wide crop is UPSCALED past the downscaled full frame. ROI helps the temporal case (re-run one changed region), not blanket per-region routing on this stage.`
            : "",
          `Node/CPU only; browser WebGPU ratios differ (per-crop upload + kernel-launch overhead).`,
        ]
          .filter(Boolean)
          .join(" ")
      : "ROI geometry (pad→merge→clamp→cap→crops) implemented and opt-in via perceive({roi}); pixelsProcessed<framePixels asserted in unit tests. No cost/benefit measurement on disk, so no latency win is claimed — run npm run roi:bench.",
    source: has(roiBench)
      ? `artifact ${roiBench!.path} (${roiBench!.data!.verdict ?? "measured"})`
      : "code + unit tests (structural); manual — run npm run roi:bench",
  });

  // R6 — accuracy vs latency/resource swept & plotted.
  //
  // Two sweeps, both measured: resolution (accuracy vs latency/heap, with the
  // knee and the curve SVGs) and model size (one node-*.json per candidate).
  // The PS asks for both axes by name; the model axis used to be a single
  // baseline, and saying so was the only honest option then.
  const candidates = readModelCandidates(ev);
  const sweepFinding = modelSweepFinding(candidates);
  rows.push({
    id: "R6",
    requirement:
      "Accuracy vs latency/resource tradeoff swept and plotted (resolution + model size)",
    status: has(sweep) ? "PASS" : "NOT_VERIFIED",
    evidence: has(sweep)
      ? [
          `Resolution sweep with ${sweep!.data!.points.length} points + knee; curve SVGs on disk.`,
          candidates.length > 1
            ? `Model-size sweep: ${candidates.length} candidates on one machine and one image — ${candidates
                .map((c) => `${c.model} ${c.dtype} ${c.sizeMB ?? "?"}MB/${ms(c.warmMedianMs)}ms`)
                .join("; ")}.`
            : `Model-size sweep limited to a single Node candidate (see R7) — run npm run bench:node with MODEL/DTYPE set to add points.`,
          sweepFinding ?? "",
        ]
          .filter(Boolean)
          .join(" ")
      : "No sweep artifact loaded.",
    source: has(sweep)
      ? [
          `artifact ${sweep!.path} (+ sweep SVGs)`,
          candidates.length > 1 ? `${candidates.length} node-*.json candidates` : "",
        ]
          .filter(Boolean)
          .join("; ")
      : "manual — run npm run sweep",
  });

  // R7 — resource reported (model size / peak heap / CPU / GPU mem).
  //
  // Computed, not asserted. Three of the four numbers come from the Node bench
  // (model bytes on disk, peak heap, CPU share); the fourth — browser JS heap —
  // comes from a live run or a saved cell whose `resource.exposed` was true.
  //
  // GPU memory is the one axis no browser will answer: WebGPU exposes ADAPTER
  // LIMITS (maxBufferSize and friends), never bytes in use, and there is no
  // equivalent of performance.memory for VRAM. Firefox additionally has no
  // performance.memory at all, which is why its cells record exposed:false. So
  // this row PASSes on what is measurable and states the ceiling, in the same
  // spirit as R3 (which PASSes while its evidence says "NOT a held-out set").
  const nodeRes = has(nodeBench) ? nodeBench!.data!.resource : undefined;
  const modelSizeMB = has(nodeBench) ? nodeBench!.data!.modelSizeMB : undefined;
  const r7Have = {
    modelSize: typeof modelSizeMB === "number",
    peakHeap: typeof nodeRes?.peakHeapMB === "number",
    cpu: typeof nodeRes?.cpuPercent === "number",
    browserHeap: browserJsHeapMB !== null,
  };
  const r7Missing = Object.entries(r7Have)
    .filter(([, v]) => !v)
    .map(([k]) => k);
  const gpuMemQueryable = !!nodeRes && nodeRes.gpuMemMB != null;
  /**
   * "…for every candidate, on both browsers" is the PS's wording, and the two
   * halves are measurable in different places. Bytes-on-disk are the same in
   * either browser, but peak heap, CPU share and GPU bytes are not: a page can
   * read performance.memory (Chromium only) and nothing else. So the size axis is
   * swept in Node, where all four numbers exist, and the browser axis reports
   * which candidate actually ran in each cell. Stating that split beats implying
   * the Node table was measured in a browser.
   */
  const browserCandidates = (() => {
    const seen = new Map<string, string[]>();
    for (const c of provenCells) {
      const model = c.data.detector?.model;
      if (!model) continue;
      const where = `${c.browser}/${c.backend}`;
      const at = seen.get(model) ?? [];
      if (!at.includes(where)) at.push(where);
      seen.set(model, at);
    }
    return [...seen.entries()].map(([model, at]) => `${model} in ${at.sort().join(", ")}`);
  })();
  rows.push({
    id: "R7",
    requirement:
      "Resource reported: model size, peak heap, CPU share, GPU memory",
    status: r7Missing.length === 0 ? "PASS" : r7Missing.length < 4 ? "PARTIAL" : "NOT_VERIFIED",
    evidence: [
      `GPU memory IN USE is not queryable from any browser API — WebGPU exposes adapter limits only, and there is no VRAM analogue of performance.memory; Firefox exposes no performance.memory at all (its cells record exposed:false). Everything else is measured.`,
      nodeRes
        ? `Node: modelSizeMB ${modelSizeMB ?? "?"}, peakHeapMB ${
            nodeRes.peakHeapMB ?? "?"
          }, cpu% ${nodeRes.cpuPercent ?? "?"}, gpuMemMB ${
            nodeRes.gpuMemMB ?? "null (not exposed under Node)"
          }.`
        : `No Node resource sample on disk (run npm run bench:node).`,
      // "for every candidate" is the PS's wording, so every candidate is printed
      // rather than only the primary one the manifest happens to pick.
      candidates.length > 1
        ? `All ${candidates.length} candidates, same machine and image: ${candidates
            .map(formatModelCandidate)
            .join(" | ")}.`
        : "",
      browserCandidates.length
        ? `In a browser, where only JS heap is readable (Chromium only) and CPU share is not exposed at all, the measured candidate per cell is: ${browserCandidates.join(
            "; "
          )} — the size/heap/CPU table above is the Node sweep, not a browser measurement.`
        : "",
      browserJsHeapMB !== null
        ? `Browser JS heap ${browserJsHeapMB}MB (${browserJsHeapWhere}).${embeddedJsHeapNote}`
        : `Browser JS heap not measured (${browserJsHeapWhere}) — needs a Chromium-family run, since it is the only family that exposes it.${embeddedJsHeapNote}`,
      r7Missing.length ? `Missing: ${r7Missing.join(", ")}.` : "",
    ]
      .filter(Boolean)
      .join(" "),
    source: [
      has(nodeBench) ? `artifact ${nodeBench!.path}` : "Node artifact pending",
      candidates.length > 1 ? `${candidates.length} node-*.json candidates` : "",
      browserJsHeapMB !== null ? `browser heap: ${browserJsHeapWhere}` : "browser heap pending",
      gpuMemQueryable ? "gpuMemMB sampled" : "GPU bytes-in-use: not exposed by any runtime",
    ]
      .filter(Boolean)
      .join("; "),
  });

  // R8 — labelled eval corpus w/ ground truth (shared with Eval Engineer)
  rows.push({
    id: "R8",
    requirement: "Labelled context-eval corpus with ground truth (bench/context-eval)",
    status: has(ctx) ? "PASS" : "NOT_VERIFIED",
    evidence: has(ctx)
      ? `${ctx!.data!.pages} labelled pages with 4 scored axes; results.json present. Development corpus (co-authored), not held-out.`
      : "No context-eval results artifact loaded.",
    source: has(ctx) ? `artifact ${ctx!.path}` : "manual — run npm run context:eval",
  });

  // R9 — in-browser quantised model on a screenshot, both browsers, w/ resource, <2s.
  //
  // Three independent conditions, all read from the same saved cells the 2x2
  // matrix reads:
  //   coverage  — a model ran in Chrome AND in Firefox
  //   latency   — the best PROVEN configuration per browser is under 2000ms.
  //               Max WITHIN a cell (a cheap classifier must not hide an expensive
  //               detector from the same run), min ACROSS cells (a browser needs
  //               only one configuration that meets the bar).
  //   resource  — that configuration carried a resource block, so the number is
  //               not a latency figure with nothing attached.
  const R9_BUDGET_MS = 2000;
  const r9Best = { chrome: bestCellFor("chrome"), firefox: bestCellFor("firefox") };
  const r9Ms = {
    chrome: r9Best.chrome ? cellWarmMaxMs(r9Best.chrome) : null,
    firefox: r9Best.firefox ? cellWarmMaxMs(r9Best.firefox) : null,
  };
  const r9Under = (v: number | null): boolean => v !== null && v < R9_BUDGET_MS;
  const r9Coverage = !!r9Best.chrome && !!r9Best.firefox;
  const r9Latency = r9Under(r9Ms.chrome) && r9Under(r9Ms.firefox);
  // Per-browser and never crossed: the live resource sample is not consulted here
  // because it belongs to whichever browser this tab happens to be, and using it
  // for the other one would be exactly the substitution this file exists to stop.
  const r9Resource =
    r9Best.chrome?.data.resource != null && r9Best.firefox?.data.resource != null;
  const r9AnyBrowserModel = liveModelBrowser || modelCells.length > 0;
  /** Every proven cell, so a WASM cell that blew the budget is printed, not hidden. */
  const r9Over = modelCells.filter((c) => !r9Under(cellWarmMaxMs(c)));
  const r9AllCells = modelCells
    .map((c) => `${cellLabel(c)}${r9Under(cellWarmMaxMs(c)) ? "" : " (over budget)"}`)
    .join(", ");
  rows.push({
    id: "R9",
    requirement:
      "In-browser model on a screenshot in BOTH Chrome and Firefox, with resource, warm <2s",
    status:
      r9Coverage && r9Latency && r9Resource
        ? "PASS"
        : r9AnyBrowserModel
          ? "PARTIAL"
          : "NOT_VERIFIED",
    evidence: r9AnyBrowserModel
      ? [
          `Best proven configuration per browser (slowest model in that cell): chrome ${ms(
            r9Ms.chrome
          )}ms, firefox ${ms(r9Ms.firefox)}ms vs a ${R9_BUDGET_MS}ms budget.`,
          `All measured cells: ${r9AllCells || "none saved"}.`,
          liveModelBrowser
            ? `Live this session: ${ev.runtime.browser}, ${liveModelLabel}, warm median ${
                liveModelMedianMs ?? "?"
              }ms.`
            : "",
          `Coverage ${r9Coverage ? "both browsers" : "incomplete"}; latency ${
            r9Latency ? "within budget" : "not met in one or both browsers"
          }; resource block ${r9Resource ? "attached to both" : "missing on at least one"}.`,
          r9Over.length
            ? `${r9Over.length} cell(s) are over budget and are printed rather than dropped: ${r9Over
                .map((c) => cellLabel(c))
                .join(
                  ", "
                )}. Those are the WASM fallback path — the row is judged on the best configuration each browser can actually reach, and the fallback's real cost is stated beside it.`
            : "",
        ]
          .filter(Boolean)
          .join(" ")
      : `No in-browser inference measured live or on disk.${liveEmbeddedNote}`,
    source: r9AnyBrowserModel
      ? [
          liveModelBrowser ? "live browser session" : "",
          modelCells.length
            ? `saved cells (${modelCells.map((c) => c.path).join(", ")})`
            : "",
        ]
          .filter(Boolean)
          .join(" + ")
      : liveEmbedded && (liveVisionRan || liveVitRan)
        ? "embedded-Chromium live run (does not prove Chrome/Firefox); manual — open a tool in Chrome and Firefox"
        : "manual — open a tool in Chrome and Firefox",
  });

  // R10 — role boundary: candidates/evidence only, never redaction verdicts
  rows.push({
    id: "R10",
    requirement:
      "Role boundary: emits candidates/evidence (VisionDetection[]) only, never redaction verdicts",
    status: "PASS",
    evidence:
      "perceive() returns VisionDetection[] (type/bbox/confidence/source/text/spans); no RedactionType is produced. Demonstrable in Tool 1 output and enforced by the shared interop types.",
    source: "code + shared types + unit tests (structural)",
  });

  // R11 — model-agnostic / swappable engine
  rows.push({
    id: "R11",
    requirement: "Model-agnostic, swappable engine (config + injectable detector)",
    status: "PASS",
    evidence:
      "VisionEngine takes model/task/device/dtype config and an injectable createDetector; label map + OCR/face seams are all interfaces. Unit-tested with fakes.",
    source: "code + unit tests (structural)",
  });

  // R12 — synthetic / PII-safe data policy.
  //
  // COMPUTED, not asserted. This row used to hardcode PASS beside prose that said
  // "every committed image is machine-generated" — and that sentence stayed green
  // while a 1920x1020 screenshot of the operator's own browser session (account
  // handle, balance, open mail tabs) sat in `git ls-files`, because nothing ever
  // looked. So the status now comes from an inventory of what git actually holds
  // (artifacts.imageAudit, built by collect-evidence.ts), checked against the
  // allowlist of paths this policy claims are machine-generated.
  //
  // Four ways not to be PASS, and none of them is silence:
  //  - a non-allowlisted image tracked at HEAD  -> NOT_VERIFIED (it is in the repo now)
  //  - one only in history                      -> PARTIAL (every clone still fetches it)
  //  - the fixture the prose names is not there -> PARTIAL (the claim names a missing file)
  //  - no audit, or no git to take one with     -> PARTIAL (the claim was not checked)
  const imageAudit = ev.artifacts?.imageAudit;
  const auditFindings = imageAudit?.findings ?? [];
  const atHead = auditFindings.filter((f) => f.where === "head");
  const inHistory = auditFindings.filter((f) => f.where === "history");
  const missingImages = imageAudit?.missingAllowlisted ?? [];
  const describeFinding = (f: CommittedImageFinding): string =>
    `${f.path}${f.addedIn.length ? ` (added ${f.addedIn.join(", ")})` : ""}`;
  /** The other direction: an allowlisted file the evidence names and git does not have. */
  const missingNote = missingImages.length
    ? ` NOT ACTUALLY COMMITTED: ${missingImages.join(
        ", "
      )} — named above as committed, but absent from \`git ls-files\`, so a fresh clone has no fixture for \`npm run bench:node\` or the dashboard. \`git add\` it (it is synthetic, so the policy allows it) or drop it from the allowlist if it is meant to be generated.`
    : "";
  const policyEvidence =
    `The eval corpus is rendered from code (benchmarks/generate-corpus.ts; corpus/ is gitignored and regenerated with \`npm run corpus:gen\`), and the one committed screenshot fixture — tests/${DEFAULT_FIXTURE.name}, ${DEFAULT_FIXTURE.width}×${DEFAULT_FIXTURE.height} — is a synthetic citizen-services dashboard: the Aadhaar/PAN/UPI/account numbers, name, address, contact details and portraits on it are fabricated and resolve to no real person. It is PII-SHAPED on purpose, which is what makes it a fair workload for a redaction pipeline, and PII-FREE in fact, which is what makes it committable. ` +
    `At runtime the package logs no recognized text, never persists face boxes (a box on a real photo is a claim about a real person's position in it), and sends nothing off-device. A user-provided real photo stays local: verification.html decodes it in-page, and the saved cell keeps its source and dimensions but drops its filename.`;
  const r12Status: ReqStatus = !imageAudit
    ? "PARTIAL"
    : imageAudit.source !== "git"
      ? "PARTIAL"
      : atHead.length
        ? "NOT_VERIFIED"
        : inHistory.length || missingImages.length
          ? "PARTIAL"
          : "PASS";
  rows.push({
    id: "R12",
    requirement: "Synthetic, PII-safe data policy (no real faces/PII committed)",
    status: r12Status,
    evidence: !imageAudit
      ? `NOT CHECKED THIS RUN: no image audit in the manifest, so "every committed image is machine-generated" is an assertion here rather than a result. Run \`npm run evidence:collect\` to inventory the repo. Policy as designed: ${policyEvidence}`
      : imageAudit.source !== "git"
        ? `NOT CHECKED: the image inventory could not be taken (${
            imageAudit.error ?? "git unavailable"
          }), e.g. a source export rather than a clone. Reported as unchecked rather than as a pass. Policy as designed: ${policyEvidence}`
        : atHead.length
          ? `POLICY VIOLATED IN THE WORKING REPOSITORY: ${atHead.length} committed image(s) are not on the machine-generated allowlist and are still tracked at HEAD — ${atHead
              .map(describeFinding)
              .join(
                "; "
              )}. Open them before shipping: an image nobody generated from code is an image whose contents nobody has cleared. Remove them from the index (and from history if the contents are personal), then re-run \`npm run evidence:collect\`. ${
              inHistory.length
                ? `${inHistory.length} further image(s) exist only in history: ${inHistory
                    .map(describeFinding)
                    .join("; ")}. `
                : ""
            }Everything else matches the policy: ${policyEvidence}${missingNote}`
          : inHistory.length
            ? `CLEAN AT HEAD, NOT CLEAN IN HISTORY: ${inHistory.length} non-allowlisted image(s) were committed earlier and deleted since — ${inHistory
                .map(describeFinding)
                .join(
                  "; "
                )}. Deleting a blob does not un-commit it: every clone still fetches those objects, so the claim "no real PII is committed" cannot read PASS until the history is rewritten (\`git filter-repo\`, force-push, every collaborator re-clones) or the contents are reviewed and consciously accepted. Reported, not hidden. The current tree matches the policy: ${policyEvidence}${missingNote}`
            : missingImages.length
              ? `NOTHING UNACCOUNTED IS COMMITTED — ${imageAudit.trackedCount} tracked image(s), ${imageAudit.historyCount} ever committed, every one on the allowlist — but this row names a file the repository does not contain.${missingNote} ${policyEvidence}`
              : `CHECKED: ${imageAudit.trackedCount} image(s) tracked at HEAD and ${imageAudit.historyCount} ever committed, all on the machine-generated allowlist (${imageAudit.allowlist.join(
                  ", "
                )}) — no unaccounted image in the tree or in history. ${policyEvidence}`,
    source: imageAudit
      ? `git inventory (imageAudit: ls-files + log --diff-filter=A) + .gitignore + persistableImage (structural)`
      : `repo contents (tests/${DEFAULT_FIXTURE.name}, generate-corpus.ts) + .gitignore + persistableImage (structural)`,
  });

  // R13 — a genuine image model, not OCR with extra steps.
  //
  // The problem statement asks for "a local Vision Transformer (ViT) or
  // equivalent computer vision model" reading the screen. A CPU-only Node
  // measurement does not settle that for a browser extension, so Node alone caps
  // this row at PARTIAL — but a saved cell in which the CLIP vision tower ran on a
  // browser execution provider settles it exactly as a live run would.
  const vitCells = provenCells.filter(
    (c) => !!c.data.vit?.model && typeof c.data.vit?.warmMedianMs === "number"
  );
  const vitCell = vitCells
    .slice()
    .sort(
      (a, b) => (a.data.vit!.warmMedianMs ?? Infinity) - (b.data.vit!.warmMedianMs ?? Infinity)
    )[0];
  const vitInBrowser = liveVitBrowser || !!vitCell;
  const vitDtype = ev.pageTypeVit?.dtype ?? vitCell?.data.vit?.dtype ?? vitEval?.data?.dtype;
  /**
   * ViT-specific embedded note. Deliberately not the shared `liveEmbeddedNote`:
   * that one also names the object detector, and "DETR ran in Electron" is not
   * evidence about this row. Only a ViT run belongs in R13's evidence.
   */
  const embeddedVitNote = ((): string => {
    const parts: string[] = [];
    if (liveEmbedded && liveVitRan) {
      parts.push(
        ` The CLIP vision tower DID run live in embedded Chromium (Electron/WebView) this session: ${
          ev.pageTypeVit?.model ?? "page-type ViT"
        } on "${ev.pageTypeVit?.backend}"${
          ev.pageTypeVit?.dtype ? ` (${ev.pageTypeVit.dtype})` : ""
        }, warm median ${ev.pageTypeVit?.warm?.medianMs ?? "?"}ms — same Blink+Dawn stack, but not Chrome or Firefox, so it does not carry this row.`
      );
    }
    const embeddedVitCells = savedCells.filter(
      (c) => c.embedded && !!c.data.vit?.model && typeof c.data.vit?.warmMedianMs === "number"
    );
    if (embeddedVitCells.length) {
      parts.push(
        ` ${embeddedVitCells.length} embedded-Chromium capture(s) recorded a ViT run (${embeddedVitCells
          .map((c) => `${c.browser}/${c.backend} ${ms(c.data.vit!.warmMedianMs)}ms`)
          .join(", ")}) and are reported but not counted.`
      );
    }
    return parts.join("");
  })();
  rows.push({
    id: "R13",
    requirement:
      "Genuine ViT / transformer image encoder classifies page type from pixels, in-browser",
    status: vitInBrowser ? "PASS" : has(vitEval) ? "PARTIAL" : "NOT_VERIFIED",
    evidence: liveVitBrowser
      ? `Live in-browser CLIP vision tower: ${
          ev.pageTypeVit?.model ?? "?"
        } on "${ev.pageTypeVit?.backend}"${vitDtype ? ` (${vitDtype})` : ""}, load ${
          ev.pageTypeVit?.modelLoadMs ?? "?"
        }ms, warm median ${ev.pageTypeVit?.warm?.medianMs ?? "?"}ms. Prompt embeddings are pre-computed, so the CLIP text tower is never downloaded or run on the client.`
      : vitCell
        ? `In-browser CLIP vision tower from a saved cell: ${
            vitCell.data.vit!.model
          } on "${vitCell.backend}" in ${vitCell.browser}${
            vitDtype ? ` (${vitDtype})` : ""
          }, warm median ${ms(vitCell.data.vit!.warmMedianMs)}ms, page type "${
            vitCell.data.vit!.pageType ?? "?"
          }"${
            vitCells.length > 1
              ? ` (${vitCells.length} cells: ${vitCells
                  .map((c) => `${c.browser}/${c.backend} ${ms(c.data.vit!.warmMedianMs)}ms`)
                  .join(", ")})`
              : ""
          }. Prompt embeddings are pre-computed, so the CLIP text tower is never downloaded or run on the client.`
        : has(vitEval)
          ? `Node-only: ${vitEval!.data!.model} (${
              vitEval!.data!.backend ?? "?"
            }/${vitEval!.data!.dtype ?? "?"}), load ${
              vitEval!.data!.modelLoadMs ?? "?"
            }ms, ${
              vitEval!.data!.latency?.perImageMedianMs ?? "?"
            }ms median per image. Browser execution of this model not measured in Chrome or Firefox, live or on disk. Prompt embeddings are pre-computed, so the CLIP text tower is never downloaded or run on the client.${embeddedVitNote}`
          : `No ViT ablation artifact loaded, and no live ViT run in Chrome or Firefox.${embeddedVitNote}`,
    source: liveVitBrowser
      ? "live browser session (ViT page-type)"
      : vitCell
        ? `saved browser cell artifact (${vitCell.path})`
        : liveEmbedded && liveVitRan
          ? "embedded-Chromium live run (does not prove Chrome/Firefox); browser ViT run manual-pending"
          : has(vitEval)
            ? `artifact ${vitEval!.path} (Node CPU); browser run manual-pending`
            : "manual — run npm run vit:eval, then the live ViT check in a browser",
  });

  // R14 — the OCR-blind control: does the image model contribute on its own?
  // This is the row that answers "is 'local vision' really just tesseract?".
  const blind = vitEval?.data?.pageTypeAccuracy;
  const blindMeasured =
    has(vitEval) &&
    typeof blind?.ocrBlindVit === "number" &&
    typeof blind?.ocrBlindHeuristic === "number";
  const blindWins = blindMeasured && blind!.ocrBlindVit! > blind!.ocrBlindHeuristic!;
  rows.push({
    id: "R14",
    requirement:
      "Vision model contributes independently of OCR (page type from pixels alone, text withheld)",
    status: blindWins ? "PASS" : blindMeasured || has(vitEval) ? "PARTIAL" : "NOT_VERIFIED",
    evidence: blindMeasured
      ? `OCR withheld on ${
          vitEval!.data!.pageCount ?? "?"
        } dev pages: lexicon heuristic ${blind!.ocrBlindHeuristic} vs ViT ${
          blind!.ocrBlindVit
        } page-type accuracy. This is the canvas/WebGL condition — the image model still answers when there is no text to read.${
          ev.pageTypeVit?.ocrBlindPageType !== undefined
            ? ` Live this session: pixels-only verdict "${
                ev.pageTypeVit.ocrBlindPageType ?? "abstained"
              }".`
            : ""
        }`
      : has(vitEval)
        ? "ViT ablation present but without the OCR-blind condition; re-run npm run vit:eval."
        : "No OCR-blind ablation measured.",
    source: blindMeasured
      ? `artifact ${vitEval!.path} (ablation, development corpus)`
      : "manual — run npm run vit:eval",
  });

  // R15 — generalization beyond the corpus the lexicons were written against.
  // Deliberately capped at PARTIAL while the only generalization set is one we
  // authored ourselves: adversarial-synthetic measures robustness to unseen
  // wording and layout, NOT real-world distribution. PASS needs captured pages,
  // and enough of them — see HOLDOUT_MIN_PAGES.
  // Prefer the third-party set when one has actually been captured, else fall
  // back to the adversarial-synthetic run. `??` would be wrong here: a missing
  // artifact is still a *present* ArtifactRef ({exists:false, data:null}), so
  // nullish-coalescing picks the empty holdout ref and the row reports "no
  // generalization artifact" while stress-eval.json sits on disk.
  const gen = has(holdoutEval) ? holdoutEval : stressEval;
  const thirdParty =
    has(holdoutEval) && holdoutEval!.data!.provenance === "third-party-captured";
  const holdoutPages = thirdParty ? holdoutEval!.data!.pageCount ?? 0 : 0;
  const enoughPages = holdoutPages >= HOLDOUT_MIN_PAGES;
  /**
   * Which condition actually scored best on this corpus — reported, never acted
   * on. On third-party pages `vit` alone edges out `fused`, which is a real and
   * slightly awkward finding: DEFAULT_VIT_FUSION_WEIGHT was picked on our own
   * corpora, and re-picking it here would convert the held-out set into a tuning
   * set and destroy the only generalization number Role 4 has. So the ranking is
   * printed and the weight stays where it was.
   */
  const genConditions = has(gen) ? gen!.data!.conditions ?? {} : {};
  const genRanked = (
    [
      ["heuristic", genConditions.heuristic],
      ["vit", genConditions.vit],
      ["fused", genConditions.fused],
      ["ocrBlindVit", genConditions.ocrBlindVit],
    ] as const
  )
    .filter(([, c]) => typeof c?.metric1Score === "number")
    .map(([name, c]) => ({ name, m1: c!.metric1Score as number, pt: c!.pageTypeAccuracy }))
    .sort((a, b) => b.m1 - a.m1);
  const genBest = genRanked[0];
  const genBlind = genRanked.find((r) => r.name === "ocrBlindVit");
  rows.push({
    id: "R15",
    requirement:
      "Metric 1 measured on pages outside the tuning corpus (generalization)",
    status:
      thirdParty && enoughPages
        ? "PASS"
        : has(stressEval) || thirdParty
          ? "PARTIAL"
          : "NOT_VERIFIED",
    evidence: has(gen)
      ? [
          `${gen!.data!.pageCount ?? "?"} pages, provenance "${
            gen!.data!.provenance ?? "unknown"
          }": page-type accuracy heuristic ${
            gen!.data!.pageTypeAccuracy?.heuristic ?? "?"
          } → fused ${gen!.data!.pageTypeAccuracy?.fused ?? "?"}; metric-1 ${
            gen!.data!.conditions?.heuristic?.metric1Score ?? "?"
          } → ${gen!.data!.conditions?.fused?.metric1Score ?? "?"}.`,
          genRanked.length > 1
            ? `Conditions by metric-1: ${genRanked
                .map((r) => `${r.name} ${r.m1}${r.pt != null ? ` (page-type ${r.pt})` : ""}`)
                .join(" > ")}. Best condition on this corpus: ${genBest!.name}.`
            : "",
          genBest && genBest.name === "vit" && typeof genConditions.fused?.metric1Score === "number"
            ? `Note: the image model ALONE beats the fused score here (${genBest.m1} vs ${genConditions.fused.metric1Score}). DEFAULT_VIT_FUSION_WEIGHT was tuned on our own corpora and is deliberately NOT re-picked on this set — doing so would make it a tuning set and there would be no generalization number left. Reported as a finding, not corrected.`
            : "",
          genBlind
            ? `OCR-blind ViT is the strongest page-type row (${
                genBlind.pt ?? "?"
              }) and the weakest composite (${genBlind.m1}) — interactive and keyText recall are 0 by construction when text is withheld, so the two numbers only mean anything read together.`
            : "",
          thirdParty
            ? enoughPages
              ? ""
              : ` Captured from third parties, but only ${holdoutPages} page(s): below the ${HOLDOUT_MIN_PAGES}-page floor this row needs, so the number is reported and NOT treated as a generalization result. Capture more (bench/holdout/README.md asks for 12–20).`
            : " Authored by this team, so it measures robustness to unseen wording/layout, NOT real-world distribution; capped at PARTIAL until third-party-captured pages exist (bench/holdout).",
          gen!.data!.labelsSha256
            ? `Labels pinned: ${gen!.data!.labelsFile ?? "labels.json"} sha256 ${String(
                gen!.data!.labelsSha256
              ).slice(0, 12)}… — editing a label after scoring changes this digest, so it cannot quietly improve the number.`
            : "",
        ]
          .filter(Boolean)
          .join(" ")
      : "No generalization artifact loaded; metric 1 is scored only on the development corpus.",
    source: has(gen)
      ? `artifact ${gen!.path} (${gen!.data!.provenance ?? "unknown provenance"})`
      : "manual — run npm run stress:eval (and npm run holdout:eval once pages are captured)",
  });

  // R16 — abstention: the classifier withdraws instead of guessing.
  // Measured, not asserted: the gate has to be observed firing on a page where
  // the right answer is "unknown".
  const abstains = stressEval?.data?.abstainedCount;
  const gateMeasured = has(stressEval) && typeof abstains === "number" && abstains > 0;
  // R16's live note uses liveVitRan, NOT liveVitBrowser: this row is a claim
  // about the abstain gate, not about which browser ran it, so an embedded
  // Chromium observation is still a real observation of the gate and is reported.
  const liveGate = liveVitRan
    ? ` Live this session: topSimilarity ${ev.pageTypeVit?.topSimilarity ?? "?"} vs floor ${
        ev.pageTypeVit?.minSimilarity ?? "?"
      } — ${ev.pageTypeVit?.abstained ? "abstained" : "accepted"}.`
    : "";
  rows.push({
    id: "R16",
    requirement:
      "ViT abstains below a raw-similarity floor rather than emitting a low-confidence guess",
    status: gateMeasured ? "PASS" : "PARTIAL",
    evidence: gateMeasured
      ? `Gate observed firing: ${abstains}/${
          stressEval!.data!.pageCount ?? "?"
        } adversarial page(s) abstained at minSimilarity ${
          stressEval!.data!.config?.minSimilarity ?? "?"
        }, leaving pageType "unknown" instead of a guess. Softmax confidence alone does not catch these — it only ranks classes.${liveGate}`
      : `Two-gate abstention (raw cosine floor + softmax floor) implemented and unit-tested inside perceive(); not observed firing on a corpus in this session.${liveGate}`,
    source: gateMeasured
      ? `artifact ${stressEval!.path}`
      : "code + unit tests (structural)",
  });

  return rows;
}

/**
 * Conservative roll-up: VERIFIED only when every applicable requirement is PASS;
 * PARTIALLY_VERIFIED when at least one is PASS but not all; NOT_VERIFIED when
 * none are PASS. Never optimistic. Pure.
 */
export function computeFinalStatus(rows: RequirementRow[]): FinalStatus {
  const applicable = rows.filter((r) => r.status !== "NOT_APPLICABLE");
  if (applicable.length === 0) return "NOT_VERIFIED";
  if (applicable.every((r) => r.status === "PASS")) return "VERIFIED";
  if (applicable.some((r) => r.status === "PASS")) return "PARTIALLY_VERIFIED";
  return "NOT_VERIFIED";
}

// ---------------------------------------------------------------------------
// Line endings: comparing a generated doc against one git checked out
// ---------------------------------------------------------------------------

/**
 * Strip `\r` from CRLF pairs so two texts can be compared on CONTENT.
 *
 * Why this is not a cosmetic detail: this repository is developed on Windows with
 * `core.autocrlf=true`, so git stores LF and checks out CRLF. `status:doc` writes
 * LF. A fresh clone therefore has five generated docs whose bytes differ from
 * what the generator produces on every single line, and `status:doc --check`
 * (step 6/7 of the gate, and the thing that is supposed to prove no number was
 * hand-typed) failed with "STALE — first difference at line 1", printing two
 * lines that look identical and telling the reader to re-run `evidence:collect`,
 * which cannot fix it. Reproduced, not theorised.
 *
 * A staleness gate that fires on encoding is worse than no gate: it fails for
 * every teammate and judge who clones on Windows, so the honest failure it exists
 * to report becomes indistinguishable from the noise, and the habit it teaches is
 * to ignore it. The fix belongs here, at the comparison, rather than in
 * `.gitattributes` — pinning `*.md text eol=lf` would rewrite every doc in
 * everyone's working tree to satisfy a check about content.
 */
export function normalizeEol(text: string): string {
  return text.replace(/\r\n/g, "\n");
}

/**
 * The newline the file on disk actually uses, so a rewrite preserves it.
 *
 * `status:doc` is run on the same clones described above. Writing LF into a
 * CRLF-checked-out file would leave `git status` clean (autocrlf normalizes it
 * back) while reporting "wrote: 5 files" on every run — a script that always
 * claims to have changed something is a script whose output nobody reads. LF for
 * a file that does not exist yet, and for a mixed file: the generator's own form.
 */
export function dominantEol(text: string): "\n" | "\r\n" {
  const crlf = (text.match(/\r\n/g) ?? []).length;
  const lf = (text.match(/\n/g) ?? []).length - crlf;
  return crlf > lf ? "\r\n" : "\n";
}

/** Render `text` (LF internally) with the newline style of `existing`. */
export function withEolOf(text: string, existing: string | null): string {
  if (existing === null) return text;
  const eol = dominantEol(existing);
  return eol === "\n" ? text : text.replace(/\n/g, "\r\n");
}

// ---------------------------------------------------------------------------
// What closes an open row (shared by verify-matrix's footer and the status doc)
// ---------------------------------------------------------------------------

/**
 * The human action that closes each requirement row, keyed by row id.
 *
 * Lives here, next to the matrix that produces the statuses, because two callers
 * need it — the CLI footer and the generated status page — and a second copy is
 * how a "go capture holdout pages" instruction survives in one place after the
 * pages were captured. Rendered only for rows that are actually open.
 */
export const NEXT_STEPS: Record<string, string> = {
  R1: 'open benchmarks/verification.html in real Chrome AND Firefox, run the checks, then "Save browser cells (JSON)" → benchmarks/results/',
  R2: 'open benchmarks/verification.html in real Chrome AND Firefox, run the checks, then "Save browser cells (JSON)" → benchmarks/results/',
  R9: 'open benchmarks/verification.html in real Chrome AND Firefox, run the checks, then "Save browser cells (JSON)" → benchmarks/results/',
  R13: 'open benchmarks/verification.html in real Chrome AND Firefox, run the checks, then "Save browser cells (JSON)" → benchmarks/results/',
  R4: 'in benchmarks/verification.html — same session as the cell capture, before saving — click "Live face (MediaPipe)", or "Run all checks", which includes it. The row needs BlazeFace to load and execute in the page, which no Node run can ever do; 0 boxes on a UI screenshot still closes it, and a local photo additionally captures a non-zero count',
  R7: "the browser JS-heap number comes from a Chromium-family capture (performance.memory); GPU bytes-in-use is not exposed by any browser and is reported as such",
  R3: "npm run context:eval",
  R8: "npm run context:eval",
  R5: "npm run roi:bench",
  R6: "npm run sweep",
  R14: "npm run vit:eval",
  R15: `capture ≥ ${HOLDOUT_MIN_PAGES} third-party pages (bench/holdout) and run npm run holdout:eval`,
  R16: "npm run stress:eval",
  R12: "npm run evidence:collect takes the image inventory; if it names a non-allowlisted image, open that file — an image nobody rendered from code is an image whose contents nobody has cleared. Remove it from the index, and if the contents are personal rewrite it out of history (git filter-repo, force-push, every collaborator re-clones — destructive, so it is a decision, not a step) or review and consciously accept it",
};

/**
 * De-duplicated next steps for the rows that are not PASS, in row order, plus the
 * browser-capture step when any matrix cell is still open. Pure: an empty array
 * means there is nothing left for a human to do.
 */
export function nextStepsFor(
  rows: RequirementRow[],
  cells: BrowserMatrixRow[] = []
): string[] {
  const steps: string[] = [];
  for (const r of rows) {
    if (r.status === "PASS" || r.status === "NOT_APPLICABLE") continue;
    const step = NEXT_STEPS[r.id];
    if (step && !steps.includes(step)) steps.push(step);
  }
  if (cells.some((c) => c.status !== "PASS") && !steps.includes(NEXT_STEPS.R1)) {
    steps.push(NEXT_STEPS.R1);
  }
  return steps;
}

// ---------------------------------------------------------------------------
// Report assembly (Tool 2 "Download Verification Report")
// ---------------------------------------------------------------------------

export interface VerificationReport {
  role: 4;
  generatedAt: string;
  finalStatus: FinalStatus;
  /** The one local image the live checks ran against (dimensions + provenance; never pixels). */
  image: ImageInfo & { note: string };
  /** Everything measured in THIS browser session. Provenance: live-session (per leaf). */
  liveSession: {
    browser: RuntimeInfo;
    vision: { provenance: Provenance; data: LiveVisionEvidence | null };
    ocr: {
      provenance: Provenance;
      ran: boolean;
      detectionCount: number | null;
      wordCount: number | null;
      spanCount: number | null;
      confidence: { mean: number; min: number; max: number } | null;
      latencyMs: number | null;
      /** Always false: recognized text is display-only, never serialized here. */
      recognizedTextIncluded: false;
      error: string | null;
    };
    screenState: {
      provenance: Provenance;
      ran: boolean;
      /** Always false: a single live image is a demo, not the scored metric-1 corpus. */
      isMetric1Score: false;
      pageType: string | null;
      pageTypeConfidence: number | null;
      summary: string | null;
      counts: NonNullable<LiveScreenStateEvidence["counts"]> | null;
      wordCount: number | null;
      headingCount: number | null;
      interactiveCount: number | null;
      facts: LiveScreenFacts | null;
      error: string | null;
    };
    faceDetection: {
      provenance: Provenance;
      liveMediaPipeVerified: boolean;
      /**
       * A projection of LiveFaceEvidence, not the evidence itself: counts and the
       * crop-pass aggregate, never `boxes`. The type is what enforces it — adding a
       * geometry field here would not compile without also deciding to write it.
       */
      detail: {
        attempted: boolean;
        available: boolean;
        detector: string | null;
        count: number | null;
        /** Always false: face geometry is overlay-only and never serialized. */
        boxesIncluded: false;
        roi: FaceRoiEvidence | null;
        error: string | null;
      } | null;
    };
    /**
     * The live ViT page-type run. Separate from `vision` because it is a
     * different model answering a different question: `vision` is the object
     * detector, this is the image encoder metric 1 depends on.
     */
    pageTypeVit: { provenance: Provenance; data: LiveVitEvidence | null };
    roi: {
      provenance: Provenance;
      enabledInDefaultPerceive: false;
      note: string;
      measured: LiveRoiEvidence | null;
    };
    resources: {
      provenance: Provenance;
      browserJsHeap: LiveResourceEvidence | null;
      gpuMemoryMB: number | null;
      gpuMemoryNote: string;
    };
  };
  /** Everything loaded from disk. Provenance: artifact (per leaf) or not-available. */
  artifacts: {
    ocrEval: { provenance: Provenance; data: OcrEvalArtifact | null };
    contextEval: {
      provenance: Provenance;
      corpus: "development";
      heldOutEvaluated: false;
      data: ContextEvalArtifact | null;
    };
    sweep: {
      provenance: Provenance;
      data: SweepArtifact | null;
      knee: SweepPoint | null;
    };
    nodeBench: {
      provenance: Provenance;
      modelSizeMB: number | null;
      resource: ResourceSample | null;
      data: NodeBenchArtifact | null;
    };
    /**
     * Every measured (model, dtype) candidate, smallest first — the model-size
     * axis the PS asks for alongside the resolution sweep. `nodeBench` is the one
     * the manifest picked as primary; this is the whole table it came from.
     */
    modelCandidates: {
      provenance: Provenance;
      note: string;
      count: number;
      finding: string | null;
      rows: ModelCandidate[];
    };
    /** heuristic vs ViT vs fused on the development corpus, incl. OCR-blind. */
    vitAblation: {
      provenance: Provenance;
      corpus: "development";
      data: VitAblationArtifact | null;
    };
    /**
     * Generalization runs, split by provenance so the weaker claim can never be
     * read as the stronger one: `adversarialSynthetic` is authored by this team,
     * `thirdPartyCaptured` is not. Only the latter supports a real-world claim.
     */
    generalization: {
      provenance: Provenance;
      adversarialSynthetic: GeneralizationArtifact | null;
      thirdPartyCaptured: GeneralizationArtifact | null;
      note: string;
    };
    tests: VerificationEvidence["checks"] | null;
  };
  browserMatrix: BrowserMatrixRow[];
  requirementMatrix: RequirementRow[];
  disclaimers: string[];
}

/**
 * Assemble the downloadable JSON report in the §K nested shape:
 *   { role, image, liveSession:{...}, artifacts:{...}, browserMatrix, finalStatus }
 *
 * Nesting IS provenance — liveSession.* was measured in THIS session, artifacts.*
 * was loaded from disk — and every leaf also carries an explicit `provenance`
 * tag. Contains NO raw images and NO recognized OCR text (liveSession.ocr strips
 * the display-only sampleText; only aggregate counts survive). The `generatedAt`
 * timestamp is passed in so this stays pure/testable.
 */
export function buildVerificationReport(
  ev: VerificationEvidence,
  generatedAt: string
): VerificationReport {
  const matrix = buildRequirementMatrix(ev);
  const finalStatus = computeFinalStatus(matrix);

  const ctx = ev.artifacts?.contextEval;
  const ocrEval = ev.artifacts?.ocrEval;
  const sweep = ev.artifacts?.sweep;
  const nodeBench = ev.artifacts?.nodeBench;
  const vitEval = ev.artifacts?.vitEval;
  const stressEval = ev.artifacts?.stressEval;
  const holdoutEval = ev.artifacts?.holdoutEval;
  const nodeRes = has(nodeBench) ? nodeBench!.data!.resource ?? null : null;
  /** The model-size axis: one row per measured (model, dtype). */
  const reportCandidates = readModelCandidates(ev);

  const img = ev.image;
  /**
   * The ROI caveat, rewritten once it stopped being a promise: routing is opt-in
   * via perceive({roi}) and its cost/benefit is measured per stage in
   * roi-bench.json. Sign included, because it is not uniformly a win — the
   * detector loses on blanket per-region routing and wins on the temporal case.
   */
  const roiBenchRef = ev.artifacts?.roiBench;
  const roiNote =
    "ROI routing is opt-in via perceive({ roi }): planRegions plans the crops, the cropper is injected, and boxes come back in screen pixels (unit tests assert pixelsProcessed < framePixels and the inverse mapping). Any coverage below is real pixel math for THIS image's candidate boxes — not a fabricated universal saving. " +
    (has(roiBenchRef)
      ? `Measured cost/benefit is in ${roiBenchRef!.path}: ${
          roiBenchRef!.data!.verdict ?? "measured"
        }. It is stage-dependent and not uniformly positive — the object detector's image processor normalizes the SHORTEST edge, so blanket per-region routing can cost MORE than one downscaled full-frame pass, while re-running a single changed region is a large win. Node/CPU only.`
      : "No cost/benefit measurement is on disk, so no on-model latency win is claimed here (run npm run roi:bench).");

  return {
    role: 4,
    generatedAt,
    finalStatus,
    image: {
      provided: img?.provided ?? false,
      name: img?.name ?? null,
      width: img?.width ?? null,
      height: img?.height ?? null,
      source: img?.source ?? "none",
      note: "Local only. The image is never uploaded; its pixels are never included in this report.",
    },
    liveSession: {
      browser: ev.runtime,
      vision: {
        provenance: ev.vision?.ran
          ? "live-session"
          : ev.vision
            ? "manual-pending"
            : "not-available",
        data: ev.vision?.ran ? ev.vision : null,
      },
      ocr: ev.ocr?.ran
        ? {
            provenance: "live-session",
            ran: true,
            detectionCount: ev.ocr.detectionCount ?? null,
            wordCount: ev.ocr.wordCount ?? null,
            spanCount: ev.ocr.spanCount ?? null,
            confidence: ev.ocr.confidence ?? null,
            latencyMs: ev.ocr.latencyMs ?? null,
            recognizedTextIncluded: false,
            error: ev.ocr.error ?? null,
          }
        : {
            provenance: "not-available",
            ran: false,
            detectionCount: null,
            wordCount: null,
            spanCount: null,
            confidence: null,
            latencyMs: null,
            recognizedTextIncluded: false,
            error: ev.ocr?.error ?? null,
          },
      screenState: ev.screenState?.ran
        ? {
            provenance: "live-session",
            ran: true,
            isMetric1Score: false,
            pageType: ev.screenState.pageType ?? null,
            pageTypeConfidence: ev.screenState.pageTypeConfidence ?? null,
            summary: ev.screenState.summary ?? null,
            counts: ev.screenState.counts ?? null,
            wordCount: ev.screenState.wordCount ?? null,
            headingCount: ev.screenState.headingCount ?? null,
            interactiveCount: ev.screenState.interactiveCount ?? null,
            facts: ev.screenState.facts ?? null,
            error: ev.screenState.error ?? null,
          }
        : {
            provenance: "not-available",
            ran: false,
            isMetric1Score: false,
            pageType: null,
            pageTypeConfidence: null,
            summary: null,
            counts: null,
            wordCount: null,
            headingCount: null,
            interactiveCount: null,
            facts: null,
            error: ev.screenState?.error ?? null,
          },
      faceDetection: {
        provenance: ev.face?.available
          ? "live-session"
          : ev.face?.attempted
            ? "manual-pending"
            : "not-available",
        liveMediaPipeVerified: !!ev.face?.available,
        /**
         * Projected field-by-field, NOT `ev.face`, because LiveFaceEvidence carries
         * `boxes` for the on-screen overlay and this object is written to a file the
         * user can hand to anyone. A face box on a real photo locates a real person,
         * so it is the one measurement this harness shows and never saves. Copying
         * explicitly means a future field on the live evidence cannot ride along.
         */
        detail: ev.face
          ? {
              attempted: ev.face.attempted,
              available: ev.face.available,
              detector: ev.face.detector ?? null,
              count: ev.face.count ?? null,
              boxesIncluded: false,
              roi: ev.face.roi ?? null,
              error: ev.face.error ?? null,
            }
          : null,
      },
      pageTypeVit: {
        provenance: ev.pageTypeVit?.ran
          ? "live-session"
          : ev.pageTypeVit
            ? "manual-pending"
            : "not-available",
        data: ev.pageTypeVit?.ran ? ev.pageTypeVit : null,
      },
      roi: {
        provenance: ev.roi?.ran ? "live-session" : "structural",
        enabledInDefaultPerceive: false,
        note: roiNote,
        measured: ev.roi ?? null,
      },
      resources: {
        provenance: ev.liveResource?.exposed ? "live-session" : "not-available",
        browserJsHeap: ev.liveResource ?? null,
        gpuMemoryMB: nodeRes?.gpuMemMB ?? null,
        gpuMemoryNote:
          "GPU memory is not exposed by the Node runtime; measure in-browser via OS/GPU tools (WebGPU exposes no direct byte count).",
      },
    },
    artifacts: {
      ocrEval: {
        provenance: has(ocrEval) ? "artifact" : "not-available",
        data: has(ocrEval) ? ocrEval!.data! : null,
      },
      contextEval: {
        provenance: has(ctx) ? "artifact" : "not-available",
        corpus: "development",
        heldOutEvaluated: false,
        data: has(ctx) ? ctx!.data! : null,
      },
      sweep: {
        provenance: has(sweep) ? "artifact" : "not-available",
        data: has(sweep) ? sweep!.data! : null,
        knee: has(sweep) ? computeKnee(sweep!.data!.points) : null,
      },
      nodeBench: {
        provenance: has(nodeBench) ? "artifact" : "not-available",
        modelSizeMB: has(nodeBench) ? nodeBench!.data!.modelSizeMB ?? null : null,
        resource: nodeRes,
        data: has(nodeBench) ? nodeBench!.data! : null,
      },
      /**
       * The model-size axis of the tradeoff, one row per measured candidate. The
       * PS asks for size/heap/CPU/GPU "for every candidate", and a single primary
       * bench cannot answer "how small can it be while holding accuracy".
       */
      modelCandidates: {
        provenance: reportCandidates.length ? "artifact" : "not-available",
        note:
          "One (model, dtype) per node-*.json bench, all on the same machine and screenshot. " +
          "gpuMemMB is null on every row: no runtime exposes GPU bytes-in-use. " +
          "detectionCountAvg is COCO objects on a rendered UI screen, not a metric-1 score.",
        count: reportCandidates.length,
        finding: modelSweepFinding(reportCandidates),
        rows: reportCandidates,
      },
      vitAblation: {
        provenance: has(vitEval) ? "artifact" : "not-available",
        corpus: "development",
        data: has(vitEval) ? vitEval!.data! : null,
      },
      generalization: {
        provenance: has(stressEval) || has(holdoutEval) ? "artifact" : "not-available",
        adversarialSynthetic: has(stressEval) ? stressEval!.data! : null,
        thirdPartyCaptured: has(holdoutEval) ? holdoutEval!.data! : null,
        note: "adversarialSynthetic pages were authored by this team to defeat our own lexicons: they measure robustness to unseen wording and layout, NOT real-world distribution. Only thirdPartyCaptured supports a real-world claim.",
      },
      tests: ev.checks ?? null,
    },
    browserMatrix: deriveBrowserMatrix(ev),
    requirementMatrix: matrix,
    disclaimers: [
      "Dev/benchmark/evidence tooling — not part of the shipped package.",
      "Nesting IS provenance: liveSession.* was measured in THIS browser session; artifacts.* was loaded from disk (path + mtime shown in the tool). Every leaf also carries an explicit provenance tag.",
      "Statuses are computed conservatively from real evidence; a requirement is never PASS merely because a file exists.",
      "Browser/GPU rows require a live run in this session or a shown prior artifact; Chrome evidence never implies Firefox and vice-versa; a resolved WebGPU backend never implies WASM.",
      "The MediaPipe/BlazeFace live detector is only 'verified' when it actually ran in-browser; the Node person-proxy is a reference, not BlazeFace.",
      "liveSession.screenState is a single-image demonstration, NOT a metric-1 score; the metric-1 number is artifacts.contextEval over the DEVELOPMENT corpus (co-authored), never presented as held-out.",
      "liveSession.pageTypeVit reports the pre-gate argmax (rawPageType) and the post-gate decision (pageType, null when abstained) separately, so the abstain gate is visible rather than hidden behind a single number.",
      has(holdoutEval) && holdoutEval!.data!.provenance === "third-party-captured"
        ? `artifacts.generalization.adversarialSynthetic is self-authored: wording/layout robustness only. The real-world claim rests entirely on thirdPartyCaptured (${
            holdoutEval!.data!.pageCount ?? "?"
          } captured page(s)) — read its pageCount before quoting the number, and R15 only reads PASS at ${HOLDOUT_MIN_PAGES}+ pages.`
        : "artifacts.generalization.adversarialSynthetic is self-authored: it measures generalization across wording and layout, not real-world distribution. R15 stays PARTIAL until third-party-captured pages exist.",
      has(roiBenchRef)
        ? `ROI routing is opt-in via perceive({ roi }) and its cost/benefit is MEASURED (${roiBenchRef!.path}), not assumed: ${
            roiBenchRef!.data!.verdict ?? "measured"
          }. The result is stage-dependent and includes a loss — blanket per-region routing on the object detector costs more than one downscaled full-frame pass, because the image processor normalizes the shortest edge and upscales small crops. Node/CPU; browser WebGPU ratios will differ.`
        : "ROI routing is opt-in via perceive({ roi }) and structurally unit-tested, but no cost/benefit measurement is on disk, so no on-model latency win is claimed.",
      "No raw images and no recognized OCR text are included in this report.",
    ],
  };
}
