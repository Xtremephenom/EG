/**
 * Regenerate `docs/vision/role4-status.md` from the artifacts on disk.
 *
 *     npm run evidence:collect     # refresh the manifest first
 *     npm run status:doc           # rewrite the doc
 *     npm run status:doc -- --check   # fail if the doc is stale (for CI)
 *
 * Why this exists: the doc opened with "Nothing on this page is hand-copied" and
 * then hand-copied the whole R1–R16 table. It drifted — it claimed 8 PASS while
 * the artifacts said 15, and told the reader to go capture holdout pages that had
 * already been captured. A status page that understates the work is not a safe
 * kind of stale; it is the document a reviewer reads first.
 *
 * So every number and every status here is DERIVED, through the same pure
 * functions the dashboard and `verify:matrix` use. The prose is authored; the
 * facts inside it are interpolated. `--check` makes staleness a failing command
 * rather than something you notice in a review.
 */
import { readFileSync, writeFileSync, mkdirSync, existsSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import {
  buildRequirementMatrix,
  deriveBrowserMatrix,
  computeFinalStatus,
  readSavedBrowserCells,
  readModelCandidates,
  modelSweepFinding,
  detectorFindings,
  detectorAgreement,
  candidateResolutions,
  computeKnee,
  nextStepsFor,
  compareWorkloads,
  describeWorkload,
  workloadLabel,
  isSupersededFixture,
  normalizeEol,
  withEolOf,
  HOLDOUT_MIN_PAGES,
  type VerificationEvidence,
  type RequirementRow,
  type SimilarityMargins,
} from "./browser/verify-core.js";
import {
  personToFaceRegion,
  DEFAULT_FACE_ROI_PADDING,
  MEDIAPIPE_SHORT_RANGE_INPUT,
} from "../src/index.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..", "..", "..");
const MANIFEST = path.resolve(HERE, "results", "verification-manifest.json");
const OUT = path.resolve(REPO_ROOT, "docs", "vision", "role4-status.md");
const check = process.argv.slice(2).includes("--check");

const rel = (abs: string) => path.relative(REPO_ROOT, abs).split(path.sep).join("/");

if (!existsSync(MANIFEST)) {
  console.error(`[status:doc] no manifest at ${rel(MANIFEST)} — run: npm run evidence:collect`);
  process.exit(1);
}

const manifest = JSON.parse(readFileSync(MANIFEST, "utf8")) as {
  artifacts?: VerificationEvidence["artifacts"];
};

/**
 * Artifacts only, `browser: "node"` — the same floor `verify:matrix` prints. A
 * fabricated live block here would promote rows this script cannot witness.
 */
const evidence: VerificationEvidence = {
  runtime: { browser: "node", webgpuPresent: false, userAgent: `node ${process.version}` },
  artifacts: manifest.artifacts,
};

const A = manifest.artifacts ?? {};
const rows = buildRequirementMatrix(evidence);
const cells = deriveBrowserMatrix(evidence);
const finalStatus = computeFinalStatus(rows);
const savedCells = readSavedBrowserCells(evidence).filter((c) => !c.embedded);
const candidates = readModelCandidates(evidence);
const count = (s: string) => rows.filter((r) => r.status === s).length;

/** `data` if the artifact is actually on disk, else null. Never `??` on a ref. */
function data<T>(ref: { exists?: boolean; data?: T | null } | undefined): T | null {
  return ref?.exists ? ref.data ?? null : null;
}

const ctx = data(A.contextEval);
const vit = data(A.vitEval);
const stress = data(A.stressEval);
const holdout = data(A.holdoutEval);
const sweep = data(A.sweep);
const roi = data(A.roiBench);
const ocr = data(A.ocrEval);

/** Markdown-table-safe: no pipes, no newlines. */
const cell = (v: unknown) =>
  String(v ?? "—").replace(/\|/g, "\\|").replace(/\s+/g, " ").trim();
const n = (v: number | null | undefined, d = 4) =>
  typeof v === "number" && Number.isFinite(v) ? String(Number(v.toFixed(d))) : "—";
const msf = (v: number | null | undefined) =>
  typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(1)} ms` : "—";
/**
 * Fixed-width score, trailing zeros kept. `n()` trims them (1.000 → "1"), which
 * is right in prose and wrong in a column of scores where "1" next to "0.917"
 * reads like a different unit.
 */
const fx = (v: number | null | undefined, d = 3) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—";
/**
 * First sentence of an evidence string — enough for a table cell.
 *
 * A hard cut is marked with an ellipsis. Without it a truncation is invisible,
 * and an invisible truncation is not a formatting nit: the browser-cell evidence
 * strings end in their workload clause, so the cut silently deleted the
 * "superseded fixture" warning and left four caveated cells reading as clean.
 */
const first = (s: string) => {
  const m = /^(.{0,180}?[.!?])(\s|$)/s.exec(s);
  if (m) return cell(m[1]);
  return s.length > 180 ? `${cell(s.slice(0, 180))}…` : cell(s);
};

/** The doc's date is the manifest's, not today's, so --check is deterministic. */
const asOf = new Date(statSync(MANIFEST).mtimeMs).toISOString().slice(0, 10);

const out: string[] = [];
const w = (...lines: string[]) => out.push(...lines);

// --- 0. header -------------------------------------------------------------

w(
  `<!-- GENERATED by packages/vision/benchmarks/status-doc.ts — do not edit by hand.`,
  `     Regenerate: cd packages/vision && npm run evidence:collect && npm run status:doc`,
  `     Verify freshness: npm run status:doc -- --check -->`,
  ``,
  `# Role 4 — Local Vision: status`,
  ``,
  `**Owner:** Role 4 (Local Vision Engineer) · **Package:** \`packages/vision/\``,
  `**Scored deliverable:** metric 1, *accuracy of visual context from screen* (25% — the`,
  `largest single weight). Also moves metric 4 (client resource utilization, 20%) and`,
  `metric 5 (end-to-end latency, 15%).`,
  ``,
  `**As of ${asOf}:** \`${finalStatus}\` — ${count("PASS")} PASS · ${count(
    "PARTIAL"
  )} PARTIAL · ${count("NOT_VERIFIED")} NOT_VERIFIED across R1–R${rows.length}.`,
  ``,
  `Nothing on this page is hand-copied — this file is generated from`,
  `\`${rel(MANIFEST)}\` by the same pure functions the`,
  `dashboard uses, and \`npm run status:doc -- --check\` fails if it has drifted:`,
  ``,
  "```bash",
  `cd packages/vision && npm run evidence:collect && npm run status:doc`,
  "```",
  ``,
  `Those statuses are the **floor** — what is reachable from artifacts alone. Rows`,
  `that need a model executing inside a page can only improve from there, never`,
  `degrade, because \`buildRequirementMatrix()\` is the same code in both places.`,
  ``,
  `---`,
  ``
);

// --- 1. what is shipped (authored prose; the module list is the contract) ---

w(
  `## 1. What is shipped`,
  ``,
  `| Stage | Module | What it answers |`,
  `| --- | --- | --- |`,
  `| Object/UI detection | \`src/vision-engine.ts\` | ONNX detector via transformers.js; WebGPU → WASM → CPU resolution |`,
  `| Text | \`src/ocr.ts\` | Tesseract line + word spans |`,
  `| Faces | \`src/face-detection.ts\`, \`src/mediapipe-face.ts\` | candidate face boxes for Role 5 |`,
  `| Page type from pixels | \`src/vit-classifier.ts\` | zero-shot MobileCLIP-S0 vision tower |`,
  `| Prompt bank | \`src/data/page-type-embeddings.ts\` | ${
    vit?.textBank?.prompts ?? 21
  } prompts, dim ${vit?.textBank?.dim ?? 512}, precomputed offline |`,
  `| ROI routing | \`src/roi.ts\` | pad → merge → clamp → cap → crops; opt-in via \`perceive({roi})\` |`,
  `| Fusion | \`src/perception.ts\` | one \`PerceptionResult\` with per-stage timings |`,
  `| **Metric 1** | \`src/screen-state.ts\` | \`ScreenState\`: page type, facts, interactive inventory, headings, summary |`,
  `| Agent wire shape | \`src/visual-context.ts\` | \`VisualContext\` with \`v_N\` ids, never selectors |`,
  ``,
  `The pipeline runs entirely on-device. \`src/\` imports no \`node:\` builtin and never`,
  `imports from \`benchmarks/\` — the esbuild \`noNodeBuiltins\` plugin fails the browser`,
  `build if that ever regresses.`,
  ``,
  `### Role boundary (R10, ${rows.find((r) => r.id === "R10")?.status ?? "—"})`,
  ``,
  `Role 4 answers **"what is visually present?"**. Role 5 (Privacy) answers **"what is`,
  `sensitive, and what may be transmitted?"**. \`perceive()\` returns`,
  `\`VisionDetection[]\` and no \`RedactionType\` — \`sensitive_candidate\` is a *detection`,
  `type*, not a verdict. Reports and logs carry no pixels and no recognized OCR text.`,
  ``,
  `---`,
  ``
);

// --- 2. how metric 1 is scored + provenance tiers --------------------------

w(
  `## 2. How metric 1 is scored, and what each number may claim`,
  ``,
  `\`summarizeScreen()\` produces a \`ScreenState\`; the harness scores it against`,
  `hand-written labels on four axes and combines them with fixed weights —`,
  `**page type 0.35 · facts 0.25 · interactive inventory 0.20 · key text 0.20**.`,
  `Page type carries the most weight because it is the field a downstream agent`,
  `branches on.`,
  ``,
  `Provenance is part of the result. A score on pages this team wrote measures the`,
  `implementation; only a score on pages nobody here wrote measures generalization.`,
  `All three tiers are reported separately and never averaged together:`,
  ``,
  `| Tier | Corpus | Pages | Authored by | What the number may claim |`,
  `| --- | --- | --- | --- | --- |`,
  `| 1 | \`bench/context-eval/\` | ${
    ctx?.pages ?? "—"
  } | this team (dev/tuning) | the pipeline works end to end |`,
  `| 2 | \`benchmarks/stress-corpus.ts\` | ${
    stress?.pageCount ?? "—"
  } | this team, adversarially | robustness to unseen wording and layout |`,
  `| 3 | \`bench/holdout/\` | ${holdout?.pageCount ?? "—"} | **third parties** (${cell(
    holdout?.provenance ?? "not captured"
  )}) | generalization to a real distribution |`,
  ``,
  `Tier 3 is the only real-world metric-1 number in this repo. The floor for a PASS`,
  `is \`HOLDOUT_MIN_PAGES = ${HOLDOUT_MIN_PAGES}\` pages — below that one label call`,
  `swings page-type accuracy by tens of points. Labels are pinned by sha256`,
  `\`${cell(
    holdout?.labelsSha256?.slice(0, 16) ?? "—"
  )}…\` inside the artifact, so a label edited after seeing a score stays visible`,
  `across runs. The pages themselves are gitignored: third-party screenshots are not`,
  `ours to redistribute.`,
  ``,
  `---`,
  ``
);

// --- 3. tier 1: the development corpus -------------------------------------

/** The per-condition shape shared by the ViT ablation and both generalization sets. */
type Cond = {
  pages?: number;
  pageTypeAccuracy?: number;
  meanFactAccuracy?: number;
  meanInteractiveRecall?: number;
  meanKeyTextRecall?: number;
  metric1Score?: number;
};

const CONDLABEL: Record<string, string> = {
  heuristic: "lexicon heuristic only",
  vit: "zero-shot ViT (gated)",
  fused: "fused — the shipped default",
  ocrBlindVit: "ViT alone, OCR withheld",
};

/** One ablation table. Rows appear only for conditions the artifact actually has. */
function condTable(conds: Record<string, Cond | undefined> | undefined): string[] {
  const keys = ["heuristic", "vit", "fused", "ocrBlindVit"].filter((k) => conds?.[k]);
  if (!keys.length) return [`_No condition breakdown in this artifact._`];
  return [
    `| Condition | Page type | Facts | Interactive | Key text | **Metric 1** |`,
    `| --- | --- | --- | --- | --- | --- |`,
    ...keys.map((k) => {
      const c = conds![k]!;
      return `| ${CONDLABEL[k] ?? k} | ${n(c.pageTypeAccuracy)} | ${n(
        c.meanFactAccuracy
      )} | ${n(c.meanInteractiveRecall)} | ${n(c.meanKeyTextRecall)} | **${n(
        c.metric1Score
      )}** |`;
    }),
  ];
}

const r3 = rows.find((r) => r.id === "R3")?.status ?? "—";

w(`## 3. Metric 1 — tier 1, the development corpus (R3, ${r3})`, ``);

if (ctx) {
  w(
    `| Sub-score | Weight | Value |`,
    `| --- | --- | --- |`,
    `| Page type | 0.35 | ${n(ctx.pageTypeAccuracy)} |`,
    `| Facts (5 booleans) | 0.25 | ${n(ctx.meanFactAccuracy)} |`,
    `| Interactive recall | 0.20 | ${n(ctx.meanInteractiveRecall)} |`,
    `| Key-text recall | 0.20 | ${n(ctx.meanKeyTextRecall)} |`,
    `| **Composite (metric 1)** | — | **${n(ctx.metric1Score)}** |`,
    ``,
    `Per page (${ctx.pages} total): ${(ctx.perPage ?? [])
      .map((p) => `\`${cell(p.id ?? p.image)}\` ${n(p.score)}`)
      .join(" · ")}.`,
    ``,
    `This is a **tuning** number. It is here because a pipeline that cannot score`,
    `high on pages written for it is broken, not because it demonstrates`,
    `generalization — sections 4 and 5 are for that.`,
    ``
  );
} else {
  w(`_No \`context-eval\` artifact on disk — run \`npm run context:eval\`._`, ``);
}

w(`---`, ``);

// --- 4. tier 2: the adversarial corpus -------------------------------------

const r16 = rows.find((r) => r.id === "R16")?.status ?? "—";

w(`## 4. Metric 1 — tier 2, the adversarial corpus (abstain gate, R16 ${r16})`, ``);

if (stress) {
  const pt = stress.pageTypeAccuracy ?? {};
  w(
    `${stress.pageCount ?? "?"} pages authored specifically to defeat the screen-state`,
    `lexicons: unseen vocabulary, unseen layouts, cross-class decoy words, and one page`,
    `whose correct answer is \`unknown\`. Provenance \`${cell(
      stress.provenance
    )}\` — still this team's pages, so this measures robustness to wording and layout,`,
    `not real-world distribution.`,
    ``,
    ...condTable(stress.conditions),
    ``,
    `Page type goes **${n(pt.heuristic)} → ${n(
      pt.vit
    )}** when the image model is allowed to speak. The abstain gate fired on`,
    `**${stress.abstainedCount ?? "?"} of ${stress.pageCount ?? "?"}** pages: raw ViT`,
    `page-type accuracy is ${n(pt.vitRaw)} and gated is ${n(
      pt.vit
    )}, which is the gate's whole contribution — declining to answer beats answering`,
    `wrongly, because a wrong page type is the field the agent branches on.`,
    ``
  );
} else {
  w(`_No \`stress-eval\` artifact on disk — run \`npm run stress:eval\`._`, ``);
}

w(`---`, ``);

// --- 5. tier 3: the third-party holdout ------------------------------------

const r15 = rows.find((r) => r.id === "R15")?.status ?? "—";

w(`## 5. Metric 1 — tier 3, the third-party holdout (R15, ${r15})`, ``);

if (holdout) {
  const pt = holdout.pageTypeAccuracy ?? {};
  const c = holdout.conditions ?? {};
  const vitM = c.vit?.metric1Score;
  const fusedM = c.fused?.metric1Score;
  w(
    `**${holdout.pageCount ?? "?"} pages captured from software this team did not`,
    `write** (\`${cell(holdout.provenance)}\`, floor ${HOLDOUT_MIN_PAGES}). Labels are`,
    `hand-written from the image before any pipeline runs. This is the only metric-1`,
    `number here scored on a real-world distribution, and the numbers are lower than`,
    `tiers 1–2 — which is the point of having it.`,
    ``,
    ...condTable(c),
    ``,
    `Page type **${n(pt.heuristic)} → ${n(
      pt.fused
    )}** and metric 1 **${n(c.heuristic?.metric1Score)} → ${n(
      fusedM
    )}** once the image model is in the loop. That delta is the answer to "isn't this`,
    `just OCR with extra steps?" — on pages the lexicons never saw, the lexicons alone`,
    `get page type right ${n(pt.heuristic)} of the time.`,
    ``,
    typeof vitM === "number" && typeof fusedM === "number" && vitM > fusedM
      ? [
          `**Reported, not corrected:** the ViT *alone* scores higher here than the shipped`,
          `fused default (${n(vitM)} vs ${n(fusedM)}; page type ${n(pt.vit)} vs ${n(
            pt.fused
          )}). \`DEFAULT_VIT_FUSION_WEIGHT\` was deliberately **not** re-tuned on this`,
          `set: picking a weight here would convert the only generalization set into a`,
          `tuning set and leave no generalization number at all. The honest form of this`,
          `result is to publish it and leave the weight where the tier-1/tier-2 reasoning`,
          `put it.`,
        ].join("\n")
      : "",
    ``,
    `Read the OCR-withheld row as a **pair**: page type ${n(
      pt.ocrBlindVit
    )} — the strongest page-type row on this set — with composite ${n(
      c.ocrBlindVit?.metric1Score
    )}, the weakest, because interactive and key-text recall are 0 by construction when`,
    `text is withheld. Abstained on ${holdout.abstainedCount ?? "?"} of ${
      holdout.pageCount ?? "?"
    }.`,
    ``
  );
} else {
  w(
    `_No \`holdout-eval\` artifact on disk — capture pages per \`bench/holdout/README.md\``,
    `then run \`npm run holdout:label && npm run holdout:eval\`._`,
    ``
  );
}

w(`---`, ``);

// --- 6. does the image model earn its place (the OCR-blind control) --------

const r14 = rows.find((r) => r.id === "R14")?.status ?? "—";

w(
  `## 6. Does the image model earn its place? (R14, ${r14})`,
  ``,
  `The fair objection to "local vision" in a browser agent is that OCR plus a`,
  `keyword lexicon would do the same job. The control for that is to **withhold OCR`,
  `text entirely** and ask both signals for a page type from pixels alone — the`,
  `canvas/WebGL condition, where there is no text layer to read.`,
  ``
);

if (vit?.pageTypeAccuracy) {
  const p = vit.pageTypeAccuracy;
  w(
    `| Condition (page type, tier 1) | Lexicon heuristic | Zero-shot ViT |`,
    `| --- | --- | --- |`,
    `| OCR text available | ${n(p.heuristic)} | ${n(p.vit)} |`,
    `| **OCR text withheld** | **${n(p.ocrBlindHeuristic)}** | **${n(p.ocrBlindVit)}** |`,
    ``,
    `With text withheld the lexicon scores ${n(
      p.ocrBlindHeuristic
    )} and the image model still scores ${n(
      p.ocrBlindVit
    )}. That is the measurement, not the assertion, that the ViT is doing work OCR`,
    `cannot do — and it is why \`src/vit-classifier.ts\` is not optional.`,
    ``,
    `Model \`${cell(vit.model)}\` at \`${cell(vit.dtype)}\` on \`${cell(
      vit.backend
    )}\`, ${msf(vit.latency?.perImageMedianMs)} median per image. Fusion weight ${n(
      vit.config?.fusionWeight,
      2
    )}, abstain floor ${n(vit.config?.minSimilarity, 2)} raw similarity /`,
    `${n(vit.config?.minConfidence, 2)} softmax.`,
    ``,
    `Two design consequences worth stating outright:`,
    ``,
    `- **The CLIP text tower is never downloaded.** ${
      vit.textBank?.prompts ?? 21
    } prompt embeddings (dim ${
      vit.textBank?.dim ?? 512
    }, fp32) are precomputed offline into \`src/data/page-type-embeddings.ts\`, so the`,
    `  text encoder's weights never reach a client. \`npm run vit:embeddings\` is the only`,
    `  script that fetches it, and its output is committed.`,
    `- **int8 destroys this model.** Quantizing a metric-learning embedding model wrecks`,
    `  its geometry — measured 1/6 page types at q8 versus 6/6 at fp32. Hence`,
    `  \`defaultVitDtypeFor\`: fp32 on CPU/WASM, fp16 only on WebGPU. See section 9 for`,
    `  the same lesson measured in the opposite direction on the detector.`,
    ``
  );
} else {
  w(`_No \`vit-ablation\` artifact on disk — run \`npm run vit:eval\`._`, ``);
}

w(`---`, ``);

// --- 7. text layer quality -------------------------------------------------

/**
 * Deliberately NOT tagged with a requirement id. No row in R1–R16 scores OCR on
 * its own: the text layer is scored *through* metric 1's key-text component, so
 * the honest attribution is R3/R8, both of which already have their own section.
 * A `rows.find(r => /\bOCR\b/.test(r.requirement))` used to stand here and it
 * matched R14 — the OCR-*withheld* control in section 6 — which labelled this
 * section with the status of a row that measures the opposite thing.
 */
const rKeyText = ["R3", "R8"]
  .map((id) => rows.find((r) => r.id === id))
  .filter((r): r is RequirementRow => Boolean(r));

w(
  `## 7. Text layer quality (scored through metric 1's key-text term)`,
  ``,
  `Word-level OCR quality has no requirement row of its own; it reaches the scorecard`,
  `as the key-text component of metric 1 — ${rKeyText
    .map((r) => `${r.id} ${r.status}`)
    .join(", ")}.`,
  ``
);

if (ocr) {
  const o = ocr.overall;
  w(
    `| Word-level metric | Value |`,
    `| --- | --- |`,
    `| Precision | ${n(o.precision)} |`,
    `| Recall | ${n(o.recall)} |`,
    `| F1 | ${n(o.f1)} |`,
    `| Mean CER | ${n(ocr.meanCER)} |`,
    ``,
    `${o.truePositives ?? "?"} true positives, ${o.falsePositives ?? "?"} false`,
    `positives, ${o.falseNegatives ?? "?"} false negatives. Precision ${n(
      o.precision
    )} is a statement about a synthetic corpus with crisp glyphs, not about a photo of`,
    `a screen; mean CER ${n(
      ocr.meanCER
    )} is the honest counterweight — the characters inside a matched word are not`,
    `perfect, which is exactly why key-text recall is scored on normalized tokens and`,
    `why no recognized text is ever written into a report.`,
    ``
  );
} else {
  w(`_No \`ocr-eval\` artifact on disk — run \`npm run ocr:eval\`._`, ``);
}

w(`---`, ``);

// --- 8. resolution sweep ---------------------------------------------------

const r6 = rows.find((r) => r.id === "R6")?.status ?? "—";

w(`## 8. Resolution sweep — accuracy against latency and heap (R6, ${r6})`, ``);

if (sweep?.points?.length) {
  const knee = computeKnee(sweep.points);
  w(
    `| Scale | Resolution | Metric 1 | Median latency | Mean latency | Peak heap |`,
    `| --- | --- | --- | --- | --- | --- |`,
    ...sweep.points.map(
      (p) =>
        `| ${knee && p.scale === knee.scale ? `**${p.scale}x**` : `${p.scale}x`} | ${cell(
          p.resolution ?? (p.width && p.height ? `${p.width}x${p.height}` : "—")
        )} | ${n(p.metric1Score)} | ${msf(p.latencyMsMedian)} | ${msf(
          p.latencyMsMean
        )} | ${p.peakHeapMB ?? "—"} MB |`
    ),
    ``,
    knee
      ? [
          `**Knee: ${knee.scale}x** — the cheapest scale still within 0.005 of the best`,
          `accuracy on this sweep (${n(knee.metric1Score)} at ${msf(
            knee.latencyMsMedian
          )}). Note that \`knee\` is not a stored field: \`computeKnee()\` derives it from`,
          `the points, so it cannot disagree with the table above it.`,
        ].join("\n")
      : "",
    ``,
    `Accuracy and heap are deterministic for a given input; **median latency is`,
    `wall-clock and moves several ms between runs**, so it is not quotable to 0.1 ms`,
    `across re-runs. Above ${knee?.scale ?? 0.75}x more pixels buy no accuracy at all`,
    `and cost latency monotonically — the sweep's actual product is permission to`,
    `downscale.`,
    ``,
    `Charts (regenerated by the same script): \`packages/vision/benchmarks/results/sweep-accuracy-vs-latency.svg\`,`,
    `\`…/sweep-accuracy-vs-resource.svg\`.`,
    ``
  );
} else {
  w(`_No \`sweep\` artifact on disk — run \`npm run sweep\`._`, ``);
}

w(`---`, ``);

// --- 9. model-size sweep ---------------------------------------------------

const r7 = rows.find((r) => r.id === "R7")?.status ?? "—";

w(`## 9. Model-size sweep — every candidate measured (R7, ${r7})`, ``);

if (candidates.length) {
  w(
    `One \`node-*.json\` per (model, dtype), all on the same machine against the same`,
    `screenshot, smallest first:`,
    ``,
    `| Model | dtype | Size | Warm median | Peak heap | CPU share | GPU bytes | det/frame |`,
    `| --- | --- | --- | --- | --- | --- | --- | --- |`,
    ...candidates.map(
      (c) =>
        `| \`${cell(c.model)}\` | ${cell(c.dtype)} | ${c.sizeMB ?? "—"} MB | ${msf(
          c.warmMedianMs
        )} | ${c.peakHeapMB ?? "—"} MB | ${
          c.cpuPercent === null ? "—" : `${c.cpuPercent}%`
        } | ${c.gpuMemMB === null ? "not exposed" : `${c.gpuMemMB} MB`} | ${
          c.detectionCountAvg ?? "—"
        } |`
    ),
    ``,
    modelSweepFinding(candidates) ?? "",
    ``,
    `Two things this table is careful not to say. **GPU bytes-in-use is "not exposed"`,
    `on every row because no runtime exposes it** — WebGPU offers adapter limits, not a`,
    `VRAM analogue of \`performance.memory\` — so the column is empty rather than`,
    `estimated. And \`det/frame\` is COCO object count on a rendered UI screen: a`,
    `screenshot of a settings page contains no COCO classes, so 0–1 is the correct`,
    `answer and **not** a metric-1 score. Metric 1 on every corpus here is carried by`,
    `OCR and the ViT (sections 3–6), which is why detector choice is a metric-4`,
    `decision on this workload rather than a metric-1 one.`,
    ``,
    `Heap and CPU share are Node measurements. Inside a page only Chromium exposes a JS`,
    `heap at all and no browser exposes CPU share, so the browser column of this axis is`,
    `section 10's cell table — which names the candidate per cell without pretending to`,
    `carry heap or CPU with it.`,
    ``
  );
} else {
  w(
    `_No \`node-*.json\` candidates on disk — add one with_`,
    `\`MODEL=Xenova/yolos-tiny DTYPE=q8 npm run bench:node\`.`,
    ``
  );
}

w(`---`, ``);

// --- 10. browser x backend cells -------------------------------------------

const embeddedCells = readSavedBrowserCells(evidence).filter((c) => c.embedded);
const r9 = rows.find((r) => r.id === "R9")?.status ?? "—";

w(
  `## 10. Browser × backend matrix (R9 latency budget, ${r9})`,
  ``,
  `Both target browsers are required by the evaluation, and each cell proves itself`,
  `only. A Chrome capture can never fill a Firefox cell (one file per cell, by`,
  `construction) and a resolved WebGPU backend can never fill a WASM cell.`,
  ``,
  `| Browser | Backend | Status | Provenance | Detail |`,
  `| --- | --- | --- | --- | --- |`,
  ...cells.map(
    (c) =>
      `| ${cell(c.browser)} | ${cell(c.backend)} | ${c.status} | ${c.provenance} | ${first(
        c.detail
      )} |`
  ),
  ``
);

if (savedCells.length) {
  w(
    `Measured, from the saved cell artifacts:`,
    ``,
    `| Cell | Detector | Warm median | ViT | Page type | JS heap |`,
    `| --- | --- | --- | --- | --- | --- |`,
    ...savedCells
      .slice()
      .sort((a, b) => `${a.browser}/${a.backend}`.localeCompare(`${b.browser}/${b.backend}`))
      .map((c) => {
        const d = c.data;
        const heap = d.resource?.exposed
          ? `${d.resource.jsHeapUsedMB ?? "—"} MB`
          : "not exposed";
        return `| ${cell(c.browser)}/${cell(c.backend)} | \`${cell(
          d.detector?.model
        )}\` | ${msf(d.detector?.warmMedianMs)} | ${msf(d.vit?.warmMedianMs)} | ${cell(
          d.vit?.pageType
        )} | ${heap} |`;
      }),
    ``,
    `JS heap is Chromium-only: \`performance.memory\` does not exist in Firefox, so`,
    `every Firefox row reads "not exposed" rather than borrowing Chrome's number.`,
    `R9's under-2 s budget is judged on the best proven configuration per browser, and`,
    `the WASM fallback is reported as over budget rather than hidden — a fallback that`,
    `is 7× slower is a real property of the product, not a footnote.`,
    ``
  );
}

if (embeddedCells.length) {
  w(
    `${embeddedCells.length} additional cell artifact(s) came from an **embedded`,
    `Chromium** runtime (\`chromium-embedded\`). Those are kept and shown as PARTIAL on`,
    `the Chrome row, never as PASS: an Electron/WebView shell runs the same Blink+Dawn`,
    `stack but nobody opened Chrome for it, and claiming otherwise is the exact kind of`,
    `cell-filling this matrix exists to prevent.`,
    ``
  );
}

w(`---`, ``);

// --- 11. ROI routing, measured ---------------------------------------------

const r5 = rows.find((r) => r.id === "R5")?.status ?? "—";

w(`## 11. ROI routing — measured, both signs (R5, ${r5})`, ``);

if (roi) {
  w(
    `\`src/roi.ts\` pads → merges → clamps → caps candidate regions into crops, opt-in via`,
    `\`perceive({roi})\`. Measured on \`${cell(roi.runtime)}\` / \`${cell(
      roi.backend
    )}\` with \`${cell(roi.model)}\` ${cell(roi.dtype)}, ${
      roi.runsPerCondition ?? "?"
    } runs per condition; candidates from ${cell(roi.candidateSource)}.`,
    ``,
    `| Stage | Scenario | Coverage | Median stage | vs full frame | Pixels | Wins |`,
    `| --- | --- | --- | --- | --- | --- | --- |`,
    ...(roi.aggregates ?? []).map(
      (a) =>
        `| ${cell(a.stage)} | ${cell(a.scenario)} | ${
          typeof a.meanCoverage === "number" ? `${(a.meanCoverage * 100).toFixed(1)}%` : "—"
        } | ${msf(a.medianStageMs)} | ${
          typeof a.latencyRatio === "number" ? `${n(a.latencyRatio, 3)}x` : "baseline"
        } | ${
          typeof a.pixelRatio === "number" ? `${(a.pixelRatio * 100).toFixed(1)}%` : "—"
        } | ${a.wins ? "**yes**" : "no"} |`
    ),
    ``,
    `Verdict from the artifact: ${cell(roi.verdict)}.`,
    ``,
    `**The negative result is the interesting one.** \`detector/roi-all\` is *slower* than`,
    `one full-frame pass while processing a small fraction of the pixels, because the`,
    `detector's image processor normalizes the **shortest** edge (yolos-tiny 512/1333,`,
    `detr-resnet-50 800/1333): a small wide crop gets **upscaled** past the downscaled`,
    `full frame. So ROI is not a blanket "process less, spend less" win. It pays for the`,
    `**temporal** case — re-run one changed region — which is why it is opt-in and why`,
    `\`roiSkippedReason\` exists rather than a silent fallback.`,
    ``,
    ...(roi.caveats ?? []).map((c) => `- ${cell(c)}`),
    ``
  );
} else {
  w(
    `_No \`roi-bench\` artifact on disk — run \`npm run roi:bench\`. Without it R5 stays`,
    `PARTIAL: the ROI latency claim is either measured or it is not made._`,
    ``
  );
}

w(`---`, ``);

// --- 12. the requirement matrix --------------------------------------------

w(
  `## 12. Requirement matrix R1–R${rows.length}`,
  ``,
  `Derived by \`buildRequirementMatrix()\` from artifacts only. Evidence strings are`,
  `truncated to their first sentence here; \`npm run verify:matrix -- --full\` prints`,
  `all of them, and \`-- --json\` emits the same rows for CI.`,
  ``,
  `| Row | Requirement | Status | Source | Evidence (first sentence) |`,
  `| --- | --- | --- | --- | --- |`,
  ...rows.map(
    (r) =>
      `| ${r.id} | ${cell(r.requirement)} | ${
        r.status === "PASS" ? "**PASS**" : r.status
      } | ${cell(r.source)} | ${first(r.evidence)} |`
  ),
  ``,
  `**${count("PASS")} PASS · ${count("PARTIAL")} PARTIAL · ${count(
    "NOT_VERIFIED"
  )} NOT_VERIFIED → \`${finalStatus}\`.**`,
  ``,
  `\`computeFinalStatus()\` returns \`VERIFIED\` only when every applicable row is PASS.`,
  `It is never optimistic, and it is the same function the dashboard calls.`,
  ``
);

/**
 * Why a full-frame BlazeFace pass reports 0 on an image DETR finds a person in —
 * computed from the artifacts, never typed.
 *
 * An earlier hand-written version of this paragraph quoted "a 138x150 px face …
 * arrives as ~9x18 px". The arithmetic was right and the subject was wrong: 138x150
 * is the PERSON box, and the head inside it is under half that, so the sentence
 * overstated by 2x what BlazeFace actually gets. That is the exact failure
 * `detectorFindings` was written to stop, so this reuses the same discipline: read
 * `topDetection` off disk, push it through the shipped `personToFaceRegion` and the
 * shipped padding default, and print the result. If the fixture changes, or the head
 * fractions change, the sentence changes with them.
 *
 * Returns `[]` when no node artifact carries a box, so the caller prints the
 * mechanism without inventing numbers for it.
 */
function r4ZeroArithmetic(): string[] {
  const N = MEDIAPIPE_SHORT_RANGE_INPUT;
  // Strongest box on record. Confidence order, so the sentence cites the finding a
  // reader would call the detector's answer.
  const src = candidates
    .filter((c) => c.topDetection?.bbox && c.resolution)
    .sort((a, b) => (b.topDetection!.confidence ?? 0) - (a.topDetection!.confidence ?? 0))[0];
  if (!src) {
    return [
      `> BlazeFace resizes its input to ~${N}x${N}, so only a face's FRACTION of the`,
      `> submitted image survives; a face that is a small part of a full screen arrives`,
      `> a few pixels across and is missed. No \`node-*.json\` on disk carries a`,
      `> \`topDetection.bbox\`, so the arithmetic for this fixture is not shown —`,
      `> re-run \`npm run bench:node\` on the default image to generate it.`,
    ];
  }
  const t = src.topDetection!;
  const [fw, fh] = src.resolution!;
  const person = t.bbox!;
  const [, , hw, hh] = personToFaceRegion(person);
  const pad = DEFAULT_FACE_ROI_PADDING;
  // The crop the planner would submit: the head region grown by the default
  // padding on all four sides, clamped to the frame as planRegions clamps it.
  const cw = Math.min(fw, hw + pad * 2);
  const ch = Math.min(fh, hh + pad * 2);
  const on = (side: number, whole: number) => Math.round((side / whole) * N);
  const r = (v: number) => Math.round(v * 10) / 10;
  const gain = Math.round(
    (on(hw, cw) * on(hh, ch)) / Math.max(1, on(hw, fw) * on(hh, fh))
  );
  return [
    `> BlazeFace resizes its input to ~${N}x${N}, so a face's absolute size is`,
    `> irrelevant — only its FRACTION of the submitted image survives the resize. The`,
    `> object detector does see a person on this frame: \`${src.model.split("/").pop()}\``,
    `> reports \`${t.type}\` at ${t.confidence} at \`[${person.join(", ")}]\``,
    `> (\`${src.path}\`), and \`personToFaceRegion\` puts the head in the top`,
    `> ${r(hw)}x${r(hh)} px of that box. Submitted as part of the ${fw}x${fh} frame,`,
    `> that head reaches BlazeFace as ~${on(hw, fw)}x${on(hh, fh)} px. Submitted as a`,
    `> crop of the same region with the default ${pad} px padding — ${r(cw)}x${r(ch)} px,`,
    `> ${r((cw * ch * 100) / (fw * fh))}% of the frame — it arrives as`,
    `> ~${on(hw, cw)}x${on(hh, ch)} px: ~${gain}x the tensor area, off the same pixels`,
    `> on disk. That is the whole mechanism, and it is why the crop is the fix while`,
    `> magnification is not — \`scale\` cancels out of a fraction.`,
  ];
}

/**
 * R4's zero, restated in full.
 *
 * The table shows first sentences, and R4's first sentence is "BlazeFace ran in a
 * browser: 0 face box(es)" — which reads like a clean result. The sentence that
 * says why that 0 is ambiguous is the one that gets cut. For every other row the
 * truncation costs detail; here it costs the MEANING of the number, because the
 * default fixture contains synthetic portraits and a full-frame pass at 1920x1080
 * cannot see them. So it is restated, and it deletes itself the moment a capture
 * carries a crop pass that resolves the ambiguity.
 */
const r4FaceCell = savedCells.find(
  (c) => c.data.face?.attempted === true && c.data.face?.available === true
);
const r4Roi = r4FaceCell?.data.face?.roi;
const r4RoiRan = !!r4Roi?.attempted && !r4Roi.skippedReason && !r4Roi.error;
if (r4FaceCell && (r4FaceCell.data.face?.count ?? 0) === 0 && !r4RoiRan) {
  w(
    `> **R4 is PASS on a zero, and the zero is not yet explained.** The capture`,
    `> carrying the row (\`${r4FaceCell.path}\`) recorded \`face.count: 0\` from a`,
    `> full-frame pass only. What that proves is the part no Node test can — BlazeFace`,
    `> loaded and executed in a real browser — and it is why the row is PASS. What it`,
    `> does **not** settle is whether the image contains a face.`,
    `>`,
    ...r4ZeroArithmetic(),
    `>`,
    `> \`perceive({ faceROI })\` closes the gap by re-running the detector on cropped`,
    `> head regions (unit-tested in \`tests/face-roi.test.ts\`); re-run the live face`,
    `> check in \`verification.html\` **after** the live vision check and save the`,
    `> cells to record it here as a measurement.`,
    ``
  );
}

w(
  `---`,
  ``
);

// --- 13. what is still open (derived, so it cannot go stale) ----------------

const openRows: RequirementRow[] = rows.filter(
  (r) => r.status !== "PASS" && r.status !== "NOT_APPLICABLE"
);
const steps = nextStepsFor(rows, cells);

w(`## 13. What is still open`, ``);

if (!openRows.length && cells.every((c) => c.status === "PASS")) {
  w(
    `Nothing. Every applicable row reads PASS from artifacts on disk, and all`,
    `${cells.length} browser × backend cells are proven. \`${finalStatus}\`.`,
    ``
  );
} else {
  w(
    `${openRows.length} row(s) are not PASS. This section is generated from those rows,`,
    `so it cannot tell you to do something that is already done:`,
    ``,
    `| Row | Requirement | Status | Why artifacts alone cannot close it |`,
    `| --- | --- | --- | --- |`,
    ...openRows.map(
      (r) => `| ${r.id} | ${cell(r.requirement)} | ${r.status} | ${cell(r.evidence)} |`
    ),
    ``,
    `**The steps that close them, in order:**`,
    ``,
    ...steps.map((s, i) => `${i + 1}. ${cell(s)}`),
    ``,
    "```bash",
    `cd packages/vision`,
    `npm run verify:build && npm run verify:serve`,
    `# open http://localhost:5599/benchmarks/verification.html in the browser that is missing`,
    `# run the checks, then "Save browser cells (JSON)" into benchmarks/results/`,
    `npm run evidence:collect && npm run status:doc && npm run verify:matrix`,
    "```",
    ``,
    `Note what is *not* here: no step involves editing this page. Every status above`,
    `moves by producing evidence, and this file is regenerated from it.`,
    ``
  );
}

w(`---`, ``);

// --- 14. limitations that are stated rather than worked around --------------

w(
  `## 14. Limitations, stated rather than worked around`,
  ``,
  `- **Browser GPU bytes-in-use cannot be measured.** WebGPU exposes adapter *limits*,`,
  `  not consumption; there is no VRAM analogue of \`performance.memory\`. Every`,
  `  \`gpuMemMB\` in section 9 is therefore empty rather than estimated.`,
  `- **Per-candidate heap and CPU share inside a page cannot be measured either.** Only`,
  `  Chromium exposes a JS heap, and no browser exposes CPU share, so the size/heap/CPU`,
  `  table is explicitly the Node sweep and section 10 carries the browser side.`,
  `- **Firefox reports no heap at all** — every Firefox cell says "not exposed" instead`,
  `  of inheriting Chrome's number.`,
  `- **The COCO object detector contributes almost nothing on rendered UI.** ${
    candidates.length
      ? `Measured ${Math.min(
          ...candidates.map((c) => c.detectionCountAvg ?? 0)
        )}–${Math.max(
          ...candidates.map((c) => c.detectionCountAvg ?? 0)
        )} detections per frame across the candidates`
      : "Measured near zero"
  } —`,
  `  a screenshot of a settings page has no COCO classes in it. That is a finding, and`,
  `  it is the reason a zero-shot ViT exists in this package rather than a claim that`,
  `  the detector reads the screen.`,
  `- **Tier 3 is ${holdout?.pageCount ?? "—"} pages.** Enough to clear the`,
  `  ${HOLDOUT_MIN_PAGES}-page floor and to separate the conditions, not enough for a`,
  `  tight confidence interval on a proportion. It is reported as the number of pages it`,
  `  is, and the label file is hashed so the scores cannot be quietly re-labelled.`,
  `- **ROI ratios are Node/CPU only.** Browser WebGPU has per-crop texture upload and`,
  `  kernel-launch costs that do not exist here; the artifact says so in its caveats.`,
  `- **Latency is wall-clock everywhere.** Accuracy and heap reproduce; medians move a`,
  `  few ms per run and are not quotable to 0.1 ms across re-runs.`,
  `- **Out of scope on purpose:** Role 4 makes no redaction or transmission decision`,
  `  (Role 5 owns that), and there is no prompt-injection defence here because the`,
  `  problem statement does not ask for one.`,
  ``,
  `---`,
  ``
);

// --- 15. hand-off surface + 16. how to reproduce ---------------------------

w(
  `## 15. Hand-off surface for the rest of the team`,
  ``,
  `| Consumer | Entry point | Shape |`,
  `| --- | --- | --- |`,
  `| Agent / orchestrator | \`perceptionToVisualContext()\`, \`toVisualContext({screen})\` | \`VisualContext\` — \`v_N\` ids, \`[x,y,w,h]\` device-pixel tuples, **never CSS selectors** |`,
  `| Role 5 (Privacy) | \`perceive()\` → \`VisionDetection[]\` | includes \`type:"face"\` and \`type:"sensitive_candidate"\` boxes; no \`RedactionType\`, no verdict |`,
  `| Anyone | \`validateVisualContext()\` | returns \`string[]\`; \`[]\` means the contract holds — it does not throw |`,
  ``,
  `\`packages/shared/interop.ts\` is owned by Role 1 and frozen 5 September; Role 4 does`,
  `not edit it and does not change \`VisionDetection\`. \`perceive()\` returns detections`,
  `and timings; there is no \`screenState\` field on \`PerceptionResult\` —`,
  `\`summarizeScreen()\` is called explicitly by whoever wants a \`ScreenState\`.`,
  ``,
  `---`,
  ``,
  `## 16. Reproducing every number on this page`,
  ``,
  "```bash",
  `cd packages/vision`,
  `npm ci`,
  ``,
  `npm test                 # ${"fast deterministic unit tests, DI fakes, no downloads"}`,
  `npm run typecheck`,
  ``,
  `npm run ocr:eval         # section 7`,
  `npm run context:eval     # section 3`,
  `npm run vit:eval         # section 6`,
  `npm run stress:eval      # section 4`,
  `npm run holdout:eval     # section 5 (needs bench/holdout/pages, gitignored)`,
  `npm run sweep            # section 8`,
  `MODEL=Xenova/detr-resnet-50 DTYPE=fp32 npm run bench:node   # one row of section 9`,
  `npm run roi:bench        # section 11`,
  ``,
  `npm run evidence:collect # rebuild the manifest from whatever is on disk`,
  `npm run status:doc       # regenerate THIS FILE`,
  `npm run verify:matrix    # section 12, live in a terminal`,
  "```",
  ``,
  `For the browser cells in section 10: \`npm run verify:build && npm run verify:serve\`,`,
  `open \`http://localhost:5599/benchmarks/verification.html\` in each browser, run the`,
  `checks, save the cells into \`benchmarks/results/\`, then \`evidence:collect\` again.`,
  `\`serve.mjs\` binds to 127.0.0.1 only.`,
  ``,
  `All fixtures are synthetic and non-PII. Third-party holdout pages and any local`,
  `photo used for the face check stay out of git by design.`,
  ``
);

// --- generated fragments inside the hand-written docs -----------------------

/**
 * The three long-form docs (`packages/vision/README.md`,
 * `docs/vision/browser-verification.md`, `docs/vision/eval-provenance.md`) are
 * hand-written and should stay that way: they explain *rules* — why a cell can
 * only prove itself, why tier 3 exists, what the abstain gate is for — and rules
 * do not go stale.
 *
 * Their **status snapshots** did go stale, and in the direction that understates
 * the work: "0 today" held-out pages after 17 were captured, "both Firefox cells
 * NOT_VERIFIED" after both were measured. So every number and status those pages
 * quote now lives between markers and is written by this script:
 *
 *     <!-- status:doc:begin <id> -->   …generated, do not edit…   <!-- status:doc:end <id> -->
 *
 * A missing marker is a hard error, not a skip: silently declining to fill a
 * region is how the stale text would come back.
 */
interface Fragment {
  id: string;
  file: string;
  render: () => string[];
}

const README = path.resolve(HERE, "..", "README.md");
const DOC_BROWSER = path.resolve(REPO_ROOT, "docs", "vision", "browser-verification.md");
const DOC_PROVENANCE = path.resolve(REPO_ROOT, "docs", "vision", "eval-provenance.md");
const DOC_MODELS = path.resolve(REPO_ROOT, "docs", "vision", "model-selection.md");

const GENERATED_NOTE = `<!-- generated by \`npm run status:doc\` — edit benchmarks/status-doc.ts, not this block -->`;

/** metric-1 (fused) for a tier, or "—" when that artifact is not on disk. */
const fusedM1 = (a: { conditions?: Record<string, Cond | undefined> } | null) =>
  n(a?.conditions?.fused?.metric1Score);

/**
 * Page-type accuracy as `k/n (ratio)`. A bare `1` in a column that used to read
 * `6/6` throws away the sample size, and the sample size is the whole argument
 * on tier 3 — 0.5882 on 17 pages and 0.5882 on 3 pages are not the same claim.
 */
const frac = (acc: number | null | undefined, pages: number | null | undefined) => {
  if (typeof acc !== "number" || !Number.isFinite(acc)) return "—";
  if (typeof pages !== "number" || !Number.isFinite(pages) || pages <= 0) return n(acc);
  return `${Math.round(acc * pages)}/${pages} (${n(acc)})`;
};

/**
 * Tier 1's row is read from the **ablation** artifact, not from
 * `bench/context-eval/results.json`. That file is the heuristic-only run, and on
 * tier 1 every condition ties at 0.9544 — so a heuristic number sitting in a
 * column headed "fused" would look right and mean something else. Same source
 * shape for all three tiers instead.
 */
const tierRows = (): string[] => [
  `| 1 | [\`bench/context-eval/\`](../../bench/context-eval/) | us (the tuning surface) | ${
    vit?.pageCount ?? ctx?.pages ?? "—"
  } | ${fusedM1(vit) === "—" ? n(ctx?.metric1Score) : fusedM1(vit)} |`,
  `| 2 | [\`benchmarks/stress-corpus.ts\`](benchmarks/stress-corpus.ts) | us, adversarially | ${
    stress?.pageCount ?? "—"
  } | ${fusedM1(stress)} |`,
  `| 3 | [\`bench/holdout/\`](../../bench/holdout/) | **someone else** | **${
    holdout?.pageCount ?? 0
  }** | **${fusedM1(holdout)}** |`,
];

/** The one sentence that used to say "tier 3 is empty". */
const tierVerdict = (): string[] => {
  const r15row = rows.find((r) => r.id === "R15");
  if (!holdout) {
    return [
      `Tiers 1 and 2 are both self-authored, so neither is a real-world generalization`,
      `number; tier 3 is the only route to one and it is **empty**, which is why R15`,
      `reads \`${r15row?.status ?? "—"}\`.`,
    ];
  }
  const thin = (holdout.pageCount ?? 0) < HOLDOUT_MIN_PAGES;
  return [
    `Tiers 1 and 2 are both self-authored, so neither is a real-world generalization`,
    `number. Tier 3 is, and it now holds **${holdout.pageCount} pages** captured from`,
    `software this team did not write${
      thin
        ? ` — still under the ${HOLDOUT_MIN_PAGES}-page floor, so R15 reads \`${r15row?.status}\` and the score is reported with that caveat.`
        : ` (floor ${HOLDOUT_MIN_PAGES}), so R15 reads \`${r15row?.status}\`.`
    }`,
    `Its labels are pinned by \`labelsSha256\` in the artifact, so a label edited after`,
    `seeing a score is visible across runs. The scores are **lower** than tiers 1–2,`,
    `which is the entire reason the tier exists.`,
  ];
};

/**
 * The re-capture prompt, emitted only while some cell still quotes a fixture the
 * repo no longer ships. Generated rather than written by hand so it disappears on
 * its own once the cells are re-captured — a hand-written version of this
 * paragraph would either outlive the problem or be deleted before it was fixed.
 */
const supersededCellNote = (): string[] => {
  const stale = cells.filter((c) => c.supersededWorkload);
  if (!stale.length) return [];
  const which = stale.map((c) => `${c.browser}/${c.backend}`).join(", ");
  return [
    ``,
    `> **${stale.length} of ${cells.length} cells were measured on a superseded default`,
    `> fixture.** The runs were real — a replaced image does not un-execute an ONNX`,
    `> graph — so the status stays \`PASS\`, but the latencies are no longer`,
    `> reproducible from this repository, because the image they were measured on is`,
    `> not in it. Re-run the procedure above for ${which} to make them reproducible.`,
  ];
};

/**
 * One row per `(browser, backend)` cell.
 *
 * `workload` is its own column rather than a clause inside the evidence string,
 * because the evidence string is truncated to fit and that clause was the first
 * thing to go — which is how four cells measured on a fixture the repo no longer
 * ships rendered here as unqualified `PASS`.
 */
const cellStatusRows = (): string[] =>
  cells.map(
    (c) =>
      `| ${cell(c.browser)} / ${cell(c.backend)} | \`${c.status}\` | ${
        c.supersededWorkload ? `**${cell(c.workload)}**` : cell(c.workload)
      } | ${first(c.detail)} |`
  );

const measuredCellRows = (): string[] => {
  if (!savedCells.length) return [`| — | — | — | — | — | _no saved cell artifacts on disk_ |`];
  return savedCells
    .slice()
    .sort((a, b) => `${a.browser}/${a.backend}`.localeCompare(`${b.browser}/${b.backend}`))
    .map((c) => {
      const d = c.data;
      const heap = d.resource?.exposed ? `${d.resource.jsHeapUsedMB ?? "—"} MB` : "not exposed";
      // The input is a column, not a footnote: these four rows are what gets
      // quoted as a WebGPU-vs-WASM ratio, and that division is only valid if the
      // rows share an input. Now the reader can check instead of assuming.
      const load = workloadLabel(d.image);
      return `| ${cell(c.browser)} | ${cell(c.backend)} | ${msf(d.detector?.warmMedianMs)} | ${msf(
        d.vit?.warmMedianMs
      )} | ${heap} | ${isSupersededFixture(d.image) ? `**${cell(load)}**` : cell(load)} |`;
    });
};

/**
 * The "needs real hardware" table. Each state is looked up from the matrix, so an
 * item cannot claim to be pending after its artifact landed.
 */
const manualStateRows = (): string[] => {
  const st = (id: string) => rows.find((r) => r.id === id)?.status ?? "—";
  /** Best proven configuration in one browser, or the reason there is none. */
  const per = (browser: string) => {
    const mine = savedCells.filter((c) => c.browser === browser);
    if (!mine.length) return `\`NOT_VERIFIED\` — no saved cell for ${browser} yet`;
    const best = mine.reduce((a, b) =>
      (a.data.detector?.warmMedianMs ?? Infinity) <= (b.data.detector?.warmMedianMs ?? Infinity)
        ? a
        : b
    );
    return `\`PASS\` — ${mine.length} cell(s); best ${msf(
      best.data.detector?.warmMedianMs
    )} on ${cell(best.backend)}`;
  };
  const holdoutState = holdout
    ? `${holdout.pageCount} page(s) → R15 \`${st("R15")}\`${
        (holdout.pageCount ?? 0) < HOLDOUT_MIN_PAGES ? ` (floor ${HOLDOUT_MIN_PAGES})` : ""
      }`
    : `**0 pages** → R15 \`${st("R15")}\`. Needs ≥ ${HOLDOUT_MIN_PAGES} (\`HOLDOUT_MIN_PAGES\`)`;
  return [
    `| Item | How | State |`,
    `| --- | --- | --- |`,
    `| Vision + ViT latency, **Chrome** | \`verification.html\` → run the sections → Save browser cells | ${per(
      "chrome"
    )} |`,
    `| Vision + ViT latency, **Firefox** | same, checking \`navigator.gpu\` first and recording what it returns | ${per(
      "firefox"
    )} |`,
    `| WebGPU vs WASM fallback | same harness, force each backend | ${
      savedCells.some((c) => c.backend === "webgpu") && savedCells.some((c) => c.backend === "wasm")
        ? `**measured in both** — see the spread in [role4-status.md](../../docs/vision/role4-status.md) §10`
        : `not captured on both backends yet`
    } |`,
    `| **GPU memory** (metric 4) | browser task manager / \`about:gpu\` while the harness runs | **not obtainable from any browser API** — reported as "not exposed", never estimated |`,
    `| Live **MediaPipe** face detector | click "Live face (MediaPipe)" in \`verification.html\`, then save cells | R4 \`${st(
      "R4"
    )}\`${
      st("R4") === "PASS" ? "" : " — the one row no Node run can close. Real faces are PII: local images only, never committed"
    } |`,
    `| Tier-3 held-out pages | \`capture.html\`, then \`npm run holdout:label\` → \`npm run holdout:eval\` | ${holdoutState} |`,
  ];
};

/**
 * One row per `(model, dtype)` candidate. The README used to quote a single
 * candidate as "the Node baseline", which reads as *the* number rather than one
 * point on a sweep the brief explicitly asks to see in full.
 */
const candidateRows = (): string[] => {
  if (!candidates.length) {
    return [
      `| — | — | — | — | — | — | — | — |`,
      ``,
      `_No \`node-*.json\` on disk — add one with_`,
      `\`MODEL=Xenova/yolos-tiny DTYPE=q8 npm run bench:node\`.`,
    ];
  }
  return [
    ...candidates.map(
      (c) =>
        `| \`${cell(c.model)}\` | ${cell(c.dtype)} | ${c.sizeMB ?? "—"} MB | ${msf(
          c.warmMedianMs
        )} | ${c.peakHeapMB ?? "—"} MB | ${
          c.cpuPercent === null ? "—" : `${c.cpuPercent}%`
        } | ${c.gpuMemMB === null ? "not exposed" : `${c.gpuMemMB} MB`} | ${
          c.detectionCountAvg ?? "—"
        } |`
    ),
    ``,
    ...(modelSweepFinding(candidates) ? [modelSweepFinding(candidates)!] : []),
  ];
};

/**
 * What each detector candidate finds on the committed fixture — generated, not
 * typed. The hand-written version of this paragraph named a `cell phone` box and
 * outlived the image it was measured on.
 */
const detectorFindingRows = (): string[] => {
  const findings = detectorFindings(candidates);
  if (!findings.length) {
    return [
      `| — | — | — | — | — |`,
      ``,
      `_No \`node-*.json\` on disk carries a \`topDetection\` — re-run_`,
      `\`npm run bench:node\` _for each candidate to regenerate this table._`,
    ];
  }
  const res = candidateResolutions(candidates);
  const where = res.length === 1 ? ` (${res[0]})` : ``;
  return [
    ...findings.map(
      (f) =>
        `| \`${cell(f.model)}\` | ${cell(f.dtype)} | \`${cell(f.type)}\` | ${
          f.confidence
        } | ${
          f.bbox
            ? `\`[${f.bbox.join(", ")}]\``
            : `_withheld — ${cell(f.bboxOmitted ?? "not recorded")}_`
        } | ${f.framePercent === null ? "—" : `${f.framePercent}%`} |`
    ),
    ``,
    `${detectorAgreement(findings) ?? ""} Read off the \`topDetection\` field of`,
    `each \`benchmarks/results/node-*.json\`${where}, so this table cannot outlive the`,
    `fixture it was measured on.`,
  ];
};

/**
 * WebGPU→WASM slowdown, computed per browser from the two cells. A single "26×"
 * from one embedded-Chromium pair used to be quoted in model-selection.md and
 * survived the arrival of four real cells whose spreads are nothing like it.
 *
 * Dividing two latencies is a claim that the workload was held constant, and the
 * cell file used to carry no way of checking that — `verification.html` lets the
 * operator load any local image. Four outcomes, in decreasing strength:
 *   same input        → the ratio, naming the input;
 *   one save          → the ratio, plus the shared save timestamp as the (weaker,
 *                       but on-disk) evidence that one session produced the pair;
 *   unrecorded, split → the ratio, labelled as resting on an assumption;
 *   different input   → no ratio, and say why.
 *
 * The four 2026-08-28 cells land in the "one save" case: no `image` field (it did
 * not exist yet), but each browser's pair shares a capturedAt to the millisecond.
 * Operator-reported, and consistent with that: a single user-local image for the
 * whole cycle. The recapture is what turns that testimony into a recorded fact.
 */
const backendSpread = (): string[] => {
  const cellFor = (browser: string, backend: string) =>
    savedCells.find((c) => c.browser === browser && c.backend === backend)?.data;
  const out: string[] = [];
  for (const browser of [...new Set(savedCells.map((c) => c.browser))].sort()) {
    const g = cellFor(browser, "webgpu");
    const w = cellFor(browser, "wasm");
    const gpu = g?.detector?.warmMedianMs;
    const wasm = w?.detector?.warmMedianMs;
    if (typeof gpu !== "number" || typeof wasm !== "number" || gpu <= 0 || wasm <= 0) continue;
    const match = compareWorkloads(g?.image, w?.image);
    if (match === "different") {
      out.push(
        `- **${cell(browser)}:** DETR ${msf(gpu)} on WebGPU and ${msf(
          wasm
        )} on WASM, but the two cells were measured on different inputs — ` +
          `WebGPU on ${cell(describeWorkload(g?.image))}, WASM on ${cell(
            describeWorkload(w?.image)
          )}. **No ratio is quoted**: dividing them would report an image change as a backend speedup.`
      );
      continue;
    }
    // Weaker than a recorded image, but it is on disk: one "Save browser cells"
    // click writes every cell it emits back-to-back, so near-identical capturedAt
    // stamps + an identical userAgent mean one session produced the pair. A 2 s
    // window, not equality: the 2026-08-28 saves stamped each file with its own
    // `new Date()` and land 1 ms apart. The window is safe because changing the
    // image and re-running a ~7 s WASM benchmark cannot happen inside it.
    const saveGapMs = (() => {
      const a = Date.parse(g?.capturedAt ?? "");
      const b = Date.parse(w?.capturedAt ?? "");
      return Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) : Infinity;
    })();
    const oneSave = saveGapMs <= 2000 && !!g?.userAgent && g.userAgent === w?.userAgent;
    out.push(
      `- **${cell(browser)}:** DETR ${msf(gpu)} on WebGPU vs ${msf(wasm)} on WASM — **${(
        wasm / gpu
      ).toFixed(1)}×**${
        match === "same"
          ? `, both on ${cell(describeWorkload(g?.image))}.`
          : oneSave
            ? ` — both cells come from a single save (${g!.capturedAt}), so one session produced the pair; the input image itself is not recorded, so re-capturing is what makes the ratio checkable from disk alone.`
            : ` — neither cell records which image it measured, and they come from separate saves, so the ratio rests on the input being unchanged between them. Re-capture both cells to make it checkable.`
      }`
    );
  }
  return out.length
    ? out
    : [`_No (webgpu, wasm) pair on disk for any browser — nothing to compute a spread from._`];
};

const sweepRows = (): string[] => {
  if (!sweep?.points?.length) return [`| — | — | — | — | — | _no sweep artifact on disk_ |`];
  const knee = computeKnee(sweep.points);
  return sweep.points.map(
    (p) =>
      `| ${knee && p.scale === knee.scale ? `**${p.scale}×**` : `${p.scale}×`} | ${cell(
        p.resolution ?? (p.width && p.height ? `${p.width}×${p.height}` : "—")
      )} | ${n(p.metric1Score, 3)} | ${msf(p.latencyMsMedian)} | ${p.peakHeapMB ?? "—"} MB |`
  );
};

const FRAGMENTS: Fragment[] = [
  {
    id: "tier-table",
    file: README,
    render: () => [
      `| tier | corpus | who authored the pixels | pages | metric 1 (fused) |`,
      `| --- | --- | --- | --- | --- |`,
      ...tierRows(),
      ``,
      ...tierVerdict(),
    ],
  },
  {
    id: "browser-cells",
    file: README,
    render: () => [
      `| browser | backend | DETR-ResNet-50 warm median | MobileCLIP-S0 (ViT) warm median | JS heap used | measured on |`,
      `| --- | --- | --- | --- | --- | --- |`,
      ...measuredCellRows(),
      ``,
      `Every row is one saved cell artifact from that exact runtime. JS heap is`,
      `\`performance.memory\`: Chromium-only, whole-tab, and reported as "not exposed" in`,
      `Firefox rather than borrowed from Chrome. Full matrix, provenance and the`,
      `WebGPU/WASM spread: [role4-status.md](../../docs/vision/role4-status.md) §10.`,
    ],
  },
  { id: "manual-state", file: README, render: manualStateRows },
  {
    id: "model-candidates",
    file: README,
    render: () => [
      `| Model | dtype | Size | Warm median | Peak heap | CPU share | GPU bytes | det/frame |`,
      `| --- | --- | --- | --- | --- | --- | --- | --- |`,
      ...candidateRows(),
    ],
  },
  {
    id: "sweep-table",
    file: README,
    render: () => [
      `| scale | resolution | metric 1 | median latency | peak heap |`,
      `| --- | --- | --- | --- | --- |`,
      ...sweepRows(),
    ],
  },
  {
    id: "cell-matrix",
    file: DOC_BROWSER,
    render: () => [
      `| cell | status | workload | evidence |`,
      `| --- | --- | --- | --- |`,
      ...cellStatusRows(),
      ``,
      `Derived by \`deriveBrowserMatrix()\` from what is on disk — the same function the`,
      `dashboard calls. Re-run \`npm run evidence:collect && npm run status:doc\` after`,
      `saving a cell and this table moves on its own.`,
      ...supersededCellNote(),
    ],
  },
  {
    id: "measured-cells",
    file: DOC_BROWSER,
    render: () => [
      `| browser | backend | DETR-ResNet-50 warm median | MobileCLIP-S0 (ViT) warm median | JS heap used | measured on |`,
      `| --- | --- | --- | --- | --- | --- |`,
      ...measuredCellRows(),
    ],
  },
  {
    /**
     * The old version of this section was a hand-numbered list telling the reader
     * to "open Chrome" and "open Firefox" — both of which had been done. It now
     * comes from `nextStepsFor()`, the same map the `verify:matrix` footer and
     * §13 of the status doc render, so it cannot outlive the work it describes.
     */
    id: "remaining",
    file: DOC_BROWSER,
    render: () => {
      const steps = nextStepsFor(rows, cells);
      if (!steps.length) {
        return [
          `Nothing. Every requirement row and every \`(browser, backend)\` cell is \`PASS\``,
          `from a saved artifact. Re-running the procedure above re-measures; it cannot`,
          `raise the status further.`,
        ];
      }
      return [
        `Not something a tool can close on its own — each item needs a human at a real`,
        `browser:`,
        ``,
        ...steps.map((s, i) => `${i + 1}. ${s}`),
        ``,
        `Then: \`npm run evidence:collect && npm run status:doc && npm run verify:matrix\`.`,
      ];
    },
  },
  {
    id: "tier-ledger",
    file: DOC_PROVENANCE,
    render: () => [
      `| tier | pages | metric 1 (fused) | page type (fused) | artifact |`,
      `| --- | --- | --- | --- | --- |`,
      `| 1 dev | ${vit?.pageCount ?? ctx?.pages ?? "—"} | ${
        fusedM1(vit) === "—" ? n(ctx?.metric1Score) : fusedM1(vit)
      } | ${frac(
        vit?.pageTypeAccuracy?.fused ?? ctx?.pageTypeAccuracy,
        vit?.pageCount ?? ctx?.pages
      )} | \`bench/context-eval/results.json\`, \`results/vit-ablation.json\` |`,
      `| 2 adversarial | ${stress?.pageCount ?? "—"} | ${fusedM1(stress)} | ${frac(
        stress?.pageTypeAccuracy?.fused,
        stress?.pageCount
      )} | \`results/stress-eval.json\` |`,
      `| 3 third-party | **${holdout?.pageCount ?? 0}** | **${fusedM1(holdout)}** | **${frac(
        holdout?.pageTypeAccuracy?.fused,
        holdout?.pageCount
      )}** | ${holdout ? "`results/holdout-eval.json`" : "**absent**"} |`,
    ],
  },
  {
    id: "holdout-status",
    file: DOC_PROVENANCE,
    render: () => {
      const r15 = rows.find((r) => r.id === "R15")?.status ?? "—";
      if (!holdout) {
        return [
          `**Status: 0 pages.** \`bench/holdout/labels.json\` has an empty \`pages\` array,`,
          `\`holdout-eval.json\` does not exist, and R15 reads \`${r15}\`. Both scripts exit 0`,
          `and write nothing in that state on purpose: an absent artifact is honest, a`,
          `fabricated one is not.`,
        ];
      }
      return [
        `**Status: ${holdout.pageCount} labelled page(s)**, provenance`,
        `\`${cell(holdout.provenance)}\`, so R15 reads \`${r15}\`. Page type: lexicons alone`,
        `${frac(holdout.pageTypeAccuracy?.heuristic, holdout.pageCount)} → fused`,
        `${frac(holdout.pageTypeAccuracy?.fused, holdout.pageCount)}; metric 1`,
        `${n(holdout.conditions?.heuristic?.metric1Score)} → ${fusedM1(holdout)}. Labels are`,
        `pinned by \`labelsSha256\` \`${cell(holdout.labelsSha256).slice(0, 16)}…\` in the`,
        `artifact: re-labelling after seeing a score moves the hash. The pages themselves`,
        `stay gitignored — third-party screenshots are not ours to redistribute.`,
      ];
    },
  },
  {
    id: "latency-browser",
    file: DOC_MODELS,
    render: () => [
      `| browser | backend | DETR-ResNet-50 | MobileCLIP-S0 (ViT) | JS heap | measured on |`,
      `| --- | --- | --- | --- | --- | --- |`,
      ...measuredCellRows(),
      ``,
      `WebGPU→WASM slowdown on the same graph, per browser:`,
      ``,
      ...backendSpread(),
    ],
  },
  {
    id: "latency-node",
    file: DOC_MODELS,
    render: () => [
      `| Model | dtype | Size | Warm median | Peak heap | CPU share | GPU bytes | det/frame |`,
      `| --- | --- | --- | --- | --- | --- | --- | --- |`,
      ...candidateRows(),
      ``,
      `The ViT is absent from that table because it is not a detector: MobileCLIP-S0`,
      `runs ${msf(vit?.latency?.perImageMedianMs)} median per image on \`${cell(
        vit?.backend
      )}\`/\`${cell(vit?.dtype)}\` under Node — a fraction of any detector row.`,
    ],
  },
  {
    id: "detector-findings",
    file: DOC_MODELS,
    render: () => [
      `| Model | dtype | top detection | confidence | bbox \`[x,y,w,h]\` | % of frame |`,
      `| --- | --- | --- | --- | --- | --- |`,
      ...detectorFindingRows(),
    ],
  },
  {
    id: "metric1-tiers",
    file: DOC_MODELS,
    render: () => [
      `| tier | pages | metric 1 (fused) | page type (fused) |`,
      `| --- | --- | --- | --- |`,
      `| 1 dev (the tuning surface) | ${vit?.pageCount ?? ctx?.pages ?? "—"} | ${
        fusedM1(vit) === "—" ? n(ctx?.metric1Score) : fusedM1(vit)
      } | ${frac(
        vit?.pageTypeAccuracy?.fused ?? ctx?.pageTypeAccuracy,
        vit?.pageCount ?? ctx?.pages
      )} |`,
      `| 2 adversarial | ${stress?.pageCount ?? "—"} | ${fusedM1(stress)} | ${frac(
        stress?.pageTypeAccuracy?.fused,
        stress?.pageCount
      )} |`,
      `| 3 third-party (**the only generalization number**) | **${
        holdout?.pageCount ?? 0
      }** | **${fusedM1(holdout)}** | **${frac(
        holdout?.pageTypeAccuracy?.fused,
        holdout?.pageCount
      )}** |`,
    ],
  },
  {
    /**
     * The OCR scoreboard, per page and overall. Same numbers the README quotes;
     * hand-typing them twice is how a corpus regeneration leaves one copy right
     * and the other wrong.
     */
    id: "ocr-per-page",
    file: README,
    render: () => {
      const rows = ocr?.perPage ?? [];
      if (!rows.length) {
        return [`_No \`ocr-eval.json\` on disk — run \`npm run ocr:eval\`._`];
      }
      const short = (image: string) => image.replace(/\.png$/i, "");
      return [
        `| page | F1 | recall | CER |`,
        `| --- | --- | --- | --- |`,
        ...rows.map(
          (p) => `| ${short(p.image)} | ${fx(p.f1)} | ${fx(p.recall)} | ${fx(p.cer)} |`
        ),
        `| **overall** | **${fx(ocr?.overall?.f1)}** | **${fx(
          ocr?.overall?.recall
        )}** | **${fx(ocr?.meanCER)}** (precision **${fx(ocr?.overall?.precision)}**) |`,
      ];
    },
  },
  {
    /**
     * The same aggregate as a fence in model-selection.md's Evidence 2, plus the
     * per-page spread stated in words — "four of six pages are perfect" was a
     * hand-counted claim about an artifact that a corpus change can silently move.
     */
    id: "ocr-overall",
    file: DOC_MODELS,
    render: () => {
      if (!ocr?.overall?.f1) {
        return [`_No \`ocr-eval.json\` on disk — run \`npm run ocr:eval\`._`];
      }
      const f1s = (ocr.perPage ?? [])
        .map((p) => p.f1)
        .filter((v): v is number => typeof v === "number");
      const perfect = f1s.filter((v) => v >= 1).length;
      const lines = [
        "```",
        `overall  precision = ${fx(ocr.overall.precision)}   recall = ${fx(
          ocr.overall.recall
        )}   F1 = ${fx(ocr.overall.f1)}   meanCER = ${fx(ocr.meanCER)}`,
        "```",
      ];
      if (f1s.length) {
        lines.push(
          ``,
          `Per-page F1 ranges ${fx(Math.min(...f1s))}–${fx(Math.max(...f1s))}; ${perfect} of ${
            f1s.length
          } pages are perfect.`
        );
      }
      return lines;
    },
  },
  {
    /**
     * The abstain floor's calibration window, from the artifacts rather than from
     * memory. This block replaced a hand-typed sentence that named the wrong page
     * *and* the wrong value — it credited the dev corpus with the tightest correct
     * call when the tightest one is on the adversarial corpus — which is the exact
     * failure mode every fragment here exists to remove.
     */
    id: "vit-margins",
    file: DOC_MODELS,
    render: () => {
      const floor = vit?.config?.minSimilarity ?? stress?.config?.minSimilarity;
      const tiers: Array<{ label: string; m: SimilarityMargins | undefined }> = [
        { label: `tier 1 (dev, ${vit?.pageCount ?? "?"} pages)`, m: vit?.similarity },
        { label: `tier 2 (adversarial, ${stress?.pageCount ?? "?"} pages)`, m: stress?.similarity },
      ];
      const lines: string[] = [];
      for (const { label, m } of tiers) {
        if (!m) continue;
        const correct =
          typeof m.tightestCorrect === "number"
            ? `tightest correct call \`${cell(
                m.tightestCorrectPage
              )}\` at ${m.tightestCorrect.toFixed(4)}`
            : `no correct non-abstaining call`;
        const abstained =
          typeof m.highestAbstained === "number"
            ? `highest abstaining page \`${cell(
                m.highestAbstainedPage
              )}\` at ${m.highestAbstained.toFixed(4)}`
            : `no page abstained`;
        lines.push(`- **${label}:** ${correct}; ${abstained}.`);
      }
      if (!lines.length) {
        return [`_No per-page similarity readings on disk — run \`npm run vit:eval\`._`];
      }
      const correctVals = tiers
        .map((t) => t.m?.tightestCorrect)
        .filter((v): v is number => typeof v === "number");
      const abstainVals = tiers
        .map((t) => t.m?.highestAbstained)
        .filter((v): v is number => typeof v === "number");
      const lo = correctVals.length ? Math.min(...correctVals) : null;
      const hi = abstainVals.length ? Math.max(...abstainVals) : null;
      if (typeof floor === "number" && lo !== null && hi !== null) {
        lines.push(
          ``,
          `The floor is ${floor}, and the window it has to sit in is ${hi.toFixed(
            4
          )}–${lo.toFixed(4)}:`,
          `**${(lo - floor).toFixed(4)} of headroom** above it before a correct call would be`,
          `withdrawn, ${(floor - hi).toFixed(4)} below it before a page that should abstain`,
          `would be answered instead. A coarse threshold in a narrow window — which is`,
          `why it is the one hand-calibrated number in the ViT path, and why tier 2 is an`,
          `observation set for it rather than a clean held-out one.`
        );
      }
      return lines;
    },
  },
];

/** Fill every marker region in one file. Throws when a marker is absent. */
function injectFragments(file: string): string {
  if (!existsSync(file)) {
    throw new Error(`${rel(file)} does not exist — a fragment target must be a real doc.`);
  }
  // Normalized on read: the authored prose around the markers comes back out in
  // this string, so a CRLF checkout would otherwise produce a target with `\r` in
  // the authored half and LF in the generated half — mixed content that matches
  // neither the file nor the generator. Everything downstream works in LF and
  // `withEolOf` puts the file's own style back at write time.
  let text = normalizeEol(readFileSync(file, "utf8"));
  for (const f of FRAGMENTS.filter((x) => x.file === file)) {
    const begin = `<!-- status:doc:begin ${f.id} -->`;
    const end = `<!-- status:doc:end ${f.id} -->`;
    const i = text.indexOf(begin);
    const j = text.indexOf(end);
    if (i < 0 || j < 0 || j < i) {
      throw new Error(
        `${rel(file)} is missing the ${
          i < 0 ? "begin" : "end"
        } marker for "${f.id}". Restore ${begin} … ${end} — this script will not ` +
          `silently skip a region, because that is how the stale text came back.`
      );
    }
    const body = [GENERATED_NOTE, ``, ...f.render(), ``].join("\n");
    text = text.slice(0, i + begin.length) + "\n" + body + text.slice(j);
  }
  return text.replace(/[ \t]+$/gm, "");
}

// --- write, or fail on staleness under --check ------------------------------

/**
 * Blank-line runs collapse to one. Several sections push `""` for a condition
 * that turned out to be absent, and a doc whose whitespace depends on which
 * artifacts exist would make `--check` fail for cosmetic reasons.
 */
const rendered = out.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
const summary = `${count("PASS")} PASS · ${count("PARTIAL")} PARTIAL · ${count(
  "NOT_VERIFIED"
)} NOT_VERIFIED → ${finalStatus}`;

/**
 * Every file this script owns: the whole generated page, plus each hand-written
 * doc with its marker regions filled. One list so `--check` covers exactly what
 * a plain run writes — a target that is written but not checked is a target that
 * goes stale in CI.
 */
const targets: { file: string; content: string }[] = [
  { file: OUT, content: rendered },
  ...[...new Set(FRAGMENTS.map((f) => f.file))].map((file) => ({
    file,
    content: injectFragments(file),
  })),
];

/**
 * First line where disk and generated disagree, or null when they match.
 *
 * Compared through `normalizeEol`: a CRLF checkout of a doc this script wrote
 * with LF is the same document, and reporting it as stale is a false alarm on
 * every fresh Windows clone (see `normalizeEol` for the full account).
 */
function firstDiff(disk: string | null, want: string): string | null {
  if (disk === null) return `  the file does not exist yet.`;
  const norm = normalizeEol(disk);
  if (norm === want) return null;
  const a = norm.split("\n");
  const b = want.split("\n");
  const i = b.findIndex((line, k) => a[k] !== line);
  if (i >= 0) {
    return (
      `  first difference at line ${i + 1}:\n` +
      `    on disk:   ${JSON.stringify(a[i] ?? "<eof>")}\n` +
      `    generated: ${JSON.stringify(b[i])}`
    );
  }
  return `  the file has ${a.length - b.length} extra trailing line(s).`;
}

if (check) {
  const stale = targets
    .map((t) => ({
      t,
      diff: firstDiff(existsSync(t.file) ? readFileSync(t.file, "utf8") : null, t.content),
    }))
    .filter((x) => x.diff !== null);

  if (!stale.length) {
    console.log(
      `[status:doc] ${targets.length} file(s) current — ${summary}\n` +
        targets.map((t) => `             ✓ ${rel(t.file)}`).join("\n")
    );
    process.exit(0);
  }
  console.error(`[status:doc] STALE — ${stale.length} file(s) disagree with the artifacts on disk.`);
  for (const { t, diff } of stale) {
    console.error(`  ${rel(t.file)}`);
    console.error(diff);
  }
  console.error(`  fix: cd packages/vision && npm run evidence:collect && npm run status:doc`);
  process.exit(1);
}

const written: string[] = [];
for (const t of targets) {
  mkdirSync(path.dirname(t.file), { recursive: true });
  const before = existsSync(t.file) ? readFileSync(t.file, "utf8") : null;
  // Same normalization the gate uses, and the same newline style back out: a
  // CRLF checkout is not a change, and rewriting it as LF would report "wrote"
  // on every run of a script that had nothing to write.
  if (before !== null && normalizeEol(before) === t.content) continue;
  writeFileSync(t.file, withEolOf(t.content, before), "utf8");
  written.push(rel(t.file));
}

console.log(
  `[status:doc] ${rel(OUT)} (${rendered.split("\n").length - 1} lines) — ${summary}\n` +
    `             derived from ${rel(MANIFEST)} (as of ${asOf})\n` +
    `             ${FRAGMENTS.length} generated fragment(s) across ${
      new Set(FRAGMENTS.map((f) => f.file)).size
    } hand-written doc(s)\n` +
    (written.length
      ? `             wrote: ${written.join(", ")}`
      : `             no changes — every target was already current`)
);



