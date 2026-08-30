# EYEGLASS — Role 4: Local Vision (`packages/vision`)

On-device visual perception for a lightweight browser agent (SIH 2026, PS 26171).
This package turns a **browser screenshot** into a structured list of
`VisionDetection[]` — text (via OCR), UI elements, and candidate sensitive
regions including **faces** — and derives a **`ScreenState`** (what kind of page
this is, its interactive elements, and its current state — *this is metric 1*),
using a **local zero-shot ViT** (MobileCLIP-S0) alongside OCR to read the page.
Everything runs **entirely locally** (WebGPU → WASM in the browser, onnxruntime
CPU under Node). The detections are handed to **Role 5 (Privacy)** which owns the
final PII classification and redaction policy.

```
screenshot ─► preprocess (resize + invertible transform)
          ─► ROI routing (crop to candidate regions, not the whole frame)
          ─► ┌─ vision model (object/UI + person→face)  ─┐
             ├─ OCR (tesseract.js, WASM)                 ┤
             └─ ViT page-type classifier (MobileCLIP-S0) ─┘
          ─► adapt → validate → clamp → dedupe
          ─► VisionDetection[]  ─┬─►  Role 5 (Privacy)
                                 ├─►  summarizeScreen ─► ScreenState  (metric 1)
                                 └─►  toVisualContext ─► VisualContext (v_N ids → agent)
```

> **Current state in one page:**
> [docs/vision/role4-status.md](../../docs/vision/role4-status.md) — every measured
> number with its provenance tier, R1–R16 as they stand on disk, and the two gaps
> only a human can close.

## Role boundary (what this package does and does not own)

**Owns:** screenshot preprocessing, ROI routing, local model inference + backend
selection, OCR, **candidate face / sensitive-region detection**, coordinate
mapping back to screen pixels, shaping raw model/OCR output into the shared
`VisionDetection[]` contract, deriving the `ScreenState` understanding (metric 1),
and the benchmarks/tests that prove it.

**Does not own:** final PII classification, redaction decisions/semantics, server
prompts, backend/agent architecture, or browser action execution. Those are Role
5+. This package emits *candidates and evidence* — including faces and a
screen-state summary — but **never a redaction verdict**: `type:"face"` and
`type:"sensitive_candidate"` detections are surfaced as evidence for Role 5, not
as decisions to blur. The shared contract lives in
[`packages/shared/interop.ts`](../shared/interop.ts) and is **not** changed
unilaterally from here.

## The contract (`VisionDetection`)

Every detection is a plain object (see [`interop.ts`](../shared/interop.ts)):

| field | meaning |
| --- | --- |
| `type` | `"face" \| "text" \| "ui_element" \| "sensitive_candidate"` |
| `source` | `"vision" \| "ocr" \| "fusion"` — provenance |
| `bbox` | `[x, y, width, height]`, top-left origin, **original screenshot pixels** |
| `confidence` | `[0, 1]` |
| `text` | populated **only** for `type: "text"` |
| `spans?` | optional word-level `{ text, bbox }[]`, in reading order |

**OCR reading-order guarantee:** when spans exist, `text` is reconstructed by
joining `spans[].text` in reading order — so `text === spans.map(s=>s.text).join(" ")`.
This is asserted by both unit and integration tests.

## Architecture / module map

| module | responsibility |
| --- | --- |
| [`src/geometry.ts`](src/geometry.ts) | pure bbox math: validate, clamp, round, corners↔bbox, IoU, degeneracy |
| [`src/preprocessing.ts`](src/preprocessing.ts) | resize/crop strategies + **invertible** transform (processed→original) |
| [`src/vision-adapter.ts`](src/vision-adapter.ts) | raw model output → `VisionDetection[]` (label map, transform, clamp, drop-degenerate) |
| [`src/vision-engine.ts`](src/vision-engine.ts) | `VisionEngine`: backend resolution (WebGPU→WASM→CPU), model load, `detect()` |
| [`src/ocr.ts`](src/ocr.ts) | engine-agnostic OCR core → `VisionDetection[]` (enforces the text contract) |
| [`src/ocr-tesseract.ts`](src/ocr-tesseract.ts) | tesseract.js-backed `Recognizer` (WASM, local, word bboxes + confidence) |
| [`src/perception.ts`](src/perception.ts) | `VisionPipeline`: runs vision + OCR (+ optional face) concurrently, dedupes, optional DOM-hint fusion |
| [`src/face-detection.ts`](src/face-detection.ts) | candidate face detection → `VisionDetection{type:"face"}`; injectable `FaceDetector` + Node person-proxy reference |
| [`src/mediapipe-face.ts`](src/mediapipe-face.ts) | browser production face detector (MediaPipe Tasks-Vision), same `FaceDetector` seam; lazy browser-only import |
| [`src/roi.ts`](src/roi.ts) | ROI routing: pad → merge → clamp → cap candidate regions, run the model on crops, map boxes back to screen pixels |
| [`src/screen-state.ts`](src/screen-state.ts) | **metric 1**: `summarizeScreen(detections)` → `ScreenState` (page type, interactive elements, current-state facts) |
| [`src/vit-classifier.ts`](src/vit-classifier.ts) | **the ViT**: zero-shot MobileCLIP-S0 page-type classifier (pixels → page type) with a two-gate abstention |
| [`src/data/page-type-embeddings.ts`](src/data/page-type-embeddings.ts) | the 21 prompt embeddings, **precomputed offline** — the CLIP text tower is never downloaded |
| [`src/visual-context.ts`](src/visual-context.ts) | `toVisualContext()` → the Role 4 → agent wire shape, stamping the `v_N` ids (team contract) |
| [`src/clock.ts`](src/clock.ts) | environment-agnostic monotonic clock, so `src/` imports no `node:` builtins |
| [`src/index.ts`](src/index.ts) | public API + `createDefaultPipeline()` / `createDefaultPageTypeClassifier()` factories |

Every stage that produces a box runs it through **round → clamp-to-frame →
validate → drop-degenerate**, so no detection escapes with an out-of-frame or
zero-area bbox. Model-space boxes are mapped back to original screen pixels via
the inverse of the preprocessing transform (`inverseMapBBox`).

## Usage

```ts
import { createDefaultPipeline } from "vision";

const { pipeline, backend, dispose } = await createDefaultPipeline();
// backend is the resolved vision backend: "webgpu" | "wasm" | "cpu"

const { detections, timings } = await pipeline.perceive(screenshot);
// screenshot: URL/path/Blob/canvas/ImageData (browser) or path/Buffer (Node)
// detections: VisionDetection[]  →  hand to Role 5
// timings: { visionMs, ocrMs, faceMs, totalMs }

await dispose(); // frees the OCR worker, the detector session and the ViT tower
```

Call `dispose()` on navigation or teardown — it is the only handle on the ONNX
sessions behind the detector and the page-type classifier, so skipping it keeps
every model a long-lived tab has loaded resident. It is idempotent, releases every
component even if one of them fails, and names the ones it could not free.

**Running at the measured operating point (0.75×).** The resolution sweep under
**Metrics** below puts the knee at 0.75×, and real input is not 1920×1080: a HiDPI
laptop reports device pixels at DPR 2, and a full-page capture can be ten screens
tall. `perceive()` never resizes for you — `src/` holds no DOM or `sharp` — so the
caller downscales and hands over the transform that says what it did. Boxes come
back in **original screen pixels** either way:

```ts
import { computeResizeTransform } from "vision";

const source = { width: shot.width, height: shot.height };
const scale = Math.min(1, MAX_EDGE / Math.max(source.width, source.height));
const transform = computeResizeTransform(source, {
  width: Math.round(source.width * scale),
  height: Math.round(source.height * scale),
}); // "letterbox" — uniform, so UI elements are not distorted

const small = drawScaled(shot, transform.processed); // your canvas / sharp call
const { detections } = await pipeline.perceive(small, { transform });
// detections are in `source` coordinates: inverseMapBBox is applied per stage
```

Two consequences worth knowing before you reach for it. Passing `transform` means
**`roi` and `faceROI` are skipped**, reported as
`roiSkippedReason: "transform-present"` — candidate regions are screen-space, and
composing a crop on top of a caller-supplied resize would mis-place every box, so
the pass declines rather than guesses. And 0.75× is the knee *on this corpus at
1080p*; below 0.5× the sweep shows OCR starting to miss glyphs, which is an
accuracy loss, not a latency win.

**Screen-state understanding (metric 1).** Reduce the detections to a structured
answer about the page — *what is on it, what the interactive elements are, and
its current state*:

```ts
import { summarizeScreen } from "vision";

const state = summarizeScreen(detections, { frame: { width, height } });
// state.pageType            "login" | "form" | "table" | "article" |
//                           "dashboard" | "grid" | "settings" | "unknown"
// state.pageTypeSource      "heuristic" | "vit" | "fused" — who actually decided
// state.interactiveElements buttons / field-labels / controls, in reading order
// state.facts               { hasTextInput, hasPasswordField, hasSubmitAction,
//                             hasFaces, hasTabularData }
// state.summary             one-line human-readable description
```

`summarizeScreen` is **pure and deterministic** (no model, no I/O) and makes **no
redaction decision** — face / sensitive candidates flow through as counts and
evidence only. See *Screen-state understanding* under **Metrics** for the scored
accuracy, and [`src/screen-state.ts`](src/screen-state.ts) for the transparent,
tunable page-type lexicon.

**The ViT page-type classifier (pixels, no text).** Opt in and the pipeline runs
the local image tower too; its vote is fused into `pageType` at weight 0.75 and
**abstains** rather than guessing when no class matches:

```ts
const { pipeline } = await createDefaultPipeline({ pageType: true });
// downloads the CLIP *vision* tower only (45.5 MB fp32 / 22.9 MB fp16);
// the 169.8 MB text tower is never fetched — the 21 prompt embeddings ship precomputed.

const result = await pipeline.perceive(screenshot);
// result.pageTypePrior  → hand to summarizeScreen; absent if the stage abstained,
//                         was disabled, or the classifier failed (never fatal)
// result.timings.vitMs  → what the classifier cost
const state = summarizeScreen(result.detections, { frame, vitPrior: result.pageTypePrior });
// state.pageTypeSource tells you whether the model was actually used
```

Or standalone, e.g. to score it in isolation:
`const clf = await createDefaultPageTypeClassifier(); const prior = toPageTypePrior(await clf.classify(img));`

**The agent wire shape.** `toVisualContext()` stamps the `v_N` ids the agent
addresses elements by — the one adapter Role 4 owns in the team contract:

```ts
import { perceptionToVisualContext, validateVisualContext } from "vision";

const context = perceptionToVisualContext(result, { frame }); // carries the ViT prior through
// context.elements[i].id === "v_1", "v_2", … (ids, never selectors)
const problems = validateVisualContext(context); // [] means the contract holds
```

Fine-grained control (bring your own engine / recognizer, or run OCR-only):

```ts
import { VisionEngine, VisionPipeline, createTesseractRecognizer } from "vision";

const engine = new VisionEngine({ device: "webgpu", minConfidence: 0.4 });
await engine.initialize();
const { recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" });
const pipeline = new VisionPipeline({ engine, recognizer });
```

`createDefaultPipeline({ enableVision: false })` gives an OCR-only pipeline — the
cheapest path for text-heavy browser content, and the one to reach for when
latency dominates. `{ pageType: true }` is the orthogonal switch: it adds the ViT,
which is what keeps page typing working when OCR has little to read.

## Demo

```bash
npm run demo                 # OCR-primary; renders a synthetic page → VisionDetection[]
PAGE=dashboard npm run demo  # pick a corpus page
VISION=1 npm run demo        # also run the object detector (downloads DETR)
PAGETYPE=1 npm run demo      # also run the ViT page-type classifier (downloads MobileCLIP-S0)
```

Renders a synthetic browser page, runs the real local pipeline, and prints all
three hand-offs: the exact `VisionDetection[]` Role 5 would receive, the
`ScreenState` that *is* metric 1 (including which signal decided the page type),
and the `VisualContext` with its `v_N` ids — each with a contract self-check.
Example (OCR-primary, login page, ~125 ms end-to-end):

```
text  ocr  conf=96% [ 251,  59, 310,  27]  "Sign in to your account"  (5 spans)
text  ocr  conf=96% [ 251,  97,  81,  13]  "Username"  (1 spans)
...
[demo] ScreenState (metric 1):
   pageType             login (conf 0.600, decided by: heuristic)
   facts                hasTextInput=true hasPasswordField=true hasSubmitAction=true …
   headings             Sign in to your account
   interactive          2 element(s): field-label:"Username", field-label:"Password"
[demo] VisualContext → agent (ids, never selectors):
   5 element(s), 2 actionable: v_2, v_4
   contract validation  PASS
[demo] interop contract check: PASS
```

With `PAGETYPE=1` the ViT line appears too, naming the model, backend/dtype, its
per-class similarities and — when it declines — that it **abstained**, so the
demo never implies the model decided something the heuristic decided.

### Interactive demo (browser)

```bash
npm run demo:ui   # build the bundle, then serve on 127.0.0.1:5599
# open http://127.0.0.1:5599/benchmarks/vision-demo.html
```

`benchmarks/vision-demo.html` is the page for someone who has ten seconds. Paste a
screenshot with `Ctrl+V`, drop one on the page, or pick a file — any size, any of
PNG/JPEG/WebP/GIF/BMP/AVIF — and it shows, in order: the image at its real
`width × height` (nothing is resized, cropped or re-encoded), the
`VisionDetection[]` boxes drawn over it with the list and the overlay linked both
ways, the `ScreenState` including **which** signal decided the page type, and the
`VisualContext` with its `v_N` ids. A strip at the top names the hand-off for each
output: detections to Role 5, screen state and visual context to the agent.

It calls `createDefaultPipeline()`, `perceive()`, `summarizeScreen()`,
`toVisualContext()` and `validateVisualContext()` — the shipped exports and nothing
of its own — so it cannot disagree with the benchmarks. Two properties are
deliberate, and are asserted in `tests/demo-static.test.ts` rather than promised in
prose:

- **It writes nothing.** No save, export, download or upload path exists in the
  file, and no `localStorage`/`sessionStorage`/`indexedDB`. An exploratory
  screenshot cannot become a repository artifact, and the page cannot produce or
  overwrite anything under `benchmarks/results/`. Its one `fetch` is the synthetic
  fixture in `tests/`.
- **Its timings are labelled `exploratory · not a benchmark`.** Wall clock, one
  image, one machine. The scored latency numbers come from `verification.html` and
  the Node harnesses. It is honest in the other direction too: the image stays in
  the tab, but the *first* run downloads model weights from a CDN.

`role4.bat ui`, or `[D]` in that script's menu, does the build, the server and
Chrome in one step.

## Face detection (candidate sensitive regions)

The PS names blurring faces as one of the redaction demos, and Role 4 owns
"candidate sensitive-region detection, especially faces, feeding the Privacy
Engineer with bounding boxes." Faces are emitted as
`VisionDetection{ type: "face", source: "vision" }` and handed to Role 5.

**Role boundary:** this stage reports *where* a face-like region is; it does
**not** decide whether to blur it. It deliberately **keeps low-confidence
candidates** rather than suppressing them — dropping an uncertain face here would
defeat Role 5's fail-safe ("faces: redact on uncertainty"). Two detectors plug
into one injectable [`FaceDetector`](src/face-detection.ts) seam:

| Detector | Where | Notes |
| --- | --- | --- |
| `createMediaPipeFaceDetector` | **browser** (production) | MediaPipe Tasks-Vision, tight boxes; lazy browser-only import ([manual verification](#manual-verification-browser--gpu)) |
| `createPersonProxyFaceDetector` | **Node** (verifiable reference) | derives a head region from a COCO `person` box; lets the pipeline + adapter be tested end-to-end offline |

Wire either in via `createDefaultPipeline({ faceDetector })` or
`new VisionPipeline({ faceDetector })`; the pipeline is agnostic to which. Both
flow through the same round → clamp → validate → drop-degenerate adapter as every
other box, and `timings.faceMs` reports the added cost.

## ROI routing (latency / resource budget)

> "Region-of-interest routing: never run the full model on the full page every
> frame. Your latency and resource budgets are won here."

[`src/roi.ts`](src/roi.ts) runs the expensive vision model only on candidate
regions, not every pixel of every frame:

```
candidates ─► pad ─► merge overlaps ─► clamp ─► cap ─► crops
           (if the crops would cover most of the frame, fall back to one full pass)
each crop ─► model(crop) ─► boxes mapped back to screen pixels (inverse crop transform)
```

It is pure geometry plus an injected per-region perceive step (fully
unit-testable, no model). `pixelsProcessed` vs `framePixels` quantifies the
budget saved — the concrete, measurable ROI claim.

## Backend selection

Resolved automatically, preference order **WebGPU → WASM** in the browser; Node
uses the onnxruntime **CPU** execution provider. Default dtype is `fp16` on
WebGPU, `fp32` otherwise. If a backend fails to initialize, the engine falls
back to the next and reports which one it actually used; if all fail it throws an
actionable error (never silently returns empty).

| Environment | Vision backend | OCR backend |
| --- | --- | --- |
| Chrome / Edge | WebGPU (→ WASM fallback) | tesseract.js (WASM) |
| Firefox | WebGPU (→ WASM fallback) | tesseract.js (WASM) |
| Node | onnxruntime CPU | tesseract.js (WASM) |

## Offline / air-gapped deployment

Everything runs on-device; the only network use is the **first-run model fetch**.
To run fully offline afterwards, self-host the assets — no code change, both hooks
already exist:

- **OCR** — pass self-hosted paths to the recognizer:
  ```ts
  createDefaultPipeline({ ocr: { langPath: "/models/tessdata", corePath: "/models/tesseract-core", workerPath: "/models/worker.min.js" } });
  ```
  These flow straight into `createTesseractRecognizer` ([src/ocr-tesseract.ts](src/ocr-tesseract.ts)).
- **Vision** — either pre-populate the transformers.js cache and set
  `env.allowRemoteModels = false` (import `env` from `@huggingface/transformers`
  before `initialize()`), or inject a `createDetector` that loads the model from a
  local path via `VisionEngine({ createDetector })`.

No screenshot or OCR text leaves the device from this package — the remote
boundary belongs to Role 5+.

## Metrics (measured, reproducible)

### Screen-state understanding — metric 1 (25%) — `bench/context-eval/results.json`

The headline deliverable. `summarizeScreen` is scored against labelled pages in
[`bench/context-eval/`](../../bench/context-eval/) — a harness co-owned with the
Evaluation Engineer — on four axes: **page type** (0.35), **facts** (0.25),
**interactive recall** (0.20) and **key-text recall** (0.20). Real tesseract.js +
screen-state over the 6-page corpus (`npm run context:eval`):

| axis | score |
| --- | --- |
| page-type accuracy | **1.000** (6/6) |
| mean fact accuracy | 0.967 |
| mean interactive recall | 0.889 |
| mean key-text recall | 0.925 |
| **metric-1 composite** | **0.954** |

Per page: dashboard / invoice-table / article / card-grid = **1.00**, login =
0.90, settings = 0.826. The two sub-1.0 pages lose only on white-on-color button
glyphs Tesseract misses ("Log in", "Save changes"); in production the DOM-hint
fusion path recovers those buttons. The number is **not** corpus-gamed — page
type is right on every page and the misses are genuine OCR limits, reported
honestly. See [`bench/context-eval/README.md`](../../bench/context-eval/README.md).

**But this corpus is the one the lexicons were tuned on, and it separates
nothing:** heuristic, ViT and fused all score 0.9544 with 6/6 page type. That is
what tier 2 exists for.

#### What the ViT actually contributes — adversarial corpus (`results/stress-eval.json`)

Seven pages written to defeat the word lists — unseen vocabulary, unseen layouts,
cross-class decoy words, and one page whose correct answer is `unknown`. Same
pixels, same OCR spans available to both signals (`npm run stress:eval`):

| condition | page type | metric 1 |
| --- | --- | --- |
| heuristic (word lists only) | **1/7** (0.143) | **0.5795** |
| ViT raw (before the abstain gate) | 6/7 (0.857) | — |
| ViT (gated) | **7/7** (1.000) | **0.8795** |
| fused (shipped, weight 0.75) | **7/7** (1.000) | **0.8795** |

That gap is the image model's contribution, measured rather than asserted — the
answer to "is this a real ViT or OCR with extra steps?". Two caveats quoted with
it: the *raw* classifier is 6/7, and 7/7 is reached only because the abstain gate
withdraws on the page that is genuinely none of the classes and lets the
heuristic answer `unknown`. The weight sweep is monotone (0 → 3/7, 0.25 → 4/7,
0.5 → 6/7, 0.75 → 7/7, 1 → 7/7) and is published for transparency, **not** used
to pick the shipped weight.

A second condition isolates it further: with OCR withheld entirely — the
canvas/WebGL/map case — the heuristic scores **0/6** on the dev corpus and the
ViT **6/6** (`npm run vit:eval` → `results/vit-ablation.json`). Reported as a
diagnostic, not a headline, because production always has OCR.

#### Provenance: which number can support which claim

<!-- status:doc:begin tier-table -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| tier | corpus | who authored the pixels | pages | metric 1 (fused) |
| --- | --- | --- | --- | --- |
| 1 | [`bench/context-eval/`](../../bench/context-eval/) | us (the tuning surface) | 6 | 0.9544 |
| 2 | [`benchmarks/stress-corpus.ts`](benchmarks/stress-corpus.ts) | us, adversarially | 7 | 0.8795 |
| 3 | [`bench/holdout/`](../../bench/holdout/) | **someone else** | **17** | **0.6389** |

Tiers 1 and 2 are both self-authored, so neither is a real-world generalization
number. Tier 3 is, and it now holds **17 pages** captured from
software this team did not write (floor 8), so R15 reads `PASS`.
Its labels are pinned by `labelsSha256` in the artifact, so a label edited after
seeing a score is visible across runs. The scores are **lower** than tiers 1–2,
which is the entire reason the tier exists.
<!-- status:doc:end tier-table -->

The full ledger of which corpus touched which constant — including the one place
where tier 2 stops being a clean held-out set — is in
[docs/vision/eval-provenance.md](../../docs/vision/eval-provenance.md), and the
generated scoreboard for every row and cell is
[docs/vision/role4-status.md](../../docs/vision/role4-status.md).

### OCR / visual-context text accuracy — `benchmarks/results/ocr-eval.json`

Real tesseract.js over a 6-page synthetic browser corpus (`npm run ocr:eval`):

<!-- status:doc:begin ocr-per-page -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| page | F1 | recall | CER |
| --- | --- | --- | --- |
| login-form | 0.917 | 0.846 | 0.096 |
| dashboard | 1.000 | 1.000 | 0.317 |
| invoice-table | 1.000 | 1.000 | 0.000 |
| article | 1.000 | 1.000 | 0.000 |
| card-grid | 1.000 | 1.000 | 0.316 |
| settings | 0.833 | 0.714 | 0.217 |
| **overall** | **0.979** | **0.959** | **0.158** (precision **1.000**) |
<!-- status:doc:end ocr-per-page -->

Token precision/recall/F1 are the primary metric (multiset over reading-order
tokens). CER is reported for context and is dominated by line-join differences,
not character errors. Per-page precision is 1.000 on every page — tesseract does
not invent tokens on these layouts, it misses some.

### Vision latency & resource — Node, every candidate — `benchmarks/results/node-*.json`

> "Report model size, peak heap, CPU share and GPU memory for every candidate."

One `node-*.json` per `(model, dtype)`, all on the same machine against the same
screenshot (`MODEL=… DTYPE=… npm run bench:node` adds a row):

<!-- status:doc:begin model-candidates -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| Model | dtype | Size | Warm median | Peak heap | CPU share | GPU bytes | det/frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Xenova/yolos-tiny` | q8 | 9.2 MB | 1353.8 ms | 37.9 MB | 477% | not exposed | 1 |
| `Xenova/yolos-tiny` | fp32 | 25 MB | 1481.3 ms | 41.7 MB | 463.8% | not exposed | 1 |
| `Xenova/detr-resnet-50` | q8 | 41.1 MB | 1044.4 ms | 41.7 MB | 556.1% | not exposed | 1 |
| `Xenova/detr-resnet-50` | fp32 | 159.1 MB | 961.1 ms | 38.2 MB | 547.9% | not exposed | 1 |

All 4 rows were measured on the same 1920×1080 input. Size spans 17.29x (9.2MB yolos-tiny q8 → 159.1MB detr-resnet-50 fp32) and warm latency does not follow it: the LARGEST candidate is 1.41x FASTER than the smallest (961.1ms vs 1353.8ms). Fastest overall detr-resnet-50 fp32 at 961.1ms, slowest yolos-tiny fp32 at 1481.3ms — a 1.54x latency spread across that 17.29x size spread. Peak heap stays in 37.9–41.7MB. Same architecture, fp32 vs q8: yolos-tiny q8 is 1.09x faster than fp32 (1353.8ms vs 1481.3ms) at 2.72x less size; detr-resnet-50 q8 is 1.09x SLOWER than fp32 (1044.4ms vs 961.1ms) at 3.87x less size. So on the CPU execution provider bytes-on-disk are not the latency driver: quantisation buys download size, not speed, and architecture beats size. The metric-1 corpus is OCR+ViT-carried (see R3/R14), so the detector choice is a metric-4 decision on this corpus rather than a metric-1 one.
<!-- status:doc:end model-candidates -->

`det/frame` is COCO object count on a rendered UI screen, **not** a metric-1
score: a settings page contains no COCO classes, so 0–1 is the correct answer.
GPU bytes reads "not exposed" on every row because no runtime exposes it — WebGPU
offers adapter limits, not a VRAM analogue of `performance.memory`. Heap and CPU
share are Node process numbers; inside a page only Chromium exposes a JS heap at
all and no browser exposes CPU share, which is why the browser axis is the cell
table below rather than this one.

### Vision latency — Browser — `benchmarks/results/browser-*.json`

Metric 4 is *client-side* resource use and metric 5 is *end-to-end browser*
latency, so no Node number above is evidence for either. Every cell below was
captured by opening [`benchmarks/verification.html`](benchmarks/verification.html)
in that browser and saving the cell artifact:

<!-- status:doc:begin browser-cells -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| browser | backend | DETR-ResNet-50 warm median | MobileCLIP-S0 (ViT) warm median | JS heap used | measured on |
| --- | --- | --- | --- | --- | --- |
| chrome | wasm | 6075.3 ms | 252.8 ms | 172 MB | default fixture test-image.png 1920×1080 |
| chrome | webgpu | 732.6 ms | 94.0 ms | 172 MB | default fixture test-image.png 1920×1080 |
| firefox | wasm | 5632.0 ms | 226.0 ms | not exposed | default fixture test-image.png 1920×1080 |
| firefox | webgpu | 1404.0 ms | 200.0 ms | not exposed | default fixture test-image.png 1920×1080 |

Every row is one saved cell artifact from that exact runtime. JS heap is
`performance.memory`: Chromium-only, whole-tab, and reported as "not exposed" in
Firefox rather than borrowed from Chrome. Full matrix, provenance and the
WebGPU/WASM spread: [role4-status.md](../../docs/vision/role4-status.md) §10.
<!-- status:doc:end browser-cells -->

Two things this settles: the **WebGPU→WASM fallback is not cosmetic** (the same
DETR graph is several times slower on WASM, which is why a latency figure without
its backend named is meaningless), and **the ViT is affordable in a browser** —
the page-type classifier costs a fraction of the detector on the same provider.

**A cell only ever proves itself.** `detectBrowser()` checks `Electron/`/`wv`
before `Chrome/`, so an embedded-Chromium capture is recorded as
`chromium-embedded` and maps onto the Chrome row as **PARTIAL, never PASS** — such
cells are kept and shown that way rather than counted as Chrome.
Procedure and the live matrix:
[docs/vision/browser-verification.md](../../docs/vision/browser-verification.md).

### Accuracy vs latency & resource — resolution sweep — `benchmarks/results/sweep.json`

> "Sweep model sizes and resolutions, plot accuracy against latency and resource
> use, and present the curve. That plot is one of the strongest slides."

`npm run sweep` varies the input resolution — the knob Role 4 controls via
downscaling / ROI — and at each scale measures **metric 1** (accuracy) against
**metric 4** (peak heap) and latency, then writes the curve as SVG:

<!-- status:doc:begin sweep-table -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| scale | resolution | metric 1 | median latency | peak heap |
| --- | --- | --- | --- | --- |
| 0.5× | 0.5x | 0.776 | 57.7 ms | 12.8 MB |
| **0.75×** | 0.75x | 0.954 | 62.5 ms | 12.5 MB |
| 1× | 1x | 0.954 | 78.4 ms | 13.3 MB |
| 1.25× | 1.25x | 0.954 | 89.3 ms | 10.9 MB |
| 1.5× | 1.5x | 0.954 | 113.9 ms | 12 MB |
<!-- status:doc:end sweep-table -->

The **knee is at 0.75×**: accuracy saturates (full 0.954) while latency is ~2.2×
lower than 1.5×; going below (0.5×) collapses accuracy to 0.776 as OCR starts
missing glyphs. So 0.75× is Role 4's operating point. Peak heap is roughly
resolution-insensitive here (~11–13 MB) and reported honestly as such. Written
as `sweep-accuracy-vs-latency.svg` and `sweep-accuracy-vs-resource.svg`.

The accuracy and heap columns are deterministic; the latency column is a Node/CPU
wall-clock mean and moves several ms between runs on the same machine. Re-run
`npm run sweep` before quoting it.

### Client resource utilization — metric 4 (20%)

[`benchmarks/resource.ts`](benchmarks/resource.ts) samples real process numbers —
`heapMB`, `peakHeapMB`, `rssMB`, `cpuPercent`, and on-disk model size — in the
shape of the shared contract's `meta.resourceSample`. That is the per-candidate
table above.

**GPU memory is the one metric-4 input nobody can supply.** It is `null` under
Node (the onnxruntime CPU EP has no GPU) and it is *also* unavailable in the
browser: WebGPU exposes adapter *limits*, not bytes in use, and there is no VRAM
analogue of `performance.memory`. It is therefore reported as "not exposed" on
every row rather than estimated from a limit — see the
[manual-verification checklist](#manual-verification-browser--gpu), which records
it as unobtainable instead of pending. Inside a page the resource picture is
partial in the same direction: `performance.memory` is Chromium-only and
whole-tab, and no browser exposes CPU share at all.

## Model selection (short version — full evidence in [docs/vision/model-selection.md](../../docs/vision/model-selection.md))

Three models, three different jobs, each justified by a measurement:

- **MobileCLIP-S0 (`Xenova/mobileclip_s0`) is the ViT that reads the screen.**
  Zero-shot, 21 generic English prompts, no page in any corpus used to select or
  word them. It is what moves page type 1/7 → 7/7 on the adversarial corpus, and
  0/6 → 6/6 with OCR withheld. `fp32` on CPU/WASM and `fp16` only on WebGPU
  because **int8 measured 1/6 page-type accuracy against 6/6 at fp32** —
  quantizing a metric-learning model destroys its embedding geometry. The text
  tower is precomputed offline, so 169.8 MB is never downloaded (a metric-4 win).
- **tesseract.js is the primary text signal.** Browser content is overwhelmingly
  text, and OCR carries the scored text accuracy above (F1 0.979).
- **The object detector (DETR-ResNet-50 / YOLOS-tiny) is a photo-region source and
  an honest latency baseline.** It is COCO-trained (person, car, dog, …), so on
  browser UI it finds one thing: on the committed synthetic dashboard every
  candidate in the table above returns **exactly one detection**, the portrait in
  the profile card, mapped to `sensitive_candidate` at 0.995–0.9997 confidence and
  ~1% of the frame — a genuinely useful candidate region for Role 5, and no page
  structure whatsoever. On the text-only rendered corpus it contributes ≈0. Rather
  than mislabel COCO classes as UI semantics, unmapped labels are **dropped**. It
  is kept as that photo-region source, as a reproducible latency/resource
  baseline, and as a stable, swappable interface, ready for a browser-UI-trained
  detector with no contract change. Per-candidate boxes:
  [model-selection.md](../../docs/vision/model-selection.md#evidence-1--a-coco-detector-finds-the-photo-and-nothing-else).

Faces use a **dedicated** model (MediaPipe BlazeFace) in the browser rather than
the detector's coarse `person` class or a much heavier open-vocabulary detector.

## Testing

```bash
npm test              # fast, deterministic unit tests (no model download); the run prints the count
npm run typecheck     # tsc --noEmit, strict — covers src, tests, scripts AND benchmarks
npm run test:integration   # opt-in: real tesseract.js / face path end-to-end (downloads model on first run)
```

Unit tests use dependency injection (fake detector / recognizer / face detector /
image embedder) so they are offline and deterministic. The pure cores — geometry,
adapter, ROI, face adapter, screen-state, the ViT scoring + abstention math, the
page-type fusion, the `VisualContext` adapter, and the context-eval / sweep
scoring + SVG plotter — are all unit-tested directly, including the committed
prompt bank's shape (21 prompts, dim 512). The integration tests
(`tests/*.itest.ts`) render a synthetic page in-memory, run the **real** OCR /
face path, and assert both the interop contract and a recall/precision floor;
they self-skip if deps/network are absent.

`tests/resilience.test.ts` is the group that asserts what happens when the input
and the environment are **not** ideal, because every other file assumes each stage
answers: a stage that throws, a stage that never returns, a WebGPU device lost
mid-session, a model that will not load, a 1×1 frame, a page with no text at all,
OCR geometry that is `NaN`, teardown after a navigation — and two properties of the
shape of real work rather than of failure, namely a **dense** page (hundreds of OCR
lines, all of which survive with contiguous `v_N` ids) and **overlapping**
`perceive()` calls from an agent loop, which keep their failures, timings and skip
reasons per call. Role 4 puts no cap on element count: dropping elements the agent
could then not address would be a silent gap, which is the one outcome this suite
exists to prevent.

## Benchmarks

```bash
npm run corpus:gen    # regenerate synthetic corpus (PNGs + ground-truth.json)
npm run ocr:eval      # score real OCR vs ground truth → results/ocr-eval.json
npm run context:eval  # metric 1, tier 1, heuristic only → bench/context-eval/results.json
npm run vit:eval      # metric 1, tier 1, all conditions + OCR-blind → results/vit-ablation.json
npm run stress:eval   # metric 1, tier 2 (adversarial)  → results/stress-eval.json
npm run holdout:label # scaffold one blank label per new PNG; never runs the pipeline
npm run holdout:eval  # metric 1, tier 3 (third-party)  → results/holdout-eval.json
                      # writes nothing while bench/holdout/pages/ is empty — on purpose
npm run sweep         # resolution accuracy-vs-latency/resource curve → results/sweep*.svg
                      # env: SCALES (default 0.5,0.75,1.0,1.25,1.5)
npm run bench:node    # Node vision latency → results/node-<model>-<dtype>.json
                      # env: MODEL, DTYPE, RUNS, WARMUP, IMAGE — one run per sweep row
npm run roi:bench     # ROI routing vs full frame → results/roi-bench.json
npm run evidence:collect  # roll every artifact into results/verification-manifest.json
npm run verify:matrix     # print R1–R16 from that manifest (add --full or --json)
npm run status:doc        # regenerate docs/vision/role4-status.md + the doc fragments
npm run status:doc -- --check   # fail if any generated doc has drifted (CI gate)
```

Full gate, in order:

```bash
npm run typecheck && npm test && npm run verify:build && npm run evidence:collect && npm run status:doc && npm run status:doc -- --check && npm run verify:matrix
```

`npm run verify:matrix` derives the requirement matrix in the terminal, using the
same pure `buildRequirementMatrix()` the dashboard calls. It supplies no live
browser evidence, so it prints the **floor**: rows needing a model to execute in a
page report what artifacts alone can support, and only ever improve in a real
browser. Handy for a reviewer without a browser, and for CI.

`evidence:collect` also inventories every image the repository has ever committed
(`git ls-files` for the tree, `git log --diff-filter=A` for the history) and checks
it against `ALLOWED_COMMITTED_IMAGES` — the paths the PII policy claims are
machine-generated. **R12's status is that inventory, not a sentence.** It used to be
a hardcoded `PASS` beside the prose "every committed image is machine-generated",
and that stayed green while a real 1920×1020 screenshot of a browser session sat in
`git ls-files`, because nothing ever asked git. Now: a non-allowlisted image tracked
at HEAD is `NOT_VERIFIED`; one that exists only in history is `PARTIAL`, because
deleting a blob does not un-commit it and every clone still fetches the object; an
allowlisted fixture that is *not* committed is also `PARTIAL`, since a fresh clone
then has nothing to bench against; and no audit at all — a stale manifest, or a
source export with no git — is `PARTIAL` rather than a silent pass. An allowlist
rather than a denylist, because only an allowlist fails in the safe direction: a new
image nobody thought about becomes a finding instead of slipping past a pattern that
did not anticipate it.

`--check` compares **content, not bytes**: it normalizes CRLF before diffing and
writes each doc back in whatever newline style it was checked out with. The repo is
developed on Windows with `core.autocrlf=true`, so git stores LF and checks out
CRLF while `status:doc` renders LF — without that normalization a *fresh clone*
reported all five generated docs as `STALE` at line 1 and told the reader to run
`evidence:collect`, which cannot fix an encoding difference. A gate that fails for
everyone who clones is a gate whose real signal gets ignored, so the encoding is
handled at the comparison rather than by pinning `*.md` in `.gitattributes` and
rewriting every doc in every working tree. Genuine drift still fails with exit 1 —
`tests/verify-core.test.ts` asserts both halves.

`VIT=0` disables the image model on `stress:eval` / `holdout:eval`, leaving OCR
and heuristics only — useful for isolating the classifier's contribution on a
machine with no model cache. `npm run vit:embeddings` regenerates the offline
prompt bank; it is the only script that downloads the CLIP text tower, and its
output is committed so nobody else has to.

**In a browser (metric 4 + metric 5):** these are the numbers that cannot come
from Node. Build, serve, and open the verification harness:

```bash
npm run verify:build && npm run verify:serve   # → http://localhost:5599/benchmarks/verification.html
```

Check `navigator.gpu` in the console first, run the detector and page-type
classifier sections, then click **Save browser cells (JSON)** and move the
`browser-<browser>-<backend>.json` files into `benchmarks/results/` — a live cell
that is never saved leaves the matrix `NOT_VERIFIED` the moment the tab closes.
Full procedure, the four-cell matrix, and the current honest state:
[docs/vision/browser-verification.md](../../docs/vision/browser-verification.md).
[`benchmarks/capture.html`](benchmarks/capture.html) is the companion tool for
capturing third-party held-out pages (tier 3). *(The older
`benchmarks/browser-bench.html` is a standalone latency probe that pulls
transformers.js from a CDN and does not run this package's `src/` at all;
`verification.html` bundles the real code and is the one that can prove a cell.)*

## Manual verification (browser / GPU)

Everything above is measured and reproducible in Node/CI. The items below need
**real browser + GPU hardware**, so they are *not* auto-verified here — they must
be reproduced on-device and the saved JSON committed to `benchmarks/results/`,
where [`collect-evidence.ts`](benchmarks/collect-evidence.ts) picks them up:

<!-- status:doc:begin manual-state -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| Item | How | State |
| --- | --- | --- |
| Vision + ViT latency, **Chrome** | `verification.html` → run the sections → Save browser cells | `PASS` — 2 cell(s); best 732.6 ms on webgpu |
| Vision + ViT latency, **Firefox** | same, checking `navigator.gpu` first and recording what it returns | `PASS` — 2 cell(s); best 1404.0 ms on webgpu |
| WebGPU vs WASM fallback | same harness, force each backend | **measured in both** — see the spread in [role4-status.md](../../docs/vision/role4-status.md) §10 |
| **GPU memory** (metric 4) | browser task manager / `about:gpu` while the harness runs | **not obtainable from any browser API** — reported as "not exposed", never estimated |
| Live **MediaPipe** face detector | click "Live face (MediaPipe)" in `verification.html`, then save cells | R4 `PASS` |
| Tier-3 held-out pages | `capture.html`, then `npm run holdout:label` → `npm run holdout:eval` | 17 page(s) → R15 `PASS` |
<!-- status:doc:end manual-state -->

These are the only Role-4 claims that depend on the developer's machine; they are
deliberately kept out of the automated suite so the CI numbers stay honest, and
the harness reports each one's absence rather than rounding it up. Rules and
current matrix: [docs/vision/browser-verification.md](../../docs/vision/browser-verification.md).

## Privacy (§28)

OCR text can contain secrets. This package **never logs recognized text**; it only
reshapes it into the structured contract. Benchmarks and fixtures use **synthetic,
non-PII** data only (`example.com`, fake totals). Nothing here sends content to a
remote model — that boundary belongs to Role 5+.

## Known limitations / risks

- Object detection is a COCO baseline, not browser-UI-aware (see model selection).
- Page typing is a **transparent heuristic ⊕ a gated ViT prior**. The heuristic
  (named lexicons + weighted sum) was tuned on the 6-page dev corpus and is the
  signal that generalizes worst — 1/7 on the adversarial corpus. The ViT is
  zero-shot and abstains below a similarity floor instead of guessing;
  `pageTypeSource` records which signal actually decided, so a demo never has to
  claim the model was involved when it withdrew.
- **Tiers 1 and 2 are pages we wrote.** The screen-state lexicons were tuned on
  tier 1, and the similarity floor 0.20 was calibrated across tiers 1+2 — which
  makes tier 2 an observation set for that one constant (see eval-provenance).
  Tier 3 is the only uncompromised generalization number; its live page count and
  score are in the provenance table above, and R15 keys on the
  `HOLDOUT_MIN_PAGES` floor rather than on the third-party tag alone, so a thin
  held-out set is reported without being promoted.
- **A browser number proves one `(browser, backend)` cell and nothing else.**
  Metric 4 is client-side resource use and metric 5 is end-to-end browser
  latency, so no Node reading substitutes for either: Chrome evidence never fills
  a Firefox cell, a WebGPU run never fills the WASM cell, and an Electron/WebView
  capture is recorded as `chromium-embedded` and capped at `PARTIAL`. Any
  metric-4/5 figure whose cell is not `PASS` is provisional and labelled so in
  its own artifact. Within a cell the resource picture is still partial: JS heap
  is `performance.memory`, whole-tab and Chromium-only, and **GPU bytes-in-use is
  not obtainable from any browser API** — reported as "not exposed", never
  estimated. Per-candidate size/heap/CPU therefore comes from the Node sweep.
- Metric-1 misses on `login`/`settings` are white-on-color button glyphs Tesseract
  drops; the DOM-hint fusion path recovers them in the browser, but the CI number
  reports OCR-only honestly.
- Heading detection is **salience-based** (height ≥ 1.3× the median line), which
  is a weak statistic when OCR returns few lines. One systematic error is fixed by
  layout rather than by size — an input's value rendered larger than its label
  ("example user" under "Username") is demoted from `heading` to `value` because
  it sits directly beneath a field label. The other direction still misfires: when
  OCR merges a row of large KPI numbers into one line it lifts the median, and a
  genuine `<h1>` that is smaller than that row is missed (the dashboard page at
  1× reports no heading). `headings` is not one of metric 1's four scored axes, so
  both are reported rather than tuned away.
- The precise face detector is the **browser** MediaPipe path; the Node
  person-proxy is a verifiable reference, not the production-quality detector.
- CER is inflated by line-joining; token P/R/F1 is the metric to trust.
- First OCR / model run downloads assets; provide `langPath`/`corePath` (OCR) or a
  local model cache for fully-offline deployment. The CLIP **text** tower is the
  one download already eliminated — its embeddings are precomputed and committed.
