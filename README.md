# EYEGLASS

**On-device visual perception for light-weight browser agents.**
Smart India Hackathon 2026 · Problem Statement **26171** (ISRO) · NIT Warangal

EYEGLASS looks at a screenshot **on the machine that took it** and produces a
structured description of what is on screen — page type, blocks of text,
interactive elements, and candidate face regions — without any pixel or any
recognized character leaving the device. Downstream consumers receive typed
geometry (`[x, y, w, h]` device-pixel tuples) and stable ids, never CSS
selectors and never an image.

| | |
|---|---|
| Verification matrix | **16 PASS · 0 PARTIAL · 0 NOT_VERIFIED → `VERIFIED`** |
| Unit tests | **491 / 491**, deterministic, no network, no model downloads |
| Browsers proven | Chrome **and** Firefox, on **both** WebGPU and WASM |
| Generated source of truth | [docs/vision/role4-status.md](docs/vision/role4-status.md) |

> Every figure on this page names the artifact it was read from.
> `docs/vision/role4-status.md` is **generated** from those artifacts by
> `npm run status:doc`; this page is hand-written. If the two ever disagree, the
> generated one is right.

---

## What is actually in this repository

This repo currently holds **the vision engine** and **the shared type contract**
it publishes across:

- **`packages/vision/`** — the whole on-device perception pipeline, its
  benchmarks, its evidence artifacts and its browser tooling. This is complete.
- **`packages/shared/interop.ts`** — the cross-role type contract
  (`VisionDetection`, `VisualContext`, `ScreenState`, …). Owned by Role 1 and
  frozen 5 September; vision consumes it and does not edit it.

The privacy/redaction engine, the agent orchestrator and the UI live outside this
package and are **not** claimed here. Vision emits *candidates and evidence*; it
never emits a verdict.

---

## Quickstart

Requires **Node 24+** and a Chromium- or Gecko-based browser.

### Windows — one command

```bat
role4.bat
```

That opens a menu that says what each option proves before it runs it. `[D]`
builds the bundle, starts the local server and opens the **interactive demo** in
real Chrome; `role4.bat ui` does the same thing without the menu.

### Any platform

```bash
cd packages/vision
npm install
npm run demo:ui
```

`demo:ui` builds `benchmarks/dist/vision-browser.js` and serves the pages on
<http://localhost:5599> (bound to `127.0.0.1` only — it is not reachable from the
network). `npm run verify:serve` serves the same tree without rebuilding.

### The pages it serves

| Page | What it is for |
|---|---|
| [`benchmarks/vision-demo.html`](packages/vision/benchmarks/vision-demo.html) | **Interactive demo.** Paste, drag or pick any screenshot and see exactly what the pipeline sees — boxes, detection table, screen state, visual-context contract. |
| [`benchmarks/verification.html`](packages/vision/benchmarks/verification.html) | **Evidence capture.** Runs the live checks that fill browser × backend cells in the matrix, and exports the saved cell JSON. |
| [`benchmarks/vision-output.html`](packages/vision/benchmarks/vision-output.html) | **Detection inspector.** The raw `PerceptionResult` a real `perceive()` returns, row per detection. |
| [`benchmarks/browser-bench.html`](packages/vision/benchmarks/browser-bench.html) | Standalone latency probe. Loads its model from a CDN rather than from this package, so **it cannot fill a matrix cell** — use `verification.html` for that. |

---

## The interactive demo

`vision-demo.html` is the fastest way to see the whole pipeline on your own
image. Paste from the clipboard, drop a file, or use the picker; then hit **Run**.
Four panels fill in:

1. **Overlay** — every detection drawn on your image, hover-linked both ways with
   the table below it.
2. **Detections** — `type · source · confidence · [x,y,w,h] · text · spans`.
3. **Screen state** — page type, the fused confidence, `pageTypeSource`
   (`heuristic` / `vit` / `fused`), and the summary line.
4. **Visual context** — the exact object handed to an agent, plus the result of
   `validateVisualContext()` (`[]` means the contract holds).

It imports **only shipped exports** from `src/index.ts` — no demo-only pipeline
exists — and two properties are enforced by unit tests rather than by promise
([`tests/demo-static.test.ts`](packages/vision/tests/demo-static.test.ts)):

- **It cannot save your image or your text.** No download attribute, no upload,
  no POST/PUT/PATCH, no storage API, and the only `fetch` in the file is the
  model path. Face boxes are drawn and discarded.
- **It never calls itself a benchmark.** Every latency it shows is labelled
  `exploratory · not a benchmark`, and it says plainly that the first run
  downloads model weights over the network.

## How it works

```
canvas ──► perceive() ──► VisionDetection[] ──► summarizeScreen() ──► ScreenState
             │  object detector (transformers.js, WebGPU→WASM)          │
             │  OCR (tesseract.js, word-level spans)                    ▼
             │  face candidates (MediaPipe BlazeFace, short-range)  toVisualContext()
             │  ROI routing (pad → merge → clamp → cap → crop)          │
             └─ fusion → text / ui_element / sensitive_candidate        ▼
                                                              VisualContext (v_N ids)
```

Page type comes from **two independent signals**: a deterministic lexicon
heuristic over OCR text, and a zero-shot **MobileCLIP-S0** vision tower reading
the pixels with the text withheld. They are fused at
`DEFAULT_VIT_FUSION_WEIGHT = 0.75`, and the ViT **abstains** rather than guessing
when it falls below a raw-similarity floor of `0.20` or a softmax floor of `0.35`
— `pageType` becomes `"unknown"` instead of a confident wrong answer.

### Hand-off surface

| Consumer | Entry point | Shape |
|---|---|---|
| Privacy / redaction engine | `perceive()` → `VisionDetection[]` | includes `type:"face"` and `type:"sensitive_candidate"`; **no** `RedactionType`, no verdict |
| Agent / orchestrator | `toVisualContext()`, `perceptionToVisualContext()` | `VisualContext` — `v_N` ids, `[x,y,w,h]` device pixels, never selectors |
| Anyone | `validateVisualContext()` | returns `string[]`; `[]` means the contract holds — it does not throw |

`sensitive_candidate` is a **detection type, not a decision**. Whether a region is
PII and whether it gets redacted is the privacy engine's call, not vision's.
`perceive()` returns detections plus timings; there is no `screenState` field on
`PerceptionResult` — `summarizeScreen()` is called explicitly by whoever wants one.

---

## Results, by how the data was obtained

Provenance is separated on purpose: a score on pages written for the pipeline
means something different from a score on pages someone else captured.

### Visual-context accuracy (the headline metric)

| Tier | Corpus | Heuristic only | + ViT | Fused | Artifact |
|---|---|---|---|---|---|
| **1 — tuning** | 6 self-authored pages | — | — | **0.9544** | `bench/context-eval/results.json` |
| **2 — adversarial** | 7 deliberately hostile pages | 0.5795 | **0.8795** | 0.8795 | `benchmarks/results/stress-eval.json` |
| **3 — holdout** | **17 third-party-captured** pages | 0.4948 | **0.6595** | 0.6389 | `benchmarks/results/holdout-eval.json` |

Tier 1 is a **tuning** number and is reported as one — it is here because a
pipeline that cannot score well on pages written for it is broken, not because it
demonstrates generalization. Tier 3 is the honest number: page-type accuracy goes
**0.1765 → 0.5882** once the ViT is in the loop, and metric 1 goes **0.4948 →
0.6389**. On that set ViT-only (0.6595) actually beats the fused score (0.6389),
and the fusion weight was **deliberately not re-tuned** on it — re-tuning on the
holdout would destroy the only unseen corpus in the repo. The gap is recorded
instead of removed.

### OCR (word level, synthetic corpus)

Precision **1** · Recall **0.9592** · F1 **0.9792** · mean CER **0.1576**
— `benchmarks/results/ocr-eval.json`

Precision 1 is a statement about crisp synthetic glyphs, not about a photo of a
screen. Mean CER 0.1576 is the counterweight in the same table: characters inside
a matched word are *not* perfect, which is exactly why key-text recall is scored
on normalized tokens.

### Latency and resource

Warm medians from **saved browser cells** — `benchmarks/results/browser-*.json`.
Chrome evidence never fills a Firefox row and WebGPU never fills a WASM row.

| Browser | Backend | Object detector | ViT page type | dtype | JS heap |
|---|---|---|---|---|---|
| Chrome | WebGPU | **732.6 ms** | 94.0 ms | fp16 | 172 MB |
| Chrome | WASM | 6075.3 ms | 252.8 ms | fp32 | 172 MB |
| Firefox | WebGPU | **1404.0 ms** | 200.0 ms | fp16 | not exposed |
| Firefox | WASM | 5632.0 ms | 226.0 ms | fp32 | not exposed |

Against the **2000 ms** warm budget, the best proven configuration per browser is
**732.6 ms (Chrome)** and **1404.0 ms (Firefox)** — both inside it. The WASM
fallback is over budget and is reported as over budget; it exists so the pipeline
still runs where WebGPU does not.

- **Resolution sweep knee — `benchmarks/results/sweep.json`:** 0.75× input holds
  metric 1 at **0.9544** for **62.5 ms** and **12.5 MB**. Curves are on disk at
  `benchmarks/results/sweep-accuracy-vs-latency.svg`.
- **Model-size sweep (Node, 4 candidates — `benchmarks/results/node-*.json`):**
  `detr-resnet-50` fp32 is 159.1 MB / 961.1 ms / 38.2 MB heap / 547.9% CPU. Across
  the candidates model size spans **17.29×** while latency spans only **1.54×**,
  and the *largest* model is **1.41× faster** than the smallest — download size is
  not a latency proxy here, and the sweep says so.
- **ROI routing — `benchmarks/results/roi-bench.json`:** routing the detector at
  only changed regions (4.1% coverage) runs at **0.165×** full-frame — ~6× faster.
  Routing it at *all* regions is **2.323× slower** than the full frame. Both are
  published; the losing configuration is not hidden.

---

## Verification: how a claim earns PASS

The matrix is **computed, never stored**. `npm run verify:matrix` re-derives every
row from the artifacts on disk each time it runs, so a claim moves when the
evidence moves.

The status vocabulary is `PASS | PARTIAL | NOT_VERIFIED | NOT_APPLICABLE` — **there
is deliberately no FAIL**, because the interesting distinction is *proven* vs *not
yet proven*, not pass vs fail. The rules:

- PASS requires a live run or a saved artifact. Prose is not evidence.
- Chrome evidence cannot fill a Firefox cell; WebGPU cannot fill a WASM cell.
- A headless/embedded Chromium capture caps at **PARTIAL**, never PASS.
- Reports carry **no pixels and no recognized text**; face boxes are never persisted.
- An interrupted batch leaves rows unmarked rather than optimistic.

Current state: **R1–R16 all PASS → `VERIFIED`**, covering the local WebGPU/WASM
pipeline (R1), both browsers measured (R2), screen-state scoring (R3), face
candidates in a real browser (R4), ROI routing (R5), the accuracy/latency sweep
(R6), resource reporting (R7), the labelled corpus (R8), the <2 s warm budget
(R9), the role boundary (R10), engine swappability (R11), the data policy (R12),
a genuine in-browser ViT (R13), ViT contribution with OCR withheld (R14),
generalization outside the tuning corpus (R15), and ViT abstention (R16). Full
evidence strings and caveats: [docs/vision/role4-status.md](docs/vision/role4-status.md).

**One row is honest about what it does not prove.** R4 is PASS on a face count of
**zero** — it proves BlazeFace loaded and executed in a real browser, which no
Node test can, and *not* that the frame contained a face. BlazeFace resizes to
~128×128, so only a face's *fraction* of the submitted image survives; on a
1920×1080 frame the head in question arrives as ~7×4 px. `perceive({ faceROI })`
re-runs the detector on cropped head regions (~174× the tensor area) and closes
the gap; the mechanism and the open measurement are both written down rather than
smoothed over.

### Reproducing it

```bash
cd packages/vision
npm ci
npm run typecheck
npm test                  # 491 tests, deterministic, no downloads
npm run verify:build      # bundle the browser entry
npm run evidence:collect  # rebuild the manifest from what is on disk
npm run status:doc        # regenerate docs/vision/role4-status.md
npm run verify:matrix     # recompute R1–R16
```

The individual benchmarks — `ocr:eval`, `context:eval`, `vit:eval`, `stress:eval`,
`holdout:eval`, `sweep`, `roi:bench`, `bench:node` — regenerate their own
artifacts. `holdout:eval` needs `bench/holdout/pages/`, which is gitignored by
design (see below). For the browser cells, run `verify:serve`, open
`verification.html` in each browser, run the checks, save the cells into
`benchmarks/results/`, then `evidence:collect` again.

`npm run status:doc -- --check` polices five documents: the fully generated
`docs/vision/role4-status.md` plus the generated regions embedded between
`<!-- status:doc:begin … -->` markers in four hand-written docs. It compares with
line endings normalized, so a CRLF checkout cannot make a current document look
stale. **This root README is not one of the five** — it is hand-maintained, which
is why every figure above names its artifact.

## Data and privacy policy

- **Nothing leaves the device.** Perception, OCR, page typing and face candidates
  all run locally. The only network traffic is the one-time model-weight fetch.
- **Reports and artifacts contain no pixels and no recognized text.** Face boxes
  are never written to disk.
- **Only synthetic, non-PII fixtures are committed.** A real human face is PII;
  face checking is done with local user-provided photos that stay out of git.
- **That policy is machine-checked, not asserted.** R12 runs a git inventory —
  `ls-files` plus `log --diff-filter=A` — so it audits *history*, not just the
  working tree. Today: **9 images tracked at HEAD, 9 ever committed, all on the
  machine-generated allowlist.**
- Third-party holdout captures live in `bench/holdout/pages/` and are gitignored;
  the label file is hashed so scores cannot be quietly re-labelled.

---

## Repository layout

```
EYEGLASS/
├─ role4.bat                     Windows entry point — menu + one-shot commands
├─ bench/
│  ├─ context-eval/              6 labelled development pages + ground truth
│  └─ holdout/                   third-party captures (pages/ gitignored) + labels
├─ docs/
│  ├─ protocol/                  visual-context.md, vision-privacy.md
│  └─ vision/                    role4-status.md (GENERATED), browser-verification.md,
│                                eval-provenance.md, model-selection.md
└─ packages/
   ├─ shared/interop.ts          cross-role type contract (Role 1, frozen)
   └─ vision/
      ├─ src/                    the pipeline — DOM-free, no node: builtins
      │   perception.ts vision-engine.ts vision-adapter.ts ocr.ts ocr-tesseract.ts
      │   face-detection.ts mediapipe-face.ts vit-classifier.ts screen-state.ts
      │   visual-context.ts roi.ts geometry.ts preprocessing.ts clock.ts
      ├─ tests/                  491 unit tests, DI fakes, no network
      └─ benchmarks/
          ├─ *.html              the served pages
          ├─ results/            saved evidence artifacts (19 files)
          └─ dist/               esbuild bundle (generated)
```

`src/` is kept DOM-free, and any `node:` import anywhere in its bundled graph
**fails the build** rather than being silently shimmed. The dependency direction
runs one way — `benchmarks/` imports `src/`, never the reverse — which is what
keeps the same code running in a browser, in Node tests and in the benchmarks
without a second implementation.

### Documentation

| Document | Contents |
|---|---|
| [docs/vision/role4-status.md](docs/vision/role4-status.md) | **Generated.** Every metric, every artifact path, the full R1–R16 matrix, limitations. Never hand-edited. |
| [docs/vision/browser-verification.md](docs/vision/browser-verification.md) | How the browser cells are captured and what caps at PARTIAL. |
| [docs/vision/eval-provenance.md](docs/vision/eval-provenance.md) | Where each corpus came from and why the tiers are kept apart. |
| [docs/vision/model-selection.md](docs/vision/model-selection.md) | Why these models, with the sweep behind the choice. |
| [docs/protocol/visual-context.md](docs/protocol/visual-context.md) | The `VisualContext` wire contract. |
| [docs/protocol/vision-privacy.md](docs/protocol/vision-privacy.md) | What vision may and may not emit. |
| [packages/vision/README.md](packages/vision/README.md) | Engineering detail: APIs, options, every script. |

---

## Limitations, stated rather than worked around

- **Browser GPU bytes-in-use cannot be measured.** WebGPU exposes adapter
  *limits*, not consumption, and there is no VRAM analogue of
  `performance.memory`. Every `gpuMemMB` is therefore empty, not estimated.
- **Per-candidate heap and CPU share inside a page cannot be measured.** Only
  Chromium exposes a JS heap and no browser exposes CPU share, so the
  size/heap/CPU table is explicitly the Node sweep. **Firefox reports no heap at
  all** — its cells say "not exposed" instead of inheriting Chrome's number.
- **The WASM path is over the 2 s warm budget** (5.6–6.1 s). It is the
  works-everywhere fallback, not the headline configuration.
- **The COCO object detector contributes almost nothing on rendered UI** — a
  measured **1 detection per frame** across all candidates, because a settings page
  contains no COCO classes. That finding is why a zero-shot ViT exists in this
  package instead of a claim that the detector reads the screen.
- **Tier 3 is 17 pages** — enough to clear the 8-page floor and separate the
  conditions, not enough for a tight confidence interval.
- **ROI ratios are Node/CPU only.** Browser WebGPU has per-crop upload and
  kernel-launch costs that do not exist there; the artifact carries that caveat.
- **Latency is wall-clock everywhere.** Accuracy and heap reproduce; medians move a
  few ms per run and are not quotable to 0.1 ms.
- **Out of scope on purpose:** vision makes no redaction or transmission decision,
  and there is no prompt-injection defence here because the problem statement does
  not ask for one.

---

<sub>Built for Smart India Hackathon 2026, PS 26171. All committed fixtures are
synthetic and non-PII. Model weights are open-weights and fetched once, on device.</sub>
