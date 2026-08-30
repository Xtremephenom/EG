# Role 4 — Browser verification: procedure and honest current state

Every accuracy number in Role 4 comes from Node. **Two of the five challenge
metrics do not live in Node.** Metric 4 is *client-side* resource utilisation and
metric 5 is end-to-end latency in the user's browser, so a Node heap reading and
a WASM execution provider under `node v24.18.0` are not evidence for either. This
document is the procedure that closes that gap, and the record of exactly how far
it is closed today.

It is referenced from
[`vit-eval.ts`](../../packages/vision/benchmarks/vit-eval.ts) — every artifact
that reports a Node latency points here so the caveat travels with the number.

## What counts as a browser measurement

The unit of evidence is a **cell**: one `(browser, backend)` pair, measured live
in that browser. The matrix is exactly four cells and nothing is inferred from
anything else:

| | WebGPU | WASM |
| --- | --- | --- |
| **Chrome** | cell | cell |
| **Firefox** | cell | cell |

Three rules are enforced in
[`verify-core.ts`](../../packages/vision/benchmarks/browser/verify-core.ts)
(`deriveBrowserMatrix`), not left to the reader:

- **Chrome evidence never fills a Firefox cell.** Different engine, different
  WebGPU implementation, different WASM build.
- **A resolved WebGPU backend fills only the WebGPU cell**, never WASM, and
  vice-versa. To claim the WASM row you must actually run on WASM.
- **Either local model proves a cell.** The DETR detector and the MobileCLIP ViT
  are both real ONNX graphs on the same execution provider, so either one
  executing proves that provider works there. The `detail` string always names
  which model was measured, so a DETR-proven cell is distinguishable from a
  ViT-proven one.

Unproven cells are `NOT_VERIFIED` with provenance `manual-pending`. They are
never blank and never optimistic.

## Embedded Chromium is its own runtime

`detectBrowser()` checks for `Electron/` and `wv` **before** `Chrome/`, because
an Electron shell and an Android WebView both report `Chrome/<version>` in their
user agent and run the same Blink + Dawn stack. A naive check calls that Chrome,
and the matrix would then claim a Chrome cell that nobody ever opened Chrome for.

So embedded Chromium is the runtime `chromium-embedded`. Its measurements are
real and are reported; they map onto the Chrome row as **PARTIAL, never PASS**.
The measurement is ours to report, the label "Chrome" is not ours to hand out.

## Procedure

```bash
cd packages/vision
npm run verify:build     # bundles src/ for the browser (esbuild, no node: builtins)
npm run verify:serve     # 127.0.0.1 only, port 5599, COOP/COEP opt-in
```

Then, **in each browser in turn**, open
`http://127.0.0.1:5599/benchmarks/verification.html` and:
1. Check `navigator.gpu` in the console first. If it is `undefined` you are on
   the WASM path in that browser and the WebGPU cell stays `NOT_VERIFIED` — that
   is a result, not a failure to record.
2. **Leave the "local image" picker empty.** The default is the one committed
   fixture, `packages/vision/tests/test-image.png` (a synthetic
   citizen-services dashboard, 1920×1080), and it is the workload every generated
   table quotes. A cell measured on some other image is still a real run, but no
   WebGPU-vs-WASM ratio can be stated across a pair that did not share an input,
   and nobody else can reproduce a number measured on an image the repo does not
   ship. The saved cell records which one it was, so this is checkable rather than
   trusted.
3. Run the detector and the page-type classifier sections — or
   **Run all applicable live checks**, which includes both. Each writes a live
   cell for the `(browser, backend)` actually resolved.
4. Switch the backend selector to the other backend and run again **without
   reloading the page.** The accumulator is latest-wins per `(browser, backend)`
   and is not cleared by the dropdown, so one tab ends up holding both cells; a
   reload is what would throw the first one away.
5. Click **Save browser cells (JSON)**. It writes one
   `browser-<browser>-<backend>.json` per proven cell — after step 4, two files.
6. Move those files into `benchmarks/results/`. They are what makes the proof
   survive a reload — `npm run evidence:collect` picks them up into
   `verification-manifest.json`, and the matrix reads them on the next open.

Repeat in the other browser. Do not skip the save step: a live cell that is
never saved leaves the matrix `NOT_VERIFIED` the moment the tab closes.

Two things worth knowing before you start. The address must be `127.0.0.1` and
not `localhost`: `serve.mjs` binds IPv4 only, and a host that resolves `localhost`
to `::1` first makes a running server look like one that never started. And
whichever cell you re-save, **the detector must have run in that same session** —
saving overwrites by filename, so a classifier-only pass would replace the cell
and take its DETR latency with it, which the generated tables quote.
`role4.bat capture` walks this whole procedure with the same wording.

## Current state

Generated from the saved cell artifacts — this section is written by
`npm run status:doc`, so it cannot drift from `benchmarks/results/`:

<!-- status:doc:begin cell-matrix -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| cell | status | workload | evidence |
| --- | --- | --- | --- |
| chrome / webgpu | `PASS` | default fixture test-image.png 1920×1080 | artifact: packages/vision/benchmarks/results/browser-chrome-webgpu.json (detector Xenova/detr-resnet-50, warm median 732.6ms; ViT Xenova/mobileclip_s0 fp16, warm median 94.0ms; on… |
| chrome / wasm | `PASS` | default fixture test-image.png 1920×1080 | artifact: packages/vision/benchmarks/results/browser-chrome-wasm.json (detector Xenova/detr-resnet-50, warm median 6075.3ms; ViT Xenova/mobileclip_s0 fp32, warm median 252.8ms; on… |
| firefox / webgpu | `PASS` | default fixture test-image.png 1920×1080 | artifact: packages/vision/benchmarks/results/browser-firefox-webgpu.json (detector Xenova/detr-resnet-50, warm median 1404.0ms; ViT Xenova/mobileclip_s0 fp16, warm median 200.0ms;… |
| firefox / wasm | `PASS` | default fixture test-image.png 1920×1080 | artifact: packages/vision/benchmarks/results/browser-firefox-wasm.json (detector Xenova/detr-resnet-50, warm median 5632.0ms; ViT Xenova/mobileclip_s0 fp32, warm median 226.0ms; on… |

Derived by `deriveBrowserMatrix()` from what is on disk — the same function the
dashboard calls. Re-run `npm run evidence:collect && npm run status:doc` after
saving a cell and this table moves on its own.
<!-- status:doc:end cell-matrix -->

Measured numbers per cell:

<!-- status:doc:begin measured-cells -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| browser | backend | DETR-ResNet-50 warm median | MobileCLIP-S0 (ViT) warm median | JS heap used | measured on |
| --- | --- | --- | --- | --- | --- |
| chrome | wasm | 6075.3 ms | 252.8 ms | 172 MB | default fixture test-image.png 1920×1080 |
| chrome | webgpu | 732.6 ms | 94.0 ms | 172 MB | default fixture test-image.png 1920×1080 |
| firefox | wasm | 5632.0 ms | 226.0 ms | not exposed | default fixture test-image.png 1920×1080 |
| firefox | webgpu | 1404.0 ms | 200.0 ms | not exposed | default fixture test-image.png 1920×1080 |
<!-- status:doc:end measured-cells -->

Every artifact carries `provenance: "live-session"` and metrics only — no raw
image, no recognized OCR text.

## What the cells establish

- **The WebGPU→WASM fallback is not cosmetic.** The same DETR graph is several
  times slower on WASM in both browsers. Any latency claim that does not name its
  backend is meaningless, which is why a cell is a `(browser, backend)` pair and
  never just a browser.
- **The ViT is affordable in a browser.** The page-type classifier costs a small
  fraction of the detector on the same execution provider — the classifier is not
  what makes a browser run expensive.
- **fp16 is a WebGPU-only choice.** `defaultVitDtypeFor` returns fp16 only there;
  the WASM cells ran fp32 deliberately, because quantizing a metric-learning model
  destroys its embedding geometry (measured: 1/6 vs 6/6 page-type accuracy at
  int8 — see [eval-provenance.md](eval-provenance.md)).
- **Heap is measurable but coarse, and Chromium-only.** The probe reads
  `performance.memory`, which Firefox does not implement — every Firefox row reads
  "not exposed" rather than borrowing the Chrome figure. It is a whole-tab number,
  so treat it as an order-of-magnitude metric-4 input, not a per-model
  attribution.
- **Embedded Chromium is kept, and capped.** `detectBrowser()` checks
  `Electron/`/`wv` before `Chrome/`, so an Electron/WebView capture is recorded as
  `chromium-embedded` and maps onto the Chrome row as `PARTIAL`, never `PASS`.
  Same Blink+Dawn stack, but nobody opened Chrome for it.

## What remains, and who has to do it

<!-- status:doc:begin remaining -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

Nothing. Every requirement row and every `(browser, backend)` cell is `PASS`
from a saved artifact. Re-running the procedure above re-measures; it cannot
raise the status further.
<!-- status:doc:end remaining -->

When a browser's `navigator.gpu` is `undefined`, record the WASM cell and leave
the WebGPU cell `NOT_VERIFIED` with that reason attached — Firefox's WebGPU
rollout is platform-staged, so the answer legitimately differs per machine. That
is a result, not a failed run.

Any metric-4 or metric-5 figure whose cell is not `PASS` is provisional and
labelled as such in its own artifact. That is the honest state, and the harness
reports it rather than rounding it up.
