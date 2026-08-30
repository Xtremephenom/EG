# bench/context-eval — Metric 1: accuracy of visual context from screen

This is the evaluation substrate for **metric 1** (accuracy of visual context
from the screen, 25% of the challenge score — the largest single weight). It is
co-owned by the Local Vision Engineer (Role 4, who produces the screen
understanding) and the Evaluation Engineer (Role 6, who owns scoring rigour).

Metric 1 asks a concrete question: **given a screenshot, does the on-device
vision stack correctly understand what is on the page?** Not "did OCR read the
pixels" alone, but "what kind of screen is this, what are the interactive
elements, what is the current state" — the output of
[`summarizeScreen`](../../packages/vision/src/screen-state.ts).

## What is here

- `ground-truth.json` — labelled pages. Each entry is a synthetic browser screen
  plus the ground-truth answers about it: page type, expected interactive
  controls, boolean facts, and key texts. **Synthetic / non-PII only (§28)** —
  every page is generated, no real personal data.
- `pages/*.png` — the rendered pages (written by the runner from the shared
  synthetic corpus in `packages/vision/benchmarks/generate-corpus.ts`, so the
  pixels are deterministic and identical to the OCR corpus).
- `results.json` — written by the runner: per-page scores + the aggregate
  metric-1 number.

## Scoring

Each page is scored on four axes, combined into a weighted composite
(see [`context-eval-core.ts`](../../packages/vision/benchmarks/context-eval-core.ts)):

| Axis | Weight | Question |
|------|--------|----------|
| Page type | 0.35 | Did we name the screen right (login / table / dashboard / …)? |
| Facts | 0.25 | Password field? submit action? tabular data? faces? text input? |
| Interactive recall | 0.20 | Did we find the expected controls? |
| Key-text recall | 0.20 | Did OCR read the words that matter? |

`metric1Score` is the mean per-page composite.

### Honesty note

On synthetic browser UI the object detector (DETR/COCO baseline) contributes ~0
detections — it is trained on natural photos, not rendered widgets (confirmed
empirically; see `docs/vision/model-selection.md`). So screen understanding here
is carried by **OCR + the screen-state reasoner**, which is exactly where the
signal is for document/UI screens. Faces and object candidates are exercised
separately (`tests/face-detection.*`); this harness reports what it actually
measures rather than crediting the detector for work it does not do.

## Running it

From `packages/vision/` (dependencies resolve there):

```bash
npx tsx benchmarks/context-eval.ts
```

First run downloads the Tesseract `eng` traineddata + WASM core; subsequent runs
are offline-cacheable. The runner renders the pages, runs the OCR pipeline +
`summarizeScreen`, scores against `ground-truth.json`, and writes `results.json`
here plus a summary to stdout.

The pure scoring core is unit-tested offline (no OCR, no network) in
`packages/vision/tests/context-eval.test.ts`.
