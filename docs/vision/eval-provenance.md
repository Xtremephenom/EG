# Role 4 — Eval provenance: what each corpus can and cannot support

Metric 1 (accuracy of visual context from the screen, 25% — the largest single
weight) is scored three times in this repo. One scorer
([`context-eval-core.ts`](../../packages/vision/benchmarks/context-eval-core.ts)),
three corpora, three different claims. **The numbers are directly comparable to
each other and are not interchangeable as evidence.** A 0.95 on pages we wrote
and a 0.95 on pages a stranger wrote mean different things, and only one of them
answers "does this work on the real web?".

This document is the ledger: for each corpus, who authored the pixels, what the
number supports, what it does not, and which constants were fitted against it. It
is referenced from
[`stress-corpus.ts`](../../packages/vision/benchmarks/stress-corpus.ts) and
[`bench/holdout/README.md`](../../bench/holdout/README.md).

## The three tiers

| # | corpus | who authored the pixels | supports | cannot support |
| --- | --- | --- | --- | --- |
| 1 | [`bench/context-eval/`](../../bench/context-eval/) | us (generated) | the pipeline works on pages designed for it; the tuning surface | anything about unseen input — the lexicons were fitted here |
| 2 | [`stress-corpus.ts`](../../packages/vision/benchmarks/stress-corpus.ts) | us, adversarially | robustness to unseen **wording and layout** | real-world distribution |
| 3 | [`bench/holdout/`](../../bench/holdout/) | **someone else** | **it works on real pages** | per-site conclusions — it is a sample, not a survey |

Page counts and scores are deliberately absent from that table: they move, and a
hand-typed count is exactly what went stale here before. The live figures are in
the generated ledger under [Current state](#current-state) below.

Tiers 1 and 2 are self-authored. That is a real limitation, it is stated inside
every artifact they produce, and tier 3 is the only fix for it — no tier-1 or
tier-2 score can substitute, by construction.

## Tier 1 — dev corpus (self-authored, the tuning surface)

Six deterministic renders from
[`generate-corpus.ts`](../../packages/vision/benchmarks/generate-corpus.ts):
`login-form`, `dashboard`, `invoice-table`, `article`, `card-grid`, `settings`.
Labels live in `ground-truth.json`, written alongside the generator specs.

```
heuristic   page type 6/6   metric 1 = 0.9544
vit         page type 6/6   metric 1 = 0.9544
fused       page type 6/6   metric 1 = 0.9544
facts 0.9667 · interactive recall 0.8889 · key-text recall 0.9246
ViT per-image median 40ms (node, cpu/fp32)
```

Artifacts: [`bench/context-eval/results.json`](../../bench/context-eval/results.json)
(heuristic only) and
[`results/vit-ablation.json`](../../packages/vision/benchmarks/results/vit-ablation.json)
(all conditions + the weight sweep). Commands: `npm run context:eval`,
`npm run vit:eval`.

**What this number is for.** It shows the pipeline is wired correctly end to end
and it is where the screen-state lexicons and page-type weights were tuned. That
makes it a development instrument, not evidence of generalization: a corpus you
tuned against cannot also measure how you do on input you have not seen. Note
that all three conditions tie here — the corpus is too easy to separate them,
which is exactly why tier 2 exists.

## Tier 2 — adversarial synthetic (self-authored, unseen wording and layout)

Seven pages authored specifically to defeat the screen-state lexicons: unseen
vocabulary, unseen layouts, cross-class decoy words, and one page whose correct
answer is `unknown` (a bare 404). Labels are declared by the generator spec
*before* any pipeline runs, so they cannot drift toward the output.

```
heuristic   page type 1/7 (0.1429)   metric 1 = 0.5795
vit raw     page type 6/7 (0.8571)
vit         page type 7/7 (1.0)      metric 1 = 0.8795
fused       page type 7/7 (1.0)      metric 1 = 0.8795
weight sweep (page type):  0 → 3/7 · 0.25 → 4/7 · 0.5 → 6/7 · 0.75 → 7/7 · 1 → 7/7
```

Artifact: [`results/stress-eval.json`](../../packages/vision/benchmarks/results/stress-eval.json).
Command: `npm run stress:eval`.

**This is the load-bearing measurement in Role 4.** It is the answer to "is your
local vision model doing real work, or is it OCR with extra steps?" — on the same
pixels, with the same OCR spans available to both, the word-list heuristic gets
one page in seven and the image model gets seven in seven. Metric 1 moves
0.5795 → 0.8795. The gap is the classifier's contribution, measured rather than
asserted, and the weight sweep above shows it appearing monotonically as the prior
is given more of the vote.

Two details worth quoting accurately: the *raw* classifier is 6/7, and the run
reaches 7/7 only after the abstain gate withdraws on the page that is genuinely
none of the classes and the heuristic supplies `unknown`. And the sweep is
reported for transparency, **not** used to pick the shipped weight — see the
ledger below.

**What it cannot support.** Every page is still ours. Real sites have visual
languages, densities, chrome, themes and languages we did not think to generate.
Tier 2 measures robustness to *our idea of* unseen input.

## Tier 3 — third-party captured (the only real-world number)

Pages captured by hand from software none of us wrote: real sites, vendor demo
pages, open-source app screenshots. Captured with
[`capture.html`](../../packages/vision/benchmarks/capture.html) or the OS
screenshot tool, labelled by hand from the image, scored with the same scorer.
Full rules in [`bench/holdout/README.md`](../../bench/holdout/README.md).

```bash
cd packages/vision
npm run verify:serve      # then open /benchmarks/capture.html
npm run holdout:label     # scaffolds one blank entry per new PNG; never runs the pipeline
npm run holdout:eval      # → results/holdout-eval.json, provenance: third-party-captured
```

<!-- status:doc:begin holdout-status -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

**Status: 17 labelled page(s)**, provenance
`third-party-captured`, so R15 reads `PASS`. Page type: lexicons alone
3/17 (0.1765) → fused
10/17 (0.5882); metric 1
0.4948 → 0.6389. Labels are
pinned by `labelsSha256` `315b647b60b29fa1…` in the
artifact: re-labelling after seeing a score moves the hash. The pages themselves
stay gitignored — third-party screenshots are not ours to redistribute.
<!-- status:doc:end holdout-status -->

Four properties make this tier mean something, and all four are enforced in code:

- **Recorded source.** `capturedFrom` is required per page —
  [`holdout-eval.ts`](../../packages/vision/benchmarks/holdout-eval.ts) throws
  without it. A held-out page with no provenance cannot be shown to be third-party.
- **Label before score.** `holdout:label` reads only the PNG header for the frame
  size and never invokes the classifier, so it cannot anchor a label. The report
  records `labelsSha256`, so a label edited after seeing a score moves the hash
  and shows up in the diff between two runs.
- **A page floor, not just a tag.** `HOLDOUT_MIN_PAGES = 8` in
  [`verify-core.ts`](../../packages/vision/benchmarks/browser/verify-core.ts). On
  two or three pages a single label call swings page-type accuracy by 30–50
  points, so the tag alone must not promote R15. Below the floor the score is
  still written and printed — it is the *status* that is withheld, not the number.
- **Pixels stay local.** `bench/holdout/pages/` is gitignored. Third-party
  screenshots are not ours to redistribute, and it keeps incidental PII out of the
  repo. Only `labels.json` and the eval output are committed.

## The OCR-blind condition is a diagnostic, not a tier

All three runners also score a condition with the OCR detections withheld
entirely — pixels only. On tier 1: `ocrBlindHeuristic` page type **0/6**,
`ocrBlindVit` **6/6**. That is the canvas/WebGL/map case, where a text-only
pipeline has nothing to read and returns nothing, and it is reported as a
diagnostic rather than a headline because production always has OCR available. The
held-out set is asked for at least one such page for the same reason.

## What was fitted against what

A provenance claim is only as good as the record of which corpus touched which
constant. Every tunable in the metric-1 path:

| constant / component | value | fitted against | how it was chosen |
| --- | --- | --- | --- |
| screen-state lexicons + page-type score weights | — | **tier 1** | hand-tuned on the dev corpus. This is why tier 2 shows heuristic 1/7: it is a fixed word list meeting vocabulary it was not tuned for. |
| `PAGE_TYPE_PROMPTS` → `PAGE_TYPE_TEXT_BANK` (21 prompts) | — | **nothing** | generic English descriptions, written once, zero-shot. No page in any corpus was used to select or reword them. |
| `DEFAULT_VIT_FUSION_WEIGHT` | 0.75 | **nothing** | argued from the two signals' failure modes: the heuristic fails *confidently wrong*, the classifier fails by low similarity and abstains, so a confidently-wrong signal must not outvote a gated one. Tier 1's sweep is flat (6/6 at every weight from 0 to 1) and fitting it on tier 2 would have destroyed tier 2 as a held-out set. Both sweeps are published in full so the choice is auditable. |
| `DEFAULT_VIT_MIN_SIMILARITY` | 0.20 | **tiers 1 + 2 (13 pages)** | the one hand-calibrated number in the ViT path. Correct calls sat in 0.224–0.324; the page whose true answer is `unknown` topped out at 0.157. 0.20 sits in that gap. |
| `DEFAULT_VIT_MIN_CONFIDENCE` | 0.35 | **nothing** | secondary softmax floor, there to catch a genuine two-way tie between classes that both match. The similarity floor is the primary gate. |
| `defaultVitDtypeFor` (fp32 on CPU/WASM, fp16 on WebGPU) | — | **tier 1** | int8 measured 1/6 page type against 6/6 at fp32 — quantizing a metric-learning model destroys embedding geometry. |
| metric-1 axis weights (page type 0.35, facts 0.25, interactive 0.20, key text 0.20) | — | **nothing** | Role 6's scoring definition, fixed before any run. Not a Role 4 tunable. |

**The one honest dent in tier 2.** The similarity floor was calibrated on 13
pages, six from tier 1 and seven from tier 2. So for that single constant, tier 2
is no longer a clean held-out set — it was an observation set. Everything else in
the ViT path is untouched by it, and the floor is a coarse threshold rather than a
fitted parameter, but the effect is real and it is one more reason the only
uncompromised generalization number is tier 3.

## Rules that keep the tiers apart

1. **Same scorer, always.** All three tiers go through `scorePage` / `aggregate`.
   A tier-specific scorer would make the comparison meaningless.
2. **Same shipped gate, always.** Every runner calls `toPageTypePrior` and lets
   abstention happen. Abstentions are counted (`abstainedCount`), never bypassed,
   so a tier cannot be flattered by disabling the gate.
3. **Labels never come from the pipeline.** Tiers 1 and 2 take labels from the
   generator's declared intent; tier 3 takes them from a human looking at the
   image. In no tier does a label originate from an output.
4. **A tier is named in its own artifact.** Each report carries `provenance` and a
   `provenanceNote` spelling out what it can and cannot support, so a number
   quoted out of this document still arrives with its caveat attached.
5. **A repo-rendered page is never held out.** If a page in `bench/holdout/pages/`
   was produced by a script in this repo, tier 3 collapses into tier 1 while still
   claiming to be third-party. That is the single worst failure available here.

## How the verification harness reads provenance

R15 — *"Metric 1 measured on pages outside the tuning corpus (generalization)"* —
is the one row that turns this document into a verdict:

| state | R15 |
| --- | --- |
| no tier-2 or tier-3 artifact | `NOT_VERIFIED` — metric 1 is scored only on the corpus it was tuned on |
| tier 2 present, tier 3 absent | `PARTIAL` — wording/layout robustness, explicitly *not* real-world distribution |
| tier 3 present, fewer than 8 pages | `PARTIAL` — the number is reported, with the page count and the reason it is not a generalization result |
| tier 3 present, 8+ pages | `PASS` |

Two things follow from the table that are easy to get wrong when quoting a number:

- The tier-2 PARTIAL and the thin-tier-3 PARTIAL carry **different** evidence
  strings, because they are different limitations. A thin held-out set must not
  borrow the self-authored caveat — that would misdescribe it.
- Tier 3 is the *only* route to PASS. No amount of tier-1 or tier-2 score reaches
  it, by construction.

`npm run evidence:collect` reports a missing `holdoutEval` as
`✗ holdoutEval … (not captured yet)` plus an explicit line that R15 stays PARTIAL
until third-party pages exist. Absence is reported, not silently skipped.

## Current state

Written by `npm run status:doc` from the eval artifacts, so this ledger cannot
disagree with `results/`:

<!-- status:doc:begin tier-ledger -->
<!-- generated by `npm run status:doc` — edit benchmarks/status-doc.ts, not this block -->

| tier | pages | metric 1 (fused) | page type (fused) | artifact |
| --- | --- | --- | --- | --- |
| 1 dev | 6 | 0.9544 | 6/6 (1) | `bench/context-eval/results.json`, `results/vit-ablation.json` |
| 2 adversarial | 7 | 0.8795 | 7/7 (1) | `results/stress-eval.json` |
| 3 third-party | **17** | **0.6389** | **10/17 (0.5882)** | `results/holdout-eval.json` |
<!-- status:doc:end tier-ledger -->

All numbers above were measured under `node v24.18.0 win32/x64` with
`Xenova/mobileclip_s0` at `cpu/fp32`. Node is not a browser: metric 4 is
client-side resource utilisation and metric 5 is end-to-end latency, so the
browser runs are a separate axis of provenance tracked in the verification
harness, not here.

## Reproduce

```bash
cd packages/vision
npm run context:eval     # tier 1, heuristic          → bench/context-eval/results.json
npm run vit:eval         # tier 1, all conditions     → results/vit-ablation.json
npm run stress:eval      # tier 2                     → results/stress-eval.json
npm run holdout:eval     # tier 3                     → results/holdout-eval.json
                         #   (exits 0 and writes nothing while bench/holdout/pages is empty)
npm run evidence:collect # roll all three into the requirement matrix
```

`VIT=0` disables the image model on `stress:eval` and `holdout:eval`, leaving OCR
and heuristics only — useful for isolating the classifier's contribution on a
machine with no model cache. `context:eval` is heuristic-only by construction, and
`vit:eval` computes the heuristic condition itself, so neither takes the flag.

A fourth artifact, [`results/sweep.json`](../../packages/vision/benchmarks/results/sweep.json)
and its two SVGs, sweeps *capture resolution* (0.5×–1.5×) against latency and peak
heap on tier 1. It is a metric-4/5 trade-off curve, not a provenance tier — the
corpus underneath it is the dev corpus, with the same caveat as everything else in
tier 1.

