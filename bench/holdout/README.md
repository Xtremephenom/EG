# Held-out corpus — third-party-captured pages

Metric 1 (accuracy of visual context from the screen, 25%) is scored three times
in this repo, and only one of the three supports a real-world claim:

| corpus | who wrote the pages | what a good score means |
| --- | --- | --- |
| `bench/context-eval/` | us | the pipeline works on pages we designed for it |
| `packages/vision/benchmarks/stress-corpus.ts` | us, adversarially | it survives unseen wording and layout |
| **`bench/holdout/` (this directory)** | **someone else** | **it works on real pages** |

The first two are self-authored. That is a real limitation and it is stated in
every artifact they produce. This directory is how it gets fixed: pages captured
from software none of us wrote, labelled by hand, scored with the same scorer.

Nothing here is generated. If a page in `pages/` was produced by a script in this
repo, the corpus is worthless — put it in `stress-corpus.ts` instead.

## What to capture

Aim for 12–20 pages, roughly balanced across the page types the classifier
knows, plus a few that belong to none of them. **8 labelled pages is the floor**
below which R15 refuses to read PASS — the score is still written and reported,
but on a handful of pages a single label swings page-type accuracy by tens of
points, so it cannot carry a generalization claim.

- `login` — sign-in screens (GitHub, GitLab, a router admin page, a webmail login)
- `form` — checkout, signup, "contact us", a government form, a survey
- `dashboard` — analytics/metrics screens (Grafana demo, a cloud console, a CI overview)
- `table` — search results, an issue list, a pricing comparison, a spreadsheet
- `grid` — a card/tile layout: a product catalogue, a media library, an app launcher
- `article` — a news story, a blog post, documentation, anything long-form
- `settings` — a preferences pane, an account/profile page
- `unknown` — a landing page, a video player, a map, a PDF viewer, a canvas app

Include at least one page where OCR has nothing to read (a canvas/WebGL app, a
map, a chart-only view). Those are the pages the ViT exists for, and they are the
ones a text-only pipeline cannot answer at all.

Prefer variety over volume: different visual languages (Material, Bootstrap,
Tailwind, native OS chrome), different densities, light and dark themes, and at
least one non-English page.

## Rules

1. **Someone else's pixels.** Real sites, vendor demo/sandbox pages, open-source
   app screenshots. Never a page rendered by this repo.
2. **Label before you score.** Write `labels.json` from looking at the image,
   then run the eval. Never adjust a label because the pipeline disagreed — a
   label edited after seeing the output turns a held-out set into a tuning set.
   `holdout-eval.json` records a hash of `labels.json`, so a post-hoc edit is
   visible in the diff between two runs.
3. **No real personal data.** Capture logged-out pages, demo accounts, or
   seeded/sample data. No real names, emails, addresses, card numbers, faces of
   people you know, or anything from your own logged-in accounts. If a page has
   incidental PII, do not capture it — pick another page.
4. **Pages stay local.** `pages/` is gitignored and must remain so. Only
   `labels.json` (text, no pixels) and the eval output are committed. Third-party
   screenshots are not ours to redistribute, and this also keeps the repo clean of
   anything that could contain PII.
5. **Device pixels.** Capture at the resolution you actually browse at; do not
   downscale. `labels.json` records `width`/`height` and the eval clamps
   detections to that frame.

## How to capture

Either way, save PNGs into `bench/holdout/pages/`.

**Option A — the capture tool (no dependencies, stays local).**

```bash
cd packages/vision && npm run verify:serve
```

Open `http://localhost:5599/benchmarks/capture.html`, click **Pick a window or
tab**, choose the window showing the page, then **Grab frame** → **Save PNG**.
The frame is drawn to a canvas in the tab and downloaded; it is never uploaded.
The browser's screen-capture picker is the permission boundary — this tool cannot
see anything you do not explicitly share with it.

**Option B — the OS screenshot tool.** Windows `Win+Shift+S`, macOS
`Cmd+Shift+4`, GNOME `PrtSc`. Save as PNG. Capture the page area, not the whole
desktop.

## How to label

One entry per file in `pages/`. Scaffold the entries, then fill them in:

```bash
cd packages/vision && npm run holdout:label
```

That appends a blank template for every unlabelled PNG and never guesses — it
does not run the pipeline, precisely so it cannot anchor your labels. Then edit
`bench/holdout/labels.json` by hand:

```jsonc
{
  "image": "grafana-play-home.png",
  "labelled": true,              // flip this when the entry is complete
  "capturedFrom": "play.grafana.org/d/000000012/grafana-play-home",
  "capturedAt": "2026-08-29",
  "width": 1920,
  "height": 1080,
  "pageType": "dashboard",       // login | form | table | grid | article | dashboard | settings | unknown
  "interactive": ["search", "dashboards"],   // controls a user could click, lowercased
  "facts": {
    "hasTextInput": true,
    "hasPasswordField": false,
    "hasSubmitAction": false,
    "hasFaces": false,
    "hasTabularData": true
  },
  "keyTexts": ["grafana", "dashboards", "panel"]  // single lowercase tokens OCR should read
}
```

Guidance that keeps labels comparable across pages:

- `pageType` — what a person would call the screen at a glance. If two types fit,
  pick the one the page is *for* (a settings page with a table of API keys is
  `settings`). If none fit, `unknown` is a real answer, not a cop-out.
- `facts` — what is *visible*, not what the page could do. A password field means
  a masked input is on screen. `hasTabularData` means aligned rows and columns.
- `interactive` — the controls you would expect any competent reader to find;
  don't enumerate every link in a nav bar.
- `keyTexts` — individual lowercase tokens, not phrases. Words that carry the
  page's meaning. Skip anything rendered in a decorative or very low-contrast
  font; you are labelling what OCR *should* read, not testing its limits.

## How to score

```bash
cd packages/vision && npm run holdout:eval
```

Writes `packages/vision/benchmarks/results/holdout-eval.json` with the same three
conditions as `stress:eval` (heuristic / ViT / fused), plus an OCR-blind
condition, tagged `provenance: "third-party-captured"`. Then:

```bash
cd packages/vision && npm run evidence:collect
```

R15 in the verification harness flips from PARTIAL to PASS on that artifact —
that is the only route to PASS, and it requires **both** the
`third-party-captured` tag **and** at least 8 labelled pages (`HOLDOUT_MIN_PAGES`
in `benchmarks/browser/verify-core.ts`). A file in this directory is not enough,
and neither is a tag on two pages.

With no pages present both scripts exit 0 and write nothing, and R15 stays
PARTIAL. An empty holdout set is an honest state; a fabricated one is not.
