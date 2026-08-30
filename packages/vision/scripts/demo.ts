/**
 * Role 4 end-to-end demo (§37).
 *
 * Renders a synthetic browser page, runs the local perception pipeline
 * (createDefaultPipeline), and prints the three things Role 4 hands off: the
 * VisionDetection[] that Role 5 (Privacy) consumes, the ScreenState that IS
 * metric 1, and the VisualContext (v_N ids) the agent addresses elements by.
 *
 *   npm run demo                 # OCR-primary (fast; no large model download)
 *   PAGE=dashboard npm run demo  # pick a corpus page
 *   VISION=1 npm run demo        # also run the object detector (downloads DETR)
 *   PAGETYPE=1 npm run demo      # also run the ViT page-type classifier (downloads MobileCLIP-S0)
 *
 * Synthetic, non-PII data only (§28). Because the corpus is synthetic, this demo
 * prints recognized text; in production the same summary would elide it.
 */

import { tmpdir } from "node:os";
import { writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { renderPage, CORPUS } from "../benchmarks/generate-corpus.js";
import {
  createDefaultPipeline,
  summarizeScreen,
  toVisualContext,
  validateVisualContext,
} from "../src/index.js";

function pct(n: number): string {
  return `${Math.round(n * 100)}%`;
}

async function main() {
  const pageName = process.env.PAGE ?? "invoice-table";
  const enableVision = process.env.VISION === "1";
  const enablePageType = process.env.PAGETYPE === "1";
  const spec = CORPUS.find((s) => s.name === pageName);
  if (!spec) {
    throw new Error(
      `Unknown PAGE "${pageName}". Options: ${CORPUS.map((s) => s.name).join(", ")}`
    );
  }

  const frame = { width: spec.width, height: spec.height };
  const tmpPng = join(tmpdir(), `rdx-vision-demo-${process.pid}.png`);
  writeFileSync(tmpPng, await renderPage(spec));

  console.log(`\n[demo] page="${pageName}" (${spec.width}x${spec.height})`);
  console.log(
    `[demo] vision=${enableVision ? "on" : "off (OCR-primary)"}  vit=${enablePageType ? "on" : "off"}  — initializing local pipeline…`
  );

  const { pipeline, backend, pageTypeClassifier, dispose } = await createDefaultPipeline({
    enableVision,
    pageType: enablePageType,
  });

  try {
    const result = await pipeline.perceive(tmpPng, { frame });
    const { detections, timings } = result;

    console.log(
      `[demo] backend=${backend ?? "n/a"}  timings: vision=${timings.visionMs.toFixed(0)}ms ocr=${timings.ocrMs.toFixed(0)}ms vit=${timings.vitMs.toFixed(0)}ms total=${timings.totalMs.toFixed(0)}ms`
    );

    // Breakdown by (type, source) — the shape Role 5 reasons over.
    const byKey = new Map<string, number>();
    for (const d of detections) {
      const k = `${d.type}/${d.source}`;
      byKey.set(k, (byKey.get(k) ?? 0) + 1);
    }
    console.log(`\n[demo] ${detections.length} VisionDetection(s):`);
    for (const [k, n] of [...byKey.entries()].sort()) {
      console.log(`   ${k.padEnd(28)} ${n}`);
    }

    console.log(`\n[demo] detail (bbox = [x, y, w, h], top-left, screen px):`);
    for (const d of detections) {
      const box = `[${d.bbox.map((v) => String(v).padStart(4)).join(", ")}]`;
      const txt =
        d.type === "text" && d.text ? `  "${d.text}"` : "";
      const spans = d.spans?.length ? `  (${d.spans.length} spans)` : "";
      console.log(
        `   ${d.type.padEnd(20)} ${d.source.padEnd(7)} conf=${pct(d.confidence).padStart(4)} ${box}${txt}${spans}`
      );
    }

    // --- Metric 1: the ScreenState understanding ----------------------------
    // This is the deliverable the challenge scores at 25%: what kind of page is
    // this, what can be acted on, what is its current state. No verdict about
    // sensitivity is emitted here — that is Role 5's call.
    const state = summarizeScreen(detections, {
      frame,
      ...(result.pageTypePrior ? { vitPrior: result.pageTypePrior } : {}),
    });

    console.log(`\n[demo] ScreenState (metric 1):`);
    console.log(
      `   pageType             ${state.pageType} (conf ${state.pageTypeConfidence.toFixed(3)}, decided by: ${state.pageTypeSource})`
    );
    if (pageTypeClassifier) {
      const c = result.pageTypeClassification;
      if (c) {
        const top = Object.entries(c.similarities)
          .sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0))
          .slice(0, 3)
          .map(([k, v]) => `${k} ${(v ?? 0).toFixed(3)}`)
          .join("  ");
        console.log(
          `   vit                  ${c.model} ${c.backend}/${c.dtype} → ${c.pageType} (p ${c.confidence.toFixed(3)}, ${c.latencyMs.toFixed(0)}ms)`
        );
        console.log(`   vit similarity       ${top}`);
      }
      if (!result.pageTypePrior) {
        console.log(
          `   vit prior            abstained (below the similarity/confidence floor) — the heuristic decides alone`
        );
      }
    }
    const factLine = Object.entries(state.facts)
      .map(([k, v]) => `${k}=${v}`)
      .join(" ");
    console.log(`   facts                ${factLine}`);
    console.log(
      `   headings             ${state.headings.length ? state.headings.join(" | ") : "(none)"}`
    );
    console.log(
      `   interactive          ${state.interactiveElements.length} element(s): ${
        state.interactiveElements
          .slice(0, 6)
          .map((e) => `${e.role}:"${e.text ?? ""}"`)
          .join(", ") || "(none)"
      }`
    );
    console.log(`   summary              ${state.summary}`);

    // --- The agent wire shape: VisualContext with v_N ids -------------------
    // Reuses the ScreenState just computed so the heuristic does not run twice.
    const context = toVisualContext(detections, { frame, screen: state });
    const problems = validateVisualContext(context);
    console.log(`\n[demo] VisualContext → agent (ids, never selectors):`);
    console.log(
      `   ${context.elements.length} element(s), ${context.interactiveIds.length} actionable: ${
        context.interactiveIds.slice(0, 8).join(", ") || "(none)"
      }`
    );
    console.log(
      `   first element        ${context.elements[0]?.id ?? "n/a"} ${context.elements[0]?.role ?? ""} [${(context.elements[0]?.bbox ?? []).join(", ")}]`
    );
    console.log(
      `   contract validation  ${problems.length === 0 ? "PASS" : `FAIL — ${problems.join("; ")}`}`
    );
    if (problems.length > 0) process.exitCode = 1;

    // Contract self-check (mirrors what Role 5 can rely on).
    const contractOk = detections.every(
      (d) =>
        (d.type !== "text" || (typeof d.text === "string" && d.text.length > 0)) &&
        (!d.spans ||
          d.text === d.spans.map((s) => s.text).join(" ")) &&
        d.bbox[0] >= 0 &&
        d.bbox[1] >= 0 &&
        d.bbox[0] + d.bbox[2] <= frame.width &&
        d.bbox[1] + d.bbox[3] <= frame.height &&
        d.confidence >= 0 &&
        d.confidence <= 1
    );
    console.log(
      `\n[demo] interop contract check: ${contractOk ? "PASS" : "FAIL"} (text populated, spans reconstruct text, boxes in-frame, confidence in [0,1])`
    );
    if (!contractOk) process.exitCode = 1;
    console.log(
      `[demo] → VisionDetection[] goes to Role 5 (Privacy); ScreenState + VisualContext go to the agent.\n`
    );
  } finally {
    await dispose();
    rmSync(tmpPng, { force: true });
  }
}

main().catch((err) => {
  console.error("[demo] FAILED:", err instanceof Error ? err.message : err);
  process.exitCode = 1;
});
