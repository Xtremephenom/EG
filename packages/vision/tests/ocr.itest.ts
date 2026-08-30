/**
 * OCR integration test (opt-in, real model).
 *
 * Exercises the *real* end-to-end local OCR path — synthetic screenshot ->
 * tesseract.js WASM recognizer -> recognizeText -> VisionDetection[] — and
 * asserts both the interop contract and a recall/precision floor on a clean
 * render. Excluded from the default `npm test` (it is a *.itest.ts, and the
 * first run downloads the eng traineddata + WASM core). Run explicitly:
 *
 *   npm run test:integration
 *
 * It self-skips (rather than fails) when sharp/tesseract or the network for the
 * first-run model fetch are unavailable, so it never breaks an offline CI leg.
 * Synthetic, non-PII corpus only (§28).
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { tmpdir } from "node:os";
import { writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { renderPage, CORPUS, groundTruthFor } from "../benchmarks/generate-corpus.js";
import { createTesseractRecognizer } from "../src/ocr-tesseract.js";
import { recognizeText } from "../src/ocr.js";
import { isValidBBox, isWithinFrame } from "../src/geometry.js";
import { tokenize, prf } from "../benchmarks/text-eval.js";

const TIMEOUT_MS = 180_000;

test(
  "real Tesseract OCR on a synthetic invoice page satisfies the interop contract",
  { timeout: TIMEOUT_MS },
  async (t) => {
    const spec = CORPUS.find((s) => s.name === "invoice-table");
    assert.ok(spec, "invoice-table spec present in corpus");
    const frame = { width: spec.width, height: spec.height };
    const gt = groundTruthFor(spec);

    // --- setup (render + worker). Skip, don't fail, if deps/network absent. ---
    const tmpPng = join(tmpdir(), `rdx-vision-invoice-${process.pid}.png`);
    let recognizer: Awaited<ReturnType<typeof createTesseractRecognizer>>["recognizer"];
    let terminate: () => Promise<void>;
    try {
      const png = await renderPage(spec);
      writeFileSync(tmpPng, png);
      ({ recognizer, terminate } = await createTesseractRecognizer({ lang: "eng" }));
    } catch (err) {
      rmSync(tmpPng, { force: true });
      t.skip(
        `OCR/render deps unavailable (offline first run?): ${err instanceof Error ? err.message : String(err)}`
      );
      return;
    }

    try {
      const dets = await recognizeText(recognizer, tmpPng, { clampFrame: frame });

      assert.ok(dets.length > 0, "expected at least one text detection");

      for (const d of dets) {
        assert.equal(d.type, "text", "detection type is text");
        assert.equal(d.source, "ocr", "detection source is ocr");
        assert.ok(
          typeof d.text === "string" && d.text.length > 0,
          "text is populated for type text"
        );
        assert.ok(isValidBBox(d.bbox), `bbox is valid: ${JSON.stringify(d.bbox)}`);
        assert.ok(
          isWithinFrame(d.bbox, frame),
          `bbox within frame: ${JSON.stringify(d.bbox)}`
        );
        assert.ok(
          d.confidence >= 0 && d.confidence <= 1,
          `confidence in [0,1]: ${d.confidence}`
        );

        if (d.spans && d.spans.length > 0) {
          // Contract: text must be reconstructable from spans in reading order.
          const joined = d.spans.map((s) => s.text).join(" ");
          assert.equal(d.text, joined, "text reconstructed from spans in reading order");
          for (const s of d.spans) {
            assert.ok(isValidBBox(s.bbox), "span bbox valid");
            assert.ok(isWithinFrame(s.bbox, frame), "span bbox within frame");
          }
        }
      }

      // --- accuracy floor on a clean synthetic render ---
      const expected = gt.texts.flatMap((x) => tokenize(x.text));
      const actual = dets.flatMap((d) => tokenize(d.text ?? ""));
      const score = prf(expected, actual);
      assert.ok(score.recall >= 0.8, `token recall ${score.recall} >= 0.8`);
      assert.ok(score.precision >= 0.8, `token precision ${score.precision} >= 0.8`);
    } finally {
      await terminate();
      rmSync(tmpPng, { force: true });
    }
  }
);
