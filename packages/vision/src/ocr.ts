/**
 * OCR core: normalize a recognizer's line/word output into VisionDetection[]
 * that satisfies the interop OCR contract.
 *
 * Contract (packages/shared/interop.ts + docs/protocol/vision-privacy.md):
 *  - `text` is populated only for type "text".
 *  - `spans` is optional word-level localization.
 *  - spans[].text must reconstruct `text` in reading order.
 *  - all bboxes use top-left origin, device-pixel coordinates.
 *
 * This module is engine-agnostic: it depends on a normalized {@link OcrRawResult}
 * shape, not on tesseract.js. The tesseract-backed recognizer lives in
 * ocr-tesseract.ts so this core is unit-testable with a fake recognizer and so
 * a different OCR engine can be swapped in without touching this logic (§22).
 *
 * Privacy note (§28): OCR text can contain secrets. This module never logs the
 * recognized text; it only reshapes it into the structured form Role 5 consumes.
 */

import type { BBox, VisionDetection, OCRSpan } from "../../shared/interop.js";
import {
  clampToFrame,
  roundBBox,
  isValidBBox,
  isDegenerate,
  type Frame,
} from "./geometry.js";
import { inverseMapBBox, sourceFrame, type Transform } from "./preprocessing.js";
import { makeTextDetection } from "./vision-adapter.js";

/** A single recognized word, in the model's processed-image coordinate space. */
export interface OcrWord {
  text: string;
  /** Confidence in [0,1]. */
  confidence: number;
  bbox: BBox;
}

/** A recognized line of text (words in reading order). */
export interface OcrLine {
  text: string;
  confidence: number;
  bbox: BBox;
  words: OcrWord[];
}

/** Normalized OCR output any recognizer must produce. */
export interface OcrRawResult {
  lines: OcrLine[];
}

/** Something an OCR recognizer can read (image URL/path/Blob/canvas/ImageData). */
export type OcrInput = string | unknown;

/** An OCR recognizer maps an input image to normalized lines/words. */
export type Recognizer = (input: OcrInput) => Promise<OcrRawResult>;

export interface OcrToDetectionsOptions {
  /** Maps processed-space OCR boxes back to original screen pixels. */
  transform?: Transform;
  /** Clamp boxes into this frame (defaults to transform.source). */
  clampFrame?: Frame;
  /** Drop lines whose confidence is below this. Default 0 (keep all). */
  minConfidence?: number;
  /** Drop individual words below this confidence from spans. Default 0. */
  minWordConfidence?: number;
  /** Drop lines whose text is empty/whitespace. Default true. */
  dropEmpty?: boolean;
  /**
   * Re-sort lines into top-to-bottom, left-to-right reading order. Default
   * false: recognizers such as Tesseract already emit reading order, and
   * re-sorting can hurt multi-column layouts. Enable for recognizers that don't.
   */
  sortReadingOrder?: boolean;
}

/** Normalize whitespace for text reconstruction/consistency. */
function norm(s: string): string {
  return s.replace(/\s+/g, " ").trim();
}

/**
 * Sort lines into reading order: group by rows (using vertical overlap /
 * line-height tolerance), then left-to-right within a row. Pure + deterministic.
 */
export function sortLinesReadingOrder(lines: OcrLine[]): OcrLine[] {
  return [...lines].sort((a, b) => {
    const ay = a.bbox[1];
    const by = b.bbox[1];
    const ah = a.bbox[3];
    const bh = b.bbox[3];
    const tol = Math.max(ah, bh) * 0.5;
    if (Math.abs(ay - by) > tol) return ay - by; // different rows -> by top
    return a.bbox[0] - b.bbox[0]; // same row -> by left edge
  });
}

/**
 * Map a processed-space box back to original pixels, round, clamp, validate.
 *
 * The RAW box is validated first, before any arithmetic touches it. An OCR
 * engine that reports a non-finite bbox (a worker that half-crashed, a
 * `parseInt` on a truncated response, an ImageData of width 0) must have that
 * line DROPPED, not tidied up: mapping and rounding preserve the non-finiteness
 * but a frame clamp is a `Math.min`, and a `Math.min` turns Infinity into the
 * frame edge. A validate-at-the-end check alone therefore approves a full-width
 * box invented out of nothing. clampToFrame now refuses to launder invalid input
 * too, so this is belt and braces — but the rule belongs where a reader looks
 * for it, and this is where the untrusted geometry enters.
 */
function finalizeBox(
  bbox: BBox,
  transform: Transform | undefined,
  frame: Frame | undefined
): BBox | null {
  if (!isValidBBox(bbox)) return null;
  let b = transform ? inverseMapBBox(bbox, transform) : bbox;
  b = roundBBox(b);
  if (frame) b = clampToFrame(b, frame);
  if (!isValidBBox(b) || isDegenerate(b)) return null;
  return b;
}

/**
 * Convert normalized OCR output into text VisionDetection[] (one per line),
 * each carrying word-level `spans` in reading order.
 */
export function ocrToDetections(
  raw: OcrRawResult,
  options: OcrToDetectionsOptions = {}
): VisionDetection[] {
  const {
    transform,
    minConfidence = 0,
    minWordConfidence = 0,
    dropEmpty = true,
    sortReadingOrder = false,
  } = options;
  const frame: Frame | undefined =
    options.clampFrame ?? (transform ? sourceFrame(transform) : undefined);

  const lines = sortReadingOrder
    ? sortLinesReadingOrder(raw.lines ?? [])
    : raw.lines ?? [];

  const out: VisionDetection[] = [];

  for (const line of lines) {
    if (!line) continue;
    if (Number.isFinite(line.confidence) && line.confidence < minConfidence)
      continue;

    // Build spans from words in reading order, mapping each box back to screen.
    const spans: OCRSpan[] = [];
    const spanTexts: string[] = [];
    for (const word of line.words ?? []) {
      if (!word) continue;
      const wt = norm(word.text ?? "");
      if (wt.length === 0) continue;
      if (Number.isFinite(word.confidence) && word.confidence < minWordConfidence)
        continue;
      const wb = finalizeBox(word.bbox, transform, frame);
      if (!wb) continue;
      spans.push({ text: wt, bbox: wb });
      spanTexts.push(wt);
    }

    // Guarantee the contract: when spans exist, text is reconstructed from them
    // in reading order. Otherwise fall back to the line's own text.
    const text = spanTexts.length > 0 ? spanTexts.join(" ") : norm(line.text ?? "");
    if (dropEmpty && text.length === 0) continue;

    const lineBox = finalizeBox(line.bbox, transform, frame);
    if (!lineBox) continue;

    const confidence = Number.isFinite(line.confidence) ? line.confidence : 0;
    out.push(
      makeTextDetection(text, lineBox, confidence, spans.length ? spans : undefined)
    );
  }

  return out;
}

/** Run a recognizer and shape its output into VisionDetection[]. */
export async function recognizeText(
  recognizer: Recognizer,
  input: OcrInput,
  options: OcrToDetectionsOptions = {}
): Promise<VisionDetection[]> {
  const raw = await recognizer(input);
  return ocrToDetections(raw, options);
}
