/**
 * Tesseract.js-backed OCR recognizer.
 *
 * Kept separate from ocr.ts so the OCR core stays engine-agnostic and
 * unit-testable without this dependency (§22, §30). tesseract.js runs fully
 * locally (WASM) in both Node and the browser, exposes word-level bboxes +
 * confidence, and emits words in reading order — matching the interop OCR
 * contract. It is the local OCR baseline; a different engine can replace it by
 * implementing the {@link Recognizer} interface.
 *
 * Confidence normalization: Tesseract reports confidence in [0,100]; we divide
 * by 100 to match the [0,1] convention used everywhere else in Role 4.
 */

import type { Recognizer, OcrRawResult, OcrLine, OcrWord } from "./ocr.js";
import { cornersToBBox } from "./geometry.js";
import type { BBox } from "../../shared/interop.js";

export interface TesseractRecognizerConfig {
  /** Language(s) for the traineddata, e.g. "eng". Default "eng". */
  lang?: string;
  /**
   * Optional path/URL for language data + core (offline / self-hosted). When
   * omitted, tesseract.js uses its CDN defaults on first run. Provide these for
   * a fully offline deployment.
   */
  langPath?: string;
  corePath?: string;
  workerPath?: string;
}

interface TesseractBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

function boxToBBox(b: TesseractBox | undefined): BBox | null {
  if (!b) return null;
  if (![b.x0, b.y0, b.x1, b.y1].every((n) => Number.isFinite(n))) return null;
  return cornersToBBox(b.x0, b.y0, b.x1, b.y1);
}

/**
 * Extract lines from a tesseract.js recognize() result across the different
 * shapes the library has used: a flat `data.lines`, or nested
 * `data.blocks[].paragraphs[].lines[]`. Returns [] if neither is present.
 */
function extractLines(data: any): any[] {
  if (Array.isArray(data?.lines) && data.lines.length) return data.lines;
  const lines: any[] = [];
  for (const block of data?.blocks ?? []) {
    for (const para of block?.paragraphs ?? []) {
      for (const line of para?.lines ?? []) lines.push(line);
    }
  }
  return lines;
}

function mapWord(w: any): OcrWord | null {
  const bbox = boxToBBox(w?.bbox);
  if (!bbox) return null;
  const text = typeof w?.text === "string" ? w.text : "";
  const confidence = Number.isFinite(w?.confidence) ? w.confidence / 100 : 0;
  return { text, confidence, bbox };
}

function mapLine(line: any): OcrLine | null {
  const bbox = boxToBBox(line?.bbox);
  if (!bbox) return null;
  const words: OcrWord[] = [];
  for (const w of line?.words ?? []) {
    const mapped = mapWord(w);
    if (mapped) words.push(mapped);
  }
  const text = typeof line?.text === "string" ? line.text : "";
  const confidence = Number.isFinite(line?.confidence) ? line.confidence / 100 : 0;
  return { text, confidence, bbox, words };
}

/** Normalize a raw tesseract.js `data` object into {@link OcrRawResult}. */
export function tesseractDataToRaw(data: any): OcrRawResult {
  const lines: OcrLine[] = [];
  for (const line of extractLines(data)) {
    const mapped = mapLine(line);
    if (mapped) lines.push(mapped);
  }
  return { lines };
}

/**
 * Create a Tesseract-backed recognizer plus a terminate() for cleanup.
 *
 * The worker really is created lazily — on the FIRST recognize() call, not here.
 * That matters for more than startup cost: tesseract.js fetches its core and
 * traineddata from a CDN on first use, so an eager worker meant an unreachable
 * CDN took the whole pipeline down at CONSTRUCTION time, even for a caller who
 * only wanted the object detector. Now that cost — and that failure — belongs to
 * the OCR stage, where perceive() isolates and reports it.
 *
 * The load is memoized in flight, so N concurrent frames create ONE worker
 * instead of N. A failed load clears the memo, so a transient CDN blip does not
 * poison the recognizer for the rest of the session.
 */
export async function createTesseractRecognizer(
  config: TesseractRecognizerConfig = {}
): Promise<{ recognizer: Recognizer; terminate: () => Promise<void> }> {
  const lang = config.lang ?? "eng";

  const workerOptions: Record<string, unknown> = {};
  if (config.langPath) workerOptions.langPath = config.langPath;
  if (config.corePath) workerOptions.corePath = config.corePath;
  if (config.workerPath) workerOptions.workerPath = config.workerPath;

  let pending: Promise<any> | null = null;
  let disposed = false;

  const getWorker = (): Promise<any> => {
    if (disposed) {
      return Promise.reject(
        new Error(
          "Tesseract recognizer was terminated; create a new one before recognizing again."
        )
      );
    }
    if (!pending) {
      pending = (async () => {
        const { createWorker } = await import("tesseract.js");
        return createWorker(lang, undefined, workerOptions);
      })().catch((err) => {
        pending = null; // let the next frame retry instead of failing forever
        throw err;
      });
    }
    return pending;
  };

  const recognizer: Recognizer = async (input) => {
    const worker = await getWorker();
    // Request block/word structure so line + word bboxes are populated.
    const result = await worker.recognize(input as any, {}, { blocks: true });
    return tesseractDataToRaw(result?.data ?? {});
  };

  const terminate = async () => {
    disposed = true;
    const inFlight = pending;
    pending = null;
    if (!inFlight) return; // never created: nothing to tear down
    // Await the in-flight load before terminating: a worker that finishes
    // loading AFTER dispose() would otherwise leak for the life of the process.
    try {
      const worker = await inFlight;
      await worker.terminate();
    } catch {
      // A load that failed has no worker to terminate.
    }
  };

  return { recognizer, terminate };
}
