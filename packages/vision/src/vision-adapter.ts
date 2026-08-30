/**
 * Adapter: raw local-model output -> validated VisionDetection[].
 *
 * Responsibilities (Role 4):
 *  - convert model corner-boxes {xmin,ymin,xmax,ymax} -> [x,y,w,h]
 *  - map model-space coordinates back to original screen pixels (if a
 *    preprocessing Transform was applied)
 *  - classify model labels into the shared VisionDetectionType taxonomy via a
 *    configurable, HONEST label map (no pretending a COCO "chair" is a UI
 *    element — see COCO_LABEL_MAP notes)
 *  - filter by confidence, sanitize boxes, clamp into the frame
 *  - attach source = "vision"
 *
 * This module is pure and deterministic so it is fully unit-testable without a
 * model. The model itself lives in vision-engine.ts.
 */

import type {
  BBox,
  VisionDetection,
  VisionDetectionType,
  OCRSpan,
} from "../../shared/interop.js";
import {
  cornersToBBox,
  clampToFrame,
  roundBBox,
  isValidBBox,
  isDegenerate,
  type Frame,
} from "./geometry.js";
import { inverseMapBBox, sourceFrame, type Transform } from "./preprocessing.js";

/** Raw detection shape produced by transformers.js `object-detection`. */
export interface RawVisionDetection {
  score: number;
  label: string;
  box: {
    xmin: number;
    ymin: number;
    xmax: number;
    ymax: number;
  };
}

/**
 * label -> type mapping. A value of `null` means "drop this label" (the model
 * saw something Role 4 has no meaningful browser-context use for).
 */
export type LabelMap = Record<string, VisionDetectionType | null>;

export interface AdapterOptions {
  /** Minimum score to keep a detection. Default 0.30. */
  minConfidence?: number;
  /** Label -> type map. Default {@link COCO_LABEL_MAP}. */
  labelMap?: LabelMap;
  /** Transform to map model-space boxes back to original screen pixels. */
  transform?: Transform;
  /** Clamp boxes into this frame. Defaults to transform.source when present. */
  clampFrame?: Frame;
  /** Keep labels absent from the map, classifying them as "ui_element". */
  keepUnmapped?: boolean;
  /** Round boxes to whole device pixels. Default true. */
  round?: boolean;
  /** Drop boxes that end up zero-area after clamping. Default true. */
  dropDegenerate?: boolean;
}

export const DEFAULT_MIN_CONFIDENCE = 0.3;

/**
 * COCO (DETR / YOLOS) label map.
 *
 * COCO classes are generic object-detection labels, NOT browser semantics, so
 * most are irrelevant to on-screen context and are dropped (null). We keep:
 *   - "person": a visible human is a privacy-relevant region -> sensitive_candidate
 *     (Role 5 decides PERSON/FACE redaction policy).
 *   - device-like classes that plausibly appear as real on-screen imagery
 *     (laptop, tv, cell phone, keyboard, mouse, remote, book) -> ui_element.
 * Everything else (animals, vehicles, food, furniture, sports gear...) is
 * dropped rather than mislabeled. This is the honest baseline until a
 * UI-specific model replaces DETR.
 */
export const COCO_LABEL_MAP: LabelMap = {
  person: "sensitive_candidate",
  laptop: "ui_element",
  tv: "ui_element",
  "cell phone": "ui_element",
  keyboard: "ui_element",
  mouse: "ui_element",
  remote: "ui_element",
  book: "ui_element",
};

function classify(
  label: string,
  map: LabelMap,
  keepUnmapped: boolean
): VisionDetectionType | null {
  const key = label.toLowerCase().trim();
  // Explicit face labels (some detectors emit them) always win.
  if (key === "face" || key === "human face") return "face";
  if (key in map) return map[key];
  return keepUnmapped ? "ui_element" : null;
}

function clampConfidence(score: number): number {
  if (!Number.isFinite(score)) return 0;
  return Math.min(Math.max(score, 0), 1);
}

/**
 * Convert raw model detections into validated VisionDetection[].
 *
 * Backward-compatible: a bare number as the second argument is treated as
 * `minConfidence` (the previous signature).
 */
export function visionToDetections(
  raw: RawVisionDetection[],
  optionsOrMinConfidence: AdapterOptions | number = {}
): VisionDetection[] {
  const options: AdapterOptions =
    typeof optionsOrMinConfidence === "number"
      ? { minConfidence: optionsOrMinConfidence }
      : optionsOrMinConfidence;

  const {
    minConfidence = DEFAULT_MIN_CONFIDENCE,
    labelMap = COCO_LABEL_MAP,
    transform,
    keepUnmapped = false,
    round = true,
    dropDegenerate = true,
  } = options;

  const frame: Frame | undefined =
    options.clampFrame ?? (transform ? sourceFrame(transform) : undefined);

  const out: VisionDetection[] = [];

  for (const det of raw) {
    if (!det || typeof det.score !== "number") continue;
    if (!(det.score >= minConfidence)) continue; // also excludes NaN scores

    const type = classify(det.label ?? "", labelMap, keepUnmapped);
    if (type === null) continue;

    const b = det.box;
    if (
      !b ||
      ![b.xmin, b.ymin, b.xmax, b.ymax].every((n) => Number.isFinite(n))
    ) {
      continue; // malformed box from the model — skip, don't emit garbage
    }

    let bbox: BBox = cornersToBBox(b.xmin, b.ymin, b.xmax, b.ymax);
    if (transform) bbox = inverseMapBBox(bbox, transform);
    if (round) bbox = roundBBox(bbox);
    if (frame) bbox = clampToFrame(bbox, frame);

    if (!isValidBBox(bbox)) continue;
    if (dropDegenerate && isDegenerate(bbox)) continue;

    out.push({
      type,
      bbox,
      confidence: clampConfidence(det.score),
      source: "vision",
    });
  }

  return out;
}

/**
 * Build a well-formed text VisionDetection from OCR output. Enforces the OCR
 * contract from interop.ts: `text` is populated only for type "text", and
 * `spans` (if present) reconstruct `text` in reading order.
 */
export function makeTextDetection(
  text: string,
  bbox: BBox,
  confidence: number,
  spans?: OCRSpan[],
  source: VisionDetection["source"] = "ocr"
): VisionDetection {
  const det: VisionDetection = {
    type: "text",
    bbox,
    confidence: clampConfidence(confidence),
    source,
    text,
  };
  if (spans && spans.length > 0) det.spans = spans;
  return det;
}
