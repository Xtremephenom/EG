/**
 * Geometry utilities for bounding boxes.
 *
 * BBox convention (matches packages/shared/interop.ts):
 *   [x, y, width, height]
 *   - top-left origin
 *   - device-pixel / screenshot coordinates
 *   - width and height are non-negative
 *
 * These functions are pure and deterministic. They are the single source of
 * truth for validating and repairing boxes before they leave Role 4, so that
 * Role 5 never receives a malformed VisionDetection (NaN, Infinity, negative
 * extent, or coordinates outside the frame it was told about).
 */

import type { BBox, VisionDetection } from "../../shared/interop.js";

/** A frame the box is expected to live inside (the source screenshot). */
export interface Frame {
  width: number;
  height: number;
}

/** Reason a box was rejected, for diagnostics / tests. */
export type BBoxRejectReason =
  | "not-array"
  | "wrong-length"
  | "non-finite"
  | "negative-extent";

export interface BBoxValidation {
  valid: boolean;
  reason?: BBoxRejectReason;
}

const isFiniteNumber = (n: unknown): n is number =>
  typeof n === "number" && Number.isFinite(n);

/**
 * Structural + numeric validity of a box, independent of any frame.
 * Rejects non-arrays, wrong length, NaN/Infinity, and negative width/height.
 * Zero-area boxes are considered structurally valid (a degenerate point/line
 * can be a legitimate detection); callers filter those separately if desired.
 */
export function validateBBox(bbox: unknown): BBoxValidation {
  if (!Array.isArray(bbox)) {
    return { valid: false, reason: "not-array" };
  }
  if (bbox.length !== 4) {
    return { valid: false, reason: "wrong-length" };
  }
  const [x, y, w, h] = bbox as unknown[];
  if (![x, y, w, h].every(isFiniteNumber)) {
    return { valid: false, reason: "non-finite" };
  }
  if ((w as number) < 0 || (h as number) < 0) {
    return { valid: false, reason: "negative-extent" };
  }
  return { valid: true };
}

/** Convenience boolean form of {@link validateBBox}. */
export function isValidBBox(bbox: unknown): bbox is BBox {
  return validateBBox(bbox).valid;
}

/** True when the box has zero area (degenerate point or line). */
export function isDegenerate(bbox: BBox): boolean {
  return bbox[2] === 0 || bbox[3] === 0;
}

/** Area of a box in square pixels. */
export function area(bbox: BBox): number {
  return bbox[2] * bbox[3];
}

/**
 * Convert an [xmin, ymin, xmax, ymax] corner box to [x, y, width, height].
 * Corners are normalized so that width/height are never negative even if the
 * model emits xmax < xmin.
 */
export function cornersToBBox(
  xmin: number,
  ymin: number,
  xmax: number,
  ymax: number
): BBox {
  const x0 = Math.min(xmin, xmax);
  const y0 = Math.min(ymin, ymax);
  const x1 = Math.max(xmin, xmax);
  const y1 = Math.max(ymin, ymax);
  return [x0, y0, x1 - x0, y1 - y0];
}

/** Convert [x, y, width, height] back to [xmin, ymin, xmax, ymax] corners. */
export function bboxToCorners(
  bbox: BBox
): [xmin: number, ymin: number, xmax: number, ymax: number] {
  return [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]];
}

/**
 * Clamp a box so it lies fully inside `frame`. If the box is entirely outside
 * the frame, the result is a zero-area box on the nearest edge.
 *
 * A STRUCTURALLY INVALID box is returned unchanged rather than clamped, and
 * that is the whole point rather than a convenience. `Math.min(Math.max(0 +
 * Infinity, 0), 500)` is `500`, so clamping used to *repair* a non-finite box
 * into a clean-looking full-frame rectangle — which then passed
 * {@link isValidBBox} at every `clamp -> validate` call site downstream. Garbage
 * arrived as a confident box covering half the screen, which is strictly worse
 * than garbage that gets rejected. Passing it through unrepaired means the
 * validation still catches it and the box is DROPPED instead of laundered.
 */
export function clampToFrame(bbox: BBox, frame: Frame): BBox {
  if (!isValidBBox(bbox)) return bbox;
  const [x, y, w, h] = bbox;
  const x0 = Math.min(Math.max(x, 0), frame.width);
  const y0 = Math.min(Math.max(y, 0), frame.height);
  const x1 = Math.min(Math.max(x + w, 0), frame.width);
  const y1 = Math.min(Math.max(y + h, 0), frame.height);
  return [x0, y0, x1 - x0, y1 - y0];
}

/** True when the box lies fully within the frame (inclusive of edges). */
export function isWithinFrame(bbox: BBox, frame: Frame): boolean {
  const [x, y, w, h] = bbox;
  return x >= 0 && y >= 0 && x + w <= frame.width && y + h <= frame.height;
}

/**
 * Round box coordinates to whole device pixels. Uses floor for the origin and
 * ceil for the far edge so the rounded box never shrinks below the original
 * (avoids clipping a detected element by a sub-pixel).
 */
export function roundBBox(bbox: BBox): BBox {
  const [xmin, ymin, xmax, ymax] = bboxToCorners(bbox);
  const x0 = Math.floor(xmin);
  const y0 = Math.floor(ymin);
  const x1 = Math.ceil(xmax);
  const y1 = Math.ceil(ymax);
  return [x0, y0, x1 - x0, y1 - y0];
}

/** Intersection-over-union of two boxes. Returns 0 when either is degenerate. */
export function iou(a: BBox, b: BBox): number {
  const [ax0, ay0, ax1, ay1] = bboxToCorners(a);
  const [bx0, by0, bx1, by1] = bboxToCorners(b);
  const ix0 = Math.max(ax0, bx0);
  const iy0 = Math.max(ay0, by0);
  const ix1 = Math.min(ax1, bx1);
  const iy1 = Math.min(ay1, by1);
  const iw = ix1 - ix0;
  const ih = iy1 - iy0;
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  const union = area(a) + area(b) - inter;
  return union <= 0 ? 0 : inter / union;
}

/**
 * Deduplicate detections: within each type, drop boxes that overlap a
 * higher-confidence box by more than `threshold` IoU. Deterministic (stable
 * ordering by confidence desc, then original index).
 *
 * Lives here rather than in perception.ts because two callers need it —
 * perception.ts (final merge) and roi.ts (region seams) — and perception.ts
 * imports roi.ts for the opt-in ROI path. Keeping it in the leaf geometry module
 * means neither of those files has to import the other's implementation.
 * perception.ts re-exports it, so `import { dedupeDetections } from
 * "./perception.js"` keeps working.
 */
export function dedupeDetections(
  detections: VisionDetection[],
  threshold: number
): VisionDetection[] {
  if (threshold <= 0) return detections;
  const indexed = detections.map((d, i) => ({ d, i }));
  indexed.sort((a, b) => b.d.confidence - a.d.confidence || a.i - b.i);
  const kept: VisionDetection[] = [];
  for (const { d } of indexed) {
    const dominated = kept.some(
      (k) => k.type === d.type && iou(k.bbox, d.bbox) > threshold
    );
    if (!dominated) kept.push(d);
  }
  // Restore a stable, reading-ish order: by y then x.
  return kept.sort((a, b) => a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0]);
}
