/**
 * Screenshot preprocessing and coordinate transforms.
 *
 * Why this module exists (§19, §20 of the Role 4 spec):
 *
 * When Role 4 owns a resize/crop of the screenshot before inference — e.g. a
 * low-resolution global pass for speed, or a region-of-interest crop — the
 * model returns boxes in the *processed* image's coordinate space. Those boxes
 * MUST be mapped back to the original device-pixel screen coordinates before
 * they become VisionDetection[], or every downstream redaction lands in the
 * wrong place.
 *
 * NOTE on the DETR pipeline specifically: transformers.js resizes internally
 * and returns boxes already in the *input image's* pixel space. So when we hand
 * the model the untouched screenshot, no remapping is needed. This module is
 * for the cases where WE deliberately transform the image first. Keeping the
 * transform explicit and invertible (rather than hidden in the model) is what
 * makes the mapping testable.
 *
 * A Transform maps ORIGINAL -> PROCESSED coordinates:
 *   processed = original * scale + offset   (per axis)
 * so the inverse (the one we actually need for boxes) is:
 *   original = (processed - offset) / scale
 */

import type { BBox } from "../../shared/interop.js";
import { cornersToBBox, bboxToCorners, type Frame } from "./geometry.js";

/** Size of an image in pixels. */
export interface Size {
  width: number;
  height: number;
}

/**
 * Affine transform (axis-aligned scale + translation) describing how the
 * ORIGINAL image was mapped into the PROCESSED image fed to the model.
 */
export interface Transform {
  scaleX: number;
  scaleY: number;
  /** Pixels of padding added on the left/top of the processed image. */
  offsetX: number;
  offsetY: number;
  /** The original (source) size, retained so inverse results can be clamped. */
  source: Size;
  /** The processed size actually handed to the model. */
  processed: Size;
}

export type ResizeStrategy = "stretch" | "letterbox";

/** The identity transform for a source image that is fed to the model as-is. */
export function identityTransform(source: Size): Transform {
  return {
    scaleX: 1,
    scaleY: 1,
    offsetX: 0,
    offsetY: 0,
    source,
    processed: { ...source },
  };
}

/**
 * Compute the transform to fit `source` into a `target` box.
 *
 * - "stretch": independent per-axis scaling, no padding. Aspect ratio changes.
 * - "letterbox": uniform scaling that preserves aspect ratio, centering the
 *   image inside the target with symmetric padding. This is what most vision
 *   models expect and what avoids distorting UI elements.
 *
 * The returned Transform's `processed` size is the target for letterbox/stretch
 * (the model input canvas), and its offsets/scales let boxes be mapped back.
 */
export function computeResizeTransform(
  source: Size,
  target: Size,
  strategy: ResizeStrategy = "letterbox"
): Transform {
  if (
    source.width <= 0 ||
    source.height <= 0 ||
    target.width <= 0 ||
    target.height <= 0
  ) {
    throw new Error(
      `computeResizeTransform: sizes must be positive (source=${source.width}x${source.height}, target=${target.width}x${target.height})`
    );
  }

  if (strategy === "stretch") {
    return {
      scaleX: target.width / source.width,
      scaleY: target.height / source.height,
      offsetX: 0,
      offsetY: 0,
      source: { ...source },
      processed: { ...target },
    };
  }

  // letterbox: single uniform scale, centered with padding.
  const scale = Math.min(
    target.width / source.width,
    target.height / source.height
  );
  const drawnW = source.width * scale;
  const drawnH = source.height * scale;
  const offsetX = (target.width - drawnW) / 2;
  const offsetY = (target.height - drawnH) / 2;
  return {
    scaleX: scale,
    scaleY: scale,
    offsetX,
    offsetY,
    source: { ...source },
    processed: { ...target },
  };
}

/**
 * Compute a crop transform: a region of the original image was cut out and fed
 * to the model, optionally magnified by `scale` first. The processed origin (0,0)
 * corresponds to (cropX, cropY) in the original.
 *
 * This is the small-object path. A face detector that resizes its input to
 * ~128x128 sees a 45 px-tall head in a 1080 px frame as ~5 px and misses it —
 * measured, not hypothetical (see docs/vision/role4-status.md, which recomputes
 * the arithmetic from the artifacts). What fixes that is the CROP: a 93 px-tall
 * region makes the same head ~62 px in the same tensor, because a fixed-size input
 * means only the head's FRACTION of the image matters.
 *
 * `scale` is therefore a resampling knob, not the mechanism. It earns its keep
 * when the crop is smaller than the detector's own input (a 60x60 region fed to
 * a 128x128 model gets upscaled either way — doing it yourself lets you choose
 * the filter), and it is a `scale^2` pixel bill otherwise. Default 1.
 *
 * A non-finite or non-positive scale falls back to 1 rather than producing a
 * transform whose inverse divides by zero.
 */
export function computeCropTransform(
  source: Size,
  crop: BBox,
  scale = 1
): Transform {
  const [cropX, cropY, cropW, cropH] = crop;
  const s = Number.isFinite(scale) && scale > 0 ? scale : 1;
  return {
    scaleX: s,
    scaleY: s,
    // processed = (original - cropOrigin) * s, i.e. original * s + (-cropOrigin * s).
    offsetX: -cropX * s,
    offsetY: -cropY * s,
    source: { ...source },
    processed: { width: cropW * s, height: cropH * s },
  };
}

/**
 * Map a point from PROCESSED (model-output) space back to ORIGINAL space.
 */
export function inverseMapPoint(
  x: number,
  y: number,
  t: Transform
): [number, number] {
  return [(x - t.offsetX) / t.scaleX, (y - t.offsetY) / t.scaleY];
}

/**
 * Map a box from PROCESSED (model-output) space back to ORIGINAL device-pixel
 * space. This is the function the adapter uses so every emitted bbox is in the
 * coordinate system Role 5 expects.
 *
 * Uses corner mapping so a scale is applied to the extent correctly.
 */
export function inverseMapBBox(bbox: BBox, t: Transform): BBox {
  const [xmin, ymin, xmax, ymax] = bboxToCorners(bbox);
  const [ox0, oy0] = inverseMapPoint(xmin, ymin, t);
  const [ox1, oy1] = inverseMapPoint(xmax, ymax, t);
  return cornersToBBox(ox0, oy0, ox1, oy1);
}

/** Map a box from ORIGINAL space into PROCESSED space (forward direction). */
export function forwardMapBBox(bbox: BBox, t: Transform): BBox {
  const [xmin, ymin, xmax, ymax] = bboxToCorners(bbox);
  const px0 = xmin * t.scaleX + t.offsetX;
  const py0 = ymin * t.scaleY + t.offsetY;
  const px1 = xmax * t.scaleX + t.offsetX;
  const py1 = ymax * t.scaleY + t.offsetY;
  return cornersToBBox(px0, py0, px1, py1);
}

/** The original size of a transform expressed as a {@link Frame}. */
export function sourceFrame(t: Transform): Frame {
  return { width: t.source.width, height: t.source.height };
}
