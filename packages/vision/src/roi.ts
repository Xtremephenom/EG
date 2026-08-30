/**
 * Region-of-interest (ROI) routing.
 *
 * Role 4 spec: "Region-of-interest routing: never run the full model on the
 * full page every frame. Your latency and resource budgets are won here."
 *
 * The expensive vision model should run only on regions that plausibly changed
 * or plausibly matter (candidate regions), not on every pixel of every frame.
 * This module is the intelligence for that:
 *
 *   candidates ─► pad ─► merge overlaps ─► clamp ─► cap ─► crops
 *              (if crops would cover most of the frame, just do one full pass)
 *   each crop ─► model (on the crop) ─► boxes mapped back to screen pixels
 *
 * It is pure geometry + an injected per-region perceive step, so it is fully
 * unit-testable with no model. `pixelsProcessed` vs `framePixels` quantifies the
 * budget saved — the concrete, measurable ROI claim, asserted directly in
 * tests/roi.test.ts.
 *
 * Coordinate contract: a crop taken at (cropX, cropY) is fed to the model at
 * 1:1; boxes come back in crop-pixel space and are mapped to screen pixels with
 * computeCropTransform + inverseMapBBox (the same inverse-transform machinery
 * every other stage uses). The injected perceive step is handed that transform.
 */

import type { BBox, VisionDetection } from "../../shared/interop.js";
import {
  clampToFrame,
  isValidBBox,
  isDegenerate,
  area,
  iou,
  dedupeDetections,
  type Frame,
} from "./geometry.js";
import {
  computeCropTransform,
  identityTransform,
  type Transform,
} from "./preprocessing.js";

/** Expand a box by `pad` px on every side, then clamp into `frame`. */
export function padBBox(bbox: BBox, pad: number, frame?: Frame): BBox {
  const padded: BBox = [
    bbox[0] - pad,
    bbox[1] - pad,
    bbox[2] + 2 * pad,
    bbox[3] + 2 * pad,
  ];
  return frame ? clampToFrame(padded, frame) : padded;
}

/** Axis-aligned union of two boxes (smallest box containing both). */
function unionBBox(a: BBox, b: BBox): BBox {
  const x0 = Math.min(a[0], b[0]);
  const y0 = Math.min(a[1], b[1]);
  const x1 = Math.max(a[0] + a[2], b[0] + b[2]);
  const y1 = Math.max(a[1] + a[3], b[1] + b[3]);
  return [x0, y0, x1 - x0, y1 - y0];
}

/**
 * Merge boxes that overlap by more than `iouThreshold` into their union,
 * repeating until stable. Fewer, larger crops beat many overlapping tiny ones
 * (per-inference fixed cost dominates at small sizes). Deterministic.
 */
export function mergeBoxes(boxes: BBox[], iouThreshold: number): BBox[] {
  let current = boxes.filter((b) => isValidBBox(b) && !isDegenerate(b));
  let merged = true;
  while (merged) {
    merged = false;
    const next: BBox[] = [];
    for (const box of current) {
      const hitIndex = next.findIndex((n) => iou(n, box) > iouThreshold);
      if (hitIndex >= 0) {
        next[hitIndex] = unionBBox(next[hitIndex], box);
        merged = true;
      } else {
        next.push(box);
      }
    }
    current = next;
  }
  return current;
}

export interface ROIPlanOptions {
  /** Pixels of context added around each candidate. Default 16. */
  padding?: number;
  /** Merge candidates overlapping beyond this IoU. Default 0.1. */
  mergeIoU?: number;
  /** Cap on the number of crops (largest-area kept). Default 8. */
  maxRegions?: number;
  /**
   * If planned crops would cover more than this fraction of the frame, ROI is
   * not worth it — plan a single full-frame pass instead. Default 0.6.
   */
  maxCoverage?: number;
}

export interface ROIPlan {
  /** Crop rectangles to run the model on (screen pixels). */
  regions: BBox[];
  /** True when the plan collapsed to one full-frame pass. */
  fullFrame: boolean;
  /** Sum of crop areas (or frame area when fullFrame). */
  pixelsProcessed: number;
  /** Total frame area. */
  framePixels: number;
  /** pixelsProcessed / framePixels. */
  coverage: number;
}

const fullFrameBBox = (frame: Frame): BBox => [0, 0, frame.width, frame.height];

/**
 * Plan the crops to run from a set of candidate regions. Pads, merges
 * overlaps, clamps to frame, drops degenerate, caps to the largest
 * `maxRegions`, and — if coverage is high or there are no candidates — falls
 * back to a single full-frame pass.
 */
export function planRegions(
  candidates: BBox[],
  frame: Frame,
  options: ROIPlanOptions = {}
): ROIPlan {
  const padding = options.padding ?? 16;
  const mergeIoU = options.mergeIoU ?? 0.1;
  const maxRegions = options.maxRegions ?? 8;
  const maxCoverage = options.maxCoverage ?? 0.6;
  const framePixels = frame.width * frame.height;

  const asFullFrame = (): ROIPlan => ({
    regions: [fullFrameBBox(frame)],
    fullFrame: true,
    pixelsProcessed: framePixels,
    framePixels,
    coverage: 1,
  });

  const valid = candidates.filter((b) => isValidBBox(b) && !isDegenerate(b));
  if (valid.length === 0) return asFullFrame();

  const padded = valid.map((b) => padBBox(b, padding, frame));
  let regions = mergeBoxes(padded, mergeIoU).filter(
    (b) => isValidBBox(b) && !isDegenerate(b)
  );

  // Keep the largest regions if we exceeded the cap.
  if (regions.length > maxRegions) {
    regions = [...regions]
      .sort((a, b) => area(b) - area(a))
      .slice(0, maxRegions);
  }

  const pixelsProcessed = regions.reduce((s, b) => s + area(b), 0);
  const coverage = framePixels > 0 ? pixelsProcessed / framePixels : 1;
  if (coverage > maxCoverage) return asFullFrame();

  return { regions, fullFrame: false, pixelsProcessed, framePixels, coverage };
}

/**
 * Run the model on the planned regions. `perceiveRegion` crops the source to
 * `region` (magnifying by `scale` when asked) and runs the model, returning
 * detections already mapped to SCREEN pixels (it is handed the crop `transform`
 * to do so via the engine). The results are concatenated and (optionally)
 * deduplicated across region seams.
 */
export type RegionPerceive = (
  region: BBox,
  transform: Transform,
  index: number,
  /** Magnification the crop should be rendered at. 1 = no resampling. */
  scale: number
) => Promise<VisionDetection[]>;

export interface ROIRunResult {
  detections: VisionDetection[];
  plan: ROIPlan;
}

/**
 * `scale` > 1 magnifies each crop before inference. It changes only the transform
 * handed to `perceiveRegion` and the pixel count that stage processes; the boxes
 * still come back in screen coordinates, so nothing downstream has to know.
 *
 * For small-object recall the CROP is the mechanism, not the magnification — see
 * {@link computeCropTransform}. NOTE for metric 4: `plan.pixelsProcessed` counts
 * SCREEN pixels, so a magnified pass costs `pixelsProcessed * scale^2` real
 * pixels at the model.
 */
export async function runOnRegions(
  frame: Frame,
  plan: ROIPlan,
  perceiveRegion: RegionPerceive,
  dedupeIoU = 0,
  scale = 1
): Promise<ROIRunResult> {
  const s = Number.isFinite(scale) && scale > 0 ? scale : 1;
  const all: VisionDetection[] = [];
  for (let i = 0; i < plan.regions.length; i++) {
    const region = plan.regions[i];
    const transform =
      plan.fullFrame && s === 1
        ? identityTransform({ width: frame.width, height: frame.height })
        : computeCropTransform(frame, region, s);
    const dets = await perceiveRegion(region, transform, i, s);
    for (const d of dets) all.push(d);
  }
  const detections =
    dedupeIoU > 0 ? dedupeDetections(all, dedupeIoU) : all;
  return { detections, plan };
}

/**
 * Convenience: plan + run in one call. `candidates` are the coarse-pass regions
 * (e.g. from OCR text clusters, DOM hints, or a cheap downscaled detection).
 */
export async function perceiveWithROI(
  frame: Frame,
  candidates: BBox[],
  perceiveRegion: RegionPerceive,
  options: ROIPlanOptions & { dedupeIoU?: number; scale?: number } = {}
): Promise<ROIRunResult> {
  const plan = planRegions(candidates, frame, options);
  return runOnRegions(
    frame,
    plan,
    perceiveRegion,
    options.dedupeIoU ?? 0,
    options.scale ?? 1
  );
}
