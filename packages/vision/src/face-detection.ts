/**
 * Face detection: candidate sensitive-region detection for Role 4.
 *
 * The PS names "blurring faces" as one of the three redaction demos, and Role 4
 * owns "candidate sensitive-region detection, especially faces, feeding the
 * Privacy Engineer with bounding boxes." This module is that stage.
 *
 * Role boundary (§2, §17): Role 4 reports WHERE a face-like region is; it does
 * NOT decide whether to blur it. Face detections are emitted as
 * VisionDetection{ type: "face", source: "vision" } and handed to Role 5, which
 * applies the fail-safe redaction policy ("faces: redact on uncertainty"). So
 * this stage deliberately keeps low-confidence candidates rather than
 * suppressing them — dropping an uncertain face here would defeat Role 5's
 * fail-safe.
 *
 * Design mirrors vision-engine/ocr: a small injectable {@link FaceDetector}
 * interface so the orchestration is unit-testable without a model, and so the
 * production browser detector (a dedicated face model — see mediapipe-face.ts)
 * and the Node-verifiable reference detector (derived from person detection —
 * {@link createPersonProxyFaceDetector}) plug in through the same seam.
 */

import type { BBox, VisionDetection } from "../../shared/interop.js";
import {
  cornersToBBox,
  bboxToCorners,
  clampToFrame,
  roundBBox,
  isValidBBox,
  isDegenerate,
  area,
  type Frame,
} from "./geometry.js";
import { inverseMapBBox, sourceFrame, type Transform } from "./preprocessing.js";
import type { Detector, VisionInput } from "./vision-engine.js";
import type { RawVisionDetection } from "./vision-adapter.js";

/** Corner box in the model's input-image pixel space (as detectors emit). */
export interface CornerBox {
  xmin: number;
  ymin: number;
  xmax: number;
  ymax: number;
}

/** A raw face detection: a box plus a confidence in [0,1]. */
export interface RawFaceBox {
  box: CornerBox;
  score: number;
}

/** Something a face detector can read (URL/path/Blob/canvas/ImageData). */
export type FaceInput = VisionInput;

/** A face detector maps an input image to raw face boxes. */
export type FaceDetector = (input: FaceInput) => Promise<RawFaceBox[]>;

/**
 * Default confidence floor for face candidates. Intentionally low: Role 4 keeps
 * uncertain faces so Role 5's "redact on uncertainty" fail-safe can act. Raise
 * it only if a downstream stage needs precision over recall.
 */
export const DEFAULT_FACE_MIN_CONFIDENCE = 0.2;

export interface FaceAdapterOptions {
  /** Minimum score to keep a face. Default {@link DEFAULT_FACE_MIN_CONFIDENCE}. */
  minConfidence?: number;
  /** Transform to map model-space boxes back to original screen pixels. */
  transform?: Transform;
  /** Clamp boxes into this frame. Defaults to transform.source when present. */
  clampFrame?: Frame;
  /** Round boxes to whole device pixels. Default true. */
  round?: boolean;
  /** Drop boxes that end up zero-area after clamping. Default true. */
  dropDegenerate?: boolean;
}

function clampConfidence(score: number): number {
  if (!Number.isFinite(score)) return 0;
  return Math.min(Math.max(score, 0), 1);
}

function isFiniteBox(b: CornerBox | undefined): b is CornerBox {
  return (
    !!b && [b.xmin, b.ymin, b.xmax, b.ymax].every((n) => Number.isFinite(n))
  );
}

/**
 * Convert raw face boxes into validated VisionDetection[] of type "face".
 * Same sanitization pipeline as the object adapter: map back to screen pixels
 * (if a transform was applied), round, clamp to frame, drop degenerate/invalid.
 */
export function faceBoxesToDetections(
  raw: RawFaceBox[],
  options: FaceAdapterOptions = {}
): VisionDetection[] {
  const {
    minConfidence = DEFAULT_FACE_MIN_CONFIDENCE,
    transform,
    round = true,
    dropDegenerate = true,
  } = options;
  const frame: Frame | undefined =
    options.clampFrame ?? (transform ? sourceFrame(transform) : undefined);

  const out: VisionDetection[] = [];
  for (const det of raw) {
    if (!det || typeof det.score !== "number") continue;
    if (!(det.score >= minConfidence)) continue; // also excludes NaN
    if (!isFiniteBox(det.box)) continue;

    let bbox: BBox = cornersToBBox(
      det.box.xmin,
      det.box.ymin,
      det.box.xmax,
      det.box.ymax
    );
    if (transform) bbox = inverseMapBBox(bbox, transform);
    if (round) bbox = roundBBox(bbox);
    if (frame) bbox = clampToFrame(bbox, frame);

    if (!isValidBBox(bbox)) continue;
    if (dropDegenerate && isDegenerate(bbox)) continue;

    out.push({
      type: "face",
      bbox,
      confidence: clampConfidence(det.score),
      source: "vision",
    });
  }
  return out;
}

export interface FaceRegionOptions {
  /** Fraction of the person's height treated as head+neck (from the top). Default 0.30. */
  headFraction?: number;
  /** Fraction of the person's width the head occupies, horizontally centered. Default 0.60. */
  headWidthFraction?: number;
}

/**
 * Derive an approximate face/head region from a whole-body person bounding box.
 *
 * A COCO "person" box spans the whole body; the head sits in roughly the top
 * ~30% of the height, horizontally centered at ~60% of the width. We return a
 * generous head region rather than a tight face box — for the redaction use
 * case, over-covering the head is the fail-safe direction. This is an HONEST
 * approximation (documented in docs/vision/model-selection.md), not a precise
 * facial-landmark detection; a dedicated face model gives tight boxes.
 */
export function personToFaceRegion(
  person: BBox,
  options: FaceRegionOptions = {}
): BBox {
  const headFraction = options.headFraction ?? 0.3;
  const headWidthFraction = options.headWidthFraction ?? 0.6;
  const [x, y, w, h] = person;
  const headW = w * headWidthFraction;
  const headH = h * headFraction;
  const headX = x + (w - headW) / 2; // centered horizontally
  const headY = y; // aligned to the top of the person box
  return [headX, headY, headW, headH];
}

export interface FaceCandidateOptions extends FaceRegionOptions {
  /** Minimum detection confidence to trust as a candidate. Default 0.5. */
  minConfidence?: number;
  /**
   * Largest fraction of the frame a single candidate may cover. A person box
   * spanning the whole screen is not a *region* of interest, and upscaling it
   * costs `scale^2` of the entire frame for nothing. Default 0.5. Requires
   * `frame`; ignored without one.
   */
  maxFrameFraction?: number;
  /** Frame extents, used for {@link FaceCandidateOptions.maxFrameFraction}. */
  frame?: Frame;
}

/**
 * Derive face-ROI candidate regions from detections this frame already produced.
 *
 * WHY THIS IS SEPARATE FROM THE PIPELINE: the face stage runs CONCURRENTLY with
 * the vision stage, so it cannot read the vision stage's output without
 * serializing the two and quietly inflating `faceMs` with time spent waiting for
 * DETR. Keeping the derivation a pure function lets the caller decide: feed it
 * the PREVIOUS frame's detections (free, and a face rarely teleports between
 * frames), or this frame's, accepting the serialization. Either way the cost is
 * visible in the caller's code rather than hidden in a stage timing.
 *
 * `sensitive_candidate` is COCO "person" (see COCO_LABEL_MAP), whose top ~30%
 * is the head — so the returned regions are head regions, not whole bodies.
 * Existing `face` detections are passed through as candidates too: a face found
 * at low confidence on the full frame is exactly the one worth re-examining at
 * 4x.
 */
export function faceCandidatesFromDetections(
  detections: readonly VisionDetection[],
  options: FaceCandidateOptions = {}
): BBox[] {
  const minConfidence = options.minConfidence ?? 0.5;
  const maxFraction = options.maxFrameFraction ?? 0.5;
  const framePixels = options.frame
    ? options.frame.width * options.frame.height
    : 0;

  const out: BBox[] = [];
  for (const d of detections) {
    if (!d || !isValidBBox(d.bbox) || isDegenerate(d.bbox)) continue;
    if (!(d.confidence >= minConfidence)) continue;
    let region: BBox;
    if (d.type === "face") region = d.bbox;
    else if (d.type === "sensitive_candidate")
      region = personToFaceRegion(d.bbox, options);
    else continue;
    if (!isValidBBox(region) || isDegenerate(region)) continue;
    if (framePixels > 0 && area(region) / framePixels > maxFraction) continue;
    out.push(region);
  }
  return out;
}

export interface PersonProxyOptions extends FaceRegionOptions {
  /** Labels (lowercased) treated as a person. Default {"person"}. */
  personLabels?: Iterable<string>;
  /** Minimum person score to derive a face region. Default 0.5. */
  minPersonScore?: number;
  /**
   * Multiplier applied to the person score to produce the face-candidate score.
   * < 1 because a derived head region is a weaker signal than a real face
   * detection. Default 0.9.
   */
  scoreScale?: number;
}

/**
 * A Node-verifiable reference {@link FaceDetector} built on an object
 * {@link Detector}'s "person" detections (e.g. COCO DETR/YOLOS). It keeps person
 * boxes above a threshold and derives a head region from each
 * ({@link personToFaceRegion}).
 *
 * This is the honest, fully-reproducible baseline: it runs a real model and
 * emits real boxes at real people, verifiable under Node with no browser. It is
 * NOT a precise face detector — precise, tight face boxes come from a dedicated
 * browser face model (see mediapipe-face.ts) plugged into the same interface.
 * The derived region is intentionally generous (whole head) so it is safe to
 * blur.
 */
export function createPersonProxyFaceDetector(
  detector: Detector,
  options: PersonProxyOptions = {}
): FaceDetector {
  const personLabels = new Set(
    [...(options.personLabels ?? ["person"])].map((s) => s.toLowerCase().trim())
  );
  const minPersonScore = options.minPersonScore ?? 0.5;
  const scoreScale = options.scoreScale ?? 0.9;

  return async (input: FaceInput): Promise<RawFaceBox[]> => {
    const raw: RawVisionDetection[] = await detector(input);
    const faces: RawFaceBox[] = [];
    for (const d of raw) {
      if (!d || typeof d.score !== "number") continue;
      const label = (d.label ?? "").toLowerCase().trim();
      if (!personLabels.has(label)) continue;
      if (!(d.score >= minPersonScore)) continue;
      if (!isFiniteBox(d.box)) continue;

      const personBox = cornersToBBox(
        d.box.xmin,
        d.box.ymin,
        d.box.xmax,
        d.box.ymax
      );
      const region = personToFaceRegion(personBox, options);
      const [rxmin, rymin, rxmax, rymax] = bboxToCorners(region);
      faces.push({
        box: { xmin: rxmin, ymin: rymin, xmax: rxmax, ymax: rymax },
        score: clampConfidence(d.score * scoreScale),
      });
    }
    return faces;
  };
}
