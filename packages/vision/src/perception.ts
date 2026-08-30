/**
 * Perception pipeline: the Role 4 -> Role 5 integration point.
 *
 *   screenshot
 *      -> local vision model (objects / candidate-sensitive regions)
 *      +  local OCR (text, word-level spans)
 *      +  optional DOM hints (AUXILIARY only — visual perception stays primary, §15)
 *      -> merged, validated VisionDetection[]
 *
 * Vision and OCR run concurrently. The result is a single VisionDetection[]
 * plus timings, ready to hand to the Privacy engine (Role 5). This module makes
 * NO sensitivity/redaction decision — it only reports what is visually present
 * (§2, §17).
 *
 * Every stage is ISOLATED: one stage throwing (or blowing its latency budget)
 * degrades the frame instead of discarding it, and the reason is reported in
 * `PerceptionResult.stageFailures` so a partial frame can never be mistaken for
 * an empty screen. See {@link StageFailure}.
 *
 * All heavy dependencies are injected (a VisionEngine instance and/or a
 * Recognizer), so the orchestration is unit-testable without a model, and so a
 * different model/OCR engine can be swapped in without touching this file (§22).
 */

import type {
  VisionDetection,
  VisionDetectionType,
  BBox,
} from "../../shared/interop.js";
import { now as clockNow } from "./clock.js";
import type { PageTypePrior } from "./screen-state.js";
import type {
  PageTypeClassifier,
  PageTypeClassification,
} from "./vit-classifier.js";
import { classifyPageTypePrior } from "./vit-classifier.js";
import type { VisionEngine, ResolvedBackend } from "./vision-engine.js";
import type { Recognizer, OcrToDetectionsOptions } from "./ocr.js";
import { recognizeText } from "./ocr.js";
import type { FaceDetector, FaceAdapterOptions } from "./face-detection.js";
import { faceBoxesToDetections } from "./face-detection.js";
import type { Transform } from "./preprocessing.js";
import { sourceFrame } from "./preprocessing.js";
import {
  clampToFrame,
  roundBBox,
  isValidBBox,
  isDegenerate,
  dedupeDetections,
  type Frame,
} from "./geometry.js";
import {
  planRegions,
  runOnRegions,
  type ROIPlan,
  type ROIPlanOptions,
} from "./roi.js";

// Re-exported so existing call sites keep importing it from here. The
// implementation moved to geometry.ts (the leaf module) because roi.ts needs it
// too and this file now imports roi.ts — see geometry.ts for the reasoning.
export { dedupeDetections } from "./geometry.js";

/**
 * Auxiliary evidence from the DOM/accessibility tree. Screen coordinates,
 * device pixels. This is a hint, not ground truth — Role 5 still decides
 * sensitivity. Off by default so the system remains useful for canvas / image
 * content with weak DOM semantics (§15).
 */
export interface DomHint {
  type: VisionDetectionType;
  bbox: BBox;
  confidence?: number;
  text?: string;
}

/**
 * Crops `input` down to `region` (SCREEN pixels) and returns something the
 * configured engine can consume. When `scale` is greater than 1 the crop must be
 * rendered at that magnification (`region.w * scale` x `region.h * scale`) —
 * canvas `drawImage` with a larger destination rect, or `sharp().extract().resize()`.
 *
 * Injected rather than implemented here because cropping is the one part of ROI
 * routing that is runtime-specific — canvas `drawImage` in the browser,
 * `sharp().extract()` / `RawImage.crop()` under Node — and src/ must stay free
 * of both DOM and `node:` imports (§22). Everything else about ROI (planning the
 * regions, mapping boxes back, deduping seams) is pure geometry in roi.ts.
 *
 * `scale` is a trailing parameter, so an existing 3-argument cropper stays
 * assignable and keeps working for the 1x object-detection path.
 */
export type RegionCropper = (
  input: string | unknown,
  region: BBox,
  index: number,
  scale: number
) => unknown | Promise<unknown>;

/**
 * Opt-in region-of-interest routing for the vision stage: run the model on the
 * candidate regions instead of the whole frame.
 *
 * PRECONDITIONS (checked, never assumed):
 *   - `options.frame` must be set — ROI is meaningless without frame extents.
 *   - `options.transform` must be ABSENT. Candidates are screen-space, so the
 *     input has to be the frame at 1:1; composing a crop transform on top of a
 *     caller-supplied resize would silently mis-place every box.
 *   - `candidates` must be non-empty.
 *
 * When a precondition fails the stage falls back to the ordinary full-frame pass
 * and says so in `PerceptionResult.roiSkippedReason` rather than pretending ROI
 * ran. Measured cost/benefit per stage: benchmarks/roi-bench.ts.
 */
export interface PerceiveROIOptions {
  /** Coarse candidate regions in screen pixels (changed rects, OCR clusters, DOM hints). */
  candidates: BBox[];
  /** Runtime-specific crop step (see {@link RegionCropper}). */
  cropper: RegionCropper;
  /** planRegions() knobs: padding / mergeIoU / maxRegions / maxCoverage. */
  plan?: ROIPlanOptions;
  /**
   * Dedupe IoU applied across region seams (a box straddling two crops is
   * detected twice). Default 0.6; set 0 to keep both copies.
   */
  dedupeIoU?: number;
}

/**
 * Opt-in second face pass over CROPPED candidate regions.
 *
 * THE MEASURED PROBLEM: BlazeFace short-range resizes its input to
 * ~{@link MEDIAPIPE_SHORT_RANGE_INPUT} square, so a face's absolute size is
 * irrelevant and only its FRACTION of the submitted image survives. Every browser
 * cell in benchmarks/results/ reports `face.count: 0` on the committed fixture —
 * a frame where the object detectors report a person at 0.99+. On that fixture the
 * person box is 138x150 px in 1920x1080; {@link personToFaceRegion} puts the head
 * in its top ~83x45 px, which is ~4% of the frame width and reaches the model as
 * roughly 6x5 px. That is a scale-induced MISS, not evidence that no face is
 * present, and the two must never look the same to Role 5.
 *
 * THE FIX IS THE CROP, because cropping is what changes the fraction. That same
 * ~83x45 head inside its own {@link DEFAULT_FACE_ROI_PADDING}-padded ~131x93
 * region is ~63% of the width and arrives as roughly 81x62 px — ~170x the tensor
 * area, off pixels that did not change. Only the framing did.
 * {@link PerceiveFaceROIOptions.scale} is a separate, secondary resampling knob
 * and defaults to 1: it multiplies the pixel bill and cancels out of the fraction.
 *
 * (These figures are illustrative and hand-rounded. docs/vision/role4-status.md
 * recomputes them from `topDetection` on disk, so that copy moves with the
 * fixture; this one is here to explain the mechanism, not to be a measurement.)
 *
 * This runs IN ADDITION to the full-frame pass, never instead of it: a second
 * look must not be able to lose a face the first look already found. The union
 * is deduped at {@link PerceiveFaceROIOptions.dedupeIoU}.
 *
 * COST (metric 4, stated rather than hidden): the extra pass processes
 * `faceRoiPlan.pixelsProcessed * scale^2` pixels. At the defaults — 24 px
 * padding, at most 4 regions, scale 1 — a single ~131x93 candidate is 0.012 MP
 * against a 2.07 MP frame, i.e. under 1% of one full-frame pass. Raising `scale`
 * multiplies that by `scale^2`.
 */
export interface PerceiveFaceROIOptions {
  /**
   * Candidate regions in screen pixels. Derive them with
   * `faceCandidatesFromDetections()` from this frame's (or the previous frame's)
   * vision detections, or supply DOM `<img>`/`<video>` rects.
   */
  candidates: BBox[];
  /** Runtime-specific crop step (see {@link RegionCropper}). */
  cropper: RegionCropper;
  /**
   * Magnification applied to each crop before detection. Default
   * {@link DEFAULT_FACE_ROI_SCALE} (1 — crop only). Raise it only when the crop
   * is smaller than the detector's own input and you want to control the
   * resampling; every increment costs `scale^2` pixels.
   */
  scale?: number;
  /**
   * Context padding around each candidate, px. Default
   * {@link DEFAULT_FACE_ROI_PADDING}.
   */
  padding?: number;
  /** Cap on crops per frame. Default 4. */
  maxRegions?: number;
  /** Merge candidates overlapping beyond this IoU before cropping. Default 0.2. */
  mergeIoU?: number;
  /**
   * IoU above which a face found on a crop is treated as the same face the
   * full-frame pass already reported. Default
   * {@link DEFAULT_FACE_ROI_DEDUPE_IOU} — looser than the object default because
   * the two passes see the face at very different effective resolutions and
   * their boxes agree only approximately.
   */
  dedupeIoU?: number;
}

/**
 * The independent stages of one perceive(). Named so a failure can be *reported*
 * per stage instead of collapsing the whole frame.
 */
export type PerceptionStage = "vision" | "ocr" | "face" | "pageType";

/**
 * One stage that did not contribute to this frame.
 *
 * WHY THIS EXISTS: realistic input fails one stage at a time — the OCR worker
 * dies mid-session, the MediaPipe WASM bundle 404s behind a proxy, the WebGPU
 * device is lost when a laptop switches GPUs. Those cases used to reject the
 * whole perceive(), so a frame with perfectly good vision boxes produced nothing
 * at all. Silently swallowing them is just as bad: Role 5 would receive an empty
 * `detections` array indistinguishable from "there is nothing on this screen".
 * So a degraded frame is DELIVERED, and it says which stage is missing (§27 —
 * never swallow, never fake).
 */
export interface StageFailure {
  stage: PerceptionStage;
  /** "error" = the stage threw. "timeout" = it exceeded its latency budget. */
  reason: "error" | "timeout";
  /** The thrown message, or the budget that was exceeded. Never a stack. */
  message: string;
  /** The budget in ms. Present only for reason "timeout". */
  timeoutMs?: number;
}

/** One budget for every stage, or a per-stage map (`{ ocr: 2500 }`). */
export type StageTimeouts = number | Partial<Record<PerceptionStage, number>>;

export interface PerceiveOptions {
  /** Run the vision model. Default true (when an engine is configured). */
  vision?: boolean;
  /** Run OCR. Default true (when a recognizer is configured). */
  ocr?: boolean;
  /** Run face detection. Default true (when a faceDetector is configured). */
  faces?: boolean;
  /** Coordinate transform if the input was pre-resized/cropped. */
  transform?: Transform;
  /** Source frame for clamping (defaults to transform.source). */
  frame?: Frame;
  /** Confidence override for the vision model. */
  minConfidence?: number;
  /** Options forwarded to the OCR stage. */
  ocrOptions?: OcrToDetectionsOptions;
  /** Options forwarded to the face-detection adapter (e.g. minConfidence). */
  faceOptions?: FaceAdapterOptions;
  /** Auxiliary DOM hints to fuse in. Default none. */
  domHints?: DomHint[];
  /**
   * Deduplicate same-type boxes whose IoU exceeds this threshold, keeping the
   * highest-confidence one. Default 0 (disabled). A value like 0.6 is sensible
   * when fusing DOM hints with vision boxes.
   */
  dedupeIoU?: number;
  /**
   * Run the ViT page-type classifier. Default true when one is configured.
   * Independent of the detection stages — it reads pixels, not detections — so
   * it runs concurrently with them.
   */
  pageType?: boolean;
  /** Blend weight for the resulting prior. Forwarded to the prior, not applied here. */
  pageTypeWeight?: number;
  /** Below this classifier confidence the prior is emitted empty. Default 0.35. */
  pageTypeMinConfidence?: number;
  /**
   * Below this top-class cosine similarity the prior is emitted empty, i.e. the
   * classifier abstains and the OCR heuristic decides alone. Default 0.20. This
   * is the gate that makes "unknown" reachable on a screen that is none of the
   * seven page types.
   */
  pageTypeMinSimilarity?: number;
  /**
   * Route the vision model through region-of-interest crops instead of one
   * full-frame pass. Off by default: the default perceive() behaviour is
   * unchanged when this is absent. See {@link PerceiveROIOptions}.
   */
  roi?: PerceiveROIOptions;
  /**
   * Take a second face pass over cropped candidate regions, because a head that
   * is 4% of a 1080p frame's width arrives ~6 px across in a fixed ~128x128
   * detector input and gets missed. Off by default: it is extra pixels, and the
   * caller has to supply the candidates and a cropper. See
   * {@link PerceiveFaceROIOptions}.
   */
  faceROI?: PerceiveFaceROIOptions;
  /**
   * Latency budget for the concurrent stages. A stage that exceeds it is
   * recorded in `stageFailures` with reason "timeout" and contributes nothing,
   * instead of holding the frame open for an unbounded time.
   *
   * HONEST LIMITATION: this stops the WAIT, not the WORK. Neither
   * transformers.js nor tesseract.js exposes cancellation, so an over-budget
   * inference keeps running to completion in the background. The budget bounds
   * the latency the caller observes (metric 5); it does NOT bound the CPU/GPU
   * the frame costs (metric 4). Default: absent, i.e. wait indefinitely.
   */
  stageTimeoutMs?: StageTimeouts;
}

export interface PerceptionResult {
  detections: VisionDetection[];
  timings: {
    visionMs: number;
    ocrMs: number;
    faceMs: number;
    /** ViT page-type classification time; 0 when the stage did not run. */
    vitMs: number;
    totalMs: number;
  };
  backend: ResolvedBackend | null;
  /**
   * Stages that failed or timed out. **Always present, empty on a healthy
   * frame** — required rather than optional precisely so a caller cannot forget
   * to check it the way an absent field invites. A non-empty array means
   * `detections` is INCOMPLETE, and an empty `detections` must NOT be read as
   * "nothing is on this screen".
   */
  stageFailures: StageFailure[];
  /**
   * Page-type prior from the ViT, ready to hand to summarizeScreen. Absent when
   * no classifier is configured or the stage was disabled. A classifier failure
   * leaves this absent rather than failing the perceive() — the OCR heuristic
   * still produces a complete ScreenState on its own.
   */
  pageTypePrior?: PageTypePrior;
  /** Full classifier output (model, backend, dtype, per-class similarities). */
  pageTypeClassification?: PageTypeClassification;
  /**
   * The ROI plan the vision stage actually executed (regions, pixelsProcessed vs
   * framePixels, coverage). Present only when `options.roi` was supplied AND its
   * preconditions held.
   */
  roiPlan?: ROIPlan;
  /**
   * Why ROI was requested but not used. Absent when ROI ran, or when it was
   * never requested — so a caller can never mistake a silent fallback for a
   * routed run.
   */
  roiSkippedReason?: "no-frame" | "transform-present" | "no-candidates";
  /**
   * The crop plan the FACE stage executed, when `options.faceROI` was supplied
   * and its preconditions held. `pixelsProcessed` is in SCREEN pixels; the model
   * actually saw `pixelsProcessed * faceRoiScale^2` of them.
   */
  faceRoiPlan?: ROIPlan;
  /** Magnification the face crops were run at. Present with `faceRoiPlan`. */
  faceRoiScale?: number;
  /**
   * Faces the cropped pass found that the full-frame pass did not. This is the
   * number that turns "face.count: 0" from an unexplained absence into a
   * measured recovery — and a 0 here, on a frame with candidates, is equally
   * informative.
   */
  faceRoiRecovered?: number;
  /**
   * Why the face ROI pass was requested but not taken. Absent when it ran, or
   * when it was never requested. "plan-collapsed" means the candidates covered
   * so much of the frame that planRegions fell back to a single full-frame
   * region — which is the pass that already ran, so repeating it would cost a
   * second full frame to learn nothing.
   */
  faceRoiSkippedReason?:
    | "no-frame"
    | "transform-present"
    | "no-candidates"
    | "no-detector"
    | "plan-collapsed";
}

export interface VisionPipelineConfig {
  engine?: VisionEngine;
  recognizer?: Recognizer;
  /**
   * Optional face detector. In the browser this is the precise MediaPipe
   * detector (mediapipe-face.ts); under Node it can be the person-proxy
   * reference (createPersonProxyFaceDetector). Faces are emitted as
   * type:"face", source:"vision" for Role 5 to act on.
   */
  faceDetector?: FaceDetector;
  /**
   * Optional ViT page-type classifier (vit-classifier.ts). This is the genuine
   * image-model contribution to metric 1: it classifies the screen from pixels,
   * independently of OCR, and its prior is fused by summarizeScreen.
   */
  pageTypeClassifier?: PageTypeClassifier;
}

const now = (): number => clockNow();

/**
 * Default magnification for the face-ROI pass: 1, i.e. crop only.
 *
 * The crop is what recovers the face — with a fixed-size model input, only the
 * face's fraction of the image matters, and cropping is what changes it.
 * Upscaling on top of that is a resampling choice with a `scale^2` pixel bill,
 * so it is opt-in rather than a default dressed up as the mechanism.
 */
export const DEFAULT_FACE_ROI_SCALE = 1;

/**
 * Default IoU for treating an upscaled-pass face as one the full-frame pass
 * already reported. Deliberately looser than the object-detection default: the
 * two passes see the same face at very different resolutions, so their boxes
 * agree in position but not tightly in extent, and a strict threshold would
 * report one face twice.
 */
export const DEFAULT_FACE_ROI_DEDUPE_IOU = 0.4;

/**
 * Default padding, in frame pixels, grown around each candidate head region.
 *
 * `personToFaceRegion` guesses the head from a whole-body box using fixed
 * fractions, so it is approximate by construction; the padding is the tolerance
 * for that guess being off. Named rather than inline because the generated status
 * doc computes the crop size a detector would actually see, and that arithmetic
 * has to move if this number does.
 */
export const DEFAULT_FACE_ROI_PADDING = 24;

/**
 * Convert a DOM hint into a validated VisionDetection (source "fusion").
 *
 * The hint's geometry is validated BEFORE it is rounded or clamped. A DOM hint
 * is the least trustworthy input in the pipeline — it comes from a caller in
 * another process reading a live layout, where `getBoundingClientRect()` on a
 * display:none node, a division by a zero devicePixelRatio, or a JSON round-trip
 * through `null` all produce non-finite numbers. Clamping such a box would
 * repair it into a plausible rectangle instead of dropping it.
 */
function domHintToDetection(
  hint: DomHint,
  frame: Frame | undefined
): VisionDetection | null {
  if (!isValidBBox(hint?.bbox)) return null;
  let bbox = roundBBox(hint.bbox);
  if (frame) bbox = clampToFrame(bbox, frame);
  if (!isValidBBox(bbox) || isDegenerate(bbox)) return null;
  const det: VisionDetection = {
    type: hint.type,
    bbox,
    confidence: Number.isFinite(hint.confidence) ? (hint.confidence as number) : 0.5,
    source: "fusion",
  };
  if (hint.type === "text" && typeof hint.text === "string" && hint.text.length) {
    det.text = hint.text;
  }
  return det;
}

/**
 * Deduplicate detections: within each type, drop boxes that overlap a
 * higher-confidence box by more than `threshold` IoU.
 *
 * Implementation lives in geometry.ts; re-exported above.
 */

/** Marker so the stage wrapper can tell a blown budget from a model error. */
class StageTimeoutError extends Error {
  constructor(readonly timeoutMs: number) {
    super(`exceeded its ${timeoutMs} ms budget`);
    this.name = "StageTimeoutError";
  }
}

/**
 * Stop waiting for `task` after `ms`. The timer is ALWAYS cleared — a dangling
 * `setTimeout` on the fast path would keep the event loop alive and hang
 * `node --test`, which is how a "harmless" timeout helper becomes a CI mystery.
 * `Promise.race` subscribes to both promises, so a task that rejects after the
 * budget already fired is still considered handled (no unhandled rejection).
 */
function withTimeout<T>(task: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const budget = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new StageTimeoutError(ms)), ms);
  });
  return Promise.race([task, budget]).finally(() => {
    if (timer !== undefined) clearTimeout(timer);
  }) as Promise<T>;
}

/** Resolve the budget for one stage. Non-finite/<=0 means "no budget". */
function stageBudget(
  timeouts: StageTimeouts | undefined,
  stage: PerceptionStage
): number | undefined {
  if (timeouts === undefined) return undefined;
  const ms = typeof timeouts === "number" ? timeouts : timeouts[stage];
  return typeof ms === "number" && Number.isFinite(ms) && ms > 0 ? ms : undefined;
}

/** Normalize whatever a stage threw into a reportable StageFailure. */
function toStageFailure(stage: PerceptionStage, err: unknown): StageFailure {
  if (err instanceof StageTimeoutError) {
    return { stage, reason: "timeout", message: err.message, timeoutMs: err.timeoutMs };
  }
  return {
    stage,
    reason: "error",
    message: err instanceof Error ? err.message : String(err),
  };
}

/** What the ViT stage hands back: the prior + full classification, or null. */
type PageTypeOut = Awaited<ReturnType<typeof classifyPageTypePrior>>;

/**
 * Composes a VisionEngine and/or OCR recognizer into one perception step.
 */
export class VisionPipeline {
  constructor(private readonly config: VisionPipelineConfig = {}) {}

  async perceive(
    input: string | unknown,
    options: PerceiveOptions = {}
  ): Promise<PerceptionResult> {
    const runVision = (options.vision ?? true) && !!this.config.engine;
    const runOcr = (options.ocr ?? true) && !!this.config.recognizer;
    const runFaces = (options.faces ?? true) && !!this.config.faceDetector;
    const runPageType =
      (options.pageType ?? true) && !!this.config.pageTypeClassifier;
    const frame: Frame | undefined =
      options.frame ?? (options.transform ? sourceFrame(options.transform) : undefined);

    const t0 = now();
    const timings = { visionMs: 0, ocrMs: 0, faceMs: 0, vitMs: 0 };
    const stageFailures: StageFailure[] = [];
    let backend: ResolvedBackend | null = null;
    let roiPlan: ROIPlan | undefined;
    let roiSkippedReason: PerceptionResult["roiSkippedReason"];
    let faceRoiPlan: ROIPlan | undefined;
    let faceRoiScale: number | undefined;
    let faceRoiRecovered: number | undefined;
    let faceRoiSkippedReason: PerceptionResult["faceRoiSkippedReason"];

    /**
     * Run one stage in isolation. Timing happens in `finally` so a failed or
     * over-budget stage still reports the milliseconds it burned — a 0 there
     * would hide exactly the cost the caller needs to see. On failure the
     * `fallback` is returned so the remaining stages still compose a frame, and
     * the reason lands in `stageFailures` so the gap is never silent.
     */
    const stage = async <T>(
      name: PerceptionStage,
      key: keyof typeof timings,
      fallback: T,
      body: () => Promise<T>
    ): Promise<T> => {
      const s = now();
      const budget = stageBudget(options.stageTimeoutMs, name);
      try {
        const work = body();
        return await (budget === undefined ? work : withTimeout(work, budget));
      } catch (err) {
        stageFailures.push(toStageFailure(name, err));
        return fallback;
      } finally {
        timings[key] = now() - s;
      }
    };

    // ROI preconditions, evaluated once so the reason survives into the result.
    const roi = options.roi;
    if (roi) {
      if (options.transform) roiSkippedReason = "transform-present";
      else if (!frame) roiSkippedReason = "no-frame";
      else if (roi.candidates.length === 0) roiSkippedReason = "no-candidates";
    }
    const useRoi = !!roi && !roiSkippedReason;

    // Same precondition discipline for the face pass: screen-space candidates
    // cannot be composed on top of a caller-supplied transform, and a crop is
    // meaningless without frame extents.
    const faceRoi = options.faceROI;
    if (faceRoi) {
      if (!runFaces) faceRoiSkippedReason = "no-detector";
      else if (options.transform) faceRoiSkippedReason = "transform-present";
      else if (!frame) faceRoiSkippedReason = "no-frame";
      else if (faceRoi.candidates.length === 0)
        faceRoiSkippedReason = "no-candidates";
    }
    const useFaceRoi = !!faceRoi && !faceRoiSkippedReason;

    const visionTask = runVision
      ? stage<VisionDetection[]>("vision", "visionMs", [], async () => {
          if (useRoi) {
            // Plan here (not via perceiveWithROI) so `plan.fullFrame` is in
            // scope: when the plan collapses to a single full-frame pass there
            // is nothing to crop and the original input goes straight through.
            const plan = planRegions(roi!.candidates, frame!, roi!.plan);
            // Published before the run, so a stage that fails halfway still
            // reports the plan it ATTEMPTED. Read it together with
            // stageFailures: pixelsProcessed is a plan, not a receipt.
            roiPlan = plan;
            const out = await runOnRegions(
              frame!,
              plan,
              async (region, transform, index, scale) => {
                const source = plan.fullFrame
                  ? input
                  : await roi!.cropper(input, region, index, scale);
                const res = await this.config.engine!.detect(source, {
                  transform,
                  clampFrame: frame,
                  minConfidence: options.minConfidence,
                });
                backend = res.backend;
                return res.detections;
              },
              roi!.dedupeIoU ?? 0.6
            );
            return out.detections;
          }
          const res = await this.config.engine!.detect(input, {
            transform: options.transform,
            clampFrame: frame,
            minConfidence: options.minConfidence,
          });
          backend = res.backend;
          return res.detections;
        })
      : Promise.resolve<VisionDetection[]>([]);

    const ocrTask = runOcr
      ? stage<VisionDetection[]>("ocr", "ocrMs", [], () =>
          recognizeText(this.config.recognizer!, input, {
            transform: options.transform,
            clampFrame: frame,
            ...options.ocrOptions,
          })
        )
      : Promise.resolve<VisionDetection[]>([]);

    const faceTask = runFaces
      ? stage<VisionDetection[]>("face", "faceMs", [], async () => {
          const rawFaces = await this.config.faceDetector!(input);
          const full = faceBoxesToDetections(rawFaces, {
            transform: options.transform,
            clampFrame: frame,
            ...options.faceOptions,
          });
          if (!useFaceRoi) return full;

          const fr = options.faceROI!;
          const plan = planRegions(fr.candidates, frame!, {
            padding: fr.padding ?? DEFAULT_FACE_ROI_PADDING,
            mergeIoU: fr.mergeIoU ?? 0.2,
            maxRegions: fr.maxRegions ?? 4,
            // A face candidate is by definition a small part of the screen. If
            // the planner still wants a full-frame region, the crops were not
            // worth taking — see "plan-collapsed" below.
            maxCoverage: 1,
          });
          if (plan.fullFrame) {
            faceRoiSkippedReason = "plan-collapsed";
            return full;
          }

          const scale = Number.isFinite(fr.scale) && (fr.scale as number) > 0
            ? (fr.scale as number)
            : DEFAULT_FACE_ROI_SCALE;
          // Published before the run for the same reason the object plan is: a
          // pass that dies halfway still reports the crops it ATTEMPTED.
          faceRoiPlan = plan;
          faceRoiScale = scale;

          const run = await runOnRegions(
            frame!,
            plan,
            async (region, transform, index, s) => {
              const crop = await fr.cropper(input, region, index, s);
              const raw = await this.config.faceDetector!(crop);
              return faceBoxesToDetections(raw, {
                transform,
                clampFrame: frame,
                ...options.faceOptions,
              });
            },
            fr.dedupeIoU ?? DEFAULT_FACE_ROI_DEDUPE_IOU,
            scale
          );

          // Union, not replacement: the upscaled pass is a second opinion and
          // must never be able to lose a face the full-frame pass found.
          const merged = dedupeDetections(
            [...full, ...run.detections],
            fr.dedupeIoU ?? DEFAULT_FACE_ROI_DEDUPE_IOU
          );
          faceRoiRecovered = Math.max(0, merged.length - full.length);
          return merged;
        })
      : Promise.resolve<VisionDetection[]>([]);

    // The ViT reads the image itself, so it is independent of the detection
    // stages and joins the same concurrent batch.
    const pageTypeTask = runPageType
      ? stage<PageTypeOut>("pageType", "vitMs", null, async () => {
          // classifyPageTypePrior deliberately never throws — an optional
          // accuracy booster must not be able to fail a perceive(). But
          // "returned null" alone cannot distinguish a classifier that is down
          // on every frame from one that ran and abstained, so we take the
          // reason back off it and re-raise into stage(), where it becomes a
          // recorded StageFailure instead of an invisible one.
          let failed = false;
          let cause: unknown;
          const out = await classifyPageTypePrior(
            this.config.pageTypeClassifier!,
            input,
            {
              weight: options.pageTypeWeight,
              minConfidence: options.pageTypeMinConfidence,
              minSimilarity: options.pageTypeMinSimilarity,
              onError: (err) => {
                failed = true;
                cause = err;
              },
            }
          );
          if (failed) throw cause;
          return out;
        })
      : Promise.resolve<PageTypeOut>(null);

    // Every stage now settles: stage() converts a rejection into a recorded
    // failure plus a fallback, so Promise.all can no longer discard a frame
    // because one of four stages misbehaved.
    const [visionDets, ocrDets, faceDets, pageTypeOut] = await Promise.all([
      visionTask,
      ocrTask,
      faceTask,
      pageTypeTask,
    ]);

    const hintDets: VisionDetection[] = [];
    for (const hint of options.domHints ?? []) {
      const d = domHintToDetection(hint, frame);
      if (d) hintDets.push(d);
    }

    let detections = [...faceDets, ...visionDets, ...ocrDets, ...hintDets];
    if (options.dedupeIoU && options.dedupeIoU > 0) {
      detections = dedupeDetections(detections, options.dedupeIoU);
    }

    return {
      detections,
      timings: { ...timings, totalMs: now() - t0 },
      backend,
      stageFailures,
      ...(roiPlan ? { roiPlan } : {}),
      ...(roiSkippedReason ? { roiSkippedReason } : {}),
      ...(faceRoiPlan ? { faceRoiPlan, faceRoiScale } : {}),
      ...(faceRoiRecovered !== undefined ? { faceRoiRecovered } : {}),
      ...(faceRoiSkippedReason ? { faceRoiSkippedReason } : {}),
      ...(pageTypeOut
        ? {
            pageTypePrior: pageTypeOut.prior,
            pageTypeClassification: pageTypeOut.classification,
          }
        : {}),
    };
  }
}
