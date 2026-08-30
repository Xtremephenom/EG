/**
 * Public API for the Role 4 local vision subsystem (EYEGLASS).
 *
 * Typical usage (browser or Node):
 *
 *   import { createDefaultPipeline } from "vision";
 *   const { pipeline } = await createDefaultPipeline();
 *   const { detections } = await pipeline.perceive(screenshot);
 *   // hand `detections` (VisionDetection[]) to Role 5 (Privacy)
 *
 * For fine-grained control, construct a VisionEngine and/or a Recognizer
 * yourself and pass them to `new VisionPipeline({ engine, recognizer })`.
 */

export const visionReady = true;

// Shared contract (re-exported for convenience).
export type {
  BBox,
  VisionDetection,
  VisionDetectionType,
  DetectionSource,
  OCRSpan,
  Redaction,
  RedactionType,
} from "../../shared/interop.js";

// Geometry + preprocessing.
export {
  validateBBox,
  isValidBBox,
  isDegenerate,
  clampToFrame,
  isWithinFrame,
  roundBBox,
  cornersToBBox,
  bboxToCorners,
  iou,
  area,
  type Frame,
} from "./geometry.js";
export {
  identityTransform,
  computeResizeTransform,
  computeCropTransform,
  inverseMapBBox,
  forwardMapBBox,
  type Transform,
  type Size,
  type ResizeStrategy,
} from "./preprocessing.js";

// Adapter.
export {
  visionToDetections,
  makeTextDetection,
  COCO_LABEL_MAP,
  DEFAULT_MIN_CONFIDENCE,
  type RawVisionDetection,
  type LabelMap,
  type AdapterOptions,
} from "./vision-adapter.js";

// Engine.
export {
  VisionEngine,
  detectBackend,
  fallbackOrder,
  createTransformersDetector,
  initializeVision,
  detectVision,
  isVisionInitialized,
  type VisionEngineConfig,
  type VisionResult,
  type BackendDemotion,
  type DetectOptions,
  type BackendPreference,
  type ResolvedBackend,
  type Detector,
  type VisionInput,
} from "./vision-engine.js";

// OCR.
export {
  ocrToDetections,
  recognizeText,
  sortLinesReadingOrder,
  type Recognizer,
  type OcrRawResult,
  type OcrLine,
  type OcrWord,
  type OcrToDetectionsOptions,
} from "./ocr.js";
export {
  createTesseractRecognizer,
  tesseractDataToRaw,
  type TesseractRecognizerConfig,
} from "./ocr-tesseract.js";

// Perception pipeline.
export {
  VisionPipeline,
  dedupeDetections,
  DEFAULT_FACE_ROI_SCALE,
  DEFAULT_FACE_ROI_DEDUPE_IOU,
  DEFAULT_FACE_ROI_PADDING,
  type PerceiveOptions,
  type PerceiveROIOptions,
  type PerceiveFaceROIOptions,
  type RegionCropper,
  type PerceptionResult,
  type PerceptionStage,
  type StageFailure,
  type StageTimeouts,
  type VisionPipelineConfig,
  type DomHint,
} from "./perception.js";

// Face detection (candidate sensitive regions -> Role 5).
export {
  faceBoxesToDetections,
  personToFaceRegion,
  faceCandidatesFromDetections,
  createPersonProxyFaceDetector,
  DEFAULT_FACE_MIN_CONFIDENCE,
  type FaceDetector,
  type FaceInput,
  type RawFaceBox,
  type CornerBox,
  type FaceAdapterOptions,
  type FaceRegionOptions,
  type FaceCandidateOptions,
  type PersonProxyOptions,
} from "./face-detection.js";
export {
  createMediaPipeFaceDetector,
  mediapipeDetectionsToRawFaces,
  MEDIAPIPE_SHORT_RANGE_INPUT,
  type MediaPipeFaceConfig,
} from "./mediapipe-face.js";

// ROI routing (run the model on regions, not the whole frame every time).
export {
  padBBox,
  mergeBoxes,
  planRegions,
  runOnRegions,
  perceiveWithROI,
  type ROIPlanOptions,
  type ROIPlan,
  type ROIRunResult,
  type RegionPerceive,
} from "./roi.js";

// Screen-state understanding (metric 1: what is on this page / interactive
// elements / current state). This output IS metric 1.
export {
  summarizeScreen,
  scorePageTypes,
  normalizePageTypeScores,
  fusePageTypeScores,
  topTwoPageTypes,
  tokenize,
  PAGE_TYPES,
  DEFAULT_VIT_FUSION_WEIGHT,
  SUBMIT_ACTIONS,
  SECONDARY_ACTIONS,
  FIELD_LABELS,
  SECRET_FIELDS,
  TABLE_HEADERS,
  DASHBOARD_WORDS,
  SETTINGS_WORDS,
  GRID_WORDS,
  type PageType,
  type PageTypeSource,
  type PageTypePrior,
  type ElementRole,
  type ScreenElement,
  type ScreenFacts,
  type ScreenState,
  type SummarizeOptions,
} from "./screen-state.js";

// Genuine ViT page-type classification from pixels (metric 1). Complements OCR:
// it still works when OCR returns nothing (canvas/WebGL UI), and it is zero-shot
// so nothing is trained on our own eval corpus.
export {
  createClipPageTypeClassifier,
  createClipImageEmbedder,
  classifyPageTypePrior,
  aggregateZeroShotScores,
  toPageTypePrior,
  validateTextBank,
  flattenPrompts,
  defaultVitDtypeFor,
  l2Normalize,
  dot,
  cosineSimilarity,
  softmaxWithScale,
  PAGE_TYPE_PROMPTS,
  VIT_PAGE_TYPES,
  DEFAULT_VIT_MODEL,
  VIT_MODEL_ALTERNATIVE,
  CLIP_LOGIT_SCALE,
  DEFAULT_VIT_MIN_SIMILARITY,
  DEFAULT_VIT_MIN_CONFIDENCE,
  type ImageEmbedder,
  type PageTypeClassifier,
  type PageTypeClassification,
  type TextEmbedding,
  type TextEmbeddingBank,
  type VitClassifierConfig,
  type ZeroShotResult,
} from "./vit-classifier.js";
export { PAGE_TYPE_TEXT_BANK } from "./data/page-type-embeddings.js";

// VisualContext: the Role 4 -> agent wire shape. `toVisualContext()` stamps the
// `v_N` ids the agent addresses elements by (team contract, 2026-08-27).
export {
  toVisualContext,
  toVisualElements,
  perceptionToVisualContext,
  validateVisualContext,
  visualId,
  parseVisualId,
  VISUAL_ID_PREFIX,
  type VisualContext,
  type VisualElement,
  type ToVisualContextOptions,
} from "./visual-context.js";

// Environment-agnostic monotonic clock (no `node:` imports anywhere in src/).
export { now, hasHighResolutionClock } from "./clock.js";

import { VisionEngine, type VisionEngineConfig } from "./vision-engine.js";
import { VisionPipeline } from "./perception.js";
import { createTesseractRecognizer, type TesseractRecognizerConfig } from "./ocr-tesseract.js";
import type { FaceDetector } from "./face-detection.js";
import {
  createClipPageTypeClassifier,
  type PageTypeClassifier,
  type VitClassifierConfig,
} from "./vit-classifier.js";
import { PAGE_TYPE_TEXT_BANK } from "./data/page-type-embeddings.js";

/**
 * The ViT page-type classifier with the committed prompt bank already wired.
 *
 * This is the one-liner for production use: it downloads the CLIP **vision
 * tower** only (45.5 MB fp32 / 22.9 MB fp16) and never touches the 169.8 MB text
 * tower, because the prompt embeddings were computed offline.
 */
export async function createDefaultPageTypeClassifier(
  config: Omit<VitClassifierConfig, "textBank"> & { textBank?: VitClassifierConfig["textBank"] } = {}
): Promise<PageTypeClassifier> {
  return createClipPageTypeClassifier({
    ...config,
    textBank: config.textBank ?? PAGE_TYPE_TEXT_BANK,
  });
}

export interface DefaultPipelineOptions {
  engine?: VisionEngineConfig;
  ocr?: TesseractRecognizerConfig;
  /** Set false to skip OCR (e.g. latency-critical, vision-only). Default true. */
  enableOcr?: boolean;
  /** Set false to skip the object/UI model (OCR-only). Default true. */
  enableVision?: boolean;
  /**
   * Optional face detector to wire into the pipeline. No default: precise face
   * detection is the browser MediaPipe path (createMediaPipeFaceDetector), and
   * the Node reference (createPersonProxyFaceDetector) needs an object detector.
   * Inject whichever fits the environment.
   */
  faceDetector?: FaceDetector;
  /**
   * Wire the ViT page-type classifier (pixels -> page type). Default false: it
   * is a second model download, so opting in is the caller's decision. Pass
   * `true` for the committed default, or a config to override model/device/dtype.
   */
  pageType?: boolean | Omit<VitClassifierConfig, "textBank">;
  /**
   * Keep going when a component fails to LOAD (model download blocked, WASM
   * bundle 404, no WebGPU and no WASM). Default false — the strict behaviour,
   * which is right for a benchmark that must not silently measure less than it
   * claims. Pass true for production, where two working stages out of three
   * still produce a useful VisualContext; the casualties are then listed in
   * `loadFailures` so "degraded" never means "unexplained".
   */
  degradeOnLoadFailure?: boolean;
}

/** One component that could not be loaded, when degradeOnLoadFailure is set. */
export interface PipelineLoadFailure {
  component: "vision" | "ocr" | "pageType";
  message: string;
}

/**
 * Wire the default local stack: transformers.js object detector (DETR baseline)
 * + tesseract.js OCR, composed into a VisionPipeline. Initializes the vision
 * engine eagerly; the OCR worker is created on first use (ocr-tesseract.ts).
 *
 * Returns the pipeline plus a `dispose()` that releases EVERY component it
 * loaded — the OCR worker, the detector's ONNX session, and the page-type vision
 * tower — and `loadFailures`, empty unless `degradeOnLoadFailure` let a component
 * fail.
 */
export async function createDefaultPipeline(
  options: DefaultPipelineOptions = {}
): Promise<{
  pipeline: VisionPipeline;
  backend: import("./vision-engine.js").ResolvedBackend | null;
  pageTypeClassifier: PageTypeClassifier | null;
  loadFailures: PipelineLoadFailure[];
  dispose: () => Promise<void>;
}> {
  const enableVision = options.enableVision ?? true;
  const enableOcr = options.enableOcr ?? true;
  const degrade = options.degradeOnLoadFailure ?? false;
  const loadFailures: PipelineLoadFailure[] = [];

  /** Load one component; record-and-continue only when degrading is allowed. */
  const attempt = async <T>(
    component: PipelineLoadFailure["component"],
    load: () => Promise<T>
  ): Promise<T | null> => {
    try {
      return await load();
    } catch (err) {
      if (!degrade) throw err;
      loadFailures.push({
        component,
        message: err instanceof Error ? err.message : String(err),
      });
      return null;
    }
  };

  let engine: VisionEngine | undefined;
  let backend: import("./vision-engine.js").ResolvedBackend | null = null;
  if (enableVision) {
    const candidate = new VisionEngine(options.engine);
    const resolved = await attempt("vision", () => candidate.initialize());
    if (resolved) {
      engine = candidate;
      backend = resolved;
    }
  }

  let recognizer;
  let terminate = async () => {};
  if (enableOcr) {
    const t = await attempt("ocr", () => createTesseractRecognizer(options.ocr));
    if (t) {
      recognizer = t.recognizer;
      terminate = t.terminate;
    }
  }

  let pageTypeClassifier: PageTypeClassifier | null = null;
  // Hoisted so the narrowing survives into the closure below.
  const pageTypeOpt = options.pageType;
  if (pageTypeOpt) {
    pageTypeClassifier = await attempt("pageType", () =>
      createDefaultPageTypeClassifier(pageTypeOpt === true ? {} : pageTypeOpt)
    );
  }

  const pipeline = new VisionPipeline({
    engine,
    recognizer,
    faceDetector: options.faceDetector,
    ...(pageTypeClassifier ? { pageTypeClassifier } : {}),
  });

  /**
   * Release everything this factory loaded.
   *
   * EVERY component is attempted even when an earlier one throws, and the errors
   * are aggregated rather than propagated one at a time. This used to terminate
   * only the OCR worker, which meant two of the three things that actually hold
   * device memory — the detector session and the ViT vision tower — survived a
   * `dispose()` that looked like it had cleaned up. A teardown that stops at the
   * first failure has the same shape of bug: the caller sees an error, and the
   * components after the failing one are still resident.
   *
   * Idempotent: a second call finds nothing loaded and resolves.
   */
  const dispose = async (): Promise<void> => {
    const problems: string[] = [];
    const release = async (what: string, fn: () => Promise<void>) => {
      try {
        await fn();
      } catch (err) {
        problems.push(`${what}: ${err instanceof Error ? err.message : String(err)}`);
      }
    };
    await release("ocr", () => terminate());
    await release("vision", async () => {
      await engine?.dispose();
    });
    await release("pageType", async () => {
      await pageTypeClassifier?.dispose?.();
    });
    if (problems.length) {
      throw new Error(
        `createDefaultPipeline dispose() could not release every component:\n  - ${problems.join(
          "\n  - "
        )}`
      );
    }
  };

  return { pipeline, backend, pageTypeClassifier, loadFailures, dispose };
}
