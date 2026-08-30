/**
 * MediaPipe Tasks-Vision face detector (browser production path).
 *
 * This is the precise, tight-box face detector for the browser demo. It plugs
 * into the same {@link FaceDetector} seam as the Node-verifiable person-proxy
 * reference (face-detection.ts), so the perception pipeline is agnostic to which
 * one is wired in.
 *
 * Why separate from face-detection.ts: @mediapipe/tasks-vision is a browser/WASM
 * package and is NOT a dependency of this Node package — it is loaded in the
 * browser app (npm-installed there, or from CDN). Importing THIS module is cheap
 * and safe under Node because the dependency is only pulled in lazily, inside
 * {@link createMediaPipeFaceDetector}, via an indirect specifier that the Node
 * typechecker does not try to resolve. The pure normalization
 * ({@link mediapipeDetectionsToRawFaces}) is unit-tested here; the live detector
 * is browser-only and is covered by the manual-verification checklist (WebGPU /
 * GPU delegate numbers must be reproduced on real browser hardware).
 *
 * MediaPipe box space: FaceDetector returns boundingBox as
 * { originX, originY, width, height } in the INPUT image's pixel space, which is
 * already the top-left BBox convention used across Role 4. We convert to the
 * corner form {@link RawFaceBox} expects so it flows through the shared
 * round→clamp→validate adapter unchanged.
 */

import type { FaceDetector, RawFaceBox } from "./face-detection.js";

export interface MediaPipeFaceConfig {
  /**
   * URL/path to the face-detection .tflite model. Defaults to Google's hosted
   * BlazeFace short-range model. Self-host this for a fully-offline deployment.
   */
  modelAssetPath?: string;
  /**
   * Base path/URL for the tasks-vision WASM assets (passed to
   * FilesetResolver.forVisionTasks). Defaults to the jsDelivr CDN build.
   * Self-host for offline.
   */
  wasmBasePath?: string;
  /** Execution delegate. "GPU" uses WebGPU/WebGL where available. Default "GPU". */
  delegate?: "GPU" | "CPU";
  /** Minimum detection confidence forwarded to the model. Default 0.2 (fail-safe). */
  minDetectionConfidence?: number;
  /**
   * Escape hatch for tests / custom loaders: provide the tasks-vision module
   * instead of importing it. When omitted, the module is lazy-imported.
   */
  module?: unknown;
}

const DEFAULT_MODEL_ASSET_PATH =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
const DEFAULT_WASM_BASE_PATH =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";

/**
 * Side length, in pixels, of the square tensor BlazeFace short-range resizes its
 * input to before inference.
 *
 * This single number is why the face-ROI crop pass exists: the model never sees
 * the frame, it sees this tensor, so a face's absolute size is irrelevant and
 * only its FRACTION of the submitted image survives the resize. A 1920x1080
 * screenshot and a 130x93 crop of it are the same cost and the same tensor; the
 * face is ~5 px across in the first and ~80 px across in the second.
 *
 * Exported because that arithmetic is quoted in generated docs, which should
 * recompute rather than restate it. Approximate by design — the published
 * short-range graph is 128x128, and MediaPipe is free to change it; treat this as
 * the order of magnitude the mechanism depends on, not a contract.
 */
export const MEDIAPIPE_SHORT_RANGE_INPUT = 128;

interface MpBoundingBox {
  originX: number;
  originY: number;
  width: number;
  height: number;
}
interface MpCategory {
  score?: number;
}
interface MpDetection {
  boundingBox?: MpBoundingBox;
  categories?: MpCategory[];
}
interface MpDetectionResult {
  detections?: MpDetection[];
}

function isFiniteBoundingBox(b: MpBoundingBox | undefined): b is MpBoundingBox {
  return (
    !!b &&
    [b.originX, b.originY, b.width, b.height].every((n) => Number.isFinite(n))
  );
}

/**
 * Normalize a MediaPipe FaceDetector result into {@link RawFaceBox}[]. Pure and
 * synchronous so it is unit-testable without the browser dependency. Skips
 * detections with a non-finite box. Uses the top category score as confidence
 * (0 when absent — the shared adapter's confidence floor then applies).
 */
export function mediapipeDetectionsToRawFaces(
  result: MpDetectionResult | undefined
): RawFaceBox[] {
  const out: RawFaceBox[] = [];
  for (const det of result?.detections ?? []) {
    const b = det?.boundingBox;
    if (!isFiniteBoundingBox(b)) continue;
    const score = det?.categories?.[0]?.score;
    out.push({
      box: {
        xmin: b.originX,
        ymin: b.originY,
        xmax: b.originX + b.width,
        ymax: b.originY + b.height,
      },
      score: Number.isFinite(score) ? (score as number) : 0,
    });
  }
  return out;
}

/**
 * Create a MediaPipe-backed {@link FaceDetector} plus a close() for cleanup.
 * Browser-only: the tasks-vision package + WASM are loaded lazily on creation.
 *
 * The dynamic import uses an indirect specifier (a variable, not a string
 * literal) so the Node typechecker/bundler for THIS package does not attempt to
 * resolve the optional browser dependency. In the browser app, ensure
 * @mediapipe/tasks-vision is resolvable (installed or import-mapped to the CDN).
 */
export async function createMediaPipeFaceDetector(
  config: MediaPipeFaceConfig = {}
): Promise<{ detector: FaceDetector; close: () => void }> {
  const {
    modelAssetPath = DEFAULT_MODEL_ASSET_PATH,
    wasmBasePath = DEFAULT_WASM_BASE_PATH,
    delegate = "GPU",
    minDetectionConfidence = 0.2,
  } = config;

  // Indirect specifier: keep tsc/Node from resolving this optional browser dep.
  const specifier = "@mediapipe/tasks-vision";
  const mod: any = (config.module as any) ?? (await import(specifier));
  const { FaceDetector: MpFaceDetector, FilesetResolver } = mod;

  const vision = await FilesetResolver.forVisionTasks(wasmBasePath);
  const mpDetector = await MpFaceDetector.createFromOptions(vision, {
    baseOptions: { modelAssetPath, delegate },
    runningMode: "IMAGE",
    minDetectionConfidence,
  });

  const detector: FaceDetector = async (input) => {
    const result: MpDetectionResult = mpDetector.detect(input as any);
    return mediapipeDetectionsToRawFaces(result);
  };

  const close = () => {
    try {
      mpDetector.close?.();
    } catch {
      /* best-effort cleanup */
    }
  };

  return { detector, close };
}
