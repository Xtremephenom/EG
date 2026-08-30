import { test } from "node:test";
import assert from "node:assert/strict";
import { VisionPipeline, dedupeDetections } from "../src/perception.js";
import type { RegionCropper } from "../src/perception.js";
import { VisionEngine } from "../src/vision-engine.js";
import { computeResizeTransform, forwardMapBBox } from "../src/preprocessing.js";
import { bboxToCorners } from "../src/geometry.js";
import type { Recognizer } from "../src/ocr.js";
import type { RawVisionDetection } from "../src/vision-adapter.js";
import type { VisionDetection, BBox } from "../../shared/interop.js";

const visionEngineWith = (raw: RawVisionDetection[]) =>
  new VisionEngine({ createDetector: async () => async () => raw });

const recognizerWith = (text: string, bbox: [number, number, number, number]): Recognizer =>
  async () => ({ lines: [{ text, confidence: 0.9, bbox, words: [] }] });

test("perceive merges vision + OCR detections with per-stage timings", async () => {
  const engine = visionEngineWith([
    { label: "person", score: 0.95, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 100 } },
  ]);
  await engine.initialize();
  const pipeline = new VisionPipeline({
    engine,
    recognizer: recognizerWith("hello", [10, 200, 80, 20]),
  });

  const res = await pipeline.perceive("screen.png");
  const types = res.detections.map((d) => d.type).sort();
  assert.deepEqual(types, ["sensitive_candidate", "text"]);
  assert.equal(res.backend, "cpu");
  assert.ok(res.timings.totalMs >= 0);
  assert.ok(res.timings.visionMs >= 0 && res.timings.ocrMs >= 0);
});

test("perceive works OCR-only when no engine is configured", async () => {
  const pipeline = new VisionPipeline({
    recognizer: recognizerWith("text only", [0, 0, 50, 10]),
  });
  const res = await pipeline.perceive("screen.png");
  assert.equal(res.detections.length, 1);
  assert.equal(res.detections[0].type, "text");
  assert.equal(res.backend, null);
});

test("perceive works vision-only and can disable OCR per call", async () => {
  const engine = visionEngineWith([
    { label: "laptop", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 10, ymax: 10 } },
  ]);
  await engine.initialize();
  const pipeline = new VisionPipeline({
    engine,
    recognizer: recognizerWith("ignored", [0, 0, 10, 10]),
  });
  const res = await pipeline.perceive("screen.png", { ocr: false });
  assert.equal(res.detections.length, 1);
  assert.equal(res.detections[0].type, "ui_element");
  assert.equal(res.timings.ocrMs, 0);
});

test("DOM hints are fused as source 'fusion' and clamped to the frame", async () => {
  const pipeline = new VisionPipeline({});
  const res = await pipeline.perceive("screen.png", {
    frame: { width: 1000, height: 1000 },
    domHints: [
      { type: "sensitive_candidate", bbox: [100, 100, 50, 20], confidence: 0.8 },
      { type: "ui_element", bbox: [2000, 2000, 50, 20] }, // outside frame -> dropped
    ],
  });
  assert.equal(res.detections.length, 1);
  assert.equal(res.detections[0].source, "fusion");
  assert.equal(res.detections[0].type, "sensitive_candidate");
});

test("dedupeDetections drops lower-confidence overlaps of the same type", () => {
  const dets: VisionDetection[] = [
    { type: "ui_element", bbox: [0, 0, 100, 100], confidence: 0.9, source: "vision" },
    { type: "ui_element", bbox: [5, 5, 100, 100], confidence: 0.6, source: "fusion" },
    { type: "text", bbox: [0, 0, 100, 100], confidence: 0.5, source: "ocr", text: "x" },
  ];
  const out = dedupeDetections(dets, 0.6);
  // The two overlapping ui_elements collapse to the higher-confidence one;
  // the text detection (different type) is untouched.
  assert.equal(out.filter((d) => d.type === "ui_element").length, 1);
  assert.equal(out.find((d) => d.type === "ui_element")?.confidence, 0.9);
  assert.equal(out.filter((d) => d.type === "text").length, 1);
});

test("dedupeDetections keeps non-overlapping same-type boxes", () => {
  const dets: VisionDetection[] = [
    { type: "ui_element", bbox: [0, 0, 10, 10], confidence: 0.9, source: "vision" },
    { type: "ui_element", bbox: [500, 500, 10, 10], confidence: 0.8, source: "vision" },
  ];
  assert.equal(dedupeDetections(dets, 0.6).length, 2);
});

test("dedupeIoU option is applied end-to-end in perceive", async () => {
  const engine = visionEngineWith([
    { label: "laptop", score: 0.95, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 100 } },
  ]);
  await engine.initialize();
  const pipeline = new VisionPipeline({ engine });
  const res = await pipeline.perceive("screen.png", {
    ocr: false,
    frame: { width: 1000, height: 1000 },
    domHints: [{ type: "ui_element", bbox: [3, 3, 100, 100], confidence: 0.4 }],
    dedupeIoU: 0.6,
  });
  assert.equal(res.detections.length, 1);
  assert.equal(res.detections[0].source, "vision"); // higher confidence wins
});

// --- ROI routing through perceive() ----------------------------------------
// ROI is opt-in and every precondition is CHECKED, never assumed: when one fails
// the stage runs the ordinary full-frame pass and says which precondition failed.
// A silent fallback would be the worst outcome — the caller would believe it paid
// for a fraction of the pixels while paying for all of them.

/** Records what it was asked to crop; returns a marker the fake engine reads. */
function recordingCropper() {
  const crops: Array<{ region: BBox; index: number }> = [];
  const cropper: RegionCropper = (_input, region, index) => {
    crops.push({ region, index });
    return { crop: region, index };
  };
  return { crops, cropper };
}

/**
 * An engine that reports one box at the ORIGIN of whatever it was handed, so the
 * screen-space coordinates in the result are produced entirely by the crop
 * transform. A box that came back at [0,0,...] would mean the transform was lost.
 */
const originBoxEngine = () =>
  new VisionEngine({
    createDetector: async () => async (): Promise<RawVisionDetection[]> => [
      { label: "laptop", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 20, ymax: 10 } },
    ],
  });

test("perceive({roi}) runs the model on crops and maps boxes back to screen space", async () => {
  const engine = originBoxEngine();
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  const pipeline = new VisionPipeline({ engine });

  const res = await pipeline.perceive("screen.png", {
    ocr: false,
    frame: { width: 1000, height: 1000 },
    roi: {
      candidates: [
        [100, 100, 40, 20],
        [600, 700, 40, 20],
      ],
      cropper,
      plan: { padding: 10 },
    },
  });

  assert.equal(res.roiSkippedReason, undefined);
  assert.ok(res.roiPlan);
  assert.equal(res.roiPlan!.fullFrame, false);
  assert.equal(res.roiPlan!.regions.length, 2);
  assert.equal(crops.length, 2);
  // The whole point of the routing: strictly fewer pixels than the frame.
  assert.ok(res.roiPlan!.pixelsProcessed < res.roiPlan!.framePixels);
  assert.equal(res.roiPlan!.framePixels, 1_000_000);
  assert.ok(res.roiPlan!.coverage < 1);

  // Each crop's origin box lands at that crop's screen origin (padding 10).
  const xs = res.detections.map((d) => d.bbox[0]).sort((a, b) => a - b);
  assert.deepEqual(xs, [90, 590]);
  assert.ok(res.detections.every((d) => d.source === "vision"));
});

test("perceive({roi}) falls back to full-frame with no candidates, and says so", async () => {
  const engine = originBoxEngine();
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ engine }).perceive("screen.png", {
    ocr: false,
    frame: { width: 800, height: 600 },
    roi: { candidates: [], cropper },
  });
  assert.equal(res.roiSkippedReason, "no-candidates");
  assert.equal(res.roiPlan, undefined); // no plan was executed
  assert.equal(crops.length, 0); // and nothing was cropped
  assert.equal(res.detections.length, 1);
  assert.deepEqual(res.detections[0].bbox, [0, 0, 20, 10]); // full-frame coords
});

test("perceive({roi}) refuses to run without frame extents", async () => {
  const engine = originBoxEngine();
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ engine }).perceive("screen.png", {
    ocr: false,
    // no frame, no transform
    roi: { candidates: [[10, 10, 20, 20]], cropper },
  });
  assert.equal(res.roiSkippedReason, "no-frame");
  assert.equal(res.roiPlan, undefined);
  assert.equal(crops.length, 0);
});

test("perceive({roi}) refuses to compose with a caller-supplied transform", async () => {
  const engine = originBoxEngine();
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  // Candidates are screen-space; cropping a pre-resized input would mis-place
  // every box by the resize factor, so the stage declines rather than guessing.
  const res = await new VisionPipeline({ engine }).perceive("screen.png", {
    ocr: false,
    transform: {
      scaleX: 0.5,
      scaleY: 0.5,
      offsetX: 0,
      offsetY: 0,
      source: { width: 1000, height: 1000 },
      processed: { width: 500, height: 500 },
    },
    roi: { candidates: [[100, 100, 40, 20]], cropper },
  });
  assert.equal(res.roiSkippedReason, "transform-present");
  assert.equal(res.roiPlan, undefined);
  assert.equal(crops.length, 0);
  // The full-frame pass still ran, under the caller's transform (0.5x → 2x back).
  assert.deepEqual(res.detections[0].bbox, [0, 0, 40, 20]);
});

test("perceive({roi}) collapses to one full-frame pass when coverage is too high", async () => {
  const engine = originBoxEngine();
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ engine }).perceive("screen.png", {
    ocr: false,
    frame: { width: 100, height: 100 },
    // One candidate covering ~64% of the frame: cropping cannot pay for itself.
    roi: { candidates: [[10, 10, 80, 80]], cropper },
  });
  assert.equal(res.roiSkippedReason, undefined); // ROI ran; the PLAN chose full-frame
  assert.equal(res.roiPlan!.fullFrame, true);
  assert.equal(res.roiPlan!.coverage, 1);
  assert.equal(crops.length, 0); // fullFrame means the original input goes through
  assert.deepEqual(res.detections[0].bbox, [0, 0, 20, 10]);
});

test("perceive({roi}) dedupes boxes that straddle a region seam", async () => {
  // Two adjacent crops both report a box; with the default seam dedupe (0.6 IoU)
  // the duplicate collapses, and with dedupeIoU: 0 both copies are kept.
  const engine = new VisionEngine({
    createDetector: async () => async (source: unknown): Promise<RawVisionDetection[]> => {
      const { crop } = source as { crop: BBox };
      // Same screen-space box from either crop: xmin is relative to the crop.
      return [
        {
          label: "laptop",
          score: 0.9,
          box: { xmin: 200 - crop[0], ymin: 0, xmax: 260 - crop[0], ymax: 20 },
        },
      ];
    },
  });
  await engine.initialize();
  const roiOpts = {
    candidates: [
      [150, 0, 60, 20] as BBox,
      [250, 0, 60, 20] as BBox,
    ],
    plan: { padding: 4, mergeIoU: 0.9 },
  };

  const deduped = await new VisionPipeline({ engine }).perceive("s.png", {
    ocr: false,
    frame: { width: 1000, height: 1000 },
    roi: { ...roiOpts, cropper: recordingCropper().cropper },
  });
  assert.equal(deduped.roiPlan!.regions.length, 2);
  assert.equal(deduped.detections.length, 1);

  const kept = await new VisionPipeline({ engine }).perceive("s.png", {
    ocr: false,
    frame: { width: 1000, height: 1000 },
    roi: { ...roiOpts, cropper: recordingCropper().cropper, dedupeIoU: 0 },
  });
  assert.equal(kept.detections.length, 2);
});

// --- The documented downscale recipe, executed ------------------------------
//
// README.md tells the caller to reach the measured 0.75x operating point by
// resizing the screenshot themselves and handing over the `Transform` that says
// what they did, because `src/` may hold no DOM and no `sharp`. That recipe is the
// one Role 4 instruction a real integration CANNOT get right by reading types
// alone — every stage has to apply the inverse, and a stage that forgets returns
// boxes that are silently 0.75x of where the redaction belongs.
//
// So the recipe is executed here rather than described: the fakes report boxes in
// PROCESSED space (`forwardMapBBox` of a known screen-space truth), and the
// assertion is that `perceive` hands back the truth. If any stage drops the
// transform, the box it returns is short by the resize factor and this fails.

test("the documented 0.75x downscale recipe returns boxes in original screen pixels", async () => {
  // A realistic capture, not the fixture: 1080p at the knee of the sweep.
  const source = { width: 1920, height: 1080 };
  const scale = 0.75;
  const transform = computeResizeTransform(source, {
    width: Math.round(source.width * scale),
    height: Math.round(source.height * scale),
  }); // "letterbox" — uniform, so UI elements are not distorted
  assert.equal(transform.scaleX, scale);
  assert.equal(transform.scaleY, scale);

  // Screen-space ground truth for one element per stage.
  const uiTruth: BBox = [640, 320, 240, 48];
  const textTruth: BBox = [128, 900, 512, 24];
  const faceTruth: BBox = [1500, 120, 96, 96];
  const fwd = (b: BBox) => forwardMapBBox(b, transform);
  const corners = (b: BBox) => {
    const [xmin, ymin, xmax, ymax] = bboxToCorners(fwd(b));
    return { xmin, ymin, xmax, ymax };
  };

  const engine = new VisionEngine({
    createDetector: async () => async (): Promise<RawVisionDetection[]> => [
      { label: "laptop", score: 0.9, box: corners(uiTruth) },
    ],
  });
  await engine.initialize();

  const res = await new VisionPipeline({
    engine,
    recognizer: async () => ({
      lines: [{ text: "acct 0000", confidence: 0.9, bbox: fwd(textTruth), words: [] }],
    }),
    faceDetector: async () => [{ box: corners(faceTruth), score: 0.8 }],
  }).perceive("downscaled-canvas", { transform });

  const byType = (t: VisionDetection["type"]) => res.detections.find((d) => d.type === t);
  // No `frame` was passed: the clamp frame comes from transform.source, which is
  // the whole point of carrying `source` on the Transform.
  assert.deepEqual(byType("ui_element")?.bbox, uiTruth);
  assert.deepEqual(byType("text")?.bbox, textTruth);
  assert.deepEqual(byType("face")?.bbox, faceTruth);
  assert.equal(res.stageFailures.length, 0);
});

test("a downscaled input clamps to the source frame, not the processed one", async () => {
  // Realistic edge case the recipe has to survive: an element flush against the
  // right edge of the screen. Rounding in the resize can put the model's box a
  // pixel or two past the processed edge, and the inverse then lands outside the
  // screen. The clamp frame must therefore be the SOURCE size — a box clamped to
  // 1440x810 would be a redaction 480 px to the left of the thing it covers.
  const source = { width: 1920, height: 1080 };
  const transform = computeResizeTransform(source, { width: 1440, height: 810 });
  const engine = new VisionEngine({
    createDetector: async () => async (): Promise<RawVisionDetection[]> => [
      // Overhangs the processed canvas by 3 px on both axes.
      { label: "laptop", score: 0.9, box: { xmin: 1400, ymin: 780, xmax: 1443, ymax: 813 } },
    ],
  });
  await engine.initialize();
  const res = await new VisionPipeline({ engine }).perceive("small.png", {
    ocr: false,
    transform,
  });
  const [x, y, w, h] = res.detections[0].bbox;
  assert.equal(x + w, source.width); // clamped to 1920, not 1440
  assert.equal(y + h, source.height);
  assert.ok(w > 0 && h > 0); // and not collapsed to a degenerate box
});

test("under the downscale recipe both crop passes decline, and say so", async () => {
  // The two things the README warns about, asserted together: screen-space
  // candidates cannot be composed on top of a caller-supplied transform, so ROI
  // and face-ROI both decline by NAME instead of cropping the wrong pixels.
  const source = { width: 1920, height: 1080 };
  const transform = computeResizeTransform(source, { width: 1440, height: 810 });
  const engine = visionEngineWith([]);
  await engine.initialize();
  const { crops, cropper } = recordingCropper();
  const faceTruth: BBox = [1500, 120, 96, 96];
  const [xmin, ymin, xmax, ymax] = bboxToCorners(forwardMapBBox(faceTruth, transform));
  const res = await new VisionPipeline({
    engine,
    faceDetector: async () => [{ box: { xmin, ymin, xmax, ymax }, score: 0.8 }],
  }).perceive("small.png", {
    ocr: false,
    transform,
    roi: { candidates: [[600, 300, 120, 40]], cropper },
    faceROI: { candidates: [faceTruth], cropper },
  });
  assert.equal(res.roiSkippedReason, "transform-present");
  assert.equal(res.faceRoiSkippedReason, "transform-present");
  assert.equal(crops.length, 0); // nothing was cropped at the wrong scale
  // Declining the CROP pass is not declining the face answer: the full-frame pass
  // still ran under the caller's transform.
  assert.deepEqual(
    res.detections.find((d) => d.type === "face")?.bbox,
    faceTruth
  );
  assert.equal(res.faceRoiRecovered, undefined);
});

