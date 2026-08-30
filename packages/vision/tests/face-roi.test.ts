/**
 * F4 — the face ROI pass: recovering a face that a full-frame pass MISSES.
 *
 * THE MEASURED PROBLEM these tests encode. Every browser cell in
 * benchmarks/results/ reports `face.count: 0` on a 1920x1080 frame where the object
 * detectors find a person at 0.9953-0.9997. The face is there; the face detector
 * resizes its input to a fixed ~128x128, so only the face's FRACTION of the image
 * reaches the network. The person box on that fixture is 138x150, which is ~9x18 px
 * in that tensor, and the HEAD inside it is roughly half those sides again — well
 * below anything a detector can fire on. That is a scale-induced MISS, and it must
 * never look the same to Role 5 as "no face on this screen".
 *
 * THE FIX IS THE CROP, NOT THE MAGNIFICATION. That same head inside its own padded
 * region is most of the width rather than 4% of it, and lands in the tens of pixels
 * instead of single digits. Nothing about the pixels changed — the framing did.
 * `scale` multiplies the pixel bill by `scale^2` and leaves the fraction exactly
 * where it was, which is why DEFAULT_FACE_ROI_SCALE is 1 and why "magnifying the
 * crop changes the pixel bill, not the recall" below asserts it.
 *
 * (docs/vision/role4-status.md recomputes the exact figures from `topDetection` on
 * disk; the numbers here are the shape of the problem, not the measurement.)
 *
 * The fake detector is therefore FRACTION-SENSITIVE rather than size-sensitive: it
 * fires only when the face occupies enough of the image it was handed, computing
 * that from the image alone. A test built on a size-sensitive fake would pass with
 * the mechanism backwards.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  VisionPipeline,
  DEFAULT_FACE_ROI_SCALE,
  DEFAULT_FACE_ROI_DEDUPE_IOU,
  type RegionCropper,
} from "../src/perception.js";
import {
  faceCandidatesFromDetections,
  personToFaceRegion,
  type FaceDetector,
  type RawFaceBox,
} from "../src/face-detection.js";
import type { Frame } from "../src/geometry.js";
import { identityTransform } from "../src/preprocessing.js";
import type { BBox, VisionDetection } from "../../shared/interop.js";

// ---- fixtures --------------------------------------------------------------

const FRAME: Frame = { width: 1920, height: 1080 };

/** A DETR "person" box, the shape the vision stage actually emits. */
const PERSON: BBox = [830, 300, 230, 500];

/** Its top 30% x centre 60% — i.e. exactly what personToFaceRegion derives. */
const FACE: BBox = [876, 300, 138, 150];

/** FACE padded by the stage's default 24 px, clamped into FRAME. */
const PADDED: BBox = [852, 276, 186, 198];

/**
 * Big enough to survive the full-frame resize on its own
 * (min(500/1920, 500/1080) * 128 = 33 px), and far outside PADDED, so the crop
 * pass cannot see it. That combination is what makes the union property testable.
 */
const BIG_FACE: BBox = [100, 100, 500, 500];

// ---- fakes -----------------------------------------------------------------

/** What {@link recordingCropper} hands the detector in place of a cropped image. */
interface CropMarker {
  readonly region: BBox;
  readonly index: number;
  readonly scale: number;
}

const isCropMarker = (v: unknown): v is CropMarker =>
  !!v && typeof v === "object" && Array.isArray((v as CropMarker).region);

/** Records every crop it was asked for; returns a marker the fake detector reads. */
function recordingCropper() {
  const crops: CropMarker[] = [];
  const cropper: RegionCropper = (_input, region, index, scale) => {
    const marker: CropMarker = { region, index, scale };
    crops.push(marker);
    return marker;
  };
  return { crops, cropper };
}

/** Fixed square input size of a BlazeFace-class detector. */
const TENSOR_PX = 128;

/**
 * A face detector that models the one property that matters: it resizes whatever
 * image it is handed to TENSOR_PX x TENSOR_PX, so a face is detectable only if its
 * FRACTION of that image is large enough. Note that `scale` cancels out of the
 * fraction — the fake cannot be fooled into rewarding magnification.
 */
function fractionSensitiveFaceDetector(config: {
  faces: BBox[];
  frame: Frame;
  /** Tensor-space px below which the face is invisible. Default 32. */
  minTensorPx?: number;
}): { detector: FaceDetector; inputs: Array<{ width: number; height: number }> } {
  const minTensorPx = config.minTensorPx ?? 32;
  const inputs: Array<{ width: number; height: number }> = [];

  const detector: FaceDetector = async (input) => {
    // Recover which part of the screen this "image" is, and at what magnification.
    const marker = isCropMarker(input) ? input : null;
    const rect: BBox = marker
      ? marker.region
      : [0, 0, config.frame.width, config.frame.height];
    const s = marker ? marker.scale : 1;
    const [rx, ry, rw, rh] = rect;
    inputs.push({ width: rw * s, height: rh * s });

    const out: RawFaceBox[] = [];
    for (const [fx, fy, fw, fh] of config.faces) {
      // Only faces fully inside this image are visible to this pass.
      if (fx < rx || fy < ry || fx + fw > rx + rw || fy + fh > ry + rh) continue;
      // The resize means the network sees the face's fraction, not its px.
      const tensorW = (fw / rw) * TENSOR_PX;
      const tensorH = (fh / rh) * TENSOR_PX;
      if (Math.min(tensorW, tensorH) < minTensorPx) continue;
      // Boxes come back in the INPUT image's pixel space, as real detectors do.
      out.push({
        box: {
          xmin: (fx - rx) * s,
          ymin: (fy - ry) * s,
          xmax: (fx + fw - rx) * s,
          ymax: (fy + fh - ry) * s,
        },
        score: 0.9,
      });
    }
    return out;
  };
  return { detector, inputs };
}

const facesOf = (dets: readonly VisionDetection[]) =>
  dets.filter((d) => d.type === "face");

const det = (
  type: VisionDetection["type"],
  bbox: BBox,
  confidence = 0.9
): VisionDetection => ({ type, bbox, confidence, source: "vision" });

// ---- faceCandidatesFromDetections ------------------------------------------
// The candidates come from detections the frame already has, so the extra pass
// costs one crop rather than a second search of the screen.

test("a person box yields exactly the head region the crop pass needs", () => {
  assert.deepEqual(personToFaceRegion(PERSON), FACE);
  assert.deepEqual(
    faceCandidatesFromDetections([det("sensitive_candidate", PERSON)], {
      frame: FRAME,
    }),
    [FACE]
  );
});

test("an existing low-resolution face detection is itself a candidate", () => {
  // A face the full-frame pass found at low confidence is precisely the one worth
  // re-examining on a crop, so it is passed through rather than re-derived.
  const candidates = faceCandidatesFromDetections(
    [det("face", [10, 20, 30, 40], 0.55)],
    { frame: FRAME }
  );
  assert.deepEqual(candidates, [[10, 20, 30, 40]]);
});

test("candidates skip unrelated types, weak scores and junk geometry", () => {
  const candidates = faceCandidatesFromDetections(
    [
      det("text", [0, 0, 100, 20]), // not a person or a face
      det("sensitive_candidate", PERSON, 0.4), // below the 0.5 floor
      det("face", [0, 0, Number.POSITIVE_INFINITY, 10]), // non-finite
      det("face", [0, 0, 0, 10]), // degenerate
      det("sensitive_candidate", [10, 10, 20, 0]), // degenerate person
    ],
    { frame: FRAME }
  );
  assert.deepEqual(candidates, []);
});

test("a person filling the screen is not a region of interest", () => {
  // Its head region is 0.6 x 0.3 of the frame = 18%... which IS a fair ROI, so the
  // rejection has to be driven by a genuinely oversized box.
  const huge = faceCandidatesFromDetections([det("face", [0, 0, 1900, 1000])], {
    frame: FRAME,
    maxFrameFraction: 0.5,
  });
  assert.deepEqual(huge, []);
  // Without frame extents the cap cannot be applied, and is not silently faked.
  assert.equal(
    faceCandidatesFromDetections([det("face", [0, 0, 1900, 1000])]).length,
    1
  );
});

// ---- the recovery itself ---------------------------------------------------

test("the full-frame pass alone misses the face — the measured problem", async () => {
  const { detector, inputs } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
  });
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    { frame: FRAME }
  );

  // Not a failure, not an empty screen: a real detector run that found nothing
  // because a head this size is single-digit pixels once 1920x1080 is resized to 128.
  assert.deepEqual(facesOf(res.detections), []);
  assert.deepEqual(res.stageFailures, []);
  assert.deepEqual(inputs, [{ width: 1920, height: 1080 }]);
  assert.equal(res.faceRoiPlan, undefined);
  assert.equal(res.faceRoiSkippedReason, undefined); // never requested
});

test("perceive({faceROI}) recovers that face, in screen coordinates", async () => {
  const { detector, inputs } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
  });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    {
      frame: FRAME,
      faceROI: {
        candidates: faceCandidatesFromDetections(
          [det("sensitive_candidate", PERSON)],
          { frame: FRAME }
        ),
        cropper,
      },
    }
  );

  assert.equal(res.faceRoiSkippedReason, undefined);
  assert.ok(res.faceRoiPlan);
  assert.equal(res.faceRoiPlan!.fullFrame, false);
  assert.deepEqual(res.faceRoiPlan!.regions, [PADDED]);
  assert.equal(res.faceRoiScale, DEFAULT_FACE_ROI_SCALE);
  assert.equal(res.faceRoiRecovered, 1);
  assert.deepEqual(crops, [{ region: PADDED, index: 0, scale: 1 }]);

  // Two passes over two different framings of the same pixels.
  assert.deepEqual(inputs, [
    { width: 1920, height: 1080 }, // missed it
    { width: 186, height: 198 }, // found it
  ]);

  // The recovered box is in SCREEN pixels, exactly on the face: the crop
  // transform round-trips rather than leaving the box in crop space.
  const faces = facesOf(res.detections);
  assert.equal(faces.length, 1);
  assert.deepEqual(faces[0].bbox, FACE);
  assert.equal(faces[0].source, "vision");

  // COST, metric 4: 36,828 px of a 2,073,600 px frame for that recovery.
  assert.equal(res.faceRoiPlan!.pixelsProcessed, 186 * 198);
  assert.equal(res.faceRoiPlan!.framePixels, 1920 * 1080);
  assert.ok(
    res.faceRoiPlan!.coverage < 0.02,
    `coverage ${res.faceRoiPlan!.coverage} should be under 2%`
  );
});

// ---- the crop is the mechanism; scale is only a resampling knob -------------

/** One faceROI run over FACE at a given magnification. */
async function runAtScale(scale?: number) {
  const { detector } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
  });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    { frame: FRAME, faceROI: { candidates: [FACE], cropper, scale } }
  );
  return { res, crops };
}

test("magnifying the crop changes the pixel bill, not the recall", async () => {
  const one = await runAtScale(1);
  const four = await runAtScale(4);

  // Identical outcome: the CROP recovered the face, both times.
  assert.equal(one.res.faceRoiRecovered, 1);
  assert.equal(four.res.faceRoiRecovered, 1);
  assert.deepEqual(facesOf(one.res.detections)[0].bbox, FACE);
  assert.deepEqual(facesOf(four.res.detections)[0].bbox, FACE);

  // The magnification did reach the cropper and the transform...
  assert.equal(four.res.faceRoiScale, 4);
  assert.equal(four.crops[0].scale, 4);
  // ...and cost 16x the pixels at the model for that identical outcome. This is
  // why DEFAULT_FACE_ROI_SCALE is 1: upscaling cannot change the face's fraction
  // of the image, which is the only thing a fixed-size input reacts to.
  const bill = (r: { faceRoiPlan?: { pixelsProcessed: number }; faceRoiScale?: number }) =>
    r.faceRoiPlan!.pixelsProcessed * r.faceRoiScale! ** 2;
  assert.equal(bill(four.res), 16 * bill(one.res));
});

test("a nonsense scale falls back to 1 instead of an uninvertible transform", async () => {
  for (const bad of [0, -2, Number.NaN, Number.POSITIVE_INFINITY, undefined]) {
    const { res, crops } = await runAtScale(bad);
    assert.equal(res.faceRoiScale, DEFAULT_FACE_ROI_SCALE, `scale ${bad}`);
    assert.equal(crops[0].scale, DEFAULT_FACE_ROI_SCALE);
    // A scale of 0 would make the inverse divide by zero; the box proves it did not.
    assert.deepEqual(facesOf(res.detections)[0].bbox, FACE);
  }
});

// ---- union, never replacement ----------------------------------------------

test("a face only the full-frame pass saw survives the crop pass", async () => {
  // BIG_FACE clears the resolution floor on the full frame and sits far outside
  // the crop, so the second pass cannot see it. If the crop pass REPLACED the
  // first pass's output instead of joining it, this face would vanish — a second
  // look losing a face it was never asked about is the worst possible regression.
  const { detector } = fractionSensitiveFaceDetector({
    faces: [FACE, BIG_FACE],
    frame: FRAME,
  });
  const { cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    { frame: FRAME, faceROI: { candidates: [FACE], cropper } }
  );

  const boxes = facesOf(res.detections).map((f) => f.bbox);
  assert.equal(boxes.length, 2);
  assert.ok(boxes.some((b) => b[0] === BIG_FACE[0] && b[1] === BIG_FACE[1]));
  assert.ok(boxes.some((b) => b[0] === FACE[0] && b[1] === FACE[1]));
  assert.equal(res.faceRoiRecovered, 1); // one NEW face, not two total
});

test("a face both passes see is reported once and recovers nothing", async () => {
  // minTensorPx 0 = a detector with no resolution floor, so the full-frame pass
  // finds FACE too. The crop pass must then be a no-op, not a duplicate box that
  // Role 5 would blur twice.
  const { detector } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
    minTensorPx: 0,
  });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    {
      frame: FRAME,
      faceROI: {
        candidates: [FACE],
        cropper,
        dedupeIoU: DEFAULT_FACE_ROI_DEDUPE_IOU,
      },
    }
  );

  assert.equal(crops.length, 1); // the crop really was taken
  assert.equal(facesOf(res.detections).length, 1);
  assert.equal(res.faceRoiRecovered, 0);
});

// ---- every skip is named, never silent -------------------------------------
// A caller who believes the crop pass ran when it did not will read `face: []` as
// "no face on this screen". Each precondition therefore reports WHICH one failed.

test("faceROI without a face detector is skipped and says so", async () => {
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({}).perceive("screen.png", {
    frame: FRAME,
    faceROI: { candidates: [FACE], cropper },
  });
  assert.equal(res.faceRoiSkippedReason, "no-detector");
  assert.equal(res.faceRoiPlan, undefined);
  assert.equal(res.faceRoiRecovered, undefined);
  assert.equal(crops.length, 0);
});

test("faceROI on top of a caller transform is skipped, not composed", async () => {
  // Candidates are screen-space. Composing a crop transform on a caller-supplied
  // resize would silently mis-place every recovered box.
  const { detector } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
    minTensorPx: 0,
  });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    {
      transform: identityTransform(FRAME),
      faceROI: { candidates: [FACE], cropper },
    }
  );
  assert.equal(res.faceRoiSkippedReason, "transform-present");
  assert.equal(crops.length, 0);
  // The ordinary full-frame pass still ran: a skipped optimisation is not a
  // skipped stage.
  assert.deepEqual(facesOf(res.detections)[0].bbox, FACE);
});

test("faceROI without frame extents is skipped", async () => {
  const { detector } = fractionSensitiveFaceDetector({ faces: [], frame: FRAME });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    { faceROI: { candidates: [FACE], cropper } }
  );
  assert.equal(res.faceRoiSkippedReason, "no-frame");
  assert.equal(crops.length, 0);
});

test("faceROI with an empty candidate list is skipped", async () => {
  const { detector } = fractionSensitiveFaceDetector({ faces: [], frame: FRAME });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    { frame: FRAME, faceROI: { candidates: [], cropper } }
  );
  assert.equal(res.faceRoiSkippedReason, "no-candidates");
  assert.equal(crops.length, 0);
});

test("faceROI whose crops would cover the whole frame collapses, and says so", async () => {
  const frame: Frame = { width: 1000, height: 1000 };
  const { detector } = fractionSensitiveFaceDetector({
    faces: [[0, 0, 400, 400]],
    frame,
    minTensorPx: 0,
  });
  const { crops, cropper } = recordingCropper();
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    {
      frame,
      faceROI: {
        // 60% + 45% of the frame overlapping by only 5% (IoU 0.05, under the 0.2
        // merge threshold) sums to 105% coverage. Cropping that is strictly more
        // work than one full-frame pass, so the crops are not taken at all.
        candidates: [
          [0, 0, 1000, 600],
          [0, 550, 1000, 450],
        ],
        cropper,
        padding: 0,
      },
    }
  );
  assert.equal(res.faceRoiSkippedReason, "plan-collapsed");
  // No plan is published for a pass that never ran — pixelsProcessed would
  // otherwise report crops nobody paid for.
  assert.equal(res.faceRoiPlan, undefined);
  assert.equal(res.faceRoiScale, undefined);
  assert.equal(crops.length, 0);
  assert.deepEqual(facesOf(res.detections)[0].bbox, [0, 0, 400, 400]);
});

test("the face-ROI pass reports its failure instead of losing the frame", async () => {
  // Realistic input fails one pass at a time: the crop helper throws on a region
  // the canvas cannot read. The frame must still be delivered, with the gap named.
  const { detector } = fractionSensitiveFaceDetector({
    faces: [FACE],
    frame: FRAME,
    minTensorPx: 0,
  });
  const res = await new VisionPipeline({ faceDetector: detector }).perceive(
    "screen.png",
    {
      frame: FRAME,
      domHints: [{ type: "ui_element", bbox: [0, 0, 40, 20] }],
      faceROI: {
        candidates: [FACE],
        cropper: () => {
          throw new Error("crop failed");
        },
      },
    }
  );

  assert.equal(res.stageFailures.length, 1);
  assert.equal(res.stageFailures[0].stage, "face");
  assert.match(res.stageFailures[0].message, /crop failed/);
  // The plan is still reported: it says which crops were ATTEMPTED, and reading it
  // together with stageFailures is what stops pixelsProcessed being read as a receipt.
  assert.ok(res.faceRoiPlan);
  // Faces are gone for this frame, but the rest of the frame survived.
  assert.deepEqual(facesOf(res.detections), []);
  assert.equal(res.detections.length, 1);
  assert.equal(res.detections[0].source, "fusion");
});
