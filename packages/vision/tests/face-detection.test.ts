import { test } from "node:test";
import assert from "node:assert/strict";
import {
  faceBoxesToDetections,
  personToFaceRegion,
  createPersonProxyFaceDetector,
  DEFAULT_FACE_MIN_CONFIDENCE,
  type RawFaceBox,
} from "../src/face-detection.js";
import {
  mediapipeDetectionsToRawFaces,
  createMediaPipeFaceDetector,
} from "../src/mediapipe-face.js";
import { computeCropTransform } from "../src/preprocessing.js";
import { VisionPipeline } from "../src/perception.js";
import type { RawVisionDetection } from "../src/vision-adapter.js";

const box = (xmin: number, ymin: number, xmax: number, ymax: number, score: number): RawFaceBox => ({
  box: { xmin, ymin, xmax, ymax },
  score,
});

// ---- faceBoxesToDetections -------------------------------------------------

test("faceBoxesToDetections emits type 'face', source 'vision'", () => {
  const out = faceBoxesToDetections([box(10, 20, 60, 80, 0.9)]);
  assert.equal(out.length, 1);
  assert.equal(out[0].type, "face");
  assert.equal(out[0].source, "vision");
  assert.deepEqual(out[0].bbox, [10, 20, 50, 60]);
  assert.equal(out[0].confidence, 0.9);
});

test("faceBoxesToDetections keeps low-confidence faces above the fail-safe floor", () => {
  // The default floor is intentionally low so Role 5's fail-safe still sees
  // uncertain faces.
  assert.equal(DEFAULT_FACE_MIN_CONFIDENCE, 0.2);
  const out = faceBoxesToDetections([box(0, 0, 10, 10, 0.25)]);
  assert.equal(out.length, 1);
  // Below the floor -> dropped.
  assert.equal(faceBoxesToDetections([box(0, 0, 10, 10, 0.1)]).length, 0);
});

test("faceBoxesToDetections respects a custom minConfidence", () => {
  const raw = [box(0, 0, 10, 10, 0.4), box(0, 0, 10, 10, 0.8)];
  assert.equal(faceBoxesToDetections(raw, { minConfidence: 0.5 }).length, 1);
});

test("faceBoxesToDetections drops degenerate and non-finite boxes", () => {
  const raw = [
    box(10, 10, 10, 50, 0.9), // zero width -> degenerate
    box(NaN, 0, 10, 10, 0.9), // non-finite -> skipped
    box(0, 0, 20, 20, 0.9), // valid
  ];
  const out = faceBoxesToDetections(raw);
  assert.equal(out.length, 1);
  assert.deepEqual(out[0].bbox, [0, 0, 20, 20]);
});

test("faceBoxesToDetections maps boxes back through an ROI crop transform", () => {
  // A face found inside a crop taken at (200,100) must land at absolute
  // screen coordinates. This is the coordinate contract ROI routing relies on.
  const transform = computeCropTransform({ width: 1920, height: 1080 }, [200, 100, 400, 400]);
  const out = faceBoxesToDetections([box(20, 0, 80, 120, 0.9)], { transform });
  assert.equal(out.length, 1);
  assert.deepEqual(out[0].bbox, [220, 100, 60, 120]);
});

test("faceBoxesToDetections clamps to the frame", () => {
  const out = faceBoxesToDetections([box(90, 90, 200, 200, 0.9)], {
    clampFrame: { width: 100, height: 100 },
  });
  assert.deepEqual(out[0].bbox, [90, 90, 10, 10]);
});

// ---- personToFaceRegion ----------------------------------------------------

test("personToFaceRegion takes the top-center head region by default", () => {
  // Person spans [0,0,100,400]; head = top 30% height, center 60% width.
  assert.deepEqual(personToFaceRegion([0, 0, 100, 400]), [20, 0, 60, 120]);
});

test("personToFaceRegion honors custom head fractions", () => {
  const region = personToFaceRegion([100, 200, 200, 500], {
    headFraction: 0.2,
    headWidthFraction: 0.5,
  });
  // width 200*0.5=100, height 500*0.2=100, x=100+(200-100)/2=150, y=200
  assert.deepEqual(region, [150, 200, 100, 100]);
});

// ---- createPersonProxyFaceDetector -----------------------------------------

const detectorWith = (raw: RawVisionDetection[]) => async () => raw;

test("person-proxy derives face regions from person detections only", async () => {
  const detector = detectorWith([
    { label: "person", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 400 } },
    { label: "laptop", score: 0.95, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
  ]);
  const faceDetector = createPersonProxyFaceDetector(detector);
  const faces = await faceDetector("img");
  assert.equal(faces.length, 1);
  // head region [20,0,60,120] -> corners
  assert.deepEqual(faces[0].box, { xmin: 20, ymin: 0, xmax: 80, ymax: 120 });
  // score scaled by 0.9 default
  assert.ok(Math.abs(faces[0].score - 0.81) < 1e-9);
});

test("person-proxy drops persons below minPersonScore", async () => {
  const detector = detectorWith([
    { label: "person", score: 0.3, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 400 } },
  ]);
  assert.equal((await createPersonProxyFaceDetector(detector)("img")).length, 0);
  assert.equal(
    (await createPersonProxyFaceDetector(detector, { minPersonScore: 0.2 })("img")).length,
    1
  );
});

test("person-proxy supports custom person labels", async () => {
  const detector = detectorWith([
    { label: "human", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 400 } },
  ]);
  assert.equal((await createPersonProxyFaceDetector(detector)("img")).length, 0);
  assert.equal(
    (await createPersonProxyFaceDetector(detector, { personLabels: ["human"] })("img")).length,
    1
  );
});

test("person-proxy end-to-end through faceBoxesToDetections yields a face", async () => {
  const detector = detectorWith([
    { label: "person", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 400 } },
  ]);
  const faces = await createPersonProxyFaceDetector(detector)("img");
  const dets = faceBoxesToDetections(faces, { clampFrame: { width: 500, height: 500 } });
  assert.equal(dets.length, 1);
  assert.equal(dets[0].type, "face");
  assert.deepEqual(dets[0].bbox, [20, 0, 60, 120]);
});

// ---- pipeline integration --------------------------------------------------

test("VisionPipeline runs the face detector as a third concurrent stage", async () => {
  const faceDetector = async () => [box(10, 10, 60, 60, 0.85)];
  const pipeline = new VisionPipeline({ faceDetector });
  const res = await pipeline.perceive("screen.png", { frame: { width: 500, height: 500 } });
  const faces = res.detections.filter((d) => d.type === "face");
  assert.equal(faces.length, 1);
  assert.equal(faces[0].source, "vision");
  assert.ok(res.timings.faceMs >= 0);
});

test("VisionPipeline can disable faces per call", async () => {
  const faceDetector = async () => [box(10, 10, 60, 60, 0.85)];
  const pipeline = new VisionPipeline({ faceDetector });
  const res = await pipeline.perceive("screen.png", { faces: false });
  assert.equal(res.detections.filter((d) => d.type === "face").length, 0);
  assert.equal(res.timings.faceMs, 0);
});

// ---- MediaPipe normalization + factory (no browser dep) --------------------

test("mediapipeDetectionsToRawFaces converts origin/size boxes to corners", () => {
  const raw = mediapipeDetectionsToRawFaces({
    detections: [
      { boundingBox: { originX: 10, originY: 20, width: 30, height: 40 }, categories: [{ score: 0.9 }] },
      { boundingBox: { originX: 0, originY: 0, width: NaN, height: 10 }, categories: [{ score: 0.5 }] },
    ],
  });
  assert.equal(raw.length, 1);
  assert.deepEqual(raw[0].box, { xmin: 10, ymin: 20, xmax: 40, ymax: 60 });
  assert.equal(raw[0].score, 0.9);
});

test("mediapipeDetectionsToRawFaces tolerates missing fields", () => {
  assert.deepEqual(mediapipeDetectionsToRawFaces(undefined), []);
  const raw = mediapipeDetectionsToRawFaces({
    detections: [{ boundingBox: { originX: 1, originY: 2, width: 3, height: 4 } }],
  });
  assert.equal(raw[0].score, 0); // no category -> 0, adapter floor then applies
});

test("createMediaPipeFaceDetector works with an injected module", async () => {
  let created = false;
  const fakeModule = {
    FilesetResolver: { forVisionTasks: async () => ({ wasm: true }) },
    FaceDetector: {
      createFromOptions: async () => {
        created = true;
        return {
          detect: () => ({
            detections: [
              { boundingBox: { originX: 5, originY: 6, width: 7, height: 8 }, categories: [{ score: 0.77 }] },
            ],
          }),
          close: () => {},
        };
      },
    },
  };
  const { detector, close } = await createMediaPipeFaceDetector({ module: fakeModule });
  assert.ok(created);
  const faces = await detector("img");
  assert.equal(faces.length, 1);
  assert.deepEqual(faces[0].box, { xmin: 5, ymin: 6, xmax: 12, ymax: 14 });
  assert.equal(faces[0].score, 0.77);
  close();
});
