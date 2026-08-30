import { test } from "node:test";
import assert from "node:assert/strict";
import {
  visionToDetections,
  makeTextDetection,
  COCO_LABEL_MAP,
  type RawVisionDetection,
} from "../src/vision-adapter.js";
import { computeResizeTransform } from "../src/preprocessing.js";

const raw = (
  label: string,
  score: number,
  xmin: number,
  ymin: number,
  xmax: number,
  ymax: number
): RawVisionDetection => ({ label, score, box: { xmin, ymin, xmax, ymax } });

test("converts corner box to [x,y,w,h]", () => {
  const [d] = visionToDetections([raw("person", 0.99, 100, 200, 500, 800)]);
  assert.deepEqual(d.bbox, [100, 200, 400, 600]);
  assert.equal(d.source, "vision");
});

test("person maps to sensitive_candidate (privacy-relevant), face to face", () => {
  const out = visionToDetections([
    raw("person", 0.99, 100, 200, 500, 800),
    raw("face", 0.94, 150, 240, 300, 390),
  ]);
  assert.equal(out[0].type, "sensitive_candidate");
  assert.equal(out[1].type, "face");
});

test("confidence filtering drops low-score detections", () => {
  const out = visionToDetections(
    [raw("person", 0.9, 0, 0, 100, 100), raw("laptop", 0.1, 200, 200, 300, 300)],
    0.3
  );
  assert.equal(out.length, 1);
  assert.equal(out[0].type, "sensitive_candidate");
});

test("backward-compatible numeric minConfidence argument still works", () => {
  const out = visionToDetections([raw("laptop", 0.5, 0, 0, 10, 10)], 0.6);
  assert.equal(out.length, 0);
});

test("unmapped COCO labels are dropped by default (honest, not mislabeled)", () => {
  const out = visionToDetections([
    raw("cat", 0.99, 0, 0, 10, 10),
    raw("car", 0.99, 20, 20, 40, 40),
  ]);
  assert.equal(out.length, 0);
});

test("keepUnmapped retains unknown labels as ui_element", () => {
  const out = visionToDetections([raw("cat", 0.99, 0, 0, 10, 10)], {
    keepUnmapped: true,
  });
  assert.equal(out.length, 1);
  assert.equal(out[0].type, "ui_element");
});

test("device-like COCO classes map to ui_element", () => {
  assert.equal(COCO_LABEL_MAP["laptop"], "ui_element");
  const out = visionToDetections([raw("laptop", 0.8, 0, 0, 50, 50)]);
  assert.equal(out[0].type, "ui_element");
});

test("inverted corners (xmax<xmin) are normalized, never negative extent", () => {
  const [d] = visionToDetections([raw("person", 0.9, 500, 800, 100, 200)]);
  assert.deepEqual(d.bbox, [100, 200, 400, 600]);
});

test("malformed boxes (NaN/Infinity) are skipped, not emitted", () => {
  const out = visionToDetections([
    raw("person", 0.9, NaN, 0, 100, 100),
    raw("person", 0.9, 0, 0, Infinity, 100),
  ]);
  assert.equal(out.length, 0);
});

test("NaN score is treated as below threshold and dropped", () => {
  const out = visionToDetections([raw("person", NaN, 0, 0, 100, 100)]);
  assert.equal(out.length, 0);
});

test("coordinate transform maps model-space boxes back to screen pixels", () => {
  // Model ran on a 640x640 letterbox of a 1920x1080 screen.
  const t = computeResizeTransform(
    { width: 1920, height: 1080 },
    { width: 640, height: 640 },
    "letterbox"
  );
  // A box covering the full processed image's content area should map back to
  // roughly the whole screen. Take a box at processed (0,140)-(640,500).
  const out = visionToDetections([raw("person", 0.9, 0, 140, 640, 500)], {
    transform: t,
  });
  assert.equal(out.length, 1);
  // Recovered box should be within the 1920x1080 frame and near full-width.
  const [x, y, w, h] = out[0].bbox;
  assert.ok(x >= 0 && y >= 0 && x + w <= 1920 && y + h <= 1080);
  assert.ok(w > 1900); // essentially full width after inverse scale
});

test("boxes are clamped into the source frame", () => {
  const t = computeResizeTransform(
    { width: 100, height: 100 },
    { width: 100, height: 100 },
    "stretch"
  );
  // Box pokes outside the frame on the right/bottom.
  const out = visionToDetections([raw("person", 0.9, 90, 90, 200, 200)], {
    transform: t,
  });
  assert.deepEqual(out[0].bbox, [90, 90, 10, 10]);
});

test("boxes fully outside the frame collapse and are dropped as degenerate", () => {
  const out = visionToDetections([raw("person", 0.9, 300, 300, 400, 400)], {
    clampFrame: { width: 100, height: 100 },
  });
  assert.equal(out.length, 0);
});

test("confidence is clamped into [0,1]", () => {
  const out = visionToDetections([raw("person", 1.5, 0, 0, 10, 10)], {
    minConfidence: 0,
  });
  assert.equal(out[0].confidence, 1);
});

test("makeTextDetection enforces the OCR contract", () => {
  const d = makeTextDetection(
    "hello world",
    [10, 10, 100, 20],
    0.95,
    [
      { text: "hello", bbox: [10, 10, 45, 20] },
      { text: "world", bbox: [60, 10, 50, 20] },
    ]
  );
  assert.equal(d.type, "text");
  assert.equal(d.source, "ocr");
  assert.equal(d.text, "hello world");
  assert.equal(d.spans?.length, 2);
  // spans reconstruct text in reading order
  assert.equal(d.spans?.map((s) => s.text).join(" "), "hello world");
});

test("makeTextDetection omits empty spans array", () => {
  const d = makeTextDetection("hi", [0, 0, 10, 10], 0.9, []);
  assert.equal(d.spans, undefined);
});
