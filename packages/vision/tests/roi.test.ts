import { test } from "node:test";
import assert from "node:assert/strict";
import {
  padBBox,
  mergeBoxes,
  planRegions,
  runOnRegions,
  perceiveWithROI,
} from "../src/roi.js";
import { computeCropTransform, inverseMapBBox } from "../src/preprocessing.js";
import type { BBox, VisionDetection } from "../../shared/interop.js";
import type { Frame } from "../src/geometry.js";

const FRAME: Frame = { width: 1000, height: 1000 };

// ---- padBBox ---------------------------------------------------------------

test("padBBox expands on all sides and clamps to frame", () => {
  assert.deepEqual(padBBox([100, 100, 50, 50], 10), [90, 90, 70, 70]);
  // Clamp against the top-left corner.
  assert.deepEqual(padBBox([5, 5, 50, 50], 10, FRAME), [0, 0, 65, 65]);
});

// ---- mergeBoxes ------------------------------------------------------------

test("mergeBoxes unions overlapping boxes and leaves disjoint ones", () => {
  const merged = mergeBoxes(
    [
      [0, 0, 100, 100],
      [50, 50, 100, 100], // overlaps the first
      [800, 800, 50, 50], // disjoint
    ],
    0.1
  );
  assert.equal(merged.length, 2);
  // The union of the first two spans [0,0]..[150,150].
  assert.ok(merged.some((b) => b[0] === 0 && b[1] === 0 && b[2] === 150 && b[3] === 150));
  assert.ok(merged.some((b) => b[0] === 800));
});

test("mergeBoxes is transitive (chained overlaps collapse to one)", () => {
  const merged = mergeBoxes(
    [
      [0, 0, 100, 100],
      [80, 0, 100, 100],
      [160, 0, 100, 100],
    ],
    0.05
  );
  assert.equal(merged.length, 1);
  assert.deepEqual(merged[0], [0, 0, 260, 100]);
});

// ---- planRegions -----------------------------------------------------------

test("planRegions falls back to full frame when there are no candidates", () => {
  const plan = planRegions([], FRAME);
  assert.equal(plan.fullFrame, true);
  assert.equal(plan.regions.length, 1);
  assert.deepEqual(plan.regions[0], [0, 0, 1000, 1000]);
  assert.equal(plan.coverage, 1);
});

test("planRegions crops to small candidate regions and reports low coverage", () => {
  const plan = planRegions([[100, 100, 50, 50], [800, 800, 40, 40]], FRAME, {
    padding: 10,
  });
  assert.equal(plan.fullFrame, false);
  assert.equal(plan.regions.length, 2);
  // Two padded small boxes cover a tiny fraction of a 1,000,000 px frame.
  assert.ok(plan.coverage < 0.02, `coverage ${plan.coverage} should be small`);
  assert.ok(plan.pixelsProcessed < plan.framePixels);
});

test("planRegions collapses to full frame when candidates cover too much", () => {
  const plan = planRegions([[0, 0, 900, 900]], FRAME, { maxCoverage: 0.6 });
  // 900x900 = 810k of 1M = 81% > 60% -> not worth ROI.
  assert.equal(plan.fullFrame, true);
});

test("planRegions caps the number of regions to the largest", () => {
  const many: BBox[] = Array.from({ length: 12 }, (_, i) => [i * 60, 0, 20, 20]);
  const plan = planRegions(many, FRAME, { maxRegions: 3, padding: 0, mergeIoU: 0.9 });
  assert.ok(plan.regions.length <= 3);
});

// ---- runOnRegions / perceiveWithROI ---------------------------------------

const faceAt = (bbox: BBox): VisionDetection => ({
  type: "face",
  bbox,
  confidence: 0.9,
  source: "vision",
});

test("runOnRegions passes the correct crop transform per region", async () => {
  const plan = planRegions([[200, 300, 50, 50]], FRAME, { padding: 0 });
  const seen: { region: BBox; offsetX: number; offsetY: number }[] = [];
  const expected = computeCropTransform(FRAME, [200, 300, 50, 50]);

  await runOnRegions(FRAME, plan, async (region, transform) => {
    seen.push({ region, offsetX: transform.offsetX, offsetY: transform.offsetY });
    return [];
  });

  assert.equal(seen.length, 1);
  assert.deepEqual(seen[0].region, [200, 300, 50, 50]);
  // Crop transform offsets are the negated crop origin.
  assert.equal(seen[0].offsetX, expected.offsetX);
  assert.equal(seen[0].offsetY, expected.offsetY);
  assert.equal(seen[0].offsetX, -200);
  assert.equal(seen[0].offsetY, -300);
});

test("runOnRegions forwards the magnification to the crop step and the transform", async () => {
  // The pixel bill and the coordinate mapping have to agree: whoever renders the
  // crop needs the same `scale` the inverse transform assumes, or the boxes come
  // back scaled by that factor away from the region origin.
  const region: BBox = [200, 300, 50, 40];
  const plan = planRegions([region], FRAME, { padding: 0 });
  const seen: Array<{ scale: number; scaleX: number; index: number }> = [];

  const res = await runOnRegions(
    FRAME,
    plan,
    async (_region, transform, index, scale) => {
      seen.push({ scale, scaleX: transform.scaleX, index });
      // A box on the crop's own origin at the magnified resolution, mapped back
      // through the supplied transform exactly as the engine's callback does.
      return [faceAt(inverseMapBBox([0, 0, 10 * scale, 8 * scale], transform))];
    },
    0,
    3
  );

  assert.deepEqual(seen, [{ scale: 3, scaleX: 3, index: 0 }]);
  // Mapped back: the crop origin is [200,300] and the box is 10x8 screen px.
  assert.deepEqual(res.detections[0].bbox, [200, 300, 10, 8]);
  // pixelsProcessed counts SCREEN px, so the real bill is that times scale^2.
  assert.equal(res.plan.pixelsProcessed, 50 * 40);
});

test("runOnRegions treats a nonsense magnification as 1", async () => {
  const plan = planRegions([[10, 20, 30, 40]], FRAME, { padding: 0 });
  const seen: number[] = [];
  const res = await runOnRegions(
    FRAME,
    plan,
    async (_r, t, _i, scale) => {
      seen.push(scale);
      assert.equal(t.scaleX, 1);
      return [faceAt(inverseMapBBox([0, 0, 5, 5], t))];
    },
    0,
    0
  );
  assert.deepEqual(seen, [1]);
  assert.deepEqual(res.detections[0].bbox, [10, 20, 5, 5]);
});

test("perceiveWithROI processes far fewer pixels than a full frame", async () => {
  const candidates: BBox[] = [
    [100, 100, 60, 40],
    [700, 200, 80, 30],
  ];
  const res = await perceiveWithROI(
    FRAME,
    candidates,
    async (region) => [faceAt(region)],
    { padding: 8 }
  );
  assert.equal(res.plan.fullFrame, false);
  assert.equal(res.detections.length, 2);
  // The whole point: we ran the model on a small slice of the frame.
  assert.ok(
    res.plan.pixelsProcessed < 0.1 * res.plan.framePixels,
    `processed ${res.plan.pixelsProcessed} of ${res.plan.framePixels}`
  );
});

test("perceiveWithROI runs one full-frame pass when candidates are absent", async () => {
  let calls = 0;
  const res = await perceiveWithROI(FRAME, [], async (region) => {
    calls++;
    return [faceAt(region)];
  });
  assert.equal(calls, 1);
  assert.equal(res.plan.fullFrame, true);
  assert.equal(res.plan.pixelsProcessed, res.plan.framePixels);
});

test("perceiveWithROI can dedupe detections across overlapping region seams", async () => {
  // Two regions that both surface (almost) the same box; dedupe collapses them.
  const res = await perceiveWithROI(
    FRAME,
    [[100, 100, 200, 50], [260, 100, 200, 50]],
    async () => [faceAt([150, 100, 100, 40])],
    { dedupeIoU: 0.5, mergeIoU: 0.99, padding: 0 }
  );
  assert.equal(res.detections.length, 1);
});
