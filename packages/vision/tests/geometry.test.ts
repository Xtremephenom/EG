import { test } from "node:test";
import assert from "node:assert/strict";
import {
  validateBBox,
  isValidBBox,
  isDegenerate,
  area,
  cornersToBBox,
  bboxToCorners,
  clampToFrame,
  isWithinFrame,
  roundBBox,
  iou,
} from "../src/geometry.js";
import type { BBox } from "../../shared/interop.js";

test("validateBBox accepts a normal box", () => {
  assert.deepEqual(validateBBox([10, 20, 30, 40]), { valid: true });
});

test("validateBBox rejects non-arrays", () => {
  assert.equal(validateBBox(null).reason, "not-array");
  assert.equal(validateBBox({} as unknown).reason, "not-array");
});

test("validateBBox rejects wrong length", () => {
  assert.equal(validateBBox([1, 2, 3]).reason, "wrong-length");
  assert.equal(validateBBox([1, 2, 3, 4, 5]).reason, "wrong-length");
});

test("validateBBox rejects NaN and Infinity", () => {
  assert.equal(validateBBox([NaN, 0, 10, 10]).reason, "non-finite");
  assert.equal(validateBBox([0, 0, Infinity, 10]).reason, "non-finite");
  assert.equal(validateBBox([0, 0, 10, -Infinity]).reason, "non-finite");
});

test("validateBBox rejects negative width/height", () => {
  assert.equal(validateBBox([0, 0, -5, 10]).reason, "negative-extent");
  assert.equal(validateBBox([0, 0, 10, -5]).reason, "negative-extent");
});

test("validateBBox accepts zero-area (degenerate) boxes structurally", () => {
  assert.ok(isValidBBox([5, 5, 0, 0]));
  assert.ok(isDegenerate([5, 5, 0, 10]));
  assert.ok(!isDegenerate([5, 5, 1, 10]));
});

test("area is width*height", () => {
  assert.equal(area([0, 0, 4, 5]), 20);
});

test("cornersToBBox normalizes inverted corners", () => {
  // xmax < xmin and ymax < ymin should still yield non-negative extent
  assert.deepEqual(cornersToBBox(100, 200, 40, 60), [40, 60, 60, 140]);
});

test("bboxToCorners is the inverse of cornersToBBox", () => {
  const corners: [number, number, number, number] = [10, 20, 50, 80];
  const box = cornersToBBox(...corners);
  assert.deepEqual(bboxToCorners(box), corners);
});

test("clampToFrame keeps an in-bounds box unchanged", () => {
  const b: BBox = [10, 10, 20, 20];
  assert.deepEqual(clampToFrame(b, { width: 100, height: 100 }), b);
});

test("clampToFrame trims a box that overflows the frame", () => {
  const b: BBox = [90, 90, 50, 50];
  assert.deepEqual(clampToFrame(b, { width: 100, height: 100 }), [90, 90, 10, 10]);
});

test("clampToFrame collapses a fully-outside box to zero area on the edge", () => {
  const b: BBox = [200, 200, 50, 50];
  const c = clampToFrame(b, { width: 100, height: 100 });
  assert.equal(c[2], 0);
  assert.equal(c[3], 0);
});

test("clampToFrame handles negative origin", () => {
  const b: BBox = [-20, -10, 50, 40];
  assert.deepEqual(clampToFrame(b, { width: 100, height: 100 }), [0, 0, 30, 30]);
});

test("clampToFrame refuses to repair an invalid box into a valid one", () => {
  const frame = { width: 500, height: 500 };
  // The whole reason this rule exists: Math.min(Math.max(0 + Infinity, 0), 500)
  // is 500, so clamping USED to hand back [0, 0, 500, 10] — a confident
  // full-width box conjured out of a non-finite one, which then sailed through
  // every `clamp -> validate` check downstream. Garbage must stay recognizable
  // as garbage so the caller drops it.
  for (const bad of [
    [0, 0, Number.POSITIVE_INFINITY, 10],
    [Number.NEGATIVE_INFINITY, 0, 10, 10],
    [0, Number.NaN, 10, 10],
    [0, 0, -5, 10], // negative extent is invalid too, and clamping hides it
  ] as BBox[]) {
    const out = clampToFrame(bad, frame);
    assert.ok(
      !isValidBBox(out),
      `clampToFrame laundered ${JSON.stringify(bad)} into ${JSON.stringify(out)}`
    );
  }
});

test("clampToFrame passes a structurally invalid box through untouched", () => {
  const bad = [0, 0, Number.POSITIVE_INFINITY, 10] as BBox;
  assert.deepEqual(clampToFrame(bad, { width: 500, height: 500 }), bad);
});

test("isWithinFrame boundary conditions", () => {
  assert.ok(isWithinFrame([0, 0, 100, 100], { width: 100, height: 100 }));
  assert.ok(!isWithinFrame([0, 0, 101, 100], { width: 100, height: 100 }));
  assert.ok(!isWithinFrame([-1, 0, 10, 10], { width: 100, height: 100 }));
});

test("roundBBox never shrinks the box below the original", () => {
  const b: BBox = [10.4, 20.6, 30.2, 40.9];
  const r = roundBBox(b);
  const [xmin, ymin, xmax, ymax] = bboxToCorners(b);
  const [rxmin, rymin, rxmax, rymax] = bboxToCorners(r);
  assert.ok(rxmin <= xmin && rymin <= ymin);
  assert.ok(rxmax >= xmax && rymax >= ymax);
  assert.ok(Number.isInteger(r[0]) && Number.isInteger(r[1]));
});

test("iou is 1 for identical boxes and 0 for disjoint", () => {
  assert.equal(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1);
  assert.equal(iou([0, 0, 10, 10], [20, 20, 10, 10]), 0);
});

test("iou of half-overlapping boxes", () => {
  // Two 10x10 boxes overlapping in a 5x10 region: inter=50, union=150
  assert.ok(Math.abs(iou([0, 0, 10, 10], [5, 0, 10, 10]) - 50 / 150) < 1e-9);
});
