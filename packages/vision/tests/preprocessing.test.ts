import { test } from "node:test";
import assert from "node:assert/strict";
import {
  identityTransform,
  computeResizeTransform,
  computeCropTransform,
  inverseMapBBox,
  forwardMapBBox,
  inverseMapPoint,
  sourceFrame,
  type Size,
} from "../src/preprocessing.js";
import type { BBox } from "../../shared/interop.js";

const approxBBox = (a: BBox, b: BBox, eps = 1e-6) => {
  for (let i = 0; i < 4; i++) {
    assert.ok(
      Math.abs(a[i] - b[i]) < eps,
      `component ${i}: ${a[i]} !~= ${b[i]}`
    );
  }
};

test("identity transform maps boxes to themselves", () => {
  const t = identityTransform({ width: 1920, height: 1080 });
  const b: BBox = [100, 200, 300, 400];
  approxBBox(inverseMapBBox(b, t), b);
  approxBBox(forwardMapBBox(b, t), b);
});

test("stretch transform scales each axis independently", () => {
  const src: Size = { width: 1000, height: 500 };
  const dst: Size = { width: 500, height: 500 };
  const t = computeResizeTransform(src, dst, "stretch");
  assert.equal(t.scaleX, 0.5);
  assert.equal(t.scaleY, 1);
  // A box in processed space maps back by dividing per-axis scale.
  approxBBox(inverseMapBBox([100, 100, 100, 100], t), [200, 100, 200, 100]);
});

test("letterbox transform preserves aspect ratio and centers with padding", () => {
  // 1920x1080 into a 640x640 square -> scale 640/1920 = 0.3333..., pad top/bottom
  const src: Size = { width: 1920, height: 1080 };
  const dst: Size = { width: 640, height: 640 };
  const t = computeResizeTransform(src, dst, "letterbox");
  assert.ok(Math.abs(t.scaleX - t.scaleY) < 1e-12, "uniform scale");
  assert.ok(Math.abs(t.scaleX - 640 / 1920) < 1e-9);
  assert.equal(t.offsetX, 0); // width is the limiting axis
  const drawnH = 1080 * (640 / 1920); // = 360
  assert.ok(Math.abs(t.offsetY - (640 - drawnH) / 2) < 1e-9); // = 140
});

test("CRITICAL: letterbox round-trip maps a box back to original pixels", () => {
  // This is the §19 requirement: a box detected in resized space must land
  // back exactly on the original screen coordinates.
  const src: Size = { width: 1920, height: 1080 };
  const dst: Size = { width: 640, height: 640 };
  const t = computeResizeTransform(src, dst, "letterbox");

  const original: BBox = [480, 270, 960, 540]; // centered-ish box on the screen
  const processed = forwardMapBBox(original, t); // what the model would "see"
  const recovered = inverseMapBBox(processed, t); // what the adapter maps back
  approxBBox(recovered, original);
});

test("round-trip invariant holds for many random boxes and sizes", () => {
  // Deterministic pseudo-random (no Math.random) so the test is reproducible.
  const sizes: Size[] = [
    { width: 1920, height: 1080 },
    { width: 1366, height: 768 },
    { width: 800, height: 600 },
    { width: 375, height: 812 },
  ];
  const targets: Size[] = [
    { width: 640, height: 640 },
    { width: 512, height: 512 },
    { width: 320, height: 240 },
  ];
  let seed = 12345;
  const rand = () => {
    // Linear congruential generator — deterministic across runs.
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x7fffffff;
  };
  for (const src of sizes) {
    for (const dst of targets) {
      for (const strat of ["letterbox", "stretch"] as const) {
        const t = computeResizeTransform(src, dst, strat);
        for (let i = 0; i < 25; i++) {
          const x = rand() * src.width * 0.8;
          const y = rand() * src.height * 0.8;
          const w = rand() * (src.width - x);
          const h = rand() * (src.height - y);
          const original: BBox = [x, y, w, h];
          const processed = forwardMapBBox(original, t);
          const recovered = inverseMapBBox(processed, t);
          approxBBox(recovered, original, 1e-4);
        }
      }
    }
  }
});

test("crop transform maps processed-space boxes back by adding the crop origin", () => {
  const src: Size = { width: 1920, height: 1080 };
  const crop: BBox = [500, 300, 400, 200]; // ROI cut out of the screenshot
  const t = computeCropTransform(src, crop);
  // A detection at (10,10) within the crop is at (510,310) on the full screen.
  approxBBox(inverseMapBBox([10, 10, 50, 50], t), [510, 310, 50, 50]);
  assert.equal(t.processed.width, 400);
  assert.equal(t.processed.height, 200);
});

test("a magnified crop still round-trips to the same screen pixels", () => {
  // The face-ROI pass may render a crop larger than 1:1. `scale` must therefore
  // appear in BOTH the scale and the offset, or every recovered box lands short of
  // the crop origin by a factor of `scale`.
  const src: Size = { width: 1920, height: 1080 };
  const crop: BBox = [852, 276, 186, 198];
  for (const s of [1, 2, 4, 0.5]) {
    const t = computeCropTransform(src, crop, s);
    assert.equal(t.scaleX, s);
    assert.equal(t.offsetX, -852 * s);
    assert.equal(t.processed.width, 186 * s);
    assert.equal(t.processed.height, 198 * s);
    // A face 24 px into the crop is at 876 on screen regardless of magnification.
    approxBBox(inverseMapBBox([24 * s, 24 * s, 138 * s, 150 * s], t), [
      876, 300, 138, 150,
    ]);
  }
});

test("a non-finite or non-positive crop scale falls back to 1", () => {
  // A scale of 0 would make the inverse divide by zero and emit Infinity boxes,
  // which clampToFrame now refuses to launder — but the transform should never be
  // uninvertible in the first place.
  const src: Size = { width: 100, height: 100 };
  const crop: BBox = [10, 20, 30, 40];
  for (const bad of [0, -3, Number.NaN, Number.POSITIVE_INFINITY]) {
    const t = computeCropTransform(src, crop, bad);
    assert.equal(t.scaleX, 1, `scale ${bad}`);
    assert.equal(t.scaleY, 1);
    assert.equal(t.offsetX, -10);
    assert.deepEqual(t.processed, { width: 30, height: 40 });
    approxBBox(inverseMapBBox([0, 0, 5, 5], t), [10, 20, 5, 5]);
  }
});

test("inverseMapPoint recovers a padded point", () => {
  const src: Size = { width: 1920, height: 1080 };
  const dst: Size = { width: 640, height: 640 };
  const t = computeResizeTransform(src, dst, "letterbox");
  // origin (0,0) of original maps to (0, offsetY) in processed; invert it back.
  const [ox, oy] = inverseMapPoint(t.offsetX, t.offsetY, t);
  assert.ok(Math.abs(ox) < 1e-9 && Math.abs(oy) < 1e-9);
});

test("computeResizeTransform rejects non-positive sizes", () => {
  assert.throws(() => computeResizeTransform({ width: 0, height: 10 }, { width: 5, height: 5 }));
  assert.throws(() => computeResizeTransform({ width: 10, height: 10 }, { width: 0, height: 5 }));
});

test("sourceFrame reflects the original size", () => {
  const t = computeResizeTransform({ width: 800, height: 600 }, { width: 400, height: 400 });
  assert.deepEqual(sourceFrame(t), { width: 800, height: 600 });
});
