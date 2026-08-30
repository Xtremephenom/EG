/**
 * Face-detection integration test (opt-in, real model, user-provided image).
 *
 * Role 4 owns "candidate sensitive-region detection, especially faces". The
 * region-derivation LOGIC is fully covered by deterministic unit tests
 * (face-detection.test.ts). THIS test exercises the real object model
 * (transformers.js DETR) feeding createPersonProxyFaceDetector, to prove the
 * Node-verifiable reference path works end-to-end on a genuine photo.
 *
 * Privacy (§28): the repo ships NO photos of real people. A real photo is PII,
 * so this test does not commit or download one. Point it at a LOCAL image with
 * people and run explicitly:
 *
 *   FACE_TEST_IMAGE=/path/to/people.jpg npm run test:integration
 *
 * It self-skips (never fails) when FACE_TEST_IMAGE is unset, when the model /
 * deps / first-run network are unavailable, or when the image contains no
 * detectable people — so it is safe in offline CI and for anyone without a
 * suitable image. Precise browser face detection (MediaPipe/BlazeFace, WebGPU)
 * is separate and lives in the manual-verification checklist.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { createTransformersDetector } from "../src/vision-engine.js";
import { createPersonProxyFaceDetector, faceBoxesToDetections } from "../src/face-detection.js";
import { isValidBBox, isWithinFrame, cornersToBBox, type Frame } from "../src/geometry.js";
import type { RawVisionDetection } from "../src/vision-adapter.js";

const TIMEOUT_MS = 300_000;

test(
  "real DETR person detection feeds the person-proxy face detector (opt-in)",
  { timeout: TIMEOUT_MS },
  async (t) => {
    const imagePath = process.env.FACE_TEST_IMAGE;
    if (!imagePath) {
      t.skip(
        "set FACE_TEST_IMAGE=/path/to/a/photo-with-people.jpg to run (no PII shipped in-repo, §28)"
      );
      return;
    }

    // --- setup: real model + frame size. Skip, don't fail, if deps absent. ---
    let raw: RawVisionDetection[];
    let frame: Frame;
    try {
      const sharp = (await import("sharp")).default;
      const meta = await sharp(imagePath).metadata();
      frame = { width: meta.width ?? 0, height: meta.height ?? 0 };
      assert.ok(frame.width > 0 && frame.height > 0, "image has a valid size");

      const detector = await createTransformersDetector({
        model: "Xenova/detr-resnet-50",
        task: "object-detection",
        backend: "cpu",
        dtype: "fp32",
      });
      raw = await detector(imagePath);
    } catch (err) {
      t.skip(
        `model/deps unavailable (offline first run?): ${err instanceof Error ? err.message : String(err)}`
      );
      return;
    }

    const persons = raw.filter((d) => (d.label ?? "").toLowerCase() === "person" && d.score >= 0.5);
    if (persons.length === 0) {
      t.skip(`no people detected in ${imagePath} (try an image with clearer, larger people)`);
      return;
    }

    // Reuse the single inference: feed the cached raw detections to the proxy.
    const faceDetector = createPersonProxyFaceDetector(async () => raw);
    const rawFaces = await faceDetector(imagePath);
    const faces = faceBoxesToDetections(rawFaces, { clampFrame: frame });

    assert.ok(faces.length > 0, "at least one face region derived from a person");
    assert.equal(faces.length, persons.length, "one face region per qualifying person");

    // Precompute person boxes in [x,y,w,h] frame space for containment checks.
    const personBoxes = persons.map((p) =>
      cornersToBBox(p.box.xmin, p.box.ymin, p.box.xmax, p.box.ymax)
    );

    for (const f of faces) {
      assert.equal(f.type, "face", "type is face");
      assert.equal(f.source, "vision", "source is vision");
      assert.ok(isValidBBox(f.bbox), `bbox valid: ${JSON.stringify(f.bbox)}`);
      assert.ok(isWithinFrame(f.bbox, frame), `bbox within frame: ${JSON.stringify(f.bbox)}`);
      assert.ok(f.confidence >= 0 && f.confidence <= 1, "confidence in [0,1]");

      // The head region must sit inside some detected person box (top-center).
      const cx = f.bbox[0] + f.bbox[2] / 2;
      const topY = f.bbox[1];
      const inside = personBoxes.some(
        ([x, y, w, h]) => cx >= x && cx <= x + w && topY >= y && topY <= y + h
      );
      assert.ok(inside, "face region lies inside a detected person box");
    }

    // eslint-disable-next-line no-console
    console.log(
      `[face itest] ${persons.length} person(s) -> ${faces.length} face region(s) on ${imagePath}`
    );
  }
);
