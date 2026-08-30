/**
 * Browser bundle entry for the Role 4 verification tools (dev/evidence tooling —
 * NOT part of the shipped package).
 *
 * esbuild bundles THIS file (see benchmarks/build-browser.mjs) into
 * benchmarks/dist/vision-browser.js. It re-exports:
 *   - the REAL production public API (src/index.ts) — the tools call
 *     createDefaultPipeline / VisionPipeline.perceive / createMediaPipeFaceDetector
 *     directly; no inference/OCR/face/ROI/scoring logic is reimplemented here;
 *   - the pure verification helpers (verify-core.ts);
 *   - the pure benchmark stats (bench-core.ts) so in-browser timing uses the
 *     exact same math as the Node runner.
 *
 * The three heavy deps (@huggingface/transformers, tesseract.js,
 * @mediapipe/tasks-vision) are marked external at build time and resolved by the
 * HTML import map → CDN, mirroring the existing browser-bench.html. There are no
 * `node:` imports in this graph, and the build fails if one appears.
 */

export * from "../../src/index.js";
export * as verify from "./verify-core.js";
export * as bench from "../bench-core.js";
