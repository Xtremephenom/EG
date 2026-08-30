import { pipeline } from "@huggingface/transformers";
import { performance } from "node:perf_hooks";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

// Resolve the sample image relative to this script — no machine-specific paths.
const imagePath =
  process.env.IMAGE ??
  resolve(dirname(fileURLToPath(import.meta.url)), "..", "tests", "test-image.png");

console.log("Loading model...");

const detector = await pipeline(
  "object-detection",
  "Xenova/detr-resnet-50"
);

console.log("Model loaded.");

const start = performance.now();

const result = await detector(imagePath);

const end = performance.now();

console.log("\nInference result:");
console.dir(result, { depth: null });

console.log(`\nInference time: ${(end - start).toFixed(2)} ms`);