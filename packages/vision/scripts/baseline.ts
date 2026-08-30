import { pipeline } from "@huggingface/transformers";

const detector = await pipeline(
  "object-detection",
  "Xenova/detr-resnet-50"
);

console.log("Model loaded successfully.");

const result = await detector(
  "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/cats.jpg"
);

console.log("Inference result:");
console.log(result);