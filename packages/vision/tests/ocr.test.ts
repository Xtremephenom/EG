import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ocrToDetections,
  recognizeText,
  sortLinesReadingOrder,
  type OcrRawResult,
  type OcrLine,
} from "../src/ocr.js";
import { tesseractDataToRaw } from "../src/ocr-tesseract.js";
import { computeResizeTransform } from "../src/preprocessing.js";

const line = (
  text: string,
  confidence: number,
  bbox: [number, number, number, number],
  words: OcrLine["words"] = []
): OcrLine => ({ text, confidence, bbox, words });

test("ocrToDetections emits a text detection satisfying the OCR contract", () => {
  const raw: OcrRawResult = {
    lines: [
      line("hello world", 0.92, [10, 10, 120, 20], [
        { text: "hello", confidence: 0.95, bbox: [10, 10, 45, 20] },
        { text: "world", confidence: 0.9, bbox: [65, 10, 65, 20] },
      ]),
    ],
  };
  const [d] = ocrToDetections(raw);
  assert.equal(d.type, "text");
  assert.equal(d.source, "ocr");
  assert.equal(d.text, "hello world");
  assert.equal(d.spans?.length, 2);
  // spans reconstruct text in reading order
  assert.equal(d.spans?.map((s) => s.text).join(" "), d.text);
});

test("text is reconstructed from spans (overrides an inconsistent line.text)", () => {
  const raw: OcrRawResult = {
    lines: [
      line("GARBAGE", 0.9, [0, 0, 100, 20], [
        { text: "foo", confidence: 0.9, bbox: [0, 0, 40, 20] },
        { text: "bar", confidence: 0.9, bbox: [50, 0, 40, 20] },
      ]),
    ],
  };
  const [d] = ocrToDetections(raw);
  assert.equal(d.text, "foo bar");
});

test("line confidence filtering", () => {
  const raw: OcrRawResult = {
    lines: [line("keep", 0.8, [0, 0, 40, 10]), line("drop", 0.2, [0, 20, 40, 10])],
  };
  const out = ocrToDetections(raw, { minConfidence: 0.5 });
  assert.equal(out.length, 1);
  assert.equal(out[0].text, "keep");
});

test("word confidence filtering removes low-confidence spans", () => {
  const raw: OcrRawResult = {
    lines: [
      line("a b", 0.9, [0, 0, 100, 10], [
        { text: "a", confidence: 0.9, bbox: [0, 0, 10, 10] },
        { text: "b", confidence: 0.1, bbox: [20, 0, 10, 10] },
      ]),
    ],
  };
  const [d] = ocrToDetections(raw, { minWordConfidence: 0.5 });
  assert.equal(d.spans?.length, 1);
  assert.equal(d.text, "a"); // text reconstructed from surviving spans
});

test("empty/whitespace lines are dropped by default", () => {
  const raw: OcrRawResult = { lines: [line("   ", 0.9, [0, 0, 40, 10])] };
  assert.equal(ocrToDetections(raw).length, 0);
});

test("line with no words falls back to line.text and omits spans", () => {
  const raw: OcrRawResult = { lines: [line("solo line", 0.7, [5, 5, 90, 12])] };
  const [d] = ocrToDetections(raw);
  assert.equal(d.text, "solo line");
  assert.equal(d.spans, undefined);
});

test("transform maps OCR boxes back to original screen pixels", () => {
  const t = computeResizeTransform(
    { width: 1280, height: 720 },
    { width: 640, height: 360 },
    "stretch"
  );
  const raw: OcrRawResult = {
    lines: [
      line("x", 0.9, [100, 100, 50, 10], [
        { text: "x", confidence: 0.9, bbox: [100, 100, 50, 10] },
      ]),
    ],
  };
  const [d] = ocrToDetections(raw, { transform: t });
  // scale 0.5 both axes -> boxes double back to source space
  assert.deepEqual(d.bbox, [200, 200, 100, 20]);
  assert.ok(d.bbox[0] + d.bbox[2] <= 1280 && d.bbox[1] + d.bbox[3] <= 720);
});

test("boxes outside the frame are clamped/dropped", () => {
  const raw: OcrRawResult = {
    lines: [line("off", 0.9, [5000, 5000, 100, 20])],
  };
  const out = ocrToDetections(raw, { clampFrame: { width: 1280, height: 720 } });
  assert.equal(out.length, 0);
});

test("sortLinesReadingOrder orders top-to-bottom then left-to-right", () => {
  const lines: OcrLine[] = [
    line("C", 0.9, [10, 200, 20, 15]),
    line("A", 0.9, [10, 10, 20, 15]),
    line("B", 0.9, [200, 12, 20, 15]), // same row as A, further right
  ];
  const sorted = sortLinesReadingOrder(lines).map((l) => l.text);
  assert.deepEqual(sorted, ["A", "B", "C"]);
});

test("sortReadingOrder option reorders detections", () => {
  const raw: OcrRawResult = {
    lines: [line("second", 0.9, [0, 100, 50, 12]), line("first", 0.9, [0, 0, 50, 12])],
  };
  const out = ocrToDetections(raw, { sortReadingOrder: true });
  assert.deepEqual(out.map((d) => d.text), ["first", "second"]);
});

test("recognizeText wires a recognizer through ocrToDetections", async () => {
  const recognizer = async () => ({
    lines: [line("scanned", 0.88, [1, 1, 70, 12])],
  });
  const out = await recognizeText(recognizer, "img.png");
  assert.equal(out[0].text, "scanned");
  assert.equal(out[0].type, "text");
});

// --- tesseract.js shape mapping (no worker / network) ---

test("tesseractDataToRaw maps flat data.lines with /100 confidence", () => {
  const data = {
    lines: [
      {
        text: "Total",
        confidence: 96,
        bbox: { x0: 10, y0: 20, x1: 80, y1: 40 },
        words: [
          { text: "Total", confidence: 96, bbox: { x0: 10, y0: 20, x1: 80, y1: 40 } },
        ],
      },
    ],
  };
  const raw = tesseractDataToRaw(data);
  assert.equal(raw.lines.length, 1);
  assert.ok(Math.abs(raw.lines[0].confidence - 0.96) < 1e-9);
  assert.deepEqual(raw.lines[0].bbox, [10, 20, 70, 20]);
  assert.equal(raw.lines[0].words[0].text, "Total");
});

test("tesseractDataToRaw maps nested blocks->paragraphs->lines", () => {
  const data = {
    blocks: [
      {
        paragraphs: [
          {
            lines: [
              {
                text: "Nested",
                confidence: 80,
                bbox: { x0: 0, y0: 0, x1: 50, y1: 10 },
                words: [],
              },
            ],
          },
        ],
      },
    ],
  };
  const raw = tesseractDataToRaw(data);
  assert.equal(raw.lines.length, 1);
  assert.equal(raw.lines[0].text, "Nested");
});

test("tesseractDataToRaw skips lines with invalid bbox", () => {
  const data = {
    lines: [{ text: "bad", confidence: 90, bbox: { x0: NaN, y0: 0, x1: 5, y1: 5 } }],
  };
  assert.equal(tesseractDataToRaw(data).lines.length, 0);
});
