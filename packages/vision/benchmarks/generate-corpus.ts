/**
 * Synthetic browser-screen corpus generator (§25, §28).
 *
 * Produces non-PII, deterministic screenshots covering common browser layouts
 * (form, dashboard, table, text-heavy, cards, settings) plus a machine-readable
 * ground truth (expected text + approximate boxes). Rendered locally via sharp
 * (SVG -> PNG), no network, no real personal data.
 *
 *   npm run corpus:gen   # writes benchmarks/corpus/*.png + ground-truth.json
 *
 * The corpus is the evaluation substrate for OCR / visual-context accuracy
 * (see ocr-eval.ts). Ground-truth text is intentionally synthetic ("example.com",
 * fake totals) so logs and fixtures never contain real PII.
 */

import sharp from "sharp";
import { writeFileSync, mkdirSync } from "node:fs";
import { resolve, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export interface TextEl {
  text: string;
  x: number;
  y: number; // baseline y
  size: number;
  weight?: "normal" | "bold";
  fill?: string;
}
export interface RectEl {
  x: number;
  y: number;
  w: number;
  h: number;
  fill: string;
  stroke?: string;
}
export interface PageSpec {
  name: string;
  width: number;
  height: number;
  bg: string;
  rects: RectEl[];
  texts: TextEl[];
}

export interface GroundTruthText {
  text: string;
  /** Approximate [x, y, width, height] in device pixels (baseline-adjusted). */
  bbox: [number, number, number, number];
}
export interface GroundTruth {
  image: string;
  size: [number, number];
  texts: GroundTruthText[];
}

const FONT = "Arial, Helvetica, sans-serif";

function esc(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

export function buildSvg(spec: PageSpec): string {
  const parts: string[] = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${spec.width}" height="${spec.height}">`
  );
  parts.push(`<rect width="${spec.width}" height="${spec.height}" fill="${spec.bg}"/>`);
  for (const r of spec.rects) {
    const stroke = r.stroke ? ` stroke="${r.stroke}" stroke-width="1"` : "";
    parts.push(`<rect x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" fill="${r.fill}"${stroke} rx="4"/>`);
  }
  for (const t of spec.texts) {
    const weight = t.weight === "bold" ? ' font-weight="bold"' : "";
    parts.push(
      `<text x="${t.x}" y="${t.y}" font-family="${FONT}" font-size="${t.size}"${weight} fill="${t.fill ?? "#111111"}">${esc(t.text)}</text>`
    );
  }
  parts.push(`</svg>`);
  return parts.join("");
}

export async function renderPage(spec: PageSpec): Promise<Buffer> {
  return sharp(Buffer.from(buildSvg(spec))).png().toBuffer();
}

/** Approximate ground-truth boxes from element geometry + font metrics. */
export function groundTruthFor(spec: PageSpec): GroundTruth {
  const texts: GroundTruthText[] = spec.texts.map((t) => {
    const width = Math.round(t.text.length * t.size * 0.55);
    const height = Math.round(t.size * 1.2);
    const top = Math.round(t.y - t.size); // baseline -> top
    return { text: t.text, bbox: [t.x, top, width, height] };
  });
  return { image: `${spec.name}.png`, size: [spec.width, spec.height], texts };
}

// --- Page templates (synthetic, non-PII) ---------------------------------

const label = (text: string, x: number, y: number, size = 20): TextEl => ({
  text,
  x,
  y,
  size,
});
const bold = (text: string, x: number, y: number, size = 28): TextEl => ({
  text,
  x,
  y,
  size,
  weight: "bold",
});

export const CORPUS: PageSpec[] = [
  {
    name: "login-form",
    width: 800,
    height: 600,
    bg: "#ffffff",
    rects: [
      { x: 250, y: 120, w: 300, h: 44, fill: "#f2f2f2", stroke: "#cccccc" },
      { x: 250, y: 220, w: 300, h: 44, fill: "#f2f2f2", stroke: "#cccccc" },
      { x: 250, y: 300, w: 300, h: 48, fill: "#2563eb" },
    ],
    texts: [
      bold("Sign in to your account", 250, 80),
      label("Username", 250, 110, 18),
      label("example user", 262, 150),
      label("Password", 250, 210, 18),
      label("Remember me", 250, 400, 18),
      { text: "Log in", x: 360, y: 330, size: 22, fill: "#ffffff", weight: "bold" },
    ],
  },
  {
    name: "dashboard",
    width: 960,
    height: 600,
    bg: "#ffffff",
    rects: [
      { x: 40, y: 100, w: 260, h: 120, fill: "#eef2ff" },
      { x: 340, y: 100, w: 260, h: 120, fill: "#ecfdf5" },
      { x: 640, y: 100, w: 260, h: 120, fill: "#fef2f2" },
    ],
    texts: [
      bold("Analytics Dashboard", 40, 60),
      label("Revenue", 60, 140, 20),
      bold("12,400", 60, 190, 32),
      label("Active Users", 360, 140, 20),
      bold("1,240", 360, 190, 32),
      label("Sessions", 660, 140, 20),
      bold("8,910", 660, 190, 32),
      label("Export report", 40, 320),
    ],
  },
  {
    name: "invoice-table",
    width: 800,
    height: 600,
    bg: "#ffffff",
    rects: [{ x: 40, y: 120, w: 720, h: 40, fill: "#f3f4f6" }],
    texts: [
      bold("Invoice 1042", 40, 70),
      label("Item", 60, 148, 20),
      label("Quantity", 360, 148, 20),
      label("Price", 620, 148, 20),
      label("Widget", 60, 210),
      label("3", 400, 210),
      label("19.99", 620, 210),
      label("Gadget", 60, 260),
      label("1", 400, 260),
      label("49.00", 620, 260),
      bold("Total", 60, 340),
      bold("108.97", 620, 340),
    ],
  },
  {
    name: "article",
    width: 760,
    height: 620,
    bg: "#ffffff",
    rects: [],
    texts: [
      bold("The Quick Brown Fox", 40, 70),
      label("Lorem ipsum dolor sit amet consectetur", 40, 140, 22),
      label("adipiscing elit sed do eiusmod tempor", 40, 180, 22),
      label("incididunt ut labore et dolore magna", 40, 220, 22),
      label("Ut enim ad minim veniam quis nostrud", 40, 300, 22),
      label("exercitation ullamco laboris nisi ut", 40, 340, 22),
    ],
  },
  {
    name: "card-grid",
    width: 900,
    height: 520,
    bg: "#ffffff",
    rects: [
      { x: 40, y: 100, w: 240, h: 300, fill: "#f9fafb", stroke: "#e5e7eb" },
      { x: 330, y: 100, w: 240, h: 300, fill: "#f9fafb", stroke: "#e5e7eb" },
      { x: 620, y: 100, w: 240, h: 300, fill: "#f9fafb", stroke: "#e5e7eb" },
    ],
    texts: [
      bold("Featured Products", 40, 60),
      label("Product Alpha", 60, 340, 22),
      label("29.00", 60, 375, 20),
      label("Product Beta", 350, 340, 22),
      label("39.00", 350, 375, 20),
      label("Product Gamma", 640, 340, 22),
      label("59.00", 640, 375, 20),
    ],
  },
  {
    name: "settings",
    width: 780,
    height: 560,
    bg: "#ffffff",
    rects: [
      { x: 500, y: 110, w: 200, h: 40, fill: "#f2f2f2", stroke: "#cccccc" },
      { x: 500, y: 190, w: 200, h: 40, fill: "#f2f2f2", stroke: "#cccccc" },
      { x: 40, y: 300, w: 160, h: 48, fill: "#16a34a" },
    ],
    texts: [
      bold("Settings", 40, 70),
      label("Notifications", 40, 140, 22),
      label("Enabled", 512, 138, 20),
      label("Language", 40, 220, 22),
      label("English", 512, 218, 20),
      { text: "Save changes", x: 58, y: 330, size: 20, fill: "#ffffff", weight: "bold" },
    ],
  },
];

async function main() {
  const here = dirname(fileURLToPath(import.meta.url));
  const outDir = resolve(here, "corpus");
  mkdirSync(outDir, { recursive: true });

  const groundTruth: GroundTruth[] = [];
  for (const spec of CORPUS) {
    const png = await renderPage(spec);
    writeFileSync(join(outDir, `${spec.name}.png`), png);
    groundTruth.push(groundTruthFor(spec));
    console.log(`[corpus] wrote ${spec.name}.png (${spec.width}x${spec.height})`);
  }
  writeFileSync(
    join(outDir, "ground-truth.json"),
    JSON.stringify(groundTruth, null, 2)
  );
  console.log(`[corpus] wrote ground-truth.json (${groundTruth.length} pages)`);
}

// Run only when invoked directly (not when imported by tests).
if (process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1])) {
  main().catch((err) => {
    console.error("[corpus] FAILED:", err instanceof Error ? err.message : err);
    process.exitCode = 1;
  });
}
