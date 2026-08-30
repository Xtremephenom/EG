import { test } from "node:test";
import assert from "node:assert/strict";
import { buildScatterSVG, linScale, type Series } from "../benchmarks/plot.js";

test("linScale maps domain endpoints to range endpoints", () => {
  const s = linScale(0, 10, 0, 100);
  assert.equal(s(0), 0);
  assert.equal(s(10), 100);
  assert.equal(s(5), 50);
});

test("linScale is safe on a degenerate (zero-width) domain", () => {
  const s = linScale(5, 5, 0, 100);
  assert.equal(s(5), 50); // midpoint, no NaN/Infinity
  assert.ok(Number.isFinite(s(999)));
});

const SERIES: Series[] = [
  {
    name: "accuracy vs latency",
    color: "#2563eb",
    points: [
      { x: 100, y: 0.6, label: "0.5x" },
      { x: 220, y: 0.95, label: "1.0x" },
      { x: 400, y: 0.96, label: "1.5x" },
    ],
  },
];

test("buildScatterSVG emits a well-formed SVG with title and axis labels", () => {
  const svg = buildScatterSVG(SERIES, {
    title: "Metric 1 vs latency",
    xLabel: "latency (ms)",
    yLabel: "metric 1",
  });
  assert.match(svg, /^<svg[\s\S]*<\/svg>$/);
  assert.match(svg, /Metric 1 vs latency/);
  assert.match(svg, /latency \(ms\)/);
  assert.match(svg, /metric 1/);
});

test("buildScatterSVG draws one circle per point and labels them", () => {
  const svg = buildScatterSVG(SERIES);
  const circles = svg.match(/<circle /g) ?? [];
  assert.equal(circles.length, 3);
  assert.match(svg, />0\.5x</);
  assert.match(svg, />1\.0x</);
});

test("buildScatterSVG connects multi-point series with a polyline", () => {
  const withLine = buildScatterSVG(SERIES, { connect: true });
  assert.match(withLine, /<polyline /);
  const noLine = buildScatterSVG(SERIES, { connect: false });
  assert.doesNotMatch(noLine, /<polyline /);
});

test("buildScatterSVG lists each series in the legend", () => {
  const svg = buildScatterSVG([
    { name: "series A", color: "#111", points: [{ x: 1, y: 1 }] },
    { name: "series B", color: "#222", points: [{ x: 2, y: 2 }] },
  ]);
  assert.match(svg, /series A/);
  assert.match(svg, /series B/);
});

test("buildScatterSVG escapes markup in labels/titles", () => {
  const svg = buildScatterSVG([{ name: "a<b", color: "#000", points: [{ x: 1, y: 1, label: "x&y" }] }], {
    title: "t<i>",
  });
  assert.match(svg, /a&lt;b/);
  assert.match(svg, /x&amp;y/);
  assert.match(svg, /t&lt;i&gt;/);
  assert.doesNotMatch(svg, /a<b/);
});

test("buildScatterSVG handles an empty series without throwing", () => {
  const svg = buildScatterSVG([{ name: "empty", color: "#000", points: [] }]);
  assert.match(svg, /^<svg[\s\S]*<\/svg>$/);
  assert.equal((svg.match(/<circle /g) ?? []).length, 0);
});
