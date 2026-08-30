/**
 * Dependency-free SVG scatter/line plotter for benchmark curves.
 *
 * Role 4 spec: "sweep model sizes and resolutions, plot accuracy against
 * latency and resource use, and present the curve. That plot is one of the
 * strongest slides." This builds that plot as a self-contained SVG string — no
 * charting library, no browser — so it is generated in CI/Node and is directly
 * unit-testable (feed points -> assert on the emitted SVG).
 *
 * Pure: no I/O. sweep.ts feeds it the measured points and writes the string to
 * disk.
 */

export interface SeriesPoint {
  x: number;
  y: number;
  /** Optional label drawn next to the point (e.g. the resolution). */
  label?: string;
}

export interface Series {
  name: string;
  /** Any valid SVG color. */
  color: string;
  points: SeriesPoint[];
}

export interface PlotOptions {
  width?: number;
  height?: number;
  padding?: number;
  title?: string;
  xLabel?: string;
  yLabel?: string;
  xMin?: number;
  xMax?: number;
  yMin?: number;
  yMax?: number;
  /** Connect each series' points (sorted by x) with a polyline. Default true. */
  connect?: boolean;
  /** Number of axis ticks per axis. Default 5. */
  ticks?: number;
}

/** Linear map from [d0,d1] domain to [r0,r1] range. Safe when d0===d1. */
export function linScale(
  d0: number,
  d1: number,
  r0: number,
  r1: number
): (v: number) => number {
  const span = d1 - d0;
  if (span === 0) return () => (r0 + r1) / 2;
  return (v: number) => r0 + ((v - d0) / span) * (r1 - r0);
}

function round(n: number, dp = 2): number {
  const f = 10 ** dp;
  return Math.round(n * f) / f;
}

function esc(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function extent(
  series: Series[],
  axis: "x" | "y"
): [number, number] {
  const vals: number[] = [];
  for (const s of series) for (const p of s.points) vals.push(p[axis]);
  if (vals.length === 0) return [0, 1];
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (lo === hi) {
    // Pad a degenerate range so points are visible.
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1;
    lo -= pad;
    hi += pad;
  }
  return [lo, hi];
}

function tickValues(lo: number, hi: number, n: number): number[] {
  if (n <= 1) return [lo, hi];
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(lo + ((hi - lo) * i) / (n - 1));
  return out;
}

/**
 * Build a scatter (optionally line-connected) plot as an SVG document string.
 * Multiple series overlay on shared axes; a legend lists the series names.
 */
export function buildScatterSVG(series: Series[], options: PlotOptions = {}): string {
  const W = options.width ?? 720;
  const H = options.height ?? 460;
  const pad = options.padding ?? 64;
  const connect = options.connect ?? true;
  const nTicks = options.ticks ?? 5;

  const [xLo, xHi] = [
    options.xMin ?? extent(series, "x")[0],
    options.xMax ?? extent(series, "x")[1],
  ];
  const [yLo, yHi] = [
    options.yMin ?? extent(series, "y")[0],
    options.yMax ?? extent(series, "y")[1],
  ];

  const sx = linScale(xLo, xHi, pad, W - pad);
  const sy = linScale(yLo, yHi, H - pad, pad); // inverted: y grows downward

  const parts: string[] = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Arial, Helvetica, sans-serif">`
  );
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);

  if (options.title) {
    parts.push(
      `<text x="${W / 2}" y="28" text-anchor="middle" font-size="18" font-weight="bold" fill="#111111">${esc(options.title)}</text>`
    );
  }

  // Plot frame.
  parts.push(
    `<rect x="${pad}" y="${pad}" width="${W - 2 * pad}" height="${H - 2 * pad}" fill="#fafafa" stroke="#cccccc"/>`
  );

  // Gridlines + tick labels.
  for (const tx of tickValues(xLo, xHi, nTicks)) {
    const px = round(sx(tx));
    parts.push(
      `<line x1="${px}" y1="${pad}" x2="${px}" y2="${H - pad}" stroke="#eeeeee"/>`
    );
    parts.push(
      `<text x="${px}" y="${H - pad + 18}" text-anchor="middle" font-size="11" fill="#444444">${round(tx)}</text>`
    );
  }
  for (const ty of tickValues(yLo, yHi, nTicks)) {
    const py = round(sy(ty));
    parts.push(
      `<line x1="${pad}" y1="${py}" x2="${W - pad}" y2="${py}" stroke="#eeeeee"/>`
    );
    parts.push(
      `<text x="${pad - 8}" y="${py + 4}" text-anchor="end" font-size="11" fill="#444444">${round(ty)}</text>`
    );
  }

  // Axis labels.
  if (options.xLabel) {
    parts.push(
      `<text x="${W / 2}" y="${H - 14}" text-anchor="middle" font-size="13" fill="#222222">${esc(options.xLabel)}</text>`
    );
  }
  if (options.yLabel) {
    parts.push(
      `<text x="18" y="${H / 2}" text-anchor="middle" font-size="13" fill="#222222" transform="rotate(-90 18 ${H / 2})">${esc(options.yLabel)}</text>`
    );
  }

  // Series.
  series.forEach((s, si) => {
    const pts = [...s.points].sort((a, b) => a.x - b.x);
    if (connect && pts.length > 1) {
      const d = pts.map((p) => `${round(sx(p.x))},${round(sy(p.y))}`).join(" ");
      parts.push(
        `<polyline points="${d}" fill="none" stroke="${s.color}" stroke-width="2"/>`
      );
    }
    for (const p of s.points) {
      const px = round(sx(p.x));
      const py = round(sy(p.y));
      parts.push(`<circle cx="${px}" cy="${py}" r="4" fill="${s.color}"/>`);
      if (p.label) {
        parts.push(
          `<text x="${px + 7}" y="${py - 7}" font-size="10" fill="#333333">${esc(p.label)}</text>`
        );
      }
    }
    // Legend entry.
    const ly = pad + 16 + si * 18;
    parts.push(
      `<rect x="${W - pad - 140}" y="${ly - 10}" width="12" height="12" fill="${s.color}"/>`
    );
    parts.push(
      `<text x="${W - pad - 124}" y="${ly}" font-size="12" fill="#222222">${esc(s.name)}</text>`
    );
  });

  parts.push(`</svg>`);
  return parts.join("\n");
}
