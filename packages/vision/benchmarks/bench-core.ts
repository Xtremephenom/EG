/**
 * Benchmark core: pure statistics + report shaping, shared by the Node and
 * browser benchmark runners. Kept dependency-free and deterministic so it is
 * unit-tested directly (feed known timings -> known stats).
 *
 * Report schema follows §24 of the Role 4 spec: model / dtype / backend /
 * runtime / resolution / load time / first-inference / warm stats / memory /
 * detection counts. Output is machine-readable JSON, not just console logs.
 */

export type Runtime = "node" | "chrome" | "firefox" | "safari" | "edge" | "unknown";

export interface TimingStats {
  count: number;
  averageMs: number;
  medianMs: number;
  minMs: number;
  maxMs: number;
  p95Ms: number;
  stdDevMs: number;
}

export interface MemoryInfo {
  usedMB?: number;
  totalMB?: number;
  limitMB?: number;
}

/**
 * Resource sample matching the shared SceneContext meta.resourceSample shape,
 * extended with peak heap / rss. Populated by the Node runner (see
 * resource.ts); the browser harness fills gpuMemMB per browser.
 */
export interface ResourceSample {
  heapMB: number;
  peakHeapMB?: number;
  rssMB?: number;
  cpuPercent: number;
  gpuMemMB: number | null;
}

export interface BenchMeta {
  model: string;
  modelRevision?: string;
  dtype: string;
  backend: string;
  runtime: Runtime;
  /** [width, height] of the benchmark image in device pixels. */
  resolution: [number, number];
  notes?: string;
  /** ISO timestamp; pass it in (scripts can't call Date in some sandboxes). */
  timestamp?: string;
}

/**
 * The single highest-confidence detection observed during a benchmark run.
 *
 * Recorded so that prose which says "on this fixture the detector finds X" names
 * an artifact a reader can open instead of a number someone typed once. That
 * matters: the previous fixture's detection was quoted by hand in
 * docs/vision/model-selection.md and silently became false when the image was
 * replaced.
 *
 * `bbox` is only filled in for the committed default fixture. A box on an
 * arbitrary input is a claim about what is in that input, and if the operator
 * points IMAGE= at a real photograph then a persisted person box is a claim
 * about a real person's position in it - which this package never writes to
 * disk. `bboxOmitted` records why it is absent so the gap reads as a policy
 * rather than a bug.
 */
export interface TopDetection {
  /** Post-label-map detection type (e.g. "sensitive_candidate"), not a raw COCO label. */
  type: string;
  confidence: number;
  /** [x, y, w, h] device pixels. Default fixture only. */
  bbox?: [number, number, number, number];
  bboxOmitted?: string;
}

export interface BenchReport extends BenchMeta {
  modelLoadMs: number;
  firstInferenceMs: number;
  warm: TimingStats;
  detectionCountAvg?: number;
  confidence?: { mean: number; min: number; max: number };
  topDetection?: TopDetection;
  memory?: MemoryInfo;
  resource?: ResourceSample;
  modelSizeBytes?: number;
  modelSizeMB?: number;
}

/** Compute summary statistics for a list of timings (ms). */
export function summarizeTimings(times: number[]): TimingStats {
  const clean = times.filter((t) => Number.isFinite(t));
  const n = clean.length;
  if (n === 0) {
    return {
      count: 0,
      averageMs: 0,
      medianMs: 0,
      minMs: 0,
      maxMs: 0,
      p95Ms: 0,
      stdDevMs: 0,
    };
  }
  const sorted = [...clean].sort((a, b) => a - b);
  const sum = sorted.reduce((s, v) => s + v, 0);
  const average = sum / n;
  const median =
    n % 2 === 1
      ? sorted[(n - 1) / 2]
      : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const variance =
    sorted.reduce((s, v) => s + (v - average) ** 2, 0) / n;
  const p95Index = Math.min(n - 1, Math.ceil(0.95 * n) - 1);
  return {
    count: n,
    averageMs: round2(average),
    medianMs: round2(median),
    minMs: round2(sorted[0]),
    maxMs: round2(sorted[n - 1]),
    p95Ms: round2(sorted[p95Index]),
    stdDevMs: round2(Math.sqrt(variance)),
  };
}

/** Mean/min/max of confidence values, for detection-quality context. */
export function summarizeConfidence(values: number[]):
  | { mean: number; min: number; max: number }
  | undefined {
  const clean = values.filter((v) => Number.isFinite(v));
  if (clean.length === 0) return undefined;
  const sum = clean.reduce((s, v) => s + v, 0);
  // 4dp, not 2dp: these are 0..1 scores, and at 2dp a real 0.9969 publishes as
  // a flat "1", which reads as certainty the model never claimed.
  return {
    mean: round4(sum / clean.length),
    min: round4(Math.min(...clean)),
    max: round4(Math.max(...clean)),
  };
}

export interface BuildReportArgs extends BenchMeta {
  modelLoadMs: number;
  firstInferenceMs: number;
  warmTimes: number[];
  detectionCounts?: number[];
  confidences?: number[];
  topDetection?: TopDetection;
  memory?: MemoryInfo;
  resource?: ResourceSample;
  modelSizeBytes?: number;
}

/** Assemble a full structured report from raw measurements. */
export function buildReport(args: BuildReportArgs): BenchReport {
  const warm = summarizeTimings(args.warmTimes);
  const detAvg =
    args.detectionCounts && args.detectionCounts.length
      ? round2(
          args.detectionCounts.reduce((s, v) => s + v, 0) /
            args.detectionCounts.length
        )
      : undefined;
  const confSummary = args.confidences
    ? summarizeConfidence(args.confidences)
    : undefined;

  const report: BenchReport = {
    model: args.model,
    modelRevision: args.modelRevision,
    dtype: args.dtype,
    backend: args.backend,
    runtime: args.runtime,
    resolution: args.resolution,
    notes: args.notes,
    timestamp: args.timestamp,
    modelLoadMs: round2(args.modelLoadMs),
    firstInferenceMs: round2(args.firstInferenceMs),
    warm,
    detectionCountAvg: detAvg,
    memory: args.memory,
    resource: args.resource,
    modelSizeBytes: args.modelSizeBytes,
    modelSizeMB:
      args.modelSizeBytes != null
        ? Math.round((args.modelSizeBytes / (1024 * 1024)) * 10) / 10
        : undefined,
  };
  if (confSummary) {
    report.confidence = confSummary;
  }
  if (args.topDetection) {
    report.topDetection = args.topDetection;
  }
  return report;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}

/**
 * Time an async operation `runs` times after `warmup` untimed runs. Returns the
 * warmup (first) time plus the array of warm times. Generic over the runtime's
 * clock (pass performance.now).
 */
export async function timeRuns(
  fn: () => Promise<unknown>,
  opts: { warmup?: number; runs?: number; now: () => number }
): Promise<{ firstMs: number; warmTimes: number[] }> {
  const warmup = opts.warmup ?? 1;
  const runs = opts.runs ?? 5;
  let firstMs = 0;
  for (let i = 0; i < Math.max(warmup, 1); i++) {
    const s = opts.now();
    await fn();
    const e = opts.now();
    if (i === 0) firstMs = e - s;
  }
  const warmTimes: number[] = [];
  for (let i = 0; i < runs; i++) {
    const s = opts.now();
    await fn();
    warmTimes.push(opts.now() - s);
  }
  return { firstMs, warmTimes };
}
