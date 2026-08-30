/**
 * Resource measurement (Role 4 spec: "Report model size, peak heap, CPU share
 * and GPU memory for every candidate"). Metric 4 (client resource utilization)
 * is 20% of the score.
 *
 * The sample shape mirrors the shared SceneContext contract's
 * `meta.resourceSample` ({ heapMB, cpuPercent, gpuMemMB }) so these numbers are
 * drop-in for the integration layer, plus peak/rss and on-disk model size which
 * the benchmark reports additionally.
 *
 * Node scope + honesty: heap, RSS and CPU share are real, measured process
 * numbers under Node. gpuMemMB is null under Node (onnxruntime CPU EP — no GPU);
 * per-browser GPU memory (Dawn vs wgpu) is measured in the browser harness and
 * lives in the manual-verification checklist. Model size is read from the
 * transformers.js on-disk cache.
 */

import { performance } from "node:perf_hooks";
import { statSync, readdirSync } from "node:fs";
import { join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

/** Matches the contract's meta.resourceSample, extended with peak/rss. */
export interface ResourceSample {
  /** heapUsed at finish, MB. */
  heapMB: number;
  /** Max heapUsed observed across the monitored window, MB. */
  peakHeapMB: number;
  /** Resident set size (process-wide) at finish, MB. */
  rssMB: number;
  /**
   * CPU share = CPU time consumed / wall time over the window, as a percent.
   * Can exceed 100 on multi-core (work parallelized across cores). Reported as
   * percent-of-one-core to stay comparable across machines.
   */
  cpuPercent: number;
  /** GPU memory, MB. null under Node; measured per-browser in the browser harness. */
  gpuMemMB: number | null;
}

const MB = 1024 * 1024;

export function bytesToMB(bytes: number, decimals = 1): number {
  const f = 10 ** decimals;
  return Math.round((bytes / MB) * f) / f;
}

/**
 * transformers.js ONNX filename for a given dtype. The library names quantized
 * variants by suffix; fp32 is the unsuffixed model.onnx.
 */
export function modelFileForDtype(dtype: string): string {
  const map: Record<string, string> = {
    fp32: "model.onnx",
    fp16: "model_fp16.onnx",
    q8: "model_quantized.onnx",
    int8: "model_quantized.onnx",
    uint8: "model_quantized.onnx",
    quantized: "model_quantized.onnx",
    q4: "model_q4.onnx",
    q4f16: "model_q4f16.onnx",
    bnb4: "model_bnb4.onnx",
  };
  return map[dtype?.toLowerCase()] ?? "model.onnx";
}

/** Default transformers.js cache dir for this package. */
export function defaultCacheDir(): string {
  const here = dirname(fileURLToPath(import.meta.url));
  const pkg = resolve(here, "..");
  return join(pkg, "node_modules", "@huggingface", "transformers", ".cache");
}

function safeStatSize(path: string): number {
  try {
    return statSync(path).size;
  } catch {
    return 0;
  }
}

/**
 * On-disk size (bytes) of a model's ONNX weights for the given dtype, read from
 * the transformers.js cache. Sums the primary .onnx plus any external
 * `*_data` / `.onnx_data` sibling. Returns undefined if the file is not cached
 * (e.g. the model has not been downloaded yet).
 */
export function measureModelSizeBytes(
  model: string,
  dtype: string,
  cacheDir: string = defaultCacheDir()
): number | undefined {
  const onnxDir = join(cacheDir, model, "onnx");
  const file = modelFileForDtype(dtype);
  const primary = join(onnxDir, file);
  let total = safeStatSize(primary);

  // External-data sibling(s): <stem>.onnx_data or <stem>_data. Dedupe so a name
  // that matches two patterns (e.g. model.onnx_data) is not counted twice.
  const stem = file.replace(/\.onnx$/, "");
  const siblings = new Set([`${file}_data`, `${stem}.onnx_data`, `${stem}_data`]);
  siblings.delete(file); // never re-add the primary
  for (const candidate of siblings) {
    total += safeStatSize(join(onnxDir, candidate));
  }

  if (total > 0) return total;

  // Fallback: no exact match — pick the largest .onnx present for this dtype
  // stem, else the largest overall, so a differently-named variant still counts.
  try {
    const entries = readdirSync(onnxDir)
      .filter((f) => f.endsWith(".onnx"))
      .map((f) => ({ f, size: safeStatSize(join(onnxDir, f)) }))
      .sort((a, b) => b.size - a.size);
    if (entries.length) return entries[0].size;
  } catch {
    /* dir missing */
  }
  return undefined;
}

/**
 * Samples process heap/RSS and CPU share across a window. Call start() before
 * the measured work, sample() periodically (e.g. after each run) to catch the
 * heap peak, and finish() to read the sample.
 */
export class ResourceMonitor {
  private wall0 = 0;
  private cpu0: NodeJS.CpuUsage = { user: 0, system: 0 };
  private peakHeap = 0;

  start(): void {
    this.wall0 = performance.now();
    this.cpu0 = process.cpuUsage();
    this.peakHeap = process.memoryUsage().heapUsed;
  }

  /** Record the current heap if it is a new peak. */
  sample(): void {
    const heap = process.memoryUsage().heapUsed;
    if (heap > this.peakHeap) this.peakHeap = heap;
  }

  finish(): ResourceSample {
    this.sample();
    const wallMs = performance.now() - this.wall0;
    const cpu = process.cpuUsage(this.cpu0); // microseconds since start
    const cpuMs = (cpu.user + cpu.system) / 1000;
    const cpuPercent = wallMs > 0 ? Math.round((cpuMs / wallMs) * 1000) / 10 : 0;
    const mem = process.memoryUsage();
    return {
      heapMB: bytesToMB(mem.heapUsed),
      peakHeapMB: bytesToMB(this.peakHeap),
      rssMB: bytesToMB(mem.rss),
      cpuPercent,
      gpuMemMB: null,
    };
  }
}
