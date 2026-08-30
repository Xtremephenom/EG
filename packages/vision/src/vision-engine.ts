/**
 * Vision engine: model lifecycle + inference orchestration.
 *
 * Design goals (Role 4 spec):
 *  - model-agnostic: the model id / task / dtype are configuration, not baked in
 *    (§14 model selection). DETR is the default *baseline*, not the final word.
 *  - backend selection with graceful fallback: WebGPU -> WASM in the browser,
 *    CPU (onnxruntime-node) under Node (§21, §22). No duplicated business logic
 *    per backend — the adapter/preprocessing pipeline is shared (§22). Fallback
 *    happens at LOAD time (initialize) and, once per load, at RUN time: a WebGPU
 *    device lost mid-session demotes to WASM and says so, instead of failing
 *    every remaining frame identically.
 *  - explicit error handling: model-load failure and "not initialized" produce
 *    actionable errors; we never swallow exceptions or fake a result (§27).
 *  - testable without a model: `createDetector` can be injected so the
 *    orchestration (timing, adapter wiring, fallback) is unit-tested
 *    deterministically (§26).
 *
 * The image is fed to the model untouched by default, so transformers.js maps
 * boxes back to input-image pixels itself. When a caller pre-resizes/crops the
 * screenshot they pass the resulting `transform` to detect(), and the adapter
 * maps boxes back to original screen coordinates (see preprocessing.ts).
 */

import { now } from "./clock.js";
import {
  visionToDetections,
  type RawVisionDetection,
  type LabelMap,
} from "./vision-adapter.js";
import type { VisionDetection } from "../../shared/interop.js";
import type { Transform } from "./preprocessing.js";
import type { Frame } from "./geometry.js";

/** Anything transformers.js can read: URL/path string, Blob, canvas, RawImage… */
export type VisionInput = string | unknown;

export type BackendPreference = "auto" | "webgpu" | "wasm" | "cpu";
export type ResolvedBackend = "webgpu" | "wasm" | "cpu";

/**
 * A detector maps an input image to raw corner-box detections.
 *
 * `dispose` is optional and releases whatever backend resources the detector
 * holds — for the transformers.js path, the ONNX session and its WebGPU buffers.
 * A plain function is still a valid Detector, so every DI fake in the tests keeps
 * working; the field exists so a REAL detector's memory is reachable at all. It
 * was not, and a long-lived tab that re-loaded a model held the old session for
 * the life of the page, which lands on metric 4.
 */
export type Detector = ((input: VisionInput) => Promise<RawVisionDetection[]>) & {
  dispose?: () => Promise<void>;
};

export interface VisionEngineConfig {
  /** HF model id. Default "Xenova/detr-resnet-50" (baseline). */
  model?: string;
  /** transformers.js task. Default "object-detection". */
  task?: string;
  /** Preferred backend. "auto" chooses per environment + availability. */
  device?: BackendPreference;
  /** dtype override; default chosen per resolved backend. */
  dtype?: string;
  /** Default confidence threshold for the adapter. */
  minConfidence?: number;
  /** Label -> type map for the adapter. */
  labelMap?: LabelMap;
  /** Keep labels absent from the map as ui_element. */
  keepUnmapped?: boolean;
  /**
   * Inject a detector factory (tests / custom backends). Receives the resolved
   * backend + dtype so it can honor them. When omitted, transformers.js is used.
   */
  createDetector?: (resolved: {
    model: string;
    task: string;
    backend: ResolvedBackend;
    dtype: string;
  }) => Promise<Detector>;
  /**
   * Override backend resolution policy (tests / custom environments). When
   * omitted, {@link detectBackend} chooses per environment + availability.
   */
  resolveBackend?: () => Promise<ResolvedBackend>;
}

export interface DetectOptions {
  /** Maps model-space boxes back to original screen pixels. */
  transform?: Transform;
  /** Clamp boxes into this frame (defaults to transform.source). */
  clampFrame?: Frame;
  /** Per-call confidence override. */
  minConfidence?: number;
}

export interface VisionResult {
  detections: VisionDetection[];
  inferenceMs: number;
  backend: ResolvedBackend;
  model: string;
  /**
   * Set when this result came from a backend the engine DEMOTED to at runtime
   * (see {@link BackendDemotion}). `backend` above is always the backend that
   * actually produced these detections, so a post-demotion latency can never be
   * filed under WebGPU. `inferenceMs` covers the successful attempt only — the
   * failed attempt and the reload are extra wall time this field is your signal
   * to go and look for.
   */
  demotedFrom?: ResolvedBackend;
}

/** What a runtime backend demotion recorded about itself. */
export interface BackendDemotion {
  from: ResolvedBackend;
  to: ResolvedBackend;
  /** dtype the replacement detector was loaded with. */
  dtype: string;
  /** The inference error that triggered the demotion. */
  reason: string;
}

const DEFAULT_MODEL = "Xenova/detr-resnet-50";
const DEFAULT_TASK = "object-detection";

/** True when running in a browser-like environment with DOM globals. */
function isBrowser(): boolean {
  return (
    typeof globalThis !== "undefined" &&
    // @ts-ignore - window is DOM-only
    typeof (globalThis as any).window !== "undefined" &&
    // @ts-ignore
    typeof (globalThis as any).document !== "undefined"
  );
}

/** Best dtype for a backend when the caller does not force one. */
function defaultDtypeFor(backend: ResolvedBackend): string {
  // WebGPU benefits from fp16; WASM/CPU are most reliable at fp32.
  // (Quantization is NOT assumed faster — see benchmark evidence in docs.)
  return backend === "webgpu" ? "fp16" : "fp32";
}

/**
 * Resolve the preferred backend for the current environment.
 * - Node: always "cpu" (onnxruntime-node); WebGPU is not available.
 * - Browser: "webgpu" if navigator.gpu yields an adapter, else "wasm".
 */
export async function detectBackend(
  pref: BackendPreference = "auto"
): Promise<ResolvedBackend> {
  if (!isBrowser()) {
    // Under Node, webgpu/wasm device flags don't apply; use CPU EP.
    return "cpu";
  }
  const gpu = (globalThis as any).navigator?.gpu;
  const webgpuOk = await (async () => {
    if (!gpu) return false;
    try {
      const adapter = await gpu.requestAdapter();
      return !!adapter;
    } catch {
      return false;
    }
  })();

  if (pref === "webgpu") return webgpuOk ? "webgpu" : "wasm";
  if (pref === "wasm") return "wasm";
  if (pref === "cpu") return "wasm"; // no CPU EP in-browser; wasm is the CPU path
  // auto
  return webgpuOk ? "webgpu" : "wasm";
}

/** Ordered list of backends to try, so a failed init falls back gracefully. */
export function fallbackOrder(resolved: ResolvedBackend): ResolvedBackend[] {
  if (resolved === "webgpu") return ["webgpu", "wasm"];
  return [resolved];
}

/**
 * Default detector backed by transformers.js. Imported lazily. Exported so a
 * caller can build a raw {@link Detector} directly — e.g. to feed
 * `createPersonProxyFaceDetector` in Node with real "person" detections without
 * standing up a full {@link VisionEngine}.
 */
export async function createTransformersDetector(resolved: {
  model: string;
  task: string;
  backend: ResolvedBackend;
  dtype: string;
}): Promise<Detector> {
  const { pipeline } = await import("@huggingface/transformers");
  const pipe = await pipeline(resolved.task as any, resolved.model, {
    device: resolved.backend as any,
    dtype: resolved.dtype as any,
  });
  const detector: Detector = async (input: VisionInput) => {
    const out = (await (pipe as any)(input)) as RawVisionDetection[];
    return Array.isArray(out) ? out : [];
  };
  // The only handle on this session. `pipe` is otherwise captured in the closure
  // above and unreachable, so without this the ONNX session and its WebGPU buffers
  // live as long as the page does. Guarded: freeing an already-freed WebGPU buffer
  // is not a benign no-op, and this detector can outlive the engine that held it.
  let released = false;
  detector.dispose = async () => {
    if (released) return;
    released = true;
    await (pipe as any)?.dispose?.();
  };
  return detector;
}

/**
 * A vision engine instance. Prefer this over the module-level singleton when
 * you need more than one model or want to avoid shared global state (§30).
 */
export class VisionEngine {
  private detector: Detector | null = null;
  private backend: ResolvedBackend | null = null;
  private dtype: string | null = null;
  /** In-flight load, shared by concurrent initialize() callers. */
  private loading: Promise<ResolvedBackend> | null = null;
  private demotion: BackendDemotion | null = null;
  private demotionAttempted = false;
  private readonly cfg: Required<
    Omit<
      VisionEngineConfig,
      "labelMap" | "createDetector" | "dtype" | "resolveBackend"
    >
  > &
    Pick<
      VisionEngineConfig,
      "labelMap" | "createDetector" | "dtype" | "resolveBackend"
    >;

  constructor(config: VisionEngineConfig = {}) {
    this.cfg = {
      model: config.model ?? DEFAULT_MODEL,
      task: config.task ?? DEFAULT_TASK,
      device: config.device ?? "auto",
      minConfidence: config.minConfidence ?? 0.3,
      keepUnmapped: config.keepUnmapped ?? false,
      dtype: config.dtype,
      labelMap: config.labelMap,
      createDetector: config.createDetector,
      resolveBackend: config.resolveBackend,
    };
  }

  get resolvedBackend(): ResolvedBackend | null {
    return this.backend;
  }

  /** dtype the currently loaded detector was created with. */
  get resolvedDtype(): string | null {
    return this.dtype;
  }

  /**
   * The runtime demotion this engine performed, or null if it is still on the
   * backend it loaded with. Read this before attributing any latency to WebGPU.
   */
  get backendDemotion(): BackendDemotion | null {
    return this.demotion;
  }

  get model(): string {
    return this.cfg.model;
  }

  isInitialized(): boolean {
    return this.detector !== null;
  }

  /**
   * Load the model, trying the preferred backend and falling back on failure.
   * Throws an actionable error if every backend fails.
   *
   * Concurrent calls share ONE load. Two frames arriving together used to pull
   * the model twice — a 159 MB double download that a single-frame benchmark
   * never shows and that lands squarely on metric 4 (client resource). A later
   * sequential call still reloads, so re-initializing deliberately still works.
   */
  async initialize(): Promise<ResolvedBackend> {
    if (this.loading) return this.loading;
    this.loading = this.load();
    try {
      return await this.loading;
    } finally {
      this.loading = null;
    }
  }

  /**
   * Release the loaded model. Safe to call more than once, and safe to call on an
   * engine that never initialized.
   *
   * WHY THIS EXISTS: `detect()` holds an ONNX session with WebGPU buffers behind
   * it, and nothing else in the process can reach it. A tab that perceives a few
   * hundred frames and then navigates away, or one that re-initializes onto a
   * different model, used to keep every session it had ever loaded. That is
   * invisible to a single-frame benchmark and squarely a metric-4 (client
   * resource) regression in a real session.
   *
   * The engine is left in its pre-initialize() state rather than a dead one, so
   * `initialize()` afterwards is a normal fresh load. A dispose that threw is
   * reported, but the engine is cleared either way: refusing to forget a session
   * we could not free would leak the reference as well as the memory.
   */
  async dispose(): Promise<void> {
    // Anyone mid-load gets to finish before we tear down, otherwise their
    // freshly-created detector lands in a cleared engine and leaks exactly the
    // way this method exists to prevent.
    if (this.loading) {
      await this.loading.catch(() => {});
    }
    const detector = this.detector;
    this.detector = null;
    this.backend = null;
    this.dtype = null;
    this.loading = null;
    this.demotion = null;
    this.demotionAttempted = false;
    await detector?.dispose?.();
  }

  private async load(): Promise<ResolvedBackend> {
    const resolved = this.cfg.resolveBackend
      ? await this.cfg.resolveBackend()
      : await detectBackend(this.cfg.device);
    const order = fallbackOrder(resolved);
    const factory = this.cfg.createDetector ?? createTransformersDetector;
    // Freed only once a replacement is in hand: a re-initialize that fails must
    // leave the working detector working.
    const previous = this.detector;

    const errors: string[] = [];
    for (const backend of order) {
      const dtype = this.cfg.dtype ?? defaultDtypeFor(backend);
      try {
        this.detector = await factory({
          model: this.cfg.model,
          task: this.cfg.task,
          backend,
          dtype,
        });
        this.backend = backend;
        this.dtype = dtype;
        // A fresh load earns a fresh demotion budget.
        this.demotion = null;
        this.demotionAttempted = false;
        if (previous && previous !== this.detector) {
          await previous.dispose?.().catch(() => {});
        }
        return backend;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        errors.push(`${backend}: ${msg}`);
        // Continue to the next backend in the fallback order.
      }
    }
    throw new Error(
      `Vision model failed to initialize on all backends [${order.join(
        ", "
      )}] for "${this.cfg.model}". Details: ${errors.join(" | ")}`
    );
  }

  /**
   * One-shot runtime demotion, WebGPU -> WASM, after a failed inference.
   *
   * initialize() already falls back when the model cannot LOAD, but a WebGPU
   * device can be lost long after that: a laptop switching between integrated
   * and discrete GPUs, a driver reset, the browser reclaiming the adapter under
   * memory pressure. Without this the engine stays broken for the rest of the
   * session and every later frame fails the same way — the single most likely
   * way realistic use breaks a run that passed on the bench.
   *
   * Attempted at most ONCE per load, and only from WebGPU: if WASM itself is
   * failing, reloading it on every frame would turn one bad frame into an
   * unbounded stall. Returns null when demotion does not apply or the retry
   * also failed, so detect() reports the ORIGINAL error instead of a misleading
   * second one.
   */
  private async demoteAndRetry(
    input: VisionInput,
    cause: unknown
  ): Promise<{ raw: RawVisionDetection[]; inferenceMs: number; from: ResolvedBackend } | null> {
    if (this.backend !== "webgpu" || this.demotionAttempted) return null;
    this.demotionAttempted = true;
    const from: ResolvedBackend = this.backend;
    const to: ResolvedBackend = "wasm";
    const factory = this.cfg.createDetector ?? createTransformersDetector;
    // An explicit dtype is honoured, but the default follows the NEW backend:
    // fp16 exists for WebGPU, and carrying it onto WASM is how a "fallback"
    // turns into a second failure.
    const dtype = this.cfg.dtype ?? defaultDtypeFor(to);
    try {
      const detector = await factory({
        model: this.cfg.model,
        task: this.cfg.task,
        backend: to,
        dtype,
      });
      const start = now();
      const raw = await detector(input);
      // Swapped in only after the retry PROVES the replacement works, so a
      // failed demotion cannot leave the engine pointing at a second dead
      // detector.
      const dead = this.detector;
      this.detector = detector;
      this.backend = to;
      this.dtype = dtype;
      this.demotion = {
        from,
        to,
        dtype,
        reason: cause instanceof Error ? cause.message : String(cause),
      };
      // The WebGPU session that just failed. Its device may already be gone, so a
      // throwing dispose is expected here and must not turn a successful demotion
      // into a failed frame.
      if (dead && dead !== detector) {
        await dead.dispose?.().catch(() => {});
      }
      return { raw, inferenceMs: now() - start, from };
    } catch {
      return null;
    }
  }

  /** Run inference and return validated VisionDetection[] + timing/backend. */
  async detect(
    input: VisionInput,
    options: DetectOptions = {}
  ): Promise<VisionResult> {
    if (!this.detector || !this.backend) {
      throw new Error(
        "VisionEngine.detect called before initialize(). Call initialize() first."
      );
    }
    if (input == null || (typeof input === "string" && input.length === 0)) {
      throw new Error("VisionEngine.detect received an empty/invalid input.");
    }

    let raw: RawVisionDetection[];
    let inferenceMs: number;
    let demotedFrom: ResolvedBackend | undefined;
    const start = now();
    try {
      raw = await this.detector(input);
      inferenceMs = now() - start;
    } catch (err) {
      const retry = await this.demoteAndRetry(input, err);
      if (!retry) {
        const msg = err instanceof Error ? err.message : String(err);
        throw new Error(
          `Inference failed on backend "${this.backend}" for input ${
            typeof input === "string" ? input : "<binary>"
          }: ${msg}`
        );
      }
      raw = retry.raw;
      inferenceMs = retry.inferenceMs;
      demotedFrom = retry.from;
    }

    const detections = visionToDetections(raw, {
      minConfidence: options.minConfidence ?? this.cfg.minConfidence,
      labelMap: this.cfg.labelMap,
      keepUnmapped: this.cfg.keepUnmapped,
      transform: options.transform,
      clampFrame: options.clampFrame,
    });

    return {
      detections,
      inferenceMs,
      backend: this.backend,
      model: this.cfg.model,
      ...(demotedFrom ? { demotedFrom } : {}),
    };
  }
}

// ---------------------------------------------------------------------------
// Backward-compatible module-level singleton API (used by existing tests/scripts)
// ---------------------------------------------------------------------------

let defaultEngine: VisionEngine | null = null;

export async function initializeVision(
  config: VisionEngineConfig = {}
): Promise<ResolvedBackend> {
  defaultEngine = new VisionEngine(config);
  return defaultEngine.initialize();
}

export async function detectVision(
  image: VisionInput,
  options: DetectOptions = {}
): Promise<VisionResult> {
  if (!defaultEngine) {
    throw new Error("Vision engine not initialized. Call initializeVision() first.");
  }
  return defaultEngine.detect(image, options);
}

export function isVisionInitialized(): boolean {
  return defaultEngine?.isInitialized() ?? false;
}
