/**
 * Monotonic clock, environment-agnostic.
 *
 * Why this module exists: `src/` is bundled into a browser extension by Role 2.
 * Any `import ... from "node:*"` in the shipped graph forces every downstream
 * bundler to be configured with a shim/alias, and silently breaks the ones that
 * are not. `performance` is a global in every runtime we target — browsers
 * (since forever) and Node (global since 16) — so the correct move is to read it
 * off `globalThis` instead of importing it.
 *
 * Falls back to `Date.now()` only if `performance` is somehow absent, so a timing
 * call can never throw and take a perceive() down with it. Timings would degrade
 * to millisecond granularity, never to a crash.
 */

interface PerformanceLike {
  now(): number;
}

const perf: PerformanceLike | undefined = (
  globalThis as { performance?: PerformanceLike }
).performance;

const hasPerf = typeof perf?.now === "function";

/**
 * Milliseconds from an unspecified monotonic origin. Only differences are
 * meaningful — never treat the absolute value as a wall-clock time.
 */
export const now: () => number = hasPerf
  ? (): number => (perf as PerformanceLike).now()
  : (): number => Date.now();

/** True when a real high-resolution monotonic clock backs `now()`. */
export const hasHighResolutionClock = (): boolean => hasPerf;
