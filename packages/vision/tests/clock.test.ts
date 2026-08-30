/**
 * Tests for the environment-agnostic clock.
 *
 * Small module, but it is the reason src/ has no `node:` imports at all, so its
 * contract is worth pinning: monotonic, non-throwing, and degrading to
 * Date.now() rather than crashing if `performance` is missing.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import { now, hasHighResolutionClock } from "../src/clock.js";

test("now() returns a finite number", () => {
  const t = now();
  assert.equal(typeof t, "number");
  assert.ok(Number.isFinite(t), `got ${t}`);
});

test("now() is monotonic non-decreasing", () => {
  const samples = Array.from({ length: 50 }, () => now());
  for (let i = 1; i < samples.length; i++) {
    assert.ok(samples[i] >= samples[i - 1], `went backwards at ${i}`);
  }
});

test("now() advances across real work", async () => {
  const start = now();
  await new Promise((r) => setTimeout(r, 12));
  const elapsed = now() - start;
  assert.ok(elapsed >= 5, `elapsed ${elapsed}ms for a 12ms sleep`);
  assert.ok(elapsed < 5000, `elapsed ${elapsed}ms is implausible`);
});

test("hasHighResolutionClock reports whether performance backed now()", () => {
  assert.equal(typeof hasHighResolutionClock(), "boolean");
  // Node has had a global `performance` since 16; if this ever flips on a
  // supported runtime, timings silently lose sub-millisecond resolution and we
  // would want to know rather than guess.
  assert.equal(hasHighResolutionClock(), typeof globalThis.performance?.now === "function");
});

test("now() is a plain function, safe to destructure and pass around", () => {
  // perception.ts and vision-engine.ts import it as a bare value; a method that
  // needed `this` would break the moment it was aliased.
  const f = now;
  assert.ok(Number.isFinite(f()));
});
