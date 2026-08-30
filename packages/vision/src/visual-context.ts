/**
 * VisualContext — the Role 4 -> agent wire shape (team contract, 2026-08-27).
 *
 *   VisionDetection[]  ->  VisualContext { elements: VisualElement[], ... }
 *
 * This is the object metric 1 ("accuracy of visual context extracted from the
 * screen", 25%) is actually scored on. `packages/shared/interop.ts` defines the
 * *detection* contract; this module defines the *context* contract that sits on
 * top of it, because the agent needs stable ids and semantic roles, not raw
 * boxes.
 *
 * CONTRACT RULES, all enforced here and covered by tests:
 *  - ids are `v_1`, `v_2`, … assigned in reading order (top-to-bottom, then
 *    left-to-right). Never a CSS selector — selectors were deleted from the wire
 *    protocol precisely because they are not stable across renders and leak DOM
 *    structure. `el_N` remains Role 2's namespace for DOM-originated elements;
 *    a VisualElement carries one in `elementId` only when the caller resolves it.
 *  - geometry is `[x, y, w, h]`, top-left origin, device pixels — the same tuple
 *    everywhere in the system, never `{x1,y1,x2,y2}` and never CSS pixels.
 *  - `text` is present only for `type: "text"`, mirroring VisionDetection.
 *  - ids are deterministic for a given detection array, so two runs over the
 *    same screenshot produce the same names and a diff is meaningful.
 *
 * ROLE BOUNDARY (§2, §17): every field here answers "what is visually present".
 * Nothing here is a sensitivity or redaction verdict. `sensitive_candidate` and
 * `face` elements are surfaced as evidence for Role 5, which owns that call.
 *
 * WHY THIS TYPE LIVES IN packages/vision AND NOT packages/shared: Role 1 owns
 * `packages/shared/`, nobody else edits it, and every change there bumps
 * PROTOCOL_VERSION. The exact patch for Role 1 to land is written out in
 * docs/protocol/visual-context.md. Until it lands, importing from here is the
 * correct move — and after it lands, this module re-exports and nothing else
 * changes.
 */

import type {
  VisionDetection,
  VisionDetectionType,
  DetectionSource,
  BBox,
} from "../../shared/interop.js";
import type { Frame } from "./geometry.js";
import {
  summarizeScreen,
  type ElementRole,
  type PageType,
  type PageTypeSource,
  type ScreenElement,
  type ScreenFacts,
  type ScreenState,
  type SummarizeOptions,
} from "./screen-state.js";
import type { PerceptionResult, StageFailure } from "./perception.js";

/** Prefix for vision-originated element ids. Role 2's DOM ids use `el_`. */
export const VISUAL_ID_PREFIX = "v_";

/**
 * One thing visible on screen, addressable by a stable id.
 *
 * A superset of VisionDetection: same geometry and confidence, plus the id the
 * agent refers to it by and the semantic role screen-state assigned it.
 */
export interface VisualElement {
  /** `v_1`, `v_2`, … unique within one VisualContext, assigned in reading order. */
  id: string;
  /** Detection class, straight from the shared contract. */
  type: VisionDetectionType;
  /** Semantic role: heading / button / field-label / value / text / face / … */
  role: ElementRole;
  /** `[x, y, w, h]`, top-left origin, device pixels. */
  bbox: BBox;
  /** 0..1. */
  confidence: number;
  /** Which engine produced the underlying detection. */
  source: DetectionSource;
  /** Recognized text. Present only when `type === "text"`. */
  text?: string;
  /** Role 2's `el_N` DOM id, when the caller resolved one. Never a selector. */
  elementId?: string;
}

/** The complete visual answer for one frame. This is the metric-1 payload. */
export interface VisualContext {
  /** Frame the geometry is expressed in, when known. */
  frame?: Frame;
  pageType: PageType;
  pageTypeConfidence: number;
  /** "heuristic" | "vit" | "fused" — which signal decided the page type. */
  pageTypeSource: PageTypeSource;
  /** Model behind the ViT prior, when one contributed. */
  pageTypeModel?: string;
  /** One-line human-readable description of the screen. */
  summary: string;
  /** Structured yes/no state facts. */
  facts: ScreenFacts;
  /** Salient headings, in reading order. */
  headings: string[];
  /** Every visible element, in reading order, id-stamped. */
  elements: VisualElement[];
  /** Ids of the elements an agent could act on (buttons, fields, controls). */
  interactiveIds: string[];
  counts: ScreenState["counts"];
  /** Total recognized words across all text elements. */
  wordCount: number;
  /**
   * Perception stages that failed or timed out for this frame, copied from
   * `PerceptionResult.stageFailures`. Absent when everything ran.
   *
   * Present means this inventory is INCOMPLETE. An agent must not read an empty
   * `elements` (or a missing `face`/`text` class) as "the screen has none" while
   * this is set — that is the difference between "no faces here" and "the face
   * detector never answered", and only one of those is safe to act on.
   */
  degraded?: StageFailure[];
}

export interface ToVisualContextOptions extends SummarizeOptions {
  /**
   * A pre-computed ScreenState. Supply this when you already called
   * summarizeScreen (e.g. to reuse a ViT prior) so the heuristic does not run
   * twice over the same detections.
   */
  screen?: ScreenState;
  /**
   * Resolve Role 2's `el_N` id for an element, when the caller has a DOM
   * mapping. Returning undefined (the default) leaves `elementId` unset.
   * Must return an `el_N`-style id — a selector here would violate the contract.
   */
  resolveElementId?: (
    element: Omit<VisualElement, "elementId">,
    detection: VisionDetection
  ) => string | undefined;
  /** First index for id stamping. Default 1, so ids start at `v_1`. */
  startIndex?: number;
}

/** Roles an agent can act on. Keeps interactiveIds and screen-state aligned. */
const INTERACTIVE_ROLES: ReadonlySet<ElementRole> = new Set<ElementRole>([
  "button",
  "field-label",
  "ui",
]);

/** Stages that may appear in `degraded`. Mirrors PerceptionStage. */
const DEGRADABLE_STAGES: ReadonlySet<string> = new Set([
  "vision",
  "ocr",
  "face",
  "pageType",
]);

/** `v_7` -> 7. Returns null for anything that is not a visual id. */
export function parseVisualId(id: string): number | null {
  // Matched rather than parsed: Number("") is 0 and Number(" 7 ") is 7, so a
  // startsWith + Number() check would accept "v_" and "v_ 7 " as valid ids.
  const m = /^v_(0|[1-9]\d*)$/.exec(id);
  return m ? Number(m[1]) : null;
}

/** Format a visual id. */
export function visualId(index: number): string {
  return `${VISUAL_ID_PREFIX}${index}`;
}

/**
 * Reading order: top-to-bottom, then left-to-right, with the original index as
 * the final tiebreak so the sort is total and the ids are reproducible.
 */
function readingOrder(detections: readonly VisionDetection[]): VisionDetection[] {
  return detections
    .map((d, i) => ({ d, i }))
    .sort((a, b) => a.d.bbox[1] - b.d.bbox[1] || a.d.bbox[0] - b.d.bbox[0] || a.i - b.i)
    .map(({ d }) => d);
}

/**
 * Match a ScreenElement back to the detection it came from.
 *
 * summarizeScreen sorts by (y, x) without an index tiebreak, so for detections
 * that share a top-left corner the two orderings can disagree. Matching on
 * geometry + text rather than on position makes the join exact regardless.
 */
function roleIndex(screen: ScreenState): Map<string, ElementRole> {
  const key = (bbox: BBox, text: string | undefined): string =>
    `${bbox.join(",")}|${text ?? ""}`;
  const map = new Map<string, ElementRole>();
  for (const el of screen.elements) {
    const k = key(el.bbox, el.text);
    // First writer wins: identical geometry+text means identical classification.
    if (!map.has(k)) map.set(k, el.role);
  }
  return map;
}

/**
 * Stamp `v_N` ids onto detections, in reading order.
 *
 * Exported separately from toVisualContext because some callers (Role 5's
 * fail-safe path, the verification tooling) want the addressable element list
 * without paying for the page-type heuristic.
 */
export function toVisualElements(
  detections: readonly VisionDetection[],
  options: ToVisualContextOptions = {}
): VisualElement[] {
  const start = options.startIndex ?? 1;
  const ordered = readingOrder(detections);
  const roles = options.screen ? roleIndex(options.screen) : null;

  return ordered.map((d, i) => {
    const element: VisualElement = {
      id: visualId(start + i),
      type: d.type,
      role:
        roles?.get(`${d.bbox.join(",")}|${d.text ?? ""}`) ?? defaultRoleFor(d),
      bbox: [...d.bbox] as BBox,
      confidence: d.confidence,
      source: d.source,
    };
    // Mirror the shared contract: text rides only on text detections.
    if (d.type === "text" && typeof d.text === "string" && d.text.length) {
      element.text = d.text;
    }
    const elementId = options.resolveElementId?.(element, d);
    if (elementId) element.elementId = elementId;
    return element;
  });
}

/** Role when no ScreenState is available to classify against. */
function defaultRoleFor(d: VisionDetection): ElementRole {
  switch (d.type) {
    case "face":
      return "face";
    case "sensitive_candidate":
      return "sensitive";
    case "ui_element":
      return "ui";
    default:
      return "text";
  }
}

/**
 * Build the complete VisualContext for one frame.
 *
 * This is the function named in the team contract. Detections in, agent-facing
 * context out — page type, state facts, and an id-stamped element inventory.
 */
export function toVisualContext(
  detections: readonly VisionDetection[],
  options: ToVisualContextOptions = {}
): VisualContext {
  const screen = options.screen ?? summarizeScreen([...detections], options);
  const elements = toVisualElements(detections, { ...options, screen });
  const interactiveIds = elements
    .filter((e) => INTERACTIVE_ROLES.has(e.role))
    .map((e) => e.id);

  const context: VisualContext = {
    pageType: screen.pageType,
    pageTypeConfidence: screen.pageTypeConfidence,
    pageTypeSource: screen.pageTypeSource,
    summary: screen.summary,
    facts: screen.facts,
    headings: screen.headings,
    elements,
    interactiveIds,
    counts: screen.counts,
    wordCount: screen.wordCount,
  };
  if (options.frame) context.frame = options.frame;
  if (screen.pageTypeModel) context.pageTypeModel = screen.pageTypeModel;
  return context;
}

/**
 * One call from a PerceptionResult to a VisualContext, wiring the ViT prior
 * through automatically. This is the path production code should use:
 *
 *   const result = await pipeline.perceive(canvas, { frame });
 *   const context = perceptionToVisualContext(result, { frame });
 *
 * Stage failures ride along in `context.degraded`, so the agent-facing payload
 * carries its own caveat instead of leaving it behind in the PerceptionResult
 * that only the pipeline caller ever sees.
 */
export function perceptionToVisualContext(
  result: PerceptionResult,
  options: Omit<ToVisualContextOptions, "screen" | "vitPrior"> = {}
): VisualContext {
  const context = toVisualContext(result.detections, {
    ...options,
    ...(result.pageTypePrior ? { vitPrior: result.pageTypePrior } : {}),
  });
  // Copied, not aliased: a caller mutating one must not rewrite the other's
  // record of what went wrong.
  if (result.stageFailures?.length) {
    context.degraded = result.stageFailures.map((f) => ({ ...f }));
  }
  return context;
}

/**
 * Structural validation of a VisualContext, mirroring validateDetections() in
 * the verification tooling. Returns human-readable problems; an empty array
 * means the contract holds. Used by tests and by the browser harness so a
 * contract regression is visible rather than silent.
 */
export function validateVisualContext(context: VisualContext): string[] {
  const problems: string[] = [];
  const seen = new Set<string>();

  context.elements.forEach((e, i) => {
    const at = `elements[${i}] (${e.id})`;
    if (parseVisualId(e.id) === null)
      problems.push(`${at}: id is not a v_N visual id`);
    if (seen.has(e.id)) problems.push(`${at}: duplicate id`);
    seen.add(e.id);
    if (!Array.isArray(e.bbox) || e.bbox.length !== 4)
      problems.push(`${at}: bbox is not a 4-tuple`);
    else if (e.bbox.some((n) => typeof n !== "number" || !Number.isFinite(n)))
      problems.push(`${at}: bbox contains a non-finite value`);
    else if (e.bbox[2] <= 0 || e.bbox[3] <= 0)
      problems.push(`${at}: bbox has non-positive width/height`);
    if (typeof e.confidence !== "number" || e.confidence < 0 || e.confidence > 1)
      problems.push(`${at}: confidence outside 0..1`);
    if (e.text !== undefined && e.type !== "text")
      problems.push(`${at}: text present on a non-text element (type "${e.type}")`);
    if (e.elementId !== undefined && !/^el_\d+$/.test(e.elementId))
      problems.push(`${at}: elementId "${e.elementId}" is not an el_N id`);
    if (/[.#[\]>]/.test(e.id)) problems.push(`${at}: id looks like a selector`);
  });

  for (const id of context.interactiveIds) {
    if (!seen.has(id)) problems.push(`interactiveIds references unknown id "${id}"`);
  }

  // Reading order must be monotonic in y — the ids only mean something if they
  // follow the order they were promised to follow.
  for (let i = 1; i < context.elements.length; i++) {
    if (context.elements[i].bbox[1] < context.elements[i - 1].bbox[1])
      problems.push(`elements[${i}]: ids are not in reading order (y decreases)`);
  }

  if (context.counts.total !== context.elements.length)
    problems.push(
      `counts.total (${context.counts.total}) != elements.length (${context.elements.length})`
    );

  // `degraded: []` is the one shape that is worse than useless: it looks like a
  // caveat and asserts nothing. Absent means healthy; present means non-empty.
  if (context.degraded !== undefined) {
    if (!Array.isArray(context.degraded) || context.degraded.length === 0) {
      problems.push("degraded is present but empty (omit it when nothing failed)");
    } else {
      context.degraded.forEach((f, i) => {
        const at = `degraded[${i}]`;
        if (!DEGRADABLE_STAGES.has(f?.stage))
          problems.push(`${at}: unknown stage "${f?.stage}"`);
        if (f?.reason !== "error" && f?.reason !== "timeout")
          problems.push(`${at}: reason must be "error" or "timeout"`);
        if (typeof f?.message !== "string" || f.message.length === 0)
          problems.push(`${at}: missing message`);
      });
    }
  }

  return problems;
}

export type { ElementRole, PageType, PageTypeSource, ScreenElement, ScreenFacts };
