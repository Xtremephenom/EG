# Protocol — `VisualContext` (Role 4 → agent)

**For Role 1 / Architect, who owns `packages/shared/`.** This is one additive
patch Role 4 needs landed before the **5 Sept freeze**. It does not touch
`VisionDetection`, does not add a privacy field, and does not change any existing
type. Everything proposed here is already implemented, tested (29 tests) and in
use in `packages/vision`; the patch only moves the *declaration* to the package
that owns declarations.

## Why there is a patch at all

`packages/shared/interop.ts` defines the **detection** contract:
`BBox`, `VisionDetectionType`, `DetectionSource`, `OCRSpan`, `VisionDetection`,
`RedactionType`, `Redaction`. That is the right boundary for Role 4 → Role 5.

It does not define the **context** contract — Role 4 → the agent. Per the team
decisions (2026-08-27) Role 4 writes `toVisualContext()` stamping `v_N` ids, and
that function's return type is what metric 1 (25%) is scored on. There is no
shared type for it, and Role 4 does not edit `packages/shared/`, so the types
currently live in
[`packages/vision/src/visual-context.ts`](../../packages/vision/src/visual-context.ts)
with a pointer to this document. Until the patch lands, importing from there is
the correct move; after it lands, that module becomes a re-export and no call site
changes.

`PROTOCOL_VERSION` is also absent. The rule is that every change to
`packages/shared/` bumps it, and there is currently nothing to bump.

## The contract being formalized

Already enforced in code and covered by tests — the patch changes none of it:

- **`id` is `v_1`, `v_2`, …** assigned in reading order (top-to-bottom, then
  left-to-right, original index as final tiebreak so the sort is total).
  Deterministic: two runs over the same screenshot produce the same names, so a
  diff between two frames is meaningful.
- **Never a selector.** Selectors are unstable across renders and leak DOM
  structure. `validateVisualContext` fails a context whose ids contain `.#[]>`.
- **`el_N` stays Role 2's namespace.** A `VisualElement` carries one in
  `elementId` only when the caller resolves a DOM mapping, and it must match
  `/^el_\d+$/`.
- **Geometry is `[x, y, w, h]`**, top-left origin, device pixels — the same tuple
  as `VisionDetection.bbox`. Never `{x1,y1,x2,y2}`, never CSS pixels.
- **`text` rides only on `type: "text"`**, mirroring `VisionDetection`.
- **No verdicts.** Every field answers "what is visually present". `face` and
  `sensitive_candidate` elements are evidence for Role 5, which owns the
  sensitivity call.

## The patch (recommended) — append to `packages/shared/interop.ts`

Purely additive. Nothing above it changes.

```ts
/**
 * Bump on every change to this file. Starts at 1 with this patch — the detection
 * contract that existed before it was unversioned, so there is no version 0 to
 * be compatible with. Consumers may compare it, and Role 4's evidence artifacts
 * stamp the version they were produced against.
 */
export const PROTOCOL_VERSION = 1;

/** Prefix for vision-originated element ids. Role 2's DOM ids use `el_`. */
export const VISUAL_ID_PREFIX = "v_";

/**
 * One thing visible on screen, addressable by a stable id.
 *
 * A superset of VisionDetection: same geometry, confidence and source, plus the
 * id the agent refers to it by. `id` is `v_1`, `v_2`, … in reading order and is
 * never a CSS selector. `elementId` is Role 2's `el_N`, present only when the
 * caller resolved a DOM mapping.
 */
export interface VisualElement {
  id: string;
  type: VisionDetectionType;
  /** Semantic role assigned by Role 4's screen-state pass. */
  role: string;
  bbox: BBox;
  confidence: number;
  source: DetectionSource;
  /** Recognized text. Present only when type === "text". */
  text?: string;
  /** Role 2's `el_N` DOM id, when resolved. Never a selector. */
  elementId?: string;
}
```

That is the whole ask: two constants and one interface, 100% additive.

**Why `role` is `string` here and not a union.** `ElementRole` is Role 4's
vocabulary (`heading | button | field-label | value | text | face | sensitive |
ui`) and it moves when the screen-state pass changes. If it lives in
`packages/shared/` then adding one role is a protocol bump for all six roles.
Widening to `string` at the boundary keeps the shared file stable while
`packages/vision` keeps the exact union internally and re-exports it for anyone
who wants narrow typing. Same argument applies to `PageType`, which is why
`VisualContext` itself is not in this patch.

## Option B — if Role 1 wants the whole context in `packages/shared/`

Also additive, but it makes Role 4's vocabulary protocol surface. Everything from
the recommended patch, with `role: ElementRole`, plus:

```ts
export type ElementRole =
  | "heading" | "button" | "field-label" | "value"
  | "text" | "face" | "sensitive" | "ui";

export type PageType =
  | "login" | "form" | "table" | "article"
  | "dashboard" | "grid" | "settings" | "unknown";

/** Which signal decided the page type. */
export type PageTypeSource = "heuristic" | "vit" | "fused";

/** Yes/no state facts. What is *visible*, not what the page could do. */
export interface ScreenFacts {
  hasTextInput: boolean;
  hasPasswordField: boolean;
  hasSubmitAction: boolean;
  hasFaces: boolean;
  hasTabularData: boolean;
}

/** The complete visual answer for one frame. This is the metric-1 payload. */
export interface VisualContext {
  /** Frame the geometry is expressed in, when known. */
  frame?: { width: number; height: number };
  pageType: PageType;
  pageTypeConfidence: number;
  pageTypeSource: PageTypeSource;
  /** Model behind the ViT prior, when one contributed. */
  pageTypeModel?: string;
  summary: string;
  facts: ScreenFacts;
  /** Salient headings, in reading order. */
  headings: string[];
  /** Every visible element, in reading order, id-stamped. */
  elements: VisualElement[];
  /** Ids of the elements an agent could act on. */
  interactiveIds: string[];
  counts: {
    total: number;
    text: number;
    face: number;
    ui: number;
    sensitiveCandidate: number;
  };
  /** Total recognized words across all text elements. */
  wordCount: number;
}
```

**The cost, stated plainly.** `PageType` and `ElementRole` become frozen protocol
on 5 Sept. Adding a ninth page type, or splitting `value` out of `text`, then
requires a shared-file change and a `PROTOCOL_VERSION` bump that every role has to
absorb — for a change that only affects Role 4's classifier. `ScreenFacts` has the
same problem: its five keys are also the metric-1 fact axis, and Role 6 may want
to extend them.

Role 4's recommendation is the minimal patch. Either is fine to implement against
— say which and it will be matched exactly.
