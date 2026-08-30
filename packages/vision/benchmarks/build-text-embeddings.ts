/**
 * Offline builder for the ViT prompt-embedding bank.
 *
 *   npm run vit:embeddings              # default model, fp32 text tower
 *   MODEL=Xenova/clip-vit-base-patch32 npm run vit:embeddings
 *
 * Runs the CLIP **text** tower once, here, on a developer machine, and writes
 * L2-normalized vectors to src/data/page-type-embeddings.<model>.json. The
 * client then never downloads or runs a text tower — 169.8 MB it does not need.
 *
 * This is a build-time artifact, not a runtime dependency: the output is
 * committed, so the extension has no network dependency for prompt embeddings.
 *
 * NOTE ON PADDING: CLIP text towers bake positional embeddings at a fixed 77
 * tokens. `padding: true` pads to the longest sequence in the batch instead, and
 * ONNX then fails with "Attempting to broadcast an axis by a dimension other
 * than 1. 15 by 77". `padding: "max_length", max_length: 77` is mandatory.
 */

import { writeFile, mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_VIT_MODEL,
  flattenPrompts,
  l2Normalize,
  validateTextBank,
  type TextEmbeddingBank,
  type TextEmbedding,
} from "../src/vit-classifier.js";

const here = dirname(fileURLToPath(import.meta.url));

/** Filesystem-safe slug for a HF model id. */
export function bankFileName(model: string): string {
  return `page-type-embeddings.${model.replace(/[^A-Za-z0-9._-]+/g, "_")}.ts`;
}

/**
 * Render the bank as a TypeScript module rather than JSON.
 *
 * JSON imports need `resolveJsonModule` plus import attributes to be portable
 * across tsc / tsx / esbuild / the browser, and get copied around by bundlers as
 * a separate asset. A plain `.ts` module typechecks, tree-shakes, and inlines
 * into Role 2's extension bundle with zero configuration.
 */
export function renderBankModule(bank: TextEmbeddingBank): string {
  const rows = bank.embeddings
    .map(
      (e) =>
        `  {\n    pageType: ${JSON.stringify(e.pageType)},\n` +
        `    prompt: ${JSON.stringify(e.prompt)},\n` +
        `    vector: [${e.vector.join(",")}],\n  },`
    )
    .join("\n");
  return `/**
 * GENERATED FILE — do not edit by hand.
 *
 * Pre-computed, L2-normalized CLIP text-prompt embeddings for page-type
 * classification. Regenerate with:  npm run vit:embeddings
 *
 * Committed on purpose: it lets the client classify page type with the vision
 * tower alone, so the ${bank.dtype} text tower (169.8 MB for ${bank.model}) is
 * never downloaded or run on the user's machine.
 *
 * Source of truth for the prompts is PAGE_TYPE_PROMPTS in src/vit-classifier.ts.
 */

import type { TextEmbeddingBank } from "../vit-classifier.js";

export const PAGE_TYPE_TEXT_BANK: TextEmbeddingBank = {
  model: ${JSON.stringify(bank.model)},
  dim: ${bank.dim},
  dtype: ${JSON.stringify(bank.dtype)},
  embeddings: [
${rows}
  ],
};

export default PAGE_TYPE_TEXT_BANK;
`;
}

async function main(): Promise<void> {
  const model = process.env.MODEL ?? DEFAULT_VIT_MODEL;
  const dtype = process.env.DTYPE ?? "fp32";

  const { AutoTokenizer, CLIPTextModelWithProjection } = await import(
    "@huggingface/transformers"
  );

  const pairs = flattenPrompts();
  console.log(`embedding ${pairs.length} prompts with ${model} (${dtype})…`);

  const tokenizer = await (AutoTokenizer as any).from_pretrained(model);
  const textModel = await (CLIPTextModelWithProjection as any).from_pretrained(model, {
    dtype: dtype as any,
  });

  const inputs = tokenizer(
    pairs.map((p) => p.prompt),
    { padding: "max_length", max_length: 77, truncation: true }
  );
  const { text_embeds } = await textModel(inputs);
  const rows = text_embeds.tolist() as number[][];

  if (rows.length !== pairs.length) {
    throw new Error(`expected ${pairs.length} embeddings, got ${rows.length}`);
  }

  const embeddings: TextEmbedding[] = pairs.map((p, i) => ({
    pageType: p.pageType,
    prompt: p.prompt,
    // 5 decimals: worst-case L2 error over 512 dims is ~6e-4, two orders of
    // magnitude below the smallest measured inter-class cosine margin (~0.03).
    vector: l2Normalize(rows[i]).map((x) => Math.round(x * 1e5) / 1e5),
  }));

  const bank: TextEmbeddingBank = {
    model,
    dim: rows[0].length,
    dtype,
    embeddings,
  };

  const problems = validateTextBank(bank);
  if (problems.length) {
    throw new Error(`built bank is invalid:\n  - ${problems.join("\n  - ")}`);
  }

  const isDefaultModel = model === DEFAULT_VIT_MODEL;
  const outPath = resolve(
    here,
    "../src/data",
    process.env.OUT ?? (isDefaultModel ? "page-type-embeddings.ts" : bankFileName(model))
  );
  const source = renderBankModule(bank);
  await mkdir(dirname(outPath), { recursive: true });
  await writeFile(outPath, source, "utf8");

  console.log(
    `wrote ${outPath}\n  ${embeddings.length} prompts x ${bank.dim} dims, ` +
      `${(Buffer.byteLength(source) / 1024).toFixed(1)} KB of source`
  );
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.includes("build-text-embeddings")) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
