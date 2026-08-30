/**
 * Zero-dependency static server for the browser harness.
 *
 *   npm run verify:serve                 # http://localhost:5599/
 *   npm run verify:serve -- --port 6000
 *   npm run verify:serve -- --isolate    # add COOP/COEP (see below)
 *
 * Exists because the two browser tools must be loaded over http, not file://:
 *   /benchmarks/verification.html  — the requirement matrix + live runs
 *   /benchmarks/capture.html       — held-out page capture (bench/holdout/)
 * ES modules, WASM, WebGPU and getDisplayMedia are all gated on a secure context
 * with a real origin, and `file://` is not one.
 *
 * Deliberately plain `node:http`: this repo's browser evidence is only credible
 * if the harness has no build step and no server dependency a reviewer has to
 * trust. Bound to 127.0.0.1 — it serves the package directory, which is source
 * code, so it must not be reachable from the network. There is no auth; do not
 * change the bind address to 0.0.0.0.
 *
 * --isolate sets COOP/COEP, which is what SharedArrayBuffer (and therefore
 * multi-threaded WASM) needs. It is OFF by default because cross-origin
 * isolation also blocks cross-origin subresources that do not opt in, and the
 * models are fetched from the Hugging Face CDN. Every number in the saved
 * artifacts was measured WITHOUT it — turn it on only to explore threaded WASM,
 * and say so if you report a number from that run.
 */

import { createServer } from "node:http";
import { createReadStream, statSync } from "node:fs";
import { extname, join, normalize, resolve, sep, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
/** Package root, so /benchmarks/... and /src/... both resolve. */
const DEFAULT_ROOT = resolve(HERE, "..");

const argv = process.argv.slice(2);
function flag(name, fallback) {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[i + 1] : fallback;
}
const PORT = Number(flag("port", process.env.PORT ?? 5599));
const ROOT = resolve(flag("root", DEFAULT_ROOT));
const ISOLATE = argv.includes("--isolate");

/**
 * Content types that actually matter here. `application/wasm` is required —
 * browsers refuse `WebAssembly.instantiateStreaming` on anything else, which is
 * the single most common reason a hand-rolled static server breaks onnxruntime.
 */
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".bin": "application/octet-stream",
  ".data": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
  ".md": "text/plain; charset=utf-8",
  ".traineddata": "application/octet-stream",
};

/**
 * Map a URL path to a file inside ROOT, or null if it escapes.
 * `normalize` collapses `..` BEFORE the prefix check, so `/../../.env` and
 * percent-encoded variants of it resolve to a path outside ROOT and are refused.
 */
function safePath(urlPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath.split("?")[0].split("#")[0]);
  } catch {
    return null;
  }
  if (decoded.includes("\0")) return null;
  const rel = normalize(decoded).replace(/^([/\\])+/, "");
  const abs = resolve(join(ROOT, rel));
  if (abs !== ROOT && !abs.startsWith(ROOT + sep)) return null;
  return abs;
}

const server = createServer((req, res) => {
  const end = (code, body, headers = {}) => {
    res.writeHead(code, { "cache-control": "no-store", ...headers });
    res.end(body);
  };

  if (req.method !== "GET" && req.method !== "HEAD") {
    return end(405, "method not allowed", { allow: "GET, HEAD" });
  }

  let file = safePath(req.url || "/");
  if (!file) return end(403, "forbidden");

  let stat;
  try {
    stat = statSync(file);
    if (stat.isDirectory()) {
      file = join(file, "index.html");
      stat = statSync(file);
    }
  } catch {
    // The package root has no index.html, and landing on a bare 404 after
    // `npm run verify:serve` is a bad first step. Hand back the three entry
    // points instead of inventing an index file in the source tree.
    if (file === ROOT || file === join(ROOT, "index.html")) {
      return end(
        200,
        `<!DOCTYPE html><meta charset="utf-8"><title>Role 4 — local harness</title>` +
          `<body style="font-family:system-ui;padding:2rem;max-width:40rem;line-height:1.6">` +
          `<h1 style="font-size:1.2rem">Role 4 — local harness</h1><ul>` +
          `<li><a href="/benchmarks/vision-demo.html">vision-demo.html</a> — interactive demo: paste any screenshot, see what the pipeline sees (writes nothing)</li>` +
          `<li><a href="/benchmarks/verification.html">verification.html</a> — requirement matrix, live browser runs</li>` +
          `<li><a href="/benchmarks/capture.html">capture.html</a> — capture held-out pages for bench/holdout/</li>` +
          `</ul><p style="opacity:.7;font-size:.85rem">Static file server over ` +
          `<code>${ROOT.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</code>, 127.0.0.1 only.</p></body>`,
        { "content-type": "text/html; charset=utf-8" }
      );
    }
    return end(
      404,
      `not found: ${req.url}\n\nTry /benchmarks/vision-demo.html, /benchmarks/verification.html or /benchmarks/capture.html\n`,
      { "content-type": "text/plain; charset=utf-8" }
    );
  }

  const headers = {
    "content-type": TYPES[extname(file).toLowerCase()] ?? "application/octet-stream",
    "content-length": String(stat.size),
    // Local-only tool; no reason to let another page frame it or sniff types.
    "x-content-type-options": "nosniff",
    ...(ISOLATE
      ? {
          "cross-origin-opener-policy": "same-origin",
          "cross-origin-embedder-policy": "require-corp",
        }
      : {}),
  };
  if (req.method === "HEAD") return end(200, null, headers);

  res.writeHead(200, { "cache-control": "no-store", ...headers });
  createReadStream(file).pipe(res);
});

server.on("error", (err) => {
  if (err.code === "EADDRINUSE") {
    console.error(
      `[verify:serve] port ${PORT} is already in use — another harness is probably running.\n` +
        `[verify:serve] use it, or pick another: npm run verify:serve -- --port ${PORT + 1}`
    );
    process.exitCode = 1;
    return;
  }
  throw err;
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[verify:serve] root ${ROOT}`);
  console.log(`[verify:serve] http://localhost:${PORT}/benchmarks/vision-demo.html    (interactive demo — writes nothing)`);
  console.log(`[verify:serve] http://localhost:${PORT}/benchmarks/verification.html  (requirement matrix, live runs)`);
  console.log(`[verify:serve] http://localhost:${PORT}/benchmarks/capture.html       (capture held-out pages)`);
  if (ISOLATE) {
    console.log(`[verify:serve] COOP/COEP ON — cross-origin model downloads may fail; not how the saved numbers were measured`);
  }
  console.log(`[verify:serve] 127.0.0.1 only, no auth. Ctrl+C to stop.`);
});
