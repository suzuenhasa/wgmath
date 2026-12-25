// Zero-dependency Bun HTTP dev server for `wgnum`
// Serves web/ Live Arena, /examples/* runnable examples, /sdk/* ESM SDK,
// /shaders/* WGSL sources, and /oracle.json (RTX 2070 CUDA ground truth).

import { resolve, normalize } from "path";

const ROOT = resolve(import.meta.dir, "..");
const WEB_DIR = resolve(ROOT, "web");
const SHADERS_DIR = resolve(ROOT, "shaders");
const SDK_DIR = resolve(ROOT, "sdk");
const EXAMPLES_DIR = resolve(ROOT, "examples");
const ORACLE_JSON = resolve(ROOT, "benchmarks/cuda_oracle/rtx2070_oracle.json");
const ORACLE_M6_JSON = resolve(ROOT, "benchmarks/cuda_oracle/rtx2070_oracle_m6.json");
const ORACLE_M7_M10_JSON = resolve(ROOT, "benchmarks/cuda_oracle/rtx2070_oracle_m7_m10.json");

const PORT = Number(process.env.PORT ?? 8787);

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".ts": "text/plain; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wgsl": "text/plain; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
};

function mimeFor(path: string): string {
  const idx = path.lastIndexOf(".");
  return idx >= 0 ? (MIME[path.slice(idx)] ?? "application/octet-stream") : "application/octet-stream";
}

function safeJoin(base: string, rel: string): string | null {
  const cleaned = normalize(rel).replace(/^(\.\.(\/|\\|$))+/, "");
  const full = resolve(base, cleaned);
  if (!full.startsWith(base)) return null;
  return full;
}

const server = Bun.serve({
  hostname: "0.0.0.0",
  port: PORT,
  async fetch(req) {
    const url = new URL(req.url);
    const pathname = decodeURIComponent(url.pathname);

    let filePath: string | null = null;
    if (pathname === "/" || pathname === "/index.html") {
      filePath = resolve(WEB_DIR, "index.html");
    } else if (pathname === "/oracle.json") {
      filePath = ORACLE_JSON;
    } else if (pathname === "/oracle_m6.json") {
      filePath = ORACLE_M6_JSON;
    } else if (pathname === "/oracle_m7_m10.json") {
      filePath = ORACLE_M7_M10_JSON;
    } else if (pathname === "/examples" || pathname === "/examples/") {
      filePath = resolve(EXAMPLES_DIR, "index.html");
    } else if (pathname.startsWith("/examples/")) {
      filePath = safeJoin(EXAMPLES_DIR, pathname.slice("/examples/".length));
    } else if (pathname.startsWith("/sdk/")) {
      filePath = safeJoin(SDK_DIR, pathname.slice("/sdk/".length));
    } else if (pathname.startsWith("/shaders/")) {
      filePath = safeJoin(SHADERS_DIR, pathname.slice("/shaders/".length));
    } else {
      filePath = safeJoin(WEB_DIR, pathname.slice(1));
    }

    if (!filePath) {
      return new Response("Forbidden", { status: 403 });
    }

    const file = Bun.file(filePath);
    if (!(await file.exists())) {
      return new Response(`Not found: ${pathname}`, { status: 404 });
    }

    return new Response(file, {
      headers: {
        "Content-Type": mimeFor(filePath),
        "Cache-Control": "no-store",
      },
    });
  },
});

console.log(`[wgnum] Serving Live Arena (/) & Standalone Examples (/examples/) on http://localhost:${server.port}`);
