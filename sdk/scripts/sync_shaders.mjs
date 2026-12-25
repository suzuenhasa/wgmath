#!/usr/bin/env node
// Syncs the monorepo's single-source-of-truth ../shaders/*.wgsl into sdk/shaders/
// during `npm pack` / `npm publish` (`prepack`), and cleans it up in `postpack`.
import { cpSync, rmSync, existsSync, readdirSync } from "fs";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

const here = dirname(fileURLToPath(import.meta.url));
const sdkDir = resolve(here, "..");
const srcShaders = resolve(sdkDir, "../shaders");
const dstShaders = resolve(sdkDir, "shaders");
const rustShaders = resolve(sdkDir, "../rust/shaders");

const cmd = process.argv[2] || "copy";

function countWgsl(dir) {
  let n = 0;
  for (const ent of readdirSync(dir, { withFileTypes: true })) {
    const p = resolve(dir, ent.name);
    if (ent.isDirectory()) n += countWgsl(p);
    else if (ent.name.endsWith(".wgsl")) n++;
  }
  return n;
}

if (cmd === "copy") {
  if (!existsSync(srcShaders)) {
    throw new Error(`Missing monorepo shaders directory: ${srcShaders}`);
  }
  rmSync(dstShaders, { recursive: true, force: true });
  cpSync(srcShaders, dstShaders, {
    recursive: true,
    filter: (s) => !s.includes(".DS_Store"),
  });
  console.log(`[wgnum prepack] Bundled ${countWgsl(dstShaders)} WGSL shaders into sdk/shaders/`);
} else if (cmd === "sync-rust") {
  if (!existsSync(srcShaders)) {
    throw new Error(`Missing monorepo shaders directory: ${srcShaders}`);
  }
  rmSync(rustShaders, { recursive: true, force: true });
  cpSync(srcShaders, rustShaders, {
    recursive: true,
    filter: (s) => !s.includes(".DS_Store"),
  });
  console.log(`[wgnum sync-rust] Synced ${countWgsl(rustShaders)} WGSL shaders into rust/shaders/`);
} else if (cmd === "clean") {
  rmSync(dstShaders, { recursive: true, force: true });
  console.log("[wgnum postpack] Cleaned temporary sdk/shaders/ staging copy");
} else {
  console.error(`Unknown command: ${cmd} (expected 'copy', 'sync-rust', or 'clean')`);
  process.exit(1);
}
