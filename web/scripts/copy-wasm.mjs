import fs from "node:fs";
import path from "node:path";

const distDir = path.join(process.cwd(), "node_modules", "onnxruntime-web", "dist");
const outDir = path.join(process.cwd(), "public", "wasm");

if (!fs.existsSync(distDir)) {
  console.warn("[copy-wasm] onnxruntime-web/dist not found, skipping copy.");
  process.exit(0);
}

// Keep only standard WASM runtime files (saves ~80 MB vs copying jsep/jspi/asyncify variants)
const NEEDED_FILES = new Set([
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
]);

if (fs.existsSync(outDir)) {
  fs.rmSync(outDir, { recursive: true, force: true });
}
fs.mkdirSync(outDir, { recursive: true });

for (const file of fs.readdirSync(distDir)) {
  if (NEEDED_FILES.has(file)) {
    fs.copyFileSync(path.join(distDir, file), path.join(outDir, file));
  }
}
console.log("[copy-wasm] Copied minimal WASM runtime assets to public/wasm/");
