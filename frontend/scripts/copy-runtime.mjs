import { copyFileSync } from "node:fs";
for (const extension of ["wasm", "mjs"]) {
  const name = "ort-wasm-simd-threaded." + extension;
  copyFileSync("node_modules/onnxruntime-web/dist/" + name, "dist/" + name);
}
