#!/usr/bin/env bash
# build_b11_quantum.sh — Build portable C11 .so + 12th zero-import freestanding WASM32 binary for B11 QUANTUM-THERMO-EBM.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1. Build native portable C11 shared library ==="
gcc -O3 -shared -fPIC -std=c11 -Wall -Wextra -Werror \
  native/xib4_quantum_thermo.c -o native/libxib4_quantum_thermo.so

echo "=== 2. Build zero-import freestanding WASM32 module ==="
clang --target=wasm32 -O3 -ffreestanding -fno-builtin -nostdlib \
  -Wl,--no-entry -Wl,--export-all -Wl,--export-memory -Wl,--initial-memory=16777216 \
  native/xib4_quantum_thermo.c native/wasm_libc.c -o native/xib4_quantum_thermo.wasm

echo "=== 3. Verify ZERO imports in Node.js ==="
node -e '
const fs = require("fs");
const bytes = fs.readFileSync("native/xib4_quantum_thermo.wasm");
const mod = new WebAssembly.Module(bytes);
const imps = WebAssembly.Module.imports(mod);
const exps = WebAssembly.Module.exports(mod).map(e => e.name);
console.log(`xib4_quantum_thermo.wasm: ${bytes.length} B, ${imps.length} imports, exports=${exps.join(", ")}`);
if (imps.length !== 0) {
  console.error("ERROR: non-zero imports:", imps);
  process.exit(1);
}
'
ls -lh native/libxib4_quantum_thermo.so native/xib4_quantum_thermo.wasm
