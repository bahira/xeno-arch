#!/usr/bin/env bash
# build_vtrain.sh — Build native AVX-512F + deterministic OpenMP verified training engine
# and zero-import freestanding wasm32 live verified training module.
set -euo pipefail
cd "$(dirname "$0")"

REPOS_ROOT="${REPOS_ROOT:-..}"
XENO_OSFS_CORE="$REPOS_ROOT/xeno-osfs/core"
SPEARVM_INC="$REPOS_ROOT/SpearVM/include"

echo "=== 1. Building native AVX-512F + OpenMP libxeno_vtrain.so (gcc -fno-fast-math) ==="
gcc -O3 -march=native -fno-fast-math -fopenmp -shared -fPIC -Wall -Wextra \
  -I "$XENO_OSFS_CORE" -I "$SPEARVM_INC" \
  native/xeno_vtrain.c -lm -o native/libxeno_vtrain.so

ZMM_COUNT=$(objdump -d native/libxeno_vtrain.so | grep -c '%zmm' || true)
echo "AVX-512 zmm instructions in libxeno_vtrain.so: $ZMM_COUNT"
if [ "$ZMM_COUNT" -eq 0 ]; then
  echo "WARNING: 0 zmm instructions detected!"
fi

echo "=== 1b. Building PHOTON-OMEGA Dual AABB∩Ball native/libxeno_synergies.so ==="
gcc -O3 -march=native -fno-fast-math -fopenmp -shared -fPIC -Wall -Wextra \
  native/xeno_synergies.c -lm -o native/libxeno_synergies.so
SYN_ZMM=$(objdump -d native/libxeno_synergies.so | grep -c '%zmm' || true)
echo "AVX-512 zmm instructions in libxeno_synergies.so: $SYN_ZMM"

echo "=== 2. Building zero-import freestanding wasm32 (native/xeno_vtrain.wasm) ==="
clang --target=wasm32 -O3 -ffreestanding -fno-builtin -nostdlib \
  -Wl,--no-entry -Wl,--export-all -Wl,--export-memory -Wl,--initial-memory=4194304 \
  -I native/stubs -I "$XENO_OSFS_CORE" \
  native/xeno_vtrain_wasm.c native/wasm_libc.c \
  -o native/xeno_vtrain.wasm

echo "=== 3. Verifying zero imports & size in Node.js ==="
node -e '
const fs = require("fs");
const bytes = fs.readFileSync("native/xeno_vtrain.wasm");
const mod = new WebAssembly.Module(bytes);
const imps = WebAssembly.Module.imports(mod);
const exps = WebAssembly.Module.exports(mod).map(e => e.name);
console.log(`xeno_vtrain.wasm: ${bytes.length} bytes, ${imps.length} imports, ${exps.length} exports`);
if (imps.length !== 0) {
  console.error("ERROR: unexpected imports:", imps);
  process.exit(1);
}
console.log("exports:", exps.filter(x => x.startsWith("wasm_")).join(", "));
'

ls -lh native/libxeno_vtrain.so native/libxeno_synergies.so native/xeno_vtrain.wasm
