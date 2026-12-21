#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
NATIVE="$ROOT/native"
XLC="/home/antigravity/repos/xeno-lang/xlc.py"
PY="/home/antigravity/repos/.venv-xl/bin/python"
XL_RT="/home/antigravity/repos/xeno-lang/runtime"

echo "[1/5] Transpiling XL v1.5 kernels & XL v1.4 baseline..."
"$PY" "$XLC" "$NATIVE/xl_v15_bench.xl" -o "$NATIVE/xl_v15_bench_gen.c" --manifest "$NATIVE/xl_v15_bench_manifest.json"
"$PY" "$XLC" "$NATIVE/xl_v14_baseline.xl" -o "$NATIVE/xl_v14_baseline_gen.c" --manifest "$NATIVE/xl_v14_baseline_manifest.json"

# Append tiny Freivalds stats accessors for native v1.5 build
cat "$NATIVE/xl_v15_bench_gen.c" > "$NATIVE/xl_v15_bench_native.c"
cat >> "$NATIVE/xl_v15_bench_native.c" <<'EOF'

XL_EXPORT void xl_v15_reset_fv(void) { xl_reset_freivalds_stats(); }
XL_EXPORT int64_t xl_v15_fv_passed(void) { return xl_get_freivalds_passed(); }
XL_EXPORT int64_t xl_v15_fv_failed(void) { return xl_get_freivalds_failed(); }
EOF

echo "[2/5] Compiling XL v1.5 Native (AVX-512F + FMA + deterministic OpenMP)..."
gcc -shared -fPIC -O3 -mavx512f -mfma -fopenmp -fno-fast-math \
    -I"$XL_RT" "$NATIVE/xl_v15_bench_native.c" \
    -o "$NATIVE/libxl_v15_native.so" -lm

echo "[3/5] Compiling XL v1.4 Baseline (no v1.5 attrs, AVX2 + FMA, 1T)..."
gcc -shared -fPIC -O3 -mno-avx512f -mavx2 -mfma -fno-fast-math \
    -I"$XL_RT" "$NATIVE/xl_v14_baseline_gen.c" \
    -o "$NATIVE/libxl_v14_avx2.so" -lm

echo "[4/5] Compiling Hand-Written C99 AVX-512F + OpenMP Reference..."
gcc -shared -fPIC -O3 -mavx512f -mfma -fopenmp -fno-fast-math \
    "$NATIVE/xl_v15_c99_ref.c" \
    -o "$NATIVE/libxl_v15_c99_ref.so" -lm

echo "[5/5] Compiling same-source zero-import WASM32..."
clang --target=wasm32-unknown-unknown -O3 -ffreestanding -nostdlib \
    -I"$NATIVE" -c "$NATIVE/xl_v15_bench_gen.c" -o "$NATIVE/xl_v15_bench.o"
wasm-ld --no-entry --export-dynamic --allow-undefined \
    "$NATIVE/xl_v15_bench.o" -o "$NATIVE/xl_v15_bench.wasm"
rm -f "$NATIVE/xl_v15_bench.o"

echo "--- Static Verification ---"
ZMM_XL=$(objdump -d "$NATIVE/libxl_v15_native.so" | grep -c zmm || true)
VPTERN_XL=$(objdump -d "$NATIVE/libxl_v15_native.so" | grep -c vpternlogd || true)
ZMM_V14=$(objdump -d "$NATIVE/libxl_v14_avx2.so" | grep -c zmm || true)
VPTERN_V14=$(objdump -d "$NATIVE/libxl_v14_avx2.so" | grep -c vpternlogd || true)
ZMM_C99=$(objdump -d "$NATIVE/libxl_v15_c99_ref.so" | grep -c zmm || true)
VPTERN_C99=$(objdump -d "$NATIVE/libxl_v15_c99_ref.so" | grep -c vpternlogd || true)
WASM_SZ=$(stat -c%s "$NATIVE/xl_v15_bench.wasm")
echo "XL v1.4 AVX2 1T:  zmm=$ZMM_V14  vpternlogd=$VPTERN_V14"
echo "XL v1.5 native:   zmm=$ZMM_XL  vpternlogd=$VPTERN_XL"
echo "C99 hand AVX-512: zmm=$ZMM_C99  vpternlogd=$VPTERN_C99"
echo "WASM32 size:      ${WASM_SZ} bytes"
node -e "const fs=require('fs');const m=new WebAssembly.Module(fs.readFileSync('$NATIVE/xl_v15_bench.wasm'));const i=WebAssembly.Module.imports(m);const e=WebAssembly.Module.exports(m).filter(x=>x.kind==='function').map(x=>x.name);console.log('WASM imports:',i.length,'exports:',e);if(i.length!==0)process.exit(1);"
