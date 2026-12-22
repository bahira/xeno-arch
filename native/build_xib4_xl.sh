#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NATIVE="$ROOT/native"
RESULTS="$ROOT/results"
LEAN_DIR="$RESULTS/lean4"
XLC="/home/antigravity/repos/xeno-lang/xlc.py"
XL_RT="/home/antigravity/repos/xeno-lang/runtime"
KERNEL_FORGE="/home/antigravity/repos/kernel-forge"
PY="/home/antigravity/repos/.venv-xl/bin/python"

mkdir -p "$LEAN_DIR"

TMP_GEN="$(mktemp /tmp/xib4_unified_gen_XXXXXX.c)"
TMP_NAT="$(mktemp /tmp/xib4_unified_nat_XXXXXX.c)"
TMP_MAN="$(mktemp /tmp/xib4_unified_man_XXXXXX.json)"
trap 'rm -f "$TMP_GEN" "$TMP_NAT" "$TMP_MAN"' EXIT

echo "[1/3] Transpiling native/xib4_unified.xl with xlc v1.6 (XL_AVX512=1)..."
XL_AVX512=1 "$PY" "$XLC" "$NATIVE/xib4_unified.xl" -o "$TMP_GEN" --manifest "$TMP_MAN"

# Append Freivalds stats accessors for native verification
cat "$TMP_GEN" > "$TMP_NAT"
cat >> "$TMP_NAT" <<'EOF'

XL_EXPORT void xib4_xl_reset_fv(void) { xl_reset_freivalds_stats(); }
XL_EXPORT int64_t xib4_xl_fv_passed(void) { return xl_get_freivalds_passed(); }
XL_EXPORT int64_t xib4_xl_fv_failed(void) { return xl_get_freivalds_failed(); }
EOF

echo "[2/3] Compiling native AVX-512 library & zero-import WASM32 SIMD128 module..."
gcc -shared -fPIC -O3 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma -fopenmp -fno-fast-math \
    -I"$XL_RT" "$TMP_NAT" \
    -o "$NATIVE/libxib4_xl_avx512.so" -lm

clang --target=wasm32 -O3 -msimd128 -ffreestanding -fno-builtin -nostdlib \
    -Wl,--no-entry -Wl,--export-all -Wl,--export-memory -Wl,--initial-memory=4194304 \
    -I"$NATIVE" -I"$NATIVE/stubs" "$TMP_GEN" \
    -o "$NATIVE/xib4_xl_simd128.wasm"

echo "[3/3] Exporting exact-rational Lean 4 Bernstein hull certificate..."
"$PY" - "$LEAN_DIR/xib4_gelu_hull.lean" "$KERNEL_FORGE" <<'PYEOF'
import sys
from fractions import Fraction
from pathlib import Path

lean_out = Path(sys.argv[1])
kf_root = Path(sys.argv[2])
if str(kf_root) not in sys.path:
    sys.path.insert(0, str(kf_root))

from kernelforge.bernstein import hull
from kernelforge.interval import Iv
from kernelforge.lean4_export import emit_bernstein_lean4, verify_certificate_integrity

# Exact rational representation of xl_spear_gelu_quintic_f32 on t in [0, 1]:
#   a = 200055340257 / 10^12, off = 1104961 / 10^8
#   x(t) = (t - 1/2) / a
#   s(t) = 6 t^5 - 15 t^4 + 10 t^3
#   p(t) = x(t) * s(t) - off = (10^12 / 200055340257) * (t - 1/2) * (10 t^3 - 15 t^4 + 6 t^5) - 1104961/10^8
a_inv = Fraction(10**12, 200055340257)
off = Fraction(1104961, 10**8)
# (t - 1/2) * (10 t^3 - 15 t^4 + 6 t^5)
#   = -5 t^3 + (10 + 15/2) t^4 + (-15 - 3) t^5 + 6 t^6
#   = -5 t^3 + (35/2) t^4 - 18 t^5 + 6 t^6
coeffs = [
    -off,
    Fraction(0),
    Fraction(0),
    a_inv * Fraction(-5, 1),
    a_inv * Fraction(35, 2),
    a_inv * Fraction(-18, 1),
    a_inv * Fraction(6, 1),
]
# Float32 rounding slack around the exact rational quintic curve
rem = Iv(Fraction(-1, 10**5), Fraction(1, 10**5))
lean_src, cert = emit_bernstein_lean4(
    "xib4_gelu_hull", coeffs, rem, Fraction(0), Fraction(1), nextra=16
)
assert verify_certificate_integrity(lean_src, cert), "Lean 4 cert integrity check failed!"
assert "sorry" not in lean_src, "Lean 4 cert contains sorry!"
assert "axiom " not in lean_src, "Lean 4 cert contains axiom!"
h_lo, h_hi = hull(coeffs, rem, Fraction(0), Fraction(1), nextra=16)
assert cert["exact_lo_str"] == str(h_lo) and cert["exact_hi_str"] == str(h_hi)
lean_out.write_text(lean_src, encoding="utf-8")
print(f"Wrote {lean_out} (bounds=[{cert['lo_float']:.6f}, {cert['hi_float']:.6f}], sha256={cert['certificate_sha256'][:16]}...)")
PYEOF

echo "--- Static Verification ---"
ZMM_CNT=$(objdump -d "$NATIVE/libxib4_xl_avx512.so" | grep -c zmm || true)
VPTERN_CNT=$(objdump -d "$NATIVE/libxib4_xl_avx512.so" | grep -c vpternlogd || true)
WASM_SZ=$(stat -c%s "$NATIVE/xib4_xl_simd128.wasm")
echo "AVX-512 native: zmm=$ZMM_CNT  vpternlogd=$VPTERN_CNT"
echo "WASM32 size:    ${WASM_SZ} bytes"
node -e "
const fs = require('fs');
const buf = fs.readFileSync('$NATIVE/xib4_xl_simd128.wasm');
const mod = new WebAssembly.Module(buf);
const imports = WebAssembly.Module.imports(mod);
const exports = WebAssembly.Module.exports(mod).filter(x => x.kind === 'function').map(x => x.name);
console.log('WASM imports:', imports.length, 'exports:', exports);
if (imports.length !== 0) process.exit(1);
"
