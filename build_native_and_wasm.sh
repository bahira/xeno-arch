#!/usr/bin/env bash
# build_native_and_wasm.sh — Build native x86-64 AVX-512 shared library + zero-import freestanding wasm32 module.
set -euo pipefail
cd "$(dirname "$0")"

REPOS_ROOT="${REPOS_ROOT:-..}"
PY="${PY:-$REPOS_ROOT/.venv-xl/bin/python}"
XLC="$REPOS_ROOT/xeno-lang/xlc.py"
XENO_OSFS_CORE="$REPOS_ROOT/xeno-osfs/core"
VAEKTOR_REL="$REPOS_ROOT/Vaektor/release"

mkdir -p native/stubs

# Freestanding stubs for clang --target=wasm32
cat > native/stubs/omp.h <<'EOF'
#ifndef OMP_STUB_H
#define OMP_STUB_H
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
#endif
EOF

cat > native/stubs/stdlib.h <<'EOF'
#ifndef STDLIB_STUB_H
#define STDLIB_STUB_H
#include <stddef.h>
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline void *malloc(size_t n) { (void)n; return NULL; }
static inline void free(void *p) { (void)p; }
#endif
EOF

cat > native/stubs/string.h <<'EOF'
#ifndef STRING_STUB_H
#define STRING_STUB_H
#include <stddef.h>
void *memcpy(void *d, const void *s, size_t n);
void *memset(void *d, int c, size_t n);
void *memmove(void *d, const void *s, size_t n);
int memcmp(const void *a, const void *b, size_t n);
#endif
EOF

cat > native/stubs/stdio.h <<'EOF'
#ifndef STDIO_STUB_H
#define STDIO_STUB_H
#include <stddef.h>
#endif
EOF

cat > native/stubs/math.h <<'EOF'
#ifndef MATH_STUB_H
#define MATH_STUB_H
#define isfinite(x) __builtin_isfinite(x)
#endif
EOF

cat > native/stubs/time.h <<'EOF'
#ifndef TIME_STUB_H
#define TIME_STUB_H
#define CLOCK_MONOTONIC 1
struct timespec { long long tv_sec; long tv_nsec; };
static inline int clock_gettime(int clk, struct timespec *ts) { (void)clk; ts->tv_sec = 0; ts->tv_nsec = 0; return 0; }
#endif
EOF

echo "=== 1. Compiling XL kernels (xeno_arch_kernels.xl -> C99) ==="
"$PY" "$XLC" native/xeno_arch_kernels.xl -o native/xeno_arch_kernels_xl.c

echo "=== 2. Building native x86-64 AVX-512 shared library (native/libxeno_arch.so) ==="
clang -O3 -march=native -fPIC -c "$VAEKTOR_REL/vaektor.c" -o native/vaektor_native.o
clang -O3 -march=native -shared -fPIC \
  -I native -I "$XENO_OSFS_CORE" \
  -idirafter "$VAEKTOR_REL" \
  native/xeno_arch_native.c \
  native/xeno_arch_kernels_xl.c \
  native/vaektor_native.o \
  -lm \
  -o native/libxeno_arch.so

echo "=== Checking vpternlogd in native/libxeno_arch.so ==="
VP_COUNT=$(objdump -d native/libxeno_arch.so | grep -c vpternlog || true)
echo "vpternlog instructions found in libxeno_arch.so: $VP_COUNT"

echo "=== 3. Building zero-import freestanding wasm32 module (native/xeno_arch.wasm) ==="
clang --target=wasm32 -O3 -ffreestanding -fno-builtin -nostdlib \
  -Wl,--no-entry -Wl,--export-all -Wl,--export-memory -Wl,--initial-memory=2097152 \
  -I native -I native/stubs -I "$XENO_OSFS_CORE" \
  native/xeno_arch_wasm.c \
  native/xeno_arch_kernels_xl.c \
  native/wasm_libc.c \
  -o native/xeno_arch.wasm

echo "=== 4. Verifying zero imports & exports in Node.js ==="
node -e '
const fs = require("fs");
const bytes = fs.readFileSync("native/xeno_arch.wasm");
const mod = new WebAssembly.Module(bytes);
const imps = WebAssembly.Module.imports(mod);
const exps = WebAssembly.Module.exports(mod).map(e => e.name);
console.log(`xeno_arch.wasm: ${bytes.length} bytes, ${imps.length} imports, ${exps.length} exports`);
if (imps.length !== 0) {
  console.error("ERROR: unexpected imports:", imps);
  process.exit(1);
}
console.log("exports:", exps.join(", "));
'

ls -lh native/libxeno_arch.so native/xeno_arch.wasm
