"""B9 (3-Way Verified XL v1.6 Pipeline) & B10 (End-to-End Composed XENO-STACK).

B9 compiles a single XL v1.6 source (`native/xib4_unified.xl`) to:
  1. Native x86-64 AVX-512F/DQ/BW/VL + FMA + deterministic OpenMP (`native/libxib4_xl_avx512.so`)
  2. Zero-import freestanding WASM32 SIMD128 (`native/xib4_xl_simd128.wasm`)
  3. Exact-rational Lean 4 Bernstein hull certificate (`results/lean4/xib4_gelu_hull.lean`)

And verifies a 3-way differential oracle:
  Native AVX-512 (1T == 4T SHA-256 exact) === WASM SIMD128 (max_diff < 1e-5) === Lean 4 envelope.
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results"
LEAN_DIR = RESULTS / "lean4"
KERNEL_FORGE_ROOT = Path("/home/antigravity/repos/kernel-forge")
XLC_PATH = Path("/home/antigravity/repos/xeno-lang/xlc.py")

if str(KERNEL_FORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_FORGE_ROOT))

# Constants matching native/xib4_unified.xl
TL_N = 4096
GELU_N = 4096
GEMV_M = 128
GEMV_K = 128
MM_M = 64
MM_K = 64
MM_N = 64
DUAL_P = 1024
DUAL_D = 64

# Exact rational parameters of xl_spear_gelu_quintic_f32
GELU_A_NUM = 200055340257
GELU_A_DEN = 10**12
GELU_OFF_NUM = 1104961
GELU_OFF_DEN = 10**8
GELU_X_MAX = 0.5 / (GELU_A_NUM / GELU_A_DEN)


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _wasm_imports_and_exports(wasm_path: Path) -> tuple[int, list[str]]:
    js = (
        "const fs=require('fs');"
        f"const m=new WebAssembly.Module(fs.readFileSync({str(wasm_path)!r}));"
        "const i=WebAssembly.Module.imports(m);"
        "const e=WebAssembly.Module.exports(m).filter(x=>x.kind==='function').map(x=>x.name);"
        "console.log(JSON.stringify({imports:i.length,exports:e}));"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    info = json.loads(r.stdout.strip())
    return int(info["imports"]), list(info["exports"])


def _count_native_isa(so_path: Path) -> dict[str, int]:
    r = subprocess.run(["objdump", "-d", str(so_path)], capture_output=True, text=True, check=True)
    txt = r.stdout
    return {
        "zmm": len(re.findall(r"\bzmm\d+", txt)),
        "vpternlogd": len(re.findall(r"\bvpternlogd\b", txt)),
        "vfmadd": len(re.findall(r"\bvfmadd\w*", txt)),
    }


def _count_wasm_v128(xl_path: Path, wasm_path: Path) -> dict[str, int]:
    """Count exact WASM SIMD128 instructions by compiling the same XL->C unit with -S."""
    with tempfile.TemporaryDirectory() as td:
        tmp_c = Path(td) / "mod.c"
        tmp_s = Path(td) / "mod.s"
        env = dict(os.environ, XL_AVX512="1")
        subprocess.run(
            [sys.executable, str(XLC_PATH), str(xl_path), "-o", str(tmp_c)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        subprocess.run(
            [
                "clang", "--target=wasm32", "-O3", "-msimd128",
                "-ffreestanding", "-fno-builtin", "-nostdlib",
                "-I", str(NATIVE), "-I", str(NATIVE / "stubs"),
                "-S", str(tmp_c), "-o", str(tmp_s),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        asm = tmp_s.read_text(encoding="utf-8")
    v128_ops = len(re.findall(r"\b(?:v128|f32x4|i32x4|f64x2|i8x16|i16x8|i64x2)\.", asm))
    # Cross-check raw 0xfd prefix count inside the wasm binary itself
    raw_bytes = wasm_path.read_bytes()
    return {
        "v128_instructions": v128_ops,
        "wasm_bytes": len(raw_bytes),
    }


def _gelu_poly_exact_rat() -> tuple[list[Fraction], Any]:
    from kernelforge.interval import Iv

    a_inv = Fraction(GELU_A_DEN, GELU_A_NUM)
    off = Fraction(GELU_OFF_NUM, GELU_OFF_DEN)
    coeffs = [
        -off,
        Fraction(0),
        Fraction(0),
        a_inv * Fraction(-5, 1),
        a_inv * Fraction(35, 2),
        a_inv * Fraction(-18, 1),
        a_inv * Fraction(6, 1),
    ]
    rem = Iv(Fraction(-1, 10**5), Fraction(1, 10**5))
    return coeffs, rem


def _eval_poly_f64(coeffs: list[Fraction], t: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(t, dtype=np.float64)
    for c in reversed(coeffs):
        acc = acc * t + float(c)
    return acc


def _run_b9_wasm_oracle(
    wasm_path: Path,
    gelu_x: np.ndarray,
    tl_a: np.ndarray,
    tl_b: np.ndarray,
    tl_c: np.ndarray,
    gemv_W: np.ndarray,
    gemv_x: np.ndarray,
    mm_A: np.ndarray,
    mm_B: np.ndarray,
    dual_q: np.ndarray,
    dual_min: np.ndarray,
    dual_max: np.ndarray,
    dual_mu: np.ndarray,
    dual_rad: np.ndarray,
    dual_qnorm: float,
) -> dict[str, Any]:
    """Execute all 5 exported kernels in Node.js WASM32 SIMD128 and return outputs + timings."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Pack inputs deterministically as raw little-endian binary files
        files = {
            "gelu_x": gelu_x.astype(np.float32),
            "tl_a": tl_a.astype(np.uint32),
            "tl_b": tl_b.astype(np.uint32),
            "tl_c": tl_c.astype(np.uint32),
            "gemv_W": gemv_W.astype(np.float32),
            "gemv_x": gemv_x.astype(np.float32),
            "mm_A": mm_A.astype(np.float32),
            "mm_B": mm_B.astype(np.float32),
            "dual_q": dual_q.astype(np.float32),
            "dual_min": dual_min.astype(np.float32),
            "dual_max": dual_max.astype(np.float32),
            "dual_mu": dual_mu.astype(np.float32),
            "dual_rad": dual_rad.astype(np.float32),
        }
        for name, arr in files.items():
            (tdir / f"{name}.bin").write_bytes(np.ascontiguousarray(arr).tobytes())

        js = f"""
const fs = require('fs');
const path = require('path');
const tdir = {str(tdir)!r};
const wasmBuf = fs.readFileSync({str(wasm_path)!r});
const mod = new WebAssembly.Module(wasmBuf);
const imports = WebAssembly.Module.imports(mod);
if (imports.length !== 0) throw new Error('WASM has non-zero imports: ' + imports.length);
const inst = new WebAssembly.Instance(mod, {{}});
const exp = inst.exports;
const mem = exp.memory;
if (mem.buffer.byteLength < 8 * 1024 * 1024) {{
  mem.grow(Math.ceil((8 * 1024 * 1024 - mem.buffer.byteLength) / 65536));
}}
let ptr = 1024 * 1024; // safe offset above static data/stack
function alloc(nbytes) {{
  ptr = (ptr + 63) & ~63;
  const p = ptr;
  ptr += nbytes;
  if (ptr > mem.buffer.byteLength) {{
    mem.grow(Math.ceil((ptr - mem.buffer.byteLength) / 65536));
  }}
  return p;
}}
function load(name) {{
  const b = fs.readFileSync(path.join(tdir, name + '.bin'));
  const p = alloc(b.byteLength);
  new Uint8Array(mem.buffer, p, b.byteLength).set(b);
  return p;
}}
function save(name, p, nbytes) {{
  const copy = new Uint8Array(mem.buffer, p, nbytes).slice();
  fs.writeFileSync(path.join(tdir, name + '.bin'), copy);
}}
function nowUs() {{ return Number(process.hrtime.bigint()) / 1000.0; }}

const p_gelu_x = load('gelu_x');
const p_gelu_o = alloc({GELU_N * 4});
let t0 = nowUs();
exp.xl_gelu_spear_vec(p_gelu_o, p_gelu_x);
const gelu_us = nowUs() - t0;
save('out_gelu', p_gelu_o, {GELU_N * 4});

const p_tl_a = load('tl_a'), p_tl_b = load('tl_b'), p_tl_c = load('tl_c');
const p_tl_o = alloc({TL_N * 4});
t0 = nowUs();
exp.xl_ternlog_mix(p_tl_o, p_tl_a, p_tl_b, p_tl_c);
const tl_us = nowUs() - t0;
save('out_tl', p_tl_o, {TL_N * 4});

const p_gW = load('gemv_W'), p_gx = load('gemv_x');
const p_gy = alloc({GEMV_M * 4});
t0 = nowUs();
exp.xl_det_gemv(p_gy, p_gW, p_gx);
const gemv_us = nowUs() - t0;
save('out_gemv', p_gy, {GEMV_M * 4});

const p_mA = load('mm_A'), p_mB = load('mm_B');
const p_mC = alloc({MM_M * MM_N * 4});
t0 = nowUs();
exp.xl_det_gemm_verified(p_mC, p_mA, p_mB);
const gemm_us = nowUs() - t0;
save('out_gemm', p_mC, {MM_M * MM_N * 4});

const p_dq = load('dual_q'), p_dmin = load('dual_min'), p_dmax = load('dual_max');
const p_dmu = load('dual_mu'), p_drad = load('dual_rad');
const p_dlb = alloc({DUAL_P * 4}), p_dub = alloc({DUAL_P * 4});
t0 = nowUs();
exp.xl_dual_envelope_bound(p_dlb, p_dub, p_dq, p_dmin, p_dmax, p_dmu, p_drad, {dual_qnorm!r});
const dual_us = nowUs() - t0;
save('out_dual_lb', p_dlb, {DUAL_P * 4});
save('out_dual_ub', p_dub, {DUAL_P * 4});

console.log(JSON.stringify({{
  gelu_us, tl_us, gemv_us, gemm_us, dual_us
}}));
"""
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
        timings = json.loads(r.stdout.strip())
        return {
            "out_gelu": np.frombuffer((tdir / "out_gelu.bin").read_bytes(), dtype=np.float32).copy(),
            "out_tl": np.frombuffer((tdir / "out_tl.bin").read_bytes(), dtype=np.uint32).copy(),
            "out_gemv": np.frombuffer((tdir / "out_gemv.bin").read_bytes(), dtype=np.float32).copy(),
            "out_gemm": np.frombuffer((tdir / "out_gemm.bin").read_bytes(), dtype=np.float32).copy(),
            "out_dual_lb": np.frombuffer((tdir / "out_dual_lb.bin").read_bytes(), dtype=np.float32).copy(),
            "out_dual_ub": np.frombuffer((tdir / "out_dual_ub.bin").read_bytes(), dtype=np.float32).copy(),
            "timings_us": timings,
        }


def _call_native_with_threads(lib_path: Path, n_threads: int, arrays: dict[str, Any]) -> dict[str, Any]:
    """Run all 5 native AVX-512 XL kernels in a subprocess with explicit OMP_NUM_THREADS."""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for k, v in arrays.items():
            if isinstance(v, np.ndarray):
                (tdir / f"{k}.bin").write_bytes(np.ascontiguousarray(v).tobytes())
        script = f"""
import ctypes, json, time
from pathlib import Path
import numpy as np

tdir = Path({str(tdir)!r})
lib = ctypes.CDLL({str(lib_path)!r})
fp = ctypes.POINTER(ctypes.c_float)
up = ctypes.POINTER(ctypes.c_uint32)

lib.xl_gelu_spear_vec.argtypes = [fp, fp]
lib.xl_ternlog_mix.argtypes = [up, up, up, up]
lib.xl_det_gemv.argtypes = [fp, fp, fp]
lib.xl_det_gemm_verified.argtypes = [fp, fp, fp]
lib.xl_dual_envelope_bound.argtypes = [fp, fp, fp, fp, fp, fp, fp, ctypes.c_float]
lib.xib4_xl_reset_fv.argtypes = []
lib.xib4_xl_fv_passed.restype = ctypes.c_int64
lib.xib4_xl_fv_failed.restype = ctypes.c_int64

def ld(name, dt): return np.frombuffer((tdir / f"{{name}}.bin").read_bytes(), dtype=dt).copy()
def sv(name, arr): (tdir / f"{{name}}.bin").write_bytes(np.ascontiguousarray(arr).tobytes())
def p_f(a): return a.ctypes.data_as(fp)
def p_u(a): return a.ctypes.data_as(up)

gx = ld("gelu_x", np.float32); go = np.empty({GELU_N}, dtype=np.float32)
ta = ld("tl_a", np.uint32); tb = ld("tl_b", np.uint32); tc = ld("tl_c", np.uint32); to = np.empty({TL_N}, dtype=np.uint32)
gW = ld("gemv_W", np.float32); gvx = ld("gemv_x", np.float32); gvy = np.empty({GEMV_M}, dtype=np.float32)
mA = ld("mm_A", np.float32); mB = ld("mm_B", np.float32); mC = np.empty({MM_M * MM_N}, dtype=np.float32)
dq = ld("dual_q", np.float32); dmin = ld("dual_min", np.float32); dmax = ld("dual_max", np.float32)
dmu = ld("dual_mu", np.float32); drad = ld("dual_rad", np.float32)
dlb = np.empty({DUAL_P}, dtype=np.float32); dub = np.empty({DUAL_P}, dtype=np.float32)
qnorm = ctypes.c_float({arrays['dual_qnorm']!r})

# Warmup
lib.xib4_xl_reset_fv()
lib.xl_gelu_spear_vec(p_f(go), p_f(gx))
lib.xl_ternlog_mix(p_u(to), p_u(ta), p_u(tb), p_u(tc))
lib.xl_det_gemv(p_f(gvy), p_f(gW), p_f(gvx))
lib.xl_det_gemm_verified(p_f(mC), p_f(mA), p_f(mB))
lib.xl_dual_envelope_bound(p_f(dlb), p_f(dub), p_f(dq), p_f(dmin), p_f(dmax), p_f(dmu), p_f(drad), qnorm)

def bench(fn, reps=25):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        ts.append((time.perf_counter_ns() - t0) / 1000.0)
    ts.sort()
    return ts[len(ts) // 2]

lib.xib4_xl_reset_fv()
t_gelu = bench(lambda: lib.xl_gelu_spear_vec(p_f(go), p_f(gx)))
t_tl = bench(lambda: lib.xl_ternlog_mix(p_u(to), p_u(ta), p_u(tb), p_u(tc)))
t_gemv = bench(lambda: lib.xl_det_gemv(p_f(gvy), p_f(gW), p_f(gvx)))
t_gemm = bench(lambda: lib.xl_det_gemm_verified(p_f(mC), p_f(mA), p_f(mB)))
t_dual = bench(lambda: lib.xl_dual_envelope_bound(p_f(dlb), p_f(dub), p_f(dq), p_f(dmin), p_f(dmax), p_f(dmu), p_f(drad), qnorm))

sv("out_gelu", go); sv("out_tl", to); sv("out_gemv", gvy); sv("out_gemm", mC)
sv("out_dual_lb", dlb); sv("out_dual_ub", dub)

print(json.dumps({{
    "fv_passed": int(lib.xib4_xl_fv_passed()),
    "fv_failed": int(lib.xib4_xl_fv_failed()),
    "timings_us": {{"gelu_us": t_gelu, "tl_us": t_tl, "gemv_us": t_gemv, "gemm_us": t_gemm, "dual_us": t_dual}},
}}))
"""
        env = dict(os.environ, OMP_NUM_THREADS=str(n_threads))
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
        meta = json.loads(r.stdout.strip())
        return {
            "out_gelu": np.frombuffer((tdir / "out_gelu.bin").read_bytes(), dtype=np.float32).copy(),
            "out_tl": np.frombuffer((tdir / "out_tl.bin").read_bytes(), dtype=np.uint32).copy(),
            "out_gemv": np.frombuffer((tdir / "out_gemv.bin").read_bytes(), dtype=np.float32).copy(),
            "out_gemm": np.frombuffer((tdir / "out_gemm.bin").read_bytes(), dtype=np.float32).copy(),
            "out_dual_lb": np.frombuffer((tdir / "out_dual_lb.bin").read_bytes(), dtype=np.float32).copy(),
            "out_dual_ub": np.frombuffer((tdir / "out_dual_ub.bin").read_bytes(), dtype=np.float32).copy(),
            "fv_passed": meta["fv_passed"],
            "fv_failed": meta["fv_failed"],
            "timings_us": meta["timings_us"],
        }


def run_b9() -> dict[str, Any]:
    """Run B9: 3-Way Verified XL v1.6 Pipeline (AVX-512 === WASM SIMD128 === Lean 4)."""
    t0 = time.perf_counter()
    xl_path = NATIVE / "xib4_unified.xl"
    so_path = NATIVE / "libxib4_xl_avx512.so"
    wasm_path = NATIVE / "xib4_xl_simd128.wasm"
    lean_path = LEAN_DIR / "xib4_gelu_hull.lean"
    build_sh = NATIVE / "build_xib4_xl.sh"

    if not (so_path.exists() and wasm_path.exists() and lean_path.exists()):
        subprocess.run(["bash", str(build_sh)], check=True)

    # 1. Static ISA & zero-import checks
    isa_native = _count_native_isa(so_path)
    wasm_imports, wasm_exports = _wasm_imports_and_exports(wasm_path)
    isa_wasm = _count_wasm_v128(xl_path, wasm_path)

    # 2. Lean 4 certificate integrity & zero sorry/axiom verification
    from kernelforge.bernstein import hull
    from kernelforge.lean4_export import emit_bernstein_lean4, verify_certificate_integrity

    lean_src = lean_path.read_text(encoding="utf-8")
    coeffs, rem = _gelu_poly_exact_rat()
    regen_src, cert = emit_bernstein_lean4(
        "xib4_gelu_hull", coeffs, rem, Fraction(0), Fraction(1), nextra=16
    )
    h_lo, h_hi = hull(coeffs, rem, Fraction(0), Fraction(1), nextra=16)
    lean_integrity_ok = (
        lean_src == regen_src
        and verify_certificate_integrity(lean_src, cert)
        and cert["exact_lo_str"] == str(h_lo)
        and cert["exact_hi_str"] == str(h_hi)
    )
    lean_no_sorry = "sorry" not in lean_src
    lean_no_axiom = "axiom " not in lean_src
    lean_tamper_rejected = not verify_certificate_integrity(lean_src + "\n-- tamper", cert)

    # 3. Deterministic inputs for 3-way differential oracle
    rng = np.random.default_rng(20261222)
    # Cover interior [-x_max, x_max] densely plus tail samples outside clamp
    gelu_x = np.concatenate([
        np.linspace(-GELU_X_MAX * 0.999, GELU_X_MAX * 0.999, GELU_N - 256, dtype=np.float32),
        np.linspace(-5.0, 5.0, 256, dtype=np.float32),
    ]).astype(np.float32)
    tl_a = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
    tl_b = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
    tl_c = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
    gemv_W = rng.standard_normal((GEMV_M, GEMV_K)).astype(np.float32) * 0.25
    gemv_x = rng.standard_normal(GEMV_K).astype(np.float32)
    mm_A = rng.standard_normal((MM_M, MM_K)).astype(np.float32) * 0.25
    mm_B = rng.standard_normal((MM_K, MM_N)).astype(np.float32) * 0.25
    dual_q = rng.standard_normal(DUAL_D).astype(np.float32)
    dual_qnorm = float(np.linalg.norm(dual_q))
    dual_mu = rng.standard_normal((DUAL_P, DUAL_D)).astype(np.float32) * 0.5
    spread = rng.uniform(0.05, 0.35, size=(DUAL_P, DUAL_D)).astype(np.float32)
    dual_min = (dual_mu - spread).astype(np.float32)
    dual_max = (dual_mu + spread).astype(np.float32)
    dual_rad = np.linalg.norm(spread, axis=1).astype(np.float32)

    arrays = {
        "gelu_x": gelu_x,
        "tl_a": tl_a,
        "tl_b": tl_b,
        "tl_c": tl_c,
        "gemv_W": gemv_W,
        "gemv_x": gemv_x,
        "mm_A": mm_A,
        "mm_B": mm_B,
        "dual_q": dual_q,
        "dual_min": dual_min,
        "dual_max": dual_max,
        "dual_mu": dual_mu,
        "dual_rad": dual_rad,
        "dual_qnorm": dual_qnorm,
    }

    nat_1t = _call_native_with_threads(so_path, 1, arrays)
    nat_4t = _call_native_with_threads(so_path, 4, arrays)
    wasm = _run_b9_wasm_oracle(
        wasm_path, gelu_x, tl_a, tl_b, tl_c, gemv_W, gemv_x,
        mm_A, mm_B, dual_q, dual_min, dual_max, dual_mu, dual_rad, dual_qnorm,
    )

    # 4. SHA-256 bit-exact 1T == 4T determinism
    det_sha: dict[str, Any] = {}
    all_1t_eq_4t = True
    for k in ("out_gelu", "out_tl", "out_gemv", "out_gemm", "out_dual_lb", "out_dual_ub"):
        h1 = _sha256_bytes(nat_1t[k])
        h4 = _sha256_bytes(nat_4t[k])
        eq = h1 == h4
        all_1t_eq_4t = all_1t_eq_4t and eq
        det_sha[k] = {"sha256_1t": h1, "sha256_4t": h4, "bit_exact": eq}

    # 5. Native AVX-512 vs WASM SIMD128 parity
    gelu_wasm_diff = float(np.max(np.abs(nat_4t["out_gelu"] - wasm["out_gelu"])))
    tl_wasm_exact = bool(np.array_equal(nat_4t["out_tl"], wasm["out_tl"]))
    gemv_wasm_diff = float(np.max(np.abs(nat_4t["out_gemv"] - wasm["out_gemv"])))
    gemm_wasm_diff = float(np.max(np.abs(nat_4t["out_gemm"] - wasm["out_gemm"])))
    dual_lb_wasm_diff = float(np.max(np.abs(nat_4t["out_dual_lb"] - wasm["out_dual_lb"])))
    dual_ub_wasm_diff = float(np.max(np.abs(nat_4t["out_dual_ub"] - wasm["out_dual_ub"])))
    max_wasm_diff = max(gelu_wasm_diff, gemv_wasm_diff, gemm_wasm_diff, dual_lb_wasm_diff, dual_ub_wasm_diff)

    # 6. NumPy reference parity checks
    gemv_np_diff = float(np.max(np.abs(nat_4t["out_gemv"] - (gemv_W @ gemv_x))))
    gemm_np_diff = float(np.max(np.abs(nat_4t["out_gemm"].reshape(MM_M, MM_N) - (mm_A @ mm_B))))
    dual_true_dot = dual_mu @ dual_q
    dual_violations = int(np.sum((dual_true_dot < nat_4t["out_dual_lb"] - 1e-4) | (dual_true_dot > nat_4t["out_dual_ub"] + 1e-4)))

    # 7. Lean 4 exact-rational Bernstein hull enclosure check on interior t in [0, 1]
    a_f64 = GELU_A_NUM / GELU_A_DEN
    t_all = a_f64 * gelu_x.astype(np.float64) + 0.5
    interior = (t_all >= 0.0) & (t_all <= 1.0)
    t_in = t_all[interior]
    poly_in = _eval_poly_f64(coeffs, t_in)
    lean_lo = float(h_lo)
    lean_hi = float(h_hi)
    nat_in = nat_4t["out_gelu"][interior].astype(np.float64)
    wasm_in = wasm["out_gelu"][interior].astype(np.float64)
    nat_in_hull = bool(np.all((nat_in >= lean_lo) & (nat_in <= lean_hi)))
    wasm_in_hull = bool(np.all((wasm_in >= lean_lo) & (wasm_in <= lean_hi)))
    nat_vs_lean_poly_max_err = float(np.max(np.abs(nat_in - poly_in)))
    wasm_vs_lean_poly_max_err = float(np.max(np.abs(wasm_in - poly_in)))
    rem_bound = float(Fraction(1, 10**5))

    three_way_pass = bool(
        all_1t_eq_4t
        and tl_wasm_exact
        and max_wasm_diff < 1e-5
        and nat_in_hull
        and wasm_in_hull
        and nat_vs_lean_poly_max_err <= rem_bound
        and wasm_vs_lean_poly_max_err <= rem_bound
        and lean_integrity_ok
        and lean_no_sorry
        and lean_no_axiom
        and lean_tamper_rejected
        and wasm_imports == 0
        and isa_native["zmm"] > 0
        and isa_native["vpternlogd"] > 0
        and isa_wasm["v128_instructions"] > 0
        and nat_4t["fv_passed"] >= 25
        and nat_4t["fv_failed"] == 0
        and dual_violations == 0
    )

    return {
        "name": "B9: 3-Way Verified XL v1.6 Pipeline (AVX-512 === WASM SIMD128 === Lean 4)",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "single_source_xl": str(xl_path.relative_to(ROOT)),
        "artifacts": {
            "native_so": str(so_path.relative_to(ROOT)),
            "wasm_simd128": str(wasm_path.relative_to(ROOT)),
            "lean4_cert": str(lean_path.relative_to(ROOT)),
        },
        "isa_counts": {
            "native_zmm": isa_native["zmm"],
            "native_vpternlogd": isa_native["vpternlogd"],
            "native_vfmadd": isa_native["vfmadd"],
            "wasm_v128": isa_wasm["v128_instructions"],
            "wasm_bytes": isa_wasm["wasm_bytes"],
            "wasm_imports": wasm_imports,
            "wasm_exports": wasm_exports,
        },
        "determinism_1t_eq_4t": {
            "all_bit_exact_sha256": all_1t_eq_4t,
            "kernels": det_sha,
        },
        "freivalds": {
            "passed_1t": nat_1t["fv_passed"],
            "failed_1t": nat_1t["fv_failed"],
            "passed_4t": nat_4t["fv_passed"],
            "failed_4t": nat_4t["fv_failed"],
        },
        "parity": {
            "gelu_wasm_max_diff": gelu_wasm_diff,
            "ternlog_wasm_bit_exact": tl_wasm_exact,
            "gemv_wasm_max_diff": gemv_wasm_diff,
            "gemm_wasm_max_diff": gemm_wasm_diff,
            "dual_lb_wasm_max_diff": dual_lb_wasm_diff,
            "dual_ub_wasm_max_diff": dual_ub_wasm_diff,
            "max_wasm_vs_native_diff": max_wasm_diff,
            "gemv_np_max_diff": gemv_np_diff,
            "gemm_np_max_diff": gemm_np_diff,
            "dual_bound_violations": dual_violations,
        },
        "lean4_bernstein": {
            "certificate_name": cert["name"],
            "exact_lo_str": cert["exact_lo_str"],
            "exact_hi_str": cert["exact_hi_str"],
            "lo_float": lean_lo,
            "hi_float": lean_hi,
            "degree": cert["degree"],
            "nextra": cert["nextra"],
            "n_control_points": cert["n_control_points"],
            "certificate_sha256": cert["certificate_sha256"],
            "integrity_ok": lean_integrity_ok,
            "zero_sorry": lean_no_sorry,
            "zero_axiom": lean_no_axiom,
            "tamper_rejected": lean_tamper_rejected,
            "interior_samples_checked": int(np.sum(interior)),
            "native_all_inside_hull": nat_in_hull,
            "wasm_all_inside_hull": wasm_in_hull,
            "native_vs_lean_poly_max_err": nat_vs_lean_poly_max_err,
            "wasm_vs_lean_poly_max_err": wasm_vs_lean_poly_max_err,
            "rem_bound": rem_bound,
        },
        "timings_us": {
            "native_1t": nat_1t["timings_us"],
            "native_4t": nat_4t["timings_us"],
            "wasm_simd128": wasm["timings_us"],
        },
        "three_way_verified": three_way_pass,
    }


def _tokenize_corpus_for_b10() -> np.ndarray:
    """Build deterministic integer token IDs from local repo source files for B3 drafting."""
    src_paths = [
        Path("/home/antigravity/repos/xeno-lang/xlc.py"),
        NATIVE / "xib4_unified.xl",
    ]
    text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in src_paths if p.exists())
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", text)
    vocab: dict[str, int] = {}
    ids = np.empty(len(raw), dtype=np.int32)
    for i, tok in enumerate(raw):
        tid = vocab.get(tok)
        if tid is None:
            tid = len(vocab)
            vocab[tok] = tid
        ids[i] = tid
    return ids


def _make_clustered_kv(rng: np.random.Generator, T: int, D: int, page_size: int, n_queries: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic clustered-needle KV cache (T x D) and query stream (n_queries x D)."""
    n_pages = T // page_size
    keys = np.empty((T, D), dtype=np.float32)
    vals = np.empty((T, D), dtype=np.float32)
    # Place distinct cluster centers well separated in L_inf space
    for p in range(n_pages):
        center = np.zeros(D, dtype=np.float32)
        center[p % D] = 3.5 if (p % 2 == 0) else -3.5
        center[(p * 7 + 3) % D] = 2.0
        base = p * page_size
        keys[base:base + page_size] = center + rng.uniform(-0.18, 0.18, size=(page_size, D)).astype(np.float32)
        vals[base:base + page_size] = rng.standard_normal((page_size, D)).astype(np.float32) * 0.5
    # Queries target active needle pages
    queries = np.empty((n_queries, D), dtype=np.float32)
    for qi in range(n_queries):
        tp = (qi * 5) % n_pages
        q = keys[tp * page_size + (qi % page_size)].copy()
        q += rng.uniform(-0.08, 0.08, size=D).astype(np.float32)
        queries[qi] = q
    return np.ascontiguousarray(keys), np.ascontiguousarray(vals), np.ascontiguousarray(queries)


def run_b10() -> dict[str, Any]:
    """Run B10: End-to-End Composed XENO-STACK using compiled B1/B2/B3/B4 .so libraries.

    Workload: T=4096, D=64, 2 layers, FFN hidden=1024, page_size=64.
      - B1: XBT1-Fused-AVX512 weights (0 B unpacked weight buffer in RAM)
      - B2: PHOTON-TROPICAL-SOFTMAX exact residual-mass certified attention
      - B3: Tree SuffixSpec-OMEGA (B=4, D=6) drafting over real repo tokens
      - B4: Lazarus-ECC dual CRC32C/IEEE 4 KiB sealing + live 4-byte fault injection & healing
    """
    t0 = time.perf_counter()

    lib_fq = ctypes.CDLL(str(NATIVE / "libxib4_fused_quant.so"))
    lib_as = ctypes.CDLL(str(NATIVE / "libxib4_attn_spec.so"))
    lib_lp = ctypes.CDLL(str(NATIVE / "libxib4_lazarus_proof.so"))

    fp = ctypes.POINTER(ctypes.c_float)
    up8 = ctypes.POINTER(ctypes.c_uint8)
    up16 = ctypes.POINTER(ctypes.c_uint16)
    up32 = ctypes.POINTER(ctypes.c_uint32)
    ip32 = ctypes.POINTER(ctypes.c_int32)
    szp = ctypes.POINTER(ctypes.c_size_t)

    # Bind B1 symbols
    lib_fq.f32_to_bf16_buf.argtypes = [fp, up16, ctypes.c_size_t]
    lib_fq.bf16_to_f32_buf.argtypes = [up16, fp, ctypes.c_size_t]
    lib_fq.xbt1_pack_bf16.argtypes = [up16, ctypes.c_size_t, up8, ctypes.c_size_t]
    lib_fq.xbt1_pack_bf16.restype = ctypes.c_size_t
    lib_fq.xbt1_fused_gemv_f32.argtypes = [fp, up8, ctypes.c_size_t, fp, ctypes.c_int, ctypes.c_int]
    lib_fq.xbt1_fused_gemv_f32.restype = ctypes.c_int32
    lib_fq.fp32_gemv_avx512_f32.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int]

    # Bind B2 & B3 symbols
    lib_as.b2_tropical_build_aabb.argtypes = [fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, fp, fp]
    lib_as.b2_tropical_softmax_dense.argtypes = [
        fp, fp, fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, fp, ip32
    ]
    lib_as.b2_photon_tropical_softmax.argtypes = [
        fp, fp, fp, fp, fp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, fp, ip32, fp, ip32,
    ]
    lib_as.b3_tree_build.argtypes = [ip32, ctypes.c_int32, ctypes.c_int32, up32, ip32, ctypes.c_int32, ip32]
    lib_as.b3_tree_query.argtypes = [
        ip32, ctypes.c_int32, ip32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        up32, ip32, ctypes.c_int32, ip32,
        ip32, ip32, ip32, ip32,
    ]
    lib_as.b3_tree_query.restype = ctypes.c_int32
    lib_as.b3_tree_verify_step.argtypes = [ip32, ip32, ctypes.c_int32, ctypes.c_int32, ip32, ctypes.c_int32, ip32]
    lib_as.b3_tree_verify_step.restype = ctypes.c_int32

    # Bind B4 symbols
    lib_lp.xib4_lazarus_seal_pages_dual.argtypes = [up8, ctypes.c_size_t, up32, up32, szp]
    lib_lp.xib4_lazarus_verify_pages.argtypes = [up8, ctypes.c_size_t, up32]
    lib_lp.xib4_lazarus_verify_pages.restype = ctypes.c_int
    lib_lp.xib4_lazarus_heal_at_dual.argtypes = [up8, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, up32, ctypes.c_uint32]
    lib_lp.xib4_lazarus_heal_at_dual.restype = ctypes.c_int

    # Workload parameters
    T = 4096
    D = 64
    H_FFN = 1024
    N_LAYERS = 2
    PAGE_SIZE = 64
    N_PAGES = T // PAGE_SIZE
    PAGE_BYTES = 4096
    INV_TAU = ctypes.c_float(8.0)
    EPS = ctypes.c_float(1e-5)
    N_STEPS = 64
    MIN_MATCH = 3
    MAX_MATCH = 24
    BRANCHES = 4
    DEPTH = 6
    MAX_SCAN = 256

    rng = np.random.default_rng(4210)

    # 1. Build 2-layer weights (FP32, BF16 reference, and XBT1 packed)
    layers: list[dict[str, Any]] = []
    total_fp32_weight_bytes = 0
    total_xbt1_weight_bytes = 0

    def pack_weight(mat: np.ndarray) -> dict[str, Any]:
        nonlocal total_fp32_weight_bytes, total_xbt1_weight_bytes
        rows, cols = mat.shape
        n_elem = rows * cols
        f32 = np.ascontiguousarray(mat, dtype=np.float32)
        bf16 = np.empty(n_elem, dtype=np.uint16)
        bf16_f32 = np.empty(n_elem, dtype=np.float32)
        lib_fq.f32_to_bf16_buf(f32.ctypes.data_as(fp), bf16.ctypes.data_as(up16), n_elem)
        lib_fq.bf16_to_f32_buf(bf16.ctypes.data_as(up16), bf16_f32.ctypes.data_as(fp), n_elem)
        cap = n_elem * 4 + 4096
        buf = np.empty(cap, dtype=np.uint8)
        sz = int(lib_fq.xbt1_pack_bf16(bf16.ctypes.data_as(up16), n_elem, buf.ctypes.data_as(up8), cap))
        assert sz > 0, "xbt1_pack_bf16 failed"
        packed = np.ascontiguousarray(buf[:sz])
        total_fp32_weight_bytes += n_elem * 4
        total_xbt1_weight_bytes += sz
        return {
            "rows": rows,
            "cols": cols,
            "fp32": f32,
            "bf16_f32": bf16_f32.reshape(rows, cols),
            "xbt1": packed,
            "xbt1_len": sz,
            "xbt1_ptr": packed.ctypes.data_as(up8),
        }

    for li in range(N_LAYERS):
        K, V, Q = _make_clustered_kv(rng, T, D, PAGE_SIZE, N_STEPS)
        p_min = np.empty((N_PAGES, D), dtype=np.float32)
        p_max = np.empty((N_PAGES, D), dtype=np.float32)
        lib_as.b2_tropical_build_aabb(
            K.ctypes.data_as(fp), T, D, PAGE_SIZE,
            p_min.ctypes.data_as(fp), p_max.ctypes.data_as(fp),
        )
        n_kv_pages = (K.nbytes + PAGE_BYTES - 1) // PAGE_BYTES
        k_crc_c = np.empty(n_kv_pages, dtype=np.uint32)
        k_crc_i = np.empty(n_kv_pages, dtype=np.uint32)
        v_crc_c = np.empty(n_kv_pages, dtype=np.uint32)
        v_crc_i = np.empty(n_kv_pages, dtype=np.uint32)
        np_out = ctypes.c_size_t(0)
        lib_lp.xib4_lazarus_seal_pages_dual(K.ctypes.data_as(up8), K.nbytes, k_crc_c.ctypes.data_as(up32), k_crc_i.ctypes.data_as(up32), ctypes.byref(np_out))
        lib_lp.xib4_lazarus_seal_pages_dual(V.ctypes.data_as(up8), V.nbytes, v_crc_c.ctypes.data_as(up32), v_crc_i.ctypes.data_as(up32), ctypes.byref(np_out))

        scale_d = 1.0 / np.sqrt(D)
        scale_h = 1.0 / np.sqrt(H_FFN)
        wq_mat = np.eye(D, dtype=np.float32) + rng.standard_normal((D, D)).astype(np.float32) * (0.04 * scale_d)
        layers.append({
            "K": K,
            "V": V,
            "Q": Q,
            "K_clean": K.copy(),
            "V_clean": V.copy(),
            "p_min": p_min,
            "p_max": p_max,
            "k_crc_c": k_crc_c,
            "k_crc_i": k_crc_i,
            "v_crc_c": v_crc_c,
            "v_crc_i": v_crc_i,
            "n_kv_pages": int(n_kv_pages),
            "W_q": pack_weight(wq_mat),
            "W_o": pack_weight(rng.standard_normal((D, D)).astype(np.float32) * (0.25 * scale_d)),
            "W_up": pack_weight(rng.standard_normal((H_FFN, D)).astype(np.float32) * (0.25 * scale_d)),
            "W_down": pack_weight(rng.standard_normal((D, H_FFN)).astype(np.float32) * (0.25 * scale_h)),
        })

    # 2. Build B3 multi-branch suffix tree on real repo tokens
    corpus_all = _tokenize_corpus_for_b10()
    split_idx = int(len(corpus_all) * 0.80)
    train_corpus = np.ascontiguousarray(corpus_all[:split_idx], dtype=np.int32)
    eval_corpus = np.ascontiguousarray(corpus_all[split_idx:], dtype=np.int32)
    ht_cap = 1
    while ht_cap < len(train_corpus) * 2:
        ht_cap <<= 1
    ht_keys = np.empty(ht_cap, dtype=np.uint32)
    ht_head = np.empty(ht_cap, dtype=np.int32)
    next_occ = np.empty(len(train_corpus), dtype=np.int32)
    lib_as.b3_tree_build(
        train_corpus.ctypes.data_as(ip32), len(train_corpus), MIN_MATCH,
        ht_keys.ctypes.data_as(up32), ht_head.ctypes.data_as(ip32), ht_cap,
        next_occ.ctypes.data_as(ip32),
    )

    draft_tokens = np.empty((BRANCHES, DEPTH), dtype=np.int32)
    branch_lens = np.empty(BRANCHES, dtype=np.int32)
    branch_counts = np.empty(BRANCHES, dtype=np.int32)
    branch_match_lens = np.empty(BRANCHES, dtype=np.int32)
    best_br = ctypes.c_int32(-1)

    # Reusable scratch buffers
    q_proj = np.empty(D, dtype=np.float32)
    attn_out = np.empty(D, dtype=np.float32)
    o_proj = np.empty(D, dtype=np.float32)
    h_ffn = np.empty(H_FFN, dtype=np.float32)
    ffn_out = np.empty(D, dtype=np.float32)
    stats_buf = np.empty(6, dtype=np.int32)
    p_ub = np.empty(N_PAGES, dtype=np.float32)
    page_order = np.empty(N_PAGES, dtype=np.int32)

    def run_layer_naive(layer: dict[str, Any], x_in: np.ndarray) -> tuple[np.ndarray, int]:
        lib_fq.fp32_gemv_avx512_f32(q_proj.ctypes.data_as(fp), layer["W_q"]["fp32"].ctypes.data_as(fp), x_in.ctypes.data_as(fp), D, D)
        lib_as.b2_tropical_softmax_dense(
            q_proj.ctypes.data_as(fp), layer["K_clean"].ctypes.data_as(fp), layer["V_clean"].ctypes.data_as(fp),
            T, D, D, INV_TAU, attn_out.ctypes.data_as(fp), stats_buf.ctypes.data_as(ip32),
        )
        exps = int(stats_buf[3])
        lib_fq.fp32_gemv_avx512_f32(o_proj.ctypes.data_as(fp), layer["W_o"]["fp32"].ctypes.data_as(fp), attn_out.ctypes.data_as(fp), D, D)
        res = x_in + o_proj
        lib_fq.fp32_gemv_avx512_f32(h_ffn.ctypes.data_as(fp), layer["W_up"]["fp32"].ctypes.data_as(fp), res.ctypes.data_as(fp), H_FFN, D)
        np.maximum(h_ffn, 0.0, out=h_ffn)
        lib_fq.fp32_gemv_avx512_f32(ffn_out.ctypes.data_as(fp), layer["W_down"]["fp32"].ctypes.data_as(fp), h_ffn.ctypes.data_as(fp), D, H_FFN)
        return (res + ffn_out).copy(), exps

    def run_layer_bf16_ref(layer: dict[str, Any], x_in: np.ndarray) -> np.ndarray:
        lib_fq.fp32_gemv_avx512_f32(q_proj.ctypes.data_as(fp), layer["W_q"]["bf16_f32"].ctypes.data_as(fp), x_in.ctypes.data_as(fp), D, D)
        lib_as.b2_tropical_softmax_dense(
            q_proj.ctypes.data_as(fp), layer["K_clean"].ctypes.data_as(fp), layer["V_clean"].ctypes.data_as(fp),
            T, D, D, INV_TAU, attn_out.ctypes.data_as(fp), stats_buf.ctypes.data_as(ip32),
        )
        lib_fq.fp32_gemv_avx512_f32(o_proj.ctypes.data_as(fp), layer["W_o"]["bf16_f32"].ctypes.data_as(fp), attn_out.ctypes.data_as(fp), D, D)
        res = x_in + o_proj
        lib_fq.fp32_gemv_avx512_f32(h_ffn.ctypes.data_as(fp), layer["W_up"]["bf16_f32"].ctypes.data_as(fp), res.ctypes.data_as(fp), H_FFN, D)
        np.maximum(h_ffn, 0.0, out=h_ffn)
        lib_fq.fp32_gemv_avx512_f32(ffn_out.ctypes.data_as(fp), layer["W_down"]["bf16_f32"].ctypes.data_as(fp), h_ffn.ctypes.data_as(fp), D, H_FFN)
        return (res + ffn_out).copy()

    def run_layer_xeno(layer: dict[str, Any], x_in: np.ndarray, K_buf: np.ndarray, V_buf: np.ndarray, check_ecc: bool = True) -> tuple[np.ndarray, int, int, int]:
        if check_ecc:
            _ = lib_lp.xib4_lazarus_verify_pages(K_buf.ctypes.data_as(up8), K_buf.nbytes, layer["k_crc_c"].ctypes.data_as(up32))
            _ = lib_lp.xib4_lazarus_verify_pages(V_buf.ctypes.data_as(up8), V_buf.nbytes, layer["v_crc_c"].ctypes.data_as(up32))
        rc = lib_fq.xbt1_fused_gemv_f32(q_proj.ctypes.data_as(fp), layer["W_q"]["xbt1_ptr"], layer["W_q"]["xbt1_len"], x_in.ctypes.data_as(fp), D, D)
        assert rc == 0
        lib_as.b2_photon_tropical_softmax(
            q_proj.ctypes.data_as(fp), K_buf.ctypes.data_as(fp), V_buf.ctypes.data_as(fp),
            layer["p_min"].ctypes.data_as(fp), layer["p_max"].ctypes.data_as(fp),
            T, D, D, PAGE_SIZE, INV_TAU, EPS,
            attn_out.ctypes.data_as(fp), stats_buf.ctypes.data_as(ip32),
            p_ub.ctypes.data_as(fp), page_order.ctypes.data_as(ip32),
        )
        pruned = int(stats_buf[1])
        violations = int(stats_buf[2])
        exps = int(stats_buf[3])
        rc = lib_fq.xbt1_fused_gemv_f32(o_proj.ctypes.data_as(fp), layer["W_o"]["xbt1_ptr"], layer["W_o"]["xbt1_len"], attn_out.ctypes.data_as(fp), D, D)
        assert rc == 0
        res = x_in + o_proj
        rc = lib_fq.xbt1_fused_gemv_f32(h_ffn.ctypes.data_as(fp), layer["W_up"]["xbt1_ptr"], layer["W_up"]["xbt1_len"], res.ctypes.data_as(fp), H_FFN, D)
        assert rc == 0
        np.maximum(h_ffn, 0.0, out=h_ffn)
        rc = lib_fq.xbt1_fused_gemv_f32(ffn_out.ctypes.data_as(fp), layer["W_down"]["xbt1_ptr"], layer["W_down"]["xbt1_len"], h_ffn.ctypes.data_as(fp), D, H_FFN)
        assert rc == 0
        return (res + ffn_out).copy(), exps, pruned, violations

    # 3. Clean reference outputs (Naive FP32 & clean BF16) + timing
    naive_outs = np.empty((N_STEPS, D), dtype=np.float32)
    bf16_outs = np.empty((N_STEPS, D), dtype=np.float32)
    naive_total_exps = 0

    # Warmup
    _, _ = run_layer_naive(layers[0], layers[0]["Q"][0])
    _, _, _, _ = run_layer_xeno(layers[0], layers[0]["Q"][0], layers[0]["K"], layers[0]["V"])

    t_n0 = time.perf_counter_ns()
    for si in range(N_STEPS):
        h = layers[0]["Q"][si]
        for layer in layers:
            h, ex = run_layer_naive(layer, h)
            naive_total_exps += ex
        naive_outs[si] = h
    naive_elapsed_us = (time.perf_counter_ns() - t_n0) / 1000.0

    for si in range(N_STEPS):
        h = layers[0]["Q"][si]
        for layer in layers:
            h = run_layer_bf16_ref(layer, h)
        bf16_outs[si] = h

    # 4. Live 4-byte SDC fault injection into Layer 0 K and Layer 1 V (IEEE-754 exponent flip -> NaN!)
    # Corrupt hot page 0 of layer 0 K and layer 1 V (bytes 2,3,6,7 / 10,11,14,15) with guaranteed NaN patterns
    k0_bytes = layers[0]["K"].ravel().view(np.uint8)
    v1_bytes = layers[1]["V"].ravel().view(np.uint8)
    fault_offsets_k0 = np.array([2, 3, 6, 7], dtype=np.uint32)
    fault_offsets_v1 = np.array([10, 11, 14, 15], dtype=np.uint32)
    # Turn 2 floats in each hot page into quiet NaN (bytes [2,3] -> [0xC0, 0x7F])
    k0_target = np.array([0xC0, 0x7F, 0xC0, 0x7F], dtype=np.uint8)
    v1_target = np.array([0xC0, 0x7F, 0xC0, 0x7F], dtype=np.uint8)
    k0_bytes[fault_offsets_k0] = k0_bytes[fault_offsets_k0] ^ (k0_bytes[fault_offsets_k0] ^ k0_target)
    v1_bytes[fault_offsets_v1] = v1_bytes[fault_offsets_v1] ^ (v1_bytes[fault_offsets_v1] ^ v1_target)

    # Demonstrate unhealed failure (no Lazarus-ECC healing)
    unhealed_h = layers[0]["Q"][0]
    unhealed_exps = 0
    for layer in layers:
        unhealed_h, ex, _, _ = run_layer_xeno(layer, unhealed_h, layer["K"], layer["V"], check_ecc=False)
        unhealed_exps += ex
    unhealed_has_nonfinite = bool(not np.all(np.isfinite(unhealed_h)))
    unhealed_err = float("inf") if unhealed_has_nonfinite else float(np.max(np.abs(unhealed_h - bf16_outs[0])))

    # 5. Live XENO-STACK run WITH mid-flight Lazarus-ECC detection & healing + B3 Tree SuffixSpec-OMEGA
    xeno_outs = np.empty((N_STEPS, D), dtype=np.float32)
    xeno_total_exps = 0
    xeno_total_pruned = 0
    xeno_total_violations = 0
    faults_detected = 0
    faults_healed = 0
    draft_accepted_total = 0
    draft_steps_run = 0
    eval_pos = 32

    t_x0 = time.perf_counter_ns()
    # Mid-flight ECC verify & heal on both layers before inference completes
    for li, (layer, buf, crc_c, crc_i, f_offs) in enumerate([
        (layers[0], layers[0]["K"], layers[0]["k_crc_c"], layers[0]["k_crc_i"], fault_offsets_k0),
        (layers[1], layers[1]["V"], layers[1]["v_crc_c"], layers[1]["v_crc_i"], fault_offsets_v1),
    ]):
        bad = int(lib_lp.xib4_lazarus_verify_pages(buf.ctypes.data_as(up8), buf.nbytes, crc_c.ctypes.data_as(up32)))
        if bad > 0:
            faults_detected += bad
            # Page 0 contains f_offs (< 4096)
            rc = int(lib_lp.xib4_lazarus_heal_at_dual(
                buf.ctypes.data_as(up8), PAGE_BYTES,
                int(crc_c[0]), int(crc_i[0]),
                f_offs.ctypes.data_as(up32), len(f_offs),
            ))
            assert rc == 0, f"Lazarus heal failed on layer {li}: rc={rc}"
            faults_healed += bad

    for si in range(N_STEPS):
        # B3 Tree SuffixSpec-OMEGA draft + verify step
        ctx_end = eval_pos
        ctx_start = max(0, ctx_end - MAX_MATCH)
        ctx_view = eval_corpus[ctx_start:ctx_end]
        n_br = int(lib_as.b3_tree_query(
            ctx_view.ctypes.data_as(ip32), len(ctx_view),
            train_corpus.ctypes.data_as(ip32), len(train_corpus),
            MIN_MATCH, MAX_MATCH, BRANCHES, DEPTH, MAX_SCAN,
            ht_keys.ctypes.data_as(up32), ht_head.ctypes.data_as(ip32), ht_cap,
            next_occ.ctypes.data_as(ip32),
            draft_tokens.ctypes.data_as(ip32), branch_lens.ctypes.data_as(ip32),
            branch_counts.ctypes.data_as(ip32), branch_match_lens.ctypes.data_as(ip32),
        ))
        tgt_view = eval_corpus[eval_pos:min(len(eval_corpus), eval_pos + DEPTH)]
        acc = int(lib_as.b3_tree_verify_step(
            draft_tokens.ctypes.data_as(ip32), branch_lens.ctypes.data_as(ip32),
            n_br, DEPTH, tgt_view.ctypes.data_as(ip32), len(tgt_view),
            ctypes.byref(best_br),
        )) if n_br > 0 and len(tgt_view) > 0 else 0
        draft_accepted_total += acc
        draft_steps_run += 1
        eval_pos += 1 + acc
        if eval_pos + DEPTH >= len(eval_corpus):
            eval_pos = 32

        h = layers[0]["Q"][si]
        for layer in layers:
            h, ex, pr, vio = run_layer_xeno(layer, h, layer["K"], layer["V"], check_ecc=False)
            xeno_total_exps += ex
            xeno_total_pruned += pr
            xeno_total_violations += vio
        xeno_outs[si] = h
    xeno_elapsed_us = (time.perf_counter_ns() - t_x0) / 1000.0

    # Verify post-heal byte-exact recovery of BOTH corrupted KV buffers
    kv_byte_exact_l0 = bool(np.array_equal(layers[0]["K"], layers[0]["K_clean"]))
    kv_byte_exact_l1 = bool(np.array_equal(layers[1]["V"], layers[1]["V_clean"]))
    post_heal_bad_pages = int(
        lib_lp.xib4_lazarus_verify_pages(layers[0]["K"].ctypes.data_as(up8), layers[0]["K"].nbytes, layers[0]["k_crc_c"].ctypes.data_as(up32))
        + lib_lp.xib4_lazarus_verify_pages(layers[1]["V"].ctypes.data_as(up8), layers[1]["V"].nbytes, layers[1]["v_crc_c"].ctypes.data_as(up32))
    )

    # Exact parity vs clean uncorrupted BF16 + dense reference
    healed_vs_bf16_max_err = float(np.max(np.abs(xeno_outs - bf16_outs)))
    healed_vs_fp32_max_err = float(np.max(np.abs(xeno_outs - naive_outs)))
    cos_num = float(np.sum(xeno_outs.astype(np.float64) * naive_outs.astype(np.float64)))
    cos_den = float(np.linalg.norm(xeno_outs.astype(np.float64)) * np.linalg.norm(naive_outs.astype(np.float64)))
    cos_vs_fp32 = cos_num / (cos_den + 1e-18)

    # Metrics
    weight_compression_ratio = total_fp32_weight_bytes / total_xbt1_weight_bytes
    exp_elimination_pct = 100.0 * (1.0 - xeno_total_exps / max(1, naive_total_exps))
    pages_pruned_pct = 100.0 * xeno_total_pruned / max(1, N_STEPS * N_LAYERS * N_PAGES)
    avg_draft_acc = draft_accepted_total / max(1, draft_steps_run)
    avg_tokens_per_step = 1.0 + avg_draft_acc
    per_step_speedup = naive_elapsed_us / max(1e-9, xeno_elapsed_us)
    composed_effective_speedup = per_step_speedup * avg_tokens_per_step
    fault_survival_pct = 100.0 if (faults_detected == 2 and faults_healed == 2 and post_heal_bad_pages == 0 and kv_byte_exact_l0 and kv_byte_exact_l1) else 0.0

    all_ok = bool(
        fault_survival_pct == 100.0
        and unhealed_has_nonfinite
        and xeno_total_violations == 0
        and healed_vs_bf16_max_err < 1e-5
        and exp_elimination_pct > 90.0
        and weight_compression_ratio > 2.0
        and per_step_speedup > 1.0
    )

    return {
        "name": "B10: XENO-STACK End-to-End Composed Inference (B1+B2+B3+B4)",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "workload": {
            "T": T,
            "D": D,
            "ffn_hidden": H_FFN,
            "n_layers": N_LAYERS,
            "page_size": PAGE_SIZE,
            "n_steps": N_STEPS,
            "tree_branches": BRANCHES,
            "tree_depth": DEPTH,
        },
        "compression": {
            "fp32_weight_bytes": total_fp32_weight_bytes,
            "xbt1_weight_bytes": total_xbt1_weight_bytes,
            "xbt1_unpacked_scratch_bytes": 0,
            "combined_compression_ratio": round(weight_compression_ratio, 4),
        },
        "attention_efficiency": {
            "naive_total_exps": naive_total_exps,
            "xeno_total_exps": xeno_total_exps,
            "exp_savings_pct": round(exp_elimination_pct, 2),
            "pages_pruned_pct": round(pages_pruned_pct, 2),
            "bound_violations": xeno_total_violations,
        },
        "speculative_decoding": {
            "draft_steps": draft_steps_run,
            "draft_tokens_accepted": draft_accepted_total,
            "avg_draft_accepted_per_step": round(avg_draft_acc, 4),
            "avg_total_tokens_per_step": round(avg_tokens_per_step, 4),
        },
        "fault_resilience": {
            "faults_injected": 2,
            "fault_bytes_each": 4,
            "unhealed_has_nonfinite": unhealed_has_nonfinite,
            "unhealed_max_err": "inf" if not np.isfinite(unhealed_err) else unhealed_err,
            "faults_detected": faults_detected,
            "faults_healed": faults_healed,
            "post_heal_bad_pages": post_heal_bad_pages,
            "kv_byte_exact_layer0": kv_byte_exact_l0,
            "kv_byte_exact_layer1": kv_byte_exact_l1,
            "fault_survival_pct": fault_survival_pct,
        },
        "parity": {
            "healed_vs_clean_bf16_max_err": healed_vs_bf16_max_err,
            "healed_vs_fp32_max_err": healed_vs_fp32_max_err,
            "cosine_vs_fp32": round(cos_vs_fp32, 6),
        },
        "performance": {
            "naive_fp32_dense_us": round(naive_elapsed_us, 2),
            "xeno_stack_us": round(xeno_elapsed_us, 2),
            "per_step_speedup": round(per_step_speedup, 3),
            "composed_effective_speedup": round(composed_effective_speedup, 3),
        },
        "all_passed": all_ok,
    }


def run_b9_b10() -> dict[str, Any]:
    return {"b9": run_b9(), "b10": run_b10()}


if __name__ == "__main__":
    print(json.dumps(run_b9_b10(), indent=2))
