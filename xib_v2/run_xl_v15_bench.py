"""Head-to-head showdown: XL v1.4 (AVX2 1T) vs XL v1.5 (AVX-512F + det OMP) vs Hand-Written C99 vs WASM32."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TL_N = 4096
GELU_N = 16384
MM_N = 128
PH_PAGES = 4096
PH_DIM = 64
SO3_N = 4096


def _bench_us(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1000.0)
    samples.sort()
    return float(samples[len(samples) // 2])


def _run_native_worker(mode: str, so_path: Path, threads: int, data_dir: Path) -> dict[str, Any]:
    """Run one backend in an isolated process so OMP_NUM_THREADS is cleanly honored."""
    script = f"""
import ctypes, hashlib, json, time
from pathlib import Path
import numpy as np

dd = Path({str(data_dir)!r})
a_tl = np.load(dd / "a_tl.npy")
b_tl = np.load(dd / "b_tl.npy")
c_tl = np.load(dd / "c_tl.npy")
out_tl = np.zeros_like(a_tl)

x_g = np.load(dd / "x_g.npy")
out_g = np.zeros_like(x_g)

A = np.load(dd / "A.npy")
B = np.load(dd / "B.npy")
C = np.zeros(({MM_N}, {MM_N}), dtype=np.float32)

q = np.load(dd / "q.npy")
p_min = np.load(dd / "p_min.npy")
p_max = np.load(dd / "p_max.npy")
p_mu = np.load(dd / "p_mu.npy")
p_rad = np.load(dd / "p_rad.npy")
qnorm = float(np.linalg.norm(q))
out_lb = np.zeros({PH_PAGES}, dtype=np.float32)
out_ub = np.zeros({PH_PAGES}, dtype=np.float32)

omega = np.load(dd / "omega.npy")
v_so3 = np.load(dd / "v_so3.npy")
out_so3 = np.zeros_like(v_so3)

lib = ctypes.CDLL({str(so_path)!r})
mode = {mode!r}

if mode == "v15":
    f_tl = lib.xl_xl_v15_ternlog_circuit
    f_gelu = lib.xl_xl_v15_gelu_spear
    f_mm = lib.xl_xl_v15_sgemm_verified
    f_ph = lib.xl_xl_v15_photon_dual_bounds
    f_so3 = lib.xl_xl_v15_so3_batch
elif mode == "v14":
    f_tl = lib.xl_xl_v14_ternlog_circuit
    f_gelu = lib.xl_xl_v14_gelu_spear
    f_mm = lib.xl_xl_v14_sgemm
    f_ph = lib.xl_xl_v14_photon_dual_bounds
    f_so3 = lib.xl_xl_v14_so3_batch
else:
    f_tl = lib.c99_ternlog_circuit
    f_gelu = lib.c99_gelu_spear
    f_mm = lib.c99_sgemm_verified
    f_ph = lib.c99_photon_dual_bounds
    f_so3 = lib.c99_so3_batch

f_tl.argtypes = [ctypes.c_void_p] * 4
f_gelu.argtypes = [ctypes.c_void_p] * 2
f_mm.argtypes = [ctypes.c_void_p] * 3
f_ph.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_float]
f_so3.argtypes = [ctypes.c_void_p] * 3

def bench(fn, warmup=15, iters=120):
    for _ in range(warmup): fn()
    s = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        s.append((time.perf_counter_ns() - t0) / 1000.0)
    s.sort()
    return float(s[len(s) // 2])

res = {{}}
if mode == "v15":
    lib.xl_v15_reset_fv()

res["ternlog_us"] = bench(lambda: f_tl(out_tl.ctypes.data, a_tl.ctypes.data, b_tl.ctypes.data, c_tl.ctypes.data), 20, 400)
res["gelu_us"] = bench(lambda: f_gelu(out_g.ctypes.data, x_g.ctypes.data), 20, 400)
res["sgemm_us"] = bench(lambda: f_mm(C.ctypes.data, A.ctypes.data, B.ctypes.data), 10, 120)
res["photon_us"] = bench(lambda: f_ph(out_lb.ctypes.data, out_ub.ctypes.data, q.ctypes.data, p_min.ctypes.data, p_max.ctypes.data, p_mu.ctypes.data, p_rad.ctypes.data, qnorm), 10, 120)
res["so3_us"] = bench(lambda: f_so3(out_so3.ctypes.data, omega.ctypes.data, v_so3.ctypes.data), 10, 120)

if mode == "v15":
    lib.xl_v15_fv_passed.restype = ctypes.c_int64
    lib.xl_v15_fv_failed.restype = ctypes.c_int64
    res["fv_passed"] = int(lib.xl_v15_fv_passed())
    res["fv_failed"] = int(lib.xl_v15_fv_failed())

res["sha"] = {{
    "ternlog": hashlib.sha256(out_tl.tobytes()).hexdigest(),
    "gelu": hashlib.sha256(out_g.tobytes()).hexdigest(),
    "sgemm": hashlib.sha256(C.tobytes()).hexdigest(),
    "photon": hashlib.sha256(out_lb.tobytes() + out_ub.tobytes()).hexdigest(),
    "so3": hashlib.sha256(out_so3.tobytes()).hexdigest(),
}}

np.save(dd / f"out_tl_{{mode}}_{threads}.npy", out_tl)
np.save(dd / f"out_g_{{mode}}_{threads}.npy", out_g)
np.save(dd / f"out_C_{{mode}}_{threads}.npy", C)
np.save(dd / f"out_lb_{{mode}}_{threads}.npy", out_lb)
np.save(dd / f"out_ub_{{mode}}_{threads}.npy", out_ub)
np.save(dd / f"out_so3_{{mode}}_{threads}.npy", out_so3)
print(json.dumps(res))
"""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="close")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def _run_wasm_worker(wasm_path: Path, data_dir: Path) -> dict[str, Any]:
    """Execute the same-source zero-import WASM32 binary in Node.js V8."""
    # Pack inputs into one flat binary blob so Node loads cleanly with zero deps
    blob_parts = [
        np.load(data_dir / "a_tl.npy").tobytes(),
        np.load(data_dir / "b_tl.npy").tobytes(),
        np.load(data_dir / "c_tl.npy").tobytes(),
        np.load(data_dir / "x_g.npy").tobytes(),
        np.load(data_dir / "A.npy").tobytes(),
        np.load(data_dir / "B.npy").tobytes(),
        np.load(data_dir / "q.npy").tobytes(),
        np.load(data_dir / "p_min.npy").tobytes(),
        np.load(data_dir / "p_max.npy").tobytes(),
        np.load(data_dir / "p_mu.npy").tobytes(),
        np.load(data_dir / "p_rad.npy").tobytes(),
        np.load(data_dir / "omega.npy").tobytes(),
        np.load(data_dir / "v_so3.npy").tobytes(),
    ]
    blob_path = data_dir / "wasm_in.bin"
    blob_path.write_bytes(b"".join(blob_parts))
    qnorm = float(np.linalg.norm(np.load(data_dir / "q.npy")))
    out_path = data_dir / "wasm_out.bin"

    js = f"""
const fs = require('fs');
const wasmBytes = fs.readFileSync({str(wasm_path)!r});
const mod = new WebAssembly.Module(wasmBytes);
const imps = WebAssembly.Module.imports(mod);
if (imps.length !== 0) throw new Error('Expected 0 imports, got ' + imps.length);
const inst = new WebAssembly.Instance(mod, {{}});
const exp = inst.exports;
const mem = exp.memory;

const input = fs.readFileSync({str(blob_path)!r});
// Place inputs safely above static stack/data region (after __heap_base or 1MB)
const base = Math.max(exp.__heap_base ? Number(exp.__heap_base.value) : 0, 1048576);
const align = (p) => (p + 63) & ~63;
let cur = align(base);
const alloc = (bytes) => {{ const p = cur; cur = align(cur + bytes); return p; }};

const pA_tl = alloc({TL_N * 4}), pB_tl = alloc({TL_N * 4}), pC_tl = alloc({TL_N * 4}), pO_tl = alloc({TL_N * 4});
const pX_g = alloc({GELU_N * 4}), pO_g = alloc({GELU_N * 4});
const pA = alloc({MM_N * MM_N * 4}), pB = alloc({MM_N * MM_N * 4}), pC = alloc({MM_N * MM_N * 4});
const pQ = alloc({PH_DIM * 4}), pMin = alloc({PH_PAGES * PH_DIM * 4}), pMax = alloc({PH_PAGES * PH_DIM * 4});
const pMu = alloc({PH_PAGES * PH_DIM * 4}), pRad = alloc({PH_PAGES * 4}), pLB = alloc({PH_PAGES * 4}), pUB = alloc({PH_PAGES * 4});
const pOm = alloc({SO3_N * 3 * 4}), pV = alloc({SO3_N * 3 * 4}), pOSO3 = alloc({SO3_N * 3 * 4});

const needPages = Math.ceil(cur / 65536) + 2;
const curPages = mem.buffer.byteLength / 65536;
if (needPages > curPages) mem.grow(needPages - curPages);
const u8 = new Uint8Array(mem.buffer);
let off = 0;
const load = (ptr, bytes) => {{ u8.set(input.subarray(off, off + bytes), ptr); off += bytes; }};
load(pA_tl, {TL_N * 4}); load(pB_tl, {TL_N * 4}); load(pC_tl, {TL_N * 4});
load(pX_g, {GELU_N * 4});
load(pA, {MM_N * MM_N * 4}); load(pB, {MM_N * MM_N * 4});
load(pQ, {PH_DIM * 4}); load(pMin, {PH_PAGES * PH_DIM * 4}); load(pMax, {PH_PAGES * PH_DIM * 4});
load(pMu, {PH_PAGES * PH_DIM * 4}); load(pRad, {PH_PAGES * 4});
load(pOm, {SO3_N * 3 * 4}); load(pV, {SO3_N * 3 * 4});

const bench = (fn, warmup, iters) => {{
  for (let i = 0; i < warmup; i++) fn();
  const s = [];
  for (let i = 0; i < iters; i++) {{
    const t0 = process.hrtime.bigint();
    fn();
    s.push(Number(process.hrtime.bigint() - t0) / 1000.0);
  }}
  s.sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}};

const out = {{
  imports: imps.length,
  wasm_bytes: wasmBytes.length,
  exports: Object.keys(exp).filter(k => typeof exp[k] === 'function'),
  ternlog_us: bench(() => exp.xl_xl_v15_ternlog_circuit(pO_tl, pA_tl, pB_tl, pC_tl), 15, 200),
  gelu_us: bench(() => exp.xl_xl_v15_gelu_spear(pO_g, pX_g), 15, 200),
  sgemm_us: bench(() => exp.xl_xl_v15_sgemm_verified(pC, pA, pB), 5, 40),
  photon_us: bench(() => exp.xl_xl_v15_photon_dual_bounds(pLB, pUB, pQ, pMin, pMax, pMu, pRad, {qnorm!r}), 10, 80),
  so3_us: bench(() => exp.xl_xl_v15_so3_batch(pOSO3, pOm, pV), 10, 80),
}};

const buf = Buffer.concat([
  Buffer.from(mem.buffer, pO_tl, {TL_N * 4}),
  Buffer.from(mem.buffer, pO_g, {GELU_N * 4}),
  Buffer.from(mem.buffer, pC, {MM_N * MM_N * 4}),
  Buffer.from(mem.buffer, pLB, {PH_PAGES * 4}),
  Buffer.from(mem.buffer, pUB, {PH_PAGES * 4}),
  Buffer.from(mem.buffer, pOSO3, {SO3_N * 3 * 4}),
]);
fs.writeFileSync({str(out_path)!r}, buf);
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())
    raw = out_path.read_bytes()
    pos = 0
    def take(n, dtype):
        nonlocal pos
        arr = np.frombuffer(raw[pos:pos + n * 4], dtype=dtype).copy()
        pos += n * 4
        return arr
    np.save(data_dir / "out_tl_wasm.npy", take(TL_N, np.uint32))
    np.save(data_dir / "out_g_wasm.npy", take(GELU_N, np.float32))
    np.save(data_dir / "out_C_wasm.npy", take(MM_N * MM_N, np.float32).reshape(MM_N, MM_N))
    np.save(data_dir / "out_lb_wasm.npy", take(PH_PAGES, np.float32))
    np.save(data_dir / "out_ub_wasm.npy", take(PH_PAGES, np.float32))
    np.save(data_dir / "out_so3_wasm.npy", take(SO3_N * 3, np.float32).reshape(SO3_N, 3))
    return res


def _count_asm(path: Path, pat: str) -> int:
    out = subprocess.run(["objdump", "-d", str(path)], capture_output=True, text=True).stdout
    return sum(1 for line in out.splitlines() if pat in line)


def main() -> None:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td)
        a_tl = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
        b_tl = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
        c_tl = rng.integers(0, 2**32, size=TL_N, dtype=np.uint32)
        x_g = np.linspace(-4.5, 4.5, GELU_N, dtype=np.float32)
        A = (rng.standard_normal((MM_N, MM_N)) * 0.1).astype(np.float32)
        B = (rng.standard_normal((MM_N, MM_N)) * 0.1).astype(np.float32)
        q = rng.standard_normal(PH_DIM).astype(np.float32)
        mu = (rng.standard_normal((PH_PAGES, PH_DIM)) * 0.5).astype(np.float32)
        spread = np.abs(rng.standard_normal((PH_PAGES, PH_DIM)) * 0.2).astype(np.float32)
        p_min = (mu - spread).astype(np.float32)
        p_max = (mu + spread).astype(np.float32)
        p_rad = (np.linalg.norm(spread, axis=1) * 0.95).astype(np.float32)
        omega = (rng.standard_normal((SO3_N, 3)) * 0.8).astype(np.float32)
        omega[0] = np.array([1e-5, -2e-5, 3e-5], dtype=np.float32)  # small-angle Taylor branch
        v_so3 = rng.standard_normal((SO3_N, 3)).astype(np.float32)

        for name, arr in [
            ("a_tl", a_tl), ("b_tl", b_tl), ("c_tl", c_tl), ("x_g", x_g),
            ("A", A), ("B", B), ("q", q), ("p_min", p_min), ("p_max", p_max),
            ("p_mu", mu), ("p_rad", p_rad), ("omega", omega), ("v_so3", v_so3),
        ]:
            np.save(dd / f"{name}.npy", arr)

        v14 = _run_native_worker("v14", NATIVE / "libxl_v14_avx2.so", 1, dd)
        v15_1t = _run_native_worker("v15", NATIVE / "libxl_v15_native.so", 1, dd)
        v15_4t = _run_native_worker("v15", NATIVE / "libxl_v15_native.so", 4, dd)
        c99_4t = _run_native_worker("c99", NATIVE / "libxl_v15_c99_ref.so", 4, dd)
        wasm = _run_wasm_worker(NATIVE / "xl_v15_bench.wasm", dd)

        # Load outputs for parity checks
        ref_gelu = np.array([0.5 * float(x) * (1.0 + math.erf(float(x) / math.sqrt(2.0))) for x in x_g], dtype=np.float64)
        tl_v15 = np.load(dd / "out_tl_v15_4.npy")
        tl_c99 = np.load(dd / "out_tl_c99_4.npy")
        tl_w = np.load(dd / "out_tl_wasm.npy")
        g_v15 = np.load(dd / "out_g_v15_4.npy")
        g_w = np.load(dd / "out_g_wasm.npy")
        C_v15 = np.load(dd / "out_C_v15_4.npy")
        C_c99 = np.load(dd / "out_C_c99_4.npy")
        C_w = np.load(dd / "out_C_wasm.npy")
        lb_v15 = np.load(dd / "out_lb_v15_4.npy")
        ub_v15 = np.load(dd / "out_ub_v15_4.npy")
        lb_c99 = np.load(dd / "out_lb_c99_4.npy")
        ub_c99 = np.load(dd / "out_ub_c99_4.npy")
        lb_w = np.load(dd / "out_lb_wasm.npy")
        so3_v15 = np.load(dd / "out_so3_v15_4.npy")
        so3_c99 = np.load(dd / "out_so3_c99_4.npy")
        so3_w = np.load(dd / "out_so3_wasm.npy")

        norm_err = float(np.max(np.abs(np.linalg.norm(so3_v15, axis=1) - np.linalg.norm(v_so3, axis=1))))

        # Determinism check (1T == 4T SHA-256)
        det_exact = {k: (v15_1t["sha"][k] == v15_4t["sha"][k]) for k in v15_1t["sha"]}

        # Static ISA & binary stats
        isa = {
            "xl_v14_avx2": {
                "zmm": _count_asm(NATIVE / "libxl_v14_avx2.so", "zmm"),
                "vpternlogd": _count_asm(NATIVE / "libxl_v14_avx2.so", "vpternlogd"),
            },
            "xl_v15_native": {
                "zmm": _count_asm(NATIVE / "libxl_v15_native.so", "zmm"),
                "vpternlogd": _count_asm(NATIVE / "libxl_v15_native.so", "vpternlogd"),
            },
            "c99_hand_avx512": {
                "zmm": _count_asm(NATIVE / "libxl_v15_c99_ref.so", "zmm"),
                "vpternlogd": _count_asm(NATIVE / "libxl_v15_c99_ref.so", "vpternlogd"),
            },
            "wasm32": {
                "bytes": wasm["wasm_bytes"],
                "imports": wasm["imports"],
                "exports": wasm["exports"],
            },
        }

        kernels = []
        specs = [
            ("ternlog_circuit", "Rule-110 + Adder (131,072 bits)", "ternlog_us"),
            ("gelu_spear", "@spear_fast Quintic GELU (16,384 f32)", "gelu_us"),
            ("sgemm_verified", "@parallel_det + @verify_freivalds SGEMM (128x128)", "sgemm_us"),
            ("photon_dual_bounds", "PHOTON-OMEGA Dual AABB∩Ball (4,096x64)", "photon_us"),
            ("so3_batch", "Batched SO(3) Rodrigues (4,096x3)", "so3_us"),
        ]
        for key, label, field in specs:
            t14 = v14[field]
            t15_1 = v15_1t[field]
            t15_4 = v15_4t[field]
            tc99 = c99_4t[field]
            tw = wasm[field]
            kernels.append({
                "key": key,
                "label": label,
                "xl_v14_avx2_1t_us": round(t14, 3),
                "xl_v15_avx512_1t_us": round(t15_1, 3),
                "xl_v15_avx512_4t_us": round(t15_4, 3),
                "c99_hand_avx512_4t_us": round(tc99, 3),
                "wasm32_v8_us": round(tw, 3),
                "speedup_v15_vs_v14": round(t14 / t15_4, 3),
                "ratio_v15_vs_c99": round(tc99 / t15_4, 3),  # >1 means XL v1.5 faster, <1 means C99 faster
                "speedup_v15_vs_wasm": round(tw / t15_4, 3),
                "det_1t_eq_4t": det_exact[field.replace("_us", "")],
            })

        parity = {
            "ternlog_bit_exact_vs_c99": bool(np.array_equal(tl_v15, tl_c99)),
            "ternlog_bit_exact_vs_wasm": bool(np.array_equal(tl_v15, tl_w)),
            "gelu_linf_vs_exact_erf": float(np.max(np.abs(g_v15.astype(np.float64) - ref_gelu))),
            "gelu_wasm_max_diff_vs_native": float(np.max(np.abs(g_v15 - g_w))),
            "sgemm_max_abs_diff_vs_c99": float(np.max(np.abs(C_v15 - C_c99))),
            "sgemm_max_abs_diff_vs_np": float(np.max(np.abs(C_v15 - (A @ B)))),
            "sgemm_wasm_max_diff_vs_native": float(np.max(np.abs(C_v15 - C_w))),
            "photon_lb_max_diff_vs_c99": float(np.max(np.abs(lb_v15 - lb_c99))),
            "photon_ub_max_diff_vs_c99": float(np.max(np.abs(ub_v15 - ub_c99))),
            "photon_wasm_lb_diff_vs_native": float(np.max(np.abs(lb_v15 - lb_w))),
            "so3_max_diff_vs_c99": float(np.max(np.abs(so3_v15 - so3_c99))),
            "so3_wasm_max_diff_vs_native": float(np.max(np.abs(so3_v15 - so3_w))),
            "so3_isometry_max_norm_err": norm_err,
            "freivalds_passed": v15_4t["fv_passed"],
            "freivalds_failed": v15_4t["fv_failed"],
            "all_det_1t_eq_4t": all(det_exact.values()),
        }

        sys.path.insert(0, "/home/antigravity/repos/xeno-lang")
        import xlc as _xlc
        payload = {
            "xlc_version": _xlc.__version__,
            "host_cpu_flags": ["avx2", "fma", "avx512f"],
            "omp_threads": 4,
            "compiler": "gcc 13.3.0 (-O3 -fno-fast-math) / clang 18.1.3 (wasm32)",
            "isa_stats": isa,
            "kernels": kernels,
            "parity": parity,
            "sha_v15_4t": v15_4t["sha"],
        }

        out_file = RESULTS_DIR / "xl_v15_showdown.json"
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
