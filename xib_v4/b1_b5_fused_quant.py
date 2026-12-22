"""XIB-v4 B1 (Fused In-Register XBT1-AVX512 GEMV) and B5 (Direct AVX-512F TCQ8-Had128 GEMV).

Benchmarks & verifies:
  - B1: Lossless BF16 XBT1 packing (wire-compatible with libxeno_arch.so) and
        fused in-register AVX-512F GEMV (0 B unpacked weight buffer in RAM) vs
        (A) Raw FP32 GEMV and (B) Unpack-then-GEMV on 2048x2048 and 4096x1024.
  - B5: In-register AVX-512F Hadamard-128 + dependency-free VPERMPS TCQ8
        2.297 bpp direct GEMV vs scalar TCQ8, libxeno_soma_quant.so TCQ8, and
        FP32 GEMV on 1024x1024 and 2048x2048.
  - WASM32: Zero-import check (WebAssembly.Module.imports == 0) and exact
            numerical parity between native .so and .wasm for both B1 and B5.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_SO = REPO_ROOT / "native" / "libxib4_fused_quant.so"
NATIVE_WASM = REPO_ROOT / "native" / "xib4_fused_quant.wasm"
XENO_ARCH_SO = REPO_ROOT / "native" / "libxeno_arch.so"
SOMA_QUANT_SO = REPO_ROOT / "native" / "libxeno_soma_quant.so"


def _load_lib() -> ctypes.CDLL:
    if not NATIVE_SO.exists():
        raise FileNotFoundError(f"Missing native library: {NATIVE_SO}")
    lib = ctypes.CDLL(str(NATIVE_SO))

    lib.xib4_fq_zero_imports_ok.argtypes = []
    lib.xib4_fq_zero_imports_ok.restype = ctypes.c_int32
    lib.xib4_fq_has_avx512.argtypes = []
    lib.xib4_fq_has_avx512.restype = ctypes.c_int32

    lib.f32_to_bf16_buf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.f32_to_bf16_buf.restype = None
    lib.bf16_to_f32_buf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.bf16_to_f32_buf.restype = None

    lib.xbt1_crc32c.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.xbt1_crc32c.restype = ctypes.c_uint32

    lib.xbt1_pack_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.xbt1_pack_bf16.restype = ctypes.c_size_t

    lib.xbt1_unpack_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.xbt1_unpack_bf16.restype = ctypes.c_int32

    lib.xbt1_unpack_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.xbt1_unpack_f32.restype = ctypes.c_int32

    lib.fp32_gemv_avx512_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
    ]
    lib.fp32_gemv_avx512_f32.restype = None

    lib.xbt1_unpack_then_gemv_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.xbt1_unpack_then_gemv_f32.restype = ctypes.c_int32

    lib.xbt1_fused_gemv_scalar_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.xbt1_fused_gemv_scalar_f32.restype = ctypes.c_int32

    lib.xbt1_fused_gemv_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.xbt1_fused_gemv_f32.restype = ctypes.c_int32

    lib.fwht128_scalar.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.fwht128_scalar.restype = None
    lib.fwht128_avx512.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.fwht128_avx512.restype = None

    lib.tcq8_pack_had128.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.tcq8_pack_had128.restype = None

    lib.tcq8_unpack_had128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.tcq8_unpack_had128.restype = None

    lib.tcq8_scalar_gemv_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.tcq8_scalar_gemv_f32.restype = None

    lib.tcq8_avx512_direct_gemv_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    lib.tcq8_avx512_direct_gemv_f32.restype = None

    return lib


def _median_us(fn, warmup: int = 5, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) * 1e-3)
    samples.sort()
    return float(samples[len(samples) // 2])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _bench_b1_shape(lib: ctypes.CDLL, rows: int, cols: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    count = rows * cols
    # Realistic transformer-like Gaussian weights (std ~ 0.02)
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.02)
    x = rng.standard_normal(cols, dtype=np.float32)

    w_bf16 = np.empty(count, dtype=np.uint16)
    lib.f32_to_bf16_buf(w_f32.ctypes.data, w_bf16.ctypes.data, count)

    w_bf16_f32 = np.empty((rows, cols), dtype=np.float32)
    lib.bf16_to_f32_buf(w_bf16.ctypes.data, w_bf16_f32.ctypes.data, count)

    # Worst-case output buffer capacity: 36 + count + ceil(count/2) + count*5
    out_cap = 36 + count + (count + 1) // 2 + count * 5
    tile_buf = np.empty(out_cap, dtype=np.uint8)
    tile_len = int(lib.xbt1_pack_bf16(w_bf16.ctypes.data, count, tile_buf.ctypes.data, out_cap))
    assert tile_len > 0, "xbt1_pack_bf16 failed"
    tile_bytes = tile_buf[:tile_len].copy()
    n_exc = int.from_bytes(tile_bytes[8:12].tobytes(), "little")

    # Verify lossless BF16 round-trip
    rt_bf16 = np.empty(count, dtype=np.uint16)
    rc_rt = int(lib.xbt1_unpack_bf16(tile_bytes.ctypes.data, tile_len, rt_bf16.ctypes.data, count))
    assert rc_rt == 0, f"xbt1_unpack_bf16 failed rc={rc_rt}"
    lossless_bf16_exact = bool(np.array_equal(w_bf16, rt_bf16))

    # Cross-check wire compatibility with existing libxeno_arch.so if present
    xeno_arch_compat = None
    if XENO_ARCH_SO.exists():
        la = ctypes.CDLL(str(XENO_ARCH_SO))
        la.xeno_xbt1_unpack_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        la.xeno_xbt1_unpack_bf16.restype = ctypes.c_int
        rt2 = np.empty(count, dtype=np.uint16)
        rc2 = int(la.xeno_xbt1_unpack_bf16(tile_bytes.ctypes.data, tile_len, rt2.ctypes.data, count))
        xeno_arch_compat = bool(rc2 == 0 and np.array_equal(w_bf16, rt2))

    # Output & scratch buffers (pre-bound pointers outside timing loops)
    out_fp32 = np.empty(rows, dtype=np.float32)
    out_unpack = np.empty(rows, dtype=np.float32)
    out_fused = np.empty(rows, dtype=np.float32)
    out_bf16_ref = np.empty(rows, dtype=np.float32)
    scratch_w = np.empty(count, dtype=np.float32)

    p_out_fp32 = out_fp32.ctypes.data
    p_out_unpack = out_unpack.ctypes.data
    p_out_fused = out_fused.ctypes.data
    p_w_f32 = w_f32.ctypes.data
    p_w_bf16_f32 = w_bf16_f32.ctypes.data
    p_x = x.ctypes.data
    p_tile = tile_bytes.ctypes.data
    p_scratch = scratch_w.ctypes.data

    # Reference unpacked BF16 GEMV
    lib.fp32_gemv_avx512_f32(out_bf16_ref.ctypes.data, p_w_bf16_f32, p_x, rows, cols)
    rc_u = int(lib.xbt1_unpack_then_gemv_f32(p_out_unpack, p_tile, tile_len, p_x, p_scratch, rows, cols))
    rc_f = int(lib.xbt1_fused_gemv_f32(p_out_fused, p_tile, tile_len, p_x, rows, cols))
    assert rc_u == 0 and rc_f == 0

    max_err_vs_unpacked_bf16 = float(np.max(np.abs(out_fused - out_bf16_ref)))
    max_err_unpack_vs_bf16 = float(np.max(np.abs(out_unpack - out_bf16_ref)))
    # Also check vs raw numpy float64 @ BF16 weights
    np_bf16_ref = (w_bf16_f32.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    max_err_vs_np_bf16 = float(np.max(np.abs(out_fused - np_bf16_ref)))

    # Timings (median µs)
    iters = 31
    t_fp32 = _median_us(lambda: lib.fp32_gemv_avx512_f32(p_out_fp32, p_w_f32, p_x, rows, cols), 6, iters)
    t_unpack_only = _median_us(lambda: lib.xbt1_unpack_f32(p_tile, tile_len, p_scratch, count), 6, iters)
    t_unpack_gemv = _median_us(
        lambda: lib.xbt1_unpack_then_gemv_f32(p_out_unpack, p_tile, tile_len, p_x, p_scratch, rows, cols),
        6, iters,
    )
    t_fused = _median_us(
        lambda: lib.xbt1_fused_gemv_f32(p_out_fused, p_tile, tile_len, p_x, rows, cols),
        6, iters,
    )
    # Also measure raw numpy FP32 dot for complete honesty
    t_np_fp32 = _median_us(lambda: w_f32 @ x, 5, 21)

    raw_fp32_bytes = count * 4
    raw_bf16_bytes = count * 2
    scratch_bytes_b = count * 4

    # Effective read bandwidth (GB/s) for fused vs raw FP32
    gbps_fp32 = (raw_fp32_bytes / 1e9) / (t_fp32 * 1e-6)
    gbps_fused = (tile_len / 1e9) / (t_fused * 1e-6)

    return {
        "shape": [rows, cols],
        "count": count,
        "n_exc": n_exc,
        "exc_rate_pct": round(100.0 * n_exc / count, 5),
        "raw_fp32_bytes": raw_fp32_bytes,
        "raw_bf16_bytes": raw_bf16_bytes,
        "xbt1_bytes": tile_len,
        "bytes_per_elem": round(tile_len / count, 5),
        "compression_vs_fp32": round(raw_fp32_bytes / tile_len, 4),
        "compression_vs_bf16": round(raw_bf16_bytes / tile_len, 4),
        "lossless_bf16_exact": lossless_bf16_exact,
        "xeno_arch_wire_compat": xeno_arch_compat,
        "scratch_bytes_unpack_then_gemv": scratch_bytes_b,
        "scratch_bytes_fused": 0,
        "max_abs_err_vs_unpacked_bf16": max_err_vs_unpacked_bf16,
        "max_abs_err_unpack_vs_bf16": max_err_unpack_vs_bf16,
        "max_abs_err_vs_np_bf16": max_err_vs_np_bf16,
        "median_us_raw_fp32_avx512": round(t_fp32, 2),
        "median_us_numpy_fp32": round(t_np_fp32, 2),
        "median_us_unpack_only": round(t_unpack_only, 2),
        "median_us_unpack_then_gemv": round(t_unpack_gemv, 2),
        "median_us_fused_xbt1_avx512": round(t_fused, 2),
        "speedup_fused_vs_unpack_then_gemv": round(t_unpack_gemv / t_fused, 4),
        "speedup_fused_vs_raw_fp32_avx512": round(t_fp32 / t_fused, 4),
        "speedup_fused_vs_numpy_fp32": round(t_np_fp32 / t_fused, 4),
        "effective_bw_gbps_raw_fp32": round(gbps_fp32, 2),
        "effective_bw_gbps_fused_xbt1": round(gbps_fused, 2),
    }


def _check_b1_exception_edge_cases(lib: ctypes.CDLL) -> Dict[str, Any]:
    """Adversarial test: heavy exponent diversity + extreme scales + exact exception parity."""
    rng = np.random.default_rng(777)
    rows, cols = 64, 130  # non-multiple of 16, even cols
    count = rows * cols
    # Force >25 distinct exponents across elements (plenty of slot-15 exceptions!)
    exps = rng.integers(100, 145, size=count, dtype=np.uint16)
    signs = rng.integers(0, 2, size=count, dtype=np.uint16)
    mants = rng.integers(0, 128, size=count, dtype=np.uint16)
    w_bf16 = ((signs << 15) | (exps << 7) | mants).astype(np.uint16)
    w_f32 = np.empty((rows, cols), dtype=np.float32)
    lib.bf16_to_f32_buf(w_bf16.ctypes.data, w_f32.ctypes.data, count)
    x = rng.standard_normal(cols, dtype=np.float32)

    out_cap = 36 + count + (count + 1) // 2 + count * 5
    tile_buf = np.empty(out_cap, dtype=np.uint8)
    tile_len = int(lib.xbt1_pack_bf16(w_bf16.ctypes.data, count, tile_buf.ctypes.data, out_cap))
    tile = tile_buf[:tile_len].copy()
    n_exc = int.from_bytes(tile[8:12].tobytes(), "little")

    out_fused = np.empty(rows, dtype=np.float32)
    out_scalar = np.empty(rows, dtype=np.float32)
    ref = (w_f32.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)

    assert lib.xbt1_fused_gemv_f32(out_fused.ctypes.data, tile.ctypes.data, tile_len, x.ctypes.data, rows, cols) == 0
    assert lib.xbt1_fused_gemv_scalar_f32(out_scalar.ctypes.data, tile.ctypes.data, tile_len, x.ctypes.data, rows, cols) == 0

    err_avx = float(np.max(np.abs(out_fused - ref)))
    err_sca = float(np.max(np.abs(out_scalar - ref)))
    scale = float(max(np.max(np.abs(ref)), 1.0))
    rel_avx = err_avx / scale
    rel_sca = err_sca / scale
    diff_avx_sca = float(np.max(np.abs(out_fused - out_scalar)))
    rel_avx_sca = diff_avx_sca / scale
    return {
        "rows": rows,
        "cols": cols,
        "n_exc": n_exc,
        "max_abs_ref": scale,
        "max_abs_err_avx512_vs_f64_ref": err_avx,
        "max_rel_err_avx512_vs_f64_ref": rel_avx,
        "max_rel_err_scalar_vs_f64_ref": rel_sca,
        "max_rel_diff_avx512_vs_scalar": rel_avx_sca,
        "passed": bool(n_exc > 1000 and rel_avx < 1e-5 and rel_sca < 1e-5 and rel_avx_sca < 1e-5),
    }


def _bench_b5_shape(lib: ctypes.CDLL, rows: int, cols: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    count = rows * cols
    n_blocks = rows * (cols // 64)

    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.05)
    x = rng.standard_normal(cols, dtype=np.float32)

    packed_sym = np.empty(n_blocks * 16, dtype=np.uint8)
    init_states = np.empty(n_blocks, dtype=np.uint8)
    bf16_scales = np.empty(n_blocks, dtype=np.uint16)

    t_p0 = time.perf_counter_ns()
    lib.tcq8_pack_had128(
        w_f32.ctypes.data, rows, cols,
        packed_sym.ctypes.data, init_states.ctypes.data, bf16_scales.ctypes.data,
    )
    pack_ms = (time.perf_counter_ns() - t_p0) * 1e-6

    # Verify weight reconstruction cosine
    w_rec = np.empty((rows, cols), dtype=np.float32)
    lib.tcq8_unpack_had128(
        w_rec.ctypes.data, packed_sym.ctypes.data, init_states.ctypes.data,
        bf16_scales.ctypes.data, rows, cols,
    )
    weight_cos = _cosine(w_f32.ravel(), w_rec.ravel())

    out_fp32 = np.empty(rows, dtype=np.float32)
    out_scalar = np.empty(rows, dtype=np.float32)
    out_avx = np.empty(rows, dtype=np.float32)

    p_out_fp32 = out_fp32.ctypes.data
    p_out_scalar = out_scalar.ctypes.data
    p_out_avx = out_avx.ctypes.data
    p_w = w_f32.ctypes.data
    p_x = x.ctypes.data
    p_sym = packed_sym.ctypes.data
    p_st = init_states.ctypes.data
    p_sc = bf16_scales.ctypes.data

    lib.fp32_gemv_avx512_f32(p_out_fp32, p_w, p_x, rows, cols)
    lib.tcq8_scalar_gemv_f32(p_out_scalar, p_x, p_sym, p_st, p_sc, rows, cols)
    lib.tcq8_avx512_direct_gemv_f32(p_out_avx, p_x, p_sym, p_st, p_sc, rows, cols)

    max_err_vs_scalar = float(np.max(np.abs(out_avx - out_scalar)))
    matvec_cos_vs_fp32 = _cosine(out_avx, out_fp32)
    rel_l2_vs_fp32 = float(np.linalg.norm(out_avx - out_fp32) / max(np.linalg.norm(out_fp32), 1e-12))

    # Optional cross-check vs libxeno_soma_quant.so
    soma_err = None
    soma_us = None
    if SOMA_QUANT_SO.exists():
        ls = ctypes.CDLL(str(SOMA_QUANT_SO))
        ls.tcq8_matvec_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        ls.tcq8_matvec_f32.restype = None
        out_soma = np.empty(rows, dtype=np.float32)
        p_out_soma = out_soma.ctypes.data
        ls.tcq8_matvec_f32(p_out_soma, p_x, p_sym, p_st, p_sc, rows, cols)
        soma_err = float(np.max(np.abs(out_avx - out_soma)))
        soma_us = _median_us(lambda: ls.tcq8_matvec_f32(p_out_soma, p_x, p_sym, p_st, p_sc, rows, cols), 4, 15)

    # Timings
    t_fp32 = _median_us(lambda: lib.fp32_gemv_avx512_f32(p_out_fp32, p_w, p_x, rows, cols), 6, 31)
    t_scalar = _median_us(lambda: lib.tcq8_scalar_gemv_f32(p_out_scalar, p_x, p_sym, p_st, p_sc, rows, cols), 2, 7)
    t_avx = _median_us(lambda: lib.tcq8_avx512_direct_gemv_f32(p_out_avx, p_x, p_sym, p_st, p_sc, rows, cols), 6, 31)

    logical_bpp = 147.0 / 64.0
    byte_aligned_bpp = (16 + 1 + 2) * 8.0 / 64.0
    packed_bytes = n_blocks * (16 + 1 + 2)
    raw_fp32_bytes = count * 4

    return {
        "shape": [rows, cols],
        "count": count,
        "n_blocks": n_blocks,
        "pack_ms": round(pack_ms, 2),
        "logical_bpp": round(logical_bpp, 6),
        "byte_aligned_bpp": round(byte_aligned_bpp, 6),
        "packed_bytes": packed_bytes,
        "raw_fp32_bytes": raw_fp32_bytes,
        "compression_vs_fp32_logical": round(32.0 / logical_bpp, 4),
        "compression_vs_fp32_byte_aligned": round(raw_fp32_bytes / packed_bytes, 4),
        "weight_cosine": round(weight_cos, 6),
        "matvec_cosine_vs_fp32": round(matvec_cos_vs_fp32, 6),
        "matvec_rel_l2_vs_fp32": round(rel_l2_vs_fp32, 6),
        "max_abs_err_vs_scalar_tcq8": max_err_vs_scalar,
        "max_abs_err_vs_soma_quant": soma_err,
        "median_us_fp32_avx512": round(t_fp32, 2),
        "median_us_scalar_tcq8": round(t_scalar, 2),
        "median_us_soma_quant_tcq8": round(soma_us, 2) if soma_us is not None else None,
        "median_us_avx512_direct_tcq8": round(t_avx, 2),
        "speedup_vs_scalar_tcq8": round(t_scalar / t_avx, 2),
        "speedup_vs_soma_quant_tcq8": round(soma_us / t_avx, 2) if soma_us is not None else None,
        "ratio_vs_fp32_avx512": round(t_fp32 / t_avx, 4),
    }


def _check_fwht128_parity(lib: ctypes.CDLL) -> Dict[str, Any]:
    rng = np.random.default_rng(123)
    x = rng.standard_normal(1024, dtype=np.float32)
    a = x.copy()
    b = x.copy()
    lib.fwht128_scalar(a.ctypes.data, len(a))
    lib.fwht128_avx512(b.ctypes.data, len(b))
    diff = float(np.max(np.abs(a - b)))
    c = b.copy()
    lib.fwht128_avx512(c.ctypes.data, len(c))
    inv_err = float(np.max(np.abs(c - x)))
    return {
        "max_abs_diff_avx512_vs_scalar": diff,
        "involution_max_abs_err": inv_err,
        "passed": bool(diff < 1e-5 and inv_err < 1e-5),
    }


def _run_wasm_smoke_check(lib: ctypes.CDLL) -> Dict[str, Any]:
    if not NATIVE_WASM.exists():
        raise FileNotFoundError(f"Missing WASM binary: {NATIVE_WASM}")

    rng = np.random.default_rng(2026)
    # B1 parity fixture: 32 x 128 BF16 matrix + vector x
    rows, cols = 32, 128
    count = rows * cols
    w_f32 = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.05)
    x = rng.standard_normal(cols, dtype=np.float32)
    w_bf16 = np.empty(count, dtype=np.uint16)
    lib.f32_to_bf16_buf(w_f32.ctypes.data, w_bf16.ctypes.data, count)

    out_cap = 36 + count + (count + 1) // 2 + count * 5
    tile_buf = np.empty(out_cap, dtype=np.uint8)
    tile_len = int(lib.xbt1_pack_bf16(w_bf16.ctypes.data, count, tile_buf.ctypes.data, out_cap))
    tile = tile_buf[:tile_len].copy()
    nat_b1 = np.empty(rows, dtype=np.float32)
    assert lib.xbt1_fused_gemv_f32(nat_b1.ctypes.data, tile.ctypes.data, tile_len, x.ctypes.data, rows, cols) == 0

    # B5 parity fixture: same 32 x 128 matrix packed with TCQ8
    n_blocks = rows * (cols // 64)
    p_sym = np.empty(n_blocks * 16, dtype=np.uint8)
    p_st = np.empty(n_blocks, dtype=np.uint8)
    p_sc = np.empty(n_blocks, dtype=np.uint16)
    lib.tcq8_pack_had128(w_f32.ctypes.data, rows, cols, p_sym.ctypes.data, p_st.ctypes.data, p_sc.ctypes.data)
    nat_fwht = x.copy()
    lib.fwht128_avx512(nat_fwht.ctypes.data, cols)
    nat_b5 = np.empty(rows, dtype=np.float32)
    lib.tcq8_avx512_direct_gemv_f32(
        nat_b5.ctypes.data, x.ctypes.data, p_sym.ctypes.data, p_st.ctypes.data, p_sc.ctypes.data, rows, cols
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fx_path = td_path / "fixture.bin"
        # Save packed buffers in JSON (tiny fixture)
        meta = {
            "wasm": str(NATIVE_WASM),
            "rows": rows,
            "cols": cols,
            "w_bf16_hex": w_bf16.tobytes().hex(),
            "tile_hex": tile.tobytes().hex(),
            "x_hex": x.tobytes().hex(),
            "w_f32_hex": w_f32.tobytes().hex(),
            "p_sym_hex": p_sym.tobytes().hex(),
            "p_st_hex": p_st.tobytes().hex(),
            "p_sc_hex": p_sc.tobytes().hex(),
        }
        fx_path.write_text(json.dumps(meta))

        js_code = r"""
const fs = require('fs');
const meta = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
const wasmBytes = fs.readFileSync(meta.wasm);
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const mem = new Uint8Array(ex.memory.buffer);
let ptr = ex.xib4_fq_wasm_heap_base();
const align16 = (n) => (n + 15) & ~15;
const alloc = (bytes) => { ptr = align16(ptr); const p = ptr; ptr += bytes; return p; };
const writeHex = (hex) => { const buf = Buffer.from(hex, 'hex'); const p = alloc(buf.length); mem.set(buf, p); return [p, buf.length]; };

const rows = meta.rows, cols = meta.cols, count = rows * cols;
const [pBf16, bf16Len] = writeHex(meta.w_bf16_hex);
const [pTileRef, tileLenRef] = writeHex(meta.tile_hex);
const [pX] = writeHex(meta.x_hex);
const [pWf32] = writeHex(meta.w_f32_hex);
const [pSymRef] = writeHex(meta.p_sym_hex);
const [pStRef] = writeHex(meta.p_st_hex);
const [pScRef] = writeHex(meta.p_sc_hex);

// B1: WASM pack + fused GEMV
const outCap = 36 + count + ((count + 1) >> 1) + count * 5;
const pTileOut = alloc(outCap);
const packedLen = Number(ex.xbt1_pack_bf16(pBf16, count, pTileOut, outCap));
const packExact = (packedLen === tileLenRef) && Buffer.from(mem.subarray(pTileOut, pTileOut + packedLen)).equals(Buffer.from(mem.subarray(pTileRef, pTileRef + tileLenRef)));
const pOutB1 = alloc(rows * 4);
const rcB1 = ex.xbt1_fused_gemv_f32(pOutB1, pTileOut, packedLen, pX, rows, cols);
const b1Arr = Array.from(new Float32Array(ex.memory.buffer, pOutB1, rows));

// B5: WASM fwht128 + tcq8 pack + direct GEMV
const pFwht = alloc(cols * 4);
mem.set(mem.subarray(pX, pX + cols * 4), pFwht);
ex.fwht128_avx512(pFwht, cols);
const fwhtArr = Array.from(new Float32Array(ex.memory.buffer, pFwht, cols));

const nBlocks = rows * (cols >> 6);
const pSymOut = alloc(nBlocks * 16);
const pStOut = alloc(nBlocks);
const pScOut = alloc(nBlocks * 2);
ex.tcq8_pack_had128(pWf32, rows, cols, pSymOut, pStOut, pScOut);
const pOutB5 = alloc(rows * 4);
ex.tcq8_avx512_direct_gemv_f32(pOutB5, pX, pSymRef, pStRef, pScRef, rows, cols);
const b5Arr = Array.from(new Float32Array(ex.memory.buffer, pOutB5, rows));

const tcqPackSymExact = Buffer.from(mem.subarray(pSymOut, pSymOut + nBlocks * 16)).equals(Buffer.from(mem.subarray(pSymRef, pSymRef + nBlocks * 16)));
const tcqPackScExact = Buffer.from(mem.subarray(pScOut, pScOut + nBlocks * 2)).equals(Buffer.from(mem.subarray(pScRef, pScRef + nBlocks * 2)));

console.log(JSON.stringify({
  wasm_bytes: wasmBytes.length,
  imports_count: imports.length,
  zero_imports_ok: ex.xib4_fq_zero_imports_ok() === 1,
  wasm_has_avx512: ex.xib4_fq_has_avx512(),
  b1_pack_exact: packExact,
  b1_rc: rcB1,
  b1_out: b1Arr,
  fwht_out: fwhtArr,
  b5_pack_sym_exact: tcqPackSymExact,
  b5_pack_sc_exact: tcqPackScExact,
  b5_out: b5Arr,
}));
"""
        proc = subprocess.run(
            ["node", "-e", js_code, str(fx_path)],
            capture_output=True, text=True, check=True,
        )
        res = json.loads(proc.stdout)

    wasm_b1 = np.array(res["b1_out"], dtype=np.float32)
    wasm_fwht = np.array(res["fwht_out"], dtype=np.float32)
    wasm_b5 = np.array(res["b5_out"], dtype=np.float32)

    b1_diff = float(np.max(np.abs(wasm_b1 - nat_b1)))
    fwht_diff = float(np.max(np.abs(wasm_fwht - nat_fwht)))
    b5_diff = float(np.max(np.abs(wasm_b5 - nat_b5)))

    return {
        "wasm_path": str(NATIVE_WASM),
        "wasm_bytes": int(res["wasm_bytes"]),
        "imports_count": int(res["imports_count"]),
        "zero_imports_ok": bool(res["zero_imports_ok"]),
        "b1_pack_bit_exact": bool(res["b1_pack_exact"]),
        "b1_gemv_max_abs_diff": b1_diff,
        "b5_fwht128_max_abs_diff": fwht_diff,
        "b5_pack_sym_bit_exact": bool(res["b5_pack_sym_exact"]),
        "b5_pack_scale_bit_exact": bool(res["b5_pack_sc_exact"]),
        "b5_gemv_max_abs_diff": b5_diff,
        "parity_ok": bool(
            res["imports_count"] == 0
            and res["b1_pack_exact"]
            and res["b1_rc"] == 0
            and b1_diff < 1e-5
            and fwht_diff < 1e-5
            and b5_diff < 1e-5
        ),
    }


def run_b1_b5() -> Dict[str, Any]:
    t0 = time.perf_counter()
    lib = _load_lib()

    b1_2048 = _bench_b1_shape(lib, 2048, 2048, seed=41)
    b1_4096 = _bench_b1_shape(lib, 4096, 1024, seed=42)
    b1_exc = _check_b1_exception_edge_cases(lib)

    fwht_check = _check_fwht128_parity(lib)
    b5_1024 = _bench_b5_shape(lib, 1024, 1024, seed=51)
    b5_2048 = _bench_b5_shape(lib, 2048, 2048, seed=52)

    wasm_check = _run_wasm_smoke_check(lib)
    elapsed_s = time.perf_counter() - t0

    return {
        "has_avx512": bool(lib.xib4_fq_has_avx512()),
        "b1_xbt1_fused_avx512": {
            "2048x2048": b1_2048,
            "4096x1024": b1_4096,
            "exception_edge_case": b1_exc,
        },
        "b5_tcq8_avx512_direct": {
            "fwht128_check": fwht_check,
            "1024x1024": b5_1024,
            "2048x2048": b5_2048,
        },
        "wasm32": wasm_check,
        "elapsed_s": round(elapsed_s, 3),
    }


if __name__ == "__main__":
    print(json.dumps(run_b1_b5(), indent=2))
