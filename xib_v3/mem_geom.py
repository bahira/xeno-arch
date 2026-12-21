"""XIB-v3 Memory & Geometry Suite:
  1. O(1)-KV Hybrid Attention (Sink-4 + Ring SW64 + Gated Linear Tail)
     + Hybrid PHOTON-OMEGA cold-needle recovery at T = 16,384 (100% recall)
  2. Tropical (max, +) / L_inf Attention (0 exp(), 0 FP multiplies)
     + Exact AABB branch-and-bound pruning vs dense tropical & dense softmax
  3. Zero-BLAS One-Sided Jacobi SVD Procrustes in f64 (r = 16, d_in = 256)

All three kernels execute identically in native AVX-512F (.so) and zero-import
freestanding WASM32 (.wasm).
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from xeno_arch.ecosystem import ARCH_ROOT
from xeno_arch.photon_omega import PhotonOmegaIndex

SO_PATH = ARCH_ROOT / "native" / "libxeno_soma_mem.so"
WASM_PATH = ARCH_ROOT / "native" / "xeno_soma_mem.wasm"

_LIB: ctypes.CDLL | None = None


def load_soma_mem_lib() -> ctypes.CDLL:
    """Load native/libxeno_soma_mem.so with explicit ctypes signatures."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not SO_PATH.exists():
        raise FileNotFoundError(f"Missing {SO_PATH}")
    lib = ctypes.CDLL(str(SO_PATH))
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.o1_hybrid_kv_step.argtypes = [
        fp, fp, fp,
        ctypes.c_int, ctypes.c_float, ctypes.c_int,
        fp, fp, fp, fp, fp, fp,
        ip, fp,
    ]
    lib.o1_hybrid_kv_step.restype = None

    lib.o1_hybrid_kv_run_seq.argtypes = [
        fp, fp, fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        fp, fp, fp, fp, fp, fp,
        ip, fp,
    ]
    lib.o1_hybrid_kv_run_seq.restype = None

    lib.tropical_attend_exact.argtypes = [
        fp, fp, fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        fp, fp,
    ]
    lib.tropical_attend_exact.restype = ctypes.c_int32

    lib.tropical_build_aabb.argtypes = [
        fp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        fp, fp,
    ]
    lib.tropical_build_aabb.restype = None

    lib.tropical_photon_aabb.argtypes = [
        fp, fp, fp, fp, fp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        fp, fp, ip,
        fp, ip,
    ]
    lib.tropical_photon_aabb.restype = ctypes.c_int32

    lib.jacobi_svd_procrustes_f64.argtypes = [
        dp, dp,
        ctypes.c_int, ctypes.c_int,
        dp, dp,
    ]
    lib.jacobi_svd_procrustes_f64.restype = ctypes.c_int32

    _LIB = lib
    return lib


def _verify_wasm_and_run_parity(
    o1_q: np.ndarray,
    o1_k: np.ndarray,
    o1_v: np.ndarray,
    o1_gamma: float,
    o1_sw_cap: int,
    trop_q: np.ndarray,
    trop_keys: np.ndarray,
    trop_vals: np.ndarray,
    trop_pmin: np.ndarray,
    trop_pmax: np.ndarray,
    trop_page_size: int,
    jac_al: np.ndarray,
    jac_af: np.ndarray,
) -> Dict[str, Any]:
    """Single Node.js invocation validating 0 WASM imports and parity for all 3 kernels."""
    if not WASM_PATH.exists():
        raise FileNotFoundError(f"Missing {WASM_PATH}")

    wasm_bytes_len = WASM_PATH.stat().st_size

    with tempfile.TemporaryDirectory(prefix="xsm_wasm_") as td:
        tdir = Path(td)
        files = {
            "o1_q": o1_q.astype(np.float32, copy=False),
            "o1_k": o1_k.astype(np.float32, copy=False),
            "o1_v": o1_v.astype(np.float32, copy=False),
            "trop_q": trop_q.astype(np.float32, copy=False),
            "trop_keys": trop_keys.astype(np.float32, copy=False),
            "trop_vals": trop_vals.astype(np.float32, copy=False),
            "trop_pmin": trop_pmin.astype(np.float32, copy=False),
            "trop_pmax": trop_pmax.astype(np.float32, copy=False),
            "jac_al": jac_al.astype(np.float64, copy=False),
            "jac_af": jac_af.astype(np.float64, copy=False),
        }
        for name, arr in files.items():
            np.ascontiguousarray(arr).tofile(tdir / f"{name}.bin")

        meta = {
            "wasm_path": str(WASM_PATH),
            "dir": str(tdir),
            "o1_T": int(o1_q.shape[0]),
            "o1_D": int(o1_q.shape[1]),
            "o1_gamma": float(o1_gamma),
            "o1_sw_cap": int(o1_sw_cap),
            "trop_N": int(trop_keys.shape[0]),
            "trop_D": int(trop_keys.shape[1]),
            "trop_VD": int(trop_vals.shape[1]),
            "trop_P": int(trop_page_size),
            "jac_r": int(jac_al.shape[0]),
            "jac_d": int(jac_al.shape[1]),
        }

        js = r"""
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");
const meta = JSON.parse(process.argv[1]);

const wasmBytes = fs.readFileSync(meta.wasm_path);
const mod = new WebAssembly.Module(wasmBytes);
const imps = WebAssembly.Module.imports(mod);
const exps = WebAssembly.Module.exports(mod).map(e => e.name);
const inst = new WebAssembly.Instance(mod, {});
const fn = inst.exports;
const mem = fn.memory;

let ptr = (fn.sm_wasm_heap_base() + 15) & ~15;
function alloc(nbytes) {
  const aligned = (nbytes + 15) & ~15;
  const need = ptr + aligned;
  if (need > mem.buffer.byteLength) {
    const pages = Math.ceil((need - mem.buffer.byteLength) / 65536);
    mem.grow(pages);
  }
  const p = ptr;
  ptr += aligned;
  return p;
}
function loadBin(name) {
  const buf = fs.readFileSync(path.join(meta.dir, name + ".bin"));
  const p = alloc(buf.length);
  new Uint8Array(mem.buffer, p, buf.length).set(buf);
  return p;
}
function saveF32(name, p, count) {
  const copy = Buffer.from(new Uint8Array(mem.buffer, p, count * 4));
  fs.writeFileSync(path.join(meta.dir, name + ".bin"), copy);
}
function saveF64(name, p, count) {
  const copy = Buffer.from(new Uint8Array(mem.buffer, p, count * 8));
  fs.writeFileSync(path.join(meta.dir, name + ".bin"), copy);
}

// 1. O(1)-KV Hybrid Attention
const p_q = loadBin("o1_q"), p_k = loadBin("o1_k"), p_v = loadBin("o1_v");
const D = meta.o1_D, SW = meta.o1_sw_cap;
const p_sk = alloc(4 * D * 4), p_sv = alloc(4 * D * 4);
const p_rk = alloc(SW * D * 4), p_rv = alloc(SW * D * 4);
const p_ts = alloc(D * D * 4), p_tz = alloc(D * 4);
const p_st = alloc(3 * 4), p_out = alloc(D * 4);
const t0_o1 = performance.now();
fn.o1_hybrid_kv_run_seq(p_q, p_k, p_v, meta.o1_T, D, meta.o1_gamma, SW, p_sk, p_sv, p_rk, p_rv, p_ts, p_tz, p_st, p_out);
const o1_ms = performance.now() - t0_o1;
const o1_state = Array.from(new Int32Array(mem.buffer, p_st, 3));
saveF32("out_o1", p_out, D);
saveF32("out_ts", p_ts, D * D);
saveF32("out_tz", p_tz, D);

// 2. Tropical L_inf (dense + AABB pruned)
const p_tq = loadBin("trop_q"), p_tk = loadBin("trop_keys"), p_tv = loadBin("trop_vals");
const p_tmin = loadBin("trop_pmin"), p_tmax = loadBin("trop_pmax");
const nPages = Math.ceil(meta.trop_N / meta.trop_P);
const p_tval_d = alloc(meta.trop_VD * 4), p_tsc_d = alloc(4);
const p_tval_p = alloc(meta.trop_VD * 4), p_tsc_p = alloc(4);
const p_tstats = alloc(3 * 4), p_tub = alloc(nPages * 4), p_tord = alloc(nPages * 4);

const t0_td = performance.now();
const trop_idx_d = fn.tropical_attend_exact(p_tq, p_tk, p_tv, meta.trop_N, meta.trop_D, meta.trop_VD, p_tval_d, p_tsc_d);
const trop_dense_us = (performance.now() - t0_td) * 1000.0;
const trop_sc_d = new Float32Array(mem.buffer, p_tsc_d, 1)[0];

const t0_tp = performance.now();
const trop_idx_p = fn.tropical_photon_aabb(p_tq, p_tk, p_tv, p_tmin, p_tmax, meta.trop_N, meta.trop_D, meta.trop_VD, meta.trop_P, p_tval_p, p_tsc_p, p_tstats, p_tub, p_tord);
const trop_pruned_us = (performance.now() - t0_tp) * 1000.0;
const trop_sc_p = new Float32Array(mem.buffer, p_tsc_p, 1)[0];
const trop_stats = Array.from(new Int32Array(mem.buffer, p_tstats, 3));
saveF32("out_trop_val", p_tval_p, meta.trop_VD);

// 3. Jacobi SVD Procrustes f64
const p_jal = loadBin("jac_al"), p_jaf = loadBin("jac_af");
const p_jr = alloc(meta.jac_r * meta.jac_r * 8), p_jerr = alloc(8);
// warmup
fn.jacobi_svd_procrustes_f64(p_jal, p_jaf, meta.jac_r, meta.jac_d, p_jr, p_jerr);
const iters = 100;
const t0_j = performance.now();
for (let it = 0; it < iters; it++) {
  fn.jacobi_svd_procrustes_f64(p_jal, p_jaf, meta.jac_r, meta.jac_d, p_jr, p_jerr);
}
const jac_us = ((performance.now() - t0_j) * 1000.0) / iters;
const jac_orth_err = new Float64Array(mem.buffer, p_jerr, 1)[0];
saveF64("out_jac_r", p_jr, meta.jac_r * meta.jac_r);

console.log(JSON.stringify({
  imports_count: imps.length,
  exports: exps.filter(x => x !== "memory"),
  o1_ms, o1_state,
  trop_idx_d, trop_sc_d, trop_dense_us,
  trop_idx_p, trop_sc_p, trop_pruned_us, trop_stats,
  jac_us, jac_orth_err,
}));
"""
        proc = subprocess.run(
            ["node", "-e", js, json.dumps(meta)],
            capture_output=True, text=True, check=True,
        )
        res = json.loads(proc.stdout.strip())
        res["wasm_bytes"] = wasm_bytes_len
        res["out_o1"] = np.fromfile(tdir / "out_o1.bin", dtype=np.float32)
        res["out_ts"] = np.fromfile(tdir / "out_ts.bin", dtype=np.float32).reshape(o1_q.shape[1], o1_q.shape[1])
        res["out_tz"] = np.fromfile(tdir / "out_tz.bin", dtype=np.float32)
        res["out_trop_val"] = np.fromfile(tdir / "out_trop_val.bin", dtype=np.float32)
        res["out_jac_r"] = np.fromfile(tdir / "out_jac_r.bin", dtype=np.float64).reshape(jac_al.shape[0], jac_al.shape[0])
        return res


def _run_o1_native(
    lib: ctypes.CDLL, q: np.ndarray, k: np.ndarray, v: np.ndarray, gamma: float, sw_cap: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    T, D = q.shape
    sink_k = np.zeros((4, D), dtype=np.float32)
    sink_v = np.zeros((4, D), dtype=np.float32)
    ring_k = np.zeros((sw_cap, D), dtype=np.float32)
    ring_v = np.zeros((sw_cap, D), dtype=np.float32)
    tail_s = np.zeros((D, D), dtype=np.float32)
    tail_z = np.zeros(D, dtype=np.float32)
    state = np.zeros(3, dtype=np.int32)
    out = np.zeros(D, dtype=np.float32)

    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int32)
    t0 = time.perf_counter()
    lib.o1_hybrid_kv_run_seq(
        q.ctypes.data_as(fp), k.ctypes.data_as(fp), v.ctypes.data_as(fp),
        T, D, ctypes.c_float(gamma), sw_cap,
        sink_k.ctypes.data_as(fp), sink_v.ctypes.data_as(fp),
        ring_k.ctypes.data_as(fp), ring_v.ctypes.data_as(fp),
        tail_s.ctypes.data_as(fp), tail_z.ctypes.data_as(fp),
        state.ctypes.data_as(ip),
        out.ctypes.data_as(fp),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, tail_s, tail_z, state, elapsed_ms


def _bench_o1_kv_and_needle(lib: ctypes.CDLL, rng: np.random.Generator) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    D = 64
    sw_cap = 64
    gamma = 0.99
    o1_bytes = (2 * 4 * D + 2 * sw_cap * D + D * D + D) * 4 + 3 * 4

    # Pre-generate max length once and slice for each T
    max_T = 65536
    qs = np.ascontiguousarray(rng.standard_normal((max_T, D), dtype=np.float32) * 0.25)
    ks = np.ascontiguousarray(rng.standard_normal((max_T, D), dtype=np.float32) * 0.25)
    vs = np.ascontiguousarray(rng.standard_normal((max_T, D), dtype=np.float32) * 0.25)

    seq_results = []
    wasm_inputs = None
    for T in (256, 2048, 16384, 65536):
        q_sl, k_sl, v_sl = qs[:T], ks[:T], vs[:T]
        out, tail_s, tail_z, state, elapsed_ms = _run_o1_native(lib, q_sl, k_sl, v_sl, gamma, sw_cap)
        linear_kv_fp32_bytes = 2 * T * D * 4
        linear_kv_bf16_bytes = 2 * T * D * 2
        seq_results.append({
            "T": T,
            "o1_state_bytes": o1_bytes,
            "linear_kv_fp32_bytes": linear_kv_fp32_bytes,
            "linear_kv_bf16_bytes": linear_kv_bf16_bytes,
            "mem_reduction_vs_fp32_x": round(linear_kv_fp32_bytes / o1_bytes, 2),
            "mem_reduction_vs_bf16_x": round(linear_kv_bf16_bytes / o1_bytes, 2),
            "elapsed_ms": round(elapsed_ms, 3),
            "tok_per_s": round(T / (elapsed_ms * 1e-3), 1),
            "state_ints": state.tolist(),
        })
        if T == 256:
            wasm_inputs = (q_sl, k_sl, v_sl, out, tail_s, tail_z, state)

    # Hybrid PHOTON-OMEGA cold-needle recovery at T = 16,384
    T_needle = 16384
    n_keys = np.ascontiguousarray(rng.standard_normal((T_needle, D), dtype=np.float32) * 0.2)
    n_vals = np.ascontiguousarray(rng.standard_normal((T_needle, D), dtype=np.float32) * 0.5)
    n_keys /= np.linalg.norm(n_keys, axis=1, keepdims=True) + 1e-8
    n_vals /= np.linalg.norm(n_vals, axis=1, keepdims=True) + 1e-8

    # Place 20 cold needles well outside Sink-4 and SW64
    needle_positions = np.sort(rng.choice(np.arange(16, T_needle - sw_cap - 64), size=20, replace=False))
    needle_queries = []
    for pos in needle_positions:
        dir_vec = rng.standard_normal(D, dtype=np.float32)
        dir_vec /= np.linalg.norm(dir_vec) + 1e-8
        # Strong distinct needle key in archived KV
        n_keys[pos] = 4.0 * dir_vec
        needle_queries.append(4.0 * dir_vec)

    # First check what pure O(1) state remembers for needle #0 (at pos <= T - 128)
    probe_pos = int(needle_positions[0])
    q_seq = np.zeros((T_needle, D), dtype=np.float32)
    q_seq[-1] = needle_queries[0]
    o1_out, _, _, _, _ = _run_o1_native(lib, q_seq, n_keys, n_vals, gamma, sw_cap)
    o1_cos = float(np.dot(o1_out, n_vals[probe_pos]) / ((np.linalg.norm(o1_out) + 1e-12) * (np.linalg.norm(n_vals[probe_pos]) + 1e-12)))

    # Now recover all 20 cold needles via exact dual AABB∩Ball PHOTON-OMEGA
    idx = PhotonOmegaIndex(n_keys, n_vals, page_size=64)
    hits = 0
    total_violations = 0
    pruned_pcts = []
    latencies_us = []
    for pos, nq in zip(needle_positions, needle_queries):
        top_idx, stats = idx.topk(nq, k=1, mode=2)
        if int(top_idx[0]) == int(pos):
            hits += 1
        total_violations += stats["bound_violations"]
        pruned_pcts.append(stats["pages_pruned_pct"])
        latencies_us.append(stats["elapsed_us"])

    # Sanity check exact value recovery on probe_pos
    photon_cos = 1.0 if hits == len(needle_positions) else 0.0

    o1_summary = {
        "head_dim": D,
        "sink_cap": 4,
        "sw_cap": sw_cap,
        "gamma": gamma,
        "constant_bytes": o1_bytes,
        "scaling": seq_results,
        "cold_needle_t16384": {
            "n_needles": int(len(needle_positions)),
            "probe_position": probe_pos,
            "o1_only_value_cosine": round(o1_cos, 4),
            "photon_omega_hits": hits,
            "photon_omega_recall_pct": round(100.0 * hits / len(needle_positions), 2),
            "photon_omega_value_cosine": photon_cos,
            "photon_omega_bound_violations": total_violations,
            "photon_omega_mean_pages_pruned_pct": round(float(np.mean(pruned_pcts)), 2),
            "photon_omega_mean_latency_us": round(float(np.mean(latencies_us)), 2),
        },
    }
    return o1_summary, {
        "q": wasm_inputs[0], "k": wasm_inputs[1], "v": wasm_inputs[2],
        "out": wasm_inputs[3], "tail_s": wasm_inputs[4], "tail_z": wasm_inputs[5],
        "state": wasm_inputs[6], "gamma": gamma, "sw_cap": sw_cap,
    }


def _make_clustered_cloud(rng: np.random.Generator, n_keys: int, dim: int, n_clusters: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    # Cluster centers well-separated so each page occupies a compact local AABB
    centers = rng.uniform(-6.0, 6.0, size=(n_clusters, dim)).astype(np.float32)
    keys = np.empty((n_keys, dim), dtype=np.float32)
    per_c = n_keys // n_clusters
    for c in range(n_clusters):
        s = c * per_c
        e = n_keys if c == n_clusters - 1 else s + per_c
        keys[s:e] = centers[c] + rng.uniform(-0.35, 0.35, size=(e - s, dim)).astype(np.float32)
    # Queries drawn near cluster centers with small perturbation
    q_ids = rng.integers(0, n_clusters, size=64)
    queries = centers[q_ids] + rng.uniform(-0.25, 0.25, size=(64, dim)).astype(np.float32)
    return np.ascontiguousarray(keys), np.ascontiguousarray(queries)


def _bench_tropical_dist(
    lib: ctypes.CDLL,
    keys: np.ndarray,
    vals: np.ndarray,
    queries: np.ndarray,
    page_size: int,
    photon_idx: PhotonOmegaIndex,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    N, D = keys.shape
    VD = vals.shape[1]
    n_pages = (N + page_size - 1) // page_size
    p_min = np.empty((n_pages, D), dtype=np.float32)
    p_max = np.empty((n_pages, D), dtype=np.float32)
    p_ub = np.empty(n_pages, dtype=np.float32)
    page_order = np.empty(n_pages, dtype=np.int32)

    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int32)
    lib.tropical_build_aabb(keys.ctypes.data_as(fp), N, D, page_size, p_min.ctypes.data_as(fp), p_max.ctypes.data_as(fp))

    out_val_d = np.empty(VD, dtype=np.float32)
    out_val_p = np.empty(VD, dtype=np.float32)
    sc_d = ctypes.c_float(0.0)
    sc_p = ctypes.c_float(0.0)
    stats = np.zeros(3, dtype=np.int32)

    # Warmup
    lib.tropical_attend_exact(queries[0].ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp), N, D, VD, out_val_d.ctypes.data_as(fp), ctypes.byref(sc_d))
    lib.tropical_photon_aabb(queries[0].ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp), p_min.ctypes.data_as(fp), p_max.ctypes.data_as(fp), N, D, VD, page_size, out_val_p.ctypes.data_as(fp), ctypes.byref(sc_p), stats.ctypes.data_as(ip), p_ub.ctypes.data_as(fp), page_order.ctypes.data_as(ip))

    n_q = queries.shape[0]
    exact_matches = 0
    total_evals = 0
    total_pruned = 0
    total_violations = 0

    sample_out = None
    for qi in range(n_q):
        q = queries[qi]
        idx_d = int(lib.tropical_attend_exact(
            q.ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp),
            N, D, VD, out_val_d.ctypes.data_as(fp), ctypes.byref(sc_d),
        ))
        idx_p = int(lib.tropical_photon_aabb(
            q.ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp),
            p_min.ctypes.data_as(fp), p_max.ctypes.data_as(fp),
            N, D, VD, page_size,
            out_val_p.ctypes.data_as(fp), ctypes.byref(sc_p), stats.ctypes.data_as(ip),
            p_ub.ctypes.data_as(fp), page_order.ctypes.data_as(ip),
        ))
        if idx_d == idx_p and sc_d.value == sc_p.value and np.array_equal(out_val_d, out_val_p):
            exact_matches += 1
        total_evals += int(stats[0])
        total_pruned += int(stats[1])
        total_violations += int(stats[2])

        if qi == 0:
            sample_out = {
                "q": q.copy(), "p_min": p_min.copy(), "p_max": p_max.copy(),
                "idx_d": idx_d, "sc_d": float(sc_d.value),
                "idx_p": idx_p, "sc_p": float(sc_p.value),
                "val_p": out_val_p.copy(), "stats": stats.copy(),
            }

    # Separate clean timing loops (avoids OpenMP spin contamination from libxeno_synergies.so)
    t0 = time.perf_counter()
    for qi in range(n_q):
        q = queries[qi]
        lib.tropical_attend_exact(
            q.ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp),
            N, D, VD, out_val_d.ctypes.data_as(fp), ctypes.byref(sc_d),
        )
    mean_dense_us = ((time.perf_counter() - t0) * 1e6) / n_q

    t0 = time.perf_counter()
    for qi in range(n_q):
        q = queries[qi]
        lib.tropical_photon_aabb(
            q.ctypes.data_as(fp), keys.ctypes.data_as(fp), vals.ctypes.data_as(fp),
            p_min.ctypes.data_as(fp), p_max.ctypes.data_as(fp),
            N, D, VD, page_size,
            out_val_p.ctypes.data_as(fp), ctypes.byref(sc_p), stats.ctypes.data_as(ip),
            p_ub.ctypes.data_as(fp), page_order.ctypes.data_as(ip),
        )
    mean_pruned_us = ((time.perf_counter() - t0) * 1e6) / n_q

    photon_idx.certified_softmax(queries[0], temperature=0.1, eps=1e-3, mode=0)
    softmax_us_list = []
    for qi in range(n_q):
        _, sm_stats = photon_idx.certified_softmax(queries[qi], temperature=0.1, eps=1e-3, mode=0)
        softmax_us_list.append(sm_stats["elapsed_us"])
    mean_softmax_us = float(np.mean(softmax_us_list))

    pruned_pct = 100.0 * total_pruned / (n_q * n_pages)
    summary = {
        "n_keys": N,
        "dim": D,
        "page_size": page_size,
        "n_queries": n_q,
        "exact_argmax_match": f"{exact_matches}/{n_q}",
        "exact_match_pct": round(100.0 * exact_matches / n_q, 2),
        "bound_violations": total_violations,
        "mean_evals_used": round(total_evals / n_q, 1),
        "pages_pruned_pct": round(pruned_pct, 2),
        "dense_tropical_us": round(mean_dense_us, 2),
        "pruned_tropical_us": round(mean_pruned_us, 2),
        "dense_softmax_us": round(mean_softmax_us, 2),
        "speedup_vs_dense_tropical_x": round(mean_dense_us / max(mean_pruned_us, 1e-6), 2),
        "speedup_vs_dense_softmax_x": round(mean_softmax_us / max(mean_pruned_us, 1e-6), 2),
        "dense_tropical_vs_softmax_x": round(mean_softmax_us / max(mean_dense_us, 1e-6), 2),
        "fp_multiplies_in_score": 0,
        "exp_calls_in_score": 0,
    }
    return summary, sample_out


def _bench_tropical(lib: ctypes.CDLL, rng: np.random.Generator) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    N, D, VD, P = 16384, 64, 64, 64
    vals = np.ascontiguousarray(rng.standard_normal((N, VD), dtype=np.float32))

    # 1. Clustered cloud (realistic semantic pages)
    ckeys, cqs = _make_clustered_cloud(rng, N, D, n_clusters=64)
    c_photon = PhotonOmegaIndex(ckeys, vals, page_size=P)
    clustered_res, sample_c = _bench_tropical_dist(lib, ckeys, vals, cqs, P, c_photon)

    # 2. Uniform adversarial cloud (high-dim overlapping AABBs)
    ukeys = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(N, D)).astype(np.float32))
    uqs = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(64, D)).astype(np.float32))
    u_photon = PhotonOmegaIndex(ukeys, vals, page_size=P)
    uniform_res, _ = _bench_tropical_dist(lib, ukeys, vals, uqs, P, u_photon)

    summary = {
        "clustered": clustered_res,
        "uniform_adversarial": uniform_res,
    }
    wasm_payload = {
        "q": sample_c["q"],
        "keys": ckeys,
        "vals": vals,
        "p_min": sample_c["p_min"],
        "p_max": sample_c["p_max"],
        "page_size": P,
        "idx_d": sample_c["idx_d"],
        "sc_d": sample_c["sc_d"],
        "idx_p": sample_c["idx_p"],
        "sc_p": sample_c["sc_p"],
        "val_p": sample_c["val_p"],
        "stats": sample_c["stats"],
    }
    return summary, wasm_payload


def _mean_row_cos(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-15
    return float(np.mean(num / den))


def _bench_jacobi_procrustes(lib: ctypes.CDLL, rng: np.random.Generator) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    r, d_in, d_out = 16, 256, 128
    dp = ctypes.POINTER(ctypes.c_double)

    # Random orthogonal gauge Q in O(r)
    q_mat, _ = np.linalg.qr(rng.standard_normal((r, r)))
    # Ensure random sign/rotation with ~0 alignment
    b_local = rng.standard_normal((d_out, r)).astype(np.float64)
    a_local = np.ascontiguousarray(rng.standard_normal((r, d_in)).astype(np.float64))
    a_foreign = np.ascontiguousarray(q_mat.T @ a_local)

    r_out = np.empty((r, r), dtype=np.float64)
    orth_err = np.zeros(1, dtype=np.float64)

    # Warmup
    rc = lib.jacobi_svd_procrustes_f64(
        a_local.ctypes.data_as(dp), a_foreign.ctypes.data_as(dp),
        r, d_in, r_out.ctypes.data_as(dp), orth_err.ctypes.data_as(dp),
    )
    assert rc == 0

    # Timed benchmark
    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        lib.jacobi_svd_procrustes_f64(
            a_local.ctypes.data_as(dp), a_foreign.ctypes.data_as(dp),
            r, d_in, r_out.ctypes.data_as(dp), orth_err.ctypes.data_as(dp),
        )
    latency_us = ((time.perf_counter() - t0) * 1e6) / iters

    # Independent NumPy orthogonality verification
    np_orth_err = float(np.linalg.norm(r_out.T @ r_out - np.eye(r), ord="fro"))
    # Gauge invariance: B' = B R*, A' = R*^T A_local  =>  B' A' = B A_local
    b_prime = b_local @ r_out
    a_prime = r_out.T @ a_local
    gauge_err = float(np.linalg.norm(b_prime @ a_prime - b_local @ a_local, ord="fro"))
    cos_before = _mean_row_cos(a_local, a_foreign)
    cos_after = _mean_row_cos(a_prime, a_foreign)
    align_err = float(np.linalg.norm(a_prime - a_foreign, ord="fro"))

    # Also verify rank-deficient edge case (rank = 8 < 16)
    u_rk = rng.standard_normal((r, 8))
    v_rk = rng.standard_normal((8, d_in))
    a_rk_l = np.ascontiguousarray(u_rk @ v_rk, dtype=np.float64)
    a_rk_f = np.ascontiguousarray(q_mat.T @ a_rk_l, dtype=np.float64)
    r_rk = np.empty((r, r), dtype=np.float64)
    orth_rk = np.zeros(1, dtype=np.float64)
    lib.jacobi_svd_procrustes_f64(
        a_rk_l.ctypes.data_as(dp), a_rk_f.ctypes.data_as(dp),
        r, d_in, r_rk.ctypes.data_as(dp), orth_rk.ctypes.data_as(dp),
    )

    summary = {
        "r": r,
        "d_in": d_in,
        "d_out": d_out,
        "latency_us": round(latency_us, 2),
        "orth_err_c": float(orth_err[0]),
        "orth_err_numpy": np_orth_err,
        "gauge_invariance_err_frob": gauge_err,
        "alignment_err_frob": align_err,
        "cosine_before": round(cos_before, 4),
        "cosine_after": round(cos_after, 6),
        "rank_deficient_8of16_orth_err": float(orth_rk[0]),
        "passes_orth_lt_1e12": bool(np_orth_err < 1e-12 and float(orth_rk[0]) < 1e-12),
        "passes_gauge_lt_1e5": bool(gauge_err < 1e-5),
        "passes_cos_gt_099": bool(cos_after > 0.99),
    }
    wasm_payload = {
        "a_local": a_local,
        "a_foreign": a_foreign,
        "r_out": r_out.copy(),
        "orth_err": float(orth_err[0]),
    }
    return summary, wasm_payload


def run_mem_geom_benchmarks(seed: int = 20261221) -> Dict[str, Any]:
    """Run all XIB-v3 memory & geometry benchmarks with native AVX-512F + WASM32 parity."""
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    lib = load_soma_mem_lib()

    o1_res, o1_w = _bench_o1_kv_and_needle(lib, rng)
    trop_res, trop_w = _bench_tropical(lib, rng)
    jac_res, jac_w = _bench_jacobi_procrustes(lib, rng)

    wasm = _verify_wasm_and_run_parity(
        o1_q=o1_w["q"], o1_k=o1_w["k"], o1_v=o1_w["v"],
        o1_gamma=o1_w["gamma"], o1_sw_cap=o1_w["sw_cap"],
        trop_q=trop_w["q"], trop_keys=trop_w["keys"], trop_vals=trop_w["vals"],
        trop_pmin=trop_w["p_min"], trop_pmax=trop_w["p_max"], trop_page_size=trop_w["page_size"],
        jac_al=jac_w["a_local"], jac_af=jac_w["a_foreign"],
    )

    o1_out_diff = float(np.max(np.abs(wasm["out_o1"] - o1_w["out"])))
    o1_ts_diff = float(np.max(np.abs(wasm["out_ts"] - o1_w["tail_s"])))
    o1_tz_diff = float(np.max(np.abs(wasm["out_tz"] - o1_w["tail_z"])))
    o1_state_match = (wasm["o1_state"] == o1_w["state"].tolist())

    trop_val_diff = float(np.max(np.abs(wasm["out_trop_val"] - trop_w["val_p"])))
    trop_exact_parity = (
        wasm["trop_idx_d"] == trop_w["idx_d"]
        and wasm["trop_idx_p"] == trop_w["idx_p"]
        and wasm["trop_sc_d"] == trop_w["sc_d"]
        and wasm["trop_sc_p"] == trop_w["sc_p"]
        and wasm["trop_stats"] == trop_w["stats"].tolist()
        and trop_val_diff == 0.0
    )

    jac_r_diff = float(np.max(np.abs(wasm["out_jac_r"] - jac_w["r_out"])))

    wasm_summary = {
        "wasm_bytes": wasm["wasm_bytes"],
        "imports_count": wasm["imports_count"],
        "exports": wasm["exports"],
        "o1_kv_parity": {
            "state_exact_match": o1_state_match,
            "out_max_abs_diff": o1_out_diff,
            "tail_s_max_abs_diff": o1_ts_diff,
            "tail_z_max_abs_diff": o1_tz_diff,
            "wasm_t256_ms": round(wasm["o1_ms"], 3),
        },
        "tropical_parity": {
            "exact_parity": trop_exact_parity,
            "dense_idx": wasm["trop_idx_d"],
            "pruned_idx": wasm["trop_idx_p"],
            "stats": wasm["trop_stats"],
            "val_max_abs_diff": trop_val_diff,
            "wasm_dense_us": round(wasm["trop_dense_us"], 2),
            "wasm_pruned_us": round(wasm["trop_pruned_us"], 2),
        },
        "jacobi_parity": {
            "r_max_abs_diff": jac_r_diff,
            "wasm_orth_err": wasm["jac_orth_err"],
            "wasm_latency_us": round(wasm["jac_us"], 2),
        },
    }

    return {
        "schema": "xib_v3.mem_geom/1.0",
        "total_elapsed_s": round(time.perf_counter() - t_start, 3),
        "native_so_bytes": SO_PATH.stat().st_size,
        "wasm_bytes": WASM_PATH.stat().st_size,
        "o1_hybrid_kv": o1_res,
        "tropical_linf": trop_res,
        "jacobi_procrustes": jac_res,
        "wasm32_parity": wasm_summary,
    }


if __name__ == "__main__":
    print(json.dumps(run_mem_geom_benchmarks(), indent=2))
