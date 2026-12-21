"""Python ctypes driver for XENO-VTRAIN (native AVX-512F + deterministic 4-shard OpenMP + zero-import WASM)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .ecosystem import ARCH_ROOT
from .resilience import compute_compression_stats, pack_params_xbt1, unpack_params_xbt1

VTRAIN_SO = ARCH_ROOT / "native" / "libxeno_vtrain.so"
VTRAIN_WASM = ARCH_ROOT / "native" / "xeno_vtrain.wasm"

XENO_CORPUS = (
    "XENO BF16 lossless codec: memcmp == 0 on every shard.\n"
    "XENO-OS serves model.gguf via LD_PRELOAD, 29 MB mapped.\n"
    "XVM pages 4K tiles on demand with CRC32C self-healing.\n"
    "fn matvec(out, w, x) -> compiles to C99 and wasm32!\n"
    "fn decode(tok, pos) -> RMSNorm, attn, SwiGLU, LM head.\n"
    "XL v1.4.2 compiles ternlog vpternlogd at 116.4 GS/s.\n"
    "SpearVM W^X JIT runs 32-gate ternlog at 299.38 GG/s.\n"
    "UEFI kernel: CR3 paging OK, MATCH bit-exact, exit=3.\n"
    "SE(3) exp(twist) maps 6D lie algebra to rigid poses.\n"
    "Vaektor S2 prunes 96.9% of log() calls, zero misses.\n"
    "omega-inference certifies top-k integer bounds exact.\n"
    "KILO-PDF emits 1152 B SO(3) shader, PSNR = inf, no JS.\n"
    "XENO-VIDEO heals 4 bytes per 64K tile via GF(2) CRC.\n"
    "XENO-DB prunes 99.2% tiles on top-k pushdown queries.\n"
)


class VTrainLieCert(ctypes.Structure):
    _fields_ = [
        ("elapsed_ms", ctypes.c_double),
        ("final_loss", ctypes.c_double),
        ("max_fwd_isometry_err", ctypes.c_double),
        ("max_bwd_isometry_err", ctypes.c_double),
        ("freivalds_passed", ctypes.c_int32),
        ("freivalds_failed", ctypes.c_int32),
        ("lazarus_injected", ctypes.c_int32),
        ("lazarus_healed", ctypes.c_int32),
        ("final_crc32c", ctypes.c_uint32),
    ]


class VTrainLmCert(ctypes.Structure):
    _fields_ = [
        ("elapsed_ms", ctypes.c_double),
        ("initial_loss", ctypes.c_double),
        ("final_loss", ctypes.c_double),
        ("tokens_per_sec", ctypes.c_double),
        ("total_tokens", ctypes.c_int32),
        ("freivalds_passed", ctypes.c_int32),
        ("freivalds_failed", ctypes.c_int32),
        ("lazarus_injected", ctypes.c_int32),
        ("lazarus_healed", ctypes.c_int32),
        ("nan_detected", ctypes.c_int32),
        ("final_crc32c", ctypes.c_uint32),
    ]


_LIB: Optional[ctypes.CDLL] = None


def load_vtrain_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not VTRAIN_SO.exists():
        raise FileNotFoundError(f"Missing {VTRAIN_SO}; run bash build_vtrain.sh")
    lib = ctypes.CDLL(str(VTRAIN_SO))
    lib.vtrain_set_num_threads.argtypes = [ctypes.c_int]
    lib.vtrain_set_num_threads.restype = None
    lib.vtrain_has_avx512f.argtypes = []
    lib.vtrain_has_avx512f.restype = ctypes.c_int
    lib.vtrain_crc32c.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.vtrain_crc32c.restype = ctypes.c_uint32

    lib.vtrain_bench_freivalds_sdc.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.vtrain_bench_freivalds_sdc.restype = None

    lib.vtrain_lie_ssm_fit.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(VTrainLieCert),
    ]
    lib.vtrain_lie_ssm_fit.restype = None

    lib.vtrain_lie_ssm_eval_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int,
    ]
    lib.vtrain_lie_ssm_eval_batch.restype = ctypes.c_double

    lib.vtrain_ternlog_fit_2gate.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
    ]
    lib.vtrain_ternlog_fit_2gate.restype = None

    lib.vtrain_tinylm_param_count.argtypes = [ctypes.c_int] * 6
    lib.vtrain_tinylm_param_count.restype = ctypes.c_int

    lib.vtrain_tinylm_fit.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(VTrainLmCert),
    ]
    lib.vtrain_tinylm_fit.restype = None

    lib.vtrain_tinylm_generate.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.vtrain_tinylm_generate.restype = None

    _LIB = lib
    return lib


def train_lie_ssm_native(
    s3_ds: Dict[str, Any],
    epochs: int = 45,
    batch_size: int = 24,
    lr: float = 0.06,
    lr_min: float = 0.005,
    n_blocks: int = 4,
    threads: int = 4,
    seed: int = 42,
    corrupt_epoch: int = -1,
    enable_lazarus: int = 1,
) -> Dict[str, Any]:
    lib = load_vtrain_lib()
    lib.vtrain_set_num_threads(threads)

    train_seqs = s3_ds["train"]
    n_seqs = len(train_seqs)
    offsets = np.empty(n_seqs, dtype=np.int32)
    lens = np.empty(n_seqs, dtype=np.int32)
    toks_list, tgts_list = [], []
    cur = 0
    for i, (s, y) in enumerate(train_seqs):
        offsets[i] = cur
        lens[i] = len(s)
        toks_list.append(np.asarray(s, dtype=np.int32))
        tgts_list.append(np.asarray(y, dtype=np.int32))
        cur += len(s)
    toks_flat = np.ascontiguousarray(np.concatenate(toks_list), dtype=np.int32)
    tgts_flat = np.ascontiguousarray(np.concatenate(tgts_list), dtype=np.int32)

    D = 3 * n_blocks
    np_count = 6 * D + D + D * 6 + 6
    params = np.zeros(np_count, dtype=np.float64)
    cert = VTrainLieCert()

    lib.vtrain_lie_ssm_fit(
        6, 6, n_blocks,
        toks_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tgts_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_seqs, epochs, batch_size, lr, lr_min, seed,
        corrupt_epoch, enable_lazarus,
        params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(cert),
    )

    id_x = np.ascontiguousarray(s3_ds["id_x"], dtype=np.int32)
    id_y = np.ascontiguousarray(s3_ds["id_y"], dtype=np.int32)
    ood_x = np.ascontiguousarray(s3_ds["ood_x"], dtype=np.int32)
    ood_y = np.ascontiguousarray(s3_ds["ood_y"], dtype=np.int32)

    id_acc = float(lib.vtrain_lie_ssm_eval_batch(
        6, 6, n_blocks,
        params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        id_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        id_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        id_x.shape[0], id_x.shape[1],
    ))
    ood_acc = float(lib.vtrain_lie_ssm_eval_batch(
        6, 6, n_blocks,
        params.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ood_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ood_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ood_x.shape[0], ood_x.shape[1],
    ))

    return {
        "threads": threads,
        "params": params,
        "param_count": np_count,
        "sha256": hashlib.sha256(params.tobytes()).hexdigest(),
        "elapsed_ms": float(cert.elapsed_ms),
        "final_loss": float(cert.final_loss),
        "id_acc_pct": round(id_acc, 2),
        "ood_l64_acc_pct": round(ood_acc, 2),
        "max_fwd_isometry_err": float(cert.max_fwd_isometry_err),
        "max_bwd_isometry_err": float(cert.max_bwd_isometry_err),
        "freivalds_passed": int(cert.freivalds_passed),
        "freivalds_failed": int(cert.freivalds_failed),
        "lazarus_injected": int(cert.lazarus_injected),
        "lazarus_healed": int(cert.lazarus_healed),
        "final_crc32c": f"0x{cert.final_crc32c:08x}",
    }


def train_ternlog_native(
    log_ds: Dict[str, np.ndarray],
    epochs: int = 450,
    lr: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    lib = load_vtrain_lib()
    tx = np.ascontiguousarray(log_ds["train_x"], dtype=np.uint8)
    ty = np.ascontiguousarray(log_ds["train_y"], dtype=np.uint8)
    wires = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    imm_out = np.zeros(2, dtype=np.uint8)
    metrics = np.zeros(3, dtype=np.float64)

    lib.vtrain_ternlog_fit_2gate(
        tx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ty.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        tx.shape[0],
        wires.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        epochs, lr, 1.0, 0.1, seed,
        imm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        metrics.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    tex = log_ds["test_x"]
    tey = log_ds["test_y"]
    ok = 0
    for i in range(tex.shape[0]):
        i0 = (int(tex[i, 0]) << 2) | (int(tex[i, 1]) << 1) | int(tex[i, 2])
        i1 = (int(tex[i, 3]) << 2) | (int(tex[i, 4]) << 1) | int(tex[i, 5])
        if ((int(imm_out[0]) >> i0) & 1) == int(tey[i, 0]) and ((int(imm_out[1]) >> i1) & 1) == int(tey[i, 1]):
            ok += 1

    return {
        "elapsed_ms": float(metrics[0]),
        "final_loss": float(metrics[1]),
        "train_acc_pct": round(float(metrics[2]), 2),
        "heldout_acc_pct": round(100.0 * ok / tex.shape[0], 2),
        "imm8": [f"0x{int(imm_out[0]):02X}", f"0x{int(imm_out[1]):02X}"],
    }


def build_tinylm_corpus_batches(seq_len: int = 40) -> Tuple[List[str], np.ndarray, np.ndarray]:
    vocab = sorted(set(XENO_CORPUS))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = np.array([stoi[c] for c in XENO_CORPUS], dtype=np.int32)
    stride = 28
    inps, tgts = [], []
    for start in range(0, len(ids) - seq_len - 1, stride):
        inps.append(ids[start : start + seq_len])
        tgts.append(ids[start + 1 : start + seq_len + 1])
    return vocab, np.ascontiguousarray(np.stack(inps), dtype=np.int32), np.ascontiguousarray(np.stack(tgts), dtype=np.int32)


def train_tinylm_native(
    epochs: int = 110,
    lr: float = 0.015,
    threads: int = 4,
    seed: int = 2026,
    corrupt_epoch: int = -1,
    enable_lazarus: int = 1,
    D: int = 32,
    H: int = 2,
    FF: int = 64,
    L: int = 2,
    seq_len: int = 40,
) -> Dict[str, Any]:
    lib = load_vtrain_lib()
    lib.vtrain_set_num_threads(threads)
    vocab, inps, tgts = build_tinylm_corpus_batches(seq_len=seq_len)
    V = len(vocab)
    S = max(48, seq_len)
    np_count = int(lib.vtrain_tinylm_param_count(V, S, D, H, FF, L))
    params = np.zeros(np_count, dtype=np.float32)
    cert = VTrainLmCert()

    lib.vtrain_tinylm_fit(
        V, S, D, H, FF, L,
        inps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tgts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        inps.shape[0], seq_len,
        epochs, lr, seed,
        corrupt_epoch, enable_lazarus,
        params.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(cert),
    )

    # Generate sample continuation
    prompt_str = "XENO BF16 lossless"
    stoi = {c: i for i, c in enumerate(vocab)}
    prompt_ids = np.array([stoi[c] for c in prompt_str], dtype=np.int32)
    gen_len = 28
    out_ids = np.zeros(len(prompt_ids) + gen_len, dtype=np.int32)
    sample = ""
    if not cert.nan_detected:
        lib.vtrain_tinylm_generate(
            V, S, D, H, FF, L,
            params.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            prompt_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(prompt_ids), gen_len,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        sample = "".join(vocab[int(i)] for i in out_ids).replace("\n", "\\n")

    # Pack trained weights into lossless XBT1 super-tile (only if finite)
    xbt1_stats = None
    xbt1_memcmp_zero = False
    if not cert.nan_detected:
        tiles, _, shapes = pack_params_xbt1({"tinylm": params.astype(np.float64)})
        xbt1_stats = compute_compression_stats({"tinylm": params.astype(np.float64)}, tiles)
        restored = unpack_params_xbt1(tiles, shapes)["tinylm"]
        # Compare unpacked BF16 vs second pack->unpack exact equality
        tiles2, _, _ = pack_params_xbt1({"tinylm": restored})
        xbt1_memcmp_zero = tiles["tinylm"] == tiles2["tinylm"]

    return {
        "threads": threads,
        "param_count": np_count,
        "vocab_size": V,
        "n_windows": int(inps.shape[0]),
        "seq_len": seq_len,
        "sha256": hashlib.sha256(params.tobytes()).hexdigest(),
        "elapsed_ms": float(cert.elapsed_ms),
        "initial_loss": round(float(cert.initial_loss), 4),
        "final_loss": round(float(cert.final_loss), 4) if np.isfinite(cert.final_loss) else "NaN",
        "tokens_per_sec": round(float(cert.tokens_per_sec), 1),
        "total_tokens": int(cert.total_tokens),
        "freivalds_passed": int(cert.freivalds_passed),
        "freivalds_failed": int(cert.freivalds_failed),
        "lazarus_injected": int(cert.lazarus_injected),
        "lazarus_healed": int(cert.lazarus_healed),
        "nan_detected": bool(cert.nan_detected),
        "final_crc32c": f"0x{cert.final_crc32c:08x}",
        "generated_sample": sample,
        "xbt1_compression": xbt1_stats,
        "xbt1_memcmp_zero": xbt1_memcmp_zero,
    }


def bench_freivalds_sdc_native(sizes: Tuple[int, ...] = (128, 256, 512), n_trials: int = 100, n_probes: int = 4) -> List[Dict[str, Any]]:
    lib = load_vtrain_lib()
    out = []
    for sz in sizes:
        st = np.zeros(6, dtype=np.float64)
        lib.vtrain_bench_freivalds_sdc(sz, sz, sz, n_trials, n_probes, st.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        out.append({
            "size": f"{sz}x{sz}",
            "trials": n_trials,
            "probes": n_probes,
            "clean_passed": int(st[0]),
            "faults_caught": int(st[1]),
            "false_positives": n_trials - int(st[0]),
            "gemm_ms": round(float(st[2]), 4),
            "verify_ms": round(float(st[3]), 4),
            "overhead_pct": round(float(st[4]), 2),
            "max_clean_rel_err": float(st[5]),
        })
    return out


def verify_wasm_vtrain_node() -> Dict[str, Any]:
    script = f"""
const fs = require('fs');
const bytes = fs.readFileSync({json.dumps(str(VTRAIN_WASM))});
const mod = new WebAssembly.Module(bytes);
const imps = WebAssembly.Module.imports(mod);
const inst = new WebAssembly.Instance(mod, {{}});
const ex = inst.exports;
const base = ex.wasm_heap_base();
const f64 = new Float64Array(ex.memory.buffer);
const outPtr = (base + 64) & ~7;
const oi = outPtr >> 3;

const t0 = performance.now();
ex.wasm_vtrain_lie_s3_run(42, 70, -1, 0, outPtr);
const cleanMs = performance.now() - t0;
const clean = Array.from(f64.slice(oi, oi + 9));

ex.wasm_vtrain_lie_s3_run(42, 70, 20, 0, outPtr);
const corrupt = Array.from(f64.slice(oi, oi + 9));

ex.wasm_vtrain_lie_s3_run(42, 70, 20, 1, outPtr);
const healed = Array.from(f64.slice(oi, oi + 9));

const t1 = performance.now();
ex.wasm_vtrain_ternlog_run(42, 450, outPtr);
const tlMs = performance.now() - t1;
const tl = Array.from(f64.slice(oi, oi + 5));

const fvClean = ex.wasm_vtrain_freivalds_demo(0);
const fvFault = ex.wasm_vtrain_freivalds_demo(1);

console.log(JSON.stringify({{
  bytes: bytes.length,
  imports: imps.length,
  lie_clean_ms: Number(cleanMs.toFixed(2)),
  lie_id_acc_pct: Number(clean[0].toFixed(2)),
  lie_ood_l64_acc_pct: Number(clean[1].toFixed(2)),
  lie_ood_l128_acc_pct: Number(clean[8].toFixed(2)),
  lie_fwd_iso_err: clean[2],
  lie_bwd_iso_err: clean[3],
  lie_clean_crc32c: '0x' + (clean[6] >>> 0).toString(16).padStart(8, '0'),
  lie_corrupt_crc32c: '0x' + (corrupt[6] >>> 0).toString(16).padStart(8, '0'),
  lie_corrupt_ood_l64_pct: Number(corrupt[1].toFixed(2)),
  lie_healed_crc32c: '0x' + (healed[6] >>> 0).toString(16).padStart(8, '0'),
  lie_healed_matches_clean_exact: (healed[6] >>> 0) === (clean[6] >>> 0),
  lie_healed_flag: healed[5] === 1,
  ternlog_ms: Number(tlMs.toFixed(2)),
  ternlog_heldout_pct: Number(tl[0].toFixed(2)),
  ternlog_imm8: ['0x' + tl[1].toString(16).toUpperCase().padStart(2, '0'), '0x' + tl[2].toString(16).toUpperCase().padStart(2, '0')],
  ternlog_exact_gates: tl[4] === 1,
  freivalds_clean_ok: fvClean === 1,
  freivalds_fault_caught: fvFault === 0
}}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())
