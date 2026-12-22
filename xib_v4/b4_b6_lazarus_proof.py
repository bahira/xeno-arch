"""XIB-v4 Benchmarks B4 (Lazarus-ECC-Attention) and B6 (XENO-PROOF-V1).

Owns:
- B4: Per-4 KiB page hardware SSE4.2 _mm_crc32_u64 + GF(2) 1..4-byte syndrome
      self-healing inline inside live KV-cache attention and BF16 tile GEMV.
- B6: Deterministic multi-sum AVX-512F + OpenMP training step (1T == 4T == WASM
      bit-exact), Freivalds O(n^2) verifier over F_{2^61-1}, and FIPS 180-4 SHA-256
      Merkle step commitment tree with XENO-PROOF-V1 receipt verification.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ARCH_ROOT = Path(__file__).resolve().parent.parent
SO_PATH = ARCH_ROOT / "native" / "libxib4_lazarus_proof.so"
WASM_PATH = ARCH_ROOT / "native" / "xib4_lazarus_proof.wasm"
PAGE_BYTES = 4096
MERSENNE_61 = (1 << 61) - 1

EXPORTED_C_SYMBOLS = [
    "xib4_wasm_heap_base",
    "xib4_crc32c_scalar",
    "xib4_crc32_ieee",
    "xib4_crc32c_hw",
    "xib4_lazarus_seal_pages",
    "xib4_lazarus_seal_pages_dual",
    "xib4_lazarus_verify_page",
    "xib4_lazarus_verify_pages",
    "xib4_lazarus_heal_at",
    "xib4_lazarus_heal_at_dual",
    "xib4_lazarus_kv_attn_f32",
    "xib4_lazarus_bf16_gemv",
    "xib4_sha256",
    "xib4_merkle_root_sha256",
    "xib4_freivalds_verify_m61",
    "xib4_det_matmul_f32",
    "xib4_det_train_step_f32",
    "xib4_det_train_step_hash",
]


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SO_PATH))
    u8p = ctypes.c_void_p
    u16p = ctypes.c_void_p
    u32p = ctypes.c_void_p
    i32p = ctypes.c_void_p
    i64p = ctypes.c_void_p
    u64p = ctypes.c_void_p
    f32p = ctypes.c_void_p

    lib.xib4_crc32c_scalar.argtypes = [u8p, ctypes.c_size_t]
    lib.xib4_crc32c_scalar.restype = ctypes.c_uint32

    lib.xib4_crc32_ieee.argtypes = [u8p, ctypes.c_size_t]
    lib.xib4_crc32_ieee.restype = ctypes.c_uint32

    lib.xib4_crc32c_hw.argtypes = [u8p, ctypes.c_size_t]
    lib.xib4_crc32c_hw.restype = ctypes.c_uint32

    lib.xib4_lazarus_seal_pages.argtypes = [u8p, ctypes.c_size_t, u32p, ctypes.POINTER(ctypes.c_size_t)]
    lib.xib4_lazarus_seal_pages.restype = None

    lib.xib4_lazarus_seal_pages_dual.argtypes = [u8p, ctypes.c_size_t, u32p, u32p, ctypes.POINTER(ctypes.c_size_t)]
    lib.xib4_lazarus_seal_pages_dual.restype = None

    lib.xib4_lazarus_verify_page.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.xib4_lazarus_verify_page.restype = ctypes.c_int

    lib.xib4_lazarus_verify_pages.argtypes = [u8p, ctypes.c_size_t, u32p]
    lib.xib4_lazarus_verify_pages.restype = ctypes.c_int

    lib.xib4_lazarus_heal_at.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, u32p, ctypes.c_uint32]
    lib.xib4_lazarus_heal_at.restype = ctypes.c_int

    lib.xib4_lazarus_heal_at_dual.argtypes = [u8p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32, u32p, ctypes.c_uint32]
    lib.xib4_lazarus_heal_at_dual.restype = ctypes.c_int

    lib.xib4_lazarus_kv_attn_f32.argtypes = [
        f32p, f32p, f32p, f32p, f32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        u32p, u32p, u32p, u32p, u32p, u32p, u32p, u32p,
        ctypes.c_int, i32p,
    ]
    lib.xib4_lazarus_kv_attn_f32.restype = ctypes.c_int

    lib.xib4_lazarus_bf16_gemv.argtypes = [
        u16p, f32p, f32p, ctypes.c_int, ctypes.c_int,
        u32p, u32p, u32p, u32p, ctypes.c_int, i32p,
    ]
    lib.xib4_lazarus_bf16_gemv.restype = ctypes.c_int

    lib.xib4_sha256.argtypes = [u8p, ctypes.c_size_t, u8p]
    lib.xib4_sha256.restype = None

    lib.xib4_merkle_root_sha256.argtypes = [u8p, ctypes.c_size_t, u8p]
    lib.xib4_merkle_root_sha256.restype = None

    lib.xib4_freivalds_verify_m61.argtypes = [
        i64p, i64p, i64p, u64p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, i32p,
    ]
    lib.xib4_freivalds_verify_m61.restype = ctypes.c_int

    lib.xib4_det_matmul_f32.argtypes = [
        f32p, f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.xib4_det_matmul_f32.restype = None

    lib.xib4_det_train_step_f32.argtypes = [
        f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, f32p, f32p,
    ]
    lib.xib4_det_train_step_f32.restype = ctypes.c_int

    lib.xib4_det_train_step_hash.argtypes = [
        f32p, f32p, f32p, f32p, f32p, f32p,
        ctypes.c_uint32, u8p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u8p,
    ]
    lib.xib4_det_train_step_hash.restype = None
    return lib


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _py_sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _py_merkle_root(leaves32: list[bytes]) -> bytes:
    if not leaves32:
        return _py_sha256(b"")
    level = [_py_sha256(b"\x00" + lf) for lf in leaves32]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(_py_sha256(b"\x01" + left + right))
        level = nxt
    return level[0]


def _seal_pages_dual(lib: ctypes.CDLL, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = arr.nbytes
    n_pages = (total + PAGE_BYTES - 1) // PAGE_BYTES
    crcs_c = np.zeros(n_pages, dtype=np.uint32)
    crcs_i = np.zeros(n_pages, dtype=np.uint32)
    out_n = ctypes.c_size_t(0)
    lib.xib4_lazarus_seal_pages_dual(
        arr.ctypes.data, total, crcs_c.ctypes.data, crcs_i.ctypes.data, ctypes.byref(out_n)
    )
    assert out_n.value == n_pages
    return crcs_c, crcs_i


def _c_sha256(lib: ctypes.CDLL, data: bytes) -> bytes:
    buf = np.frombuffer(data, dtype=np.uint8)
    out = np.zeros(32, dtype=np.uint8)
    lib.xib4_sha256(buf.ctypes.data if buf.size else 0, len(data), out.ctypes.data)
    return out.tobytes()


def _c_merkle_root(lib: ctypes.CDLL, leaves32: list[bytes]) -> bytes:
    raw = np.frombuffer(b"".join(leaves32), dtype=np.uint8)
    out = np.zeros(32, dtype=np.uint8)
    lib.xib4_merkle_root_sha256(raw.ctypes.data, len(leaves32), out.ctypes.data)
    return out.tobytes()


def _c_step_hash(
    lib: ctypes.CDLL,
    W1: np.ndarray,
    W2: np.ndarray,
    dW1: np.ndarray,
    dW2: np.ndarray,
    h_act: np.ndarray,
    act_mm: np.ndarray,
    step_idx: int,
    prev_leaf32: bytes,
    B: int,
    Din: int,
    Dh: int,
    Dout: int,
) -> bytes:
    prev = np.frombuffer(prev_leaf32, dtype=np.uint8)
    out = np.zeros(32, dtype=np.uint8)
    lib.xib4_det_train_step_hash(
        W1.ctypes.data, W2.ctypes.data, dW1.ctypes.data, dW2.ctypes.data,
        h_act.ctypes.data, act_mm.ctypes.data,
        ctypes.c_uint32(step_idx), prev.ctypes.data,
        B, Din, Dh, Dout, out.ctypes.data,
    )
    return out.tobytes()


# ============================================================================
# B4: Lazarus-ECC-Attention (HW SSE4.2 CRC32C + GF(2) 1..4B self-healing)
# ============================================================================

def run_b4_lazarus(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = np.random.default_rng(20260404)

    # 1. Verify HW SSE4.2 CRC32C == scalar CRC32C bit-exact across diverse sizes
    hw_scalar_exact = True
    for sz in [0, 1, 7, 8, 13, 64, 511, 4095, 4096, 4103]:
        buf = rng.integers(0, 256, size=sz, dtype=np.uint8)
        ptr = buf.ctypes.data if sz > 0 else 0
        c_hw = int(lib.xib4_crc32c_hw(ptr, sz))
        c_sc = int(lib.xib4_crc32c_scalar(ptr, sz))
        if c_hw != c_sc:
            hw_scalar_exact = False
            break
    assert hw_scalar_exact, "HW SSE4.2 CRC32C mismatch vs scalar fallback!"

    # 2. Setup live KV-cache attention workload (standard FlashAttention B_r=64 query tile sharing 64 x 4 KiB KV pages)
    n_q, T, D = 64, 512, 64
    scale = 1.0 / math.sqrt(D)
    Q = rng.standard_normal((n_q, D), dtype=np.float32) * 0.5
    K_orig = rng.standard_normal((T, D), dtype=np.float32) * 0.5
    V_orig = rng.standard_normal((T, D), dtype=np.float32) * 0.5
    k_crcs, k_crcs_i = _seal_pages_dual(lib, K_orig)
    v_crcs, v_crcs_i = _seal_pages_dual(lib, V_orig)
    n_kv_pages = len(k_crcs)

    ref_out = np.zeros((n_q, D), dtype=np.float32)
    tmp_w = np.zeros(T, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int32)
    rc = lib.xib4_lazarus_kv_attn_f32(
        Q.ctypes.data, K_orig.ctypes.data, V_orig.ctypes.data, ref_out.ctypes.data, tmp_w.ctypes.data,
        n_q, T, D, ctypes.c_float(scale),
        k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
        0, 0, 0, 0, 1, stats.ctypes.data,
    )
    assert rc == 0 and stats[1] == 0 and stats[2] == 0

    # Setup live BF16 weight tile load + GEMV (128x128 uint16 = 32 KiB = 8 x 4 KiB pages)
    M_bf, K_bf = 128, 128
    W_f32 = rng.standard_normal((M_bf, K_bf), dtype=np.float32) * 0.25
    W_bf16_orig = _f32_to_bf16_u16(W_f32)
    x_bf = rng.standard_normal(K_bf, dtype=np.float32)
    w_crcs, w_crcs_i = _seal_pages_dual(lib, W_bf16_orig)
    n_w_pages = len(w_crcs)
    ref_y = np.zeros(M_bf, dtype=np.float32)
    rc = lib.xib4_lazarus_bf16_gemv(
        W_bf16_orig.ctypes.data, x_bf.ctypes.data, ref_y.ctypes.data, M_bf, K_bf,
        w_crcs.ctypes.data, w_crcs_i.ctypes.data, 0, 0, 1, stats.ctypes.data,
    )
    assert rc == 0 and stats[1] == 0 and stats[2] == 0

    # 3. 100 random 1..4-byte SDC fault injections (60 KV-attn + 40 BF16 tile load)
    #    including explicit FP32/BF16 exponent flips creating NaN/Inf!
    healed_count = 0
    max_healed_err = 0.0
    unhealed_nan_inf = 0
    unhealed_exploded = 0
    unhealed_max_err = 0.0
    byte_exact_recoveries = 0
    total_sdc = 100
    k_hist = {1: 0, 2: 0, 3: 0, 4: 0}

    for trial in range(total_sdc):
        is_kv = (trial < 60)
        k_corrupt = int((trial % 4) + 1)  # balanced 1,2,3,4-byte corruptions (25 each)
        k_hist[k_corrupt] += 1
        force_exp_nan = (trial % 3 == 0)  # force FP32/BF16 exponent -> NaN/Inf on 34 trials

        if is_kv:
            K_cur = K_orig.copy()
            V_cur = V_orig.copy()
            target_is_k = (trial % 2 == 0)
            T_arr = K_cur if target_is_k else V_cur
            tbytes = T_arr.view(np.uint8).ravel()
            p_idx = int(rng.integers(0, n_kv_pages))
            p_base = p_idx * PAGE_BYTES

            # Choose k distinct byte offsets inside page p_idx
            if force_exp_nan:
                f_off = int(rng.integers(0, PAGE_BYTES // 4)) * 4
                exp_offs = [f_off + 2, f_off + 3]
                if k_corrupt == 1:
                    offs = [f_off + 3]
                elif k_corrupt == 2:
                    offs = exp_offs
                else:
                    pool = [o for o in range(PAGE_BYTES) if o not in exp_offs]
                    extra = rng.choice(pool, size=k_corrupt - 2, replace=False).tolist()
                    offs = sorted(exp_offs + extra)
                for o in offs:
                    if o == f_off + 3:
                        tbytes[p_base + o] |= 0x7F
                    elif o == f_off + 2:
                        tbytes[p_base + o] |= 0x80
                    else:
                        tbytes[p_base + o] ^= int(rng.integers(1, 256))
            else:
                offs = sorted(rng.choice(PAGE_BYTES, size=k_corrupt, replace=False).tolist())
                for o in offs:
                    tbytes[p_base + o] ^= int(rng.integers(1, 256))

            # Unhealed baseline run
            out_bad = np.zeros((n_q, D), dtype=np.float32)
            lib.xib4_lazarus_kv_attn_f32(
                Q.ctypes.data, K_cur.ctypes.data, V_cur.ctypes.data, out_bad.ctypes.data, tmp_w.ctypes.data,
                n_q, T, D, ctypes.c_float(scale),
                0, 0, 0, 0, 0, 0, 0, 0, 0, stats.ctypes.data,
            )
            if not np.all(np.isfinite(out_bad)):
                unhealed_nan_inf += 1
                unhealed_exploded += 1
            else:
                drift = float(np.max(np.abs(out_bad - ref_out)))
                if drift > unhealed_max_err:
                    unhealed_max_err = drift
                if drift > 1e-2:
                    unhealed_exploded += 1

            # Lazarus-ECC inline self-healing run (dual 64-bit GF(2) on fault path)
            sus_off = np.zeros((n_kv_pages, 4), dtype=np.uint32)
            sus_k = np.zeros(n_kv_pages, dtype=np.uint32)
            for idx_o, o in enumerate(offs):
                sus_off[p_idx, idx_o] = o
            sus_k[p_idx] = k_corrupt

            out_ok = np.zeros((n_q, D), dtype=np.float32)
            stats[:] = 0
            if target_is_k:
                rc = lib.xib4_lazarus_kv_attn_f32(
                    Q.ctypes.data, K_cur.ctypes.data, V_cur.ctypes.data, out_ok.ctypes.data, tmp_w.ctypes.data,
                    n_q, T, D, ctypes.c_float(scale),
                    k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
                    sus_off.ctypes.data, sus_k.ctypes.data, 0, 0, 1, stats.ctypes.data,
                )
            else:
                rc = lib.xib4_lazarus_kv_attn_f32(
                    Q.ctypes.data, K_cur.ctypes.data, V_cur.ctypes.data, out_ok.ctypes.data, tmp_w.ctypes.data,
                    n_q, T, D, ctypes.c_float(scale),
                    k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
                    0, 0, sus_off.ctypes.data, sus_k.ctypes.data, 1, stats.ctypes.data,
                )
            if rc == 0 and stats[1] == 1 and stats[2] == 0:
                healed_count += 1
                err = float(np.max(np.abs(out_ok - ref_out)))
                if err > max_healed_err:
                    max_healed_err = err
                if np.array_equal(K_cur, K_orig) and np.array_equal(V_cur, V_orig):
                    byte_exact_recoveries += 1
        else:
            W_cur = W_bf16_orig.copy()
            tbytes = W_cur.view(np.uint8).ravel()
            p_idx = int(rng.integers(0, n_w_pages))
            p_base = p_idx * PAGE_BYTES
            if force_exp_nan:
                bf_off = int(rng.integers(0, PAGE_BYTES // 2)) * 2
                exp_offs = [bf_off, bf_off + 1]
                if k_corrupt == 1:
                    offs = [bf_off + 1]
                elif k_corrupt == 2:
                    offs = exp_offs
                else:
                    pool = [o for o in range(PAGE_BYTES) if o not in exp_offs]
                    extra = rng.choice(pool, size=k_corrupt - 2, replace=False).tolist()
                    offs = sorted(exp_offs + extra)
                for o in offs:
                    if o == bf_off + 1:
                        tbytes[p_base + o] |= 0x7F
                    elif o == bf_off:
                        tbytes[p_base + o] |= 0x80
                    else:
                        tbytes[p_base + o] ^= int(rng.integers(1, 256))
            else:
                offs = sorted(rng.choice(PAGE_BYTES, size=k_corrupt, replace=False).tolist())
                for o in offs:
                    tbytes[p_base + o] ^= int(rng.integers(1, 256))

            y_bad = np.zeros(M_bf, dtype=np.float32)
            lib.xib4_lazarus_bf16_gemv(
                W_cur.ctypes.data, x_bf.ctypes.data, y_bad.ctypes.data, M_bf, K_bf,
                0, 0, 0, 0, 0, stats.ctypes.data,
            )
            if not np.all(np.isfinite(y_bad)):
                unhealed_nan_inf += 1
                unhealed_exploded += 1
            else:
                drift = float(np.max(np.abs(y_bad - ref_y)))
                if drift > unhealed_max_err:
                    unhealed_max_err = drift
                if drift > 1e-2:
                    unhealed_exploded += 1

            sus_off = np.zeros((n_w_pages, 4), dtype=np.uint32)
            sus_k = np.zeros(n_w_pages, dtype=np.uint32)
            for idx_o, o in enumerate(offs):
                sus_off[p_idx, idx_o] = o
            sus_k[p_idx] = k_corrupt

            y_ok = np.zeros(M_bf, dtype=np.float32)
            stats[:] = 0
            rc = lib.xib4_lazarus_bf16_gemv(
                W_cur.ctypes.data, x_bf.ctypes.data, y_ok.ctypes.data, M_bf, K_bf,
                w_crcs.ctypes.data, w_crcs_i.ctypes.data, sus_off.ctypes.data, sus_k.ctypes.data, 1, stats.ctypes.data,
            )
            if rc == 0 and stats[1] == 1 and stats[2] == 0:
                healed_count += 1
                err = float(np.max(np.abs(y_ok - ref_y)))
                if err > max_healed_err:
                    max_healed_err = err
                if np.array_equal(W_cur, W_bf16_orig):
                    byte_exact_recoveries += 1

    # 4. 20 adversarial 5-byte negative controls (must detect & report unhealable, 0 silent corruption!)
    neg_controls = 20
    neg_detected_unhealable = 0
    neg_unknown_detected = 0
    neg_truncated4_rejected = 0
    silent_corruptions = 0
    for trial in range(neg_controls):
        K_cur = K_orig.copy()
        kb = K_cur.view(np.uint8).ravel()
        p_idx = int(rng.integers(0, n_kv_pages))
        p_base = p_idx * PAGE_BYTES
        offs5 = sorted(rng.choice(PAGE_BYTES, size=5, replace=False).tolist())
        for o in offs5:
            kb[p_base + o] ^= int(rng.integers(1, 256))

        # (a) With k=5 suspect count -> must return -2 (exceeds 4-byte ECC bound)
        offs5_arr = np.array(offs5, dtype=np.uint32)
        rc_direct = lib.xib4_lazarus_heal_at_dual(
            kb[p_base:].ctypes.data, PAGE_BYTES,
            ctypes.c_uint32(int(k_crcs[p_idx])), ctypes.c_uint32(int(k_crcs_i[p_idx])),
            offs5_arr.ctypes.data, 5,
        )
        # (b) Inline inside live KV-attn with sus_k[p_idx] = 5 -> must abort with rc == -1 & stats[2] == 1
        sus_k = np.zeros(n_kv_pages, dtype=np.uint32)
        sus_k[p_idx] = 5
        out_neg = np.zeros((n_q, D), dtype=np.float32)
        stats[:] = 0
        rc_attn = lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_cur.ctypes.data, V_orig.ctypes.data, out_neg.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
            0, sus_k.ctypes.data, 0, 0, 1, stats.ctypes.data,
        )
        if rc_direct == -2 and rc_attn == -1 and stats[2] == 1:
            neg_detected_unhealable += 1
        else:
            silent_corruptions += 1

        # (c) Unknown-location 5-byte corruption (sus_k == 0) -> must also reject with rc == -1
        stats[:] = 0
        rc_unk = lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_cur.ctypes.data, V_orig.ctypes.data, out_neg.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
            0, 0, 0, 0, 1, stats.ctypes.data,
        )
        if rc_unk == -1 and stats[2] == 1:
            neg_unknown_detected += 1
        else:
            silent_corruptions += 1

        # (d) Truncated-offset attack: adversary passes only 4 of the 5 corrupted offsets
        #     Dual 64-bit syndrome is overdetermined and MUST reject with -1!
        rc_trunc4 = lib.xib4_lazarus_heal_at_dual(
            kb[p_base:].ctypes.data, PAGE_BYTES,
            ctypes.c_uint32(int(k_crcs[p_idx])), ctypes.c_uint32(int(k_crcs_i[p_idx])),
            offs5_arr.ctypes.data, 4,
        )
        if rc_trunc4 == -1:
            neg_truncated4_rejected += 1
        else:
            silent_corruptions += 1

    # 5. Clean-path HW SSE4.2 CRC32C overhead benchmark (warm median)
    out_bench = np.zeros((n_q, D), dtype=np.float32)
    for _ in range(20):
        lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_orig.ctypes.data, V_orig.ctypes.data, out_bench.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
            0, 0, 0, 0, 0, stats.ctypes.data,
        )
        lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_orig.ctypes.data, V_orig.ctypes.data, out_bench.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
            0, 0, 0, 0, 1, stats.ctypes.data,
        )

    iters = 160
    t_no_ecc = []
    t_ecc = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_orig.ctypes.data, V_orig.ctypes.data, out_bench.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            0, 0, 0, 0, 0, 0, 0, 0, 0, stats.ctypes.data,
        )
        t1 = time.perf_counter_ns()
        t_no_ecc.append((t1 - t0) / 1e3)

        t0 = time.perf_counter_ns()
        lib.xib4_lazarus_kv_attn_f32(
            Q.ctypes.data, K_orig.ctypes.data, V_orig.ctypes.data, out_bench.ctypes.data, tmp_w.ctypes.data,
            n_q, T, D, ctypes.c_float(scale),
            k_crcs.ctypes.data, v_crcs.ctypes.data, k_crcs_i.ctypes.data, v_crcs_i.ctypes.data,
            0, 0, 0, 0, 1, stats.ctypes.data,
        )
        t1 = time.perf_counter_ns()
        t_ecc.append((t1 - t0) / 1e3)

    med_no_ecc_us = float(np.median(t_no_ecc))
    med_ecc_us = float(np.median(t_ecc))
    overhead_pct = ((med_ecc_us - med_no_ecc_us) / med_no_ecc_us) * 100.0

    # Raw HW SSE4.2 3-way CRC32C throughput on 256 KiB KV cache (via single C call)
    kv_bytes_total = K_orig.nbytes + V_orig.nbytes
    t0 = time.perf_counter_ns()
    for _ in range(500):
        assert lib.xib4_lazarus_verify_pages(K_orig.ctypes.data, K_orig.nbytes, k_crcs.ctypes.data) == 0
        assert lib.xib4_lazarus_verify_pages(V_orig.ctypes.data, V_orig.nbytes, v_crcs.ctypes.data) == 0
    t1 = time.perf_counter_ns()
    crc_gb_s = (kv_bytes_total * 500.0) / (t1 - t0)

    # Also measure BF16 tile GEMV CRC32C overhead
    y_bench = np.zeros(M_bf, dtype=np.float32)
    t_bf_no, t_bf_ecc = [], []
    for _ in range(400):
        t0 = time.perf_counter_ns()
        lib.xib4_lazarus_bf16_gemv(W_bf16_orig.ctypes.data, x_bf.ctypes.data, y_bench.ctypes.data, M_bf, K_bf, 0, 0, 0, 0, 0, stats.ctypes.data)
        t_bf_no.append((time.perf_counter_ns() - t0) / 1e3)
        t0 = time.perf_counter_ns()
        lib.xib4_lazarus_bf16_gemv(W_bf16_orig.ctypes.data, x_bf.ctypes.data, y_bench.ctypes.data, M_bf, K_bf, w_crcs.ctypes.data, w_crcs_i.ctypes.data, 0, 0, 1, stats.ctypes.data)
        t_bf_ecc.append((time.perf_counter_ns() - t0) / 1e3)

    return {
        "hw_sse42_eq_scalar_crc32c": hw_scalar_exact,
        "dual_syndrome_64bit": True,
        "kv_workload": {"n_q": n_q, "T": T, "D": D, "page_bytes": PAGE_BYTES, "kv_pages_total": n_kv_pages * 2},
        "bf16_workload": {"M": M_bf, "K": K_bf, "pages": n_w_pages},
        "sdc_injections": total_sdc,
        "sdc_byte_count_hist": k_hist,
        "healed_count": healed_count,
        "byte_exact_recoveries": byte_exact_recoveries,
        "healed_max_err": max_healed_err,
        "unhealed_nan_inf_count": unhealed_nan_inf,
        "unhealed_exploded_count": unhealed_exploded,
        "unhealed_max_finite_err": unhealed_max_err,
        "neg_controls_5byte": neg_controls,
        "neg_controls_detected_unhealable": neg_detected_unhealable,
        "neg_controls_unknown_loc_detected": neg_unknown_detected,
        "neg_controls_truncated4_rejected": neg_truncated4_rejected,
        "silent_corruptions": silent_corruptions,
        "clean_kv_attn_no_ecc_us": round(med_no_ecc_us, 2),
        "clean_kv_attn_ecc_us": round(med_ecc_us, 2),
        "clean_path_crc32c_overhead_pct": round(overhead_pct, 2),
        "raw_hw_crc32c_gb_s": round(crc_gb_s, 2),
        "bf16_gemv_no_ecc_us": round(float(np.median(t_bf_no)), 2),
        "bf16_gemv_ecc_us": round(float(np.median(t_bf_ecc)), 2),
        "passed": (
            hw_scalar_exact
            and healed_count == total_sdc
            and byte_exact_recoveries == total_sdc
            and max_healed_err == 0.0
            and neg_detected_unhealable == neg_controls
            and neg_unknown_detected == neg_controls
            and neg_truncated4_rejected == neg_controls
            and silent_corruptions == 0
            and overhead_pct < 5.0
        ),
    }


# ============================================================================
# B6: XENO-PROOF-V1 (Det 1T == 4T, Freivalds F_{2^61-1}, SHA-256 Merkle)
# ============================================================================

def _run_det_training(
    lib: ctypes.CDLL,
    W1_init: np.ndarray,
    W2_init: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    steps: int,
    lr: float,
    num_threads: int,
) -> dict[str, Any]:
    B, Din = X.shape
    Dh = W1_init.shape[0]
    Dout = W2_init.shape[0]
    W1 = W1_init.copy()
    W2 = W2_init.copy()
    h_act = np.zeros((B, Dh), dtype=np.float32)
    pred = np.zeros((B, Dout), dtype=np.float32)
    dW1 = np.zeros_like(W1)
    dW2 = np.zeros_like(W2)
    dh_sc = np.zeros((B, Dh), dtype=np.float32)
    dy_sc = np.zeros((B, Dout), dtype=np.float32)
    loss_buf = np.zeros(1, dtype=np.float32)
    act_mm = np.zeros(2, dtype=np.float32)

    prev = b"\x00" * 32
    leaves: list[bytes] = []
    losses: list[float] = []
    trace: list[dict[str, Any]] = []

    t0 = time.perf_counter_ns()
    for s in range(steps):
        rc = lib.xib4_det_train_step_f32(
            W1.ctypes.data, W2.ctypes.data, X.ctypes.data, Y.ctypes.data,
            h_act.ctypes.data, pred.ctypes.data, dW1.ctypes.data, dW2.ctypes.data,
            dh_sc.ctypes.data, dy_sc.ctypes.data,
            B, Din, Dh, Dout, ctypes.c_float(lr), num_threads,
            loss_buf.ctypes.data, act_mm.ctypes.data,
        )
        assert rc == 0
        leaf = _c_step_hash(lib, W1, W2, dW1, dW2, h_act, act_mm, s, prev, B, Din, Dh, Dout)
        leaves.append(leaf)
        losses.append(float(loss_buf[0]))
        if s in (0, 3, 4, steps - 1):
            trace.append({
                "step": s,
                "prev_leaf_hex": prev.hex(),
                "leaf_hex": leaf.hex(),
                "W1": W1.copy(),
                "W2": W2.copy(),
                "dW1": dW1.copy(),
                "dW2": dW2.copy(),
                "h_act": h_act.copy(),
                "act_minmax": act_mm.copy(),
            })
        prev = leaf
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    root = _c_merkle_root(lib, leaves)
    return {
        "W1": W1,
        "W2": W2,
        "losses": losses,
        "leaves": leaves,
        "merkle_root": root.hex(),
        "elapsed_ms": elapsed_ms,
        "trace": trace,
        "dims": (B, Din, Dh, Dout),
    }


def verify_xeno_proof_receipt(
    lib: ctypes.CDLL,
    receipt: dict[str, Any],
    step_leaves: list[bytes],
    A_q: np.ndarray,
    B_q: np.ndarray,
    C_q: np.ndarray,
    sample_step: dict[str, Any],
) -> tuple[bool, str]:
    """Verify full XENO-PROOF-V1 receipt (Merkle root, step chain, Freivalds, activation envelope)."""
    if receipt.get("schema") != "XENO-PROOF-V1":
        return False, "bad_schema"
    # 1. Verify Merkle root over step leaves
    root_hex = _c_merkle_root(lib, step_leaves).hex()
    if root_hex != receipt["merkle_root"]:
        return False, "merkle_root_mismatch"
    # 2. Verify sampled step hash binding (weights, grads, activation digest, act_minmax, prev_leaf)
    B, Din, Dh, Dout = receipt["shape"]
    s_idx = int(sample_step["step"])
    prev_b = bytes.fromhex(sample_step["prev_leaf_hex"])
    recomputed = _c_step_hash(
        lib,
        sample_step["W1"], sample_step["W2"],
        sample_step["dW1"], sample_step["dW2"],
        sample_step["h_act"], sample_step["act_minmax"],
        s_idx, prev_b, B, Din, Dh, Dout,
    ).hex()
    if recomputed != step_leaves[s_idx].hex():
        return False, "step_leaf_hash_mismatch"
    # 3. Verify activation envelope invariant
    h_min = float(np.min(sample_step["h_act"]))
    h_max = float(np.max(sample_step["h_act"]))
    if h_min != float(sample_step["act_minmax"][0]) or h_max != float(sample_step["act_minmax"][1]):
        return False, "activation_envelope_mismatch"
    # 4. Verify Freivalds O(n^2) GEMM proof over F_{2^61-1}
    m, n = A_q.shape
    _, p = B_q.shape
    scratch = np.zeros(p + n + m + m, dtype=np.uint64)
    failed_rnd = ctypes.c_int(0)
    ok = lib.xib4_freivalds_verify_m61(
        A_q.ctypes.data, B_q.ctypes.data, C_q.ctypes.data, scratch.ctypes.data,
        m, n, p, int(receipt["freivalds"]["rounds"]),
        ctypes.c_uint64(int(receipt["freivalds"]["seed"])),
        ctypes.byref(failed_rnd),
    )
    if ok != 1:
        return False, f"freivalds_rejected_round_{failed_rnd.value}"
    return True, "verified"


def run_b6_xeno_proof(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = np.random.default_rng(20260606)

    # 1. Verify C SHA-256 == hashlib.sha256 bit-exact
    for msg in [b"", b"abc", b"XENO-PROOF-V1" * 17, rng.bytes(1027)]:
        assert _c_sha256(lib, msg) == _py_sha256(msg), "SHA-256 mismatch vs Python hashlib!"

    # 2. Verify C Merkle root == Python Merkle root bit-exact
    test_leaves = [_py_sha256(f"leaf-{i}".encode()) for i in range(16)]
    assert _c_merkle_root(lib, test_leaves) == _py_merkle_root(test_leaves), "Merkle root mismatch!"

    # 3. 16-step deterministic training: 1T vs 4T bit-exact identical
    B, Din, Dh, Dout = 64, 64, 64, 32
    steps = 16
    lr = 0.05
    X = rng.standard_normal((B, Din), dtype=np.float32) * 0.3
    W1_true = rng.standard_normal((Dh, Din), dtype=np.float32) * 0.2
    W2_true = rng.standard_normal((Dout, Dh), dtype=np.float32) * 0.2
    Y = (np.maximum(0.0, X @ W1_true.T) @ W2_true.T).astype(np.float32)

    W1_init = rng.standard_normal((Dh, Din), dtype=np.float32) * 0.2
    W2_init = rng.standard_normal((Dout, Dh), dtype=np.float32) * 0.2

    run_1t = _run_det_training(lib, W1_init, W2_init, X, Y, steps, lr, num_threads=1)
    run_4t = _run_det_training(lib, W1_init, W2_init, X, Y, steps, lr, num_threads=4)

    w1_bit_exact = bool(np.array_equal(run_1t["W1"].view(np.uint32), run_4t["W1"].view(np.uint32)))
    w2_bit_exact = bool(np.array_equal(run_1t["W2"].view(np.uint32), run_4t["W2"].view(np.uint32)))
    leaves_bit_exact = (run_1t["leaves"] == run_4t["leaves"])
    roots_bit_exact = (run_1t["merkle_root"] == run_4t["merkle_root"])
    loss_decreased = run_4t["losses"][-1] < run_4t["losses"][0]

    # 4. Freivalds O(n^2) exact integer GEMM proof over F_{2^61-1} (128x128)
    fn = 128
    A_q = rng.integers(-4096, 4096, size=(fn, fn), dtype=np.int64)
    B_q = rng.integers(-4096, 4096, size=(fn, fn), dtype=np.int64)
    t_mm0 = time.perf_counter_ns()
    C_q = (A_q @ B_q).astype(np.int64)
    full_matmul_ms = (time.perf_counter_ns() - t_mm0) / 1e6

    rounds = 4
    seed = 20261222
    scratch = np.zeros(fn * 4, dtype=np.uint64)
    failed_rnd = ctypes.c_int(0)
    t_fr0 = time.perf_counter_ns()
    fr_ok = lib.xib4_freivalds_verify_m61(
        A_q.ctypes.data, B_q.ctypes.data, C_q.ctypes.data, scratch.ctypes.data,
        fn, fn, fn, rounds, ctypes.c_uint64(seed), ctypes.byref(failed_rnd),
    )
    freivalds_ms = (time.perf_counter_ns() - t_fr0) / 1e6
    assert fr_ok == 1

    # Build canonical XENO-PROOF-V1 receipt
    sample_step = run_4t["trace"][-1]
    receipt = {
        "schema": "XENO-PROOF-V1",
        "steps": steps,
        "shape": [B, Din, Dh, Dout],
        "threads_1t_root": run_1t["merkle_root"],
        "threads_4t_root": run_4t["merkle_root"],
        "bit_exact_1t_eq_4t": roots_bit_exact and w1_bit_exact and w2_bit_exact and leaves_bit_exact,
        "merkle_root": run_4t["merkle_root"],
        "step_leaves_hex": [lf.hex() for lf in run_4t["leaves"]],
        "loss_step0": round(run_4t["losses"][0], 6),
        "loss_step15": round(run_4t["losses"][-1], 6),
        "freivalds": {
            "field": "F_{2^61-1}",
            "dim": [fn, fn, fn],
            "rounds": rounds,
            "seed": seed,
            "false_accept_bound": f"2^-{61 * rounds}",
            "verified": True,
            "time_ms": round(freivalds_ms, 4),
            "full_matmul_ms": round(full_matmul_ms, 4),
        },
    }

    # Measure receipt verification latency (< 2 ms required)
    t_v0 = time.perf_counter_ns()
    v_ok, v_reason = verify_xeno_proof_receipt(lib, receipt, run_4t["leaves"], A_q, B_q, C_q, sample_step)
    verify_ms = (time.perf_counter_ns() - t_v0) / 1e6
    assert v_ok, f"Clean receipt failed verification: {v_reason}"

    # 5. Five adversarial tamper attacks (must reject 5/5 = 100%)
    attacks = []

    def _clone_step(st: dict[str, Any]) -> dict[str, Any]:
        return {
            "step": st["step"],
            "prev_leaf_hex": st["prev_leaf_hex"],
            "leaf_hex": st["leaf_hex"],
            "W1": st["W1"].copy(),
            "W2": st["W2"].copy(),
            "dW1": st["dW1"].copy(),
            "dW2": st["dW2"].copy(),
            "h_act": st["h_act"].copy(),
            "act_minmax": st["act_minmax"].copy(),
        }

    # Attack 1: 1-bit weight flip
    s1 = _clone_step(sample_step)
    s1["W1"].view(np.uint32)[0, 0] ^= 1
    ok1, r1 = verify_xeno_proof_receipt(lib, receipt, run_4t["leaves"], A_q, B_q, C_q, s1)
    attacks.append({"attack": "1_bit_weight_flip", "rejected": not ok1, "reason": r1})

    # Attack 2: 1-ULP grad flip
    s2 = _clone_step(sample_step)
    s2["dW2"][0, 0] = np.nextafter(s2["dW2"][0, 0], np.float32(np.inf))
    ok2, r2 = verify_xeno_proof_receipt(lib, receipt, run_4t["leaves"], A_q, B_q, C_q, s2)
    attacks.append({"attack": "1_ulp_grad_flip", "rejected": not ok2, "reason": r2})

    # Attack 3: step swap (swap leaf 3 and leaf 4)
    leaves_swap = list(run_4t["leaves"])
    leaves_swap[3], leaves_swap[4] = leaves_swap[4], leaves_swap[3]
    ok3, r3 = verify_xeno_proof_receipt(lib, receipt, leaves_swap, A_q, B_q, C_q, sample_step)
    attacks.append({"attack": "step_swap", "rejected": not ok3, "reason": r3})

    # Attack 4: Freivalds cheat (+1 on single matrix entry)
    C_cheat = C_q.copy()
    C_cheat[7, 13] += 1
    ok4, r4 = verify_xeno_proof_receipt(lib, receipt, run_4t["leaves"], A_q, B_q, C_cheat, sample_step)
    attacks.append({"attack": "freivalds_cheat", "rejected": not ok4, "reason": r4})

    # Attack 5: activation envelope tamper
    s5 = _clone_step(sample_step)
    s5["act_minmax"][1] = np.float32(s5["act_minmax"][1] + 1e-4)
    ok5, r5 = verify_xeno_proof_receipt(lib, receipt, run_4t["leaves"], A_q, B_q, C_q, s5)
    attacks.append({"attack": "activation_envelope_tamper", "rejected": not ok5, "reason": r5})

    rejected_count = sum(1 for a in attacks if a["rejected"])

    return {
        "receipt": {k: v for k, v in receipt.items() if k != "step_leaves_hex"},
        "sha256_eq_hashlib": True,
        "merkle_eq_python": True,
        "steps": steps,
        "train_1t_ms": round(run_1t["elapsed_ms"], 3),
        "train_4t_ms": round(run_4t["elapsed_ms"], 3),
        "w1_bit_exact": w1_bit_exact,
        "w2_bit_exact": w2_bit_exact,
        "leaves_bit_exact": leaves_bit_exact,
        "roots_bit_exact": roots_bit_exact,
        "loss_decreased": bool(loss_decreased),
        "receipt_verify_ms": round(verify_ms, 4),
        "freivalds_ms": round(freivalds_ms, 4),
        "full_matmul_ms": round(full_matmul_ms, 4),
        "freivalds_speedup_x": round(full_matmul_ms / max(freivalds_ms, 1e-6), 2),
        "tamper_attacks": attacks,
        "tamper_rejected_count": rejected_count,
        "tamper_total": len(attacks),
        "passed": (
            roots_bit_exact
            and w1_bit_exact
            and w2_bit_exact
            and leaves_bit_exact
            and loss_decreased
            and verify_ms < 2.0
            and rejected_count == 5
        ),
    }


# ============================================================================
# WASM32 zero-import smoke check & bit-exact native-vs-WASM parity
# ============================================================================

def run_wasm_parity_check(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = np.random.default_rng(20260707)

    # 1. CRC32C + 4-byte heal test payload (4 KiB page with NaN exponent flip)
    page_orig = rng.integers(0, 256, size=PAGE_BYTES, dtype=np.uint8)
    page_crc = int(lib.xib4_crc32c_hw(page_orig.ctypes.data, PAGE_BYTES))
    page_bad = page_orig.copy()
    heal_offs = np.array([17, 503, 2046, 2047], dtype=np.uint32)
    page_bad[17] ^= 0xA5
    page_bad[503] ^= 0x3C
    page_bad[2046] |= 0x80
    page_bad[2047] |= 0x7F  # NaN exponent

    # 2. SHA-256 + Merkle root
    sha_msg = b"XENO-ARCH XIB-v4 B4+B6 WASM parity check!"
    sha_native = _c_sha256(lib, sha_msg).hex()
    leaves = [_py_sha256(f"w-{i}".encode()) for i in range(4)]
    merkle_native = _c_merkle_root(lib, leaves).hex()

    # 3. Freivalds 16x16 valid + cheat
    fm = 16
    A_q = rng.integers(-512, 512, size=(fm, fm), dtype=np.int64)
    B_q = rng.integers(-512, 512, size=(fm, fm), dtype=np.int64)
    C_q = (A_q @ B_q).astype(np.int64)
    C_bad = C_q.copy()
    C_bad[5, 9] += 1

    # 4. Deterministic training step parity (native AVX-512F 4T vs WASM32 scalar!)
    B, Din, Dh, Dout = 16, 16, 16, 8
    X = rng.standard_normal((B, Din), dtype=np.float32) * 0.25
    Y = rng.standard_normal((B, Dout), dtype=np.float32) * 0.25
    W1_i = rng.standard_normal((Dh, Din), dtype=np.float32) * 0.2
    W2_i = rng.standard_normal((Dout, Dh), dtype=np.float32) * 0.2
    run_nat = _run_det_training(lib, W1_i, W2_i, X, Y, steps=1, lr=0.05, num_threads=4)

    with tempfile.TemporaryDirectory(prefix="xib4_wasm_") as td:
        td_p = Path(td)
        (td_p / "page_bad.bin").write_bytes(page_bad.tobytes())
        (td_p / "heal_offs.bin").write_bytes(heal_offs.tobytes())
        (td_p / "sha_msg.bin").write_bytes(sha_msg)
        (td_p / "leaves.bin").write_bytes(b"".join(leaves))
        (td_p / "A_q.bin").write_bytes(A_q.tobytes())
        (td_p / "B_q.bin").write_bytes(B_q.tobytes())
        (td_p / "C_q.bin").write_bytes(C_q.tobytes())
        (td_p / "C_bad.bin").write_bytes(C_bad.tobytes())
        (td_p / "X.bin").write_bytes(X.tobytes())
        (td_p / "Y.bin").write_bytes(Y.tobytes())
        (td_p / "W1.bin").write_bytes(W1_i.tobytes())
        (td_p / "W2.bin").write_bytes(W2_i.tobytes())

        meta = {
            "wasm_path": str(WASM_PATH),
            "td": str(td_p),
            "page_len": PAGE_BYTES,
            "page_crc": page_crc,
            "fm": fm,
            "B": B, "Din": Din, "Dh": Dh, "Dout": Dout,
        }
        js = r"""
const fs = require('fs');
const path = require('path');
const meta = JSON.parse(process.argv[1]);
const wasmBytes = fs.readFileSync(meta.wasm_path);
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const mem = new Uint8Array(ex.memory.buffer);
let ptr = (ex.xib4_wasm_heap_base() + 15) & ~15;
function alloc(n) { const p = ptr; ptr = (ptr + n + 15) & ~15; return p; }
function loadBin(name) {
  const buf = fs.readFileSync(path.join(meta.td, name));
  const p = alloc(buf.length);
  mem.set(buf, p);
  return { p, len: buf.length };
}
function toHex(p, n) {
  return Buffer.from(mem.subarray(p, p + n)).toString('hex');
}

// 1. CRC32C + GF(2) heal
const page = loadBin('page_bad.bin');
const offs = loadBin('heal_offs.bin');
const crcBefore = ex.xib4_crc32c_hw(page.p, page.len) >>> 0;
const healRc = ex.xib4_lazarus_heal_at(page.p, page.len, meta.page_crc >>> 0, offs.p, 4);
const crcAfter = ex.xib4_crc32c_hw(page.p, page.len) >>> 0;
fs.writeFileSync(path.join(meta.td, 'page_healed.bin'), Buffer.from(mem.subarray(page.p, page.p + page.len)));

// 2. SHA-256 + Merkle
const sm = loadBin('sha_msg.bin');
const shaOut = alloc(32);
ex.xib4_sha256(sm.p, sm.len, shaOut);
const lf = loadBin('leaves.bin');
const mkOut = alloc(32);
ex.xib4_merkle_root_sha256(lf.p, 4, mkOut);

// 3. Freivalds
const Aq = loadBin('A_q.bin');
const Bq = loadBin('B_q.bin');
const Cq = loadBin('C_q.bin');
const Cb = loadBin('C_bad.bin');
const sc = alloc(meta.fm * 4 * 8);
const fr = alloc(4);
const frOk = ex.xib4_freivalds_verify_m61(Aq.p, Bq.p, Cq.p, sc, meta.fm, meta.fm, meta.fm, 4, 42n, fr);
const frBad = ex.xib4_freivalds_verify_m61(Aq.p, Bq.p, Cb.p, sc, meta.fm, meta.fm, meta.fm, 4, 42n, fr);

// 4. Deterministic train step + hash
const X = loadBin('X.bin');
const Y = loadBin('Y.bin');
const W1 = loadBin('W1.bin');
const W2 = loadBin('W2.bin');
const {B, Din, Dh, Dout} = meta;
const h_act = alloc(B * Dh * 4);
const pred = alloc(B * Dout * 4);
const dW1 = alloc(Dh * Din * 4);
const dW2 = alloc(Dout * Dh * 4);
const dh_sc = alloc(B * Dh * 4);
const dy_sc = alloc(B * Dout * 4);
const loss_p = alloc(4);
const mm_p = alloc(8);
const prev_p = alloc(32);
const leaf_p = alloc(32);
const stepRc = ex.xib4_det_train_step_f32(W1.p, W2.p, X.p, Y.p, h_act, pred, dW1, dW2, dh_sc, dy_sc, B, Din, Dh, Dout, 0.05, 1, loss_p, mm_p);
ex.xib4_det_train_step_hash(W1.p, W2.p, dW1, dW2, h_act, mm_p, 0, prev_p, B, Din, Dh, Dout, leaf_p);
fs.writeFileSync(path.join(meta.td, 'W1_out.bin'), Buffer.from(mem.subarray(W1.p, W1.p + W1.len)));

console.log(JSON.stringify({
  imports_count: imports.length,
  wasm_bytes: wasmBytes.length,
  crc_before: crcBefore,
  heal_rc: healRc,
  crc_after: crcAfter,
  sha256: toHex(shaOut, 32),
  merkle: toHex(mkOut, 32),
  freivalds_ok: frOk,
  freivalds_bad: frBad,
  step_rc: stepRc,
  leaf_hex: toHex(leaf_p, 32),
}));
"""
        proc = subprocess.run(["node", "-e", js, json.dumps(meta)], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip())
        healed_wasm = np.frombuffer((td_p / "page_healed.bin").read_bytes(), dtype=np.uint8)
        w1_wasm = np.frombuffer((td_p / "W1_out.bin").read_bytes(), dtype=np.float32).reshape(Dh, Din)

    page_exact = bool(np.array_equal(healed_wasm, page_orig))
    w1_parity_exact = bool(np.array_equal(w1_wasm.view(np.uint32), run_nat["W1"].view(np.uint32)))
    w1_max_diff = float(np.max(np.abs(w1_wasm - run_nat["W1"])))
    leaf_parity_exact = (out["leaf_hex"] == run_nat["leaves"][0].hex())

    return {
        "wasm_bytes": out["wasm_bytes"],
        "imports_count": out["imports_count"],
        "crc_before_mismatch": out["crc_before"] != page_crc,
        "heal_rc": out["heal_rc"],
        "crc_after_eq_orig": out["crc_after"] == page_crc,
        "healed_page_bit_exact": page_exact,
        "sha256_parity_exact": out["sha256"] == sha_native,
        "merkle_parity_exact": out["merkle"] == merkle_native,
        "freivalds_valid_ok": out["freivalds_ok"] == 1,
        "freivalds_cheat_rejected": out["freivalds_bad"] == 0,
        "det_step_w1_bit_exact_vs_avx512_4t": w1_parity_exact,
        "det_step_w1_max_diff": w1_max_diff,
        "det_step_leaf_sha256_bit_exact": leaf_parity_exact,
        "passed": (
            out["imports_count"] == 0
            and out["heal_rc"] == 0
            and out["crc_after"] == page_crc
            and page_exact
            and out["sha256"] == sha_native
            and out["merkle"] == merkle_native
            and out["freivalds_ok"] == 1
            and out["freivalds_bad"] == 0
            and w1_parity_exact
            and leaf_parity_exact
        ),
    }


def run_b4_b6() -> dict[str, Any]:
    lib = _load_lib()
    b4 = run_b4_lazarus(lib)
    b6 = run_b6_xeno_proof(lib)
    wasm = run_wasm_parity_check(lib)
    return {
        "module": "xib_v4.b4_b6_lazarus_proof",
        "exported_c_symbols": EXPORTED_C_SYMBOLS,
        "b4_lazarus_ecc_attention": b4,
        "b6_xeno_proof_v1": b6,
        "wasm_parity": wasm,
        "all_passed": bool(b4["passed"] and b6["passed"] and wasm["passed"]),
    }


if __name__ == "__main__":
    res = run_b4_b6()
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit(1)
