"""Benchmark & parity suite for Apache-2.0 clean quantization, SwiGLU sparsity,
and zero-FLOP suffix speculation kernels in native/libxeno_soma_quant.so and
zero-import freestanding native/xeno_soma_quant.wasm.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_DIR = REPO_ROOT / "native"
SO_PATH = NATIVE_DIR / "libxeno_soma_quant.so"
WASM_PATH = NATIVE_DIR / "xeno_soma_quant.wasm"
XLC_PATH = REPO_ROOT.parent / "xeno-lang" / "xlc.py"
XL_BENCH_PATH = NATIVE_DIR / "xl_v15_bench.xl"

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\n|\s+|[^\sA-Za-z0-9_]")


def _load_native() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SO_PATH))

    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    i32p = ctypes.POINTER(ctypes.c_int32)
    ci = ctypes.c_int

    lib.wasm_zero_imports_ok.argtypes = []
    lib.wasm_zero_imports_ok.restype = ctypes.c_int32

    lib.fwht128_inplace.argtypes = [f32p, ci]
    lib.fwht128_inplace.restype = None

    lib.tcq8_quantize_had128.argtypes = [f32p, ci, ci, u8p, u8p, u16p]
    lib.tcq8_quantize_had128.restype = None

    lib.tcq8_dequant_had128.argtypes = [f32p, u8p, u8p, u16p, ci, ci]
    lib.tcq8_dequant_had128.restype = None

    lib.tcq8_matvec_f32.argtypes = [f32p, f32p, u8p, u8p, u16p, ci, ci]
    lib.tcq8_matvec_f32.restype = None

    lib.tmac_quantize_ternary.argtypes = [f32p, ci, ci, u8p, f32p]
    lib.tmac_quantize_ternary.restype = None

    lib.tmac_lut_gemv_f32.argtypes = [f32p, f32p, u8p, f32p, ci, ci, f32p]
    lib.tmac_lut_gemv_f32.restype = None

    lib.swiglu_dense_ffn_f32.argtypes = [f32p, f32p, f32p, f32p, f32p, ci, ci]
    lib.swiglu_dense_ffn_f32.restype = None

    lib.swiglu_sparse_ffn_f32.argtypes = [
        f32p, f32p, f32p, u8p, f32p, f32p, f32p, ci, ci,
        ctypes.c_float, f32p, f32p, i32p,
    ]
    lib.swiglu_sparse_ffn_f32.restype = None

    lib.suffix_spec_build.argtypes = [i32p, ci, ci, u32p, i32p, ci]
    lib.suffix_spec_build.restype = None

    lib.suffix_spec_query.argtypes = [i32p, ci, i32p, ci, ci, ci, ci, i32p, u32p, i32p, ci]
    lib.suffix_spec_query.restype = ctypes.c_int32

    lib.suffix_spec_draft.argtypes = [i32p, ci, i32p, ci, ci, ci, ci, i32p, u32p, i32p, ci]
    lib.suffix_spec_draft.restype = ctypes.c_int32

    return lib


def _ptr(arr: np.ndarray, ctype: Any) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2_err(ref: np.ndarray, est: np.ndarray) -> float:
    rf = ref.astype(np.float64).ravel()
    ef = est.astype(np.float64).ravel()
    nr = float(np.linalg.norm(rf))
    if nr < 1e-12:
        return float(np.linalg.norm(rf - ef))
    return float(np.linalg.norm(rf - ef) / nr)


def _time_us(fn: Any, warmup: int = 40, iters: int = 500) -> float:
    for _ in range(warmup):
        fn()
    batch = max(1, iters // 5)
    samples: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for _ in range(batch):
            fn()
        samples.append((time.perf_counter_ns() - t0) / (1000.0 * batch))
    samples.sort()
    return samples[len(samples) // 2]


def _tokenize_code(text: str, vocab: dict[str, int]) -> np.ndarray:
    toks: list[int] = []
    for m in _TOKEN_RE.findall(text):
        if m.isspace() and m != "\n":
            continue
        tid = vocab.get(m)
        if tid is None:
            tid = len(vocab)
            vocab[m] = tid
        toks.append(tid)
    return np.asarray(toks, dtype=np.int32)


def _simulate_suffix_spec(
    lib: ctypes.CDLL,
    corpus: np.ndarray,
    eval_stream: np.ndarray,
    min_match: int,
    max_match: int,
    max_k: int,
    ht_cap: int,
) -> dict[str, Any]:
    ht_keys = np.zeros(ht_cap, dtype=np.uint32)
    ht_vals = np.empty(ht_cap, dtype=np.int32)
    p_corpus = _ptr(corpus, ctypes.c_int32)
    p_keys = _ptr(ht_keys, ctypes.c_uint32)
    p_vals = _ptr(ht_vals, ctypes.c_int32)
    corpus_len = len(corpus)
    lib.suffix_spec_build(p_corpus, corpus_len, min_match, p_keys, p_vals, ht_cap)

    draft = np.zeros(max_k, dtype=np.int32)
    p_draft = _ptr(draft, ctypes.c_int32)
    total_steps = 0
    hits = 0
    total_drafted = 0
    total_accepted = 0
    t_query_ns = 0
    pos = 0
    n_eval = len(eval_stream)
    # Strictly causal prompt: eval_stream[:pos] with pre-bound base pointer offset.
    eval_contig = np.ascontiguousarray(eval_stream, dtype=np.int32)
    eval_base_addr = eval_contig.ctypes.data
    i32p = ctypes.POINTER(ctypes.c_int32)

    while pos < n_eval:
        if pos >= min_match:
            p_start = max(0, pos - max_match)
            p_len = pos - p_start
            p_ptr = ctypes.cast(eval_base_addr + p_start * 4, i32p)
            t0 = time.perf_counter_ns()
            nd = int(lib.suffix_spec_query(
                p_corpus, corpus_len, p_ptr, p_len,
                min_match, max_match, max_k, p_draft,
                p_keys, p_vals, ht_cap,
            ))
            t_query_ns += time.perf_counter_ns() - t0
        else:
            nd = 0

        if nd > 0:
            hits += 1
            total_drafted += nd
            accepted = 0
            for k in range(nd):
                if pos + k < n_eval and int(draft[k]) == int(eval_contig[pos + k]):
                    accepted += 1
                else:
                    break
            total_accepted += accepted
            pos += accepted + 1  # verified prefix + 1 bonus token
        else:
            pos += 1
        total_steps += 1

    return {
        "corpus_tokens": int(len(corpus)),
        "eval_tokens": int(n_eval),
        "total_steps": int(total_steps),
        "hit_rate": round(hits / max(1, total_steps), 4),
        "drafted_tokens": int(total_drafted),
        "accepted_tokens": int(total_accepted),
        "acceptance_rate": round(total_accepted / max(1, total_drafted), 4),
        "mean_draft_len_on_hit": round(total_drafted / max(1, hits), 3),
        "lossless_sim_speedup": round(n_eval / max(1, total_steps), 4),
        "avg_query_latency_us": round(t_query_ns / (1000.0 * max(1, total_steps)), 3),
        "ht_cap": int(ht_cap),
    }


def _run_wasm_verification(
    wasm_path: Path,
    payload: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="xeno_soma_wasm_") as tmp:
        td = Path(tmp)
        offsets: dict[str, int] = {}
        chunks: list[bytes] = []
        cursor = 0
        for name, arr in payload.items():
            # Align every buffer to 16 bytes inside the packed binary blob
            pad = (-cursor) & 15
            if pad:
                chunks.append(b"\x00" * pad)
                cursor += pad
            raw = np.ascontiguousarray(arr).tobytes()
            offsets[name] = cursor
            chunks.append(raw)
            cursor += len(raw)

        blob_path = td / "in.bin"
        out_path = td / "out.bin"
        blob_path.write_bytes(b"".join(chunks))

        js = f"""
const fs = require('fs');
const wasmBytes = fs.readFileSync({str(wasm_path)!r});
const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
const exportsList = WebAssembly.Module.exports(mod).map(e => e.name);
const inst = new WebAssembly.Instance(mod, {{}});
const ex = inst.exports;
const mem = ex.memory;

const blob = fs.readFileSync({str(blob_path)!r});
const meta = {json.dumps(meta)};
const off = {json.dumps(offsets)};

const heapBase = (ex.wasm_heap_base() + 15) & ~15;
const totalNeed = heapBase + blob.length + meta.scratch_bytes + 65536;
const needPages = Math.ceil(totalNeed / 65536);
const curPages = mem.buffer.byteLength / 65536;
if (needPages > curPages) mem.grow(needPages - curPages);

const u8 = new Uint8Array(mem.buffer);
u8.set(blob, heapBase);

let scratch = (heapBase + blob.length + 15) & ~15;
function alloc(bytes) {{
  const p = scratch;
  scratch = (scratch + bytes + 15) & ~15;
  return p;
}}

const p = (name) => heapBase + off[name];

// 1. TCQ8 matvec parity + timing
const rows = meta.rows, cols = meta.cols;
const nBlocks = cols >> 6;
const tcqOut = alloc(rows * 4);
const tcqSym = alloc(rows * nBlocks * 16);
const tcqInit = alloc(rows * nBlocks);
const tcqSc = alloc(rows * nBlocks * 2);
ex.tcq8_quantize_had128(p('w'), rows, cols, tcqSym, tcqInit, tcqSc);
// Warmup + measure WASM matvec using native-quantized buffers for exact parity
for (let i = 0; i < 10; i++) {{
  ex.tcq8_matvec_f32(tcqOut, p('x'), p('tcq_sym'), p('tcq_init'), p('tcq_sc'), rows, cols);
}}
const tTcq0 = process.hrtime.bigint();
const tcqIters = 100;
for (let i = 0; i < tcqIters; i++) {{
  ex.tcq8_matvec_f32(tcqOut, p('x'), p('tcq_sym'), p('tcq_init'), p('tcq_sc'), rows, cols);
}}
const tcqUs = Number(process.hrtime.bigint() - tTcq0) / (1000 * tcqIters);

// 2. T-MAC LUT-GEMV parity + timing
const nGroups = (cols + 3) >> 2;
const tmacOut = alloc(rows * 4);
const tmacLut = alloc(nGroups * 81 * 4);
for (let i = 0; i < 10; i++) {{
  ex.tmac_lut_gemv_f32(tmacOut, p('x'), p('tmac_w'), p('tmac_sc'), rows, cols, tmacLut);
}}
const tTmac0 = process.hrtime.bigint();
const tmacIters = 100;
for (let i = 0; i < tmacIters; i++) {{
  ex.tmac_lut_gemv_f32(tmacOut, p('x'), p('tmac_w'), p('tmac_sc'), rows, cols, tmacLut);
}}
const tmacUs = Number(process.hrtime.bigint() - tTmac0) / (1000 * tmacIters);

// 3. SwiGLU sparse parity + timing
const inter = meta.inter, hidden = meta.hidden;
const swNGroups = (hidden + 3) >> 2;
const swOut = alloc(hidden * 4);
const swDenseOut = alloc(hidden * 4);
const swLut = alloc(swNGroups * 81 * 4);
const swScores = alloc(inter * 4);
const swIdx = alloc(inter * 4);
ex.swiglu_dense_ffn_f32(swDenseOut, p('sw_x'), p('w_gate'), p('w_up'), p('w_down_t'), inter, hidden);
for (let i = 0; i < 5; i++) {{
  ex.swiglu_sparse_ffn_f32(swOut, p('sw_x'), p('w_gate'), p('up_tmac'), p('up_sc'), p('down_norms'), p('w_down_t'), inter, hidden, meta.keep_ratio, swLut, swScores, swIdx);
}}
const tSw0 = process.hrtime.bigint();
const swIters = 50;
for (let i = 0; i < swIters; i++) {{
  ex.swiglu_sparse_ffn_f32(swOut, p('sw_x'), p('w_gate'), p('up_tmac'), p('up_sc'), p('down_norms'), p('w_down_t'), inter, hidden, meta.keep_ratio, swLut, swScores, swIdx);
}}
const swUs = Number(process.hrtime.bigint() - tSw0) / (1000 * swIters);

// 4. SuffixSpec exact draft parity + timing (multi-query)
const htCap = meta.ht_cap;
const htKeys = alloc(htCap * 4);
const htVals = alloc(htCap * 4);
const cLen = meta.corpus_len;
const minM = meta.min_match, maxM = meta.max_match, maxK = meta.max_k;
ex.suffix_spec_build(p('corpus'), cLen, minM, htKeys, htVals, htCap);

const qCount = meta.q_count;
const qLen = meta.q_len;
const qDrafts = alloc(qCount * maxK * 4);
const qLens = alloc(qCount * 4);
const qPromptsBase = p('prompts');
const dv = new DataView(mem.buffer);
const tSpec0 = process.hrtime.bigint();
for (let q = 0; q < qCount; q++) {{
  const len = ex.suffix_spec_query(
    p('corpus'), cLen, qPromptsBase + q * qLen * 4, qLen,
    minM, maxM, maxK, qDrafts + q * maxK * 4, htKeys, htVals, htCap
  );
  dv.setInt32(qLens + q * 4, len, true);
}}
const specQueryUs = Number(process.hrtime.bigint() - tSpec0) / (1000 * Math.max(1, qCount));

// Also verify single-shot suffix_spec_draft on prompt 0
const oneShotDraft = alloc(maxK * 4);
const oneShotLen = ex.suffix_spec_draft(
  p('corpus'), cLen, qPromptsBase, qLen, minM, maxM, maxK, oneShotDraft, htKeys, htVals, htCap
);

// Pack outputs
const parts = [
  Buffer.from(mem.buffer, tcqOut, rows * 4),
  Buffer.from(mem.buffer, tmacOut, rows * 4),
  Buffer.from(mem.buffer, swOut, hidden * 4),
  Buffer.from(mem.buffer, swDenseOut, hidden * 4),
  Buffer.from(mem.buffer, qLens, qCount * 4),
  Buffer.from(mem.buffer, qDrafts, qCount * maxK * 4),
  Buffer.from(mem.buffer, oneShotDraft, maxK * 4),
];
fs.writeFileSync({str(out_path)!r}, Buffer.concat(parts));

console.log(JSON.stringify({{
  wasm_bytes: wasmBytes.length,
  imports: imports.length,
  exports_count: exportsList.length,
  zero_imports_ok: ex.wasm_zero_imports_ok(),
  tcq8_matvec_us: tcqUs,
  tmac_gemv_us: tmacUs,
  swiglu_sparse_us: swUs,
  suffix_query_us: specQueryUs,
  oneshot_len: oneShotLen,
}}));
"""
        proc = subprocess.run(
            ["node", "-e", js],
            check=True,
            capture_output=True,
            text=True,
        )
        stats = json.loads(proc.stdout.strip().splitlines()[-1])
        raw_out = out_path.read_bytes()

        pos = 0
        def take(n: int, dtype: Any) -> np.ndarray:
            nonlocal pos
            nbytes = n * np.dtype(dtype).itemsize
            arr = np.frombuffer(raw_out, dtype=dtype, count=n, offset=pos).copy()
            pos += nbytes
            return arr

        rows, cols = meta["rows"], meta["cols"]
        inter, hidden = meta["inter"], meta["hidden"]
        q_count, max_k = meta["q_count"], meta["max_k"]
        stats["tcq8_out"] = take(rows, np.float32)
        stats["tmac_out"] = take(rows, np.float32)
        stats["sw_sparse_out"] = take(hidden, np.float32)
        stats["sw_dense_out"] = take(hidden, np.float32)
        stats["q_lens"] = take(q_count, np.int32)
        stats["q_drafts"] = take(q_count * max_k, np.int32).reshape(q_count, max_k)
        stats["oneshot_draft"] = take(max_k, np.int32)
        return stats


def run_quant_spec_benchmarks() -> dict[str, Any]:
    """Run TCQ8, T-MAC, SwiGLU 50% sparsity, and SuffixSpec benchmarks."""
    if not SO_PATH.exists():
        raise FileNotFoundError(f"Missing native library: {SO_PATH}")
    if not WASM_PATH.exists():
        raise FileNotFoundError(f"Missing WASM module: {WASM_PATH}")

    lib = _load_native()
    rng = np.random.default_rng(20261221)

    # ------------------------------------------------------------------
    # 1. TCQ8 (rows=256, cols=512)
    # ------------------------------------------------------------------
    rows, cols = 256, 512
    n_blocks = cols // 64
    w = rng.standard_normal((rows, cols), dtype=np.float32) * (1.0 / math.sqrt(cols))
    x = rng.standard_normal(cols, dtype=np.float32)
    y_ref = w @ x

    # Verify FWHT-128 involution
    x_fwht = x.copy()
    lib.fwht128_inplace(_ptr(x_fwht, ctypes.c_float), cols)
    lib.fwht128_inplace(_ptr(x_fwht, ctypes.c_float), cols)
    fwht_inv_err = float(np.max(np.abs(x_fwht - x)))

    tcq_sym = np.zeros((rows, n_blocks, 16), dtype=np.uint8)
    tcq_init = np.zeros((rows, n_blocks), dtype=np.uint8)
    tcq_sc = np.zeros((rows, n_blocks), dtype=np.uint16)

    t_q0 = time.perf_counter_ns()
    lib.tcq8_quantize_had128(
        _ptr(w, ctypes.c_float), rows, cols,
        _ptr(tcq_sym, ctypes.c_uint8), _ptr(tcq_init, ctypes.c_uint8), _ptr(tcq_sc, ctypes.c_uint16),
    )
    tcq_quant_ms = (time.perf_counter_ns() - t_q0) / 1e6

    w_deq = np.zeros_like(w)
    lib.tcq8_dequant_had128(
        _ptr(w_deq, ctypes.c_float),
        _ptr(tcq_sym, ctypes.c_uint8), _ptr(tcq_init, ctypes.c_uint8), _ptr(tcq_sc, ctypes.c_uint16),
        rows, cols,
    )

    y_tcq = np.zeros(rows, dtype=np.float32)
    p_y_tcq = _ptr(y_tcq, ctypes.c_float)
    p_x = _ptr(x, ctypes.c_float)
    p_tcq_sym = _ptr(tcq_sym, ctypes.c_uint8)
    p_tcq_init = _ptr(tcq_init, ctypes.c_uint8)
    p_tcq_sc = _ptr(tcq_sc, ctypes.c_uint16)
    tcq_us = _time_us(
        lambda: lib.tcq8_matvec_f32(p_y_tcq, p_x, p_tcq_sym, p_tcq_init, p_tcq_sc, rows, cols),
        warmup=50,
        iters=500,
    )
    dense_fp32_us = _time_us(lambda: np.dot(w, x), warmup=50, iters=1000)

    logical_bpp = (128.0 + 3.0 + 16.0) / 64.0  # 2.296875 bpp
    byte_aligned_bpp = (16.0 + 1.0 + 2.0) * 8.0 / 64.0  # 2.375 bpp

    # ------------------------------------------------------------------
    # 2. T-MAC 1.58-bit ternary LUT-GEMV (rows=256, cols=512)
    # ------------------------------------------------------------------
    n_groups = (cols + 3) // 4
    tmac_w = np.zeros((rows, n_groups), dtype=np.uint8)
    tmac_sc = np.zeros(rows, dtype=np.float32)
    tmac_lut = np.zeros(n_groups * 81, dtype=np.float32)
    y_tmac = np.zeros(rows, dtype=np.float32)

    lib.tmac_quantize_ternary(
        _ptr(w, ctypes.c_float), rows, cols,
        _ptr(tmac_w, ctypes.c_uint8), _ptr(tmac_sc, ctypes.c_float),
    )
    p_y_tmac = _ptr(y_tmac, ctypes.c_float)
    p_tmac_w = _ptr(tmac_w, ctypes.c_uint8)
    p_tmac_sc = _ptr(tmac_sc, ctypes.c_float)
    p_tmac_lut = _ptr(tmac_lut, ctypes.c_float)
    tmac_us = _time_us(
        lambda: lib.tmac_lut_gemv_f32(p_y_tmac, p_x, p_tmac_w, p_tmac_sc, rows, cols, p_tmac_lut),
        warmup=50,
        iters=500,
    )
    tmac_logical_bpp = math.log2(3.0) + 32.0 / cols
    tmac_packed_bpp = 2.0 + 32.0 / cols

    # ------------------------------------------------------------------
    # 3. SwiGLU 50% dynamic sparsity (inter=512, hidden=256)
    # ------------------------------------------------------------------
    inter, hidden = 512, 256
    keep_ratio = 0.5
    sw_x = rng.standard_normal(hidden, dtype=np.float32)
    w_gate = rng.standard_normal((inter, hidden), dtype=np.float32) * (1.0 / math.sqrt(hidden))
    w_up = rng.standard_normal((inter, hidden), dtype=np.float32) * (1.0 / math.sqrt(hidden))
    w_down_t = rng.standard_normal((inter, hidden), dtype=np.float32) * (1.0 / math.sqrt(inter))
    down_norms = np.linalg.norm(w_down_t, axis=1).astype(np.float32)

    sw_ng = (hidden + 3) // 4
    up_tmac = np.zeros((inter, sw_ng), dtype=np.uint8)
    up_sc = np.zeros(inter, dtype=np.float32)
    lib.tmac_quantize_ternary(
        _ptr(w_up, ctypes.c_float), inter, hidden,
        _ptr(up_tmac, ctypes.c_uint8), _ptr(up_sc, ctypes.c_float),
    )

    sw_dense_out = np.zeros(hidden, dtype=np.float32)
    sw_sparse_out = np.zeros(hidden, dtype=np.float32)
    sw_lut = np.zeros(sw_ng * 81, dtype=np.float32)
    sw_scores = np.zeros(inter, dtype=np.float32)
    sw_idx = np.zeros(inter, dtype=np.int32)

    p_sw_d_out = _ptr(sw_dense_out, ctypes.c_float)
    p_sw_s_out = _ptr(sw_sparse_out, ctypes.c_float)
    p_sw_x = _ptr(sw_x, ctypes.c_float)
    p_w_gate = _ptr(w_gate, ctypes.c_float)
    p_w_up = _ptr(w_up, ctypes.c_float)
    p_w_down_t = _ptr(w_down_t, ctypes.c_float)
    p_up_tmac = _ptr(up_tmac, ctypes.c_uint8)
    p_up_sc = _ptr(up_sc, ctypes.c_float)
    p_dn = _ptr(down_norms, ctypes.c_float)
    p_sw_lut = _ptr(sw_lut, ctypes.c_float)
    p_sw_scores = _ptr(sw_scores, ctypes.c_float)
    p_sw_idx = _ptr(sw_idx, ctypes.c_int32)
    c_keep = ctypes.c_float(keep_ratio)

    sw_dense_us = _time_us(
        lambda: lib.swiglu_dense_ffn_f32(p_sw_d_out, p_sw_x, p_w_gate, p_w_up, p_w_down_t, inter, hidden),
        warmup=40,
        iters=500,
    )
    sw_sparse_us = _time_us(
        lambda: lib.swiglu_sparse_ffn_f32(
            p_sw_s_out, p_sw_x, p_w_gate, p_up_tmac, p_up_sc, p_dn, p_w_down_t,
            inter, hidden, c_keep, p_sw_lut, p_sw_scores, p_sw_idx,
        ),
        warmup=40,
        iters=500,
    )

    # Exact numpy SwiGLU cross-check against swiglu_dense_ffn_f32
    g_np = w_gate @ sw_x
    u_np = w_up @ sw_x
    h_np = (g_np / (1.0 + np.exp(-np.clip(g_np, -40, 40)))) * u_np
    sw_np_ref = h_np @ w_down_t

    # ------------------------------------------------------------------
    # 4. SuffixSpec on real tokenized code (xlc.py + xl_v15_bench.xl)
    # ------------------------------------------------------------------
    vocab: dict[str, int] = {}
    xlc_text = XLC_PATH.read_text(encoding="utf-8")
    xlb_text = XL_BENCH_PATH.read_text(encoding="utf-8")
    xlc_toks = _tokenize_code(xlc_text, vocab)
    xlb_toks = _tokenize_code(xlb_text, vocab)

    # Task A: held-out last 15% of xlc.py predicted from first 85% of xlc.py
    split = int(len(xlc_toks) * 0.85)
    xlc_corpus = np.ascontiguousarray(xlc_toks[:split], dtype=np.int32)
    xlc_eval = np.ascontiguousarray(xlc_toks[split:], dtype=np.int32)

    # Task B: xl_v15_bench.xl predicted from full xlc.py + first 50% of xl_v15_bench.xl
    # (strictly causal: no eval token appears in corpus)
    xlb_split = len(xlb_toks) // 2
    combined_corpus = np.ascontiguousarray(np.concatenate([xlc_toks, xlb_toks[:xlb_split]]), dtype=np.int32)
    xlb_eval = np.ascontiguousarray(xlb_toks[xlb_split:], dtype=np.int32)

    min_match, max_match, max_k = 3, 24, 8
    ht_cap = 1 << 17  # 131,072 slots (power of 2, load ~0.27)

    spec_xlc = _simulate_suffix_spec(lib, xlc_corpus, xlc_eval, min_match, max_match, max_k, ht_cap)
    spec_xlb = _simulate_suffix_spec(lib, combined_corpus, xlb_eval, min_match, max_match, max_k, ht_cap)

    # Multi-query parity test vectors (mix of hits from combined_corpus + miss)
    # NB: the corpus is not guaranteed to reach offset 5000 (it is only
    # len(xlc_toks) + len(xlb_toks)//2 tokens), so the far-hit query is clamped
    # to the corpus length instead of hardcoding 5000.
    q_len = 16
    far_end = min(5000, len(combined_corpus))
    q_list = [
        combined_corpus[100 - q_len:100],
        combined_corpus[far_end - q_len:far_end],
        combined_corpus[len(xlc_toks) + 120 - q_len:len(xlc_toks) + 120],
        xlb_eval[:q_len],
        np.full(q_len, 999999, dtype=np.int32),  # guaranteed miss
    ]
    prompts = np.ascontiguousarray(np.stack(q_list, axis=0), dtype=np.int32)
    ht_keys = np.zeros(ht_cap, dtype=np.uint32)
    ht_vals = np.empty(ht_cap, dtype=np.int32)
    lib.suffix_spec_build(
        _ptr(combined_corpus, ctypes.c_int32), len(combined_corpus), min_match,
        _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_vals, ctypes.c_int32), ht_cap,
    )
    native_lens = np.zeros(len(q_list), dtype=np.int32)
    native_drafts = np.zeros((len(q_list), max_k), dtype=np.int32)
    for qi in range(len(q_list)):
        native_lens[qi] = lib.suffix_spec_query(
            _ptr(combined_corpus, ctypes.c_int32), len(combined_corpus),
            _ptr(prompts[qi], ctypes.c_int32), q_len,
            min_match, max_match, max_k,
            _ptr(native_drafts[qi], ctypes.c_int32),
            _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_vals, ctypes.c_int32), ht_cap,
        )
    # Single-shot native draft check
    oneshot_nat = np.zeros(max_k, dtype=np.int32)
    oneshot_len_nat = int(lib.suffix_spec_draft(
        _ptr(combined_corpus, ctypes.c_int32), len(combined_corpus),
        _ptr(prompts[0], ctypes.c_int32), q_len,
        min_match, max_match, max_k,
        _ptr(oneshot_nat, ctypes.c_int32),
        _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_vals, ctypes.c_int32), ht_cap,
    ))

    # ------------------------------------------------------------------
    # 5. WASM32 Zero-Import Verification & Parity
    # ------------------------------------------------------------------
    wasm_stats = _run_wasm_verification(
        WASM_PATH,
        payload={
            "w": w,
            "x": x,
            "tcq_sym": tcq_sym,
            "tcq_init": tcq_init,
            "tcq_sc": tcq_sc,
            "tmac_w": tmac_w,
            "tmac_sc": tmac_sc,
            "sw_x": sw_x,
            "w_gate": w_gate,
            "w_up": w_up,
            "w_down_t": w_down_t,
            "up_tmac": up_tmac,
            "up_sc": up_sc,
            "down_norms": down_norms,
            "corpus": combined_corpus,
            "prompts": prompts,
        },
        meta={
            "rows": rows,
            "cols": cols,
            "inter": inter,
            "hidden": hidden,
            "keep_ratio": keep_ratio,
            "ht_cap": ht_cap,
            "corpus_len": int(len(combined_corpus)),
            "min_match": min_match,
            "max_match": max_match,
            "max_k": max_k,
            "q_count": len(q_list),
            "q_len": q_len,
            "scratch_bytes": ht_cap * 8 + rows * n_blocks * 20 + 256 * 1024,
        },
    )

    spec_exact_match = bool(
        np.array_equal(native_lens, wasm_stats["q_lens"])
        and np.array_equal(native_drafts, wasm_stats["q_drafts"])
        and oneshot_len_nat == int(wasm_stats["oneshot_len"])
        and np.array_equal(oneshot_nat[:oneshot_len_nat], wasm_stats["oneshot_draft"][:oneshot_len_nat])
    )

    return {
        "wasm32": {
            "path": str(WASM_PATH),
            "bytes": int(wasm_stats["wasm_bytes"]),
            "imports": int(wasm_stats["imports"]),
            "exports_count": int(wasm_stats["exports_count"]),
            "zero_imports_ok": bool(wasm_stats["zero_imports_ok"] == 1 and wasm_stats["imports"] == 0),
        },
        "tcq8": {
            "shape": [rows, cols],
            "logical_bpp": round(logical_bpp, 6),
            "byte_aligned_bpp": round(byte_aligned_bpp, 4),
            "compression_vs_fp32_logical": round(32.0 / logical_bpp, 2),
            "compression_vs_bf16_logical": round(16.0 / logical_bpp, 2),
            "fwht128_involution_max_err": round(fwht_inv_err, 8),
            "quantize_ms": round(tcq_quant_ms, 3),
            "weight_cosine_sim": round(_cosine_sim(w, w_deq), 5),
            "weight_rel_l2_err": round(_rel_l2_err(w, w_deq), 5),
            "matvec_cosine_sim": round(_cosine_sim(y_ref, y_tcq), 5),
            "matvec_rel_l2_err": round(_rel_l2_err(y_ref, y_tcq), 5),
            "native_matvec_us": round(tcq_us, 3),
            "dense_fp32_blas_us": round(dense_fp32_us, 3),
            "wasm32_matvec_us": round(float(wasm_stats["tcq8_matvec_us"]), 3),
            "wasm32_max_abs_diff": float(np.max(np.abs(y_tcq - wasm_stats["tcq8_out"]))),
        },
        "tmac": {
            "shape": [rows, cols],
            "inner_fp_muls": 0,
            "logical_bpp_with_f32_scale": round(tmac_logical_bpp, 4),
            "packed_bpp_with_f32_scale": round(tmac_packed_bpp, 4),
            "matvec_cosine_sim": round(_cosine_sim(y_ref, y_tmac), 5),
            "matvec_rel_l2_err": round(_rel_l2_err(y_ref, y_tmac), 5),
            "native_gemv_us": round(tmac_us, 3),
            "dense_fp32_blas_us": round(dense_fp32_us, 3),
            "speedup_vs_dense_fp32_blas": round(dense_fp32_us / max(1e-9, tmac_us), 3),
            "wasm32_gemv_us": round(float(wasm_stats["tmac_gemv_us"]), 3),
            "wasm32_max_abs_diff": float(np.max(np.abs(y_tmac - wasm_stats["tmac_out"]))),
        },
        "swiglu_sparse": {
            "shape": [inter, hidden],
            "keep_ratio": keep_ratio,
            "dense_vs_numpy_max_abs_diff": float(np.max(np.abs(sw_dense_out - sw_np_ref))),
            "native_dense_us": round(sw_dense_us, 3),
            "native_sparse_us": round(sw_sparse_us, 3),
            "speedup_vs_dense": round(sw_dense_us / max(1e-9, sw_sparse_us), 3),
            "cosine_sim_vs_dense": round(_cosine_sim(sw_dense_out, sw_sparse_out), 5),
            "rel_l2_err_vs_dense": round(_rel_l2_err(sw_dense_out, sw_sparse_out), 5),
            "wasm32_sparse_us": round(float(wasm_stats["swiglu_sparse_us"]), 3),
            "wasm32_sparse_max_abs_diff": float(np.max(np.abs(sw_sparse_out - wasm_stats["sw_sparse_out"]))),
            "wasm32_dense_max_abs_diff": float(np.max(np.abs(sw_dense_out - wasm_stats["sw_dense_out"]))),
        },
        "suffix_spec": {
            "vocab_size": len(vocab),
            "params": {"min_match": min_match, "max_match": max_match, "max_k": max_k, "ht_cap": ht_cap},
            "xlc_heldout_15pct": spec_xlc,
            "xl_v15_bench_causal": spec_xlb,
            "wasm32_query_latency_us": round(float(wasm_stats["suffix_query_us"]), 3),
            "native_eq_wasm32_exact": spec_exact_match,
            "parity_query_lens": native_lens.tolist(),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_quant_spec_benchmarks(), indent=2))
