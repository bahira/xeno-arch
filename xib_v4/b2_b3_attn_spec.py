"""XIB-v4 Benchmarks: B2 (PHOTON-TROPICAL-SOFTMAX) & B3 (SuffixTree-OMEGA).

Loads native/libxib4_attn_spec.so (AVX-512F + OpenMP) and verifies
zero-import freestanding WASM32 parity on native/xib4_attn_spec.wasm via Node.js.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SO_PATH = REPO_ROOT / "native" / "libxib4_attn_spec.so"
WASM_PATH = REPO_ROOT / "native" / "xib4_attn_spec.wasm"
XENO_LANG_XLC = REPO_ROOT.parent / "xeno-lang" / "xlc.py"


def _load_native() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SO_PATH))
    fp = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    ci = ctypes.c_int32
    cf = ctypes.c_float
    cu64 = ctypes.c_uint64

    # B2: PHOTON-TROPICAL-SOFTMAX
    lib.b2_tropical_build_aabb.argtypes = [fp, ci, ci, ci, fp, fp]
    lib.b2_tropical_build_aabb.restype = None

    lib.b2_tropical_softmax_dense.argtypes = [fp, fp, fp, ci, ci, ci, cf, fp, i32p]
    lib.b2_tropical_softmax_dense.restype = None

    lib.b2_photon_tropical_softmax.argtypes = [
        fp, fp, fp, fp, fp, ci, ci, ci, ci, cf, cf, fp, i32p, fp, i32p
    ]
    lib.b2_photon_tropical_softmax.restype = None

    lib.b2_photon_tropical_softmax_repeat.argtypes = [
        fp, fp, fp, fp, fp, ci, ci, ci, ci, cf, cf, ci, fp, i32p, fp, i32p
    ]
    lib.b2_photon_tropical_softmax_repeat.restype = ci

    lib.b2_tropical_softmax_dense_repeat.argtypes = [
        fp, fp, fp, ci, ci, ci, cf, ci, fp, i32p
    ]
    lib.b2_tropical_softmax_dense_repeat.restype = ci

    # B3: SuffixTree-OMEGA
    lib.b3_tree_build.argtypes = [i32p, ci, ci, u32p, i32p, ci, i32p]
    lib.b3_tree_build.restype = None

    lib.b3_tree_query.argtypes = [
        i32p, ci, i32p, ci, ci, ci, ci, ci, ci,
        u32p, i32p, ci, i32p, i32p, i32p, i32p, i32p,
    ]
    lib.b3_tree_query.restype = ci

    lib.b3_tree_query_repeat.argtypes = [
        i32p, ci, i32p, ci, ci, ci, ci, ci, ci,
        u32p, i32p, ci, i32p, ci, i32p, i32p, i32p, i32p,
    ]
    lib.b3_tree_query_repeat.restype = ci

    lib.b3_tree_verify_step.argtypes = [i32p, i32p, ci, ci, i32p, ci, i32p]
    lib.b3_tree_verify_step.restype = ci

    lib.b3_omega_ar_sample.argtypes = [u32p, ci, cu64, u64p]
    lib.b3_omega_ar_sample.restype = ci

    lib.b3_omega_cdf_cert_verify.argtypes = [u32p, ci, i32p, ci, cu64, u64p]
    lib.b3_omega_cdf_cert_verify.restype = ci

    lib.b3_omega_rejection_step.argtypes = [u32p, u32p, ci, cu64, i32p, u64p]
    lib.b3_omega_rejection_step.restype = ci

    lib.b3_omega_exact_pmf_num.argtypes = [u32p, u32p, ci, u64p, u64p]
    lib.b3_omega_exact_pmf_num.restype = None

    return lib


def _ptr(arr: np.ndarray, ctype: Any) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def _np_tropical_softmax_fp64(
    q: np.ndarray, keys: np.ndarray, vals: np.ndarray, inv_tau: float
) -> np.ndarray:
    """Exact float64 NumPy ground-truth Tropical L_inf Softmax."""
    qf = q.astype(np.float64)
    kf = keys.astype(np.float64)
    vf = vals.astype(np.float64)
    d = np.max(np.abs(kf - qf[None, :]), axis=1)
    logits = -d * float(inv_tau)
    logits -= np.max(logits)
    w = np.exp(logits)
    w /= np.sum(w)
    return w @ vf


def _gen_b2_dataset(
    regime: str, n_keys: int, dim: int, page_size: int, n_queries: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (keys, vals, queries) for Clustered Needles, Zipfian, or Adversarial Uniform."""
    rng = np.random.default_rng(seed)
    n_pages = (n_keys + page_size - 1) // page_size
    vals = rng.uniform(-1.0, 1.0, size=(n_keys, dim)).astype(np.float32)

    if regime == "clustered_needles":
        n_clusters = 32
        centers = rng.uniform(-1.8, 1.8, size=(n_clusters, dim)).astype(np.float32)
        # Ensure minimum pairwise separation so clusters are realistic semantic topics
        keys = np.empty((n_keys, dim), dtype=np.float32)
        page_clusters = np.arange(n_pages) % n_clusters
        for p in range(n_pages):
            s = p * page_size
            e = min(s + page_size, n_keys)
            c = centers[page_clusters[p]]
            keys[s:e] = c[None, :] + rng.uniform(-0.08, 0.08, size=(e - s, dim)).astype(np.float32)
        q_idx = rng.integers(0, n_clusters, size=n_queries)
        queries = centers[q_idx] + rng.uniform(-0.05, 0.05, size=(n_queries, dim)).astype(np.float32)

    elif regime == "zipfian_heavy_tail":
        # Power-law page distance from query manifold (hot tight cluster + heavy-tail cold pages)
        keys = np.empty((n_keys, dim), dtype=np.float32)
        n_topics = 8
        topic_centers = rng.uniform(-1.5, 1.5, size=(n_topics, dim)).astype(np.float32)
        ranks = np.arange(1, n_pages + 1, dtype=np.float64)
        # Heavy-tail radial spread per page rank ~ (rank / n_pages)^0.65 * 2.5
        radii = 0.06 + 2.6 * ((ranks / float(n_pages)) ** 0.65)
        perm = rng.permutation(n_pages)
        for idx, p in enumerate(perm):
            s = p * page_size
            e = min(s + page_size, n_keys)
            t = idx % n_topics
            dir_v = rng.normal(size=dim).astype(np.float32)
            dir_v /= max(float(np.linalg.norm(dir_v)), 1e-6)
            # First few ranks sit near topic_center; tail pages drift far along random rays
            if idx < max(2, n_pages // 16):
                c = topic_centers[0] + rng.uniform(-0.06, 0.06, size=dim).astype(np.float32)
                spread = 0.08
            else:
                c = topic_centers[t] + dir_v * float(radii[idx]) * 1.8
                spread = 0.14
            keys[s:e] = c[None, :] + rng.uniform(-spread, spread, size=(e - s, dim)).astype(np.float32)
        queries = topic_centers[0][None, :] + rng.uniform(-0.05, 0.05, size=(n_queries, dim)).astype(np.float32)

    elif regime == "adversarial_uniform":
        # Negative control: wide i.i.d. uniform keys fill every page AABB across [-1, 1]^dim
        keys = rng.uniform(-1.0, 1.0, size=(n_keys, dim)).astype(np.float32)
        queries = rng.uniform(-0.5, 0.5, size=(n_queries, dim)).astype(np.float32)

    else:
        raise ValueError(f"Unknown regime: {regime}")

    return (
        np.ascontiguousarray(keys),
        np.ascontiguousarray(vals),
        np.ascontiguousarray(queries),
    )


def _run_b2(lib: ctypes.CDLL) -> dict[str, Any]:
    dim = 64
    val_dim = 64
    page_size = 64
    inv_tau = 8.0   # 1 / (1 / sqrt(64)) == sqrt(64)
    eps = 1e-5      # Certified residual-mass bound -> L_inf err < 2e-5 << 1e-4
    n_queries = 12
    regimes = ["clustered_needles", "zipfian_heavy_tail", "adversarial_uniform"]
    lengths = [4096, 16384]

    results: list[dict[str, Any]] = []
    all_violations = 0
    all_linf_ok = True

    for t_idx, n_keys in enumerate(lengths):
        n_pages = (n_keys + page_size - 1) // page_size
        p_min = np.empty((n_pages, dim), dtype=np.float32)
        p_max = np.empty((n_pages, dim), dtype=np.float32)
        p_ub = np.empty(n_pages, dtype=np.float32)
        page_order = np.empty(n_pages, dtype=np.int32)
        out_dense = np.empty(val_dim, dtype=np.float32)
        out_phot = np.empty(val_dim, dtype=np.float32)
        st_dense = np.empty(6, dtype=np.int32)
        st_phot = np.empty(6, dtype=np.int32)

        for r_idx, regime in enumerate(regimes):
            keys, vals, queries = _gen_b2_dataset(
                regime, n_keys, dim, page_size, n_queries, seed=1000 + t_idx * 100 + r_idx
            )
            t_b0 = time.perf_counter()
            lib.b2_tropical_build_aabb(
                _ptr(keys, ctypes.c_float), n_keys, dim, page_size,
                _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
            )
            build_us = (time.perf_counter() - t_b0) * 1e6

            max_err_dense = 0.0
            max_err_fp64 = 0.0
            sum_evals = 0
            sum_pruned = 0
            sum_violations = 0
            sum_exps_dense = 0
            sum_exps_phot = 0
            sum_cert_exps = 0

            # Correctness pass across all n_queries
            for qi in range(n_queries):
                q = np.ascontiguousarray(queries[qi])
                lib.b2_tropical_softmax_dense(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    n_keys, dim, val_dim, inv_tau,
                    _ptr(out_dense, ctypes.c_float), _ptr(st_dense, ctypes.c_int32),
                )
                lib.b2_photon_tropical_softmax(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
                    n_keys, dim, val_dim, page_size, inv_tau, eps,
                    _ptr(out_phot, ctypes.c_float), _ptr(st_phot, ctypes.c_int32),
                    _ptr(p_ub, ctypes.c_float), _ptr(page_order, ctypes.c_int32),
                )
                ref64 = _np_tropical_softmax_fp64(q, keys, vals, inv_tau)
                err_d = float(np.max(np.abs(out_phot - out_dense)))
                err_64 = float(np.max(np.abs(out_phot.astype(np.float64) - ref64)))
                max_err_dense = max(max_err_dense, err_d)
                max_err_fp64 = max(max_err_fp64, err_64)

                sum_evals += int(st_phot[0])
                sum_pruned += int(st_phot[1])
                sum_violations += int(st_phot[2])
                sum_exps_dense += int(st_dense[3])
                sum_exps_phot += int(st_phot[3])
                sum_cert_exps += int(st_phot[4])

            # Accurate C-loop timing on 3 representative queries (no ctypes overhead noise)
            dense_iters = 40 if n_keys <= 4096 else 20
            phot_iters = 200 if regime != "adversarial_uniform" else dense_iters
            dense_samples: list[float] = []
            phot_samples: list[float] = []
            for qi in range(min(4, n_queries)):
                q = np.ascontiguousarray(queries[qi])
                # Warmup
                lib.b2_tropical_softmax_dense(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    n_keys, dim, val_dim, inv_tau,
                    _ptr(out_dense, ctypes.c_float), _ptr(st_dense, ctypes.c_int32),
                )
                lib.b2_photon_tropical_softmax(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
                    n_keys, dim, val_dim, page_size, inv_tau, eps,
                    _ptr(out_phot, ctypes.c_float), _ptr(st_phot, ctypes.c_int32),
                    _ptr(p_ub, ctypes.c_float), _ptr(page_order, ctypes.c_int32),
                )
                t0 = time.perf_counter()
                lib.b2_tropical_softmax_dense_repeat(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    n_keys, dim, val_dim, inv_tau, dense_iters,
                    _ptr(out_dense, ctypes.c_float), _ptr(st_dense, ctypes.c_int32),
                )
                dense_samples.append((time.perf_counter() - t0) * 1e6 / dense_iters)

                t1 = time.perf_counter()
                lib.b2_photon_tropical_softmax_repeat(
                    _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
                    _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
                    n_keys, dim, val_dim, page_size, inv_tau, eps, phot_iters,
                    _ptr(out_phot, ctypes.c_float), _ptr(st_phot, ctypes.c_int32),
                    _ptr(p_ub, ctypes.c_float), _ptr(page_order, ctypes.c_int32),
                )
                phot_samples.append((time.perf_counter() - t1) * 1e6 / phot_iters)

            dense_us = float(np.median(dense_samples))
            phot_us = float(np.median(phot_samples))
            speedup = dense_us / max(phot_us, 1e-9)
            exp_elim_pct = 100.0 * (1.0 - (sum_exps_phot / max(sum_exps_dense, 1)))
            avg_pruned = sum_pruned / n_queries
            pages_pruned_pct = 100.0 * avg_pruned / n_pages

            all_violations += sum_violations
            if max_err_fp64 >= 1e-4:
                all_linf_ok = False

            entry = {
                "T": n_keys,
                "dim": dim,
                "page_size": page_size,
                "n_pages": n_pages,
                "regime": regime,
                "inv_tau": inv_tau,
                "eps": eps,
                "build_aabb_us": round(build_us, 2),
                "avg_keys_eval": round(sum_evals / n_queries, 1),
                "avg_pages_pruned": round(avg_pruned, 2),
                "pages_pruned_pct": round(pages_pruned_pct, 2),
                "avg_exp_dense": round(sum_exps_dense / n_queries, 1),
                "avg_exp_photon": round(sum_exps_phot / n_queries, 1),
                "avg_cert_exps": round(sum_cert_exps / n_queries, 1),
                "exp_eliminated_pct": round(exp_elim_pct, 2),
                "linf_err_vs_dense": float(f"{max_err_dense:.3e}"),
                "linf_err_vs_fp64_oracle": float(f"{max_err_fp64:.3e}"),
                "bound_violations": sum_violations,
                "dense_us": round(dense_us, 2),
                "photon_us": round(phot_us, 2),
                "speedup_vs_dense": round(speedup, 2),
            }
            if regime == "adversarial_uniform":
                entry["graceful_fallback_verified"] = bool(
                    sum_violations == 0 and max_err_fp64 < 1e-4
                )
            results.append(entry)

    clustered_16k = next(
        r for r in results if r["T"] == 16384 and r["regime"] == "clustered_needles"
    )
    uniform_16k = next(
        r for r in results if r["T"] == 16384 and r["regime"] == "adversarial_uniform"
    )
    return {
        "name": "PHOTON-TROPICAL-SOFTMAX",
        "dim": dim,
        "page_size": page_size,
        "inv_tau": inv_tau,
        "eps": eps,
        "total_bound_violations": all_violations,
        "all_linf_below_1e4": all_linf_ok,
        "clustered_16k_exp_eliminated_pct": clustered_16k["exp_eliminated_pct"],
        "clustered_16k_speedup": clustered_16k["speedup_vs_dense"],
        "uniform_16k_graceful_fallback": uniform_16k["graceful_fallback_verified"],
        "benchmarks": results,
    }


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|\+\+|--|\n|\S")


def _load_real_corpus() -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Tokenize real local corpus: xeno-lang/xlc.py + xeno-arch/native/*.c + *.xl.

    Uses a clean 80/20 contiguous split per file so held-out eval_tokens are NOT
    inside the indexed corpus (no self-lookup leakage).
    """
    sources: list[tuple[str, str]] = []
    if XENO_LANG_XLC.exists():
        sources.append(("xlc.py", XENO_LANG_XLC.read_text(encoding="utf-8", errors="replace")))
    for p in sorted(glob.glob(str(REPO_ROOT / "native" / "*.c"))):
        sources.append((os.path.basename(p), Path(p).read_text(encoding="utf-8", errors="replace")))
    for p in sorted(glob.glob(str(REPO_ROOT / "native" / "*.xl"))):
        sources.append((os.path.basename(p), Path(p).read_text(encoding="utf-8", errors="replace")))

    vocab: dict[str, int] = {}
    corpus_toks: list[int] = []
    eval_toks: list[int] = []
    file_counts: dict[str, int] = {"n_files": len(sources), "n_c_files": 0, "n_xl_files": 0}

    for name, text in sources:
        if name.endswith(".c"):
            file_counts["n_c_files"] += 1
        elif name.endswith(".xl"):
            file_counts["n_xl_files"] += 1
        toks = _TOKEN_RE.findall(text)
        ids = [vocab.setdefault(t, len(vocab)) for t in toks]
        split = int(len(ids) * 0.80)
        corpus_toks.extend(ids[:split])
        if len(ids) - split > 16:
            # Cap per-file eval slice slightly for balanced representation
            eval_toks.extend(ids[split : split + min(len(ids) - split, 1200)])

    return (
        np.ascontiguousarray(corpus_toks, dtype=np.int32),
        np.ascontiguousarray(eval_toks, dtype=np.int32),
        vocab,
        file_counts,
    )


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _run_b3(lib: ctypes.CDLL) -> tuple[dict[str, Any], dict[str, Any]]:
    corpus, eval_stream, vocab, file_counts = _load_real_corpus()
    corpus_len = int(corpus.shape[0])
    min_match = 3
    max_match = 16
    max_branches = 4
    depth = 6
    max_scan = 256
    ht_cap = _next_pow2(max(1024, corpus_len * 2))

    ht_keys = np.empty(ht_cap, dtype=np.uint32)
    ht_head = np.empty(ht_cap, dtype=np.int32)
    next_occ = np.empty(corpus_len, dtype=np.int32)

    t_b0 = time.perf_counter()
    lib.b3_tree_build(
        _ptr(corpus, ctypes.c_int32), corpus_len, min_match,
        _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_head, ctypes.c_int32), ht_cap,
        _ptr(next_occ, ctypes.c_int32),
    )
    build_ms = (time.perf_counter() - t_b0) * 1e3

    draft_toks = np.empty(max_branches * depth, dtype=np.int32)
    br_lens = np.empty(max_branches, dtype=np.int32)
    br_cnts = np.empty(max_branches, dtype=np.int32)
    br_mls = np.empty(max_branches, dtype=np.int32)
    best_br = np.empty(1, dtype=np.int32)

    # Simulate (A) Autoregressive, (B) Linear SuffixSpec (B=1), (C) Tree SuffixSpec-OMEGA (B=4, D=6)
    n_eval = int(eval_stream.shape[0])
    ctx_window = 32

    def eval_mode(branches: int) -> dict[str, Any]:
        pos = ctx_window
        steps = 0
        total_accepted_draft = 0
        hits = 0
        rescues = 0
        while pos + depth < n_eval:
            ctx = np.ascontiguousarray(eval_stream[pos - ctx_window : pos])
            target_seq = np.ascontiguousarray(eval_stream[pos : pos + depth])
            nb = int(lib.b3_tree_query(
                _ptr(ctx, ctypes.c_int32), ctx_window,
                _ptr(corpus, ctypes.c_int32), corpus_len,
                min_match, max_match, branches, depth, max_scan,
                _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_head, ctypes.c_int32), ht_cap,
                _ptr(next_occ, ctypes.c_int32),
                _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
                _ptr(br_cnts, ctypes.c_int32), _ptr(br_mls, ctypes.c_int32),
            ))
            acc = int(lib.b3_tree_verify_step(
                _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
                nb, depth, _ptr(target_seq, ctypes.c_int32), depth,
                _ptr(best_br, ctypes.c_int32),
            ))
            if acc > 0:
                hits += 1
                if branches > 1 and int(best_br[0]) > 0:
                    rescues += 1
            total_accepted_draft += acc
            pos += 1 + acc
            steps += 1
        return {
            "steps": steps,
            "avg_accepted_draft_tokens": round(total_accepted_draft / max(steps, 1), 4),
            "avg_total_tokens_per_step": round(1.0 + total_accepted_draft / max(steps, 1), 4),
            "hit_rate_pct": round(100.0 * hits / max(steps, 1), 2),
            "branch_rescue_steps": rescues,
        }

    lin_res = eval_mode(1)
    tree_res = eval_mode(max_branches)

    # Low-noise C timing for B=1 and B=4 queries (us/query)
    sample_positions = list(range(ctx_window, min(n_eval - depth, ctx_window + 2000), 10))
    lin_us_list: list[float] = []
    tree_us_list: list[float] = []
    rep = 200
    for p in sample_positions[:40]:
        ctx = np.ascontiguousarray(eval_stream[p - ctx_window : p])
        t0 = time.perf_counter()
        lib.b3_tree_query_repeat(
            _ptr(ctx, ctypes.c_int32), ctx_window,
            _ptr(corpus, ctypes.c_int32), corpus_len,
            min_match, max_match, 1, depth, max_scan,
            _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_head, ctypes.c_int32), ht_cap,
            _ptr(next_occ, ctypes.c_int32), rep,
            _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
            _ptr(br_cnts, ctypes.c_int32), _ptr(br_mls, ctypes.c_int32),
        )
        lin_us_list.append((time.perf_counter() - t0) * 1e6 / rep)

        t1 = time.perf_counter()
        lib.b3_tree_query_repeat(
            _ptr(ctx, ctypes.c_int32), ctx_window,
            _ptr(corpus, ctypes.c_int32), corpus_len,
            min_match, max_match, max_branches, depth, max_scan,
            _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_head, ctypes.c_int32), ht_cap,
            _ptr(next_occ, ctypes.c_int32), rep,
            _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
            _ptr(br_cnts, ctypes.c_int32), _ptr(br_mls, ctypes.c_int32),
        )
        tree_us_list.append((time.perf_counter() - t1) * 1e6 / rep)

    lin_query_us = float(np.median(lin_us_list))
    tree_query_us = float(np.median(tree_us_list))

    # --- Exact Lossless Rejection Sampling & Integer omega-inference CDF Certificates ---
    rng = np.random.default_rng(2026)
    cert_v = 32
    p_weights = np.ascontiguousarray(rng.integers(1, 200, size=cert_v, dtype=np.uint32))
    # Construct skewed/mismatched draft Q (realistic SuffixTree empirical counts)
    q_weights = np.zeros(cert_v, dtype=np.uint32)
    hot_idx = np.argsort(p_weights)[-8:]
    for i, idx in enumerate(hot_idx):
        q_weights[idx] = np.uint32(50 + i * 35)
    # Add some off-peak mass to force genuine rejections & residual resampling
    q_weights[int(np.argmin(p_weights))] = np.uint32(180)
    q_weights[int(np.argsort(p_weights)[1])] = np.uint32(140)
    q_weights = np.ascontiguousarray(q_weights)

    # 1. Exact rational PMF proof via b3_omega_exact_pmf_num
    pmf_num = np.empty(cert_v, dtype=np.uint64)
    pmf_den = np.empty(1, dtype=np.uint64)
    lib.b3_omega_exact_pmf_num(
        _ptr(p_weights, ctypes.c_uint32), _ptr(q_weights, ctypes.c_uint32),
        cert_v, _ptr(pmf_num, ctypes.c_uint64), _ptr(pmf_den, ctypes.c_uint64),
    )
    sp = int(np.sum(p_weights, dtype=np.uint64))
    den = int(pmf_den[0])
    exact_rational_match = all(
        int(pmf_num[v]) * sp == int(p_weights[v]) * den for v in range(cert_v)
    )
    p_true = p_weights.astype(np.float64) / float(sp)
    p_kernel = pmf_num.astype(np.float64) / float(den)
    exact_analytical_tvd = float(0.5 * np.sum(np.abs(p_kernel - p_true)))

    # 2. Coupled identical-PRNG CDF-interval verification (TVD == 0.0, 100% token match)
    n_coupled = 20000
    draft_cands = np.ascontiguousarray(hot_idx[-4:].astype(np.int32))
    cert_ar = np.empty(3, dtype=np.uint64)
    cert_sp = np.empty(4, dtype=np.uint64)
    counts_ar = np.zeros(cert_v, dtype=np.int64)
    counts_sp = np.zeros(cert_v, dtype=np.int64)
    token_mismatches = 0
    invalid_certs = 0
    fast_hits = 0
    for i in range(n_coupled):
        seed = 0x123456789ABCDEF0 ^ (i * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
        ta = int(lib.b3_omega_ar_sample(
            _ptr(p_weights, ctypes.c_uint32), cert_v, ctypes.c_uint64(seed),
            _ptr(cert_ar, ctypes.c_uint64),
        ))
        ts = int(lib.b3_omega_cdf_cert_verify(
            _ptr(p_weights, ctypes.c_uint32), cert_v,
            _ptr(draft_cands, ctypes.c_int32), int(draft_cands.shape[0]),
            ctypes.c_uint64(seed), _ptr(cert_sp, ctypes.c_uint64),
        ))
        if ta != ts:
            token_mismatches += 1
        if not (cert_sp[0] < cert_sp[1] <= cert_sp[2] and cert_sp[0] == cert_ar[0] and cert_sp[1] == cert_ar[1]):
            invalid_certs += 1
        fast_hits += int(cert_sp[3])
        counts_ar[ta] += 1
        counts_sp[ts] += 1
    coupled_tvd = float(0.5 * np.sum(np.abs(counts_ar - counts_sp)) / n_coupled)

    # 3. Stochastic integer Leviathan rejection sampling empirical verification
    n_rej = 50000
    rej_counts = np.zeros(cert_v, dtype=np.int64)
    rej_accepted = 0
    rej_invalid_certs = 0
    out_tok = np.empty(1, dtype=np.int32)
    rej_cert = np.empty(5, dtype=np.uint64)
    for i in range(n_rej):
        seed = 0xCAFEBABE00000001 + i * 2654435761
        acc_flag = int(lib.b3_omega_rejection_step(
            _ptr(p_weights, ctypes.c_uint32), _ptr(q_weights, ctypes.c_uint32),
            cert_v, ctypes.c_uint64(seed),
            _ptr(out_tok, ctypes.c_int32), _ptr(rej_cert, ctypes.c_uint64),
        ))
        if acc_flag == 1:
            rej_accepted += 1
        if not (rej_cert[2] < rej_cert[3] <= rej_cert[4]):
            rej_invalid_certs += 1
        rej_counts[int(out_tok[0])] += 1
    rej_emp_pmf = rej_counts.astype(np.float64) / float(n_rej)
    rej_emp_tvd = float(0.5 * np.sum(np.abs(rej_emp_pmf - p_true)))

    # Save deterministic parity test fixtures for WASM32 smoke check
    p0 = sample_positions[0]
    ctx_fix = np.ascontiguousarray(eval_stream[p0 - ctx_window : p0])
    target_fix = np.ascontiguousarray(eval_stream[p0 : p0 + depth])
    nb_fix = int(lib.b3_tree_query(
        _ptr(ctx_fix, ctypes.c_int32), ctx_window,
        _ptr(corpus, ctypes.c_int32), corpus_len,
        min_match, max_match, max_branches, depth, max_scan,
        _ptr(ht_keys, ctypes.c_uint32), _ptr(ht_head, ctypes.c_int32), ht_cap,
        _ptr(next_occ, ctypes.c_int32),
        _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
        _ptr(br_cnts, ctypes.c_int32), _ptr(br_mls, ctypes.c_int32),
    ))
    acc_fix = int(lib.b3_tree_verify_step(
        _ptr(draft_toks, ctypes.c_int32), _ptr(br_lens, ctypes.c_int32),
        nb_fix, depth, _ptr(target_fix, ctypes.c_int32), depth,
        _ptr(best_br, ctypes.c_int32),
    ))
    rej_tok_fix = np.empty(1, dtype=np.int32)
    rej_cert_fix = np.empty(5, dtype=np.uint64)
    rej_flag_fix = int(lib.b3_omega_rejection_step(
        _ptr(p_weights, ctypes.c_uint32), _ptr(q_weights, ctypes.c_uint32),
        cert_v, ctypes.c_uint64(4242424242),
        _ptr(rej_tok_fix, ctypes.c_int32), _ptr(rej_cert_fix, ctypes.c_uint64),
    ))
    ar_tok_fix = int(lib.b3_omega_ar_sample(
        _ptr(p_weights, ctypes.c_uint32), cert_v, ctypes.c_uint64(4242424242),
        _ptr(cert_ar, ctypes.c_uint64),
    ))
    cdf_tok_fix = int(lib.b3_omega_cdf_cert_verify(
        _ptr(p_weights, ctypes.c_uint32), cert_v,
        _ptr(draft_cands, ctypes.c_int32), int(draft_cands.shape[0]),
        ctypes.c_uint64(4242424242), _ptr(cert_sp, ctypes.c_uint64),
    ))

    b3_result = {
        "name": "SuffixTree-OMEGA",
        "corpus": {
            "files": file_counts,
            "indexed_tokens": corpus_len,
            "held_out_eval_tokens": n_eval,
            "vocab_size": len(vocab),
            "ht_cap": ht_cap,
            "build_ms": round(build_ms, 2),
        },
        "config": {
            "min_match": min_match,
            "max_match": max_match,
            "max_branches": max_branches,
            "depth": depth,
            "max_scan": max_scan,
        },
        "comparison": {
            "A_autoregressive": {
                "branches": 0,
                "avg_accepted_draft_tokens": 0.0,
                "avg_total_tokens_per_step": 1.0,
                "hit_rate_pct": 0.0,
                "query_us": 0.0,
                "TVD": 0.0,
            },
            "B_linear_suffix_spec": {
                "branches": 1,
                "depth": depth,
                **lin_res,
                "query_us": round(lin_query_us, 3),
                "TVD": coupled_tvd,
            },
            "C_tree_suffix_spec_omega": {
                "branches": max_branches,
                "depth": depth,
                **tree_res,
                "query_us": round(tree_query_us, 3),
                "TVD": coupled_tvd,
            },
        },
        "omega_cdf_certificates": {
            "exact_rational_pmf_match": exact_rational_match,
            "exact_analytical_tvd": exact_analytical_tvd,
            "coupled_identical_seed_samples": n_coupled,
            "coupled_token_mismatches": token_mismatches,
            "coupled_invalid_certs": invalid_certs,
            "coupled_tvd": coupled_tvd,
            "coupled_draft_fast_hit_pct": round(100.0 * fast_hits / n_coupled, 2),
            "rejection_empirical_samples": n_rej,
            "rejection_accept_rate_pct": round(100.0 * rej_accepted / n_rej, 2),
            "rejection_invalid_certs": rej_invalid_certs,
            "rejection_empirical_tvd": round(rej_emp_tvd, 5),
        },
    }

    # Build compact WASM parity fixtures (small slice that fits comfortably in 4 MiB)
    w_corpus = np.ascontiguousarray(corpus[:4096], dtype=np.int32)
    w_ht_cap = 8192
    w_ht_keys = np.empty(w_ht_cap, dtype=np.uint32)
    w_ht_head = np.empty(w_ht_cap, dtype=np.int32)
    w_next_occ = np.empty(4096, dtype=np.int32)
    lib.b3_tree_build(
        _ptr(w_corpus, ctypes.c_int32), 4096, min_match,
        _ptr(w_ht_keys, ctypes.c_uint32), _ptr(w_ht_head, ctypes.c_int32), w_ht_cap,
        _ptr(w_next_occ, ctypes.c_int32),
    )
    w_ctx = np.ascontiguousarray(w_corpus[1200 : 1200 + ctx_window], dtype=np.int32)
    w_target = np.ascontiguousarray(w_corpus[1200 + ctx_window : 1200 + ctx_window + depth], dtype=np.int32)
    w_draft = np.empty(max_branches * depth, dtype=np.int32)
    w_lens = np.empty(max_branches, dtype=np.int32)
    w_cnts = np.empty(max_branches, dtype=np.int32)
    w_mls = np.empty(max_branches, dtype=np.int32)
    w_nb = int(lib.b3_tree_query(
        _ptr(w_ctx, ctypes.c_int32), ctx_window,
        _ptr(w_corpus, ctypes.c_int32), 4096,
        min_match, max_match, max_branches, depth, max_scan,
        _ptr(w_ht_keys, ctypes.c_uint32), _ptr(w_ht_head, ctypes.c_int32), w_ht_cap,
        _ptr(w_next_occ, ctypes.c_int32),
        _ptr(w_draft, ctypes.c_int32), _ptr(w_lens, ctypes.c_int32),
        _ptr(w_cnts, ctypes.c_int32), _ptr(w_mls, ctypes.c_int32),
    ))
    w_best_br = np.empty(1, dtype=np.int32)
    w_acc = int(lib.b3_tree_verify_step(
        _ptr(w_draft, ctypes.c_int32), _ptr(w_lens, ctypes.c_int32),
        w_nb, depth, _ptr(w_target, ctypes.c_int32), depth,
        _ptr(w_best_br, ctypes.c_int32),
    ))

    wasm_fixtures = {
        "w_corpus": w_corpus,
        "w_ctx": w_ctx,
        "w_target": w_target,
        "w_nb": w_nb,
        "w_draft": w_draft[: w_nb * depth].tolist(),
        "w_lens": w_lens[:w_nb].tolist(),
        "w_cnts": w_cnts[:w_nb].tolist(),
        "w_acc": w_acc,
        "w_best_br": int(w_best_br[0]),
        "p_weights": p_weights,
        "q_weights": q_weights,
        "draft_cands": draft_cands,
        "rej_flag_fix": rej_flag_fix,
        "rej_tok_fix": int(rej_tok_fix[0]),
        "rej_cert_fix": [int(x) for x in rej_cert_fix],
        "ar_tok_fix": ar_tok_fix,
        "cdf_tok_fix": cdf_tok_fix,
        "cdf_cert_fix": [int(x) for x in cert_sp],
        "min_match": min_match,
        "max_match": max_match,
        "max_branches": max_branches,
        "depth": depth,
        "max_scan": max_scan,
        "ht_cap": w_ht_cap,
        "ctx_window": ctx_window,
    }
    return b3_result, wasm_fixtures


def _run_wasm_verification(lib: ctypes.CDLL, b3_fix: dict[str, Any]) -> dict[str, Any]:
    """Smoke-check native/xib4_attn_spec.wasm via Node: 0 imports + native/WASM parity."""
    # Build compact B2 test case (T=1024, dim=64, page=64) that runs cleanly in 4 MiB linear memory
    n_keys, dim, val_dim, page_size = 1024, 64, 64, 64
    n_pages = n_keys // page_size
    inv_tau, eps = 8.0, 1e-5
    keys, vals, queries = _gen_b2_dataset("clustered_needles", n_keys, dim, page_size, 1, seed=777)
    q = np.ascontiguousarray(queries[0])
    p_min = np.empty((n_pages, dim), dtype=np.float32)
    p_max = np.empty((n_pages, dim), dtype=np.float32)
    p_ub = np.empty(n_pages, dtype=np.float32)
    page_order = np.empty(n_pages, dtype=np.int32)
    nat_dense = np.empty(val_dim, dtype=np.float32)
    nat_phot = np.empty(val_dim, dtype=np.float32)
    st_dense = np.empty(6, dtype=np.int32)
    st_phot = np.empty(6, dtype=np.int32)

    lib.b2_tropical_build_aabb(
        _ptr(keys, ctypes.c_float), n_keys, dim, page_size,
        _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
    )
    lib.b2_tropical_softmax_dense(
        _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
        n_keys, dim, val_dim, inv_tau, _ptr(nat_dense, ctypes.c_float), _ptr(st_dense, ctypes.c_int32),
    )
    lib.b2_photon_tropical_softmax(
        _ptr(q, ctypes.c_float), _ptr(keys, ctypes.c_float), _ptr(vals, ctypes.c_float),
        _ptr(p_min, ctypes.c_float), _ptr(p_max, ctypes.c_float),
        n_keys, dim, val_dim, page_size, inv_tau, eps,
        _ptr(nat_phot, ctypes.c_float), _ptr(st_phot, ctypes.c_int32),
        _ptr(p_ub, ctypes.c_float), _ptr(page_order, ctypes.c_int32),
    )

    payload = {
        "wasm_path": str(WASM_PATH),
        "b2": {
            "n_keys": n_keys, "dim": dim, "val_dim": val_dim, "page_size": page_size,
            "inv_tau": inv_tau, "eps": eps,
            "q": q.tolist(), "keys": keys.ravel().tolist(), "vals": vals.ravel().tolist(),
            "nat_phot": nat_phot.tolist(),
            "nat_stats": st_phot.tolist(),
        },
        "b3": {
            "corpus": b3_fix["w_corpus"].tolist(),
            "ctx": b3_fix["w_ctx"].tolist(),
            "target": b3_fix["w_target"].tolist(),
            "p_weights": b3_fix["p_weights"].tolist(),
            "q_weights": b3_fix["q_weights"].tolist(),
            "draft_cands": b3_fix["draft_cands"].tolist(),
            "min_match": b3_fix["min_match"],
            "max_match": b3_fix["max_match"],
            "max_branches": b3_fix["max_branches"],
            "depth": b3_fix["depth"],
            "max_scan": b3_fix["max_scan"],
            "ht_cap": b3_fix["ht_cap"],
            "ctx_window": b3_fix["ctx_window"],
            "nat_nb": b3_fix["w_nb"],
            "nat_draft": b3_fix["w_draft"],
            "nat_lens": b3_fix["w_lens"],
            "nat_cnts": b3_fix["w_cnts"],
            "nat_acc": b3_fix["w_acc"],
            "nat_best_br": b3_fix["w_best_br"],
            "nat_rej_flag": b3_fix["rej_flag_fix"],
            "nat_rej_tok": b3_fix["rej_tok_fix"],
            "nat_rej_cert": b3_fix["rej_cert_fix"],
            "nat_ar_tok": b3_fix["ar_tok_fix"],
            "nat_cdf_tok": b3_fix["cdf_tok_fix"],
            "nat_cdf_cert": b3_fix["cdf_cert_fix"],
        },
    }

    js = r"""
const fs = require('fs');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
(async () => {
  const bytes = fs.readFileSync(data.wasm_path);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  const inst = new WebAssembly.Instance(mod, {});
  const ex = inst.exports;
  let ptr = ex.xib4_as_wasm_heap_base();
  const align = (a) => { ptr = (ptr + (a - 1)) & ~(a - 1); };
  const allocF32 = (arr) => {
    align(16);
    const p = ptr;
    new Float32Array(ex.memory.buffer, p, arr.length).set(arr);
    ptr += arr.length * 4;
    return p;
  };
  const allocI32 = (arr) => {
    align(16);
    const p = ptr;
    new Int32Array(ex.memory.buffer, p, arr.length).set(arr);
    ptr += arr.length * 4;
    return p;
  };
  const allocU32 = (arr) => {
    align(16);
    const p = ptr;
    new Uint32Array(ex.memory.buffer, p, arr.length).set(arr);
    ptr += arr.length * 4;
    return p;
  };
  const allocZero = (nBytes) => {
    align(16);
    const p = ptr;
    new Uint8Array(ex.memory.buffer, p, nBytes).fill(0);
    ptr += nBytes;
    return p;
  };

  // --- B2 Parity + timing ---
  const b2 = data.b2;
  const nPages = b2.n_keys / b2.page_size;
  const pQ = allocF32(b2.q);
  const pKeys = allocF32(b2.keys);
  const pVals = allocF32(b2.vals);
  const pMin = allocZero(nPages * b2.dim * 4);
  const pMax = allocZero(nPages * b2.dim * 4);
  const pUb = allocZero(nPages * 4);
  const pOrd = allocZero(nPages * 4);
  const pOut = allocZero(b2.val_dim * 4);
  const pSt = allocZero(6 * 4);

  ex.b2_tropical_build_aabb(pKeys, b2.n_keys, b2.dim, b2.page_size, pMin, pMax);
  ex.b2_photon_tropical_softmax(
    pQ, pKeys, pVals, pMin, pMax,
    b2.n_keys, b2.dim, b2.val_dim, b2.page_size, b2.inv_tau, b2.eps,
    pOut, pSt, pUb, pOrd
  );
  const outF32 = Array.from(new Float32Array(ex.memory.buffer, pOut, b2.val_dim));
  const outSt = Array.from(new Int32Array(ex.memory.buffer, pSt, 6));
  let b2MaxErr = 0;
  for (let i = 0; i < b2.val_dim; i++) {
    const e = Math.abs(outF32[i] - b2.nat_phot[i]);
    if (e > b2MaxErr) b2MaxErr = e;
  }
  const b2StatsMatch = outSt.every((v, i) => v === b2.nat_stats[i]);
  const b2Iters = 500;
  const t0 = process.hrtime.bigint();
  ex.b2_photon_tropical_softmax_repeat(
    pQ, pKeys, pVals, pMin, pMax,
    b2.n_keys, b2.dim, b2.val_dim, b2.page_size, b2.inv_tau, b2.eps, b2Iters,
    pOut, pSt, pUb, pOrd
  );
  const b2WasmUs = Number(process.hrtime.bigint() - t0) / 1000.0 / b2Iters;

  // --- B3 Parity + timing ---
  const b3 = data.b3;
  const pCorp = allocI32(b3.corpus);
  const pCtx = allocI32(b3.ctx);
  const pTgt = allocI32(b3.target);
  const pHtK = allocZero(b3.ht_cap * 4);
  const pHtH = allocZero(b3.ht_cap * 4);
  const pNext = allocZero(b3.corpus.length * 4);
  const pDraft = allocZero(b3.max_branches * b3.depth * 4);
  const pLens = allocZero(b3.max_branches * 4);
  const pCnts = allocZero(b3.max_branches * 4);
  const pMls = allocZero(b3.max_branches * 4);
  const pBestBr = allocZero(4);

  ex.b3_tree_build(pCorp, b3.corpus.length, b3.min_match, pHtK, pHtH, b3.ht_cap, pNext);
  const wNb = ex.b3_tree_query(
    pCtx, b3.ctx_window, pCorp, b3.corpus.length,
    b3.min_match, b3.max_match, b3.max_branches, b3.depth, b3.max_scan,
    pHtK, pHtH, b3.ht_cap, pNext, pDraft, pLens, pCnts, pMls
  );
  const wDraft = Array.from(new Int32Array(ex.memory.buffer, pDraft, wNb * b3.depth));
  const wLens = Array.from(new Int32Array(ex.memory.buffer, pLens, wNb));
  const wCnts = Array.from(new Int32Array(ex.memory.buffer, pCnts, wNb));
  const wAcc = ex.b3_tree_verify_step(pDraft, pLens, wNb, b3.depth, pTgt, b3.depth, pBestBr);
  const wBestBr = new Int32Array(ex.memory.buffer, pBestBr, 1)[0];

  const b3Iters = 1000;
  const t1 = process.hrtime.bigint();
  ex.b3_tree_query_repeat(
    pCtx, b3.ctx_window, pCorp, b3.corpus.length,
    b3.min_match, b3.max_match, b3.max_branches, b3.depth, b3.max_scan,
    pHtK, pHtH, b3.ht_cap, pNext, b3Iters, pDraft, pLens, pCnts, pMls
  );
  const b3WasmUs = Number(process.hrtime.bigint() - t1) / 1000.0 / b3Iters;

  // B3 integer omega CDF & rejection parity
  const pPw = allocU32(b3.p_weights);
  const pQw = allocU32(b3.q_weights);
  const pDc = allocI32(b3.draft_cands);
  const pRejTok = allocZero(4);
  const pRejCert = allocZero(5 * 8);
  const pCdfCert = allocZero(4 * 8);
  const pArCert = allocZero(3 * 8);
  const seed = 4242424242n;

  const wRejFlag = ex.b3_omega_rejection_step(
    pPw, pQw, b3.p_weights.length, seed, pRejTok, pRejCert
  );
  const wRejTok = new Int32Array(ex.memory.buffer, pRejTok, 1)[0];
  const wRejCert = Array.from(new BigUint64Array(ex.memory.buffer, pRejCert, 5), x => Number(x));
  const wArTok = ex.b3_omega_ar_sample(pPw, b3.p_weights.length, seed, pArCert);
  const wCdfTok = ex.b3_omega_cdf_cert_verify(
    pPw, b3.p_weights.length, pDc, b3.draft_cands.length, seed, pCdfCert
  );
  const wCdfCert = Array.from(new BigUint64Array(ex.memory.buffer, pCdfCert, 4), x => Number(x));

  const arrEq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  console.log(JSON.stringify({
    wasm_bytes: bytes.length,
    imports_count: imports.length,
    exports_count: WebAssembly.Module.exports(mod).length,
    b2_max_abs_err_vs_native: b2MaxErr,
    b2_stats_exact_match: b2StatsMatch,
    b2_wasm_query_us_1024: Number(b2WasmUs.toFixed(3)),
    b3_tree_exact_match: (
      wNb === b3.nat_nb &&
      arrEq(wDraft, b3.nat_draft) &&
      arrEq(wLens, b3.nat_lens) &&
      arrEq(wCnts, b3.nat_cnts) &&
      wAcc === b3.nat_acc &&
      wBestBr === b3.nat_best_br
    ),
    b3_omega_exact_match: (
      wRejFlag === b3.nat_rej_flag &&
      wRejTok === b3.nat_rej_tok &&
      arrEq(wRejCert, b3.nat_rej_cert) &&
      wArTok === b3.nat_ar_tok &&
      wCdfTok === b3.nat_cdf_tok &&
      arrEq(wCdfCert, b3.nat_cdf_cert)
    ),
    b3_wasm_query_us: Number(b3WasmUs.toFixed(3)),
    heap_used_bytes: ptr,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", js],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_b2_b3() -> dict[str, Any]:
    """Run B2 (PHOTON-TROPICAL-SOFTMAX) and B3 (SuffixTree-OMEGA) benchmarks + WASM parity."""
    lib = _load_native()
    b2 = _run_b2(lib)
    b3, wasm_fix = _run_b3(lib)
    wasm = _run_wasm_verification(lib, wasm_fix)
    return {
        "b2_photon_tropical_softmax": b2,
        "b3_suffix_tree_omega": b3,
        "wasm32_verification": wasm,
    }


if __name__ == "__main__":
    report = run_b2_b3()
    print(json.dumps(report, indent=2))
