"""SYN-2 & SYN-5: PHOTON-OMEGA 256K Dual AABB∩Ball BVH + PLATO-PHOTON Zero-Rebuild Telepathy.

Connects:
- native/libxeno_synergies.so (xeno-photon CODEX-V5 dual AABB∩Ball SuperPage AVX-512F)
- bahira/brainlab/plato_adjoint.py (truncated-SVD Procrustes adjoint bridge + 4 controls)
"""
from __future__ import annotations

import ctypes
from typing import Any, Dict, List, Tuple

import numpy as np

from .ecosystem import ARCH_ROOT

SYN_SO = ARCH_ROOT / "native" / "libxeno_synergies.so"
_SYN_LIB = None


def load_synergies_lib() -> ctypes.CDLL:
    global _SYN_LIB
    if _SYN_LIB is not None:
        return _SYN_LIB
    if not SYN_SO.exists():
        raise FileNotFoundError(f"Missing {SYN_SO}; run bash build_vtrain.sh")
    lib = ctypes.CDLL(str(SYN_SO))
    f_p = ctypes.POINTER(ctypes.c_float)
    d_p = ctypes.POINTER(ctypes.c_double)
    i_p = ctypes.POINTER(ctypes.c_int32)

    lib.photon_build_index.argtypes = [f_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f_p, f_p, f_p, f_p]
    lib.photon_build_index.restype = None

    lib.photon_topk_search.argtypes = [
        f_p, f_p, f_p, f_p, f_p, f_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i_p, d_p,
    ]
    lib.photon_topk_search.restype = None

    lib.photon_certified_softmax.argtypes = [
        f_p, f_p, f_p, f_p, f_p, f_p, f_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        f_p, d_p,
    ]
    lib.photon_certified_softmax.restype = None
    _SYN_LIB = lib
    return lib


class PhotonOmegaIndex:
    """AVX-512F Dual AABB∩Ball SuperPage index supporting T = 16K..262K+ tokens."""

    def __init__(self, keys: np.ndarray, values: np.ndarray | None = None, page_size: int = 64):
        self.lib = load_synergies_lib()
        self.keys = np.ascontiguousarray(keys, dtype=np.float32)
        self.n_keys, self.dim = self.keys.shape
        self.values = None if values is None else np.ascontiguousarray(values, dtype=np.float32)
        self.page_size = int(page_size)
        self.n_pages = (self.n_keys + self.page_size - 1) // self.page_size

        self.p_min = np.empty((self.n_pages, self.dim), dtype=np.float32)
        self.p_max = np.empty((self.n_pages, self.dim), dtype=np.float32)
        self.p_mu = np.empty((self.n_pages, self.dim), dtype=np.float32)
        self.p_rad = np.empty(self.n_pages, dtype=np.float32)

        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.photon_build_index(
            self.keys.ctypes.data_as(fp), self.n_keys, self.dim, self.page_size,
            self.p_min.ctypes.data_as(fp), self.p_max.ctypes.data_as(fp),
            self.p_mu.ctypes.data_as(fp), self.p_rad.ctypes.data_as(fp),
        )

    def topk(self, query: np.ndarray, k: int = 1, mode: int = 2) -> Tuple[np.ndarray, Dict[str, float]]:
        q = np.ascontiguousarray(query, dtype=np.float32)
        out_idx = np.zeros(k, dtype=np.int32)
        stats = np.zeros(4, dtype=np.float64)
        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.photon_topk_search(
            q.ctypes.data_as(fp), self.keys.ctypes.data_as(fp),
            self.p_min.ctypes.data_as(fp), self.p_max.ctypes.data_as(fp),
            self.p_mu.ctypes.data_as(fp), self.p_rad.ctypes.data_as(fp),
            self.n_keys, self.dim, self.page_size, k, mode,
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_idx, {
            "evals_used": int(stats[0]),
            "pages_pruned": int(stats[1]),
            "bound_violations": int(stats[2]),
            "elapsed_us": float(stats[3]),
            "pages_pruned_pct": 100.0 * float(stats[1]) / max(1, self.n_pages),
        }

    def certified_softmax(
        self, query: np.ndarray, temperature: float = 0.07, eps: float = 1e-3, mode: int = 2
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        assert self.values is not None
        q = np.ascontiguousarray(query, dtype=np.float32)
        out_ctx = np.zeros(self.dim, dtype=np.float32)
        stats = np.zeros(4, dtype=np.float64)
        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.photon_certified_softmax(
            q.ctypes.data_as(fp), self.keys.ctypes.data_as(fp), self.values.ctypes.data_as(fp),
            self.p_min.ctypes.data_as(fp), self.p_max.ctypes.data_as(fp),
            self.p_mu.ctypes.data_as(fp), self.p_rad.ctypes.data_as(fp),
            self.n_keys, self.dim, self.page_size,
            float(temperature), float(eps), mode,
            out_ctx.ctypes.data_as(fp),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_ctx, {
            "evals_used": int(stats[0]),
            "pages_pruned": int(stats[1]),
            "bound_violations": int(stats[2]),
            "elapsed_us": float(stats[3]),
            "pages_pruned_pct": 100.0 * float(stats[1]) / max(1, self.n_pages),
        }


def run_plato_photon_telepathy(
    n_keys: int = 16384, dim: int = 64, n_anchors: int = 400, n_queries: int = 64, seed: int = 2026
) -> Dict[str, Any]:
    """SYN-5: Cross-architecture zero-rebuild retrieval using Plato's Key adjoint R^T.

    Includes all 4 brainlab controls:
      1. Adjoint (s R^T Q_B)      -- exact mathematical identity <Q_B, s R K_A> = <s R^T Q_B, K_A>
      2. Naive Forward (s R Q_B)  -- common wrong direction control
      3. Identity (Q_B unchanged) -- no bridge control
      4. Random Orthogonal        -- scrambled basis control
    """
    rng = np.random.default_rng(seed)
    n_clusters = n_keys // 64
    centers = rng.normal(0.0, 1.0, (n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Tight semantic clusters so PHOTON-OMEGA Dual BVH prunes > 99%
    keys_A = np.empty((n_keys, dim), dtype=np.float32)
    for p in range(n_clusters):
        pts = centers[p][None, :] + 0.03 * rng.normal(0.0, 1.0, (64, dim)).astype(np.float32)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        keys_A[p * 64 : (p + 1) * 64] = pts

    # Hidden orthogonal rotation + scale separating Receiver Model B from Donor Model A
    G = rng.normal(0.0, 1.0, (dim, dim))
    Q_true, _ = np.linalg.qr(G)
    s_true = 1.35

    # Anchor pairs (A, B) for truncated-SVD Plato's Key fit (exact brainlab/plato_adjoint.py formula)
    anchors_A = rng.normal(0.0, 1.0, (n_anchors, dim))
    anchors_B = s_true * (anchors_A @ Q_true.T) + 0.01 * rng.normal(0.0, 1.0, (n_anchors, dim))
    C = anchors_A.T @ anchors_B
    U, S, Vt = np.linalg.svd(C)
    R = Vt.T @ U.T
    s_hat = float(S.sum() / max((anchors_A * anchors_A).sum(), 1e-30))

    # Build Donor A's PHOTON-OMEGA index ONCE (zero rebuild across all queries & controls!)
    idx_A = PhotonOmegaIndex(keys_A, page_size=64)

    # Random orthogonal control
    Q_rand, _ = np.linalg.qr(rng.normal(0.0, 1.0, (dim, dim)))

    q_ids = rng.integers(0, n_keys, size=n_queries)
    q_A = keys_A[q_ids].astype(np.float64) + 0.005 * rng.normal(0.0, 1.0, (n_queries, dim))
    q_B = s_true * (q_A @ Q_true.T)

    # Ground truth on Donor A
    gt_idx = [int(idx_A.topk(q_A[i], k=1, mode=0)[0][0]) for i in range(n_queries)]

    controls = {
        "adjoint_RT": lambda qb: (1.0 / s_hat) * (qb @ R),     # (R^T qb) row-vec = qb @ R
        "naive_forward_R": lambda qb: (1.0 / s_hat) * (qb @ R.T),
        "identity": lambda qb: qb,
        "random_ortho": lambda qb: (1.0 / s_hat) * (qb @ Q_rand),
    }

    # Verify exact row-vector convention: B = s * A @ Q_true^T => R ~ Q_true
    # So <qb, s R ka> = <qb @ R, s ka>, hence query mapped into A is qb @ R / s_hat!
    out: Dict[str, Any] = {
        "n_donor_keys": n_keys,
        "dim": dim,
        "n_anchors": n_anchors,
        "n_queries": n_queries,
        "index_rebuilds": 0,
        "controls": {},
    }
    for name, fn in controls.items():
        hits = 0
        pruned_pcts = []
        violations = 0
        for i in range(n_queries):
            qm = fn(q_B[i]).astype(np.float32)
            tk, st = idx_A.topk(qm, k=1, mode=2)
            if int(tk[0]) == gt_idx[i]:
                hits += 1
            pruned_pcts.append(st["pages_pruned_pct"])
            violations += st["bound_violations"]
        out["controls"][name] = {
            "top1_recall_pct": round(100.0 * hits / n_queries, 2),
            "avg_pages_pruned_pct": round(float(np.mean(pruned_pcts)), 2),
            "bound_violations": int(violations),
        }
    return out
