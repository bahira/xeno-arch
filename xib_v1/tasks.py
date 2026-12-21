"""Deterministic zero-leakage procedural task generators for all 7 XIB-v1 axes."""
from __future__ import annotations

import ctypes
from typing import Dict, List, Tuple

import numpy as np

from xeno_arch.ecosystem import load_native_lib

SEED = 20261221

# --- Axis 1a: Non-Abelian Symmetric Group S_3 (6 elements) ---
# Elements: 0=e, 1=(12), 2=(23), 3=(13), 4=(123), 5=(132)
_S3_PERMS = [
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
]
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
S3_MUL = np.array(
    [[_S3_IDX[tuple(a[b[k]] for k in range(3))] for b in _S3_PERMS] for a in _S3_PERMS],
    dtype=np.int64,
)


def make_s3_dataset(
    n_train: int = 600,
    n_id: int = 200,
    n_ood: int = 256,
    train_len_range: Tuple[int, int] = (4, 12),
    id_len: int = 10,
    ood_len: int = 64,
    seed: int = SEED,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    seen = set()

    def product(seq: np.ndarray) -> int:
        acc = 0
        for g in seq:
            acc = int(S3_MUL[acc, int(g)])
        return acc

    def prefix_products(seq: np.ndarray) -> np.ndarray:
        out = np.empty(len(seq), dtype=np.int64)
        acc = 0
        for t, g in enumerate(seq):
            acc = int(S3_MUL[acc, int(g)])
            out[t] = acc
        return out

    train_seqs: List[Tuple[np.ndarray, np.ndarray]] = []
    while len(train_seqs) < n_train:
        L = int(rng.integers(train_len_range[0], train_len_range[1] + 1))
        s = rng.integers(0, 6, size=L, dtype=np.int64)
        key = tuple(s.tolist())
        if key in seen:
            continue
        seen.add(key)
        train_seqs.append((s, prefix_products(s)))

    id_x, id_y = [], []
    while len(id_x) < n_id:
        s = rng.integers(0, 6, size=id_len, dtype=np.int64)
        key = tuple(s.tolist())
        if key in seen:
            continue
        seen.add(key)
        id_x.append(s)
        id_y.append(product(s))

    ood_x = rng.integers(0, 6, size=(n_ood, ood_len), dtype=np.int64)
    ood_y = np.array([product(s) for s in ood_x], dtype=np.int64)
    return {
        "train": train_seqs,
        "id_x": np.stack(id_x, axis=0),
        "id_y": np.array(id_y, dtype=np.int64),
        "ood_x": ood_x,
        "ood_y": ood_y,
    }


# --- Axis 1b: Sequence Parity ---
def make_parity_dataset(
    n_train: int = 400,
    n_id: int = 200,
    n_ood: int = 256,
    train_len_range: Tuple[int, int] = (4, 12),
    id_len: int = 10,
    ood_len: int = 64,
    seed: int = SEED + 1,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    seen = set()
    train_seqs: List[Tuple[np.ndarray, np.ndarray]] = []
    while len(train_seqs) < n_train:
        L = int(rng.integers(train_len_range[0], train_len_range[1] + 1))
        s = rng.integers(0, 2, size=L, dtype=np.int64)
        key = tuple(s.tolist())
        if key in seen:
            continue
        seen.add(key)
        train_seqs.append((s, (np.cumsum(s) % 2).astype(np.int64)))

    id_x, id_y = [], []
    while len(id_x) < n_id:
        s = rng.integers(0, 2, size=id_len, dtype=np.int64)
        key = tuple(s.tolist())
        if key in seen:
            continue
        seen.add(key)
        id_x.append(s)
        id_y.append(int(np.sum(s) % 2))

    ood_x = rng.integers(0, 2, size=(n_ood, ood_len), dtype=np.int64)
    ood_y = (np.sum(ood_x, axis=1) % 2).astype(np.int64)
    return {
        "train": train_seqs,
        "id_x": np.stack(id_x, axis=0),
        "id_y": np.array(id_y, dtype=np.int64),
        "ood_x": ood_x,
        "ood_y": ood_y,
    }


# --- Axis 2: AR-Needle KV Retrieval (Clustered + Uniform Adversarial) ---
def make_kv_dataset(
    n_keys: int = 1024,
    dim: int = 32,
    n_clusters: int = 64,
    n_queries: int = 128,
    seed: int = SEED + 2,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    # 2a: Clustered semantic keys grouped by page (real semantic locality)
    centers = rng.normal(0.0, 1.0, (n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    per_cluster = n_keys // n_clusters
    c_keys = np.empty((n_keys, dim), dtype=np.float64)
    for i in range(n_keys):
        cid = min(n_clusters - 1, i // per_cluster)
        v = centers[cid] + 0.08 * rng.normal(0.0, 1.0, dim)
        c_keys[i] = v / np.linalg.norm(v)
    c_vals = rng.normal(0.0, 1.0, (n_keys, dim))
    c_q_ids = rng.integers(0, n_clusters, size=n_queries)
    c_queries = np.stack([centers[cid] + 0.05 * rng.normal(0.0, 1.0, dim) for cid in c_q_ids])
    c_queries /= np.linalg.norm(c_queries, axis=1, keepdims=True)

    # 2b: Uniform adversarial isotropic Gaussian keys (honest worst case for AABB pruning)
    u_keys = rng.normal(0.0, 1.0, (n_keys, dim))
    u_keys /= np.linalg.norm(u_keys, axis=1, keepdims=True)
    u_vals = rng.normal(0.0, 1.0, (n_keys, dim))
    u_queries = rng.normal(0.0, 1.0, (n_queries, dim))
    u_queries /= np.linalg.norm(u_queries, axis=1, keepdims=True)

    return {
        "clustered_keys": c_keys,
        "clustered_vals": c_vals,
        "clustered_queries": c_queries,
        "uniform_keys": u_keys,
        "uniform_vals": u_vals,
        "uniform_queries": u_queries,
    }


# --- Axis 3: WM-SE3 3D Rigid-Body Dynamics (real Vaektor C99 ground truth) ---
def _vaektor_step_np(pose7: np.ndarray, twist6: np.ndarray) -> np.ndarray:
    lib = load_native_lib()
    p = np.ascontiguousarray(pose7, dtype=np.float64)
    tw = np.ascontiguousarray(twist6, dtype=np.float64)
    out = np.empty(7, dtype=np.float64)
    rc = lib.xeno_vaektor_se3_step(
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"Vaektor SE(3) step failed: rc={rc}")
    return out


def _vaektor_exp_np(twist6: np.ndarray) -> np.ndarray:
    lib = load_native_lib()
    tw = np.ascontiguousarray(twist6, dtype=np.float64)
    out = np.empty(7, dtype=np.float64)
    rc = lib.xeno_vaektor_se3_exp(
        tw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"Vaektor SE(3) exp failed: rc={rc}")
    return out


def _vaektor_compose_np(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    lib = load_native_lib()
    a = np.ascontiguousarray(p1, dtype=np.float64)
    b = np.ascontiguousarray(p2, dtype=np.float64)
    out = np.empty(7, dtype=np.float64)
    rc = lib.xeno_vaektor_se3_compose(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"Vaektor SE(3) compose failed: rc={rc}")
    return out


def make_se3_dataset(
    n_train: int = 240,
    n_test: int = 64,
    horizon: int = 30,
    seed: int = SEED + 3,
) -> Dict[str, np.ndarray]:
    """Generate rigid-body SE(3) rollouts driven by constant-body-twist impulses."""
    rng = np.random.default_rng(seed)

    # Training: single-step transitions from near-identity poses
    tr_in = np.empty((n_train, 13), dtype=np.float64)  # [pose7, twist6]
    tr_out = np.empty((n_train, 7), dtype=np.float64)
    for i in range(n_train):
        p0_tw = rng.normal(0.0, 0.25, 6)
        p0 = _vaektor_exp_np(p0_tw)
        tw = rng.normal(0.0, 0.2, 6)
        p1 = _vaektor_step_np(p0, tw)
        tr_in[i, :7] = p0
        tr_in[i, 7:] = tw
        tr_out[i] = p1

    # Test: 30-step rollouts starting from UNSEEN large SO(3) rotated frames
    te_p0 = np.empty((n_test, 7), dtype=np.float64)
    te_twists = np.empty((n_test, horizon, 6), dtype=np.float64)
    te_gt = np.empty((n_test, horizon, 7), dtype=np.float64)
    for i in range(n_test):
        rot_init = rng.uniform(-np.pi * 0.85, np.pi * 0.85, 3)
        trans_init = rng.normal(0.0, 1.5, 3)
        p = _vaektor_exp_np(np.concatenate([trans_init, rot_init]))
        te_p0[i] = p
        for t in range(horizon):
            tw = rng.normal(0.0, 0.18, 6)
            p = _vaektor_step_np(p, tw)
            te_twists[i, t] = tw
            te_gt[i, t] = p

    return {
        "train_in": tr_in,
        "train_out": tr_out,
        "test_p0": te_p0,
        "test_twists": te_twists,
        "test_gt": te_gt,
    }


# --- Axis 4: LOG-Synth Symbolic Circuit Induction (strict 50/50 split) ---
def make_log_synth_dataset(seed: int = SEED + 4) -> Dict[str, np.ndarray]:
    """6-bit Boolean truth table (64 rows), strict 32-train / 32-unseen-test split.

    Outputs (2 bits):
      y0 = maj(x0, x1, x2)        (imm8 = 0xE8)
      y1 = xor3(x3, x4, x5)       (imm8 = 0x96)
    """
    all_x = np.array([[(row >> b) & 1 for b in range(6)] for row in range(64)], dtype=np.uint8)
    y0 = ((all_x[:, 0] + all_x[:, 1] + all_x[:, 2]) >= 2).astype(np.uint8)
    y1 = (all_x[:, 3] ^ all_x[:, 4] ^ all_x[:, 5]).astype(np.uint8)
    all_y = np.stack([y0, y1], axis=1)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(64)
    tr_idx, te_idx = perm[:32], perm[32:]
    return {
        "train_x": all_x[tr_idx],
        "train_y": all_y[tr_idx],
        "test_x": all_x[te_idx],
        "test_y": all_y[te_idx],
    }


# --- Axis 5: PLAN-Omega Deceptive Multi-Step System-2 Planning ---
def make_planning_envs(
    n_envs: int = 64,
    n_cands: int = 256,
    horizon: int = 12,
    seed: int = SEED + 5,
) -> List[Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    envs = []
    for _ in range(n_envs):
        # Most candidates get decent early rewards with tighter future envelopes;
        # a small subset hides high late rewards inside wider envelopes (deceptive early signal).
        lo = rng.uniform(-0.2, 0.4, (n_cands, horizon))
        hi = lo + rng.uniform(0.15, 0.65, (n_cands, horizon))
        # Inject 4 elite trajectories with truthful higher late-horizon bounds
        elite = rng.choice(n_cands, size=4, replace=False)
        for ei in elite:
            lo[ei, horizon // 2 :] += 0.9
            hi[ei, horizon // 2 :] += 1.2
        rewards = rng.uniform(lo, hi)
        envs.append({"rewards": rewards, "lo": lo, "hi": hi})
    return envs


# --- Axis 6: CERT-Bound OOD Detection & Bernstein Containment ---
def make_cert_dataset(
    n_train: int = 160,
    n_id: int = 256,
    n_ood: int = 256,
    seed: int = SEED + 6,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def target_fn(x: np.ndarray) -> np.ndarray:
        return np.sin(1.7 * x) + 0.35 * np.cos(3.1 * x)

    x_tr = np.linspace(-1.5, 1.5, n_train)
    y_tr = target_fn(x_tr)
    x_id = rng.uniform(-1.5, 1.5, n_id)
    y_id = target_fn(x_id)
    half = n_ood // 2
    x_ood = np.concatenate([rng.uniform(-4.0, -2.0, half), rng.uniform(2.0, 4.0, n_ood - half)])
    y_ood = target_fn(x_ood)
    return {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_id": x_id,
        "y_id": y_id,
        "x_ood": x_ood,
        "y_ood": y_ood,
    }
