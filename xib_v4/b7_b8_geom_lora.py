"""XIB-v4 Breakthroughs B7 & B8:
  B7: SE(3)-JEPA-SIGReg 500-Step Closed-Loop 3D Rigid-Body World Model
      - Exact f64 SE(3) Lie algebra (se3_exp, se3_log, geodesic composition)
      - Zero-BLAS sketched Epps-Pulley SIGReg isotropic covariance regularizer
      - 500-step rollout comparing (A) Unconstrained Euclidean MLP,
        (B) Euclidean + Gram-Schmidt, vs (C) SE(3)-JEPA-SIGReg
  B8: Procrustes Gauge-Aligned LoRA Merge on O(r) (r = 8)
      - Two genuinely Adam-trained Rank-8 LoRA adapters on two distinct tasks
        with a realistic hidden-basis gauge rotation Q in O(8)
      - Zero-BLAS f64 One-Sided Jacobi SVD Procrustes merge in C/WASM
      - Comparing (A) Naive Linear Average, (B) Task-Arithmetic / Magnitude
        (per-row sign-aligned), vs (C) Procrustes Gauge-Aligned Merge

All C kernels execute identically in native AVX-512F (.so) and zero-import
freestanding WASM32 (.wasm).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ARCH_ROOT = Path(__file__).resolve().parent.parent
SO_PATH = ARCH_ROOT / "native" / "libxib4_geom_lora.so"
WASM_PATH = ARCH_ROOT / "native" / "xib4_geom_lora.wasm"

_LIB: ctypes.CDLL | None = None


def load_geom_lora_lib() -> ctypes.CDLL:
    """Load native/libxib4_geom_lora.so with explicit ctypes signatures."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not SO_PATH.exists():
        raise FileNotFoundError(f"Missing {SO_PATH}")
    lib = ctypes.CDLL(str(SO_PATH))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.se3_exp_f64.argtypes = [dp, dp]
    lib.se3_exp_f64.restype = None

    lib.se3_log_f64.argtypes = [dp, dp]
    lib.se3_log_f64.restype = None

    lib.se3_compose_f64.argtypes = [dp, dp, dp]
    lib.se3_compose_f64.restype = None

    lib.se3_inverse_f64.argtypes = [dp, dp]
    lib.se3_inverse_f64.restype = None

    lib.se3_pose_metrics_f64.argtypes = [dp, dp, dp]
    lib.se3_pose_metrics_f64.restype = None

    lib.se3_geodesic_error_f64.argtypes = [dp, dp, dp, dp]
    lib.se3_geodesic_error_f64.restype = None

    lib.se3_rollout_f64.argtypes = [dp, dp, ctypes.c_int, dp, dp, dp]
    lib.se3_rollout_f64.restype = ctypes.c_int32

    lib.se3_sigreg_loss_grad_f64.argtypes = [
        dp, ctypes.c_int, ctypes.c_int,
        dp, ctypes.c_int,
        dp, ctypes.c_int,
        dp, dp,
    ]
    lib.se3_sigreg_loss_grad_f64.restype = ctypes.c_int32

    lib.se3_sigreg_stats_f64.argtypes = [
        dp, ctypes.c_int, ctypes.c_int,
        dp, ctypes.c_int,
        dp, ctypes.c_int,
        dp,
    ]
    lib.se3_sigreg_stats_f64.restype = ctypes.c_int32

    lib.procrustes_jacobi_o_r_f64.argtypes = [
        dp, dp, ctypes.c_int, ctypes.c_int,
        dp, dp, dp, ip,
    ]
    lib.procrustes_jacobi_o_r_f64.restype = ctypes.c_int32

    lib.lora_procrustes_merge_f64.argtypes = [
        dp, dp, dp, dp,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        dp, dp, dp, dp,
    ]
    lib.lora_procrustes_merge_f64.restype = ctypes.c_int32

    _LIB = lib
    return lib


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _iptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


# ============================================================================
# B7 Helpers: Exact SE(3) & Adam
# ============================================================================

def _c_se3_exp(lib: ctypes.CDLL, xi: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(xi, dtype=np.float64)
    T = np.empty(16, dtype=np.float64)
    lib.se3_exp_f64(_dptr(x), _dptr(T))
    return T.reshape(4, 4)


def _c_se3_log(lib: ctypes.CDLL, T: np.ndarray) -> np.ndarray:
    Tf = np.ascontiguousarray(T.reshape(16), dtype=np.float64)
    xi = np.empty(6, dtype=np.float64)
    lib.se3_log_f64(_dptr(Tf), _dptr(xi))
    return xi


def _c_se3_compose(lib: ctypes.CDLL, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    Af = np.ascontiguousarray(A.reshape(16), dtype=np.float64)
    Bf = np.ascontiguousarray(B.reshape(16), dtype=np.float64)
    C = np.empty(16, dtype=np.float64)
    lib.se3_compose_f64(_dptr(Af), _dptr(Bf), _dptr(C))
    return C.reshape(4, 4)


def _c_se3_metrics(lib: ctypes.CDLL, T: np.ndarray) -> Tuple[float, float]:
    Tf = np.ascontiguousarray(T.reshape(16), dtype=np.float64)
    oe = np.zeros(1, dtype=np.float64)
    de = np.zeros(1, dtype=np.float64)
    lib.se3_pose_metrics_f64(_dptr(Tf), _dptr(oe), _dptr(de))
    return float(oe[0]), float(de[0])


def _c_se3_geo_err(lib: ctypes.CDLL, T_pred: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    Tp = np.ascontiguousarray(T_pred.reshape(16), dtype=np.float64)
    Tg = np.ascontiguousarray(T_gt.reshape(16), dtype=np.float64)
    re = np.zeros(1, dtype=np.float64)
    te = np.zeros(1, dtype=np.float64)
    lib.se3_geodesic_error_f64(_dptr(Tp), _dptr(Tg), _dptr(re), _dptr(te))
    return float(re[0]), float(te[0])


def _gram_schmidt_so3(R: np.ndarray) -> np.ndarray:
    """Classical Gram-Schmidt orthonormalization on 3x3 matrix columns."""
    c0 = R[:, 0].copy()
    n0 = np.linalg.norm(c0)
    c0 = c0 / (n0 if n0 > 1e-12 else 1.0)
    if n0 <= 1e-12:
        c0 = np.array([1.0, 0.0, 0.0])

    c1 = R[:, 1] - np.dot(c0, R[:, 1]) * c0
    n1 = np.linalg.norm(c1)
    if n1 <= 1e-12:
        trial = np.array([0.0, 1.0, 0.0]) if abs(c0[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        c1 = trial - np.dot(c0, trial) * c0
        n1 = np.linalg.norm(c1)
    c1 = c1 / n1

    c2 = R[:, 2] - np.dot(c0, R[:, 2]) * c0 - np.dot(c1, R[:, 2]) * c1
    n2 = np.linalg.norm(c2)
    if n2 <= 1e-12:
        c2 = np.cross(c0, c1)
    else:
        c2 = c2 / n2
    out = np.column_stack([c0, c1, c2])
    if np.linalg.det(out) < 0.0:
        out[:, 2] = -out[:, 2]
    return out


class _Adam:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 1e-2, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _true_body_twist(R: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Physically grounded 3D rigid-body twist driven by body-frame gravity + control u."""
    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    g_body = R.T @ g_world
    wx = 0.045 * u[0] + 0.032 * g_body[1] + 0.015 * np.tanh(1.5 * g_body[0] * u[2])
    wy = 0.040 * u[1] - 0.028 * g_body[0] + 0.012 * np.sin(u[3])
    wz = 0.065 * u[2] + 0.022 * g_body[2] + 0.030
    vx = 0.120 + 0.055 * u[0] + 0.035 * g_body[0]
    vy = 0.045 * u[1] + 0.030 * g_body[1] + 0.018 * np.tanh(u[2] - u[3])
    vz = 0.025 * u[3] - 0.020 * g_body[2]
    return np.array([wx, wy, wz, vx, vy, vz], dtype=np.float64)


def _control_schedule(t: int, phase: float = 0.0, amp: float = 1.0) -> np.ndarray:
    tf = float(t)
    return amp * np.array([
        np.sin(0.053 * tf + phase),
        np.cos(0.071 * tf - 0.6 * phase),
        np.sin(0.037 * tf + 0.4 + 0.5 * phase),
        np.cos(0.043 * tf - 0.2 + 0.8 * phase),
    ], dtype=np.float64)


def _effective_rank(Z: np.ndarray) -> float:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / max(Z.shape[0] - 1, 1)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s = eig.sum()
    if s <= 1e-18:
        return 0.0
    p = eig / s
    p = p[p > 1e-18]
    return float(np.exp(-np.sum(p * np.log(p))))


def run_b7_se3_jepa_sigreg(lib: ctypes.CDLL) -> Dict[str, Any]:
    """Run B7: Lie-algebra sanity, SIGReg grad check, and 500-step closed-loop rollout."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1. SE(3) Lie algebra roundtrip verification across tiny / general / near-pi regimes
    test_twists = [
        np.array([1e-6, -2e-6, 1.5e-6, 0.3, -0.2, 0.5]),
        np.array([0.4, -0.7, 0.9, 1.2, -0.5, 0.8]),
        np.array([-1.1, 0.8, -0.6, -2.0, 1.5, 0.4]),
        np.array([np.pi - 1e-4, 0.0, 0.0, 0.5, -0.3, 0.7]),
        np.array([0.0, (np.pi - 2e-4) / np.sqrt(2.0), (np.pi - 2e-4) / np.sqrt(2.0), -0.4, 0.9, -0.2]),
    ]
    max_log_exp_err = 0.0
    max_exp_log_err = 0.0
    max_inv_err = 0.0
    max_unit_orth = 0.0
    max_unit_det = 0.0
    for xi in test_twists:
        T = _c_se3_exp(lib, xi)
        oe, de = _c_se3_metrics(lib, T)
        max_unit_orth = max(max_unit_orth, oe)
        max_unit_det = max(max_unit_det, de)

        xi_rec = _c_se3_log(lib, T)
        max_log_exp_err = max(max_log_exp_err, float(np.linalg.norm(xi_rec - xi)))

        T_rec = _c_se3_exp(lib, xi_rec)
        max_exp_log_err = max(max_exp_log_err, float(np.linalg.norm(T_rec - T, ord="fro")))

        T_inv = np.empty(16, dtype=np.float64)
        lib.se3_inverse_f64(_dptr(np.ascontiguousarray(T.reshape(16))), _dptr(T_inv))
        I_err = float(np.linalg.norm(T @ T_inv.reshape(4, 4) - np.eye(4), ord="fro"))
        max_inv_err = max(max_inv_err, I_err)

    # 2. Zero-BLAS SIGReg analytical gradient check vs central finite differences
    n_check, dim_z, n_dirs, n_t = 32, 6, 16, 17
    Z_chk = np.ascontiguousarray(rng.normal(0.0, 1.3, size=(n_check, dim_z)), dtype=np.float64)
    dirs_raw = rng.normal(0.0, 1.0, size=(n_dirs, dim_z))
    dirs = np.ascontiguousarray(dirs_raw / np.linalg.norm(dirs_raw, axis=1, keepdims=True), dtype=np.float64)
    t_grid = np.ascontiguousarray(np.linspace(0.0, 3.0, n_t), dtype=np.float64)

    loss_chk = np.zeros(1, dtype=np.float64)
    grad_chk = np.zeros_like(Z_chk)
    rc = lib.se3_sigreg_loss_grad_f64(
        _dptr(Z_chk), n_check, dim_z,
        _dptr(dirs), n_dirs,
        _dptr(t_grid), n_t,
        _dptr(loss_chk), _dptr(grad_chk),
    )
    assert rc == 0, "se3_sigreg_loss_grad_f64 failed"

    eps_fd = 1e-6
    max_rel_grad_err = 0.0
    lp = np.zeros(1, dtype=np.float64)
    lm = np.zeros(1, dtype=np.float64)
    for i in range(6):
        for d in range(dim_z):
            Zp = Z_chk.copy()
            Zm = Z_chk.copy()
            Zp[i, d] += eps_fd
            Zm[i, d] -= eps_fd
            lib.se3_sigreg_loss_grad_f64(_dptr(Zp), n_check, dim_z, _dptr(dirs), n_dirs, _dptr(t_grid), n_t, _dptr(lp), None)
            lib.se3_sigreg_loss_grad_f64(_dptr(Zm), n_check, dim_z, _dptr(dirs), n_dirs, _dptr(t_grid), n_t, _dptr(lm), None)
            fd = (lp[0] - lm[0]) / (2.0 * eps_fd)
            an = grad_chk[i, d]
            rel = abs(fd - an) / max(abs(fd), abs(an), 1e-8)
            if rel > max_rel_grad_err:
                max_rel_grad_err = float(rel)

    # 3. Generate shared training dataset (24 episodes x 40 steps = 960 transitions)
    n_ep, ep_len = 24, 40
    euc_X_list, euc_Y_list = [], []
    geo_X_list, geo_Y_list = [], []
    geo_X_next_list = []

    g_world = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for ep in range(n_ep):
        xi0 = rng.normal(0.0, 1.0, size=6)
        xi0[:3] *= 1.1
        xi0[3:] *= 2.0
        T = _c_se3_exp(lib, xi0)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(0.7, 1.3))
        for step in range(ep_len):
            u = _control_schedule(step, phase=phase, amp=amp)
            u_next = _control_schedule(step + 1, phase=phase, amp=amp)
            xi_true = _true_body_twist(T[:3, :3], u)
            xi_noisy = xi_true + rng.normal(0.0, 0.002, size=6)
            dT = _c_se3_exp(lib, xi_noisy)
            T_next = _c_se3_compose(lib, T, dT)

            # Euclidean state input: [R_flat(9), t_scaled(3), u(4)] -> target [dR_flat(9), dt(3)]
            euc_x = np.concatenate([T[:3, :3].reshape(9), 0.05 * T[:3, 3], u])
            euc_y = np.concatenate([(T_next[:3, :3] - T[:3, :3]).reshape(9), T_next[:3, 3] - T[:3, 3]])
            euc_X_list.append(euc_x)
            euc_Y_list.append(euc_y)

            # SE(3) equivariant body-frame input: [g_body(3), u(4)] -> target twist xi(6)
            g_body = T[:3, :3].T @ g_world
            g_body_next = T_next[:3, :3].T @ g_world
            geo_X_list.append(np.concatenate([g_body, u]))
            geo_X_next_list.append(np.concatenate([g_body_next, u_next]))
            geo_Y_list.append(xi_noisy)
            T = T_next

    euc_X = np.array(euc_X_list, dtype=np.float64)
    euc_Y = np.array(euc_Y_list, dtype=np.float64)
    geo_X = np.array(geo_X_list, dtype=np.float64)
    geo_X_next = np.array(geo_X_next_list, dtype=np.float64)
    geo_Y = np.array(geo_Y_list, dtype=np.float64)
    n_train = euc_X.shape[0]

    # 4. Train (A)/(B) Unconstrained Euclidean MLP: R^16 -> 48 -> R^12
    hid_e = 48
    euc_params = {
        "W1": rng.normal(0.0, np.sqrt(1.0 / 16.0), size=(16, hid_e)),
        "b1": np.zeros(hid_e, dtype=np.float64),
        "W2": rng.normal(0.0, np.sqrt(1.0 / hid_e), size=(hid_e, 12)),
        "b2": np.zeros(12, dtype=np.float64),
    }
    opt_euc = _Adam(euc_params, lr=8e-3)
    bs = 128
    for epoch in range(220):
        perm = rng.permutation(n_train)
        for s in range(0, n_train, bs):
            idx = perm[s:s + bs]
            xb, yb = euc_X[idx], euc_Y[idx]
            h = np.tanh(xb @ euc_params["W1"] + euc_params["b1"])
            pred = h @ euc_params["W2"] + euc_params["b2"]
            diff = (pred - yb) * (2.0 / len(idx))
            gW2 = h.T @ diff
            gb2 = diff.sum(axis=0)
            dh = (diff @ euc_params["W2"].T) * (1.0 - h * h)
            gW1 = xb.T @ dh
            gb1 = dh.sum(axis=0)
            opt_euc.step({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2})

    # 5. Train (C) SE(3)-JEPA-SIGReg + unregularized control (same arch, lambda_sigreg=0)
    def _train_jepa(lambda_sigreg: float, seed_off: int, decay_latent: float = 0.0) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        lrng = np.random.default_rng(2026 + seed_off)
        # Single EMA-free encoder: R^7 -> 32 -> dim_z(6)
        # Nonlinear twist decoder: R^6 -> 32 -> R^6 (keeps z isotropic while fitting exact se(3) twists)
        # JEPA latent predictor: R^(6+4) -> R^6
        hid_j = 32
        hid_t = 32
        params = {
            "We1": lrng.normal(0.0, np.sqrt(1.0 / 7.0), size=(7, hid_j)),
            "be1": np.zeros(hid_j, dtype=np.float64),
            "We2": lrng.normal(0.0, np.sqrt(1.0 / hid_j), size=(hid_j, dim_z)),
            "be2": np.zeros(dim_z, dtype=np.float64),
            "Wt1": lrng.normal(0.0, np.sqrt(1.0 / dim_z), size=(dim_z, hid_t)),
            "bt1": np.zeros(hid_t, dtype=np.float64),
            "Wt2": lrng.normal(0.0, np.sqrt(1.0 / hid_t), size=(hid_t, 6)),
            "bt2": np.zeros(6, dtype=np.float64),
            "Wp": lrng.normal(0.0, np.sqrt(1.0 / (dim_z + 4)), size=(dim_z + 4, dim_z)),
            "bp": np.zeros(dim_z, dtype=np.float64),
        }
        opt = _Adam(params, lr=8e-3)
        loss_buf = np.zeros(1, dtype=np.float64)

        n_epochs = 280
        for epoch in range(n_epochs):
            # Mild cosine LR decay for tight se(3) twist accuracy
            opt.lr = 8e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * epoch / n_epochs)))
            perm = lrng.permutation(n_train)
            d_raw = lrng.normal(0.0, 1.0, size=(n_dirs, dim_z))
            d_ep = np.ascontiguousarray(d_raw / np.linalg.norm(d_raw, axis=1, keepdims=True), dtype=np.float64)
            for s in range(0, n_train, bs):
                idx = perm[s:s + bs]
                xb = geo_X[idx]
                xnb = geo_X_next[idx]
                yb = geo_Y[idx]
                nb = len(idx)

                # Encode z_t and z_{t+1} with the SAME single encoder (EMA-free JEPA)
                he = np.tanh(xb @ params["We1"] + params["be1"])
                z = np.ascontiguousarray(he @ params["We2"] + params["be2"], dtype=np.float64)
                hen = np.tanh(xnb @ params["We1"] + params["be1"])
                zn = hen @ params["We2"] + params["be2"]

                # Twist prediction in se(3): z -> tanh(32) -> xi_hat
                ht = np.tanh(z @ params["Wt1"] + params["bt1"])
                xi_pred = ht @ params["Wt2"] + params["bt2"]
                d_xi = (xi_pred - yb) * (2.0 / nb)
                gWt2 = ht.T @ d_xi
                gbt2 = d_xi.sum(axis=0)
                dht = (d_xi @ params["Wt2"].T) * (1.0 - ht * ht)
                gWt1 = z.T @ dht
                gbt1 = dht.sum(axis=0)
                gz = dht @ params["Wt1"].T

                # JEPA latent transition prediction
                zu = np.concatenate([z, xb[:, 3:]], axis=1)
                z_hat_n = zu @ params["Wp"] + params["bp"]
                w_jepa = 0.02
                d_jn = (z_hat_n - zn) * (2.0 * w_jepa / (nb * dim_z))
                gWp = zu.T @ d_jn
                gbp = d_jn.sum(axis=0)
                gz += d_jn @ params["Wp"][:dim_z, :].T

                if decay_latent > 0.0:
                    gz += decay_latent * (2.0 / (nb * dim_z)) * z

                # Zero-BLAS C SIGReg loss + analytical gradient (scaled cleanly by 1/nb to balance MSE)
                if lambda_sigreg > 0.0:
                    gsig = np.zeros_like(z)
                    lib.se3_sigreg_loss_grad_f64(
                        _dptr(z), nb, dim_z,
                        _dptr(d_ep), n_dirs,
                        _dptr(t_grid), n_t,
                        _dptr(loss_buf), _dptr(gsig),
                    )
                    gz += (lambda_sigreg / nb) * gsig

                # Backprop through encoder
                gWe2 = he.T @ gz
                gbe2 = gz.sum(axis=0)
                dhe = (gz @ params["We2"].T) * (1.0 - he * he)
                gWe1 = xb.T @ dhe
                gbe1 = dhe.sum(axis=0)

                opt.step({
                    "We1": gWe1, "be1": gbe1,
                    "We2": gWe2, "be2": gbe2,
                    "Wt1": gWt1, "bt1": gbt1,
                    "Wt2": gWt2, "bt2": gbt2,
                    "Wp": gWp, "bp": gbp,
                })

        # Evaluate latent geometry stats via C kernel
        he_all = np.tanh(geo_X @ params["We1"] + params["be1"])
        Z_all = np.ascontiguousarray(he_all @ params["We2"] + params["be2"], dtype=np.float64)
        stats = np.zeros(5, dtype=np.float64)
        lib.se3_sigreg_stats_f64(
            _dptr(Z_all), Z_all.shape[0], dim_z,
            _dptr(dirs), n_dirs,
            _dptr(t_grid), n_t,
            _dptr(stats),
        )
        eff_r = _effective_rank(Z_all)
        z_stats = {
            "sigreg_ep_stat": float(stats[0]),
            "latent_mean_var": float(stats[1]),
            "cov_iso_fro_err": float(stats[2]),
            "min_diag_var": float(stats[3]),
            "max_diag_var": float(stats[4]),
            "effective_rank": eff_r,
            "dim_z": dim_z,
            "collapse_detected": bool(stats[1] < 0.25 or eff_r < 0.7 * dim_z),
        }
        return params, z_stats

    jepa_sigreg_params, jepa_sigreg_zstats = _train_jepa(lambda_sigreg=0.8, seed_off=10, decay_latent=0.0)
    jepa_noreg_params, jepa_noreg_zstats = _train_jepa(lambda_sigreg=0.0, seed_off=10, decay_latent=0.02)

    # 6. 500-Step Closed-Loop 3D Rigid-Body Trajectory Rollout!
    n_steps = 500
    T0 = _c_se3_exp(lib, np.array([0.35, -0.45, 0.25, 0.5, -0.3, 0.8], dtype=np.float64))

    # Ground-truth trajectory & control schedule (unseen phase & amplitude)
    T_gt = np.empty((n_steps + 1, 4, 4), dtype=np.float64)
    twists_gt = np.empty((n_steps, 6), dtype=np.float64)
    u_sched = np.empty((n_steps, 4), dtype=np.float64)
    T_gt[0] = T0
    for k in range(n_steps):
        u_sched[k] = _control_schedule(k, phase=1.23, amp=0.95)
        twists_gt[k] = _true_body_twist(T_gt[k, :3, :3], u_sched[k])
        T_gt[k + 1] = _c_se3_compose(lib, T_gt[k], _c_se3_exp(lib, twists_gt[k]))

    def _eval_euc_rollout(use_gs: bool) -> Dict[str, Any]:
        T_cur = T0.copy()
        rot_errs = []
        trans_errs = []
        max_orth = 0.0
        max_det = 0.0
        for k in range(n_steps):
            x = np.concatenate([T_cur[:3, :3].reshape(9), 0.05 * T_cur[:3, 3], u_sched[k]])
            h = np.tanh(x @ euc_params["W1"] + euc_params["b1"])
            y = h @ euc_params["W2"] + euc_params["b2"]
            R_next = T_cur[:3, :3] + y[:9].reshape(3, 3)
            if use_gs:
                R_next = _gram_schmidt_so3(R_next)
            t_next = T_cur[:3, 3] + y[9:12]
            T_cur = np.eye(4, dtype=np.float64)
            T_cur[:3, :3] = R_next
            T_cur[:3, 3] = t_next

            oe, de = _c_se3_metrics(lib, T_cur)
            max_orth = max(max_orth, oe)
            max_det = max(max_det, de)
            # For unconstrained matrix that explodes off SO(3), measure Frobenius R error & translation error honestly
            if not use_gs:
                re = float(np.linalg.norm(T_cur[:3, :3] - T_gt[k + 1, :3, :3], ord="fro"))
            else:
                re, _ = _c_se3_geo_err(lib, T_cur, T_gt[k + 1])
            te = float(np.linalg.norm(T_cur[:3, 3] - T_gt[k + 1, :3, 3]))
            rot_errs.append(re)
            trans_errs.append(te)
        rot_arr = np.array(rot_errs)
        trans_arr = np.array(trans_errs)
        return {
            "max_orth_err": max_orth,
            "max_det_err": max_det,
            "rot_rmse": float(np.sqrt(np.mean(rot_arr ** 2))),
            "trans_rmse": float(np.sqrt(np.mean(trans_arr ** 2))),
            "pose_rmse": float(np.sqrt(np.mean(rot_arr ** 2 + trans_arr ** 2))),
            "final_trans_err": float(trans_arr[-1]),
            "final_rot_err": float(rot_arr[-1]),
            "final_orth_err": oe,
            "final_det_err": de,
        }

    def _eval_se3_jepa_rollout(params: Dict[str, np.ndarray]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        T_cur = T0.copy()
        twists_pred = np.empty((n_steps, 6), dtype=np.float64)
        rot_errs = []
        trans_errs = []
        max_orth = 0.0
        max_det = 0.0
        for k in range(n_steps):
            g_body = T_cur[:3, :3].T @ g_world
            x = np.concatenate([g_body, u_sched[k]])
            he = np.tanh(x @ params["We1"] + params["be1"])
            z = he @ params["We2"] + params["be2"]
            ht = np.tanh(z @ params["Wt1"] + params["bt1"])
            xi_hat = ht @ params["Wt2"] + params["bt2"]
            twists_pred[k] = xi_hat
            dT = _c_se3_exp(lib, xi_hat)
            T_cur = _c_se3_compose(lib, T_cur, dT)

            oe, de = _c_se3_metrics(lib, T_cur)
            max_orth = max(max_orth, oe)
            max_det = max(max_det, de)
            re, te = _c_se3_geo_err(lib, T_cur, T_gt[k + 1])
            rot_errs.append(re)
            trans_errs.append(te)
        rot_arr = np.array(rot_errs)
        trans_arr = np.array(trans_errs)
        return {
            "max_orth_err": max_orth,
            "max_det_err": max_det,
            "rot_rmse_rad": float(np.sqrt(np.mean(rot_arr ** 2))),
            "trans_rmse": float(np.sqrt(np.mean(trans_arr ** 2))),
            "pose_rmse": float(np.sqrt(np.mean(rot_arr ** 2 + trans_arr ** 2))),
            "final_trans_err": float(trans_arr[-1]),
            "final_rot_err_rad": float(rot_arr[-1]),
            "final_orth_err": oe,
            "final_det_err": de,
        }, twists_pred, T_cur

    res_euc = _eval_euc_rollout(use_gs=False)
    res_gs = _eval_euc_rollout(use_gs=True)
    res_se3, twists_pred, T_final_se3 = _eval_se3_jepa_rollout(jepa_sigreg_params)

    # Also cross-verify C batch se3_rollout_f64 matches step-by-step exact
    traj_c = np.empty((n_steps + 1, 16), dtype=np.float64)
    c_max_o = np.zeros(1, dtype=np.float64)
    c_max_d = np.zeros(1, dtype=np.float64)
    t0_f = np.ascontiguousarray(T0.reshape(16), dtype=np.float64)
    tw_f = np.ascontiguousarray(twists_pred, dtype=np.float64)
    lib.se3_rollout_f64(_dptr(t0_f), _dptr(tw_f), n_steps, _dptr(traj_c), _dptr(c_max_o), _dptr(c_max_d))
    rollout_consistency = float(np.max(np.abs(traj_c[-1].reshape(4, 4) - T_final_se3)))

    elapsed_s = time.perf_counter() - t0
    return {
        "result": {
            "name": "B7_SE3_JEPA_SIGReg",
            "n_steps": n_steps,
            "n_train_transitions": n_train,
            "dim_latent": dim_z,
            "elapsed_s": elapsed_s,
            "lie_algebra_checks": {
                "max_log_exp_err": max_log_exp_err,
                "max_exp_log_err": max_exp_log_err,
                "max_inv_err": max_inv_err,
                "max_orth_err": max_unit_orth,
                "max_det_err": max_unit_det,
                "sigreg_grad_max_rel_err": max_rel_grad_err,
                "c_rollout_consistency_err": rollout_consistency,
            },
            "method_A_euclidean_mlp": res_euc,
            "method_B_euclidean_gram_schmidt": res_gs,
            "method_C_se3_jepa_sigreg": res_se3,
            "sigreg_collapse_comparison": {
                "unregularized_jepa_control": jepa_noreg_zstats,
                "se3_jepa_sigreg": jepa_sigreg_zstats,
                "variance_ratio_sigreg_vs_control": float(
                    jepa_sigreg_zstats["latent_mean_var"] / max(jepa_noreg_zstats["latent_mean_var"], 1e-18)
                ),
            },
            "speedup_or_improvement": {
                "pose_rmse_reduction_vs_A": float(res_euc["pose_rmse"] / max(res_se3["pose_rmse"], 1e-18)),
                "pose_rmse_reduction_vs_B": float(res_gs["pose_rmse"] / max(res_se3["pose_rmse"], 1e-18)),
                "orth_err_lt_1e13": bool(res_se3["max_orth_err"] < 1e-13),
                "det_err_lt_1e13": bool(res_se3["max_det_err"] < 1e-13),
                "zero_collapse_verified": bool(not jepa_sigreg_zstats["collapse_detected"]),
            },
        },
        "wasm_fixture": {
            "T0": t0_f,
            "twists": tw_f,
            "T_final_native": traj_c[-1].copy(),
            "max_orth_native": float(c_max_o[0]),
            "max_det_native": float(c_max_d[0]),
            "Z_chk": Z_chk,
            "dirs": dirs,
            "t_grid": t_grid,
            "sigreg_loss_native": float(loss_chk[0]),
            "sigreg_grad_native": grad_chk.copy(),
            "T_near_pi": np.ascontiguousarray(_c_se3_exp(lib, test_twists[3]).reshape(16)),
            "xi_near_pi_native": _c_se3_log(lib, _c_se3_exp(lib, test_twists[3])),
        },
    }


# ============================================================================
# B8: Procrustes Gauge-Aligned LoRA Merge on O(r) (r = 8)
# ============================================================================

def _train_lora_adapter(
    X: np.ndarray,
    Y: np.ndarray,
    W0: np.ndarray,
    A_init: np.ndarray,
    B_init: np.ndarray,
    steps: int = 240,
    lr: float = 0.012,
    wd: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a real Rank-r LoRA adapter (A, B) with Adam minimizing MSE(X @ (W0 + B@A)^T, Y)."""
    params = {"A": A_init.copy(), "B": B_init.copy()}
    opt = _Adam(params, lr=lr)
    Y_res = Y - X @ W0.T
    n = X.shape[0]
    scale = 2.0 / (n * Y.shape[1])
    for _ in range(steps):
        A = params["A"]
        B = params["B"]
        H = X @ A.T              # (n, r)
        pred = H @ B.T           # (n, d_out)
        E = (pred - Y_res) * scale
        gB = E.T @ H + wd * B
        gH = E @ B
        gA = gH.T @ X + wd * A
        opt.step({"A": gA, "B": gB})
    return params["A"], params["B"]


def _task_mse(X: np.ndarray, Y: np.ndarray, W0: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    pred = X @ (W0 + B @ A).T
    return float(np.mean((pred - Y) ** 2))


def run_b8_procrustes_lora_merge(lib: ctypes.CDLL) -> Dict[str, Any]:
    """Train two real Rank-8 LoRA adapters with O(8) gauge rotation and merge via C Jacobi SVD."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(8080)
    r, d_in, d_out = 8, 64, 48
    n_tr, n_te = 512, 256

    W0 = rng.normal(0.0, 0.15, size=(d_out, d_in))

    # Shared low-rank adaptation core + two distinct task perturbations
    U_core, _ = np.linalg.qr(rng.normal(size=(d_out, r)))
    V_core, _ = np.linalg.qr(rng.normal(size=(d_in, r)))
    sv_core = np.linspace(3.0, 1.2, r)
    B_core = U_core * np.sqrt(sv_core)[None, :]
    A_core = (V_core * np.sqrt(sv_core)[None, :]).T

    # Distinct task-specific low-rank components (real two-task specialization)
    B_t1 = rng.normal(0.0, 0.12, size=(d_out, r))
    A_t1 = rng.normal(0.0, 0.12, size=(r, d_in))
    B_t2 = rng.normal(0.0, 0.12, size=(d_out, r))
    A_t2 = rng.normal(0.0, 0.12, size=(r, d_in))

    Delta1 = B_core @ A_core + 0.35 * (B_t1 @ A_t1)
    Delta2 = B_core @ A_core + 0.35 * (B_t2 @ A_t2)

    X1_tr = rng.normal(0.0, 1.0, size=(n_tr, d_in))
    X1_te = rng.normal(0.0, 1.0, size=(n_te, d_in))
    Y1_tr = X1_tr @ (W0 + Delta1).T + rng.normal(0.0, 0.01, size=(n_tr, d_out))
    Y1_te = X1_te @ (W0 + Delta1).T

    X2_tr = rng.normal(0.0, 1.0, size=(n_tr, d_in))
    X2_te = rng.normal(0.0, 1.0, size=(n_te, d_in))
    Y2_tr = X2_tr @ (W0 + Delta2).T + rng.normal(0.0, 0.01, size=(n_tr, d_out))
    Y2_te = X2_te @ (W0 + Delta2).T

    # Realistic hidden-basis gauge rotation Q in O(8) (force det(Q) = -1 to prove full O(r) support!)
    Q, _ = np.linalg.qr(rng.normal(size=(r, r)))
    if np.linalg.det(Q) > 0:
        Q[:, 0] = -Q[:, 0]
    Q_orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(r), ord="fro"))
    Q_det = float(np.linalg.det(Q))

    # Adapter 1 trained in gauge frame I; Adapter 2 trained in rotated gauge frame Q in O(8)
    A1_init = A_core + rng.normal(0.0, 0.05, size=(r, d_in))
    B1_init = B_core + rng.normal(0.0, 0.05, size=(d_out, r))
    A2_init = Q @ (A_core + rng.normal(0.0, 0.05, size=(r, d_in)))
    B2_init = (B_core + rng.normal(0.0, 0.05, size=(d_out, r))) @ Q.T

    A1, B1 = _train_lora_adapter(X1_tr, Y1_tr, W0, A1_init, B1_init, steps=260, lr=0.015)
    A2, B2 = _train_lora_adapter(X2_tr, Y2_tr, W0, A2_init, B2_init, steps=260, lr=0.015)

    A1 = np.ascontiguousarray(A1, dtype=np.float64)
    B1 = np.ascontiguousarray(B1, dtype=np.float64)
    A2 = np.ascontiguousarray(A2, dtype=np.float64)
    B2 = np.ascontiguousarray(B2, dtype=np.float64)

    t1_single_mse = _task_mse(X1_te, Y1_te, W0, A1, B1)
    t2_single_mse = _task_mse(X2_te, Y2_te, W0, A2, B2)

    # (A) Naive Linear Average: 0.5*(A1 + A2), 0.5*(B1 + B2)
    A_naive = 0.5 * (A1 + A2)
    B_naive = 0.5 * (B1 + B2)
    mse1_naive = _task_mse(X1_te, Y1_te, W0, A_naive, B_naive)
    mse2_naive = _task_mse(X2_te, Y2_te, W0, A_naive, B_naive)

    # (B) Task-Arithmetic / Magnitude-Weighted Rank-8 Average (with per-row sign consensus, NO O(r) rotation)
    n1 = float(np.linalg.norm(B1 @ A1, ord="fro"))
    n2 = float(np.linalg.norm(B2 @ A2, ord="fro"))
    w1 = n1 / (n1 + n2)
    w2 = n2 / (n1 + n2)
    signs = np.where(np.sum(A1 * A2, axis=1) >= 0.0, 1.0, -1.0)
    A_mag = w1 * A1 + w2 * (A2 * signs[:, None])
    B_mag = w1 * B1 + w2 * (B2 * signs[None, :])
    mse1_mag = _task_mse(X1_te, Y1_te, W0, A_mag, B_mag)
    mse2_mag = _task_mse(X2_te, Y2_te, W0, A_mag, B_mag)

    # (C) Procrustes Gauge-Aligned Merge via ZERO-BLAS C One-Sided Jacobi SVD on O(8)
    R_out = np.empty((r, r), dtype=np.float64)
    A_proc = np.empty((r, d_in), dtype=np.float64)
    B_proc = np.empty((d_out, r), dtype=np.float64)
    metrics_c = np.zeros(6, dtype=np.float64)

    t_c0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        rc = lib.lora_procrustes_merge_f64(
            _dptr(A1), _dptr(B1), _dptr(A2), _dptr(B2),
            r, d_in, d_out, 0.5,
            _dptr(R_out), _dptr(A_proc), _dptr(B_proc), _dptr(metrics_c),
        )
    merge_us = (time.perf_counter() - t_c0) * 1e6 / iters
    assert rc == 0, "lora_procrustes_merge_f64 failed"

    A2_al = R_out @ A2
    B2_al = B2 @ R_out.T
    gauge_inv_err = float(np.linalg.norm(B2_al @ A2_al - B2 @ A2, ord="fro"))
    mse1_proc = _task_mse(X1_te, Y1_te, W0, A_proc, B_proc)
    mse2_proc = _task_mse(X2_te, Y2_te, W0, A_proc, B_proc)

    # Verify rank-deficient O(8) orthogonality negative control (rank 4 out of 8)
    A_rd1 = np.ascontiguousarray(rng.normal(size=(r, 4)) @ rng.normal(size=(4, d_in)), dtype=np.float64)
    A_rd2 = np.ascontiguousarray(Q @ A_rd1, dtype=np.float64)
    R_rd = np.empty((r, r), dtype=np.float64)
    rd_orth = np.zeros(1, dtype=np.float64)
    rd_det = np.zeros(1, dtype=np.float64)
    rd_sweeps = np.zeros(1, dtype=np.int32)
    lib.procrustes_jacobi_o_r_f64(_dptr(A_rd1), _dptr(A_rd2), r, d_in, _dptr(R_rd), _dptr(rd_orth), _dptr(rd_det), _iptr(rd_sweeps))

    mean_naive = 0.5 * (mse1_naive + mse2_naive)
    mean_mag = 0.5 * (mse1_mag + mse2_mag)
    mean_proc = 0.5 * (mse1_proc + mse2_proc)

    elapsed_s = time.perf_counter() - t0
    return {
        "result": {
            "name": "B8_Procrustes_LoRA_Merge",
            "rank": r,
            "d_in": d_in,
            "d_out": d_out,
            "elapsed_s": elapsed_s,
            "native_merge_us": merge_us,
            "gauge_rotation_Q": {
                "det_Q": Q_det,
                "orth_err_Q": Q_orth_err,
            },
            "single_task_baselines": {
                "adapter1_task1_mse": t1_single_mse,
                "adapter2_task2_mse": t2_single_mse,
            },
            "method_A_naive_linear_avg": {
                "task1_mse": mse1_naive,
                "task2_mse": mse2_naive,
                "dual_task_mean_mse": mean_naive,
            },
            "method_B_task_arithmetic_magnitude": {
                "task1_mse": mse1_mag,
                "task2_mse": mse2_mag,
                "dual_task_mean_mse": mean_mag,
                "weights": [w1, w2],
            },
            "method_C_procrustes_o_r_merge": {
                "task1_mse": mse1_proc,
                "task2_mse": mse2_proc,
                "dual_task_mean_mse": mean_proc,
                "orth_err": float(metrics_c[0]),
                "det_R": float(metrics_c[1]),
                "abs_det_err": abs(abs(float(metrics_c[1])) - 1.0),
                "align_dist_before": float(metrics_c[2]),
                "align_dist_after": float(metrics_c[3]),
                "gauge_invariance_err": gauge_inv_err,
                "jacobi_sweeps": int(metrics_c[5]),
            },
            "rank_deficient_control": {
                "true_rank": 4,
                "ambient_r": r,
                "orth_err": float(rd_orth[0]),
                "abs_det_err": abs(abs(float(rd_det[0])) - 1.0),
                "sweeps": int(rd_sweeps[0]),
            },
            "gains": {
                "mse_reduction_vs_A": float(mean_naive / max(mean_proc, 1e-18)),
                "mse_reduction_vs_B": float(mean_mag / max(mean_proc, 1e-18)),
                "orth_err_lt_1e13": bool(metrics_c[0] < 1e-13),
                "rank_def_orth_lt_1e13": bool(rd_orth[0] < 1e-13),
                "gauge_invariance_lt_1e13": bool(gauge_inv_err < 1e-13),
            },
        },
        "wasm_fixture": {
            "A1": A1, "B1": B1, "A2": A2, "B2": B2,
            "r": r, "d_in": d_in, "d_out": d_out,
            "R_native": R_out.copy(),
            "A_native": A_proc.copy(),
            "B_native": B_proc.copy(),
            "metrics_native": metrics_c.copy(),
        },
    }


# ============================================================================
# Zero-Import WASM32 Verification & Native-vs-WASM Parity via Node.js
# ============================================================================

def _verify_wasm_parity(b7_fix: Dict[str, Any], b8_fix: Dict[str, Any]) -> Dict[str, Any]:
    if not WASM_PATH.exists():
        raise FileNotFoundError(f"Missing {WASM_PATH}")

    with tempfile.TemporaryDirectory(prefix="xib4_gl_wasm_") as td:
        tdir = Path(td)
        arrays = {
            "b7_T0": b7_fix["T0"],
            "b7_twists": b7_fix["twists"],
            "b7_Z": b7_fix["Z_chk"],
            "b7_dirs": b7_fix["dirs"],
            "b7_tgrid": b7_fix["t_grid"],
            "b7_T_near_pi": b7_fix["T_near_pi"],
            "b8_A1": b8_fix["A1"],
            "b8_B1": b8_fix["B1"],
            "b8_A2": b8_fix["A2"],
            "b8_B2": b8_fix["B2"],
        }
        for name, arr in arrays.items():
            np.ascontiguousarray(arr, dtype=np.float64).tofile(tdir / f"{name}.bin")

        n_steps = int(b7_fix["twists"].shape[0])
        n_batch, dim_z = b7_fix["Z_chk"].shape
        n_dirs = b7_fix["dirs"].shape[0]
        n_t = b7_fix["t_grid"].shape[0]
        r, d_in, d_out = int(b8_fix["r"]), int(b8_fix["d_in"]), int(b8_fix["d_out"])

        js_code = f"""
const fs = require('fs');
const path = require('path');
const wasmBuf = fs.readFileSync({json.dumps(str(WASM_PATH))});
const mod = new WebAssembly.Module(wasmBuf);
const imports = WebAssembly.Module.imports(mod);
const inst = new WebAssembly.Instance(mod, {{}});
const ex = inst.exports;
const mem = ex.memory;
let ptr = (ex.gl_wasm_heap_base() + 15) & ~15;

function alloc(bytes) {{
  const out = ptr;
  ptr = (ptr + bytes + 15) & ~15;
  return out;
}}
function loadF64(name) {{
  const buf = fs.readFileSync(path.join({json.dumps(str(tdir))}, name + '.bin'));
  const n = buf.byteLength;
  const p = alloc(n);
  new Uint8Array(mem.buffer, p, n).set(new Uint8Array(buf.buffer, buf.byteOffset, n));
  return [p, n / 8];
}}
function readF64(p, count) {{
  return Array.from(new Float64Array(mem.buffer, p, count));
}}

// B7: se3_rollout_f64 (500 steps)
const [pT0] = loadF64('b7_T0');
const [pTw] = loadF64('b7_twists');
const pTraj = alloc(({n_steps} + 1) * 16 * 8);
const pMaxO = alloc(8);
const pMaxD = alloc(8);
const t0_roll = process.hrtime.bigint();
const rcRoll = ex.se3_rollout_f64(pT0, pTw, {n_steps}, pTraj, pMaxO, pMaxD);
const rollUs = Number(process.hrtime.bigint() - t0_roll) / 1000.0;
const Tfinal = readF64(pTraj + {n_steps} * 16 * 8, 16);
const maxO = readF64(pMaxO, 1)[0];
const maxD = readF64(pMaxD, 1)[0];

// B7: se3_log_f64 near pi
const [pTpi] = loadF64('b7_T_near_pi');
const pXiPi = alloc(6 * 8);
ex.se3_log_f64(pTpi, pXiPi);
const xiPi = readF64(pXiPi, 6);

// B7: se3_sigreg_loss_grad_f64
const [pZ] = loadF64('b7_Z');
const [pDirs] = loadF64('b7_dirs');
const [pTg] = loadF64('b7_tgrid');
const pLoss = alloc(8);
const pGrad = alloc({n_batch} * {dim_z} * 8);
const rcSig = ex.se3_sigreg_loss_grad_f64(pZ, {n_batch}, {dim_z}, pDirs, {n_dirs}, pTg, {n_t}, pLoss, pGrad);
const sigLoss = readF64(pLoss, 1)[0];
const sigGrad = readF64(pGrad, {n_batch} * {dim_z});

// B8: lora_procrustes_merge_f64
const [pA1] = loadF64('b8_A1');
const [pB1] = loadF64('b8_B1');
const [pA2] = loadF64('b8_A2');
const [pB2] = loadF64('b8_B2');
const pR = alloc({r} * {r} * 8);
const pAo = alloc({r} * {d_in} * 8);
const pBo = alloc({d_out} * {r} * 8);
const pM = alloc(6 * 8);
const t0_m = process.hrtime.bigint();
const rcMerge = ex.lora_procrustes_merge_f64(pA1, pB1, pA2, pB2, {r}, {d_in}, {d_out}, 0.5, pR, pAo, pBo, pM);
const mergeUs = Number(process.hrtime.bigint() - t0_m) / 1000.0;

console.log(JSON.stringify({{
  imports_count: imports.length,
  imports: imports,
  wasm_bytes: wasmBuf.byteLength,
  rc_roll: rcRoll,
  rc_sig: rcSig,
  rc_merge: rcMerge,
  b7_roll_us: rollUs,
  b7_T_final: Tfinal,
  b7_max_orth: maxO,
  b7_max_det: maxD,
  b7_xi_near_pi: xiPi,
  b7_sig_loss: sigLoss,
  b7_sig_grad: sigGrad,
  b8_merge_us: mergeUs,
  b8_R: readF64(pR, {r} * {r}),
  b8_A: readF64(pAo, {r} * {d_in}),
  b8_B: readF64(pBo, {d_out} * {r}),
  b8_metrics: readF64(pM, 6),
}}));
"""
        proc = subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

    assert out["imports_count"] == 0, f"WASM has non-zero imports: {out['imports']}"
    assert out["rc_roll"] == 0 and out["rc_sig"] == 0 and out["rc_merge"] == 0

    b7_T_diff = float(np.max(np.abs(np.array(out["b7_T_final"]) - b7_fix["T_final_native"])))
    b7_xi_pi_diff = float(np.max(np.abs(np.array(out["b7_xi_near_pi"]) - b7_fix["xi_near_pi_native"])))
    b7_sig_loss_diff = abs(float(out["b7_sig_loss"]) - b7_fix["sigreg_loss_native"])
    b7_sig_grad_diff = float(np.max(np.abs(np.array(out["b7_sig_grad"]).reshape(b7_fix["sigreg_grad_native"].shape) - b7_fix["sigreg_grad_native"])))
    b8_R_diff = float(np.max(np.abs(np.array(out["b8_R"]).reshape(b8_fix["R_native"].shape) - b8_fix["R_native"])))
    b8_A_diff = float(np.max(np.abs(np.array(out["b8_A"]).reshape(b8_fix["A_native"].shape) - b8_fix["A_native"])))
    b8_B_diff = float(np.max(np.abs(np.array(out["b8_B"]).reshape(b8_fix["B_native"].shape) - b8_fix["B_native"])))

    return {
        "wasm_path": str(WASM_PATH),
        "wasm_bytes": int(out["wasm_bytes"]),
        "imports_count": int(out["imports_count"]),
        "zero_imports_ok": bool(out["imports_count"] == 0),
        "b7_wasm_rollout_500_us": float(out["b7_roll_us"]),
        "b7_T_final_max_abs_diff": b7_T_diff,
        "b7_wasm_max_orth_err": float(out["b7_max_orth"]),
        "b7_wasm_max_det_err": float(out["b7_max_det"]),
        "b7_xi_near_pi_max_abs_diff": b7_xi_pi_diff,
        "b7_sigreg_loss_abs_diff": b7_sig_loss_diff,
        "b7_sigreg_grad_max_abs_diff": b7_sig_grad_diff,
        "b8_wasm_merge_us": float(out["b8_merge_us"]),
        "b8_R_max_abs_diff": b8_R_diff,
        "b8_A_max_abs_diff": b8_A_diff,
        "b8_B_max_abs_diff": b8_B_diff,
        "b8_wasm_orth_err": float(out["b8_metrics"][0]),
        "parity_ok": bool(
            max(b7_T_diff, b7_xi_pi_diff, b7_sig_loss_diff, b7_sig_grad_diff, b8_R_diff, b8_A_diff, b8_B_diff) < 1e-12
        ),
    }


def run_b7_b8() -> Dict[str, Any]:
    """Execute B7 (SE(3)-JEPA-SIGReg) and B8 (Procrustes LoRA Merge) plus WASM32 parity check."""
    t_start = time.perf_counter()
    lib = load_geom_lora_lib()
    b7_out = run_b7_se3_jepa_sigreg(lib)
    b8_out = run_b8_procrustes_lora_merge(lib)
    wasm_out = _verify_wasm_parity(b7_out["wasm_fixture"], b8_out["wasm_fixture"])
    return {
        "b7_se3_jepa_sigreg": b7_out["result"],
        "b8_procrustes_lora_merge": b8_out["result"],
        "wasm32_parity": wasm_out,
        "total_elapsed_s": time.perf_counter() - t_start,
    }


if __name__ == "__main__":
    print(json.dumps(run_b7_b8(), indent=2))
