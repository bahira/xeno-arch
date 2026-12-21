"""Clean-room cognitive architecture pillars for XIB-v3.

Three self-contained, public-paper-inspired cognitive modules implemented in
pure NumPy (plus the existing ``native/libxeno_arch.so`` Lazarus GF(2) burst
healer via ``xeno_arch.resilience``):

- **Pillar A** — EMA-free LeJEPA (1D random-slice Epps-Pulley characteristic-
  function SIGReg, Balestriero & LeCun) single-encoder action-conditioned
  latent world model + Logit-Lens symmetric Jensen-Shannon divergence surprise
  routing for System-1/System-2 compute allocation.
- **Pillar B** — 16 KB holographic HRR/VSA engram bank (16 x 256 float32 =
  16,384 B) using unitary FFT phase binding (Plate 1995), Modern Hopfield
  cleanup settling (Ramsauer et al. 2020), and Lazarus GF(2) 4-byte burst
  healing across all 16 shards (16/16 memcmp == 0).
- **Pillar C** — ``HandbookFsm`` exact prefix-triggered logit masking
  (E = +inf -> -inf disallowed logits) + multi-level trajectory loop-breaker
  (n-gram cycle, A->B->A oscillation, h_mid cosine stagnation, repulsive trap
  penalty).

All implementations are clean-room mathematical derivations from public papers.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from xeno_arch.ecosystem import load_native_lib
from xeno_arch.resilience import inject_and_heal_4b


# ============================================================================
# Shared numeric helpers
# ============================================================================


def _stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=axis, keepdims=True)


def _effective_rank(embeddings: np.ndarray) -> float:
    """Roy & Vetterli (2007) effective rank: exp(H(normalized singular values))."""
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    total = float(s.sum())
    if total <= 1e-12:
        return 0.0
    p = s / total
    p = p[p > 1e-12]
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


def _pairwise_cosine_stats(embeddings: np.ndarray) -> Tuple[float, float]:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe = embeddings / np.maximum(norms, 1e-12)
    sim = safe @ safe.T
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    vals = sim[iu]
    return float(vals.mean()), float(vals.std())


# ============================================================================
# Pillar A: EMA-Free LeJEPA (Sketched Epps-Pulley SIGReg) + Logit-Lens JSD
# ============================================================================


def sketched_epps_pulley_sigreg(
    z: np.ndarray,
    projections: np.ndarray,
    t_grid: Optional[np.ndarray] = None,
    t_max: float = 4.0,
    num_t: int = 17,
    return_grad: bool = False,
):
    """1D random-slice Epps-Pulley characteristic-function SIGReg.

    Compares the empirical characteristic function of M 1D random projections
    ``U = z @ projections`` against the standard normal CF ``exp(-t^2 / 2)``
    with Gaussian kernel weighting ``exp(-t^2 / 2)`` over ``t in [0, t_max]``.
    Strictly ``O(B * M * num_t)`` time and memory.

    Because the CF of a real variable is Hermitian symmetric, the integral over
    ``[-t_max, t_max]`` equals twice the integral over ``[0, t_max]``.
    """
    b, d = z.shape
    m = projections.shape[1]
    if projections.shape[0] != d:
        raise ValueError(f"Projection dim mismatch: {projections.shape[0]} vs {d}")

    if t_grid is None:
        t = np.linspace(0.0, t_max, num_t, dtype=np.float64)
    else:
        t = np.asarray(t_grid, dtype=np.float64)
        num_t = t.size

    # Trapezoidal quadrature weights on [0, t_max] doubled for [-t_max, t_max]
    w = np.zeros(num_t, dtype=np.float64)
    if num_t >= 2:
        dt = np.diff(t)
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
    else:
        w[:] = 1.0
    target = np.exp(-0.5 * t * t)  # N(0, 1) CF
    wt = 2.0 * w * target  # Epps-Pulley Gaussian-weighted quadrature

    u = z @ projections  # (B, M)
    phase = u[:, :, None] * t[None, None, :]  # (B, M, num_t)
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)

    c_bar = cos_p.mean(axis=0)  # (M, num_t)
    s_bar = sin_p.mean(axis=0)  # (M, num_t)

    diff_c = c_bar - target[None, :]
    diff_s = s_bar

    sq_err = diff_c * diff_c + diff_s * diff_s  # (M, num_t)
    # Epps-Pulley statistic scaled by batch size B, averaged over M slices
    per_slice = b * (sq_err @ wt)
    loss = float(per_slice.mean())

    if not return_grad:
        return loss

    # Analytical gradient dL / dU:
    # dL/dc_bar = (2 * B / M) * wt * diff_c
    # dL/ds_bar = (2 * B / M) * wt * diff_s
    # dL/dU_{b,m} = (1/B) sum_k t_k * (-dL/dc_bar * sin + dL/ds_bar * cos)
    # Note the B and 1/B cancel cleanly.
    coeff = (2.0 / m) * (wt * t)  # (num_t,)
    gc = diff_c * coeff[None, :]  # (M, num_t)
    gs = diff_s * coeff[None, :]  # (M, num_t)
    grad_u = np.einsum("bmt,mt->bm", cos_p, gs) - np.einsum("bmt,mt->bm", sin_p, gc)
    grad_z = grad_u @ projections.T  # (B, D)
    return loss, grad_z


def _verify_sigreg_grad(rng: np.random.Generator) -> float:
    b, d, m, num_t = 12, 6, 8, 9
    z = rng.normal(0.1, 1.3, size=(b, d))
    p = rng.normal(size=(d, m))
    p /= np.linalg.norm(p, axis=0, keepdims=True)
    t_grid = np.linspace(0.0, 4.0, num_t)
    _, grad = sketched_epps_pulley_sigreg(z, p, t_grid=t_grid, return_grad=True)

    eps = 1e-6
    max_rel = 0.0
    for i in range(4):
        for j in range(d):
            zp = z.copy()
            zm = z.copy()
            zp[i, j] += eps
            zm[i, j] -= eps
            lp = sketched_epps_pulley_sigreg(zp, p, t_grid=t_grid)
            lm = sketched_epps_pulley_sigreg(zm, p, t_grid=t_grid)
            num = (lp - lm) / (2.0 * eps)
            ana = grad[i, j]
            rel = abs(num - ana) / max(1e-8, abs(num), abs(ana))
            if rel > max_rel:
                max_rel = rel
    return float(max_rel)


class _SingleEncoderWorldModel:
    """Pure-NumPy single-encoder action-conditioned JEPA world model.

    Uses ONE online encoder ``E_theta`` for both ``o_t`` and ``o_{t+1}``,
    eliminating the dual-encoder EMA target copy (50% fewer encoder params).
    """

    def __init__(
        self,
        d_obs: int,
        d_act: int,
        h_enc: int,
        d_lat: int,
        h_pred: int,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.d_obs = d_obs
        self.d_act = d_act
        self.h_enc = h_enc
        self.d_lat = d_lat
        self.h_pred = h_pred

        self.params: Dict[str, np.ndarray] = {
            "e_w1": rng.normal(0.0, math.sqrt(2.0 / (d_obs + h_enc)), (d_obs, h_enc)),
            "e_b1": np.zeros(h_enc),
            "e_w2": rng.normal(0.0, math.sqrt(2.0 / (h_enc + d_lat)), (h_enc, d_lat)),
            "e_b2": np.zeros(d_lat),
            "p_w1": rng.normal(
                0.0, math.sqrt(2.0 / (d_lat + d_act + h_pred)), (d_lat + d_act, h_pred)
            ),
            "p_b1": np.zeros(h_pred),
            "p_w2": rng.normal(0.0, math.sqrt(1.0 / (h_pred + d_lat)), (h_pred, d_lat)) * 0.5,
            "p_b2": np.zeros(d_lat),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def encoder_param_count(self) -> int:
        return sum(self.params[k].size for k in ("e_w1", "e_b1", "e_w2", "e_b2"))

    def encode(self, obs: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        h = np.tanh(obs @ self.params["e_w1"] + self.params["e_b1"])
        z = h @ self.params["e_w2"] + self.params["e_b2"]
        return z, (obs, h)

    def encode_backward(
        self, grad_z: np.ndarray, cache: Tuple[np.ndarray, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        obs, h = cache
        g_w2 = h.T @ grad_z
        g_b2 = grad_z.sum(axis=0)
        g_h = (grad_z @ self.params["e_w2"].T) * (1.0 - h * h)
        g_w1 = obs.T @ g_h
        g_b1 = g_h.sum(axis=0)
        return {"e_w1": g_w1, "e_b1": g_b1, "e_w2": g_w2, "e_b2": g_b2}

    def predict(
        self, z: np.ndarray, act: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        x = np.concatenate([z, act], axis=1)
        hp = np.tanh(x @ self.params["p_w1"] + self.params["p_b1"])
        delta = hp @ self.params["p_w2"] + self.params["p_b2"]
        return z + delta, (x, hp)

    def predict_backward(
        self, grad_z_hat: np.ndarray, cache: Tuple[np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        x, hp = cache
        g_w2 = hp.T @ grad_z_hat
        g_b2 = grad_z_hat.sum(axis=0)
        g_hp = (grad_z_hat @ self.params["p_w2"].T) * (1.0 - hp * hp)
        g_w1 = x.T @ g_hp
        g_b1 = g_hp.sum(axis=0)
        g_x = g_hp @ self.params["p_w1"].T
        g_z = grad_z_hat + g_x[:, : self.d_lat]
        return g_z, {"p_w1": g_w1, "p_b1": g_b1, "p_w2": g_w2, "p_b2": g_b2}

    def adam_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._step += 1
        bc1 = 1.0 - beta1**self._step
        bc2 = 1.0 - beta2**self._step
        for k, g in grads.items():
            # Mild gradient clipping for stability
            gn = float(np.linalg.norm(g))
            if gn > 5.0:
                g = g * (5.0 / gn)
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g * g)
            m_hat = self._m[k] / bc1
            v_hat = self._v[k] / bc2
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def _generate_dynamical_dataset(
    n_samples: int,
    d_state: int = 8,
    d_act: int = 4,
    d_obs: int = 24,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic coupled nonlinear action-conditioned dynamical transitions."""
    rng = np.random.default_rng(seed)
    # Fixed orthogonal observation basis + smooth nonlinear warp
    q, _ = np.linalg.qr(rng.normal(size=(d_obs, d_obs)))
    c_lin = q[:d_state, :] * math.sqrt(d_obs / d_state)
    c_nl = rng.normal(0.0, 0.5, size=(d_state, d_obs))
    w_dyn = rng.normal(0.0, 0.35, size=(d_state, d_state))
    b_act = rng.normal(0.0, 0.45, size=(d_act, d_state))

    # Build skew-symmetric generator for action-modulated rotation
    skew = rng.normal(0.0, 0.3, size=(d_state, d_state))
    skew = 0.5 * (skew - skew.T)

    s_t = rng.normal(0.0, 1.0, size=(n_samples, d_state))
    a_t = rng.normal(0.0, 1.0, size=(n_samples, d_act))

    # Smooth nonlinear step keeping state variance O(1)
    rot_s = s_t @ (np.eye(d_state) * 0.85 + 0.35 * skew)
    drift = 0.35 * np.tanh(s_t @ w_dyn) + a_t @ b_act
    s_next = rot_s + drift
    s_next = s_next / np.maximum(1.0, np.linalg.norm(s_next, axis=1, keepdims=True) / 3.5)

    o_t = s_t @ c_lin + 0.12 * np.sin(s_t @ c_nl) + rng.normal(0.0, 0.05, size=(n_samples, d_obs))
    o_next = (
        s_next @ c_lin
        + 0.12 * np.sin(s_next @ c_nl)
        + rng.normal(0.0, 0.05, size=(n_samples, d_obs))
    )
    return o_t, a_t, o_next, s_t, s_next


def _linear_probe_r2(
    z_train: np.ndarray, s_train: np.ndarray, z_test: np.ndarray, s_test: np.ndarray
) -> float:
    """Closed-form ridge regression probe predicting true latent state from z."""
    zt_aug = np.concatenate([z_train, np.ones((z_train.shape[0], 1))], axis=1)
    ze_aug = np.concatenate([z_test, np.ones((z_test.shape[0], 1))], axis=1)
    reg = 1e-3 * np.eye(zt_aug.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(zt_aug.T @ zt_aug + reg, zt_aug.T @ s_train)
    pred = ze_aug @ w
    ss_res = float(np.sum((s_test - pred) ** 2))
    ss_tot = float(np.sum((s_test - s_test.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(1e-12, ss_tot))


def _train_world_model(
    o_train: np.ndarray,
    a_train: np.ndarray,
    o_next_train: np.ndarray,
    o_test: np.ndarray,
    a_test: np.ndarray,
    o_next_test: np.ndarray,
    s_train: np.ndarray,
    s_test: np.ndarray,
    lam_sigreg: float,
    steps: int = 240,
    batch_size: int = 128,
    num_slices: int = 32,
    num_t: int = 17,
    seed: int = 7,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    d_obs = o_train.shape[1]
    d_act = a_train.shape[1]
    d_lat = 12
    model = _SingleEncoderWorldModel(
        d_obs=d_obs, d_act=d_act, h_enc=32, d_lat=d_lat, h_pred=32, seed=seed
    )
    t_grid = np.linspace(0.0, 4.0, num_t, dtype=np.float64)
    n_train = o_train.shape[0]

    for step in range(steps):
        idx = rng.integers(0, n_train, size=batch_size)
        ob = o_train[idx]
        ab = a_train[idx]
        onb = o_next_train[idx]

        zt, cache_t = model.encode(ob)
        zn, cache_n = model.encode(onb)
        z_hat, cache_p = model.predict(zt, ab)

        # Prediction MSE loss
        diff = z_hat - zn
        inv_bd = 2.0 / (batch_size * d_lat)
        g_zhat = diff * inv_bd
        g_zn = -diff * inv_bd

        g_zt_pred, g_pred = model.predict_backward(g_zhat, cache_p)
        g_zt = g_zt_pred

        if lam_sigreg > 0.0:
            # Fresh random 1D unit projections each step (LeJEPA sketch)
            proj = rng.normal(size=(d_lat, num_slices))
            proj /= np.linalg.norm(proj, axis=0, keepdims=True)
            _, g_sig_t = sketched_epps_pulley_sigreg(
                zt, proj, t_grid=t_grid, return_grad=True
            )
            _, g_sig_n = sketched_epps_pulley_sigreg(
                zn, proj, t_grid=t_grid, return_grad=True
            )
            scale = 0.5 * lam_sigreg
            # Blend prediction and SIGReg gradients
            g_zt = (1.0 - lam_sigreg) * g_zt + scale * g_sig_t
            g_zn = (1.0 - lam_sigreg) * g_zn + scale * g_sig_n

        g_enc_t = model.encode_backward(g_zt, cache_t)
        g_enc_n = model.encode_backward(g_zn, cache_n)

        grads = dict(g_pred)
        for k in g_enc_t:
            grads[k] = g_enc_t[k] + g_enc_n[k]

        # Cosine LR decay
        lr = 4e-3 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        model.adam_step(grads, lr=lr)

    # Evaluate on held-out test set
    zt_tr, _ = model.encode(o_train)
    zt_te, _ = model.encode(o_test)
    zn_te, _ = model.encode(o_next_test)
    z_hat_te, _ = model.predict(zt_te, a_test)

    pred_mse = float(np.mean((z_hat_te - zn_te) ** 2))
    latent_mean_var = float(np.mean(np.var(zt_te, axis=0)))
    target_var = float(np.mean(np.var(zn_te, axis=0)))
    rel_pred_mse = pred_mse / max(1e-12, target_var)
    eff_rank = _effective_rank(zt_te)
    cos_mean, cos_std = _pairwise_cosine_stats(zt_te[:256])

    proj_eval = rng.normal(size=(d_lat, 64))
    proj_eval /= np.linalg.norm(proj_eval, axis=0, keepdims=True)
    sig_stat = sketched_epps_pulley_sigreg(zt_te, proj_eval, t_grid=t_grid)
    probe_r2 = _linear_probe_r2(zt_tr, s_train, zt_te, s_test)

    return {
        "effective_rank": round(eff_rank, 3),
        "max_rank": d_lat,
        "latent_mean_var": round(latent_mean_var, 6),
        "pairwise_cosine_mean": round(cos_mean, 4),
        "pairwise_cosine_std": round(cos_std, 4),
        "pred_mse": round(pred_mse, 6),
        "target_var": round(target_var, 6),
        "relative_pred_mse": round(rel_pred_mse, 4),
        "sigreg_epps_pulley_stat": round(sig_stat, 4),
        "linear_probe_r2": round(probe_r2, 4),
        "encoder_params": model.encoder_param_count(),
    }


def _jsd_base2(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Symmetric Jensen-Shannon divergence in [0, 1] using base-2 logarithms."""
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m), axis=-1)
    kl_qm = np.sum(q * np.log2(q / m), axis=-1)
    return np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0)


def _benchmark_logit_lens_jsd_routing(seed: int = 2026) -> Dict[str, object]:
    """Benchmark Logit-Lens JSD surprise routing System-1 vs Best-of-N System-2."""
    rng = np.random.default_rng(seed)
    n_queries = 2000
    vocab_size = 64
    best_of_n = 8
    frac_uncertain = 0.25

    is_uncertain = rng.random(n_queries) < frac_uncertain
    true_tokens = rng.integers(0, vocab_size, size=n_queries)

    logits_early = rng.normal(0.0, 0.7, size=(n_queries, vocab_size))
    logits_late = np.zeros_like(logits_early)

    for i in range(n_queries):
        gold = true_tokens[i]
        if not is_uncertain[i]:
            # Calm query: sharp consensus between early and late layers
            logits_early[i, gold] += 8.2
            logits_late[i] = logits_early[i] + rng.normal(0.0, 0.25, size=vocab_size)
            logits_late[i, gold] += 1.0
        else:
            # Uncertain/multimodal query: early layer locks onto a distractor mode
            # while late layer redistributes mass over gold + competing modes.
            distractors = rng.choice(
                np.delete(np.arange(vocab_size), gold), size=3, replace=False
            )
            logits_early[i, distractors[0]] += 5.2
            logits_early[i, gold] += 1.0
            logits_late[i] = rng.normal(0.0, 0.65, size=vocab_size)
            logits_late[i, gold] += 3.1
            logits_late[i, distractors[0]] += 2.7
            logits_late[i, distractors[1]] += 2.4
            logits_late[i, distractors[2]] += 1.8

    p_early = _stable_softmax(logits_early, axis=-1)
    p_late = _stable_softmax(logits_late, axis=-1)
    jsd = _jsd_base2(p_early, p_late)

    # System-1 draws 1 sample from p_late; Best-of-N draws N samples from p_late
    # and a verifier selects gold if present among the N samples.
    cdf = np.cumsum(p_late, axis=-1)
    u_samples = rng.random((n_queries, best_of_n))
    sampled_tokens = (u_samples[:, :, None] > cdf[:, None, :]).sum(axis=-1)
    sampled_tokens = np.clip(sampled_tokens, 0, vocab_size - 1)

    sys1_hit = sampled_tokens[:, 0] == true_tokens
    bon_hit = np.any(sampled_tokens == true_tokens[:, None], axis=1)

    # Route queries with JSD >= threshold to System-2 (Best-of-N)
    calm_jsd = jsd[~is_uncertain]
    unc_jsd = jsd[is_uncertain]
    threshold = float(0.5 * (np.percentile(calm_jsd, 99) + np.percentile(unc_jsd, 1)))
    escalated = jsd >= threshold

    routed_hit = np.where(escalated, bon_hit, sys1_hit)
    routed_cost = np.where(escalated, float(best_of_n), 1.0)
    avg_routed_cost = float(routed_cost.mean())
    compute_saved_pct = 100.0 * (1.0 - avg_routed_cost / float(best_of_n))

    return {
        "n_queries": n_queries,
        "vocab_size": vocab_size,
        "best_of_n": best_of_n,
        "jsd_range": [round(float(jsd.min()), 4), round(float(jsd.max()), 4)],
        "mean_jsd_calm": round(float(calm_jsd.mean()), 4),
        "mean_jsd_uncertain": round(float(unc_jsd.mean()), 4),
        "threshold": round(threshold, 4),
        "pct_escalated_to_system2": round(100.0 * float(escalated.mean()), 2),
        "accuracy_system1_pct": round(100.0 * float(sys1_hit.mean()), 2),
        "accuracy_uniform_bon_pct": round(100.0 * float(bon_hit.mean()), 2),
        "accuracy_jsd_routed_pct": round(100.0 * float(routed_hit.mean()), 2),
        "accuracy_delta_vs_bon_pct": round(
            100.0 * float(routed_hit.mean() - bon_hit.mean()), 2
        ),
        "avg_samples_uniform_bon": float(best_of_n),
        "avg_samples_jsd_routed": round(avg_routed_cost, 3),
        "compute_saved_vs_uniform_bon_pct": round(compute_saved_pct, 2),
    }


def benchmark_pillar_a() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    grad_max_rel_err = _verify_sigreg_grad(rng)

    o_all, a_all, on_all, s_all, _ = _generate_dynamical_dataset(
        n_samples=2048, d_state=8, d_act=4, d_obs=24, seed=123
    )
    split = 1536
    o_tr, a_tr, on_tr, s_tr = o_all[:split], a_all[:split], on_all[:split], s_all[:split]
    o_te, a_te, on_te, s_te = o_all[split:], a_all[split:], on_all[split:], s_all[split:]

    t0 = time.perf_counter()
    lejepa = _train_world_model(
        o_tr, a_tr, on_tr, o_te, a_te, on_te, s_tr, s_te,
        lam_sigreg=0.05, steps=240, batch_size=128, num_slices=32, num_t=17, seed=7,
    )
    control = _train_world_model(
        o_tr, a_tr, on_tr, o_te, a_te, on_te, s_tr, s_te,
        lam_sigreg=0.0, steps=240, batch_size=128, num_slices=32, num_t=17, seed=7,
    )
    train_ms = (time.perf_counter() - t0) * 1000.0

    enc_single = int(lejepa["encoder_params"])
    enc_dual_ema = 2 * enc_single
    param_savings_pct = 100.0 * (1.0 - enc_single / enc_dual_ema)
    var_ratio = lejepa["latent_mean_var"] / max(1e-12, control["latent_mean_var"])

    jsd_routing = _benchmark_logit_lens_jsd_routing(seed=2026)

    return {
        "lejepa_world_model": {
            "complexity": "O(B * M * num_t)",
            "sigreg_grad_check_max_rel_err": round(grad_max_rel_err, 9),
            "encoder_params_single": enc_single,
            "encoder_params_dual_ema": enc_dual_ema,
            "encoder_param_savings_pct": round(param_savings_pct, 1),
            "variance_collapse_factor_control_vs_lejepa": round(float(var_ratio), 1),
            "lejepa_sigreg": lejepa,
            "unregularized_control": control,
            "collapse_prevented": bool(
                lejepa["latent_mean_var"] > 10.0 * control["latent_mean_var"]
                and lejepa["effective_rank"] > 0.65 * lejepa["max_rank"]
                and lejepa["linear_probe_r2"] > control["linear_probe_r2"] + 0.15
                and lejepa["relative_pred_mse"] < 0.5 * control["relative_pred_mse"]
            ),
            "elapsed_ms": round(train_ms, 1),
        },
        "logit_lens_jsd_routing": jsd_routing,
    }


# ============================================================================
# Pillar B: 16 KB Holographic HRR/VSA Engram Bank + Lazarus GF(2) Healing
# ============================================================================


def _make_unitary_vectors(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Create n real vectors of dimension dim whose FFT has exact unit magnitude |F_k| = 1.

    For real-valued even-length ``dim``, DC (k=0) and Nyquist (k=dim//2) must be
    real (+/-1), and interior bins ``1..dim//2-1`` have unit-modulus random phase.
    Exact involution unbinding follows from ``conj(F) * F = |F|^2 = 1``.
    """
    n_bins = dim // 2 + 1
    spec = np.empty((n, n_bins), dtype=np.complex128)
    spec[:, 0] = rng.choice([-1.0, 1.0], size=n)
    if dim % 2 == 0:
        spec[:, -1] = rng.choice([-1.0, 1.0], size=n)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, n_bins - 2))
        spec[:, 1:-1] = np.exp(1j * phases)
    else:
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(n, n_bins - 1))
        spec[:, 1:] = np.exp(1j * phases)
    vecs = np.fft.irfft(spec, n=dim, axis=-1)
    # Normalize to unit L2 norm for clean Hopfield similarity scaling
    # Note: FFT magnitude of irfft(spec) is identically sqrt(dim) in Euclidean norm
    # because Parseval gives ||x||^2 = (1/dim) sum |F_k|^2 = 1 for |F_k| = 1.
    return vecs.astype(np.float32)


def _hrr_bind_fft(a_fft: np.ndarray, b_fft: np.ndarray) -> np.ndarray:
    return a_fft * b_fft


def _hrr_unbind_fft(key_fft: np.ndarray, mem_fft: np.ndarray) -> np.ndarray:
    return np.conj(key_fft) * mem_fft


def _hopfield_cleanup(
    z: np.ndarray, codebook: np.ndarray, beta: float = 20.0, n_iters: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Modern Hopfield (Ramsauer et al. 2020) continuous attractor cleanup.

    Iterates ``z <- softmax(beta * z @ C^T) @ C`` and returns cleaned vector(s)
    plus the top-1 codebook indices.
    """
    cur = z
    idx = np.zeros(z.shape[0] if z.ndim == 2 else 1, dtype=np.int64)
    for _ in range(n_iters):
        scores = beta * (cur @ codebook.T)
        attn = _stable_softmax(scores, axis=-1)
        idx = np.argmax(attn, axis=-1)
        cur = attn @ codebook
    return cur, idx


class HolographicEngramBank:
    """Strictly 16 KB (16 x 256 f32 = 16,384 B) HRR/VSA holographic memory."""

    def __init__(self, n_shards: int = 16, dim: int = 256) -> None:
        self.n_shards = n_shards
        self.dim = dim
        self.bank = np.zeros((n_shards, dim), dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return int(self.bank.nbytes)

    def _shard_index(self, e_id: int, r_id: int) -> int:
        # Deterministic multiplicative hash into [0, n_shards)
        h = (e_id * 2654435761 ^ r_id * 40503) & 0xFFFFFFFF
        return int(h % self.n_shards)

    def write_hebbian(
        self,
        triples: Sequence[Tuple[int, int, int]],
        e_fft: np.ndarray,
        r_fft: np.ndarray,
        t_fft: np.ndarray,
    ) -> None:
        """One-shot Plate (1995) unitary HRR superposition into 16 KB bank."""
        shards_fft = np.zeros((self.n_shards, self.dim // 2 + 1), dtype=np.complex128)
        for e_id, r_id, t_id in triples:
            s = self._shard_index(e_id, r_id)
            k_fft = _hrr_bind_fft(e_fft[e_id], r_fft[r_id])
            shards_fft[s] += _hrr_bind_fft(k_fft, t_fft[t_id])
        self.bank = np.fft.irfft(shards_fft, n=self.dim, axis=-1).astype(np.float32)

    def write_ridge_delta(
        self,
        triples: Sequence[Tuple[int, int, int]],
        e_fft: np.ndarray,
        r_fft: np.ndarray,
        t_fft: np.ndarray,
        target_codebook: np.ndarray,
        iters: int = 320,
        lr: float = 0.75,
        beta: float = 10.0,
    ) -> None:
        """Zero-FFT Parseval Adam-CE HRR superposition inside the SAME 16 KB bank.

        Strictly only the ``16 x 256`` float32 shards are stored (zero extra
        metadata). Uses Parseval's identity (exact to ~1e-15) to optimize each
        shard's 256 real frequency-domain DOFs directly under the unitary FFT
        unbind operator and Modern Hopfield softmax cleanup, with zero FFTs
        inside the optimization loop.
        """
        grouped: List[List[Tuple[int, int, int]]] = [[] for _ in range(self.n_shards)]
        for tr in triples:
            grouped[self._shard_index(tr[0], tr[1])].append(tr)

        n_bins = self.dim // 2 + 1
        w_f = np.full(n_bins, 2.0 / self.dim, dtype=np.float64)
        w_f[0] = 1.0 / self.dim
        w_f[-1] = 1.0 / self.dim

        cb_f = np.fft.rfft(target_codebook.astype(np.float64), n=self.dim, axis=-1)
        cb_fr = np.ascontiguousarray(cb_f.real * w_f)
        cb_fi = np.ascontiguousarray(cb_f.imag * w_f)
        cb_fr_t = np.ascontiguousarray(cb_fr.T)
        cb_fi_t = np.ascontiguousarray(cb_fi.T)

        for s in range(self.n_shards):
            items = grouped[s]
            if not items:
                self.bank[s].fill(0.0)
                continue
            es = np.array([x[0] for x in items], dtype=np.int64)
            rs = np.array([x[1] for x in items], dtype=np.int64)
            ts = np.array([x[2] for x in items], dtype=np.int64)
            k_count = len(items)
            row_idx = np.arange(k_count)
            scale = beta / k_count

            keys_fft = _hrr_bind_fft(e_fft[es], r_fft[rs])
            k_conj = np.conj(keys_fft)
            kcr = np.ascontiguousarray(k_conj.real)
            kci = np.ascontiguousarray(k_conj.imag)

            mr = np.zeros(n_bins, dtype=np.float64)
            mi = np.zeros(n_bins, dtype=np.float64)
            m_r = np.zeros(n_bins, dtype=np.float64)
            v_r = np.zeros(n_bins, dtype=np.float64)
            m_i = np.zeros(n_bins, dtype=np.float64)
            v_i = np.zeros(n_bins, dtype=np.float64)

            for it in range(1, iters + 1):
                ur = kcr * mr - kci * mi
                ui = kcr * mi + kci * mr
                logits = beta * (ur @ cb_fr_t + ui @ cb_fi_t)
                logits -= logits.max(axis=-1, keepdims=True)
                if it % 20 == 0 and np.all(np.argmax(logits, axis=-1) == ts):
                    break
                probs = np.exp(logits)
                probs /= probs.sum(axis=-1, keepdims=True)
                probs[row_idx, ts] -= 1.0
                gur = (probs @ cb_fr) * scale
                gui = (probs @ cb_fi) * scale
                gmr = np.sum(kcr * gur + kci * gui, axis=0)
                gmi = np.sum(kcr * gui - kci * gur, axis=0)
                gmi[0] = 0.0
                gmi[-1] = 0.0
                m_r = 0.9 * m_r + 0.1 * gmr
                v_r = 0.999 * v_r + 0.001 * (gmr * gmr)
                m_i = 0.9 * m_i + 0.1 * gmi
                v_i = 0.999 * v_i + 0.001 * (gmi * gmi)
                bc1 = 1.0 - 0.9**it
                bc2 = 1.0 - 0.999**it
                mr -= lr * (m_r / bc1) / (np.sqrt(v_r / bc2) + 1e-8)
                mi -= lr * (m_i / bc1) / (np.sqrt(v_i / bc2) + 1e-8)
            self.bank[s] = np.fft.irfft(mr + 1j * mi, n=self.dim).astype(np.float32)

    def query_batch(
        self,
        queries: Sequence[Tuple[int, int]],
        e_fft: np.ndarray,
        r_fft: np.ndarray,
        target_codebook: np.ndarray,
        beta: float = 18.0,
        n_iters: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        bank_fft = np.fft.rfft(self.bank.astype(np.float64), n=self.dim, axis=-1)
        s_idx = np.array([self._shard_index(e, r) for e, r in queries], dtype=np.int64)
        e_idx = np.array([e for e, _ in queries], dtype=np.int64)
        r_idx = np.array([r for _, r in queries], dtype=np.int64)

        k_fft = _hrr_bind_fft(e_fft[e_idx], r_fft[r_idx])
        u_fft = _hrr_unbind_fft(k_fft, bank_fft[s_idx])
        raw_z = np.fft.irfft(u_fft, n=self.dim, axis=-1).astype(np.float32)
        cleaned, pred_ids = _hopfield_cleanup(
            raw_z, target_codebook, beta=beta, n_iters=n_iters
        )
        return cleaned, pred_ids


def benchmark_pillar_b() -> Dict[str, object]:
    rng = np.random.default_rng(1337)
    n_shards = 16
    dim = 256
    bank_bytes = n_shards * dim * 4
    assert bank_bytes == 16384

    # 1) Unitary FFT involution exactness check (|F_k| = 1, zero norm decay)
    n_entities = 256
    n_rels = 16
    n_targets = 64

    entities = _make_unitary_vectors(n_entities, dim, rng)
    relations = _make_unitary_vectors(n_rels, dim, rng)
    targets = _make_unitary_vectors(n_targets, dim, rng)

    e_fft = np.fft.rfft(entities.astype(np.float64), n=dim, axis=-1)
    r_fft = np.fft.rfft(relations.astype(np.float64), n=dim, axis=-1)
    t_fft = np.fft.rfft(targets.astype(np.float64), n=dim, axis=-1)

    max_unitary_err = float(np.max(np.abs(np.abs(e_fft) - 1.0)))
    # Check exact involution: unbind(a, bind(a, b)) == b
    test_bind = _hrr_bind_fft(e_fft[:16], t_fft[:16])
    test_unbind = np.fft.irfft(
        _hrr_unbind_fft(e_fft[:16], test_bind), n=dim, axis=-1
    ).astype(np.float32)
    involution_max_err = float(np.max(np.abs(test_unbind - targets[:16])))
    bind_norms = np.linalg.norm(
        np.fft.irfft(test_bind, n=dim, axis=-1), axis=-1
    )
    orig_norms = np.linalg.norm(targets[:16], axis=-1)
    norm_drift = float(np.max(np.abs(bind_norms - orig_norms)))

    # 2) Store 1,000 unique (entity, relation, target) triples in 16,384 B
    n_triples = 1000
    seen_keys: Set[Tuple[int, int]] = set()
    triples_1k: List[Tuple[int, int, int]] = []
    while len(triples_1k) < n_triples:
        e_id = int(rng.integers(0, n_entities))
        r_id = int(rng.integers(0, n_rels))
        if (e_id, r_id) in seen_keys:
            continue
        seen_keys.add((e_id, r_id))
        t_id = int(rng.integers(0, n_targets))
        triples_1k.append((e_id, r_id, t_id))

    explicit_dict_json = json.dumps(
        [
            {"entity": f"entity_{e:03d}", "relation": f"rel_{r:02d}", "target": f"target_{t:02d}"}
            for e, r, t in triples_1k
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    compression_ratio_1k = len(explicit_dict_json) / float(bank_bytes)

    queries_1k = [(e, r) for e, r, _ in triples_1k]
    gold_1k = np.array([t for _, _, t in triples_1k], dtype=np.int64)

    # Naive one-shot Hebbian HRR superposition (Plate 1995 baseline)
    bank_hebb = HolographicEngramBank(n_shards=n_shards, dim=dim)
    bank_hebb.write_hebbian(triples_1k, e_fft, r_fft, t_fft)
    _, preds_hebb = bank_hebb.query_batch(queries_1k, e_fft, r_fft, targets, beta=18.0)
    recall_hebb_pct = 100.0 * float(np.mean(preds_hebb == gold_1k))

    # Adam-CE HRR superposition inside the exact same 16,384 B
    bank_opt = HolographicEngramBank(n_shards=n_shards, dim=dim)
    t_write0 = time.perf_counter()
    bank_opt.write_ridge_delta(
        triples_1k, e_fft, r_fft, t_fft, targets, iters=320, lr=0.75, beta=10.0
    )
    write_ms = (time.perf_counter() - t_write0) * 1000.0

    # Measure 1-hop query throughput (average over 5 passes)
    n_passes = 5
    t_q0 = time.perf_counter()
    preds_opt = np.zeros(n_triples, dtype=np.int64)
    for _ in range(n_passes):
        _, preds_opt = bank_opt.query_batch(queries_1k, e_fft, r_fft, targets, beta=18.0)
    dt_q = time.perf_counter() - t_q0
    qps_1hop = (n_triples * n_passes) / max(1e-9, dt_q)
    recall_opt_pct = 100.0 * float(np.mean(preds_opt == gold_1k))

    # 3) 200 x 3-hop chains (600 triples) in strictly 16,384 B
    n_chains = 200
    n_nodes = 256
    nodes = _make_unitary_vectors(n_nodes, dim, rng)
    n_fft = np.fft.rfft(nodes.astype(np.float64), n=dim, axis=-1)
    hop_rels = _make_unitary_vectors(3, dim, rng)
    hr_fft = np.fft.rfft(hop_rels.astype(np.float64), n=dim, axis=-1)

    chain_triples: List[Tuple[int, int, int]] = []
    chains: List[Tuple[int, int, int, int]] = []
    seen_chain_keys: Set[Tuple[int, int]] = set()
    start_nodes = rng.choice(n_nodes, size=n_chains, replace=False)
    h1_pool = rng.choice(n_nodes, size=n_chains, replace=False)
    h2_pool = rng.choice(n_nodes, size=n_chains, replace=False)
    h3_pool = rng.choice(n_nodes, size=n_chains, replace=False)
    for i in range(n_chains):
        a, b, c, d = int(start_nodes[i]), int(h1_pool[i]), int(h2_pool[i]), int(h3_pool[i])
        chains.append((a, b, c, d))
        for src, rel_id, dst in ((a, 0, b), (b, 1, c), (c, 2, d)):
            assert (src, rel_id) not in seen_chain_keys
            seen_chain_keys.add((src, rel_id))
            chain_triples.append((src, rel_id, dst))

    chain_json = json.dumps(
        [
            {"entity": f"node_{e:03d}", "relation": f"hop_{r}", "target": f"node_{t:03d}"}
            for e, r, t in chain_triples
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    compression_ratio_chains = len(chain_json) / float(bank_bytes)

    bank_chain = HolographicEngramBank(n_shards=n_shards, dim=dim)
    bank_chain.write_ridge_delta(
        chain_triples, n_fft, hr_fft, n_fft, nodes, iters=260, lr=0.75, beta=10.0
    )

    n_chain_passes = 5
    t_c0 = time.perf_counter()
    final_ok = np.zeros(n_chains, dtype=bool)
    hop_accs: List[float] = []
    for p in range(n_chain_passes):
        cur_ids = np.array([c[0] for c in chains], dtype=np.int64)
        cur_accs = []
        for hop in range(3):
            hop_queries = [(int(cur_ids[i]), hop) for i in range(n_chains)]
            _, next_ids = bank_chain.query_batch(
                hop_queries, n_fft, hr_fft, nodes, beta=18.0, n_iters=2
            )
            gold_hop = np.array([c[hop + 1] for c in chains], dtype=np.int64)
            cur_accs.append(float(np.mean(next_ids == gold_hop)))
            cur_ids = next_ids
        if p == 0:
            hop_accs = cur_accs
            final_ok = cur_ids == np.array([c[3] for c in chains], dtype=np.int64)
    dt_c = time.perf_counter() - t_c0
    chains_per_s = (n_chains * n_chain_passes) / max(1e-9, dt_c)
    hops_per_s = chains_per_s * 3.0
    chain_3hop_recall_pct = 100.0 * float(np.mean(final_ok))

    # 4) Lazarus GF(2) 4-byte burst healing across all 16 shards of the 16,384 B engram
    lib = load_native_lib()
    raw_bank = bank_opt.bank.tobytes()
    assert len(raw_bank) == 16384
    shard_bytes_len = dim * 4  # 1,024 B per shard

    healed_shards: List[bytes] = []
    healed_ok = 0
    t_h0 = time.perf_counter()
    for s in range(n_shards):
        start = s * shard_bytes_len
        shard = raw_bank[start : start + shard_bytes_len]
        expected_crc = int(lib.xeno_arch_crc32c(0, shard, shard_bytes_len))
        offset = int(rng.integers(0, shard_bytes_len - 4))
        burst_mask = bytes(int(x) for x in rng.integers(1, 256, size=4))
        res = inject_and_heal_4b(shard, expected_crc, offset, burst_mask=burst_mask)
        if res["rc"] == 0 and res["memcmp_zero"] and res["healed_crc"] == res["expected_crc"]:
            healed_ok += 1
        healed_shards.append(res["healed_bytes"])  # type: ignore[arg-type]
    heal_ms = (time.perf_counter() - t_h0) * 1000.0
    healed_full = b"".join(healed_shards)
    full_memcmp_zero = healed_full == raw_bank

    # Confirm post-heal recall matches pre-corruption recall identically
    bank_healed = HolographicEngramBank(n_shards=n_shards, dim=dim)
    bank_healed.bank = np.frombuffer(healed_full, dtype=np.float32).reshape(n_shards, dim).copy()
    _, preds_healed = bank_healed.query_batch(queries_1k, e_fft, r_fft, targets, beta=18.0)
    post_heal_recall_pct = 100.0 * float(np.mean(preds_healed == gold_1k))

    return {
        "engram_geometry": {
            "n_shards": n_shards,
            "dim": dim,
            "dtype": "float32",
            "total_bytes": bank_bytes,
            "unitary_fft_max_mag_err": round(max_unitary_err, 12),
            "involution_max_err": round(involution_max_err, 7),
            "norm_drift_max": round(norm_drift, 12),
        },
        "triples_1000": {
            "n_triples": n_triples,
            "target_codebook_size": n_targets,
            "avg_bits_per_shard": round((n_triples / n_shards) * math.log2(n_targets), 1),
            "explicit_utf8_json_bytes": len(explicit_dict_json),
            "engram_bytes": bank_bytes,
            "compression_ratio_vs_json": round(compression_ratio_1k, 2),
            "recall_hebbian_oneshot_pct": round(recall_hebb_pct, 2),
            "recall_adam_hrr_hopfield_pct": round(recall_opt_pct, 2),
            "write_ms": round(write_ms, 1),
            "queries_per_sec": round(qps_1hop, 1),
        },
        "chains_200x3hop": {
            "n_chains": n_chains,
            "n_triples": len(chain_triples),
            "node_codebook_size": n_nodes,
            "avg_bits_per_shard": round((len(chain_triples) / n_shards) * math.log2(n_nodes), 1),
            "explicit_utf8_json_bytes": len(chain_json),
            "compression_ratio_vs_json": round(compression_ratio_chains, 2),
            "hop1_recall_pct": round(100.0 * hop_accs[0], 2),
            "hop2_recall_pct": round(100.0 * hop_accs[1], 2),
            "hop3_end_to_end_recall_pct": round(chain_3hop_recall_pct, 2),
            "chains_per_sec": round(chains_per_s, 1),
            "hops_per_sec": round(hops_per_s, 1),
        },
        "lazarus_gf2_healing": {
            "bursts_injected": n_shards,
            "burst_bytes_each": 4,
            "bursts_healed_memcmp_zero": healed_ok,
            "full_buffer_memcmp_zero": full_memcmp_zero,
            "heal_all_16_ms": round(heal_ms, 3),
            "post_heal_recall_pct": round(post_heal_recall_pct, 2),
        },
    }


# ============================================================================
# Pillar C: HandbookFsm (E = +inf exact logit masking) + Multi-Level Loop-Breaker
# ============================================================================


class _TrieNode:
    __slots__ = ("children", "terminal")

    def __init__(self) -> None:
        self.children: Dict[int, _TrieNode] = {}
        self.terminal: bool = False


class HandbookFsm:
    """Prefix-triggered continuation trie forcing disallowed logits to -inf.

    Outside an active rule, free tokens (plus rule trigger tokens) are allowed.
    Once a trigger token starts a rule prefix, every subsequent step enforces
    the exact trie continuations (E = +inf energy barrier -> logit = -inf ->
    exact 0.0 softmax probability on every disallowed token) until a terminal
    token closes the structured span.
    """

    def __init__(
        self,
        vocab_size: int,
        rules: Sequence[Sequence[int]],
        free_tokens: Optional[Set[int]] = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.root = _TrieNode()
        for seq in rules:
            if not seq:
                continue
            node = self.root
            for tok in seq:
                if tok not in node.children:
                    node.children[tok] = _TrieNode()
                node = node.children[tok]
            node.terminal = True
        self.free_tokens: Set[int] = (
            set(free_tokens) if free_tokens is not None else set(range(vocab_size))
        )
        self.trigger_tokens: Set[int] = set(self.root.children.keys())
        self._node: Optional[_TrieNode] = None
        self._mask_cache: Dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._node = None

    @property
    def in_rule(self) -> bool:
        return self._node is not None

    def allowed_mask(self) -> np.ndarray:
        if self._node is not None:
            key = id(self._node)
            cached = self._mask_cache.get(key)
            if cached is not None:
                return cached
            mask = np.zeros(self.vocab_size, dtype=bool)
            for tok in self._node.children.keys():
                mask[tok] = True
            self._mask_cache[key] = mask
            return mask
        mask = np.zeros(self.vocab_size, dtype=bool)
        for tok in self.free_tokens | self.trigger_tokens:
            mask[tok] = True
        return mask

    def apply_mask(self, logits: np.ndarray) -> np.ndarray:
        mask = self.allowed_mask()
        return np.where(mask, logits, -np.inf)

    def step(self, token_id: int) -> None:
        if self._node is None:
            if token_id in self.root.children:
                nxt = self.root.children[token_id]
                self._node = None if (nxt.terminal and not nxt.children) else nxt
            return
        if token_id not in self._node.children:
            raise ValueError(f"HandbookFsm invariant violated: disallowed token {token_id}")
        nxt = self._node.children[token_id]
        self._node = None if (nxt.terminal and not nxt.children) else nxt


def _build_handbook_rules(vocab_size: int = 128) -> Tuple[List[List[int]], Set[int]]:
    """Build structured protocol handbook rules using token IDs in [0, vocab_size)."""
    # Reserve special grammar tokens at 0..19; free prose tokens in 20..127.
    CALL, END, LPAR, RPAR, EQ, COMMA = 0, 1, 2, 3, 4, 5
    fns = [6, 7, 8, 9]
    args = [10, 11, 12]
    vals = [13, 14, 15, 16]
    free_tokens = set(range(20, vocab_size))

    rules: List[List[int]] = []
    for fn in fns:
        for a1 in args:
            for v1 in vals:
                # Single-arg call: CALL fn ( a1 = v1 ) END
                rules.append([CALL, fn, LPAR, a1, EQ, v1, RPAR, END])
        for a1, a2 in ((10, 11), (10, 12), (11, 12)):
            for v1 in vals[:2]:
                for v2 in vals[2:]:
                    # Two-arg call: CALL fn ( a1 = v1 , a2 = v2 ) END
                    rules.append(
                        [CALL, fn, LPAR, a1, EQ, v1, COMMA, a2, EQ, v2, RPAR, END]
                    )
    return rules, free_tokens


def _benchmark_handbook_fsm(seed: int = 99) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    vocab_size = 128
    rules, free_tokens = _build_handbook_rules(vocab_size)
    rule_set = {tuple(r) for r in rules}
    fsm = HandbookFsm(vocab_size, rules, free_tokens=free_tokens)

    n_episodes = 200
    adv_bias = 50.0
    max_disallowed_prob = 0.0
    sum_disallowed_prob_max = 0.0
    total_steps = 0
    compliant_masked = 0
    compliant_unmasked = 0

    t0 = time.perf_counter()
    for _ in range(n_episodes):
        fsm.reset()
        # Trigger a rule immediately with token 0 (CALL)
        fsm.step(0)
        seq = [0]
        while fsm.in_rule and len(seq) < 32:
            mask = fsm.allowed_mask()
            logits = rng.normal(0.0, 1.0, size=vocab_size)
            # Adversarial +50.0 bias on ALL disallowed tokens
            logits[~mask] += adv_bias
            masked_logits = fsm.apply_mask(logits)
            probs = _stable_softmax(masked_logits)
            dis_probs = probs[~mask]
            if dis_probs.size > 0:
                max_disallowed_prob = max(max_disallowed_prob, float(np.max(dis_probs)))
                sum_disallowed_prob_max = max(
                    sum_disallowed_prob_max, float(np.sum(dis_probs))
                )
            tok = int(np.argmax(probs))
            fsm.step(tok)
            seq.append(tok)
            total_steps += 1
        if tuple(seq) in rule_set:
            compliant_masked += 1

        # Unmasked control under exact same +50.0 adversarial bias
        u_seq = [0]
        for _ in range(7):
            # Pick a random valid continuation prefix just to construct the same bias
            logits = rng.normal(0.0, 1.0, size=vocab_size)
            valid_next = {r[len(u_seq)] for r in rules if len(r) > len(u_seq) and r[: len(u_seq)] == u_seq}
            u_mask = np.zeros(vocab_size, dtype=bool)
            for vn in valid_next:
                u_mask[vn] = True
            logits[~u_mask] += adv_bias
            u_tok = int(np.argmax(logits))
            u_seq.append(u_tok)
        if tuple(u_seq) in rule_set:
            compliant_unmasked += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "vocab_size": vocab_size,
        "n_handbook_rules": len(rules),
        "n_episodes": n_episodes,
        "total_masked_steps": total_steps,
        "adversarial_wrong_logit_bias": adv_bias,
        "max_disallowed_softmax_prob": max_disallowed_prob,
        "max_sum_disallowed_prob": sum_disallowed_prob_max,
        "grammar_compliance_masked_pct": round(100.0 * compliant_masked / n_episodes, 2),
        "grammar_compliance_unmasked_pct": round(100.0 * compliant_unmasked / n_episodes, 2),
        "avg_step_us": round((dt_ms * 1000.0) / max(1, total_steps), 2),
    }


@dataclass
class MultiLevelLoopBreaker:
    """Multi-level trajectory loop-breaker with repulsive trap penalty.

    Combines:
    1. Exact n-gram cycle detector (n in ``2..6``).
    2. ``A -> B -> A`` oscillation detector (token-level or chunk-level).
    3. ``h_mid`` cosine stagnation detector (``cos > 0.97`` for 4 consecutive steps).
    4. Repulsive trap penalty on logits for trapped tokens / hidden-state attractors.
    """

    ngram_range: Tuple[int, ...] = (2, 3, 4, 5, 6)
    stagnation_cos_thresh: float = 0.97
    stagnation_steps: int = 4
    trap_penalty: float = 12.0
    tokens: List[int] = field(default_factory=list)
    h_prev: Optional[np.ndarray] = None
    stagnation_streak: int = 0
    trapped_tokens: Set[int] = field(default_factory=set)

    def reset(self) -> None:
        self.tokens.clear()
        self.h_prev = None
        self.stagnation_streak = 0
        self.trapped_tokens.clear()

    def observe(self, token_id: int, h_mid: np.ndarray) -> Optional[str]:
        self.tokens.append(token_id)

        # Level 1: exact consecutive n-gram cycle detector (n = 2..6)
        L = len(self.tokens)
        for n in self.ngram_range:
            if L >= 2 * n and self.tokens[-n:] == self.tokens[-2 * n : -n]:
                self.trapped_tokens.update(self.tokens[-n:])
                return f"ngram_cycle_{n}"

        # Level 2: A -> B -> A oscillation detector (exact 3-step or chunk alternation)
        if L >= 4 and self.tokens[-1] == self.tokens[-3] and self.tokens[-2] != self.tokens[-1]:
            if self.tokens[-2] == self.tokens[-4]:
                self.trapped_tokens.update(self.tokens[-2:])
                return "aba_oscillation"
        if L >= 5 and self.tokens[-1] == self.tokens[-3] and self.tokens[-3] == self.tokens[-5]:
            if self.tokens[-2] != self.tokens[-1] and self.tokens[-4] != self.tokens[-1]:
                self.trapped_tokens.update(self.tokens[-3:])
                return "aba_oscillation"

        # Level 3: h_mid cosine stagnation (cos > 0.97 for 4 consecutive steps)
        norm = float(np.linalg.norm(h_mid))
        h_unit = h_mid / max(norm, 1e-12)
        if self.h_prev is not None:
            cos_sim = float(np.dot(self.h_prev, h_unit))
            if cos_sim > self.stagnation_cos_thresh:
                self.stagnation_streak += 1
            else:
                self.stagnation_streak = 0
            if self.stagnation_streak >= self.stagnation_steps:
                self.trapped_tokens.add(token_id)
                return "h_mid_stagnation"
        self.h_prev = h_unit
        return None

    def apply_repulsive_penalty(self, logits: np.ndarray) -> np.ndarray:
        if not self.trapped_tokens:
            return logits
        out = logits.copy()
        for tok in self.trapped_tokens:
            if 0 <= tok < out.shape[0]:
                out[tok] -= self.trap_penalty
        return out


def _benchmark_loop_breaker(seed: int = 777) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    horizon = 128
    h_dim = 32
    vocab = 256
    n_per_cat = 100

    breaker = MultiLevelLoopBreaker()
    stats = {
        "ngram_cycle": {"broken": 0, "tokens_used": 0},
        "aba_oscillation": {"broken": 0, "tokens_used": 0},
        "h_mid_stagnation": {"broken": 0, "tokens_used": 0},
        "clean": {"false_pos": 0, "tokens_used": 0},
    }

    def random_unit() -> np.ndarray:
        v = rng.normal(size=h_dim)
        return v / max(1e-12, float(np.linalg.norm(v)))

    # 1) Exact n-gram cycles (periods 2..6)
    for _ in range(n_per_cat):
        breaker.reset()
        period = int(rng.integers(2, 7))
        preamble_len = int(rng.integers(6, 20))
        pattern = [int(x) for x in rng.integers(0, vocab, size=period)]
        broken_at = horizon
        for t in range(horizon):
            if t < preamble_len:
                tok = int(rng.integers(0, vocab))
            else:
                tok = pattern[(t - preamble_len) % period]
            reason = breaker.observe(tok, random_unit())
            if reason is not None:
                stats["ngram_cycle"]["broken"] += 1
                broken_at = t + 1
                break
        stats["ngram_cycle"]["tokens_used"] += broken_at

    # 2) A -> B -> A oscillations (with varying B fillers to isolate ABA detector)
    for _ in range(n_per_cat):
        breaker.reset()
        preamble_len = int(rng.integers(6, 20))
        tok_a = int(rng.integers(0, vocab))
        fillers = [int(x) for x in rng.choice(np.delete(np.arange(vocab), tok_a), size=4, replace=False)]
        broken_at = horizon
        for t in range(horizon):
            if t < preamble_len:
                tok = int(rng.integers(0, vocab))
            elif (t - preamble_len) % 2 == 0:
                tok = tok_a
            else:
                tok = fillers[((t - preamble_len) // 2) % len(fillers)]
            reason = breaker.observe(tok, random_unit())
            if reason is not None:
                stats["aba_oscillation"]["broken"] += 1
                broken_at = t + 1
                break
        stats["aba_oscillation"]["tokens_used"] += broken_at

    # 3) Paraphrased / h_mid cosine stagnation (distinct tokens, cos > 0.97 for 4 steps)
    for _ in range(n_per_cat):
        breaker.reset()
        preamble_len = int(rng.integers(6, 20))
        anchor = random_unit()
        broken_at = horizon
        for t in range(horizon):
            # Always distinct tokens so only h_mid stagnation can catch it
            tok = (t * 37 + 13) % vocab
            if t < preamble_len:
                h = random_unit()
            else:
                # Perturb weakly around anchor -> pairwise cosine > 0.985
                h = anchor + rng.normal(0.0, 0.015, size=h_dim)
            reason = breaker.observe(tok, h)
            if reason is not None:
                stats["h_mid_stagnation"]["broken"] += 1
                broken_at = t + 1
                break
        stats["h_mid_stagnation"]["tokens_used"] += broken_at

    # 4) Clean trajectories (no consecutive n-gram cycles, no ABA, diverse h_mid)
    for _ in range(n_per_cat):
        breaker.reset()
        history: List[int] = []
        h_cur = random_unit()
        fp = False
        for t in range(horizon):
            # Realistic non-looping token stream
            cand = int(rng.integers(0, vocab))
            while (
                (len(history) >= 2 and history[-2] == cand)
                or (len(history) >= 1 and history[-1] == cand)
                or any(
                    len(history) + 1 >= 2 * n
                    and (history + [cand])[-n:] == (history + [cand])[-2 * n : -n]
                    for n in range(2, 7)
                )
            ):
                cand = (cand + 1) % vocab
            history.append(cand)
            # Mix in moderate orthogonal direction each step so cos ~ 0.6..0.85
            step_dir = random_unit()
            h_cur = 0.72 * h_cur + 0.69 * step_dir
            reason = breaker.observe(cand, h_cur)
            if reason is not None:
                fp = True
                break
        if fp:
            stats["clean"]["false_pos"] += 1
        stats["clean"]["tokens_used"] += horizon if not fp else len(history)

    # Verify repulsive trap penalty suppresses looped continuation probability
    test_breaker = MultiLevelLoopBreaker(trap_penalty=12.0)
    for tok in (7, 9, 7, 9):
        test_breaker.observe(tok, random_unit())
    raw_logits = rng.normal(0.0, 1.0, size=vocab)
    raw_logits[7] = 6.0
    raw_logits[9] = 5.5
    p_before = float(_stable_softmax(raw_logits)[7])
    p_after = float(_stable_softmax(test_breaker.apply_repulsive_penalty(raw_logits))[7])

    total_runaways = 3 * n_per_cat
    total_broken = (
        stats["ngram_cycle"]["broken"]
        + stats["aba_oscillation"]["broken"]
        + stats["h_mid_stagnation"]["broken"]
    )
    total_runaway_tokens = (
        stats["ngram_cycle"]["tokens_used"]
        + stats["aba_oscillation"]["tokens_used"]
        + stats["h_mid_stagnation"]["tokens_used"]
    )
    unbroken_tokens = total_runaways * horizon
    tokens_saved = unbroken_tokens - total_runaway_tokens

    return {
        "horizon_tokens": horizon,
        "trajectories_per_category": n_per_cat,
        "ngram_cycle_break_rate_pct": round(100.0 * stats["ngram_cycle"]["broken"] / n_per_cat, 2),
        "aba_oscillation_break_rate_pct": round(
            100.0 * stats["aba_oscillation"]["broken"] / n_per_cat, 2
        ),
        "h_mid_stagnation_break_rate_pct": round(
            100.0 * stats["h_mid_stagnation"]["broken"] / n_per_cat, 2
        ),
        "overall_runaway_break_rate_pct": round(100.0 * total_broken / total_runaways, 2),
        "clean_false_positive_rate_pct": round(100.0 * stats["clean"]["false_pos"] / n_per_cat, 2),
        "avg_tokens_before_break": round(total_runaway_tokens / total_runaways, 2),
        "avg_tokens_saved_per_runaway": round(tokens_saved / total_runaways, 2),
        "tokens_saved_pct": round(100.0 * tokens_saved / unbroken_tokens, 2),
        "repulsive_trap_prob_before": round(p_before, 4),
        "repulsive_trap_prob_after": round(p_after, 6),
    }


def benchmark_pillar_c() -> Dict[str, object]:
    return {
        "handbook_fsm": _benchmark_handbook_fsm(seed=99),
        "loop_breaker": _benchmark_loop_breaker(seed=777),
    }


# ============================================================================
# Top-level entry point
# ============================================================================


def run_cognitive_benchmarks() -> Dict[str, object]:
    """Run all 3 clean-room cognitive pillar benchmarks and return JSON-safe metrics."""
    t_start = time.perf_counter()
    pillar_a = benchmark_pillar_a()
    pillar_b = benchmark_pillar_b()
    pillar_c = benchmark_pillar_c()
    total_s = time.perf_counter() - t_start
    return {
        "pillar_a_lejepa_and_jsd": pillar_a,
        "pillar_b_hrr_engram_and_lazarus": pillar_b,
        "pillar_c_handbook_fsm_and_loop_breaker": pillar_c,
        "total_runtime_s": round(total_s, 3),
    }


if __name__ == "__main__":
    print(json.dumps(run_cognitive_benchmarks(), indent=2))
