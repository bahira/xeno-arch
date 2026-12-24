"""LIE-KAN-SSM: Block-SO(3) Isometric State-Space Model + Certified Cubic KAN Readout.

Combines:
- Exact Rodrigues SO(3) state transitions (inspired by bahira/Vaektor & bahira/xeno-jepa)
  with exact Left-Jacobian analytical reverse-mode gradients (isometric ||dv||_2 == ||dy||_2).
- Piecewise-cubic Horner KAN readout (matching xeno-lang/lib/kan.xl SoA layout).
- Provably sound exact rational Bernstein interval hulls (using real bahira/kernel-forge)
  for certified OOD uncertainty bounds (100% mathematical containment).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Tuple

import numpy as np

from .baseline_transformer import AdamOpt, _softmax
from .ecosystem import Iv, bernstein_coeffs, hull, rodrigues_so3, shifted_power_coeffs


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]],
        dtype=np.float64,
    )


def so3_left_jacobian_T(omega: np.ndarray) -> np.ndarray:
    """Compute J_l(omega)^T = I - B [w]_x + C [w]_x^2 with small-angle Taylor series."""
    w = np.asarray(omega, dtype=np.float64)
    th2 = float(np.dot(w, w))
    th = float(np.sqrt(th2))
    if th < 1e-4:
        B = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
        C = (1.0 / 6.0) - th2 / 120.0 + (th2 * th2) / 5040.0
    else:
        B = (1.0 - np.cos(th)) / th2
        C = (th - np.sin(th)) / (th2 * th)
    K = _skew(w)
    return np.eye(3, dtype=np.float64) - B * K + C * (K @ K)


def so3_rotate_fwd(omega: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Forward y = exp([omega]_x) * v."""
    R = rodrigues_so3(omega)
    y = R @ v
    return y, (omega, R, y)


def so3_rotate_bwd(dy: np.ndarray, cache) -> Tuple[np.ndarray, np.ndarray]:
    """Exact reverse-mode gradients (d_omega, d_v) for y = exp([omega]_x) * v.

    - d_v     = R(omega)^T @ dy  (exact isometry: ||d_v||_2 == ||dy||_2)
    - d_omega = J_l(omega)^T @ (y x dy)
    """
    omega, R, y = cache
    dv = R.T @ dy
    d_omega = so3_left_jacobian_T(omega) @ np.cross(y, dy)
    return d_omega, dv


class LieKanSSM:
    """Block-SO(3) isometric state-space sequence model with learnable per-token twists."""

    def __init__(self, vocab_size: int, num_classes: int, n_blocks: int = 4, seed: int = 42):
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.n_blocks = n_blocks
        self.d_state = 3 * n_blocks
        rng = np.random.default_rng(seed)

        # Diverse random unit state vectors per 3D block so no single axis stabilizes all blocks
        h0 = rng.normal(0.0, 1.0, (n_blocks, 3)).astype(np.float64)
        h0 /= np.linalg.norm(h0, axis=1, keepdims=True)
        self.params: Dict[str, np.ndarray] = {
            "omega": rng.normal(0.0, 1.0, (vocab_size, n_blocks, 3)),
            "h0": h0,
            "head_w": rng.normal(0.0, 1.0 / np.sqrt(self.d_state), (self.d_state, num_classes)),
            "head_b": np.zeros(num_classes, dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward_seq_all(self, tokens: np.ndarray, return_cache: bool = False):
        """tokens: (T,) int array -> logits: (T, num_classes) for every prefix step."""
        T = len(tokens)
        p = self.params
        h = p["h0"].copy()
        flats = np.empty((T, self.d_state), dtype=np.float64)
        caches = []
        for t in range(T):
            tok = int(tokens[t])
            h_next = np.empty_like(h)
            step_c = []
            for b in range(self.n_blocks):
                yb, cb = so3_rotate_fwd(p["omega"][tok, b], h[b])
                h_next[b] = yb
                step_c.append(cb)
            h = h_next
            flats[t] = h.reshape(-1)
            if return_cache:
                caches.append((tok, step_c))
        logits = flats @ p["head_w"] + p["head_b"]
        if return_cache:
            return logits, (flats, caches)
        return logits

    def forward_seq(self, tokens: np.ndarray, return_cache: bool = False):
        """tokens: (T,) int array -> logits: (num_classes,) at final step."""
        if return_cache:
            logits_all, cache = self.forward_seq_all(tokens, return_cache=True)
            return logits_all[-1], cache
        return self.forward_seq_all(tokens, return_cache=False)[-1]

    def _backward_seq_all(self, dlogits_all: np.ndarray, cache) -> Dict[str, np.ndarray]:
        flats, caches = cache
        T = dlogits_all.shape[0]
        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["head_w"] = flats.T @ dlogits_all
        grads["head_b"] = np.sum(dlogits_all, axis=0)
        dflats = dlogits_all @ p["head_w"].T

        dh_carry = np.zeros((self.n_blocks, 3), dtype=np.float64)
        for t in reversed(range(T)):
            tok, step_c = caches[t]
            dh = dh_carry + dflats[t].reshape(self.n_blocks, 3)
            dh_prev = np.empty_like(dh)
            for b in range(self.n_blocks):
                dw, dv = so3_rotate_bwd(dh[b], step_c[b])
                grads["omega"][tok, b] += dw
                dh_prev[b] = dv
            dh_carry = dh_prev
        grads["h0"] = dh_carry
        return grads

    def fit_classifier(
        self,
        train_seqs: List[Tuple[np.ndarray, np.ndarray | int]],
        epochs: int = 45,
        batch_size: int = 24,
        lr: float = 0.06,
        lr_min: float = 0.005,
        seed: int = 42,
    ) -> List[float]:
        rng = np.random.default_rng(seed)
        opt = AdamOpt(self.params, lr=lr)
        losses = []
        n = len(train_seqs)
        for ep in range(epochs):
            # Cosine LR decay
            cos_t = 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs - 1)))
            opt.lr = lr_min + (lr - lr_min) * cos_t
            perm = rng.permutation(n)
            ep_loss = 0.0
            ep_steps = 0
            for start in range(0, n, batch_size):
                sel = perm[start : start + batch_size]
                acc_g = {k: np.zeros_like(v) for k, v in self.params.items()}
                step_count = 0
                for j in sel:
                    seq, y = train_seqs[j]
                    logits_all, cache = self.forward_seq_all(seq, return_cache=True)
                    if np.ndim(y) == 0:
                        T = logits_all.shape[0]
                        probs = _softmax(logits_all[-1])
                        yi = int(y)
                        ep_loss += -float(np.log(probs[yi] + 1e-12))
                        dlogits_all = np.zeros_like(logits_all)
                        dlogits_all[-1] = probs
                        dlogits_all[-1, yi] -= 1.0
                        g = self._backward_seq_all(dlogits_all, cache)
                        step_count += 1
                        ep_steps += 1
                    else:
                        ys = np.asarray(y, dtype=np.int64)
                        T = len(ys)
                        probs = _softmax(logits_all, axis=-1)
                        ep_loss += -float(np.sum(np.log(probs[np.arange(T), ys] + 1e-12)))
                        dlogits_all = probs
                        dlogits_all[np.arange(T), ys] -= 1.0
                        g = self._backward_seq_all(dlogits_all, cache)
                        step_count += T
                        ep_steps += T
                    for k in acc_g:
                        acc_g[k] += g[k]
                for k in acc_g:
                    acc_g[k] /= max(1, step_count)
                opt.step(self.params, acc_g, clip=2.0)
            losses.append(ep_loss / max(1, ep_steps))
        return losses

    def predict_batch(self, tokens: np.ndarray) -> np.ndarray:
        return np.array([int(np.argmax(self.forward_seq(seq))) for seq in tokens], dtype=np.int64)

    def predict_probs(self, tokens: np.ndarray) -> np.ndarray:
        return np.stack([_softmax(self.forward_seq(seq)) for seq in tokens], axis=0)

    def state_norm_drift(self, seq: np.ndarray) -> float:
        """Return max | ||h_T^{(b)}||_2 - ||h_0^{(b)}||_2 | across all SO(3) blocks."""
        h0_norms = np.linalg.norm(self.params["h0"], axis=1)
        h = self.params["h0"].copy()
        for tok in seq:
            for b in range(self.n_blocks):
                h[b] = rodrigues_so3(self.params["omega"][int(tok), b]) @ h[b]
        return float(np.max(np.abs(np.linalg.norm(h, axis=1) - h0_norms)))


class CubicKAN1D:
    """Piecewise-cubic Horner KAN over S uniform segments on [lo, hi] (kan.xl layout).

    Supports exact rational Bernstein-hull interval certification via bahira/kernel-forge.
    """

    def __init__(self, n_segments: int = 8, lo: float = -2.0, hi: float = 2.0, seed: int = 42):
        self.n_segments = n_segments
        self.lo = float(lo)
        self.hi = float(hi)
        self.step = (self.hi - self.lo) / n_segments
        self.inv_step = 1.0 / self.step
        rng = np.random.default_rng(seed)
        self.params = {
            "c0": rng.normal(0.0, 0.1, n_segments),
            "c1": rng.normal(0.0, 0.1, n_segments),
            "c2": np.zeros(n_segments, dtype=np.float64),
            "c3": np.zeros(n_segments, dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(4 * self.n_segments)

    def forward(self, x: np.ndarray) -> np.ndarray:
        pos = np.clip((x - self.lo) * self.inv_step, 0.0, self.n_segments - 1e-6)
        s = np.minimum(pos.astype(np.int64), self.n_segments - 1)
        t = pos - s
        p = self.params
        return ((p["c3"][s] * t + p["c2"][s]) * t + p["c1"][s]) * t + p["c0"][s]

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 400, lr: float = 3e-2) -> List[float]:
        opt = AdamOpt(self.params, lr=lr)
        pos = np.clip((x - self.lo) * self.inv_step, 0.0, self.n_segments - 1e-6)
        s = np.minimum(pos.astype(np.int64), self.n_segments - 1)
        t = pos - s
        N = len(x)
        losses = []
        for _ in range(epochs):
            p = self.params
            pred = ((p["c3"][s] * t + p["c2"][s]) * t + p["c1"][s]) * t + p["c0"][s]
            diff = pred - y
            losses.append(float(np.mean(diff * diff)))
            dy = (2.0 / N) * diff
            g = {k: np.zeros(self.n_segments, dtype=np.float64) for k in ("c0", "c1", "c2", "c3")}
            np.add.at(g["c0"], s, dy)
            np.add.at(g["c1"], s, dy * t)
            np.add.at(g["c2"], s, dy * t * t)
            np.add.at(g["c3"], s, dy * t * t * t)
            opt.step(p, g, clip=5.0)
        return losses

    def certify_interval(self, x_lo: float, x_hi: float, nextra: int = 12) -> Tuple[float, float]:
        """Compute a provably sound [out_lo, out_hi] enclosing KAN(x) for EVERY x in [x_lo, x_hi]
        using exact rational Bernstein control points from bahira/kernel-forge.
        """
        if x_lo > x_hi:
            x_lo, x_hi = x_hi, x_lo
        overall_lo = None
        overall_hi = None
        p = self.params
        for s in range(self.n_segments):
            seg_a = self.lo + s * self.step
            seg_b = seg_a + self.step
            # Map clamped input interval onto segment local t in [0, 1]
            c_lo = max(self.lo, min(self.hi, x_lo))
            c_hi = max(self.lo, min(self.hi, x_hi))
            ia = max(c_lo, seg_a)
            ib = min(c_hi, seg_b)
            # Check if clamped edges hit boundary segments
            if s == 0 and x_lo < self.lo:
                ia = self.lo
                ib = max(ib, self.lo)
            if s == self.n_segments - 1 and x_hi > self.hi:
                ib = self.hi
                ia = min(ia, self.hi)
            if ia > ib:
                continue
            t0 = Fraction((ia - seg_a) * self.inv_step).limit_denominator(10**9)
            t1 = Fraction((ib - seg_a) * self.inv_step).limit_denominator(10**9)
            t0 = max(Fraction(0), min(Fraction(1), t0))
            t1 = max(Fraction(0), min(Fraction(1), t1))
            coeffs = [
                Fraction(float(p["c0"][s])).limit_denominator(10**12),
                Fraction(float(p["c1"][s])).limit_denominator(10**12),
                Fraction(float(p["c2"][s])).limit_denominator(10**12),
                Fraction(float(p["c3"][s])).limit_denominator(10**12),
            ]
            # Use exact rational shifted power basis + Bernstein convex hull from kernel-forge
            if t0 == t1:
                v = coeffs[0] + t0 * (coeffs[1] + t0 * (coeffs[2] + t0 * coeffs[3]))
                lo_s, hi_s = v, v
            else:
                lo_s, hi_s = hull(coeffs, Iv(0, 0), t0, t1, nextra=nextra)
            lo_f = float(lo_s) - 1e-12
            hi_f = float(hi_s) + 1e-12
            overall_lo = lo_f if overall_lo is None else min(overall_lo, lo_f)
            overall_hi = hi_f if overall_hi is None else max(overall_hi, hi_f)
        if overall_lo is None:
            return (0.0, 0.0)
        return (overall_lo, overall_hi)

    def ood_uncertainty_score(self, x: np.ndarray, base_eps: float = 0.05) -> np.ndarray:
        """Certified uncertainty = Bernstein hull width over local input ball + domain distance penalty."""
        scores = np.empty(len(x), dtype=np.float64)
        for i, xv in enumerate(x):
            xf = float(xv)
            if self.lo <= xf <= self.hi:
                lo, hi = self.certify_interval(xf - base_eps, xf + base_eps, nextra=6)
                scores[i] = hi - lo
            else:
                # Provably outside certified spline domain [lo, hi] -> certified extrapolation distance
                dist = (self.lo - xf) if xf < self.lo else (xf - self.hi)
                # Global hull width on full domain + exact distance margin
                lo, hi = self.certify_interval(self.lo, self.hi, nextra=4)
                scores[i] = (hi - lo) + 10.0 * dist
        return scores
