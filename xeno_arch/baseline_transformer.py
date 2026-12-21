"""StdTransformer: Fair parameter-matched Pre-LN 2-layer causal Transformer baseline.

Exact vectorized NumPy forward/backward passes + Adam optimizer.
Uses standard sinusoidal positional encodings, GELU FFN, and dense causal self-attention.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(u))


def _gelu_grad(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x * x)
    dg = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
    return dy * dg


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xm)
    return e / np.sum(e, axis=axis, keepdims=True)


def _ln_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = xc * inv
    return xh * g + b, (xh, inv, g)


def _ln_bwd(dy: np.ndarray, cache):
    xh, inv, g = cache
    dg = np.sum(dy * xh, axis=tuple(range(dy.ndim - 1)))
    db = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    dxh = dy * g
    m1 = np.mean(dxh, axis=-1, keepdims=True)
    m2 = np.mean(dxh * xh, axis=-1, keepdims=True)
    dx = inv * (dxh - m1 - xh * m2)
    return dx, dg, db


def sinusoidal_pe(max_len: int, d_model: int) -> np.ndarray:
    pe = np.zeros((max_len, d_model), dtype=np.float64)
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    div = np.exp(np.arange(0, d_model, 2, dtype=np.float64) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div[: d_model // 2])
    return pe


class AdamOpt:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], clip: float = 1.0) -> None:
        self.t += 1
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        scale = min(1.0, clip / (norm + 1e-12))
        b1c = 1.0 - self.beta1 ** self.t
        b2c = 1.0 - self.beta2 ** self.t
        for k, p in params.items():
            g = grads[k] * scale
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            mh = self.m[k] / b1c
            vh = self.v[k] / b2c
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


class StdTransformer:
    """Compact Pre-LN causal Transformer supporting token sequence classification & regression."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 24,
        n_heads: int = 2,
        d_ff: int = 48,
        n_layers: int = 2,
        max_len: int = 128,
        seed: int = 42,
    ):
        assert d_model % n_heads == 0
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.max_len = max_len
        self.pe = sinusoidal_pe(max_len, d_model)

        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        sf = 1.0 / np.sqrt(d_ff)
        self.params: Dict[str, np.ndarray] = {
            "emb": rng.normal(0, 0.2, (vocab_size, d_model)),
            "ln_f_g": np.ones(d_model),
            "ln_f_b": np.zeros(d_model),
            "head_w": rng.normal(0, s, (d_model, num_classes)),
            "head_b": np.zeros(num_classes),
        }
        for i in range(n_layers):
            self.params[f"l{i}_ln1_g"] = np.ones(d_model)
            self.params[f"l{i}_ln1_b"] = np.zeros(d_model)
            self.params[f"l{i}_wq"] = rng.normal(0, s, (d_model, d_model))
            self.params[f"l{i}_wk"] = rng.normal(0, s, (d_model, d_model))
            self.params[f"l{i}_wv"] = rng.normal(0, s, (d_model, d_model))
            self.params[f"l{i}_wo"] = rng.normal(0, s, (d_model, d_model))
            self.params[f"l{i}_ln2_g"] = np.ones(d_model)
            self.params[f"l{i}_ln2_b"] = np.zeros(d_model)
            self.params[f"l{i}_w1"] = rng.normal(0, s, (d_model, d_ff))
            self.params[f"l{i}_b1"] = np.zeros(d_ff)
            self.params[f"l{i}_w2"] = rng.normal(0, sf, (d_ff, d_model))
            self.params[f"l{i}_b2"] = np.zeros(d_model)

    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward_logits_all(self, tokens: np.ndarray, return_cache: bool = False):
        """tokens: (B, T) int array -> logits: (B, T, num_classes) at all positions."""
        B, T = tokens.shape
        x = self.params["emb"][tokens] + self.pe[:T][None, :, :]
        caches = []
        mask = np.triu(np.full((T, T), -1e9), k=1)[None, None, :, :]
        scale = 1.0 / np.sqrt(self.d_head)

        for i in range(self.n_layers):
            p = self.params
            h1, ln1_c = _ln_fwd(x, p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"])
            q = (h1 @ p[f"l{i}_wq"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            k = (h1 @ p[f"l{i}_wk"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            v = (h1 @ p[f"l{i}_wv"]).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) * scale + mask
            attn = _softmax(scores, axis=-1)
            ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            ao = ctx @ p[f"l{i}_wo"]
            x1 = x + ao

            h2, ln2_c = _ln_fwd(x1, p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"])
            z1 = h2 @ p[f"l{i}_w1"] + p[f"l{i}_b1"]
            a1 = _gelu(z1)
            fo = a1 @ p[f"l{i}_w2"] + p[f"l{i}_b2"]
            x = x1 + fo
            if return_cache:
                caches.append((ln1_c, h1, q, k, v, attn, ctx, ln2_c, h2, z1, a1))

        xf, lnf_c = _ln_fwd(x, self.params["ln_f_g"], self.params["ln_f_b"])
        logits = xf @ self.params["head_w"] + self.params["head_b"]
        if return_cache:
            return logits, (tokens, xf, lnf_c, caches)
        return logits

    def forward_logits(self, tokens: np.ndarray, return_cache: bool = False):
        """tokens: (B, T) int array -> logits: (B, num_classes) from final position."""
        if return_cache:
            logits_all, cache = self.forward_logits_all(tokens, return_cache=True)
            return logits_all[:, -1, :], cache
        return self.forward_logits_all(tokens, return_cache=False)[:, -1, :]

    def _backward_from_dlogits_all(self, dlogits_all: np.ndarray, cache) -> Dict[str, np.ndarray]:
        tokens, xf, lnf_c, caches = cache
        B, T = tokens.shape
        p = self.params
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}

        grads["head_w"] = np.einsum("btd,btc->dc", xf, dlogits_all)
        grads["head_b"] = np.sum(dlogits_all, axis=(0, 1))
        dxf = dlogits_all @ p["head_w"].T
        dx, grads["ln_f_g"], grads["ln_f_b"] = _ln_bwd(dxf, lnf_c)
        scale = 1.0 / np.sqrt(self.d_head)

        for i in reversed(range(self.n_layers)):
            ln1_c, h1, q, k, v, attn, ctx, ln2_c, h2, z1, a1 = caches[i]
            dfo = dx
            grads[f"l{i}_w2"] = np.einsum("btd,btf->df", a1, dfo)
            grads[f"l{i}_b2"] = np.sum(dfo, axis=(0, 1))
            da1 = dfo @ p[f"l{i}_w2"].T
            dz1 = _gelu_grad(z1, da1)
            grads[f"l{i}_w1"] = np.einsum("btd,btf->df", h2, dz1)
            grads[f"l{i}_b1"] = np.sum(dz1, axis=(0, 1))
            dh2 = dz1 @ p[f"l{i}_w1"].T
            dx1_ln, grads[f"l{i}_ln2_g"], grads[f"l{i}_ln2_b"] = _ln_bwd(dh2, ln2_c)
            dx1 = dx + dx1_ln

            dao = dx1
            grads[f"l{i}_wo"] = np.einsum("btd,bte->de", ctx, dao)
            dctx = (dao @ p[f"l{i}_wo"].T).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            dattn = dctx @ v.transpose(0, 1, 3, 2)
            dv = attn.transpose(0, 1, 3, 2) @ dctx
            dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True)) * scale
            dq = dscores @ k
            dk = dscores.transpose(0, 1, 3, 2) @ q

            dq_f = dq.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dk_f = dk.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dv_f = dv.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            grads[f"l{i}_wq"] = np.einsum("btd,bte->de", h1, dq_f)
            grads[f"l{i}_wk"] = np.einsum("btd,bte->de", h1, dk_f)
            grads[f"l{i}_wv"] = np.einsum("btd,bte->de", h1, dv_f)
            dh1 = dq_f @ p[f"l{i}_wq"].T + dk_f @ p[f"l{i}_wk"].T + dv_f @ p[f"l{i}_wv"].T
            dx_ln, grads[f"l{i}_ln1_g"], grads[f"l{i}_ln1_b"] = _ln_bwd(dh1, ln1_c)
            dx = dx1 + dx_ln

        np.add.at(grads["emb"], tokens, dx)
        return grads

    def fit_classifier(
        self,
        train_seqs: List[Tuple[np.ndarray, np.ndarray | int]],
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 4e-3,
        seed: int = 42,
    ) -> List[float]:
        """Train on variable-length token sequences grouped by length (supports prefix labels)."""
        rng = np.random.default_rng(seed)
        opt = AdamOpt(self.params, lr=lr)
        by_len: Dict[int, List[Tuple[np.ndarray, np.ndarray | int]]] = {}
        for s, y in train_seqs:
            by_len.setdefault(len(s), []).append((s, y))
        losses = []
        for _ in range(epochs):
            batches = []
            for L, items in by_len.items():
                idx = rng.permutation(len(items))
                for start in range(0, len(items), batch_size):
                    sel = idx[start : start + batch_size]
                    xs = np.stack([items[j][0] for j in sel], axis=0)
                    ys = np.stack([np.asarray(items[j][1], dtype=np.int64) for j in sel], axis=0)
                    batches.append((xs, ys))
            rng.shuffle(batches)
            ep_loss = 0.0
            total = 0
            for xs, ys in batches:
                logits_all, cache = self.forward_logits_all(xs, return_cache=True)
                B, T = xs.shape
                if ys.ndim == 1:
                    probs = _softmax(logits_all[:, -1, :], axis=-1)
                    loss = -float(np.sum(np.log(probs[np.arange(B), ys] + 1e-12)))
                    ep_loss += loss
                    total += B
                    dlogits_all = np.zeros_like(logits_all)
                    dlogits_all[:, -1, :] = probs
                    dlogits_all[np.arange(B), -1, ys] -= 1.0
                    dlogits_all /= B
                else:
                    probs = _softmax(logits_all, axis=-1)
                    bi = np.arange(B)[:, None]
                    ti = np.arange(T)[None, :]
                    loss = -float(np.sum(np.log(probs[bi, ti, ys] + 1e-12)))
                    ep_loss += loss
                    total += B * T
                    dlogits_all = probs
                    dlogits_all[bi, ti, ys] -= 1.0
                    dlogits_all /= (B * T)
                grads = self._backward_from_dlogits_all(dlogits_all, cache)
                opt.step(self.params, grads, clip=1.0)
            losses.append(ep_loss / max(1, total))
        return losses

    def predict_batch(self, tokens: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward_logits(tokens), axis=-1)

    def predict_probs(self, tokens: np.ndarray) -> np.ndarray:
        return _softmax(self.forward_logits(tokens), axis=-1)


class DenseMLP:
    """Compact 2-hidden-layer GELU MLP baseline for continuous dynamics & calibration."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0, np.sqrt(2.0 / in_dim), (in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "w2": rng.normal(0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)),
            "b2": np.zeros(hidden_dim),
            "w3": rng.normal(0, np.sqrt(1.0 / hidden_dim), (hidden_dim, out_dim)),
            "b3": np.zeros(out_dim),
        }

    def param_count(self) -> int:
        return int(sum(p.size for p in self.params.values()))

    def forward(self, x: np.ndarray, return_cache: bool = False):
        p = self.params
        z1 = x @ p["w1"] + p["b1"]
        a1 = _gelu(z1)
        z2 = a1 @ p["w2"] + p["b2"]
        a2 = _gelu(z2)
        y = a2 @ p["w3"] + p["b3"]
        if return_cache:
            return y, (x, z1, a1, z2, a2)
        return y

    def fit_regression(self, x: np.ndarray, y: np.ndarray, epochs: int = 300, lr: float = 5e-3) -> List[float]:
        opt = AdamOpt(self.params, lr=lr)
        losses = []
        N = x.shape[0]
        p = self.params
        for _ in range(epochs):
            pred, (xi, z1, a1, z2, a2) = self.forward(x, return_cache=True)
            diff = pred - y
            losses.append(float(np.mean(diff * diff)))
            dy = (2.0 / N) * diff
            g = {}
            g["w3"] = a2.T @ dy
            g["b3"] = np.sum(dy, axis=0)
            da2 = dy @ p["w3"].T
            dz2 = _gelu_grad(z2, da2)
            g["w2"] = a1.T @ dz2
            g["b2"] = np.sum(dz2, axis=0)
            da1 = dz2 @ p["w2"].T
            dz1 = _gelu_grad(z1, da1)
            g["w1"] = xi.T @ dz1
            g["b1"] = np.sum(dz1, axis=0)
            opt.step(p, g, clip=5.0)
        return losses
