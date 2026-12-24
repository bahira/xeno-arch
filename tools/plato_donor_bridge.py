#!/usr/bin/env python3
"""Cross-Model Plato's Key & Adjoint Donor Bridge (.plato v1).

Unifies rectangular orthogonal Procrustes alignment (supporting BOTH d_xeno <= d_donor
and d_xeno > d_donor), zero-rebuild adjoint retrieval against frozen donor banks
(Qwen2.5-0.5B, Qwen3-0.6B/0.8B, Jeeves-Small-95M, LFM2/LFM3), and SVD-projected
shared-vocabulary embedding transplant into XENO-Mini (640D).

Pure Python stdlib core (zero numpy/torch requirement); automatically uses PyTorch
GPU/linalg fast-paths when torch.Tensor inputs are supplied.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PLATO_MAGIC = b"PLATOV1\x00"
PLATO_HDR_FMT = "<8sIIIIffIIQQQ"
PLATO_HDR_BYTES = 64
assert struct.calcsize(PLATO_HDR_FMT) == PLATO_HDR_BYTES

CRC32C_POLY = 0x82F63B78


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (CRC32C_POLY if (crc & 1) else 0)
    return crc ^ 0xFFFFFFFF


@dataclass
class PlatoKey:
    d_xeno: int
    d_donor: int
    n_anchors: int
    scale_s: float
    orth_err: float
    mu_xeno: list[float]
    mu_donor: list[float]
    R: list[list[float]]  # shape (d_xeno, d_donor)
    flags: int = 0


def save_plato_v1(key: PlatoKey, path: Path) -> dict[str, Any]:
    """Serialize a PlatoKey into the 64B-header CRC32C-verified .plato v1 format."""
    if len(key.mu_xeno) != key.d_xeno or len(key.mu_donor) != key.d_donor:
        raise ValueError("Mean vector shape mismatch")
    if len(key.R) != key.d_xeno or any(len(row) != key.d_donor for row in key.R):
        raise ValueError("Rotation matrix R shape mismatch")

    flat_r = [v for row in key.R for v in row]
    payload = (
        struct.pack(f"<{key.d_xeno}f", *key.mu_xeno)
        + struct.pack(f"<{key.d_donor}f", *key.mu_donor)
        + struct.pack(f"<{len(flat_r)}f", *flat_r)
    )
    crc = crc32c(payload)
    hdr = struct.pack(
        PLATO_HDR_FMT,
        PLATO_MAGIC,
        key.d_xeno,
        key.d_donor,
        key.n_anchors,
        key.flags,
        float(key.scale_s),
        float(key.orth_err),
        crc,
        0,
        len(payload),
        0,
        0,
    )
    assert len(hdr) == PLATO_HDR_BYTES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + payload)
    return {
        "path": str(path),
        "file_bytes": len(hdr) + len(payload),
        "crc32c": f"{crc:08x}",
        "d_xeno": key.d_xeno,
        "d_donor": key.d_donor,
    }


def load_plato_v1(path: Path) -> PlatoKey:
    """Load and CRC32C-verify a .plato v1 container; raises ValueError on tamper."""
    raw = path.read_bytes()
    if len(raw) < PLATO_HDR_BYTES:
        raise ValueError("Truncated .plato header")
    (
        magic, d_xeno, d_donor, n_anchors, flags, scale_s, orth_err,
        hdr_crc, _pad0, payload_bytes, _pad1, _pad2,
    ) = struct.unpack(PLATO_HDR_FMT, raw[:PLATO_HDR_BYTES])
    if magic != PLATO_MAGIC:
        raise ValueError(f"Invalid .plato magic: {magic!r}")
    want_bytes = (d_xeno + d_donor + d_xeno * d_donor) * 4
    if payload_bytes != want_bytes or len(raw) != PLATO_HDR_BYTES + payload_bytes:
        raise ValueError(f"Payload size mismatch: got={len(raw) - PLATO_HDR_BYTES} hdr={payload_bytes} want={want_bytes}")
    payload = raw[PLATO_HDR_BYTES:]
    got_crc = crc32c(payload)
    if got_crc != hdr_crc:
        raise ValueError(f"CRC32C integrity failure: got={got_crc:08x} expected={hdr_crc:08x}")

    off = 0
    mu_xeno = list(struct.unpack_from(f"<{d_xeno}f", payload, off)); off += d_xeno * 4
    mu_donor = list(struct.unpack_from(f"<{d_donor}f", payload, off)); off += d_donor * 4
    flat_r = struct.unpack_from(f"<{d_xeno * d_donor}f", payload, off)
    R = [list(flat_r[i * d_donor : (i + 1) * d_donor]) for i in range(d_xeno)]
    return PlatoKey(
        d_xeno=d_xeno,
        d_donor=d_donor,
        n_anchors=n_anchors,
        scale_s=scale_s,
        orth_err=orth_err,
        mu_xeno=mu_xeno,
        mu_donor=mu_donor,
        R=R,
        flags=flags,
    )


# ---------- Pure-Python linear algebra (Jacobi symmetric eigensolver) ----------

def _mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    m, k, n = len(A), len(B), len(B[0])
    Bt = [list(col) for col in zip(*B)]
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def _mat_t(A: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*A)]


def _jacobi_eigh(sym: list[list[float]], max_sweeps: int = 80, tol: float = 1e-14) -> tuple[list[float], list[list[float]]]:
    """Eigenvalues (desc) and orthonormal eigenvectors (columns of V) for symmetric matrix."""
    n = len(sym)
    A = [row[:] for row in sym]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                app, aqq = A[p][p], A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = A[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        A[r][p] = A[p][r] = c * arp - s * arq
                        A[r][q] = A[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp, vrq = V[r][p], V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq
        if max_off <= tol:
            break

    eigs = [(A[i][i], i) for i in range(n)]
    eigs.sort(key=lambda x: x[0], reverse=True)
    vals = [ev for ev, _ in eigs]
    vecs = [[V[r][idx] for _, idx in eigs] for r in range(n)]
    return vals, vecs


def _mgs_complete(cols: list[list[float]], dim: int) -> list[list[float]]:
    """Orthonormalize existing columns and complete to len(cols) if any are zero."""
    out: list[list[float]] = []
    for c in cols:
        v = c[:]
        for q in out:
            dot = sum(vi * qi for vi, qi in zip(v, q))
            v = [vi - dot * qi for vi, qi in zip(v, q)]
        nrm = math.sqrt(sum(vi * vi for vi in v))
        if nrm > 1e-12:
            out.append([vi / nrm for vi in v])
        else:
            for e_i in range(dim):
                w = [1.0 if j == e_i else 0.0 for j in range(dim)]
                for q in out:
                    dot = sum(wi * qi for wi, qi in zip(w, q))
                    w = [wi - dot * qi for wi, qi in zip(w, q)]
                wn = math.sqrt(sum(wi * wi for wi in w))
                if wn > 1e-9:
                    out.append([wi / wn for wi in w])
                    break
    return out


def _orth_error_py(R: list[list[float]]) -> float:
    da, db = len(R), len(R[0])
    G = _mat_mul(R, _mat_t(R)) if da <= db else _mat_mul(_mat_t(R), R)
    m = len(G)
    err = 0.0
    for i in range(m):
        for j in range(m):
            want = 1.0 if i == j else 0.0
            d = abs(G[i][j] - want)
            if d > err:
                err = d
    return err


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "ndim")


def _solve_linear_py(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Solve A X = B for symmetric PD A (n x n) and B (n x m) via Gauss-Jordan."""
    n = len(A)
    m = len(B[0])
    aug = [A[i][:] + B[i][:] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        inv_d = 1.0 / d
        aug[col] = [v * inv_d for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            f = aug[r][col]
            if f != 0.0:
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(n + m)]
    return [row[n:] for row in aug]


def fit_rectangular_plato_key(X_a: Any, X_b: Any) -> PlatoKey:
    """Fit closed-form rectangular Orthogonal Procrustes key mapping space A -> space B.

    Supports both d_a <= d_b (e.g. 640D -> 896D/2048D) and d_a > d_b (e.g. 640D -> 576D).
    For d_a <= d_b, classical Procrustes polar factor of A^T B is exact for any N.
    For d_a > d_b (when N >= d_a), uses the polar factor of the ridge-stabilized
    least-squares map (A^T A + eps I)^{-1} A^T B so finite-sample covariance skewness
    in the dropped subspace never biases R or s.
    """
    if _is_torch_tensor(X_a) and _is_torch_tensor(X_b):
        import torch

        A64 = X_a.detach().to(torch.float64)
        B64 = X_b.detach().to(torch.float64)
        n_anchors, d_a = A64.shape
        d_b = B64.shape[1]
        mu_a = A64.mean(dim=0)
        mu_b = B64.mean(dim=0)
        Ac = A64 - mu_a
        Bc = B64 - mu_b
        if d_a > d_b and n_anchors >= d_a:
            G_a = Ac.T @ Ac
            reg = 1e-10 * (torch.trace(G_a) / max(d_a, 1)).clamp(min=1e-12)
            M = torch.linalg.solve(G_a + reg * torch.eye(d_a, dtype=torch.float64, device=A64.device), Ac.T @ Bc)
        else:
            M = Ac.T @ Bc
        U, _S, Vh = torch.linalg.svd(M, full_matrices=False)
        R = U @ Vh
        AcR = Ac @ R
        ar_norm2 = AcR.pow(2).sum().clamp(min=1e-18)
        scale_s = float(((AcR * Bc).sum() / ar_norm2).item())
        G = (R @ R.T) if d_a <= d_b else (R.T @ R)
        orth_err = float((G - torch.eye(G.shape[0], dtype=torch.float64, device=G.device)).abs().max().item())
        return PlatoKey(
            d_xeno=d_a,
            d_donor=d_b,
            n_anchors=n_anchors,
            scale_s=scale_s,
            orth_err=orth_err,
            mu_xeno=mu_a.cpu().tolist(),
            mu_donor=mu_b.cpu().tolist(),
            R=R.cpu().tolist(),
        )

    n_anchors = len(X_a)
    d_a = len(X_a[0])
    d_b = len(X_b[0])
    mu_a = [sum(row[j] for row in X_a) / n_anchors for j in range(d_a)]
    mu_b = [sum(row[j] for row in X_b) / n_anchors for j in range(d_b)]
    Ac = [[row[j] - mu_a[j] for j in range(d_a)] for row in X_a]
    Bc = [[row[j] - mu_b[j] for j in range(d_b)] for row in X_b]
    At = _mat_t(Ac)
    if d_a > d_b and n_anchors >= d_a:
        G_a = _mat_mul(At, Ac)
        tr = sum(G_a[i][i] for i in range(d_a))
        reg = 1e-10 * max(tr / max(d_a, 1), 1e-12)
        for i in range(d_a):
            G_a[i][i] += reg
        M = _solve_linear_py(G_a, _mat_mul(At, Bc))
    else:
        M = _mat_mul(At, Bc)  # (d_a, d_b)
    Mt = _mat_t(M)

    if d_a <= d_b:
        G = _mat_mul(M, Mt)
        vals, U = _jacobi_eigh(G)
        u_cols = [[U[r][i] for r in range(d_a)] for i in range(d_a)]
        sigmas = [math.sqrt(max(v, 0.0)) for v in vals]
        v_raw: list[list[float]] = []
        for i in range(d_a):
            if sigmas[i] > 1e-12:
                u = u_cols[i]
                v_raw.append([sum(Mt[j][r] * u[r] for r in range(d_a)) / sigmas[i] for j in range(d_b)])
            else:
                v_raw.append([0.0] * d_b)
        v_cols = _mgs_complete(v_raw, d_b)
        R = [
            [sum(u_cols[k][i] * v_cols[k][j] for k in range(d_a)) for j in range(d_b)]
            for i in range(d_a)
        ]
    else:
        G = _mat_mul(Mt, M)
        vals, V = _jacobi_eigh(G)
        v_cols = [[V[r][i] for r in range(d_b)] for i in range(d_b)]
        sigmas = [math.sqrt(max(v, 0.0)) for v in vals]
        u_raw: list[list[float]] = []
        for i in range(d_b):
            if sigmas[i] > 1e-12:
                v = v_cols[i]
                u_raw.append([sum(M[j][r] * v[r] for r in range(d_b)) / sigmas[i] for j in range(d_a)])
            else:
                u_raw.append([0.0] * d_a)
        u_cols = _mgs_complete(u_raw, d_a)
        R = [
            [sum(u_cols[k][i] * v_cols[k][j] for k in range(d_b)) for j in range(d_b)]
            for i in range(d_a)
        ]

    AcR = _mat_mul(Ac, R)
    ar_norm2 = sum(v * v for row in AcR for v in row)
    dot_ab = sum(AcR[i][j] * Bc[i][j] for i in range(n_anchors) for j in range(d_b))
    scale_s = (dot_ab / ar_norm2) if ar_norm2 > 1e-18 else 1.0
    orth_err = _orth_error_py(R)
    return PlatoKey(
        d_xeno=d_a,
        d_donor=d_b,
        n_anchors=n_anchors,
        scale_s=scale_s,
        orth_err=orth_err,
        mu_xeno=mu_a,
        mu_donor=mu_b,
        R=R,
    )


def map_a_to_b(Q_a: list[list[float]], key: PlatoKey) -> list[list[float]]:
    out: list[list[float]] = []
    for q in Q_a:
        qc = [q[i] - key.mu_xeno[i] for i in range(key.d_xeno)]
        mapped = [
            key.scale_s * sum(qc[i] * key.R[i][j] for i in range(key.d_xeno)) + key.mu_donor[j]
            for j in range(key.d_donor)
        ]
        out.append(mapped)
    return out


def map_b_to_a_adjoint(Q_b: list[list[float]], key: PlatoKey) -> list[list[float]]:
    inv_s = (1.0 / key.scale_s) if abs(key.scale_s) > 1e-12 else 1.0
    out: list[list[float]] = []
    for q in Q_b:
        qc = [q[j] - key.mu_donor[j] for j in range(key.d_donor)]
        mapped = [
            inv_s * sum(qc[j] * key.R[i][j] for j in range(key.d_donor)) + key.mu_xeno[i]
            for i in range(key.d_xeno)
        ]
        out.append(mapped)
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def adjoint_retrieve(
    Q_a: list[list[float]],
    bank_b: list[list[float]],
    key: PlatoKey,
    target_indices: list[int] | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Query a frozen donor bank_b directly from space A with zero index rebuild."""
    Q_hat = map_a_to_b(Q_a, key)
    n_q = len(Q_a)
    if target_indices is None:
        target_indices = list(range(n_q))
    top1 = 0
    topk = 0
    cos_sum = 0.0
    ctrl_top1 = 0
    d_min = min(key.d_xeno, key.d_donor)

    for qi, qh in enumerate(Q_hat):
        tgt = target_indices[qi]
        cos_sum += _cosine(qh, bank_b[tgt])
        scores = [(_cosine(qh, row), ri) for ri, row in enumerate(bank_b)]
        scores.sort(key=lambda x: x[0], reverse=True)
        if scores[0][1] == tgt:
            top1 += 1
        if any(ri == tgt for _, ri in scores[:top_k]):
            topk += 1

        # Negative control: raw truncated prefix without Plato's Key rotation
        q_raw = Q_a[qi][:d_min]
        c_scores = [(_cosine(q_raw, row[:d_min]), ri) for ri, row in enumerate(bank_b)]
        c_scores.sort(key=lambda x: x[0], reverse=True)
        if c_scores[0][1] == tgt:
            ctrl_top1 += 1

    return {
        "queries": n_q,
        "top_k": top_k,
        "mean_cosine": cos_sum / max(n_q, 1),
        "top1_hits": top1,
        "top1_pct": 100.0 * top1 / max(n_q, 1),
        "topk_hits": topk,
        "topk_pct": 100.0 * topk / max(n_q, 1),
        "control_raw_top1_hits": ctrl_top1,
        "control_raw_top1_pct": 100.0 * ctrl_top1 / max(n_q, 1),
    }


# ---------- Donor tensor transplant (PyTorch fast-path) ----------

def project_donor_matrix_svd(
    W_donor: Any,
    d_target: int,
    target_std: float = 0.02,
    whiten_alpha: float = 0.0,
    row_rms_match: bool = True,
) -> Any:
    """Project donor matrix (N, d_donor) -> (N, d_target) via orthogonal SVD subspace.

    Applies deterministic random subsampling (avoids vocabulary-prefix bias),
    optional spectral equalization (s ** -whiten_alpha), and exact per-row RMS
    matching so transplanted tokens sit on the same sphere as random init tokens.
    """
    import torch

    W = W_donor.detach().float()
    n, d_in = W.shape
    if d_in == d_target:
        out = W.clone()
    elif d_in > d_target:
        Wc = W - W.mean(dim=0, keepdim=True)
        n_sub = min(n, 8192)
        if n > n_sub:
            gen = torch.Generator(device="cpu").manual_seed(42)
            sub_idx = torch.randperm(n, generator=gen)[:n_sub].to(device=Wc.device)
            Wc_sub = Wc[sub_idx]
        else:
            Wc_sub = Wc
        _, S, Vh = torch.linalg.svd(Wc_sub, full_matrices=False)
        out = Wc @ Vh[:d_target].T
        if whiten_alpha > 0.0:
            s0 = S[0].clamp(min=1e-8)
            s_top = S[:d_target].clamp(min=1e-3 * s0)
            out = out * (s_top ** (-whiten_alpha))
    else:
        pad = torch.zeros(n, d_target - d_in, dtype=W.dtype, device=W.device)
        out = torch.cat([W - W.mean(dim=0, keepdim=True), pad], dim=1)
    if row_rms_match:
        rms = out.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        return out * (target_std / rms)
    cur_std = out.std().clamp(min=1e-8)
    return out * (target_std / cur_std)


def transplant_shared_vocab_embeddings(
    target_emb_weight: Any,
    target_tokenizer: Any,
    donor_emb_weight: Any,
    donor_tokenizer: Any,
    target_std: float = 0.02,
    whiten_alpha: float = 0.0,
    row_rms_match: bool = True,
) -> dict[str, Any]:
    """Copy SVD-projected donor embeddings for exact shared vocabulary strings."""
    import torch

    t_vocab = target_tokenizer.get_vocab()
    d_vocab = donor_tokenizer.get_vocab()
    shared_t_ids: list[int] = []
    shared_d_ids: list[int] = []
    for tok_str, t_id in t_vocab.items():
        if t_id >= target_emb_weight.shape[0]:
            continue
        if tok_str in d_vocab and d_vocab[tok_str] < donor_emb_weight.shape[0]:
            shared_t_ids.append(t_id)
            shared_d_ids.append(d_vocab[tok_str])

    d_target = target_emb_weight.shape[1]
    if not shared_t_ids:
        return {"shared_tokens": 0, "d_donor": int(donor_emb_weight.shape[1]), "d_target": int(d_target)}

    d_idx = torch.tensor(shared_d_ids, dtype=torch.long, device=donor_emb_weight.device)
    t_idx = torch.tensor(shared_t_ids, dtype=torch.long, device=target_emb_weight.device)
    proj = project_donor_matrix_svd(
        donor_emb_weight[d_idx],
        d_target,
        target_std=target_std,
        whiten_alpha=whiten_alpha,
        row_rms_match=row_rms_match,
    )
    mean_row_rms = float(proj.pow(2).mean(dim=-1).sqrt().mean().item())
    with torch.no_grad():
        target_emb_weight[t_idx] = proj.to(device=target_emb_weight.device, dtype=target_emb_weight.dtype)
    return {
        "shared_tokens": len(shared_t_ids),
        "coverage_pct": round(100.0 * len(shared_t_ids) / max(target_emb_weight.shape[0], 1), 2),
        "d_donor": int(donor_emb_weight.shape[1]),
        "d_target": int(d_target),
        "whiten_alpha": float(whiten_alpha),
        "row_rms_match": bool(row_rms_match),
        "mean_row_rms": round(mean_row_rms, 6),
    }


def recommend_warmstart_config(tied_embeddings: bool, whiten_alpha: float = 0.0) -> dict[str, Any]:
    """Recommend safe warm-start hyperparameters for Plato shared-vocab transplant.

    When tok_emb and lm_head share storage (tied_embeddings=True), freezing tok_emb
    also freezes lm_head and stalls output distribution adaptation. Either untie
    lm_head before freezing or set freeze_tok_emb_steps=0.
    """
    return {
        "tied_embeddings": bool(tied_embeddings),
        "whiten_alpha": float(whiten_alpha),
        "row_rms_match": True,
        "freeze_tok_emb_steps": 0 if tied_embeddings else 20,
        "unfreeze_lm_head_immediately": True,
        "note": (
            "tied_embeddings=True: do NOT freeze tok_emb (lm_head shares weights)."
            if tied_embeddings
            else "tied_embeddings=False: safe to warm up with tok_emb frozen briefly while lm_head adapts."
        ),
    }


# ---------- CLI selftest ----------

def _random_orthonormal_rows(rng: random.Random, rows: int, cols: int) -> list[list[float]]:
    raw = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
    return _mgs_complete(raw, cols)


def run_selftest() -> dict[str, Any]:
    import tempfile

    rng = random.Random(42)
    results: dict[str, Any] = {}
    for label, d_a, d_b, s_true in [("rect_up_16_to_24", 16, 24, 1.85), ("rect_dn_24_to_16", 24, 16, 0.72)]:
        if d_a <= d_b:
            R_true = _random_orthonormal_rows(rng, d_a, d_b)
        else:
            R_true = _mat_t(_random_orthonormal_rows(rng, d_b, d_a))
        mu_a = [rng.uniform(-0.5, 0.5) for _ in range(d_a)]
        mu_b = [rng.uniform(-0.5, 0.5) for _ in range(d_b)]

        def make_pairs(n: int):
            Xa = [[mu_a[j] + rng.gauss(0.0, 1.0) for j in range(d_a)] for _ in range(n)]
            Xb = [
                [
                    mu_b[j] + s_true * sum((Xa[i][k] - mu_a[k]) * R_true[k][j] for k in range(d_a))
                    for j in range(d_b)
                ]
                for i in range(n)
            ]
            return Xa, Xb

        Xa_tr, Xb_tr = make_pairs(96)
        Xa_ev, Xb_ev = make_pairs(32)
        key = fit_rectangular_plato_key(Xa_tr, Xb_tr)
        ret = adjoint_retrieve(Xa_ev, Xb_ev, key, top_k=5)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"{label}.plato"
            info = save_plato_v1(key, p)
            reloaded = load_plato_v1(p)
            assert reloaded.d_xeno == key.d_xeno and reloaded.d_donor == key.d_donor
            buf = bytearray(p.read_bytes())
            buf[PLATO_HDR_BYTES + 12] ^= 0x01
            p.write_bytes(buf)
            tamper_rejected = False
            try:
                load_plato_v1(p)
            except ValueError:
                tamper_rejected = True
        results[label] = {
            "s_true": s_true,
            "s_fit": round(key.scale_s, 6),
            "orth_err": key.orth_err,
            "heldout_cos": round(ret["mean_cosine"], 6),
            "top1_pct": ret["top1_pct"],
            "control_raw_top1_pct": ret["control_raw_top1_pct"],
            "plato_bytes": info["file_bytes"],
            "crc32c": info["crc32c"],
            "tamper_rejected": tamper_rejected,
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato's Key & Adjoint Donor Bridge (.plato v1)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
