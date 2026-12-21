"""Statistical rigor utilities for XIB-v1: exact McNemar test, bootstrap CIs, AUROC."""
from __future__ import annotations

from math import comb
from typing import Dict, Sequence, Tuple

import numpy as np


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, float]:
    """Exact two-sided binomial McNemar test over discordant pairs."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    assert a.shape == b.shape
    b_wins = int(np.sum((~a) & b))
    a_wins = int(np.sum(a & (~b)))
    n = a_wins + b_wins
    if n == 0:
        return {"a_wins": 0, "b_wins": 0, "n_discordant": 0, "p_value": 1.0}
    k = min(a_wins, b_wins)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p_val = min(1.0, 2.0 * tail)
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "n_discordant": n,
        "p_value": float(p_val),
    }


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261221,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return float(np.mean(arr)), lo, hi


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (1 = OOD positive, 0 = ID negative)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized pairwise comparison with exact 0.5 tie handling
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return wins / (len(pos) * len(neg))
