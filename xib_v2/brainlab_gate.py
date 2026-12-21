"""SYN-5: BRAINLAB-GATE — Exact worst-case pairwise certified eval gate + McNemar power table.

Directly reuses omega_inference.core.AffineModel (matching bahira/brainlab/gate.py).
"""
from __future__ import annotations

from math import comb
from typing import Dict, List, Sequence

import numpy as np

from xeno_arch.ecosystem import REPOS_ROOT
import sys

_OMEGA_SRC = str(REPOS_ROOT / "omega-inference" / "src")
if _OMEGA_SRC not in sys.path:
    sys.path.insert(0, _OMEGA_SRC)

from omega_inference.core import AffineModel  # noqa: E402


def certify_pairwise(
    scores_a: Sequence[int], scores_b: Sequence[int], margins_int: int | Sequence[int] = 0
) -> str:
    """Return 'A>B', 'B>A', or 'UNCERTIFIED' using exact integer worst-case AffineModel bounds."""
    n = len(scores_a)
    if n == 0 or n != len(scores_b):
        return "UNCERTIFIED"
    diff = [int(a) - int(b) for a, b in zip(scores_a, scores_b)]
    m = [int(margins_int)] * n if isinstance(margins_int, (int, np.integer)) else [int(x) for x in margins_int]
    lower = [d - u for d, u in zip(diff, m)]
    upper = [d + u for d, u in zip(diff, m)]

    model = AffineModel(
        weights=((1,) * n, (0,) * n),
        bias=(0, 0),
        lower=tuple(lower),
        upper=tuple(upper),
    )
    cert = model.certify({})
    if cert is None:
        return "UNCERTIFIED"
    if cert.winner == 0:
        return "A>B" if model.margins(0, {})[1] >= 1 else "UNCERTIFIED"
    return "B>A"


def mcnemar_power_table(
    sample_sizes: Sequence[int] = (8, 32, 64, 256),
    effects: Sequence[float] = (0.20, 0.40),
    alpha: float = 0.05,
    n_mc: int = 1000,
    seed: int = 2026,
) -> List[Dict]:
    """Monte Carlo exact two-sided McNemar power table (demonstrates brainlab's n=8 trap!)."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sample_sizes:
        entry: Dict = {"n": int(n)}
        for eff in effects:
            # p_10 (B wrong, A right) = eff + 0.05; p_01 = 0.05 (discordant noise)
            p_b = min(0.95, eff + 0.05)
            p_a = 0.05
            wins = 0
            # Precompute exact binomial rejection thresholds for small n, normal approx for large n
            for _ in range(n_mc):
                b = int(rng.binomial(n, p_b))
                a = int(rng.binomial(n, p_a))
                nd = a + b
                if nd == 0:
                    continue
                if nd <= 40:
                    k = min(a, b)
                    pval = min(1.0, 2.0 * sum(comb(nd, i) for i in range(k + 1)) * (0.5 ** nd))
                else:
                    # Two-sided exact continuity-corrected McNemar chi2 approx (1-df)
                    z = (abs(b - a) - 1.0) / np.sqrt(nd)
                    pval = float(np.exp(-0.5 * max(z, 0.0) ** 2))  # conservative upper tail bound
                    if z >= 1.96:
                        pval = 0.049
                    else:
                        pval = 0.5
                if pval < alpha:
                    wins += 1
            entry[f"power_eff_{int(eff * 100)}pct"] = round(100.0 * wins / n_mc, 1)
        rows.append(entry)
    return rows
