"""Unit tests for tools/plato_donor_bridge.py (100% stdlib + pytest)."""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "plato_donor_bridge.py"

spec = importlib.util.spec_from_file_location("plato_donor_bridge", SCRIPT)
assert spec is not None and spec.loader is not None
pdb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pdb
spec.loader.exec_module(pdb)


def _make_rect_case(seed: int, d_a: int, d_b: int, s_true: float, n_fit: int = 96, n_ev: int = 32):
    rng = random.Random(seed)
    if d_a <= d_b:
        R_true = pdb._random_orthonormal_rows(rng, d_a, d_b)
    else:
        R_true = pdb._mat_t(pdb._random_orthonormal_rows(rng, d_b, d_a))
    mu_a = [rng.uniform(-0.5, 0.5) for _ in range(d_a)]
    mu_b = [rng.uniform(-0.5, 0.5) for _ in range(d_b)]

    def gen(n: int):
        Xa = [[mu_a[j] + rng.gauss(0.0, 1.0) for j in range(d_a)] for _ in range(n)]
        Xb = [
            [
                mu_b[j] + s_true * sum((Xa[i][k] - mu_a[k]) * R_true[k][j] for k in range(d_a))
                for j in range(d_b)
            ]
            for i in range(n)
        ]
        return Xa, Xb

    return gen(n_fit), gen(n_ev)


@pytest.mark.parametrize("d_a,d_b,s_true", [(16, 24, 1.85), (24, 16, 0.72)])
def test_rectangular_procrustes_and_plato_v1(tmp_path: Path, d_a: int, d_b: int, s_true: float) -> None:
    (Xa_tr, Xb_tr), (Xa_ev, Xb_ev) = _make_rect_case(42 + d_a, d_a, d_b, s_true)
    key = pdb.fit_rectangular_plato_key(Xa_tr, Xb_tr)
    assert abs(key.scale_s - s_true) < 1e-3
    assert key.orth_err < 1e-10

    ret = pdb.adjoint_retrieve(Xa_ev, Xb_ev, key, top_k=5)
    assert ret["mean_cosine"] > 0.999
    assert ret["top1_pct"] == 100.0
    assert ret["control_raw_top1_pct"] < 15.0

    out = tmp_path / f"key_{d_a}_{d_b}.plato"
    info = pdb.save_plato_v1(key, out)
    assert info["file_bytes"] == 64 + (d_a + d_b + d_a * d_b) * 4

    reloaded = pdb.load_plato_v1(out)
    assert reloaded.d_xeno == d_a and reloaded.d_donor == d_b
    assert abs(reloaded.scale_s - key.scale_s) < 1e-6

    # 1-bit tamper must be rejected by CRC32C
    raw = bytearray(out.read_bytes())
    raw[64 + 8] ^= 0x01
    out.write_bytes(raw)
    with pytest.raises(ValueError, match="CRC32C"):
        pdb.load_plato_v1(out)
