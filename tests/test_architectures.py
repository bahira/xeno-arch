"""Unit & mathematical verification tests for all 5 xeno-arch architectures."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from xeno_arch.ecosystem import ARCH_ROOT, verify_ecosystem_imports
from xeno_arch.lie_kan_ssm import CubicKAN1D, so3_rotate_bwd, so3_rotate_fwd
from xeno_arch.omega_attn import OmegaAttentionStore, plan_with_certified_rollout
from xeno_arch.resilience import inject_and_heal_4b, pack_params_xbt1, unpack_params_xbt1
from xeno_arch.ternlog_net import TernlogNet, ternlog_soft_bwd, ternlog_soft_fwd


def test_ecosystem_imports_live():
    checks = verify_ecosystem_imports()
    assert all(checks.values())


def test_so3_rodrigues_isometry_and_grad_check():
    rng = np.random.default_rng(7)
    for scale in [1e-5, 0.3, 1.8]:
        omega = rng.normal(0.0, scale, size=3)
        v = rng.normal(0.0, 1.0, size=3)
        dy = rng.normal(0.0, 1.0, size=3)

        y, cache = so3_rotate_fwd(omega, v)
        assert abs(float(np.linalg.norm(y) - np.linalg.norm(v))) < 1e-13

        d_omega, d_v = so3_rotate_bwd(dy, cache)
        # Exact gradient norm isometry
        assert abs(float(np.linalg.norm(d_v) - np.linalg.norm(dy))) < 1e-13

        # Central finite-difference verification
        eps = 1e-6
        fd_w = np.zeros(3)
        fd_v = np.zeros(3)
        for i in range(3):
            dw = np.zeros(3); dw[i] = eps
            yp, _ = so3_rotate_fwd(omega + dw, v)
            ym, _ = so3_rotate_fwd(omega - dw, v)
            fd_w[i] = float(np.dot(dy, (yp - ym) / (2.0 * eps)))

            dv = np.zeros(3); dv[i] = eps
            vp, _ = so3_rotate_fwd(omega, v + dv)
            vm, _ = so3_rotate_fwd(omega, v - dv)
            fd_v[i] = float(np.dot(dy, (vp - vm) / (2.0 * eps)))

        assert np.max(np.abs(d_omega - fd_w)) < 1e-6
        assert np.max(np.abs(d_v - fd_v)) < 1e-6


def test_bernstein_kan_containment_soundness():
    rng = np.random.default_rng(19)
    x = np.linspace(-1.5, 1.5, 120)
    y = np.sin(2.0 * x) + 0.25 * x * x
    kan = CubicKAN1D(n_segments=8, lo=-1.5, hi=1.5, seed=19)
    kan.fit(x, y, epochs=120, lr=0.04)

    for _ in range(100):
        a = float(rng.uniform(-1.5, 1.4))
        b = float(a + rng.uniform(0.02, 0.4))
        b = min(b, 1.5)
        lo, hi = kan.certify_interval(a, b, nextra=12)
        pts = np.linspace(a, b, 25)
        vals = kan.forward(pts)
        assert float(np.min(vals)) >= lo - 1e-9
        assert float(np.max(vals)) <= hi + 1e-9


def test_omega_attn_zero_drift_clustered_and_uniform():
    rng = np.random.default_rng(11)
    for mode in ("clustered", "uniform"):
        if mode == "clustered":
            centers = rng.normal(0.0, 1.0, (16, 16))
            keys = np.vstack([centers[i // 16] + 0.05 * rng.normal(0.0, 1.0, 16) for i in range(256)])
        else:
            keys = rng.normal(0.0, 1.0, (256, 16))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        vals = rng.normal(0.0, 1.0, (256, 16))
        store = OmegaAttentionStore(keys, vals, page_size=16)

        pruned_total = 0
        for _ in range(16):
            q = keys[int(rng.integers(0, 256))] + 0.02 * rng.normal(0.0, 1.0, 16)
            cert, ev, pr = store.certified_topk(q, k=3)
            dense = store.dense_topk(q, k=3)
            assert cert == dense
            pruned_total += pr
        if mode == "clustered":
            assert pruned_total > 0


def test_ternlog_soft_grad_check():
    rng = np.random.default_rng(31)
    N, G = 5, 3
    a = rng.uniform(0.05, 0.95, (N, G))
    b = rng.uniform(0.05, 0.95, (N, G))
    c = rng.uniform(0.05, 0.95, (N, G))
    th = rng.normal(0.0, 0.8, (G, 8))
    dy = rng.normal(0.0, 1.0, (N, G))
    tau = 0.7

    _, cache = ternlog_soft_fwd(a, b, c, th, tau=tau)
    da, db, dc, dth = ternlog_soft_bwd(dy, cache)

    eps = 1e-6
    for g in range(G):
        for m in range(8):
            tp = th.copy(); tp[g, m] += eps
            tm = th.copy(); tm[g, m] -= eps
            yp, _ = ternlog_soft_fwd(a, b, c, tp, tau=tau)
            ym, _ = ternlog_soft_fwd(a, b, c, tm, tau=tau)
            fd = float(np.sum(dy * (yp - ym) / (2.0 * eps)))
            assert abs(dth[g, m] - fd) < 1e-6
    for n in range(N):
        for g in range(G):
            ap = a.copy(); ap[n, g] += eps
            am = a.copy(); am[n, g] -= eps
            yp, _ = ternlog_soft_fwd(ap, b, c, th, tau=tau)
            ym, _ = ternlog_soft_fwd(am, b, c, th, tau=tau)
            fd = float(np.sum(dy * (yp - ym) / (2.0 * eps)))
            assert abs(da[n, g] - fd) < 1e-6


@pytest.mark.avx512
def test_ternlog_avx512_compile_and_parity():
    tnet = TernlogNet(n_inputs=6, layer_widths=[2], seed=42)
    tnet.set_explicit_circuit(
        wires=[np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)],
        imm8_layers=[[0xE8, 0x96]],
    )
    info = tnet.compile_avx512_so()
    assert info["parity_ok"] is True
    assert info["vpternlog_instructions"] >= 2


@pytest.mark.avx512
def test_xbt1_pack_unpack_and_lazarus_heal():
    rng = np.random.default_rng(99)
    params = {"w1": rng.normal(0.0, 0.2, (64, 32)), "b1": rng.normal(0.0, 0.05, (32,))}
    tiles, crcs, shapes = pack_params_xbt1(params)
    unpacked_clean = unpack_params_xbt1(tiles, shapes)

    hr = inject_and_heal_4b(tiles["w1"], crcs["w1"], offset=48, burst_mask=b"\xFF\xA5\x5A\xDE")
    assert hr["rc"] == 0
    assert hr["memcmp_zero"] is True
    tiles_healed = {"w1": hr["healed_bytes"], "b1": tiles["b1"]}
    unpacked_healed = unpack_params_xbt1(tiles_healed, shapes)
    assert np.array_equal(unpacked_clean["w1"], unpacked_healed["w1"])


def test_wasm_zero_imports_and_parity():
    wasm_path = ARCH_ROOT / "native" / "xeno_arch.wasm"
    assert wasm_path.exists()
    out = subprocess.run(
        [
            "node",
            "-e",
            f"const fs=require('fs');const m=new WebAssembly.Module(fs.readFileSync({json.dumps(str(wasm_path))}));"
            "console.log(WebAssembly.Module.imports(m).length);",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(out.stdout.strip()) == 0


def test_xib_v1_results_bounds_and_guarantees():
    res_path = ARCH_ROOT / "results" / "xib_v1_results.json"
    assert res_path.exists(), "Run python -m xib_v1.run_benchmark first"
    data = json.loads(res_path.read_text())

    # All composite and axis scores strictly in [0, 100]
    for arch in data["architectures"].values():
        assert 0.0 <= arch["composite_xib_v1"] <= 100.0
        for score in arch["axis_scores"].values():
            assert 0.0 <= score <= 100.0

    # Key mathematical & convergence guarantees
    st = data["axes"]["ST-Group"]
    assert st["s3_lie_kan_ssm"]["ood_l64_acc_pct"] >= 95.0
    assert st["s3_lie_kan_ssm"]["state_norm_drift_l64"] < 1e-13
    assert st["parity_ternlog_ssm"]["ood_l64_acc_pct"] == 100.0

    assert data["axes"]["AR-Needle"]["clustered_1024"]["drift_count"] == 0
    assert data["axes"]["AR-Needle"]["uniform_adversarial_1024"]["drift_count"] == 0
    assert data["axes"]["LOG-Synth"]["ternlog_net"]["heldout_exact_acc_pct"] == 100.0
    assert data["axes"]["LOG-Synth"]["ternlog_net"]["vpternlog_instructions"] >= 2
    assert data["axes"]["PLAN-Omega"]["false_prunes"] == 0
    assert data["axes"]["CERT-Bound"]["kan_bernstein"]["containment_soundness_pct"] == 100.0
    assert data["axes"]["RES-Lazarus"]["healed_retention_pct"] == 100.0
    assert data["axes"]["RES-Lazarus"]["wasm_runtime"]["imports"] == 0
    assert data["axes"]["RES-Lazarus"]["wasm_runtime"]["lazarus_memcmp_zero"] is True

