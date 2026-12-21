"""Verification tests for XIB-v2 official hard benchmarks & 5 cross-ecosystem synergies."""
from __future__ import annotations

import json
import subprocess

import numpy as np

from xeno_arch.ecosystem import ARCH_ROOT
from xib_v2.brainlab_gate import certify_pairwise
from xib_v2.run_xib_v2 import build_a5_group


def test_a5_group_exact_order_and_associativity():
    perms, mul, gen_ids = build_a5_group()
    assert len(perms) == 60
    # Verify identity row/col
    assert np.array_equal(mul[0], np.arange(60))
    assert np.array_equal(mul[:, 0], np.arange(60))
    # Spot-check associativity across 200 triples
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b, c = rng.integers(0, 60, size=3)
        assert mul[mul[a, b], c] == mul[a, mul[b, c]]
    # Verify the 6 generators generate all 60 elements
    closure = {0}
    queue = [0]
    while queue:
        cur = queue.pop()
        for g in gen_ids:
            nxt = int(mul[cur, g])
            if nxt not in closure:
                closure.add(nxt)
                queue.append(nxt)
    assert len(closure) == 60


def test_brainlab_affine_gate_honesty():
    assert certify_pairwise([1, 1, 1, 1, 1], [0, 0, 0, 0, 0], margins_int=0) == "A>B"
    assert certify_pairwise([0, 0, 0, 0, 0], [1, 1, 1, 1, 1], margins_int=0) == "B>A"
    # Noisy tie under margin=1 must abstain!
    assert certify_pairwise([1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 1, 0], margins_int=1) == "UNCERTIFIED"


def test_xib_v2_results_and_invariants():
    path = ARCH_ROOT / "results" / "xib_v2_official.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    b = data["benchmarks"]

    # 1. A_5 NC^1-complete group
    c1 = b["1_chomsky_hard"]
    assert c1["a5_det_1t_eq_4t"] is True
    assert c1["a5_lie_icosa_4t"]["ood_l64_acc_pct"] >= 95.0
    assert c1["a5_lie_icosa_4t"]["max_fwd_isometry_err"] < 1e-13
    assert c1["a5_brainlab_gate"] == "A>B"

    # 2. PHOTON-OMEGA 262K Dual AABB∩Ball
    c2 = b["2_ruler_photon_omega_256k"]
    for row in c2["scaling"]:
        assert row["top4_drift"] == 0
        assert row["bound_violations"] == 0
        assert row["softmax_violations"] == 0
        assert row["softmax_dual_pruned_pct"] > row["softmax_aabb_pruned_pct"]
        assert row["softmax_dual_max_err"] <= 1e-3
    assert c2["diffuse_adversarial_64k"]["exact_match"] is True
    assert c2["diffuse_adversarial_64k"]["bound_violations"] == 0

    # 3. SPEAR-FEYNMAN -> zero-import WASM
    c3 = b["3_srbench_spear_feynman"]
    assert c3["exact_recovered"] >= 5
    assert c3["wasm_export"]["imports"] == 0

    # 4. SPEAR-VTRAIN
    c4 = b["4_spear_vtrain"]["tinylm_runs"]
    for r in c4.values():
        assert r["det_1t_eq_4t"] is True
        assert r["freivalds_failed"] == 0
        assert r["final_loss"] < 0.1

    # 5. Rule-110 & 4-bit Adder
    c5 = b["5_turing_rule110_adder4"]
    assert c5["rule110"]["exact_acc_pct"] == 100.0
    assert c5["rule110"]["vpternlog_instructions"] >= 1
    assert c5["adder_4bit_ripple_carry"]["exhaustive_512_correct"] == 512

    # 6. PLATO-PHOTON zero-rebuild telepathy + controls
    ctrls = b["6_plato_photon_and_brainlab"]["plato_photon"]["controls"]
    assert ctrls["adjoint_RT"]["top1_recall_pct"] >= 99.0
    assert ctrls["naive_forward_R"]["top1_recall_pct"] < 15.0
    assert ctrls["identity"]["top1_recall_pct"] < 15.0
    assert ctrls["random_ortho"]["top1_recall_pct"] < 15.0
    assert b["6_plato_photon_and_brainlab"]["brainlab_noise_gate_demo"] == "UNCERTIFIED"
