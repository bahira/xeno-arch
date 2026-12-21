"""Tests for XIB-v3: XENO x SOMA synergies, zero-import WASM32 binaries, Lean 4 export, and XL v1.6."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results" / "xib_v3_soma_synergies.json"


def _load() -> dict:
    assert RESULTS.exists(), f"Missing {RESULTS}; run python -m xib_v3.run_xib_v3"
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_xib_v3_zero_import_wasm_binaries():
    for name in ("xeno_soma_quant.wasm", "xeno_soma_mem.wasm", "xl_v15_bench.wasm"):
        p = NATIVE / name
        assert p.exists() and p.stat().st_size > 0
        js = (
            f"const fs=require('fs');"
            f"const m=new WebAssembly.Module(fs.readFileSync({str(p)!r}));"
            f"console.log(WebAssembly.Module.imports(m).length);"
        )
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
        assert r.stdout.strip() == "0", f"{name} has non-zero imports: {r.stdout}"


def test_xib_v3_quant_and_spec():
    d = _load()["quant_spec"]
    assert d["tcq8"]["logical_bpp"] < 2.35
    assert d["tcq8"]["matvec_cosine_sim"] > 0.90
    assert d["tcq8"]["wasm32_max_abs_diff"] < 1e-4
    assert d["tmac"]["wasm32_max_abs_diff"] < 1e-5
    assert d["swiglu_sparse"]["speedup_vs_dense"] > 1.15
    assert d["suffix_spec"]["native_eq_wasm32_exact"] is True
    assert d["suffix_spec"]["xlc_heldout_15pct"]["lossless_sim_speedup"] > 1.2


def test_xib_v3_mem_and_geom():
    d = _load()["mem_geom"]
    kv = d["o1_hybrid_kv"]
    assert len({r["o1_state_bytes"] for r in kv["scaling"]}) == 1
    cn = kv["cold_needle_t16384"]
    assert cn["photon_omega_recall_pct"] == 100.0
    assert cn["photon_omega_bound_violations"] == 0
    tr = d["tropical_linf"]
    assert tr["clustered"]["exact_match_pct"] == 100.0
    assert tr["clustered"]["bound_violations"] == 0
    assert tr["clustered"]["pages_pruned_pct"] > 90.0
    assert d["wasm32_parity"]["tropical_parity"]["val_max_abs_diff"] == 0.0
    pr = d["jacobi_procrustes"]
    assert pr["orth_err_c"] < 1e-12
    assert pr["gauge_invariance_err_frob"] < 1e-6
    assert d["wasm32_parity"]["jacobi_parity"]["r_max_abs_diff"] < 1e-12


def test_xib_v3_cognitive_pillars():
    d = _load()["cognitive"]
    pa = d["pillar_a_lejepa_and_jsd"]
    assert pa["lejepa_world_model"]["encoder_param_savings_pct"] == 50.0
    assert pa["lejepa_world_model"]["collapse_prevented"] is True
    assert pa["logit_lens_jsd_routing"]["compute_saved_vs_uniform_bon_pct"] > 50.0
    pb = d["pillar_b_hrr_engram_and_lazarus"]
    assert pb["triples_1000"]["engram_bytes"] == 16384
    assert pb["lazarus_gf2_healing"]["full_buffer_memcmp_zero"] is True
    assert pb["lazarus_gf2_healing"]["bursts_healed_memcmp_zero"] == 16
    assert pb["chains_200x3hop"]["hop3_end_to_end_recall_pct"] >= 75.0
    pc = d["pillar_c_handbook_fsm_and_loop_breaker"]
    assert pc["handbook_fsm"]["max_disallowed_softmax_prob"] == 0.0
    assert pc["handbook_fsm"]["grammar_compliance_masked_pct"] == 100.0
    assert pc["loop_breaker"]["overall_runaway_break_rate_pct"] == 100.0
    assert pc["loop_breaker"]["clean_false_positive_rate_pct"] == 0.0


def test_xib_v3_lean4_and_xl_v16():
    data = _load()
    l4 = data["lean4_bernstein"]
    assert l4["exp_series_verified"] is True
    assert l4["tamper_rejected"] is True
    assert l4["kan_cubic_verified"] is True
    assert l4["lean4_no_sorry_no_axiom"] is True

    xl = data["xl_v16_showdown"]
    assert xl["xlc_version"] == "1.6.0"
    assert xl["isa_stats"]["xl_v15_native"]["zmm"] >= 550
    by_key = {k["key"]: k for k in xl["kernels"]}
    assert by_key["photon_dual_bounds"]["xl_v15_avx512_4t_us"] < 100.0
    assert by_key["photon_dual_bounds"]["ratio_v15_vs_c99"] > 0.55
    assert xl["parity"]["all_det_1t_eq_4t"] is True
