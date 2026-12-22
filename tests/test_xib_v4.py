"""Comprehensive verification suite for XIB-v4 breakthroughs B1..B10 and negative controls."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results" / "xib_v4_breakthroughs.json"
LEAN_CERT = ROOT / "results" / "lean4" / "xib4_gelu_hull.lean"

XIB4_WASM_FILES = (
    "xib4_fused_quant.wasm",
    "xib4_attn_spec.wasm",
    "xib4_lazarus_proof.wasm",
    "xib4_geom_lora.wasm",
    "xib4_xl_simd128.wasm",
)

XIB4_SO_FILES = (
    "libxib4_fused_quant.so",
    "libxib4_attn_spec.so",
    "libxib4_lazarus_proof.so",
    "libxib4_geom_lora.so",
    "libxib4_xl_avx512.so",
)


def _load() -> dict:
    assert RESULTS.exists(), f"Missing {RESULTS}; run python -m xib_v4.run_xib_v4"
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_xib_v4_artifacts_and_live_wasm_zero_imports():
    for name in (*XIB4_SO_FILES, *XIB4_WASM_FILES, "xib4_unified.xl", "build_xib4_xl.sh"):
        p = NATIVE / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"
    assert LEAN_CERT.exists() and LEAN_CERT.stat().st_size > 0

    data = _load()
    audit = data["wasm_zero_import_audit"]
    assert audit["all_zero_imports"] is True
    assert audit["count"] == 5

    # Re-verify ALL 5 WASM binaries live via Node.js
    for name in XIB4_WASM_FILES:
        p = NATIVE / name
        js = (
            "const fs=require('fs');"
            f"const m=new WebAssembly.Module(fs.readFileSync({str(p)!r}));"
            "console.log(WebAssembly.Module.imports(m).length);"
        )
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
        assert r.stdout.strip() == "0", f"{name} has non-zero imports: {r.stdout}"


def test_b1_b5_fused_quant_and_wasm_parity():
    data = _load()["b1_b5_fused_quant"]
    assert data["has_avx512"] is True

    # B1: Fused In-Register XBT1-AVX512
    b1 = data["b1_xbt1_fused_avx512"]
    for key in ("2048x2048", "4096x1024"):
        r = b1[key]
        assert r["lossless_bf16_exact"] is True
        assert r["xeno_arch_wire_compat"] is True
        assert r["scratch_bytes_fused"] == 0
        assert r["compression_vs_fp32"] >= 2.5
        assert r["max_abs_err_vs_unpacked_bf16"] < 1e-5
        assert r["speedup_fused_vs_unpack_then_gemv"] >= 2.0
    assert b1["exception_edge_case"]["passed"] is True

    # B5: Direct AVX-512 TCQ8-Had128
    b5 = data["b5_tcq8_avx512_direct"]
    assert b5["fwht128_check"]["max_abs_diff_avx512_vs_scalar"] == 0.0
    for key in ("1024x1024", "2048x2048"):
        r = b5[key]
        assert r["logical_bpp"] <= 2.4
        assert r["compression_vs_fp32_logical"] >= 13.0
        assert r["max_abs_err_vs_scalar_tcq8"] < 1e-4
        assert r["weight_cosine"] >= 0.94
        assert r["speedup_vs_scalar_tcq8"] >= 10.0

    # WASM parity
    w = data["wasm32"]
    assert w["imports_count"] == 0
    assert w["zero_imports_ok"] is True
    assert w["parity_ok"] is True
    assert w["b1_pack_bit_exact"] is True
    assert w["b5_pack_sym_bit_exact"] is True
    assert w["b5_pack_scale_bit_exact"] is True


def test_b2_b3_attn_spec_and_uniform_negative_control():
    data = _load()["b2_b3_attn_spec"]

    # B2: Tropical-Exact Softmax
    b2 = data["b2_photon_tropical_softmax"]
    assert b2["uniform_16k_graceful_fallback"] is True
    by_key = {(b["T"], b["regime"]): b for b in b2["benchmarks"]}

    for T in (4096, 16384):
        cl = by_key[(T, "clustered_needles")]
        assert cl["exp_eliminated_pct"] > 90.0
        assert cl["linf_err_vs_dense"] < 1e-4
        assert cl["bound_violations"] == 0
        assert cl["speedup_vs_dense"] >= 10.0

        zipf = by_key[(T, "zipfian_heavy_tail")]
        assert zipf["exp_eliminated_pct"] > 70.0
        assert zipf["linf_err_vs_dense"] < 1e-4
        assert zipf["bound_violations"] == 0

        # Negative control: adversarial uniform must fall back gracefully with 0 violations
        uni = by_key[(T, "adversarial_uniform")]
        assert uni["avg_pages_pruned"] == 0.0
        assert uni["bound_violations"] == 0
        assert uni["linf_err_vs_dense"] < 1e-4

    # B3: Tree SuffixSpec-OMEGA
    b3 = data["b3_suffix_tree_omega"]
    cmp = b3["comparison"]
    ar = cmp["A_autoregressive"]["avg_accepted_draft_tokens"]
    lin = cmp["B_linear_suffix_spec"]["avg_accepted_draft_tokens"]
    tree = cmp["C_tree_suffix_spec_omega"]["avg_accepted_draft_tokens"]
    assert tree > lin > ar
    assert cmp["C_tree_suffix_spec_omega"]["TVD"] == 0.0
    assert cmp["C_tree_suffix_spec_omega"]["branch_rescue_steps"] > 0

    omega = b3["omega_cdf_certificates"]
    assert omega["exact_rational_pmf_match"] is True
    assert omega["exact_analytical_tvd"] == 0.0
    assert omega["coupled_token_mismatches"] == 0
    assert omega["coupled_invalid_certs"] == 0
    assert omega["coupled_tvd"] == 0.0
    assert omega["rejection_invalid_certs"] == 0

    # WASM parity
    w = data["wasm32_verification"]
    assert w["imports_count"] == 0
    assert w["b2_stats_exact_match"] is True
    assert w["b2_max_abs_err_vs_native"] < 1e-5
    assert w["b3_tree_exact_match"] is True
    assert w["b3_omega_exact_match"] is True


def test_b4_b6_lazarus_proof_and_negative_controls():
    data = _load()["b4_b6_lazarus_proof"]
    assert data["all_passed"] is True

    # B4: Lazarus-ECC + 5-byte negative controls
    b4 = data["b4_lazarus_ecc_attention"]
    assert b4["passed"] is True
    assert b4["hw_sse42_eq_scalar_crc32c"] is True
    assert b4["healed_count"] == 100
    assert b4["byte_exact_recoveries"] == 100
    assert b4["healed_max_err"] == 0.0
    assert b4["unhealed_nan_inf_count"] > 0
    assert b4["clean_path_crc32c_overhead_pct"] < 5.0
    # Adversarial 5-byte negative controls
    assert b4["neg_controls_5byte"] == 20
    assert b4["neg_controls_detected_unhealable"] == 20
    assert b4["neg_controls_unknown_loc_detected"] == 20
    assert b4["neg_controls_truncated4_rejected"] == 20
    assert b4["silent_corruptions"] == 0

    # B6: XENO-PROOF-V1 + 5/5 tamper rejection
    b6 = data["b6_xeno_proof_v1"]
    assert b6["passed"] is True
    assert b6["sha256_eq_hashlib"] is True
    assert b6["merkle_eq_python"] is True
    assert b6["w1_bit_exact"] is True
    assert b6["w2_bit_exact"] is True
    assert b6["leaves_bit_exact"] is True
    assert b6["roots_bit_exact"] is True
    assert b6["loss_decreased"] is True
    assert b6["receipt_verify_ms"] < 2.0
    assert b6["freivalds_speedup_x"] >= 2.0
    assert b6["tamper_total"] == 5
    assert b6["tamper_rejected_count"] == 5

    # WASM parity
    w = data["wasm_parity"]
    assert w["imports_count"] == 0
    assert w["passed"] is True
    assert w["healed_page_bit_exact"] is True
    assert w["sha256_parity_exact"] is True
    assert w["merkle_parity_exact"] is True
    assert w["freivalds_cheat_rejected"] is True
    assert w["det_step_w1_bit_exact_vs_avx512_4t"] is True
    assert w["det_step_leaf_sha256_bit_exact"] is True


def test_b7_b8_geom_lora_and_rank_deficient_control():
    data = _load()["b7_b8_geom_lora"]

    # B7: SE(3)-JEPA-SIGReg 500-step rollout
    b7 = data["b7_se3_jepa_sigreg"]
    assert b7["n_steps"] == 500
    a7 = b7["method_A_euclidean_mlp"]
    c7 = b7["method_C_se3_jepa_sigreg"]
    assert c7["max_orth_err"] < 1e-13
    assert c7["max_det_err"] < 1e-13
    assert c7["pose_rmse"] < a7["pose_rmse"] * 0.1
    assert b7["speedup_or_improvement"]["zero_collapse_verified"] is True
    assert b7["sigreg_collapse_comparison"]["unregularized_jepa_control"]["collapse_detected"] is True
    assert b7["sigreg_collapse_comparison"]["se3_jepa_sigreg"]["collapse_detected"] is False

    # B8: Procrustes Gauge-Aligned LoRA Merge
    b8 = data["b8_procrustes_lora_merge"]
    a8 = b8["method_A_naive_linear_avg"]
    b8_ta = b8["method_B_task_arithmetic_magnitude"]
    c8 = b8["method_C_procrustes_o_r_merge"]
    assert c8["orth_err"] < 1e-13
    assert c8["abs_det_err"] < 1e-13
    assert c8["dual_task_mean_mse"] < a8["dual_task_mean_mse"] * 0.1
    assert c8["dual_task_mean_mse"] < b8_ta["dual_task_mean_mse"] * 0.2
    # Rank-deficient negative control
    rd = b8["rank_deficient_control"]
    assert rd["orth_err"] < 1e-13
    assert rd["abs_det_err"] < 1e-13

    # WASM parity
    w = data["wasm32_parity"]
    assert w["imports_count"] == 0
    assert w["zero_imports_ok"] is True
    assert w["parity_ok"] is True
    assert w["b7_wasm_max_orth_err"] < 1e-13
    assert w["b8_wasm_orth_err"] < 1e-13


def test_b9_xl3_three_way_verified_and_lean4_clean():
    b9 = _load()["b9_xl3_verified"]
    assert b9["three_way_verified"] is True

    isa = b9["isa_counts"]
    assert isa["native_zmm"] > 0
    assert isa["native_vpternlogd"] > 0
    assert isa["wasm_v128"] > 0
    assert isa["wasm_imports"] == 0

    # 1T == 4T SHA-256 bit-exact determinism
    det = b9["determinism_1t_eq_4t"]
    assert det["all_bit_exact_sha256"] is True
    for info in det["kernels"].values():
        assert info["bit_exact"] is True
        assert info["sha256_1t"] == info["sha256_4t"]

    # Freivalds
    fv = b9["freivalds"]
    assert fv["passed_1t"] >= 25 and fv["failed_1t"] == 0
    assert fv["passed_4t"] >= 25 and fv["failed_4t"] == 0

    # WASM SIMD128 parity
    p = b9["parity"]
    assert p["ternlog_wasm_bit_exact"] is True
    assert p["max_wasm_vs_native_diff"] < 1e-5
    assert p["dual_bound_violations"] == 0

    # Lean 4 exact-rational Bernstein certificate (live disk check)
    lean = b9["lean4_bernstein"]
    assert lean["integrity_ok"] is True
    assert lean["zero_sorry"] is True
    assert lean["zero_axiom"] is True
    assert lean["tamper_rejected"] is True
    assert lean["native_all_inside_hull"] is True
    assert lean["wasm_all_inside_hull"] is True
    assert lean["native_vs_lean_poly_max_err"] <= lean["rem_bound"]
    assert lean["wasm_vs_lean_poly_max_err"] <= lean["rem_bound"]

    lean_txt = LEAN_CERT.read_text(encoding="utf-8")
    assert "sorry" not in lean_txt
    assert "axiom " not in lean_txt


def test_b10_xeno_stack_end_to_end_composed():
    b10 = _load()["b10_xeno_stack"]
    assert b10["all_passed"] is True

    wl = b10["workload"]
    assert wl["T"] == 4096 and wl["D"] == 64 and wl["n_layers"] == 2

    comp = b10["compression"]
    assert comp["xbt1_unpacked_scratch_bytes"] == 0
    assert comp["combined_compression_ratio"] > 2.0

    attn = b10["attention_efficiency"]
    assert attn["exp_savings_pct"] > 90.0
    assert attn["bound_violations"] == 0

    spec = b10["speculative_decoding"]
    assert spec["avg_total_tokens_per_step"] > 1.2

    fr = b10["fault_resilience"]
    assert fr["unhealed_has_nonfinite"] is True
    assert fr["faults_detected"] == fr["faults_injected"] == 2
    assert fr["faults_healed"] == 2
    assert fr["post_heal_bad_pages"] == 0
    assert fr["kv_byte_exact_layer0"] is True
    assert fr["kv_byte_exact_layer1"] is True
    assert fr["fault_survival_pct"] == 100.0

    p = b10["parity"]
    assert p["healed_vs_clean_bf16_max_err"] < 1e-5
    assert p["cosine_vs_fp32"] > 0.9999

    perf = b10["performance"]
    assert perf["per_step_speedup"] > 1.0
    assert perf["composed_effective_speedup"] > 2.0
