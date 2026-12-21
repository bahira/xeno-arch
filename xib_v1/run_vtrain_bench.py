"""6-Certificate Formally Verified Training Benchmark (XENO-VTRAIN).

Measures apples-to-apples speedups (Python/NumPy vs C99 AVX-512 1T vs 4T OpenMP vs 0-import WASM)
and validates all 6 formal training certificates:
  1. Determinism Proof          : SHA-256(1T) == SHA-256(4T) on LIE-KAN-SSM and TinyLM
  2. Freivalds SDC Proof        : 100/100 injected bit-flips caught, 0/100 false positives
  3. Forward & Adjoint Isometry : < 1e-13 across all epochs + OOD L=64 >= 98%
  4. Mid-Training Lazarus Chaos : 4-byte burst mid-training -> SHA-256(healed) == SHA-256(clean)
  5. Post-Training Bernstein    : 100.0% exact rational hull containment (kernel-forge)
  6. Zero-Import WASM Live      : 0 imports, real S_3 + TERNLOG + Freivalds + Lazarus inside wasm32
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict

import numpy as np

from xeno_arch.ecosystem import ARCH_ROOT
from xeno_arch.lie_kan_ssm import CubicKAN1D, LieKanSSM
from xeno_arch.ternlog_net import TernlogNet
from xeno_arch.vtrain import (
    bench_freivalds_sdc_native,
    load_vtrain_lib,
    train_lie_ssm_native,
    train_ternlog_native,
    train_tinylm_native,
    verify_wasm_vtrain_node,
)
from xib_v1.tasks import make_cert_dataset, make_log_synth_dataset, make_s3_dataset


def run_vtrain_suite() -> Dict[str, Any]:
    lib = load_vtrain_lib()
    s3 = make_s3_dataset(n_train=480, n_id=180, n_ood=256, ood_len=64)
    log_ds = make_log_synth_dataset()
    cert_ds = make_cert_dataset(n_train=160, n_id=256, n_ood=256)

    print("[VTRAIN] 1. Measuring LIE-KAN-SSM (S3, 45 ep): NumPy vs C99 1T vs C99 4T OpenMP...")
    t0 = time.perf_counter()
    py_lie = LieKanSSM(vocab_size=6, num_classes=6, n_blocks=4, seed=42)
    py_lie.fit_classifier(s3["train"], epochs=45, batch_size=24, lr=0.06, lr_min=0.005, seed=42)
    py_lie_ms = (time.perf_counter() - t0) * 1000.0
    py_lie_ood = round(100.0 * float(np.mean(py_lie.predict_batch(s3["ood_x"]) == s3["ood_y"])), 2)

    c1_lie = train_lie_ssm_native(s3, epochs=45, threads=1, seed=42)
    c4_lie = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42)
    c4_lie_corrupt = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42, corrupt_epoch=20, enable_lazarus=0)
    c4_lie_healed = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42, corrupt_epoch=20, enable_lazarus=1)

    print("[VTRAIN] 2. Measuring TERNLOG-NET (MAJ3+XOR3, 450 ep): NumPy vs C99 1T...")
    t1 = time.perf_counter()
    py_tl = TernlogNet(n_inputs=6, layer_widths=[2], seed=42)
    py_tl.wires[0] = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    py_tl.fit(log_ds["train_x"], log_ds["train_y"], epochs=450, lr=0.25, tau_start=1.0, tau_end=0.1)
    py_tl_ms = (time.perf_counter() - t1) * 1000.0
    c_tl = train_ternlog_native(log_ds, epochs=450, lr=0.25, seed=42)

    print("[VTRAIN] 3. Measuring TinyLM (2L Causal Transformer, AVX-512 + 4T OpenMP + Chaos)...")
    lm_1t = train_tinylm_native(epochs=140, lr=0.015, threads=1, seed=2026)
    lm_4t = train_tinylm_native(epochs=140, lr=0.015, threads=4, seed=2026)
    lm_corrupt = train_tinylm_native(epochs=140, lr=0.015, threads=4, seed=2026, corrupt_epoch=50, enable_lazarus=0)
    lm_healed = train_tinylm_native(epochs=140, lr=0.015, threads=4, seed=2026, corrupt_epoch=50, enable_lazarus=1)

    print("[VTRAIN] 4. Running Freivalds SDC fault-injection sweep (128, 256, 512)...")
    fv_bench = bench_freivalds_sdc_native(sizes=(128, 256, 512), n_trials=100, n_probes=4)

    print("[VTRAIN] 5. Checking post-training Bernstein containment (kernel-forge)...")
    kan = CubicKAN1D(n_segments=8, lo=-1.5, hi=1.5, seed=42)
    kan.fit(cert_ds["x_train"], cert_ds["y_train"], epochs=450, lr=0.04)
    contained = 0
    for xv in cert_ds["x_id"]:
        xf = float(xv)
        y_hat = float(kan.forward(np.array([xf]))[0])
        lo, hi = kan.certify_interval(xf - 0.05, xf + 0.05, nextra=12)
        if lo <= y_hat <= hi:
            contained += 1
    bernstein_pct = round(100.0 * contained / len(cert_ds["x_id"]), 2)

    print("[VTRAIN] 6. Running zero-import freestanding xeno_vtrain.wasm in Node.js...")
    wasm_res = verify_wasm_vtrain_node()

    # Strip raw numpy params before JSON dump
    def strip_p(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "params"}

    certificates = {
        "1_determinism_1t_eq_4t": {
            "pass": (c1_lie["sha256"] == c4_lie["sha256"]) and (lm_1t["sha256"] == lm_4t["sha256"]),
            "lie_1t_sha256": c1_lie["sha256"],
            "lie_4t_sha256": c4_lie["sha256"],
            "lie_exact_match": c1_lie["sha256"] == c4_lie["sha256"],
            "tinylm_1t_sha256": lm_1t["sha256"],
            "tinylm_4t_sha256": lm_4t["sha256"],
            "tinylm_exact_match": lm_1t["sha256"] == lm_4t["sha256"],
        },
        "2_freivalds_sdc_audit": {
            "pass": all(b["faults_caught"] == b["trials"] and b["false_positives"] == 0 for b in fv_bench)
            and c4_lie["freivalds_failed"] == 0 and lm_4t["freivalds_failed"] == 0,
            "gemm_sweeps": fv_bench,
            "lie_checks_passed": c4_lie["freivalds_passed"],
            "tinylm_checks_passed": lm_4t["freivalds_passed"],
        },
        "3_so3_isometry_and_ood": {
            "pass": c4_lie["max_fwd_isometry_err"] < 1e-13
            and c4_lie["max_bwd_isometry_err"] < 1e-13
            and c4_lie["ood_l64_acc_pct"] >= 98.0,
            "max_fwd_isometry_err": c4_lie["max_fwd_isometry_err"],
            "max_bwd_isometry_err": c4_lie["max_bwd_isometry_err"],
            "id_acc_pct": c4_lie["id_acc_pct"],
            "ood_l64_acc_pct": c4_lie["ood_l64_acc_pct"],
        },
        "4_mid_training_lazarus_chaos": {
            "pass": (c4_lie_healed["sha256"] == c4_lie["sha256"])
            and (lm_healed["sha256"] == lm_4t["sha256"])
            and (c4_lie_corrupt["sha256"] != c4_lie["sha256"])
            and (lm_corrupt["sha256"] != lm_4t["sha256"]),
            "lie_corrupt_unprotected_ood_pct": c4_lie_corrupt["ood_l64_acc_pct"],
            "lie_corrupt_loss": c4_lie_corrupt["final_loss"],
            "lie_healed_matches_clean_sha256": c4_lie_healed["sha256"] == c4_lie["sha256"],
            "lie_healed_ood_pct": c4_lie_healed["ood_l64_acc_pct"],
            "tinylm_corrupt_nan_detected": lm_corrupt["nan_detected"],
            "tinylm_corrupt_loss": lm_corrupt["final_loss"],
            "tinylm_healed_matches_clean_sha256": lm_healed["sha256"] == lm_4t["sha256"],
            "tinylm_healed_loss": lm_healed["final_loss"],
        },
        "5_post_training_bernstein_hull": {
            "pass": bernstein_pct == 100.0,
            "containment_soundness_pct": bernstein_pct,
        },
        "6_wasm_zero_import_live_training": {
            "pass": wasm_res["imports"] == 0
            and wasm_res["lie_ood_l64_acc_pct"] >= 95.0
            and wasm_res["lie_healed_matches_clean_exact"]
            and wasm_res["ternlog_exact_gates"]
            and wasm_res["freivalds_clean_ok"]
            and wasm_res["freivalds_fault_caught"],
            "wasm": wasm_res,
        },
    }

    speedups = {
        "lie_ssm_s3_45ep": {
            "numpy_ms": round(py_lie_ms, 2),
            "numpy_ood_l64_pct": py_lie_ood,
            "c99_1t_ms": round(c1_lie["elapsed_ms"], 2),
            "c99_4t_omp_ms": round(c4_lie["elapsed_ms"], 2),
            "wasm_ms": wasm_res["lie_clean_ms"],
            "speedup_c1_vs_numpy": round(py_lie_ms / max(c1_lie["elapsed_ms"], 1e-6), 1),
            "speedup_c4_vs_numpy": round(py_lie_ms / max(c4_lie["elapsed_ms"], 1e-6), 1),
            "speedup_c4_vs_c1": round(c1_lie["elapsed_ms"] / max(c4_lie["elapsed_ms"], 1e-6), 2),
        },
        "ternlog_net_450ep": {
            "numpy_ms": round(py_tl_ms, 2),
            "c99_1t_ms": round(c_tl["elapsed_ms"], 2),
            "wasm_ms": wasm_res["ternlog_ms"],
            "speedup_c1_vs_numpy": round(py_tl_ms / max(c_tl["elapsed_ms"], 1e-6), 1),
            "c99_heldout_pct": c_tl["heldout_acc_pct"],
            "c99_imm8": c_tl["imm8"],
        },
        "tinylm_avx512_140ep": {
            "params": lm_4t["param_count"],
            "c99_1t_ms": round(lm_1t["elapsed_ms"], 2),
            "c99_4t_omp_ms": round(lm_4t["elapsed_ms"], 2),
            "speedup_4t_vs_1t": round(lm_1t["elapsed_ms"] / max(lm_4t["elapsed_ms"], 1e-6), 2),
            "tokens_per_sec_4t": lm_4t["tokens_per_sec"],
            "initial_loss": lm_4t["initial_loss"],
            "final_loss": lm_4t["final_loss"],
            "generated_sample": lm_4t["generated_sample"],
            "xbt1_compression": lm_4t["xbt1_compression"],
            "xbt1_memcmp_zero": lm_4t["xbt1_memcmp_zero"],
        },
    }

    receipt = {
        "engine": "XENO-VTRAIN",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "has_avx512f": bool(lib.vtrain_has_avx512f()),
        "all_6_certificates_pass": all(c["pass"] for c in certificates.values()),
        "speedups": speedups,
        "certificates": certificates,
        "runs": {
            "lie_1t": strip_p(c1_lie),
            "lie_4t": strip_p(c4_lie),
            "lie_corrupt": strip_p(c4_lie_corrupt),
            "lie_healed": strip_p(c4_lie_healed),
            "ternlog_c": c_tl,
            "tinylm_1t": lm_1t,
            "tinylm_4t": lm_4t,
            "tinylm_corrupt": lm_corrupt,
            "tinylm_healed": lm_healed,
        },
    }

    out_path = ARCH_ROOT / "results" / "vtrain_certificate.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[VTRAIN] Saved receipt -> {out_path}")
    return receipt


if __name__ == "__main__":
    r = run_vtrain_suite()
    print("\n=== XENO-VTRAIN 6-CERTIFICATE RECEIPT ===")
    for k, v in r["certificates"].items():
        print(f"  {k:34s}  {'PASS' if v['pass'] else 'FAIL'}")
    print("\n=== SPEEDUPS ===")
    sp = r["speedups"]
    print(f"  LIE-KAN-SSM : NumPy {sp['lie_ssm_s3_45ep']['numpy_ms']}ms -> C99 1T {sp['lie_ssm_s3_45ep']['c99_1t_ms']}ms -> C99 4T {sp['lie_ssm_s3_45ep']['c99_4t_omp_ms']}ms ({sp['lie_ssm_s3_45ep']['speedup_c4_vs_numpy']}x) | WASM {sp['lie_ssm_s3_45ep']['wasm_ms']}ms")
    print(f"  TERNLOG-NET : NumPy {sp['ternlog_net_450ep']['numpy_ms']}ms -> C99 {sp['ternlog_net_450ep']['c99_1t_ms']}ms ({sp['ternlog_net_450ep']['speedup_c1_vs_numpy']}x) | WASM {sp['ternlog_net_450ep']['wasm_ms']}ms")
    print(f"  TinyLM      : C99 1T {sp['tinylm_avx512_140ep']['c99_1t_ms']}ms -> 4T {sp['tinylm_avx512_140ep']['c99_4t_omp_ms']}ms ({sp['tinylm_avx512_140ep']['speedup_4t_vs_1t']}x) | {sp['tinylm_avx512_140ep']['tokens_per_sec_4t']} tok/s | loss {sp['tinylm_avx512_140ep']['initial_loss']} -> {sp['tinylm_avx512_140ep']['final_loss']}")
    print(f"  Sample      : {sp['tinylm_avx512_140ep']['generated_sample']}")
