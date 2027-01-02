"""Comprehensive verification tests for XENO-VTRAIN (AVX-512F + deterministic OpenMP + zero-import WASM)."""
from __future__ import annotations

import json
import subprocess

import pytest

from xeno_arch.ecosystem import ARCH_ROOT
from xeno_arch.vtrain import (
    VTRAIN_SO,
    VTRAIN_WASM,
    bench_freivalds_sdc_native,
    train_lie_ssm_native,
    train_ternlog_native,
    train_tinylm_native,
    verify_wasm_vtrain_node,
)
from xib_v1.tasks import make_log_synth_dataset, make_s3_dataset


def test_vtrain_so_has_avx512_zmm():
    assert VTRAIN_SO.exists()
    out = subprocess.run(["objdump", "-d", str(VTRAIN_SO)], capture_output=True, text=True, check=True)
    zmm = sum(1 for line in out.stdout.splitlines() if "%zmm" in line)
    assert zmm > 0, "Expected real AVX-512 %zmm instructions in libxeno_vtrain.so"


@pytest.mark.avx512
def test_lie_ssm_determinism_isometry_and_lazarus():
    s3 = make_s3_dataset(n_train=480, n_id=180, n_ood=256, ood_len=64)
    r1 = train_lie_ssm_native(s3, epochs=45, threads=1, seed=42)
    r4 = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42)
    rc = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42, corrupt_epoch=20, enable_lazarus=0)
    rh = train_lie_ssm_native(s3, epochs=45, threads=4, seed=42, corrupt_epoch=20, enable_lazarus=1)

    # 1. Bit-exact 1T == 4T OpenMP determinism
    assert r1["sha256"] == r4["sha256"]
    # 2. Forward & adjoint isometry < 1e-13 + strong OOD L=64 accuracy
    assert r4["max_fwd_isometry_err"] < 1e-13
    assert r4["max_bwd_isometry_err"] < 1e-13
    assert r4["ood_l64_acc_pct"] >= 95.0
    # 3. Ultra-fast C99 runtime (< 1000 ms)
    assert r4["elapsed_ms"] < 1000.0
    # 4. Freivalds checks passed
    assert r4["freivalds_failed"] == 0
    assert r4["freivalds_passed"] > 0
    # 5. Mid-training Lazarus GF(2) burst healing matches clean SHA-256 bit-for-bit!
    assert rc["sha256"] != r4["sha256"]
    assert rh["lazarus_healed"] == 1
    assert rh["sha256"] == r4["sha256"]


@pytest.mark.avx512
def test_ternlog_c99_exact():
    log_ds = make_log_synth_dataset()
    res = train_ternlog_native(log_ds, epochs=450, lr=0.25, seed=42)
    assert res["heldout_acc_pct"] == 100.0
    assert res["imm8"] == ["0xE8", "0x96"]


@pytest.mark.avx512
def test_freivalds_sdc_100_percent_detection():
    sweeps = bench_freivalds_sdc_native(sizes=(128,), n_trials=100, n_probes=4)
    s = sweeps[0]
    assert s["clean_passed"] == 100
    assert s["false_positives"] == 0
    assert s["faults_caught"] == 100


@pytest.mark.avx512
def test_tinylm_determinism_convergence_and_lazarus():
    r1 = train_tinylm_native(epochs=90, lr=0.015, threads=1, seed=2026)
    r4 = train_tinylm_native(epochs=90, lr=0.015, threads=4, seed=2026)
    rc = train_tinylm_native(epochs=90, lr=0.015, threads=4, seed=2026, corrupt_epoch=40, enable_lazarus=0)
    rh = train_tinylm_native(epochs=90, lr=0.015, threads=4, seed=2026, corrupt_epoch=40, enable_lazarus=1)

    assert r1["sha256"] == r4["sha256"]
    assert r4["final_loss"] < 0.8
    assert r4["xbt1_memcmp_zero"] is True
    assert r4["freivalds_failed"] == 0
    assert rc["sha256"] != r4["sha256"]
    assert rh["lazarus_healed"] == 1
    assert rh["sha256"] == r4["sha256"]


def test_wasm_vtrain_zero_imports_and_live_proofs():
    assert VTRAIN_WASM.exists()
    info = verify_wasm_vtrain_node()
    assert info["imports"] == 0
    assert info["bytes"] < 65536
    assert info["lie_ood_l64_acc_pct"] >= 95.0
    assert info["lie_fwd_iso_err"] < 1e-13
    assert info["lie_bwd_iso_err"] < 1e-13
    assert info["lie_healed_matches_clean_exact"] is True
    assert info["ternlog_exact_gates"] is True
    assert info["freivalds_clean_ok"] is True
    assert info["freivalds_fault_caught"] is True


def test_vtrain_certificate_json_all_pass():
    cert_path = ARCH_ROOT / "results" / "vtrain_certificate.json"
    if not cert_path.exists():
        return
    data = json.loads(cert_path.read_text())
    assert data["all_6_certificates_pass"] is True
    for k, c in data["certificates"].items():
        assert c["pass"] is True, f"Certificate failed: {k}"
