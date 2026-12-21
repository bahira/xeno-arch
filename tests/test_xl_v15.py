"""Tests verifying the XL v1.5 single-source compiler showdown in xeno-arch."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results" / "xl_v15_showdown.json"


def _load() -> dict:
    assert RESULTS.exists(), f"Missing {RESULTS}; run python -m xib_v2.run_xl_v15_bench"
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_xl_v15_artifacts_exist():
    for name in (
        "xl_v15_bench.xl",
        "xl_v14_baseline.xl",
        "libxl_v15_native.so",
        "libxl_v14_avx2.so",
        "libxl_v15_c99_ref.so",
        "xl_v15_bench.wasm",
    ):
        p = NATIVE / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"


def test_xl_v15_isa_and_wasm_zero_imports():
    data = _load()
    isa = data["isa_stats"]
    assert isa["xl_v15_native"]["zmm"] >= 100
    assert isa["xl_v15_native"]["vpternlogd"] >= 1
    assert isa["xl_v14_avx2"]["zmm"] == 0
    assert isa["wasm32"]["imports"] == 0
    assert isa["wasm32"]["bytes"] < 16384

    # Double-check actual WASM binary live with Node.js
    js = (
        f"const fs=require('fs');"
        f"const m=new WebAssembly.Module(fs.readFileSync({str(NATIVE / 'xl_v15_bench.wasm')!r}));"
        f"console.log(WebAssembly.Module.imports(m).length);"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "0"


def test_xl_v15_determinism_and_freivalds():
    data = _load()
    p = data["parity"]
    assert p["all_det_1t_eq_4t"] is True
    for k in data["kernels"]:
        assert k["det_1t_eq_4t"] is True, f"1T != 4T on {k['key']}"
    assert p["freivalds_passed"] >= 100
    assert p["freivalds_failed"] == 0


def test_xl_v15_numerical_and_bit_parity():
    data = _load()
    p = data["parity"]
    assert p["ternlog_bit_exact_vs_c99"] is True
    assert p["ternlog_bit_exact_vs_wasm"] is True
    assert p["gelu_linf_vs_exact_erf"] <= 0.018
    assert p["gelu_wasm_max_diff_vs_native"] < 1e-4
    assert p["sgemm_max_abs_diff_vs_c99"] < 1e-4
    assert p["sgemm_max_abs_diff_vs_np"] < 1e-4
    assert p["sgemm_wasm_max_diff_vs_native"] < 1e-4
    assert p["photon_lb_max_diff_vs_c99"] < 1e-4
    assert p["photon_ub_max_diff_vs_c99"] < 1e-4
    assert p["so3_max_diff_vs_c99"] < 1e-4
    assert p["so3_isometry_max_norm_err"] < 1e-5


def test_xl_v15_speedups_vs_v14():
    data = _load()
    by_key = {k["key"]: k for k in data["kernels"]}
    assert by_key["gelu_spear"]["speedup_v15_vs_v14"] >= 2.0
    # Under xlc v1.6, the AVX2 1T baseline also accelerated 2.80x (503 -> 179 us) via blendv+multi-sum,
    # while AVX-512F 4T dropped 135 -> 79.9 us (6.30x vs original v1.4 scalar-inner loop).
    assert by_key["photon_dual_bounds"]["speedup_v15_vs_v14"] >= 2.0
    assert by_key["so3_batch"]["speedup_v15_vs_v14"] >= 2.0
    assert by_key["sgemm_verified"]["speedup_v15_vs_v14"] >= 1.1
