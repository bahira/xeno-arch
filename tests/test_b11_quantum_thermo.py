"""Portable verification tests for XIB-v4 Breakthrough B11 (QUANTUM-THERMO-EBM).

Zero numpy or AVX-512 requirement — runs identically on x86_64 and ARM64 CI.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from xib_v4.b11_quantum_thermo import RESULTS, WASM_PATH, run_native, run_wasm_batch


def test_b11_wasm_zero_imports():
    assert WASM_PATH.exists() and WASM_PATH.stat().st_size > 0
    js = (
        "const fs=require('fs');"
        f"const m=new WebAssembly.Module(fs.readFileSync({str(WASM_PATH)!r}));"
        "console.log(WebAssembly.Module.imports(m).length);"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "0"


def test_b11_live_native_and_wasm_parity():
    cases = [
        {"nq": 16, "mode": "random", "eps": 0.01, "verify": 1},
        {"nq": 16, "mode": "decoupled", "eps": 0.01, "verify": 1},
        {"nq": 16, "mode": "ferro", "eps": 0.05, "verify": 1},
        {"nq": 16, "mode": "zero", "eps": 0.05, "verify": 1},
        {"nq": 20, "mode": "random", "eps": 0.01, "verify": 1},
    ]
    wasm_bundle = run_wasm_batch(cases)
    assert wasm_bundle["imports_count"] == 0
    for c, wr in zip(cases, wasm_bundle["results"]):
        nr = run_native(c["nq"], c["mode"], c["eps"], c["verify"])
        assert nr["hit"] == 1 and wr["hit"] == 1
        assert nr["ground_certified"] == 1 and wr["ground_certified"] == 1
        assert nr["bracket_ok"] == 1 and wr["bracket_ok"] == 1
        assert nr["thermo_certified"] == 1 and wr["thermo_certified"] == 1
        assert nr["bound_viol"] == 0 and wr["bound_viol"] == 0
        if c["mode"] in ("random", "decoupled"):
            assert nr["target_met"] == 1 and nr["bracket_width"] <= c["eps"]
            assert wr["target_met"] == 1 and wr["bracket_width"] <= c["eps"]
        assert abs(nr["e_gs"] - wr["e_gs"]) < 1e-9
        assert abs(nr["f_lo"] - wr["f_lo"]) < 1e-8
        assert abs(nr["f_hi"] - wr["f_hi"]) < 1e-8


def test_b11_results_artifact_schema():
    assert RESULTS.exists()
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert data["breakthrough"] == "B11"
    assert data["wasm_imports_count"] == 0
    assert data["parity_ok"] is True
    assert data["max_abs_e_gs_diff_native_vs_wasm"] < 1e-9
    assert data["max_abs_f_diff_native_vs_wasm"] < 1e-8
    by_key = {(r["nq"], r["mode"]): r for r in data["native_results"]}
    assert by_key[(20, "random")]["hit"] == 1
    assert by_key[(20, "random")]["target_met"] == 1
    assert by_key[(24, "random")]["ground_certified"] == 1
    assert by_key[(24, "random")]["thermo_certified"] == 1
    assert by_key[(24, "random")]["pruned_fraction"] > 0.999
