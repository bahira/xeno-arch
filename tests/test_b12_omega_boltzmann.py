"""Portable tests for B12 OMEGA-BOLTZMANN exact zero-MCMC Boltzmann sampler."""
from __future__ import annotations

import json

from xib_v4.b12_omega_boltzmann import (
    RESULTS,
    exact_pmf_check,
    run_native_sample,
    run_wasm_sample,
)


def test_b12_exact_pmf_and_bit_exact_wasm_parity():
    cases = [
        {"nq": 12, "mode": "random", "eps": 0.01, "n_samples": 10000},
        {"nq": 20, "mode": "random", "eps": 0.01, "n_samples": 1000},
    ]
    native_res, native_smp = [], []
    for c in cases:
        r, s = run_native_sample(c["nq"], c["mode"], c["eps"], c["n_samples"])
        native_res.append(r)
        native_smp.append(s)
    wasm_bundle, wasm_smp = run_wasm_sample(cases)
    assert wasm_bundle["imports_count"] == 0
    for ns, ws in zip(native_smp, wasm_smp):
        assert ns == ws
    assert native_res[0]["accept_rate"] > 0.90
    assert native_res[1]["accept_rate"] > 0.90
    pmf = exact_pmf_check(12, "random", 2.0, native_smp[0])
    assert pmf["mean_energy_z_score"] < 4.0
    # Theoretical exact i.i.d. E[TVD] over 4096 states at n=10000 is 0.053111.
    assert pmf["empirical_tvd"] < 0.07


def test_b12_results_artifact_schema():
    assert RESULTS.exists()
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert data["breakthrough"] == "B12"
    assert data["wasm_imports_count"] == 0
    assert data["all_draws_bit_identical"] is True
    assert data["nq12_exact_pmf_check"]["mean_energy_z_score"] < 4.0
    by_nq = {r["nq"]: r for r in data["native_results"]}
    assert by_nq[20]["accept_rate"] > 0.95
    assert by_nq[24]["accept_rate"] > 0.85
