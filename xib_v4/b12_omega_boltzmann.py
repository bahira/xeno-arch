"""XIB-v4 Breakthrough B12: OMEGA-BOLTZMANN Exact Zero-MCMC Sampler.

Pure stdlib runner (zero numpy / AVX-512 dependency). Composes:
  - xpv4-quantum-d128 / B11 monotonic envelope tree bounds
  - omega-inference style telescoping rejection envelope sampling
Draws exact i.i.d. Boltzmann samples z ~ exp(-beta E(z)) / Z with zero MCMC
burn-in or bias, bit-identical between native C11 (.so) and zero-import WASM32.
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results" / "xib_v4_b12_omega_boltzmann.json"
SO_PATH = NATIVE / "libxib4_quantum_thermo.so"
WASM_PATH = NATIVE / "xib4_quantum_thermo.wasm"

DEFAULT_SEED = 0x243F6A8885A308D3
SAMPLE_SEED = 0x9E3779B97F4A7C15
MODE_MAP = {"random": 0, "decoupled": 1, "ferro": 2, "zero": 3}
SCRATCH_BYTES = 12 * 1024 * 1024


def _load_so():
    lib = ctypes.CDLL(str(SO_PATH))
    lib.b11_make_ising_model.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.b11_make_ising_model.restype = None
    lib.b12_omega_boltzmann_sample.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.b12_omega_boltzmann_sample.restype = ctypes.c_int
    return lib


def run_native_sample(
    nq: int, mode: str, eps: float, n_samples: int,
    beta: float = 2.0, seed: int = DEFAULT_SEED, sample_seed: int = SAMPLE_SEED,
    max_nodes: int = 120000,
) -> tuple[dict, list[int]]:
    lib = _load_so()
    h = (ctypes.c_double * nq)()
    j = (ctypes.c_double * (nq * nq))()
    lib.b11_make_ising_model(nq, seed, MODE_MAP[mode], 1.0, 0.75, h, j)
    scratch = ctypes.create_string_buffer(SCRATCH_BYTES)
    samples = (ctypes.c_uint64 * n_samples)()
    stats = (ctypes.c_double * 10)()
    t0 = time.perf_counter()
    rc = lib.b12_omega_boltzmann_sample(
        nq, h, j, beta, eps, max_nodes, sample_seed, n_samples,
        scratch, SCRATCH_BYTES, samples, stats,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"b12_omega_boltzmann_sample failed rc={rc}")
    res = {
        "nq": nq,
        "mode": mode,
        "eps": eps,
        "beta": beta,
        "n_samples": int(stats[0]),
        "total_trials": int(stats[1]),
        "accept_rate": round(float(stats[2]), 6),
        "empirical_mean_energy": float(stats[3]),
        "e_gs": float(stats[4]),
        "f_lo": float(stats[5]),
        "f_hi": float(stats[6]),
        "bracket_width": float(stats[7]),
        "partition_blocks": int(stats[8]),
        "ground_hits": int(stats[9]),
        "elapsed_ms": round(ms, 4),
    }
    return res, [int(samples[i]) for i in range(n_samples)]


def run_wasm_sample(cases: list[dict]) -> tuple[dict, list[list[int]]]:
    js = r"""
const fs = require("fs");
const path = process.argv[1];
const cases = JSON.parse(process.argv[2]);
const buf = fs.readFileSync(path);
const mod = new WebAssembly.Module(buf);
const imports = WebAssembly.Module.imports(mod);
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const mem = ex.memory;
const heapBase = (ex.xib4_qt_wasm_heap_base() + 15) & ~15;
const scratchBytes = 10 * 1024 * 1024;
const results = [];
const allSamples = [];
for (const c of cases) {
  const nq = c.nq;
  const hPtr = heapBase;
  const jPtr = hPtr + nq * 8;
  const stPtr = jPtr + nq * nq * 8;
  const outPtr = (stPtr + 10 * 8 + 15) & ~15;
  const scrPtr = (outPtr + c.n_samples * 8 + 15) & ~15;
  ex.b11_make_ising_model(nq, BigInt(c.seed), c.mode_id, 1.0, 0.75, hPtr, jPtr);
  const t0 = performance.now();
  const rc = ex.b12_omega_boltzmann_sample(
    nq, hPtr, jPtr, c.beta, c.eps, c.max_nodes, BigInt(c.sample_seed), c.n_samples,
    scrPtr, scratchBytes, outPtr, stPtr
  );
  const ms = performance.now() - t0;
  if (rc !== 0) throw new Error("wasm b12 rc=" + rc);
  const s = new Float64Array(mem.buffer, stPtr, 10);
  const smp = new BigUint64Array(mem.buffer, outPtr, c.n_samples);
  results.push({
    nq, mode: c.mode, eps: c.eps, beta: c.beta,
    n_samples: Math.trunc(s[0]), total_trials: Math.trunc(s[1]),
    accept_rate: Number(s[2].toFixed(6)), empirical_mean_energy: s[3],
    e_gs: s[4], f_lo: s[5], f_hi: s[6], bracket_width: s[7],
    partition_blocks: Math.trunc(s[8]), ground_hits: Math.trunc(s[9]),
    elapsed_ms: Number(ms.toFixed(4)),
  });
  allSamples.push(Array.from(smp, x => x.toString()));
}
console.log(JSON.stringify({wasm_bytes: buf.length, imports_count: imports.length, results, samples: allSamples}));
"""
    payload = [
        {
            "nq": c["nq"], "mode": c["mode"], "mode_id": MODE_MAP[c["mode"]],
            "eps": c["eps"], "beta": c.get("beta", 2.0),
            "seed": str(c.get("seed", DEFAULT_SEED)),
            "sample_seed": str(c.get("sample_seed", SAMPLE_SEED)),
            "n_samples": c["n_samples"], "max_nodes": c.get("max_nodes", 120000),
        }
        for c in cases
    ]
    r = subprocess.run(
        ["node", "-e", js, str(WASM_PATH), json.dumps(payload)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(r.stdout)
    samples = [[int(x) for x in arr] for arr in data["samples"]]
    return {"wasm_bytes": data["wasm_bytes"], "imports_count": data["imports_count"], "results": data["results"]}, samples


def exact_pmf_check(nq: int, mode: str, beta: float, samples: list[int], seed: int = DEFAULT_SEED) -> dict:
    lib = _load_so()
    h = (ctypes.c_double * nq)()
    j = (ctypes.c_double * (nq * nq))()
    lib.b11_make_ising_model(nq, seed, MODE_MAP[mode], 1.0, 0.75, h, j)
    hv = [float(h[i]) for i in range(nq)]
    jv = [[float(j[a * nq + b]) for b in range(nq)] for a in range(nq)]
    n_states = 1 << nq
    energies = [0.0] * n_states
    for st in range(n_states):
        z = [-1.0 if ((st >> i) & 1) else 1.0 for i in range(nq)]
        e = 0.0
        for i in range(nq):
            e += hv[i] * z[i]
        for i in range(nq):
            for k in range(i + 1, nq):
                e += jv[i][k] * z[i] * z[k]
        energies[st] = e
    e_min = min(energies)
    weights = [math.exp(-beta * (e - e_min)) for e in energies]
    Z = sum(weights)
    probs = [w / Z for w in weights]
    mean_e = sum(p * e for p, e in zip(probs, energies))
    var_e = sum(p * (e - mean_e) ** 2 for p, e in zip(probs, energies))
    std_e = math.sqrt(max(0.0, var_e))
    gs_prob = sum(p for p, e in zip(probs, energies) if abs(e - e_min) <= 1e-9)

    counts = [0] * n_states
    for s in samples:
        counts[s] += 1
    n = len(samples)
    emp_tvd = 0.5 * sum(abs(counts[i] / n - probs[i]) for i in range(n_states))
    emp_mean = sum(energies[s] for s in samples) / n
    se = std_e / math.sqrt(n) if n > 0 else 0.0
    z_score = abs(emp_mean - mean_e) / se if se > 0 else 0.0
    return {
        "exact_mean_energy": round(mean_e, 8),
        "exact_std_energy": round(std_e, 8),
        "exact_ground_prob": round(gs_prob, 6),
        "empirical_mean_energy": round(emp_mean, 8),
        "mean_energy_z_score": round(z_score, 4),
        "empirical_tvd": round(emp_tvd, 6),
    }


def main() -> None:
    cases = [
        {"nq": 12, "mode": "random", "eps": 0.01, "n_samples": 20000},
        {"nq": 20, "mode": "random", "eps": 0.01, "n_samples": 2000},
        {"nq": 24, "mode": "random", "eps": 0.05, "n_samples": 1000},
    ]
    native_results = []
    native_samples = []
    for c in cases:
        res, smp = run_native_sample(c["nq"], c["mode"], c["eps"], c["n_samples"])
        native_results.append(res)
        native_samples.append(smp)
    wasm_bundle, wasm_samples = run_wasm_sample(cases)

    mismatches = [
        sum(1 for a, b in zip(ns, ws) if a != b)
        for ns, ws in zip(native_samples, wasm_samples)
    ]
    pmf_12 = exact_pmf_check(12, "random", 2.0, native_samples[0])
    summary = {
        "breakthrough": "B12",
        "name": "OMEGA-BOLTZMANN",
        "synergy": "omega-inference (envelope_sample) x xpv4-quantum-d128 (B11)",
        "wasm_bytes": wasm_bundle["wasm_bytes"],
        "wasm_imports_count": wasm_bundle["imports_count"],
        "native_vs_wasm_sample_mismatches": mismatches,
        "all_draws_bit_identical": all(m == 0 for m in mismatches),
        "nq12_exact_pmf_check": pmf_12,
        "native_results": native_results,
        "wasm_results": wasm_bundle["results"],
    }
    RESULTS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["all_draws_bit_identical"], f"Sample mismatch: {mismatches}"
    assert pmf_12["mean_energy_z_score"] < 4.0, f"Energy z-score too high: {pmf_12}"


if __name__ == "__main__":
    main()
