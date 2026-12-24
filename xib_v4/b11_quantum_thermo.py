"""XIB-v4 Breakthrough B11: QUANTUM-THERMO-EBM (portable C11 + zero-import WASM32).

Pure stdlib runner — zero numpy or AVX-512 dependency — verifying exact
ground-state search (O(NQ) RAM DFS B&B) and THERMO_CERTIFIED(eps) free-energy
brackets across native C11 (.so) and live Node.js WebAssembly execution.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results" / "xib_v4_b11_quantum.json"
SO_PATH = NATIVE / "libxib4_quantum_thermo.so"
WASM_PATH = NATIVE / "xib4_quantum_thermo.wasm"

DEFAULT_SEED = 0x243F6A8885A308D3
MODE_MAP = {"random": 0, "decoupled": 1, "ferro": 2, "zero": 3}
SCRATCH_BYTES = 12 * 1024 * 1024  # 12 MiB (>300k ThermoNode entries)


def _load_so():
    lib = ctypes.CDLL(str(SO_PATH))
    lib.b11_make_ising_model.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.b11_make_ising_model.restype = None
    lib.b11_ising_solve.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.b11_ising_solve.restype = ctypes.c_int
    return lib


def run_native(nq: int, mode: str, eps: float, verify: int = 1,
               beta: float = 2.0, seed: int = DEFAULT_SEED, max_nodes: int = 200000) -> dict:
    lib = _load_so()
    h = (ctypes.c_double * nq)()
    j = (ctypes.c_double * (nq * nq))()
    lib.b11_make_ising_model(nq, seed, MODE_MAP[mode], 1.0, 0.75, h, j)
    scratch = ctypes.create_string_buffer(SCRATCH_BYTES)
    out = (ctypes.c_double * 16)()
    t0 = time.perf_counter()
    rc = lib.b11_ising_solve(nq, h, j, beta, eps, max_nodes, scratch, SCRATCH_BYTES, verify, out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"b11_ising_solve failed with rc={rc}")
    res = {
        "nq": nq,
        "mode": mode,
        "eps": eps,
        "beta": beta,
        "elapsed_ms": round(elapsed_ms, 4),
        "arg": int(out[0]),
        "e_gs": float(out[1]),
        "ground_nodes": int(out[2]),
        "pruned_fraction": round(float(out[3]), 6),
        "ground_certified": int(out[4]),
        "f_lo": float(out[5]),
        "f_hi": float(out[6]),
        "bracket_width": float(out[7]),
        "thermo_nodes": int(out[8]),
        "target_met": int(out[9]),
        "thermo_certified": int(out[10]),
    }
    if verify:
        res.update({
            "brute_e_gs": float(out[11]),
            "brute_f_exact": float(out[12]),
            "hit": int(out[13]),
            "bracket_ok": int(out[14]),
            "bound_viol": int(out[15]),
        })
    return res


def run_wasm_batch(cases: list[dict]) -> dict:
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
const out = [];
for (const c of cases) {
  const nq = c.nq;
  const hPtr = heapBase;
  const jPtr = hPtr + nq * 8;
  const outPtr = jPtr + nq * nq * 8;
  const scrPtr = (outPtr + 16 * 8 + 15) & ~15;
  ex.b11_make_ising_model(nq, BigInt(c.seed), c.mode_id, 1.0, 0.75, hPtr, jPtr);
  const t0 = performance.now();
  const rc = ex.b11_ising_solve(nq, hPtr, jPtr, c.beta, c.eps, c.max_nodes, scrPtr, scratchBytes, c.verify, outPtr);
  const ms = performance.now() - t0;
  if (rc !== 0) throw new Error("wasm rc=" + rc);
  const m = new Float64Array(mem.buffer, outPtr, 16);
  out.push({
    nq, mode: c.mode, eps: c.eps, elapsed_ms: Number(ms.toFixed(4)),
    arg: Math.trunc(m[0]), e_gs: m[1], ground_nodes: Math.trunc(m[2]),
    pruned_fraction: Number(m[3].toFixed(6)), ground_certified: Math.trunc(m[4]),
    f_lo: m[5], f_hi: m[6], bracket_width: m[7],
    thermo_nodes: Math.trunc(m[8]), target_met: Math.trunc(m[9]), thermo_certified: Math.trunc(m[10]),
    brute_e_gs: m[11], brute_f_exact: m[12],
    hit: Math.trunc(m[13]), bracket_ok: Math.trunc(m[14]), bound_viol: Math.trunc(m[15]),
  });
}
console.log(JSON.stringify({wasm_bytes: buf.length, imports_count: imports.length, results: out}));
"""
    payload = [
        {
            "nq": c["nq"],
            "mode": c["mode"],
            "mode_id": MODE_MAP[c["mode"]],
            "eps": c["eps"],
            "beta": c.get("beta", 2.0),
            "seed": str(c.get("seed", DEFAULT_SEED)),
            "max_nodes": c.get("max_nodes", 200000),
            "verify": c.get("verify", 1),
        }
        for c in cases
    ]
    r = subprocess.run(
        ["node", "-e", js, str(WASM_PATH), json.dumps(payload)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(r.stdout)


def main() -> None:
    cases = [
        {"nq": 20, "mode": "random", "eps": 0.01, "verify": 1},
        {"nq": 20, "mode": "decoupled", "eps": 0.01, "verify": 1},
        {"nq": 20, "mode": "ferro", "eps": 0.05, "verify": 1},
        {"nq": 20, "mode": "zero", "eps": 0.05, "verify": 1},
        {"nq": 24, "mode": "random", "eps": 0.05, "verify": 0},
    ]
    native_results = [
        run_native(c["nq"], c["mode"], c["eps"], c["verify"]) for c in cases
    ]
    wasm_bundle = run_wasm_batch(cases)
    wasm_results = wasm_bundle["results"]

    max_e_diff = 0.0
    max_f_diff = 0.0
    for nr, wr in zip(native_results, wasm_results):
        max_e_diff = max(max_e_diff, abs(nr["e_gs"] - wr["e_gs"]))
        max_f_diff = max(max_f_diff, abs(nr["f_lo"] - wr["f_lo"]), abs(nr["f_hi"] - wr["f_hi"]))

    summary = {
        "breakthrough": "B11",
        "name": "QUANTUM-THERMO-EBM",
        "source_repo": "bahira/xpv4-quantum-d128",
        "seed": f"0x{DEFAULT_SEED:016x}",
        "wasm_bytes": wasm_bundle["wasm_bytes"],
        "wasm_imports_count": wasm_bundle["imports_count"],
        "max_abs_e_gs_diff_native_vs_wasm": max_e_diff,
        "max_abs_f_diff_native_vs_wasm": max_f_diff,
        "parity_ok": (max_e_diff < 1e-9 and max_f_diff < 1e-8 and wasm_bundle["imports_count"] == 0),
        "native_results": native_results,
        "wasm_results": wasm_results,
    }
    RESULTS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert summary["parity_ok"], "Native vs WASM parity check failed!"


if __name__ == "__main__":
    main()
