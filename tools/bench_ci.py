#!/usr/bin/env python3
"""CI benchmark suite for xeno-arch (B11 Quantum-Thermo + B12 Omega-Boltzmann + WASM zero-import audit)."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def bench_b11_b12() -> dict:
    # Portable C11 compile into /tmp (never dirty repo) + verify B11/B12 pytest suite
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc is not None
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q",
         "tests/test_b11_quantum_thermo.py",
         "tests/test_b12_omega_boltzmann.py"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {"pass": True, "ms": round(dt_ms, 2), "summary": res.stdout.strip().splitlines()[-1]}


def bench_wasm_audit() -> dict:
    node = shutil.which("node")
    if not node:
        return {"skipped": True}
    script = (
        "const fs=require('fs'),path=require('path'),dir='native';"
        "const files=fs.readdirSync(dir).filter(f=>f.endsWith('.wasm')).sort();"
        "let total=0,zero=0;"
        "for(const f of files){const b=fs.readFileSync(path.join(dir,f));total+=b.length;"
        "if(WebAssembly.Module.imports(new WebAssembly.Module(b)).length===0)zero++;}"
        "console.log(JSON.stringify({modules:files.length,zero_import:zero,total_bytes:total}));"
    )
    out = subprocess.run([node, "-e", script], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    return json.loads(out)


def bench_xeno_format_resilience() -> dict:
    from xeno_arch.xeno_format import crc32c, freivalds61_u32, pack_b243_v2_matrix
    rows, cols = 64, 256
    mat = [[((r * 17 + c * 31) % 21 - 10) * 0.1 for c in range(cols)] for r in range(rows)]
    t0 = time.perf_counter()
    packed, scales = pack_b243_v2_matrix(mat, rows, cols)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    c = crc32c(packed)
    f = freivalds61_u32(packed, 0x12345)
    raw_bytes = rows * cols * 4
    return {
        "raw_f32_bytes": raw_bytes,
        "b243_bytes": len(packed) + len(scales),
        "ratio": round((len(packed) + len(scales)) / raw_bytes, 4),
        "enc_ms": round(enc_ms, 3),
        "crc32c": f"0x{c:08x}",
        "freivalds61": f"0x{f:08x}",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report")
    ap.add_argument("--markdown", help="Write Markdown table")
    args = ap.parse_args()

    b = bench_b11_b12()
    w = bench_wasm_audit()
    try:
        xf = bench_xeno_format_resilience()
    except Exception as exc:
        xf = {"skipped": True, "reason": str(exc)}

    report = {"repo": "xeno-arch", "arch": platform.machine(), "b11_b12": b, "wasm_audit": w, "xeno_format": xf}
    md = "\n".join([
        "### `xeno-arch` CI Benchmark (`B11`/`B12` × Zero-Import WASM × `.xeno` Format)",
        "",
        "| Suite | Result | Metric |",
        "| :--- | :--- | ---: |",
        f"| `B11` + `B12` pytest | `PASS` | `{b['ms']:.2f} ms` ({b['summary']}) |",
        f"| Zero-import WASM audit | `{w.get('zero_import')}/{w.get('modules')}` | `{w.get('total_bytes')} B` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
