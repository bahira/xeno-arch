"""XIB-v4 Master Runner: Executes B1..B10, verifies all 5 WASM modules have 0 imports,
and writes results/xib_v4_breakthroughs.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any

from xib_v4.b1_b5_fused_quant import run_b1_b5
from xib_v4.b2_b3_attn_spec import run_b2_b3
from xib_v4.b4_b6_lazarus_proof import run_b4_b6
from xib_v4.b7_b8_geom_lora import run_b7_b8
from xib_v4.b9_b10_stack import run_b9_b10

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "native"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

XIB4_WASM_FILES = (
    "xib4_fused_quant.wasm",
    "xib4_attn_spec.wasm",
    "xib4_lazarus_proof.wasm",
    "xib4_geom_lora.wasm",
    "xib4_xl_simd128.wasm",
)


def verify_all_wasm_zero_imports() -> dict[str, Any]:
    """Verify via Node.js that every XIB-v4 WASM module exists and has 0 imports."""
    report: dict[str, Any] = {}
    all_ok = True
    for name in XIB4_WASM_FILES:
        path = NATIVE / name
        assert path.exists() and path.stat().st_size > 0, f"Missing WASM artifact: {path}"
        js = (
            "const fs=require('fs');"
            f"const m=new WebAssembly.Module(fs.readFileSync({str(path)!r}));"
            "const i=WebAssembly.Module.imports(m);"
            "const e=WebAssembly.Module.exports(m).filter(x=>x.kind==='function').map(x=>x.name);"
            "console.log(JSON.stringify({imports:i.length,exports_count:e.length}));"
        )
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
        info = json.loads(r.stdout.strip())
        ok = info["imports"] == 0
        all_ok = all_ok and ok
        report[name] = {
            "bytes": path.stat().st_size,
            "imports": int(info["imports"]),
            "exports_count": int(info["exports_count"]),
            "zero_imports_ok": ok,
        }
    return {"all_zero_imports": all_ok, "count": len(XIB4_WASM_FILES), "modules": report}


def main() -> None:
    t0 = time.perf_counter()
    print("[XIB-v4] Running B1 & B5 (Fused XBT1 + Direct TCQ8)...")
    b1_b5 = run_b1_b5()
    print("[XIB-v4] Running B2 & B3 (Tropical-Exact Softmax + Tree SuffixSpec-OMEGA)...")
    b2_b3 = run_b2_b3()
    print("[XIB-v4] Running B4 & B6 (Lazarus-ECC + XENO-PROOF-V1)...")
    b4_b6 = run_b4_b6()
    print("[XIB-v4] Running B7 & B8 (SE(3)-JEPA-SIGReg + Procrustes LoRA Merge)...")
    b7_b8 = run_b7_b8()
    print("[XIB-v4] Running B9 & B10 (3-Way XL v1.6 + Composed XENO-STACK)...")
    b9_b10 = run_b9_b10()
    print("[XIB-v4] Verifying zero-import status of all 5 WASM modules...")
    wasm_audit = verify_all_wasm_zero_imports()

    elapsed = round(time.perf_counter() - t0, 3)
    payload: dict[str, Any] = {
        "suite": "XIB-v4 (XENO-ARCH v4 Breakthroughs B1..B10)",
        "total_elapsed_s": elapsed,
        "wasm_zero_import_audit": wasm_audit,
        "b1_b5_fused_quant": b1_b5,
        "b2_b3_attn_spec": b2_b3,
        "b4_b6_lazarus_proof": b4_b6,
        "b7_b8_geom_lora": b7_b8,
        "b9_xl3_verified": b9_b10["b9"],
        "b10_xeno_stack": b9_b10["b10"],
    }
    out_file = RESULTS / "xib_v4_breakthroughs.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[XIB-v4] Finished in {elapsed:.3f}s -> {out_file}")
    if not wasm_audit["all_zero_imports"]:
        raise SystemExit("FAIL: One or more WASM modules have non-zero imports!")


if __name__ == "__main__":
    main()
