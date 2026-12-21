"""XIB-v3 runner: composes all XENO x SOMA synergies, Lean 4 Bernstein export, and XL v1.6 delta."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
KERNEL_FORGE_ROOT = Path("/home/antigravity/repos/kernel-forge")
if str(KERNEL_FORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_FORGE_ROOT))

from fractions import Fraction  # noqa: E402
from kernelforge.bernstein import _exp_series, hull  # noqa: E402
from kernelforge.interval import Iv  # noqa: E402
from kernelforge.lean4_export import emit_bernstein_lean4, verify_certificate_integrity  # noqa: E402

from xib_v3.cognitive import run_cognitive_benchmarks  # noqa: E402
from xib_v3.mem_geom import run_mem_geom_benchmarks  # noqa: E402
from xib_v3.quant_spec import run_quant_spec_benchmarks  # noqa: E402


def _run_lean4_bernstein_export() -> dict[str, Any]:
    """Export Lean 4 exact-rational Bernstein certificates for exp_series and a cubic KAN segment."""
    # 1. exp(x) truncated at degree 7 minus its degree-7 polynomial on [-1/2, 1/2]
    poly, rem = _exp_series(Fraction(1, 2), 7)
    zero_diff = [Fraction(0)] * len(poly)
    lean_exp, cert_exp = emit_bernstein_lean4(
        "exp_series_rem_deg7", zero_diff, rem, Fraction(-1, 2), Fraction(1, 2), nextra=8
    )
    h_lo, h_hi = hull(zero_diff, rem, Fraction(-1, 2), Fraction(1, 2), nextra=8)
    exp_ok = verify_certificate_integrity(lean_exp, cert_exp) and (
        cert_exp["exact_lo_str"] == str(h_lo) and cert_exp["exact_hi_str"] == str(h_hi)
    )
    exp_tamper_rejected = not verify_certificate_integrity(lean_exp + "\n-- tampered", cert_exp)

    # 2. Cubic KAN segment polynomial p(t) = 0.05*t^3 - 0.12*t^2 + 0.35*t - 0.08 on [0, 1]
    kan_coeffs = [Fraction(-2, 25), Fraction(7, 20), Fraction(-3, 25), Fraction(1, 20)]
    kan_rem = Iv(Fraction(-1, 1000000), Fraction(1, 1000000))
    lean_kan, cert_kan = emit_bernstein_lean4(
        "kan_cubic_seg0", kan_coeffs, kan_rem, Fraction(0), Fraction(1), nextra=16
    )
    k_lo, k_hi = hull(kan_coeffs, kan_rem, Fraction(0), Fraction(1), nextra=16)
    kan_ok = verify_certificate_integrity(lean_kan, cert_kan) and (
        cert_kan["exact_lo_str"] == str(k_lo) and cert_kan["exact_hi_str"] == str(k_hi)
    )

    out_dir = RESULTS_DIR / "lean4"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp_series_rem_deg7.lean").write_text(lean_exp, encoding="utf-8")
    (out_dir / "kan_cubic_seg0.lean").write_text(lean_kan, encoding="utf-8")

    return {
        "exp_series_cert": cert_exp,
        "exp_series_verified": exp_ok,
        "tamper_rejected": exp_tamper_rejected,
        "kan_cubic_cert": cert_kan,
        "kan_cubic_verified": kan_ok,
        "lean4_no_sorry_no_axiom": (
            "sorry" not in lean_exp and "axiom " not in lean_exp
            and "sorry" not in lean_kan and "axiom " not in lean_kan
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    quant_spec = run_quant_spec_benchmarks()
    mem_geom = run_mem_geom_benchmarks()
    cognitive = run_cognitive_benchmarks()
    lean4 = _run_lean4_bernstein_export()

    xl_v16_path = RESULTS_DIR / "xl_v15_showdown.json"
    xl_v16 = json.loads(xl_v16_path.read_text(encoding="utf-8")) if xl_v16_path.exists() else {}

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "suite": "XIB-v3 (XENO x SOMA Synergies + XL v1.6)",
        "total_elapsed_s": elapsed,
        "xl_v16_showdown": {
            "xlc_version": xl_v16.get("xlc_version"),
            "isa_stats": xl_v16.get("isa_stats"),
            "kernels": xl_v16.get("kernels"),
            "parity": xl_v16.get("parity"),
        },
        "quant_spec": quant_spec,
        "mem_geom": mem_geom,
        "cognitive": cognitive,
        "lean4_bernstein": lean4,
    }
    out_file = RESULTS_DIR / "xib_v3_soma_synergies.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"XIB-v3 finished in {elapsed:.3f}s -> {out_file}")


if __name__ == "__main__":
    main()
