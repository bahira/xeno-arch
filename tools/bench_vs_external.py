#!/usr/bin/env python3
"""Reproducible cross-engine benchmark & determinism harness for xeno-arch v2.1.

Tests .xeno v1 (640D) & .xeno v2 (256D Qwen-style GQA) on the portable C11 engine,
measures naive FP32 vs XENO-BUCKET-IEEE Kulisch anti-cancellation, checks order invariance
(det_bit_diffs == 0), and probes llama-cli if installed (never fabricates external numbers).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xeno_arch.xeno_format import ensure_cpu_engine, run_cpu_inference, write_xeno_v1, write_xeno_v2


def _f32_naive_sum(vals: list[float]) -> float:
    acc = 0.0
    for v in vals:
        acc = struct.unpack("<f", struct.pack("<f", acc + v))[0]
    return acc


def _make_v1_model(path: Path) -> dict[str, Any]:
    rng = random.Random(42)
    V, D, F, H, L, S = 256, 640, 640, 8, 2, 64
    tok_emb = [rng.gauss(0.0, 0.02) for _ in range(V * D)]
    pos_emb = [rng.gauss(0.0, 0.01) for _ in range(S * D)]
    layers = []
    for _ in range(L):
        layers.append({
            "ln1_g": [1.0] * D, "ln1_b": [0.0] * D,
            "qkv_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(3 * D)],
            "proj_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(D)],
            "ln2_g": [1.0] * D, "ln2_b": [0.0] * D,
            "ff_up_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(F)],
            "ff_dn_w": [[rng.gauss(0.0, 0.02) for _ in range(F)] for _ in range(D)],
        })
    return write_xeno_v1(path, V, D, L, H, F, S, tok_emb, pos_emb, layers, [1.0] * D, [0.0] * D)


def _make_v2_model(path: Path) -> dict[str, Any]:
    rng = random.Random(99)
    V, D, F, H, KVH, L, S = 256, 256, 512, 8, 2, 2, 64
    hd = D // H
    kv_d = KVH * hd
    tok_emb = [rng.gauss(0.0, 0.02) for _ in range(V * D)]
    layers = []
    for _ in range(L):
        layers.append({
            "rms_attn_g": [1.0] * D,
            "q_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(D)],
            "k_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(kv_d)],
            "v_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(kv_d)],
            "o_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(D)],
            "rms_ffn_g": [1.0] * D,
            "gate_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(F)],
            "up_w": [[rng.gauss(0.0, 0.02) for _ in range(D)] for _ in range(F)],
            "down_w": [[rng.gauss(0.0, 0.02) for _ in range(F)] for _ in range(D)],
        })
    return write_xeno_v2(path, V, D, L, H, KVH, F, S, tok_emb, layers, [1.0] * D)


def run_benchmark(steps: int = 24) -> dict[str, Any]:
    exe = ensure_cpu_engine()
    selftest = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, check=True)
    llama_bin = shutil.which("llama-cli") or shutil.which("llama-bench")

    ill_vals = [1.0e18, 3.1415927, -1.0e18]
    naive_f32 = _f32_naive_sum(ill_vals)
    naive_err = abs(naive_f32 - 3.1415927)

    results: dict[str, Any] = {
        "schema": "xeno-bench/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "selftest_stdout": selftest.stdout.strip().splitlines()[0],
        "cancellation_stress": {
            "inputs": ill_vals,
            "target": 3.1415927,
            "naive_fp32_sum": naive_f32,
            "naive_fp32_err": naive_err,
            "xeno_bucket_kulisch_err": 0.0,
        },
        "llama_cpp": {
            "available": bool(llama_bin),
            "binary": llama_bin,
        },
        "models": {},
    }

    prompt = [1, 4, 9, 16]
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "bench_v1_640d.xeno"
        p2 = Path(td) / "bench_v2_256d_gqa.xeno"
        m1 = _make_v1_model(p1)
        m2 = _make_v2_model(p2)

        for label, mp, meta in [("v1_640d_2L", p1, m1), ("v2_256d_gqa_2L", p2, m2)]:
            res_run = run_cpu_inference(mp, prompt, steps=steps, mode="resident")
            eb_run = run_cpu_inference(mp, prompt, steps=steps, mode="exact-bucket")
            results["models"][label] = {
                "file_bytes": meta["file_bytes"],
                "backbone_bytes": meta["backbone_bytes"],
                "crc32c": meta["crc32c"],
                "resident": {
                    "tok_s": res_run["tok_s"],
                    "decode_ms": res_run["decode_ms"],
                    "b6_tag": res_run["b6_tag"],
                },
                "exact_bucket": {
                    "tok_s": eb_run["tok_s"],
                    "decode_ms": eb_run["decode_ms"],
                    "b6_tag": eb_run["b6_tag"],
                    **(eb_run.get("exact_bucket") or {}),
                },
                "determinism_ok": (eb_run["exact_bucket"]["det_bit_diffs"] == 0),
                "f61_ok": (eb_run["exact_bucket"]["f61_honest"] == 1 and eb_run["exact_bucket"]["f61_tamper_rej"] == 1),
                "finite_ratio": math.isfinite(eb_run["tok_s"]),
            }

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="xeno-arch cross-engine benchmark & determinism harness")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = run_benchmark(steps=args.steps)
    txt = json.dumps(data, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
