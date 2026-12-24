"""Unified `xeno` CLI for xeno-arch v2.1 (selftest, inspect, verify, convert, train, run, serve)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .hf2xeno import convert_hf_dir_to_xeno_v2, estimate_hf_model_xeno
from .verify_cert import generate_proof_receipt, verify_proof_receipt
from .xeno_format import (
    ByteTokenizer,
    ensure_cpu_engine,
    inspect_xeno,
    run_cpu_inference,
    train_micro_xeno,
    verify_xeno_file,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="xeno", description="xeno-arch verifiable .xeno v1/v2 runtime CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Compile & run portable C11 engine self-test")

    p_insp = sub.add_parser("inspect", help="Inspect .xeno v1/v2 header")
    p_insp.add_argument("model")

    p_ver = sub.add_parser("verify", help="Verify .xeno integrity or emit/check .xeno.cert.json receipt")
    p_ver.add_argument("model")
    p_ver.add_argument("--cert", action="store_true", help="Run exact-bucket inference and emit .xeno.cert.json")
    p_ver.add_argument("--check-cert", help="Verify an existing .xeno.cert.json receipt against model")
    p_ver.add_argument("--replay", action="store_true", help="Replay execution when checking receipt")
    p_ver.add_argument("--out", help="Output path for receipt JSON")
    p_ver.add_argument("--steps", type=int, default=8)
    p_ver.add_argument("--prompt", default="def ")

    p_conv = sub.add_parser("convert", help="Convert HF safetensors dir -> .xeno v2")
    p_conv.add_argument("model_dir")
    p_conv.add_argument("--out", required=True)
    p_conv.add_argument("--max-layers", type=int, default=None)

    p_est = sub.add_parser("estimate", help="Estimate .xeno v2 size & xvm-ring VRAM from HF repo config.json")
    p_est.add_argument("repo_id")

    p_tr = sub.add_parser("train", help="Train a micro causal LM and export verified .xeno v2")
    p_tr.add_argument("--text", default="def xeno_add(a, b): return a + b\ndef xeno_mul(a, b): return a * b\n")
    p_tr.add_argument("--text-file", default=None)
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--steps", type=int, default=60)
    p_tr.add_argument("--d-model", type=int, default=64)
    p_tr.add_argument("--n-layers", type=int, default=1)
    p_tr.add_argument("--n-heads", type=int, default=4)
    p_tr.add_argument("--d-ff", type=int, default=128)
    p_tr.add_argument("--mode", choices=["xeno_native", "baseline"], default="xeno_native")

    p_run = sub.add_parser("run", help="Run inference on a .xeno v1/v2 model")
    p_run.add_argument("model")
    p_run.add_argument("--prompt", default="def ")
    p_run.add_argument("--steps", type=int, default=32)
    p_run.add_argument("--mode", choices=["resident", "exact-bucket"], default="exact-bucket")
    p_run.add_argument("--temp", type=float, default=0.0)
    p_run.add_argument("--top-p", type=float, default=1.0)
    p_run.add_argument("--seed", type=int, default=42)

    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP server")
    p_srv.add_argument("model")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--mode", choices=["resident", "exact-bucket"], default="exact-bucket")

    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        exe = ensure_cpu_engine()
        return subprocess.run([str(exe), "--selftest"]).returncode

    if args.cmd == "inspect":
        print(json.dumps(inspect_xeno(args.model), indent=2))
        return 0

    if args.cmd == "verify":
        if args.check_cert:
            res = verify_proof_receipt(args.check_cert, model_path=args.model, replay=args.replay)
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 2
        if args.cert:
            toks = ByteTokenizer().encode(args.prompt)
            out_p = args.out or f"{args.model}.cert.json"
            rec = generate_proof_receipt(args.model, toks, steps=args.steps, out_path=out_p)
            print(json.dumps(rec, indent=2))
            return 0
        res = verify_xeno_file(args.model)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 2

    if args.cmd == "convert":
        res = convert_hf_dir_to_xeno_v2(args.model_dir, args.out, max_layers=args.max_layers)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "estimate":
        print(json.dumps(estimate_hf_model_xeno(args.repo_id), indent=2))
        return 0

    if args.cmd == "train":
        txt = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
        res = train_micro_xeno(
            txt, out_path=args.out, steps=args.steps, d_model=args.d_model,
            n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff, mode=args.mode,
        )
        summary = {k: v for k, v in res.items() if k != "history"}
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "run":
        tok = ByteTokenizer()
        res = run_cpu_inference(
            args.model, tok.encode(args.prompt), steps=args.steps,
            mode=args.mode, temp=args.temp, top_p=args.top_p, seed=args.seed,
        )
        res["text"] = tok.decode(res["tokens"])
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "serve":
        import uvicorn
        from .server import create_app

        app = create_app(args.model, default_mode=args.mode)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
