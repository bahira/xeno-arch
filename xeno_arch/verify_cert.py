"""Verifiable AI Inference Proof Receipts (.xeno.cert.json).

Produces and independently verifies canonical cryptographic + numerical proof receipts
tying a .xeno model file, Lean 4 certificates, XENO-BUCKET-IEEE metrics, and B6 Freivalds tag.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .xeno_format import REPO_ROOT, run_cpu_inference, verify_xeno_file


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_digest(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _lean4_dir() -> Path | None:
    lean_dir = REPO_ROOT / "results" / "lean4"
    if lean_dir.is_dir():
        return lean_dir
    bundled = Path(__file__).resolve().parent / "_lean4"
    return bundled if bundled.is_dir() else None


def _lean4_hashes() -> dict[str, str]:
    lean_dir = _lean4_dir()
    if lean_dir is None:
        return {}
    return {p.name: _sha256_file(p) for p in sorted(lean_dir.glob("*.lean"))}


def generate_proof_receipt(
    model_path: Path | str,
    prompt_tokens: list[int],
    steps: int = 16,
    mode: str = "exact-bucket",
    temp: float = 0.0,
    seed: int = 42,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run C11 engine and emit a signed-by-hash .xeno.cert.json Proof Receipt."""
    mpath = Path(model_path)
    vinfo = verify_xeno_file(mpath)
    if not vinfo["ok"]:
        raise ValueError(f"Refusing to certify corrupted model: {vinfo['error']}")
    run = run_cpu_inference(mpath, prompt_tokens, steps=steps, mode=mode, temp=temp, seed=seed)
    receipt: dict[str, Any] = {
        "schema": "xeno-proof-receipt/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "filename": mpath.name,
            "version": vinfo["version"],
            "file_bytes": vinfo["file_bytes"],
            "sha256": _sha256_file(mpath),
            "crc32c": vinfo["crc32c"],
            "f61": vinfo["f61"],
        },
        "execution": {
            "engine": "xeno_infer_cpu/c11",
            "mode": mode,
            "prompt_tokens": list(prompt_tokens),
            "steps": run["steps"],
            "temp": float(temp),
            "seed": int(seed),
            "tokens": run["tokens"],
            "b6_tag": run["b6_tag"],
            "decode_ms": run["decode_ms"],
            "tok_s": run["tok_s"],
        },
        "exact_bucket": run.get("exact_bucket"),
        "lean4_certs": _lean4_hashes(),
    }
    receipt["receipt_sha256"] = _canonical_digest(receipt)
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_proof_receipt(
    cert_path: Path | str,
    model_path: Path | str | None = None,
    replay: bool = False,
) -> dict[str, Any]:
    """Verify a .xeno.cert.json receipt hash, exact-bucket invariants, and optional live replay.

    The receipt's self-attested claims are checked independently:
    - Lean 4 certificate hashes are re-computed from results/lean4/*.lean on disk.
    - With ``replay=True`` the exact-bucket invariants are re-derived from a live
      engine run and compared against the receipt's claims (not just trusted).
    """
    cert = json.loads(Path(cert_path).read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}

    want_digest = cert.get("receipt_sha256", "")
    got_digest = _canonical_digest(cert)
    checks["receipt_sha256_ok"] = (want_digest == got_digest)

    eb = cert.get("exact_bucket")
    if eb is not None:
        checks["kulisch_err_zero"] = float(eb.get("kulisch_err", 1.0)) == 0.0
        checks["det_bit_diffs_zero"] = int(eb.get("det_bit_diffs", 1)) == 0
        checks["f61_honest"] = int(eb.get("f61_honest", 0)) == 1
        checks["f61_tamper_rej"] = int(eb.get("f61_tamper_rej", 0)) == 1

    # Independently re-hash the repo's (or wheel-bundled) Lean 4 certificates (fail-closed).
    lean_dir = _lean4_dir()
    if lean_dir is not None:
        checks["lean4_hashes_match"] = (_lean4_hashes() == cert.get("lean4_certs", {}))
    else:
        checks["lean4_hashes_match"] = (cert.get("lean4_certs", {}) == {})

    if model_path is not None:
        mpath = Path(model_path)
        vinfo = verify_xeno_file(mpath)
        checks["model_integrity_ok"] = bool(vinfo["ok"])
        checks["model_sha256_match"] = _sha256_file(mpath) == cert.get("model", {}).get("sha256")
        if replay and vinfo["ok"]:
            ex = cert["execution"]
            r = run_cpu_inference(
                mpath,
                ex["prompt_tokens"],
                steps=int(ex["steps"]),
                mode=ex["mode"],
                temp=float(ex.get("temp", 0.0)),
                seed=int(ex.get("seed", 42)),
            )
            checks["replay_tokens_match"] = r["tokens"] == ex["tokens"]
            checks["replay_b6_match"] = r["b6_tag"] == ex["b6_tag"]
            # Re-derive the exact-bucket invariants from the live run and compare
            # them against the receipt's self-attested claims.
            rb = r.get("exact_bucket") or {}
            if eb is not None:
                checks["replay_exact_bucket_match"] = (
                    float(rb.get("kulisch_err", 1.0)) == float(eb.get("kulisch_err", 1.0))
                    and int(rb.get("det_bit_diffs", 1)) == int(eb.get("det_bit_diffs", 1))
                    and int(rb.get("f61_honest", 0)) == int(eb.get("f61_honest", 0))
                    and int(rb.get("f61_tamper_rej", 0)) == int(eb.get("f61_tamper_rej", 0))
                )
            else:
                checks["replay_exact_bucket_match"] = True

    return {
        "ok": all(checks.values()),
        "checks": checks,
        "receipt_sha256": got_digest,
    }
