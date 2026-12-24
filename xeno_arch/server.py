"""OpenAI-compatible FastAPI server for verified .xeno v1/v2 inference."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from .verify_cert import generate_proof_receipt
from .xeno_format import ByteTokenizer, inspect_xeno, run_cpu_inference, verify_xeno_file


def _prompt_from_messages(messages: list[dict[str, Any]]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        parts.append(f"{role}: {content}")
    parts.append("assistant: ")
    return "\n".join(parts)


def create_app(model_path: Path | str, default_mode: str = "exact-bucket", model_name: str | None = None) -> Any:
    """Create a FastAPI OpenAI-compatible app backed by native/xeno_infer_cpu.c."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse

    mpath = Path(model_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Model not found: {mpath}")
    info = verify_xeno_file(mpath)
    if not info["ok"]:
        raise ValueError(f"Corrupted .xeno model: {info['error']}")
    tok = ByteTokenizer()
    mid = model_name or mpath.stem

    app = FastAPI(title="xeno-arch OpenAI Server", version="2.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": mid,
            "version": info["version"],
            "crc32c": info["crc32c"],
            "default_mode": default_mode,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{
                "id": mid,
                "object": "model",
                "created": 1735000000,
                "owned_by": "xeno-arch",
                "xeno_version": info["version"],
                "crc32c": info["crc32c"],
                "file_bytes": info["file_bytes"],
            }],
        }

    def _run_text(prompt: str, body: dict[str, Any]) -> tuple[str, dict[str, Any], list[int]]:
        mode = str(body.get("mode", default_mode))
        if mode not in ("resident", "exact-bucket"):
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
        max_tokens = max(1, min(int(body.get("max_tokens", 32)), int(info["max_seq"]) - 1))
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        seed = int(body.get("seed", 42))
        p_toks = tok.encode(prompt)
        max_p = max(1, int(info["max_seq"]) - max_tokens)
        if len(p_toks) > max_p:
            p_toks = p_toks[-max_p:]
        run = run_cpu_inference(mpath, p_toks, steps=max_tokens, mode=mode, temp=temp, top_p=top_p, seed=seed)
        text = tok.decode(run["tokens"])
        return text, run, p_toks

    @app.post("/v1/chat/completions")
    def chat_completions(body: dict[str, Any]) -> Any:
        messages = body.get("messages") or []
        prompt = _prompt_from_messages(messages)
        text, run, p_toks = _run_text(prompt, body)
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        proof = {
            "mode": run["mode"],
            "crc32c": run["crc32c"],
            "b6_tag": run["b6_tag"],
            "tok_per_s": run["tok_s"],
            "decode_ms": run["decode_ms"],
            **(run.get("exact_bucket") or {}),
        }
        if body.get("stream"):
            def sse() -> Iterator[str]:
                for ch in [text[i : i + 4] for i in range(0, len(text), 4)] or [""]:
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": mid,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ch}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                done = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": mid,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "xeno_proof": proof,
                }
                yield f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": mid,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": len(p_toks),
                "completion_tokens": len(run["tokens"]),
                "total_tokens": len(p_toks) + len(run["tokens"]),
            },
            "xeno_proof": proof,
        }

    @app.post("/v1/completions")
    def completions(body: dict[str, Any]) -> dict[str, Any]:
        prompt = str(body.get("prompt", ""))
        text, run, p_toks = _run_text(prompt, body)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:16]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": mid,
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(p_toks),
                "completion_tokens": len(run["tokens"]),
                "total_tokens": len(p_toks) + len(run["tokens"]),
            },
            "xeno_proof": {
                "mode": run["mode"],
                "crc32c": run["crc32c"],
                "b6_tag": run["b6_tag"],
                "tok_per_s": run["tok_s"],
                **(run.get("exact_bucket") or {}),
            },
        }

    @app.post("/v1/verify")
    def verify_endpoint(body: dict[str, Any]) -> dict[str, Any]:
        p_toks = body.get("prompt_tokens") or tok.encode(str(body.get("prompt", "def ")))
        steps = max(1, min(int(body.get("steps", 8)), int(info["max_seq"]) - 1))
        mode = str(body.get("mode", "exact-bucket"))
        receipt = generate_proof_receipt(mpath, list(p_toks)[: max(1, int(info["max_seq"]) - steps)], steps=steps, mode=mode)
        return {
            "ok": True,
            "header": inspect_xeno(mpath),
            "receipt": receipt,
        }

    return app
