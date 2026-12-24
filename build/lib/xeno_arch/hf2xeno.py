"""Pure-stdlib Hugging Face (.safetensors + config.json) -> .xeno v2 universal converter.

Supports Qwen2 / Qwen2.5 / SmolLM2 / Llama-3 / Mistral / LFM2-style GQA+RoPE+RMSNorm+SwiGLU layouts.
Zero torch/safetensors/transformers requirement; uses NumPy fast-paths when installed.
"""
from __future__ import annotations

import json
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any

from .xeno_format import bpr_v2, write_xeno_v2

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None


def _f16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


class SafetensorsReader:
    """Minimal pure-stdlib reader for .safetensors files (supports single and sharded dirs)."""

    def __init__(self, model_dir: Path | str):
        self.model_dir = Path(model_dir)
        self.index: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
        shards = sorted(self.model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
        for shard in shards:
            with shard.open("rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
                for name, meta in hdr.items():
                    if name == "__metadata__":
                        continue
                    s, e = meta["data_offsets"]
                    self.index[name] = (shard, data_start + s, meta["dtype"], list(meta["shape"]), s, e)

    def keys(self) -> list[str]:
        return sorted(self.index.keys())

    def has(self, name: str) -> bool:
        return name in self.index

    def read_f32(self, name: str) -> Any:
        shard, offset, dtype, shape, s, e = self.index[name]
        nbytes = e - s
        with shard.open("rb") as fp:
            fp.seek(offset)
            buf = fp.read(nbytes)
        if _np is not None:
            if dtype == "F32":
                return _np.frombuffer(buf, dtype="<f4").copy().reshape(shape)
            if dtype == "F16":
                return _np.frombuffer(buf, dtype="<f2").astype(_np.float32).reshape(shape)
            if dtype == "BF16":
                u = _np.frombuffer(buf, dtype="<u2").astype(_np.uint32) << _np.uint32(16)
                return u.view(_np.float32).copy().reshape(shape)
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        # Pure-stdlib path
        if dtype == "F32":
            flat = list(struct.unpack(f"<{nbytes // 4}f", buf))
        elif dtype == "F16":
            flat = [_f16_to_f32(v) for (v,) in struct.iter_unpack("<H", buf)]
        elif dtype == "BF16":
            flat = [_bf16_to_f32(v) for (v,) in struct.iter_unpack("<H", buf)]
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
        if len(shape) == 1:
            return flat
        if len(shape) == 2:
            rows, cols = shape
            return [flat[r * cols : (r + 1) * cols] for r in range(rows)]
        return flat


def write_safetensors_f32(path: Path | str, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    """Minimal pure-stdlib .safetensors writer (used by tests and micro-model exporters)."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (shape, data) in tensors.items():
        b = struct.pack(f"<{len(data)}f", *[float(v) for v in data])
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(b)]}
        blobs.append(b)
        offset += len(b)
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def convert_hf_dir_to_xeno_v2(
    model_dir: Path | str,
    out_path: Path | str,
    max_layers: int | None = None,
    max_seq_override: int | None = None,
) -> dict[str, Any]:
    """Convert a local HF safetensors directory (Qwen2/2.5, Llama, SmolLM2, Mistral) to .xeno v2."""
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    reader = SafetensorsReader(mdir)

    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["hidden_size"])
    n_layers_cfg = int(cfg["num_hidden_layers"])
    n_layers = min(n_layers_cfg, max_layers) if max_layers is not None else n_layers_cfg
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    d_ff = int(cfg["intermediate_size"])
    max_seq = int(max_seq_override or min(int(cfg.get("max_position_embeddings", 2048)), 2048))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    tok_emb = reader.read_f32("model.embed_tokens.weight")
    rms_f_g = reader.read_f32("model.norm.weight")
    tied = bool(cfg.get("tie_word_embeddings", not reader.has("lm_head.weight")))
    lm_head = None if (tied or not reader.has("lm_head.weight")) else reader.read_f32("lm_head.weight")

    has_qkv_bias = reader.has("model.layers.0.self_attn.q_proj.bias")
    layers: list[dict[str, Any]] = []
    for i in range(n_layers):
        pfx = f"model.layers.{i}"
        lv: dict[str, Any] = {
            "rms_attn_g": reader.read_f32(f"{pfx}.input_layernorm.weight"),
            "q_w": reader.read_f32(f"{pfx}.self_attn.q_proj.weight"),
            "k_w": reader.read_f32(f"{pfx}.self_attn.k_proj.weight"),
            "v_w": reader.read_f32(f"{pfx}.self_attn.v_proj.weight"),
            "o_w": reader.read_f32(f"{pfx}.self_attn.o_proj.weight"),
            "rms_ffn_g": reader.read_f32(f"{pfx}.post_attention_layernorm.weight"),
            "gate_w": reader.read_f32(f"{pfx}.mlp.gate_proj.weight"),
            "up_w": reader.read_f32(f"{pfx}.mlp.up_proj.weight"),
            "down_w": reader.read_f32(f"{pfx}.mlp.down_proj.weight"),
        }
        if has_qkv_bias:
            lv["q_b"] = reader.read_f32(f"{pfx}.self_attn.q_proj.bias")
            lv["k_b"] = reader.read_f32(f"{pfx}.self_attn.k_proj.bias")
            lv["v_b"] = reader.read_f32(f"{pfx}.self_attn.v_proj.bias")
        layers.append(lv)

    info = write_xeno_v2(
        out_path,
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
        n_heads=n_heads, n_kv_heads=n_kv_heads, d_ff=d_ff, max_seq=max_seq,
        tok_emb=tok_emb, layers=layers, rms_f_g=rms_f_g, lm_head=lm_head,
        rms_eps=rms_eps, rope_theta=rope_theta, has_qkv_bias=has_qkv_bias,
    )
    info.update({
        "model_type": cfg.get("model_type", "unknown"),
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "untied_lm_head": lm_head is not None,
        "has_qkv_bias": has_qkv_bias,
    })
    return info


def compute_xeno_size_from_config(cfg: dict[str, Any], repo_id: str = "") -> dict[str, Any]:
    """Compute exact FP16 vs .xeno v2 (B243 1.60 bpp) and xvm-ring (-50%) VRAM estimates."""
    V = int(cfg["vocab_size"])
    D = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["num_attention_heads"])
    KVH = int(cfg.get("num_key_value_heads", H))
    F = int(cfg["intermediate_size"])
    hd = D // H
    kv_d = KVH * hd
    tied = bool(cfg.get("tie_word_embeddings", True))

    emb_params = V * D * (1 if tied else 2)
    attn_params = D * D + kv_d * D + kv_d * D + D * D
    ffn_params = F * D + F * D + D * F
    norm_params = 2 * D
    layer_params = attn_params + ffn_params + norm_params
    total_params = emb_params + L * layer_params + D

    fp16_bytes = total_params * 2
    bpr_d = bpr_v2(D)
    bpr_f = bpr_v2(F)
    layer_xeno_bytes = (
        2 * D * 4
        + (D + 2 * kv_d + D) * (4 + bpr_d)
        + 2 * F * (4 + bpr_d)
        + D * (4 + bpr_f)
    )
    emb_xeno_bytes = emb_params * 2  # BF16 for exact XENO-BUCKET-IEEE LM head
    xeno_bytes = emb_xeno_bytes + L * layer_xeno_bytes + D * 4 + 96
    xvm_ring_vram_bytes = emb_xeno_bytes + 2 * layer_xeno_bytes + D * 4
    backbone_fp16 = L * (attn_params + ffn_params) * 2
    backbone_b243 = L * ((D + 2 * kv_d + D + 2 * F) * bpr_d + D * bpr_f)

    return {
        "repo_id": repo_id,
        "model_type": cfg.get("model_type", "unknown"),
        "vocab_size": V,
        "d_model": D,
        "n_layers": L,
        "n_heads": H,
        "n_kv_heads": KVH,
        "d_ff": F,
        "tied_embeddings": tied,
        "total_params_m": round(total_params / 1e6, 2),
        "fp16_mb": round(fp16_bytes / (1024 * 1024), 2),
        "xeno_v2_mb": round(xeno_bytes / (1024 * 1024), 2),
        "total_ratio": round(fp16_bytes / max(xeno_bytes, 1), 2),
        "backbone_fp16_mb": round(backbone_fp16 / (1024 * 1024), 2),
        "backbone_b243_mb": round(backbone_b243 / (1024 * 1024), 2),
        "backbone_ratio": round(backbone_fp16 / max(backbone_b243, 1), 2),
        "xvm_ring_vram_mb": round(xvm_ring_vram_bytes / (1024 * 1024), 2),
        "layer_vram_saved_pct": round(100.0 * max(L - 2, 0) / max(L, 1), 1),
        "cli_cmd": f"xeno convert ./models/{repo_id.split('/')[-1] or 'model'} --out model.xeno && xeno serve model.xeno --mode exact-bucket",
    }


def estimate_hf_model_xeno(repo_id: str, timeout: float = 10.0) -> dict[str, Any]:
    """Fetch config.json from Hugging Face Hub and return exact .xeno v2 size estimates."""
    clean = repo_id.strip()
    if not clean or "/" not in clean:
        raise ValueError(f"Expected Hugging Face repo id 'owner/model', got {repo_id!r}")
    url = f"https://huggingface.co/{clean}/resolve/main/config.json"
    headers = {"User-Agent": "xeno-arch/2.1"}
    tok = os.environ.get("ichibanm") or os.environ.get("HF_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cfg = json.loads(resp.read().decode("utf-8"))
    return compute_xeno_size_from_config(cfg, repo_id=clean)
