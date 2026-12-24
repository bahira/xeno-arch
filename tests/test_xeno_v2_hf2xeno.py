"""HF safetensors -> .xeno v2 conversion + micro-trainer."""
import json
import random
import subprocess
from pathlib import Path

import pytest

from xeno_arch import xeno_format as xf
from xeno_arch.hf2xeno import (SafetensorsReader, compute_xeno_size_from_config,
                               convert_hf_dir_to_xeno_v2, write_safetensors_f32)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "xeno_infer_cpu"
    subprocess.run(["gcc", "-O3", "-std=c11", str(ROOT / "native/xeno_infer_cpu.c"), "-o", str(out), "-lm"], check=True)
    return out


def _synthetic(tmp: Path, V=64, d=64, L=2, H=4, KV=2, ff=128):
    rnd = random.Random(3)
    hd = d // H
    t = {}

    def w(name, *shape):
        n = 1
        for s in shape:
            n *= s
        t[name] = (list(shape), [rnd.gauss(0, 0.05) for _ in range(n)])

    def ones(name, n):
        t[name] = ([n], [1.0] * n)

    w("model.embed_tokens.weight", V, d)
    for i in range(L):
        p = f"model.layers.{i}."
        w(p + "self_attn.q_proj.weight", H * hd, d); w(p + "self_attn.q_proj.bias", H * hd)
        w(p + "self_attn.k_proj.weight", KV * hd, d); w(p + "self_attn.k_proj.bias", KV * hd)
        w(p + "self_attn.v_proj.weight", KV * hd, d); w(p + "self_attn.v_proj.bias", KV * hd)
        w(p + "self_attn.o_proj.weight", d, H * hd)
        w(p + "mlp.gate_proj.weight", ff, d); w(p + "mlp.up_proj.weight", ff, d); w(p + "mlp.down_proj.weight", d, ff)
        ones(p + "input_layernorm.weight", d); ones(p + "post_attention_layernorm.weight", d)
    ones("model.norm.weight", d)
    w("lm_head.weight", V, d)
    write_safetensors_f32(tmp / "model.safetensors", t)
    cfg = {"vocab_size": V, "hidden_size": d, "num_hidden_layers": L, "num_attention_heads": H,
           "num_key_value_heads": KV, "intermediate_size": ff, "max_position_embeddings": 64,
           "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": False,
           "model_type": "qwen2"}
    (tmp / "config.json").write_text(json.dumps(cfg))
    return cfg


def test_convert_and_run(engine, tmp_path):
    cfg = _synthetic(tmp_path)
    assert SafetensorsReader(tmp_path).has("lm_head.weight")
    out = tmp_path / "q.xeno"
    convert_hf_dir_to_xeno_v2(tmp_path, out)
    info = xf.inspect_xeno(out)
    assert info["version"] == 2 and info["n_kv_heads"] == 2 and info["has_qkv_bias"] and info["untied_lm_head"]
    assert xf.verify_xeno_file(out)["ok"]
    r = xf.run_cpu_inference(out, [1, 2, 3], steps=4, mode="exact-bucket", bin_path=engine)
    assert len(r["tokens"]) == 4 and r["exact_bucket"]["det_bit_diffs"] == 0
    assert compute_xeno_size_from_config(cfg)


def test_micro_trainer_learns(tmp_path):
    r = xf.train_micro_xeno("abcabcabc " * 40, out_path=tmp_path / "t.xeno", steps=40)
    assert r["end_loss"] < r["start_loss"] * 0.6
    assert xf.verify_xeno_file(tmp_path / "t.xeno")["ok"]


def test_pack_parity_v2():
    rnd = random.Random(5)
    rows, cols = 3, 12
    m = [[rnd.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]
    sc, pk = xf.pack_b243_v2_matrix(m, rows, cols)
    assert len(sc) == rows * 4
    assert len(pk) == rows * xf.bpr_v2(cols)


def test_stdlib_packers_accept_nested_lists():
    m = [[0.5, -0.25], [1.0, 2.0]]
    assert len(xf.pack_f32_bytes(m)) == 16 and len(xf.pack_f32_to_bf16_bytes(m)) == 8
