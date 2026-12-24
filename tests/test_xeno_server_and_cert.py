"""Proof receipts, OpenAI-compatible server, Space app syntax."""
import ast
import json
import subprocess
from pathlib import Path

import pytest

from xeno_arch import xeno_format as xf
from xeno_arch.verify_cert import generate_proof_receipt, verify_proof_receipt

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("s")
    out = d / "bin"
    subprocess.run(["gcc", "-O3", "-std=c11", str(ROOT / "native/xeno_infer_cpu.c"), "-o", str(out), "-lm"], check=True)
    import os
    os.environ["XENO_CPU_BIN"] = str(out)
    p = d / "m.xeno"
    xf.train_micro_xeno("hello xeno. " * 30, out_path=p, steps=20)
    return p


def test_receipt_roundtrip_and_tamper(model, tmp_path):
    cert = tmp_path / "m.xeno.cert.json"
    generate_proof_receipt(model, [104, 101], steps=4, out_path=cert)
    v = verify_proof_receipt(cert, model_path=model, replay=True)
    assert v["ok"], v
    d = json.loads(cert.read_text())
    d["tokens"] = [0] * 4
    cert.write_text(json.dumps(d))
    assert not verify_proof_receipt(cert, model_path=model)["ok"]


def test_server(model):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from xeno_arch.server import create_app
    c = TestClient(create_app(model))
    assert c.get("/health").status_code == 200
    assert c.get("/v1/models").json()["data"]
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4})
    assert r.status_code == 200 and r.json()["choices"]
    s = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": True})
    assert "data: [DONE]" in s.text


def test_space_app_syntax():
    p = ROOT / "space" / "app.py"
    if p.exists():
        ast.parse(p.read_text())
