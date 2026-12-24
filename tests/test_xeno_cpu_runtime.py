"""Portable C11 .xeno engine: build, selftest, exact-bucket determinism, tamper rejection."""
import json
import random
import subprocess
from pathlib import Path

import pytest

from xeno_arch import xeno_format as xf

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "xeno_infer_cpu"
    subprocess.run(["gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "native/xeno_infer_cpu.c"), "-o", str(out), "-lm"], check=True)
    return out


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    p = tmp_path_factory.mktemp("m") / "t.xeno"
    xf.train_micro_xeno("hello xeno silicon native ai. " * 20, out_path=p, steps=30)
    return p


def test_selftest(engine):
    r = subprocess.run([str(engine), "--selftest"], capture_output=True, text=True)
    assert r.returncode == 0 and "[PASS]" in r.stdout, r.stdout + r.stderr


def test_modes_and_determinism(engine, model):
    a = xf.run_cpu_inference(model, [104, 101], steps=6, mode="exact-bucket", bin_path=engine)
    b = xf.run_cpu_inference(model, [104, 101], steps=6, mode="exact-bucket", bin_path=engine)
    assert a["tokens"] == b["tokens"] and a["b6_tag"] == b["b6_tag"]
    eb = a["exact_bucket"]
    assert eb["det_bit_diffs"] == 0 and eb["kulisch_err"] == 0.0
    assert eb["f61_honest"] == 1 and eb["f61_tamper_rej"] == 1
    r = xf.run_cpu_inference(model, [104, 101], steps=6, mode="resident", bin_path=engine)
    assert len(r["tokens"]) == 6


def test_verify_ok_and_tamper(engine, model, tmp_path):
    assert xf.verify_xeno_file(model)["ok"]
    raw = bytearray(model.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bad = tmp_path / "bad.xeno"
    bad.write_bytes(bytes(raw))
    assert not xf.verify_xeno_file(bad)["ok"]
    r = subprocess.run([str(engine), str(bad), "--tokens", "1", "--steps", "1", "--json"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "INTEGRITY FAIL" in (r.stdout + r.stderr)


def test_v1_roundtrip(engine, tmp_path):
    rnd = random.Random(1)
    d, ff, V, S = 640, 640, 32, 8

    def mat(r, c):
        return [[rnd.gauss(0, 0.05) for _ in range(c)] for _ in range(r)]

    layer = {"qkv_w": mat(3 * d, d), "proj_w": mat(d, d), "ff_up_w": mat(ff, d), "ff_dn_w": mat(d, ff)}
    for k in ("ln1_g", "ln2_g"):
        layer[k] = [1.0] * d
    for k in ("ln1_b", "ln2_b"):
        layer[k] = [0.0] * d
    info = xf.write_xeno_v1(tmp_path / "v1.xeno", V, d, 1, 5, ff, S, [x for r in mat(V, d) for x in r], [x for r in mat(S, d) for x in r],
                            [layer], [1.0] * d, [0.0] * d)
    out = xf.run_cpu_inference(tmp_path / "v1.xeno", [1, 2], steps=3, mode="exact-bucket", bin_path=engine)
    assert out["exact_bucket"]["det_bit_diffs"] == 0 and info


def test_bundled_engine_source_in_sync():
    assert (ROOT / "native/xeno_infer_cpu.c").read_bytes() == (ROOT / "xeno_arch/_native/xeno_infer_cpu.c").read_bytes()
