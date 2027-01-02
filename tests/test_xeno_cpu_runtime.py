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


def test_bundled_lean4_certs_in_sync():
    src = sorted((ROOT / "results/lean4").glob("*.lean"))
    dst = sorted((ROOT / "xeno_arch/_lean4").glob("*.lean"))
    assert [p.name for p in src] == [p.name for p in dst] and len(src) >= 3
    for a, b in zip(src, dst):
        assert a.read_bytes() == b.read_bytes(), f"{a.name} out of sync"


def test_exact_bucket_extremes_out_m61_and_subnormals(tmp_path):
    """Test ew+ex < 224, ew+ex > 287, BF16 subnormals, and FP32 Kulisch subnormals."""
    harness = tmp_path / "ext_test.c"
    exe = tmp_path / "ext_test"
    src = (ROOT / "native/xeno_infer_cpu.c").read_text(encoding="utf-8")
    # Include the full engine TU without its main() to test internal static helpers directly.
    body = src.replace("int main(int argc, char **argv)", "int xeno_orig_main(int argc, char **argv)")
    harness.write_text(
        body + r"""
int main(void) {
    init_tables();
    /* 1. Kulisch FP32 subnormal + catastrophic cancellation */
    const uint32_t sub_bits = 0x00000005u; /* 5 * 2^-149 */
    float sub_f = 0.0f;
    memcpy(&sub_f, &sub_bits, 4);
    float kvals[3] = {1.0e18f, sub_f, -1.0e18f};
    double kout = kulisch_512_cpu(kvals, 3);
    if (kout != (double)sub_f) {
        fprintf(stderr, "kulisch subnormal mismatch: %.17g vs %.17g\n", kout, (double)sub_f);
        return 1;
    }
    /* 2. BF16 row combining ew+ex < 224, normal in-bucket, ew+ex > 287, and subnormals */
    const uint16_t wrow[5] = {
        0x0013u, /* +subnormal: 19 * 2^-133 */
        0x3F80u, /* +1.0 */
        0x0E00u, /* tiny normal: e=28 -> ew+ex < 224 with 1.0 */
        0x6100u, /* huge normal: e=194 -> ew+ex > 287 with 1e10 */
        0x8007u, /* -subnormal: -7 * 2^-133 */
    };
    const float h[5] = {
        1.0f,
        3.0f,
        1.0f,
        1.0e10f,
        2.0f,
    };
    uint16_t xu[5]; int8_t xs[5], xm[5]; uint8_t xe[5];
    bf16_split_act(xu, xs, xm, xe, h, 5);
    float yf = 0.0f, yr = 0.0f;
    uint64_t mf = 0ULL, mr = 0ULL;
    lm_head_bucket_exact_row(&yf, &mf, wrow, xu, xs, xm, xe, 5, 0);
    lm_head_bucket_exact_row(&yr, &mr, wrow, xu, xs, xm, xe, 5, 1);
    uint32_t u0, u1; memcpy(&u0, &yf, 4); memcpy(&u1, &yr, 4);
    if (u0 != u1 || mf != mr) {
        fprintf(stderr, "order mismatch: yf=%.9g yr=%.9g mf=%" PRIu64 " mr=%" PRIu64 "\n", yf, yr, mf, mr);
        return 2;
    }
    uint64_t want_m61 = 0ULL;
    for (int c = 0; c < 5; ++c) {
        uint16_t wu = wrow[c], xuc = xu[c];
        int ew = (int)((wu >> 7) & 0xFFu), ex = (int)((xuc >> 7) & 0xFFu);
        int ew_eff = (ew == 0) ? 1 : ew, ex_eff = (ex == 0) ? 1 : ex;
        int mw = (wu >> 15) ? -((ew == 0 ? 0 : 128) + (int)(wu & 0x7Fu)) : ((ew == 0 ? 0 : 128) + (int)(wu & 0x7Fu));
        int mx = (xuc >> 15) ? -((ex == 0 ? 0 : 128) + (int)(xuc & 0x7Fu)) : ((ex == 0 ? 0 : 128) + (int)(xuc & 0x7Fu));
        want_m61 = addmod61(want_m61, mulmod61(mod61_from_i64((int64_t)mw * (int64_t)mx), pow2mod61(ew_eff + ex_eff)));
    }
    if (mf != want_m61) {
        fprintf(stderr, "out_m61 mismatch: got=%" PRIu64 " want=%" PRIu64 "\n", mf, want_m61);
        return 3;
    }
    /* 3. Exact cancellation across huge out-of-bucket pair + in-bucket value */
    const uint16_t cw[3] = {0x6280u, 0x3FC0u, 0xE280u}; /* +huge, +1.5, -huge */
    const float ch[3] = {1.0e10f, 1.0f, 1.0e10f};
    uint16_t cxu[3]; int8_t cxs[3], cxm[3]; uint8_t cxe[3];
    bf16_split_act(cxu, cxs, cxm, cxe, ch, 3);
    float cy = 0.0f; uint64_t cm = 0ULL;
    lm_head_bucket_exact_row(&cy, &cm, cw, cxu, cxs, cxm, cxe, 3, 0);
    if (cy != 1.5f) {
        fprintf(stderr, "cancellation mismatch: got %.9g want 1.5\n", cy);
        return 4;
    }
    /* 4. run_exact_bucket_certs must pass with subnormals + out-of-bucket rows */
    double md = 0.0, ke = 0.0; int dd = 0, fh = 0, ft = 0;
    run_exact_bucket_certs(wrow, 1, 5, h, &md, &ke, &dd, &fh, &ft);
    if (ke != 0.0 || dd != 0 || fh != 1 || ft != 1) {
        fprintf(stderr, "cert fail: ke=%g dd=%d fh=%d ft=%d\n", ke, dd, fh, ft);
        return 5;
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["gcc", "-O1", "-g", "-std=c11", "-Wall", "-Wextra", "-Werror",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
         str(harness), "-lm", "-o", str(exe)],
        check=True,
    )
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
