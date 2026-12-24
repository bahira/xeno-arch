"""Exhaustive verification of the XENO-BUCKET-IEEE mathematical jewel (100% stdlib).

Covers the 4 exact algebraic corollaries from bahira/xeno (XENOTRUEPAPER §3, Codex v3 §4):
  1. Exhaustive 65,536-pair verification of the 9-bit -> INT8 __dp4a split identity
  2. Exact exponent-bucket BF16 dot product vs fractions.Fraction (incl. E=0 guard)
  3. Kulisch anti-cancellation on [+1e18, 3.1415927, -1e18] (err == 0.0 vs naive 0.0)
  4. Zero-tolerance Freivalds F_{2^61-1} matvec check (2^61 == 1 mod M61)
"""
from __future__ import annotations

from fractions import Fraction
import math
import random
import struct

M61 = (1 << 61) - 1


def pow2mod61(e: int) -> int:
    return 1 << (e % 61)


def f32_to_bf16_rn(x: float) -> int:
    (u,) = struct.unpack("<I", struct.pack("<f", x))
    if (u & 0x7F800000) == 0x7F800000:
        return u >> 16
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def bf16_to_exact_fraction(b: int) -> Fraction:
    s = -1 if (b >> 15) else 1
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    if e == 0:
        if m == 0:
            return Fraction(0)
        return Fraction(s * m, 1) * (Fraction(1, 2) ** 133)
    num = s * (128 + m)
    shift = e - 134
    if shift >= 0:
        return Fraction(num << shift, 1)
    return Fraction(num, 1 << (-shift))


def bf16_split_signed(b: int) -> tuple[int, int, int]:
    """Return (exp, s in {-1,1}, m' in [-127,127]); (0,0,0) for E=0."""
    e = (b >> 7) & 0xFF
    if e == 0 or e == 255:
        return e, 0, 0
    s = -1 if (b >> 15) else 1
    m = b & 0x7F
    return e, s, s * m


def test_exhaustive_9bit_to_int8_dp4a_identity() -> None:
    """All 256 x 256 = 65,536 normal BF16 (S, M) pairs must match identically."""
    mismatches = 0
    for sw_bit in (0, 1):
        sw = -1 if sw_bit else 1
        for mw in range(128):
            m_tilde_w = sw * (128 + mw)
            mwp = sw * mw
            for sx_bit in (0, 1):
                sx = -1 if sx_bit else 1
                for mx in range(128):
                    m_tilde_x = sx * (128 + mx)
                    mxp = sx * mx
                    assert -127 <= mwp <= 127 and -127 <= mxp <= 127
                    rhs = 16384 * (sw * sx) + 128 * (sw * mxp + sx * mwp) + (mwp * mxp)
                    if m_tilde_w * m_tilde_x != rhs:
                        mismatches += 1
    assert mismatches == 0


def test_bucket_dot_exact_vs_fraction_with_e0_guard() -> None:
    rng = random.Random(42)
    w_bf16 = [f32_to_bf16_rn(rng.gauss(0.0, 0.05)) for _ in range(128)]
    x_bf16 = [f32_to_bf16_rn(rng.gauss(0.0, 1.0)) for _ in range(128)]
    # Inject exact +0.0, -0.0, and subnormals (E=0, M>0)
    w_bf16[0], x_bf16[0] = 0x0000, 0x3F80
    w_bf16[1], x_bf16[1] = 0x8000, 0xBF80
    w_bf16[2], x_bf16[2] = 0x0013, 0x3F80  # subnormal weight
    w_bf16[3], x_bf16[3] = 0x3F80, 0x8007  # negative subnormal activation

    buckets: dict[int, int] = {}
    exc = Fraction(0)
    for wb, xb in zip(w_bf16, x_bf16):
        ew, sw, mwp = bf16_split_signed(wb)
        ex, sx, mxp = bf16_split_signed(xb)
        if 0 < ew < 255 and 0 < ex < 255:
            prod = 16384 * (sw * sx) + 128 * (sw * mxp + sx * mwp) + (mwp * mxp)
            es = ew + ex
            buckets[es] = buckets.get(es, 0) + prod
        else:
            exc += bf16_to_exact_fraction(wb) * bf16_to_exact_fraction(xb)

    got = exc
    for es, bv in buckets.items():
        sh = es - 268
        got += Fraction(bv << sh, 1) if sh >= 0 else Fraction(bv, 1 << (-sh))

    ref = sum((bf16_to_exact_fraction(w) * bf16_to_exact_fraction(x) for w, x in zip(w_bf16, x_bf16)), Fraction(0))
    assert got == ref


def test_kulisch_fp32_anti_cancellation() -> None:
    vals = [1.0e18, 3.1415927, -1.0e18]
    # Naive FP64 summation loses pi completely
    naive = (vals[0] + vals[1]) + vals[2]
    assert naive == 0.0

    buckets: dict[int, int] = {}
    for v in vals:
        (u,) = struct.unpack("<I", struct.pack("<f", v))
        s = u >> 31
        e = (u >> 23) & 0xFF
        m = u & 0x7FFFFF
        if 0 < e < 255:
            sig = -((1 << 23) | m) if s else ((1 << 23) | m)
            buckets[e] = buckets.get(e, 0) + sig
    got = sum(math.ldexp(float(bv), e - 150) for e, bv in buckets.items() if bv != 0)
    (want,) = struct.unpack("<f", struct.pack("<f", 3.1415927))
    assert got == want


def test_freivalds_f61_zero_tolerance_matvec() -> None:
    rng = random.Random(123)
    rows, cols = 32, 64
    W = [[f32_to_bf16_rn(rng.gauss(0.0, 0.05)) for _ in range(cols)] for _ in range(rows)]
    x = [f32_to_bf16_rn(rng.gauss(0.0, 1.0)) for _ in range(cols)]

    # Exact integer scaled output y_m61[r] = 2^268 * (W x)[r] mod M61
    y_m61: list[int] = []
    for r in range(rows):
        bkt: dict[int, int] = {}
        for c in range(cols):
            ew, sw, mwp = bf16_split_signed(W[r][c])
            ex, sx, mxp = bf16_split_signed(x[c])
            if 0 < ew < 255 and 0 < ex < 255:
                bkt[ew + ex] = bkt.get(ew + ex, 0) + (
                    16384 * (sw * sx) + 128 * (sw * mxp + sx * mwp) + (mwp * mxp)
                )
        acc = 0
        for es, bv in bkt.items():
            acc = (acc + (bv % M61) * pow2mod61(es)) % M61
        y_m61.append(acc)

    rvec = [rng.randrange(1, M61) for _ in range(rows)]
    lhs = sum(rvec[r] * y_m61[r] for r in range(rows)) % M61

    # Right-hand side: (r^T W_m61) x_m61 mod M61 (exact O(rows*cols) verification)
    rtw = [0] * cols
    for c in range(cols):
        ex, _sx, _mxp = bf16_split_signed(x[c])
        if not (0 < ex < 255):
            continue
        col_acc = 0
        for r in range(rows):
            ew, sw, mwp = bf16_split_signed(W[r][c])
            if 0 < ew < 255:
                mw = 128 * sw + mwp
                col_acc = (col_acc + rvec[r] * ((mw % M61) * pow2mod61(ew) % M61)) % M61
        rtw[c] = col_acc

    rhs = 0
    for c in range(cols):
        ex, sx, mxp = bf16_split_signed(x[c])
        if 0 < ex < 255:
            mx = 128 * sx + mxp
            rhs = (rhs + rtw[c] * ((mx % M61) * pow2mod61(ex) % M61)) % M61

    assert lhs == rhs
    # 1-bit forgery MUST be rejected with probability 1 - 1/M61
    y_bad = y_m61[:]
    y_bad[0] ^= 1
    lhs_bad = sum(rvec[r] * y_bad[r] for r in range(rows)) % M61
    assert lhs_bad != rhs
