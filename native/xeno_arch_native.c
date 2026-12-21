/* xeno_arch_native.c — Native C99 + AVX-512 bridge wrapping real XENO sibling primitives:
 *  - bahira/xeno-osfs/core/xeno_crc32c_heal.h (CRC32C + GF(2) Lazarus 4-byte burst heal)
 *  - bahira/Vaektor/release/vaektor.h         (Float64 SE(3) exp/log/step)
 *  - Lossless BF16 XBT1 LUT16 + nibble + exception tile codec (memcmp == 0 verified)
 *  - AVX-512F bit-sliced VPTERNLOGD ternary logic evaluator
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "xeno_crc32c_heal.h"
#include "vaektor.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#define XBT1_HDR_BYTES 36u

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

uint32_t xeno_arch_crc32c(uint32_t crc, const void *buf, size_t n) {
    if (!crc32c_ready) crc32c_init();
    return crc32c(crc, buf, n);
}

/* Heal a contiguous k-byte (1 <= k <= 4) burst at byte offset pos inside buf.
 * Returns 0 on exact CRC32C match, negative error otherwise. */
int xeno_lazarus_heal_weights_4b(
    uint8_t *buf, size_t len, size_t pos, size_t k, uint32_t expected_crc
) {
    if (!buf || k == 0u || k > 4u || pos >= len || k > len - pos) return -1;
    size_t offsets[4];
    for (size_t i = 0; i < k; i++) offsets[i] = pos + i;
    return xeno_crc32c_heal_4bytes(buf, len, expected_crc, offsets, k);
}

/* Lossless BF16 XBT1 tile encoder:
 *   Header (36 B):
 *     [0..3]   "XBT1"
 *     [4..7]   count (number of uint16_t BF16 elements)
 *     [8..11]  n_exc (number of rare exponent exceptions outside top-15 LUT)
 *     [12..15] raw_crc32c (CRC32C over original count*2 bytes)
 *     [16..31] lut16[16] (top 15 exponent values; slot 15 is escape marker)
 *     [32..35] reserved (0)
 *   Body:
 *     sm_plane[count]               (lossless sign + 7-bit mantissa per element)
 *     nibbles[(count + 1) / 2]      (4-bit index into lut16 per element)
 *     exc[n_exc]                    (uint32_t idx + uint8_t exp_val, 5 bytes each)
 * Returns encoded byte length, or 0 if out_cap is too small.
 */
size_t xeno_xbt1_pack_bf16(
    const uint16_t *in_bf16, size_t count,
    uint8_t *out, size_t out_cap
) {
    if (!in_bf16 || !out) return 0u;
    if (!crc32c_ready) crc32c_init();

    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < count; i++) {
        uint8_t exp = (uint8_t)((in_bf16[i] >> 7) & 0xFFu);
        hist[exp]++;
    }

    /* Pick top 15 exponents */
    uint8_t lut[16];
    uint8_t rev[256];
    memset(lut, 0, sizeof(lut));
    memset(rev, 15, sizeof(rev));
    for (int slot = 0; slot < 15; slot++) {
        uint32_t best_c = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; e++) {
            if (rev[e] == 15 && hist[e] > best_c) {
                best_c = hist[e];
                best_e = e;
            }
        }
        if (best_e < 0) break;
        lut[slot] = (uint8_t)best_e;
        rev[best_e] = (uint8_t)slot;
    }

    size_t n_exc = 0u;
    for (size_t i = 0; i < count; i++) {
        uint8_t exp = (uint8_t)((in_bf16[i] >> 7) & 0xFFu);
        if (rev[exp] == 15) n_exc++;
    }

    size_t nib_bytes = (count + 1u) / 2u;
    size_t total = XBT1_HDR_BYTES + count + nib_bytes + n_exc * 5u;
    if (total > out_cap) return 0u;

    out[0] = 'X'; out[1] = 'B'; out[2] = 'T'; out[3] = '1';
    write_u32_le(out + 4, (uint32_t)count);
    write_u32_le(out + 8, (uint32_t)n_exc);
    write_u32_le(out + 12, crc32c(0u, in_bf16, count * 2u));
    memcpy(out + 16, lut, 16u);
    write_u32_le(out + 32, 0u);

    uint8_t *sm = out + XBT1_HDR_BYTES;
    uint8_t *nib = sm + count;
    uint8_t *exc = nib + nib_bytes;
    memset(nib, 0, nib_bytes);

    size_t epos = 0u;
    for (size_t i = 0; i < count; i++) {
        uint16_t w = in_bf16[i];
        uint8_t sign = (uint8_t)((w >> 8) & 0x80u);
        uint8_t mant = (uint8_t)(w & 0x7Fu);
        uint8_t exp = (uint8_t)((w >> 7) & 0xFFu);
        sm[i] = (uint8_t)(sign | mant);
        uint8_t slot = rev[exp];
        if ((i & 1u) == 0u) {
            nib[i >> 1] |= (uint8_t)(slot & 0x0Fu);
        } else {
            nib[i >> 1] |= (uint8_t)((slot & 0x0Fu) << 4);
        }
        if (slot == 15u) {
            write_u32_le(exc + epos * 5u, (uint32_t)i);
            exc[epos * 5u + 4u] = exp;
            epos++;
        }
    }
    return total;
}

/* Lossless BF16 XBT1 tile decoder. Returns 0 on verified CRC32C match. */
int xeno_xbt1_unpack_bf16(
    const uint8_t *in, size_t in_len,
    uint16_t *out_bf16, size_t out_count
) {
    if (!in || !out_bf16 || in_len < XBT1_HDR_BYTES) return -1;
    if (in[0] != 'X' || in[1] != 'B' || in[2] != 'T' || in[3] != '1') return -2;
    if (!crc32c_ready) crc32c_init();

    uint32_t count = read_u32_le(in + 4);
    uint32_t n_exc = read_u32_le(in + 8);
    uint32_t raw_crc = read_u32_le(in + 12);
    const uint8_t *lut = in + 16;

    if ((size_t)count != out_count) return -3;
    size_t nib_bytes = ((size_t)count + 1u) / 2u;
    size_t expected_len = XBT1_HDR_BYTES + (size_t)count + nib_bytes + (size_t)n_exc * 5u;
    if (in_len != expected_len) return -4;

    const uint8_t *sm = in + XBT1_HDR_BYTES;
    const uint8_t *nib = sm + count;
    const uint8_t *exc = nib + nib_bytes;

    for (size_t i = 0; i < (size_t)count; i++) {
        uint8_t s = sm[i];
        uint8_t slot = ((i & 1u) == 0u) ? (nib[i >> 1] & 0x0Fu) : ((nib[i >> 1] >> 4) & 0x0Fu);
        uint8_t exp = lut[slot];
        uint16_t sign16 = (uint16_t)((s & 0x80u) << 8);
        uint16_t mant16 = (uint16_t)(s & 0x7Fu);
        out_bf16[i] = (uint16_t)(sign16 | ((uint16_t)exp << 7) | mant16);
    }

    for (size_t k = 0; k < (size_t)n_exc; k++) {
        uint32_t idx = read_u32_le(exc + k * 5u);
        uint8_t exp = exc[k * 5u + 4u];
        if (idx >= count) return -5;
        uint8_t s = sm[idx];
        uint16_t sign16 = (uint16_t)((s & 0x80u) << 8);
        uint16_t mant16 = (uint16_t)(s & 0x7Fu);
        out_bf16[idx] = (uint16_t)(sign16 | ((uint16_t)exp << 7) | mant16);
    }

    uint32_t got_crc = crc32c(0u, out_bf16, (size_t)count * 2u);
    return (got_crc == raw_crc) ? 0 : -6;
}

/* Vaektor SE(3) composition helpers (pose7 = [qw, qx, qy, qz, tx, ty, tz]). */
static void quat_mul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static void quat_rot(const double q[4], const double v[3], double out[3]) {
    double tx = 2.0 * (q[2]*v[2] - q[3]*v[1]);
    double ty = 2.0 * (q[3]*v[0] - q[1]*v[2]);
    double tz = 2.0 * (q[1]*v[1] - q[2]*v[0]);
    out[0] = v[0] + q[0]*tx + (q[2]*tz - q[3]*ty);
    out[1] = v[1] + q[0]*ty + (q[3]*tx - q[1]*tz);
    out[2] = v[2] + q[0]*tz + (q[1]*ty - q[2]*tx);
}

int xeno_vaektor_se3_exp(const double twist[6], double pose[7]) {
    return vaektor_se3_exp(twist, pose);
}

int xeno_vaektor_se3_log(const double pose[7], double twist[6]) {
    return vaektor_se3_log(pose, twist);
}

int xeno_vaektor_se3_compose(const double p1[7], const double p2[7], double out[7]) {
    double q[4], rv[3];
    quat_mul(p1, p2, q);
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 0.0) { q[0]/=n; q[1]/=n; q[2]/=n; q[3]/=n; }
    quat_rot(p1, p2 + 4, rv);
    for (int i = 0; i < 4; i++) out[i] = q[i];
    for (int i = 0; i < 3; i++) out[i + 4] = p1[i + 4] + rv[i];
    return 0;
}

int xeno_vaektor_se3_step(const double pose7[7], const double twist6[6], double out_pose7[7]) {
    double delta[7];
    int rc = vaektor_se3_exp(twist6, delta);
    if (rc != 0) return rc;
    return xeno_vaektor_se3_compose(pose7, delta, out_pose7);
}

int xeno_has_avx512f(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

/* Dispatch bit-sliced ternary logic over n_words u32 words (32*n_words parallel 1-bit samples).
 * Common learned imm8 truth tables use compile-time AVX-512 vpternlogd literals. */
void xeno_avx512_ternlog_eval_words(
    uint32_t *out, const uint32_t *a, const uint32_t *b, const uint32_t *c,
    size_t n_words, uint32_t imm8
) {
    imm8 &= 0xFFu;
#if defined(__AVX512F__)
    size_t i = 0u;
    #define TL_CASE(IMM) \
        case IMM: \
            for (; i + 16u <= n_words; i += 16u) { \
                __m512i va = _mm512_loadu_si512((const void *)(a + i)); \
                __m512i vb = _mm512_loadu_si512((const void *)(b + i)); \
                __m512i vc = _mm512_loadu_si512((const void *)(c + i)); \
                __m512i vr = _mm512_ternarylogic_epi32(va, vb, vc, IMM); \
                _mm512_storeu_si512((void *)(out + i), vr); \
            } \
            break;
    switch (imm8) {
        TL_CASE(0x80) TL_CASE(0x96) TL_CASE(0xCA) TL_CASE(0xE8)
        TL_CASE(0xFE) TL_CASE(0x69) TL_CASE(0xC0) TL_CASE(0xF0)
        TL_CASE(0xCC) TL_CASE(0xAA) TL_CASE(0x3C) TL_CASE(0x5A)
        TL_CASE(0x66) TL_CASE(0x7E) TL_CASE(0x88) TL_CASE(0xEE)
        default: break;
    }
    #undef TL_CASE
    for (; i < n_words; i++) {
        uint32_t x = a[i], y = b[i], z = c[i], r = 0u;
        if (imm8 & (1u << 0)) r |= (~x & ~y & ~z);
        if (imm8 & (1u << 1)) r |= (~x & ~y &  z);
        if (imm8 & (1u << 2)) r |= (~x &  y & ~z);
        if (imm8 & (1u << 3)) r |= (~x &  y &  z);
        if (imm8 & (1u << 4)) r |= ( x & ~y & ~z);
        if (imm8 & (1u << 5)) r |= ( x & ~y &  z);
        if (imm8 & (1u << 6)) r |= ( x &  y & ~z);
        if (imm8 & (1u << 7)) r |= ( x &  y &  z);
        out[i] = r;
    }
#else
    for (size_t i = 0u; i < n_words; i++) {
        uint32_t x = a[i], y = b[i], z = c[i], r = 0u;
        if (imm8 & (1u << 0)) r |= (~x & ~y & ~z);
        if (imm8 & (1u << 1)) r |= (~x & ~y &  z);
        if (imm8 & (1u << 2)) r |= (~x &  y & ~z);
        if (imm8 & (1u << 3)) r |= (~x &  y &  z);
        if (imm8 & (1u << 4)) r |= ( x & ~y & ~z);
        if (imm8 & (1u << 5)) r |= ( x & ~y &  z);
        if (imm8 & (1u << 6)) r |= ( x &  y & ~z);
        if (imm8 & (1u << 7)) r |= ( x &  y &  z);
        out[i] = r;
    }
#endif
}
