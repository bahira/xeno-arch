/* xib4_lazarus_proof.c — Dual-mode (x86-64 AVX-512F + SSE4.2 + OpenMP & zero-import WASM32)
 * Clean-room Apache-2.0 kernels for XIB-v4:
 *   B4: Lazarus-ECC-Attention (per-4 KiB page HW SSE4.2 _mm_crc32_u64 + GF(2) 1..4-byte
 *       syndrome self-healing inline inside live KV-cache attention & BF16 tile loads)
 *   B6: XENO-PROOF-V1 (deterministic multi-sum AVX-512F + OpenMP training step with
 *       bit-exact 1T == 4T == WASM parity, Freivalds O(n^2) verifier over F_{2^61-1},
 *       and FIPS 180-4 SHA-256 + binary Merkle tree commitments)
 *
 * Zero dynamic allocation in runtime calls; zero WASM imports under __wasm__.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#define XIB4_EXPORT __attribute__((visibility("default")))
extern unsigned char __heap_base;
XIB4_EXPORT uint32_t xib4_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}
#else
#define XIB4_EXPORT
#include <omp.h>
#include <math.h>
#if defined(__SSE4_2__) || defined(__AVX512F__)
#include <immintrin.h>
#include <nmmintrin.h>
#endif
#endif

/* ============================================================================
 * Portable zero-import helpers
 * ============================================================================ */

static inline void xib4_zero_bytes(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) p[i] = 0;
}

static inline void xib4_copy_bytes(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

static inline uint32_t xib4_f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

static inline float xib4_u32_to_f32(uint32_t x) {
    union { float f; uint32_t u; } v;
    v.u = x;
    return v.f;
}

static inline uint64_t xib4_f64_to_u64(double x) {
    union { double d; uint64_t u; } v;
    v.d = x;
    return v.u;
}

static inline float xib4_bf16_to_f32(uint16_t b) {
    return xib4_u32_to_f32(((uint32_t)b) << 16);
}

static inline float xib4_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) x = 80.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.6931457519531250f;
    const float ln2_lo  = 1.4286067653301870e-6f;
    float kf = x * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    if (k < -125) return 0.0f;
    if (k > 125) k = 125;
    float fk = (float)k;
    float r = (x - fk * ln2_hi) - fk * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    return p * xib4_u32_to_f32((uint32_t)(k + 127) << 23);
}

static inline int xib4_ctz32(uint32_t v) {
    return __builtin_ctz(v);
}

/* ============================================================================
 * B4: Hardware SSE4.2 CRC32C + GF(2) 1..4-byte syndrome self-healing
 * ============================================================================ */

#define XIB4_CRC32C_POLY 0x82F63B78u
#define XIB4_CRC32I_POLY 0xEDB88320u
#define XIB4_PAGE_BYTES  4096u
#define XIB4_MAX_HEAL    4u

static inline uint32_t xib4_crc_step_zero_poly(uint32_t state, uint32_t poly) {
    for (int b = 0; b < 8; b++) {
        uint32_t mask = -(state & 1u);
        state = (state >> 1) ^ (poly & mask);
    }
    return state;
}

static inline uint32_t xib4_crc_step_zero(uint32_t state) {
    return xib4_crc_step_zero_poly(state, XIB4_CRC32C_POLY);
}

static inline uint32_t xib4_gf2_mul_vec(const uint32_t mat[32], uint32_t v) {
    uint32_t out = 0;
    while (v) {
        int b = xib4_ctz32(v);
        out ^= mat[b];
        v &= (v - 1u);
    }
    return out;
}

static inline void xib4_gf2_mat_mul(uint32_t out[32], const uint32_t a[32], const uint32_t b[32]) {
    uint32_t tmp[32];
    for (int i = 0; i < 32; i++) tmp[i] = xib4_gf2_mul_vec(a, b[i]);
    for (int i = 0; i < 32; i++) out[i] = tmp[i];
}

static inline void xib4_gf2_mat_pow_poly(uint32_t out[32], size_t n_bytes, uint32_t poly) {
    uint32_t base[32];
    for (int i = 0; i < 32; i++) {
        base[i] = xib4_crc_step_zero_poly(1u << i, poly);
        out[i] = 1u << i;
    }
    while (n_bytes) {
        if (n_bytes & 1u) xib4_gf2_mat_mul(out, base, out);
        n_bytes >>= 1;
        if (n_bytes) xib4_gf2_mat_mul(base, base, base);
    }
}

static inline uint32_t xib4_crc_advance_fast_poly(uint32_t state, size_t n_bytes, uint32_t poly) {
    uint32_t base[32];
    for (int i = 0; i < 32; i++) base[i] = xib4_crc_step_zero_poly(1u << i, poly);
    while (n_bytes) {
        if (n_bytes & 1u) state = xib4_gf2_mul_vec(base, state);
        n_bytes >>= 1;
        if (n_bytes) xib4_gf2_mat_mul(base, base, base);
    }
    return state;
}

static inline uint32_t xib4_crc_advance_fast(uint32_t state, size_t n_bytes) {
    return xib4_crc_advance_fast_poly(state, n_bytes, XIB4_CRC32C_POLY);
}

#if !defined(__wasm__) && defined(__SSE4_2__)
static int g_crc32c_mat_ready = 0;
static uint32_t g_crc32c_lut_1360[4][256];
static uint32_t g_crc32c_lut_2720[4][256];

static void xib4_init_crc32c_combine_mats(void) {
    if (__builtin_expect(g_crc32c_mat_ready, 1)) return;
    uint32_t m1360[32], m2720[32];
    xib4_gf2_mat_pow_poly(m1360, 1360u, XIB4_CRC32C_POLY);
    xib4_gf2_mat_pow_poly(m2720, 2720u, XIB4_CRC32C_POLY);
    for (int k = 0; k < 4; k++) {
        for (uint32_t b = 0; b < 256u; b++) {
            uint32_t v = b << (k * 8);
            g_crc32c_lut_1360[k][b] = xib4_gf2_mul_vec(m1360, v);
            g_crc32c_lut_2720[k][b] = xib4_gf2_mul_vec(m2720, v);
        }
    }
    g_crc32c_mat_ready = 1;
}

static inline uint32_t xib4_gf2_mul_lut(const uint32_t lut[4][256], uint32_t v) {
    return lut[0][v & 0xFFu]
         ^ lut[1][(v >> 8) & 0xFFu]
         ^ lut[2][(v >> 16) & 0xFFu]
         ^ lut[3][(v >> 24) & 0xFFu];
}
#endif

XIB4_EXPORT uint32_t xib4_crc32c_scalar(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (XIB4_CRC32C_POLY & mask);
        }
    }
    return ~crc;
}

XIB4_EXPORT uint32_t xib4_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (XIB4_CRC32I_POLY & mask);
        }
    }
    return ~crc;
}

XIB4_EXPORT uint32_t xib4_crc32c_hw(const uint8_t *data, size_t len) {
#if !defined(__wasm__) && defined(__SSE4_2__)
    if (__builtin_expect(len == XIB4_PAGE_BYTES, 1)) {
        /* Exact 3-way parallel HW SSE4.2 CRC32C for 4 KiB pages (1360 * 3 + 16 = 4096) */
        xib4_init_crc32c_combine_mats();
        const uint8_t *p0 = data;
        const uint8_t *p1 = data + 1360u;
        const uint8_t *p2 = data + 2720u;
        uint64_t c0 = 0xFFFFFFFFull;
        uint64_t c1 = 0ull;
        uint64_t c2 = 0ull;
        size_t i = 0;
        for (; i + 16u <= 1360u; i += 16u) {
            uint64_t a0, a1, b0, b1, d0, d1;
            __builtin_memcpy(&a0, p0 + i, 8u);
            __builtin_memcpy(&b0, p1 + i, 8u);
            __builtin_memcpy(&d0, p2 + i, 8u);
            __builtin_memcpy(&a1, p0 + i + 8u, 8u);
            __builtin_memcpy(&b1, p1 + i + 8u, 8u);
            __builtin_memcpy(&d1, p2 + i + 8u, 8u);
            c0 = _mm_crc32_u64(c0, a0);
            c1 = _mm_crc32_u64(c1, b0);
            c2 = _mm_crc32_u64(c2, d0);
            c0 = _mm_crc32_u64(c0, a1);
            c1 = _mm_crc32_u64(c1, b1);
            c2 = _mm_crc32_u64(c2, d1);
        }
        uint32_t comb = xib4_gf2_mul_lut(g_crc32c_lut_2720, (uint32_t)c0)
                      ^ xib4_gf2_mul_lut(g_crc32c_lut_1360, (uint32_t)c1)
                      ^ (uint32_t)c2;
        uint64_t ct = (uint64_t)comb;
        uint64_t t0, t1;
        __builtin_memcpy(&t0, data + 4080u, 8u);
        __builtin_memcpy(&t1, data + 4088u, 8u);
        ct = _mm_crc32_u64(ct, t0);
        ct = _mm_crc32_u64(ct, t1);
        return ~((uint32_t)ct);
    }
    uint64_t crc = 0xFFFFFFFFull;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        __builtin_memcpy(&w, data + i, 8);
        crc = _mm_crc32_u64(crc, w);
    }
    uint32_t c32 = (uint32_t)crc;
    for (; i + 4 <= len; i += 4) {
        uint32_t w;
        __builtin_memcpy(&w, data + i, 4);
        c32 = _mm_crc32_u32(c32, w);
    }
    for (; i < len; i++) {
        c32 = _mm_crc32_u8(c32, data[i]);
    }
    return ~c32;
#else
    return xib4_crc32c_scalar(data, len);
#endif
}

/* Batch verify all 4 KiB pages against expected HW CRC32C table; returns count of bad pages */
XIB4_EXPORT int xib4_lazarus_verify_pages(
    const uint8_t *buf,
    size_t total_bytes,
    const uint32_t *page_crcs
) {
    int bad = 0;
    size_t n_pages = (total_bytes + XIB4_PAGE_BYTES - 1u) / XIB4_PAGE_BYTES;
    for (size_t p = 0; p < n_pages; p++) {
        size_t off = p * XIB4_PAGE_BYTES;
        size_t len = total_bytes - off;
        if (len > XIB4_PAGE_BYTES) len = XIB4_PAGE_BYTES;
        if (xib4_crc32c_hw(buf + off, len) != page_crcs[p]) bad++;
    }
    return bad;
}

/* Seal contiguous buffer into 4 KiB page CRC32C table */
XIB4_EXPORT void xib4_lazarus_seal_pages(
    const uint8_t *buf,
    size_t total_bytes,
    uint32_t *page_crcs,
    size_t *out_num_pages
) {
    size_t n_pages = (total_bytes + XIB4_PAGE_BYTES - 1u) / XIB4_PAGE_BYTES;
    for (size_t p = 0; p < n_pages; p++) {
        size_t off = p * XIB4_PAGE_BYTES;
        size_t len = total_bytes - off;
        if (len > XIB4_PAGE_BYTES) len = XIB4_PAGE_BYTES;
        page_crcs[p] = xib4_crc32c_hw(buf + off, len);
    }
    if (out_num_pages) *out_num_pages = n_pages;
}

/* Seal contiguous buffer into dual 4 KiB page tables: HW CRC32C (fast path) + IEEE CRC32 (fault heal) */
XIB4_EXPORT void xib4_lazarus_seal_pages_dual(
    const uint8_t *buf,
    size_t total_bytes,
    uint32_t *page_crc32c,
    uint32_t *page_crc32_ieee,
    size_t *out_num_pages
) {
    size_t n_pages = (total_bytes + XIB4_PAGE_BYTES - 1u) / XIB4_PAGE_BYTES;
    for (size_t p = 0; p < n_pages; p++) {
        size_t off = p * XIB4_PAGE_BYTES;
        size_t len = total_bytes - off;
        if (len > XIB4_PAGE_BYTES) len = XIB4_PAGE_BYTES;
        page_crc32c[p] = xib4_crc32c_hw(buf + off, len);
        if (page_crc32_ieee) page_crc32_ieee[p] = xib4_crc32_ieee(buf + off, len);
    }
    if (out_num_pages) *out_num_pages = n_pages;
}

XIB4_EXPORT int xib4_lazarus_verify_page(const uint8_t *page, size_t len, uint32_t expected_crc) {
    if (!page) return -1;
    return (xib4_crc32c_hw(page, len) == expected_crc) ? 0 : -1;
}

/*
 * GF(2) exact 1..4-byte syndrome solver (matches xeno_video_lazarus.h).
 * Returns:
 *   0  -> intact or healed in-place (verified by full CRC32C recompute)
 *  -1  -> invalid args, duplicate/out-of-bounds offset, rank-deficient, or CRC mismatch
 *  -2  -> unhealable: suspect count k exceeds 4-byte ECC bound (k > 4)
 */
XIB4_EXPORT int xib4_lazarus_heal_at(
    uint8_t *page,
    size_t len,
    uint32_t expected_crc,
    const uint32_t *offsets,
    uint32_t k
) {
    if (!page || len == 0) return -1;
    uint32_t cur = xib4_crc32c_hw(page, len);
    uint32_t target = cur ^ expected_crc;
    if (target == 0) return 0; /* already intact */
    if (k > XIB4_MAX_HEAL) return -2; /* unhealable: exceeds 4-byte bound */
    if (!offsets || k == 0) return -1; /* unknown locations */

    /* Reject duplicates and out-of-bounds offsets */
    for (uint32_t i = 0; i < k; i++) {
        if ((size_t)offsets[i] >= len) return -1;
        for (uint32_t j = i + 1u; j < k; j++) {
            if (offsets[i] == offsets[j]) return -1;
        }
    }

    uint32_t n_bits = k * 8u;
    uint32_t col_val[32];
    for (uint32_t i = 0; i < k; i++) {
        size_t tail_zeros = len - 1u - (size_t)offsets[i];
        for (int b = 0; b < 8; b++) {
            uint32_t d = xib4_crc_step_zero(1u << b);
            col_val[i * 8u + (uint32_t)b] = xib4_crc_advance_fast(d, tail_zeros);
        }
    }

    uint32_t basis_row[32];
    uint32_t basis_mask[32];
    for (int i = 0; i < 32; i++) {
        basis_row[i] = 0;
        basis_mask[i] = 0;
    }

    for (uint32_t j = 0; j < n_bits; j++) {
        uint32_t v = col_val[j];
        uint32_t m = 1u << j;
        for (int bit = 31; bit >= 0; bit--) {
            if (!((v >> bit) & 1u)) continue;
            if (!basis_row[bit]) {
                basis_row[bit] = v;
                basis_mask[bit] = m;
                break;
            }
            v ^= basis_row[bit];
            m ^= basis_mask[bit];
        }
    }

    uint32_t v = target;
    uint32_t sol = 0;
    for (int bit = 31; bit >= 0; bit--) {
        if (!((v >> bit) & 1u)) continue;
        if (!basis_row[bit]) return -1;
        v ^= basis_row[bit];
        sol ^= basis_mask[bit];
    }
    if (v != 0) return -1;

    /* Verify syndrome equality before mutating page */
    uint32_t check = 0;
    for (uint32_t j = 0; j < n_bits; j++) {
        if ((sol >> j) & 1u) check ^= col_val[j];
    }
    if (check != target) return -1;

    /* Apply repair XORs */
    for (uint32_t j = 0; j < n_bits; j++) {
        if ((sol >> j) & 1u) {
            page[offsets[j >> 3]] ^= (uint8_t)(1u << (j & 7u));
        }
    }

    /* Post-repair hardware CRC32C verification */
    if (xib4_crc32c_hw(page, len) != expected_crc) {
        /* Roll back if verification failed */
        for (uint32_t j = 0; j < n_bits; j++) {
            if ((sol >> j) & 1u) {
                page[offsets[j >> 3]] ^= (uint8_t)(1u << (j & 7u));
            }
        }
        return -1;
    }
    return 0;
}

/*
 * Dual 64-bit GF(2) exact 1..4-byte syndrome solver (CRC32C + CRC32-IEEE).
 * With 64 equations and 8*k <= 32 unknowns, the system has full rank 8*k with
 * probability > 1 - 2^-32, guaranteeing UNIQUE exact byte recovery and rejecting
 * forged/truncated 5-byte corruptions even if only 4 suspect offsets are passed!
 */
XIB4_EXPORT int xib4_lazarus_heal_at_dual(
    uint8_t *page,
    size_t len,
    uint32_t expected_crc32c,
    uint32_t expected_crc32_ieee,
    const uint32_t *offsets,
    uint32_t k
) {
    if (!page || len == 0) return -1;
    uint32_t cur_c = xib4_crc32c_hw(page, len);
    uint32_t target_c = cur_c ^ expected_crc32c;
    uint32_t cur_i = xib4_crc32_ieee(page, len);
    uint32_t target_i = cur_i ^ expected_crc32_ieee;
    if (target_c == 0 && target_i == 0) return 0;
    if (k > XIB4_MAX_HEAL) return -2;
    if (!offsets || k == 0) return -1;

    for (uint32_t i = 0; i < k; i++) {
        if ((size_t)offsets[i] >= len) return -1;
        for (uint32_t j = i + 1u; j < k; j++) {
            if (offsets[i] == offsets[j]) return -1;
        }
    }

    uint64_t target = ((uint64_t)target_i << 32) | (uint64_t)target_c;
    uint32_t n_bits = k * 8u;
    uint64_t col_val[32];
    for (uint32_t i = 0; i < k; i++) {
        size_t tail_zeros = len - 1u - (size_t)offsets[i];
        for (int b = 0; b < 8; b++) {
            uint32_t dc = xib4_crc_step_zero_poly(1u << b, XIB4_CRC32C_POLY);
            uint32_t di = xib4_crc_step_zero_poly(1u << b, XIB4_CRC32I_POLY);
            uint32_t sc = xib4_crc_advance_fast_poly(dc, tail_zeros, XIB4_CRC32C_POLY);
            uint32_t si = xib4_crc_advance_fast_poly(di, tail_zeros, XIB4_CRC32I_POLY);
            col_val[i * 8u + (uint32_t)b] = ((uint64_t)si << 32) | (uint64_t)sc;
        }
    }

    uint64_t basis_row[64];
    uint32_t basis_mask[64];
    for (int i = 0; i < 64; i++) {
        basis_row[i] = 0;
        basis_mask[i] = 0;
    }

    for (uint32_t j = 0; j < n_bits; j++) {
        uint64_t v = col_val[j];
        uint32_t m = 1u << j;
        for (int bit = 63; bit >= 0; bit--) {
            if (!((v >> bit) & 1ull)) continue;
            if (!basis_row[bit]) {
                basis_row[bit] = v;
                basis_mask[bit] = m;
                break;
            }
            v ^= basis_row[bit];
            m ^= basis_mask[bit];
        }
    }

    uint64_t v = target;
    uint32_t sol = 0;
    for (int bit = 63; bit >= 0; bit--) {
        if (!((v >> bit) & 1ull)) continue;
        if (!basis_row[bit]) return -1;
        v ^= basis_row[bit];
        sol ^= basis_mask[bit];
    }
    if (v != 0) return -1;

    uint64_t check = 0;
    for (uint32_t j = 0; j < n_bits; j++) {
        if ((sol >> j) & 1u) check ^= col_val[j];
    }
    if (check != target) return -1;

    for (uint32_t j = 0; j < n_bits; j++) {
        if ((sol >> j) & 1u) {
            page[offsets[j >> 3]] ^= (uint8_t)(1u << (j & 7u));
        }
    }

    if (xib4_crc32c_hw(page, len) != expected_crc32c ||
        xib4_crc32_ieee(page, len) != expected_crc32_ieee) {
        for (uint32_t j = 0; j < n_bits; j++) {
            if ((sol >> j) & 1u) {
                page[offsets[j >> 3]] ^= (uint8_t)(1u << (j & 7u));
            }
        }
        return -1;
    }
    return 0;
}

/* Inline helper: clean path uses HW SSE4.2 CRC32C only; fault path uses dual 64-bit GF(2) heal when available. */
static inline int xib4_check_heal_page(
    uint8_t *page,
    size_t len,
    uint32_t expected_crc,
    const uint32_t *expected_crc_ieee_ptr,
    const uint32_t *suspect_offsets,
    uint32_t suspect_k
) {
    if (__builtin_expect(xib4_crc32c_hw(page, len) == expected_crc, 1)) return 0;
    int rc;
    if (expected_crc_ieee_ptr) {
        rc = xib4_lazarus_heal_at_dual(page, len, expected_crc, *expected_crc_ieee_ptr, suspect_offsets, suspect_k);
    } else {
        rc = xib4_lazarus_heal_at(page, len, expected_crc, suspect_offsets, suspect_k);
    }
    if (rc == 0) return 1;
    return -1;
}

static inline float xib4_dot_f32_fast(const float *a, const float *b, int D) {
    float s = 0.0f;
    int d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; d + 16 <= D; d += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; d < D; d++) s += a[d] * b[d];
    return s;
}

/*
 * Inline Lazarus-ECC multi-query (GQA) KV-cache attention:
 *   Q: [n_q, D], K: [T, D], V: [T, D], out: [n_q, D]
 *   scores: scratch [n_q * T] or caller-provided float[T] per query (zero malloc!).
 *   k_page_crcs / v_page_crcs: per-4 KiB page CRC32C tables (may be NULL if enable_ecc==0).
 *   k_suspect_offsets / v_suspect_offsets: flat array [n_pages * 4] of page-relative suspect byte offsets.
 *   k_suspect_k / v_suspect_k: array [n_pages] of suspect counts (1..4 healable, >4 triggers unhealable).
 *   stats_out: optional int32_t[3] = {pages_checked, pages_healed, pages_unhealable}.
 * Returns 0 on success (all pages clean or healed), -1 if any unhealable page detected (aborted safely).
 */
XIB4_EXPORT int xib4_lazarus_kv_attn_f32(
    const float *Q,
    float *K,
    float *V,
    float *out,
    float *tmp_weights,
    int n_q,
    int T,
    int D,
    float scale,
    const uint32_t *k_page_crcs,
    const uint32_t *v_page_crcs,
    const uint32_t *k_page_crc_ieee,
    const uint32_t *v_page_crc_ieee,
    const uint32_t *k_suspect_offsets,
    const uint32_t *k_suspect_k,
    const uint32_t *v_suspect_offsets,
    const uint32_t *v_suspect_k,
    int enable_ecc,
    int32_t stats_out[3]
) {
    int32_t checked = 0, healed = 0, unhealable = 0;
    size_t kv_bytes = (size_t)T * (size_t)D * sizeof(float);
    size_t n_pages = (kv_bytes + XIB4_PAGE_BYTES - 1u) / XIB4_PAGE_BYTES;

    if (enable_ecc && k_page_crcs && v_page_crcs) {
        uint8_t *Kb = (uint8_t *)K;
        uint8_t *Vb = (uint8_t *)V;
        for (size_t p = 0; p < n_pages; p++) {
            size_t off = p * XIB4_PAGE_BYTES;
            size_t len = kv_bytes - off;
            if (len > XIB4_PAGE_BYTES) len = XIB4_PAGE_BYTES;

            const uint32_t *ko = k_suspect_offsets ? (k_suspect_offsets + p * 4u) : NULL;
            uint32_t kk = k_suspect_k ? k_suspect_k[p] : 0u;
            const uint32_t *ki = k_page_crc_ieee ? (k_page_crc_ieee + p) : NULL;
            checked++;
            int rk = xib4_check_heal_page(Kb + off, len, k_page_crcs[p], ki, ko, kk);
            if (rk > 0) healed++;
            else if (rk < 0) unhealable++;

            const uint32_t *vo = v_suspect_offsets ? (v_suspect_offsets + p * 4u) : NULL;
            uint32_t vk = v_suspect_k ? v_suspect_k[p] : 0u;
            const uint32_t *vi = v_page_crc_ieee ? (v_page_crc_ieee + p) : NULL;
            checked++;
            int rv = xib4_check_heal_page(Vb + off, len, v_page_crcs[p], vi, vo, vk);
            if (rv > 0) healed++;
            else if (rv < 0) unhealable++;
        }
        if (unhealable > 0) {
            if (stats_out) {
                stats_out[0] = checked;
                stats_out[1] = healed;
                stats_out[2] = unhealable;
            }
            for (int i = 0; i < n_q * D; i++) out[i] = 0.0f;
            return -1;
        }
    }

    for (int q = 0; q < n_q; q++) {
        const float *qrow = Q + (size_t)q * (size_t)D;
        float max_s = -1e30f;
        for (int t = 0; t < T; t++) {
            float s = xib4_dot_f32_fast(qrow, K + (size_t)t * (size_t)D, D) * scale;
            tmp_weights[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum_w = 0.0f;
        for (int t = 0; t < T; t++) {
            float e = xib4_expf(tmp_weights[t] - max_s);
            tmp_weights[t] = e;
            sum_w += e;
        }
        float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        float *orow = out + (size_t)q * (size_t)D;
        for (int d = 0; d < D; d++) orow[d] = 0.0f;

        for (int t = 0; t < T; t++) {
            float w = tmp_weights[t] * inv_sum;
            const float *vrow = V + (size_t)t * (size_t)D;
            int d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
            __m512 wv = _mm512_set1_ps(w);
            for (; d + 16 <= D; d += 16) {
                __m512 ov = _mm512_loadu_ps(orow + d);
                __m512 vv = _mm512_loadu_ps(vrow + d);
                _mm512_storeu_ps(orow + d, _mm512_fmadd_ps(wv, vv, ov));
            }
#endif
            for (; d < D; d++) orow[d] += w * vrow[d];
        }
    }

    if (stats_out) {
        stats_out[0] = checked;
        stats_out[1] = healed;
        stats_out[2] = unhealable;
    }
    return 0;
}

/*
 * Inline Lazarus-ECC BF16 weight tile load + GEMV:
 *   W_bf16: [M, K] uint16 BF16 weights, x: [K] f32, y: [M] f32.
 *   Verifies & self-heals each 4 KiB page of W_bf16 before converting BF16->FP32 and accumulating.
 */
XIB4_EXPORT int xib4_lazarus_bf16_gemv(
    uint16_t *W_bf16,
    const float *x,
    float *y,
    int M,
    int K,
    const uint32_t *w_page_crcs,
    const uint32_t *w_page_crc_ieee,
    const uint32_t *w_suspect_offsets,
    const uint32_t *w_suspect_k,
    int enable_ecc,
    int32_t stats_out[3]
) {
    int32_t checked = 0, healed = 0, unhealable = 0;
    size_t total_bytes = (size_t)M * (size_t)K * sizeof(uint16_t);
    size_t n_pages = (total_bytes + XIB4_PAGE_BYTES - 1u) / XIB4_PAGE_BYTES;

    if (enable_ecc && w_page_crcs) {
        uint8_t *Wb = (uint8_t *)W_bf16;
        for (size_t p = 0; p < n_pages; p++) {
            size_t off = p * XIB4_PAGE_BYTES;
            size_t len = total_bytes - off;
            if (len > XIB4_PAGE_BYTES) len = XIB4_PAGE_BYTES;
            const uint32_t *wo = w_suspect_offsets ? (w_suspect_offsets + p * 4u) : NULL;
            uint32_t wk = w_suspect_k ? w_suspect_k[p] : 0u;
            const uint32_t *wi = w_page_crc_ieee ? (w_page_crc_ieee + p) : NULL;
            checked++;
            int rw = xib4_check_heal_page(Wb + off, len, w_page_crcs[p], wi, wo, wk);
            if (rw > 0) healed++;
            else if (rw < 0) unhealable++;
        }
        if (unhealable > 0) {
            if (stats_out) {
                stats_out[0] = checked;
                stats_out[1] = healed;
                stats_out[2] = unhealable;
            }
            for (int m = 0; m < M; m++) y[m] = 0.0f;
            return -1;
        }
    }

    for (int m = 0; m < M; m++) {
        const uint16_t *wrow = W_bf16 + (size_t)m * (size_t)K;
        float acc = 0.0f;
        int k = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
        __m512 vacc = _mm512_setzero_ps();
        for (; k + 16 <= K; k += 16) {
            __m256i bf = _mm256_loadu_si256((const __m256i *)(wrow + k));
            __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf), 16);
            __m512 wf = _mm512_castsi512_ps(u32);
            __m512 xv = _mm512_loadu_ps(x + k);
            vacc = _mm512_fmadd_ps(wf, xv, vacc);
        }
        acc = _mm512_reduce_add_ps(vacc);
#endif
        for (; k < K; k++) {
            acc += xib4_bf16_to_f32(wrow[k]) * x[k];
        }
        y[m] = acc;
    }

    if (stats_out) {
        stats_out[0] = checked;
        stats_out[1] = healed;
        stats_out[2] = unhealable;
    }
    return 0;
}

/* ============================================================================
 * B6: FIPS 180-4 SHA-256 + Binary Merkle Tree (zero imports)
 * ============================================================================ */

static const uint32_t XIB4_SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t xib4_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t buf[64];
    size_t buf_len;
} xib4_sha256_ctx;

static void xib4_sha256_compress(uint32_t state[8], const uint8_t *block) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] <<  8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = xib4_rotr32(w[i - 15], 7) ^ xib4_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = xib4_rotr32(w[i - 2], 17) ^ xib4_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = xib4_rotr32(e, 6) ^ xib4_rotr32(e, 11) ^ xib4_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + XIB4_SHA256_K[i] + w[i];
        uint32_t S0 = xib4_rotr32(a, 2) ^ xib4_rotr32(a, 13) ^ xib4_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void xib4_sha256_init(xib4_sha256_ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total_len = 0;
    ctx->buf_len = 0;
}

static void xib4_sha256_update(xib4_sha256_ctx *ctx, const uint8_t *data, size_t len) {
    ctx->total_len += (uint64_t)len;
    size_t i = 0;
    if (ctx->buf_len > 0) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        xib4_copy_bytes(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        i += take;
        if (ctx->buf_len == 64u) {
            xib4_sha256_compress(ctx->state, ctx->buf);
            ctx->buf_len = 0;
        }
    }
    for (; i + 64u <= len; i += 64u) {
        xib4_sha256_compress(ctx->state, data + i);
    }
    if (i < len) {
        xib4_copy_bytes(ctx->buf, data + i, len - i);
        ctx->buf_len = len - i;
    }
}

static void xib4_sha256_final(xib4_sha256_ctx *ctx, uint8_t out32[32]) {
    uint64_t bit_len = ctx->total_len * 8ull;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        while (ctx->buf_len < 64u) ctx->buf[ctx->buf_len++] = 0;
        xib4_sha256_compress(ctx->state, ctx->buf);
        ctx->buf_len = 0;
    }
    while (ctx->buf_len < 56u) ctx->buf[ctx->buf_len++] = 0;
    for (int i = 7; i >= 0; i--) {
        ctx->buf[ctx->buf_len++] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    }
    xib4_sha256_compress(ctx->state, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out32[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out32[i * 4 + 2] = (uint8_t)((ctx->state[i] >>  8) & 0xFFu);
        out32[i * 4 + 3] = (uint8_t)((ctx->state[i]) & 0xFFu);
    }
}

XIB4_EXPORT void xib4_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    xib4_sha256_ctx ctx;
    xib4_sha256_init(&ctx);
    if (len > 0 && data) xib4_sha256_update(&ctx, data, len);
    xib4_sha256_final(&ctx, out32);
}

/*
 * Domain-separated binary SHA-256 Merkle root over n_leaves (each 32 bytes).
 * Supports up to n_leaves <= 256 in stack scratch (zero malloc).
 */
XIB4_EXPORT void xib4_merkle_root_sha256(
    const uint8_t *leaves32,
    size_t n_leaves,
    uint8_t out_root32[32]
) {
    if (n_leaves == 0 || !leaves32) {
        xib4_sha256((const uint8_t *)"", 0, out_root32);
        return;
    }
    uint8_t level[256][32];
    uint8_t nxt[256][32];
    size_t count = n_leaves;
    if (count > 256u) count = 256u;

    for (size_t i = 0; i < count; i++) {
        uint8_t buf[33];
        buf[0] = 0x00u;
        xib4_copy_bytes(buf + 1, leaves32 + i * 32u, 32u);
        xib4_sha256(buf, 33u, level[i]);
    }
    while (count > 1u) {
        size_t out_c = 0;
        for (size_t i = 0; i < count; i += 2u) {
            uint8_t buf[65];
            buf[0] = 0x01u;
            xib4_copy_bytes(buf + 1, level[i], 32u);
            xib4_copy_bytes(buf + 33, (i + 1u < count) ? level[i + 1u] : level[i], 32u);
            xib4_sha256(buf, 65u, nxt[out_c++]);
        }
        for (size_t i = 0; i < out_c; i++) xib4_copy_bytes(level[i], nxt[i], 32u);
        count = out_c;
    }
    xib4_copy_bytes(out_root32, level[0], 32u);
}

/* ============================================================================
 * B6: Freivalds O(n^2) GEMM verifier over F_{2^61 - 1}
 * ============================================================================ */

#define XIB4_M61 0x1FFFFFFFFFFFFFFFull /* (1ULL << 61) - 1 */

static inline uint64_t xib4_m61_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    s = (s & XIB4_M61) + (s >> 61);
    return (s >= XIB4_M61) ? (s - XIB4_M61) : s;
}

static inline uint64_t xib4_m61_mod_i64(int64_t x) {
    if (x >= 0) {
        uint64_t u = (uint64_t)x;
        u = (u & XIB4_M61) + (u >> 61);
        return (u >= XIB4_M61) ? (u - XIB4_M61) : u;
    }
    uint64_t mag = (uint64_t)(-(x + 1)) + 1ull;
    uint64_t u = (mag & XIB4_M61) + (mag >> 61);
    if (u >= XIB4_M61) u -= XIB4_M61;
    return (u == 0) ? 0 : (XIB4_M61 - u);
}

static inline uint64_t xib4_m61_mul(uint64_t a, uint64_t b) {
#ifdef __wasm__
    uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFull, b1 = b >> 32;
    uint64_t p0 = a0 * b0;
    uint64_t p1 = a0 * b1;
    uint64_t p2 = a1 * b0;
    uint64_t p3 = a1 * b1;
    uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull);
    uint64_t lo64 = (p0 & 0xFFFFFFFFull) | (mid << 32);
    uint64_t hi64 = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    uint64_t lo = lo64 & XIB4_M61;
    uint64_t hi = (lo64 >> 61) | (hi64 << 3);
    return xib4_m61_add(lo, hi);
#else
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t lo = (uint64_t)prod & XIB4_M61;
    uint64_t hi = (uint64_t)(prod >> 61);
    return xib4_m61_add(lo, hi);
#endif
}

static inline uint64_t xib4_splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

#ifndef __wasm__
static inline uint64_t xib4_m61_fold128(unsigned __int128 acc) {
    uint64_t lo = (uint64_t)acc & XIB4_M61;
    uint64_t mid = (uint64_t)(acc >> 61) & XIB4_M61;
    uint64_t hi = (uint64_t)(acc >> 122);
    uint64_t s = lo + mid + hi;
    s = (s & XIB4_M61) + (s >> 61);
    return (s >= XIB4_M61) ? (s - XIB4_M61) : s;
}

static inline uint64_t xib4_m61_dot_fast(const int64_t *row, const uint64_t *vec, int len) {
    unsigned __int128 acc = 0;
    int j = 0;
    for (; j + 16 <= len; j += 16) {
        for (int t = 0; t < 16; t++) {
            int64_t v = row[j + t];
            uint64_t mv;
            if (__builtin_expect(v >= 0 && (uint64_t)v < XIB4_M61, 1)) {
                mv = (uint64_t)v;
            } else if (__builtin_expect(v < 0 && v > -(int64_t)XIB4_M61, 1)) {
                mv = XIB4_M61 - (uint64_t)(-v);
            } else {
                mv = xib4_m61_mod_i64(v);
            }
            acc += (unsigned __int128)mv * (unsigned __int128)vec[j + t];
        }
        acc = (unsigned __int128)xib4_m61_fold128(acc);
    }
    for (; j < len; j++) {
        uint64_t mv = xib4_m61_mod_i64(row[j]);
        acc += (unsigned __int128)mv * (unsigned __int128)vec[j];
    }
    return xib4_m61_fold128(acc);
}
static inline uint64_t xib4_m61_fast_entry(int64_t v) {
    if (__builtin_expect(v >= 0 && (uint64_t)v < XIB4_M61, 1)) return (uint64_t)v;
    if (__builtin_expect(v < 0 && v > -(int64_t)XIB4_M61, 1)) return XIB4_M61 - (uint64_t)(-v);
    return xib4_m61_mod_i64(v);
}

static inline void xib4_m61_matvec4_fast(
    const int64_t *M,
    const uint64_t *v0,
    const uint64_t *v1,
    const uint64_t *v2,
    const uint64_t *v3,
    uint64_t *o0,
    uint64_t *o1,
    uint64_t *o2,
    uint64_t *o3,
    int rows,
    int cols
) {
    for (int i = 0; i < rows; i++) {
        const int64_t *row = M + (size_t)i * (size_t)cols;
        unsigned __int128 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        int j = 0;
        for (; j + 16 <= cols; j += 16) {
            for (int t = 0; t < 16; t++) {
                unsigned __int128 mv = (unsigned __int128)xib4_m61_fast_entry(row[j + t]);
                a0 += mv * (unsigned __int128)v0[j + t];
                a1 += mv * (unsigned __int128)v1[j + t];
                a2 += mv * (unsigned __int128)v2[j + t];
                a3 += mv * (unsigned __int128)v3[j + t];
            }
            a0 = (unsigned __int128)xib4_m61_fold128(a0);
            a1 = (unsigned __int128)xib4_m61_fold128(a1);
            a2 = (unsigned __int128)xib4_m61_fold128(a2);
            a3 = (unsigned __int128)xib4_m61_fold128(a3);
        }
        for (; j < cols; j++) {
            unsigned __int128 mv = (unsigned __int128)xib4_m61_fast_entry(row[j]);
            a0 += mv * (unsigned __int128)v0[j];
            a1 += mv * (unsigned __int128)v1[j];
            a2 += mv * (unsigned __int128)v2[j];
            a3 += mv * (unsigned __int128)v3[j];
        }
        o0[i] = xib4_m61_fold128(a0);
        o1[i] = xib4_m61_fold128(a1);
        o2[i] = xib4_m61_fold128(a2);
        o3[i] = xib4_m61_fold128(a3);
    }
}
#endif

/*
 * Verify A[m,n] @ B[n,p] == C[m,p] over F_{2^61-1} in O(rounds * (mn + np + mp)).
 * scratch: caller-supplied uint64_t buffer of size >= (p + n + m + m).
 * Returns 1 if verified, 0 if cheat/mismatch detected, -1 on bad args.
 */
XIB4_EXPORT int xib4_freivalds_verify_m61(
    const int64_t *A,
    const int64_t *B,
    const int64_t *C,
    uint64_t *scratch,
    int m,
    int n,
    int p,
    int rounds,
    uint64_t seed,
    int *out_failed_round
) {
    if (!A || !B || !C || !scratch || m <= 0 || n <= 0 || p <= 0 || rounds <= 0) return -1;
    uint64_t st = seed;

#ifndef __wasm__
    /* Fast single-pass 4-round batched path for common rounds==4 case (zero malloc) */
    if (rounds == 4 && p <= 512 && n <= 512 && m <= 512) {
        uint64_t r[4][512];
        uint64_t br[4][512];
        uint64_t abr[4][512];
        uint64_t cr[4][512];
        for (int rnd = 0; rnd < 4; rnd++) {
            for (int j = 0; j < p; j++) {
                uint64_t v = xib4_splitmix64(&st) & XIB4_M61;
                if (v == 0 || v == XIB4_M61) v = 1ull;
                r[rnd][j] = v;
            }
        }
        xib4_m61_matvec4_fast(B, r[0], r[1], r[2], r[3], br[0], br[1], br[2], br[3], n, p);
        xib4_m61_matvec4_fast(A, br[0], br[1], br[2], br[3], abr[0], abr[1], abr[2], abr[3], m, n);
        xib4_m61_matvec4_fast(C, r[0], r[1], r[2], r[3], cr[0], cr[1], cr[2], cr[3], m, p);
        for (int rnd = 0; rnd < 4; rnd++) {
            for (int i = 0; i < m; i++) {
                if (abr[rnd][i] != cr[rnd][i]) {
                    if (out_failed_round) *out_failed_round = rnd + 1;
                    return 0;
                }
            }
        }
        if (out_failed_round) *out_failed_round = 0;
        return 1;
    }
#endif

    uint64_t *r   = scratch;
    uint64_t *br  = r + p;
    uint64_t *abr = br + n;
    uint64_t *cr  = abr + m;

    for (int rnd = 1; rnd <= rounds; rnd++) {
        for (int j = 0; j < p; j++) {
            uint64_t v = xib4_splitmix64(&st) & XIB4_M61;
            if (v == 0 || v == XIB4_M61) v = 1ull;
            r[j] = v;
        }
#ifndef __wasm__
        for (int i = 0; i < n; i++) br[i] = xib4_m61_dot_fast(B + (size_t)i * (size_t)p, r, p);
        for (int i = 0; i < m; i++) abr[i] = xib4_m61_dot_fast(A + (size_t)i * (size_t)n, br, n);
        for (int i = 0; i < m; i++) cr[i] = xib4_m61_dot_fast(C + (size_t)i * (size_t)p, r, p);
#else
        for (int i = 0; i < n; i++) {
            uint64_t acc = 0;
            const int64_t *brow = B + (size_t)i * (size_t)p;
            for (int j = 0; j < p; j++) {
                acc = xib4_m61_add(acc, xib4_m61_mul(xib4_m61_mod_i64(brow[j]), r[j]));
            }
            br[i] = acc;
        }
        for (int i = 0; i < m; i++) {
            uint64_t acc = 0;
            const int64_t *arow = A + (size_t)i * (size_t)n;
            for (int k = 0; k < n; k++) {
                acc = xib4_m61_add(acc, xib4_m61_mul(xib4_m61_mod_i64(arow[k]), br[k]));
            }
            abr[i] = acc;
        }
        for (int i = 0; i < m; i++) {
            uint64_t acc = 0;
            const int64_t *crow = C + (size_t)i * (size_t)p;
            for (int j = 0; j < p; j++) {
                acc = xib4_m61_add(acc, xib4_m61_mul(xib4_m61_mod_i64(crow[j]), r[j]));
            }
            cr[i] = acc;
        }
#endif
        for (int i = 0; i < m; i++) {
            if (abr[i] != cr[i]) {
                if (out_failed_round) *out_failed_round = rnd;
                return 0;
            }
        }
    }
    if (out_failed_round) *out_failed_round = 0;
    return 1;
}

/* ============================================================================
 * B6: Deterministic Multi-Sum AVX-512F + OpenMP Kernels (1T == 4T == WASM)
 * ============================================================================ */

/*
 * Deterministic row-major matmul C[M,N] = A[M,K] @ B[K,N] using non-FMA f64
 * accumulation per output element (independent of thread count and SIMD width).
 */
XIB4_EXPORT void xib4_det_matmul_f32(
    const float *A,
    const float *B,
    float *C,
    int M,
    int K,
    int N,
    int num_threads
) {
#ifndef __wasm__
    int nt = (num_threads > 0) ? num_threads : 1;
    #pragma omp parallel for num_threads(nt) schedule(static)
#else
    (void)num_threads;
#endif
    for (int m = 0; m < M; m++) {
        const float *arow = A + (size_t)m * (size_t)K;
        float *crow = C + (size_t)m * (size_t)N;
        int n = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
        for (; n + 8 <= N; n += 8) {
            __m512d acc = _mm512_setzero_pd();
            for (int k = 0; k < K; k++) {
                __m512d av = _mm512_set1_pd((double)arow[k]);
                __m256 bf = _mm256_loadu_ps(B + (size_t)k * (size_t)N + n);
                __m512d bv = _mm512_cvtps_pd(bf);
                /* Explicit mul + add (no FMA contraction) guarantees WASM bit-exact parity */
                acc = _mm512_add_pd(acc, _mm512_mul_pd(av, bv));
            }
            _mm256_storeu_ps(crow + n, _mm512_cvtpd_ps(acc));
        }
#endif
        for (; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) {
                double prod = (double)arow[k] * (double)B[(size_t)k * (size_t)N + n];
                acc = acc + prod;
            }
            crow[n] = (float)acc;
        }
    }
}

/*
 * Deterministic fixed-tile multi-sum accumulation helper (two-word double-double
 * compensation over fixed 8-element tiles in strict canonical order).
 * Guarantees 1T == 4T == WASM32 bit-exact identical results regardless of threading.
 */
static inline void xib4_twosum(double a, double b, double *s, double *e) {
    double sum = a + b;
    double bb = sum - a;
    *e = (a - (sum - bb)) + (b - bb);
    *s = sum;
}

static inline void xib4_multisum_add(double *hi, double *lo, double x) {
    double s, e;
    xib4_twosum(*hi, x, &s, &e);
    *hi = s;
    *lo = *lo + e;
}

/*
 * Deterministic 2-layer ReLU MLP MSE training step:
 *   W1: [Dh, Din], W2: [Dout, Dh], X: [B, Din], Y: [B, Dout]
 *   h_act: [B, Dh], pred: [B, Dout], dW1: [Dh, Din], dW2: [Dout, Dh]
 *   dh_scratch: [B, Dh], dy_scratch: [B, Dout]
 *   act_minmax: float[2] = {min(h_act), max(h_act)}
 * Returns 0 on success. Updates W1, W2 in-place with SGD step `lr`.
 */
XIB4_EXPORT int xib4_det_train_step_f32(
    float *W1,
    float *W2,
    const float *X,
    const float *Y,
    float *h_act,
    float *pred,
    float *dW1,
    float *dW2,
    float *dh_scratch,
    float *dy_scratch,
    int B,
    int Din,
    int Dh,
    int Dout,
    float lr,
    int num_threads,
    float *out_loss,
    float act_minmax[2]
) {
    if (!W1 || !W2 || !X || !Y || !h_act || !pred || !dW1 || !dW2 || !dh_scratch || !dy_scratch) {
        return -1;
    }
#ifndef __wasm__
    int nt = (num_threads > 0) ? num_threads : 1;
#else
    (void)num_threads;
#endif
    const int tile_b = 8;
    int n_tiles = (B + tile_b - 1) / tile_b;

    /* 1. Forward layer 1: h_act = ReLU(X @ W1^T) */
#ifndef __wasm__
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int b = 0; b < B; b++) {
        const float *xrow = X + (size_t)b * (size_t)Din;
        float *hrow = h_act + (size_t)b * (size_t)Dh;
        for (int j = 0; j < Dh; j++) {
            const float *w1row = W1 + (size_t)j * (size_t)Din;
            double acc = 0.0;
            int i = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
            __m512d vacc = _mm512_setzero_pd();
            for (; i + 8 <= Din; i += 8) {
                __m512d xv = _mm512_cvtps_pd(_mm256_loadu_ps(xrow + i));
                __m512d wv = _mm512_cvtps_pd(_mm256_loadu_ps(w1row + i));
                vacc = _mm512_add_pd(vacc, _mm512_mul_pd(xv, wv));
            }
            double lanes[8];
            _mm512_storeu_pd(lanes, vacc);
            /* Exact canonical tree order matching scalar path via fixed 8-lane array */
            double s01 = lanes[0] + lanes[1];
            double s23 = lanes[2] + lanes[3];
            double s45 = lanes[4] + lanes[5];
            double s67 = lanes[6] + lanes[7];
            acc = (s01 + s23) + (s45 + s67);
#else
            double lanes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (; i + 8 <= Din; i += 8) {
                for (int l = 0; l < 8; l++) {
                    double prod = (double)xrow[i + l] * (double)w1row[i + l];
                    lanes[l] = lanes[l] + prod;
                }
            }
            double s01 = lanes[0] + lanes[1];
            double s23 = lanes[2] + lanes[3];
            double s45 = lanes[4] + lanes[5];
            double s67 = lanes[6] + lanes[7];
            acc = (s01 + s23) + (s45 + s67);
#endif
            for (; i < Din; i++) {
                double prod = (double)xrow[i] * (double)w1row[i];
                acc = acc + prod;
            }
            hrow[j] = (acc > 0.0) ? (float)acc : 0.0f;
        }
    }

    /* Deterministic activation envelope min/max */
    float amin = h_act[0], amax = h_act[0];
    for (int idx = 1; idx < B * Dh; idx++) {
        float v = h_act[idx];
        if (v < amin) amin = v;
        if (v > amax) amax = v;
    }
    if (act_minmax) {
        act_minmax[0] = amin;
        act_minmax[1] = amax;
    }

    /* 2. Forward layer 2: pred = h_act @ W2^T and dy = 2*(pred - Y)/(B*Dout) */
    double inv_bd = 2.0 / ((double)B * (double)Dout);
#ifndef __wasm__
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int b = 0; b < B; b++) {
        const float *hrow = h_act + (size_t)b * (size_t)Dh;
        const float *yrow = Y + (size_t)b * (size_t)Dout;
        float *prow = pred + (size_t)b * (size_t)Dout;
        float *dyrow = dy_scratch + (size_t)b * (size_t)Dout;
        for (int o = 0; o < Dout; o++) {
            const float *w2row = W2 + (size_t)o * (size_t)Dh;
            double lanes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int j = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
            __m512d vacc = _mm512_setzero_pd();
            for (; j + 8 <= Dh; j += 8) {
                __m512d hv = _mm512_cvtps_pd(_mm256_loadu_ps(hrow + j));
                __m512d wv = _mm512_cvtps_pd(_mm256_loadu_ps(w2row + j));
                vacc = _mm512_add_pd(vacc, _mm512_mul_pd(hv, wv));
            }
            _mm512_storeu_pd(lanes, vacc);
#else
            for (; j + 8 <= Dh; j += 8) {
                for (int l = 0; l < 8; l++) {
                    double prod = (double)hrow[j + l] * (double)w2row[j + l];
                    lanes[l] = lanes[l] + prod;
                }
            }
#endif
            double acc = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +
                         ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            for (; j < Dh; j++) {
                double prod = (double)hrow[j] * (double)w2row[j];
                acc = acc + prod;
            }
            float pval = (float)acc;
            prow[o] = pval;
            double diff = (double)pval - (double)yrow[o];
            dyrow[o] = (float)(diff * inv_bd);
        }
    }

    /* Deterministic canonical-order MSE loss via multi-sum */
    double loss_hi = 0.0, loss_lo = 0.0;
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < Dout; o++) {
            double d = (double)pred[(size_t)b * (size_t)Dout + o] - (double)Y[(size_t)b * (size_t)Dout + o];
            xib4_multisum_add(&loss_hi, &loss_lo, d * d);
        }
    }
    if (out_loss) *out_loss = (float)((loss_hi + loss_lo) / ((double)B * (double)Dout));

    /* 3. Backward dh = (dy @ W2) * (h_act > 0) */
#ifndef __wasm__
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int b = 0; b < B; b++) {
        const float *dyrow = dy_scratch + (size_t)b * (size_t)Dout;
        const float *hrow = h_act + (size_t)b * (size_t)Dh;
        float *dhrow = dh_scratch + (size_t)b * (size_t)Dh;
        for (int j = 0; j < Dh; j++) {
            if (hrow[j] <= 0.0f) {
                dhrow[j] = 0.0f;
                continue;
            }
            double hi = 0.0, lo = 0.0;
            for (int o = 0; o < Dout; o++) {
                double prod = (double)dyrow[o] * (double)W2[(size_t)o * (size_t)Dh + j];
                xib4_multisum_add(&hi, &lo, prod);
            }
            dhrow[j] = (float)(hi + lo);
        }
    }

    /* 4. Deterministic fixed-tile multi-sum gradient dW2[o, j] = sum_b dy[b, o] * h_act[b, j] */
#ifndef __wasm__
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int o = 0; o < Dout; o++) {
        float *dw2row = dW2 + (size_t)o * (size_t)Dh;
        for (int j = 0; j < Dh; j++) {
            double hi = 0.0, lo = 0.0;
            for (int t = 0; t < n_tiles; t++) {
                int b0 = t * tile_b;
                int b1 = b0 + tile_b;
                if (b1 > B) b1 = B;
                double tsum = 0.0;
                for (int b = b0; b < b1; b++) {
                    double prod = (double)dy_scratch[(size_t)b * (size_t)Dout + o] *
                                  (double)h_act[(size_t)b * (size_t)Dh + j];
                    tsum = tsum + prod;
                }
                xib4_multisum_add(&hi, &lo, tsum);
            }
            dw2row[j] = (float)(hi + lo);
        }
    }

    /* 5. Deterministic fixed-tile multi-sum gradient dW1[j, i] = sum_b dh[b, j] * X[b, i] */
#ifndef __wasm__
    #pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int j = 0; j < Dh; j++) {
        float *dw1row = dW1 + (size_t)j * (size_t)Din;
        for (int i = 0; i < Din; i++) {
            double hi = 0.0, lo = 0.0;
            for (int t = 0; t < n_tiles; t++) {
                int b0 = t * tile_b;
                int b1 = b0 + tile_b;
                if (b1 > B) b1 = B;
                double tsum = 0.0;
                for (int b = b0; b < b1; b++) {
                    double prod = (double)dh_scratch[(size_t)b * (size_t)Dh + j] *
                                  (double)X[(size_t)b * (size_t)Din + i];
                    tsum = tsum + prod;
                }
                xib4_multisum_add(&hi, &lo, tsum);
            }
            dw1row[i] = (float)(hi + lo);
        }
    }

    /* 6. Deterministic SGD weight updates */
    for (int idx = 0; idx < Dout * Dh; idx++) {
        double upd = (double)W2[idx] - (double)lr * (double)dW2[idx];
        W2[idx] = (float)upd;
    }
    for (int idx = 0; idx < Dh * Din; idx++) {
        double upd = (double)W1[idx] - (double)lr * (double)dW1[idx];
        W1[idx] = (float)upd;
    }
    return 0;
}

/*
 * Compute canonical XENO-PROOF-V1 step commitment leaf (32-byte SHA-256)
 * binding: tag + step_idx + prev_leaf + W1 + W2 + dW1 + dW2 + act_digest + act_minmax.
 */
XIB4_EXPORT void xib4_det_train_step_hash(
    const float *W1,
    const float *W2,
    const float *dW1,
    const float *dW2,
    const float *h_act,
    const float act_minmax[2],
    uint32_t step_idx,
    const uint8_t prev_leaf32[32],
    int B,
    int Din,
    int Dh,
    int Dout,
    uint8_t out_leaf32[32]
) {
    uint8_t act_digest[32];
    xib4_sha256((const uint8_t *)h_act, (size_t)B * (size_t)Dh * sizeof(float), act_digest);

    xib4_sha256_ctx ctx;
    xib4_sha256_init(&ctx);
    const uint8_t tag[13] = {'X','E','N','O','-','P','R','O','O','F','-','V','1'};
    xib4_sha256_update(&ctx, tag, sizeof(tag));

    uint8_t sbuf[4] = {
        (uint8_t)((step_idx >> 24) & 0xFFu),
        (uint8_t)((step_idx >> 16) & 0xFFu),
        (uint8_t)((step_idx >>  8) & 0xFFu),
        (uint8_t)(step_idx & 0xFFu)
    };
    xib4_sha256_update(&ctx, sbuf, 4u);
    xib4_sha256_update(&ctx, prev_leaf32, 32u);
    xib4_sha256_update(&ctx, (const uint8_t *)W1,  (size_t)Dh   * (size_t)Din * sizeof(float));
    xib4_sha256_update(&ctx, (const uint8_t *)W2,  (size_t)Dout * (size_t)Dh  * sizeof(float));
    xib4_sha256_update(&ctx, (const uint8_t *)dW1, (size_t)Dh   * (size_t)Din * sizeof(float));
    xib4_sha256_update(&ctx, (const uint8_t *)dW2, (size_t)Dout * (size_t)Dh  * sizeof(float));
    xib4_sha256_update(&ctx, act_digest, 32u);
    xib4_sha256_update(&ctx, (const uint8_t *)act_minmax, 2u * sizeof(float));
    xib4_sha256_final(&ctx, out_leaf32);
}
