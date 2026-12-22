/* xib4_fused_quant.c — XIB-v4 B1 (Fused In-Register XBT1-AVX512 GEMV) and
 * B5 (Direct AVX-512F Hadamard-128 + TCQ8 Trellis GEMV).
 *
 * Dual-mode compilation:
 *   1. Native x86-64 (AVX-512F/DQ/BW/VL + FMA + SSE4.2 + OpenMP):
 *      gcc -O3 -mavx512f -mavx512dq -mavx512bw -mavx512vl -mfma -msse4.2 \
 *          -fopenmp -shared -fPIC -o native/libxib4_fused_quant.so \
 *          native/xib4_fused_quant.c -lm
 *   2. Zero-import freestanding WASM32:
 *      clang --target=wasm32 -O3 -msimd128 -ffreestanding -fno-builtin \
 *            -nostdlib -Wl,--no-entry -Wl,--export-all -Wl,--export-memory \
 *            -Wl,--initial-memory=4194304 -I native/stubs \
 *            -o native/xib4_fused_quant.wasm native/xib4_fused_quant.c
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#  define XIB4_EXPORT __attribute__((visibility("default")))
#  define XIB4_ALIGN16 __attribute__((aligned(16)))
#  define XIB4_ALIGN64 __attribute__((aligned(64)))
#  define XIB4_RESTRICT
#  define XIB4_USE_AVX512 0
#  define XIB4_USE_SSE42 0

extern unsigned char __heap_base;
XIB4_EXPORT uint32_t xib4_fq_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}

void *memset(void *dst, int c, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    unsigned char v = (unsigned char)c;
    for (size_t i = 0; i < n; i++) p[i] = v;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
    }
    return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

static inline float x_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float g = x;
    /* Fast IEEE-754 bit-level initial guess + 3 Newton-Raphson steps */
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    u = 0x1FBD1DF5u + (u >> 1);
    __builtin_memcpy(&g, &u, 4);
    g = 0.5f * (g + x / g);
    g = 0.5f * (g + x / g);
    g = 0.5f * (g + x / g);
    return g;
}

#else
#  include <immintrin.h>
#  include <omp.h>
#  include <string.h>
#  define XIB4_EXPORT __attribute__((visibility("default")))
#  define XIB4_ALIGN16 __attribute__((aligned(16)))
#  define XIB4_ALIGN64 __attribute__((aligned(64)))
#  define XIB4_RESTRICT __restrict__
#  if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#    define XIB4_USE_AVX512 1
#  else
#    define XIB4_USE_AVX512 0
#  endif
#  if defined(__SSE4_2__)
#    define XIB4_USE_SSE42 1
#  else
#    define XIB4_USE_SSE42 0
#  endif

static inline float x_fabsf(float x) {
    return __builtin_fabsf(x);
}

static inline float x_sqrtf(float x) {
    return x > 0.0f ? __builtin_sqrtf(x) : 0.0f;
}
#endif

XIB4_EXPORT int32_t xib4_fq_zero_imports_ok(void) {
    return 1;
}

XIB4_EXPORT int32_t xib4_fq_has_avx512(void) {
    return XIB4_USE_AVX512;
}

/* =========================================================================
 * Common helpers (zero libm, identical native & WASM)
 * ========================================================================= */

static inline float x_f32_from_u32(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, 4);
    return x;
}

static inline uint32_t x_u32_from_f32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    return u;
}

static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = x_u32_from_f32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    return x_f32_from_u32(((uint32_t)b) << 16);
}

static inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

XIB4_EXPORT void f32_to_bf16_buf(const float *in_f32, uint16_t *out_bf16, size_t count) {
    if (!in_f32 || !out_bf16) return;
    for (size_t i = 0; i < count; i++) {
        out_bf16[i] = f32_to_bf16_rn(in_f32[i]);
    }
}

XIB4_EXPORT void bf16_to_f32_buf(const uint16_t *in_bf16, float *out_f32, size_t count) {
    if (!in_bf16 || !out_f32) return;
    for (size_t i = 0; i < count; i++) {
        out_f32[i] = bf16_to_f32(in_bf16[i]);
    }
}

/* Castagnoli CRC-32C (poly 0x82F63B78 reflected), matching xeno-osfs & XBT1. */
#if !(XIB4_USE_SSE42 && defined(__x86_64__))
static int g_crc_ready = 0;
static uint32_t g_crc_tab[256];

static void init_crc32c_tab(void) {
    if (g_crc_ready) return;
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
        g_crc_tab[i] = c;
    }
    g_crc_ready = 1;
}
#endif

XIB4_EXPORT uint32_t xbt1_crc32c(uint32_t crc, const uint8_t *buf, size_t len) {
    if (!buf && len > 0) return crc;
#if XIB4_USE_SSE42 && defined(__x86_64__)
    uint64_t c = (uint64_t)(~crc);
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t v;
        __builtin_memcpy(&v, buf + i, 8);
        c = _mm_crc32_u64(c, v);
        i += 8u;
    }
    uint32_t c32 = (uint32_t)c;
    while (i < len) {
        c32 = _mm_crc32_u8(c32, buf[i]);
        i++;
    }
    return ~c32;
#else
    init_crc32c_tab();
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; i++) {
        c = g_crc_tab[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
#endif
}

/* =========================================================================
 * B1: Lossless XBT1 BF16 Codec + Fused In-Register AVX-512F GEMV (0 B RAM)
 *
 * Exact wire compatibility with xeno_arch_native.c:
 *   Header (36 B):
 *     [0..3]   "XBT1"
 *     [4..7]   count (uint32_t BF16 elements)
 *     [8..11]  n_exc (uint32_t exception count)
 *     [12..15] raw_crc32c (CRC32C over original count*2 bytes)
 *     [16..31] lut16[16] (top-15 exponents; slot 15 = escape marker 0)
 *     [32..35] reserved (0)
 *   Body:
 *     sm_plane[count]              (sign bit 7 | 7-bit mantissa)
 *     nibbles[(count + 1) / 2]     (4-bit index into lut16: even=lo, odd=hi)
 *     exc[n_exc]                   (uint32_t idx + uint8_t exp_val, 5 B each)
 * ========================================================================= */

#define XBT1_HDR_BYTES 36u

XIB4_EXPORT size_t xbt1_pack_bf16(
    const uint16_t *in_bf16,
    size_t count,
    uint8_t *out,
    size_t out_cap
) {
    if (!in_bf16 || !out) return 0u;
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < count; i++) {
        uint8_t exp = (uint8_t)((in_bf16[i] >> 7) & 0xFFu);
        hist[exp]++;
    }

    uint8_t lut[16];
    uint8_t rev[256];
    memset(lut, 0, sizeof(lut));
    memset(rev, 15, sizeof(rev));
    for (int slot = 0; slot < 15; slot++) {
        uint32_t best_c = 0u;
        int best_e = -1;
        for (int e = 0; e < 256; e++) {
            if (rev[e] == 15u && hist[e] > best_c) {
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
        if (rev[exp] == 15u) n_exc++;
    }

    size_t nib_bytes = (count + 1u) / 2u;
    size_t total = XBT1_HDR_BYTES + count + nib_bytes + n_exc * 5u;
    if (total > out_cap) return 0u;

    out[0] = 'X'; out[1] = 'B'; out[2] = 'T'; out[3] = '1';
    write_u32_le(out + 4, (uint32_t)count);
    write_u32_le(out + 8, (uint32_t)n_exc);
    write_u32_le(out + 12, xbt1_crc32c(0u, (const uint8_t *)in_bf16, count * 2u));
    memcpy(out + 16, lut, 16u);
    write_u32_le(out + 32, 0u);

    uint8_t *sm = out + XBT1_HDR_BYTES;
    uint8_t *nib = sm + count;
    uint8_t *exc = nib + nib_bytes;

    size_t epos = 0u;
    size_t pairs = count >> 1;
    for (size_t p = 0; p < pairs; p++) {
        size_t i0 = p << 1;
        uint16_t w0 = in_bf16[i0];
        uint16_t w1 = in_bf16[i0 + 1u];
        uint8_t e0 = (uint8_t)((w0 >> 7) & 0xFFu);
        uint8_t e1 = (uint8_t)((w1 >> 7) & 0xFFu);
        uint8_t s0 = rev[e0];
        uint8_t s1 = rev[e1];
        sm[i0]      = (uint8_t)(((w0 >> 8) & 0x80u) | (w0 & 0x7Fu));
        sm[i0 + 1u] = (uint8_t)(((w1 >> 8) & 0x80u) | (w1 & 0x7Fu));
        nib[p]      = (uint8_t)((s0 & 0x0Fu) | ((s1 & 0x0Fu) << 4));
        if (s0 == 15u) {
            write_u32_le(exc + epos * 5u, (uint32_t)i0);
            exc[epos * 5u + 4u] = e0;
            epos++;
        }
        if (s1 == 15u) {
            write_u32_le(exc + epos * 5u, (uint32_t)(i0 + 1u));
            exc[epos * 5u + 4u] = e1;
            epos++;
        }
    }
    if (count & 1u) {
        size_t i = count - 1u;
        uint16_t w = in_bf16[i];
        uint8_t e = (uint8_t)((w >> 7) & 0xFFu);
        uint8_t s = rev[e];
        sm[i] = (uint8_t)(((w >> 8) & 0x80u) | (w & 0x7Fu));
        nib[pairs] = (uint8_t)(s & 0x0Fu);
        if (s == 15u) {
            write_u32_le(exc + epos * 5u, (uint32_t)i);
            exc[epos * 5u + 4u] = e;
        }
    }
    return total;
}

XIB4_EXPORT int32_t xbt1_unpack_bf16(
    const uint8_t *in,
    size_t in_len,
    uint16_t *out_bf16,
    size_t out_count
) {
    if (!in || !out_bf16 || in_len < XBT1_HDR_BYTES) return -1;
    if (in[0] != 'X' || in[1] != 'B' || in[2] != 'T' || in[3] != '1') return -2;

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
        out_bf16[i] = (uint16_t)(((uint16_t)(s & 0x80u) << 8) | ((uint16_t)exp << 7) | (uint16_t)(s & 0x7Fu));
    }
    for (size_t k = 0; k < (size_t)n_exc; k++) {
        uint32_t idx = read_u32_le(exc + k * 5u);
        uint8_t exp = exc[k * 5u + 4u];
        if (idx >= count) return -5;
        uint8_t s = sm[idx];
        out_bf16[idx] = (uint16_t)(((uint16_t)(s & 0x80u) << 8) | ((uint16_t)exp << 7) | (uint16_t)(s & 0x7Fu));
    }

    uint32_t got_crc = xbt1_crc32c(0u, (const uint8_t *)out_bf16, (size_t)count * 2u);
    return (got_crc == raw_crc) ? 0 : -6;
}

/* Fast unpack directly to FP32 scratch buffer (for Baseline B: Unpack-then-GEMV). */
XIB4_EXPORT int32_t xbt1_unpack_f32(
    const uint8_t *in,
    size_t in_len,
    float *out_f32,
    size_t out_count
) {
    if (!in || !out_f32 || in_len < XBT1_HDR_BYTES) return -1;
    if (in[0] != 'X' || in[1] != 'B' || in[2] != 'T' || in[3] != '1') return -2;

    uint32_t count = read_u32_le(in + 4);
    uint32_t n_exc = read_u32_le(in + 8);
    const uint8_t *lut = in + 16;

    if ((size_t)count != out_count) return -3;
    size_t nib_bytes = ((size_t)count + 1u) / 2u;
    size_t expected_len = XBT1_HDR_BYTES + (size_t)count + nib_bytes + (size_t)n_exc * 5u;
    if (in_len != expected_len) return -4;

    const uint8_t *sm = in + XBT1_HDR_BYTES;
    const uint8_t *nib = sm + count;
    const uint8_t *exc = nib + nib_bytes;

#if XIB4_USE_AVX512
    const __m128i lut_xmm = _mm_loadu_si128((const __m128i *)lut);
    const __m128i m_0f = _mm_set1_epi8(0x0F);
    const __m512i m_7f = _mm512_set1_epi32(0x7F);
    const __m512i m_80 = _mm512_set1_epi32(0x80);
    size_t vec_end = (size_t)count & ~(size_t)15u;

    #pragma omp parallel for schedule(static) if((size_t)count >= 262144u)
    for (size_t i = 0; i < vec_end; i += 16u) {
        __m128i sm16 = _mm_loadu_si128((const __m128i *)(sm + i));
        __m128i nb8 = _mm_loadl_epi64((const __m128i *)(nib + (i >> 1)));
        __m128i lo = _mm_and_si128(nb8, m_0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(nb8, 4), m_0f);
        __m128i slots = _mm_unpacklo_epi8(lo, hi);
        __m128i exps = _mm_shuffle_epi8(lut_xmm, slots);

        __m512i sm32 = _mm512_cvtepu8_epi32(sm16);
        __m512i e32  = _mm512_cvtepu8_epi32(exps);
        __m512i w32  = _mm512_ternarylogic_epi32(
            _mm512_slli_epi32(_mm512_and_si512(sm32, m_7f), 16),
            _mm512_slli_epi32(e32, 23),
            _mm512_slli_epi32(_mm512_and_si512(sm32, m_80), 24),
            0xFE
        );
        _mm512_storeu_ps(out_f32 + i, _mm512_castsi512_ps(w32));
    }
    for (size_t i = vec_end; i < (size_t)count; i++) {
        uint8_t s = sm[i];
        uint8_t slot = ((i & 1u) == 0u) ? (nib[i >> 1] & 0x0Fu) : ((nib[i >> 1] >> 4) & 0x0Fu);
        uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                       (((uint32_t)lut[slot]) << 23) |
                       (((uint32_t)(s & 0x7Fu)) << 16);
        out_f32[i] = x_f32_from_u32(w32);
    }
#else
    for (size_t i = 0; i < (size_t)count; i++) {
        uint8_t s = sm[i];
        uint8_t slot = ((i & 1u) == 0u) ? (nib[i >> 1] & 0x0Fu) : ((nib[i >> 1] >> 4) & 0x0Fu);
        uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                       (((uint32_t)lut[slot]) << 23) |
                       (((uint32_t)(s & 0x7Fu)) << 16);
        out_f32[i] = x_f32_from_u32(w32);
    }
#endif

    for (size_t k = 0; k < (size_t)n_exc; k++) {
        uint32_t idx = read_u32_le(exc + k * 5u);
        uint8_t exp = exc[k * 5u + 4u];
        if (idx >= count) return -5;
        uint8_t s = sm[idx];
        uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                       (((uint32_t)exp) << 23) |
                       (((uint32_t)(s & 0x7Fu)) << 16);
        out_f32[idx] = x_f32_from_u32(w32);
    }
    return 0;
}

/* Baseline A: Raw FP32 GEMV (4-row register-tiled AVX-512F + OpenMP). */
XIB4_EXPORT void fp32_gemv_avx512_f32(
    float * XIB4_RESTRICT out,
    const float * XIB4_RESTRICT w,
    const float * XIB4_RESTRICT x,
    int rows,
    int cols
) {
    if (!out || !w || !x || rows <= 0 || cols <= 0) return;
#if XIB4_USE_AVX512
    int rb_count = rows >> 2;
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= 262144u)
    for (int rb = 0; rb < rb_count; rb++) {
        int r = rb << 2;
        const float *w0 = w + (size_t)(r + 0) * (size_t)cols;
        const float *w1 = w + (size_t)(r + 1) * (size_t)cols;
        const float *w2 = w + (size_t)(r + 2) * (size_t)cols;
        const float *w3 = w + (size_t)(r + 3) * (size_t)cols;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        int c = 0;
        for (; c + 15 < cols; c += 16) {
            __m512 xv = _mm512_loadu_ps(x + c);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + c), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; c < cols; c++) {
            float xv = x[c];
            s0 += w0[c] * xv;
            s1 += w1[c] * xv;
            s2 += w2[c] * xv;
            s3 += w3[c] * xv;
        }
        out[r + 0] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
    }
    for (int r = rb_count << 2; r < rows; r++) {
        const float *wr = w + (size_t)r * (size_t)cols;
        __m512 a0 = _mm512_setzero_ps();
        int c = 0;
        for (; c + 15 < cols; c += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + c), _mm512_loadu_ps(x + c), a0);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        for (; c < cols; c++) s0 += wr[c] * x[c];
        out[r] = s0;
    }
#else
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) acc += wr[c] * x[c];
        out[r] = acc;
    }
#endif
}

/* Baseline B: Unpack XBT1 tile into caller-provided FP32 scratch buffer, then GEMV. */
XIB4_EXPORT int32_t xbt1_unpack_then_gemv_f32(
    float * XIB4_RESTRICT out,
    const uint8_t * XIB4_RESTRICT tile,
    size_t tile_len,
    const float * XIB4_RESTRICT x,
    float * XIB4_RESTRICT scratch_w,
    int rows,
    int cols
) {
    if (!out || !tile || !x || !scratch_w || rows <= 0 || cols <= 0) return -1;
    size_t count = (size_t)rows * (size_t)cols;
    int32_t rc = xbt1_unpack_f32(tile, tile_len, scratch_w, count);
    if (rc != 0) return rc;
    fp32_gemv_avx512_f32(out, scratch_w, x, rows, cols);
    return 0;
}

static inline uint32_t xbt1_exc_lower_bound(const uint8_t *exc, uint32_t n_exc, uint32_t target_idx) {
    uint32_t lo = 0u, hi = n_exc;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t idx = read_u32_le(exc + (size_t)mid * 5u);
        if (idx < target_idx) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static inline int xbt1_exc_is_sorted(const uint8_t *exc, uint32_t n_exc, uint32_t count) {
    if (n_exc == 0u) return 1;
    uint32_t prev = read_u32_le(exc);
    if (prev >= count) return 0;
    for (uint32_t i = 1u; i < n_exc; i++) {
        uint32_t cur = read_u32_le(exc + (size_t)i * 5u);
        if (cur >= count || cur <= prev) return 0;
        prev = cur;
    }
    return 1;
}

/* Scalar reference fused XBT1 GEMV (0 B scratch RAM, identical math in WASM). */
XIB4_EXPORT int32_t xbt1_fused_gemv_scalar_f32(
    float * XIB4_RESTRICT out,
    const uint8_t * XIB4_RESTRICT tile,
    size_t tile_len,
    const float * XIB4_RESTRICT x,
    int rows,
    int cols
) {
    if (!out || !tile || !x || rows <= 0 || cols <= 0) return -1;
    if (tile_len < XBT1_HDR_BYTES) return -1;
    if (tile[0] != 'X' || tile[1] != 'B' || tile[2] != 'T' || tile[3] != '1') return -2;

    uint32_t count = read_u32_le(tile + 4);
    uint32_t n_exc = read_u32_le(tile + 8);
    const uint8_t *lut = tile + 16;

    size_t expected_count = (size_t)rows * (size_t)cols;
    if ((size_t)count != expected_count) return -3;
    size_t nib_bytes = ((size_t)count + 1u) / 2u;
    size_t expected_len = XBT1_HDR_BYTES + (size_t)count + nib_bytes + (size_t)n_exc * 5u;
    if (tile_len != expected_len) return -4;

    const uint8_t *sm = tile + XBT1_HDR_BYTES;
    const uint8_t *nib = sm + count;
    const uint8_t *exc = nib + nib_bytes;

    int sorted = xbt1_exc_is_sorted(exc, n_exc, count);

    for (int r = 0; r < rows; r++) {
        size_t row_base = (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) {
            size_t idx = row_base + (size_t)c;
            uint8_t slot = ((idx & 1u) == 0u) ? (nib[idx >> 1] & 0x0Fu) : ((nib[idx >> 1] >> 4) & 0x0Fu);
            if (slot != 15u) {
                uint8_t s = sm[idx];
                uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                               (((uint32_t)lut[slot]) << 23) |
                               (((uint32_t)(s & 0x7Fu)) << 16);
                acc += x_f32_from_u32(w32) * x[c];
            }
        }
        if (n_exc > 0u) {
            if (sorted) {
                uint32_t e_lo = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)row_base);
                uint32_t e_hi = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)(row_base + (size_t)cols));
                for (uint32_t e = e_lo; e < e_hi; e++) {
                    uint32_t idx = read_u32_le(exc + (size_t)e * 5u);
                    uint8_t exp_v = exc[(size_t)e * 5u + 4u];
                    uint8_t s = sm[idx];
                    uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                                   (((uint32_t)exp_v) << 23) |
                                   (((uint32_t)(s & 0x7Fu)) << 16);
                    acc += x_f32_from_u32(w32) * x[idx - (uint32_t)row_base];
                }
            } else {
                for (uint32_t e = 0u; e < n_exc; e++) {
                    uint32_t idx = read_u32_le(exc + (size_t)e * 5u);
                    if (idx >= count) return -5;
                    if (idx >= (uint32_t)row_base && idx < (uint32_t)(row_base + (size_t)cols)) {
                        uint8_t exp_v = exc[(size_t)e * 5u + 4u];
                        uint8_t s = sm[idx];
                        uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                                       (((uint32_t)exp_v) << 23) |
                                       (((uint32_t)(s & 0x7Fu)) << 16);
                        acc += x_f32_from_u32(w32) * x[idx - (uint32_t)row_base];
                    }
                }
            }
        }
        out[r] = acc;
    }
    return 0;
}

#if XIB4_USE_AVX512
/* Port-5-balanced fused decode of 16 packed XBT1 weights directly into __m512:
 *   - VPSRLVD unpacks 16 4-bit exponent slots from 2x uint32 nibble loads (Port 0/1)
 *   - VPERMD looks up pre-shifted (lut[slot] << 23) from 1 zmm register
 *   - VPTERNLOGD (0xFE) fuses (sign | exp | mant) in 1 instruction (0 B RAM!) */
static inline __m512 xbt1_decode16_vperm_noexc(
    const uint8_t *sm_p,
    const uint8_t *nb_p,
    __m512i e_lut,
    __m512i v_sh32,
    __m512i v_0f,
    __m512i m_7f,
    __m512i m_80
) {
    uint32_t nlo, nhi;
    __builtin_memcpy(&nlo, nb_p, 4);
    __builtin_memcpy(&nhi, nb_p + 4, 4);
    __m512i nw   = _mm512_mask_set1_epi32(_mm512_set1_epi32((int32_t)nlo), 0xFF00, (int32_t)nhi);
    __m512i sl   = _mm512_and_si512(_mm512_srlv_epi32(nw, v_sh32), v_0f);
    __m512i e32  = _mm512_permutexvar_epi32(sl, e_lut);
    __m512i sm32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)sm_p));
    __m512i w32  = _mm512_ternarylogic_epi32(
        _mm512_slli_epi32(_mm512_and_si512(sm32, m_7f), 16),
        e32,
        _mm512_slli_epi32(_mm512_and_si512(sm32, m_80), 24),
        0xFE
    );
    return _mm512_castsi512_ps(w32);
}

/* Exception-safe variant: masks slot == 15 lanes to 0.0f so Inf/NaN/subnormal
 * exceptions never poison the vector accumulator. */
static inline __m512 xbt1_decode16_vperm_exc(
    const uint8_t *sm_p,
    const uint8_t *nb_p,
    __m512i e_lut,
    __m512i v_sh32,
    __m512i v_0f,
    __m512i m_7f,
    __m512i m_80
) {
    uint32_t nlo, nhi;
    __builtin_memcpy(&nlo, nb_p, 4);
    __builtin_memcpy(&nhi, nb_p + 4, 4);
    __m512i nw   = _mm512_mask_set1_epi32(_mm512_set1_epi32((int32_t)nlo), 0xFF00, (int32_t)nhi);
    __m512i sl   = _mm512_and_si512(_mm512_srlv_epi32(nw, v_sh32), v_0f);
    __mmask16 ok = (__mmask16)(~_mm512_cmpeq_epi32_mask(sl, v_0f));
    __m512i e32  = _mm512_permutexvar_epi32(sl, e_lut);
    __m512i sm32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)sm_p));
    __m512i w32  = _mm512_ternarylogic_epi32(
        _mm512_slli_epi32(_mm512_and_si512(sm32, m_7f), 16),
        e32,
        _mm512_slli_epi32(_mm512_and_si512(sm32, m_80), 24),
        0xFE
    );
    w32 = _mm512_maskz_mov_epi32(ok, w32);
    return _mm512_castsi512_ps(w32);
}

static inline float xbt1_add_row_exc(
    float acc,
    const uint8_t *sm,
    const uint8_t *exc,
    uint32_t e_lo,
    uint32_t e_hi,
    uint32_t row_base,
    const float *x
) {
    for (uint32_t e = e_lo; e < e_hi; e++) {
        uint32_t idx = read_u32_le(exc + (size_t)e * 5u);
        uint8_t exp_v = exc[(size_t)e * 5u + 4u];
        uint8_t s = sm[idx];
        uint32_t w32 = (((uint32_t)(s & 0x80u)) << 24) |
                       (((uint32_t)exp_v) << 23) |
                       (((uint32_t)(s & 0x7Fu)) << 16);
        acc += x_f32_from_u32(w32) * x[idx - row_base];
    }
    return acc;
}
#endif

/* B1 Champion: Fused In-Register XBT1-AVX512 GEMV (0 B unpacked weight RAM!). */
XIB4_EXPORT int32_t xbt1_fused_gemv_f32(
    float * XIB4_RESTRICT out,
    const uint8_t * XIB4_RESTRICT tile,
    size_t tile_len,
    const float * XIB4_RESTRICT x,
    int rows,
    int cols
) {
#if XIB4_USE_AVX512
    if (!out || !tile || !x || rows <= 0 || cols <= 0) return -1;
    if (tile_len < XBT1_HDR_BYTES) return -1;
    if (tile[0] != 'X' || tile[1] != 'B' || tile[2] != 'T' || tile[3] != '1') return -2;

    uint32_t count = read_u32_le(tile + 4);
    uint32_t n_exc = read_u32_le(tile + 8);
    const uint8_t *lut = tile + 16;

    size_t expected_count = (size_t)rows * (size_t)cols;
    if ((size_t)count != expected_count) return -3;
    size_t nib_bytes = ((size_t)count + 1u) / 2u;
    size_t expected_len = XBT1_HDR_BYTES + (size_t)count + nib_bytes + (size_t)n_exc * 5u;
    if (tile_len != expected_len) return -4;

    const uint8_t *sm  = tile + XBT1_HDR_BYTES;
    const uint8_t *nib = sm + count;
    const uint8_t *exc = nib + nib_bytes;

    /* Fast path requires even cols for aligned nibble pointers per row & sorted exc */
    if ((cols & 1) != 0 || (n_exc > 0u && !xbt1_exc_is_sorted(exc, n_exc, count))) {
        return xbt1_fused_gemv_scalar_f32(out, tile, tile_len, x, rows, cols);
    }

    const __m512i e_lut = _mm512_setr_epi32(
        (int32_t)((uint32_t)lut[ 0] << 23), (int32_t)((uint32_t)lut[ 1] << 23),
        (int32_t)((uint32_t)lut[ 2] << 23), (int32_t)((uint32_t)lut[ 3] << 23),
        (int32_t)((uint32_t)lut[ 4] << 23), (int32_t)((uint32_t)lut[ 5] << 23),
        (int32_t)((uint32_t)lut[ 6] << 23), (int32_t)((uint32_t)lut[ 7] << 23),
        (int32_t)((uint32_t)lut[ 8] << 23), (int32_t)((uint32_t)lut[ 9] << 23),
        (int32_t)((uint32_t)lut[10] << 23), (int32_t)((uint32_t)lut[11] << 23),
        (int32_t)((uint32_t)lut[12] << 23), (int32_t)((uint32_t)lut[13] << 23),
        (int32_t)((uint32_t)lut[14] << 23), 0
    );
    const __m512i v_sh32 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28,
        0, 4, 8, 12, 16, 20, 24, 28
    );
    const __m512i v_0f = _mm512_set1_epi32(0x0F);
    const __m512i m_7f = _mm512_set1_epi32(0x7F);
    const __m512i m_80 = _mm512_set1_epi32(0x80);

    int rb_count = rows >> 2;
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= 262144u)
    for (int rb = 0; rb < rb_count; rb++) {
        int r = rb << 2;
        size_t b0 = (size_t)(r + 0) * (size_t)cols;
        size_t b1 = (size_t)(r + 1) * (size_t)cols;
        size_t b2 = (size_t)(r + 2) * (size_t)cols;
        size_t b3 = (size_t)(r + 3) * (size_t)cols;

        const uint8_t *sm0 = sm + b0, *nb0 = nib + (b0 >> 1);
        const uint8_t *sm1 = sm + b1, *nb1 = nib + (b1 >> 1);
        const uint8_t *sm2 = sm + b2, *nb2 = nib + (b2 >> 1);
        const uint8_t *sm3 = sm + b3, *nb3 = nib + (b3 >> 1);

        uint32_t e0 = 0u, e4 = 0u;
        if (n_exc > 0u) {
            e0 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)b0);
            e4 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)(b3 + (size_t)cols));
        }

        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        int c = 0;
        if (__builtin_expect(e0 == e4, 1)) {
            for (; c + 15 < cols; c += 16) {
                __m512 xv = _mm512_loadu_ps(x + c);
                int ch = c >> 1;
                a0 = _mm512_fmadd_ps(xbt1_decode16_vperm_noexc(sm0 + c, nb0 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a0);
                a1 = _mm512_fmadd_ps(xbt1_decode16_vperm_noexc(sm1 + c, nb1 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a1);
                a2 = _mm512_fmadd_ps(xbt1_decode16_vperm_noexc(sm2 + c, nb2 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a2);
                a3 = _mm512_fmadd_ps(xbt1_decode16_vperm_noexc(sm3 + c, nb3 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a3);
            }
        } else {
            for (; c + 15 < cols; c += 16) {
                __m512 xv = _mm512_loadu_ps(x + c);
                int ch = c >> 1;
                a0 = _mm512_fmadd_ps(xbt1_decode16_vperm_exc(sm0 + c, nb0 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a0);
                a1 = _mm512_fmadd_ps(xbt1_decode16_vperm_exc(sm1 + c, nb1 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a1);
                a2 = _mm512_fmadd_ps(xbt1_decode16_vperm_exc(sm2 + c, nb2 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a2);
                a3 = _mm512_fmadd_ps(xbt1_decode16_vperm_exc(sm3 + c, nb3 + ch, e_lut, v_sh32, v_0f, m_7f, m_80), xv, a3);
            }
        }

        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);

        for (; c < cols; c++) {
            float xv = x[c];
            size_t i0 = b0 + (size_t)c; uint8_t sl0 = ((i0 & 1u) == 0u) ? (nib[i0 >> 1] & 0x0Fu) : ((nib[i0 >> 1] >> 4) & 0x0Fu);
            if (sl0 != 15u) { uint8_t t = sm[i0]; s0 += x_f32_from_u32((((uint32_t)(t & 0x80u)) << 24) | (((uint32_t)lut[sl0]) << 23) | (((uint32_t)(t & 0x7Fu)) << 16)) * xv; }
            size_t i1 = b1 + (size_t)c; uint8_t sl1 = ((i1 & 1u) == 0u) ? (nib[i1 >> 1] & 0x0Fu) : ((nib[i1 >> 1] >> 4) & 0x0Fu);
            if (sl1 != 15u) { uint8_t t = sm[i1]; s1 += x_f32_from_u32((((uint32_t)(t & 0x80u)) << 24) | (((uint32_t)lut[sl1]) << 23) | (((uint32_t)(t & 0x7Fu)) << 16)) * xv; }
            size_t i2 = b2 + (size_t)c; uint8_t sl2 = ((i2 & 1u) == 0u) ? (nib[i2 >> 1] & 0x0Fu) : ((nib[i2 >> 1] >> 4) & 0x0Fu);
            if (sl2 != 15u) { uint8_t t = sm[i2]; s2 += x_f32_from_u32((((uint32_t)(t & 0x80u)) << 24) | (((uint32_t)lut[sl2]) << 23) | (((uint32_t)(t & 0x7Fu)) << 16)) * xv; }
            size_t i3 = b3 + (size_t)c; uint8_t sl3 = ((i3 & 1u) == 0u) ? (nib[i3 >> 1] & 0x0Fu) : ((nib[i3 >> 1] >> 4) & 0x0Fu);
            if (sl3 != 15u) { uint8_t t = sm[i3]; s3 += x_f32_from_u32((((uint32_t)(t & 0x80u)) << 24) | (((uint32_t)lut[sl3]) << 23) | (((uint32_t)(t & 0x7Fu)) << 16)) * xv; }
        }

        if (e0 < e4) {
            uint32_t e1 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)b1);
            uint32_t e2 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)b2);
            uint32_t e3 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)b3);
            if (e0 < e1) s0 = xbt1_add_row_exc(s0, sm, exc, e0, e1, (uint32_t)b0, x);
            if (e1 < e2) s1 = xbt1_add_row_exc(s1, sm, exc, e1, e2, (uint32_t)b1, x);
            if (e2 < e3) s2 = xbt1_add_row_exc(s2, sm, exc, e2, e3, (uint32_t)b2, x);
            if (e3 < e4) s3 = xbt1_add_row_exc(s3, sm, exc, e3, e4, (uint32_t)b3, x);
        }

        out[r + 0] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
    }

    for (int r = rb_count << 2; r < rows; r++) {
        size_t br = (size_t)r * (size_t)cols;
        const uint8_t *smr = sm + br, *nbr = nib + (br >> 1);
        __m512 ar = _mm512_setzero_ps();
        int c = 0;
        for (; c + 15 < cols; c += 16) {
            __m512 xv = _mm512_loadu_ps(x + c);
            __m512 wr = xbt1_decode16_vperm_exc(smr + c, nbr + (c >> 1), e_lut, v_sh32, v_0f, m_7f, m_80);
            ar = _mm512_fmadd_ps(wr, xv, ar);
        }
        float sr = _mm512_reduce_add_ps(ar);
        for (; c < cols; c++) {
            size_t idx = br + (size_t)c;
            uint8_t sl = ((idx & 1u) == 0u) ? (nib[idx >> 1] & 0x0Fu) : ((nib[idx >> 1] >> 4) & 0x0Fu);
            if (sl != 15u) {
                uint8_t t = sm[idx];
                sr += x_f32_from_u32((((uint32_t)(t & 0x80u)) << 24) | (((uint32_t)lut[sl]) << 23) | (((uint32_t)(t & 0x7Fu)) << 16)) * x[c];
            }
        }
        if (n_exc > 0u) {
            uint32_t e0 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)br);
            uint32_t e1 = xbt1_exc_lower_bound(exc, n_exc, (uint32_t)(br + (size_t)cols));
            if (e0 < e1) sr = xbt1_add_row_exc(sr, sm, exc, e0, e1, (uint32_t)br, x);
        }
        out[r] = sr;
    }
    return 0;
#else
    return xbt1_fused_gemv_scalar_f32(out, tile, tile_len, x, rows, cols);
#endif
}

/* =========================================================================
 * B5: Direct AVX-512F Hadamard-128 (in-register) + TCQ8 Trellis GEMV
 *
 * Exact block format matching native/xeno_soma_quant.c:
 *   - Block size: 64 weights
 *   - packed_sym: 16 B/block (4 x 2-bit symbols/byte, LSB-first)
 *   - init_states: 1 B/block (3-bit initial trellis state in [0..7])
 *   - bf16_scales: 2 B/block (uint16_t BF16 OLS-refined scale)
 *   - Logical rate: (128 + 3 + 16) / 64 = 147 / 64 = 2.296875 bpp
 *   - Byte-aligned rate: (128 + 8 + 16) / 64 = 152 / 64 = 2.375 bpp
 * ========================================================================= */

static const float NF3_CENTROIDS[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f,
     0.1748f,  0.5006f,  1.0500f,  1.7479f
};

#if XIB4_USE_AVX512
/* Maps 3-bit state s=(s2,s1,s0) to bit positions (0, 2, 4) for parallel subset extraction. */
static const uint32_t TCQ8_S_LUT[8] = {
    0u, 16u, 4u, 20u, 1u, 17u, 5u, 21u
};
#endif

static const float INV_SQRT128 = 0.08838834764831845f;

static inline void fwht128_block_scalar(float *b) {
    for (int h = 1; h < 128; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = i; j < i + h; j++) {
                float u = b[j];
                float v = b[j + h];
                b[j]     = u + v;
                b[j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; i++) b[i] *= INV_SQRT128;
}

XIB4_EXPORT void fwht128_scalar(float *x, int n) {
    if (!x || n < 128) return;
    int full = n & ~127;
    for (int off = 0; off < full; off += 128) {
        fwht128_block_scalar(x + off);
    }
}

#if XIB4_USE_AVX512
/* True in-register AVX-512F Fast Walsh-Hadamard Transform over 128 floats (8 zmm regs). */
static inline void fwht128_block_avx512(float *b) {
    __m512 z0 = _mm512_loadu_ps(b +   0);
    __m512 z1 = _mm512_loadu_ps(b +  16);
    __m512 z2 = _mm512_loadu_ps(b +  32);
    __m512 z3 = _mm512_loadu_ps(b +  48);
    __m512 z4 = _mm512_loadu_ps(b +  64);
    __m512 z5 = _mm512_loadu_ps(b +  80);
    __m512 z6 = _mm512_loadu_ps(b +  96);
    __m512 z7 = _mm512_loadu_ps(b + 112);

#define FWHT_INTRA_REG(Z) do {                                            \
    __m512 _p;                                                            \
    _p = _mm512_permute_ps((Z), 0xB1);                                    \
    (Z) = _mm512_mask_sub_ps(_mm512_add_ps((Z), _p), 0xAAAA, _p, (Z));    \
    _p = _mm512_permute_ps((Z), 0x4E);                                    \
    (Z) = _mm512_mask_sub_ps(_mm512_add_ps((Z), _p), 0xCCCC, _p, (Z));    \
    _p = _mm512_shuffle_f32x4((Z), (Z), 0xB1);                            \
    (Z) = _mm512_mask_sub_ps(_mm512_add_ps((Z), _p), 0xF0F0, _p, (Z));    \
    _p = _mm512_shuffle_f32x4((Z), (Z), 0x4E);                            \
    (Z) = _mm512_mask_sub_ps(_mm512_add_ps((Z), _p), 0xFF00, _p, (Z));    \
} while (0)

    /* Stages 1..4 (strides 1, 2, 4, 8) completely inside each zmm register */
    FWHT_INTRA_REG(z0);
    FWHT_INTRA_REG(z1);
    FWHT_INTRA_REG(z2);
    FWHT_INTRA_REG(z3);
    FWHT_INTRA_REG(z4);
    FWHT_INTRA_REG(z5);
    FWHT_INTRA_REG(z6);
    FWHT_INTRA_REG(z7);
#undef FWHT_INTRA_REG

#define FWHT_BF(A, B) do {      \
    __m512 _u = (A), _v = (B);  \
    (A) = _mm512_add_ps(_u, _v);\
    (B) = _mm512_sub_ps(_u, _v);\
} while (0)

    /* Stage 5 (stride 16) */
    FWHT_BF(z0, z1); FWHT_BF(z2, z3); FWHT_BF(z4, z5); FWHT_BF(z6, z7);
    /* Stage 6 (stride 32) */
    FWHT_BF(z0, z2); FWHT_BF(z1, z3); FWHT_BF(z4, z6); FWHT_BF(z5, z7);
    /* Stage 7 (stride 64) */
    FWHT_BF(z0, z4); FWHT_BF(z1, z5); FWHT_BF(z2, z6); FWHT_BF(z3, z7);
#undef FWHT_BF

    __m512 s = _mm512_set1_ps(INV_SQRT128);
    _mm512_storeu_ps(b +   0, _mm512_mul_ps(z0, s));
    _mm512_storeu_ps(b +  16, _mm512_mul_ps(z1, s));
    _mm512_storeu_ps(b +  32, _mm512_mul_ps(z2, s));
    _mm512_storeu_ps(b +  48, _mm512_mul_ps(z3, s));
    _mm512_storeu_ps(b +  64, _mm512_mul_ps(z4, s));
    _mm512_storeu_ps(b +  80, _mm512_mul_ps(z5, s));
    _mm512_storeu_ps(b +  96, _mm512_mul_ps(z6, s));
    _mm512_storeu_ps(b + 112, _mm512_mul_ps(z7, s));
}
#endif

XIB4_EXPORT void fwht128_avx512(float *x, int n) {
    if (!x || n < 128) return;
    int full = n & ~127;
#if XIB4_USE_AVX512
    for (int off = 0; off < full; off += 128) {
        fwht128_block_avx512(x + off);
    }
#else
    fwht128_scalar(x, full);
#endif
}

/* 8x256 Super-LUT for scalar TCQ8 encoder OLS refinement & scalar baseline GEMV */
static int g_tcq8_lut_ready = 0;
XIB4_ALIGN16 static float g_super_lut_vals[8][256][4];
static uint8_t g_super_lut_next[8][256];

static void tcq8_init_lut(void) {
    if (g_tcq8_lut_ready) return;
    for (int s0 = 0; s0 < 8; s0++) {
        for (int byte = 0; byte < 256; byte++) {
            int s = s0;
            for (int k = 0; k < 4; k++) {
                int u = (byte >> (2 * k)) & 3;
                int subset = (s >> 2) & 1;
                int cidx = (u << 1) | subset;
                g_super_lut_vals[s0][byte][k] = NF3_CENTROIDS[cidx];
                s = ((s << 1) | (u & 1)) & 7;
            }
            g_super_lut_next[s0][byte] = (uint8_t)s;
        }
    }
    g_tcq8_lut_ready = 1;
}

static float tcq8_viterbi_blk64(
    const float *w_blk,
    float scale,
    uint8_t *out_bytes,
    uint8_t *out_init_state
) {
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    float dp_prev[8], dp_curr[8];
    uint8_t bp_state[64][8];
    uint8_t bp_sym[64][8];

    for (int s = 0; s < 8; s++) dp_prev[s] = 0.0f;

    for (int t = 0; t < 64; t++) {
        float target = w_blk[t] * inv_scale;
        for (int ns = 0; ns < 8; ns++) dp_curr[ns] = 1e30f;

        for (int s = 0; s < 8; s++) {
            float base_cost = dp_prev[s];
            int subset = (s >> 2) & 1;
            int ns0 = (s << 1) & 7;
            int ns1 = ns0 | 1;

            float d0 = target - NF3_CENTROIDS[(0 << 1) | subset];
            float d2 = target - NF3_CENTROIDS[(2 << 1) | subset];
            float e0 = d0 * d0, e2 = d2 * d2;
            float best0 = (e2 < e0) ? e2 : e0;
            uint8_t u0 = (e2 < e0) ? 2u : 0u;
            if (base_cost + best0 < dp_curr[ns0]) {
                dp_curr[ns0] = base_cost + best0;
                bp_state[t][ns0] = (uint8_t)s;
                bp_sym[t][ns0] = u0;
            }

            float d1 = target - NF3_CENTROIDS[(1 << 1) | subset];
            float d3 = target - NF3_CENTROIDS[(3 << 1) | subset];
            float e1 = d1 * d1, e3 = d3 * d3;
            float best1 = (e3 < e1) ? e3 : e1;
            uint8_t u1 = (e3 < e1) ? 3u : 1u;
            if (base_cost + best1 < dp_curr[ns1]) {
                dp_curr[ns1] = base_cost + best1;
                bp_state[t][ns1] = (uint8_t)s;
                bp_sym[t][ns1] = u1;
            }
        }
        for (int s = 0; s < 8; s++) dp_prev[s] = dp_curr[s];
    }

    int best_end = 0;
    float best_cost = dp_prev[0];
    for (int s = 1; s < 8; s++) {
        if (dp_prev[s] < best_cost) {
            best_cost = dp_prev[s];
            best_end = s;
        }
    }

    uint8_t syms[64];
    int cur = best_end;
    for (int t = 63; t >= 0; t--) {
        syms[t] = bp_sym[t][cur];
        cur = bp_state[t][cur];
    }
    *out_init_state = (uint8_t)cur;

    for (int i = 0; i < 16; i++) {
        out_bytes[i] = (uint8_t)(
            (syms[4 * i + 0] << 0) |
            (syms[4 * i + 1] << 2) |
            (syms[4 * i + 2] << 4) |
            (syms[4 * i + 3] << 6)
        );
    }
    return best_cost * (scale * scale);
}

XIB4_EXPORT void tcq8_pack_had128(
    const float *w,
    int rows,
    int cols,
    uint8_t *packed_sym,
    uint8_t *init_states,
    uint16_t *bf16_scales
) {
    if (!w || !packed_sym || !init_states || !bf16_scales || rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) return;
    tcq8_init_lut();

    int n_blocks = cols >> 6;
    int full_had = cols & ~127;

#ifndef __wasm__
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= 262144u)
#endif
    for (int r = 0; r < rows; r++) {
        const float *w_row = w + (size_t)r * (size_t)cols;
        float buf128[128];
        for (int c = 0; c < cols; c += 128) {
            int rem = cols - c;
            int take = rem < 128 ? rem : 128;
            for (int k = 0; k < take; k++) buf128[k] = w_row[c + k];
            if (c + 128 <= full_had) {
#if XIB4_USE_AVX512
                fwht128_block_avx512(buf128);
#else
                fwht128_block_scalar(buf128);
#endif
            }
            int sub_blocks = take >> 6;
            for (int sb = 0; sb < sub_blocks; sb++) {
                const float *blk = buf128 + (sb << 6);
                int b_idx = r * n_blocks + (c >> 6) + sb;
                uint8_t *out_b = packed_sym + (size_t)b_idx * 16;

                double sum_sq = 0.0;
                for (int t = 0; t < 64; t++) sum_sq += (double)blk[t] * (double)blk[t];
                float rms = x_sqrtf((float)(sum_sq / 64.0));
                if (rms < 1e-12f) {
                    for (int i = 0; i < 16; i++) out_b[i] = 0;
                    init_states[b_idx] = 0;
                    bf16_scales[b_idx] = 0;
                    continue;
                }

                uint8_t s0 = 0;
                tcq8_viterbi_blk64(blk, rms, out_b, &s0);

                int s = s0;
                double dot_wq = 0.0, dot_qq = 0.0;
                for (int i = 0; i < 16; i++) {
                    uint8_t byte = out_b[i];
                    const float *vals = g_super_lut_vals[s][byte];
                    for (int k = 0; k < 4; k++) {
                        float qv = vals[k];
                        float wv = blk[4 * i + k];
                        dot_wq += (double)wv * (double)qv;
                        dot_qq += (double)qv * (double)qv;
                    }
                    s = g_super_lut_next[s][byte];
                }
                float opt_scale = (dot_qq > 1e-12 && dot_wq > 0.0)
                    ? (float)(dot_wq / dot_qq)
                    : rms;
                uint16_t sc_bf16 = f32_to_bf16_rn(opt_scale);
                float sc_q = bf16_to_f32(sc_bf16);
                if (sc_q < 1e-12f) sc_q = rms;

                tcq8_viterbi_blk64(blk, sc_q, out_b, &s0);
                init_states[b_idx] = s0;
                bf16_scales[b_idx] = sc_bf16;
            }
        }
    }
}

XIB4_EXPORT void tcq8_unpack_had128(
    float *w_out,
    const uint8_t *packed_sym,
    const uint8_t *init_states,
    const uint16_t *bf16_scales,
    int rows,
    int cols
) {
    if (!w_out || !packed_sym || !init_states || !bf16_scales || rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) return;
    tcq8_init_lut();

    int n_blocks = cols >> 6;
    int full_had = cols & ~127;

    for (int r = 0; r < rows; r++) {
        float *w_row = w_out + (size_t)r * (size_t)cols;
        for (int b = 0; b < n_blocks; b++) {
            int b_idx = r * n_blocks + b;
            int s = init_states[b_idx] & 7;
            float sc = bf16_to_f32(bf16_scales[b_idx]);
            const uint8_t *in_b = packed_sym + (size_t)b_idx * 16;
            float *dst = w_row + (size_t)b * 64;
            for (int i = 0; i < 16; i++) {
                uint8_t byte = in_b[i];
                const float *vals = g_super_lut_vals[s][byte];
                dst[4 * i + 0] = vals[0] * sc;
                dst[4 * i + 1] = vals[1] * sc;
                dst[4 * i + 2] = vals[2] * sc;
                dst[4 * i + 3] = vals[3] * sc;
                s = g_super_lut_next[s][byte];
            }
        }
        for (int c = 0; c < full_had; c += 128) {
#if XIB4_USE_AVX512
            fwht128_block_avx512(w_row + c);
#else
            fwht128_block_scalar(w_row + c);
#endif
        }
    }
}

/* Scalar TCQ8 baseline GEMV (sequential state-chained 8x256 Super-LUT). */
XIB4_EXPORT void tcq8_scalar_gemv_f32(
    float * XIB4_RESTRICT out,
    const float * XIB4_RESTRICT x,
    const uint8_t * XIB4_RESTRICT packed_sym,
    const uint8_t * XIB4_RESTRICT init_states,
    const uint16_t * XIB4_RESTRICT bf16_scales,
    int rows,
    int cols
) {
    if (!out || !x || !packed_sym || !init_states || !bf16_scales || rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) return;
    tcq8_init_lut();

    int n_blocks = cols >> 6;
    int full_had = cols & ~127;
    const int TILE_COLS = 1024;
    float x_rot[1024];

    for (int r = 0; r < rows; r++) out[r] = 0.0f;

    for (int c0 = 0; c0 < cols; c0 += TILE_COLS) {
        int tile = cols - c0;
        if (tile > TILE_COLS) tile = TILE_COLS;
        for (int k = 0; k < tile; k++) x_rot[k] = x[c0 + k];
        for (int k = 0; k + 128 <= tile && c0 + k + 128 <= full_had; k += 128) {
            fwht128_block_scalar(x_rot + k);
        }

        int b_start = c0 >> 6;
        int b_count = tile >> 6;

        for (int r = 0; r < rows; r++) {
            int row_b0 = r * n_blocks + b_start;
            float acc_row = out[r];
            for (int sb = 0; sb < b_count; sb++) {
                int b_idx = row_b0 + sb;
                int s = init_states[b_idx] & 7;
                float sc = bf16_to_f32(bf16_scales[b_idx]);
                const uint8_t *in_b = packed_sym + (size_t)b_idx * 16;
                const float *xp = x_rot + (sb << 6);

                float blk_sum = 0.0f;
                for (int g = 0; g < 16; g++) {
                    uint8_t byte = in_b[g];
                    const float *vals = g_super_lut_vals[s][byte];
                    const float *x4 = xp + g * 4;
                    blk_sum += vals[0] * x4[0] + vals[1] * x4[1] +
                               vals[2] * x4[2] + vals[3] * x4[3];
                    s = g_super_lut_next[s][byte];
                }
                acc_row += blk_sum * sc;
            }
            out[r] = acc_row;
        }
    }
}

#if XIB4_USE_AVX512
/* Dependency-free, zero-L1-LUT AVX-512F TCQ8 16-weight decode:
 *   w   = 4 packed bytes (16 x 2-bit symbols, LSB-first)
 *   ws  = (w << 6) | prev_parity_bits (bits 0, 2, 4 from prior 3 symbols)
 *   cidx[k] = (((w >> 2k) & 3) << 1) | ((ws >> 2k) & 1)  in [0..7]
 *   wv  = VPERMPS(cidx, NF3_CENTROIDS[0..7])  (lives entirely in 1 zmm!)
 */
static inline __m512 tcq8_decode16_vpermps(
    uint32_t w,
    uint32_t ws,
    __m512 nf3_zmm,
    __m512i v_shifts,
    __m512i v_3,
    __m512i v_1
) {
    __m512i u_vec   = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int32_t)w), v_shifts), v_3);
    __m512i sub_vec = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int32_t)ws), v_shifts), v_1);
    __m512i cidx    = _mm512_or_si512(_mm512_slli_epi32(u_vec, 1), sub_vec);
    return _mm512_permutexvar_ps(cidx, nf3_zmm);
}

static inline void tcq8_blk64_dot4(
    const uint8_t *in_b0, uint8_t st0, float sc0,
    const uint8_t *in_b1, uint8_t st1, float sc1,
    const uint8_t *in_b2, uint8_t st2, float sc2,
    const uint8_t *in_b3, uint8_t st3, float sc3,
    __m512 xv0, __m512 xv1, __m512 xv2, __m512 xv3,
    __m512 *vrow0, __m512 *vrow1, __m512 *vrow2, __m512 *vrow3,
    __m512 nf3_zmm, __m512i v_shifts, __m512i v_3, __m512i v_1
) {
    uint32_t r0_w0, r0_w1, r0_w2, r0_w3;
    uint32_t r1_w0, r1_w1, r1_w2, r1_w3;
    uint32_t r2_w0, r2_w1, r2_w2, r2_w3;
    uint32_t r3_w0, r3_w1, r3_w2, r3_w3;

    __builtin_memcpy(&r0_w0, in_b0 +  0, 4); __builtin_memcpy(&r0_w1, in_b0 +  4, 4);
    __builtin_memcpy(&r0_w2, in_b0 +  8, 4); __builtin_memcpy(&r0_w3, in_b0 + 12, 4);
    __builtin_memcpy(&r1_w0, in_b1 +  0, 4); __builtin_memcpy(&r1_w1, in_b1 +  4, 4);
    __builtin_memcpy(&r1_w2, in_b1 +  8, 4); __builtin_memcpy(&r1_w3, in_b1 + 12, 4);
    __builtin_memcpy(&r2_w0, in_b2 +  0, 4); __builtin_memcpy(&r2_w1, in_b2 +  4, 4);
    __builtin_memcpy(&r2_w2, in_b2 +  8, 4); __builtin_memcpy(&r2_w3, in_b2 + 12, 4);
    __builtin_memcpy(&r3_w0, in_b3 +  0, 4); __builtin_memcpy(&r3_w1, in_b3 +  4, 4);
    __builtin_memcpy(&r3_w2, in_b3 +  8, 4); __builtin_memcpy(&r3_w3, in_b3 + 12, 4);

    __m512 b0 = _mm512_mul_ps(tcq8_decode16_vpermps(r0_w0, (r0_w0 << 6) | TCQ8_S_LUT[st0 & 7u], nf3_zmm, v_shifts, v_3, v_1), xv0);
    __m512 b1 = _mm512_mul_ps(tcq8_decode16_vpermps(r1_w0, (r1_w0 << 6) | TCQ8_S_LUT[st1 & 7u], nf3_zmm, v_shifts, v_3, v_1), xv0);
    __m512 b2 = _mm512_mul_ps(tcq8_decode16_vpermps(r2_w0, (r2_w0 << 6) | TCQ8_S_LUT[st2 & 7u], nf3_zmm, v_shifts, v_3, v_1), xv0);
    __m512 b3 = _mm512_mul_ps(tcq8_decode16_vpermps(r3_w0, (r3_w0 << 6) | TCQ8_S_LUT[st3 & 7u], nf3_zmm, v_shifts, v_3, v_1), xv0);

    b0 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r0_w1, (r0_w1 << 6) | ((r0_w0 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv1, b0);
    b1 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r1_w1, (r1_w1 << 6) | ((r1_w0 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv1, b1);
    b2 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r2_w1, (r2_w1 << 6) | ((r2_w0 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv1, b2);
    b3 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r3_w1, (r3_w1 << 6) | ((r3_w0 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv1, b3);

    b0 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r0_w2, (r0_w2 << 6) | ((r0_w1 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv2, b0);
    b1 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r1_w2, (r1_w2 << 6) | ((r1_w1 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv2, b1);
    b2 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r2_w2, (r2_w2 << 6) | ((r2_w1 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv2, b2);
    b3 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r3_w2, (r3_w2 << 6) | ((r3_w1 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv2, b3);

    b0 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r0_w3, (r0_w3 << 6) | ((r0_w2 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv3, b0);
    b1 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r1_w3, (r1_w3 << 6) | ((r1_w2 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv3, b1);
    b2 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r2_w3, (r2_w3 << 6) | ((r2_w2 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv3, b2);
    b3 = _mm512_fmadd_ps(tcq8_decode16_vpermps(r3_w3, (r3_w3 << 6) | ((r3_w2 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), xv3, b3);

    *vrow0 = _mm512_fmadd_ps(b0, _mm512_set1_ps(sc0), *vrow0);
    *vrow1 = _mm512_fmadd_ps(b1, _mm512_set1_ps(sc1), *vrow1);
    *vrow2 = _mm512_fmadd_ps(b2, _mm512_set1_ps(sc2), *vrow2);
    *vrow3 = _mm512_fmadd_ps(b3, _mm512_set1_ps(sc3), *vrow3);
}
#endif

/* B5 Champion: Direct AVX-512F Hadamard-128 + 4-way unrolled register-only
 * VPERMPS TCQ8 GEMV directly on packed 2.297 bpp weights (zero FP32 matrix,
 * zero 32 KiB L1 LUT, zero serial state dependency chain!). */
XIB4_EXPORT void tcq8_avx512_direct_gemv_f32(
    float * XIB4_RESTRICT out,
    const float * XIB4_RESTRICT x,
    const uint8_t * XIB4_RESTRICT packed_sym,
    const uint8_t * XIB4_RESTRICT init_states,
    const uint16_t * XIB4_RESTRICT bf16_scales,
    int rows,
    int cols
) {
#if XIB4_USE_AVX512
    if (!out || !x || !packed_sym || !init_states || !bf16_scales || rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) return;

    int n_blocks = cols >> 6;
    int full_had = cols & ~127;
    const int TILE_COLS = 4096;
    XIB4_ALIGN64 float x_rot[4096];

    const __m512 nf3_zmm = _mm512_setr_ps(
        -1.7479f, -1.0500f, -0.5006f, -0.1748f,
         0.1748f,  0.5006f,  1.0500f,  1.7479f,
         0.0f,     0.0f,     0.0f,     0.0f,
         0.0f,     0.0f,     0.0f,     0.0f
    );
    const __m512i v_shifts = _mm512_setr_epi32(
         0,  2,  4,  6,  8, 10, 12, 14,
        16, 18, 20, 22, 24, 26, 28, 30
    );
    const __m512i v_3 = _mm512_set1_epi32(3);
    const __m512i v_1 = _mm512_set1_epi32(1);

    int single_tile = (cols <= TILE_COLS);
    if (!single_tile) {
        for (int r = 0; r < rows; r++) out[r] = 0.0f;
    }

    for (int c0 = 0; c0 < cols; c0 += TILE_COLS) {
        int tile = cols - c0;
        if (tile > TILE_COLS) tile = TILE_COLS;
        memcpy(x_rot, x + c0, (size_t)tile * sizeof(float));
        for (int k = 0; k + 128 <= tile && c0 + k + 128 <= full_had; k += 128) {
            fwht128_block_avx512(x_rot + k);
        }

        int b_start = c0 >> 6;
        int b_count = tile >> 6;
        int rb_count = rows >> 2;

        #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= 262144u)
        for (int rb = 0; rb < rb_count; rb++) {
            int r = rb << 2;
            int b0 = (r + 0) * n_blocks + b_start;
            int b1 = (r + 1) * n_blocks + b_start;
            int b2 = (r + 2) * n_blocks + b_start;
            int b3 = (r + 3) * n_blocks + b_start;

            __m512 vrow0 = _mm512_setzero_ps();
            __m512 vrow1 = _mm512_setzero_ps();
            __m512 vrow2 = _mm512_setzero_ps();
            __m512 vrow3 = _mm512_setzero_ps();

            for (int sb = 0; sb < b_count; sb++) {
                const float *xp = x_rot + (sb << 6);
                __m512 xv0 = _mm512_loadu_ps(xp +  0);
                __m512 xv1 = _mm512_loadu_ps(xp + 16);
                __m512 xv2 = _mm512_loadu_ps(xp + 32);
                __m512 xv3 = _mm512_loadu_ps(xp + 48);

                int i0 = b0 + sb, i1 = b1 + sb, i2 = b2 + sb, i3 = b3 + sb;
                tcq8_blk64_dot4(
                    packed_sym + (size_t)i0 * 16, init_states[i0], bf16_to_f32(bf16_scales[i0]),
                    packed_sym + (size_t)i1 * 16, init_states[i1], bf16_to_f32(bf16_scales[i1]),
                    packed_sym + (size_t)i2 * 16, init_states[i2], bf16_to_f32(bf16_scales[i2]),
                    packed_sym + (size_t)i3 * 16, init_states[i3], bf16_to_f32(bf16_scales[i3]),
                    xv0, xv1, xv2, xv3,
                    &vrow0, &vrow1, &vrow2, &vrow3,
                    nf3_zmm, v_shifts, v_3, v_1
                );
            }

            if (single_tile) {
                out[r + 0] = _mm512_reduce_add_ps(vrow0);
                out[r + 1] = _mm512_reduce_add_ps(vrow1);
                out[r + 2] = _mm512_reduce_add_ps(vrow2);
                out[r + 3] = _mm512_reduce_add_ps(vrow3);
            } else {
                out[r + 0] += _mm512_reduce_add_ps(vrow0);
                out[r + 1] += _mm512_reduce_add_ps(vrow1);
                out[r + 2] += _mm512_reduce_add_ps(vrow2);
                out[r + 3] += _mm512_reduce_add_ps(vrow3);
            }
        }

        for (int r = rb_count << 2; r < rows; r++) {
            int row_b0 = r * n_blocks + b_start;
            __m512 vrow = _mm512_setzero_ps();
            for (int sb = 0; sb < b_count; sb++) {
                int b_idx = row_b0 + sb;
                const uint8_t *in_b = packed_sym + (size_t)b_idx * 16;
                const float *xp = x_rot + (sb << 6);
                uint32_t w0, w1, w2, w3;
                __builtin_memcpy(&w0, in_b +  0, 4);
                __builtin_memcpy(&w1, in_b +  4, 4);
                __builtin_memcpy(&w2, in_b +  8, 4);
                __builtin_memcpy(&w3, in_b + 12, 4);
                __m512 bsum = _mm512_mul_ps(tcq8_decode16_vpermps(w0, (w0 << 6) | TCQ8_S_LUT[init_states[b_idx] & 7u], nf3_zmm, v_shifts, v_3, v_1), _mm512_loadu_ps(xp + 0));
                bsum = _mm512_fmadd_ps(tcq8_decode16_vpermps(w1, (w1 << 6) | ((w0 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), _mm512_loadu_ps(xp + 16), bsum);
                bsum = _mm512_fmadd_ps(tcq8_decode16_vpermps(w2, (w2 << 6) | ((w1 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), _mm512_loadu_ps(xp + 32), bsum);
                bsum = _mm512_fmadd_ps(tcq8_decode16_vpermps(w3, (w3 << 6) | ((w2 >> 26) & 0x15u), nf3_zmm, v_shifts, v_3, v_1), _mm512_loadu_ps(xp + 48), bsum);
                vrow = _mm512_fmadd_ps(bsum, _mm512_set1_ps(bf16_to_f32(bf16_scales[b_idx])), vrow);
            }
            if (single_tile) out[r] = _mm512_reduce_add_ps(vrow);
            else out[r] += _mm512_reduce_add_ps(vrow);
        }
    }
#else
    tcq8_scalar_gemv_f32(out, x, packed_sym, init_states, bf16_scales, rows, cols);
#endif
}
