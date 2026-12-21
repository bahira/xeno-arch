/* xeno_soma_quant.c — Apache-2.0 clean quantization + SwiGLU sparsity +
 * zero-FLOP suffix speculation kernels inspired by xirtus/soma.
 *
 * Dual-mode compilation:
 *   1. Native x86-64 (AVX-512F + FMA + OpenMP):
 *      gcc -shared -fPIC -O3 -mavx512f -mfma -fopenmp -fno-fast-math \
 *          native/xeno_soma_quant.c -o native/libxeno_soma_quant.so -lm
 *   2. Zero-import freestanding WASM32:
 *      clang --target=wasm32-unknown-unknown -O3 -ffreestanding -nostdlib \
 *            -c native/xeno_soma_quant.c -o native/xeno_soma_quant.o
 *      wasm-ld --no-entry --export-dynamic --allow-undefined \
 *              native/xeno_soma_quant.o -o native/xeno_soma_quant.wasm
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#  define XENO_EXPORT __attribute__((visibility("default")))
#  define XENO_ALIGN16 __attribute__((aligned(16)))
#  define XENO_RESTRICT
/* Freestanding bump heap base for JS/Node callers */
extern unsigned char __heap_base;
XENO_EXPORT uint32_t wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}
/* Internal freestanding replacements in case LLVM lowers zero/copy loops */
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
#else
#  include <immintrin.h>
#  include <omp.h>
#  define XENO_EXPORT __attribute__((visibility("default")))
#  define XENO_ALIGN16 __attribute__((aligned(16)))
#  define XENO_RESTRICT __restrict__
#endif

XENO_EXPORT int32_t wasm_zero_imports_ok(void) {
    return 1;
}

/* =========================================================================
 * Pure inline math & BF16 helpers (zero libm calls, identical native/WASM)
 * ========================================================================= */

static inline float x_fabsf(float x) {
    return __builtin_fabsf(x);
}

static inline float x_sqrtf(float x) {
    return x > 0.0f ? __builtin_sqrtf(x) : 0.0f;
}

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

/* Range-reduced degree-5 Taylor expf (max rel err ~2.5e-6, zero libm). */
static inline float x_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) return 3.402823466e38f;
    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    float t = x * LOG2E;
    int32_t n = (int32_t)(t >= 0.0f ? t + 0.5f : t - 0.5f);
    float r = (t - (float)n) * LN2;
    /* 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * 0.008333334f))));
    uint32_t scale_bits = (uint32_t)(n + 127) << 23;
    return p * x_f32_from_u32(scale_bits);
}

static inline float x_silu(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) return x;
    return x / (1.0f + x_expf(-x));
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = x_u32_from_f32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    return x_f32_from_u32(((uint32_t)b) << 16);
}

/* =========================================================================
 * 1. Block-128 Fast Walsh-Hadamard Transform (normalized by 1/sqrt(128))
 * ========================================================================= */

static inline void fwht128_block(float *b) {
    const float INV_SQRT128 = 0.08838834764831845f;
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
#if defined(__AVX512F__) && !defined(__wasm__)
    __m512 s = _mm512_set1_ps(INV_SQRT128);
    for (int i = 0; i < 128; i += 16) {
        __m512 v = _mm512_loadu_ps(b + i);
        _mm512_storeu_ps(b + i, _mm512_mul_ps(v, s));
    }
#else
    for (int i = 0; i < 128; i++) {
        b[i] *= INV_SQRT128;
    }
#endif
}

XENO_EXPORT void fwht128_inplace(float *x, int n) {
    if (!x || n < 128) return;
    int full = n & ~127;
    for (int off = 0; off < full; off += 128) {
        fwht128_block(x + off);
    }
}

/* =========================================================================
 * 2. TCQ8: 8-state Ungerboeck bitshift trellis + NF3 Lloyd-Max + Had128
 *          + 8x256 L1 Super-LUT decoder (2.297 bpp logical w/ BF16 scale)
 *
 * State transition: s ∈ [0..7], symbol u ∈ [0..3] (2 bits/weight):
 *   subset       = (s >> 2) & 1       (oldest bit -> delayed parity feedback)
 *   centroid_idx = (u << 1) | subset  (even {0,2,4,6} or odd {1,3,5,7})
 *   b            = u & 1
 *   s_next       = ((s << 1) | b) & 7
 * ========================================================================= */

static const float NF3_CENTROIDS[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f,
     0.1748f,  0.5006f,  1.0500f,  1.7479f
};

static int g_tcq8_lut_ready = 0;
XENO_ALIGN16 static float g_super_lut_vals[8][256][4];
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
                int b = u & 1;
                s = ((s << 1) | b) & 7;
            }
            g_super_lut_next[s0][byte] = (uint8_t)s;
        }
    }
    g_tcq8_lut_ready = 1;
}

/* Viterbi DP over one 64-weight block for a given fixed scale.
 * Returns total MSE and writes packed 16 bytes + best initial state. */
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

    /* All 8 initial states start with cost 0 -> optimal init_state chosen. */
    for (int s = 0; s < 8; s++) dp_prev[s] = 0.0f;

    for (int t = 0; t < 64; t++) {
        float target = w_blk[t] * inv_scale;
        for (int ns = 0; ns < 8; ns++) dp_curr[ns] = 1e30f;

        for (int s = 0; s < 8; s++) {
            float base_cost = dp_prev[s];
            int subset = (s >> 2) & 1;
            int ns0 = (s << 1) & 7;
            int ns1 = ns0 | 1;

            /* Parallel transitions for b=0: u in {0, 2} */
            float d0 = target - NF3_CENTROIDS[(0 << 1) | subset];
            float e0 = d0 * d0;
            float d2 = target - NF3_CENTROIDS[(2 << 1) | subset];
            float e2 = d2 * d2;
            float best0 = e0;
            uint8_t u_best0 = 0;
            if (e2 < best0) { best0 = e2; u_best0 = 2; }
            float cand0 = base_cost + best0;
            if (cand0 < dp_curr[ns0]) {
                dp_curr[ns0] = cand0;
                bp_state[t][ns0] = (uint8_t)s;
                bp_sym[t][ns0] = u_best0;
            }

            /* Parallel transitions for b=1: u in {1, 3} */
            float d1 = target - NF3_CENTROIDS[(1 << 1) | subset];
            float e1 = d1 * d1;
            float d3 = target - NF3_CENTROIDS[(3 << 1) | subset];
            float e3 = d3 * d3;
            float best1 = e1;
            uint8_t u_best1 = 1;
            if (e3 < best1) { best1 = e3; u_best1 = 3; }
            float cand1 = base_cost + best1;
            if (cand1 < dp_curr[ns1]) {
                dp_curr[ns1] = cand1;
                bp_state[t][ns1] = (uint8_t)s;
                bp_sym[t][ns1] = u_best1;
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

XENO_EXPORT void tcq8_quantize_had128(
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

    int n_blocks = cols >> 6; /* cols / 64 */
    int full_had = cols & ~127;

#ifndef __wasm__
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= (1u << 20))
#endif
    for (int r = 0; r < rows; r++) {
        const float *w_row = w + (size_t)r * (size_t)cols;
        /* Process in 128-col chunks using stack buffer (zero malloc). */
        float buf128[128];
        for (int c = 0; c < cols; c += 128) {
            int rem = cols - c;
            int take = rem < 128 ? rem : 128;
            for (int k = 0; k < take; k++) buf128[k] = w_row[c + k];
            if (c + 128 <= full_had) {
                fwht128_block(buf128);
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

                /* Pass 1: Viterbi with initial RMS scale */
                uint8_t s0 = 0;
                tcq8_viterbi_blk64(blk, rms, out_b, &s0);

                /* Closed-form OLS scale refinement for the chosen trellis path */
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
                uint16_t sc_bf16 = f32_to_bf16(opt_scale);
                float sc_q = bf16_to_f32(sc_bf16);
                if (sc_q < 1e-12f) sc_q = rms;

                /* Pass 2: Viterbi tailored to exact BF16-rounded scale */
                tcq8_viterbi_blk64(blk, sc_q, out_b, &s0);
                init_states[b_idx] = s0;
                bf16_scales[b_idx] = sc_bf16;
            }
        }
    }
}

/* Optional helper: reconstruct weights in original (unrotated) space. */
XENO_EXPORT void tcq8_dequant_had128(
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
            fwht128_block(w_row + c);
        }
    }
}

/* Matvec y = W_tcq8 @ x using 8x256 Super-LUT + AVX-512F FMA.
 * Tiles x in 1024-float (4 KB) stack chunks (safe on WASM32 64 KB stack, zero malloc). */
XENO_EXPORT void tcq8_matvec_f32(
    float *out,
    const float *x,
    const uint8_t *packed_sym,
    const uint8_t *init_states,
    const uint16_t *bf16_scales,
    int rows,
    int cols
) {
    if (!out || !x || !packed_sym || !init_states || !bf16_scales || rows <= 0 || cols <= 0) return;
    if ((cols & 63) != 0) return;
    tcq8_init_lut();

    for (int r = 0; r < rows; r++) out[r] = 0.0f;

    int n_blocks = cols >> 6;
    int full_had = cols & ~127;
    const int TILE_COLS = 1024;
    float x_rot[1024];

    for (int c0 = 0; c0 < cols; c0 += TILE_COLS) {
        int tile = cols - c0;
        if (tile > TILE_COLS) tile = TILE_COLS;
        for (int k = 0; k < tile; k++) x_rot[k] = x[c0 + k];
        for (int k = 0; k + 128 <= tile && c0 + k + 128 <= full_had; k += 128) {
            fwht128_block(x_rot + k);
        }

        int b_start = c0 >> 6;
        int b_count = tile >> 6;

#ifndef __wasm__
        #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= (1u << 20))
#endif
        for (int r = 0; r < rows; r++) {
            int row_b0 = r * n_blocks + b_start;
#if defined(__AVX512F__) && !defined(__wasm__)
            __m512 vrow = _mm512_setzero_ps();
            for (int sb = 0; sb < b_count; sb++) {
                int b_idx = row_b0 + sb;
                int s = init_states[b_idx] & 7;
                float sc = bf16_to_f32(bf16_scales[b_idx]);
                const uint8_t *in_b = packed_sym + (size_t)b_idx * 16;
                const float *xp = x_rot + (sb << 6);

                __m512 vblk = _mm512_setzero_ps();
                for (int g = 0; g < 16; g += 4) {
                    uint8_t b0 = in_b[g + 0];
                    __m128 v0 = _mm_load_ps(g_super_lut_vals[s][b0]);
                    s = g_super_lut_next[s][b0];

                    uint8_t b1 = in_b[g + 1];
                    __m128 v1 = _mm_load_ps(g_super_lut_vals[s][b1]);
                    s = g_super_lut_next[s][b1];

                    uint8_t b2 = in_b[g + 2];
                    __m128 v2 = _mm_load_ps(g_super_lut_vals[s][b2]);
                    s = g_super_lut_next[s][b2];

                    uint8_t b3 = in_b[g + 3];
                    __m128 v3 = _mm_load_ps(g_super_lut_vals[s][b3]);
                    s = g_super_lut_next[s][b3];

                    __m512 wv = _mm512_castps128_ps512(v0);
                    wv = _mm512_insertf32x4(wv, v1, 1);
                    wv = _mm512_insertf32x4(wv, v2, 2);
                    wv = _mm512_insertf32x4(wv, v3, 3);
                    __m512 xv = _mm512_loadu_ps(xp + g * 4);
                    vblk = _mm512_fmadd_ps(wv, xv, vblk);
                }
                vrow = _mm512_fmadd_ps(vblk, _mm512_set1_ps(sc), vrow);
            }
            out[r] += _mm512_reduce_add_ps(vrow);
#else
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
#endif
        }
    }
}

/* =========================================================================
 * 3. T-MAC: 1.58-bit absmean ternary {-1, 0, +1} packed 4 weights/byte
 *           as base-3 code [0..80]. Precomputed 81-entry LUT per 4-elem
 *           input group -> ZERO FP multiplies in the inner GEMV loop.
 * ========================================================================= */

XENO_EXPORT void tmac_quantize_ternary(
    const float *w,
    int rows,
    int cols,
    uint8_t *packed_w,
    float *row_scales
) {
    if (!w || !packed_w || !row_scales || rows <= 0 || cols <= 0) return;
    int n_groups = (cols + 3) / 4;

#ifndef __wasm__
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)cols >= (1u << 20))
#endif
    for (int r = 0; r < rows; r++) {
        const float *w_row = w + (size_t)r * (size_t)cols;
        uint8_t *p_row = packed_w + (size_t)r * (size_t)n_groups;

        double sum_abs = 0.0;
        for (int c = 0; c < cols; c++) sum_abs += (double)x_fabsf(w_row[c]);
        float gamma = (float)(sum_abs / (double)cols);
        if (gamma < 1e-12f) {
            row_scales[r] = 0.0f;
            for (int g = 0; g < n_groups; g++) p_row[g] = 40u; /* (1,1,1,1) = all 0 */
            continue;
        }
        float inv_g = 1.0f / gamma;
        /* OLS refinement on top of BitNet b1.58 absmean ternary assignment */
        double dot_wq = 0.0;
        int32_t nnz = 0;

        for (int g = 0; g < n_groups; g++) {
            int c0 = g * 4;
            uint32_t code = 0u;
            uint32_t mult = 1u;
            for (int k = 0; k < 4; k++) {
                int q = 0;
                if (c0 + k < cols) {
                    float wk = w_row[c0 + k];
                    float scaled = wk * inv_g;
                    if (scaled >= 0.5f) {
                        q = 1;
                        dot_wq += (double)wk;
                        nnz++;
                    } else if (scaled <= -0.5f) {
                        q = -1;
                        dot_wq -= (double)wk;
                        nnz++;
                    }
                }
                code += (uint32_t)(q + 1) * mult;
                mult *= 3u;
            }
            p_row[g] = (uint8_t)code;
        }
        row_scales[r] = (nnz > 0) ? (float)(dot_wq / (double)nnz) : gamma;
    }
}

/* Build 81-entry base-3 signed-sum LUT per 4-element group of x.
 * Strictly pure add/sub/neg — ZERO FP multiplies! */
static inline void tmac_build_lut(const float *x, int cols, float *lut_buf) {
    int n_groups = (cols + 3) / 4;
    for (int g = 0; g < n_groups; g++) {
        int c0 = g * 4;
        float x0 = (c0 + 0 < cols) ? x[c0 + 0] : 0.0f;
        float x1 = (c0 + 1 < cols) ? x[c0 + 1] : 0.0f;
        float x2 = (c0 + 2 < cols) ? x[c0 + 2] : 0.0f;
        float x3 = (c0 + 3 < cols) ? x[c0 + 3] : 0.0f;

        float v0[3] = { -x0, 0.0f, x0 };
        float v1[3] = { -x1, 0.0f, x1 };
        float v2[3] = { -x2, 0.0f, x2 };
        float v3[3] = { -x3, 0.0f, x3 };

        float *L = lut_buf + (size_t)g * 81;
        for (int d3 = 0; d3 < 3; d3++) {
            float s3 = v3[d3];
            for (int d2 = 0; d2 < 3; d2++) {
                float s23 = s3 + v2[d2];
                int base23 = d2 * 9 + d3 * 27;
                L[base23 + 0] = s23 + v1[0] + v0[0];
                L[base23 + 1] = s23 + v1[0];
                L[base23 + 2] = s23 + v1[0] + v0[2];
                L[base23 + 3] = s23 + v0[0];
                L[base23 + 4] = s23;
                L[base23 + 5] = s23 + v0[2];
                L[base23 + 6] = s23 + v1[2] + v0[0];
                L[base23 + 7] = s23 + v1[2];
                L[base23 + 8] = s23 + v1[2] + v0[2];
            }
        }
    }
}

/* Inner row dot via precomputed 81-entry LUT — 0 FP multiplies! */
static inline float tmac_row_dot_lut(const uint8_t *row_p, const float *lut_base, int n_g) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const float *L = lut_base;
    int g = 0;
    for (; g + 3 < n_g; g += 4) {
        a0 += L[0 * 81 + row_p[g + 0]];
        a1 += L[1 * 81 + row_p[g + 1]];
        a2 += L[2 * 81 + row_p[g + 2]];
        a3 += L[3 * 81 + row_p[g + 3]];
        L += 4 * 81;
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (; g < n_g; g++) {
        acc += L[row_p[g]];
        L += 81;
    }
    return acc;
}

/* 4-row simultaneous T-MAC LUT sweep: 4x LUT cache-line reuse, 0 inner FP muls! */
static inline void tmac_gemv_r4(
    float *out,
    const uint8_t *packed_w,
    const float *row_scales,
    const float *lut_buf,
    int rows,
    int n_groups
) {
    int r = 0;
#ifndef __wasm__
    #pragma omp parallel for schedule(static) if((size_t)rows * (size_t)n_groups >= (1u << 18))
#endif
    for (int rb = 0; rb < (rows >> 2); rb++) {
        int rr = rb << 2;
        const uint8_t *p0 = packed_w + (size_t)(rr + 0) * (size_t)n_groups;
        const uint8_t *p1 = packed_w + (size_t)(rr + 1) * (size_t)n_groups;
        const uint8_t *p2 = packed_w + (size_t)(rr + 2) * (size_t)n_groups;
        const uint8_t *p3 = packed_w + (size_t)(rr + 3) * (size_t)n_groups;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const float *L = lut_buf;
        for (int g = 0; g < n_groups; g++, L += 81) {
            a0 += L[p0[g]];
            a1 += L[p1[g]];
            a2 += L[p2[g]];
            a3 += L[p3[g]];
        }
        out[rr + 0] = a0 * row_scales[rr + 0];
        out[rr + 1] = a1 * row_scales[rr + 1];
        out[rr + 2] = a2 * row_scales[rr + 2];
        out[rr + 3] = a3 * row_scales[rr + 3];
    }
    r = (rows & ~3);
    for (; r < rows; r++) {
        const uint8_t *row_p = packed_w + (size_t)r * (size_t)n_groups;
        out[r] = tmac_row_dot_lut(row_p, lut_buf, n_groups) * row_scales[r];
    }
}

XENO_EXPORT void tmac_lut_gemv_f32(
    float *out,
    const float *x,
    const uint8_t *packed_w,
    const float *row_scales,
    int rows,
    int cols,
    float *lut_buf
) {
    if (!out || !x || !packed_w || !row_scales || !lut_buf || rows <= 0 || cols <= 0) return;
    int n_groups = (cols + 3) / 4;
    tmac_build_lut(x, cols, lut_buf);
    tmac_gemv_r4(out, packed_w, row_scales, lut_buf, rows, n_groups);
}

/* =========================================================================
 * 4. SwiGLU FFN: dense FP32 AVX-512F vs dynamic 50% sparse (T-MAC W_up sketch
 *    * down_col_norms top-k selection + column-major W_down^T contiguous axpy)
 * ========================================================================= */

static inline float dot_f32(const float *a, const float *b, int n) {
#if defined(__AVX512F__) && !defined(__wasm__)
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 15 < n; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
#endif
}

static inline void axpy_f32(float *dst, float alpha, const float *src, int n) {
#if defined(__AVX512F__) && !defined(__wasm__)
    __m512 va = _mm512_set1_ps(alpha);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 d = _mm512_loadu_ps(dst + i);
        __m512 s = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(va, s, d));
    }
    for (; i < n; i++) dst[i] += alpha * src[i];
#else
    for (int i = 0; i < n; i++) dst[i] += alpha * src[i];
#endif
}

static inline void axpy4_f32(
    float *dst,
    float a0, const float *s0,
    float a1, const float *s1,
    float a2, const float *s2,
    float a3, const float *s3,
    int n
) {
#if defined(__AVX512F__) && !defined(__wasm__)
    __m512 va0 = _mm512_set1_ps(a0);
    __m512 va1 = _mm512_set1_ps(a1);
    __m512 va2 = _mm512_set1_ps(a2);
    __m512 va3 = _mm512_set1_ps(a3);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 d = _mm512_loadu_ps(dst + i);
        d = _mm512_fmadd_ps(va0, _mm512_loadu_ps(s0 + i), d);
        d = _mm512_fmadd_ps(va1, _mm512_loadu_ps(s1 + i), d);
        d = _mm512_fmadd_ps(va2, _mm512_loadu_ps(s2 + i), d);
        d = _mm512_fmadd_ps(va3, _mm512_loadu_ps(s3 + i), d);
        _mm512_storeu_ps(dst + i, d);
    }
    for (; i < n; i++) {
        dst[i] += a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
    }
#else
    for (int i = 0; i < n; i++) {
        dst[i] += a0 * s0[i] + a1 * s1[i] + a2 * s2[i] + a3 * s3[i];
    }
#endif
}

/* Dense reference SwiGLU: out = (silu(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T
 * Shapes: w_gate [inter, hidden], w_up [inter, hidden], w_down_t [inter, hidden]. */
XENO_EXPORT void swiglu_dense_ffn_f32(
    float *out,
    const float *x,
    const float *w_gate,
    const float *w_up,
    const float *w_down_t,
    int inter,
    int hidden
) {
    if (!out || !x || !w_gate || !w_up || !w_down_t || inter <= 0 || hidden <= 0) return;
    for (int d = 0; d < hidden; d++) out[d] = 0.0f;

    int j = 0;
    for (; j + 3 < inter; j += 4) {
        size_t o0 = (size_t)(j + 0) * (size_t)hidden;
        size_t o1 = (size_t)(j + 1) * (size_t)hidden;
        size_t o2 = (size_t)(j + 2) * (size_t)hidden;
        size_t o3 = (size_t)(j + 3) * (size_t)hidden;
        float h0 = x_silu(dot_f32(w_gate + o0, x, hidden)) * dot_f32(w_up + o0, x, hidden);
        float h1 = x_silu(dot_f32(w_gate + o1, x, hidden)) * dot_f32(w_up + o1, x, hidden);
        float h2 = x_silu(dot_f32(w_gate + o2, x, hidden)) * dot_f32(w_up + o2, x, hidden);
        float h3 = x_silu(dot_f32(w_gate + o3, x, hidden)) * dot_f32(w_up + o3, x, hidden);
        axpy4_f32(out, h0, w_down_t + o0, h1, w_down_t + o1, h2, w_down_t + o2, h3, w_down_t + o3, hidden);
    }
    for (; j < inter; j++) {
        size_t off = (size_t)j * (size_t)hidden;
        float g = dot_f32(w_gate + off, x, hidden);
        float u = dot_f32(w_up + off, x, hidden);
        float h = x_silu(g) * u;
        axpy_f32(out, h, w_down_t + off, hidden);
    }
}

/* Iterative O(inter) quickselect placing top-k largest scores_buf[idx[i]] in idx[0..k-1]. */
static void quickselect_top_k_desc(
    int32_t *idx,
    const float *scores,
    int n,
    int k
) {
    if (k <= 0 || k >= n) return;
    int left = 0, right = n - 1;
    int target = k - 1;
    while (left < right) {
        int mid = left + ((right - left) >> 1);
        float pivot = scores[idx[mid]];
        int i = left, j = right;
        while (i <= j) {
            while (scores[idx[i]] > pivot) i++;
            while (scores[idx[j]] < pivot) j--;
            if (i <= j) {
                int32_t tmp = idx[i];
                idx[i] = idx[j];
                idx[j] = tmp;
                i++;
                j--;
            }
        }
        if (target <= j) right = j;
        else if (target >= i) left = i;
        else break;
    }
}

XENO_EXPORT void swiglu_sparse_ffn_f32(
    float *out,
    const float *x,
    const float *w_gate,
    const uint8_t *up_tmac,
    const float *up_scales,
    const float *down_col_norms,
    const float *w_down_t,
    int inter,
    int hidden,
    float keep_ratio,
    float *lut_buf,
    float *scores_buf,
    int32_t *idx_buf
) {
    if (!out || !x || !w_gate || !up_tmac || !up_scales || !down_col_norms ||
        !w_down_t || !lut_buf || !scores_buf || !idx_buf || inter <= 0 || hidden <= 0) return;

    int k = (int)((float)inter * keep_ratio + 0.5f);
    if (k < 1) k = 1;
    if (k > inter) k = inter;

    int n_groups = (hidden + 3) / 4;
    tmac_build_lut(x, hidden, lut_buf);

    /* Stage 1: 4-row simultaneous zero-FP-mul T-MAC sketch of W_up x. */
    float u_cache[4096];
    int use_cache = (inter <= 4096);
    float *u_dst = use_cache ? u_cache : scores_buf;

    tmac_gemv_r4(u_dst, up_tmac, up_scales, lut_buf, inter, n_groups);
    for (int j = 0; j < inter; j++) {
        scores_buf[j] = x_fabsf(u_dst[j]) * down_col_norms[j];
        idx_buf[j] = j;
    }

    /* Stage 2: O(inter) top-k selection (zero malloc). */
    quickselect_top_k_desc(idx_buf, scores_buf, inter, k);

    /* Stage 3: Evaluate W_gate + contiguous AVX-512F W_down^T axpy4 ONLY for kept k neurons. */
    for (int d = 0; d < hidden; d++) out[d] = 0.0f;
    int t = 0;
    if (use_cache) {
        for (; t + 3 < k; t += 4) {
            int j0 = idx_buf[t + 0], j1 = idx_buf[t + 1];
            int j2 = idx_buf[t + 2], j3 = idx_buf[t + 3];
            size_t o0 = (size_t)j0 * (size_t)hidden;
            size_t o1 = (size_t)j1 * (size_t)hidden;
            size_t o2 = (size_t)j2 * (size_t)hidden;
            size_t o3 = (size_t)j3 * (size_t)hidden;
            float h0 = x_silu(dot_f32(w_gate + o0, x, hidden)) * u_cache[j0];
            float h1 = x_silu(dot_f32(w_gate + o1, x, hidden)) * u_cache[j1];
            float h2 = x_silu(dot_f32(w_gate + o2, x, hidden)) * u_cache[j2];
            float h3 = x_silu(dot_f32(w_gate + o3, x, hidden)) * u_cache[j3];
            axpy4_f32(out, h0, w_down_t + o0, h1, w_down_t + o1, h2, w_down_t + o2, h3, w_down_t + o3, hidden);
        }
        for (; t < k; t++) {
            int j = idx_buf[t];
            size_t off = (size_t)j * (size_t)hidden;
            float h = x_silu(dot_f32(w_gate + off, x, hidden)) * u_cache[j];
            axpy_f32(out, h, w_down_t + off, hidden);
        }
    } else {
        for (; t < k; t++) {
            int j = idx_buf[t];
            size_t off = (size_t)j * (size_t)hidden;
            float g = dot_f32(w_gate + off, x, hidden);
            const uint8_t *row_p = up_tmac + (size_t)j * (size_t)n_groups;
            float u = tmac_row_dot_lut(row_p, lut_buf, n_groups) * up_scales[j];
            float h = x_silu(g) * u;
            axpy_f32(out, h, w_down_t + off, hidden);
        }
    }
}

/* =========================================================================
 * 5. Zero-FLOP O(1) FNV-1a Rolling N-gram Suffix Speculator
 *    Flat caller-supplied open-addressing hash table (ht_cap power of 2).
 *    Zero malloc, identical output on native x86-64 and zero-import WASM32.
 * ========================================================================= */

static inline uint32_t fnv1a_ngram(const int32_t *toks, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        uint32_t t = (uint32_t)toks[i];
        h ^= (t & 0xFFu);         h *= 16777619u;
        h ^= ((t >> 8) & 0xFFu);  h *= 16777619u;
        h ^= ((t >> 16) & 0xFFu); h *= 16777619u;
        h ^= ((t >> 24) & 0xFFu); h *= 16777619u;
    }
    return h;
}

XENO_EXPORT void suffix_spec_build(
    const int32_t *corpus,
    int corpus_len,
    int min_match,
    uint32_t *ht_keys,
    int32_t *ht_vals,
    int ht_cap
) {
    if (!corpus || !ht_keys || !ht_vals || ht_cap <= 0 || min_match <= 0) return;
    if ((ht_cap & (ht_cap - 1)) != 0) return;
    uint32_t mask = (uint32_t)(ht_cap - 1);

    for (int i = 0; i < ht_cap; i++) {
        ht_keys[i] = 0u;
        ht_vals[i] = -1;
    }
    if (corpus_len <= min_match) return;

    int max_entries = ht_cap - (ht_cap >> 2); /* cap load at 75% */
    int inserted = 0;
    /* Insert newest positions first so probe chains prioritize recent matches. */
    for (int pos = corpus_len - 1; pos >= min_match && inserted < max_entries; pos--) {
        uint32_t h = fnv1a_ngram(corpus + (pos - min_match), min_match);
        uint32_t slot = h & mask;
        while (ht_vals[slot] != -1) {
            slot = (slot + 1u) & mask;
        }
        ht_keys[slot] = h;
        ht_vals[slot] = pos;
        inserted++;
    }
}

XENO_EXPORT int32_t suffix_spec_query(
    const int32_t *corpus,
    int corpus_len,
    const int32_t *prompt,
    int prompt_len,
    int min_match,
    int max_match,
    int max_k,
    int32_t *out_draft,
    const uint32_t *ht_keys,
    const int32_t *ht_vals,
    int ht_cap
) {
    if (!corpus || !prompt || !out_draft || !ht_keys || !ht_vals) return 0;
    if (ht_cap <= 0 || (ht_cap & (ht_cap - 1)) != 0) return 0;
    if (min_match <= 0 || max_k <= 0 || prompt_len < min_match || corpus_len <= min_match) return 0;
    if (max_match < min_match) max_match = min_match;
    if (max_match > prompt_len) max_match = prompt_len;

    uint32_t mask = (uint32_t)(ht_cap - 1);
    const int32_t *tail = prompt + (prompt_len - min_match);
    uint32_t h = fnv1a_ngram(tail, min_match);

    int best_len = 0;
    int best_pos = -1;
    uint32_t slot = h & mask;
    int checked = 0;
    int probes = 0;
    const int MAX_CHECKS = 64;
    const int MAX_PROBES = 256;

    while (ht_vals[slot] != -1 && probes < MAX_PROBES && checked < MAX_CHECKS) {
        if (ht_keys[slot] == h) {
            int pos = ht_vals[slot];
            if (pos >= min_match && pos < corpus_len) {
                /* Verify exact min_match tail (0 false positives) */
                int ok = 1;
                for (int k = 1; k <= min_match; k++) {
                    if (corpus[pos - k] != prompt[prompt_len - k]) {
                        ok = 0;
                        break;
                    }
                }
                if (ok) {
                    int mlen = min_match;
                    int lim = max_match;
                    if (pos < lim) lim = pos;
                    while (mlen < lim &&
                           corpus[pos - 1 - mlen] == prompt[prompt_len - 1 - mlen]) {
                        mlen++;
                    }
                    if (mlen > best_len || (mlen == best_len && pos > best_pos)) {
                        best_len = mlen;
                        best_pos = pos;
                    }
                    checked++;
                }
            }
        }
        slot = (slot + 1u) & mask;
        probes++;
    }

    if (best_pos < 0 || best_pos >= corpus_len) return 0;
    int avail = corpus_len - best_pos;
    int n_draft = (avail < max_k) ? avail : max_k;
    for (int i = 0; i < n_draft; i++) {
        out_draft[i] = corpus[best_pos + i];
    }
    return (int32_t)n_draft;
}

XENO_EXPORT int32_t suffix_spec_draft(
    const int32_t *corpus,
    int corpus_len,
    const int32_t *prompt,
    int prompt_len,
    int min_match,
    int max_match,
    int max_k,
    int32_t *out_draft,
    uint32_t *ht_keys,
    int32_t *ht_vals,
    int ht_cap
) {
    suffix_spec_build(corpus, corpus_len, min_match, ht_keys, ht_vals, ht_cap);
    return suffix_spec_query(
        corpus, corpus_len, prompt, prompt_len,
        min_match, max_match, max_k, out_draft,
        ht_keys, ht_vals, ht_cap
    );
}
