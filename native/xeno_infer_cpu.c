/* xeno_infer_cpu.c — Portable Zero-Dependency C11 Inference Engine for .xeno v1 & v2
 *
 * Supports:
 *   - .xeno v1 (XENOV1\0\0, 64B header): exact parity with native/xeno_infer_engine.cu
 *     (B243 640-SG + INT8 act quant + LayerNorm + MHA KV-cache + B9 Lean 4 quintic GELU
 *      + BF16 tied LM head + XENO-BUCKET-IEEE exact-bucket LM head + B6 Freivalds tag)
 *   - .xeno v2 (XENOV2\0\0, 96B header): universal modern LLM container
 *     (Qwen2.5 / SmolLM2 / Llama-3 / LFM2: RMSNorm + RoPE + GQA + SwiGLU + compact
 *      1.60 bpp B243 for arbitrary dims + optional QKV bias + tied/untied BF16 LM head
 *      + XENO-BUCKET-IEEE exact-bucket LM head)
 *
 * Build (portable x86_64 & aarch64, zero SIMD SIGILL risk):
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror native/xeno_infer_cpu.c -lm -o native/xeno_infer_cpu
 */
#define _POSIX_C_SOURCE 200809L

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define B243_SG       640u
#define CRC32C_POLY   0x82F63B78u
#define M61           ((1ULL << 61) - 1ULL)
#define SEED_V1       0x58454E4F5631ULL
#define SEED_V2       0x58454E4F5632ULL
#define SEED_B6_LOGIT 0x58454E4F5636ULL
#define SEED_BKT_F61  0x58454E4F424B54ULL

#define BUCKET_E_LO   224
#define BUCKET_E_HI   287
#define BUCKET_N      64

#define V2_FLAG_UNTIED_LM_HEAD 1u
#define V2_FLAG_HAS_QKV_BIAS   2u

typedef struct {
    char     magic[8];            /* "XENOV1\0\0" */
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t max_seq;
    uint32_t profile;             /* 1 = B243-DP4A + B9 Lean4 */
    uint32_t payload_crc32c;
    uint64_t payload_freivalds61;
    uint64_t payload_bytes;
    uint64_t reserved;
} XenoHeaderV1;
_Static_assert(sizeof(XenoHeaderV1) == 64, "XenoHeaderV1 must be 64 bytes");

typedef struct {
    char     magic[8];            /* "XENOV2\0\0" */
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_ff;
    uint32_t max_seq;
    uint32_t profile;             /* 2 = B243 compact + RMSNorm + RoPE + GQA + SwiGLU */
    uint32_t flags;               /* bit0=untied_lm_head, bit1=has_qkv_bias */
    uint32_t payload_crc32c;
    float    rms_eps;
    float    rope_theta;
    uint64_t payload_freivalds61;
    uint64_t payload_bytes;
    uint64_t reserved0;
    uint64_t reserved1;
    uint64_t reserved2;
} XenoHeaderV2;
_Static_assert(sizeof(XenoHeaderV2) == 96, "XenoHeaderV2 must be 96 bytes");

static int8_t g_lut243_pm[5][256];
static uint32_t g_crc32c_tbl[256];

/* ---------- Timing & Portable Helpers ---------- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static void init_tables(void) {
    for (uint32_t b = 0; b < 256u; ++b) {
        uint32_t q = b;
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t d = (q * 3u) >> 8;
            q = (q * 3u) & 255u;
            g_lut243_pm[nd][b] = (int8_t)((int)d - 1);
        }
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (CRC32C_POLY & (0u - (c & 1u)));
        }
        g_crc32c_tbl[i] = c;
    }
}

static uint32_t host_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = g_crc32c_tbl[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

static inline uint64_t addmod61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= M61) ? (s - M61) : s;
}

/* Exact (a * b) mod (2^61 - 1), portable 30/31-bit split (zero __uint128_t). */
static inline uint64_t mulmod61(uint64_t a, uint64_t b) {
    const uint64_t mask30 = (1ULL << 30) - 1ULL;
    uint64_t a0 = a & mask30, a1 = a >> 30;
    uint64_t b0 = b & mask30, b1 = b >> 30;
    uint64_t p0 = a0 * b0;
    uint64_t p1 = a0 * b1 + a1 * b0;
    uint64_t p2 = a1 * b1;

    uint64_t res = (p0 & M61) + (p0 >> 61);
    if (res >= M61) res -= M61;

    uint64_t m1 = ((p1 & ((1ULL << 31) - 1ULL)) << 30) + (p1 >> 31);
    m1 = (m1 & M61) + (m1 >> 61);
    if (m1 >= M61) m1 -= M61;
    res = addmod61(res, m1);

    uint64_t m2 = ((p2 & 1ULL) << 60) + (p2 >> 1);
    m2 = (m2 & M61) + (m2 >> 61);
    if (m2 >= M61) m2 -= M61;
    return addmod61(res, m2);
}

static inline uint64_t pow2mod61(int e) {
    int m = e % 61;
    if (m < 0) m += 61;
    return 1ULL << m;
}

static inline uint64_t mod61_from_i64(int64_t v) {
    if (v >= 0) {
        uint64_t u = (uint64_t)v;
        uint64_t r = (u & M61) + (u >> 61);
        return (r >= M61) ? (r - M61) : r;
    }
    uint64_t mag = (~(uint64_t)v) + 1ULL;
    uint64_t r = (mag & M61) + (mag >> 61);
    if (r >= M61) r -= M61;
    return (r == 0ULL) ? 0ULL : (M61 - r);
}

static uint64_t host_freivalds61_u32(const uint8_t *data, size_t len, uint64_t seed) {
    size_t n_words = len / 4u;
    uint64_t r = (seed ^ 0x9E3779B97F4A7C15ULL) % M61;
    if (r == 0ULL) r = 1315423911ULL;
    uint64_t h = 0ULL, pr = 1ULL;
    for (size_t i = 0; i < n_words; ++i) {
        uint32_t w = 0u;
        memcpy(&w, data + i * 4u, 4);
        h = addmod61(h, mulmod61((uint64_t)w + 1ULL, pr));
        pr = mulmod61(pr, r);
    }
    return h;
}

static uint64_t freivalds_logits_tag(const float *logits, int n, uint64_t seed) {
    int lim = (n < 4096) ? n : 4096;
    uint64_t r = (seed ^ 0x9E3779B97F4A7C15ULL) % M61;
    if (r == 0ULL) r = 1315423911ULL;
    uint64_t h = 0ULL, pr = 1ULL;
    for (int i = 0; i < lim; ++i) {
        uint32_t u = 0u;
        memcpy(&u, &logits[i], 4);
        h = addmod61(h, mulmod61((uint64_t)u + 1ULL, pr));
        pr = mulmod61(pr, r);
    }
    return h;
}

static inline size_t bpr_v2(size_t cols) {
    return (cols + 4u) / 5u;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n > 0 ? n : 1, sz > 0 ? sz : 1);
    if (!p) {
        fprintf(stderr, "OOM allocating %zu x %zu bytes\n", n, sz);
        exit(1);
    }
    return p;
}

/* ---------- XENO-BUCKET-IEEE Exact Arithmetic ---------- */

static double exact_buckets_to_fp(int64_t *all, int n_b, int exp_shift, int prec, int is_f32) {
    for (int i = 0; i < n_b - 1; ++i) {
        int64_t v = all[i];
        if (v > 1 || v < -1) {
            int64_t q = v / 2;
            all[i] = v - q * 2;
            all[i + 1] += q;
        }
    }
    int hi = n_b - 1;
    while (hi >= 0 && all[hi] == 0) hi--;
    if (hi < 0) return 0.0;
    int neg = (all[hi] < 0);
    if (neg) {
        for (int i = 0; i <= hi; ++i) all[i] = -all[i];
    }
    for (int i = 0; i < hi; ++i) {
        while (all[i] < 0) {
            all[i] += 2;
            all[i + 1] -= 1;
        }
        if (all[i] >= 2) {
            int64_t q = all[i] / 2;
            all[i] -= q * 2;
            all[i + 1] += q;
        }
    }
    while (all[hi] >= 2 && hi + 1 < n_b) {
        int64_t q = all[hi] / 2;
        all[hi] -= q * 2;
        all[hi + 1] += q;
        hi++;
    }
    while (hi >= 0 && all[hi] == 0) hi--;
    if (hi < 0) return 0.0;

    int e_msb = hi + exp_shift;
    int eff_prec = prec;
    if (is_f32) {
        if (e_msb > 127) return neg ? -HUGE_VAL : HUGE_VAL;
        if (e_msb < -126) eff_prec = 24 - (-126 - e_msb);
        if (eff_prec < 0) return neg ? -0.0 : 0.0;
        if (eff_prec == 0) {
            int sticky = 0;
            for (int idx = hi - 1; idx >= 0; --idx) {
                if (all[idx] != 0) { sticky = 1; break; }
            }
            double mag = sticky ? ldexp(1.0, -149) : 0.0;
            return neg ? -mag : mag;
        }
    }

    uint64_t mant = 0ULL;
    for (int k = 0; k < eff_prec; ++k) {
        int idx = hi - k;
        mant = (mant << 1) | (uint64_t)((idx >= 0) ? all[idx] : 0);
    }
    int r_idx = hi - eff_prec;
    int rbit = (r_idx >= 0) ? (int)all[r_idx] : 0;
    int sticky = 0;
    for (int idx = r_idx - 1; idx >= 0; --idx) {
        if (all[idx] != 0) { sticky = 1; break; }
    }
    if (rbit && (sticky || (mant & 1ULL))) mant++;
    double mag = ldexp((double)mant, e_msb - (eff_prec - 1));
    return neg ? -mag : mag;
}

static double kulisch_512_cpu(const float *vals, int n) {
    int64_t buckets[320];
    memset(buckets, 0, sizeof(buckets));
    double nonfin = 0.0;
    int has_nonfin = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &vals[i], 4);
        uint32_t s = u >> 31;
        uint32_t e = (u >> 23) & 0xFFu;
        uint32_t m = u & 0x7FFFFFu;
        if (e == 0u && m != 0u) {
            /* FP32 subnormal: (-1)^s * m * 2^-149 = (-1)^s * m * 2^(1 - 150) */
            int64_t sig = s ? -((int64_t)m) : (int64_t)m;
            buckets[1] += sig;
        } else if (e > 0u && e < 255u) {
            int64_t sig = s ? -((int64_t)(0x800000u | m)) : (int64_t)(0x800000u | m);
            buckets[e] += sig;
        } else if (e == 255u) {
            has_nonfin = 1;
            nonfin += (double)vals[i];
        }
    }
    double acc = exact_buckets_to_fp(buckets, 320, -150, 53, 0);
    return has_nonfin ? (acc + nonfin) : acc;
}

static void bf16_split_act(uint16_t *x_u16, int8_t *x_sign, int8_t *x_mant,
                           uint8_t *x_exp, const float *h, int cols) {
    for (int i = 0; i < cols; ++i) {
        uint16_t b = f32_to_bf16_rn(h[i]);
        x_u16[i] = b;
        uint8_t e = (uint8_t)((b >> 7) & 0xFFu);
        int s = (b >> 15) ? -1 : 1;
        int m = (int)(b & 0x7Fu);
        x_exp[i] = e;
        if (e > 0u && e < 255u) {
            x_sign[i] = (int8_t)s;
            x_mant[i] = (int8_t)(s * m);
        } else {
            x_sign[i] = 0;
            x_mant[i] = 0;
        }
    }
}

static void lm_head_bucket_exact_row(float *out_logit, uint64_t *out_m61,
                                     const uint16_t *wrow,
                                     const uint16_t *x_u16,
                                     const int8_t *x_sign,
                                     const int8_t *x_mant,
                                     const uint8_t *x_exp,
                                     int cols, int reverse_order) {
    int64_t buck[BUCKET_N];
    int64_t exc_buck[600];
    memset(buck, 0, sizeof(buck));
    int has_exc = 0;
    int has_nonfin = 0;
    double nonfin = 0.0;

    for (int idx = 0; idx < cols; ++idx) {
        int c = reverse_order ? (cols - 1 - idx) : idx;
        uint16_t wu = wrow[c];
        uint16_t xu = x_u16[c];
        uint8_t ew = (uint8_t)((wu >> 7) & 0xFFu);
        uint8_t ex = x_exp[c];
        if (ew > 0u && ew < 255u && ex > 0u && ex < 255u) {
            int esum = (int)ew + (int)ex;
            if (esum >= BUCKET_E_LO && esum <= BUCKET_E_HI) {
                int ws = (wu >> 15) ? -1 : 1;
                int wm = ws * (int)(wu & 0x7Fu);
                int xs = (int)x_sign[c];
                int xm = (int)x_mant[c];
                int prod = 16384 * (ws * xs) + 128 * (ws * xm + xs * wm) + (wm * xm);
                buck[esum - BUCKET_E_LO] += (int64_t)prod;
            } else {
                if (!has_exc) { memset(exc_buck, 0, sizeof(exc_buck)); has_exc = 1; }
                int mw = (wu >> 15) ? -(128 + (int)(wu & 0x7Fu)) : (128 + (int)(wu & 0x7Fu));
                int mx = (xu >> 15) ? -(128 + (int)(xu & 0x7Fu)) : (128 + (int)(xu & 0x7Fu));
                exc_buck[esum] += (int64_t)mw * (int64_t)mx;
            }
        } else if (ew == 255u || ex == 255u) {
            has_nonfin = 1;
            nonfin += (double)bf16_to_f32(wu) * (double)bf16_to_f32(xu);
        } else if ((wu & 0x7FFFu) != 0u && (xu & 0x7FFFu) != 0u) {
            /* Exact finite subnormal/normal product: val = m * 2^(e_eff - 134) */
            if (!has_exc) { memset(exc_buck, 0, sizeof(exc_buck)); has_exc = 1; }
            int ew_eff = (ew == 0u) ? 1 : (int)ew;
            int ex_eff = (ex == 0u) ? 1 : (int)ex;
            int mag_w = (ew == 0u ? 0 : 128) + (int)(wu & 0x7Fu);
            int mag_x = (ex == 0u ? 0 : 128) + (int)(xu & 0x7Fu);
            int mw = (wu >> 15) ? -mag_w : mag_w;
            int mx = (xu >> 15) ? -mag_x : mag_x;
            exc_buck[ew_eff + ex_eff] += (int64_t)mw * (int64_t)mx;
        }
    }

    uint64_t hm = 0ULL;
    if (out_m61) {
        for (int bi = 0; bi < BUCKET_N; ++bi) {
            if (buck[bi] != 0) {
                hm = addmod61(hm, mulmod61(mod61_from_i64(buck[bi]), pow2mod61(bi + BUCKET_E_LO)));
            }
        }
        if (has_exc) {
            for (int es = 2; es <= 508; ++es) {
                if (exc_buck[es] != 0) {
                    hm = addmod61(hm, mulmod61(mod61_from_i64(exc_buck[es]), pow2mod61(es)));
                }
            }
        }
    }

    double acc;
    if (has_exc) {
        for (int bi = 0; bi < BUCKET_N; ++bi) {
            exc_buck[BUCKET_E_LO + bi] += buck[bi];
        }
        acc = exact_buckets_to_fp(exc_buck, 600, -268, 24, 1);
    } else {
        int64_t all[BUCKET_N + 64];
        memset(all, 0, sizeof(all));
        memcpy(all, buck, sizeof(buck));
        acc = exact_buckets_to_fp(all, BUCKET_N + 64, BUCKET_E_LO - 268, 24, 1);
    }
    if (has_nonfin) acc += nonfin;
    *out_logit = (float)acc;
    if (out_m61) *out_m61 = hm;
}

static void lm_head_bucket_exact(float *logits, const uint16_t *emb,
                                 uint16_t *x_u16, int8_t *x_sign, int8_t *x_mant, uint8_t *x_exp,
                                 const float *h, int vocab, int d_model) {
    bf16_split_act(x_u16, x_sign, x_mant, x_exp, h, d_model);
    for (int r = 0; r < vocab; ++r) {
        lm_head_bucket_exact_row(&logits[r], NULL, emb + (size_t)r * (size_t)d_model,
                                 x_u16, x_sign, x_mant, x_exp, d_model, 0);
    }
}

static void lm_head_bf16(float *logits, const uint16_t *emb, const float *h, int vocab, int d_model) {
    for (int r = 0; r < vocab; ++r) {
        const uint16_t *wrow = emb + (size_t)r * (size_t)d_model;
        float acc = 0.0f;
        for (int c = 0; c < d_model; ++c) {
            acc += bf16_to_f32(wrow[c]) * h[c];
        }
        logits[r] = acc;
    }
}

static void run_exact_bucket_certs(const uint16_t *emb, int vocab, int d_model,
                                   const float *h_last,
                                   double *out_max_diff, double *out_kulisch_err,
                                   int *out_det_diffs, int *out_f61_honest, int *out_f61_tamper_rej) {
    int n_chk = (vocab < 256) ? vocab : 256;
    int n_f61 = (vocab < 64) ? vocab : 64;

    const float kvals[3] = {1.0e18f, 3.1415927f, -1.0e18f};
    double kout = kulisch_512_cpu(kvals, 3);
    *out_kulisch_err = fabs((double)((float)kout) - (double)3.1415927f);

    uint16_t *xu = (uint16_t *)xcalloc((size_t)d_model, sizeof(uint16_t));
    int8_t *xs = (int8_t *)xcalloc((size_t)d_model, sizeof(int8_t));
    int8_t *xm = (int8_t *)xcalloc((size_t)d_model, sizeof(int8_t));
    uint8_t *xe = (uint8_t *)xcalloc((size_t)d_model, sizeof(uint8_t));
    float *yf = (float *)xcalloc((size_t)n_chk, sizeof(float));
    float *yr = (float *)xcalloc((size_t)n_chk, sizeof(float));
    uint64_t *hm = (uint64_t *)xcalloc((size_t)n_chk, sizeof(uint64_t));
    bf16_split_act(xu, xs, xm, xe, h_last, d_model);

    int diffs = 0;
    double max_diff = 0.0;
    for (int r = 0; r < n_chk; ++r) {
        const uint16_t *wrow = emb + (size_t)r * (size_t)d_model;
        lm_head_bucket_exact_row(&yf[r], &hm[r], wrow, xu, xs, xm, xe, d_model, 0);
        lm_head_bucket_exact_row(&yr[r], NULL,   wrow, xu, xs, xm, xe, d_model, 1);
        uint32_t u0, u1;
        memcpy(&u0, &yf[r], 4);
        memcpy(&u1, &yr[r], 4);
        if (u0 != u1) diffs++;

        double ref = 0.0;
        for (int c = 0; c < d_model; ++c) {
            ref += (double)bf16_to_f32(wrow[c]) * (double)bf16_to_f32(xu[c]);
        }
        double d = fabs((double)yf[r] - ref);
        if (d > max_diff) max_diff = d;
    }
    *out_det_diffs = diffs;
    *out_max_diff = max_diff;

    uint64_t rr = (SEED_BKT_F61 ^ 0x9E3779B97F4A7C15ULL) % M61;
    if (rr == 0ULL) rr = 1315423911ULL;
    uint64_t pr = 1ULL, lhs = 0ULL, rhs = 0ULL, r0 = 1ULL;
    for (int r = 0; r < n_f61; ++r) {
        if (r == 0) r0 = pr;
        lhs = addmod61(lhs, mulmod61(pr, hm[r]));
        const uint16_t *wrow = emb + (size_t)r * (size_t)d_model;
        uint64_t row_m61 = 0ULL;
        for (int c = 0; c < d_model; ++c) {
            uint16_t wu = wrow[c], xuc = xu[c];
            int ew = (int)((wu >> 7) & 0xFFu);
            int ex = (int)((xuc >> 7) & 0xFFu);
            if (ew < 255 && ex < 255 && (wu & 0x7FFFu) != 0u && (xuc & 0x7FFFu) != 0u) {
                int ew_eff = (ew == 0) ? 1 : ew;
                int ex_eff = (ex == 0) ? 1 : ex;
                int mag_w = (ew == 0 ? 0 : 128) + (int)(wu & 0x7Fu);
                int mag_x = (ex == 0 ? 0 : 128) + (int)(xuc & 0x7Fu);
                int mw = (wu >> 15) ? -mag_w : mag_w;
                int mx = (xuc >> 15) ? -mag_x : mag_x;
                row_m61 = addmod61(row_m61, mulmod61(mod61_from_i64((int64_t)mw * (int64_t)mx), pow2mod61(ew_eff + ex_eff)));
            }
        }
        rhs = addmod61(rhs, mulmod61(pr, row_m61));
        pr = mulmod61(pr, rr);
    }
    uint64_t lhs_bad = addmod61(lhs, mulmod61(r0, 1ULL));
    *out_f61_honest = (lhs == rhs) ? 1 : 0;
    *out_f61_tamper_rej = (lhs_bad != rhs) ? 1 : 0;

    free(xu); free(xs); free(xm); free(xe); free(yf); free(yr); free(hm);
}

/* ---------- Core Ops (B243, Norm, Activations, Sampling) ---------- */

static float quant_act_i8(int8_t *xq, const float *x, int cols) {
    float amax = 0.0f;
    for (int i = 0; i < cols; ++i) {
        float av = fabsf(x[i]);
        if (av > amax) amax = av;
    }
    float sc = amax / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < cols; ++i) {
        int q = (int)lrintf(x[i] * inv_sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[i] = (int8_t)q;
    }
    return sc;
}

/* v1 B243 640-super-group matvec (exact layout match with xeno_infer_engine.cu). */
static void b243_v1_gemv(float *out, const uint32_t *pk, const float *sc,
                         const int8_t *xq, float x_sc, int rows, int cols) {
    int n_sg = cols / (int)B243_SG;
    for (int r = 0; r < rows; ++r) {
        const uint32_t *rp = pk + (size_t)r * (size_t)n_sg * 32u;
        int32_t acc = 0;
        for (int sg = 0; sg < n_sg; ++sg) {
            const int8_t *xsg = xq + (size_t)sg * (size_t)B243_SG;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t p4 = rp[sg * 32 + lane];
                uint32_t b0 =  p4        & 0xFFu;
                uint32_t b1 = (p4 >>  8) & 0xFFu;
                uint32_t b2 = (p4 >> 16) & 0xFFu;
                uint32_t b3 = (p4 >> 24) & 0xFFu;
                for (int nd = 0; nd < 5; ++nd) {
                    int base = (nd * 32 + lane) * 4;
                    acc += (int32_t)g_lut243_pm[nd][b0] * (int32_t)xsg[base + 0];
                    acc += (int32_t)g_lut243_pm[nd][b1] * (int32_t)xsg[base + 1];
                    acc += (int32_t)g_lut243_pm[nd][b2] * (int32_t)xsg[base + 2];
                    acc += (int32_t)g_lut243_pm[nd][b3] * (int32_t)xsg[base + 3];
                }
            }
        }
        out[r] = (float)acc * sc[r] * x_sc;
    }
}

/* v2 universal compact B243 matvec: 1 byte = 5 trits for arbitrary cols. */
static void b243_v2_gemv(float *out, const uint8_t *pk, const float *sc,
                         const int8_t *xq, float x_sc, int rows, int cols) {
    size_t bpr = bpr_v2((size_t)cols);
    int full_bytes = cols / 5;
    int rem = cols - full_bytes * 5;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rp = pk + (size_t)r * bpr;
        int32_t acc = 0;
        for (int bi = 0; bi < full_bytes; ++bi) {
            uint8_t b = rp[bi];
            int c0 = bi * 5;
            acc += (int32_t)g_lut243_pm[0][b] * (int32_t)xq[c0 + 0];
            acc += (int32_t)g_lut243_pm[1][b] * (int32_t)xq[c0 + 1];
            acc += (int32_t)g_lut243_pm[2][b] * (int32_t)xq[c0 + 2];
            acc += (int32_t)g_lut243_pm[3][b] * (int32_t)xq[c0 + 3];
            acc += (int32_t)g_lut243_pm[4][b] * (int32_t)xq[c0 + 4];
        }
        if (rem > 0) {
            uint8_t b = rp[full_bytes];
            int c0 = full_bytes * 5;
            for (int k = 0; k < rem; ++k) {
                acc += (int32_t)g_lut243_pm[k][b] * (int32_t)xq[c0 + k];
            }
        }
        out[r] = (float)acc * sc[r] * x_sc;
    }
}

static void layernorm(float *out, const float *x, const float *g, const float *b, int n) {
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv_std = 1.0f / sqrtf(var / (float)n + 1.0e-5f);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - mean) * inv_std * g[i] + b[i];
}

static void rmsnorm(float *out, const float *x, const float *g, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv_rms * g[i];
}

static void b9_gelu_inplace(float *x, int n) {
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        float t = 0.200055340257f * v + 0.5f;
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
        x[i] = v * s - 0.01104961f;
    }
}

/* Deterministic xorshift64* PRNG for reproducible sampling. */
static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0ULL) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rng_uniform(uint64_t *st) {
    return (float)((rng_next(st) >> 40) * (1.0 / 16777216.0));
}

typedef struct {
    float p;
    int   id;
} ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    const ProbIdx *pa = (const ProbIdx *)a;
    const ProbIdx *pb = (const ProbIdx *)b;
    if (pb->p > pa->p) return 1;
    if (pb->p < pa->p) return -1;
    return (pa->id < pb->id) ? -1 : ((pa->id > pb->id) ? 1 : 0);
}

static int sample_token(const float *logits, int vocab, float temp, float top_p, uint64_t *rng_st) {
    if (temp <= 1.0e-6f) {
        int best_i = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    ProbIdx *pi = (ProbIdx *)xcalloc((size_t)vocab, sizeof(ProbIdx));
    float sum = 0.0f;
    float inv_t = 1.0f / temp;
    for (int i = 0; i < vocab; ++i) {
        float e = expf((logits[i] - max_l) * inv_t);
        pi[i].p = e;
        pi[i].id = i;
        sum += e;
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < vocab; ++i) pi[i].p *= inv_s;

    int chosen = pi[0].id;
    if (top_p > 0.0f && top_p < 1.0f) {
        qsort(pi, (size_t)vocab, sizeof(ProbIdx), cmp_prob_desc);
        float cum = 0.0f;
        int cutoff = vocab;
        for (int i = 0; i < vocab; ++i) {
            cum += pi[i].p;
            if (cum >= top_p) { cutoff = i + 1; break; }
        }
        float r = rng_uniform(rng_st) * cum;
        float acc = 0.0f;
        chosen = pi[cutoff - 1].id;
        for (int i = 0; i < cutoff; ++i) {
            acc += pi[i].p;
            if (r <= acc) { chosen = pi[i].id; break; }
        }
    } else {
        float r = rng_uniform(rng_st);
        float acc = 0.0f;
        chosen = pi[vocab - 1].id;
        for (int i = 0; i < vocab; ++i) {
            acc += pi[i].p;
            if (r <= acc) { chosen = pi[i].id; break; }
        }
    }
    free(pi);
    return chosen;
}

static int *parse_tokens_csv(const char *csv, int *out_n) {
    int cap = 16, n = 0;
    int *arr = (int *)xcalloc((size_t)cap, sizeof(int));
    const char *p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        char *end = NULL;
        long val = strtol(p, &end, 10);
        if (end == p) break;
        if (n >= cap) {
            cap *= 2;
            arr = (int *)realloc(arr, (size_t)cap * sizeof(int));
            if (!arr) { fprintf(stderr, "OOM\n"); exit(1); }
        }
        arr[n++] = (int)val;
        p = end;
    }
    *out_n = n;
    return arr;
}

/* ---------- .xeno v1 Model Layout & Forward ---------- */

typedef struct {
    const float *ln1_g, *ln1_b;
    const float *qkv_sc; const uint32_t *qkv_pk;
    const float *proj_sc; const uint32_t *proj_pk;
    const float *ln2_g, *ln2_b;
    const float *ff_up_sc; const uint32_t *ff_up_pk;
    const float *ff_dn_sc; const uint32_t *ff_dn_pk;
} LayerViewV1;

static size_t v1_layer_bytes(const XenoHeaderV1 *h) {
    size_t D = h->d_model, F = h->d_ff;
    size_t n_sg_d = D / B243_SG, n_sg_f = F / B243_SG;
    size_t sz = 0u;
    sz += 2u * D * sizeof(float);
    sz += 3u * D * sizeof(float) + 3u * D * n_sg_d * 32u * sizeof(uint32_t);
    sz += D * sizeof(float) + D * n_sg_d * 32u * sizeof(uint32_t);
    sz += 2u * D * sizeof(float);
    sz += F * sizeof(float) + F * n_sg_d * 32u * sizeof(uint32_t);
    sz += D * sizeof(float) + D * n_sg_f * 32u * sizeof(uint32_t);
    return sz;
}

static size_t v1_payload_bytes(const XenoHeaderV1 *h) {
    size_t D = h->d_model;
    return (size_t)h->vocab_size * D * sizeof(uint16_t)
         + (size_t)h->max_seq * D * sizeof(uint16_t)
         + (size_t)h->n_layers * v1_layer_bytes(h)
         + 2u * D * sizeof(float);
}

static void v1_map(const XenoHeaderV1 *h, const uint8_t *base,
                   const uint16_t **tok_emb, const uint16_t **pos_emb,
                   LayerViewV1 *layers, const float **ln_f_g, const float **ln_f_b,
                   size_t *b243_bytes_out) {
    size_t D = h->d_model, F = h->d_ff;
    size_t n_sg_d = D / B243_SG, n_sg_f = F / B243_SG;
    const uint8_t *p = base;
    size_t b243 = 0u;
    *tok_emb = (const uint16_t *)p; p += (size_t)h->vocab_size * D * sizeof(uint16_t);
    *pos_emb = (const uint16_t *)p; p += (size_t)h->max_seq * D * sizeof(uint16_t);
    for (uint32_t l = 0; l < h->n_layers; ++l) {
        LayerViewV1 *lv = &layers[l];
        size_t b;
        lv->ln1_g = (const float *)p; p += D * sizeof(float);
        lv->ln1_b = (const float *)p; p += D * sizeof(float);
        lv->qkv_sc = (const float *)p; p += 3u * D * sizeof(float);
        lv->qkv_pk = (const uint32_t *)p; b = 3u * D * n_sg_d * 32u * sizeof(uint32_t); p += b; b243 += b;
        lv->proj_sc = (const float *)p; p += D * sizeof(float);
        lv->proj_pk = (const uint32_t *)p; b = D * n_sg_d * 32u * sizeof(uint32_t); p += b; b243 += b;
        lv->ln2_g = (const float *)p; p += D * sizeof(float);
        lv->ln2_b = (const float *)p; p += D * sizeof(float);
        lv->ff_up_sc = (const float *)p; p += F * sizeof(float);
        lv->ff_up_pk = (const uint32_t *)p; b = F * n_sg_d * 32u * sizeof(uint32_t); p += b; b243 += b;
        lv->ff_dn_sc = (const float *)p; p += D * sizeof(float);
        lv->ff_dn_pk = (const uint32_t *)p; b = D * n_sg_f * 32u * sizeof(uint32_t); p += b; b243 += b;
    }
    *ln_f_g = (const float *)p; p += D * sizeof(float);
    *ln_f_b = (const float *)p; p += D * sizeof(float);
    if (b243_bytes_out) *b243_bytes_out = b243;
}

/* ---------- .xeno v2 Model Layout & Forward ---------- */

typedef struct {
    const float *rms_attn_g;
    const float *q_sc; const uint8_t *q_pk;
    const float *k_sc; const uint8_t *k_pk;
    const float *v_sc; const uint8_t *v_pk;
    const float *q_b, *k_b, *v_b;
    const float *o_sc; const uint8_t *o_pk;
    const float *rms_ffn_g;
    const float *gate_sc; const uint8_t *gate_pk;
    const float *up_sc;   const uint8_t *up_pk;
    const float *down_sc; const uint8_t *down_pk;
} LayerViewV2;

static size_t v2_layer_bytes(const XenoHeaderV2 *h) {
    size_t D = h->d_model, F = h->d_ff;
    size_t hd = D / h->n_heads;
    size_t kvD = (size_t)h->n_kv_heads * hd;
    size_t bprD = bpr_v2(D), bprF = bpr_v2(F);
    size_t sz = 0u;
    sz += D * sizeof(float);                                /* rms_attn_g */
    sz += D * sizeof(float) + D * bprD;                     /* q */
    sz += kvD * sizeof(float) + kvD * bprD;                 /* k */
    sz += kvD * sizeof(float) + kvD * bprD;                 /* v */
    if (h->flags & V2_FLAG_HAS_QKV_BIAS) {
        sz += (D + 2u * kvD) * sizeof(float);
    }
    sz += D * sizeof(float) + D * bprD;                     /* o */
    sz += D * sizeof(float);                                /* rms_ffn_g */
    sz += F * sizeof(float) + F * bprD;                     /* gate */
    sz += F * sizeof(float) + F * bprD;                     /* up */
    sz += D * sizeof(float) + D * bprF;                     /* down */
    return sz;
}

static size_t v2_payload_bytes(const XenoHeaderV2 *h) {
    size_t D = h->d_model, V = h->vocab_size;
    size_t sz = V * D * sizeof(uint16_t)
              + (size_t)h->n_layers * v2_layer_bytes(h)
              + D * sizeof(float);
    if (h->flags & V2_FLAG_UNTIED_LM_HEAD) sz += V * D * sizeof(uint16_t);
    return sz;
}

static void v2_map(const XenoHeaderV2 *h, const uint8_t *base,
                   const uint16_t **tok_emb, LayerViewV2 *layers,
                   const float **rms_f_g, const uint16_t **lm_head,
                   size_t *b243_bytes_out) {
    size_t D = h->d_model, F = h->d_ff, V = h->vocab_size;
    size_t hd = D / h->n_heads;
    size_t kvD = (size_t)h->n_kv_heads * hd;
    size_t bprD = bpr_v2(D), bprF = bpr_v2(F);
    const uint8_t *p = base;
    size_t b243 = 0u;
    *tok_emb = (const uint16_t *)p; p += V * D * sizeof(uint16_t);
    for (uint32_t l = 0; l < h->n_layers; ++l) {
        LayerViewV2 *lv = &layers[l];
        size_t b;
        lv->rms_attn_g = (const float *)p; p += D * sizeof(float);
        lv->q_sc = (const float *)p; p += D * sizeof(float);
        lv->q_pk = p; b = D * bprD; p += b; b243 += b;
        lv->k_sc = (const float *)p; p += kvD * sizeof(float);
        lv->k_pk = p; b = kvD * bprD; p += b; b243 += b;
        lv->v_sc = (const float *)p; p += kvD * sizeof(float);
        lv->v_pk = p; b = kvD * bprD; p += b; b243 += b;
        if (h->flags & V2_FLAG_HAS_QKV_BIAS) {
            lv->q_b = (const float *)p; p += D * sizeof(float);
            lv->k_b = (const float *)p; p += kvD * sizeof(float);
            lv->v_b = (const float *)p; p += kvD * sizeof(float);
        } else {
            lv->q_b = lv->k_b = lv->v_b = NULL;
        }
        lv->o_sc = (const float *)p; p += D * sizeof(float);
        lv->o_pk = p; b = D * bprD; p += b; b243 += b;
        lv->rms_ffn_g = (const float *)p; p += D * sizeof(float);
        lv->gate_sc = (const float *)p; p += F * sizeof(float);
        lv->gate_pk = p; b = F * bprD; p += b; b243 += b;
        lv->up_sc = (const float *)p; p += F * sizeof(float);
        lv->up_pk = p; b = F * bprD; p += b; b243 += b;
        lv->down_sc = (const float *)p; p += D * sizeof(float);
        lv->down_pk = p; b = D * bprF; p += b; b243 += b;
    }
    *rms_f_g = (const float *)p; p += D * sizeof(float);
    if (h->flags & V2_FLAG_UNTIED_LM_HEAD) {
        *lm_head = (const uint16_t *)p;
    } else {
        *lm_head = *tok_emb;
    }
    if (b243_bytes_out) *b243_bytes_out = b243;
}

static void apply_rope_rotate_half(float *vec, int n_heads, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *vh = vec + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
            float ang = (float)pos * freq;
            float cs = cosf(ang);
            float sn = sinf(ang);
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i]        = x0 * cs - x1 * sn;
            vh[i + half] = x1 * cs + x0 * sn;
        }
    }
}

/* ---------- Shared Execution Runners ---------- */

typedef struct {
    int json_out;
    int verify_only;
    int exact_bucket;
    int steps;
    float temp;
    float top_p;
    uint64_t seed;
    const char *mode;
} RunOpts;

static void print_json_str(const char *s) {
    putchar('"');
    for (; *s; ++s) {
        if (*s == '"' || *s == '\\') { putchar('\\'); putchar(*s); }
        else if (*s == '\n') fputs("\\n", stdout);
        else putchar(*s);
    }
    putchar('"');
}

static int run_v1_model(const XenoHeaderV1 *hdr, const uint8_t *payload,
                        size_t file_bytes, uint32_t crc, uint64_t f61,
                        const int *prompt, int prompt_len, const RunOpts *opts) {
    int D = (int)hdr->d_model, F = (int)hdr->d_ff, V = (int)hdr->vocab_size;
    int H = (int)hdr->n_heads, S = (int)hdr->max_seq, L = (int)hdr->n_layers;
    int hd = D / H;
    int max_cols = (F > D) ? F : D;

    const uint16_t *tok_emb = NULL, *pos_emb = NULL;
    const float *ln_f_g = NULL, *ln_f_b = NULL;
    LayerViewV1 *layers = (LayerViewV1 *)xcalloc((size_t)L, sizeof(LayerViewV1));
    size_t b243_bytes = 0u;
    v1_map(hdr, payload, &tok_emb, &pos_emb, layers, &ln_f_g, &ln_f_b, &b243_bytes);

    if (opts->verify_only) {
        if (opts->json_out) {
            printf("{\"ok\":true,\"version\":1,\"file_bytes\":%zu,\"backbone_bytes\":%zu,"
                   "\"crc32c\":\"%08x\",\"f61\":\"%016" PRIx64 "\",\"vocab_size\":%d,"
                   "\"d_model\":%d,\"n_layers\":%d,\"n_heads\":%d,\"d_ff\":%d,\"max_seq\":%d}\n",
                   file_bytes, b243_bytes, crc, f61, V, D, L, H, F, S);
        } else {
            printf("XENO_LOAD_OK: version=1 file_bytes=%zu backbone_bytes=%zu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
                   file_bytes, b243_bytes, (double)b243_bytes / (1024.0 * 1024.0), crc, f61);
        }
        free(layers);
        return 0;
    }

    int max_gen = opts->steps;
    if (prompt_len + max_gen - 1 > S) max_gen = S - prompt_len + 1;
    if (max_gen < 1) max_gen = 1;

    float *x = (float *)xcalloc((size_t)D, sizeof(float));
    float *h = (float *)xcalloc((size_t)D, sizeof(float));
    float *qkv = (float *)xcalloc((size_t)(3 * D), sizeof(float));
    float *attn = (float *)xcalloc((size_t)D, sizeof(float));
    float *proj = (float *)xcalloc((size_t)D, sizeof(float));
    float *ff_mid = (float *)xcalloc((size_t)F, sizeof(float));
    float *ff_out = (float *)xcalloc((size_t)D, sizeof(float));
    float *logits = (float *)xcalloc((size_t)V, sizeof(float));
    float *scores = (float *)xcalloc((size_t)S, sizeof(float));
    int8_t *xq = (int8_t *)xcalloc((size_t)max_cols, sizeof(int8_t));
    uint16_t *xu = (uint16_t *)xcalloc((size_t)D, sizeof(uint16_t));
    int8_t *xs = (int8_t *)xcalloc((size_t)D, sizeof(int8_t));
    int8_t *xm = (int8_t *)xcalloc((size_t)D, sizeof(int8_t));
    uint8_t *xe = (uint8_t *)xcalloc((size_t)D, sizeof(uint8_t));
    float *k_cache = (float *)xcalloc((size_t)L * (size_t)H * (size_t)S * (size_t)hd, sizeof(float));
    float *v_cache = (float *)xcalloc((size_t)L * (size_t)H * (size_t)S * (size_t)hd, sizeof(float));
    int *gen = (int *)xcalloc((size_t)max_gen, sizeof(int));

    uint64_t rng_st = opts->seed;
    float inv_sqrt_d = 1.0f / sqrtf((float)hd);
    double t0 = 0.0, t1 = 0.0;

    int total_steps = prompt_len + max_gen - 1;
    int cur_tok = prompt[0];
    int gen_cnt = 0;

    for (int pos = 0; pos < total_steps; ++pos) {
        if (pos == prompt_len) t0 = now_sec();
        if (pos < prompt_len) cur_tok = prompt[pos];
        if (cur_tok < 0 || cur_tok >= V) cur_tok = 0;

        const uint16_t *te = tok_emb + (size_t)cur_tok * (size_t)D;
        const uint16_t *pe = pos_emb + (size_t)pos * (size_t)D;
        for (int i = 0; i < D; ++i) x[i] = bf16_to_f32(te[i]) + bf16_to_f32(pe[i]);

        for (int l = 0; l < L; ++l) {
            const LayerViewV1 *lv = &layers[l];
            layernorm(h, x, lv->ln1_g, lv->ln1_b, D);
            float xsc = quant_act_i8(xq, h, D);
            b243_v1_gemv(qkv, lv->qkv_pk, lv->qkv_sc, xq, xsc, 3 * D, D);

            float *kc = k_cache + (size_t)l * (size_t)H * (size_t)S * (size_t)hd;
            float *vc = v_cache + (size_t)l * (size_t)H * (size_t)S * (size_t)hd;
            for (int hh = 0; hh < H; ++hh) {
                const float *q = qkv + (size_t)hh * (size_t)hd;
                const float *kc_cur = qkv + (size_t)D + (size_t)hh * (size_t)hd;
                const float *vc_cur = qkv + (size_t)(2 * D) + (size_t)hh * (size_t)hd;
                float *kh = kc + (size_t)hh * (size_t)S * (size_t)hd;
                float *vh = vc + (size_t)hh * (size_t)S * (size_t)hd;
                memcpy(kh + (size_t)pos * (size_t)hd, kc_cur, (size_t)hd * sizeof(float));
                memcpy(vh + (size_t)pos * (size_t)hd, vc_cur, (size_t)hd * sizeof(float));

                float max_s = -3.4028234e38f;
                for (int t = 0; t <= pos; ++t) {
                    const float *kt = kh + (size_t)t * (size_t)hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += q[d] * kt[d];
                    float sv = dot * inv_sqrt_d;
                    scores[t] = sv;
                    if (sv > max_s) max_s = sv;
                }
                float den = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    scores[t] = expf(scores[t] - max_s);
                    den += scores[t];
                }
                float inv_den = 1.0f / den;
                float *ao = attn + (size_t)hh * (size_t)hd;
                for (int d = 0; d < hd; ++d) ao[d] = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    float wt = scores[t] * inv_den;
                    const float *vt = vh + (size_t)t * (size_t)hd;
                    for (int d = 0; d < hd; ++d) ao[d] += wt * vt[d];
                }
            }
            xsc = quant_act_i8(xq, attn, D);
            b243_v1_gemv(proj, lv->proj_pk, lv->proj_sc, xq, xsc, D, D);
            for (int i = 0; i < D; ++i) x[i] += proj[i];

            layernorm(h, x, lv->ln2_g, lv->ln2_b, D);
            xsc = quant_act_i8(xq, h, D);
            b243_v1_gemv(ff_mid, lv->ff_up_pk, lv->ff_up_sc, xq, xsc, F, D);
            b9_gelu_inplace(ff_mid, F);
            xsc = quant_act_i8(xq, ff_mid, F);
            b243_v1_gemv(ff_out, lv->ff_dn_pk, lv->ff_dn_sc, xq, xsc, D, F);
            for (int i = 0; i < D; ++i) x[i] += ff_out[i];
        }

        if (pos >= prompt_len - 1) {
            layernorm(h, x, ln_f_g, ln_f_b, D);
            if (opts->exact_bucket) {
                lm_head_bucket_exact(logits, tok_emb, xu, xs, xm, xe, h, V, D);
            } else {
                lm_head_bf16(logits, tok_emb, h, V, D);
            }
            cur_tok = sample_token(logits, V, opts->temp, opts->top_p, &rng_st);
            gen[gen_cnt++] = cur_tok;
        }
    }
    t1 = now_sec();

    uint64_t b6_tag = freivalds_logits_tag(logits, V, SEED_B6_LOGIT);
    int decoded = gen_cnt - 1;
    double ms = (t0 > 0.0 && t1 > t0) ? (t1 - t0) * 1e3 : 0.0;
    double tok_s = (ms > 0.0 && decoded > 0) ? ((double)decoded / (ms * 1e-3)) : 0.0;

    double max_diff = 0.0, kulisch_err = 0.0;
    int det_diffs = 0, f61_ok = 0, f61_rej = 0;
    if (opts->exact_bucket) {
        run_exact_bucket_certs(tok_emb, V, D, h, &max_diff, &kulisch_err, &det_diffs, &f61_ok, &f61_rej);
    }

    if (opts->json_out) {
        printf("{\"ok\":true,\"version\":1,\"mode\":");
        print_json_str(opts->mode);
        printf(",\"file_bytes\":%zu,\"backbone_bytes\":%zu,\"crc32c\":\"%08x\","
               "\"f61\":\"%016" PRIx64 "\",\"b6_tag\":\"%016" PRIx64 "\","
               "\"steps\":%d,\"decode_ms\":%.3f,\"tok_s\":%.2f,\"tokens\":[",
               file_bytes, b243_bytes, crc, f61, b6_tag, gen_cnt, ms, tok_s);
        for (int i = 0; i < gen_cnt; ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("]");
        if (opts->exact_bucket) {
            printf(",\"exact_bucket\":{\"max_diff\":%.6e,\"kulisch_err\":%.6e,"
                   "\"det_bit_diffs\":%d,\"f61_honest\":%d,\"f61_tamper_rej\":%d}",
                   max_diff, kulisch_err, det_diffs, f61_ok, f61_rej);
        }
        printf("}\n");
    } else {
        printf("XENO_LOAD_OK: version=1 arch=cpu-c11 | file_bytes=%zu backbone_bytes=%zu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
               file_bytes, b243_bytes, (double)b243_bytes / (1024.0 * 1024.0), crc, f61);
        printf("GENERATED_TOKENS:");
        for (int i = 0; i < gen_cnt; ++i) printf("%s%d", i ? "," : " ", gen[i]);
        printf("\n");
        printf("DECODE_STATS: steps=%d cpu_ms=%.3f tok_s=%.2f b6_tag=%016" PRIx64 "\n",
               gen_cnt, ms, tok_s, b6_tag);
        if (opts->exact_bucket) {
            printf("EXACT_BUCKET_STATS: max_diff=%.3e kulisch_err=%.3e det_bit_diffs=%d f61_honest=%d f61_tamper_rej=%d\n",
                   max_diff, kulisch_err, det_diffs, f61_ok, f61_rej);
        }
    }

    free(layers); free(x); free(h); free(qkv); free(attn); free(proj);
    free(ff_mid); free(ff_out); free(logits); free(scores); free(xq);
    free(xu); free(xs); free(xm); free(xe); free(k_cache); free(v_cache); free(gen);
    return 0;
}

static int run_v2_model(const XenoHeaderV2 *hdr, const uint8_t *payload,
                        size_t file_bytes, uint32_t crc, uint64_t f61,
                        const int *prompt, int prompt_len, const RunOpts *opts) {
    int D = (int)hdr->d_model, F = (int)hdr->d_ff, V = (int)hdr->vocab_size;
    int H = (int)hdr->n_heads, KVH = (int)hdr->n_kv_heads, S = (int)hdr->max_seq, L = (int)hdr->n_layers;
    int hd = D / H;
    int kvD = KVH * hd;
    int gqa_rep = H / KVH;
    int max_cols = (F > D) ? F : D;

    const uint16_t *tok_emb = NULL, *lm_head = NULL;
    const float *rms_f_g = NULL;
    LayerViewV2 *layers = (LayerViewV2 *)xcalloc((size_t)L, sizeof(LayerViewV2));
    size_t b243_bytes = 0u;
    v2_map(hdr, payload, &tok_emb, layers, &rms_f_g, &lm_head, &b243_bytes);

    if (opts->verify_only) {
        if (opts->json_out) {
            printf("{\"ok\":true,\"version\":2,\"file_bytes\":%zu,\"backbone_bytes\":%zu,"
                   "\"crc32c\":\"%08x\",\"f61\":\"%016" PRIx64 "\",\"vocab_size\":%d,"
                   "\"d_model\":%d,\"n_layers\":%d,\"n_heads\":%d,\"n_kv_heads\":%d,"
                   "\"d_ff\":%d,\"max_seq\":%d,\"flags\":%u,\"rms_eps\":%.8g,\"rope_theta\":%.6g}\n",
                   file_bytes, b243_bytes, crc, f61, V, D, L, H, KVH, F, S, hdr->flags,
                   (double)hdr->rms_eps, (double)hdr->rope_theta);
        } else {
            printf("XENO_LOAD_OK: version=2 file_bytes=%zu backbone_bytes=%zu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
                   file_bytes, b243_bytes, (double)b243_bytes / (1024.0 * 1024.0), crc, f61);
        }
        free(layers);
        return 0;
    }

    int max_gen = opts->steps;
    if (prompt_len + max_gen - 1 > S) max_gen = S - prompt_len + 1;
    if (max_gen < 1) max_gen = 1;

    float *x = (float *)xcalloc((size_t)D, sizeof(float));
    float *h = (float *)xcalloc((size_t)D, sizeof(float));
    float *q = (float *)xcalloc((size_t)D, sizeof(float));
    float *k = (float *)xcalloc((size_t)kvD, sizeof(float));
    float *v = (float *)xcalloc((size_t)kvD, sizeof(float));
    float *attn = (float *)xcalloc((size_t)D, sizeof(float));
    float *proj = (float *)xcalloc((size_t)D, sizeof(float));
    float *gate = (float *)xcalloc((size_t)F, sizeof(float));
    float *up = (float *)xcalloc((size_t)F, sizeof(float));
    float *ff_out = (float *)xcalloc((size_t)D, sizeof(float));
    float *logits = (float *)xcalloc((size_t)V, sizeof(float));
    float *scores = (float *)xcalloc((size_t)S, sizeof(float));
    int8_t *xq = (int8_t *)xcalloc((size_t)max_cols, sizeof(int8_t));
    uint16_t *xu = (uint16_t *)xcalloc((size_t)D, sizeof(uint16_t));
    int8_t *xs = (int8_t *)xcalloc((size_t)D, sizeof(int8_t));
    int8_t *xm = (int8_t *)xcalloc((size_t)D, sizeof(int8_t));
    uint8_t *xe = (uint8_t *)xcalloc((size_t)D, sizeof(uint8_t));
    float *k_cache = (float *)xcalloc((size_t)L * (size_t)KVH * (size_t)S * (size_t)hd, sizeof(float));
    float *v_cache = (float *)xcalloc((size_t)L * (size_t)KVH * (size_t)S * (size_t)hd, sizeof(float));
    int *gen = (int *)xcalloc((size_t)max_gen, sizeof(int));

    uint64_t rng_st = opts->seed;
    float inv_sqrt_d = 1.0f / sqrtf((float)hd);
    double t0 = 0.0, t1 = 0.0;

    int total_steps = prompt_len + max_gen - 1;
    int cur_tok = prompt[0];
    int gen_cnt = 0;

    for (int pos = 0; pos < total_steps; ++pos) {
        if (pos == prompt_len) t0 = now_sec();
        if (pos < prompt_len) cur_tok = prompt[pos];
        if (cur_tok < 0 || cur_tok >= V) cur_tok = 0;

        const uint16_t *te = tok_emb + (size_t)cur_tok * (size_t)D;
        for (int i = 0; i < D; ++i) x[i] = bf16_to_f32(te[i]);

        for (int l = 0; l < L; ++l) {
            const LayerViewV2 *lv = &layers[l];
            rmsnorm(h, x, lv->rms_attn_g, D, hdr->rms_eps);
            float xsc = quant_act_i8(xq, h, D);

            b243_v2_gemv(q, lv->q_pk, lv->q_sc, xq, xsc, D, D);
            b243_v2_gemv(k, lv->k_pk, lv->k_sc, xq, xsc, kvD, D);
            b243_v2_gemv(v, lv->v_pk, lv->v_sc, xq, xsc, kvD, D);
            if (lv->q_b) {
                for (int i = 0; i < D; ++i) q[i] += lv->q_b[i];
                for (int i = 0; i < kvD; ++i) k[i] += lv->k_b[i];
                for (int i = 0; i < kvD; ++i) v[i] += lv->v_b[i];
            }

            apply_rope_rotate_half(q, H, hd, pos, hdr->rope_theta);
            apply_rope_rotate_half(k, KVH, hd, pos, hdr->rope_theta);

            float *kc = k_cache + (size_t)l * (size_t)KVH * (size_t)S * (size_t)hd;
            float *vc = v_cache + (size_t)l * (size_t)KVH * (size_t)S * (size_t)hd;
            for (int kvh = 0; kvh < KVH; ++kvh) {
                memcpy(kc + ((size_t)kvh * (size_t)S + (size_t)pos) * (size_t)hd,
                       k + (size_t)kvh * (size_t)hd, (size_t)hd * sizeof(float));
                memcpy(vc + ((size_t)kvh * (size_t)S + (size_t)pos) * (size_t)hd,
                       v + (size_t)kvh * (size_t)hd, (size_t)hd * sizeof(float));
            }

            for (int hh = 0; hh < H; ++hh) {
                int kvh = hh / gqa_rep;
                const float *qh = q + (size_t)hh * (size_t)hd;
                const float *kh = kc + (size_t)kvh * (size_t)S * (size_t)hd;
                const float *vh = vc + (size_t)kvh * (size_t)S * (size_t)hd;
                float max_s = -3.4028234e38f;
                for (int t = 0; t <= pos; ++t) {
                    const float *kt = kh + (size_t)t * (size_t)hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qh[d] * kt[d];
                    float sv = dot * inv_sqrt_d;
                    scores[t] = sv;
                    if (sv > max_s) max_s = sv;
                }
                float den = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    scores[t] = expf(scores[t] - max_s);
                    den += scores[t];
                }
                float inv_den = 1.0f / den;
                float *ao = attn + (size_t)hh * (size_t)hd;
                for (int d = 0; d < hd; ++d) ao[d] = 0.0f;
                for (int t = 0; t <= pos; ++t) {
                    float wt = scores[t] * inv_den;
                    const float *vt = vh + (size_t)t * (size_t)hd;
                    for (int d = 0; d < hd; ++d) ao[d] += wt * vt[d];
                }
            }

            xsc = quant_act_i8(xq, attn, D);
            b243_v2_gemv(proj, lv->o_pk, lv->o_sc, xq, xsc, D, D);
            for (int i = 0; i < D; ++i) x[i] += proj[i];

            rmsnorm(h, x, lv->rms_ffn_g, D, hdr->rms_eps);
            xsc = quant_act_i8(xq, h, D);
            b243_v2_gemv(gate, lv->gate_pk, lv->gate_sc, xq, xsc, F, D);
            b243_v2_gemv(up, lv->up_pk, lv->up_sc, xq, xsc, F, D);
            for (int i = 0; i < F; ++i) {
                float gv = gate[i];
                float silu = gv / (1.0f + expf(-gv));
                gate[i] = silu * up[i];
            }
            xsc = quant_act_i8(xq, gate, F);
            b243_v2_gemv(ff_out, lv->down_pk, lv->down_sc, xq, xsc, D, F);
            for (int i = 0; i < D; ++i) x[i] += ff_out[i];
        }

        if (pos >= prompt_len - 1) {
            rmsnorm(h, x, rms_f_g, D, hdr->rms_eps);
            if (opts->exact_bucket) {
                lm_head_bucket_exact(logits, lm_head, xu, xs, xm, xe, h, V, D);
            } else {
                lm_head_bf16(logits, lm_head, h, V, D);
            }
            cur_tok = sample_token(logits, V, opts->temp, opts->top_p, &rng_st);
            gen[gen_cnt++] = cur_tok;
        }
    }
    t1 = now_sec();

    uint64_t b6_tag = freivalds_logits_tag(logits, V, SEED_B6_LOGIT);
    int decoded = gen_cnt - 1;
    double ms = (t0 > 0.0 && t1 > t0) ? (t1 - t0) * 1e3 : 0.0;
    double tok_s = (ms > 0.0 && decoded > 0) ? ((double)decoded / (ms * 1e-3)) : 0.0;

    double max_diff = 0.0, kulisch_err = 0.0;
    int det_diffs = 0, f61_ok = 0, f61_rej = 0;
    if (opts->exact_bucket) {
        run_exact_bucket_certs(lm_head, V, D, h, &max_diff, &kulisch_err, &det_diffs, &f61_ok, &f61_rej);
    }

    if (opts->json_out) {
        printf("{\"ok\":true,\"version\":2,\"mode\":");
        print_json_str(opts->mode);
        printf(",\"file_bytes\":%zu,\"backbone_bytes\":%zu,\"crc32c\":\"%08x\","
               "\"f61\":\"%016" PRIx64 "\",\"b6_tag\":\"%016" PRIx64 "\","
               "\"steps\":%d,\"decode_ms\":%.3f,\"tok_s\":%.2f,\"tokens\":[",
               file_bytes, b243_bytes, crc, f61, b6_tag, gen_cnt, ms, tok_s);
        for (int i = 0; i < gen_cnt; ++i) printf("%s%d", i ? "," : "", gen[i]);
        printf("]");
        if (opts->exact_bucket) {
            printf(",\"exact_bucket\":{\"max_diff\":%.6e,\"kulisch_err\":%.6e,"
                   "\"det_bit_diffs\":%d,\"f61_honest\":%d,\"f61_tamper_rej\":%d}",
                   max_diff, kulisch_err, det_diffs, f61_ok, f61_rej);
        }
        printf("}\n");
    } else {
        printf("XENO_LOAD_OK: version=2 arch=cpu-c11 | file_bytes=%zu backbone_bytes=%zu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
               file_bytes, b243_bytes, (double)b243_bytes / (1024.0 * 1024.0), crc, f61);
        printf("GENERATED_TOKENS:");
        for (int i = 0; i < gen_cnt; ++i) printf("%s%d", i ? "," : " ", gen[i]);
        printf("\n");
        printf("DECODE_STATS: steps=%d cpu_ms=%.3f tok_s=%.2f b6_tag=%016" PRIx64 "\n",
               gen_cnt, ms, tok_s, b6_tag);
        if (opts->exact_bucket) {
            printf("EXACT_BUCKET_STATS: max_diff=%.3e kulisch_err=%.3e det_bit_diffs=%d f61_honest=%d f61_tamper_rej=%d\n",
                   max_diff, kulisch_err, det_diffs, f61_ok, f61_rej);
        }
    }

    free(layers); free(x); free(h); free(q); free(k); free(v); free(attn); free(proj);
    free(gate); free(up); free(ff_out); free(logits); free(scores); free(xq);
    free(xu); free(xs); free(xm); free(xe); free(k_cache); free(v_cache); free(gen);
    return 0;
}

/* ---------- Self-test (v1 + v2 + XENO-BUCKET-IEEE + Tamper) ---------- */

static int run_selftest(void) {
    int ok = 1;

    /* 1. Kulisch anti-cancellation */
    const float kvals[3] = {1.0e18f, 3.1415927f, -1.0e18f};
    double kerr = fabs((double)((float)kulisch_512_cpu(kvals, 3)) - (double)3.1415927f);
    if (kerr != 0.0) ok = 0;

    /* 2. Synthetic v1 (640D, 1 layer) */
    XenoHeaderV1 h1;
    memset(&h1, 0, sizeof(h1));
    memcpy(h1.magic, "XENOV1\0\0", 8);
    h1.vocab_size = 64; h1.d_model = 640; h1.n_layers = 1; h1.n_heads = 8; h1.d_ff = 640; h1.max_seq = 16; h1.profile = 1;
    h1.payload_bytes = v1_payload_bytes(&h1);
    uint8_t *p1 = (uint8_t *)xcalloc(h1.payload_bytes, 1);
    const uint16_t *te1 = NULL, *pe1 = NULL; const float *g1 = NULL, *b1 = NULL;
    LayerViewV1 l1;
    v1_map(&h1, p1, &te1, &pe1, &l1, &g1, &b1, NULL);
    for (size_t i = 0; i < (size_t)h1.vocab_size * h1.d_model; ++i)
        ((uint16_t *)te1)[i] = f32_to_bf16_rn((float)((int)(i % 17) - 8) * 0.01f);
    for (size_t i = 0; i < (size_t)h1.max_seq * h1.d_model; ++i)
        ((uint16_t *)pe1)[i] = f32_to_bf16_rn(0.005f);
    for (uint32_t i = 0; i < h1.d_model; ++i) {
        ((float *)l1.ln1_g)[i] = 1.0f; ((float *)l1.ln2_g)[i] = 1.0f; ((float *)g1)[i] = 1.0f;
    }
    h1.payload_crc32c = host_crc32c(p1, h1.payload_bytes);
    h1.payload_freivalds61 = host_freivalds61_u32(p1, h1.payload_bytes, SEED_V1);

    /* Tamper check on v1 */
    p1[0] ^= 0x01u;
    int tamper_ok = (host_crc32c(p1, h1.payload_bytes) != h1.payload_crc32c)
                 && (host_freivalds61_u32(p1, h1.payload_bytes, SEED_V1) != h1.payload_freivalds61);
    p1[0] ^= 0x01u;
    if (!tamper_ok) ok = 0;

    /* Run v1 exact-bucket certs directly on tok_emb */
    float *ht = (float *)xcalloc(h1.d_model, sizeof(float));
    for (uint32_t i = 0; i < h1.d_model; ++i) ht[i] = sinf((float)(i + 1) * 0.13f) * 0.5f;
    double max_d = 0.0, k_err2 = 0.0;
    int det_d = 0, f61_ok = 0, f61_rej = 0;
    run_exact_bucket_certs(te1, (int)h1.vocab_size, (int)h1.d_model, ht, &max_d, &k_err2, &det_d, &f61_ok, &f61_rej);
    if (k_err2 != 0.0 || det_d != 0 || !f61_ok || !f61_rej || max_d > 1.0e-5) ok = 0;
    free(ht);

    /* 3. Synthetic v2 (64D, GQA 4/2, SwiGLU) */
    XenoHeaderV2 h2;
    memset(&h2, 0, sizeof(h2));
    memcpy(h2.magic, "XENOV2\0\0", 8);
    h2.vocab_size = 32; h2.d_model = 64; h2.n_layers = 1; h2.n_heads = 4; h2.n_kv_heads = 2;
    h2.d_ff = 96; h2.max_seq = 16; h2.profile = 2; h2.flags = V2_FLAG_HAS_QKV_BIAS;
    h2.rms_eps = 1.0e-5f; h2.rope_theta = 10000.0f;
    h2.payload_bytes = v2_payload_bytes(&h2);
    uint8_t *p2 = (uint8_t *)xcalloc(h2.payload_bytes, 1);
    const uint16_t *te2 = NULL, *lm2 = NULL; const float *rf2 = NULL;
    LayerViewV2 l2;
    v2_map(&h2, p2, &te2, &l2, &rf2, &lm2, NULL);
    for (size_t i = 0; i < (size_t)h2.vocab_size * h2.d_model; ++i)
        ((uint16_t *)te2)[i] = f32_to_bf16_rn((float)((int)(i % 13) - 6) * 0.02f);
    for (uint32_t i = 0; i < h2.d_model; ++i) {
        ((float *)l2.rms_attn_g)[i] = 1.0f; ((float *)l2.rms_ffn_g)[i] = 1.0f; ((float *)rf2)[i] = 1.0f;
    }
    h2.payload_crc32c = host_crc32c(p2, h2.payload_bytes);
    h2.payload_freivalds61 = host_freivalds61_u32(p2, h2.payload_bytes, SEED_V2);

    RunOpts ro = {0};
    ro.exact_bucket = 1; ro.steps = 3; ro.temp = 0.0f; ro.top_p = 1.0f; ro.seed = 42ULL; ro.mode = "exact-bucket";
    int prompt[2] = {1, 2};
    printf("[%s] xeno_infer_cpu --selftest: kulisch_err=%.3e det_bit_diffs=%d f61_honest=%d f61_tamper_rej=%d max_diff=%.3e tamper_rej=%d\n",
           ok ? "PASS" : "FAIL", kerr, det_d, f61_ok, f61_rej, max_d, tamper_ok);
    if (ok) {
        ro.json_out = 1;
        run_v2_model(&h2, p2, sizeof(h2) + h2.payload_bytes, h2.payload_crc32c, h2.payload_freivalds61, prompt, 2, &ro);
    }

    free(p1); free(p2);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    init_tables();
    if (argc >= 2 && strcmp(argv[1], "--selftest") == 0) {
        return run_selftest();
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --selftest | <model.xeno> --tokens id0,id1,... --steps N [--mode resident|exact-bucket] [--temp T] [--top-p P] [--seed S] [--json] [--verify-only]\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    const char *tokens_csv = "1";
    RunOpts opts = {0};
    opts.mode = "resident";
    opts.steps = 40;
    opts.temp = 0.0f;
    opts.top_p = 1.0f;
    opts.seed = 42ULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_csv = argv[++i];
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) opts.steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) opts.mode = argv[++i];
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) opts.temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) opts.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) opts.seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--json") == 0) opts.json_out = 1;
        else if (strcmp(argv[i], "--verify-only") == 0) opts.verify_only = 1;
    }
    if (opts.steps < 1) opts.steps = 1;
    if (strcmp(opts.mode, "resident") != 0 && strcmp(opts.mode, "exact-bucket") != 0) {
        fprintf(stderr, "Invalid --mode '%s' (expected resident or exact-bucket)\n", opts.mode);
        return 1;
    }
    opts.exact_bucket = (strcmp(opts.mode, "exact-bucket") == 0) ? 1 : 0;

    int prompt_len = 0;
    int *prompt = parse_tokens_csv(tokens_csv, &prompt_len);
    if (prompt_len <= 0) { fprintf(stderr, "Empty prompt tokens\n"); free(prompt); return 1; }

    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); free(prompt); return 1; }

    char magic[8];
    if (fread(magic, 1, 8, fp) != 8) {
        fprintf(stderr, "Truncated .xeno magic\n"); fclose(fp); free(prompt); return 1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "fseek failed\n"); fclose(fp); free(prompt); return 1;
    }

    int rc = 1;
    if (memcmp(magic, "XENOV1\0\0", 8) == 0) {
        XenoHeaderV1 hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            fprintf(stderr, "Failed to read 64B XenoHeaderV1\n"); fclose(fp); free(prompt); return 1;
        }
        if (hdr.n_heads == 0 || (hdr.d_model % B243_SG) != 0 || (hdr.d_ff % B243_SG) != 0 || (hdr.d_model % hdr.n_heads) != 0) {
            fprintf(stderr, "Unsupported v1 dims: d_model=%u d_ff=%u n_heads=%u\n", hdr.d_model, hdr.d_ff, hdr.n_heads);
            fclose(fp); free(prompt); return 1;
        }
        if (prompt_len > (int)hdr.max_seq && !opts.verify_only) {
            fprintf(stderr, "Prompt len %d exceeds max_seq %u\n", prompt_len, hdr.max_seq);
            fclose(fp); free(prompt); return 1;
        }
        size_t want = v1_payload_bytes(&hdr);
        if ((size_t)hdr.payload_bytes != want) {
            fprintf(stderr, "Payload size mismatch: hdr=%" PRIu64 " want=%zu\n", hdr.payload_bytes, want);
            fclose(fp); free(prompt); return 1;
        }
        uint8_t *payload = (uint8_t *)xcalloc(want, 1);
        if (fread(payload, 1, want, fp) != want) {
            fprintf(stderr, "Truncated .xeno v1 payload\n");
            free(payload); fclose(fp); free(prompt); return 1;
        }
        fclose(fp);
        uint32_t crc = host_crc32c(payload, want);
        uint64_t f61 = host_freivalds61_u32(payload, want, SEED_V1);
        if (crc != hdr.payload_crc32c || f61 != hdr.payload_freivalds61) {
            fprintf(stderr, "INTEGRITY FAIL: crc=%08x/%08x f61=%016" PRIx64 "/%016" PRIx64 "\n",
                    crc, hdr.payload_crc32c, f61, hdr.payload_freivalds61);
            free(payload); free(prompt); return 2;
        }
        rc = run_v1_model(&hdr, payload, sizeof(hdr) + want, crc, f61, prompt, prompt_len, &opts);
        free(payload);
    } else if (memcmp(magic, "XENOV2\0\0", 8) == 0) {
        XenoHeaderV2 hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
            fprintf(stderr, "Failed to read 96B XenoHeaderV2\n"); fclose(fp); free(prompt); return 1;
        }
        if (hdr.n_heads == 0 || hdr.n_kv_heads == 0 || (hdr.d_model % hdr.n_heads) != 0 ||
            (hdr.n_heads % hdr.n_kv_heads) != 0 || ((hdr.d_model / hdr.n_heads) % 2) != 0) {
            fprintf(stderr, "Unsupported v2 dims: d_model=%u n_heads=%u n_kv_heads=%u\n",
                    hdr.d_model, hdr.n_heads, hdr.n_kv_heads);
            fclose(fp); free(prompt); return 1;
        }
        if (prompt_len > (int)hdr.max_seq && !opts.verify_only) {
            fprintf(stderr, "Prompt len %d exceeds max_seq %u\n", prompt_len, hdr.max_seq);
            fclose(fp); free(prompt); return 1;
        }
        size_t want = v2_payload_bytes(&hdr);
        if ((size_t)hdr.payload_bytes != want) {
            fprintf(stderr, "Payload size mismatch: hdr=%" PRIu64 " want=%zu\n", hdr.payload_bytes, want);
            fclose(fp); free(prompt); return 1;
        }
        uint8_t *payload = (uint8_t *)xcalloc(want, 1);
        if (fread(payload, 1, want, fp) != want) {
            fprintf(stderr, "Truncated .xeno v2 payload\n");
            free(payload); fclose(fp); free(prompt); return 1;
        }
        fclose(fp);
        uint32_t crc = host_crc32c(payload, want);
        uint64_t f61 = host_freivalds61_u32(payload, want, SEED_V2);
        if (crc != hdr.payload_crc32c || f61 != hdr.payload_freivalds61) {
            fprintf(stderr, "INTEGRITY FAIL: crc=%08x/%08x f61=%016" PRIx64 "/%016" PRIx64 "\n",
                    crc, hdr.payload_crc32c, f61, hdr.payload_freivalds61);
            free(payload); free(prompt); return 2;
        }
        rc = run_v2_model(&hdr, payload, sizeof(hdr) + want, crc, f61, prompt, prompt_len, &opts);
        free(payload);
    } else {
        fprintf(stderr, "Invalid .xeno magic!\n");
        fclose(fp);
    }
    free(prompt);
    return rc;
}
