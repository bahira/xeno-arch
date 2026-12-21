/* Dual-mode xl_runtime.h: standard math on native x86-64, zero-import freestanding math on wasm32. */
#ifndef XL_RUNTIME_XENO_ARCH_H
#define XL_RUNTIME_XENO_ARCH_H

#include <stdint.h>
#include <stddef.h>

#define XL_EXPORT __attribute__((visibility("default")))

#ifdef __wasm__

static inline float xl_wasm_sqrtf(float x) {
    return __builtin_sqrtf(x > 0.0f ? x : 0.0f);
}
static inline float xl_wasm_fabsf(float x) { return x < 0.0f ? -x : x; }

static inline float xl_wasm_reduce_angle(float x, int *quad) {
    const float INV_PI_2 = 0.6366197723675814f;
    const float PI_2 = 1.5707963267948966f;
    float qf = x * INV_PI_2;
    int q = (int)(qf >= 0.0f ? qf + 0.5f : qf - 0.5f);
    *quad = q;
    return x - (float)q * PI_2;
}

static inline float xl_sin_r(float r) {
    float r2 = r * r;
    return r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333334f + r2 * (-0.0001984127f))));
}

static inline float xl_cos_r(float r) {
    float r2 = r * r;
    return 1.0f + r2 * (-0.5f + r2 * (0.041666668f + r2 * (-0.0013888889f)));
}

static inline float xl_wasm_sinf(float x) {
    int q = 0;
    float r = xl_wasm_reduce_angle(x, &q);
    switch (q & 3) {
        case 0: return xl_sin_r(r);
        case 1: return xl_cos_r(r);
        case 2: return -xl_sin_r(r);
        default: return -xl_cos_r(r);
    }
}

static inline float xl_wasm_cosf(float x) {
    int q = 0;
    float r = xl_wasm_reduce_angle(x, &q);
    switch (q & 3) {
        case 0: return xl_cos_r(r);
        case 1: return -xl_sin_r(r);
        case 2: return -xl_cos_r(r);
        default: return xl_sin_r(r);
    }
}

#define sqrtf xl_wasm_sqrtf
#define sqrt(x) __builtin_sqrt((double)(x))
#define fabsf xl_wasm_fabsf
#define sinf xl_wasm_sinf
#define cosf xl_wasm_cosf
#define sin(x) ((double)xl_wasm_sinf((float)(x)))
#define cos(x) ((double)xl_wasm_cosf((float)(x)))

#else
#include <math.h>
#endif

static inline uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {
    uint32_t r = 0u;
    if (imm8 & (1u << 0)) r |= (~a & ~b & ~c);
    if (imm8 & (1u << 1)) r |= (~a & ~b &  c);
    if (imm8 & (1u << 2)) r |= (~a &  b & ~c);
    if (imm8 & (1u << 3)) r |= (~a &  b &  c);
    if (imm8 & (1u << 4)) r |= ( a & ~b & ~c);
    if (imm8 & (1u << 5)) r |= ( a & ~b &  c);
    if (imm8 & (1u << 6)) r |= ( a &  b & ~c);
    if (imm8 & (1u << 7)) r |= ( a &  b &  c);
    return r;
}

static inline float xl_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* ---- XL v1.5 Synergies: SpearVM zero-transcendental + Freivalds O(n^2) ---- */
static inline float xl_spear_gelu_quintic_f32(float x) {
    const float xl_a = 0.200055340257f;
    const float xl_off = 0.01104961f;
    float t = xl_a * x + 0.5f;
    if (t <= 0.0f) return -xl_off;
    if (t >= 1.0f) return x - xl_off;
    float t2 = t * t;
    float s = t2 * t * (6.0f * t2 - 15.0f * t + 10.0f);
    return x * s - xl_off;
}

static inline float xl_spear_tanh_v2_f32(float x) {
    const float ax = x < 0.0f ? -x : x;
    if (ax > 4.0f) return x < 0.0f ? -1.0f : 1.0f;
    float y = x * x;
    float num = (5.3489803050918937e-4f * y + 9.698180983083457e-2f) * y + 9.996715537478188e-1f;
    float den = (1.1314013257928818e-2f * y + 4.2892962681839714e-1f) * y + 1.0f;
    return x * (num / den);
}

static inline float xl_spear_erf_v2_f32(float x) {
    static const float xl_erf_n[5] = {
        1.1284175126690328f, 0.1834827719482301f, 0.05733736747309768f,
        0.002484300602066104f, 3.7278535047574997e-6f
    };
    static const float xl_erf_d[6] = {
        1.0f, 0.49647158967186056f, 0.11491028209626303f,
        0.016171742220534337f, 1.8665647760964934e-4f, -1.7440180740707955e-7f
    };
    float sgn = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    if (ax > 3.5f) return sgn;
    float y = ax * ax;
    float num = (((xl_erf_n[4]*y + xl_erf_n[3])*y + xl_erf_n[2])*y + xl_erf_n[1])*y + xl_erf_n[0];
    float den = ((((xl_erf_d[5]*y + xl_erf_d[4])*y + xl_erf_d[3])*y + xl_erf_d[2])*y + xl_erf_d[1])*y + xl_erf_d[0];
    return sgn * ax * (num / den);
}

static inline float xl_spear_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + xl_spear_erf_v2_f32(x * 0.7071067811865475f));
}

static inline float xl_gelu_fast(float x) {
    return xl_spear_gelu_quintic_f32(x);
}

static inline float xl_spear_fast_gelu(float x) {
    return xl_spear_gelu_quintic_f32(x);
}

static int64_t xl_freivalds_passed = 0;
static int64_t xl_freivalds_failed = 0;
static int xl_freivalds_last_ok = 1;

static inline void xl_reset_freivalds_stats(void) {
    xl_freivalds_passed = 0;
    xl_freivalds_failed = 0;
    xl_freivalds_last_ok = 1;
}
static inline int64_t xl_get_freivalds_passed(void) { return xl_freivalds_passed; }
static inline int64_t xl_get_freivalds_failed(void) { return xl_freivalds_failed; }

static inline uint64_t xl_fv_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if defined(__AVX512F__) && !defined(__wasm__)
#include <immintrin.h>
#endif

static inline int xl_freivalds_verify_f32(
    const float *mat_c, const float *mat_a, const float *mat_b,
    int rows_m, int inner_k, int cols_n, int n_probes, float rel_tol
) {
    if (rows_m <= 0 || inner_k <= 0 || cols_n <= 0 || cols_n > 512 || inner_k > 512) return 1;
    float rv[512], uv[512];
    uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)rows_m * 1315423911ULL) ^ ((uint64_t)inner_k * 2654435761ULL);
    int ok = 1;
    for (int pi = 0; pi < n_probes; pi++) {
        for (int ni = 0; ni < cols_n; ni++) rv[ni] = (xl_fv_splitmix64(&rng) & 1ULL) ? 1.0f : -1.0f;
        for (int ki = 0; ki < inner_k; ki++) {
            const float *bk = mat_b + (size_t)ki * (size_t)cols_n;
            float s = 0.0f;
            int ni = 0;
#if defined(__AVX512F__) && !defined(__wasm__)
            __m512 acc = _mm512_setzero_ps();
            for (; ni + 16 <= cols_n; ni += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(bk + ni), _mm512_loadu_ps(rv + ni), acc);
            s = _mm512_reduce_add_ps(acc);
#endif
            for (; ni < cols_n; ni++) s += bk[ni] * rv[ni];
            uv[ki] = s;
        }
        float max_d = 0.0f, max_ref = 0.0f;
        for (int ri = 0; ri < rows_m; ri++) {
            const float *am = mat_a + (size_t)ri * (size_t)inner_k;
            const float *cm = mat_c + (size_t)ri * (size_t)cols_n;
            float sv = 0.0f, sw = 0.0f;
            int ki = 0, ni = 0;
#if defined(__AVX512F__) && !defined(__wasm__)
            __m512 av = _mm512_setzero_ps();
            for (; ki + 16 <= inner_k; ki += 16)
                av = _mm512_fmadd_ps(_mm512_loadu_ps(am + ki), _mm512_loadu_ps(uv + ki), av);
            sv = _mm512_reduce_add_ps(av);
            __m512 aw = _mm512_setzero_ps();
            for (; ni + 16 <= cols_n; ni += 16)
                aw = _mm512_fmadd_ps(_mm512_loadu_ps(cm + ni), _mm512_loadu_ps(rv + ni), aw);
            sw = _mm512_reduce_add_ps(aw);
#endif
            for (; ki < inner_k; ki++) sv += am[ki] * uv[ki];
            for (; ni < cols_n; ni++) sw += cm[ni] * rv[ni];
            if (!__builtin_isfinite(sv) || !__builtin_isfinite(sw)) { ok = 0; goto fv_done; }
            float diff = sv - sw; if (diff < 0.0f) diff = -diff;
            float rf = sw < 0.0f ? -sw : sw;
            if (diff > max_d) max_d = diff;
            if (rf > max_ref) max_ref = rf;
        }
        if (max_d / (max_ref + 1e-6f) > rel_tol) { ok = 0; break; }
    }
fv_done:
    xl_freivalds_last_ok = ok;
    if (ok) xl_freivalds_passed++;
    else xl_freivalds_failed++;
    return ok;
}

#endif
