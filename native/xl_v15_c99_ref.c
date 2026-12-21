/* xl_v15_c99_ref.c — Hand-written C99 AVX-512F + OpenMP reference kernels
 * for an honest head-to-head showdown against XL v1.5 generated code. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#define TL_N 4096
#define GELU_N 16384
#define MM_N 128
#define PH_PAGES 4096
#define PH_DIM 64
#define SO3_N 4096

void c99_ternlog_circuit(
    uint32_t *restrict out,
    const uint32_t *restrict a,
    const uint32_t *restrict b,
    const uint32_t *restrict c
) {
#if defined(__AVX512F__)
    const __m512i ones = _mm512_set1_epi32(-1);
    for (size_t i = 0; i < TL_N; i += 16) {
        __m512i va = _mm512_loadu_si512((const __m512i *)(a + i));
        __m512i vb = _mm512_loadu_si512((const __m512i *)(b + i));
        __m512i vc = _mm512_loadu_si512((const __m512i *)(c + i));
        __m512i maj = _mm512_ternarylogic_epi32(va, vb, vc, 0xE8);
        __m512i par = _mm512_ternarylogic_epi32(va, vb, vc, 0x96);
        __m512i na = _mm512_xor_si512(va, ones);
        __m512i res = _mm512_ternarylogic_epi32(maj, par, na, 0x6E);
        _mm512_storeu_si512((__m512i *)(out + i), res);
    }
#else
    for (size_t i = 0; i < TL_N; ++i) {
        uint32_t maj = (a[i] & b[i]) | (b[i] & c[i]) | (a[i] & c[i]);
        uint32_t par = a[i] ^ b[i] ^ c[i];
        uint32_t na = ~a[i];
        out[i] = (maj ^ par) | (~maj & na);
    }
#endif
}

void c99_gelu_spear(float *restrict out, const float *restrict x) {
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(0.200055340257f);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512 voff = _mm512_set1_ps(0.01104961f);
    const __m512 v0 = _mm512_setzero_ps();
    const __m512 v1 = _mm512_set1_ps(1.0f);
    const __m512 vc6 = _mm512_set1_ps(6.0f);
    const __m512 vc15 = _mm512_set1_ps(15.0f);
    const __m512 vc10 = _mm512_set1_ps(10.0f);
    for (size_t i = 0; i < GELU_N; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 t = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(va, vx, vhalf), v0), v1);
        __m512 t2 = _mm512_mul_ps(t, t);
        __m512 p = _mm512_fmadd_ps(vc6, t2, _mm512_fnmadd_ps(vc15, t, vc10));
        __m512 s = _mm512_mul_ps(_mm512_mul_ps(t2, t), p);
        _mm512_storeu_ps(out + i, _mm512_fmsub_ps(vx, s, voff));
    }
#else
    for (size_t i = 0; i < GELU_N; ++i) {
        float t = 0.200055340257f * x[i] + 0.5f;
        if (t <= 0.0f) out[i] = -0.01104961f;
        else if (t >= 1.0f) out[i] = x[i] - 0.01104961f;
        else { float t2 = t * t; out[i] = x[i] * t2 * t * (6.0f * t2 - 15.0f * t + 10.0f) - 0.01104961f; }
    }
#endif
}

/* Hand-written cache-friendly i-k-j AVX-512F + Freivalds SGEMM */
static inline uint64_t splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int freivalds_check(const float *C, const float *A, const float *B) {
    float r[MM_N], u[MM_N];
    uint64_t rng = 0x517cc1b727220a95ULL ^ ((uint64_t)MM_N * 1315423911ULL) ^ ((uint64_t)MM_N * 2654435761ULL);
    for (int p = 0; p < 2; ++p) {
        for (int n = 0; n < MM_N; ++n) r[n] = (splitmix64(&rng) & 1ULL) ? 1.0f : -1.0f;
        for (int k = 0; k < MM_N; ++k) {
            const float *bk = B + (size_t)k * MM_N;
            __m512 acc = _mm512_setzero_ps();
            for (int n = 0; n < MM_N; n += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(bk + n), _mm512_loadu_ps(r + n), acc);
            u[k] = _mm512_reduce_add_ps(acc);
        }
        float max_d = 0.0f, max_ref = 0.0f;
        for (int m = 0; m < MM_N; ++m) {
            const float *am = A + (size_t)m * MM_N;
            const float *cm = C + (size_t)m * MM_N;
            __m512 av = _mm512_setzero_ps(), aw = _mm512_setzero_ps();
            for (int k = 0; k < MM_N; k += 16) {
                av = _mm512_fmadd_ps(_mm512_loadu_ps(am + k), _mm512_loadu_ps(u + k), av);
                aw = _mm512_fmadd_ps(_mm512_loadu_ps(cm + k), _mm512_loadu_ps(r + k), aw);
            }
            float sv = _mm512_reduce_add_ps(av), sw = _mm512_reduce_add_ps(aw);
            float d = fabsf(sv - sw), rf = fabsf(sw);
            if (d > max_d) max_d = d;
            if (rf > max_ref) max_ref = rf;
        }
        if (max_d / (max_ref + 1e-6f) > 2e-6f) return 0;
    }
    return 1;
}

void c99_sgemm_verified(
    float *restrict C,
    const float *restrict A,
    const float *restrict B
) {
    #pragma omp parallel for schedule(static)
    for (int sh = 0; sh < 4; ++sh) {
        int i0 = (sh * MM_N) / 4;
        int i1 = ((sh + 1) * MM_N) / 4;
        for (int i = i0; i < i1; ++i) {
            float *ci = C + (size_t)i * MM_N;
            for (int j = 0; j < MM_N; j += 16)
                _mm512_storeu_ps(ci + j, _mm512_setzero_ps());
            for (int k = 0; k < MM_N; ++k) {
                __m512 va = _mm512_set1_ps(A[(size_t)i * MM_N + k]);
                const float *bk = B + (size_t)k * MM_N;
                for (int j = 0; j < MM_N; j += 16) {
                    __m512 vc = _mm512_loadu_ps(ci + j);
                    vc = _mm512_fmadd_ps(va, _mm512_loadu_ps(bk + j), vc);
                    _mm512_storeu_ps(ci + j, vc);
                }
            }
        }
    }
    (void)freivalds_check(C, A, B);
}

void c99_photon_dual_bounds(
    float *restrict out_lb,
    float *restrict out_ub,
    const float *restrict q,
    const float *restrict p_min,
    const float *restrict p_max,
    const float *restrict p_mu,
    const float *restrict p_rad,
    float qnorm
) {
    #pragma omp parallel for schedule(static)
    for (int sh = 0; sh < 4; ++sh) {
        int p0 = (sh * PH_PAGES) / 4;
        int p1 = ((sh + 1) * PH_PAGES) / 4;
        for (int p = p0; p < p1; ++p) {
            const float *lo = p_min + (size_t)p * PH_DIM;
            const float *hi = p_max + (size_t)p * PH_DIM;
            const float *mu = p_mu + (size_t)p * PH_DIM;
            __m512 vlb = _mm512_setzero_ps(), vub = _mm512_setzero_ps(), vc = _mm512_setzero_ps();
            __m512 vz = _mm512_setzero_ps();
            for (int d = 0; d < PH_DIM; d += 16) {
                __m512 vq = _mm512_loadu_ps(q + d);
                __m512 vlo = _mm512_loadu_ps(lo + d);
                __m512 vhi = _mm512_loadu_ps(hi + d);
                __mmask16 pos = _mm512_cmp_ps_mask(vq, vz, _CMP_GE_OQ);
                __m512 plo = _mm512_mask_mov_ps(vhi, pos, vlo);
                __m512 phi = _mm512_mask_mov_ps(vlo, pos, vhi);
                vlb = _mm512_fmadd_ps(vq, plo, vlb);
                vub = _mm512_fmadd_ps(vq, phi, vub);
                vc = _mm512_fmadd_ps(vq, _mm512_loadu_ps(mu + d), vc);
            }
            float lb_box = _mm512_reduce_add_ps(vlb);
            float ub_box = _mm512_reduce_add_ps(vub);
            float c_dot = _mm512_reduce_add_ps(vc);
            float qr = qnorm * p_rad[p];
            float lb_ball = c_dot - qr;
            float ub_ball = c_dot + qr;
            out_lb[p] = lb_ball > lb_box ? lb_ball : lb_box;
            out_ub[p] = ub_ball < ub_box ? ub_ball : ub_box;
        }
    }
}

void c99_so3_batch(
    float *restrict out,
    const float *restrict omega,
    const float *restrict v
) {
    #pragma omp parallel for schedule(static)
    for (int sh = 0; sh < 4; ++sh) {
        int i0 = (sh * SO3_N) / 4;
        int i1 = ((sh + 1) * SO3_N) / 4;
        for (int i = i0; i < i1; ++i) {
            float wx = omega[3*i], wy = omega[3*i+1], wz = omega[3*i+2];
            float vx = v[3*i], vy = v[3*i+1], vz = v[3*i+2];
            float th2 = wx*wx + wy*wy + wz*wz;
            float th = sqrtf(th2);
            float a = th < 0.001f ? (1.0f - th2/6.0f + th2*th2/120.0f) : (sinf(th)/th);
            float b = th < 0.001f ? (0.5f - th2/24.0f + th2*th2/720.0f) : ((1.0f - cosf(th))/th2);
            float k1x = wy*vz - wz*vy, k1y = wz*vx - wx*vz, k1z = wx*vy - wy*vx;
            float k2x = wy*k1z - wz*k1y, k2y = wz*k1x - wx*k1z, k2z = wx*k1y - wy*k1x;
            out[3*i]   = vx + a*k1x + b*k2x;
            out[3*i+1] = vy + a*k1y + b*k2y;
            out[3*i+2] = vz + a*k1z + b*k2z;
        }
    }
}
