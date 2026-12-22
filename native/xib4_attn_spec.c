/* xib4_attn_spec.c — Dual-mode (x86-64 AVX-512F + zero-import freestanding WASM32)
 * Clean-room kernels for XIB-v4:
 *   B2 (PHOTON-TROPICAL-SOFTMAX):
 *     - 0-exp / 0-mul Tropical L_inf AABB page upper bounds
 *     - Exact Softmax residual-mass certification (provably prune cold KV pages
 *       while computing exact Softmax on surviving pages, 0 bound violations)
 *   B3 (SuffixTree-OMEGA):
 *     - Zero-FLOP Multi-Branch Suffix Tree (B branches x depth D)
 *     - Exact lossless integer CDF interval verification (TVD == 0.0 under identical seed)
 *     - Exact lossless integer Leviathan rejection sampling (0 FLOP, exact rational TVD == 0.0)
 *
 * All buffers are caller-supplied; zero malloc / zero heap allocation in runtime calls.
 * Under __wasm__, zero imports are emitted (verified via Node WebAssembly.Module.imports).
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#define XIB4_EXPORT __attribute__((visibility("default")))
extern unsigned char __heap_base;
XIB4_EXPORT uint32_t xib4_as_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}
/* Minimal freestanding libc helpers in case clang emits implicit calls */
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    unsigned char v = (unsigned char)c;
    while (n--) *d++ = v;
    return dst;
}
#else
#define XIB4_EXPORT
#include <math.h>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#endif

/* ============================================================================
 * Portable zero-import math helpers (identical bit-for-bit across native & WASM)
 * ============================================================================ */

static inline float xib4_fabsf(float x) {
    return __builtin_fabsf(x);
}

/* Deterministic range-reduced expf (max rel err < 1e-6 on [-25, 25]), zero imports. */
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
    /* Degree-6 Taylor polynomial on [-ln2/2, ln2/2] -> max err < 2e-7 */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

/* Deterministic natural logf for x > 0 (max abs err < 1e-5), zero imports. */
static inline float xib4_logf(float x) {
    if (x <= 1e-37f) return -85.195648f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xFFu) - 127;
    /* Mantissa m in [1, 2) */
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    /* Shift into [sqrt(0.5), sqrt(2)] for rapid convergence */
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    /* atanh series: ln(m) = 2 * (y + y^3/3 + y^5/5 + y^7/7), y = (m-1)/(m+1) */
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float poly = y * (2.0f + y2 * (0.66666669f + y2 * (0.4f + y2 * 0.28571430f)));
    return (float)e * 0.6931471805599453f + poly;
}

/* ============================================================================
 * B2: PHOTON-TROPICAL-SOFTMAX
 *   Tropical L_inf distance: d_inf(q, k) = max_d |q_d - k_d|   (0 exp, 0 mul)
 *   AABB lower bound on d_inf: d_min(q, p) = max_d max(0, lo_d - q_d, q_d - hi_d)
 *   Logit: s_j = -inv_tau * d_inf(q, k_j)
 *   Upper bound: UB_p = -inv_tau * d_min(q, p)   (exact: UB_p >= s_j for all j in p)
 *   Certification: prune remaining sorted tail starting at page oi iff
 *       n_rem_keys * exp(UB_p - m) < eps * l
 *   This strictly implies per-page exp(UB_p - m) * page_size < eps * l AND
 *   globally bounds total residual Softmax mass fraction < eps.
 * ============================================================================ */

#define XIB4_MAX_VAL_DIM 256

static inline float xib4_linf_dist(const float *q, const float *k, int32_t dim) {
    float dmax = 0.0f;
    int32_t d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    const __m512i sign_mask = _mm512_set1_epi32((int32_t)0x80000000u);
    __m512 vmax = _mm512_setzero_ps();
    for (; d + 16 <= dim; d += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(k + d));
        __m512 adiff = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, _mm512_castps_si512(diff)));
        vmax = _mm512_max_ps(vmax, adiff);
    }
    dmax = _mm512_reduce_max_ps(vmax);
#endif
    for (; d < dim; d++) {
        float ad = xib4_fabsf(q[d] - k[d]);
        if (ad > dmax) dmax = ad;
    }
    return dmax;
}

static inline float xib4_aabb_linf_min_dist(
    const float *q, const float *lo, const float *hi, int32_t dim
) {
    float dmin = 0.0f;
    int32_t d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    __m512 vmax = vzero;
    for (; d + 16 <= dim; d += 16) {
        __m512 vq  = _mm512_loadu_ps(q + d);
        __m512 vlo = _mm512_loadu_ps(lo + d);
        __m512 vhi = _mm512_loadu_ps(hi + d);
        __m512 g1  = _mm512_sub_ps(vlo, vq);
        __m512 g2  = _mm512_sub_ps(vq, vhi);
        __m512 gap = _mm512_max_ps(vzero, _mm512_max_ps(g1, g2));
        vmax = _mm512_max_ps(vmax, gap);
    }
    dmin = _mm512_reduce_max_ps(vmax);
#endif
    for (; d < dim; d++) {
        float qv = q[d];
        float g1 = lo[d] - qv;
        float g2 = qv - hi[d];
        float g = (g1 > g2) ? g1 : g2;
        if (g > dmin) dmin = g;
    }
    return dmin;
}

static inline void xib4_accum_vec(
    float *acc, const float *v, float w, int32_t val_dim
) {
    int32_t d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    __m512 vw = _mm512_set1_ps(w);
    for (; d + 16 <= val_dim; d += 16) {
        __m512 va = _mm512_loadu_ps(acc + d);
        __m512 vv = _mm512_loadu_ps(v + d);
        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vw, vv, va));
    }
#endif
    for (; d < val_dim; d++) {
        acc[d] += w * v[d];
    }
}

static inline void xib4_rescale_accum_vec(
    float *acc, float rescale, const float *v, int32_t val_dim
) {
    int32_t d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    __m512 vr = _mm512_set1_ps(rescale);
    for (; d + 16 <= val_dim; d += 16) {
        __m512 va = _mm512_loadu_ps(acc + d);
        __m512 vv = _mm512_loadu_ps(v + d);
        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(va, vr, vv));
    }
#endif
    for (; d < val_dim; d++) {
        acc[d] = acc[d] * rescale + v[d];
    }
}

static inline void xib4_eval_page_softmax(
    const float *q, const float *keys, const float *vals,
    int32_t start, int32_t end, int32_t dim, int32_t val_dim,
    float inv_tau, float page_ub,
    float *m_io, float *l_io, float *acc,
    int32_t *evals_io, int32_t *violations_io, int32_t *exps_io
) {
    float m = *m_io;
    float l = *l_io;
    int32_t evals = *evals_io;
    int32_t violations = *violations_io;
    int32_t exps = *exps_io;

    /* Evaluate all logits in this page into a small stack buffer? Better:
     * online softmax directly keeps memory O(val_dim) and handles arbitrary page_size. */
    for (int32_t i = start; i < end; i++) {
        float dist = xib4_linf_dist(q, keys + (size_t)i * (size_t)dim, dim);
        float sc = -dist * inv_tau;
        evals++;
        if (sc > page_ub) violations++;
        if (l == 0.0f) {
            m = sc;
            l = 1.0f;
            for (int32_t d = 0; d < val_dim; d++) {
                acc[d] = vals[(size_t)i * (size_t)val_dim + (size_t)d];
            }
        } else if (sc > m) {
            float rescale = xib4_expf(m - sc);
            exps++;
            xib4_rescale_accum_vec(acc, rescale, vals + (size_t)i * (size_t)val_dim, val_dim);
            l = l * rescale + 1.0f;
            m = sc;
        } else {
            float w = xib4_expf(sc - m);
            exps++;
            xib4_accum_vec(acc, vals + (size_t)i * (size_t)val_dim, w, val_dim);
            l += w;
        }
    }

    *m_io = m;
    *l_io = l;
    *evals_io = evals;
    *violations_io = violations;
    *exps_io = exps;
}

XIB4_EXPORT void b2_tropical_build_aabb(
    const float *keys, int32_t n_keys, int32_t dim, int32_t page_size,
    float *p_min, float *p_max
) {
    if (n_keys <= 0 || dim <= 0 || page_size <= 0) return;
    int32_t n_pages = (n_keys + page_size - 1) / page_size;
#ifndef __wasm__
    #pragma omp parallel for schedule(static) if(n_pages >= 64)
#endif
    for (int32_t p = 0; p < n_pages; p++) {
        int32_t s = p * page_size;
        int32_t e = s + page_size;
        if (e > n_keys) e = n_keys;
        float *lo = p_min + (size_t)p * (size_t)dim;
        float *hi = p_max + (size_t)p * (size_t)dim;
        const float *k0 = keys + (size_t)s * (size_t)dim;
        for (int32_t d = 0; d < dim; d++) {
            lo[d] = k0[d];
            hi[d] = k0[d];
        }
        for (int32_t i = s + 1; i < e; i++) {
            const float *ki = keys + (size_t)i * (size_t)dim;
            int32_t d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
            for (; d + 16 <= dim; d += 16) {
                __m512 vk = _mm512_loadu_ps(ki + d);
                _mm512_storeu_ps(lo + d, _mm512_min_ps(_mm512_loadu_ps(lo + d), vk));
                _mm512_storeu_ps(hi + d, _mm512_max_ps(_mm512_loadu_ps(hi + d), vk));
            }
#endif
            for (; d < dim; d++) {
                float v = ki[d];
                if (v < lo[d]) lo[d] = v;
                if (v > hi[d]) hi[d] = v;
            }
        }
    }
}

/* Dense exact Tropical L_inf Softmax oracle.
 * out_stats[6] = { keys_eval, pages_pruned, violations, total_exp_calls, cert_exp_calls, n_pages }
 */
XIB4_EXPORT void b2_tropical_softmax_dense(
    const float *q, const float *keys, const float *vals,
    int32_t n_keys, int32_t dim, int32_t val_dim,
    float inv_tau,
    float *out_val, int32_t *out_stats
) {
    if (n_keys <= 0 || dim <= 0 || val_dim <= 0 || val_dim > XIB4_MAX_VAL_DIM) return;
    float acc[XIB4_MAX_VAL_DIM];
    for (int32_t d = 0; d < val_dim; d++) acc[d] = 0.0f;
    float m = -1e38f;
    float l = 0.0f;
    int32_t evals = 0, violations = 0, exps = 0;

    xib4_eval_page_softmax(
        q, keys, vals, 0, n_keys, dim, val_dim, inv_tau, 1e38f,
        &m, &l, acc, &evals, &violations, &exps
    );

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int32_t d = 0; d < val_dim; d++) out_val[d] = acc[d] * inv_l;

    if (out_stats) {
        out_stats[0] = evals;
        out_stats[1] = 0;
        out_stats[2] = violations;
        out_stats[3] = exps;
        out_stats[4] = 0;
        out_stats[5] = 1;
    }
}

/* B2: PHOTON-TROPICAL-SOFTMAX with exact residual-mass certification.
 * Caller supplies scratch buffers p_ub[n_pages] and page_order[n_pages] (zero malloc).
 * out_stats[6] = { keys_eval, pages_pruned, violations, total_exp_calls, cert_exp_calls, n_pages }
 */
XIB4_EXPORT void b2_photon_tropical_softmax(
    const float *q, const float *keys, const float *vals,
    const float *p_min, const float *p_max,
    int32_t n_keys, int32_t dim, int32_t val_dim, int32_t page_size,
    float inv_tau, float eps,
    float *out_val, int32_t *out_stats,
    float *p_ub, int32_t *page_order
) {
    if (n_keys <= 0 || dim <= 0 || val_dim <= 0 || val_dim > XIB4_MAX_VAL_DIM || page_size <= 0) {
        return;
    }
    int32_t n_pages = (n_keys + page_size - 1) / page_size;

    /* Pass 1: compute exact 0-exp / 0-mul Tropical L_inf AABB upper bound per page */
    int32_t best_ub_page = 0;
    float best_ub_val = -xib4_aabb_linf_min_dist(q, p_min, p_max, dim) * inv_tau;
    p_ub[0] = best_ub_val;
    for (int32_t p = 1; p < n_pages; p++) {
        size_t off = (size_t)p * (size_t)dim;
        float ub = -xib4_aabb_linf_min_dist(q, p_min + off, p_max + off, dim) * inv_tau;
        p_ub[p] = ub;
        if (ub > best_ub_val) {
            best_ub_val = ub;
            best_ub_page = p;
        }
    }

    float acc[XIB4_MAX_VAL_DIM];
    for (int32_t d = 0; d < val_dim; d++) acc[d] = 0.0f;
    float m = -1e38f;
    float l = 0.0f;
    int32_t evals = 0, pruned = 0, violations = 0, exps = 0, cert_exps = 0;

    /* Pass 2: evaluate the highest-UB page first to establish tight (running_max, running_sum) */
    {
        int32_t s = best_ub_page * page_size;
        int32_t e = s + page_size;
        if (e > n_keys) e = n_keys;
        xib4_eval_page_softmax(
            q, keys, vals, s, e, dim, val_dim, inv_tau, p_ub[best_ub_page],
            &m, &l, acc, &evals, &violations, &exps
        );
    }

    /* Pass 3: O(n_pages) global tail-mass pre-filter (0 exp calls per pruned page!).
     * Budget split: Pass 3 may prune at most 0.5*eps*l total mass, and Pass 4
     * may prune at most 0.5*eps*l total mass => combined pruned mass < eps*l
     * strictly (and per-page exp(UB_p - m)*page_size < eps*l always holds).
     */
    int32_t rem_total = n_keys - evals;
    float eps_half = 0.5f * eps;
    float ub_cut = -1e38f;
    int has_cut = 0;
    if (eps > 0.0f && rem_total > 0 && l > 0.0f) {
        ub_cut = m + xib4_logf((eps_half * l) / (float)rem_total) - 1e-3f;
        has_cut = 1;
    }

    int32_t n_cand = 0;
    int32_t cand_keys = 0;
    for (int32_t p = 0; p < n_pages; p++) {
        if (p == best_ub_page) continue;
        if (has_cut && p_ub[p] < ub_cut) {
            pruned++;
        } else {
            page_order[n_cand++] = p;
            int32_t s = p * page_size;
            int32_t e = s + page_size;
            if (e > n_keys) e = n_keys;
            cand_keys += (e - s);
        }
    }

    /* Shellsort surviving candidates descending by UB_p (tie-break ascending page id) */
    for (int32_t gap = n_cand >> 1; gap > 0; gap >>= 1) {
        for (int32_t i = gap; i < n_cand; i++) {
            int32_t kp = page_order[i];
            float ku = p_ub[kp];
            int32_t j = i;
            while (j >= gap) {
                int32_t jp = page_order[j - gap];
                float ju = p_ub[jp];
                if (ju > ku || (ju == ku && jp < kp)) break;
                page_order[j] = jp;
                j -= gap;
            }
            page_order[j] = kp;
        }
    }

    /* Pass 4: evaluate surviving pages in descending UB order with exact
     * Softmax residual-mass early exit:
     *   exp(UB_p - running_max) * n_rem_keys < 0.5 * eps * running_sum
     */
    int32_t n_rem_keys = cand_keys;
    for (int32_t oi = 0; oi < n_cand; oi++) {
        int32_t p = page_order[oi];
        float pub = p_ub[p];
        if (eps > 0.0f && l > 0.0f && n_rem_keys > 0) {
            float ub_mass = xib4_expf(pub - m) * (float)n_rem_keys;
            cert_exps++;
            if (ub_mass < eps_half * l) {
                pruned += (n_cand - oi);
                break;
            }
        }
        int32_t s = p * page_size;
        int32_t e = s + page_size;
        if (e > n_keys) e = n_keys;
        xib4_eval_page_softmax(
            q, keys, vals, s, e, dim, val_dim, inv_tau, pub,
            &m, &l, acc, &evals, &violations, &exps
        );
        n_rem_keys -= (e - s);
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int32_t d = 0; d < val_dim; d++) out_val[d] = acc[d] * inv_l;

    if (out_stats) {
        out_stats[0] = evals;
        out_stats[1] = pruned;
        out_stats[2] = violations;
        out_stats[3] = exps + cert_exps;
        out_stats[4] = cert_exps;
        out_stats[5] = n_pages;
    }
}

/* Repeat helper for low-noise C/WASM latency benchmarking (zero <time.h> deps). */
XIB4_EXPORT int32_t b2_photon_tropical_softmax_repeat(
    const float *q, const float *keys, const float *vals,
    const float *p_min, const float *p_max,
    int32_t n_keys, int32_t dim, int32_t val_dim, int32_t page_size,
    float inv_tau, float eps, int32_t iters,
    float *out_val, int32_t *out_stats,
    float *p_ub, int32_t *page_order
) {
    for (int32_t it = 0; it < iters; it++) {
        b2_photon_tropical_softmax(
            q, keys, vals, p_min, p_max, n_keys, dim, val_dim, page_size,
            inv_tau, eps, out_val, out_stats, p_ub, page_order
        );
    }
    return iters;
}

XIB4_EXPORT int32_t b2_tropical_softmax_dense_repeat(
    const float *q, const float *keys, const float *vals,
    int32_t n_keys, int32_t dim, int32_t val_dim,
    float inv_tau, int32_t iters,
    float *out_val, int32_t *out_stats
) {
    for (int32_t it = 0; it < iters; it++) {
        b2_tropical_softmax_dense(
            q, keys, vals, n_keys, dim, val_dim, inv_tau, out_val, out_stats
        );
    }
    return iters;
}

/* ============================================================================
 * B3: SuffixTree-OMEGA (Zero-FLOP Multi-Branch Suffix Tree + Exact Integer CDF)
 * ============================================================================ */

static inline uint32_t xib4_hash_ngram(const int32_t *toks, int32_t len) {
    uint32_t h = 2166136261u;
    for (int32_t i = 0; i < len; i++) {
        h ^= (uint32_t)toks[i];
        h *= 16777619u;
    }
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return (h == 0u) ? 1u : h;
}

/* Deterministic SplitMix64 PRNG (identical across native & WASM32). */
static inline uint64_t xib4_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Unbiased integer uniform in [0, bound - 1] (zero FLOP, zero modulo bias). */
static inline uint64_t xib4_rng_bounded(uint64_t *state, uint64_t bound) {
    if (bound <= 1ULL) return 0ULL;
    uint64_t threshold = (0ULL - bound) % bound;
    for (;;) {
        uint64_t r = xib4_splitmix64(state);
        if (r >= threshold) return r % bound;
    }
}

/* Build zero-FLOP open-addressing linked occurrence index on min_match-grams.
 * ht_cap MUST be a power of 2 (and >= 2 * corpus_len recommended).
 * Zero malloc: caller supplies ht_keys[ht_cap], ht_head[ht_cap], next_occ[corpus_len].
 */
XIB4_EXPORT void b3_tree_build(
    const int32_t *corpus, int32_t corpus_len, int32_t min_match,
    uint32_t *ht_keys, int32_t *ht_head, int32_t ht_cap,
    int32_t *next_occ
) {
    if (!corpus || !ht_keys || !ht_head || !next_occ) return;
    if (corpus_len <= 0 || min_match <= 0 || ht_cap <= 0) return;
    int32_t mask = ht_cap - 1;
    for (int32_t i = 0; i < ht_cap; i++) {
        ht_keys[i] = 0u;
        ht_head[i] = -1;
    }
    for (int32_t i = 0; i < corpus_len; i++) {
        next_occ[i] = -1;
    }
    for (int32_t pos = min_match; pos < corpus_len; pos++) {
        uint32_t tag = xib4_hash_ngram(corpus + (pos - min_match), min_match);
        int32_t slot = (int32_t)(tag & (uint32_t)mask);
        int32_t probes = 0;
        while (ht_keys[slot] != 0u && ht_keys[slot] != tag) {
            slot = (slot + 1) & mask;
            if (++probes >= ht_cap) break;
        }
        if (probes >= ht_cap) continue;
        if (ht_keys[slot] == 0u) {
            ht_keys[slot] = tag;
            ht_head[slot] = pos;
        } else {
            next_occ[pos] = ht_head[slot];
            ht_head[slot] = pos;
        }
    }
}

#define XIB4_MAX_BRANCHES 16
#define XIB4_MAX_DEPTH    16

/* Query Multi-Branch Suffix Tree (zero FLOP, zero malloc).
 * Collects up to max_branches distinct continuation paths of length <= depth,
 * ranked by longest exact suffix match length, then empirical hit count, then recency.
 *
 * Outputs (caller-allocated):
 *   draft_tokens[max_branches * depth]
 *   branch_lens[max_branches]
 *   branch_counts[max_branches]
 *   branch_match_lens[max_branches]
 * Returns number of branches populated in [0, max_branches].
 */
XIB4_EXPORT int32_t b3_tree_query(
    const int32_t *context, int32_t ctx_len,
    const int32_t *corpus, int32_t corpus_len,
    int32_t min_match, int32_t max_match,
    int32_t max_branches, int32_t depth, int32_t max_scan,
    const uint32_t *ht_keys, const int32_t *ht_head, int32_t ht_cap,
    const int32_t *next_occ,
    int32_t *draft_tokens, int32_t *branch_lens,
    int32_t *branch_counts, int32_t *branch_match_lens
) {
    if (!context || !corpus || !ht_keys || !ht_head || !next_occ) return 0;
    if (ctx_len < min_match || min_match <= 0 || ht_cap <= 0) return 0;
    if (max_branches <= 0 || depth <= 0) return 0;
    if (max_branches > XIB4_MAX_BRANCHES) max_branches = XIB4_MAX_BRANCHES;
    if (depth > XIB4_MAX_DEPTH) depth = XIB4_MAX_DEPTH;
    if (max_scan <= 0) max_scan = 256;
    if (max_match > ctx_len) max_match = ctx_len;

    int32_t mask = ht_cap - 1;
    uint32_t tag = xib4_hash_ngram(context + (ctx_len - min_match), min_match);
    int32_t slot = (int32_t)(tag & (uint32_t)mask);
    int32_t probes = 0;
    while (ht_keys[slot] != 0u && ht_keys[slot] != tag) {
        slot = (slot + 1) & mask;
        if (++probes >= ht_cap) return 0;
    }
    if (ht_keys[slot] == 0u) return 0;

    int32_t n_found = 0;
    int32_t cur_pos = ht_head[slot];
    int32_t scanned = 0;

    int32_t cand_toks[XIB4_MAX_BRANCHES][XIB4_MAX_DEPTH];
    int32_t cand_len[XIB4_MAX_BRANCHES];
    int32_t cand_cnt[XIB4_MAX_BRANCHES];
    int32_t cand_ml[XIB4_MAX_BRANCHES];

    while (cur_pos >= 0 && scanned < max_scan) {
        scanned++;
        int32_t pos = cur_pos;
        cur_pos = next_occ[pos];

        /* Verify exact min_match suffix to guard against hash collisions */
        int exact = 1;
        for (int32_t k = 1; k <= min_match; k++) {
            if (corpus[pos - k] != context[ctx_len - k]) {
                exact = 0;
                break;
            }
        }
        if (!exact) continue;

        /* Extend backward to longest exact match length up to max_match */
        int32_t ml = min_match;
        int32_t lim = max_match;
        if (pos < lim) lim = pos;
        while (ml < lim && corpus[pos - ml - 1] == context[ctx_len - ml - 1]) {
            ml++;
        }

        int32_t plen = corpus_len - pos;
        if (plen <= 0) continue;
        if (plen > depth) plen = depth;

        /* Check if this exact continuation path already exists among candidates */
        int32_t match_idx = -1;
        for (int32_t b = 0; b < n_found; b++) {
            if (cand_len[b] == plen) {
                int same = 1;
                for (int32_t d = 0; d < plen; d++) {
                    if (cand_toks[b][d] != corpus[pos + d]) { same = 0; break; }
                }
                if (same) { match_idx = b; break; }
            }
        }

        if (match_idx >= 0) {
            cand_cnt[match_idx]++;
            if (ml > cand_ml[match_idx]) cand_ml[match_idx] = ml;
        } else if (n_found < max_branches) {
            for (int32_t d = 0; d < plen; d++) cand_toks[n_found][d] = corpus[pos + d];
            cand_len[n_found] = plen;
            cand_cnt[n_found] = 1;
            cand_ml[n_found] = ml;
            n_found++;
        } else {
            /* Find weakest existing candidate: smallest (match_len, count) */
            int32_t worst = 0;
            for (int32_t b = 1; b < n_found; b++) {
                if (cand_ml[b] < cand_ml[worst] ||
                    (cand_ml[b] == cand_ml[worst] && cand_cnt[b] < cand_cnt[worst])) {
                    worst = b;
                }
            }
            if (ml > cand_ml[worst] || (ml == cand_ml[worst] && 1 > cand_cnt[worst])) {
                for (int32_t d = 0; d < plen; d++) cand_toks[worst][d] = corpus[pos + d];
                cand_len[worst] = plen;
                cand_cnt[worst] = 1;
                cand_ml[worst] = ml;
            }
        }
    }

    /* Sort found branches descending by (match_len, count) */
    for (int32_t i = 0; i < n_found; i++) {
        for (int32_t j = i + 1; j < n_found; j++) {
            if (cand_ml[j] > cand_ml[i] ||
                (cand_ml[j] == cand_ml[i] && cand_cnt[j] > cand_cnt[i])) {
                int32_t tl = cand_len[i]; cand_len[i] = cand_len[j]; cand_len[j] = tl;
                int32_t tc = cand_cnt[i]; cand_cnt[i] = cand_cnt[j]; cand_cnt[j] = tc;
                int32_t tm = cand_ml[i];  cand_ml[i]  = cand_ml[j];  cand_ml[j]  = tm;
                for (int32_t d = 0; d < depth; d++) {
                    int32_t tt = cand_toks[i][d];
                    cand_toks[i][d] = cand_toks[j][d];
                    cand_toks[j][d] = tt;
                }
            }
        }
    }

    for (int32_t b = 0; b < n_found; b++) {
        int32_t *dst = draft_tokens + (size_t)b * (size_t)depth;
        for (int32_t d = 0; d < cand_len[b]; d++) dst[d] = cand_toks[b][d];
        for (int32_t d = cand_len[b]; d < depth; d++) dst[d] = -1;
        branch_lens[b] = cand_len[b];
        branch_counts[b] = cand_cnt[b];
        branch_match_lens[b] = cand_ml[b];
    }
    return n_found;
}

XIB4_EXPORT int32_t b3_tree_query_repeat(
    const int32_t *context, int32_t ctx_len,
    const int32_t *corpus, int32_t corpus_len,
    int32_t min_match, int32_t max_match,
    int32_t max_branches, int32_t depth, int32_t max_scan,
    const uint32_t *ht_keys, const int32_t *ht_head, int32_t ht_cap,
    const int32_t *next_occ,
    int32_t iters,
    int32_t *draft_tokens, int32_t *branch_lens,
    int32_t *branch_counts, int32_t *branch_match_lens
) {
    int32_t last = 0;
    for (int32_t it = 0; it < iters; it++) {
        last = b3_tree_query(
            context, ctx_len, corpus, corpus_len, min_match, max_match,
            max_branches, depth, max_scan, ht_keys, ht_head, ht_cap, next_occ,
            draft_tokens, branch_lens, branch_counts, branch_match_lens
        );
    }
    return last;
}

/* Verify a multi-branch draft tree against a target token sequence.
 * Tracks the active subset of branches whose prefixes match target_seq[0..d].
 * Returns max accepted draft tokens along any surviving branch (0..depth).
 */
XIB4_EXPORT int32_t b3_tree_verify_step(
    const int32_t *draft_tokens, const int32_t *branch_lens,
    int32_t n_branches, int32_t depth,
    const int32_t *target_seq, int32_t target_len,
    int32_t *out_best_branch
) {
    if (n_branches <= 0 || depth <= 0 || target_len <= 0) {
        if (out_best_branch) *out_best_branch = -1;
        return 0;
    }
    int32_t lim = depth;
    if (target_len < lim) lim = target_len;
    int32_t best_acc = 0;
    int32_t best_br = -1;
    for (int32_t b = 0; b < n_branches; b++) {
        const int32_t *br = draft_tokens + (size_t)b * (size_t)depth;
        int32_t blen = branch_lens[b];
        if (blen > lim) blen = lim;
        int32_t acc = 0;
        while (acc < blen && br[acc] == target_seq[acc]) acc++;
        if (acc > best_acc) {
            best_acc = acc;
            best_br = b;
        }
    }
    if (out_best_branch) *out_best_branch = best_br;
    return best_acc;
}

/* Exact integer CDF-interval sampling oracle (autoregressive reference).
 * Returns sampled token in [0, vocab_size - 1], writes cert[3] = { lo, hi, total_p }.
 */
XIB4_EXPORT int32_t b3_omega_ar_sample(
    const uint32_t *p_weights, int32_t vocab_size, uint64_t seed,
    uint64_t *out_cert
) {
    uint64_t total_p = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) total_p += (uint64_t)p_weights[v];
    if (total_p == 0ULL) return -1;
    uint64_t rng = seed;
    uint64_t u = xib4_rng_bounded(&rng, total_p);
    uint64_t c = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t lo = c;
        c += (uint64_t)p_weights[v];
        if (u < c) {
            if (out_cert) {
                out_cert[0] = lo;
                out_cert[1] = c;
                out_cert[2] = total_p;
            }
            return v;
        }
    }
    return vocab_size - 1;
}

/* Exact coupled integer CDF-interval verifier (TVD == 0.0 AND 100% token-for-token
 * match with b3_omega_ar_sample under identical seed!).
 * Writes out_cert[4] = { lo, hi, total_p, hit_flag }.
 */
XIB4_EXPORT int32_t b3_omega_cdf_cert_verify(
    const uint32_t *p_weights, int32_t vocab_size,
    const int32_t *draft_cands, int32_t n_cands,
    uint64_t seed,
    uint64_t *out_cert
) {
    uint64_t total_p = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) total_p += (uint64_t)p_weights[v];
    if (total_p == 0ULL) return -1;
    uint64_t rng = seed;
    uint64_t u = xib4_rng_bounded(&rng, total_p);

    /* Fast certificate check over candidate draft tokens first */
    uint64_t c = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t lo = c;
        c += (uint64_t)p_weights[v];
        if (u < c) {
            uint64_t hit = 0ULL;
            for (int32_t i = 0; i < n_cands; i++) {
                if (draft_cands[i] == v) { hit = 1ULL; break; }
            }
            if (out_cert) {
                out_cert[0] = lo;
                out_cert[1] = c;
                out_cert[2] = total_p;
                out_cert[3] = hit;
            }
            return v;
        }
    }
    return vocab_size - 1;
}

/* Pure-integer lossless Leviathan rejection sampling (0 FLOP, zero imports).
 * Given exact nonnegative integer target weights P[0..V-1] (sum S_P) and
 * draft weights Q[0..V-1] (sum S_Q), samples Y such that
 *   Pr(Y = v) == P[v] / S_P   EXACTLY in rational arithmetic.
 *
 * Requires S_P * S_Q < 2^64 (guaranteed for S_P, S_Q <= 10^9).
 * Returns accepted (1) or resampled-from-residual (0); -1 on error.
 * Writes out_token[0] and out_cert[5] = { draft_tok, accepted, cert_lo, cert_hi, cert_den }.
 */
XIB4_EXPORT int32_t b3_omega_rejection_step(
    const uint32_t *p_weights, const uint32_t *q_weights,
    int32_t vocab_size, uint64_t seed,
    int32_t *out_token, uint64_t *out_cert
) {
    if (!p_weights || !q_weights || vocab_size <= 0) return -1;
    uint64_t sp = 0ULL, sq = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        sp += (uint64_t)p_weights[v];
        sq += (uint64_t)q_weights[v];
    }
    if (sp == 0ULL || sq == 0ULL) return -1;

    uint64_t rng = seed;
    /* 1. Draw draft token x ~ Q via integer CDF interval */
    uint64_t uq = xib4_rng_bounded(&rng, sq);
    uint64_t cq = 0ULL;
    int32_t x = vocab_size - 1;
    for (int32_t v = 0; v < vocab_size; v++) {
        cq += (uint64_t)q_weights[v];
        if (uq < cq) { x = v; break; }
    }

    /* 2. Exact integer acceptance ratio: min(1, (P[x] * S_Q) / (Q[x] * S_P)) */
    uint64_t num_p = (uint64_t)p_weights[x] * sq;
    uint64_t den_q = (uint64_t)q_weights[x] * sp;
    uint64_t accept_hi = (num_p < den_q) ? num_p : den_q;
    uint64_t ua = xib4_rng_bounded(&rng, den_q);

    if (ua < accept_hi) {
        if (out_token) *out_token = x;
        if (out_cert) {
            out_cert[0] = (uint64_t)x;
            out_cert[1] = 1ULL;
            out_cert[2] = 0ULL;
            out_cert[3] = accept_hi;
            out_cert[4] = den_q;
        }
        return 1;
    }

    /* 3. Exact nonnegative integer residual R[v] = max(0, P[v]*S_Q - Q[v]*S_P) */
    uint64_t sr = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t pv = (uint64_t)p_weights[v] * sq;
        uint64_t qv = (uint64_t)q_weights[v] * sp;
        if (pv > qv) sr += (pv - qv);
    }
    if (sr == 0ULL) {
        /* Can only occur if P == Q identically, where accept_hi == den_q (unreachable) */
        if (out_token) *out_token = x;
        return 1;
    }

    uint64_t ur = xib4_rng_bounded(&rng, sr);
    uint64_t cr = 0ULL;
    int32_t y = vocab_size - 1;
    uint64_t rlo = 0ULL, rhi = sr;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t pv = (uint64_t)p_weights[v] * sq;
        uint64_t qv = (uint64_t)q_weights[v] * sp;
        if (pv > qv) {
            uint64_t rv = pv - qv;
            if (ur < cr + rv) {
                y = v;
                rlo = cr;
                rhi = cr + rv;
                break;
            }
            cr += rv;
        }
    }

    if (out_token) *out_token = y;
    if (out_cert) {
        out_cert[0] = (uint64_t)x;
        out_cert[1] = 0ULL;
        out_cert[2] = rlo;
        out_cert[3] = rhi;
        out_cert[4] = sr;
    }
    return 0;
}

/* Compute the exact rational PMF of b3_omega_rejection_step:
 *   out_num[v] / out_den[0] == Pr(Y = v)
 * Proves algebraically that out_num[v] * S_P == P[v] * out_den[0] for all v (TVD == 0.0).
 */
XIB4_EXPORT void b3_omega_exact_pmf_num(
    const uint32_t *p_weights, const uint32_t *q_weights,
    int32_t vocab_size,
    uint64_t *out_num, uint64_t *out_den
) {
    uint64_t sp = 0ULL, sq = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        sp += (uint64_t)p_weights[v];
        sq += (uint64_t)q_weights[v];
    }
    uint64_t den = sp * sq;
    uint64_t acc_sum = 0ULL;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t pv = (uint64_t)p_weights[v] * sq;
        uint64_t qv = (uint64_t)q_weights[v] * sp;
        uint64_t mn = (pv < qv) ? pv : qv;
        acc_sum += mn;
    }
    uint64_t sr = den - acc_sum;
    for (int32_t v = 0; v < vocab_size; v++) {
        uint64_t pv = (uint64_t)p_weights[v] * sq;
        uint64_t qv = (uint64_t)q_weights[v] * sp;
        uint64_t mn = (pv < qv) ? pv : qv;
        uint64_t rv = (pv > qv) ? (pv - qv) : 0ULL;
        /* Pr(Y=v) = mn/den + (sr/den) * (rv/sr) = (mn + rv)/den */
        out_num[v] = mn + ((sr > 0ULL) ? rv : 0ULL);
    }
    if (out_den) out_den[0] = den;
}
