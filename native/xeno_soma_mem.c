/* xeno_soma_mem.c — Dual-mode (x86-64 AVX-512F + zero-import freestanding WASM32)
 * Apache-2.0 clean-room kernels for:
 *   1. O(1)-KV hybrid attention (Sink-4 + Ring SW{sw_cap} + Gated Linear Tail)
 *   2. Tropical (max, +) / L_inf attention (0 exp(), 0 FP multiplies) + exact AABB pruning
 *   3. Zero-BLAS One-Sided Jacobi SVD Procrustes in f64 (r <= 32)
 *
 * All buffers are caller-supplied; zero malloc / zero heap allocation in runtime calls.
 * Under __wasm__, zero standard library headers other than <stdint.h>/<stddef.h> are used
 * and zero imports are emitted by wasm-ld.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#define XSM_EXPORT __attribute__((visibility("default")))
extern unsigned char __heap_base;
XSM_EXPORT uint32_t sm_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}
#else
#define XSM_EXPORT
#include <math.h>
#include <omp.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#endif

/* ============================================================================
 * Portable zero-import math helpers (identical across native & WASM32)
 * ============================================================================ */

static inline float sm_fabsf(float x) {
    return __builtin_fabsf(x);
}

static inline double sm_fabs(double x) {
    return __builtin_fabs(x);
}

static inline float sm_sqrtf(float x) {
    return __builtin_sqrtf(x);
}

static inline double sm_sqrt(double x) {
    return __builtin_sqrt(x);
}

/* Deterministic range-reduced expf (max rel err < 1e-6 on [-20, 20]), zero imports */
static inline float sm_expf(float x) {
    if (x < -20.0f) return 0.0f;
    if (x > 20.0f) x = 20.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.6931457519531250f;
    const float ln2_lo  = 1.4286067653301870e-6f;
    float kf = x * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float fk = (float)k;
    float r = (x - fk * ln2_hi) - fk * ln2_lo;
    /* Degree-5 Taylor polynomial on [-ln2/2, ln2/2] */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    /* Multiply by 2^k via IEEE-754 exponent adjustment (safe for k in [-29, 29]) */
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

static inline float sm_elu_p1(float x) {
    return (x > 0.0f) ? (x + 1.0f) : sm_expf(x);
}

static inline float sm_dot_f32(const float *a, const float *b, int D) {
    float s = 0.0f;
    int d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; d + 16 <= D; d += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
    }
    s = _mm512_reduce_add_ps(acc);
#endif
    for (; d < D; d++) {
        s += a[d] * b[d];
    }
    return s;
}

/* ============================================================================
 * 1. O(1)-KV Hybrid Attention (Sink-4 + Ring SW{sw_cap} + Gated Linear Tail)
 *    state_ints[3] = { total_tokens, ring_len, ring_head }
 *    Strictly O(1) memory with respect to sequence length T.
 *    Supports head_dim <= 256.
 * ============================================================================ */

#define XSM_SINK_CAP 4
#define XSM_MAX_HEAD_DIM 256

static inline void sm_attend_slot(
    const float *q, const float *k_slot, const float *v_slot,
    int head_dim, float scale,
    float *m_io, float *l_io, float *acc
) {
    float logit = sm_dot_f32(q, k_slot, head_dim) * scale;
    float m_old = *m_io;
    float l_old = *l_io;
    if (l_old == 0.0f) {
        *m_io = logit;
        *l_io = 1.0f;
        for (int d = 0; d < head_dim; d++) acc[d] = v_slot[d];
        return;
    }
    if (logit > m_old) {
        float rescale = sm_expf(m_old - logit);
        for (int d = 0; d < head_dim; d++) acc[d] = acc[d] * rescale + v_slot[d];
        *l_io = l_old * rescale + 1.0f;
        *m_io = logit;
    } else {
        float w = sm_expf(logit - m_old);
        for (int d = 0; d < head_dim; d++) acc[d] += w * v_slot[d];
        *l_io = l_old + w;
    }
}

XSM_EXPORT void o1_hybrid_kv_step(
    const float *q, const float *k, const float *v,
    int head_dim, float gamma, int sw_cap,
    float *sink_k, float *sink_v,
    float *ring_k, float *ring_v,
    float *tail_s, float *tail_z,
    int *state_ints,
    float *out
) {
    if (head_dim <= 0 || head_dim > XSM_MAX_HEAD_DIM || sw_cap <= 0) return;

    int total = state_ints[0];
    int rlen  = state_ints[1];
    int rhead = state_ints[2];

    /* 1. Update Sink-4 / Ring-SW / Gated Linear Tail */
    if (total < XSM_SINK_CAP) {
        float *sk = sink_k + total * head_dim;
        float *sv = sink_v + total * head_dim;
        for (int d = 0; d < head_dim; d++) {
            sk[d] = k[d];
            sv[d] = v[d];
        }
    } else {
        if (rlen == sw_cap) {
            /* Evict oldest entry at rhead into gated linear tail:
             *   S <- gamma * S + phi(k_ev) (x) v_ev
             *   z <- gamma * z + phi(k_ev)
             */
            const float *ev_k = ring_k + rhead * head_dim;
            const float *ev_v = ring_v + rhead * head_dim;
            float phi_k[XSM_MAX_HEAD_DIM];
            for (int i = 0; i < head_dim; i++) {
                phi_k[i] = sm_elu_p1(ev_k[i]);
            }
            for (int i = 0; i < head_dim; i++) {
                float pk = phi_k[i];
                float *row = tail_s + i * head_dim;
                int j = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
                __m512 vg = _mm512_set1_ps(gamma);
                __m512 vpk = _mm512_set1_ps(pk);
                for (; j + 16 <= head_dim; j += 16) {
                    __m512 rs = _mm512_loadu_ps(row + j);
                    __m512 vv = _mm512_loadu_ps(ev_v + j);
                    rs = _mm512_fmadd_ps(vpk, vv, _mm512_mul_ps(rs, vg));
                    _mm512_storeu_ps(row + j, rs);
                }
#endif
                for (; j < head_dim; j++) {
                    row[j] = gamma * row[j] + pk * ev_v[j];
                }
                tail_z[i] = gamma * tail_z[i] + pk;
            }
        } else {
            rlen++;
        }

        float *rk = ring_k + rhead * head_dim;
        float *rv = ring_v + rhead * head_dim;
        for (int d = 0; d < head_dim; d++) {
            rk[d] = k[d];
            rv[d] = v[d];
        }
        rhead++;
        if (rhead >= sw_cap) rhead = 0;
    }

    total++;
    state_ints[0] = total;
    state_ints[1] = rlen;
    state_ints[2] = rhead;

    /* 2. Exact softmax over Sink-4 + Ring SW{sw_cap} */
    float scale = 1.0f / sm_sqrtf((float)head_dim);
    float m = -1e30f;
    float l = 0.0f;
    float acc[XSM_MAX_HEAD_DIM];
    for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;

    int n_sink = (total < XSM_SINK_CAP) ? total : XSM_SINK_CAP;
    for (int s = 0; s < n_sink; s++) {
        sm_attend_slot(q, sink_k + s * head_dim, sink_v + s * head_dim,
                       head_dim, scale, &m, &l, acc);
    }
    for (int r = 0; r < rlen; r++) {
        sm_attend_slot(q, ring_k + r * head_dim, ring_v + r * head_dim,
                       head_dim, scale, &m, &l, acc);
    }

    /* 3. Blend with gated linear tail if any tokens have been evicted */
    if (total > XSM_SINK_CAP + sw_cap) {
        float phi_q[XSM_MAX_HEAD_DIM];
        float tnum[XSM_MAX_HEAD_DIM];
        float tden = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            phi_q[d] = sm_elu_p1(q[d]);
            tnum[d] = 0.0f;
        }
        for (int i = 0; i < head_dim; i++) {
            float pq = phi_q[i];
            const float *row = tail_s + i * head_dim;
            tden += pq * tail_z[i];
            int j = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
            __m512 vpq = _mm512_set1_ps(pq);
            for (; j + 16 <= head_dim; j += 16) {
                __m512 tn = _mm512_loadu_ps(tnum + j);
                __m512 rs = _mm512_loadu_ps(row + j);
                _mm512_storeu_ps(tnum + j, _mm512_fmadd_ps(vpq, rs, tn));
            }
#endif
            for (; j < head_dim; j++) {
                tnum[j] += pq * row[j];
            }
        }
        float inv_l = 1.0f / (l > 1e-12f ? l : 1e-12f);
        float inv_td = 1.0f / (tden > 1e-6f ? tden : 1e-6f);
        /* Bounded convex gate based on accumulated decayed tail mass */
        float w_tail = tden / (tden + (float)head_dim * l + 1e-6f);
        float w_exact = 1.0f - w_tail;
        for (int d = 0; d < head_dim; d++) {
            out[d] = w_exact * (acc[d] * inv_l) + w_tail * (tnum[d] * inv_td);
        }
    } else {
        float inv_l = 1.0f / (l > 1e-12f ? l : 1e-12f);
        for (int d = 0; d < head_dim; d++) {
            out[d] = acc[d] * inv_l;
        }
    }
}

XSM_EXPORT void o1_hybrid_kv_run_seq(
    const float *qs, const float *ks, const float *vs,
    int seq_len, int head_dim, float gamma, int sw_cap,
    float *sink_k, float *sink_v,
    float *ring_k, float *ring_v,
    float *tail_s, float *tail_z,
    int *state_ints,
    float *out_last
) {
    for (int t = 0; t < seq_len; t++) {
        size_t off = (size_t)t * (size_t)head_dim;
        o1_hybrid_kv_step(
            qs + off, ks + off, vs + off,
            head_dim, gamma, sw_cap,
            sink_k, sink_v, ring_k, ring_v,
            tail_s, tail_z, state_ints, out_last
        );
    }
}

/* ============================================================================
 * 2. Tropical (max, +) / L_inf Attention (0 exp(), 0 FP multiplies)
 *    score_j = -max_d |q_d - k_{j,d}|
 * ============================================================================ */

static inline float sm_linf_neg_dist(const float *q, const float *k, int dim) {
    float dmax = 0.0f;
    int d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    const __m512i sign_bit = _mm512_set1_epi32((int)0x80000000u);
    __m512 vmax = _mm512_setzero_ps();
    for (; d + 16 <= dim; d += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(k + d));
        __m512 adiff = _mm512_castsi512_ps(_mm512_andnot_si512(sign_bit, _mm512_castps_si512(diff)));
        vmax = _mm512_max_ps(vmax, adiff);
    }
    dmax = _mm512_reduce_max_ps(vmax);
#endif
    for (; d < dim; d++) {
        float ad = sm_fabsf(q[d] - k[d]);
        if (ad > dmax) dmax = ad;
    }
    return -dmax;
}

static inline float sm_tropical_aabb_ub(const float *q, const float *lo, const float *hi, int dim) {
    float dmin = 0.0f;
    int d = 0;
#if !defined(__wasm__) && defined(__AVX512F__)
    const __m512 vzero = _mm512_setzero_ps();
    __m512 vmax = vzero;
    for (; d + 16 <= dim; d += 16) {
        __m512 vq  = _mm512_loadu_ps(q + d);
        __m512 vlo = _mm512_loadu_ps(lo + d);
        __m512 vhi = _mm512_loadu_ps(hi + d);
        __m512 g1 = _mm512_sub_ps(vlo, vq);
        __m512 g2 = _mm512_sub_ps(vq, vhi);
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
    return -dmin;
}

XSM_EXPORT int32_t tropical_attend_exact(
    const float *q, const float *keys, const float *vals,
    int n_keys, int dim, int val_dim,
    float *out_val, float *out_score
) {
    if (n_keys <= 0 || dim <= 0) return -1;
    int32_t best_idx = 0;
    float best_score = sm_linf_neg_dist(q, keys, dim);
    for (int i = 1; i < n_keys; i++) {
        float sc = sm_linf_neg_dist(q, keys + (size_t)i * (size_t)dim, dim);
        if (sc > best_score) {
            best_score = sc;
            best_idx = i;
        }
    }
    if (out_score) *out_score = best_score;
    if (out_val && vals && val_dim > 0) {
        const float *bv = vals + (size_t)best_idx * (size_t)val_dim;
        for (int d = 0; d < val_dim; d++) out_val[d] = bv[d];
    }
    return best_idx;
}

XSM_EXPORT void tropical_build_aabb(
    const float *keys, int n_keys, int dim, int page_size,
    float *p_min, float *p_max
) {
    if (n_keys <= 0 || dim <= 0 || page_size <= 0) return;
    int n_pages = (n_keys + page_size - 1) / page_size;
#ifndef __wasm__
    #pragma omp parallel for schedule(static) if(n_pages >= 64)
#endif
    for (int p = 0; p < n_pages; p++) {
        int s = p * page_size;
        int e = s + page_size;
        if (e > n_keys) e = n_keys;
        float *lo = p_min + (size_t)p * (size_t)dim;
        float *hi = p_max + (size_t)p * (size_t)dim;
        const float *k0 = keys + (size_t)s * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            lo[d] = k0[d];
            hi[d] = k0[d];
        }
        for (int i = s + 1; i < e; i++) {
            const float *ki = keys + (size_t)i * (size_t)dim;
            int d = 0;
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

/* Exact branch-and-bound Tropical L_inf attention with zero malloc.
 * Caller supplies scratch buffers p_ub[n_pages] and page_order[n_pages].
 * Writes out_stats[3] = { evals_used, pages_pruned, violations }.
 * Guarantees: 0 bound violations, exact argmax match (with lowest-index tie-break).
 */
XSM_EXPORT int32_t tropical_photon_aabb(
    const float *q, const float *keys, const float *vals,
    const float *p_min, const float *p_max,
    int n_keys, int dim, int val_dim, int page_size,
    float *out_val, float *out_score, int32_t *out_stats,
    float *p_ub, int32_t *page_order
) {
    if (n_keys <= 0 || dim <= 0 || page_size <= 0) return -1;
    int n_pages = (n_keys + page_size - 1) / page_size;

    /* Pass 1: compute UB_trop(p) for all pages & locate the best UB page */
    int best_ub_page = 0;
    float best_ub_val = sm_tropical_aabb_ub(q, p_min, p_max, dim);
    p_ub[0] = best_ub_val;
    for (int p = 1; p < n_pages; p++) {
        size_t off = (size_t)p * (size_t)dim;
        float ub = sm_tropical_aabb_ub(q, p_min + off, p_max + off, dim);
        p_ub[p] = ub;
        if (ub > best_ub_val) {
            best_ub_val = ub;
            best_ub_page = p;
        }
    }

    int32_t evals = 0;
    int32_t pruned = 0;
    int32_t violations = 0;
    int32_t best_idx = 0;
    float best_score = -1e38f;

    /* Evaluate the highest-UB page first to tighten the incumbent immediately */
    {
        int s = best_ub_page * page_size;
        int e = s + page_size;
        if (e > n_keys) e = n_keys;
        float pub = p_ub[best_ub_page];
        for (int i = s; i < e; i++) {
            float sc = sm_linf_neg_dist(q, keys + (size_t)i * (size_t)dim, dim);
            evals++;
            if (sc > pub) violations++;
            if (evals == 1 || sc > best_score || (sc == best_score && i < best_idx)) {
                best_score = sc;
                best_idx = i;
            }
        }
    }

    /* Pass 2: immediately prune pages strictly below best_score; collect survivors */
    int n_cand = 0;
    for (int p = 0; p < n_pages; p++) {
        if (p == best_ub_page) continue;
        if (p_ub[p] < best_score) {
            pruned++;
        } else {
            page_order[n_cand++] = p;
        }
    }

    /* Shellsort surviving candidates descending by UB_trop (tie-break ascending p) */
    for (int gap = n_cand >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n_cand; i++) {
            int32_t kp = page_order[i];
            float ku = p_ub[kp];
            int j = i;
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

    /* Pass 3: branch-and-bound in descending UB_trop order */
    for (int oi = 0; oi < n_cand; oi++) {
        int p = page_order[oi];
        float pub = p_ub[p];
        if (pub < best_score) {
            pruned++;
            continue;
        }
        int s = p * page_size;
        int e = s + page_size;
        if (e > n_keys) e = n_keys;
        for (int i = s; i < e; i++) {
            float sc = sm_linf_neg_dist(q, keys + (size_t)i * (size_t)dim, dim);
            evals++;
            if (sc > pub) violations++;
            if (sc > best_score || (sc == best_score && i < best_idx)) {
                best_score = sc;
                best_idx = i;
            }
        }
    }

    if (out_score) *out_score = best_score;
    if (out_val && vals && val_dim > 0) {
        const float *bv = vals + (size_t)best_idx * (size_t)val_dim;
        for (int d = 0; d < val_dim; d++) out_val[d] = bv[d];
    }
    if (out_stats) {
        out_stats[0] = evals;
        out_stats[1] = pruned;
        out_stats[2] = violations;
    }
    return best_idx;
}

/* ============================================================================
 * 3. Zero-BLAS One-Sided Jacobi SVD Procrustes in f64 (r <= 32)
 *    Computes M = A_local @ A_foreign^T (r x r), SVD M = U Sigma V^T,
 *    and returns R* = U V^T minimizing ||A_local - R A_foreign||_F.
 *    Writes orth_err_out[0] = ||R^T R - I||_F.
 * ============================================================================ */

#define XSM_MAX_R 32

XSM_EXPORT int32_t jacobi_svd_procrustes_f64(
    const double *a_local, const double *a_foreign,
    int r, int d_in,
    double *r_out, double *orth_err_out
) {
    if (r <= 0 || r > XSM_MAX_R || d_in <= 0) return -1;

    double W[XSM_MAX_R * XSM_MAX_R];
    double V[XSM_MAX_R * XSM_MAX_R];
    double U[XSM_MAX_R * XSM_MAX_R];

    /* M = A_local @ A_foreign^T into W; initialize V = I */
    for (int i = 0; i < r; i++) {
        const double *al = a_local + (size_t)i * (size_t)d_in;
        for (int j = 0; j < r; j++) {
            const double *af = a_foreign + (size_t)j * (size_t)d_in;
            double acc = 0.0;
            for (int k = 0; k < d_in; k++) {
                acc += al[k] * af[k];
            }
            W[i * r + j] = acc;
            V[i * r + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    /* One-Sided Jacobi sweeps on columns of W = U * Sigma */
    const double tol = 1e-15;
    const int max_sweeps = 64;
    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        int converged = 1;
        for (int p = 0; p < r - 1; p++) {
            for (int q = p + 1; q < r; q++) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (int i = 0; i < r; i++) {
                    double wp = W[i * r + p];
                    double wq = W[i * r + q];
                    alpha += wp * wp;
                    beta  += wq * wq;
                    gamma += wp * wq;
                }
                double thresh = tol * sm_sqrt(alpha * beta);
                if (sm_fabs(gamma) <= thresh) continue;
                converged = 0;

                double zeta = (beta - alpha) / (2.0 * gamma);
                double t;
                if (zeta >= 0.0) {
                    t = 1.0 / (zeta + sm_sqrt(1.0 + zeta * zeta));
                } else {
                    t = -1.0 / (-zeta + sm_sqrt(1.0 + zeta * zeta));
                }
                double c = 1.0 / sm_sqrt(1.0 + t * t);
                double s = c * t;

                for (int i = 0; i < r; i++) {
                    double wp = W[i * r + p];
                    double wq = W[i * r + q];
                    W[i * r + p] = c * wp - s * wq;
                    W[i * r + q] = s * wp + c * wq;

                    double vp = V[i * r + p];
                    double vq = V[i * r + q];
                    V[i * r + p] = c * vp - s * vq;
                    V[i * r + q] = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    /* Normalize columns of W to obtain U; MGS-complete any rank-deficient column */
    double sigma[XSM_MAX_R];
    double max_sigma = 0.0;
    for (int j = 0; j < r; j++) {
        double norm2 = 0.0;
        for (int i = 0; i < r; i++) {
            double w = W[i * r + j];
            norm2 += w * w;
        }
        sigma[j] = sm_sqrt(norm2);
        if (sigma[j] > max_sigma) max_sigma = sigma[j];
    }

    double rank_tol = (max_sigma > 0.0) ? (1e-13 * max_sigma) : 0.0;
    int valid_col[XSM_MAX_R];
    for (int j = 0; j < r; j++) {
        if (sigma[j] > rank_tol) {
            double inv_s = 1.0 / sigma[j];
            for (int i = 0; i < r; i++) {
                U[i * r + j] = W[i * r + j] * inv_s;
            }
            valid_col[j] = 1;
        } else {
            for (int i = 0; i < r; i++) U[i * r + j] = 0.0;
            valid_col[j] = 0;
        }
    }

    /* Modified Gram-Schmidt basis completion for any zero singular columns */
    for (int j = 0; j < r; j++) {
        if (valid_col[j]) continue;
        double best_n2 = -1.0;
        double best_vec[XSM_MAX_R];
        for (int e = 0; e < r; e++) {
            double cand[XSM_MAX_R];
            for (int i = 0; i < r; i++) cand[i] = (i == e) ? 1.0 : 0.0;
            for (int k = 0; k < r; k++) {
                if (!valid_col[k]) continue;
                double dot = 0.0;
                for (int i = 0; i < r; i++) dot += cand[i] * U[i * r + k];
                for (int i = 0; i < r; i++) cand[i] -= dot * U[i * r + k];
            }
            double n2 = 0.0;
            for (int i = 0; i < r; i++) n2 += cand[i] * cand[i];
            if (n2 > best_n2) {
                best_n2 = n2;
                for (int i = 0; i < r; i++) best_vec[i] = cand[i];
            }
        }
        double inv_n = 1.0 / sm_sqrt(best_n2 > 1e-30 ? best_n2 : 1e-30);
        for (int i = 0; i < r; i++) U[i * r + j] = best_vec[i] * inv_n;
        valid_col[j] = 1;
    }

    /* R* = U @ V^T */
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < r; j++) {
            double acc = 0.0;
            for (int k = 0; k < r; k++) {
                acc += U[i * r + k] * V[j * r + k];
            }
            r_out[i * r + j] = acc;
        }
    }

    /* Compute ||R^T R - I||_F */
    if (orth_err_out) {
        double err2 = 0.0;
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < r; j++) {
                double dot = 0.0;
                for (int k = 0; k < r; k++) {
                    dot += r_out[k * r + i] * r_out[k * r + j];
                }
                double diff = dot - ((i == j) ? 1.0 : 0.0);
                err2 += diff * diff;
            }
        }
        orth_err_out[0] = sm_sqrt(err2);
    }

    return 0;
}
