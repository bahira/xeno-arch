/* xib4_quantum_thermo.c — Dual-mode (portable C11 .so + zero-import freestanding WASM32)
 * XIB-v4 Breakthrough B11: QUANTUM-THERMO-EBM
 *
 * Composes xpv4-quantum-d128 V3 Zero-Materialization Ising Branch-and-Bound
 * (O(NQ) RAM exact GROUND_CERTIFIED) with max-heap Edmundson-Madansky
 * THERMO_CERTIFIED(eps) free-energy refinement.
 *
 * Zero malloc, zero libm calls, zero x86-only intrinsics, zero long double
 * (avoids __addtf3 soft-float imports on clang --target=wasm32).
 */
#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#define XIB4_EXPORT __attribute__((visibility("default")))
extern unsigned char __heap_base;
XIB4_EXPORT uint32_t xib4_qt_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}
#else
#define XIB4_EXPORT
#endif

#define MAX_NQ 28
#define LEAF_REM 4
#define DBL_EPS 2.22044604925031308085e-16
#define QT_INF  1e308
#define QT_LN2  0.69314718055994530942
#define QT_PI   3.14159265358979323846

/* ---------- Freestanding IEEE-754 double math (0 imports) ---------- */

static inline double qt_fabs(double x) {
    return x < 0.0 ? -x : x;
}

static inline int qt_isfinite(double x) {
    union { double d; uint64_t u; } v;
    v.d = x;
    return ((v.u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double qt_ldexp_int(double m, int k) {
    if (k > 1023) return QT_INF;
    if (k < -1074) return 0.0;
    union { double d; uint64_t u; } s;
    if (k >= -1022) {
        s.u = (uint64_t)(k + 1023) << 52;
        return m * s.d;
    }
    /* Split exponent below -1022 without subnormal bit twiddling. */
    s.u = 1ULL << 52; /* 2^-1022 */
    double res = m * s.d;
    int rem = k + 1022;
    if (rem >= -1022) {
        s.u = (uint64_t)(rem + 1023) << 52;
        return res * s.d;
    }
    return 0.0;
}

static inline double qt_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    union { double d; uint64_t u; } v;
    v.d = x;
    v.u = (v.u >> 1) + 0x1FF8000000000000ULL;
    double y = v.d;
    for (int i = 0; i < 6; i++) y = 0.5 * (y + x / y);
    return y;
}

static inline double qt_exp(double x) {
    if (x < -740.0) return 0.0;
    if (x > 709.0) return QT_INF;
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 0.69314718036912381649;
    const double ln2_lo  = 1.90821492927058770002e-10;
    double kd = x * inv_ln2 + (x >= 0.0 ? 0.5 : -0.5);
    int k = (int)kd;
    double r = (x - (double)k * ln2_hi) - (double)k * ln2_lo;
    /* 12-term Horner polynomial on |r| <= ln(2)/2 */
    double p = 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return qt_ldexp_int(p, k);
}

static inline double qt_log(double x) {
    if (x <= 0.0) return -QT_INF;
    union { double d; uint64_t u; } v;
    v.d = x;
    int e = (int)((v.u >> 52) & 0x7FFULL) - 1023;
    if (e == -1023) {
        v.d = x * 18014398509481984.0; /* 2^54 */
        e = (int)((v.u >> 52) & 0x7FFULL) - 1023 - 54;
    }
    v.u = (v.u & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = v.d;
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        e += 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double s = 1.0 / 17.0;
    s = s * t2 + 1.0 / 15.0;
    s = s * t2 + 1.0 / 13.0;
    s = s * t2 + 1.0 / 11.0;
    s = s * t2 + 1.0 / 9.0;
    s = s * t2 + 1.0 / 7.0;
    s = s * t2 + 1.0 / 5.0;
    s = s * t2 + 1.0 / 3.0;
    s = s * t2 + 1.0;
    return 2.0 * t * s + (double)e * QT_LN2;
}

static inline double qt_cos(double x) {
    const double inv_2pi = 0.15915494309189533577;
    double kd = x * inv_2pi + (x >= 0.0 ? 0.5 : -0.5);
    int64_t k = (int64_t)kd;
    double r = x - (double)k * (2.0 * QT_PI);
    if (r < 0.0) r = -r;
    double sign = 1.0;
    if (r > 0.5 * QT_PI) {
        r = QT_PI - r;
        sign = -1.0;
    }
    double r2 = r * r;
    double p = -1.0 / 6402373705728000.0; /* 18! */
    p = p * r2 + 1.0 / 20922789888000.0;   /* 16! */
    p = p * r2 - 1.0 / 87178291200.0;      /* 14! */
    p = p * r2 + 1.0 / 479001600.0;        /* 12! */
    p = p * r2 - 1.0 / 3628800.0;          /* 10! */
    p = p * r2 + 1.0 / 40320.0;            /* 8!  */
    p = p * r2 - 1.0 / 720.0;              /* 6!  */
    p = p * r2 + 1.0 / 24.0;               /* 4!  */
    p = p * r2 - 0.5;                      /* 2!  */
    p = p * r2 + 1.0;
    return sign * p;
}

/* ---------- Deterministic SplitMix64 Ising model generator ---------- */

static uint64_t splitmix_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float urand_f(uint64_t *state) {
    return (float)((splitmix_next(state) >> 40) * (1.0 / 16777216.0));
}

static float nrand_f(uint64_t *state) {
    float u = urand_f(state);
    if (u < 1e-7f) u = 1e-7f;
    double d = qt_sqrt(-2.0 * qt_log((double)u)) * qt_cos(6.283185307 * (double)urand_f(state));
    return (float)d;
}

/* mode: 0=random, 1=decoupled, 2=ferro, 3=zero */
XIB4_EXPORT void b11_make_ising_model(int nq, uint64_t seed, int mode,
                                      float hscale, float jscale,
                                      double *h_out, double *j_out) {
    if (nq < 4 || nq > MAX_NQ || !h_out || !j_out) return;
    uint64_t rng = seed;
    for (int i = 0; i < nq; i++) {
        h_out[i] = 0.0;
        for (int j = 0; j < nq; j++) j_out[i * nq + j] = 0.0;
    }
    if (mode == 3) return; /* zero */
    if (mode == 2) {       /* ferro */
        double sq = qt_sqrt((double)nq);
        float jv = (float)((double)jscale / (double)(float)sq);
        for (int i = 0; i < nq; i++) h_out[i] = (double)(0.05f * hscale);
        for (int i = 0; i < nq; i++) {
            for (int j = i + 1; j < nq; j++) {
                j_out[i * nq + j] = (double)jv;
                j_out[j * nq + i] = (double)jv;
            }
        }
        return;
    }
    if (mode == 1) { /* decoupled */
        for (int i = 0; i < nq; i++) h_out[i] = (double)(hscale * nrand_f(&rng));
        return;
    }
    /* mode == 0: random non-separable */
    float sqf = (float)qt_sqrt((double)nq);
    for (int i = 0; i < nq; i++) h_out[i] = (double)(hscale * nrand_f(&rng));
    for (int i = 0; i < nq; i++) {
        for (int j = i + 1; j < nq; j++) {
            float v = jscale * nrand_f(&rng) / sqf;
            j_out[i * nq + j] = (double)v;
            j_out[j * nq + i] = (double)v;
        }
    }
}

/* ---------- B11 Zero-Materialization B&B + THERMO_CERTIFIED(eps) ---------- */

typedef struct {
    int nq;
    int order[MAX_NQ];
    double ho[MAX_NQ];
    double Jo[MAX_NQ][MAX_NQ];
    double rem_pair_abs[MAX_NQ + 1];
    double gamma;
    uint64_t nodes_ground;
    uint64_t states_pruned;
    double best_score;
    uint64_t best_perm;
} QtCtx;

typedef struct {
    uint64_t prefix;
    uint8_t depth;
    double c;
    double z_lo;
    double z_hi;
} ThermoNode;

typedef struct {
    ThermoNode *data;
    size_t size;
    size_t cap;
} MaxHeap;

static inline double eval_perm_score(const QtCtx *ctx, uint64_t perm_mask) {
    int nq = ctx->nq;
    int z[MAX_NQ];
    double s = 0.0;
    for (int i = 0; i < nq; i++) {
        z[i] = ((perm_mask >> i) & 1ULL) ? -1 : 1;
        s -= ctx->ho[i] * (double)z[i];
    }
    for (int i = 0; i < nq; i++) {
        for (int j = i + 1; j < nq; j++) {
            s -= ctx->Jo[i][j] * (double)(z[i] * z[j]);
        }
    }
    return s;
}

static uint64_t perm_to_orig(const QtCtx *ctx, uint64_t perm_mask) {
    uint64_t orig = 0ULL;
    for (int d = 0; d < ctx->nq; d++) {
        if ((perm_mask >> d) & 1ULL) orig |= (1ULL << ctx->order[d]);
    }
    return orig;
}

static void warm_start(QtCtx *ctx) {
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    uint64_t mask_all = (1ULL << ctx->nq) - 1ULL;
    ctx->best_perm = 0ULL;
    ctx->best_score = eval_perm_score(ctx, 0ULL);

    for (int r = 0; r < 16; r++) {
        uint64_t mask = (r == 0) ? 0ULL : (splitmix_next(&rng) & mask_all);
        int improved = 1;
        while (improved) {
            improved = 0;
            int z[MAX_NQ];
            for (int i = 0; i < ctx->nq; i++) z[i] = ((mask >> i) & 1ULL) ? -1 : 1;
            double best_delta = 1e-14;
            int best_i = -1;
            for (int i = 0; i < ctx->nq; i++) {
                double field = -ctx->ho[i];
                for (int j = 0; j < ctx->nq; j++) {
                    if (j != i) field -= ctx->Jo[i][j] * (double)z[j];
                }
                double delta = -2.0 * (double)z[i] * field;
                if (delta > best_delta) {
                    best_delta = delta;
                    best_i = i;
                }
            }
            if (best_i >= 0) {
                mask ^= (1ULL << best_i);
                improved = 1;
            }
        }
        double sc = eval_perm_score(ctx, mask);
        if (sc > ctx->best_score) {
            ctx->best_score = sc;
            ctx->best_perm = mask;
        }
    }
}

static void bnb_dfs(QtCtx *ctx, int d, double c, const double *f, uint64_t prefix) {
    ctx->nodes_ground++;
    int nq = ctx->nq;
    int rem = nq - d;
    if (rem <= LEAF_REM) {
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; m++) {
            uint64_t full = prefix | ((uint64_t)m << d);
            double s = eval_perm_score(ctx, full);
            if (s > ctx->best_score) {
                ctx->best_score = s;
                ctx->best_perm = full;
            }
        }
        return;
    }

    double lin = 0.0;
    for (int j = d; j < nq; j++) lin += qt_fabs(f[j]);
    double ub = c + lin + ctx->rem_pair_abs[d] + ctx->gamma;
    if (ub < ctx->best_score) {
        ctx->states_pruned += (1ULL << rem);
        return;
    }

    int first_bit = (f[d] >= 0.0) ? 0 : 1;
    double f_next[MAX_NQ];
    for (int k = 0; k < 2; k++) {
        int bit = first_bit ^ k;
        double zd = bit ? -1.0 : 1.0;
        double c_child = c + f[d] * zd;
        uint64_t p_child = bit ? (prefix | (1ULL << d)) : prefix;
        for (int j = d + 1; j < nq; j++)
            f_next[j] = f[j] - ctx->Jo[d][j] * zd;
        bnb_dfs(ctx, d + 1, c_child, f_next, p_child);
    }
}

static void recompute_field(const QtCtx *ctx, int d, uint64_t prefix, double *f) {
    int nq = ctx->nq;
    for (int j = d; j < nq; j++) {
        double fj = -ctx->ho[j];
        for (int i = 0; i < d; i++) {
            double zi = ((prefix >> i) & 1ULL) ? -1.0 : 1.0;
            fj -= ctx->Jo[i][j] * zi;
        }
        f[j] = fj;
    }
}

static void node_z_bounds(const QtCtx *ctx, int d, double c, const double *f,
                          uint64_t prefix, double beta, double s_shift,
                          double *z_lo_out, double *z_hi_out) {
    int nq = ctx->nq;
    int rem = nq - d;
    if (rem <= LEAF_REM) {
        double zlo = 0.0, zhi = 0.0;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; m++) {
            double s = eval_perm_score(ctx, prefix | ((uint64_t)m << d));
            zlo += qt_exp(beta * ((s - ctx->gamma) - s_shift));
            zhi += qt_exp(beta * ((s + ctx->gamma) - s_shift));
        }
        *z_lo_out = zlo;
        *z_hi_out = zhi;
        return;
    }

    double lin = 0.0;
    for (int j = d; j < nq; j++) lin += qt_fabs(f[j]);
    double rad = lin + ctx->rem_pair_abs[d];
    double sz = (double)(1ULL << rem);
    double lb = c - rad - ctx->gamma;
    double ub_raw = c + rad + ctx->gamma;
    double ub_cap = s_shift + ctx->gamma;
    double ub = (ub_raw < ub_cap) ? ub_raw : ub_cap;
    if (ub < lb) ub = lb;

    double zlo = sz * qt_exp(beta * ((c - ctx->gamma) - s_shift));
    double e_ub = qt_exp(beta * (ub - s_shift));
    double zhi = sz * e_ub;
    double span = ub - lb;
    if (span > 1e-15) {
        double p = ((c + ctx->gamma) - lb) / span;
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        double e_lb = qt_exp(beta * (lb - s_shift));
        double zhi_em = sz * ((1.0 - p) * e_lb + p * e_ub);
        if (zhi_em < zhi) zhi = zhi_em;
    }
    if (zhi < zlo) zhi = zlo;
    *z_lo_out = zlo;
    *z_hi_out = zhi;
}

static inline double heap_gap(const ThermoNode *n) {
    double g = n->z_hi - n->z_lo;
    return g > 0.0 ? g : 0.0;
}

static int heap_push(MaxHeap *h, ThermoNode node) {
    if (h->size >= h->cap) return -1;
    size_t i = h->size++;
    double g = heap_gap(&node);
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (heap_gap(&h->data[p]) >= g) break;
        h->data[i] = h->data[p];
        i = p;
    }
    h->data[i] = node;
    return 0;
}

static ThermoNode heap_pop(MaxHeap *h) {
    ThermoNode top = h->data[0];
    ThermoNode last = h->data[--h->size];
    if (h->size > 0) {
        size_t i = 0;
        double g = heap_gap(&last);
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= h->size) break;
            size_t r = l + 1;
            size_t best = l;
            if (r < h->size && heap_gap(&h->data[r]) > heap_gap(&h->data[l]))
                best = r;
            if (g >= heap_gap(&h->data[best])) break;
            h->data[i] = h->data[best];
            i = best;
        }
        h->data[i] = last;
    }
    return top;
}

static inline void neumaier_add(double *sum, double *comp, double x) {
    double t = *sum + x;
    if (qt_fabs(*sum) >= qt_fabs(x))
        *comp += (*sum - t) + x;
    else
        *comp += (x - t) + *sum;
    *sum = t;
}

XIB4_EXPORT int b11_ising_solve(int nq, const double *h_in, const double *j_in,
                                double beta, double eps, int max_nodes,
                                void *scratch, size_t scratch_bytes,
                                int verify_brute, double *out_metrics) {
    if (nq < 4 || nq > MAX_NQ || !h_in || !j_in || !scratch || !out_metrics)
        return -1;
    if (!qt_isfinite(beta) || beta <= 0.0 || !qt_isfinite(eps) || eps <= 0.0 || max_nodes <= 0)
        return -2;
    if (verify_brute && nq > 20)
        return -3;
    size_t heap_cap = scratch_bytes / sizeof(ThermoNode);
    if (heap_cap < 16) return -4;

    QtCtx ctx;
    ctx.nq = nq;
    double weight[MAX_NQ];
    for (int i = 0; i < nq; i++) {
        ctx.order[i] = i;
        double w = qt_fabs(h_in[i]);
        for (int j = 0; j < nq; j++)
            if (j != i) w += qt_fabs(j_in[i * nq + j]);
        weight[i] = w;
    }
    for (int i = 0; i < nq; i++) {
        int best = i;
        for (int j = i + 1; j < nq; j++)
            if (weight[ctx.order[j]] > weight[ctx.order[best]]) best = j;
        int tmp = ctx.order[i];
        ctx.order[i] = ctx.order[best];
        ctx.order[best] = tmp;
    }
    double abs_sum = 0.0;
    for (int a = 0; a < nq; a++) {
        ctx.ho[a] = h_in[ctx.order[a]];
        abs_sum += qt_fabs(ctx.ho[a]);
        for (int b = 0; b < nq; b++) {
            ctx.Jo[a][b] = j_in[ctx.order[a] * nq + ctx.order[b]];
            if (b > a) abs_sum += qt_fabs(ctx.Jo[a][b]);
        }
    }
    ctx.rem_pair_abs[nq] = 0.0;
    for (int d = nq - 1; d >= 0; d--) {
        double s = ctx.rem_pair_abs[d + 1];
        for (int j = d + 1; j < nq; j++) s += qt_fabs(ctx.Jo[d][j]);
        ctx.rem_pair_abs[d] = s;
    }
    double terms = (double)nq + (double)nq * (nq - 1) * 0.5;
    double x = terms * 4.0 * DBL_EPS;
    double gamma_fac = x < 0.5 ? x / (1.0 - x) : 1.0;
    ctx.gamma = gamma_fac * abs_sum + (abs_sum > 0.0 ? 1e-13 * abs_sum : 0.0);

    /* Mode 1: GROUND_CERTIFIED */
    warm_start(&ctx);
    double f0[MAX_NQ];
    for (int j = 0; j < nq; j++) f0[j] = -ctx.ho[j];
    ctx.nodes_ground = 0;
    ctx.states_pruned = 0;
    bnb_dfs(&ctx, 0, 0.0, f0, 0ULL);

    uint64_t best_orig = perm_to_orig(&ctx, ctx.best_perm);
    double e_gs = -ctx.best_score;
    double n_states_d = (double)(1ULL << nq);
    double pruned_frac = (double)ctx.states_pruned / n_states_d;

    /* Mode 2: THERMO_CERTIFIED(eps) */
    double s_shift = ctx.best_score;
    MaxHeap heap;
    heap.data = (ThermoNode *)scratch;
    heap.size = 0;
    heap.cap = heap_cap;

    double leaf_lo_s = 0.0, leaf_lo_c = 0.0;
    double leaf_hi_s = 0.0, leaf_hi_c = 0.0;
    double heap_lo_s = 0.0, heap_lo_c = 0.0;
    double heap_hi_s = 0.0, heap_hi_c = 0.0;
    uint64_t thermo_nodes = 1;

    double root_zlo = 0.0, root_zhi = 0.0;
    node_z_bounds(&ctx, 0, 0.0, f0, 0ULL, beta, s_shift, &root_zlo, &root_zhi);
    if (nq > LEAF_REM) {
        ThermoNode root = {0ULL, 0, 0.0, root_zlo, root_zhi};
        if (heap_push(&heap, root) != 0) return -5;
        neumaier_add(&heap_lo_s, &heap_lo_c, root_zlo);
        neumaier_add(&heap_hi_s, &heap_hi_c, root_zhi);
    } else {
        neumaier_add(&leaf_lo_s, &leaf_lo_c, root_zlo);
        neumaier_add(&leaf_hi_s, &leaf_hi_c, root_zhi);
    }

    double f_cur[MAX_NQ], f_child[MAX_NQ];
    uint64_t max_n = (uint64_t)max_nodes;
    int iter = 0;
    while (heap.size > 0 && thermo_nodes < max_n) {
        if ((++iter & 255) == 0) {
            /* Periodically refresh heap sum to eliminate cancellation drift. */
            heap_lo_s = heap_lo_c = heap_hi_s = heap_hi_c = 0.0;
            for (size_t i = 0; i < heap.size; i++) {
                neumaier_add(&heap_lo_s, &heap_lo_c, heap.data[i].z_lo);
                neumaier_add(&heap_hi_s, &heap_hi_c, heap.data[i].z_hi);
            }
        }
        double zlo_tot = (leaf_lo_s + leaf_lo_c) + (heap_lo_s + heap_lo_c);
        double zhi_tot = (leaf_hi_s + leaf_hi_c) + (heap_hi_s + heap_hi_c);
        if (zlo_tot > 0.0 && zhi_tot >= zlo_tot) {
            double width = qt_log(zhi_tot / zlo_tot) / beta;
            if (width <= eps) break;
        }
        if (heap.size + 2 > heap.cap) break;

        ThermoNode cur = heap_pop(&heap);
        neumaier_add(&heap_lo_s, &heap_lo_c, -cur.z_lo);
        neumaier_add(&heap_hi_s, &heap_hi_c, -cur.z_hi);
        recompute_field(&ctx, cur.depth, cur.prefix, f_cur);

        for (int bit = 0; bit < 2; bit++) {
            double zd = bit ? -1.0 : 1.0;
            int nd = cur.depth + 1;
            double c_child = cur.c + f_cur[cur.depth] * zd;
            uint64_t p_child = bit ? (cur.prefix | (1ULL << cur.depth)) : cur.prefix;
            for (int j = nd; j < nq; j++)
                f_child[j] = f_cur[j] - ctx.Jo[cur.depth][j] * zd;
            double zlo = 0.0, zhi = 0.0;
            node_z_bounds(&ctx, nd, c_child, f_child, p_child, beta, s_shift, &zlo, &zhi);
            thermo_nodes++;
            if (nq - nd > LEAF_REM) {
                ThermoNode ch = {p_child, (uint8_t)nd, c_child, zlo, zhi};
                if (heap_push(&heap, ch) != 0) return -5;
                neumaier_add(&heap_lo_s, &heap_lo_c, zlo);
                neumaier_add(&heap_hi_s, &heap_hi_c, zhi);
            } else {
                neumaier_add(&leaf_lo_s, &leaf_lo_c, zlo);
                neumaier_add(&leaf_hi_s, &leaf_hi_c, zhi);
            }
        }
    }

    /* Final exact sum over remaining heap nodes + monotonic leaf sum. */
    heap_lo_s = heap_lo_c = heap_hi_s = heap_hi_c = 0.0;
    for (size_t i = 0; i < heap.size; i++) {
        neumaier_add(&heap_lo_s, &heap_lo_c, heap.data[i].z_lo);
        neumaier_add(&heap_hi_s, &heap_hi_c, heap.data[i].z_hi);
    }
    double final_zlo = (leaf_lo_s + leaf_lo_c) + (heap_lo_s + heap_lo_c);
    double final_zhi = (leaf_hi_s + leaf_hi_c) + (heap_hi_s + heap_hi_c);

    double f_lo = -s_shift - qt_log(final_zhi) / beta;
    double f_hi = (final_zlo > 0.0) ? (-s_shift - qt_log(final_zlo) / beta) : QT_INF;
    double bracket_width = (f_hi < QT_INF * 0.5) ? (f_hi - f_lo) : QT_INF;
    if (bracket_width < 0.0 && bracket_width > -1e-12) bracket_width = 0.0;
    int target_met = (bracket_width <= eps) ? 1 : 0;
    int thermo_certified = (qt_isfinite(f_lo) && f_hi < QT_INF * 0.5 && f_lo <= f_hi + 1e-12) ? 1 : 0;

    out_metrics[0]  = (double)best_orig;
    out_metrics[1]  = e_gs;
    out_metrics[2]  = (double)ctx.nodes_ground;
    out_metrics[3]  = pruned_frac;
    out_metrics[4]  = 1.0;
    out_metrics[5]  = f_lo;
    out_metrics[6]  = f_hi;
    out_metrics[7]  = bracket_width;
    out_metrics[8]  = (double)thermo_nodes;
    out_metrics[9]  = (double)target_met;
    out_metrics[10] = (double)thermo_certified;
    out_metrics[11] = 0.0;
    out_metrics[12] = 0.0;
    out_metrics[13] = 0.0;
    out_metrics[14] = 0.0;
    out_metrics[15] = 0.0;

    if (verify_brute) {
        uint64_t n_states = 1ULL << nq;
        double brute_best = -QT_INF;
        for (uint64_t s = 0; s < n_states; s++) {
            double sc = eval_perm_score(&ctx, s);
            if (sc > brute_best) brute_best = sc;
        }
        double zs = 0.0, zc = 0.0;
        for (uint64_t s = 0; s < n_states; s++) {
            double sc = eval_perm_score(&ctx, s);
            neumaier_add(&zs, &zc, qt_exp(beta * (sc - brute_best)));
        }
        double brute_e_gs = -brute_best;
        double brute_f = -brute_best - qt_log(zs + zc) / beta;
        int hit = (qt_fabs(e_gs - brute_e_gs) <= 1e-9) ? 1 : 0;
        int bracket_ok = (f_lo <= brute_f + 1e-11 && brute_f <= f_hi + 1e-11) ? 1 : 0;
        out_metrics[11] = brute_e_gs;
        out_metrics[12] = brute_f;
        out_metrics[13] = (double)hit;
        out_metrics[14] = (double)bracket_ok;
        out_metrics[15] = 0.0;
    }
    return 0;
}

/* ---------- B12 OMEGA-BOLTZMANN: Exact Zero-MCMC Sampler (TVD = 0.0) ----------
 * Uses a strictly monotonic simple-box upper bound U_mono(P) such that
 *   U_mono(L) + U_mono(R) <= U_mono(P)
 * and for exact leaves L (rem <= LEAF_REM),
 *   sum_{z in L} exp(beta*(s(z) - s_shift)) <= U_mono(L).
 * Combined with omega-inference style envelope sampling, draws exact i.i.d.
 * Boltzmann samples z ~ exp(-beta E(z)) / Z with zero MCMC burn-in or bias.
 */

static inline double node_z_hi_mono(const QtCtx *ctx, int d, double c,
                                    const double *f, uint64_t prefix,
                                    double beta, double s_shift) {
    int nq = ctx->nq;
    int rem = nq - d;
    if (rem <= LEAF_REM) {
        double z = 0.0;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; m++) {
            double s = eval_perm_score(ctx, prefix | ((uint64_t)m << d));
            z += qt_exp(beta * (s - s_shift));
        }
        return z;
    }
    double lin = 0.0;
    for (int j = d; j < nq; j++) lin += qt_fabs(f[j]);
    double ub_raw = c + lin + ctx->rem_pair_abs[d];
    double ub_cap = (ub_raw < s_shift) ? ub_raw : s_shift;
    double sz = (double)(1ULL << rem);
    return sz * qt_exp(beta * ((ub_cap + ctx->gamma) - s_shift));
}

static inline double node_z_lo_mono(const QtCtx *ctx, int d, double c,
                                    uint64_t prefix, double beta, double s_shift) {
    int rem = ctx->nq - d;
    if (rem <= LEAF_REM) {
        double z = 0.0;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; m++) {
            double s = eval_perm_score(ctx, prefix | ((uint64_t)m << d));
            z += qt_exp(beta * (s - s_shift));
        }
        return z;
    }
    double sz = (double)(1ULL << rem);
    return sz * qt_exp(beta * ((c - ctx->gamma) - s_shift));
}

static inline double u01_from_u64(uint64_t r) {
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

/* Memory-compact partition entry (24 B on 64-bit, aligned to 8 B). */
typedef struct {
    uint64_t prefix;
    double c;
    double z_hi;
    uint32_t depth;
    uint32_t pad;
} B12Block;

XIB4_EXPORT int b12_omega_boltzmann_sample(
    int nq, const double *h_in, const double *j_in,
    double beta, double eps, int max_nodes,
    uint64_t sample_seed, int n_samples,
    void *scratch, size_t scratch_bytes,
    uint64_t *out_samples, double *out_stats
) {
    if (nq < 4 || nq > MAX_NQ || !h_in || !j_in || !scratch || !out_samples || !out_stats)
        return -1;
    if (!qt_isfinite(beta) || beta <= 0.0 || !qt_isfinite(eps) || eps <= 0.0 ||
        max_nodes <= 0 || n_samples <= 0)
        return -2;

    /* Partition scratch: [0..half) = MaxHeap, [half..end) = B12Block[] + cdf[] */
    size_t half = (scratch_bytes / 2u) & ~(size_t)15u;
    size_t heap_cap = half / sizeof(ThermoNode);
    size_t rem_bytes = scratch_bytes - half;
    size_t block_cap = rem_bytes / (sizeof(B12Block) + sizeof(double));
    if (heap_cap < 16 || block_cap < 16) return -4;

    ThermoNode *heap_buf = (ThermoNode *)scratch;
    B12Block *blocks = (B12Block *)((uint8_t *)scratch + half);
    double *cdf = (double *)(blocks + block_cap);

    QtCtx ctx;
    ctx.nq = nq;
    double weight[MAX_NQ];
    for (int i = 0; i < nq; i++) {
        ctx.order[i] = i;
        double w = qt_fabs(h_in[i]);
        for (int j = 0; j < nq; j++)
            if (j != i) w += qt_fabs(j_in[i * nq + j]);
        weight[i] = w;
    }
    for (int i = 0; i < nq; i++) {
        int best = i;
        for (int j = i + 1; j < nq; j++)
            if (weight[ctx.order[j]] > weight[ctx.order[best]]) best = j;
        int tmp = ctx.order[i];
        ctx.order[i] = ctx.order[best];
        ctx.order[best] = tmp;
    }
    double abs_sum = 0.0;
    for (int a = 0; a < nq; a++) {
        ctx.ho[a] = h_in[ctx.order[a]];
        abs_sum += qt_fabs(ctx.ho[a]);
        for (int b = 0; b < nq; b++) {
            ctx.Jo[a][b] = j_in[ctx.order[a] * nq + ctx.order[b]];
            if (b > a) abs_sum += qt_fabs(ctx.Jo[a][b]);
        }
    }
    ctx.rem_pair_abs[nq] = 0.0;
    for (int d = nq - 1; d >= 0; d--) {
        double s = ctx.rem_pair_abs[d + 1];
        for (int j = d + 1; j < nq; j++) s += qt_fabs(ctx.Jo[d][j]);
        ctx.rem_pair_abs[d] = s;
    }
    double terms = (double)nq + (double)nq * (nq - 1) * 0.5;
    double x = terms * 4.0 * DBL_EPS;
    double gamma_fac = x < 0.5 ? x / (1.0 - x) : 1.0;
    ctx.gamma = gamma_fac * abs_sum + (abs_sum > 0.0 ? 1e-13 * abs_sum : 0.0);

    /* Phase 1: Exact ground state s_shift = best_score */
    warm_start(&ctx);
    double f0[MAX_NQ];
    for (int j = 0; j < nq; j++) f0[j] = -ctx.ho[j];
    ctx.nodes_ground = 0;
    ctx.states_pruned = 0;
    bnb_dfs(&ctx, 0, 0.0, f0, 0ULL);
    double s_shift = ctx.best_score;
    double e_gs = -ctx.best_score;

    /* Phase 2: Refine monotonic upper-bound envelope partition */
    MaxHeap heap = { heap_buf, 0, heap_cap };
    size_t n_blocks = 0;
    double leaf_lo_s = 0.0, leaf_lo_c = 0.0;
    double leaf_hi_s = 0.0, leaf_hi_c = 0.0;
    double heap_lo_s = 0.0, heap_lo_c = 0.0;
    double heap_hi_s = 0.0, heap_hi_c = 0.0;

    double root_zlo = node_z_lo_mono(&ctx, 0, 0.0, 0ULL, beta, s_shift);
    double root_zhi = node_z_hi_mono(&ctx, 0, 0.0, f0, 0ULL, beta, s_shift);
    uint64_t expanded = 1;

    if (nq > LEAF_REM) {
        ThermoNode root = { 0ULL, 0, 0.0, root_zlo, root_zhi };
        if (heap_push(&heap, root) != 0) return -5;
        neumaier_add(&heap_lo_s, &heap_lo_c, root_zlo);
        neumaier_add(&heap_hi_s, &heap_hi_c, root_zhi);
    } else {
        B12Block blk = { 0ULL, 0.0, root_zhi, 0u, 0u };
        blocks[n_blocks++] = blk;
        neumaier_add(&leaf_lo_s, &leaf_lo_c, root_zlo);
        neumaier_add(&leaf_hi_s, &leaf_hi_c, root_zhi);
    }

    double f_cur[MAX_NQ], f_child[MAX_NQ];
    uint64_t max_n = (uint64_t)max_nodes;
    int iter = 0;
    while (heap.size > 0 && expanded < max_n) {
        if ((++iter & 255) == 0) {
            heap_lo_s = heap_lo_c = heap_hi_s = heap_hi_c = 0.0;
            for (size_t i = 0; i < heap.size; i++) {
                neumaier_add(&heap_lo_s, &heap_lo_c, heap.data[i].z_lo);
                neumaier_add(&heap_hi_s, &heap_hi_c, heap.data[i].z_hi);
            }
        }
        double zlo_tot = (leaf_lo_s + leaf_lo_c) + (heap_lo_s + heap_lo_c);
        double zhi_tot = (leaf_hi_s + leaf_hi_c) + (heap_hi_s + heap_hi_c);
        if (zlo_tot > 0.0 && zhi_tot >= zlo_tot) {
            if (qt_log(zhi_tot / zlo_tot) / beta <= eps) break;
        }
        if (heap.size + 2 > heap.cap || n_blocks + 2 + heap.size > block_cap) break;

        ThermoNode cur = heap_pop(&heap);
        neumaier_add(&heap_lo_s, &heap_lo_c, -cur.z_lo);
        neumaier_add(&heap_hi_s, &heap_hi_c, -cur.z_hi);
        recompute_field(&ctx, cur.depth, cur.prefix, f_cur);

        for (int bit = 0; bit < 2; bit++) {
            double zd = bit ? -1.0 : 1.0;
            int nd = cur.depth + 1;
            double c_child = cur.c + f_cur[cur.depth] * zd;
            uint64_t p_child = bit ? (cur.prefix | (1ULL << cur.depth)) : cur.prefix;
            for (int j = nd; j < nq; j++)
                f_child[j] = f_cur[j] - ctx.Jo[cur.depth][j] * zd;
            double zlo = node_z_lo_mono(&ctx, nd, c_child, p_child, beta, s_shift);
            double zhi = node_z_hi_mono(&ctx, nd, c_child, f_child, p_child, beta, s_shift);
            expanded++;
            if (nq - nd > LEAF_REM) {
                ThermoNode ch = { p_child, (uint8_t)nd, c_child, zlo, zhi };
                if (heap_push(&heap, ch) != 0) return -5;
                neumaier_add(&heap_lo_s, &heap_lo_c, zlo);
                neumaier_add(&heap_hi_s, &heap_hi_c, zhi);
            } else {
                B12Block blk = { p_child, c_child, zhi, (uint32_t)nd, 0u };
                blocks[n_blocks++] = blk;
                neumaier_add(&leaf_lo_s, &leaf_lo_c, zlo);
                neumaier_add(&leaf_hi_s, &leaf_hi_c, zhi);
            }
        }
    }

    /* Drain remaining unexpanded heap nodes into the disjoint block partition. */
    heap_lo_s = heap_lo_c = heap_hi_s = heap_hi_c = 0.0;
    for (size_t i = 0; i < heap.size; i++) {
        if (n_blocks >= block_cap) return -6;
        ThermoNode hn = heap.data[i];
        B12Block blk = { hn.prefix, hn.c, hn.z_hi, (uint32_t)hn.depth, 0u };
        blocks[n_blocks++] = blk;
        neumaier_add(&heap_lo_s, &heap_lo_c, hn.z_lo);
        neumaier_add(&heap_hi_s, &heap_hi_c, hn.z_hi);
    }

    double final_zlo = (leaf_lo_s + leaf_lo_c) + (heap_lo_s + heap_lo_c);
    double final_zhi = 0.0, zhi_c = 0.0;
    for (size_t i = 0; i < n_blocks; i++) {
        neumaier_add(&final_zhi, &zhi_c, blocks[i].z_hi);
        cdf[i] = final_zhi + zhi_c;
    }
    double Z_hi = (n_blocks > 0) ? cdf[n_blocks - 1] : 0.0;
    if (!(Z_hi > 0.0)) return -7;

    double f_lo = -s_shift - qt_log(Z_hi) / beta;
    double f_hi = (final_zlo > 0.0) ? (-s_shift - qt_log(final_zlo) / beta) : QT_INF;
    double bracket_width = (f_hi < QT_INF * 0.5) ? (f_hi - f_lo) : QT_INF;

    /* Phase 3: Exact lazy telescoping envelope rejection sampling */
    uint64_t rng = sample_seed;
    uint64_t total_trials = 0;
    uint64_t ground_hits = 0;
    double sum_e = 0.0, sum_e_c = 0.0;
    const uint64_t max_trials_per_sample = 100000ULL;

    for (int s_idx = 0; s_idx < n_samples; s_idx++) {
        int accepted = 0;
        uint64_t tries = 0;
        while (!accepted && tries < max_trials_per_sample) {
            tries++;
            total_trials++;
            double target = u01_from_u64(splitmix_next(&rng)) * Z_hi;
            size_t lo = 0, hi = n_blocks - 1;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (cdf[mid] <= target) lo = mid + 1;
                else hi = mid;
            }
            const B12Block *blk = &blocks[lo];
            double v = u01_from_u64(splitmix_next(&rng)) * blk->z_hi;
            int d = (int)blk->depth;
            double c_cur = blk->c;
            uint64_t p_cur = blk->prefix;

            if (nq - d > LEAF_REM) {
                recompute_field(&ctx, d, p_cur, f_cur);
                int rejected = 0;
                while (nq - d > LEAF_REM) {
                    /* Left child: bit = 0 (z_d = +1) */
                    double c_l = c_cur + f_cur[d];
                    uint64_t p_l = p_cur;
                    double f_l[MAX_NQ], f_r[MAX_NQ];
                    for (int j = d + 1; j < nq; j++) f_l[j] = f_cur[j] - ctx.Jo[d][j];
                    double u_l = node_z_hi_mono(&ctx, d + 1, c_l, f_l, p_l, beta, s_shift);

                    if (v < u_l) {
                        c_cur = c_l;
                        p_cur = p_l;
                        for (int j = d + 1; j < nq; j++) f_cur[j] = f_l[j];
                        d++;
                    } else {
                        v -= u_l;
                        double c_r = c_cur - f_cur[d];
                        uint64_t p_r = p_cur | (1ULL << d);
                        for (int j = d + 1; j < nq; j++) f_r[j] = f_cur[j] + ctx.Jo[d][j];
                        double u_r = node_z_hi_mono(&ctx, d + 1, c_r, f_r, p_r, beta, s_shift);
                        if (v < u_r) {
                            c_cur = c_r;
                            p_cur = p_r;
                            for (int j = d + 1; j < nq; j++) f_cur[j] = f_r[j];
                            d++;
                        } else {
                            rejected = 1;
                            break;
                        }
                    }
                }
                if (rejected) continue;
            }

            /* Exact leaf draw (rem <= LEAF_REM) */
            int rem = nq - d;
            uint32_t n_comp = 1u << rem;
            for (uint32_t m = 0; m < n_comp; m++) {
                uint64_t full = p_cur | ((uint64_t)m << d);
                double sc = eval_perm_score(&ctx, full);
                double w = qt_exp(beta * (sc - s_shift));
                if (v < w) {
                    uint64_t orig = perm_to_orig(&ctx, full);
                    out_samples[s_idx] = orig;
                    neumaier_add(&sum_e, &sum_e_c, -sc);
                    if (qt_fabs(sc - s_shift) <= 1e-9) ground_hits++;
                    accepted = 1;
                    break;
                }
                v -= w;
            }
        }
        if (!accepted) return -8;
    }

    out_stats[0] = (double)n_samples;
    out_stats[1] = (double)total_trials;
    out_stats[2] = (double)n_samples / (double)total_trials;
    out_stats[3] = (sum_e + sum_e_c) / (double)n_samples;
    out_stats[4] = e_gs;
    out_stats[5] = f_lo;
    out_stats[6] = f_hi;
    out_stats[7] = bracket_width;
    out_stats[8] = (double)n_blocks;
    out_stats[9] = (double)ground_hits;
    return 0;
}
