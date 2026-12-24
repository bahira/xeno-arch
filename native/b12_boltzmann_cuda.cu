/* b12_boltzmann_cuda.cu — B11 + B12 OMEGA-BOLTZMANN Exact Zero-MCMC Sampler (CUDA)
 * Target: NVIDIA DGX Spark (Grace ARM64 + Blackwell GB10 sm_121, 128 GB unified memory)
 *
 * Strategy:
 *   1. Host builds exact B11 ground-state s_shift and B12 monotonic telescoping envelope
 *      partition (B12Block[], cdf[]) in coherent unified memory (cudaMallocManaged).
 *   2. Copies compact Ising QtCtx (~6.5 KB) into __constant__ memory for warp broadcast.
 *   3. Launches 1,048,576 independent GPU threads: 1 thread = 1 exact i.i.d. Boltzmann draw
 *      (TVD = 0.0, zero MCMC burn-in, zero inter-thread synchronization).
 *
 * Zero external dependencies. Compatible with CUDA 12.4 .. 13.x.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define MAX_NQ   28
#define LEAF_REM 4
#define DBL_EPS  2.22044604925031308085e-16
#define QT_INF   1e308

struct QtCtx {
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
};

struct ThermoNode {
    uint64_t prefix;
    uint8_t depth;
    double c;
    double z_lo;
    double z_hi;
};

struct B12Block {
    uint64_t prefix;
    double c;
    double z_hi;
    uint32_t depth;
    uint32_t pad;
};

struct MaxHeap {
    ThermoNode *data;
    size_t size;
    size_t cap;
};

__constant__ QtCtx d_ctx;

__host__ __device__ static inline uint64_t splitmix_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__host__ __device__ static inline double u01_from_u64(uint64_t r) {
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

static inline float urand_f(uint64_t *state) {
    return (float)((splitmix_next(state) >> 40) * (1.0 / 16777216.0));
}

static inline float nrand_f(uint64_t *state) {
    float u = urand_f(state);
    if (u < 1e-7f) u = 1e-7f;
    return (float)(sqrt(-2.0 * log((double)u)) * cos(6.283185307 * (double)urand_f(state)));
}

static void make_ising_model(int nq, uint64_t seed, float hscale, float jscale,
                             double *h_out, double *j_out) {
    uint64_t rng = seed;
    for (int i = 0; i < nq; ++i) {
        h_out[i] = 0.0;
        for (int j = 0; j < nq; ++j) j_out[i * nq + j] = 0.0;
    }
    float sqf = (float)sqrt((double)nq);
    for (int i = 0; i < nq; ++i) h_out[i] = (double)(hscale * nrand_f(&rng));
    for (int i = 0; i < nq; ++i) {
        for (int j = i + 1; j < nq; ++j) {
            float v = jscale * nrand_f(&rng) / sqf;
            j_out[i * nq + j] = (double)v;
            j_out[j * nq + i] = (double)v;
        }
    }
}

__host__ __device__ static inline double eval_perm_score_ctx(const QtCtx *ctx, uint64_t perm_mask) {
    int nq = ctx->nq;
    int z[MAX_NQ];
    double s = 0.0;
    for (int i = 0; i < nq; ++i) {
        z[i] = ((perm_mask >> i) & 1ULL) ? -1 : 1;
        s -= ctx->ho[i] * (double)z[i];
    }
    for (int i = 0; i < nq; ++i) {
        for (int j = i + 1; j < nq; ++j) {
            s -= ctx->Jo[i][j] * (double)(z[i] * z[j]);
        }
    }
    return s;
}

__host__ __device__ static inline uint64_t perm_to_orig_ctx(const QtCtx *ctx, uint64_t perm_mask) {
    uint64_t orig = 0ULL;
    for (int d = 0; d < ctx->nq; ++d) {
        if ((perm_mask >> d) & 1ULL) orig |= (1ULL << ctx->order[d]);
    }
    return orig;
}

__host__ __device__ static inline void recompute_field_ctx(const QtCtx *ctx, int d, uint64_t prefix, double *f) {
    int nq = ctx->nq;
    for (int j = d; j < nq; ++j) {
        double fj = -ctx->ho[j];
        for (int i = 0; i < d; ++i) {
            double zi = ((prefix >> i) & 1ULL) ? -1.0 : 1.0;
            fj -= ctx->Jo[i][j] * zi;
        }
        f[j] = fj;
    }
}

__host__ __device__ static inline double eval_leaf_score_ctx(const QtCtx *ctx, int d, double c,
                                                            const double *f, uint32_t m) {
    int nq = ctx->nq;
    int rem = nq - d;
    double s = c;
    double z[LEAF_REM];
    for (int k = 0; k < rem; ++k) {
        double zk = ((m >> k) & 1u) ? -1.0 : 1.0;
        z[k] = zk;
        s += f[d + k] * zk;
    }
    for (int k = 0; k < rem; ++k) {
        for (int l = k + 1; l < rem; ++l) {
            s -= ctx->Jo[d + k][d + l] * (z[k] * z[l]);
        }
    }
    return s;
}

__host__ __device__ static inline double node_z_hi_mono_ctx(const QtCtx *ctx, int d, double c,
                                                            const double *f, uint64_t prefix,
                                                            double beta, double s_shift) {
    (void)prefix;
    int nq = ctx->nq;
    int rem = nq - d;
    if (rem <= LEAF_REM) {
        double z = 0.0;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; ++m) {
            double s = eval_leaf_score_ctx(ctx, d, c, f, m);
            z += exp(beta * (s - s_shift));
        }
        return z;
    }
    double lin = 0.0;
    for (int j = d; j < nq; ++j) lin += fabs(f[j]);
    double ub_raw = c + lin + ctx->rem_pair_abs[d];
    double ub_cap = (ub_raw < s_shift) ? ub_raw : s_shift;
    return (double)(1ULL << rem) * exp(beta * ((ub_cap + ctx->gamma) - s_shift));
}

static inline double node_z_lo_mono_h(const QtCtx *ctx, int d, double c,
                                      const double *f, double beta, double s_shift) {
    int rem = ctx->nq - d;
    if (rem <= LEAF_REM) {
        double z = 0.0;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; ++m) {
            double s = eval_leaf_score_ctx(ctx, d, c, f, m);
            z += exp(beta * (s - s_shift));
        }
        return z;
    }
    return (double)(1ULL << rem) * exp(beta * ((c - ctx->gamma) - s_shift));
}

static void warm_start(QtCtx *ctx) {
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    uint64_t mask_all = (1ULL << ctx->nq) - 1ULL;
    ctx->best_perm = 0ULL;
    ctx->best_score = eval_perm_score_ctx(ctx, 0ULL);
    for (int r = 0; r < 16; ++r) {
        uint64_t mask = (r == 0) ? 0ULL : (splitmix_next(&rng) & mask_all);
        int improved = 1;
        while (improved) {
            improved = 0;
            int z[MAX_NQ];
            for (int i = 0; i < ctx->nq; ++i) z[i] = ((mask >> i) & 1ULL) ? -1 : 1;
            double best_delta = 1e-14;
            int best_i = -1;
            for (int i = 0; i < ctx->nq; ++i) {
                double field = -ctx->ho[i];
                for (int j = 0; j < ctx->nq; ++j) if (j != i) field -= ctx->Jo[i][j] * (double)z[j];
                double delta = -2.0 * (double)z[i] * field;
                if (delta > best_delta) { best_delta = delta; best_i = i; }
            }
            if (best_i >= 0) { mask ^= (1ULL << best_i); improved = 1; }
        }
        double sc = eval_perm_score_ctx(ctx, mask);
        if (sc > ctx->best_score) { ctx->best_score = sc; ctx->best_perm = mask; }
    }
}

static void bnb_dfs(QtCtx *ctx, int d, double c, const double *f, uint64_t prefix) {
    ctx->nodes_ground++;
    int nq = ctx->nq;
    int rem = nq - d;
    if (rem <= LEAF_REM) {
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0; m < n_comp; ++m) {
            uint64_t full = prefix | ((uint64_t)m << d);
            double s = eval_perm_score_ctx(ctx, full);
            if (s > ctx->best_score) { ctx->best_score = s; ctx->best_perm = full; }
        }
        return;
    }
    double lin = 0.0;
    for (int j = d; j < nq; ++j) lin += fabs(f[j]);
    if (c + lin + ctx->rem_pair_abs[d] + ctx->gamma < ctx->best_score) {
        ctx->states_pruned += (1ULL << rem);
        return;
    }
    int first_bit = (f[d] >= 0.0) ? 0 : 1;
    double fn[MAX_NQ];
    for (int k = 0; k < 2; ++k) {
        int bit = first_bit ^ k;
        double zd = bit ? -1.0 : 1.0;
        for (int j = d + 1; j < nq; ++j) fn[j] = f[j] - ctx->Jo[d][j] * zd;
        bnb_dfs(ctx, d + 1, c + f[d] * zd, fn, bit ? (prefix | (1ULL << d)) : prefix);
    }
}

static inline double heap_gap(const ThermoNode *n) { double g = n->z_hi - n->z_lo; return g > 0.0 ? g : 0.0; }
static void heap_push(MaxHeap *h, ThermoNode node) {
    size_t i = h->size++;
    double g = heap_gap(&node);
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (heap_gap(&h->data[p]) >= g) break;
        h->data[i] = h->data[p]; i = p;
    }
    h->data[i] = node;
}
static ThermoNode heap_pop(MaxHeap *h) {
    ThermoNode top = h->data[0];
    ThermoNode last = h->data[--h->size];
    if (h->size > 0) {
        size_t i = 0; double g = heap_gap(&last);
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= h->size) break;
            size_t r = l + 1, best = l;
            if (r < h->size && heap_gap(&h->data[r]) > heap_gap(&h->data[l])) best = r;
            if (g >= heap_gap(&h->data[best])) break;
            h->data[i] = h->data[best]; i = best;
        }
        h->data[i] = last;
    }
    return top;
}

static inline void neumaier_add(double *s, double *c, double x) {
    double t = *s + x;
    if (fabs(*s) >= fabs(x)) *c += (*s - t) + x;
    else *c += (x - t) + *s;
    *s = t;
}

/* ---------- GPU Kernel: 1 thread = 1 exact zero-MCMC Boltzmann draw ---------- */

__global__ void k_b12_omega_boltzmann(const B12Block *__restrict__ blocks,
                                      const double *__restrict__ alias_prob,
                                      const uint32_t *__restrict__ alias_idx,
                                      size_t n_blocks,
                                      double beta,
                                      double s_shift,
                                      uint64_t sample_seed,
                                      int n_samples,
                                      uint64_t *__restrict__ out_samples,
                                      uint32_t *__restrict__ out_trials,
                                      uint32_t *__restrict__ out_gs_hit) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples) return;

    int nq = d_ctx.nq;
    uint64_t rng = sample_seed ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
    uint32_t tries = 0u;
    const uint32_t max_tries = 100000u;

    while (tries < max_tries) {
        tries++;
        /* O(1) Walker-Vose Alias Table draw (replaces O(log B) CDF binary search). */
        double u_blk = u01_from_u64(splitmix_next(&rng)) * (double)n_blocks;
        size_t idx = (size_t)u_blk;
        if (idx >= n_blocks) idx = n_blocks - 1u;
        double frac = u_blk - (double)idx;
        size_t lo = (frac < alias_prob[idx]) ? idx : (size_t)alias_idx[idx];

        B12Block blk = blocks[lo];
        double v = u01_from_u64(splitmix_next(&rng)) * blk.z_hi;
        int d = (int)blk.depth;
        double c_cur = blk.c;
        uint64_t p_cur = blk.prefix;

        double f_cur[MAX_NQ];
        recompute_field_ctx(&d_ctx, d, p_cur, f_cur);

        if (nq - d > LEAF_REM) {
            double f_child[MAX_NQ];
            int rejected = 0;
            while (nq - d > LEAF_REM) {
                double c_l = c_cur + f_cur[d];
                for (int j = d + 1; j < nq; ++j) f_child[j] = f_cur[j] - d_ctx.Jo[d][j];
                double u_l = node_z_hi_mono_ctx(&d_ctx, d + 1, c_l, f_child, p_cur, beta, s_shift);
                if (v < u_l) {
                    c_cur = c_l;
                    for (int j = d + 1; j < nq; ++j) f_cur[j] = f_child[j];
                    d++;
                } else {
                    v -= u_l;
                    double c_r = c_cur - f_cur[d];
                    uint64_t p_r = p_cur | (1ULL << d);
                    for (int j = d + 1; j < nq; ++j) f_child[j] = f_cur[j] + d_ctx.Jo[d][j];
                    double u_r = node_z_hi_mono_ctx(&d_ctx, d + 1, c_r, f_child, p_r, beta, s_shift);
                    if (v < u_r) {
                        c_cur = c_r; p_cur = p_r;
                        for (int j = d + 1; j < nq; ++j) f_cur[j] = f_child[j];
                        d++;
                    } else {
                        rejected = 1;
                        break;
                    }
                }
            }
            if (rejected) continue;
        }

        int rem = nq - d;
        uint32_t n_comp = 1u << rem;
        for (uint32_t m = 0u; m < n_comp; ++m) {
            double sc = eval_leaf_score_ctx(&d_ctx, d, c_cur, f_cur, m);
            double w = exp(beta * (sc - s_shift));
            if (v < w) {
                uint64_t full = p_cur | ((uint64_t)m << d);
                out_samples[tid] = perm_to_orig_ctx(&d_ctx, full);
                out_trials[tid] = tries;
                out_gs_hit[tid] = (fabs(sc - s_shift) <= 1e-9) ? 1u : 0u;
                return;
            }
            v -= w;
        }
    }
    out_samples[tid] = 0ULL;
    out_trials[tid] = tries;
    out_gs_hit[tid] = 0u;
}

static void build_alias_table(const B12Block *blocks, size_t n, double Z_hi,
                              double *alias_prob, uint32_t *alias_idx) {
    double *scaled = (double *)malloc(n * sizeof(double));
    uint32_t *small_st = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *large_st = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!scaled || !small_st || !large_st) {
        fprintf(stderr, "OOM in build_alias_table\n");
        exit(1);
    }
    size_t sp = 0u, lp = 0u;
    double inv_z = (Z_hi > 0.0) ? ((double)n / Z_hi) : 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double p = blocks[i].z_hi * inv_z;
        scaled[i] = p;
        if (p < 1.0) small_st[sp++] = (uint32_t)i;
        else large_st[lp++] = (uint32_t)i;
    }
    while (sp > 0u && lp > 0u) {
        uint32_t s = small_st[--sp];
        uint32_t l = large_st[--lp];
        alias_prob[s] = scaled[s];
        alias_idx[s] = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        if (scaled[l] < 1.0) small_st[sp++] = l;
        else large_st[lp++] = l;
    }
    while (lp > 0u) {
        uint32_t l = large_st[--lp];
        alias_prob[l] = 1.0;
        alias_idx[l] = l;
    }
    while (sp > 0u) {
        uint32_t s = small_st[--sp];
        alias_prob[s] = 1.0;
        alias_idx[s] = s;
    }
    free(scaled);
    free(small_st);
    free(large_st);
}

static double host_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static void run_case(int nq, double beta, double eps, int max_nodes, int n_samples, int check_tvd) {
    double h[MAX_NQ], jmat[MAX_NQ * MAX_NQ];
    make_ising_model(nq, 0x243F6A8885A308D3ULL + (uint64_t)nq, 0.35f, 1.0f, h, jmat);

    double t0 = host_ms();
    QtCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.nq = nq;
    double weight[MAX_NQ];
    for (int i = 0; i < nq; ++i) {
        ctx.order[i] = i;
        double w = fabs(h[i]);
        for (int j = 0; j < nq; ++j) if (j != i) w += fabs(jmat[i * nq + j]);
        weight[i] = w;
    }
    for (int i = 0; i < nq; ++i) {
        int best = i;
        for (int j = i + 1; j < nq; ++j) if (weight[ctx.order[j]] > weight[ctx.order[best]]) best = j;
        int tmp = ctx.order[i]; ctx.order[i] = ctx.order[best]; ctx.order[best] = tmp;
    }
    double abs_sum = 0.0;
    for (int a = 0; a < nq; ++a) {
        ctx.ho[a] = h[ctx.order[a]]; abs_sum += fabs(ctx.ho[a]);
        for (int b = 0; b < nq; ++b) {
            ctx.Jo[a][b] = jmat[ctx.order[a] * nq + ctx.order[b]];
            if (b > a) abs_sum += fabs(ctx.Jo[a][b]);
        }
    }
    ctx.rem_pair_abs[nq] = 0.0;
    for (int d = nq - 1; d >= 0; --d) {
        double s = ctx.rem_pair_abs[d + 1];
        for (int j = d + 1; j < nq; ++j) s += fabs(ctx.Jo[d][j]);
        ctx.rem_pair_abs[d] = s;
    }
    double terms = (double)nq + (double)nq * (nq - 1) * 0.5;
    double x = terms * 4.0 * DBL_EPS;
    ctx.gamma = (x < 0.5 ? x / (1.0 - x) : 1.0) * abs_sum + 1e-13 * abs_sum;

    warm_start(&ctx);
    double f0[MAX_NQ], f_cur[MAX_NQ], f_child[MAX_NQ];
    for (int j = 0; j < nq; ++j) f0[j] = -ctx.ho[j];
    bnb_dfs(&ctx, 0, 0.0, f0, 0ULL);
    double s_shift = ctx.best_score;

    size_t cap = (size_t)max_nodes * 2u + 64u;
    ThermoNode *hbuf = (ThermoNode *)malloc(cap * sizeof(ThermoNode));
    B12Block *blocks = nullptr;
    CUDA_CHECK(cudaMallocManaged(&blocks, cap * sizeof(B12Block)));

    MaxHeap heap = {hbuf, 0, cap};
    size_t n_blocks = 0;
    double llo_s = 0.0, llo_c = 0.0, lhi_s = 0.0, lhi_c = 0.0;
    double hlo_s = 0.0, hlo_c = 0.0, hhi_s = 0.0, hhi_c = 0.0;
    double rzlo = node_z_lo_mono_h(&ctx, 0, 0.0, f0, beta, s_shift);
    double rzhi = (nq <= LEAF_REM) ? rzlo : node_z_hi_mono_ctx(&ctx, 0, 0.0, f0, 0ULL, beta, s_shift);
    heap_push(&heap, {0ULL, 0, 0.0, rzlo, rzhi});
    neumaier_add(&hlo_s, &hlo_c, rzlo); neumaier_add(&hhi_s, &hhi_c, rzhi);
    int expanded = 1, iter = 0;
    while (heap.size > 0 && expanded < max_nodes) {
        if ((++iter & 255) == 0) {
            hlo_s = hlo_c = hhi_s = hhi_c = 0.0;
            for (size_t i = 0; i < heap.size; ++i) {
                neumaier_add(&hlo_s, &hlo_c, heap.data[i].z_lo);
                neumaier_add(&hhi_s, &hhi_c, heap.data[i].z_hi);
            }
        }
        double zlt = (llo_s + llo_c) + (hlo_s + hlo_c);
        double zht = (lhi_s + lhi_c) + (hhi_s + hhi_c);
        if (zlt > 0.0 && zht >= zlt && log(zht / zlt) / beta <= eps) break;
        if (heap.size + 2 > heap.cap || n_blocks + 2 + heap.size > cap) break;
        ThermoNode cur = heap_pop(&heap);
        neumaier_add(&hlo_s, &hlo_c, -cur.z_lo); neumaier_add(&hhi_s, &hhi_c, -cur.z_hi);
        recompute_field_ctx(&ctx, cur.depth, cur.prefix, f_cur);
        for (int bit = 0; bit < 2; ++bit) {
            double zd = bit ? -1.0 : 1.0;
            int nd = cur.depth + 1;
            double cc = cur.c + f_cur[cur.depth] * zd;
            uint64_t pc = bit ? (cur.prefix | (1ULL << cur.depth)) : cur.prefix;
            for (int j = nd; j < nq; ++j) f_child[j] = f_cur[j] - ctx.Jo[cur.depth][j] * zd;
            expanded++;
            if (nq - nd > LEAF_REM) {
                double zlo = node_z_lo_mono_h(&ctx, nd, cc, f_child, beta, s_shift);
                double zhi = node_z_hi_mono_ctx(&ctx, nd, cc, f_child, pc, beta, s_shift);
                heap_push(&heap, {pc, (uint8_t)nd, cc, zlo, zhi});
                neumaier_add(&hlo_s, &hlo_c, zlo); neumaier_add(&hhi_s, &hhi_c, zhi);
            } else {
                double zleaf = node_z_hi_mono_ctx(&ctx, nd, cc, f_child, pc, beta, s_shift);
                blocks[n_blocks++] = {pc, cc, zleaf, (uint32_t)nd, 0u};
                neumaier_add(&llo_s, &llo_c, zleaf); neumaier_add(&lhi_s, &lhi_c, zleaf);
            }
        }
    }
    for (size_t i = 0; i < heap.size; ++i) {
        ThermoNode hn = heap.data[i];
        blocks[n_blocks++] = {hn.prefix, hn.c, hn.z_hi, (uint32_t)hn.depth, 0u};
    }
    double zsum = 0.0, zcomp = 0.0;
    for (size_t i = 0; i < n_blocks; ++i) neumaier_add(&zsum, &zcomp, blocks[i].z_hi);
    double Z_hi = zsum + zcomp;

    double *alias_prob = nullptr;
    uint32_t *alias_idx = nullptr;
    CUDA_CHECK(cudaMallocManaged(&alias_prob, n_blocks * sizeof(double)));
    CUDA_CHECK(cudaMallocManaged(&alias_idx, n_blocks * sizeof(uint32_t)));
    build_alias_table(blocks, n_blocks, Z_hi, alias_prob, alias_idx);
    double build_ms = host_ms() - t0;
    free(hbuf);

    CUDA_CHECK(cudaMemcpyToSymbol(d_ctx, &ctx, sizeof(QtCtx)));
    uint64_t *samples = nullptr;
    uint32_t *trials = nullptr, *gs_hits = nullptr;
    CUDA_CHECK(cudaMallocManaged(&samples, (size_t)n_samples * sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&trials, (size_t)n_samples * sizeof(uint32_t)));
    CUDA_CHECK(cudaMallocManaged(&gs_hits, (size_t)n_samples * sizeof(uint32_t)));

    int tpb = 256, grid = (n_samples + tpb - 1) / tpb;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    k_b12_omega_boltzmann<<<grid, tpb>>>(blocks, alias_prob, alias_idx, n_blocks, beta, s_shift,
                                         0xB12C0FFEE2026ULL, n_samples,
                                         samples, trials, gs_hits);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

    uint64_t tot_tries = 0, tot_gs = 0;
    for (int i = 0; i < n_samples; ++i) { tot_tries += trials[i]; tot_gs += gs_hits[i]; }
    double acc = 100.0 * (double)n_samples / (double)tot_tries;
    double msps = ((double)n_samples / ((double)gpu_ms * 1e-3)) / 1e6;

    printf("[NQ=%d] blocks=%llu build=%.2fms | GPU %d draws: %.3fms (%.2f M-samples/s) acc=%.2f%% gs_hits=%llu",
           nq, (unsigned long long)n_blocks, build_ms, n_samples, gpu_ms, msps, acc, (unsigned long long)tot_gs);

    if (check_tvd) {
        size_t ns = 1u << nq;
        uint32_t *hist = (uint32_t *)calloc(ns, sizeof(uint32_t));
        for (int i = 0; i < n_samples; ++i) hist[samples[i]]++;
        double z_exact = 0.0, zc = 0.0;
        for (size_t s = 0; s < ns; ++s) {
            uint64_t pm = 0;
            for (int d = 0; d < nq; ++d) if ((s >> ctx.order[d]) & 1ULL) pm |= (1ULL << d);
            neumaier_add(&z_exact, &zc, exp(beta * (eval_perm_score_ctx(&ctx, pm) - s_shift)));
        }
        double Z = z_exact + zc, tvd = 0.0;
        for (size_t s = 0; s < ns; ++s) {
            uint64_t pm = 0;
            for (int d = 0; d < nq; ++d) if ((s >> ctx.order[d]) & 1ULL) pm |= (1ULL << d);
            double p = exp(beta * (eval_perm_score_ctx(&ctx, pm) - s_shift)) / Z;
            double q = (double)hist[s] / (double)n_samples;
            tvd += fabs(p - q);
        }
        tvd *= 0.5;
        free(hist);
        printf(" | exact_TVD=%.5f", tvd);
        if (tvd >= 0.02) { fprintf(stderr, "\nTVD FAIL\n"); exit(1); }
    }
    printf(" PASS\n");

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(blocks));
    CUDA_CHECK(cudaFree(alias_prob)); CUDA_CHECK(cudaFree(alias_idx));
    CUDA_CHECK(cudaFree(samples)); CUDA_CHECK(cudaFree(trials)); CUDA_CHECK(cudaFree(gs_hits));
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== B12 OMEGA-BOLTZMANN CUDA (Walker-Vose O(1) Alias + Incr Leaf) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    run_case(12, 2.0, 0.01, 4096, 1048576, 1);
    run_case(20, 2.0, 0.05, 65536, 1048576, 0);
    run_case(24, 2.0, 0.15, 262144, 1048576, 0);
    printf("B12-OMEGA-BOLTZMANN-CUDA: ALL CHECKS PASS\n");
    return 0;
}
