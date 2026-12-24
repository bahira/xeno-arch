// xib4_dgx_spark_suite.cu — Zero-dependency DGX Spark (GB10 sm_121) CUDA Suite
//   Kernel A: B2 PHOTON-TROPICAL-FLASHATTN (exact ball upper-bound block pruning)
//   Kernel B: TERNLOG-NET (PTX lop3.b32 0xE8 / 0x96 / 0x6E + C fallback)
//   Kernel C: B6 XENO-PROOF-GPU (deterministic tree GEMV + Freivalds F_{2^61-1})
//   Kernel D: NVFP4 + XBT1 Outlier Split (E2M1 99.7% bulk + 0.3% sparse FP32)
//
// Targets: NVIDIA DGX Spark (GB10 sm_121, Grace ARM64 coherent unified memory)
// Compile: nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra xib4_dgx_spark_suite.cu -o xib4_dgx_spark_suite
// Contact: romain@levier-ia.fr

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

static inline void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d (%s): %s\n",
                     line, expr, cudaGetErrorString(err));
        std::exit(1);
    }
}
#define CUDA_CHECK(expr) check_cuda((expr), #expr, __LINE__)

// Deterministic xorshift64* PRNG (host + device)
__host__ __device__ static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ static inline float u01_from_u64(uint64_t x) {
    return (float)((x >> 40) * (1.0 / 16777216.0));
}

// ============================================================================
// KERNEL A: B2 PHOTON-TROPICAL-FLASHATTN
// Exact Euclidean-ball upper-bound pruning on key blocks of size ATTN_BLK=64.
// For block b with centroid c_b and radius r_b = max_{j in b} ||k_j - c_b||_2:
//   max_{j in b} (q.k_j)/sqrt(D) <= (q.c_b + ||q||_2 * r_b)/sqrt(D) = U_b
// Since true_max >= m_est = max_b (q.c_b)/sqrt(D), any block with
//   U_b < m_est - PRUNE_GAP (PRUNE_GAP=20 => exp(-20) = 2.06e-9)
// is mathematically guaranteed to contribute < 2.1e-9 * n_blocks * ...
// ============================================================================
static constexpr int ATTN_D = 64;
static constexpr int ATTN_BLK = 64;
static constexpr int ATTN_Q = 64;
static constexpr float ATTN_INV_SQRT_D = 0.125f; // 1 / sqrt(64)
static constexpr float ATTN_PRUNE_GAP = 20.0f;

__global__ void attn_dense_ref_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int T
) {
    int qi = blockIdx.x;
    int tid = threadIdx.x; // [0..ATTN_D-1]
    if (qi >= ATTN_Q || tid >= ATTN_D) return;

    __shared__ float s_q[ATTN_D];
    __shared__ float s_dot[ATTN_D];
    s_q[tid] = Q[qi * ATTN_D + tid];
    __syncthreads();

    float m = -1.0e30f;
    float denom = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < T; ++j) {
        s_dot[tid] = s_q[tid] * K[j * ATTN_D + tid];
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        float score = s_dot[0] * ATTN_INV_SQRT_D;
        float m_new = (score > m) ? score : m;
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        denom = denom * alpha + p;
        acc = acc * alpha + p * V[j * ATTN_D + tid];
        m = m_new;
        __syncthreads();
    }
    O[qi * ATTN_D + tid] = acc / denom;
}

__global__ void attn_tropical_pruned_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Q_norm,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ K_cent,
    const float* __restrict__ K_rad,
    float* __restrict__ O,
    unsigned long long* __restrict__ kept_blocks_out,
    int n_blocks
) {
    int qi = blockIdx.x;
    int tid = threadIdx.x; // [0..ATTN_D-1]
    if (qi >= ATTN_Q || tid >= ATTN_D) return;

    __shared__ float s_q[ATTN_D];
    __shared__ float s_dot[ATTN_D];
    __shared__ float s_m_est;
    s_q[tid] = Q[qi * ATTN_D + tid];
    float qn = Q_norm[qi];
    __syncthreads();

    // Pass 1: exact centroid lower bound m_est = max_b (q.c_b)/sqrt(D)
    float local_m = -1.0e30f;
    for (int b = 0; b < n_blocks; ++b) {
        s_dot[tid] = s_q[tid] * K_cent[b * ATTN_D + tid];
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        float sc = s_dot[0] * ATTN_INV_SQRT_D;
        if (sc > local_m) local_m = sc;
        __syncthreads();
    }
    if (tid == 0) s_m_est = local_m;
    __syncthreads();
    float m_est = s_m_est;

    // Pass 2: exact ball-bound prune blocks where U_b < m_est - ATTN_PRUNE_GAP
    float m = -1.0e30f;
    float denom = 0.0f;
    float acc = 0.0f;
    unsigned long long kept = 0ULL;

    for (int b = 0; b < n_blocks; ++b) {
        s_dot[tid] = s_q[tid] * K_cent[b * ATTN_D + tid];
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        float ub = (s_dot[0] + qn * K_rad[b]) * ATTN_INV_SQRT_D;
        __syncthreads();
        if (ub < m_est - ATTN_PRUNE_GAP) {
            continue;
        }
        kept += 1ULL;
        int base = b * ATTN_BLK;
        for (int off = 0; off < ATTN_BLK; ++off) {
            int j = base + off;
            s_dot[tid] = s_q[tid] * K[j * ATTN_D + tid];
            __syncthreads();
            for (int s = 32; s > 0; s >>= 1) {
                if (tid < s) s_dot[tid] += s_dot[tid + s];
                __syncthreads();
            }
            float score = s_dot[0] * ATTN_INV_SQRT_D;
            float m_new = (score > m) ? score : m;
            float alpha = expf(m - m_new);
            float p = expf(score - m_new);
            denom = denom * alpha + p;
            acc = acc * alpha + p * V[j * ATTN_D + tid];
            m = m_new;
            __syncthreads();
        }
    }
    O[qi * ATTN_D + tid] = acc / denom;
    if (tid == 0) atomicAdd(kept_blocks_out, kept);
}

static int run_kernel_a_tropical_attn(int T) {
    int n_blocks = T / ATTN_BLK;
    float *Q = nullptr, *Q_norm = nullptr, *K = nullptr, *V = nullptr;
    float *K_cent = nullptr, *K_rad = nullptr;
    float *O_ref = nullptr, *O_pruned = nullptr;
    unsigned long long* kept_blocks = nullptr;

    CUDA_CHECK(cudaMallocManaged(&Q, (size_t)ATTN_Q * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&Q_norm, (size_t)ATTN_Q * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&K, (size_t)T * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&V, (size_t)T * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&K_cent, (size_t)n_blocks * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&K_rad, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&O_ref, (size_t)ATTN_Q * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&O_pruned, (size_t)ATTN_Q * ATTN_D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&kept_blocks, sizeof(unsigned long long)));

    // Build clustered unit-scale keys * 20.0f with tight radius r_b so queries
    // selectively attend to their target block (realistic sparse attention).
    const float SCALE = 20.0f;
    for (int b = 0; b < n_blocks; ++b) {
        float c_tmp[ATTN_D];
        float norm2 = 0.0f;
        for (int d = 0; d < ATTN_D; ++d) {
            float g = u01_from_u64(splitmix64((uint64_t)(b * 131 + d) + 17ULL)) * 2.0f - 1.0f;
            c_tmp[d] = g;
            norm2 += g * g;
        }
        float inv_n = SCALE / std::sqrt(norm2);
        for (int d = 0; d < ATTN_D; ++d) {
            c_tmp[d] *= inv_n;
        }
        // Compute exact keys and exact centroid + radius
        float mean[ATTN_D];
        std::memset(mean, 0, sizeof(mean));
        for (int off = 0; off < ATTN_BLK; ++off) {
            int j = b * ATTN_BLK + off;
            for (int d = 0; d < ATTN_D; ++d) {
                float noise = (u01_from_u64(splitmix64((uint64_t)j * 67ULL + (uint64_t)d)) * 2.0f - 1.0f) * 0.05f;
                float kv = c_tmp[d] + noise;
                K[j * ATTN_D + d] = kv;
                mean[d] += kv;
                V[j * ATTN_D + d] = u01_from_u64(splitmix64((uint64_t)j * 97ULL + (uint64_t)d + 5ULL)) * 2.0f - 1.0f;
            }
        }
        float inv_blk = 1.0f / (float)ATTN_BLK;
        for (int d = 0; d < ATTN_D; ++d) {
            mean[d] *= inv_blk;
            K_cent[b * ATTN_D + d] = mean[d];
        }
        float max_r2 = 0.0f;
        for (int off = 0; off < ATTN_BLK; ++off) {
            int j = b * ATTN_BLK + off;
            float r2 = 0.0f;
            for (int d = 0; d < ATTN_D; ++d) {
                float diff = K[j * ATTN_D + d] - mean[d];
                r2 += diff * diff;
            }
            if (r2 > max_r2) max_r2 = r2;
        }
        K_rad[b] = std::sqrt(max_r2) * 1.0001f; // conservative rounding pad
    }

    for (int qi = 0; qi < ATTN_Q; ++qi) {
        int tgt_b = (int)(splitmix64((uint64_t)qi + 999ULL) % (uint64_t)n_blocks);
        float qn2 = 0.0f;
        for (int d = 0; d < ATTN_D; ++d) {
            float noise = (u01_from_u64(splitmix64((uint64_t)qi * 53ULL + (uint64_t)d + 31ULL)) * 2.0f - 1.0f) * 0.04f;
            float qv = K_cent[tgt_b * ATTN_D + d] + noise;
            Q[qi * ATTN_D + d] = qv;
            qn2 += qv * qv;
        }
        Q_norm[qi] = std::sqrt(qn2);
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Dense reference timing
    CUDA_CHECK(cudaEventRecord(ev0));
    attn_dense_ref_kernel<<<ATTN_Q, ATTN_D>>>(Q, K, V, O_ref, T);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_ref = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_ref, ev0, ev1));

    // Tropical pruned timing
    *kept_blocks = 0ULL;
    CUDA_CHECK(cudaEventRecord(ev0));
    attn_tropical_pruned_kernel<<<ATTN_Q, ATTN_D>>>(
        Q, Q_norm, K, V, K_cent, K_rad, O_pruned, kept_blocks, n_blocks
    );
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_pruned = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_pruned, ev0, ev1));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    double max_err = 0.0;
    for (int i = 0; i < ATTN_Q * ATTN_D; ++i) {
        double e = std::fabs((double)O_pruned[i] - (double)O_ref[i]);
        if (e > max_err) max_err = e;
    }
    double total_pairs = (double)ATTN_Q * (double)n_blocks;
    double pruned_pct = 100.0 * (1.0 - (double)(*kept_blocks) / total_pairs);
    std::printf("[A] B2 PHOTON-TROPICAL-FLASHATTN T=%d D=%d blk=%d | dense=%.3f ms pruned=%.3f ms (%.2fx) | pruned=%.2f%% | L_inf=%.3e\n",
                T, ATTN_D, ATTN_BLK, (double)ms_ref, (double)ms_pruned,
                (ms_pruned > 0.0f) ? (double)ms_ref / (double)ms_pruned : 0.0,
                pruned_pct, max_err);

    CUDA_CHECK(cudaFree(Q));
    CUDA_CHECK(cudaFree(Q_norm));
    CUDA_CHECK(cudaFree(K));
    CUDA_CHECK(cudaFree(V));
    CUDA_CHECK(cudaFree(K_cent));
    CUDA_CHECK(cudaFree(K_rad));
    CUDA_CHECK(cudaFree(O_ref));
    CUDA_CHECK(cudaFree(O_pruned));
    CUDA_CHECK(cudaFree(kept_blocks));

    if (pruned_pct <= 95.0 || max_err >= 1.0e-4) {
        std::fprintf(stderr, "FAIL [A]: T=%d pruned=%.2f%% (want >95%%) L_inf=%.3e (want <1e-4)\n",
                     T, pruned_pct, max_err);
        return 1;
    }
    return 0;
}

// ============================================================================
// KERNEL B: TERNLOG-NET (PTX lop3.b32 0xE8 / 0x96 / 0x6E + C fallback)
// ============================================================================
__host__ __device__ static inline uint32_t lop3_e8(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & b) | (a & c) | (b & c);
#endif
}

__host__ __device__ static inline uint32_t lop3_96(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a ^ b ^ c;
#endif
}

__host__ __device__ static inline uint32_t lop3_6e(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6E;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (b ^ c) | ((~a) & b);
#endif
}

__host__ __device__ static inline uint32_t ternlog_word_chain(uint32_t a, uint32_t b, uint32_t c, int rounds) {
    for (int r = 0; r < rounds; ++r) {
        uint32_t x = lop3_e8(a, b, c);
        uint32_t y = lop3_96(b, c, x);
        uint32_t z = lop3_6e(c, x, y);
        a = x ^ 0x9e3779b9U;
        b = y;
        c = z;
    }
    return a ^ b ^ c;
}

__global__ void ternlog_net_kernel(uint32_t* __restrict__ out, uint64_t n_words, int rounds) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = idx; i < n_words; i += stride) {
        uint32_t a = (uint32_t)(i * 0x27d4eb2dULL + 0x165667b1ULL);
        uint32_t b = (uint32_t)(i * 0x9e3779b1ULL + 0x85ebca77ULL);
        uint32_t c = (uint32_t)(i * 0xc2b2ae3dULL + 0x27d4eb2fULL);
        out[i] = ternlog_word_chain(a, b, c, rounds);
    }
}

static int run_kernel_b_ternlog() {
    const uint64_t N_WORDS = 16777216ULL; // 16M u32 words
    const int ROUNDS = 32;                // 96 lop3 ops/word = 3072 bit-gates/word
    uint32_t* out = nullptr;
    CUDA_CHECK(cudaMallocManaged(&out, (size_t)N_WORDS * sizeof(uint32_t)));

    // Warmup
    ternlog_net_kernel<<<1024, 256>>>(out, N_WORDS, ROUNDS);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    ternlog_net_kernel<<<1024, 256>>>(out, N_WORDS, ROUNDS);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    // Bit-exact CPU parity check on 65,536 strided words
    int mismatches = 0;
    for (uint64_t i = 0; i < N_WORDS; i += 256ULL) {
        uint32_t a = (uint32_t)(i * 0x27d4eb2dULL + 0x165667b1ULL);
        uint32_t b = (uint32_t)(i * 0x9e3779b1ULL + 0x85ebca77ULL);
        uint32_t c = (uint32_t)(i * 0xc2b2ae3dULL + 0x27d4eb2fULL);
        uint32_t ref = ternlog_word_chain(a, b, c, ROUNDS);
        if (out[i] != ref) mismatches += 1;
    }

    double total_gates = (double)N_WORDS * (double)ROUNDS * 3.0 * 32.0; // 3 lop3/round * 32 bits
    double tera_gates_s = (total_gates / 1.0e12) / ((double)ms / 1.0e3);
    std::printf("[B] TERNLOG-NET PTX lop3.b32 (0xE8/0x96/0x6E) | N=%llu words x %d rds | %.3f ms | %.2f TGates/s | mismatches=%d\n",
                (unsigned long long)N_WORDS, ROUNDS, (double)ms, tera_gates_s, mismatches);

    CUDA_CHECK(cudaFree(out));
    if (mismatches != 0) {
        std::fprintf(stderr, "FAIL [B]: %d CPU/GPU parity mismatches!\n", mismatches);
        return 1;
    }
    return 0;
}

// ============================================================================
// KERNEL C: B6 XENO-PROOF-GPU
// 1) Deterministic fixed-tree-reduction GEMV (batch=1 bit-exact == batch=64)
// 2) Portable Freivalds verification in F_{2^61 - 1} (no __uint128_t)
// ============================================================================
static constexpr uint64_t MOD61 = (1ULL << 61) - 1ULL;

__host__ __device__ static inline uint64_t addmod61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= MOD61) ? (s - MOD61) : s;
}

// Portable exact (a * b) mod (2^61 - 1) using 30/31-bit split (zero __uint128_t).
__host__ __device__ static inline uint64_t mulmod61(uint64_t a, uint64_t b) {
    uint64_t a_lo = a & ((1ULL << 30) - 1ULL);
    uint64_t a_hi = a >> 30; // <= 2^31 - 1
    uint64_t b_lo = b & ((1ULL << 30) - 1ULL);
    uint64_t b_hi = b >> 30; // <= 2^31 - 1

    uint64_t p0 = a_lo * b_lo; // < 2^60
    uint64_t p1 = a_lo * b_hi + a_hi * b_lo; // < 2^62
    uint64_t p2 = a_hi * b_hi; // < 2^62

    // Reduce p0 mod p
    uint64_t res = (p0 & MOD61) + (p0 >> 61);
    if (res >= MOD61) res -= MOD61;

    // p1 * 2^30 mod (2^61 - 1): split p1 at bit 31
    uint64_t m1 = ((p1 & ((1ULL << 31) - 1ULL)) << 30) + (p1 >> 31);
    m1 = (m1 & MOD61) + (m1 >> 61);
    if (m1 >= MOD61) m1 -= MOD61;
    res = addmod61(res, m1);

    // p2 * 2^60 mod (2^61 - 1): 2^60 * (2*h + l) = 2^61*h + 2^60*l == h + 2^60*l
    uint64_t m2 = ((p2 & 1ULL) << 60) + (p2 >> 1);
    m2 = (m2 & MOD61) + (m2 >> 61);
    if (m2 >= MOD61) m2 -= MOD61;
    res = addmod61(res, m2);
    return res;
}

__global__ void det_tree_gemv_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int K
) {
    // Fixed layout: blockIdx.x = row, blockIdx.y = batch item
    // Every batch item executes identical reduction order => bit-exact!
    int row = blockIdx.x;
    int bi = blockIdx.y;
    int tid = threadIdx.x; // blockDim.x = 256
    if (row >= M) return;

    const float* w_row = W + (size_t)row * (size_t)K;
    const float* x_vec = X + (size_t)bi * (size_t)K;

    __shared__ float s_buf[256];
    // Fixed 4-element chunk per thread for K=1024 -> exact identical FP32 tree
    float local_sum = 0.0f;
    for (int col = tid; col < K; col += 256) {
        local_sum = fmaf(w_row[col], x_vec[col], local_sum);
    }
    s_buf[tid] = local_sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        Y[(size_t)bi * (size_t)M + (size_t)row] = s_buf[0];
    }
}

__global__ void freivalds_f61_dot_kernel(
    const uint64_t* __restrict__ W_q,
    const uint64_t* __restrict__ x_q,
    const uint64_t* __restrict__ y_q,
    const uint64_t* __restrict__ r_q,
    uint64_t* __restrict__ lhs_out,
    uint64_t* __restrict__ rhs_out,
    int M,
    int K
) {
    // Single block deterministic tree reduction for r^T (W x) vs r^T y mod (2^61-1)
    int tid = threadIdx.x;
    __shared__ uint64_t s_lhs[256];
    __shared__ uint64_t s_rhs[256];

    uint64_t acc_r_w = 0ULL;
    for (int col = tid; col < K; col += 256) {
        uint64_t rt_w_col = 0ULL;
        for (int row = 0; row < M; ++row) {
            rt_w_col = addmod61(rt_w_col, mulmod61(r_q[row], W_q[(size_t)row * (size_t)K + (size_t)col]));
        }
        acc_r_w = addmod61(acc_r_w, mulmod61(rt_w_col, x_q[col]));
    }
    uint64_t acc_r_y = 0ULL;
    for (int row = tid; row < M; row += 256) {
        acc_r_y = addmod61(acc_r_y, mulmod61(r_q[row], y_q[row]));
    }
    s_lhs[tid] = acc_r_w;
    s_rhs[tid] = acc_r_y;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_lhs[tid] = addmod61(s_lhs[tid], s_lhs[tid + s]);
            s_rhs[tid] = addmod61(s_rhs[tid], s_rhs[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        *lhs_out = s_lhs[0];
        *rhs_out = s_rhs[0];
    }
}

static int run_kernel_c_xeno_proof() {
    const int M = 1024;
    const int K = 1024;
    const int BATCH = 64;
    const int TARGET_SLOT = 37;

    float *W = nullptr, *X_b64 = nullptr, *Y_b1 = nullptr, *Y_b64 = nullptr;
    CUDA_CHECK(cudaMallocManaged(&W, (size_t)M * (size_t)K * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&X_b64, (size_t)BATCH * (size_t)K * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&Y_b1, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&Y_b64, (size_t)BATCH * (size_t)M * sizeof(float)));

    for (size_t i = 0; i < (size_t)M * (size_t)K; ++i) {
        W[i] = u01_from_u64(splitmix64(i + 123ULL)) * 2.0f - 1.0f;
    }
    for (int bi = 0; bi < BATCH; ++bi) {
        for (int c = 0; c < K; ++c) {
            X_b64[(size_t)bi * (size_t)K + (size_t)c] =
                u01_from_u64(splitmix64((uint64_t)(bi * 4099 + c) + 555ULL)) * 2.0f - 1.0f;
        }
    }

    dim3 grid1((unsigned)M, 1U);
    dim3 grid64((unsigned)M, (unsigned)BATCH);
    det_tree_gemv_kernel<<<grid1, 256>>>(W, X_b64 + (size_t)TARGET_SLOT * (size_t)K, Y_b1, M, K);
    det_tree_gemv_kernel<<<grid64, 256>>>(W, X_b64, Y_b64, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    int det_diffs = 0;
    const float* y_slot = Y_b64 + (size_t)TARGET_SLOT * (size_t)M;
    for (int r = 0; r < M; ++r) {
        uint32_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &Y_b1[r], 4);
        std::memcpy(&b_bits, &y_slot[r], 4);
        if (a_bits != b_bits) det_diffs += 1;
    }

    // Freivalds F_{2^61 - 1} exact check on 256x256 integer-quantized submatrix
    const int FM = 256, FK = 256;
    uint64_t *Wq = nullptr, *xq = nullptr, *yq = nullptr, *rq = nullptr, *lhs = nullptr, *rhs = nullptr;
    CUDA_CHECK(cudaMallocManaged(&Wq, (size_t)FM * (size_t)FK * sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&xq, (size_t)FK * sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&yq, (size_t)FM * sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&rq, (size_t)FM * sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&lhs, sizeof(uint64_t)));
    CUDA_CHECK(cudaMallocManaged(&rhs, sizeof(uint64_t)));

    for (int c = 0; c < FK; ++c) xq[c] = splitmix64((uint64_t)c + 7001ULL) % 100003ULL;
    for (int r = 0; r < FM; ++r) {
        rq[r] = splitmix64((uint64_t)r + 9001ULL) % MOD61;
        uint64_t acc = 0ULL;
        for (int c = 0; c < FK; ++c) {
            uint64_t wv = splitmix64((uint64_t)(r * FK + c) + 8001ULL) % 100003ULL;
            Wq[(size_t)r * (size_t)FK + (size_t)c] = wv;
            acc = addmod61(acc, mulmod61(wv, xq[c]));
        }
        yq[r] = acc;
    }

    freivalds_f61_dot_kernel<<<1, 256>>>(Wq, xq, yq, rq, lhs, rhs, FM, FK);
    CUDA_CHECK(cudaDeviceSynchronize());
    int honest_ok = (*lhs == *rhs) ? 1 : 0;

    // 1-bit tamper test
    yq[137] ^= 1ULL;
    freivalds_f61_dot_kernel<<<1, 256>>>(Wq, xq, yq, rq, lhs, rhs, FM, FK);
    CUDA_CHECK(cudaDeviceSynchronize());
    int tamper_rejected = (*lhs != *rhs) ? 1 : 0;

    std::printf("[C] B6 XENO-PROOF-GPU | det_tree_gemv b1==b64 bit_diffs=%d | Freivalds F_{2^61-1}: honest=%s tamper_1bit=%s\n",
                det_diffs, honest_ok ? "PASS" : "FAIL", tamper_rejected ? "REJECTED" : "MISSED");

    CUDA_CHECK(cudaFree(W));
    CUDA_CHECK(cudaFree(X_b64));
    CUDA_CHECK(cudaFree(Y_b1));
    CUDA_CHECK(cudaFree(Y_b64));
    CUDA_CHECK(cudaFree(Wq));
    CUDA_CHECK(cudaFree(xq));
    CUDA_CHECK(cudaFree(yq));
    CUDA_CHECK(cudaFree(rq));
    CUDA_CHECK(cudaFree(lhs));
    CUDA_CHECK(cudaFree(rhs));

    if (det_diffs != 0 || !honest_ok || !tamper_rejected) {
        std::fprintf(stderr, "FAIL [C]: det_diffs=%d honest=%d tamper=%d\n",
                     det_diffs, honest_ok, tamper_rejected);
        return 1;
    }
    return 0;
}

// ============================================================================
// KERNEL D: NVFP4 + XBT1 Outlier Split (4096x4096 heavy-tailed weights)
// E2M1 4-bit codebook (99.7% bulk) + sparse FP32 outlier channel (0.3%)
// ============================================================================
__device__ __constant__ float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline uint8_t quant_e2m1_host(float v, float scale) {
    static const float pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    if (scale <= 0.0f) return 0U;
    uint8_t sign = (v < 0.0f) ? 8U : 0U;
    float av = std::fabs(v) / scale;
    uint8_t best = 0U;
    float best_d = std::fabs(av - pos[0]);
    for (uint8_t k = 1U; k < 8U; ++k) {
        float d = std::fabs(av - pos[k]);
        if (d < best_d) {
            best_d = d;
            best = k;
        }
    }
    return (uint8_t)(sign | best);
}

__global__ void fp32_gemv_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) return;
    __shared__ float s[256];
    float acc = 0.0f;
    const float* w_row = W + (size_t)row * (size_t)K;
    for (int c = tid; c < K; c += 256) {
        acc = fmaf(w_row[c], x[c], acc);
    }
    s[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s[tid] += s[tid + off];
        __syncthreads();
    }
    if (tid == 0) y[row] = s[0];
}

__global__ void nvfp4_gemv_kernel(
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) return;
    __shared__ float s[256];
    const uint8_t* wp = W_packed + (size_t)row * (size_t)(K >> 1);
    float sc = scales[row];
    float acc = 0.0f;
    for (int cp = tid; cp < (K >> 1); cp += 256) {
        uint8_t byte = wp[cp];
        float w0 = E2M1_LUT[byte & 0x0FU] * sc;
        float w1 = E2M1_LUT[(byte >> 4) & 0x0FU] * sc;
        int col = cp << 1;
        acc = fmaf(w0, x[col], acc);
        acc = fmaf(w1, x[col + 1], acc);
    }
    s[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s[tid] += s[tid + off];
        __syncthreads();
    }
    if (tid == 0) y[row] = s[0];
}

__global__ void xbt1_sparse_add_kernel(
    const int* __restrict__ out_row,
    const int* __restrict__ out_col,
    const float* __restrict__ out_val,
    const float* __restrict__ x,
    float* __restrict__ y,
    int nnz
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;
    atomicAdd(&y[out_row[idx]], out_val[idx] * x[out_col[idx]]);
}

static double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1.0e-30);
}

static int run_kernel_d_nvfp4_xbt1() {
    const int M = 4096;
    const int K = 4096;
    const size_t TOTAL = (size_t)M * (size_t)K;
    const float OUTLIER_THRESH = 2.0f;

    float *W = nullptr, *x = nullptr;
    float *y_ref = nullptr, *y_fp4 = nullptr, *y_split = nullptr;
    uint8_t *W_fp4 = nullptr, *W_bulk = nullptr;
    float *sc_fp4 = nullptr, *sc_bulk = nullptr;

    CUDA_CHECK(cudaMallocManaged(&W, TOTAL * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&x, (size_t)K * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_ref, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_fp4, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_split, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&W_fp4, (TOTAL >> 1) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMallocManaged(&W_bulk, (TOTAL >> 1) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMallocManaged(&sc_fp4, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&sc_bulk, (size_t)M * sizeof(float)));

    for (int c = 0; c < K; ++c) {
        x[c] = u01_from_u64(splitmix64((uint64_t)c + 4242ULL)) * 2.0f - 1.0f;
    }

    // Generate heavy-tailed weights: 99.7% bulk in [-1, 1], 0.3% outliers at +/- [40..100]
    int est_cap = (int)(TOTAL / 100) + 1024;
    int *out_row = nullptr, *out_col = nullptr;
    float* out_val = nullptr;
    CUDA_CHECK(cudaMallocManaged(&out_row, (size_t)est_cap * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&out_col, (size_t)est_cap * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&out_val, (size_t)est_cap * sizeof(float)));
    int nnz = 0;

    for (int r = 0; r < M; ++r) {
        float amax_all = 0.0f;
        float amax_bulk = 0.0f;
        float* w_row = W + (size_t)r * (size_t)K;
        for (int c = 0; c < K; ++c) {
            uint64_t h = splitmix64((uint64_t)r * (uint64_t)K + (uint64_t)c + 1337ULL);
            float w = (u01_from_u64(h) * 2.0f - 1.0f);
            // 0.3% probability outlier (~3 per 1000)
            if ((h % 1000ULL) < 3ULL) {
                float mag = 40.0f + 60.0f * u01_from_u64(splitmix64(h ^ 0x55AAULL));
                w = ((h & 1ULL) != 0ULL) ? mag : -mag;
            }
            w_row[c] = w;
            float aw = std::fabs(w);
            if (aw > amax_all) amax_all = aw;
            if (aw <= OUTLIER_THRESH && aw > amax_bulk) amax_bulk = aw;
        }
        float s_all = amax_all / 6.0f;
        float s_blk = amax_bulk / 6.0f;
        sc_fp4[r] = s_all;
        sc_bulk[r] = s_blk;

        uint8_t* p_all = W_fp4 + (size_t)r * (size_t)(K >> 1);
        uint8_t* p_blk = W_bulk + (size_t)r * (size_t)(K >> 1);
        for (int cp = 0; cp < (K >> 1); ++cp) {
            int c0 = cp << 1;
            int c1 = c0 + 1;
            float w0 = w_row[c0];
            float w1 = w_row[c1];
            uint8_t q0_all = quant_e2m1_host(w0, s_all);
            uint8_t q1_all = quant_e2m1_host(w1, s_all);
            p_all[cp] = (uint8_t)(q0_all | (q1_all << 4));

            uint8_t q0_blk = 0U, q1_blk = 0U;
            if (std::fabs(w0) > OUTLIER_THRESH && nnz < est_cap) {
                out_row[nnz] = r;
                out_col[nnz] = c0;
                out_val[nnz] = w0;
                nnz += 1;
            } else {
                q0_blk = quant_e2m1_host(w0, s_blk);
            }
            if (std::fabs(w1) > OUTLIER_THRESH && nnz < est_cap) {
                out_row[nnz] = r;
                out_col[nnz] = c1;
                out_val[nnz] = w1;
                nnz += 1;
            } else {
                q1_blk = quant_e2m1_host(w1, s_blk);
            }
            p_blk[cp] = (uint8_t)(q0_blk | (q1_blk << 4));
        }
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    fp32_gemv_kernel<<<M, 256>>>(W, x, y_ref, M, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    nvfp4_gemv_kernel<<<M, 256>>>(W_fp4, sc_fp4, x, y_fp4, M, K);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_fp4 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_fp4, ev0, ev1));

    CUDA_CHECK(cudaEventRecord(ev0));
    nvfp4_gemv_kernel<<<M, 256>>>(W_bulk, sc_bulk, x, y_split, M, K);
    int sp_grid = (nnz + 255) / 256;
    if (sp_grid > 0) {
        xbt1_sparse_add_kernel<<<sp_grid, 256>>>(out_row, out_col, out_val, x, y_split, nnz);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_split = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_split, ev0, ev1));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    double cos_fp4 = cosine_sim(y_fp4, y_ref, M);
    double cos_split = cosine_sim(y_split, y_ref, M);
    double pct_out = 100.0 * (double)nnz / (double)TOTAL;

    std::printf("[D] NVFP4 + XBT1 Outlier Split %dx%d | outliers=%d (%.3f%%) | pure_FP4=%.3f ms cos=%.6f | split=%.3f ms cos=%.6f\n",
                M, K, nnz, pct_out, (double)ms_fp4, cos_fp4, (double)ms_split, cos_split);

    CUDA_CHECK(cudaFree(W));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y_ref));
    CUDA_CHECK(cudaFree(y_fp4));
    CUDA_CHECK(cudaFree(y_split));
    CUDA_CHECK(cudaFree(W_fp4));
    CUDA_CHECK(cudaFree(W_bulk));
    CUDA_CHECK(cudaFree(sc_fp4));
    CUDA_CHECK(cudaFree(sc_bulk));
    CUDA_CHECK(cudaFree(out_row));
    CUDA_CHECK(cudaFree(out_col));
    CUDA_CHECK(cudaFree(out_val));

    if (cos_split <= 0.995 || cos_split <= cos_fp4) {
        std::fprintf(stderr, "FAIL [D]: cos_split=%.6f (want >0.995 and > cos_fp4=%.6f)\n",
                     cos_split, cos_fp4);
        return 1;
    }
    return 0;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== XIB4 DGX Spark Suite on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    int rc = 0;
    rc |= run_kernel_a_tropical_attn(16384);
    rc |= run_kernel_a_tropical_attn(65536);
    rc |= run_kernel_b_ternlog();
    rc |= run_kernel_c_xeno_proof();
    rc |= run_kernel_d_nvfp4_xbt1();

    if (rc == 0) {
        std::printf("PASS: ALL 4 XIB4 DGX Spark kernels verified.\n");
    } else {
        std::fprintf(stderr, "FAIL: One or more XIB4 DGX Spark kernels failed.\n");
    }
    return rc;
}
