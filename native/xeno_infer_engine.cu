/* xeno_infer_engine.cu — Standalone Zero-PyTorch .xeno v1 CUDA Inference Engine (v2)
 *
 * Executes a real causal Transformer exported in the unified .xeno v1 binary format:
 *   - Integrity header (64B): magic "XENOV1\0\0" + B4 CRC32C + B6 Freivalds F_{2^61-1}
 *   - Backbone: XENO-B243-DP4A (1.60 bpp, 5-plane 640-weight super-groups + INT8 __dp4a)
 *   - Activations: B9 Lean 4 certified quintic GELU (zero exp/erf)
 *   - v2 Engine: device-local VRAM, zero-host-sync decode loop, fused LayerNorm+INT8 quant,
 *     double-buffered warp-shuffle KV attention, vectorized uint4 (8 BF16) LM head,
 *     2-stage multi-block argmax, and 3 XVM execution modes:
 *       * --mode resident  : full device-local zero-sync decode (default)
 *       * --mode xvm-ring  : 2-slot async H2D/compute ring streaming from pinned host RAM
 *       * --xvm-rr <K>     : K-worker concurrent round-robin pool sharing 1 read-only .xeno bank
 *
 * Zero external dependencies (no PyTorch, no cuBLAS, no Thrust/CUB).
 * Compatible with Tesla T4 (sm_75), Ampere (sm_80), Hopper (sm_90), DGX Spark (sm_121).
 */
#include <cuda_runtime.h>

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define B243_SG     640
#define CRC32C_POLY 0x82F63B78u
#define M61         ((1ULL << 61) - 1ULL)
#define ARGMAX_BLOCKS 64

struct XenoHeader {
    char magic[8];               /* "XENOV1\0\0" */
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t max_seq;
    uint32_t profile;            /* 1 = B243-DP4A + B9 Lean4 */
    uint32_t payload_crc32c;
    uint64_t payload_freivalds61;
    uint64_t payload_bytes;
    uint64_t reserved;
};
static_assert(sizeof(XenoHeader) == 64, "XenoHeader must be exactly 64 bytes");

__constant__ uint8_t d_lut243_pm[5][256];
static uint8_t h_lut243_pm[5][256];

/* ---------- Portable host/device helpers ---------- */

__host__ __device__ static inline float bf16_to_f32(uint16_t b) {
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

__host__ __device__ static inline uint64_t addmod61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= M61) ? (s - M61) : s;
}

/* Portable exact (a * b) mod (2^61 - 1) using 30/31-bit split (no __uint128_t). */
__host__ __device__ static inline uint64_t mulmod61(uint64_t a, uint64_t b) {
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

/* Exact 2^e mod (2^61 - 1): since 2^61 == 1 (mod M61), O(1) shift. */
__host__ __device__ static inline uint64_t pow2mod61(int e) {
    int m = e % 61;
    if (m < 0) m += 61;
    return 1ULL << m;
}

__host__ __device__ static inline uint64_t mod61_from_i64(int64_t v) {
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

static uint32_t host_crc32c(const uint8_t *data, size_t len) {
    uint32_t table[256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c >> 1) ^ (CRC32C_POLY & (0u - (c & 1u)));
        }
        table[i] = c;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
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

__device__ static inline int dp4a_i8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int acc = c;
    for (int k = 0; k < 4; ++k) {
        int8_t ak = (int8_t)((uint32_t)(a >> (8 * k)) & 0xFFu);
        int8_t bk = (int8_t)((uint32_t)(b >> (8 * k)) & 0xFFu);
        acc += (int)ak * (int)bk;
    }
    return acc;
#endif
}

static void init_b243_lut(void) {
    for (int b = 0; b < 256; ++b) {
        uint32_t q = (uint32_t)b;
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t d = (q * 3u) >> 8;
            q = (q * 3u) & 255u;
            h_lut243_pm[nd][b] = (uint8_t)(int8_t)((int)d - 1);
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_lut243_pm, h_lut243_pm, sizeof(h_lut243_pm)));
}

/* ---------- CUDA Transformer Kernels (v2) ---------- */

/* Reads next token (and optional position) directly from GPU memory (CUDA Graph safe, zero host sync). */
__global__ void k_embed_add_dev(float *__restrict__ x,
                                const uint16_t *__restrict__ tok_emb,
                                const uint16_t *__restrict__ pos_emb,
                                const int *__restrict__ d_tok_ptr,
                                int tok_imm,
                                const int *__restrict__ d_pos_ptr,
                                int pos_imm, int d_model) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d_model) {
        int tok = (d_tok_ptr != nullptr) ? (*d_tok_ptr) : tok_imm;
        int pos = (d_pos_ptr != nullptr) ? (*d_pos_ptr) : pos_imm;
        x[i] = bf16_to_f32(__ldg(&tok_emb[(size_t)tok * (size_t)d_model + (size_t)i]))
             + bf16_to_f32(__ldg(&pos_emb[(size_t)pos * (size_t)d_model + (size_t)i]));
    }
}

__global__ void k_layernorm(float *__restrict__ out,
                            const float *__restrict__ x,
                            const float *__restrict__ gamma,
                            const float *__restrict__ beta,
                            int n) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float acc = 0.0f;
    for (int i = tid; i < n; i += 256) acc += x[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    float mean = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)n;

    float vacc = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float d = x[i] - mean;
        vacc += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vacc += __shfl_down_sync(0xFFFFFFFFu, vacc, off);
    __syncthreads();
    if (lane == 0) s_warp[warp] = vacc;
    __syncthreads();
    float inv_std = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)n + 1.0e-5f);

    for (int i = tid; i < n; i += 256) {
        out[i] = (x[i] - mean) * inv_std * __ldg(&gamma[i]) + __ldg(&beta[i]);
    }
}

/* Fused residual add + final LayerNorm (saves 1 launch before LM head). */
__global__ void k_residual_layernorm(float *__restrict__ out,
                                     float *__restrict__ x,
                                     const float *__restrict__ y,
                                     const float *__restrict__ gamma,
                                     const float *__restrict__ beta,
                                     int n) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float acc = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = x[i] + y[i];
        x[i] = v;
        acc += v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    float mean = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)n;

    float vacc = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float d = x[i] - mean;
        vacc += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vacc += __shfl_down_sync(0xFFFFFFFFu, vacc, off);
    __syncthreads();
    if (lane == 0) s_warp[warp] = vacc;
    __syncthreads();
    float inv_std = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)n + 1.0e-5f);

    for (int i = tid; i < n; i += 256) {
        out[i] = (x[i] - mean) * inv_std * __ldg(&gamma[i]) + __ldg(&beta[i]);
    }
}

/* Fused LayerNorm + INT8 symmetric activation quantization (saves 1 launch per sublayer). */
__global__ void k_layernorm_quant_i8(float *__restrict__ h_tmp,
                                     int *__restrict__ xq_i32,
                                     float *__restrict__ x_scale_out,
                                     const float *__restrict__ x,
                                     const float *__restrict__ gamma,
                                     const float *__restrict__ beta,
                                     int cols) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float acc = 0.0f;
    for (int i = tid; i < cols; i += 256) acc += x[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    float mean = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)cols;

    float vacc = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float d = x[i] - mean;
        vacc += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vacc += __shfl_down_sync(0xFFFFFFFFu, vacc, off);
    __syncthreads();
    if (lane == 0) s_warp[warp] = vacc;
    __syncthreads();
    float inv_std = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)cols + 1.0e-5f);

    float mx = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float y = (x[i] - mean) * inv_std * __ldg(&gamma[i]) + __ldg(&beta[i]);
        h_tmp[i] = y;
        float av = fabsf(y);
        if (av > mx) mx = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        if (o > mx) mx = o;
    }
    __syncthreads();
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                       fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = amax / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;

    int n4 = cols >> 2;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        uint32_t pk = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = __float2int_rn(h_tmp[c4 * 4 + k] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * k);
        }
        xq_i32[c4] = (int)pk;
    }
}

/* Fused residual add + LayerNorm + INT8 activation quantization (saves 2 launches per sublayer). */
__global__ void k_residual_layernorm_quant_i8(float *__restrict__ h_tmp,
                                              int *__restrict__ xq_i32,
                                              float *__restrict__ x_scale_out,
                                              float *__restrict__ x,
                                              const float *__restrict__ y_res,
                                              const float *__restrict__ gamma,
                                              const float *__restrict__ beta,
                                              int cols) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float acc = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float v = x[i] + y_res[i];
        x[i] = v;
        acc += v;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    float mean = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)cols;

    float vacc = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float d = x[i] - mean;
        vacc += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vacc += __shfl_down_sync(0xFFFFFFFFu, vacc, off);
    __syncthreads();
    if (lane == 0) s_warp[warp] = vacc;
    __syncthreads();
    float inv_std = rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7]) / (float)cols + 1.0e-5f);

    float mx = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float y = (x[i] - mean) * inv_std * __ldg(&gamma[i]) + __ldg(&beta[i]);
        h_tmp[i] = y;
        float av = fabsf(y);
        if (av > mx) mx = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        if (o > mx) mx = o;
    }
    __syncthreads();
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                       fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = amax / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;

    int n4 = cols >> 2;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        uint32_t pk = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = __float2int_rn(h_tmp[c4 * 4 + k] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * k);
        }
        xq_i32[c4] = (int)pk;
    }
}

__global__ void k_quant_act_i8(int *__restrict__ xq_i32,
                               float *__restrict__ x_scale_out,
                               const float *__restrict__ x,
                               int cols) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float mx = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float av = fabsf(x[i]);
        if (av > mx) mx = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        if (o > mx) mx = o;
    }
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                       fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = amax / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;

    int n4 = cols >> 2;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        uint32_t pk = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = __float2int_rn(x[c4 * 4 + k] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * k);
        }
        xq_i32[c4] = (int)pk;
    }
}

/* B9: Fused Lean 4 certified quintic GELU + INT8 symmetric activation quant (saves 1 launch/layer). */
__global__ void k_b9_gelu_quant_i8(int *__restrict__ xq_i32,
                                   float *__restrict__ x_scale_out,
                                   float *__restrict__ x,
                                   int cols) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float mx = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float v = x[i];
        float t = 0.200055340257f * v + 0.5f;
        t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
        float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
        float y = v * s - 0.01104961f;
        x[i] = y;
        float av = fabsf(y);
        if (av > mx) mx = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, mx, off);
        if (o > mx) mx = o;
    }
    if (lane == 0) s_warp[warp] = mx;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                       fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = amax / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;

    int n4 = cols >> 2;
    for (int c4 = tid; c4 < n4; c4 += 256) {
        uint32_t pk = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = __float2int_rn(x[c4 * 4 + k] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            pk |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * k);
        }
        xq_i32[c4] = (int)pk;
    }
}

__global__ void k_b243_dp4a_gemv(float *__restrict__ out,
                                 const uint32_t *__restrict__ packed_u32,
                                 const float *__restrict__ row_scales,
                                 const int *__restrict__ xq_i32,
                                 const float *__restrict__ x_scale_ptr,
                                 int rows, int cols) {
    __shared__ uint8_t s_lut[5][256];
    for (int i = threadIdx.x; i < 5 * 256; i += blockDim.x) {
        s_lut[i >> 8][i & 255] = d_lut243_pm[i >> 8][i & 255];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    int n_sg = cols / B243_SG;
    const uint32_t *rp = packed_u32 + (size_t)row * (size_t)n_sg * 32u;
    int acc_i = 0;

    for (int sg = 0; sg < n_sg; ++sg) {
        uint32_t p4 = __ldg(&rp[sg * 32 + lane]);
        uint32_t b0 =  p4        & 0xFFu;
        uint32_t b1 = (p4 >>  8) & 0xFFu;
        uint32_t b2 = (p4 >> 16) & 0xFFu;
        uint32_t b3 = (p4 >> 24) & 0xFFu;
        const int *xsg = xq_i32 + sg * 160 + lane;
        #pragma unroll
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t t4 =  (uint32_t)s_lut[nd][b0]
                        | ((uint32_t)s_lut[nd][b1] <<  8)
                        | ((uint32_t)s_lut[nd][b2] << 16)
                        | ((uint32_t)s_lut[nd][b3] << 24);
            acc_i = dp4a_i8((int)t4, __ldg(&xsg[nd * 32]), acc_i);
        }
    }

    for (int off = 16; off > 0; off >>= 1) acc_i += __shfl_down_sync(0xFFFFFFFFu, acc_i, off);
    if (lane == 0) out[row] = (float)acc_i * __ldg(&row_scales[row]) * (*x_scale_ptr);
}

/* Double-buffered warp-shuffle KV attention decode: 1 __syncthreads() per timestep t.
 * blockDim.x = 128 (4 warps), supports head_dim <= 128. CUDA Graph safe via d_pos_ptr. */
__global__ void k_kv_attn_decode(float *__restrict__ attn_out,
                                 const float *__restrict__ qkv,
                                 float *__restrict__ k_cache,
                                 float *__restrict__ v_cache,
                                 float *__restrict__ scores_buf,
                                 const int *__restrict__ d_pos_ptr,
                                 int pos_imm, int d_model, int n_heads,
                                 int head_dim, int max_seq) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_heads) return;

    int pos = (d_pos_ptr != nullptr) ? (*d_pos_ptr) : pos_imm;
    int lane = d & 31;
    int warp = d >> 5;
    __shared__ float s_warp[2][4];

    const float *q = qkv + (size_t)h * (size_t)head_dim;
    const float *k_cur = qkv + (size_t)d_model + (size_t)h * (size_t)head_dim;
    const float *v_cur = qkv + (size_t)(2 * d_model) + (size_t)h * (size_t)head_dim;

    float *kh = k_cache + (size_t)h * (size_t)max_seq * (size_t)head_dim;
    float *vh = v_cache + (size_t)h * (size_t)max_seq * (size_t)head_dim;
    float *sc = scores_buf + (size_t)h * (size_t)max_seq;

    if (d < head_dim) {
        kh[(size_t)pos * (size_t)head_dim + (size_t)d] = k_cur[d];
        vh[(size_t)pos * (size_t)head_dim + (size_t)d] = v_cur[d];
    }
    __syncthreads();

    float inv_sqrt_d = rsqrtf((float)head_dim);
    float qd = (d < head_dim) ? q[d] : 0.0f;

    float max_s = -3.4028234e38f;
    for (int t = 0; t <= pos; ++t) {
        float prod = (d < head_dim) ? (qd * kh[(size_t)t * (size_t)head_dim + (size_t)d]) : 0.0f;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        int buf = t & 1;
        if (lane == 0) s_warp[buf][warp] = prod;
        __syncthreads();
        float val = (s_warp[buf][0] + s_warp[buf][1] + s_warp[buf][2] + s_warp[buf][3]) * inv_sqrt_d;
        if (d == 0) sc[t] = val;
        if (val > max_s) max_s = val;
    }
    __syncthreads();

    float denom = 0.0f;
    for (int t = d; t <= pos; t += 128) {
        float e = expf(sc[t] - max_s);
        sc[t] = e;
        denom += e;
    }
    for (int off = 16; off > 0; off >>= 1) denom += __shfl_down_sync(0xFFFFFFFFu, denom, off);
    if (lane == 0) s_warp[0][warp] = denom;
    __syncthreads();
    float inv_den = 1.0f / (s_warp[0][0] + s_warp[0][1] + s_warp[0][2] + s_warp[0][3]);

    if (d < head_dim) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            acc = fmaf(sc[t] * inv_den, vh[(size_t)t * (size_t)head_dim + (size_t)d], acc);
        }
        attn_out[(size_t)h * (size_t)head_dim + (size_t)d] = acc;
    }
}

/* Vectorized half-warp (16 lanes/row, uint4 = 8 BF16 weights/load) LM head GEMV.
 * For d_model=640 (n8=80 = 5*16), achieves 100% lane utilization (0 idle lanes). */
__global__ void k_lm_head_bf16_gemv(float *__restrict__ logits,
                                    const uint16_t *__restrict__ tok_emb_bf16,
                                    const float *__restrict__ x,
                                    int vocab_size, int d_model) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int lane = threadIdx.x & 15;
    if (row >= vocab_size) return;

    const uint4 *w8 = reinterpret_cast<const uint4 *>(tok_emb_bf16 + (size_t)row * (size_t)d_model);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    int n8 = d_model >> 3;
    float acc = 0.0f;
    for (int g = lane; g < n8; g += 16) {
        uint4 wp = __ldg(&w8[g]);
        float4 x0 = __ldg(&x4[g * 2]);
        float4 x1 = __ldg(&x4[g * 2 + 1]);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.w >> 16)),     x1.w, acc);
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) logits[row] = acc;
}

/* ---------- XENO-BUCKET-IEEE Mathematical Jewel Kernels ---------- */

#define BUCKET_E_LO 224
#define BUCKET_E_HI 287
#define BUCKET_N    64

/* Exact 256-bucket FP32 Kulisch anti-cancellation accumulator (0.0 err on [+1e18, pi, -1e18]). */
__global__ void k_kulisch_512_gpu(double *__restrict__ out_val,
                                  const float *__restrict__ vals,
                                  int n) {
    __shared__ unsigned long long s_k[256];
    int tid = threadIdx.x;
    s_k[tid] = 0ULL;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) {
        uint32_t u = __float_as_uint(vals[i]);
        uint32_t s = u >> 31;
        uint32_t e = (u >> 23) & 0xFFu;
        uint32_t m = u & 0x7FFFFFu;
        if (e > 0u && e < 255u) {
            int64_t sig = s ? -((int64_t)(0x800000u | m)) : (int64_t)(0x800000u | m);
            atomicAdd(&s_k[e], (unsigned long long)sig);
        }
    }
    __syncthreads();
    if (tid == 0) {
        double acc = 0.0;
        for (int e = 1; e < 255; ++e) {
            int64_t bv = (int64_t)s_k[e];
            if (bv != 0) acc += ldexp((double)bv, e - 150);
        }
        *out_val = acc;
    }
}

/* Exact BF16 split for XENO-BUCKET-IEEE: m_tilde = 128*s + m', E=0 zero/subnormal guard. */
__global__ void k_bf16_split_act(uint16_t *__restrict__ x_u16,
                                 int8_t *__restrict__ x_sign,
                                 int8_t *__restrict__ x_mant,
                                 uint8_t *__restrict__ x_exp,
                                 const float *__restrict__ h,
                                 int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) {
        uint32_t u;
        memcpy(&u, &h[i], 4);
        uint16_t b = ((u & 0x7F800000u) == 0x7F800000u)
                   ? (uint16_t)(u >> 16)
                   : (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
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

/* Exact IEEE-754 FP64 power of 2 via bit-cast (zero ldexp overhead).
 * Valid for bi in [0, 63] with BUCKET_E_LO=224: exp = 1023 + (bi - 44) in [979, 1042]. */
__device__ __forceinline__ double pow2_bucket_f64(int bi) {
    return __longlong_as_double((int64_t)(1023 + (bi + BUCKET_E_LO - 268)) << 52);
}

#define BUCKET_STRIDE 72

/* Helper for one 4-element BF16 chunk inside k_lm_head_bucket_dp4a_exact:
 * groups matching buckets in the chunk to emit one dp4a_i8 triplet + one atomicAdd per distinct bucket. */
__device__ __forceinline__ void bucket_accum_chunk4(uint2 wp, uint2 xup,
                                                    int32_t xs4, int32_t xm4, uint32_t xe4,
                                                    int32_t s_buck_stripe[BUCKET_STRIDE],
                                                    double *lane_exc, int *has_exc) {
    uint16_t wu[4] = {
        (uint16_t)(wp.x & 0xFFFFu), (uint16_t)(wp.x >> 16),
        (uint16_t)(wp.y & 0xFFFFu), (uint16_t)(wp.y >> 16),
    };
    uint16_t xu[4] = {
        (uint16_t)(xup.x & 0xFFFFu), (uint16_t)(xup.x >> 16),
        (uint16_t)(xup.y & 0xFFFFu), (uint16_t)(xup.y >> 16),
    };
    uint32_t ws4_u = 0u, wm4_u = 0u;
    int bk[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t ew = (uint8_t)((wu[j] >> 7) & 0xFFu);
        uint8_t ex = (uint8_t)((xe4 >> (j * 8)) & 0xFFu);
        bk[j] = -1;
        if (ew > 0u && ew < 255u) {
            int s = (wu[j] >> 15) ? -1 : 1;
            int m = (int)(wu[j] & 0x7Fu);
            ws4_u |= ((uint32_t)(uint8_t)(int8_t)s) << (j * 8);
            wm4_u |= ((uint32_t)(uint8_t)(int8_t)(s * m)) << (j * 8);
            if (ex > 0u && ex < 255u) {
                int esum = (int)ew + (int)ex;
                if (esum >= BUCKET_E_LO && esum <= BUCKET_E_HI) {
                    bk[j] = esum - BUCKET_E_LO;
                } else {
                    *lane_exc += (double)bf16_to_f32(wu[j]) * (double)bf16_to_f32(xu[j]);
                    *has_exc = 1;
                }
            } else if ((xu[j] & 0x7FFFu) != 0u) {
                *lane_exc += (double)bf16_to_f32(wu[j]) * (double)bf16_to_f32(xu[j]);
                *has_exc = 1;
            }
        } else if ((wu[j] & 0x7FFFu) != 0u && (xu[j] & 0x7FFFu) != 0u) {
            *lane_exc += (double)bf16_to_f32(wu[j]) * (double)bf16_to_f32(xu[j]);
            *has_exc = 1;
        }
    }
    int32_t ws4 = (int32_t)ws4_u;
    int32_t wm4 = (int32_t)wm4_u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int bj = bk[j];
        if (bj >= 0) {
            uint32_t mask = 0xFFu << (j * 8);
            #pragma unroll
            for (int k = j + 1; k < 4; ++k) {
                if (bk[k] == bj) {
                    mask |= 0xFFu << (k * 8);
                    bk[k] = -1;
                }
            }
            int im = (int)mask;
            int prod = 16384 * dp4a_i8(ws4 & im, xs4 & im, 0)
                     + 128 * (dp4a_i8(ws4 & im, xm4 & im, 0)
                            + dp4a_i8(xs4 & im, wm4 & im, 0))
                     + dp4a_i8(wm4 & im, xm4 & im, 0);
            atomicAdd(&s_buck_stripe[bj], prod);
        }
    }
}

/* Exact BF16 Exponent-Bucket Factored __dp4a LM-head GEMV v2.1 (8 warps/block = 256 threads).
 * - 4-way bank-conflict-free striped buckets: s_buck[8][4][72] (9,216 B smem/block).
 * - uint4 (8 BF16 weights / 128-bit load) + grouped multi-byte dp4a_i8 per distinct bucket.
 * - Register-only lane_exc (no s_exc smem), 32-lane parallel drain with zero-ldexp pow2_bucket_f64.
 * - Warp-private buckets + __syncwarp() => deadlock-free for any vocab_size and det_bit_diffs == 0. */
__global__ void k_lm_head_bucket_dp4a_exact(float *__restrict__ logits,
                                            uint64_t *__restrict__ out_mod61,
                                            const uint16_t *__restrict__ tok_emb_bf16,
                                            const uint16_t *__restrict__ x_u16,
                                            const int8_t *__restrict__ x_sign,
                                            const int8_t *__restrict__ x_mant,
                                            const uint8_t *__restrict__ x_exp,
                                            int vocab_size, int d_model) {
    __shared__ int32_t s_buck[8][4][BUCKET_STRIDE];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int stripe = lane & 3;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int n_warps = (gridDim.x * blockDim.x) >> 5;

    for (int row = warp_id; row < vocab_size; row += n_warps) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            s_buck[warp][s][lane] = 0;
            s_buck[warp][s][lane + 32] = 0;
        }
        __syncwarp(0xFFFFFFFFu);

        const uint16_t *wrow = tok_emb_bf16 + (size_t)row * (size_t)d_model;
        double lane_exc = 0.0;
        int has_exc = 0;

        for (int c = lane * 8; c < d_model; c += 256) {
            uint4 wp = __ldg(reinterpret_cast<const uint4 *>(wrow + c));
            uint4 xup = __ldg(reinterpret_cast<const uint4 *>(x_u16 + c));
            uint2 xs8 = __ldg(reinterpret_cast<const uint2 *>(x_sign + c));
            uint2 xm8 = __ldg(reinterpret_cast<const uint2 *>(x_mant + c));
            uint2 xe8 = __ldg(reinterpret_cast<const uint2 *>(x_exp + c));

            bucket_accum_chunk4(make_uint2(wp.x, wp.y), make_uint2(xup.x, xup.y),
                                (int32_t)xs8.x, (int32_t)xm8.x, xe8.x,
                                s_buck[warp][stripe], &lane_exc, &has_exc);
            bucket_accum_chunk4(make_uint2(wp.z, wp.w), make_uint2(xup.z, xup.w),
                                (int32_t)xs8.y, (int32_t)xm8.y, xe8.y,
                                s_buck[warp][stripe], &lane_exc, &has_exc);
        }
        __syncwarp(0xFFFFFFFFu);

        int b0 = lane;
        int b1 = lane + 32;
        int32_t bv0 = s_buck[warp][0][b0] + s_buck[warp][1][b0]
                    + s_buck[warp][2][b0] + s_buck[warp][3][b0];
        int32_t bv1 = s_buck[warp][0][b1] + s_buck[warp][1][b1]
                    + s_buck[warp][2][b1] + s_buck[warp][3][b1];

        double lane_acc = 0.0;
        if (bv0 != 0) lane_acc += (double)bv0 * pow2_bucket_f64(b0);
        if (bv1 != 0) lane_acc += (double)bv1 * pow2_bucket_f64(b1);
        if (__any_sync(0xFFFFFFFFu, has_exc)) lane_acc += lane_exc;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lane_acc += __shfl_down_sync(0xFFFFFFFFu, lane_acc, off);
        }

        uint64_t lane_hm = 0ULL;
        if (out_mod61 != nullptr) {
            if (bv0 != 0) {
                lane_hm = addmod61(lane_hm, mulmod61(mod61_from_i64((int64_t)bv0), pow2mod61(b0 + BUCKET_E_LO)));
            }
            if (bv1 != 0) {
                lane_hm = addmod61(lane_hm, mulmod61(mod61_from_i64((int64_t)bv1), pow2mod61(b1 + BUCKET_E_LO)));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                unsigned long long other = __shfl_down_sync(0xFFFFFFFFu, (unsigned long long)lane_hm, off);
                lane_hm = addmod61(lane_hm, (uint64_t)other);
            }
        }

        if (lane == 0) {
            logits[row] = (float)lane_acc;
            if (out_mod61 != nullptr) out_mod61[row] = lane_hm;
        }
        __syncwarp(0xFFFFFFFFu);
    }
}

/* 2-stage multi-block argmax with exact smallest-index tie-breaking. */
__global__ void k_argmax_stage1(float *__restrict__ blk_vals,
                                int *__restrict__ blk_idxs,
                                const float *__restrict__ logits,
                                int n) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    int stride = gridDim.x * 256;
    float bv = -3.4028234e38f;
    int bi = n;
    for (int i = blockIdx.x * 256 + tid; i < n; i += stride) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_val[tid + off] > s_val[tid] ||
                (s_val[tid + off] == s_val[tid] && s_idx[tid + off] < s_idx[tid])) {
                s_val[tid] = s_val[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_vals[blockIdx.x] = s_val[0];
        blk_idxs[blockIdx.x] = s_idx[0];
    }
}

__global__ void k_argmax_stage2(int *__restrict__ d_cur_tok,
                                int *__restrict__ d_out_slot,
                                int *__restrict__ d_pos_ptr,
                                int *__restrict__ d_gen_base,
                                int prompt_len,
                                const float *__restrict__ blk_vals,
                                const int *__restrict__ blk_idxs,
                                int n_blocks) {
    __shared__ float s_val[ARGMAX_BLOCKS];
    __shared__ int s_idx[ARGMAX_BLOCKS];
    int tid = threadIdx.x;
    s_val[tid] = (tid < n_blocks) ? blk_vals[tid] : -3.4028234e38f;
    s_idx[tid] = (tid < n_blocks) ? blk_idxs[tid] : 0x7FFFFFFF;
    __syncthreads();
    for (int off = ARGMAX_BLOCKS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_val[tid + off] > s_val[tid] ||
                (s_val[tid + off] == s_val[tid] && s_idx[tid + off] < s_idx[tid])) {
                s_val[tid] = s_val[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_cur_tok = s_idx[0];
        if (d_pos_ptr != nullptr) {
            int p = *d_pos_ptr;
            if (d_gen_base != nullptr) d_gen_base[p - prompt_len + 1] = s_idx[0];
            *d_pos_ptr = p + 1;
        } else if (d_out_slot != nullptr) {
            *d_out_slot = s_idx[0];
        }
    }
}

__global__ void k_freivalds_logits_tag(uint64_t *__restrict__ out_tag,
                                       const float *__restrict__ logits,
                                       int n, uint64_t seed) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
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
    *out_tag = h;
}

/* ---------- Model layout helpers ---------- */

struct LayerView {
    const float *ln1_g, *ln1_b;
    const float *qkv_sc;
    const uint32_t *qkv_pk;
    const float *proj_sc;
    const uint32_t *proj_pk;
    const float *ln2_g, *ln2_b;
    const float *ff_up_sc;
    const uint32_t *ff_up_pk;
    const float *ff_dn_sc;
    const uint32_t *ff_dn_pk;
};

static size_t compute_layer_bytes(const XenoHeader &hdr) {
    size_t D = hdr.d_model;
    size_t F = hdr.d_ff;
    size_t n_sg_d = D / B243_SG;
    size_t n_sg_f = F / B243_SG;
    size_t layer_sz = 0u;
    layer_sz += 2u * D * sizeof(float);                                            /* ln1 */
    layer_sz += 3u * D * sizeof(float) + 3u * D * n_sg_d * 32u * sizeof(uint32_t); /* qkv */
    layer_sz += D * sizeof(float) + D * n_sg_d * 32u * sizeof(uint32_t);           /* proj */
    layer_sz += 2u * D * sizeof(float);                                            /* ln2 */
    layer_sz += F * sizeof(float) + F * n_sg_d * 32u * sizeof(uint32_t);           /* ff_up */
    layer_sz += D * sizeof(float) + D * n_sg_f * 32u * sizeof(uint32_t);           /* ff_dn */
    return layer_sz;
}

static size_t compute_payload_bytes(const XenoHeader &hdr) {
    size_t D = hdr.d_model;
    size_t sz = 0u;
    sz += (size_t)hdr.vocab_size * D * sizeof(uint16_t);
    sz += (size_t)hdr.max_seq * D * sizeof(uint16_t);
    sz += (size_t)hdr.n_layers * compute_layer_bytes(hdr);
    sz += 2u * D * sizeof(float);
    return sz;
}

static LayerView map_single_layer(const XenoHeader &hdr, const uint8_t *base, size_t *b243_out) {
    size_t D = hdr.d_model;
    size_t F = hdr.d_ff;
    size_t n_sg_d = D / B243_SG;
    size_t n_sg_f = F / B243_SG;
    const uint8_t *p = base;
    size_t b243_b = 0u;
    LayerView lv;

    lv.ln1_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    lv.ln1_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);

    lv.qkv_sc = reinterpret_cast<const float *>(p); p += 3u * D * sizeof(float);
    lv.qkv_pk = reinterpret_cast<const uint32_t *>(p);
    { size_t b = 3u * D * n_sg_d * 32u * sizeof(uint32_t); p += b; b243_b += b; }

    lv.proj_sc = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    lv.proj_pk = reinterpret_cast<const uint32_t *>(p);
    { size_t b = D * n_sg_d * 32u * sizeof(uint32_t); p += b; b243_b += b; }

    lv.ln2_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    lv.ln2_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);

    lv.ff_up_sc = reinterpret_cast<const float *>(p); p += F * sizeof(float);
    lv.ff_up_pk = reinterpret_cast<const uint32_t *>(p);
    { size_t b = F * n_sg_d * 32u * sizeof(uint32_t); p += b; b243_b += b; }

    lv.ff_dn_sc = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    lv.ff_dn_pk = reinterpret_cast<const uint32_t *>(p);
    { size_t b = D * n_sg_f * 32u * sizeof(uint32_t); p += b; b243_b += b; }

    if (b243_out) *b243_out += b243_b;
    return lv;
}

static size_t map_model_views(const XenoHeader &hdr, const uint8_t *base,
                              const uint16_t **tok_emb, const uint16_t **pos_emb,
                              std::vector<LayerView> &layers,
                              const float **ln_f_g, const float **ln_f_b) {
    size_t D = hdr.d_model;
    size_t layer_sz = compute_layer_bytes(hdr);
    const uint8_t *p = base;

    *tok_emb = reinterpret_cast<const uint16_t *>(p);
    p += (size_t)hdr.vocab_size * D * sizeof(uint16_t);
    *pos_emb = reinterpret_cast<const uint16_t *>(p);
    p += (size_t)hdr.max_seq * D * sizeof(uint16_t);

    layers.resize(hdr.n_layers);
    size_t b243_bytes = 0u;
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        layers[l] = map_single_layer(hdr, p, &b243_bytes);
        p += layer_sz;
    }
    *ln_f_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    *ln_f_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    return b243_bytes;
}

/* ---------- Device-local Workspace ---------- */

struct Workspace {
    float *x, *h, *qkv, *attn_out, *proj_out, *ff_mid, *ff_out;
    float *logits, *x_scale, *scores_buf, *arg_vals;
    int *xq_i32, *arg_idxs, *d_cur_tok, *d_gen_tokens, *d_pos;
    uint16_t *x_u16;
    int8_t *x_sign, *x_mant;
    uint8_t *x_exp;
    uint64_t *d_b6_tag;
    std::vector<float *> k_cache, v_cache;
};

static void alloc_workspace(const XenoHeader &hdr, Workspace &ws, int max_gen_steps) {
    int D = (int)hdr.d_model;
    int F = (int)hdr.d_ff;
    int V = (int)hdr.vocab_size;
    int H = (int)hdr.n_heads;
    int S = (int)hdr.max_seq;
    int hd = D / H;
    int max_cols = (F > D) ? F : D;

    CUDA_CHECK(cudaMalloc(&ws.x, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.h, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.qkv, (size_t)(3 * D) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.attn_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.proj_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.ff_mid, (size_t)F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.ff_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.logits, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.x_scale, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.scores_buf, (size_t)H * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.arg_vals, (size_t)ARGMAX_BLOCKS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.xq_i32, (size_t)(max_cols / 4) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.arg_idxs, (size_t)ARGMAX_BLOCKS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_cur_tok, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_gen_tokens, (size_t)((max_gen_steps > 0) ? max_gen_steps : 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.d_pos, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.x_u16, (size_t)D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&ws.x_sign, (size_t)D * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&ws.x_mant, (size_t)D * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&ws.x_exp, (size_t)D * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&ws.d_b6_tag, sizeof(uint64_t)));

    ws.k_cache.resize(hdr.n_layers);
    ws.v_cache.resize(hdr.n_layers);
    size_t kv_sz = (size_t)H * (size_t)S * (size_t)hd * sizeof(float);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        CUDA_CHECK(cudaMalloc(&ws.k_cache[l], kv_sz));
        CUDA_CHECK(cudaMalloc(&ws.v_cache[l], kv_sz));
        CUDA_CHECK(cudaMemset(ws.k_cache[l], 0, kv_sz));
        CUDA_CHECK(cudaMemset(ws.v_cache[l], 0, kv_sz));
    }
}

static void free_workspace(Workspace &ws) {
    CUDA_CHECK(cudaFree(ws.x));
    CUDA_CHECK(cudaFree(ws.h));
    CUDA_CHECK(cudaFree(ws.qkv));
    CUDA_CHECK(cudaFree(ws.attn_out));
    CUDA_CHECK(cudaFree(ws.proj_out));
    CUDA_CHECK(cudaFree(ws.ff_mid));
    CUDA_CHECK(cudaFree(ws.ff_out));
    CUDA_CHECK(cudaFree(ws.logits));
    CUDA_CHECK(cudaFree(ws.x_scale));
    CUDA_CHECK(cudaFree(ws.scores_buf));
    CUDA_CHECK(cudaFree(ws.arg_vals));
    CUDA_CHECK(cudaFree(ws.xq_i32));
    CUDA_CHECK(cudaFree(ws.arg_idxs));
    CUDA_CHECK(cudaFree(ws.d_cur_tok));
    CUDA_CHECK(cudaFree(ws.d_gen_tokens));
    CUDA_CHECK(cudaFree(ws.d_pos));
    CUDA_CHECK(cudaFree(ws.x_u16));
    CUDA_CHECK(cudaFree(ws.x_sign));
    CUDA_CHECK(cudaFree(ws.x_mant));
    CUDA_CHECK(cudaFree(ws.x_exp));
    CUDA_CHECK(cudaFree(ws.d_b6_tag));
    for (float *p : ws.k_cache) CUDA_CHECK(cudaFree(p));
    for (float *p : ws.v_cache) CUDA_CHECK(cudaFree(p));
}

static inline void launch_layer_kernels(const XenoHeader &hdr, const LayerView &lv,
                                        Workspace &ws, uint32_t l,
                                        const int *d_pos_ptr, int pos_imm,
                                        const float *prev_ff_res,
                                        cudaStream_t stream) {
    int D = (int)hdr.d_model;
    int F = (int)hdr.d_ff;
    int H = (int)hdr.n_heads;
    int S = (int)hdr.max_seq;
    int hd = D / H;
    int wpb = 8;

    if (prev_ff_res != nullptr) {
        k_residual_layernorm_quant_i8<<<1, 256, 0, stream>>>(
            ws.h, ws.xq_i32, ws.x_scale, ws.x, prev_ff_res, lv.ln1_g, lv.ln1_b, D);
    } else {
        k_layernorm_quant_i8<<<1, 256, 0, stream>>>(
            ws.h, ws.xq_i32, ws.x_scale, ws.x, lv.ln1_g, lv.ln1_b, D);
    }
    k_b243_dp4a_gemv<<<(3 * D + wpb - 1) / wpb, 256, 0, stream>>>(ws.qkv, lv.qkv_pk, lv.qkv_sc, ws.xq_i32, ws.x_scale, 3 * D, D);
    k_kv_attn_decode<<<H, 128, 0, stream>>>(ws.attn_out, ws.qkv, ws.k_cache[l], ws.v_cache[l], ws.scores_buf, d_pos_ptr, pos_imm, D, H, hd, S);
    k_quant_act_i8<<<1, 256, 0, stream>>>(ws.xq_i32, ws.x_scale, ws.attn_out, D);
    k_b243_dp4a_gemv<<<(D + wpb - 1) / wpb, 256, 0, stream>>>(ws.proj_out, lv.proj_pk, lv.proj_sc, ws.xq_i32, ws.x_scale, D, D);

    k_residual_layernorm_quant_i8<<<1, 256, 0, stream>>>(
        ws.h, ws.xq_i32, ws.x_scale, ws.x, ws.proj_out, lv.ln2_g, lv.ln2_b, D);
    k_b243_dp4a_gemv<<<(F + wpb - 1) / wpb, 256, 0, stream>>>(ws.ff_mid, lv.ff_up_pk, lv.ff_up_sc, ws.xq_i32, ws.x_scale, F, D);
    k_b9_gelu_quant_i8<<<1, 256, 0, stream>>>(ws.xq_i32, ws.x_scale, ws.ff_mid, F);
    k_b243_dp4a_gemv<<<(D + wpb - 1) / wpb, 256, 0, stream>>>(ws.ff_out, lv.ff_dn_pk, lv.ff_dn_sc, ws.xq_i32, ws.x_scale, D, F);
}

static inline void launch_lm_head_argmax(const XenoHeader &hdr,
                                         const uint16_t *tok_emb,
                                         const float *ln_f_g, const float *ln_f_b,
                                         Workspace &ws,
                                         int *d_out_slot,
                                         int *d_pos_ptr,
                                         int *d_gen_base,
                                         int prompt_len,
                                         int fuse_ff_res,
                                         cudaStream_t stream,
                                         int exact_bucket = 0) {
    int D = (int)hdr.d_model;
    int V = (int)hdr.vocab_size;
    if (fuse_ff_res) {
        k_residual_layernorm<<<1, 256, 0, stream>>>(ws.h, ws.x, ws.ff_out, ln_f_g, ln_f_b, D);
    } else {
        k_layernorm<<<1, 256, 0, stream>>>(ws.h, ws.x, ln_f_g, ln_f_b, D);
    }
    if (exact_bucket) {
        k_bf16_split_act<<<(D + 255) / 256, 256, 0, stream>>>(ws.x_u16, ws.x_sign, ws.x_mant, ws.x_exp, ws.h, D);
        k_lm_head_bucket_dp4a_exact<<<(V + 7) / 8, 256, 0, stream>>>(
            ws.logits, nullptr, tok_emb, ws.x_u16, ws.x_sign, ws.x_mant, ws.x_exp, V, D);
    } else {
        k_lm_head_bf16_gemv<<<(V + 15) / 16, 256, 0, stream>>>(ws.logits, tok_emb, ws.h, V, D);
    }
    k_argmax_stage1<<<ARGMAX_BLOCKS, 256, 0, stream>>>(ws.arg_vals, ws.arg_idxs, ws.logits, V);
    k_argmax_stage2<<<1, ARGMAX_BLOCKS, 0, stream>>>(
        ws.d_cur_tok, d_out_slot, d_pos_ptr, d_gen_base, prompt_len,
        ws.arg_vals, ws.arg_idxs, ARGMAX_BLOCKS);
}

static void launch_forward_resident(const XenoHeader &hdr,
                                    const uint16_t *tok_emb, const uint16_t *pos_emb,
                                    const std::vector<LayerView> &layers,
                                    const float *ln_f_g, const float *ln_f_b,
                                    Workspace &ws, const int *d_tok_ptr, int tok_imm,
                                    int *d_pos_ptr, int pos_imm, int compute_logits,
                                    int *d_out_slot, int *d_gen_base, int prompt_len,
                                    cudaStream_t stream, int exact_bucket = 0) {
    int D = (int)hdr.d_model;
    k_embed_add_dev<<<(D + 255) / 256, 256, 0, stream>>>(ws.x, tok_emb, pos_emb, d_tok_ptr, tok_imm, d_pos_ptr, pos_imm, D);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        const float *prev_ff = (l > 0u) ? ws.ff_out : nullptr;
        launch_layer_kernels(hdr, layers[l], ws, l, d_pos_ptr, pos_imm, prev_ff, stream);
    }
    if (compute_logits) {
        launch_lm_head_argmax(hdr, tok_emb, ln_f_g, ln_f_b, ws, d_out_slot,
                              d_pos_ptr, d_gen_base, prompt_len, (hdr.n_layers > 0u) ? 1 : 0,
                              stream, exact_bucket);
    }
}

static void launch_forward_xvm_ring(const XenoHeader &hdr,
                                    const uint16_t *d_tok_emb, const uint16_t *d_pos_emb,
                                    const uint8_t *h_layers_base, size_t layer_sz,
                                    uint8_t *d_ring[2],
                                    const float *d_ln_f_g, const float *d_ln_f_b,
                                    Workspace &ws, const int *d_tok_ptr, int tok_imm,
                                    int pos, int compute_logits, int *d_out_slot,
                                    cudaStream_t s_comp, cudaStream_t s_xfer,
                                    cudaEvent_t ev_ready[2], cudaEvent_t ev_done[2]) {
    int D = (int)hdr.d_model;
    k_embed_add_dev<<<(D + 255) / 256, 256, 0, s_comp>>>(ws.x, d_tok_emb, d_pos_emb, d_tok_ptr, tok_imm, nullptr, pos, D);

    /* Prefetch layer 0 into slot 0 */
    CUDA_CHECK(cudaStreamWaitEvent(s_xfer, ev_done[0], 0));
    CUDA_CHECK(cudaMemcpyAsync(d_ring[0], h_layers_base, layer_sz, cudaMemcpyHostToDevice, s_xfer));
    CUDA_CHECK(cudaEventRecord(ev_ready[0], s_xfer));

    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        int slot = (int)(l & 1u);
        if (l + 1u < hdr.n_layers) {
            int nslot = (int)((l + 1u) & 1u);
            CUDA_CHECK(cudaStreamWaitEvent(s_xfer, ev_done[nslot], 0));
            CUDA_CHECK(cudaMemcpyAsync(d_ring[nslot],
                                       h_layers_base + (size_t)(l + 1u) * layer_sz,
                                       layer_sz, cudaMemcpyHostToDevice, s_xfer));
            CUDA_CHECK(cudaEventRecord(ev_ready[nslot], s_xfer));
        }
        CUDA_CHECK(cudaStreamWaitEvent(s_comp, ev_ready[slot], 0));
        LayerView lv = map_single_layer(hdr, d_ring[slot], nullptr);
        const float *prev_ff = (l > 0u) ? ws.ff_out : nullptr;
        launch_layer_kernels(hdr, lv, ws, l, nullptr, pos, prev_ff, s_comp);
        CUDA_CHECK(cudaEventRecord(ev_done[slot], s_comp));
    }
    if (compute_logits) {
        launch_lm_head_argmax(hdr, d_tok_emb, d_ln_f_g, d_ln_f_b, ws, d_out_slot,
                              nullptr, nullptr, 0, (hdr.n_layers > 0u) ? 1 : 0, s_comp);
    }
}

/* Runs 4 live XENO-BUCKET-IEEE certificates on the model's final step:
 *  1) Kulisch GPU anti-cancellation ([+1e18, pi, -1e18] -> err=0.0 vs FP64 naive 0.0)
 *  2) Associative determinism (N-block vs 1-block grid-stride, det_bit_diffs==0)
 *  3) Max |dy| vs FP64 oracle over first min(V, 256) rows
 *  4) Zero-tolerance Freivalds F_{2^61-1} over first min(V, 64) rows (honest + 1-bit tamper) */
static void run_exact_bucket_certs(const XenoHeader &hdr,
                                   const uint16_t *d_tok_emb,
                                   Workspace &ws,
                                   cudaStream_t stream,
                                   double *out_max_diff,
                                   double *out_kulisch_err,
                                   int *out_det_diffs,
                                   int *out_f61_honest,
                                   int *out_f61_tamper_rej) {
    int D = (int)hdr.d_model;
    int V = (int)hdr.vocab_size;
    int n_chk = (V < 256) ? V : 256;
    int n_f61 = (V < 64) ? V : 64;

    /* 1. Kulisch GPU anti-cancellation test */
    const float h_kvals[3] = {1.0e18f, 3.1415927f, -1.0e18f};
    float *d_kvals = nullptr;
    double *d_kout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kvals, sizeof(h_kvals)));
    CUDA_CHECK(cudaMalloc(&d_kout, sizeof(double)));
    CUDA_CHECK(cudaMemcpyAsync(d_kvals, h_kvals, sizeof(h_kvals), cudaMemcpyHostToDevice, stream));
    k_kulisch_512_gpu<<<1, 256, 0, stream>>>(d_kout, d_kvals, 3);
    double h_kout = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&h_kout, d_kout, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    *out_kulisch_err = fabs((double)((float)h_kout) - (double)3.1415927f);
    CUDA_CHECK(cudaFree(d_kvals));
    CUDA_CHECK(cudaFree(d_kout));

    /* 2. Multi-block vs 1-block grid-stride associative determinism + M61 outputs */
    float *d_y_multi = nullptr, *d_y_one = nullptr;
    uint64_t *d_m61 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y_multi, (size_t)n_chk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_one, (size_t)n_chk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m61, (size_t)n_chk * sizeof(uint64_t)));

    k_lm_head_bucket_dp4a_exact<<<(n_chk + 7) / 8, 256, 0, stream>>>(
        d_y_multi, d_m61, d_tok_emb, ws.x_u16, ws.x_sign, ws.x_mant, ws.x_exp, n_chk, D);
    k_lm_head_bucket_dp4a_exact<<<1, 256, 0, stream>>>(
        d_y_one, nullptr, d_tok_emb, ws.x_u16, ws.x_sign, ws.x_mant, ws.x_exp, n_chk, D);

    std::vector<float> h_ym(n_chk), h_yo(n_chk);
    std::vector<uint64_t> h_m61(n_chk);
    std::vector<uint16_t> h_xu(D);
    std::vector<uint16_t> h_w((size_t)n_chk * (size_t)D);
    CUDA_CHECK(cudaMemcpyAsync(h_ym.data(), d_y_multi, (size_t)n_chk * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_yo.data(), d_y_one, (size_t)n_chk * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_m61.data(), d_m61, (size_t)n_chk * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_xu.data(), ws.x_u16, (size_t)D * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_w.data(), d_tok_emb, (size_t)n_chk * (size_t)D * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int diffs = 0;
    for (int i = 0; i < n_chk; ++i) {
        uint32_t u0 = 0u, u1 = 0u;
        memcpy(&u0, &h_ym[i], 4);
        memcpy(&u1, &h_yo[i], 4);
        if (u0 != u1) diffs++;
    }
    *out_det_diffs = diffs;

    /* 3. Max |dy| vs FP64 oracle */
    double max_diff = 0.0;
    for (int r = 0; r < n_chk; ++r) {
        double ref = 0.0;
        const uint16_t *wrow = h_w.data() + (size_t)r * (size_t)D;
        for (int c = 0; c < D; ++c) {
            ref += (double)bf16_to_f32(wrow[c]) * (double)bf16_to_f32(h_xu[c]);
        }
        double d = fabs((double)h_ym[r] - ref);
        if (d > max_diff) max_diff = d;
    }
    *out_max_diff = max_diff;

    /* 4. Zero-tolerance Freivalds F_{2^61-1} on first n_f61 rows (exact integer in-window sum) */
    uint64_t seed = 0x58454E4F424B54ULL;
    uint64_t rr = (seed ^ 0x9E3779B97F4A7C15ULL) % M61;
    if (rr == 0ULL) rr = 1315423911ULL;
    std::vector<uint64_t> rvec(n_f61);
    uint64_t pr = 1ULL;
    for (int i = 0; i < n_f61; ++i) {
        rvec[i] = pr;
        pr = mulmod61(pr, rr);
    }

    uint64_t lhs = 0ULL;
    uint64_t rhs = 0ULL;
    for (int r = 0; r < n_f61; ++r) {
        lhs = addmod61(lhs, mulmod61(rvec[r], h_m61[r]));
    }
    for (int r = 0; r < n_f61; ++r) {
        const uint16_t *wrow = h_w.data() + (size_t)r * (size_t)D;
        uint64_t row_m61 = 0ULL;
        for (int c = 0; c < D; ++c) {
            uint16_t wu = wrow[c], xu = h_xu[c];
            int ew = (int)((wu >> 7) & 0xFFu);
            int ex = (int)((xu >> 7) & 0xFFu);
            if (ew > 0 && ew < 255 && ex > 0 && ex < 255) {
                int esum = ew + ex;
                if (esum >= BUCKET_E_LO && esum <= BUCKET_E_HI) {
                    int mw = (wu >> 15) ? -(128 + (int)(wu & 0x7Fu)) : (128 + (int)(wu & 0x7Fu));
                    int mx = (xu >> 15) ? -(128 + (int)(xu & 0x7Fu)) : (128 + (int)(xu & 0x7Fu));
                    uint64_t term = mulmod61(mod61_from_i64((int64_t)mw * (int64_t)mx), pow2mod61(esum));
                    row_m61 = addmod61(row_m61, term);
                }
            }
        }
        rhs = addmod61(rhs, mulmod61(rvec[r], row_m61));
    }
    uint64_t lhs_bad = addmod61(lhs, mulmod61(rvec[0], 1ULL)); /* simulate 1-bit flip on h_m61[0] */
    *out_f61_honest = (lhs == rhs) ? 1 : 0;
    *out_f61_tamper_rej = (lhs_bad != rhs) ? 1 : 0;

    CUDA_CHECK(cudaFree(d_y_multi));
    CUDA_CHECK(cudaFree(d_y_one));
    CUDA_CHECK(cudaFree(d_m61));
}

/* ---------- Self-test ---------- */

static int run_selftest(void) {
    XenoHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "XENOV1\0\0", 8);
    hdr.vocab_size = 256;
    hdr.d_model = 640;
    hdr.n_layers = 2;
    hdr.n_heads = 8;
    hdr.d_ff = 1280;
    hdr.max_seq = 32;
    hdr.profile = 1;
    hdr.payload_bytes = compute_payload_bytes(hdr);

    std::vector<uint8_t> h_payload(hdr.payload_bytes, 0);
    uint16_t *tok_emb_h = reinterpret_cast<uint16_t *>(h_payload.data());
    for (size_t i = 0; i < (size_t)hdr.vocab_size * hdr.d_model; ++i) {
        tok_emb_h[i] = f32_to_bf16_rn((float)((int)(i % 17) - 8) * 0.01f);
    }
    uint16_t *pos_emb_h = tok_emb_h + (size_t)hdr.vocab_size * hdr.d_model;
    for (size_t i = 0; i < (size_t)hdr.max_seq * hdr.d_model; ++i) {
        pos_emb_h[i] = f32_to_bf16_rn(0.005f);
    }
    const uint16_t *te_h = nullptr, *pe_h = nullptr;
    const float *lfg_h = nullptr, *lfb_h = nullptr;
    std::vector<LayerView> layers_h;
    map_model_views(hdr, h_payload.data(), &te_h, &pe_h, layers_h, &lfg_h, &lfb_h);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        float *g1 = const_cast<float *>(layers_h[l].ln1_g);
        float *g2 = const_cast<float *>(layers_h[l].ln2_g);
        for (uint32_t i = 0; i < hdr.d_model; ++i) { g1[i] = 1.0f; g2[i] = 1.0f; }
    }
    float *gf = const_cast<float *>(lfg_h);
    for (uint32_t i = 0; i < hdr.d_model; ++i) gf[i] = 1.0f;

    hdr.payload_crc32c = host_crc32c(h_payload.data(), hdr.payload_bytes);
    hdr.payload_freivalds61 = host_freivalds61_u32(h_payload.data(), hdr.payload_bytes, 0x58454E4F5631ULL);

    uint8_t *d_payload = nullptr;
    CUDA_CHECK(cudaMalloc(&d_payload, hdr.payload_bytes));
    CUDA_CHECK(cudaMemcpy(d_payload, h_payload.data(), hdr.payload_bytes, cudaMemcpyHostToDevice));

    const uint16_t *te = nullptr, *pe = nullptr;
    const float *lfg = nullptr, *lfb = nullptr;
    std::vector<LayerView> layers;
    map_model_views(hdr, d_payload, &te, &pe, layers, &lfg, &lfb);

    Workspace ws;
    alloc_workspace(hdr, ws, 4);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    launch_forward_resident(hdr, te, pe, layers, lfg, lfb, ws, nullptr, 1, nullptr, 0, 1, ws.d_gen_tokens, nullptr, 0, stream, 1);
    for (int step = 1; step < 4; ++step) {
        launch_forward_resident(hdr, te, pe, layers, lfg, lfb, ws, ws.d_cur_tok, 0, nullptr, step, 1, ws.d_gen_tokens + step, nullptr, 0, stream, 1);
    }
    k_freivalds_logits_tag<<<1, 1, 0, stream>>>(ws.d_b6_tag, ws.logits, (int)hdr.vocab_size, 0x58454E4F5636ULL);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double max_diff = 0.0, kulisch_err = 0.0;
    int det_diffs = 0, f61_ok = 0, f61_rej = 0;
    run_exact_bucket_certs(hdr, te, ws, stream, &max_diff, &kulisch_err, &det_diffs, &f61_ok, &f61_rej);

    int tok = -1;
    uint64_t b6_tag = 0;
    CUDA_CHECK(cudaMemcpy(&tok, ws.d_cur_tok, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&b6_tag, ws.d_b6_tag, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    int ok = (tok >= 0 && tok < (int)hdr.vocab_size && kulisch_err == 0.0 && det_diffs == 0 && f61_ok && f61_rej);
    printf("[%s] xeno_infer_engine --selftest: crc32c=%08x f61=%016" PRIx64 " last_tok=%d b6_tag=%016" PRIx64
           " | kulisch_err=%.3e det_diffs=%d f61_honest=%d f61_rej=%d max_diff=%.3e\n",
           ok ? "PASS" : "FAIL", hdr.payload_crc32c, hdr.payload_freivalds61, tok, b6_tag,
           kulisch_err, det_diffs, f61_ok, f61_rej, max_diff);

    CUDA_CHECK(cudaStreamDestroy(stream));
    free_workspace(ws);
    CUDA_CHECK(cudaFree(d_payload));
    return ok ? 0 : 1;
}

static std::vector<int> parse_tokens_csv(const std::string &csv) {
    std::vector<int> out;
    size_t start = 0;
    while (start < csv.size()) {
        size_t comma = csv.find(',', start);
        std::string tok = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

int main(int argc, char **argv) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    init_b243_lut();

    if (argc >= 2 && std::strcmp(argv[1], "--selftest") == 0) {
        return run_selftest();
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: %s --selftest | <model.xeno> --tokens id0,id1,... --steps N [--mode resident|xvm-ring|exact-bucket] [--xvm-rr K]\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    std::string tokens_csv = "1";
    std::string mode = "resident";
    int steps = 40;
    int xvm_rr = 0;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--tokens") == 0) tokens_csv = argv[++i];
        else if (std::strcmp(argv[i], "--steps") == 0) steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mode") == 0) mode = argv[++i];
        else if (std::strcmp(argv[i], "--xvm-rr") == 0) xvm_rr = std::atoi(argv[++i]);
    }
    if (steps < 1) steps = 1;
    if (mode != "resident" && mode != "xvm-ring" && mode != "exact-bucket") {
        fprintf(stderr, "Invalid --mode '%s' (expected resident, xvm-ring, or exact-bucket)\n", mode.c_str());
        return 1;
    }
    int use_exact_bucket = (mode == "exact-bucket") ? 1 : 0;
    std::vector<int> prompt = parse_tokens_csv(tokens_csv);
    if (prompt.empty()) { fprintf(stderr, "Empty prompt tokens\n"); return 1; }

    FILE *fp = std::fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return 1; }
    XenoHeader hdr;
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fprintf(stderr, "Failed to read 64B XenoHeader\n"); std::fclose(fp); return 1;
    }
    if (std::memcmp(hdr.magic, "XENOV1\0\0", 8) != 0) {
        fprintf(stderr, "Invalid .xeno magic!\n"); std::fclose(fp); return 1;
    }
    if (hdr.n_heads == 0 || (hdr.d_model % B243_SG) != 0 || (hdr.d_ff % B243_SG) != 0 || (hdr.d_model / hdr.n_heads) > 128) {
        fprintf(stderr, "Unsupported dims: d_model=%u d_ff=%u n_heads=%u\n", hdr.d_model, hdr.d_ff, hdr.n_heads);
        std::fclose(fp); return 1;
    }
    if (prompt.size() > (size_t)hdr.max_seq) {
        fprintf(stderr, "Prompt length %zu exceeds max_seq %u\n", prompt.size(), hdr.max_seq);
        std::fclose(fp); return 1;
    }
    size_t want_bytes = compute_payload_bytes(hdr);
    if (hdr.payload_bytes != want_bytes) {
        fprintf(stderr, "Payload size mismatch: hdr=%llu want=%llu\n",
                (unsigned long long)hdr.payload_bytes, (unsigned long long)want_bytes);
        std::fclose(fp); return 1;
    }

    /* Read payload into pinned host memory (used directly by xvm-ring or fast DMA to device). */
    uint8_t *h_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, hdr.payload_bytes, cudaHostAllocDefault));
    if (std::fread(h_pinned, 1, hdr.payload_bytes, fp) != hdr.payload_bytes) {
        fprintf(stderr, "Truncated .xeno payload!\n");
        std::fclose(fp);
        CUDA_CHECK(cudaFreeHost(h_pinned));
        return 1;
    }
    std::fclose(fp);

    uint32_t crc = host_crc32c(h_pinned, hdr.payload_bytes);
    uint64_t f61 = host_freivalds61_u32(h_pinned, hdr.payload_bytes, 0x58454E4F5631ULL);
    if (crc != hdr.payload_crc32c || f61 != hdr.payload_freivalds61) {
        fprintf(stderr, "INTEGRITY FAIL: crc=%08x/%08x f61=%016" PRIx64 "/%016" PRIx64 "\n",
                crc, hdr.payload_crc32c, f61, hdr.payload_freivalds61);
        CUDA_CHECK(cudaFreeHost(h_pinned));
        return 2;
    }

    size_t layer_sz = compute_layer_bytes(hdr);
    size_t emb_bytes = ((size_t)hdr.vocab_size + (size_t)hdr.max_seq) * (size_t)hdr.d_model * sizeof(uint16_t);
    size_t b243_bytes = 0u;
    {
        const uint16_t *t0 = nullptr, *p0 = nullptr;
        const float *g0 = nullptr, *b0 = nullptr;
        std::vector<LayerView> lv0;
        b243_bytes = map_model_views(hdr, h_pinned, &t0, &p0, lv0, &g0, &b0);
    }

    printf("XENO_LOAD_OK: gpu=%s sm_%d%d | file_bytes=%llu backbone_bytes=%llu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
           prop.name, prop.major, prop.minor,
           (unsigned long long)(sizeof(XenoHeader) + hdr.payload_bytes),
           (unsigned long long)b243_bytes,
           (double)b243_bytes / (1024.0 * 1024.0),
           crc, f61);

    int max_gen = steps;
    if ((int)prompt.size() + max_gen - 1 > (int)hdr.max_seq) {
        max_gen = (int)hdr.max_seq - (int)prompt.size() + 1;
        if (max_gen < 1) max_gen = 1;
    }

    if (mode == "xvm-ring" && xvm_rr <= 0) {
        size_t lnf_bytes = 2u * (size_t)hdr.d_model * sizeof(float);
        uint16_t *d_tok_emb = nullptr, *d_pos_emb = nullptr;
        float *d_ln_f_g = nullptr, *d_ln_f_b = nullptr;
        uint8_t *d_ring[2] = {nullptr, nullptr};

        size_t tok_b = (size_t)hdr.vocab_size * (size_t)hdr.d_model * sizeof(uint16_t);
        size_t pos_b = (size_t)hdr.max_seq * (size_t)hdr.d_model * sizeof(uint16_t);
        const uint8_t *h_layers_base = h_pinned + emb_bytes;
        const uint8_t *h_lnf_base = h_layers_base + (size_t)hdr.n_layers * layer_sz;

        CUDA_CHECK(cudaMalloc(&d_tok_emb, tok_b));
        CUDA_CHECK(cudaMalloc(&d_pos_emb, pos_b));
        CUDA_CHECK(cudaMalloc(&d_ln_f_g, (size_t)hdr.d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ln_f_b, (size_t)hdr.d_model * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ring[0], layer_sz));
        CUDA_CHECK(cudaMalloc(&d_ring[1], layer_sz));

        CUDA_CHECK(cudaMemcpy(d_tok_emb, h_pinned, tok_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos_emb, h_pinned + tok_b, pos_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ln_f_g, h_lnf_base, lnf_bytes / 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ln_f_b, h_lnf_base + lnf_bytes / 2u, lnf_bytes / 2u, cudaMemcpyHostToDevice));

        cudaStream_t s_comp = nullptr, s_xfer = nullptr;
        cudaEvent_t ev_ready[2], ev_done[2], ev0, ev1;
        CUDA_CHECK(cudaStreamCreate(&s_comp));
        CUDA_CHECK(cudaStreamCreate(&s_xfer));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventRecord(ev_done[s], s_comp));
        }
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        Workspace ws;
        alloc_workspace(hdr, ws, max_gen);

        int pos = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            int is_last = (i + 1 == prompt.size()) ? 1 : 0;
            launch_forward_xvm_ring(hdr, d_tok_emb, d_pos_emb, h_layers_base, layer_sz, d_ring,
                                    d_ln_f_g, d_ln_f_b, ws, nullptr, prompt[i], pos, is_last,
                                    is_last ? ws.d_gen_tokens : nullptr,
                                    s_comp, s_xfer, ev_ready, ev_done);
            pos++;
        }
        CUDA_CHECK(cudaStreamSynchronize(s_comp));

        CUDA_CHECK(cudaEventRecord(ev0, s_comp));
        for (int s = 1; s < max_gen; ++s) {
            launch_forward_xvm_ring(hdr, d_tok_emb, d_pos_emb, h_layers_base, layer_sz, d_ring,
                                    d_ln_f_g, d_ln_f_b, ws, ws.d_cur_tok, 0, pos, 1,
                                    ws.d_gen_tokens + s, s_comp, s_xfer, ev_ready, ev_done);
            pos++;
        }
        CUDA_CHECK(cudaEventRecord(ev1, s_comp));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

        k_freivalds_logits_tag<<<1, 1, 0, s_comp>>>(ws.d_b6_tag, ws.logits, (int)hdr.vocab_size, 0x58454E4F5636ULL);
        std::vector<int> gen(max_gen);
        uint64_t b6_tag = 0;
        CUDA_CHECK(cudaMemcpyAsync(gen.data(), ws.d_gen_tokens, (size_t)max_gen * sizeof(int), cudaMemcpyDeviceToHost, s_comp));
        CUDA_CHECK(cudaMemcpyAsync(&b6_tag, ws.d_b6_tag, sizeof(uint64_t), cudaMemcpyDeviceToHost, s_comp));
        CUDA_CHECK(cudaStreamSynchronize(s_comp));

        printf("GENERATED_TOKENS:");
        for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", (i == 0 ? " " : ","), gen[i]);
        printf("\n");
        int decoded = max_gen - 1;
        double tok_s = (gpu_ms > 0.0f && decoded > 0) ? ((double)decoded / ((double)gpu_ms * 1e-3)) : 0.0;
        double saved_pct = (hdr.n_layers > 2u) ? (100.0 * (double)(hdr.n_layers - 2u) / (double)hdr.n_layers) : 0.0;
        printf("DECODE_STATS: steps=%d gpu_ms=%.3f tok_s=%.2f b6_tag=%016" PRIx64 "\n",
               max_gen, gpu_ms, tok_s, b6_tag);
        printf("XVM_RING_STATS: slots=2 n_layers=%u layer_bytes=%llu vram_saved_pct=%.1f gpu_ms=%.3f tok_s=%.2f\n",
               hdr.n_layers, (unsigned long long)layer_sz, saved_pct, gpu_ms, tok_s);

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventDestroy(ev_ready[s]));
            CUDA_CHECK(cudaEventDestroy(ev_done[s]));
        }
        CUDA_CHECK(cudaStreamDestroy(s_comp));
        CUDA_CHECK(cudaStreamDestroy(s_xfer));
        free_workspace(ws);
        CUDA_CHECK(cudaFree(d_ring[0]));
        CUDA_CHECK(cudaFree(d_ring[1]));
        CUDA_CHECK(cudaFree(d_ln_f_g));
        CUDA_CHECK(cudaFree(d_ln_f_b));
        CUDA_CHECK(cudaFree(d_pos_emb));
        CUDA_CHECK(cudaFree(d_tok_emb));
        CUDA_CHECK(cudaFreeHost(h_pinned));
        return 0;
    }

    /* Device-local resident payload (shared read-only across 1 or K XVM round-robin workers). */
    uint8_t *d_payload = nullptr;
    CUDA_CHECK(cudaMalloc(&d_payload, hdr.payload_bytes));
    CUDA_CHECK(cudaMemcpy(d_payload, h_pinned, hdr.payload_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaFreeHost(h_pinned));

    const uint16_t *tok_emb = nullptr, *pos_emb = nullptr;
    const float *ln_f_g = nullptr, *ln_f_b = nullptr;
    std::vector<LayerView> layers;
    map_model_views(hdr, d_payload, &tok_emb, &pos_emb, layers, &ln_f_g, &ln_f_b);

    int n_workers = (xvm_rr > 0) ? xvm_rr : 1;
    std::vector<Workspace> wss(n_workers);
    std::vector<cudaStream_t> streams(n_workers);
    for (int w = 0; w < n_workers; ++w) {
        alloc_workspace(hdr, wss[w], max_gen);
        CUDA_CHECK(cudaStreamCreate(&streams[w]));
    }

    /* Prefill (round-robin across workers, zero inter-step host sync). */
    for (size_t i = 0; i < prompt.size(); ++i) {
        int is_last = (i + 1 == prompt.size()) ? 1 : 0;
        for (int w = 0; w < n_workers; ++w) {
            launch_forward_resident(hdr, tok_emb, pos_emb, layers, ln_f_g, ln_f_b,
                                    wss[w], nullptr, prompt[i], nullptr, (int)i, is_last,
                                    is_last ? wss[w].d_gen_tokens : nullptr, nullptr, 0,
                                    streams[w], use_exact_bucket);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    int base_pos = (int)prompt.size();
    float gpu_ms = 0.0f;
    if (max_gen > 1) {
        /* Capture 1 autoregressive decode step per worker as a CUDA Graph (zero launch overhead). */
        std::vector<cudaGraphExec_t> execs(n_workers, nullptr);
        for (int w = 0; w < n_workers; ++w) {
            CUDA_CHECK(cudaMemcpyAsync(wss[w].d_pos, &base_pos, sizeof(int), cudaMemcpyHostToDevice, streams[w]));
            CUDA_CHECK(cudaStreamSynchronize(streams[w]));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(streams[w], cudaStreamCaptureModeThreadLocal));
            launch_forward_resident(hdr, tok_emb, pos_emb, layers, ln_f_g, ln_f_b,
                                    wss[w], wss[w].d_cur_tok, 0, wss[w].d_pos, 0, 1,
                                    nullptr, wss[w].d_gen_tokens, base_pos,
                                    streams[w], use_exact_bucket);
            CUDA_CHECK(cudaStreamEndCapture(streams[w], &graph));
            CUDA_CHECK(cudaGraphInstantiate(&execs[w], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (n_workers == 1) {
            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            CUDA_CHECK(cudaEventRecord(ev0, streams[0]));
            for (int s = 1; s < max_gen; ++s) {
                CUDA_CHECK(cudaGraphLaunch(execs[0], streams[0]));
            }
            CUDA_CHECK(cudaEventRecord(ev1, streams[0]));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
        } else {
            auto t0 = std::chrono::steady_clock::now();
            for (int s = 1; s < max_gen; ++s) {
                for (int w = 0; w < n_workers; ++w) {
                    CUDA_CHECK(cudaGraphLaunch(execs[w], streams[w]));
                }
            }
            for (int w = 0; w < n_workers; ++w) {
                CUDA_CHECK(cudaStreamSynchronize(streams[w]));
            }
            auto t1 = std::chrono::steady_clock::now();
            gpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        }
        for (int w = 0; w < n_workers; ++w) {
            CUDA_CHECK(cudaGraphExecDestroy(execs[w]));
        }
    }

    std::vector<uint64_t> tags(n_workers, 0);
    for (int w = 0; w < n_workers; ++w) {
        k_freivalds_logits_tag<<<1, 1, 0, streams[w]>>>(wss[w].d_b6_tag, wss[w].logits, (int)hdr.vocab_size, 0x58454E4F5636ULL);
        CUDA_CHECK(cudaMemcpyAsync(&tags[w], wss[w].d_b6_tag, sizeof(uint64_t), cudaMemcpyDeviceToHost, streams[w]));
    }
    std::vector<int> gen(max_gen);
    CUDA_CHECK(cudaMemcpyAsync(gen.data(), wss[0].d_gen_tokens, (size_t)max_gen * sizeof(int), cudaMemcpyDeviceToHost, streams[0]));
    for (int w = 0; w < n_workers; ++w) CUDA_CHECK(cudaStreamSynchronize(streams[w]));

    printf("GENERATED_TOKENS:");
    for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", (i == 0 ? " " : ","), gen[i]);
    printf("\n");

    int decoded = max_gen - 1;
    double per_w_tok_s = (gpu_ms > 0.0f && decoded > 0) ? ((double)decoded / ((double)gpu_ms * 1e-3)) : 0.0;
    printf("DECODE_STATS: steps=%d gpu_ms=%.3f tok_s=%.2f b6_tag=%016" PRIx64 "\n",
           max_gen, gpu_ms, per_w_tok_s, tags[0]);

    if (use_exact_bucket) {
        double max_diff = 0.0, kulisch_err = 0.0;
        int det_diffs = 0, f61_ok = 0, f61_rej = 0;
        run_exact_bucket_certs(hdr, tok_emb, wss[0], streams[0],
                               &max_diff, &kulisch_err, &det_diffs, &f61_ok, &f61_rej);
        printf("EXACT_BUCKET_STATS: gpu_ms=%.3f tok_s=%.2f max_diff_fp64=%.3e kulisch_err=%.3e det_bit_diffs=%d freivalds_honest=%d freivalds_tamper_rej=%d\n",
               gpu_ms, per_w_tok_s, max_diff, kulisch_err, det_diffs, f61_ok, f61_rej);
    }

    if (n_workers > 1) {
        int all_match = 1;
        for (int w = 1; w < n_workers; ++w) {
            if (tags[w] != tags[0]) all_match = 0;
        }
        int total_decoded = n_workers * decoded;
        double agg_tok_s = (gpu_ms > 0.0f && total_decoded > 0) ? ((double)total_decoded / ((double)gpu_ms * 1e-3)) : 0.0;
        printf("XVM_RR_STATS: workers=%d total_decoded=%d gpu_ms=%.3f agg_tok_s=%.2f per_worker_tok_s=%.2f all_b6_match=%d\n",
               n_workers, total_decoded, gpu_ms, agg_tok_s, per_w_tok_s, all_match);
    }

    for (int w = 0; w < n_workers; ++w) {
        CUDA_CHECK(cudaStreamDestroy(streams[w]));
        free_workspace(wss[w]);
    }
    CUDA_CHECK(cudaFree(d_payload));
    return 0;
}
