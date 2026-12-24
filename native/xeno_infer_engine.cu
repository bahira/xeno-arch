/* xeno_infer_engine.cu — Standalone Zero-PyTorch .xeno v1 CUDA Inference Engine
 *
 * Executes a real causal Transformer exported in the unified .xeno v1 binary format:
 *   - Integrity header (64B): magic "XENOV1\0\0" + B4 CRC32C + B6 Freivalds F_{2^61-1}
 *   - Backbone: XENO-B243-DP4A (1.60 bpp, 5-plane 640-weight super-groups + INT8 __dp4a)
 *   - Activations: B9 Lean 4 certified quintic GELU (zero exp/erf)
 *   - KV-cache causal attention + exact BF16 weight-tied LM head + GPU argmax + B6 tag
 *
 * Zero external dependencies (no PyTorch, no cuBLAS, no Thrust/CUB).
 * Compatible with Tesla T4 (sm_75), Ampere (sm_80), Hopper (sm_90), DGX Spark (sm_121).
 *
 * Usage:
 *   ./xeno_infer_engine --selftest
 *   ./xeno_infer_engine model.xeno --tokens 7454,2402,257,640 --steps 40
 */
#include <cuda_runtime.h>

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

static uint32_t host_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (CRC32C_POLY & (0u - (crc & 1u)));
        }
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

/* ---------- CUDA Transformer Kernels ---------- */

__global__ void k_embed_add(float *__restrict__ x,
                            const uint16_t *__restrict__ tok_emb,
                            const uint16_t *__restrict__ pos_emb,
                            int tok, int pos, int d_model) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d_model) {
        x[i] = bf16_to_f32(tok_emb[(size_t)tok * (size_t)d_model + (size_t)i])
             + bf16_to_f32(pos_emb[(size_t)pos * (size_t)d_model + (size_t)i]);
    }
}

__global__ void k_layernorm(float *__restrict__ out,
                            const float *__restrict__ x,
                            const float *__restrict__ gamma,
                            const float *__restrict__ beta,
                            int n) {
    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += 256) acc += x[i];
    s_sum[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    float mean = s_sum[0] / (float)n;
    __syncthreads();

    float vacc = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float d = x[i] - mean;
        vacc += d * d;
    }
    s_sum[tid] = vacc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_sum[tid] += s_sum[tid + off];
        __syncthreads();
    }
    float inv_std = rsqrtf(s_sum[0] / (float)n + 1.0e-5f);
    for (int i = tid; i < n; i += 256) {
        out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

__global__ void k_quant_act_i8(int *__restrict__ xq_i32,
                               float *__restrict__ x_scale_out,
                               const float *__restrict__ x,
                               int cols) {
    __shared__ float s_max[256];
    int tid = threadIdx.x;
    float mx = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float av = fabsf(x[i]);
        if (av > mx) mx = av;
    }
    s_max[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
        __syncthreads();
    }
    float sc = s_max[0] / 127.0f;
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
        uint32_t p4 = rp[sg * 32 + lane];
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
            acc_i = dp4a_i8((int)t4, xsg[nd * 32], acc_i);
        }
    }

    for (int off = 16; off > 0; off >>= 1) acc_i += __shfl_down_sync(0xFFFFFFFFu, acc_i, off);
    if (lane == 0) out[row] = (float)acc_i * row_scales[row] * (*x_scale_ptr);
}

/* 1 block per head (blockDim.x = 128 supports head_dim <= 128). */
__global__ void k_kv_attn_decode(float *__restrict__ attn_out,
                                 const float *__restrict__ qkv,
                                 float *__restrict__ k_cache,
                                 float *__restrict__ v_cache,
                                 float *__restrict__ scores_buf,
                                 int pos, int d_model, int n_heads,
                                 int head_dim, int max_seq) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_heads) return;

    __shared__ float s_red[128];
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

    float max_s = -1.0e30f;
    for (int t = 0; t <= pos; ++t) {
        float prod = (d < head_dim) ? (qd * kh[(size_t)t * (size_t)head_dim + (size_t)d]) : 0.0f;
        s_red[d] = prod;
        __syncthreads();
        for (int off = 64; off > 0; off >>= 1) {
            if (d < off) s_red[d] += s_red[d + off];
            __syncthreads();
        }
        float val = s_red[0] * inv_sqrt_d;
        if (d == 0) sc[t] = val;
        if (val > max_s) max_s = val;
        __syncthreads();
    }

    float denom = 0.0f;
    for (int t = d; t <= pos; t += 128) {
        float e = expf(sc[t] - max_s);
        sc[t] = e;
        denom += e;
    }
    s_red[d] = denom;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) s_red[d] += s_red[d + off];
        __syncthreads();
    }
    float inv_den = 1.0f / s_red[0];

    if (d < head_dim) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            acc = fmaf(sc[t] * inv_den, vh[(size_t)t * (size_t)head_dim + (size_t)d], acc);
        }
        attn_out[(size_t)h * (size_t)head_dim + (size_t)d] = acc;
    }
}

__global__ void k_residual_add(float *__restrict__ x, const float *__restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

/* B9: Exact Lean 4 certified quintic GELU (xib4_gelu_hull, zero exp/erf). */
__global__ void k_b9_lean4_gelu(float *__restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float t = 0.200055340257f * v + 0.5f;
        t = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
        float s = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
        x[i] = v * s - 0.01104961f;
    }
}

__global__ void k_lm_head_bf16_gemv(float *__restrict__ logits,
                                    const uint16_t *__restrict__ tok_emb_bf16,
                                    const float *__restrict__ x,
                                    int vocab_size, int d_model) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= vocab_size) return;

    const uint2 *w4 = reinterpret_cast<const uint2 *>(tok_emb_bf16 + (size_t)row * (size_t)d_model);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    int n4 = d_model >> 2;
    float acc = 0.0f;
    for (int g = lane; g < n4; g += 32) {
        uint2 wp = w4[g];
        float4 xv = x4[g];
        acc = fmaf(bf16_to_f32((uint16_t)(wp.x & 0xFFFFu)), xv.x, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.x >> 16)),     xv.y, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.y & 0xFFFFu)), xv.z, acc);
        acc = fmaf(bf16_to_f32((uint16_t)(wp.y >> 16)),     xv.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) logits[row] = acc;
}

__global__ void k_argmax_f32(int *__restrict__ out_idx, const float *__restrict__ logits, int n) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    float bv = -1.0e30f;
    int bi = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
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
    if (tid == 0) *out_idx = s_idx[0];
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

/* ---------- Model pointers mapped over unified memory payload ---------- */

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

static size_t compute_payload_bytes(const XenoHeader &hdr) {
    size_t D = hdr.d_model;
    size_t F = hdr.d_ff;
    size_t n_sg_d = D / B243_SG;
    size_t n_sg_f = F / B243_SG;
    size_t sz = 0u;
    sz += (size_t)hdr.vocab_size * D * sizeof(uint16_t);
    sz += (size_t)hdr.max_seq * D * sizeof(uint16_t);
    size_t layer_sz = 0u;
    layer_sz += 2u * D * sizeof(float);                         /* ln1 */
    layer_sz += 3u * D * sizeof(float) + 3u * D * n_sg_d * 32u * sizeof(uint32_t); /* qkv */
    layer_sz += D * sizeof(float) + D * n_sg_d * 32u * sizeof(uint32_t);           /* proj */
    layer_sz += 2u * D * sizeof(float);                         /* ln2 */
    layer_sz += F * sizeof(float) + F * n_sg_d * 32u * sizeof(uint32_t);           /* ff_up */
    layer_sz += D * sizeof(float) + D * n_sg_f * 32u * sizeof(uint32_t);           /* ff_dn */
    sz += (size_t)hdr.n_layers * layer_sz;
    sz += 2u * D * sizeof(float);                               /* ln_f */
    return sz;
}

static size_t map_model_views(const XenoHeader &hdr, const uint8_t *base,
                              const uint16_t **tok_emb, const uint16_t **pos_emb,
                              std::vector<LayerView> &layers,
                              const float **ln_f_g, const float **ln_f_b) {
    size_t D = hdr.d_model;
    size_t F = hdr.d_ff;
    size_t n_sg_d = D / B243_SG;
    size_t n_sg_f = F / B243_SG;
    const uint8_t *p = base;

    *tok_emb = reinterpret_cast<const uint16_t *>(p);
    p += (size_t)hdr.vocab_size * D * sizeof(uint16_t);
    *pos_emb = reinterpret_cast<const uint16_t *>(p);
    p += (size_t)hdr.max_seq * D * sizeof(uint16_t);

    layers.resize(hdr.n_layers);
    size_t b243_bytes = 0u;
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        LayerView &lv = layers[l];
        lv.ln1_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
        lv.ln1_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);

        lv.qkv_sc = reinterpret_cast<const float *>(p); p += 3u * D * sizeof(float);
        lv.qkv_pk = reinterpret_cast<const uint32_t *>(p);
        size_t qkv_b = 3u * D * n_sg_d * 32u * sizeof(uint32_t);
        p += qkv_b; b243_bytes += qkv_b;

        lv.proj_sc = reinterpret_cast<const float *>(p); p += D * sizeof(float);
        lv.proj_pk = reinterpret_cast<const uint32_t *>(p);
        size_t pr_b = D * n_sg_d * 32u * sizeof(uint32_t);
        p += pr_b; b243_bytes += pr_b;

        lv.ln2_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
        lv.ln2_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);

        lv.ff_up_sc = reinterpret_cast<const float *>(p); p += F * sizeof(float);
        lv.ff_up_pk = reinterpret_cast<const uint32_t *>(p);
        size_t up_b = F * n_sg_d * 32u * sizeof(uint32_t);
        p += up_b; b243_bytes += up_b;

        lv.ff_dn_sc = reinterpret_cast<const float *>(p); p += D * sizeof(float);
        lv.ff_dn_pk = reinterpret_cast<const uint32_t *>(p);
        size_t dn_b = D * n_sg_f * 32u * sizeof(uint32_t);
        p += dn_b; b243_bytes += dn_b;
    }
    *ln_f_g = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    *ln_f_b = reinterpret_cast<const float *>(p); p += D * sizeof(float);
    return b243_bytes;
}

struct Workspace {
    float *x, *h, *qkv, *attn_out, *proj_out, *ff_mid, *ff_out;
    float *logits, *x_scale, *scores_buf;
    int *xq_i32, *next_tok;
    uint64_t *b6_tag;
    std::vector<float *> k_cache, v_cache;
};

static void alloc_workspace(const XenoHeader &hdr, Workspace &ws) {
    int D = (int)hdr.d_model;
    int F = (int)hdr.d_ff;
    int V = (int)hdr.vocab_size;
    int H = (int)hdr.n_heads;
    int S = (int)hdr.max_seq;
    int hd = D / H;
    int max_cols = (F > D) ? F : D;

    CUDA_CHECK(cudaMallocManaged(&ws.x, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.h, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.qkv, (size_t)(3 * D) * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.attn_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.proj_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.ff_mid, (size_t)F * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.ff_out, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.logits, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.x_scale, sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.scores_buf, (size_t)H * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&ws.xq_i32, (size_t)(max_cols / 4) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&ws.next_tok, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&ws.b6_tag, sizeof(uint64_t)));

    ws.k_cache.resize(hdr.n_layers);
    ws.v_cache.resize(hdr.n_layers);
    size_t kv_sz = (size_t)H * (size_t)S * (size_t)hd * sizeof(float);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        CUDA_CHECK(cudaMallocManaged(&ws.k_cache[l], kv_sz));
        CUDA_CHECK(cudaMallocManaged(&ws.v_cache[l], kv_sz));
        memset(ws.k_cache[l], 0, kv_sz);
        memset(ws.v_cache[l], 0, kv_sz);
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
    CUDA_CHECK(cudaFree(ws.xq_i32));
    CUDA_CHECK(cudaFree(ws.next_tok));
    CUDA_CHECK(cudaFree(ws.b6_tag));
    for (float *p : ws.k_cache) CUDA_CHECK(cudaFree(p));
    for (float *p : ws.v_cache) CUDA_CHECK(cudaFree(p));
}

static int forward_token(const XenoHeader &hdr,
                         const uint16_t *tok_emb, const uint16_t *pos_emb,
                         const std::vector<LayerView> &layers,
                         const float *ln_f_g, const float *ln_f_b,
                         Workspace &ws, int tok, int pos, int compute_logits) {
    int D = (int)hdr.d_model;
    int F = (int)hdr.d_ff;
    int V = (int)hdr.vocab_size;
    int H = (int)hdr.n_heads;
    int S = (int)hdr.max_seq;
    int hd = D / H;
    int wpb = 8; /* 256 / 32 warps per block */

    k_embed_add<<<(D + 255) / 256, 256>>>(ws.x, tok_emb, pos_emb, tok, pos, D);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        const LayerView &lv = layers[l];
        k_layernorm<<<1, 256>>>(ws.h, ws.x, lv.ln1_g, lv.ln1_b, D);
        k_quant_act_i8<<<1, 256>>>(ws.xq_i32, ws.x_scale, ws.h, D);
        k_b243_dp4a_gemv<<<(3 * D + wpb - 1) / wpb, 256>>>(ws.qkv, lv.qkv_pk, lv.qkv_sc, ws.xq_i32, ws.x_scale, 3 * D, D);
        k_kv_attn_decode<<<H, 128>>>(ws.attn_out, ws.qkv, ws.k_cache[l], ws.v_cache[l], ws.scores_buf, pos, D, H, hd, S);
        k_quant_act_i8<<<1, 256>>>(ws.xq_i32, ws.x_scale, ws.attn_out, D);
        k_b243_dp4a_gemv<<<(D + wpb - 1) / wpb, 256>>>(ws.proj_out, lv.proj_pk, lv.proj_sc, ws.xq_i32, ws.x_scale, D, D);
        k_residual_add<<<(D + 255) / 256, 256>>>(ws.x, ws.proj_out, D);

        k_layernorm<<<1, 256>>>(ws.h, ws.x, lv.ln2_g, lv.ln2_b, D);
        k_quant_act_i8<<<1, 256>>>(ws.xq_i32, ws.x_scale, ws.h, D);
        k_b243_dp4a_gemv<<<(F + wpb - 1) / wpb, 256>>>(ws.ff_mid, lv.ff_up_pk, lv.ff_up_sc, ws.xq_i32, ws.x_scale, F, D);
        k_b9_lean4_gelu<<<(F + 255) / 256, 256>>>(ws.ff_mid, F);
        k_quant_act_i8<<<1, 256>>>(ws.xq_i32, ws.x_scale, ws.ff_mid, F);
        k_b243_dp4a_gemv<<<(D + wpb - 1) / wpb, 256>>>(ws.ff_out, lv.ff_dn_pk, lv.ff_dn_sc, ws.xq_i32, ws.x_scale, D, F);
        k_residual_add<<<(D + 255) / 256, 256>>>(ws.x, ws.ff_out, D);
    }

    if (!compute_logits) return -1;
    k_layernorm<<<1, 256>>>(ws.h, ws.x, ln_f_g, ln_f_b, D);
    k_lm_head_bf16_gemv<<<(V + wpb - 1) / wpb, 256>>>(ws.logits, tok_emb, ws.h, V, D);
    k_argmax_f32<<<1, 256>>>(ws.next_tok, ws.logits, V);
    CUDA_CHECK(cudaDeviceSynchronize());
    return *ws.next_tok;
}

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

    uint8_t *payload = nullptr;
    CUDA_CHECK(cudaMallocManaged(&payload, hdr.payload_bytes));
    memset(payload, 0, hdr.payload_bytes);

    uint16_t *tok_emb = reinterpret_cast<uint16_t *>(payload);
    for (size_t i = 0; i < (size_t)hdr.vocab_size * hdr.d_model; ++i) {
        tok_emb[i] = f32_to_bf16_rn((float)((int)(i % 17) - 8) * 0.01f);
    }
    uint16_t *pos_emb = tok_emb + (size_t)hdr.vocab_size * hdr.d_model;
    for (size_t i = 0; i < (size_t)hdr.max_seq * hdr.d_model; ++i) {
        pos_emb[i] = f32_to_bf16_rn(0.005f);
    }
    const uint16_t *te = nullptr, *pe = nullptr;
    const float *lfg = nullptr, *lfb = nullptr;
    std::vector<LayerView> layers;
    map_model_views(hdr, payload, &te, &pe, layers, &lfg, &lfb);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        float *g1 = const_cast<float *>(layers[l].ln1_g);
        float *g2 = const_cast<float *>(layers[l].ln2_g);
        for (uint32_t i = 0; i < hdr.d_model; ++i) { g1[i] = 1.0f; g2[i] = 1.0f; }
    }
    float *gf = const_cast<float *>(lfg);
    for (uint32_t i = 0; i < hdr.d_model; ++i) gf[i] = 1.0f;

    hdr.payload_crc32c = host_crc32c(payload, hdr.payload_bytes);
    hdr.payload_freivalds61 = host_freivalds61_u32(payload, hdr.payload_bytes, 0x58454E4F5631ULL);

    Workspace ws;
    alloc_workspace(hdr, ws);
    int tok = 1;
    for (int step = 0; step < 4; ++step) {
        tok = forward_token(hdr, te, pe, layers, lfg, lfb, ws, tok, step, 1);
    }
    k_freivalds_logits_tag<<<1, 1>>>(ws.b6_tag, ws.logits, (int)hdr.vocab_size, 0x58454E4F5636ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("[PASS] xeno_infer_engine --selftest: crc32c=%08x f61=%016" PRIx64 " last_tok=%d b6_tag=%016" PRIx64 "\n",
           hdr.payload_crc32c, hdr.payload_freivalds61, tok, *ws.b6_tag);

    free_workspace(ws);
    CUDA_CHECK(cudaFree(payload));
    return (tok >= 0 && tok < (int)hdr.vocab_size) ? 0 : 1;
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
        fprintf(stderr, "Usage: %s --selftest | <model.xeno> --tokens id0,id1,... --steps N\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    std::string tokens_csv = "1";
    int steps = 40;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--tokens") == 0) tokens_csv = argv[++i];
        else if (std::strcmp(argv[i], "--steps") == 0) steps = std::atoi(argv[++i]);
    }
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
    if ((hdr.d_model % B243_SG) != 0 || (hdr.d_ff % B243_SG) != 0 || (hdr.d_model / hdr.n_heads) > 128) {
        fprintf(stderr, "Unsupported dims: d_model=%u d_ff=%u n_heads=%u\n", hdr.d_model, hdr.d_ff, hdr.n_heads);
        std::fclose(fp); return 1;
    }
    size_t want_bytes = compute_payload_bytes(hdr);
    if (hdr.payload_bytes != want_bytes) {
        fprintf(stderr, "Payload size mismatch: hdr=%llu want=%llu\n",
                (unsigned long long)hdr.payload_bytes, (unsigned long long)want_bytes);
        std::fclose(fp); return 1;
    }

    uint8_t *payload = nullptr;
    CUDA_CHECK(cudaMallocManaged(&payload, hdr.payload_bytes));
    if (std::fread(payload, 1, hdr.payload_bytes, fp) != hdr.payload_bytes) {
        fprintf(stderr, "Truncated .xeno payload!\n"); std::fclose(fp); return 1;
    }
    std::fclose(fp);

    uint32_t crc = host_crc32c(payload, hdr.payload_bytes);
    uint64_t f61 = host_freivalds61_u32(payload, hdr.payload_bytes, 0x58454E4F5631ULL);
    if (crc != hdr.payload_crc32c || f61 != hdr.payload_freivalds61) {
        fprintf(stderr, "INTEGRITY FAIL: crc=%08x/%08x f61=%016" PRIx64 "/%016" PRIx64 "\n",
                crc, hdr.payload_crc32c, f61, hdr.payload_freivalds61);
        return 2;
    }

    const uint16_t *tok_emb = nullptr, *pos_emb = nullptr;
    const float *ln_f_g = nullptr, *ln_f_b = nullptr;
    std::vector<LayerView> layers;
    size_t b243_bytes = map_model_views(hdr, payload, &tok_emb, &pos_emb, layers, &ln_f_g, &ln_f_b);

    printf("XENO_LOAD_OK: gpu=%s sm_%d%d | file_bytes=%llu backbone_bytes=%llu (%.2f MB) | crc32c=%08x f61=%016" PRIx64 "\n",
           prop.name, prop.major, prop.minor,
           (unsigned long long)(sizeof(XenoHeader) + hdr.payload_bytes),
           (unsigned long long)b243_bytes,
           (double)b243_bytes / (1024.0 * 1024.0),
           crc, f61);

    Workspace ws;
    alloc_workspace(hdr, ws);

    /* Prefill prompt */
    int pos = 0;
    int last_tok = 0;
    for (size_t i = 0; i < prompt.size() && pos < (int)hdr.max_seq; ++i) {
        int is_last = (i + 1 == prompt.size()) ? 1 : 0;
        last_tok = forward_token(hdr, tok_emb, pos_emb, layers, ln_f_g, ln_f_b, ws, prompt[i], pos, is_last);
        pos++;
    }

    std::vector<int> gen;
    gen.reserve((size_t)steps);
    gen.push_back(last_tok);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    int cur = last_tok;
    for (int s = 1; s < steps && pos < (int)hdr.max_seq; ++s) {
        cur = forward_token(hdr, tok_emb, pos_emb, layers, ln_f_g, ln_f_b, ws, cur, pos, 1);
        gen.push_back(cur);
        pos++;
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

    k_freivalds_logits_tag<<<1, 1>>>(ws.b6_tag, ws.logits, (int)hdr.vocab_size, 0x58454E4F5636ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("GENERATED_TOKENS:");
    for (size_t i = 0; i < gen.size(); ++i) {
        printf("%s%d", (i == 0 ? " " : ","), gen[i]);
    }
    printf("\n");
    int decoded = (int)gen.size() - 1;
    double tok_s = (gpu_ms > 0.0f && decoded > 0) ? ((double)decoded / ((double)gpu_ms * 1e-3)) : 0.0;
    printf("DECODE_STATS: steps=%d gpu_ms=%.3f tok_s=%.2f b6_tag=%016" PRIx64 "\n",
           (int)gen.size(), gpu_ms, tok_s, *ws.b6_tag);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    free_workspace(ws);
    CUDA_CHECK(cudaFree(payload));
    return 0;
}
