/* xeno_qwen05b_bench.cu — Standalone CUDA benchmark for .xeno v2 (Qwen2.5-0.5B-Instruct)
 *
 * Reads a XENOV2 96-byte header + payload (mmap), copies the compact B243 backbone
 * (71.8 MB, 1.60 bpp) and tied BF16 token embedding / LM-head (~272 MB) once to GB10,
 * then runs 24 layers: RMSNorm -> INT8 symmetric quant -> B243 v2 matvec (Q/K/V) ->
 * QKV bias -> RoPE theta=1e6 (rotate_half) -> GQA 14/2 causal attention -> O proj ->
 * residual -> RMSNorm -> SwiGLU (gate/up/down) -> residual -> final RMSNorm ->
 * BF16 tied LM-head. Outputs generated token IDs and ms/tok.
 *
 * Build (GB10 sm_121):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_121,code=sm_121 --ptxas-options=-v \
 *        -Xcompiler -Wall,-Wextra native/xeno_qwen05b_bench.cu -o /tmp/xeno_qwen_bench/xeno_qwen05b_bench
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define V2_FLAG_UNTIED_LM_HEAD 1u
#define V2_FLAG_HAS_QKV_BIAS   2u

struct XenoHeaderV2 {
    char     magic[8];            /* "XENOV2\0\0" */
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_ff;
    uint32_t max_seq;
    uint32_t profile;
    uint32_t flags;
    uint32_t payload_crc32c;
    float    rms_eps;
    float    rope_theta;
    uint64_t payload_freivalds61;
    uint64_t payload_bytes;
    uint64_t reserved0;
    uint64_t reserved1;
    uint64_t reserved2;
};
static_assert(sizeof(XenoHeaderV2) == 96, "XenoHeaderV2 must be 96 bytes");

__constant__ uint8_t d_lut243_pm[5][256];
static uint8_t h_lut243_pm[5][256];

__host__ __device__ static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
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

__host__ __device__ static inline size_t bpr_v2(size_t cols) { return (cols + 4u) / 5u; }

struct LayerV2 {
    const float *rms_attn_g;
    const float *q_sc; const uint8_t *q_pk;
    const float *k_sc; const uint8_t *k_pk;
    const float *v_sc; const uint8_t *v_pk;
    const float *q_b;  const float *k_b; const float *v_b;
    const float *o_sc; const uint8_t *o_pk;
    const float *rms_ffn_g;
    const float *gate_sc; const uint8_t *gate_pk;
    const float *up_sc;   const uint8_t *up_pk;
    const float *down_sc; const uint8_t *down_pk;
};

/* ---------- Kernels ---------- */

__global__ void k_embed_f32(float *__restrict__ x,
                            const uint16_t *__restrict__ tok_emb,
                            int tok, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) x[i] = bf16_to_f32(__ldg(&tok_emb[(size_t)tok * (size_t)D + (size_t)i]));
}

__global__ void k_rmsnorm_f32(float *__restrict__ out,
                              const float *__restrict__ x,
                              const float *__restrict__ g,
                              int n, float eps) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = __ldg(&x[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
              + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = tid; i < n; i += 256) out[i] = __ldg(&x[i]) * inv * __ldg(&g[i]);
}

/* Fused RMSNorm + symmetric int8 activation quantization. */
__global__ void k_rmsnorm_quant_i8(float *__restrict__ h_tmp,
                                   int *__restrict__ xq_i32,
                                   float *__restrict__ x_scale_out,
                                   const float *__restrict__ x,
                                   const float *__restrict__ g,
                                   int n, float eps) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = __ldg(&x[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
              + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
    float inv = rsqrtf(tot / (float)n + eps);
    float amax = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = __ldg(&x[i]) * inv * __ldg(&g[i]);
        h_tmp[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();
    float m = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                    fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = m / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;
    int n4 = n >> 2;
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

/* Fused residual add + RMSNorm + int8 quant. */
__global__ void k_residual_rmsnorm_quant_i8(float *__restrict__ h_tmp,
                                            int *__restrict__ xq_i32,
                                            float *__restrict__ x_scale_out,
                                            float *__restrict__ x,
                                            const float *__restrict__ y_res,
                                            const float *__restrict__ g,
                                            int n, float eps) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = x[i] + __ldg(&y_res[i]);
        x[i] = v;
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
              + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
    float inv = rsqrtf(tot / (float)n + eps);
    float amax = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = x[i] * inv * __ldg(&g[i]);
        h_tmp[i] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();
    float m = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                    fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = m / 127.0f;
    float inv_sc = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) *x_scale_out = sc;
    int n4 = n >> 2;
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

/* v2 compact B243 GEMV: 1 byte = 5 trits, row scale sc[row], arbitrary cols.
 * Warp-per-row; lanes stride over packed bytes; xq accessed as int8. */
__global__ void k_b243_v2_gemv(float *__restrict__ out,
                               const uint8_t *__restrict__ pk,
                               const float *__restrict__ row_scales,
                               const int *__restrict__ xq_i32,
                               const float *__restrict__ x_scale_ptr,
                               int rows, int cols) {
    __shared__ int8_t s_lut[5][256];
    for (int i = threadIdx.x; i < 5 * 256; i += blockDim.x) {
        s_lut[i >> 8][i & 255] = (int8_t)d_lut243_pm[i >> 8][i & 255];
    }
    __syncthreads();

    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    size_t bpr = bpr_v2((size_t)cols);
    const uint8_t *rp = pk + (size_t)row * bpr;
    int full = cols / 5;
    int rem = cols - full * 5;
    int acc = 0;
    const int8_t *xb = reinterpret_cast<const int8_t *>(xq_i32);
    for (int bi = lane; bi < full; bi += 32) {
        uint8_t b = __ldg(&rp[bi]);
        int c0 = bi * 5;
        acc += (int32_t)s_lut[0][b] * (int32_t)__ldg(&xb[c0 + 0]);
        acc += (int32_t)s_lut[1][b] * (int32_t)__ldg(&xb[c0 + 1]);
        acc += (int32_t)s_lut[2][b] * (int32_t)__ldg(&xb[c0 + 2]);
        acc += (int32_t)s_lut[3][b] * (int32_t)__ldg(&xb[c0 + 3]);
        acc += (int32_t)s_lut[4][b] * (int32_t)__ldg(&xb[c0 + 4]);
    }
    if (rem > 0 && lane < rem) {
        uint8_t b = __ldg(&rp[full]);
        int c0 = full * 5;
        acc += (int32_t)s_lut[lane][b] * (int32_t)__ldg(&xb[c0 + lane]);
    }

    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = (float)acc * __ldg(&row_scales[row]) * (*x_scale_ptr);
}

__global__ void k_add_bias_batch(float *__restrict__ dst, const float *__restrict__ bias, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __ldg(&bias[i]);
}

__global__ void k_rope_rotate_half(float *__restrict__ vec, int n_heads, int head_dim,
                                   int pos, float theta) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    int half = head_dim / 2;
    if (h >= n_heads || i >= half) return;
    float *vh = vec + (size_t)h * (size_t)head_dim;
    float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float ang = (float)pos * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float x0 = vh[i];
    float x1 = vh[i + half];
    vh[i] = x0 * cs - x1 * sn;
    vh[i + half] = x1 * cs + x0 * sn;
}

/* GQA causal attention decode: Q n_heads, K/V n_kv_heads, head_dim <= 128.
 * blockIdx.x = q head, blockDim.x = 64 (2 warps for head_dim 64) or 128. */
__global__ void k_gqa_attn_decode(float *__restrict__ attn_out,
                                  const float *__restrict__ q,
                                  float *__restrict__ k_cache,
                                  float *__restrict__ v_cache,
                                  float *__restrict__ scores_buf,
                                  const float *__restrict__ k_new,
                                  const float *__restrict__ v_new,
                                  int pos, int n_heads, int n_kv_heads,
                                  int head_dim, int max_seq) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int gqa_rep = n_heads / n_kv_heads;
    int kvh = h / gqa_rep;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float *kc = k_cache + (size_t)kvh * (size_t)max_seq * (size_t)head_dim;
    float *vc = v_cache + (size_t)kvh * (size_t)max_seq * (size_t)head_dim;
    if (tid < head_dim) {
        kc[(size_t)pos * (size_t)head_dim + (size_t)tid] = k_new[(size_t)kvh * (size_t)head_dim + (size_t)tid];
        vc[(size_t)pos * (size_t)head_dim + (size_t)tid] = v_new[(size_t)kvh * (size_t)head_dim + (size_t)tid];
    }
    __syncthreads();

    float *sc = scores_buf + (size_t)h * (size_t)max_seq;
    float inv_sqrt_d = rsqrtf((float)head_dim);
    float qd = (tid < head_dim) ? q[(size_t)h * (size_t)head_dim + (size_t)tid] : 0.0f;
    __shared__ float s_warp[8];

    float max_s = -3.4028234e38f;
    for (int t = 0; t <= pos; ++t) {
        float prod = (tid < head_dim) ? (qd * kc[(size_t)t * (size_t)head_dim + (size_t)tid]) : 0.0f;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < nwarps; ++w) dot += s_warp[w];
        float val = dot * inv_sqrt_d;
        if (tid == 0) sc[t] = val;
        if (val > max_s) max_s = val;
        __syncthreads();
    }
    float denom = 0.0f;
    for (int t = tid; t <= pos; t += blockDim.x) {
        float e = expf(sc[t] - max_s);
        sc[t] = e;
        denom += e;
    }
    for (int off = 16; off > 0; off >>= 1) denom += __shfl_down_sync(0xFFFFFFFFu, denom, off);
    if (lane == 0) s_warp[warp] = denom;
    __syncthreads();
    float dsum = 0.0f;
    for (int w = 0; w < nwarps; ++w) dsum += s_warp[w];
    float inv_den = 1.0f / dsum;
    if (tid < head_dim) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t) {
            acc = fmaf(sc[t] * inv_den, vc[(size_t)t * (size_t)head_dim + (size_t)tid], acc);
        }
        attn_out[(size_t)h * (size_t)head_dim + (size_t)tid] = acc;
    }
}

__global__ void k_quant_act_i8(int *__restrict__ xq_i32, float *__restrict__ x_scale_out,
                               const float *__restrict__ x, int cols) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float amax = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        float av = fabsf(__ldg(&x[i]));
        if (av > amax) amax = av;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    if (lane == 0) s_warp[warp] = amax;
    __syncthreads();
    float m = fmaxf(fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3])),
                    fmaxf(fmaxf(s_warp[4], s_warp[5]), fmaxf(s_warp[6], s_warp[7])));
    float sc = m / 127.0f;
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

__global__ void k_swiglu(float *__restrict__ out, const float *__restrict__ gate,
                         const float *__restrict__ up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __ldg(&gate[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * __ldg(&up[i]);
    }
}

__global__ void k_residual_add(float *__restrict__ x, const float *__restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += __ldg(&y[i]);
}

__global__ void k_lm_head_bf16_gemv(float *__restrict__ logits,
                                    const uint16_t *__restrict__ tok_emb_bf16,
                                    const float *__restrict__ x,
                                    int vocab_size, int d_model) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int lane = threadIdx.x & 15;
    if (row >= vocab_size) return;
    const uint16_t *wrow = tok_emb_bf16 + (size_t)row * (size_t)d_model;
    float acc = 0.0f;
    for (int c = lane; c < d_model; c += 16) {
        acc = fmaf(bf16_to_f32(__ldg(&wrow[c])), __ldg(&x[c]), acc);
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) logits[row] = acc;
}

static int argmax_cpu(const float *v, int n) {
    int bi = 0; float bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
    return bi;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.xeno> [--tokens id0,id1,...] [--steps N]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    std::vector<int> prompt;
    int steps = 8;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            std::string csv = argv[++i];
            size_t s = 0;
            while (s < csv.size()) {
                size_t c = csv.find(',', s);
                std::string t = (c == std::string::npos) ? csv.substr(s) : csv.substr(s, c - s);
                if (!t.empty()) prompt.push_back(std::atoi(t.c_str()));
                if (c == std::string::npos) break;
                s = c + 1;
            }
        } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = std::atoi(argv[++i]);
        }
    }
    if (prompt.empty()) prompt = {9707, 11, 785};
    if (steps < 1) steps = 1;

    init_b243_lut();

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return 1; }
    size_t file_size = (size_t)st.st_size;
    uint8_t *map = (uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); close(fd); return 1; }

    XenoHeaderV2 hdr;
    memcpy(&hdr, map, sizeof(hdr));
    if (memcmp(hdr.magic, "XENOV2\0\0", 8) != 0) {
        fprintf(stderr, "Invalid XENOV2 magic\n"); munmap(map, file_size); close(fd); return 1;
    }
    int V = (int)hdr.vocab_size, D = (int)hdr.d_model, L = (int)hdr.n_layers;
    int H = (int)hdr.n_heads, KVH = (int)hdr.n_kv_heads, F = (int)hdr.d_ff;
    if (H <= 0 || KVH <= 0 || (D % H) != 0 || (H % KVH) != 0) {
        fprintf(stderr, "Unsupported dims\n"); munmap(map, file_size); close(fd); return 1;
    }
    int hd = D / H, kvD = KVH * hd;
    size_t bprD = bpr_v2((size_t)D), bprF = bpr_v2((size_t)F);
    const uint8_t *base = map + sizeof(hdr);

    const uint16_t *tok_emb = (const uint16_t *)base;
    const uint8_t *p = base + (size_t)V * (size_t)D * sizeof(uint16_t);
    std::vector<LayerV2> layers(L);
    size_t backbone_bytes = 0;
    for (int l = 0; l < L; ++l) {
        LayerV2 &lv = layers[l];
        lv.rms_attn_g = (const float *)p; p += (size_t)D * sizeof(float);
        lv.q_sc = (const float *)p; p += (size_t)D * sizeof(float);
        lv.q_pk = p; p += (size_t)D * bprD; backbone_bytes += (size_t)D * bprD;
        lv.k_sc = (const float *)p; p += (size_t)kvD * sizeof(float);
        lv.k_pk = p; p += (size_t)kvD * bprD; backbone_bytes += (size_t)kvD * bprD;
        lv.v_sc = (const float *)p; p += (size_t)kvD * sizeof(float);
        lv.v_pk = p; p += (size_t)kvD * bprD; backbone_bytes += (size_t)kvD * bprD;
        if (hdr.flags & V2_FLAG_HAS_QKV_BIAS) {
            lv.q_b = (const float *)p; p += (size_t)D * sizeof(float);
            lv.k_b = (const float *)p; p += (size_t)kvD * sizeof(float);
            lv.v_b = (const float *)p; p += (size_t)kvD * sizeof(float);
        } else { lv.q_b = lv.k_b = lv.v_b = nullptr; }
        lv.o_sc = (const float *)p; p += (size_t)D * sizeof(float);
        lv.o_pk = p; p += (size_t)D * bprD; backbone_bytes += (size_t)D * bprD;
        lv.rms_ffn_g = (const float *)p; p += (size_t)D * sizeof(float);
        lv.gate_sc = (const float *)p; p += (size_t)F * sizeof(float);
        lv.gate_pk = p; p += (size_t)F * bprD; backbone_bytes += (size_t)F * bprD;
        lv.up_sc = (const float *)p; p += (size_t)F * sizeof(float);
        lv.up_pk = p; p += (size_t)F * bprD; backbone_bytes += (size_t)F * bprD;
        lv.down_sc = (const float *)p; p += (size_t)D * sizeof(float);
        lv.down_pk = p; p += (size_t)D * bprF; backbone_bytes += (size_t)D * bprF;
    }
    const float *rms_f_g = (const float *)p; p += (size_t)D * sizeof(float);
    const uint16_t *lm_head = (hdr.flags & V2_FLAG_UNTIED_LM_HEAD) ? (const uint16_t *)p : tok_emb;

    printf("XENOV2_OK: vocab=%d d_model=%d layers=%d heads=%d kv=%d d_ff=%d max_seq=%u flags=%u\n",
           V, D, L, H, KVH, F, hdr.max_seq, hdr.flags);
    printf("file_bytes=%zu backbone_bytes=%zu (%.2f MB)\n",
           file_size, backbone_bytes, (double)backbone_bytes / (1024.0 * 1024.0));

    size_t payload_span = (size_t)(p - base);
    if (hdr.flags & V2_FLAG_UNTIED_LM_HEAD) payload_span += (size_t)V * (size_t)D * sizeof(uint16_t);
    uint8_t *d_payload = nullptr;
    CUDA_CHECK(cudaMalloc(&d_payload, payload_span));
    CUDA_CHECK(cudaMemcpy(d_payload, base, payload_span, cudaMemcpyHostToDevice));
    munmap(map, file_size);
    close(fd);

    ptrdiff_t delta = (ptrdiff_t)(d_payload - base);
    const uint16_t *d_tok_emb = (const uint16_t *)((const uint8_t *)tok_emb + delta);
    std::vector<LayerV2> d_layers(L);
    for (int l = 0; l < L; ++l) {
        const LayerV2 &s = layers[l];
        LayerV2 &d = d_layers[l];
        d.rms_attn_g = (const float *)((const uint8_t *)s.rms_attn_g + delta);
        d.q_sc = (const float *)((const uint8_t *)s.q_sc + delta);
        d.q_pk = s.q_pk + delta;
        d.k_sc = (const float *)((const uint8_t *)s.k_sc + delta);
        d.k_pk = s.k_pk + delta;
        d.v_sc = (const float *)((const uint8_t *)s.v_sc + delta);
        d.v_pk = s.v_pk + delta;
        d.q_b = s.q_b ? (const float *)((const uint8_t *)s.q_b + delta) : nullptr;
        d.k_b = s.k_b ? (const float *)((const uint8_t *)s.k_b + delta) : nullptr;
        d.v_b = s.v_b ? (const float *)((const uint8_t *)s.v_b + delta) : nullptr;
        d.o_sc = (const float *)((const uint8_t *)s.o_sc + delta);
        d.o_pk = s.o_pk + delta;
        d.rms_ffn_g = (const float *)((const uint8_t *)s.rms_ffn_g + delta);
        d.gate_sc = (const float *)((const uint8_t *)s.gate_sc + delta);
        d.gate_pk = s.gate_pk + delta;
        d.up_sc = (const float *)((const uint8_t *)s.up_sc + delta);
        d.up_pk = s.up_pk + delta;
        d.down_sc = (const float *)((const uint8_t *)s.down_sc + delta);
        d.down_pk = s.down_pk + delta;
    }
    const float *d_rms_f_g = (const float *)((const uint8_t *)rms_f_g + delta);
    const uint16_t *d_lm_head = (const uint16_t *)((const uint8_t *)lm_head + delta);

    int kv_seq = (int)hdr.max_seq;
    if (kv_seq > 512) kv_seq = 512;
    if ((int)prompt.size() > kv_seq) { fprintf(stderr, "prompt too long\n"); return 1; }
    int max_steps = steps;
    if ((int)prompt.size() + max_steps - 1 > kv_seq) max_steps = kv_seq - (int)prompt.size() + 1;

    float *d_x = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_swiglu = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_proj = nullptr, *d_ff = nullptr;
    float *d_scores = nullptr, *d_logits = nullptr, *d_x_scale = nullptr;
    int *d_xq = nullptr;
    float *d_k_cache = nullptr, *d_v_cache = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate, (size_t)F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up, (size_t)F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_swiglu, (size_t)F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, (size_t)kvD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)kvD * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ff, (size_t)D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, (size_t)H * (size_t)kv_seq * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_scale, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)((F > D ? F : D) / 4) * sizeof(int)));
    size_t kv_cache_floats = (size_t)L * (size_t)KVH * (size_t)kv_seq * (size_t)hd;
    CUDA_CHECK(cudaMalloc(&d_k_cache, kv_cache_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_cache, kv_cache_floats * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_k_cache, 0, kv_cache_floats * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_v_cache, 0, kv_cache_floats * sizeof(float)));

    std::vector<float> h_logits(V);
    auto run_step = [&](int tok, int pos) -> int {
        k_embed_f32<<<(D + 255) / 256, 256>>>(d_x, d_tok_emb, tok, D);
        for (int l = 0; l < L; ++l) {
            const LayerV2 &lv = d_layers[l];
            int wpb = 8;
            k_rmsnorm_quant_i8<<<1, 256>>>(d_h, d_xq, d_x_scale, d_x, lv.rms_attn_g, D, hdr.rms_eps);
            k_b243_v2_gemv<<<(D + wpb - 1) / wpb, 256>>>(d_q, lv.q_pk, lv.q_sc, d_xq, d_x_scale, D, D);
            k_b243_v2_gemv<<<(kvD + wpb - 1) / wpb, 256>>>(d_k, lv.k_pk, lv.k_sc, d_xq, d_x_scale, kvD, D);
            k_b243_v2_gemv<<<(kvD + wpb - 1) / wpb, 256>>>(d_v, lv.v_pk, lv.v_sc, d_xq, d_x_scale, kvD, D);
            if (lv.q_b) {
                k_add_bias_batch<<<(D + 255) / 256, 256>>>(d_q, lv.q_b, D);
                k_add_bias_batch<<<(kvD + 255) / 256, 256>>>(d_k, lv.k_b, kvD);
                k_add_bias_batch<<<(kvD + 255) / 256, 256>>>(d_v, lv.v_b, kvD);
            }
            k_rope_rotate_half<<<H, hd / 2>>>(d_q, H, hd, pos, hdr.rope_theta);
            k_rope_rotate_half<<<KVH, hd / 2>>>(d_k, KVH, hd, pos, hdr.rope_theta);
            float *kc = d_k_cache + (size_t)l * (size_t)KVH * (size_t)kv_seq * (size_t)hd;
            float *vc = d_v_cache + (size_t)l * (size_t)KVH * (size_t)kv_seq * (size_t)hd;
            k_gqa_attn_decode<<<H, 128>>>(d_attn, d_q, kc, vc, d_scores, d_k, d_v, pos, H, KVH, hd, kv_seq);
            k_quant_act_i8<<<1, 256>>>(d_xq, d_x_scale, d_attn, D);
            k_b243_v2_gemv<<<(D + wpb - 1) / wpb, 256>>>(d_proj, lv.o_pk, lv.o_sc, d_xq, d_x_scale, D, D);
            k_residual_rmsnorm_quant_i8<<<1, 256>>>(d_h, d_xq, d_x_scale, d_x, d_proj, lv.rms_ffn_g, D, hdr.rms_eps);
            k_b243_v2_gemv<<<(F + wpb - 1) / wpb, 256>>>(d_gate, lv.gate_pk, lv.gate_sc, d_xq, d_x_scale, F, D);
            k_b243_v2_gemv<<<(F + wpb - 1) / wpb, 256>>>(d_up, lv.up_pk, lv.up_sc, d_xq, d_x_scale, F, D);
            k_swiglu<<<(F + 255) / 256, 256>>>(d_swiglu, d_gate, d_up, F);
            k_quant_act_i8<<<1, 256>>>(d_xq, d_x_scale, d_swiglu, F);
            k_b243_v2_gemv<<<(D + wpb - 1) / wpb, 256>>>(d_ff, lv.down_pk, lv.down_sc, d_xq, d_x_scale, D, F);
            k_residual_add<<<(D + 255) / 256, 256>>>(d_x, d_ff, D);
        }
        k_rmsnorm_f32<<<1, 256>>>(d_h, d_x, d_rms_f_g, D, hdr.rms_eps);
        k_lm_head_bf16_gemv<<<(V + 15) / 16, 256>>>(d_logits, d_lm_head, d_h, V, D);
        CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
        return argmax_cpu(h_logits.data(), V);
    };

    std::vector<int> gen;
    int prompt_len = (int)prompt.size();
    int total_steps = prompt_len + max_steps - 1;
    int cur = prompt[0];

    /* Single forward pass: for pos < prompt_len feed prompt[pos]; the model emits
     * next token at every position, of which only the last prompt position starts
     * generation. We then continue autoregressively. */
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int pos = 0; pos < total_steps; ++pos) {
        if (pos < prompt_len) cur = prompt[pos];
        int next = run_step(cur, pos);
        if (pos >= prompt_len - 1) gen.push_back(next);
        cur = next;
    }

    /* Timed pass: fresh CUDA stream timing no, do a deterministic re-run of generated
     * tokens (prefill prompt then decode max_steps-1 tokens) to get pure GPU decode ms. */
    CUDA_CHECK(cudaMemset(d_k_cache, 0, kv_cache_floats * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_v_cache, 0, kv_cache_floats * sizeof(float)));
    for (int pos = 0; pos < prompt_len; ++pos) {
        run_step(prompt[pos], pos);
    }
    int timed = 0;
    CUDA_CHECK(cudaEventRecord(e0));
    for (int pos = prompt_len; pos < total_steps; ++pos) {
        int tok_in = gen[timed];
        if (tok_in < 0 || tok_in >= V) tok_in = 0;
        run_step(tok_in, pos);
        timed++;
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float decode_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&decode_ms, e0, e1));
    double tok_s = (decode_ms > 0.0f && timed > 0) ? (double)timed / ((double)decode_ms * 1e-3) : 0.0;

    printf("GENERATED_TOKENS:");
    for (size_t i = 0; i < gen.size(); ++i) printf("%s%d", i ? "," : " ", gen[i]);
    printf("\nGPU_BENCH: steps=%zu decode_ms=%.3f tok_s=%.2f\n", gen.size(), decode_ms, tok_s);
    return 0;
}
