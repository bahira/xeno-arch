/* xeno_fast_formats_cuda.cu — Unified High-Speed XENO GPU Formats Benchmark
 *
 * Compares 4 weight formats end-to-end on heavy-tailed LLM-like matrices
 * (99.7% Gaussian-like bulk + 0.3% outliers at +/- [25..60]):
 *   1. BF16 baseline (16.0 bpp)       — uint2 (4xBF16) + float4 coalesced warp GEMV
 *   2. Pure-FP4 E2M1 (4.5 bpp)        — per-32 micro-scale, NO outlier split (neg ctrl)
 *   3. XENO-FP4X (4.6 bpp fused)      — per-32 E2M1 + inline row-CSR FP32 outliers
 *                                       (single-pass warp GEMV: ZERO atomicAdd, ZERO 2nd launch)
 *   4. XENO-B243-DP4A (1.60 bpp)      — exact canonical base-243 v2, 5-plane 640-weight
 *                                       warp-interleaved super-groups + INT8 __dp4a
 *                                       (breaks the 31 GB/s scalar unpack compute wall!)
 *
 * Shapes: 4480x4480 (7*640) and 8320x8320 (13*640), multiples of 640 and 32.
 * Zero external dependencies. Compatible with CUDA 12.4 .. 13.x (sm_75 .. sm_121).
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define FP4_GRP    32
#define B243_SG    640

__constant__ uint8_t d_lut243_pm[5][256]; /* plane-major signed int8 stored as uint8 */
static uint8_t h_lut243_pm[5][256];

/* Pure-register exact IEEE-754 E2M1 decode (0 B shared memory, 0 bank conflicts). */
__host__ __device__ static inline float e2m1_decode_reg(uint32_t c) {
    uint32_t sign = (c & 8u) << 28;
    uint32_t m = c & 7u;
    uint32_t bits = (m >= 2u) ? (0x3F000000u + (m << 22)) : (m ? 0x3F000000u : 0u);
    bits |= sign;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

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

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline float u01_from_u64(uint64_t x) {
    return (float)((x >> 40) * (1.0 / 16777216.0));
}

static double cosine_sim(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na * nb) + 1.0e-30);
}

static inline uint8_t quant_e2m1_host(float v, float scale) {
    static const float pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    if (scale <= 0.0f) return 0u;
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float av = fabsf(v) / scale;
    uint8_t best = 0u;
    float best_d = fabsf(av - pos[0]);
    for (uint8_t k = 1u; k < 8u; ++k) {
        float d = fabsf(av - pos[k]);
        if (d < best_d) { best_d = d; best = k; }
    }
    return (uint8_t)(sign | best);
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

static void init_and_selftest_b243(void) {
    for (int b = 0; b < 256; ++b) {
        uint32_t q = (uint32_t)b;
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t d = (q * 3u) >> 8;
            q = (q * 3u) & 255u;
            int8_t trit = (int8_t)((int)d - 1);
            h_lut243_pm[nd][b] = (uint8_t)trit;
        }
    }
    for (uint32_t t = 0; t < 243u; ++t) {
        uint32_t tmp = t;
        int8_t want[5];
        for (int nd = 4; nd >= 0; --nd) {
            want[nd] = (int8_t)((int)(tmp % 3u) - 1);
            tmp /= 3u;
        }
        uint8_t byte = (uint8_t)((t * 256u + 242u) / 243u);
        for (int nd = 0; nd < 5; ++nd) {
            if ((int8_t)h_lut243_pm[nd][byte] != want[nd]) {
                fprintf(stderr, "B243 self-test FAIL at t=%u byte=%u nd=%d\n", t, byte, nd);
                exit(1);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_lut243_pm, h_lut243_pm, sizeof(h_lut243_pm)));
    printf("[PASS] XENO-B243 243/243 canonical plane-major codes verified bit-exact\n");
    static const float want_e2m1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (uint32_t c = 0u; c < 16u; ++c) {
        float got = e2m1_decode_reg(c);
        uint32_t gb = 0u, wb = 0u;
        memcpy(&gb, &got, 4);
        memcpy(&wb, &want_e2m1[c], 4);
        if (gb != wb) {
            fprintf(stderr, "E2M1 self-test FAIL at c=%u (got=%f want=%f)\n", c, got, want_e2m1[c]);
            exit(1);
        }
    }
    printf("[PASS] E2M1 pure-register decode 16/16 codes verified bit-exact\n");
}

/* ---------- Kernel 1: BF16 Baseline (16.0 bpp, uint2 + float4 coalesced) ---------- */
__global__ void k_bf16_gemv(float *__restrict__ out,
                            const uint16_t *__restrict__ w,
                            const float *__restrict__ x,
                            int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    const uint2 *w4 = reinterpret_cast<const uint2 *>(w + (size_t)row * (size_t)cols);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    int n4 = cols >> 2;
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
    if (lane == 0) out[row] = acc;
}

/* ---------- Kernel 2: XENO-FP4X (4.6 bpp, pure-register coalesced E2M1 + inline CSR) ---------- */
__global__ void k_xeno_fp4x_gemv(float *__restrict__ out,
                                 const uint32_t *__restrict__ w_packed4,
                                 const uint16_t *__restrict__ micro_scales,
                                 const int *__restrict__ row_ptr,
                                 const uint16_t *__restrict__ out_col,
                                 const float *__restrict__ out_val,
                                 const float *__restrict__ x,
                                 int rows, int cols,
                                 int use_csr) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;

    int n8 = cols >> 3;   /* cols / 8 weights per uint32_t */
    int n_grp = cols >> 5; /* cols / 32 weights per BF16 scale */
    const uint32_t *wr = w_packed4 + (size_t)row * (size_t)n8;
    const uint16_t *sr = micro_scales + (size_t)row * (size_t)n_grp;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;

    /* 100% coalesced 128 B/warp uint32_t loads + 0 B shared memory + 0 __syncthreads(). */
    for (int g8 = lane; g8 < n8; g8 += 32) {
        uint32_t wd = wr[g8];
        float sc = bf16_to_f32(sr[g8 >> 2]);
        float4 xv0 = x4[g8 * 2];
        float4 xv1 = x4[g8 * 2 + 1];
        float bacc = 0.0f;
        bacc = fmaf(e2m1_decode_reg( wd        & 0xFu), xv0.x, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >>  4) & 0xFu), xv0.y, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >>  8) & 0xFu), xv0.z, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >> 12) & 0xFu), xv0.w, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >> 16) & 0xFu), xv1.x, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >> 20) & 0xFu), xv1.y, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >> 24) & 0xFu), xv1.z, bacc);
        bacc = fmaf(e2m1_decode_reg((wd >> 28) & 0xFu), xv1.w, bacc);
        acc = fmaf(sc, bacc, acc);
    }

    /* Single-pass fused inline row-CSR outlier accumulation (zero atomicAdd). */
    if (use_csr) {
        int e0 = row_ptr[row];
        int e1 = row_ptr[row + 1];
        for (int k = e0 + lane; k < e1; k += 32) {
            acc = fmaf(out_val[k], x[out_col[k]], acc);
        }
    }

    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* ---------- Kernel 3: XENO-B243-DP4A (1.60 bpp, 5-plane 640-weight super-groups + __dp4a) ---------- */
__global__ void k_xeno_b243_dp4a_gemv(float *__restrict__ out,
                                      const uint32_t *__restrict__ packed_u32,
                                      const float *__restrict__ row_scales,
                                      const int *__restrict__ xq_i32,
                                      float x_scale,
                                      int rows, int cols) {
    __shared__ uint8_t s_lut[5][256];
    for (int i = threadIdx.x; i < 5 * 256; i += blockDim.x) {
        int nd = i >> 8;
        int b = i & 255;
        s_lut[nd][b] = d_lut243_pm[nd][b];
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
    if (lane == 0) out[row] = (float)acc_i * row_scales[row] * x_scale;
}

static void run_shape(int rows, int cols, int iters) {
    size_t count = (size_t)rows * (size_t)cols;
    size_t bf16_bytes = count * sizeof(uint16_t);
    int n_grp = cols >> 5;
    int n_sg = cols / B243_SG;
    size_t fp4_bytes = (size_t)rows * (size_t)n_grp * 16u;
    size_t fp4_sc_bytes = (size_t)rows * (size_t)n_grp * sizeof(uint16_t);
    size_t b243_bytes = (size_t)rows * (size_t)n_sg * 32u * sizeof(uint32_t);

    uint16_t *w_bf16 = nullptr, *fp4_sc_pure = nullptr, *fp4_sc_x = nullptr;
    uint4 *w_fp4_pure = nullptr, *w_fp4_x = nullptr;
    uint32_t *w_b243 = nullptr;
    float *x = nullptr, *b243_sc = nullptr;
    int *xq_i32 = nullptr;
    float *y_bf16 = nullptr, *y_pure = nullptr, *y_fp4x = nullptr, *y_b243 = nullptr;
    float *y_ref_ht = nullptr, *y_ref_tern = nullptr;

    CUDA_CHECK(cudaMallocManaged(&w_bf16, bf16_bytes));
    CUDA_CHECK(cudaMallocManaged(&w_fp4_pure, fp4_bytes));
    CUDA_CHECK(cudaMallocManaged(&fp4_sc_pure, fp4_sc_bytes));
    CUDA_CHECK(cudaMallocManaged(&w_fp4_x, fp4_bytes));
    CUDA_CHECK(cudaMallocManaged(&fp4_sc_x, fp4_sc_bytes));
    CUDA_CHECK(cudaMallocManaged(&w_b243, b243_bytes));
    CUDA_CHECK(cudaMallocManaged(&b243_sc, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&x, (size_t)cols * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&xq_i32, (size_t)(cols >> 2) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&y_bf16, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_pure, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_fp4x, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMallocManaged(&y_b243, (size_t)rows * sizeof(float)));

    y_ref_ht = (float *)calloc((size_t)rows, sizeof(float));
    y_ref_tern = (float *)calloc((size_t)rows, sizeof(float));
    int est_cap = (int)(count / 100) + rows + 1024;
    int *row_ptr = nullptr;
    uint16_t *out_col = nullptr;
    float *out_val = nullptr;
    CUDA_CHECK(cudaMallocManaged(&row_ptr, (size_t)(rows + 1) * sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&out_col, (size_t)est_cap * sizeof(uint16_t)));
    CUDA_CHECK(cudaMallocManaged(&out_val, (size_t)est_cap * sizeof(float)));

    /* Activation vector + symmetric INT8 quantization for B243-DP4A */
    float x_amax = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float xv = u01_from_u64(splitmix64((uint64_t)c + 4242ULL)) * 2.0f - 1.0f;
        x[c] = xv;
        if (fabsf(xv) > x_amax) x_amax = fabsf(xv);
    }
    float x_scale = x_amax / 127.0f;
    float inv_xs = (x_scale > 0.0f) ? (1.0f / x_scale) : 0.0f;
    for (int c4 = 0; c4 < (cols >> 2); ++c4) {
        uint32_t packed = 0u;
        for (int k = 0; k < 4; ++k) {
            int q = (int)lrintf(x[c4 * 4 + k] * inv_xs);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            packed |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * k);
        }
        xq_i32[c4] = (int)packed;
    }

    const float OUT_THRESH = 2.0f;
    int nnz = 0;
    uint8_t *trits = (uint8_t *)malloc((size_t)cols);
    float *w_row = (float *)malloc((size_t)cols * sizeof(float));

    for (int r = 0; r < rows; ++r) {
        row_ptr[r] = nnz;
        double ref_ht = 0.0;
        double ref_tern = 0.0;
        double abs_sum = 0.0;

        for (int c = 0; c < cols; ++c) {
            uint64_t h = splitmix64((uint64_t)r * (uint64_t)cols + (uint64_t)c + 1337ULL);
            float w = u01_from_u64(h) * 2.0f - 1.0f;
            if ((h % 1000ULL) < 3ULL) {
                float mag = 25.0f + 35.0f * u01_from_u64(splitmix64(h ^ 0x55AAULL));
                w = ((h & 1ULL) != 0ULL) ? mag : -mag;
            }
            w_row[c] = w;
            w_bf16[(size_t)r * (size_t)cols + (size_t)c] = f32_to_bf16_rn(w);
            ref_ht += (double)w * (double)x[c];
            abs_sum += fabs((double)w);
        }
        y_ref_ht[r] = (float)ref_ht;

        /* Pack pure-FP4 and XENO-FP4X (per-32 micro-scales + inline CSR outliers) */
        for (int g = 0; g < n_grp; ++g) {
            float amax_all = 0.0f, amax_blk = 0.0f;
            int cb = g << 5;
            for (int i = 0; i < 32; ++i) {
                float av = fabsf(w_row[cb + i]);
                if (av > amax_all) amax_all = av;
                if (av <= OUT_THRESH && av > amax_blk) amax_blk = av;
            }
            uint16_t s16_p = f32_to_bf16_rn(amax_all / 6.0f);
            uint16_t s16_x = f32_to_bf16_rn(amax_blk / 6.0f);
            float sc_p = bf16_to_f32(s16_p);
            float sc_x = bf16_to_f32(s16_x);
            fp4_sc_pure[(size_t)r * (size_t)n_grp + (size_t)g] = s16_p;
            fp4_sc_x[(size_t)r * (size_t)n_grp + (size_t)g] = s16_x;

            uint32_t wp_p[4] = {0, 0, 0, 0};
            uint32_t wp_x[4] = {0, 0, 0, 0};
            for (int i = 0; i < 32; ++i) {
                float w = w_row[cb + i];
                uint8_t qp = quant_e2m1_host(w, sc_p);
                uint8_t qx = 0u;
                if (fabsf(w) > OUT_THRESH && nnz < est_cap) {
                    out_col[nnz] = (uint16_t)(cb + i);
                    out_val[nnz] = w;
                    nnz++;
                } else {
                    qx = quant_e2m1_host(w, sc_x);
                }
                int wi = i >> 3;
                int sh = (i & 7) << 2;
                wp_p[wi] |= ((uint32_t)qp) << sh;
                wp_x[wi] |= ((uint32_t)qx) << sh;
            }
            w_fp4_pure[(size_t)r * (size_t)n_grp + (size_t)g] = make_uint4(wp_p[0], wp_p[1], wp_p[2], wp_p[3]);
            w_fp4_x[(size_t)r * (size_t)n_grp + (size_t)g] = make_uint4(wp_x[0], wp_x[1], wp_x[2], wp_x[3]);
        }

        /* Pack XENO-B243-DP4A (1.58-bit absmean ternary, 5-plane 640-weight super-groups) */
        float gamma = (float)(abs_sum / (double)cols);
        float inv_g = (gamma > 1e-12f) ? (1.0f / gamma) : 0.0f;
        b243_sc[r] = gamma;
        for (int c = 0; c < cols; ++c) {
            int tv = (int)lrintf(w_row[c] * inv_g);
            if (tv > 1) tv = 1;
            if (tv < -1) tv = -1;
            trits[c] = (uint8_t)(tv + 1); /* 0,1,2 */
            ref_tern += (double)tv * (double)gamma * (double)x[c];
        }
        y_ref_tern[r] = (float)ref_tern;

        uint32_t *brp = w_b243 + (size_t)r * (size_t)n_sg * 32u;
        for (int sg = 0; sg < n_sg; ++sg) {
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t p4 = 0u;
                for (int k = 0; k < 4; ++k) {
                    uint32_t tcode = 0u;
                    for (int nd = 0; nd < 5; ++nd) {
                        int col = sg * B243_SG + nd * 128 + lane * 4 + k;
                        tcode = tcode * 3u + trits[col];
                    }
                    uint8_t byte = (uint8_t)((tcode * 256u + 242u) / 243u);
                    p4 |= ((uint32_t)byte) << (8 * k);
                }
                brp[sg * 32 + lane] = p4;
            }
        }
    }
    row_ptr[rows] = nnz;
    free(trits);
    free(w_row);

    size_t fp4x_bytes = fp4_bytes + fp4_sc_bytes + (size_t)nnz * (sizeof(uint16_t) + sizeof(float));
    int tpb = 256;
    int grid = (rows + (tpb / 32) - 1) / (tpb / 32);

    /* Warmup + correctness */
    k_bf16_gemv<<<grid, tpb>>>(y_bf16, w_bf16, x, rows, cols);
    k_xeno_fp4x_gemv<<<grid, tpb>>>(y_pure, reinterpret_cast<const uint32_t *>(w_fp4_pure), fp4_sc_pure, row_ptr, out_col, out_val, x, rows, cols, 0);
    k_xeno_fp4x_gemv<<<grid, tpb>>>(y_fp4x, reinterpret_cast<const uint32_t *>(w_fp4_x), fp4_sc_x, row_ptr, out_col, out_val, x, rows, cols, 1);
    k_xeno_b243_dp4a_gemv<<<grid, tpb>>>(y_b243, w_b243, b243_sc, xq_i32, x_scale, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());

    double cos_pure = cosine_sim(y_pure, y_ref_ht, rows);
    double cos_fp4x = cosine_sim(y_fp4x, y_ref_ht, rows);
    double cos_b243 = cosine_sim(y_b243, y_ref_tern, rows);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float ms_bf16 = 0.0f, ms_pure = 0.0f, ms_fp4x = 0.0f, ms_b243 = 0.0f;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_bf16_gemv<<<grid, tpb>>>(y_bf16, w_bf16, x, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_bf16, ev0, ev1)); ms_bf16 /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_xeno_fp4x_gemv<<<grid, tpb>>>(y_pure, reinterpret_cast<const uint32_t *>(w_fp4_pure), fp4_sc_pure, row_ptr, out_col, out_val, x, rows, cols, 0);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_pure, ev0, ev1)); ms_pure /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_xeno_fp4x_gemv<<<grid, tpb>>>(y_fp4x, reinterpret_cast<const uint32_t *>(w_fp4_x), fp4_sc_x, row_ptr, out_col, out_val, x, rows, cols, 1);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_fp4x, ev0, ev1)); ms_fp4x /= (float)iters;

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) k_xeno_b243_dp4a_gemv<<<grid, tpb>>>(y_b243, w_b243, b243_sc, xq_i32, x_scale, rows, cols);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_b243, ev0, ev1)); ms_b243 /= (float)iters;

    double bf16_gbs = (double)bf16_bytes / ((double)ms_bf16 * 1e6);
    double fp4x_eff = (double)bf16_bytes / ((double)ms_fp4x * 1e6);
    double b243_raw = (double)b243_bytes / ((double)ms_b243 * 1e6);
    double b243_eff = (double)bf16_bytes / ((double)ms_b243 * 1e6);
    double fp4x_bpp = 8.0 * (double)fp4x_bytes / (double)count;

    printf("[SHAPE %dx%d] BF16=%.3fms (%.1f GB/s)\n", rows, cols, ms_bf16, bf16_gbs);
    printf("  pure-FP4  (4.50 bpp): %.3fms (%.2fx BF16) | cos=%.6f\n", ms_pure, ms_bf16 / ms_pure, cos_pure);
    printf("  XENO-FP4X (%.2f bpp, nnz=%d %.3f%%): %.3fms (%.1f eff-GB/s, %.2fx BF16) | cos=%.6f\n",
           fp4x_bpp, nnz, 100.0 * (double)nnz / (double)count, ms_fp4x, fp4x_eff, ms_bf16 / ms_fp4x, cos_fp4x);
    printf("  B243-DP4A (1.60 bpp): %.3fms (%.1f raw-GB/s, %.1f eff-GB/s, %.2fx BF16) | cos=%.6f\n",
           ms_b243, b243_raw, b243_eff, ms_bf16 / ms_b243, cos_b243);

    if (cos_fp4x <= 0.999 || cos_fp4x <= cos_pure || cos_b243 <= 0.999) {
        fprintf(stderr, "FAIL: cos_fp4x=%.6f cos_pure=%.6f cos_b243=%.6f\n",
                cos_fp4x, cos_pure, cos_b243);
        exit(1);
    }

    free(y_ref_ht); free(y_ref_tern);
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(w_bf16)); CUDA_CHECK(cudaFree(w_fp4_pure)); CUDA_CHECK(cudaFree(fp4_sc_pure));
    CUDA_CHECK(cudaFree(w_fp4_x)); CUDA_CHECK(cudaFree(fp4_sc_x));
    CUDA_CHECK(cudaFree(w_b243)); CUDA_CHECK(cudaFree(b243_sc));
    CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(xq_i32));
    CUDA_CHECK(cudaFree(row_ptr)); CUDA_CHECK(cudaFree(out_col)); CUDA_CHECK(cudaFree(out_val));
    CUDA_CHECK(cudaFree(y_bf16)); CUDA_CHECK(cudaFree(y_pure)); CUDA_CHECK(cudaFree(y_fp4x)); CUDA_CHECK(cudaFree(y_b243));
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== XENO Unified Fast Formats CUDA (FP4X Fused CSR + B243-DP4A) ===\n");
    printf("GPU: %s | sm_%d%d | SMs=%d | mem=%.1f GiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    init_and_selftest_b243();
    run_shape(4480, 4480, 100);
    run_shape(8320, 8320, 60);
    printf("XENO-FAST-FORMATS-CUDA: ALL CHECKS PASS\n");
    return 0;
}
