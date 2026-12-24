/* xeno_v3_cpu.c — C11 reference for .xeno v3 (LFM2) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CRC32C_POLY 0x82F63B78u
#define SEED_V3 0x58454E4F5633ULL
#define M61 ((1ULL << 61) - 1ULL)

static int8_t g_lut243_pm[5][256];
static uint32_t g_crc32c_tbl[256];

static void init_tables(void) {
    for (int b = 0; b < 256; ++b) {
        uint32_t q = (uint32_t)b;
        for (int nd = 0; nd < 5; ++nd) {
            uint32_t d = (q * 3u) >> 8;
            q = (q * 3u) & 255u;
            g_lut243_pm[nd][b] = (int8_t)((int)d - 1);
        }
    }
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ ((c & 1u) ? CRC32C_POLY : 0u);
        g_crc32c_tbl[i] = c;
    }
}

static uint32_t crc32c(const uint8_t *d, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = g_crc32c_tbl[(c ^ d[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static inline uint64_t addmod61(uint64_t a, uint64_t b) { uint64_t r = a + b; if (r >= M61) r -= M61; return r; }
static inline uint64_t mulmod61(uint64_t a, uint64_t b) {
    __uint128_t p = (__uint128_t)a * (__uint128_t)b;
    uint64_t r = (uint64_t)(p & M61) + (uint64_t)(p >> 61);
    if (r >= M61) r -= M61;
    return r;
}
static uint64_t mod61_from_i64(int64_t v) {
    if (v < 0) v = -v;
    return (uint64_t)v % M61;
}
static uint64_t freivalds61_u32(const uint8_t *data, size_t len, uint64_t seed) {
    size_t n = len / 4;
    const uint32_t *w = (const uint32_t *)data;
    uint64_t r = (seed ^ 0x9E3779B97F4A7C15ULL) % M61;
    uint64_t h = 0, pr = 1;
    for (size_t i = 0; i < n; ++i) {
        h = (h + (uint64_t)(w[i] + 1u) * pr) % M61;
        pr = mulmod61(pr, r);
    }
    return h;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline size_t bpr_v2(size_t cols) { return (cols + 4u) / 5u; }

static void b243_v2_gemv(float *out, const uint8_t *pk, const float *sc,
                         const int8_t *xq, float xscale, int rows, int cols) {
    size_t bpr = bpr_v2((size_t)cols);
    int full = cols / 5, rem = cols - full * 5;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *rp = pk + (size_t)r * bpr;
        int acc = 0;
        for (int bi = 0; bi < full; ++bi) {
            uint8_t b = rp[bi];
            int c0 = bi * 5;
            acc += (int)g_lut243_pm[0][b] * (int)xq[c0 + 0];
            acc += (int)g_lut243_pm[1][b] * (int)xq[c0 + 1];
            acc += (int)g_lut243_pm[2][b] * (int)xq[c0 + 2];
            acc += (int)g_lut243_pm[3][b] * (int)xq[c0 + 3];
            acc += (int)g_lut243_pm[4][b] * (int)xq[c0 + 4];
        }
        if (rem > 0) {
            uint8_t b = rp[full];
            int c0 = full * 5;
            for (int k = 0; k < rem; ++k) acc += (int)g_lut243_pm[k][b] * (int)xq[c0 + k];
        }
        out[r] = (float)acc * sc[r] * xscale;
    }
}

static float quant_act_i8(int8_t *xq, const float *x, int cols) {
    float amax = 0.0f;
    for (int i = 0; i < cols; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }
    float sc = amax / 127.0f;
    float inv = (sc > 1.0e-12f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < cols; ++i) {
        int q = (int)lrintf(x[i] * inv);
        if (q > 127) q = 127; if (q < -127) q = -127;
        xq[i] = (int8_t)q;
    }
    return sc;
}

static void rmsnorm(float *out, const float *x, const float *g, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
}

static void rope_rotate_half(float *v, int nh, int hd, int pos, float theta) {
    int half = hd / 2;
    for (int h = 0; h < nh; ++h) {
        float *vh = v + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; ++i) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
            float ang = (float)pos * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float x0 = vh[i], x1 = vh[i + half];
            vh[i] = x0 * cs - x1 * sn;
            vh[i + half] = x1 * cs + x0 * sn;
        }
    }
}

static void lm_head_bf16(float *logits, const uint16_t *emb, const float *h, int V, int D) {
    for (int r = 0; r < V; ++r) {
        const uint16_t *wr = emb + (size_t)r * (size_t)D;
        double acc = 0.0;
        for (int c = 0; c < D; ++c) acc += (double)bf16_to_f32(wr[c]) * (double)h[c];
        logits[r] = (float)acc;
    }
}

static int argmax_cpu(const float *v, int n) {
    int bi = 0; float bv = v[0];
    for (int i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; bi = i; }
    return bi;
}

typedef struct {
    char     magic[8];
    uint32_t V, D, L, H, KVH, F, max_seq, profile, flags, crc;
    float    eps, theta;
    uint64_t f61, payload_bytes;
    uint32_t n_attn, n_conv, conv_kernel, hd, loop_start, loop_end, n_loop_iters, reserved;
    uint32_t ltypes_off;
    uint32_t r0, r1, r2, r3, r4;
} HdrV3;
_Static_assert(sizeof(HdrV3) == 128, "HdrV3");

typedef struct {
    int ltype;
    const float *op_norm;
    const float *q_sc, *k_sc, *v_sc; const uint8_t *q_pk, *k_pk, *v_pk;
    const float *q_ln, *k_ln;
    const float *in_sc, *out_sc; const uint8_t *in_pk, *out_pk;
    const float *cw;
    const float *ffn_norm;
    const float *g_sc, *u_sc, *d_sc; const uint8_t *g_pk, *u_pk, *d_pk;
} LV3;

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.xeno tokens_csv steps\n", argv[0]); return 1; }
    const char *path = argv[1];
    const char *csv = argc > 2 ? argv[2] : "1";
    int steps = argc > 3 ? atoi(argv[3]) : 8;
    init_tables();
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open"); return 1; }
    fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    HdrV3 h; memcpy(&h, buf, sizeof(h));
    if (memcmp(h.magic, "XENOV3\0\0", 8) != 0) { fprintf(stderr, "bad magic\n"); return 1; }
    const uint8_t *base = buf + 128;
    if ((size_t)fsz - 128 != (size_t)h.payload_bytes) { fprintf(stderr, "payload size mismatch\n"); return 1; }
    uint32_t crc = crc32c(base, (size_t)h.payload_bytes);
    uint64_t f61 = freivalds61_u32(base, (size_t)h.payload_bytes, SEED_V3);
    printf("V3 crc=%08x/%08x %s f61=%016llx/%016llx %s\n", crc, h.crc, crc == h.crc ? "OK" : "BAD",
           (unsigned long long)f61, (unsigned long long)h.f61, f61 == h.f61 ? "OK" : "BAD");
    if (crc != h.crc || f61 != h.f61) return 2;

    int V = (int)h.V, D = (int)h.D, L = (int)h.L, H = (int)h.H, KVH = (int)h.KVH, F = (int)h.F;
    int hd = (int)h.hd, kvD = KVH * hd, ck = (int)h.conv_kernel;
    size_t bprD = bpr_v2((size_t)D), bprF = bpr_v2((size_t)F);
    const uint16_t *tok_emb = (const uint16_t *)base;
    const uint8_t *p = base + (size_t)V * (size_t)D * sizeof(uint16_t);
    const float *emb_norm_head = NULL;
    if (h.flags & 8u) { emb_norm_head = (const float *)p; p += (size_t)D * sizeof(float); }
    LV3 *lay = (LV3 *)calloc((size_t)L, sizeof(LV3));
    const uint32_t *ltypes = (const uint32_t *)(base + h.ltypes_off);
    for (int l = 0; l < L; ++l) {
        LV3 *lv = &lay[l];
        lv->ltype = (int)ltypes[l];
        if (lv->ltype == 1) {
            lv->op_norm = (const float *)p; p += (size_t)D * sizeof(float);
            lv->in_sc = (const float *)p; p += (size_t)(3 * D) * sizeof(float);
            lv->in_pk = p; p += (size_t)(3 * D) * bprD;
            lv->cw = (const float *)p; p += (size_t)D * (size_t)ck * sizeof(float);
            lv->out_sc = (const float *)p; p += (size_t)D * sizeof(float);
            lv->out_pk = p; p += (size_t)D * bprD;
        } else {
            lv->op_norm = (const float *)p; p += (size_t)D * sizeof(float);
            lv->q_sc = (const float *)p; p += (size_t)D * sizeof(float); lv->q_pk = p; p += (size_t)D * bprD;
            lv->k_sc = (const float *)p; p += (size_t)kvD * sizeof(float); lv->k_pk = p; p += (size_t)kvD * bprD;
            lv->v_sc = (const float *)p; p += (size_t)kvD * sizeof(float); lv->v_pk = p; p += (size_t)kvD * bprD;
            if (h.flags & 4u) { lv->q_ln = (const float *)p; p += (size_t)hd * sizeof(float); lv->k_ln = (const float *)p; p += (size_t)hd * sizeof(float); }
            lv->out_sc = (const float *)p; p += (size_t)D * sizeof(float); lv->out_pk = p; p += (size_t)D * bprD;
        }
        lv->ffn_norm = (const float *)p; p += (size_t)D * sizeof(float);
        lv->g_sc = (const float *)p; p += (size_t)F * sizeof(float); lv->g_pk = p; p += (size_t)F * bprD;
        lv->u_sc = (const float *)p; p += (size_t)F * sizeof(float); lv->u_pk = p; p += (size_t)F * bprD;
        lv->d_sc = (const float *)p; p += (size_t)D * sizeof(float); lv->d_pk = p; p += (size_t)D * bprF;
    }
    const float *final_norm = (const float *)p; p += (size_t)D * sizeof(float);
    const uint16_t *lm_head = (h.flags & 1u) ? (const uint16_t *)p : tok_emb;
    printf("mapped payload_end_offset=%zu payload_bytes=%llu ltypes_off=%u\n",
           (size_t)(p - base), (unsigned long long)h.payload_bytes, h.ltypes_off);
    (void)emb_norm_head;

    int ncv = ck; /* full kernel history: st[0]=t-(ck-1) .. st[ck-1]=t */
    float *conv_state = (float *)calloc((size_t)L * (size_t)D * (size_t)ncv, sizeof(float));
    float *k_cache = (float *)calloc((size_t)L * (size_t)KVH * (size_t)h.max_seq * (size_t)hd, sizeof(float));
    float *v_cache = (float *)calloc((size_t)L * (size_t)KVH * (size_t)h.max_seq * (size_t)hd, sizeof(float));
    float *x = (float *)calloc((size_t)D, 4), *hh = (float *)calloc((size_t)D, 4);
    float *q = (float *)calloc((size_t)D, 4), *k = (float *)calloc((size_t)kvD, 4), *v = (float *)calloc((size_t)kvD, 4);
    float *att = (float *)calloc((size_t)D, 4), *proj = (float *)calloc((size_t)D, 4);
    float *bcx = (float *)calloc((size_t)(3 * D), 4), *cstate = (float *)calloc((size_t)D, 4);
    float *gate = (float *)calloc((size_t)F, 4), *up = (float *)calloc((size_t)F, 4), *logits = (float *)calloc((size_t)V, 4);
    float *scores = (float *)calloc((size_t)h.max_seq, 4);
    int8_t *xq = (int8_t *)calloc((size_t)(F > 3 * D ? F : 3 * D), 1);

    int plen = 0; int prompt[256];
    const char *s = csv;
    while (*s && plen < 256) {
        prompt[plen++] = atoi(s);
        const char *c = strchr(s, ','); if (!c) break; s = c + 1;
    }
    int total = plen + steps - 1;
    int cur = prompt[0];
    printf("GENERATED:");
    for (int pos = 0; pos < total; ++pos) {
        if (pos < plen) cur = prompt[pos];
        const uint16_t *te = tok_emb + (size_t)cur * (size_t)D;
        for (int i = 0; i < D; ++i) x[i] = bf16_to_f32(te[i]);
        for (int l = 0; l < L; ++l) {
            LV3 *lv = &lay[l];
            rmsnorm(hh, x, lv->op_norm, D, h.eps);
            float xsc = quant_act_i8(xq, hh, D);
            if (lv->ltype == 1) {
                b243_v2_gemv(bcx, lv->in_pk, lv->in_sc, xq, xsc, 3 * D, D);
                const float *Bv = bcx, *Cv = bcx + D, *xv = bcx + 2 * D;
                float *cs = conv_state + (size_t)l * (size_t)D * (size_t)ncv;
                for (int i = 0; i < D; ++i) {
                    float *st = cs + (size_t)i * (size_t)ncv;
                    float hx = Bv[i] * xv[i];
                    for (int t = 0; t < ncv - 1; ++t) st[t] = st[t + 1];
                    st[ncv - 1] = hx;
                    float conv_out = 0.0f;
                    for (int k2 = 0; k2 < ck; ++k2)
                        conv_out += lv->cw[(size_t)i * (size_t)ck + (size_t)k2] * st[k2];
                    cstate[i] = Cv[i] * conv_out;
                }
                xsc = quant_act_i8(xq, cstate, D);
                b243_v2_gemv(proj, lv->out_pk, lv->out_sc, xq, xsc, D, D);
                for (int i = 0; i < D; ++i) x[i] += proj[i];
            } else {
                b243_v2_gemv(q, lv->q_pk, lv->q_sc, xq, xsc, D, D);
                b243_v2_gemv(k, lv->k_pk, lv->k_sc, xq, xsc, kvD, D);
                b243_v2_gemv(v, lv->v_pk, lv->v_sc, xq, xsc, kvD, D);
                if (lv->q_ln) {
                    for (int hh2 = 0; hh2 < H; ++hh2) {
                        float *qh = q + (size_t)hh2 * hd;
                        float ss = 0.0f; for (int d = 0; d < hd; ++d) ss += qh[d] * qh[d];
                        float inv = 1.0f / sqrtf(ss / (float)hd + h.eps);
                        for (int d = 0; d < hd; ++d) qh[d] = qh[d] * inv * lv->q_ln[d];
                    }
                    for (int hh2 = 0; hh2 < KVH; ++hh2) {
                        float *kh = k + (size_t)hh2 * hd;
                        float ss = 0.0f; for (int d = 0; d < hd; ++d) ss += kh[d] * kh[d];
                        float inv = 1.0f / sqrtf(ss / (float)hd + h.eps);
                        for (int d = 0; d < hd; ++d) kh[d] = kh[d] * inv * lv->k_ln[d];
                    }
                }
                rope_rotate_half(q, H, hd, pos, h.theta);
                rope_rotate_half(k, KVH, hd, pos, h.theta);
                float *kc = k_cache + (size_t)l * KVH * (size_t)h.max_seq * hd;
                float *vc = v_cache + (size_t)l * KVH * (size_t)h.max_seq * hd;
                for (int kvh = 0; kvh < KVH; ++kvh) {
                    memcpy(kc + ((size_t)kvh * h.max_seq + pos) * hd, k + (size_t)kvh * hd, (size_t)hd * 4);
                    memcpy(vc + ((size_t)kvh * h.max_seq + pos) * hd, v + (size_t)kvh * hd, (size_t)hd * 4);
                }
                int rep = H / KVH; float inv_sq = 1.0f / sqrtf((float)hd);
                for (int hh2 = 0; hh2 < H; ++hh2) {
                    int kvh = hh2 / rep;
                    const float *qh = q + (size_t)hh2 * hd;
                    const float *kh = kc + (size_t)kvh * h.max_seq * hd;
                    const float *vh = vc + (size_t)kvh * h.max_seq * hd;
                    float mx = -3.4e38f;
                    for (int t = 0; t <= pos; ++t) { float dsum = 0; for (int d = 0; d < hd; ++d) dsum += qh[d] * kh[(size_t)t * hd + d]; scores[t] = dsum * inv_sq; if (scores[t] > mx) mx = scores[t]; }
                    float den = 0; for (int t = 0; t <= pos; ++t) { scores[t] = expf(scores[t] - mx); den += scores[t]; }
                    float invd = 1.0f / den; float *ao = att + (size_t)hh2 * hd;
                    for (int d = 0; d < hd; ++d) ao[d] = 0.0f;
                    for (int t = 0; t <= pos; ++t) { float wt = scores[t] * invd; for (int d = 0; d < hd; ++d) ao[d] += wt * vh[(size_t)t * hd + d]; }
                }
                xsc = quant_act_i8(xq, att, D);
                b243_v2_gemv(proj, lv->out_pk, lv->out_sc, xq, xsc, D, D);
                for (int i = 0; i < D; ++i) x[i] += proj[i];
            }
            rmsnorm(hh, x, lv->ffn_norm, D, h.eps);
            xsc = quant_act_i8(xq, hh, D);
            b243_v2_gemv(gate, lv->g_pk, lv->g_sc, xq, xsc, F, D);
            b243_v2_gemv(up, lv->u_pk, lv->u_sc, xq, xsc, F, D);
            for (int i = 0; i < F; ++i) { float gv = gate[i]; gate[i] = (gv / (1.0f + expf(-gv))) * up[i]; }
            xsc = quant_act_i8(xq, gate, F);
            b243_v2_gemv(proj, lv->d_pk, lv->d_sc, xq, xsc, D, F);
            for (int i = 0; i < D; ++i) x[i] += proj[i];
        }
        rmsnorm(hh, x, final_norm, D, h.eps);
        if (pos >= plen - 1) {
            lm_head_bf16(logits, lm_head, hh, V, D);
            cur = argmax_cpu(logits, V);
            printf(" %d", cur);
            if (pos == plen - 1) {
                /* print top-6 */
                for (int r=0;r<6;r++){int bi=0; float bv=-1e30f; for(int i=0;i<V;i++) if(logits[i]>bv){bv=logits[i];bi=i;} printf(" [%d:%.2f]",bi,bv); logits[bi]=-1e30f;} printf(" FINAL"); fflush(stdout);}
        }
    }
    printf("\n");
    return 0;
}
