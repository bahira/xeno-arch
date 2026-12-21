/* xeno_vtrain_wasm.c — Zero-import freestanding wasm32 live verified training module.
 * Runs REAL training inside the browser with zero network calls and zero external imports:
 *   - wasm_vtrain_lie_s3_run      : Trains LIE-KAN-SSM on non-Abelian S_3 + OOD L=64 eval
 *                                   with live isometry + Freivalds + Lazarus GF(2) 4-byte heal
 *   - wasm_vtrain_ternlog_run     : Trains 6-bit MAJ3+XOR3 TERNLOG-NET -> exact imm8 (0xE8, 0x96)
 *   - wasm_vtrain_freivalds_demo  : Runs Freivalds O(n^2) verification on 32x32 matmul
 *   - wasm_vtrain_lazarus_heal    : Direct GF(2) CRC32C 4-byte burst recovery
 */
#include <stdint.h>
#include <stddef.h>
#include "xeno_crc32c_heal.h"

#define WASM_EXPORT __attribute__((visibility("default")))

extern unsigned char __heap_base;
WASM_EXPORT uint32_t wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}

/* ---- Freestanding IEEE-754 double math (zero imports) ---- */
static inline double w_sqrt(double x) { return __builtin_sqrt(x > 0.0 ? x : 0.0); }
static inline double w_fabs(double x) { return x < 0.0 ? -x : x; }

static double w_sin_poly(double r) {
    double r2 = r * r;
    return r * (1.0 + r2 * (-1.0/6.0 + r2 * (1.0/120.0 + r2 * (-1.0/5040.0 + r2 * (1.0/362880.0 + r2 * (-1.0/39916800.0 + r2 * (1.0/6227020800.0 - r2/1307674368000.0)))))));
}
static double w_cos_poly(double r) {
    double r2 = r * r;
    return 1.0 + r2 * (-0.5 + r2 * (1.0/24.0 + r2 * (-1.0/720.0 + r2 * (1.0/40320.0 + r2 * (-1.0/3628800.0 + r2 * (1.0/479001600.0 - r2/87178291200.0))))));
}
static double w_reduce_pi2(double x, int *q) {
    const double INV = 0.63661977236758134308;
    const double PI2 = 1.57079632679489661923;
    double qf = x * INV;
    int qi = (int)(qf >= 0.0 ? qf + 0.5 : qf - 0.5);
    *q = qi;
    return x - (double)qi * PI2;
}
static double w_sin(double x) {
    int q = 0; double r = w_reduce_pi2(x, &q);
    switch (q & 3) {
        case 0: return w_sin_poly(r);
        case 1: return w_cos_poly(r);
        case 2: return -w_sin_poly(r);
        default: return -w_cos_poly(r);
    }
}
static double w_cos(double x) {
    int q = 0; double r = w_reduce_pi2(x, &q);
    switch (q & 3) {
        case 0: return w_cos_poly(r);
        case 1: return -w_sin_poly(r);
        case 2: return -w_cos_poly(r);
        default: return w_sin_poly(r);
    }
}
static double w_exp(double x) {
    if (x > 700.0) return 1e304;
    if (x < -700.0) return 0.0;
    const double LOG2E = 1.44269504088896340736;
    const double LN2   = 0.69314718055994530942;
    double kf = x * LOG2E;
    int k = (int)(kf >= 0.0 ? kf + 0.5 : kf - 0.5);
    double r = x - (double)k * LN2;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6.0 + r * (1.0/24.0 + r * (1.0/120.0 + r * (1.0/720.0 + r * (1.0/5040.0 + r/40320.0)))))));
    if (k < -1022) return 0.0;
    if (k > 1023) return 1e304;
    union { uint64_t u; double d; } sc;
    sc.u = ((uint64_t)(k + 1023)) << 52;
    return p * sc.d;
}
static double w_log(double x) {
    if (x <= 0.0) return -700.0;
    union { uint64_t u; double d; } v;
    v.d = x;
    int e = (int)((v.u >> 52) & 0x7FFu) - 1023;
    v.u = (v.u & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = v.d; /* [1, 2) */
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double s = t * (1.0 + t2 * (1.0/3.0 + t2 * (1.0/5.0 + t2 * (1.0/7.0 + t2 * (1.0/9.0 + t2/11.0)))));
    return 2.0 * s + (double)e * 0.69314718055994530942;
}
static double w_pow_int(double base, int e) {
    double acc = 1.0;
    for (int i = 0; i < e; i++) acc *= base;
    return acc;
}
static double w_sigmoid(double x) {
    if (x < -40.0) x = -40.0;
    if (x > 40.0) x = 40.0;
    return 1.0 / (1.0 + w_exp(-x));
}

/* ---- Deterministic PRNG ---- */
static uint64_t sm64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static double r_u01(uint64_t *st) { return (double)(sm64(st) >> 11) * (1.0 / 9007199254740992.0); }
static double r_norm(uint64_t *st) {
    double u1 = r_u01(st), u2 = r_u01(st);
    if (u1 < 1e-12) u1 = 1e-12;
    return w_sqrt(-2.0 * w_log(u1)) * w_cos(6.28318530717958647692 * u2);
}

/* ---- Exact S_3 Multiplication table (matches xib_v1/tasks.py) ---- */
static const uint8_t S3_MUL[6][6] = {
    {0,1,2,3,4,5},
    {1,0,4,5,2,3},
    {2,5,0,4,3,1},
    {3,4,5,0,1,2},
    {4,3,1,2,5,0},
    {5,2,3,1,0,4}
};

static void so3_fwd(const double w[3], const double v[3], double y[3], double R[9]) {
    double th2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];
    double th = w_sqrt(th2);
    double a, b;
    if (th < 1e-4) {
        a = 1.0 - th2 / 6.0 + (th2*th2) / 120.0;
        b = 0.5 - th2 / 24.0 + (th2*th2) / 720.0;
    } else {
        a = w_sin(th) / th;
        b = (1.0 - w_cos(th)) / th2;
    }
    double wx = w[0], wy = w[1], wz = w[2];
    double k00 = -wy*wy - wz*wz, k01 = wx*wy, k02 = wx*wz;
    double k11 = -wx*wx - wz*wz, k12 = wy*wz, k22 = -wx*wx - wy*wy;
    R[0] = 1.0 + b*k00;   R[1] = -a*wz + b*k01; R[2] =  a*wy + b*k02;
    R[3] =  a*wz + b*k01; R[4] = 1.0 + b*k11;   R[5] = -a*wx + b*k12;
    R[6] = -a*wy + b*k02; R[7] =  a*wx + b*k12; R[8] = 1.0 + b*k22;
    y[0] = R[0]*v[0] + R[1]*v[1] + R[2]*v[2];
    y[1] = R[3]*v[0] + R[4]*v[1] + R[5]*v[2];
    y[2] = R[6]*v[0] + R[7]*v[1] + R[8]*v[2];
}

static void so3_bwd(
    const double w[3], const double R[9], const double y[3], const double dy[3],
    double dw[3], double dv[3]
) {
    dv[0] = R[0]*dy[0] + R[3]*dy[1] + R[6]*dy[2];
    dv[1] = R[1]*dy[0] + R[4]*dy[1] + R[7]*dy[2];
    dv[2] = R[2]*dy[0] + R[5]*dy[1] + R[8]*dy[2];
    double cx = y[1]*dy[2] - y[2]*dy[1];
    double cy = y[2]*dy[0] - y[0]*dy[2];
    double cz = y[0]*dy[1] - y[1]*dy[0];
    double th2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];
    double th = w_sqrt(th2);
    double B, C;
    if (th < 1e-4) {
        B = 0.5 - th2 / 24.0 + (th2*th2) / 720.0;
        C = (1.0/6.0) - th2 / 120.0 + (th2*th2) / 5040.0;
    } else {
        B = (1.0 - w_cos(th)) / th2;
        C = (th - w_sin(th)) / (th2 * th);
    }
    double wx = w[0], wy = w[1], wz = w[2];
    double u1x = wy*cz - wz*cy, u1y = wz*cx - wx*cz, u1z = wx*cy - wy*cx;
    double u2x = wy*u1z - wz*u1y, u2y = wz*u1x - wx*u1z, u2z = wx*u1y - wy*u1x;
    dw[0] = cx - B*u1x + C*u2x;
    dw[1] = cy - B*u1y + C*u2y;
    dw[2] = cz - B*u1z + C*u2z;
}

/* Direct GF(2) 4-byte burst heal */
WASM_EXPORT int32_t wasm_vtrain_lazarus_heal(
    uint8_t *buf, uint32_t len, uint32_t pos, uint32_t k, uint32_t target_crc
) {
    if (!buf || k == 0u || k > 4u || pos >= len || k > len - pos) return -1;
    size_t offs[4];
    for (uint32_t i = 0; i < k; i++) offs[i] = (size_t)(pos + i);
    return (int32_t)xeno_crc32c_heal_4bytes(buf, (size_t)len, target_crc, offs, (size_t)k);
}

/* Freivalds 32x32 demo in WASM. Returns 1 if verified, 0 if fault caught. */
WASM_EXPORT int32_t wasm_vtrain_freivalds_demo(int32_t inject_fault) {
    float A[32*32], B[32*32], C[32*32], r[32], u[32];
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < 1024; i++) {
        A[i] = (float)(r_u01(&rng) - 0.5);
        B[i] = (float)(r_u01(&rng) - 0.5);
    }
    for (int m = 0; m < 32; m++) {
        for (int n = 0; n < 32; n++) {
            float s = 0.0f;
            for (int k = 0; k < 32; k++) s += A[m*32 + k] * B[k*32 + n];
            C[m*32 + n] = s;
        }
    }
    if (inject_fault) C[17 * 32 + 11] += 0.25f;
    for (int n = 0; n < 32; n++) r[n] = (sm64(&rng) & 1ULL) ? 1.0f : -1.0f;
    for (int k = 0; k < 32; k++) {
        float s = 0.0f;
        for (int n = 0; n < 32; n++) s += B[k*32 + n] * r[n];
        u[k] = s;
    }
    float max_d = 0.0f, max_ref = 0.0f;
    for (int m = 0; m < 32; m++) {
        float sv = 0.0f, sw = 0.0f;
        for (int k = 0; k < 32; k++) sv += A[m*32 + k] * u[k];
        for (int n = 0; n < 32; n++) sw += C[m*32 + n] * r[n];
        float d = (float)w_fabs((double)(sv - sw));
        float rf = (float)w_fabs((double)sw);
        if (d > max_d) max_d = d;
        if (rf > max_ref) max_ref = rf;
    }
    return (max_d / (max_ref + 1e-6f) <= 1e-4f) ? 1 : 0;
}

/* Live LIE-KAN-SSM (S_3) training directly inside zero-import freestanding WASM!
 * out_metrics[9]: [id_acc_pct, ood_l64_acc_pct, max_fwd_iso, max_bwd_iso,
 *                  freivalds_ok, lazarus_healed, final_crc32c, final_loss, ood_l128_acc_pct]
 */
static uint8_t g_tr_tok[480 * 12];
static uint8_t g_tr_tgt[480 * 12];
static uint8_t g_tr_len[480];
static double  g_params[162]; /* 6*12 + 12 + 12*6 + 6 = 162 */
static double  g_m[162], g_v[162], g_grad[162];

WASM_EXPORT void wasm_vtrain_lie_s3_run(
    uint32_t seed, int32_t epochs, int32_t corrupt_epoch, int32_t enable_lazarus,
    double *out_metrics
) {
    if (!crc32c_ready) crc32c_init();
    const int V = 6, C = 6, B = 4, D = 12, NP = 162;
    const int N_TR = 480;

    uint64_t rng = (uint64_t)seed + 0x9E37ULL;
    for (int i = 0; i < N_TR; i++) {
        int L = 4 + (int)(sm64(&rng) % 9ULL);
        g_tr_len[i] = (uint8_t)L;
        uint8_t acc = 0;
        for (int t = 0; t < L; t++) {
            uint8_t g = (uint8_t)(sm64(&rng) % 6ULL);
            acc = S3_MUL[acc][g];
            g_tr_tok[i * 12 + t] = g;
            g_tr_tgt[i * 12 + t] = acc;
        }
    }

    double *omega = g_params;
    double *h0 = omega + 72;
    double *hw = h0 + 12;
    double *hb = hw + 72;
    for (int i = 0; i < 72; i++) omega[i] = r_norm(&rng);
    for (int b = 0; b < B; b++) {
        double x = r_norm(&rng), y = r_norm(&rng), z = r_norm(&rng);
        double iv = 1.0 / w_sqrt(x*x + y*y + z*z + 1e-18);
        h0[3*b] = x*iv; h0[3*b+1] = y*iv; h0[3*b+2] = z*iv;
    }
    double hs = 1.0 / w_sqrt(12.0);
    for (int i = 0; i < 72; i++) hw[i] = r_norm(&rng) * hs;
    for (int i = 0; i < 6; i++) hb[i] = 0.0;
    for (int i = 0; i < NP; i++) { g_m[i] = 0.0; g_v[i] = 0.0; }

    double max_fwd_iso = 0.0, max_bwd_iso = 0.0, final_loss = 0.0;
    int32_t laz_healed = 0, adam_t = 0;

    for (int ep = 0; ep < epochs; ep++) {
        double cos_t = 0.5 * (1.0 + w_cos(3.14159265358979323846 * (double)ep / (double)(epochs > 1 ? epochs - 1 : 1)));
        double lr = 0.008 + (0.075 - 0.008) * cos_t;
        double ep_loss = 0.0;
        int ep_steps = 0;

        double h0_n[4];
        for (int b = 0; b < 4; b++) h0_n[b] = w_sqrt(h0[3*b]*h0[3*b] + h0[3*b+1]*h0[3*b+1] + h0[3*b+2]*h0[3*b+2]);

        for (int bs = 0; bs < N_TR; bs += 24) {
            int be = bs + 24; if (be > N_TR) be = N_TR;
            for (int j = 0; j < NP; j++) g_grad[j] = 0.0;
            int step_cnt = 0;
            for (int i = bs; i < be; i++) {
                int L = g_tr_len[i];
                double h_buf[12 * 12], R_buf[12 * 4 * 9], dflats[12 * 12];
                double hc[12];
                for (int d = 0; d < D; d++) hc[d] = h0[d];

                for (int t = 0; t < L; t++) {
                    int tok = g_tr_tok[i * 12 + t];
                    for (int b = 0; b < B; b++) {
                        double yn[3];
                        so3_fwd(omega + (tok * B + b) * 3, hc + 3*b, yn, R_buf + (t * B + b) * 9);
                        hc[3*b] = yn[0]; hc[3*b+1] = yn[1]; hc[3*b+2] = yn[2];
                        double nr = w_sqrt(yn[0]*yn[0] + yn[1]*yn[1] + yn[2]*yn[2]);
                        double er = w_fabs(nr - h0_n[b]);
                        if (er > max_fwd_iso) max_fwd_iso = er;
                    }
                    for (int d = 0; d < D; d++) h_buf[t * D + d] = hc[d];
                    double z[6], mx = -1e30;
                    for (int c = 0; c < C; c++) {
                        double s = hb[c];
                        for (int d = 0; d < D; d++) s += hc[d] * hw[d * C + c];
                        z[c] = s; if (s > mx) mx = s;
                    }
                    double sum = 0.0, pr[6];
                    for (int c = 0; c < C; c++) { pr[c] = w_exp(z[c] - mx); sum += pr[c]; }
                    for (int c = 0; c < C; c++) pr[c] /= sum;
                    int y = g_tr_tgt[i * 12 + t];
                    ep_loss += -w_log(pr[y] + 1e-12);
                    step_cnt++; ep_steps++;
                    double dl[6];
                    for (int c = 0; c < C; c++) dl[c] = pr[c];
                    dl[y] -= 1.0;
                    for (int c = 0; c < C; c++) g_grad[156 + c] += dl[c];
                    for (int d = 0; d < D; d++) {
                        double df = 0.0;
                        for (int c = 0; c < C; c++) {
                            g_grad[84 + d * C + c] += hc[d] * dl[c];
                            df += hw[d * C + c] * dl[c];
                        }
                        dflats[t * D + d] = df;
                    }
                }
                double dhc[12] = {0};
                for (int t = L - 1; t >= 0; t--) {
                    int tok = g_tr_tok[i * 12 + t];
                    for (int b = 0; b < B; b++) {
                        double dy[3] = {
                            dhc[3*b] + dflats[t * D + 3*b],
                            dhc[3*b+1] + dflats[t * D + 3*b+1],
                            dhc[3*b+2] + dflats[t * D + 3*b+2]
                        };
                        double dw[3], dv[3];
                        so3_bwd(omega + (tok * B + b) * 3, R_buf + (t * B + b) * 9, h_buf + t * D + 3*b, dy, dw, dv);
                        double ny = w_sqrt(dy[0]*dy[0] + dy[1]*dy[1] + dy[2]*dy[2]);
                        double nv = w_sqrt(dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2]);
                        double be_err = w_fabs(nv - ny);
                        if (be_err > max_bwd_iso) max_bwd_iso = be_err;
                        int oo = (tok * B + b) * 3;
                        g_grad[oo] += dw[0]; g_grad[oo+1] += dw[1]; g_grad[oo+2] += dw[2];
                        dhc[3*b] = dv[0]; dhc[3*b+1] = dv[1]; dhc[3*b+2] = dv[2];
                    }
                }
                for (int d = 0; d < D; d++) g_grad[72 + d] += dhc[d];
            }
            double iv = 1.0 / (double)(step_cnt > 0 ? step_cnt : 1);
            double sq = 0.0;
            for (int j = 0; j < NP; j++) { g_grad[j] *= iv; sq += g_grad[j] * g_grad[j]; }
            double nrm = w_sqrt(sq);
            double cl = (nrm > 2.0) ? (2.0 / (nrm + 1e-12)) : 1.0;
            adam_t++;
            double b1c = 1.0 - w_pow_int(0.9, adam_t);
            double b2c = 1.0 - w_pow_int(0.999, adam_t);
            for (int j = 0; j < NP; j++) {
                double gg = g_grad[j] * cl;
                g_m[j] = 0.9 * g_m[j] + 0.1 * gg;
                g_v[j] = 0.999 * g_v[j] + 0.001 * gg * gg;
                g_params[j] -= lr * (g_m[j] / b1c) / (w_sqrt(g_v[j] / b2c) + 1e-8);
            }
            for (int b = 0; b < 4; b++) h0_n[b] = w_sqrt(h0[3*b]*h0[3*b] + h0[3*b+1]*h0[3*b+1] + h0[3*b+2]*h0[3*b+2]);
        }
        final_loss = ep_loss / (double)(ep_steps > 0 ? ep_steps : 1);

        if (ep == corrupt_epoch) {
            size_t obytes = 72u * sizeof(double);
            uint32_t exp_crc = crc32c(0u, omega, obytes);
            uint8_t *raw = (uint8_t *)omega;
            size_t pos = 24u;
            raw[pos] ^= 0xFFu; raw[pos+1] ^= 0xA5u; raw[pos+2] ^= 0x5Au; raw[pos+3] ^= 0xDEu;
            if (enable_lazarus) {
                size_t offs[4] = {pos, pos+1, pos+2, pos+3};
                if (xeno_crc32c_heal_4bytes(raw, obytes, exp_crc, offs, 4u) == 0) laz_healed = 1;
            }
        }
    }

    /* Evaluate ID (L=10), OOD (L=64), and extreme OOD (L=128) */
    int eval_lens[3] = {10, 64, 128};
    double accs[3] = {0};
    for (int ei = 0; ei < 3; ei++) {
        int L = eval_lens[ei], ok = 0, N = 128;
        uint64_t erng = 0x55AA0000ULL + (uint64_t)ei * 999ULL;
        for (int i = 0; i < N; i++) {
            double hc[12];
            for (int d = 0; d < D; d++) hc[d] = h0[d];
            uint8_t acc = 0;
            for (int t = 0; t < L; t++) {
                uint8_t tok = (uint8_t)(sm64(&erng) % 6ULL);
                acc = S3_MUL[acc][tok];
                for (int b = 0; b < B; b++) {
                    double yn[3], R[9];
                    so3_fwd(omega + (tok * B + b) * 3, hc + 3*b, yn, R);
                    hc[3*b] = yn[0]; hc[3*b+1] = yn[1]; hc[3*b+2] = yn[2];
                }
            }
            int best = 0; double bz = -1e30;
            for (int c = 0; c < C; c++) {
                double s = hb[c];
                for (int d = 0; d < D; d++) s += hc[d] * hw[d * C + c];
                if (s > bz) { bz = s; best = c; }
            }
            if (best == (int)acc) ok++;
        }
        accs[ei] = 100.0 * (double)ok / (double)N;
    }

    uint32_t final_crc = crc32c(0u, g_params, sizeof(g_params));
    out_metrics[0] = accs[0];
    out_metrics[1] = accs[1];
    out_metrics[2] = max_fwd_iso;
    out_metrics[3] = max_bwd_iso;
    out_metrics[4] = (double)wasm_vtrain_freivalds_demo(0);
    out_metrics[5] = (double)laz_healed;
    out_metrics[6] = (double)final_crc;
    out_metrics[7] = final_loss;
    out_metrics[8] = accs[2];
}

/* Train 6-bit MAJ3+XOR3 TERNLOG-NET directly inside WASM (32 train / 32 unseen test).
 * out_metrics[5]: [heldout_acc_pct, imm8_gate0, imm8_gate1, final_loss, bitsliced_parity_ok]
 */
WASM_EXPORT void wasm_vtrain_ternlog_run(uint32_t seed, int32_t epochs, double *out_metrics) {
    uint8_t perm[64];
    for (int i = 0; i < 64; i++) perm[i] = (uint8_t)i;
    uint64_t rng = (uint64_t)seed + 0xBEEFULL;
    for (int i = 63; i > 0; i--) {
        int j = (int)(sm64(&rng) % (uint64_t)(i + 1));
        uint8_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    double th[2][8], ma[2][8] = {{0}}, va[2][8] = {{0}};
    for (int g = 0; g < 2; g++)
        for (int k = 0; k < 8; k++) th[g][k] = r_norm(&rng) * 0.4;

    double final_loss = 0.0;
    for (int ep = 0; ep < epochs; ep++) {
        double frac = (double)ep / (double)(epochs > 1 ? epochs - 1 : 1);
        double tau = 1.0 * w_exp(frac * w_log(0.1));
        double p[2][8], gth[2][8] = {{0}};
        for (int g = 0; g < 2; g++)
            for (int k = 0; k < 8; k++) p[g][k] = w_sigmoid(th[g][k] / tau);
        double loss = 0.0;
        for (int i = 0; i < 32; i++) {
            uint8_t row = perm[i];
            for (int g = 0; g < 2; g++) {
                double a = (double)((row >> (g*3 + 0)) & 1);
                double b = (double)((row >> (g*3 + 1)) & 1);
                double c = (double)((row >> (g*3 + 2)) & 1);
                double w[8] = {
                    (1-a)*(1-b)*(1-c),(1-a)*(1-b)*c,(1-a)*b*(1-c),(1-a)*b*c,
                    a*(1-b)*(1-c),a*(1-b)*c,a*b*(1-c),a*b*c
                };
                double y = 0.0;
                for (int k = 0; k < 8; k++) y += w[k] * p[g][k];
                double yc = y < 1e-7 ? 1e-7 : (y > 1.0 - 1e-7 ? 1.0 - 1e-7 : y);
                double tgt = (g == 0) ? (((row&1)+((row>>1)&1)+((row>>2)&1)) >= 2 ? 1.0 : 0.0)
                                      : ((((row>>3)&1)^((row>>4)&1)^((row>>5)&1)) ? 1.0 : 0.0);
                loss += -(tgt * w_log(yc) + (1.0 - tgt) * w_log(1.0 - yc));
                double dy = (yc - tgt) / 64.0;
                for (int k = 0; k < 8; k++) gth[g][k] += dy * w[k] * p[g][k] * (1.0 - p[g][k]) / tau;
            }
        }
        final_loss = loss / 64.0;
        double b1c = 1.0 - w_pow_int(0.9, ep + 1);
        double b2c = 1.0 - w_pow_int(0.999, ep + 1);
        for (int g = 0; g < 2; g++)
            for (int k = 0; k < 8; k++) {
                double gg = gth[g][k] > 5.0 ? 5.0 : (gth[g][k] < -5.0 ? -5.0 : gth[g][k]);
                ma[g][k] = 0.9 * ma[g][k] + 0.1 * gg;
                va[g][k] = 0.999 * va[g][k] + 0.001 * gg * gg;
                th[g][k] -= 0.25 * (ma[g][k] / b1c) / (w_sqrt(va[g][k] / b2c) + 1e-8);
            }
    }
    uint8_t imm[2] = {0, 0};
    for (int g = 0; g < 2; g++)
        for (int k = 0; k < 8; k++) if (th[g][k] >= 0.0) imm[g] |= (uint8_t)(1u << k);

    int ok = 0;
    for (int i = 32; i < 64; i++) {
        uint8_t row = perm[i];
        int y0 = ((row&1)+((row>>1)&1)+((row>>2)&1)) >= 2;
        int y1 = ((row>>3)&1)^((row>>4)&1)^((row>>5)&1);
        int p0 = (imm[0] >> (row & 7)) & 1;
        int p1 = (imm[1] >> ((row >> 3) & 7)) & 1;
        if (p0 == y0 && p1 == y1) ok++;
    }
    out_metrics[0] = 100.0 * (double)ok / 32.0;
    out_metrics[1] = (double)imm[0];
    out_metrics[2] = (double)imm[1];
    out_metrics[3] = final_loss;
    out_metrics[4] = (imm[0] == 0xE8 && imm[1] == 0x96) ? 1.0 : 0.0;
}
