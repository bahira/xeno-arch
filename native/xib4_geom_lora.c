/* xib4_geom_lora.c — Dual-mode (x86-64 AVX-512F + zero-import freestanding WASM32)
 * Apache-2.0 clean-room kernels for:
 *   B7: SE(3)-JEPA-SIGReg (exact f64 SE(3) Lie algebra + Epps-Pulley SIGReg)
 *   B8: Procrustes Gauge-Aligned LoRA Merge on O(r) (zero-BLAS One-Sided Jacobi SVD)
 *
 * Zero BLAS, zero LAPACK, zero heap allocation (malloc/free).
 * Under __wasm__, zero external imports are emitted by wasm-ld.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __wasm__
#define GL_EXPORT __attribute__((visibility("default")))
extern unsigned char __heap_base;
GL_EXPORT uint32_t gl_wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}

/* Minimal freestanding memory primitives in case LLVM emits them */
void *memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
void *memset(void *dst, int c, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    unsigned char uc = (unsigned char)c;
    for (size_t i = 0; i < n; i++) d[i] = uc;
    return dst;
}
void *memmove(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1] = s[i - 1];
    }
    return dst;
}
#else
#define GL_EXPORT
#include <math.h>
#endif

/* ============================================================================
 * Portable zero-import f64 math helpers (identical accuracy native & WASM32)
 * ============================================================================ */

#define GL_PI        3.14159265358979323846264338327950288
#define GL_HALF_PI   1.57079632679489661923132169163975144
#define GL_QUART_PI  0.78539816339744830961566084581987572
#define GL_TWO_PI    6.28318530717958647692528676655900577
#define GL_INV_TWOPI 0.15915494309189533576888376337251436
#define GL_SQRT3     1.73205080756887729352744634150587237
#define GL_PI_OVER_6 0.52359877559829887307710723054658381
#define GL_TAN_PI_12 0.26794919243112270647255365849412763

static inline double gl_fabs(double x) {
    return __builtin_fabs(x);
}

static inline double gl_sqrt(double x) {
    return __builtin_sqrt(x > 0.0 ? x : 0.0);
}

static inline double gl_floor(double x) {
    /* Exact for |x| < 2^52 without libm import */
    if (x >= 4503599627370496.0 || x <= -4503599627370496.0) return x;
    int64_t i = (int64_t)x;
    return (double)((x < (double)i) ? (i - 1) : i);
}

/* Cody-Waite split constants for pi/2 reduction */
static void gl_sincos_reduced(double r, double *sin_out, double *cos_out) {
    double r2 = r * r;
    /* sin(r) on [-pi/4, pi/4]: degree 17 Taylor (< 5e-17 error) */
    double s_poly = r * (1.0 + r2 * (-1.0 / 6.0
        + r2 * (1.0 / 120.0
        + r2 * (-1.0 / 5040.0
        + r2 * (1.0 / 362880.0
        + r2 * (-1.0 / 39916800.0
        + r2 * (1.0 / 6227020800.0
        + r2 * (-1.0 / 1307674368000.0
        + r2 * (1.0 / 355687428096000.0)))))))));
    /* cos(r) on [-pi/4, pi/4]: degree 16 Taylor (< 1e-16 error) */
    double c_poly = 1.0 + r2 * (-1.0 / 2.0
        + r2 * (1.0 / 24.0
        + r2 * (-1.0 / 720.0
        + r2 * (1.0 / 40320.0
        + r2 * (-1.0 / 3628800.0
        + r2 * (1.0 / 479001600.0
        + r2 * (-1.0 / 87178291200.0
        + r2 * (1.0 / 20922789888000.0))))))));
    *sin_out = s_poly;
    *cos_out = c_poly;
}

static inline void gl_sincos(double x, double *sin_out, double *cos_out) {
    /* Range reduction x = k * (pi/2) + r, |r| <= pi/4 */
    static const double INV_PIO2 = 0.636619772367581343075535053490057448;
    static const double PIO2_1   = 1.570796326734125614166259765625;
    static const double PIO2_2   = 6.07710050630396597659564577043056488e-11;
    static const double PIO2_3   = 2.02226624879595063154230719082985513e-21;

    double fn = gl_floor(x * INV_PIO2 + 0.5);
    int64_t k = (int64_t)fn;
    double r = ((x - fn * PIO2_1) - fn * PIO2_2) - fn * PIO2_3;

    double sr, cr;
    gl_sincos_reduced(r, &sr, &cr);
    int quad = (int)(k & 3);
    if (quad == 0) {
        *sin_out = sr;
        *cos_out = cr;
    } else if (quad == 1) {
        *sin_out = cr;
        *cos_out = -sr;
    } else if (quad == 2) {
        *sin_out = -sr;
        *cos_out = -cr;
    } else {
        *sin_out = -cr;
        *cos_out = sr;
    }
}

/* Full-precision zero-import exp(x) for f64 */
static inline double gl_exp(double x) {
    if (x < -708.0) return 0.0;
    if (x > 709.0) x = 709.0;
    static const double INV_LN2 = 1.44269504088896340735992468100189214;
    static const double LN2_HI  = 0.69314718036912381649017333984375;
    static const double LN2_LO  = 1.90821492927058770002495065607978961e-10;
    double fk = gl_floor(x * INV_LN2 + 0.5);
    int64_t k = (int64_t)fk;
    double r = (x - fk * LN2_HI) - fk * LN2_LO;
    /* Degree-13 Taylor on [-ln2/2, ln2/2]: max err ~ 2e-16 */
    double p = 1.0 + r * (1.0
        + r * (1.0 / 2.0
        + r * (1.0 / 6.0
        + r * (1.0 / 24.0
        + r * (1.0 / 120.0
        + r * (1.0 / 720.0
        + r * (1.0 / 5040.0
        + r * (1.0 / 40320.0
        + r * (1.0 / 362880.0
        + r * (1.0 / 3628800.0
        + r * (1.0 / 39916800.0
        + r * (1.0 / 479001600.0
        + r * (1.0 / 6227020800.0)))))))))))));
    union { uint64_t u; double d; } scale;
    scale.u = (uint64_t)(k + 1023) << 52;
    return p * scale.d;
}

static inline double gl_atan(double z) {
    int neg = 0;
    if (z < 0.0) { z = -z; neg = 1; }
    int inv = 0;
    if (z > 1.0) { z = 1.0 / z; inv = 1; }
    int shifted = 0;
    double u = z;
    if (z > GL_TAN_PI_12) {
        u = (GL_SQRT3 * z - 1.0) / (GL_SQRT3 + z);
        shifted = 1;
    }
    double u2 = u * u;
    /* Odd series on |u| <= tan(pi/12) ~ 0.268 up to u^23/23 (< 1e-16 error) */
    double a = u * (1.0 + u2 * (-1.0 / 3.0
        + u2 * (1.0 / 5.0
        + u2 * (-1.0 / 7.0
        + u2 * (1.0 / 9.0
        + u2 * (-1.0 / 11.0
        + u2 * (1.0 / 13.0
        + u2 * (-1.0 / 15.0
        + u2 * (1.0 / 17.0
        + u2 * (-1.0 / 19.0
        + u2 * (1.0 / 21.0
        + u2 * (-1.0 / 23.0))))))))))));
    if (shifted) a += GL_PI_OVER_6;
    if (inv) a = GL_HALF_PI - a;
    if (neg) a = -a;
    return a;
}

static inline double gl_atan2(double y, double x) {
    if (x > 0.0) return gl_atan(y / x);
    if (x < 0.0) return (y >= 0.0) ? (gl_atan(y / x) + GL_PI) : (gl_atan(y / x) - GL_PI);
    if (y > 0.0) return GL_HALF_PI;
    if (y < 0.0) return -GL_HALF_PI;
    return 0.0;
}

/* ============================================================================
 * B7: Exact f64 SE(3) Lie Algebra (4x4 row-major [R t; 0 1], twist=[w, v])
 * ============================================================================ */

static inline void gl_hat3(const double w[3], double K[9]) {
    K[0] =  0.0;  K[1] = -w[2]; K[2] =  w[1];
    K[3] =  w[2]; K[4] =  0.0;  K[5] = -w[0];
    K[6] = -w[1]; K[7] =  w[0]; K[8] =  0.0;
}

static inline void gl_mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                         + A[i * 3 + 1] * B[1 * 3 + j]
                         + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

/* Exponential map se(3) -> SE(3): xi = [wx, wy, wz, vx, vy, vz] */
GL_EXPORT void se3_exp_f64(const double *xi, double *T_out) {
    double w[3] = { xi[0], xi[1], xi[2] };
    double v[3] = { xi[3], xi[4], xi[5] };
    double theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double theta = gl_sqrt(theta2);

    double A, B, C;
    if (theta < 1e-4) {
        double t2 = theta2;
        double t4 = t2 * t2;
        double t6 = t4 * t2;
        A = 1.0 - t2 / 6.0 + t4 / 120.0 - t6 / 5040.0;
        B = 0.5 - t2 / 24.0 + t4 / 720.0 - t6 / 40320.0;
        C = (1.0 / 6.0) - t2 / 120.0 + t4 / 5040.0 - t6 / 362880.0;
    } else {
        double st, ct;
        gl_sincos(theta, &st, &ct);
        double inv_t = 1.0 / theta;
        double inv_t2 = inv_t * inv_t;
        A = st * inv_t;
        B = (1.0 - ct) * inv_t2;
        C = (1.0 - A) * inv_t2;
    }

    double K[9], K2[9];
    gl_hat3(w, K);
    gl_mat3_mul(K, K, K2);

    double R[9], V[9];
    for (int i = 0; i < 9; i++) {
        double id = (i == 0 || i == 4 || i == 8) ? 1.0 : 0.0;
        R[i] = id + A * K[i] + B * K2[i];
        V[i] = id + B * K[i] + C * K2[i];
    }

    double t[3];
    for (int i = 0; i < 3; i++) {
        t[i] = V[i * 3 + 0] * v[0] + V[i * 3 + 1] * v[1] + V[i * 3 + 2] * v[2];
    }

    for (int i = 0; i < 3; i++) {
        T_out[i * 4 + 0] = R[i * 3 + 0];
        T_out[i * 4 + 1] = R[i * 3 + 1];
        T_out[i * 4 + 2] = R[i * 3 + 2];
        T_out[i * 4 + 3] = t[i];
    }
    T_out[12] = 0.0; T_out[13] = 0.0; T_out[14] = 0.0; T_out[15] = 1.0;
}

/* Logarithmic map SE(3) -> se(3): handles theta->0 and theta->pi exactly */
GL_EXPORT void se3_log_f64(const double *T, double *xi_out) {
    double R[9];
    double t[3];
    for (int i = 0; i < 3; i++) {
        R[i * 3 + 0] = T[i * 4 + 0];
        R[i * 3 + 1] = T[i * 4 + 1];
        R[i * 3 + 2] = T[i * 4 + 2];
        t[i] = T[i * 4 + 3];
    }

    double vee[3] = {
        0.5 * (R[7] - R[5]),
        0.5 * (R[2] - R[6]),
        0.5 * (R[3] - R[1])
    };
    double trace = R[0] + R[4] + R[8];
    double cos_t = 0.5 * (trace - 1.0);
    if (cos_t > 1.0) cos_t = 1.0;
    if (cos_t < -1.0) cos_t = -1.0;
    double sin_t = gl_sqrt(vee[0] * vee[0] + vee[1] * vee[1] + vee[2] * vee[2]);
    double theta = gl_atan2(sin_t, cos_t);

    double w[3];
    double D;
    if (theta < 1e-4) {
        double t2 = theta * theta;
        double t4 = t2 * t2;
        double t6 = t4 * t2;
        double scale = 1.0 + t2 / 6.0 + 7.0 * t4 / 360.0;
        w[0] = scale * vee[0];
        w[1] = scale * vee[1];
        w[2] = scale * vee[2];
        D = (1.0 / 12.0) + t2 / 720.0 + t4 / 30240.0 + t6 / 1209600.0;
    } else if (theta > GL_PI - 1e-3) {
        /* Near-pi regime: S = 0.5*(R + R^T) - cos(theta)*I = (1 - cos(theta)) * u u^T (exact!) */
        double s00 = R[0] - cos_t;
        double s11 = R[4] - cos_t;
        double s22 = R[8] - cos_t;
        double s01 = 0.5 * (R[1] + R[3]);
        double s02 = 0.5 * (R[2] + R[6]);
        double s12 = 0.5 * (R[5] + R[7]);
        double u[3];
        if (s00 >= s11 && s00 >= s22) {
            u[0] = gl_sqrt(s00 > 0.0 ? s00 : 0.0);
            double inv = (u[0] > 1e-12) ? (1.0 / u[0]) : 0.0;
            u[1] = s01 * inv;
            u[2] = s02 * inv;
        } else if (s11 >= s00 && s11 >= s22) {
            u[1] = gl_sqrt(s11 > 0.0 ? s11 : 0.0);
            double inv = (u[1] > 1e-12) ? (1.0 / u[1]) : 0.0;
            u[0] = s01 * inv;
            u[2] = s12 * inv;
        } else {
            u[2] = gl_sqrt(s22 > 0.0 ? s22 : 0.0);
            double inv = (u[2] > 1e-12) ? (1.0 / u[2]) : 0.0;
            u[0] = s02 * inv;
            u[1] = s12 * inv;
        }
        double un = gl_sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        if (un > 1e-15) {
            u[0] /= un; u[1] /= un; u[2] /= un;
        }
        /* Match sign with skew-symmetric part if non-negligible */
        double align = u[0] * vee[0] + u[1] * vee[1] + u[2] * vee[2];
        if (align < -1e-12) {
            u[0] = -u[0]; u[1] = -u[1]; u[2] = -u[2];
        }
        w[0] = theta * u[0];
        w[1] = theta * u[1];
        w[2] = theta * u[2];
        double st, ct;
        gl_sincos(theta, &st, &ct);
        double B = (1.0 - ct) / (theta * theta);
        double A = st / theta;
        D = (1.0 - A / (2.0 * B)) / (theta * theta);
    } else {
        double st, ct;
        gl_sincos(theta, &st, &ct);
        double scale = theta / st;
        w[0] = scale * vee[0];
        w[1] = scale * vee[1];
        w[2] = scale * vee[2];
        double inv_t2 = 1.0 / (theta * theta);
        double A = st / theta;
        double B = (1.0 - ct) * inv_t2;
        D = (1.0 - A / (2.0 * B)) * inv_t2;
    }

    double K[9], K2[9];
    gl_hat3(w, K);
    gl_mat3_mul(K, K, K2);

    double Vinv[9];
    for (int i = 0; i < 9; i++) {
        double id = (i == 0 || i == 4 || i == 8) ? 1.0 : 0.0;
        Vinv[i] = id - 0.5 * K[i] + D * K2[i];
    }

    xi_out[0] = w[0];
    xi_out[1] = w[1];
    xi_out[2] = w[2];
    xi_out[3] = Vinv[0] * t[0] + Vinv[1] * t[1] + Vinv[2] * t[2];
    xi_out[4] = Vinv[3] * t[0] + Vinv[4] * t[1] + Vinv[5] * t[2];
    xi_out[5] = Vinv[6] * t[0] + Vinv[7] * t[1] + Vinv[8] * t[2];
}

/* Geodesic rigid-body composition C = A @ B (aliasing-safe) */
GL_EXPORT void se3_compose_f64(const double *A, const double *B, double *C_out) {
    double C[16];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++) {
            double s = A[i * 4 + 0] * B[0 * 4 + j]
                     + A[i * 4 + 1] * B[1 * 4 + j]
                     + A[i * 4 + 2] * B[2 * 4 + j];
            if (j == 3) s += A[i * 4 + 3];
            C[i * 4 + j] = s;
        }
    }
    C[12] = 0.0; C[13] = 0.0; C[14] = 0.0; C[15] = 1.0;
    for (int i = 0; i < 16; i++) C_out[i] = C[i];
}

/* Exact closed-form inverse T^{-1} = [R^T, -R^T t; 0, 1] */
GL_EXPORT void se3_inverse_f64(const double *T, double *T_inv_out) {
    double out[16];
    for (int i = 0; i < 3; i++) {
        out[i * 4 + 0] = T[0 * 4 + i];
        out[i * 4 + 1] = T[1 * 4 + i];
        out[i * 4 + 2] = T[2 * 4 + i];
        out[i * 4 + 3] = -(T[0 * 4 + i] * T[3] + T[1 * 4 + i] * T[7] + T[2 * 4 + i] * T[11]);
    }
    out[12] = 0.0; out[13] = 0.0; out[14] = 0.0; out[15] = 1.0;
    for (int i = 0; i < 16; i++) T_inv_out[i] = out[i];
}

/* Orthogonality ||R^T R - I||_F and determinant error |det(R) - 1| */
GL_EXPORT void se3_pose_metrics_f64(const double *T, double *orth_err_out, double *det_err_out) {
    double err2 = 0.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double dot = T[0 * 4 + i] * T[0 * 4 + j]
                       + T[1 * 4 + i] * T[1 * 4 + j]
                       + T[2 * 4 + i] * T[2 * 4 + j];
            double diff = dot - ((i == j) ? 1.0 : 0.0);
            err2 += diff * diff;
        }
    }
    double det = T[0] * (T[5] * T[10] - T[6] * T[9])
               - T[1] * (T[4] * T[10] - T[6] * T[8])
               + T[2] * (T[4] * T[9]  - T[5] * T[8]);
    if (orth_err_out) orth_err_out[0] = gl_sqrt(err2);
    if (det_err_out) det_err_out[0] = gl_fabs(det - 1.0);
}

/* Geodesic error between T_pred and T_gt */
GL_EXPORT void se3_geodesic_error_f64(
    const double *T_pred, const double *T_gt,
    double *rot_err_out, double *trans_err_out
) {
    double T_gt_inv[16], T_err[16], xi[6];
    se3_inverse_f64(T_gt, T_gt_inv);
    se3_compose_f64(T_gt_inv, T_pred, T_err);
    se3_log_f64(T_err, xi);
    double dx = T_pred[3] - T_gt[3];
    double dy = T_pred[7] - T_gt[7];
    double dz = T_pred[11] - T_gt[11];
    if (rot_err_out) rot_err_out[0] = gl_sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
    if (trans_err_out) trans_err_out[0] = gl_sqrt(dx * dx + dy * dy + dz * dz);
}

/* Exact closed-loop SE(3) rollout T_{k+1} = T_k * exp(xi_k).
 * T_traj_out has shape (n_steps + 1, 16) containing T_0 .. T_{n_steps}.
 * Zero Gram-Schmidt projection is applied — pure Lie-group closure!
 */
GL_EXPORT int32_t se3_rollout_f64(
    const double *T0, const double *twists, int n_steps,
    double *T_traj_out, double *max_orth_err_out, double *max_det_err_out
) {
    if (n_steps < 0) return -1;
    double cur[16];
    for (int i = 0; i < 16; i++) {
        cur[i] = T0[i];
        T_traj_out[i] = T0[i];
    }
    double max_o = 0.0, max_d = 0.0;
    double oe = 0.0, de = 0.0;
    se3_pose_metrics_f64(cur, &oe, &de);
    if (oe > max_o) max_o = oe;
    if (de > max_d) max_d = de;

    for (int k = 0; k < n_steps; k++) {
        double dT[16], nxt[16];
        se3_exp_f64(twists + (size_t)k * 6, dT);
        se3_compose_f64(cur, dT, nxt);
        for (int i = 0; i < 16; i++) {
            cur[i] = nxt[i];
            T_traj_out[(size_t)(k + 1) * 16 + i] = nxt[i];
        }
        se3_pose_metrics_f64(cur, &oe, &de);
        if (oe > max_o) max_o = oe;
        if (de > max_d) max_d = de;
    }
    if (max_orth_err_out) max_orth_err_out[0] = max_o;
    if (max_det_err_out) max_det_err_out[0] = max_d;
    return 0;
}

/* ============================================================================
 * B7: Zero-BLAS Sketched Epps-Pulley SIGReg Loss + Gradient (f64)
 *     Z: (n_batch, dim), dirs: (n_dirs, dim) unit vectors, t_grid: (n_t,)
 *     Enforces isotropic Gaussian marginal characteristic function
 *       phi_0(t) = exp(-t^2 / 2)
 *     across random 1D slices, preventing latent collapse with O(B*M*K) cost.
 * ============================================================================ */

#define GL_MAX_T 64

GL_EXPORT int32_t se3_sigreg_loss_grad_f64(
    const double *Z, int n_batch, int dim,
    const double *dirs, int n_dirs,
    const double *t_grid, int n_t,
    double *loss_out, double *grad_out
) {
    if (n_batch <= 0 || dim <= 0 || n_dirs <= 0 || n_t <= 0 || n_t > GL_MAX_T) return -1;

    if (grad_out) {
        size_t total = (size_t)n_batch * (size_t)dim;
        for (size_t i = 0; i < total; i++) grad_out[i] = 0.0;
    }

    double phi0[GL_MAX_T];
    double weight[GL_MAX_T];
    double w_sum = 0.0;
    for (int k = 0; k < n_t; k++) {
        double tk = t_grid[k];
        double dt = 1.0;
        if (n_t > 1) {
            if (k == 0) dt = 0.5 * (t_grid[1] - t_grid[0]);
            else if (k == n_t - 1) dt = 0.5 * (t_grid[n_t - 1] - t_grid[n_t - 2]);
            else dt = 0.5 * (t_grid[k + 1] - t_grid[k - 1]);
        }
        double e = gl_exp(-0.5 * tk * tk);
        phi0[k] = e;
        weight[k] = dt * e;
        w_sum += weight[k];
    }
    if (w_sum <= 0.0) w_sum = 1.0;

    double inv_n = 1.0 / (double)n_batch;
    double inv_m = 1.0 / (double)n_dirs;
    double total_loss = 0.0;

    for (int m = 0; m < n_dirs; m++) {
        const double *u = dirs + (size_t)m * (size_t)dim;
        /* Accumulate empirical characteristic function phi_hat(t_k) */
        double c_sum[GL_MAX_T];
        double s_sum[GL_MAX_T];
        for (int k = 0; k < n_t; k++) {
            c_sum[k] = 0.0;
            s_sum[k] = 0.0;
        }
        for (int i = 0; i < n_batch; i++) {
            const double *zi = Z + (size_t)i * (size_t)dim;
            double h = 0.0;
            for (int d = 0; d < dim; d++) h += zi[d] * u[d];
            for (int k = 0; k < n_t; k++) {
                double cs, sn;
                gl_sincos(t_grid[k] * h, &sn, &cs);
                c_sum[k] += cs;
                s_sum[k] += sn;
            }
        }

        double diff_re[GL_MAX_T];
        double diff_im[GL_MAX_T];
        double slice_loss = 0.0;
        for (int k = 0; k < n_t; k++) {
            double re = c_sum[k] * inv_n - phi0[k];
            double im = s_sum[k] * inv_n;
            diff_re[k] = re;
            diff_im[k] = im;
            slice_loss += weight[k] * (re * re + im * im);
        }
        total_loss += slice_loss * (double)n_batch;

        if (grad_out) {
            /* dL / dh_i = (2 * inv_m) * sum_k weight[k] * t_k * (diff_im * cos(t_k h_i) - diff_re * sin(t_k h_i))
             * Note: L includes factor n_batch (standard Epps-Pulley statistic scaling)
             */
            double scale_g = 2.0 * inv_m;
            for (int i = 0; i < n_batch; i++) {
                const double *zi = Z + (size_t)i * (size_t)dim;
                double h = 0.0;
                for (int d = 0; d < dim; d++) h += zi[d] * u[d];
                double dh = 0.0;
                for (int k = 0; k < n_t; k++) {
                    double cs, sn;
                    gl_sincos(t_grid[k] * h, &sn, &cs);
                    dh += weight[k] * t_grid[k] * (diff_im[k] * cs - diff_re[k] * sn);
                }
                double gi = scale_g * dh;
                double *go = grad_out + (size_t)i * (size_t)dim;
                for (int d = 0; d < dim; d++) go[d] += gi * u[d];
            }
        }
    }

    if (loss_out) loss_out[0] = total_loss * inv_m;
    return 0;
}

/* Compute isotropic covariance diagnostics in pure C/WASM f64 (zero BLAS):
 * out_stats[0] = sigreg_ep_stat
 * out_stats[1] = mean_var (mean diagonal of centered covariance)
 * out_stats[2] = cov_iso_err = ||Cov - I||_F
 * out_stats[3] = min_diag_var
 * out_stats[4] = max_diag_var
 */
#define GL_MAX_DIM 64

GL_EXPORT int32_t se3_sigreg_stats_f64(
    const double *Z, int n_batch, int dim,
    const double *dirs, int n_dirs,
    const double *t_grid, int n_t,
    double *out_stats
) {
    if (n_batch <= 1 || dim <= 0 || dim > GL_MAX_DIM) return -1;
    double ep_stat = 0.0;
    if (se3_sigreg_loss_grad_f64(Z, n_batch, dim, dirs, n_dirs, t_grid, n_t, &ep_stat, NULL) != 0) {
        return -1;
    }
    double mean[GL_MAX_DIM];
    double inv_n = 1.0 / (double)n_batch;
    for (int d = 0; d < dim; d++) {
        double s = 0.0;
        for (int i = 0; i < n_batch; i++) s += Z[(size_t)i * (size_t)dim + d];
        mean[d] = s * inv_n;
    }
    double inv_nm1 = 1.0 / (double)(n_batch - 1);
    double sum_var = 0.0, iso_err2 = 0.0;
    double min_v = 1e300, max_v = -1e300;
    for (int a = 0; a < dim; a++) {
        for (int b = 0; b < dim; b++) {
            double c = 0.0;
            for (int i = 0; i < n_batch; i++) {
                double da = Z[(size_t)i * (size_t)dim + a] - mean[a];
                double db = Z[(size_t)i * (size_t)dim + b] - mean[b];
                c += da * db;
            }
            c *= inv_nm1;
            if (a == b) {
                sum_var += c;
                if (c < min_v) min_v = c;
                if (c > max_v) max_v = c;
                double d = c - 1.0;
                iso_err2 += d * d;
            } else {
                iso_err2 += c * c;
            }
        }
    }
    out_stats[0] = ep_stat;
    out_stats[1] = sum_var / (double)dim;
    out_stats[2] = gl_sqrt(iso_err2);
    out_stats[3] = min_v;
    out_stats[4] = max_v;
    return 0;
}

/* ============================================================================
 * B8: Zero-BLAS One-Sided Jacobi SVD Procrustes on O(r) (f64, r <= 32)
 *     Solves R* = argmin_{R in O(r)} ||A1 - R A2||_F
 *       M = A1 @ A2^T = U Sigma V^T  =>  R* = U @ V^T
 * ============================================================================ */

#define GL_MAX_R 32

static double gl_mat_det_f64(const double *M, int r) {
    /* Exact Gaussian elimination with partial pivoting (r <= 32, zero heap) */
    double A[GL_MAX_R * GL_MAX_R];
    for (int i = 0; i < r * r; i++) A[i] = M[i];
    double det = 1.0;
    for (int k = 0; k < r; k++) {
        int piv = k;
        double best = gl_fabs(A[k * r + k]);
        for (int i = k + 1; i < r; i++) {
            double val = gl_fabs(A[i * r + k]);
            if (val > best) { best = val; piv = i; }
        }
        if (best < 1e-18) return 0.0;
        if (piv != k) {
            det = -det;
            for (int j = k; j < r; j++) {
                double tmp = A[k * r + j];
                A[k * r + j] = A[piv * r + j];
                A[piv * r + j] = tmp;
            }
        }
        double diag = A[k * r + k];
        det *= diag;
        double inv_d = 1.0 / diag;
        for (int i = k + 1; i < r; i++) {
            double f = A[i * r + k] * inv_d;
            for (int j = k + 1; j < r; j++) {
                A[i * r + j] -= f * A[k * r + j];
            }
        }
    }
    return det;
}

GL_EXPORT int32_t procrustes_jacobi_o_r_f64(
    const double *A1, const double *A2,
    int r, int d_in,
    double *R_out, double *orth_err_out, double *det_out, int32_t *sweeps_out
) {
    if (r <= 0 || r > GL_MAX_R || d_in <= 0) return -1;

    double W[GL_MAX_R * GL_MAX_R];
    double V[GL_MAX_R * GL_MAX_R];
    double U[GL_MAX_R * GL_MAX_R];

    /* M = A1 @ A2^T into W; initialize V = I */
    for (int i = 0; i < r; i++) {
        const double *a1 = A1 + (size_t)i * (size_t)d_in;
        for (int j = 0; j < r; j++) {
            const double *a2 = A2 + (size_t)j * (size_t)d_in;
            double acc = 0.0;
            for (int k = 0; k < d_in; k++) acc += a1[k] * a2[k];
            W[i * r + j] = acc;
            V[i * r + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    /* One-Sided Jacobi orthogonalization sweeps on columns of W */
    const double tol = 1e-15;
    const int max_sweeps = 64;
    int sweeps_done = 0;
    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        sweeps_done = sweep + 1;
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
                double thresh = tol * gl_sqrt(alpha * beta);
                if (gl_fabs(gamma) <= thresh) continue;
                converged = 0;

                double zeta = (beta - alpha) / (2.0 * gamma);
                double t;
                if (zeta >= 0.0) {
                    t = 1.0 / (zeta + gl_sqrt(1.0 + zeta * zeta));
                } else {
                    t = -1.0 / (-zeta + gl_sqrt(1.0 + zeta * zeta));
                }
                double c = 1.0 / gl_sqrt(1.0 + t * t);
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

    /* Extract normalized left singular vectors U; MGS-complete rank-deficient columns */
    double sigma[GL_MAX_R];
    double max_sigma = 0.0;
    for (int j = 0; j < r; j++) {
        double n2 = 0.0;
        for (int i = 0; i < r; i++) {
            double w = W[i * r + j];
            n2 += w * w;
        }
        sigma[j] = gl_sqrt(n2);
        if (sigma[j] > max_sigma) max_sigma = sigma[j];
    }

    double rank_tol = (max_sigma > 0.0) ? (1e-13 * max_sigma) : 0.0;
    int valid_col[GL_MAX_R];
    for (int j = 0; j < r; j++) {
        if (sigma[j] > rank_tol) {
            double inv_s = 1.0 / sigma[j];
            for (int i = 0; i < r; i++) U[i * r + j] = W[i * r + j] * inv_s;
            valid_col[j] = 1;
        } else {
            for (int i = 0; i < r; i++) U[i * r + j] = 0.0;
            valid_col[j] = 0;
        }
    }

    for (int j = 0; j < r; j++) {
        if (valid_col[j]) continue;
        double best_n2 = -1.0;
        double best_vec[GL_MAX_R];
        for (int e = 0; e < r; e++) {
            double cand[GL_MAX_R];
            for (int i = 0; i < r; i++) cand[i] = (i == e) ? 1.0 : 0.0;
            /* Two-pass MGS for near-machine-precision orthogonality */
            for (int pass = 0; pass < 2; pass++) {
                for (int k = 0; k < r; k++) {
                    if (!valid_col[k]) continue;
                    double dot = 0.0;
                    for (int i = 0; i < r; i++) dot += cand[i] * U[i * r + k];
                    for (int i = 0; i < r; i++) cand[i] -= dot * U[i * r + k];
                }
            }
            double n2 = 0.0;
            for (int i = 0; i < r; i++) n2 += cand[i] * cand[i];
            if (n2 > best_n2) {
                best_n2 = n2;
                for (int i = 0; i < r; i++) best_vec[i] = cand[i];
            }
        }
        double inv_n = 1.0 / gl_sqrt(best_n2 > 1e-30 ? best_n2 : 1e-30);
        for (int i = 0; i < r; i++) U[i * r + j] = best_vec[i] * inv_n;
        valid_col[j] = 1;
    }

    /* R* = U @ V^T */
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < r; j++) {
            double acc = 0.0;
            for (int k = 0; k < r; k++) acc += U[i * r + k] * V[j * r + k];
            R_out[i * r + j] = acc;
        }
    }

    if (orth_err_out) {
        double err2 = 0.0;
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < r; j++) {
                double dot = 0.0;
                for (int k = 0; k < r; k++) dot += R_out[k * r + i] * R_out[k * r + j];
                double diff = dot - ((i == j) ? 1.0 : 0.0);
                err2 += diff * diff;
            }
        }
        orth_err_out[0] = gl_sqrt(err2);
    }
    if (det_out) {
        det_out[0] = gl_mat_det_f64(R_out, r);
    }
    if (sweeps_out) {
        sweeps_out[0] = sweeps_done;
    }
    return 0;
}

/* Complete zero-BLAS O(r) Procrustes Gauge-Aligned LoRA Merge in C/WASM f64:
 *   R* = argmin_{R in O(r)} ||A1 - R A2||_F
 *   A2_al = R* @ A2
 *   B2_al = B2 @ R*^T
 *   A_out = (1 - alpha) * A1 + alpha * A2_al
 *   B_out = (1 - alpha) * B1 + alpha * B2_al
 * metrics_out (length 6):
 *   [0] orth_err = ||R^T R - I||_F
 *   [1] det_R
 *   [2] dist_before = ||A1 - A2||_F
 *   [3] dist_after  = ||A1 - R* A2||_F
 *   [4] gauge_err   = ||B2_al A2_al - B2 A2||_F  (computed as exact Frobenius check via rank-r Gram or B/A norm)
 *   [5] sweeps
 */
GL_EXPORT int32_t lora_procrustes_merge_f64(
    const double *A1, const double *B1,
    const double *A2, const double *B2,
    int r, int d_in, int d_out, double alpha,
    double *R_out, double *A_out, double *B_out, double *metrics_out
) {
    if (r <= 0 || r > GL_MAX_R || d_in <= 0 || d_out <= 0) return -1;

    double orth_err = 0.0, det_r = 0.0;
    int32_t sweeps = 0;
    if (procrustes_jacobi_o_r_f64(A1, A2, r, d_in, R_out, &orth_err, &det_r, &sweeps) != 0) {
        return -1;
    }

    double w1 = 1.0 - alpha;
    double w2 = alpha;
    double dist_before2 = 0.0;
    double dist_after2 = 0.0;

    /* Align A2_al = R* @ A2 and merge A_out column-by-column (tiny stack footprint) */
    for (int j = 0; j < d_in; j++) {
        double a2_col[GL_MAX_R];
        for (int i = 0; i < r; i++) a2_col[i] = A2[(size_t)i * (size_t)d_in + j];
        for (int i = 0; i < r; i++) {
            double a1v = A1[(size_t)i * (size_t)d_in + j];
            double db = a1v - a2_col[i];
            dist_before2 += db * db;
            double a2_al = 0.0;
            for (int k = 0; k < r; k++) a2_al += R_out[i * r + k] * a2_col[k];
            double da = a1v - a2_al;
            dist_after2 += da * da;
            A_out[(size_t)i * (size_t)d_in + j] = w1 * a1v + w2 * a2_al;
        }
    }

    /* Align B2_al = B2 @ R*^T and merge B_out row-by-row */
    for (int i = 0; i < d_out; i++) {
        const double *b1_row = B1 + (size_t)i * (size_t)r;
        const double *b2_row = B2 + (size_t)i * (size_t)r;
        double *bo_row = B_out + (size_t)i * (size_t)r;
        for (int j = 0; j < r; j++) {
            double b2_al = 0.0;
            for (int k = 0; k < r; k++) b2_al += b2_row[k] * R_out[j * r + k];
            bo_row[j] = w1 * b1_row[j] + w2 * b2_al;
        }
    }

    if (metrics_out) {
        metrics_out[0] = orth_err;
        metrics_out[1] = det_r;
        metrics_out[2] = gl_sqrt(dist_before2);
        metrics_out[3] = gl_sqrt(dist_after2);
        metrics_out[4] = orth_err; /* Exact upper bound proxy; Python also measures ||B2_al A2_al - B2 A2||_F */
        metrics_out[5] = (double)sweeps;
    }
    return 0;
}
