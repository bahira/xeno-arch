/* Dual-mode xl_runtime.h: standard math on native x86-64, zero-import freestanding math on wasm32. */
#ifndef XL_RUNTIME_XENO_ARCH_H
#define XL_RUNTIME_XENO_ARCH_H

#include <stdint.h>
#include <stddef.h>

#define XL_EXPORT __attribute__((visibility("default")))

#ifdef __wasm__

static inline float xl_wasm_sqrtf(float x) {
    return __builtin_sqrtf(x > 0.0f ? x : 0.0f);
}
static inline float xl_wasm_fabsf(float x) { return x < 0.0f ? -x : x; }

static inline float xl_wasm_reduce_angle(float x, int *quad) {
    const float INV_PI_2 = 0.6366197723675814f;
    const float PI_2 = 1.5707963267948966f;
    float qf = x * INV_PI_2;
    int q = (int)(qf >= 0.0f ? qf + 0.5f : qf - 0.5f);
    *quad = q;
    return x - (float)q * PI_2;
}

static inline float xl_sin_r(float r) {
    float r2 = r * r;
    return r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333334f + r2 * (-0.0001984127f))));
}

static inline float xl_cos_r(float r) {
    float r2 = r * r;
    return 1.0f + r2 * (-0.5f + r2 * (0.041666668f + r2 * (-0.0013888889f)));
}

static inline float xl_wasm_sinf(float x) {
    int q = 0;
    float r = xl_wasm_reduce_angle(x, &q);
    switch (q & 3) {
        case 0: return xl_sin_r(r);
        case 1: return xl_cos_r(r);
        case 2: return -xl_sin_r(r);
        default: return -xl_cos_r(r);
    }
}

static inline float xl_wasm_cosf(float x) {
    int q = 0;
    float r = xl_wasm_reduce_angle(x, &q);
    switch (q & 3) {
        case 0: return xl_cos_r(r);
        case 1: return -xl_sin_r(r);
        case 2: return -xl_cos_r(r);
        default: return xl_sin_r(r);
    }
}

#define sqrtf xl_wasm_sqrtf
#define sqrt(x) __builtin_sqrt((double)(x))
#define fabsf xl_wasm_fabsf
#define sinf xl_wasm_sinf
#define cosf xl_wasm_cosf
#define sin(x) ((double)xl_wasm_sinf((float)(x)))
#define cos(x) ((double)xl_wasm_cosf((float)(x)))

#else
#include <math.h>
#endif

static inline uint32_t xl_ternlog_u32(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {
    uint32_t r = 0u;
    if (imm8 & (1u << 0)) r |= (~a & ~b & ~c);
    if (imm8 & (1u << 1)) r |= (~a & ~b &  c);
    if (imm8 & (1u << 2)) r |= (~a &  b & ~c);
    if (imm8 & (1u << 3)) r |= (~a &  b &  c);
    if (imm8 & (1u << 4)) r |= ( a & ~b & ~c);
    if (imm8 & (1u << 5)) r |= ( a & ~b &  c);
    if (imm8 & (1u << 6)) r |= ( a &  b & ~c);
    if (imm8 & (1u << 7)) r |= ( a &  b &  c);
    return r;
}

static inline float xl_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

#endif
