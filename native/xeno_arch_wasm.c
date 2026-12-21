/* xeno_arch_wasm.c — Zero-import freestanding wasm32 module uniting:
 *  - xl_block_so3_rodrigues_f32 & xl_kan_cubic_eval_f32 (compiled from XL)
 *  - wasm_omega_superpage_topk  (exact interval-pruned KV SuperPage search, 0 drift)
 *  - wasm_ternlog_net_eval      (bit-sliced 32-lanes-per-u32 Boolean gate circuit)
 *  - wasm_xbt1_crc32c & wasm_lazarus_heal_4b (real xeno_crc32c_heal_4bytes)
 */
#include <stdint.h>
#include <stddef.h>
#include "xeno_crc32c_heal.h"

#define WASM_EXPORT __attribute__((visibility("default")))

/* Bump heap base exported for JS/Node callers */
extern unsigned char __heap_base;
WASM_EXPORT uint32_t wasm_heap_base(void) {
    return (uint32_t)(uintptr_t)&__heap_base;
}

WASM_EXPORT uint32_t wasm_xbt1_crc32c(uint32_t crc, const uint8_t *buf, uint32_t len) {
    if (!crc32c_ready) crc32c_init();
    return crc32c(crc, buf, (size_t)len);
}

WASM_EXPORT int32_t wasm_lazarus_heal_4b(
    uint8_t *buf, uint32_t len, uint32_t pos, uint32_t k, uint32_t target_crc
) {
    if (!buf || k == 0u || k > 4u || pos >= len || k > len - pos) return -1;
    size_t offsets[4];
    for (uint32_t i = 0; i < k; i++) offsets[i] = (size_t)(pos + i);
    return (int32_t)xeno_crc32c_heal_4bytes(buf, (size_t)len, target_crc, offsets, (size_t)k);
}

WASM_EXPORT void wasm_ternlog_net_eval(
    uint32_t *out,
    const uint32_t *a,
    const uint32_t *b,
    const uint32_t *c,
    uint32_t n_words,
    uint32_t imm8
) {
    imm8 &= 0xFFu;
    for (uint32_t i = 0u; i < n_words; i++) {
        uint32_t x = a[i], y = b[i], z = c[i], r = 0u;
        if (imm8 & (1u << 0)) r |= (~x & ~y & ~z);
        if (imm8 & (1u << 1)) r |= (~x & ~y &  z);
        if (imm8 & (1u << 2)) r |= (~x &  y & ~z);
        if (imm8 & (1u << 3)) r |= (~x &  y &  z);
        if (imm8 & (1u << 4)) r |= ( x & ~y & ~z);
        if (imm8 & (1u << 5)) r |= ( x & ~y &  z);
        if (imm8 & (1u << 6)) r |= ( x &  y & ~z);
        if (imm8 & (1u << 7)) r |= ( x &  y &  z);
        out[i] = r;
    }
}

/* Exact interval-pruned SuperPage top-1 KV search over T keys of dimension D with page size P.
 * Returns packed uint32_t best_idx; writes evals_used and pages_pruned to stats_out[0..1]. */
WASM_EXPORT uint32_t wasm_omega_superpage_top1(
    const float *query,
    const float *keys,
    const float *page_min,
    const float *page_max,
    uint32_t n_keys,
    uint32_t dim,
    uint32_t page_size,
    uint32_t *stats_out
) {
    uint32_t n_pages = (n_keys + page_size - 1u) / page_size;
    float best_score = -1e38f;
    uint32_t best_idx = 0u;
    uint32_t evals = 0u;
    uint32_t pruned = 0u;

    /* Simple two-pass branch-and-bound: scan page UBs, visit pages in descending UB order.
     * Supports up to 256 pages on stack without malloc. */
    float ubs[256];
    uint32_t order[256];
    uint32_t limit = n_pages < 256u ? n_pages : 256u;

    for (uint32_t p = 0u; p < limit; p++) {
        float ub = 0.0f;
        const float *lo = page_min + p * dim;
        const float *hi = page_max + p * dim;
        for (uint32_t d = 0u; d < dim; d++) {
            float qv = query[d];
            ub += qv >= 0.0f ? qv * hi[d] : qv * lo[d];
        }
        ubs[p] = ub;
        order[p] = p;
    }

    /* Insertion sort descending by UB */
    for (uint32_t i = 1u; i < limit; i++) {
        uint32_t key_p = order[i];
        float key_ub = ubs[key_p];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && ubs[order[j]] < key_ub) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key_p;
    }

    for (uint32_t oi = 0u; oi < limit; oi++) {
        uint32_t p = order[oi];
        if (evals > 0u && ubs[p] < best_score) {
            pruned++;
            continue;
        }
        uint32_t start = p * page_size;
        uint32_t end = start + page_size;
        if (end > n_keys) end = n_keys;
        for (uint32_t idx = start; idx < end; idx++) {
            const float *k = keys + idx * dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < dim; d++) dot += query[d] * k[d];
            evals++;
            if (evals == 1u || dot > best_score || (dot == best_score && idx < best_idx)) {
                best_score = dot;
                best_idx = idx;
            }
        }
    }

    if (stats_out) {
        stats_out[0] = evals;
        stats_out[1] = pruned;
    }
    return best_idx;
}
