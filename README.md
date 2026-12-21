# `xeno-arch` & `XIB-v1` (XENO Intelligence Benchmark v1)

Novel silicon-native neuro-symbolic AI architectures and a 7-axis intelligence benchmark suite that directly composes real primitives from the `bahira/*` ecosystem:

- **`xeno-lang`** (`xlc.py`): XL kernels (`kan_cubic_eval_f32`, `ternlog_layer_u32`, `block_so3_rodrigues_f32`) compiled to both native x86-64 AVX-512 and zero-import freestanding `wasm32`.
- **`Vaektor`**: Float64 `SE(3)` `exp` / `compose` / `log` manifold integrators.
- **`xeno-jepa`**: Block-$SO(3)$ Rodrigues Lie transport (`lie_transport.py`) and exact branch-and-bound rollout pruning (`certified_rollout.py`).
- **`omega-inference`**: Certified `SuperPage` interval-pruned top-$k$ router (`superpage.py`).
- **`kernel-forge`**: Exact rational Bernstein-hull interval certificates (`bernstein.py`, `interval.py`).
- **`xeno-osfs`**: `CRC32C` + GF(2) `xeno_crc32c_heal_4bytes` 4-byte burst recovery (`xeno_crc32c_heal.h`) and lossless BF16 `XBT1` LUT16 tile packing.

## Architectures

| Architecture | Params | Core Mechanism |
| :--- | ---: | :--- |
| **`XENO-SYNTH`** | **`218`** | Unified Adaptive Cognitive Router uniting all 4 pillars + `XBT1` + `Lazarus` |
| **`LIE-KAN-SSM`** | `194` | Block-$SO(3)$ isometric state-space core (exact Left-Jacobian gradients) + Bernstein-certified Cubic KAN |
| **`OMEGA-ATTN`** | `9,894` | Certified `XP v4` SuperPage interval-pruned attention + branch-and-bound System-2 planner |
| **`TERNLOG-NET`** | `24` | Differentiable 8-corner multilinear `VPTERNLOGD` DAG + recurrent parity SSM (compiles to AVX-512 `vpternlogd`) |
| **`StdTransformer + MLP`** | `9,894` | Fair dense baseline (Pre-LN 2-layer causal Transformer + GELU MLP) |

## Verified `XIB-v1` Composite Leaderboard (`results/xib_v1_results.json`)

Measured on Intel Xeon 4-core (AVX-512F), `numpy 2.5.5`, `clang 18.1.3`, `node v22`, total runtime `125.09 s`:

| Architecture | Composite | `ST-Group` | `AR-Needle` | `WM-SE3` | `LOG-Synth` | `PLAN-Omega` | `CERT-Bound` | `RES-Lazarus` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`XENO-SYNTH`** | **`99.56`** | `99.22` | `98.34` | `100.00` | `100.00` | `99.34` | `100.00` | `100.00` |
| **`LIE-KAN-SSM`** | `74.00` | `74.22` | `50.00` | `100.00` | `43.75` | `50.00` | `100.00` | `100.00` |
| **`OMEGA-ATTN`** | `63.32` | `34.18` | `98.34` | `11.23` | `43.75` | `99.34` | `56.43` | `100.00` |
| **`TERNLOG-NET`** | `60.86` | `58.34` | `50.00` | `11.23` | `100.00` | `50.00` | `56.43` | `100.00` |
| **`StdTransformer + MLP`** | `49.37` | `34.18` | `50.00` | `11.23` | `43.75` | `50.00` | `56.43` | `100.00` |

## Key Verified Results

- **`ST-Group` ($L_{\text{train}} \in [4,12] \to L_{\text{OOD}} = 64$):**
  - Non-Abelian $S_3$: `LIE-KAN-SSM` **`100.0%` ID / `98.44%` OOD** (95% CI `[96.88%, 99.61%]`, norm drift `7.11e-15`) vs `StdTransformer` `12.78%` ID / `18.75%` OOD (exact McNemar `0` vs `204`, `p = 7.78e-62`).
  - Sequence Parity: `TERNLOG-SSM` (`8` params, learned `imm8 = 0x1C`) **`100.0%` ID / `100.0%` OOD** vs `StdTransformer` `52.22%` ID / `49.61%` OOD (exact McNemar `0` vs `129`, `p = 2.94e-39`).
- **`AR-Needle` (`1024` keys, `D=32`, `P=16`):** Clustered **`100.0%` exact, `0` drift, `96.67%` pruned (`2.05×` faster: `378.92 µs` vs `775.51 µs`)**; Uniform adversarial `100.0%` exact, `0` drift, **`0.0%` pruned (`2937.95 µs` vs `833.64 µs`)**.
- **`WM-SE3` (`H=30` rigid-body rollouts from unseen rotated frames):** `Vaektor SE(3)` manifold `0.0 rad` / `0.0` trans / `2.22e-16` quat norm drift vs `DenseMLP` `2.1862 rad` / `620.73` trans / `2401.98` quat norm drift.
- **`LOG-Synth` (6-bit `MAJ3 + XOR3`, 32 train / 32 unseen test):** `TERNLOG-NET` (`16` params, `2` gates) **`100.0%` held-out** (`["0xE8", "0x96"]`), **`11` real AVX-512 `vpternlog` instructions**, `1.42 GSamples/s` (`0.7066 ns/sample`), exact McNemar `p = 7.63e-6` vs `DenseMLP` `43.75%`.
- **`PLAN-Omega` (`64` envs × `256` candidates × `H=12`):** **`100.0%` optimal, `0` false prunes, `98.69%` rollout steps saved** (`40.3` vs `3,072`, 95% CI `[98.66%, 98.72%]`).
- **`CERT-Bound` (exact rational Bernstein hulls):** `CubicKAN1D` (`32` params) **`100.0%` containment soundness, `100.0%` OOD AUROC, ID MSE `2e-5`** vs `DenseMLP` (`321` params) `56.43%` AUROC, ID MSE `6e-5`.
- **`RES-Lazarus` + `xeno_arch.wasm`:**
  - `Lazarus` GF(2) 4-byte burst heal: **`32/32` (`100.0%`) `memcmp == 0`**.
  - `XBT1` BF16 compression: `StdTransformer` **`19,788 B → 15,885 B` (`-19.72%` vs BF16, `-59.86%` vs FP32)**; `XENO-SYNTH` single super-tile **`388 B → 327 B` (`-15.72%` vs BF16, `-57.86%` vs FP32)**.
  - Freestanding `native/xeno_arch.wasm`: **`10,667 B`, `0` imports**, `so3_norm_err = 7.72e-7`, `ternlog` **`1.49 GSamples/s`**, `lazarus_memcmp_zero = true` (`1.71 ms`), `omega` **`15/16` pages pruned, `exact_match = true`**.

## Honest Limits

- **Scope:** All `XIB-v1` tasks are controlled synthetic/procedural benchmarks designed to test algebraic extrapolation, exact interval pruning, certified uncertainty, and fault resilience — not frontier-scale language modeling (MMLU/GSM8K).
- **Adversarial KV & Softmax Pruning:** On isotropic uniform KV clouds, `OMEGA-ATTN` achieves `0.0%` pruning with `3.5×` search overhead vs dense scan. In `AR-Needle` certified softmax mode (`flat` and `τ=0.07`), axis-aligned `D=32` box bounds are conservative and pruned `0.0%` of pages at `eps=1e-3` (zero error, no unsafe drop).
- **`RES-Lazarus` baseline saturation:** Because the baseline `StdTransformer` reached only `12.78%` ID on `S_3`, random 4-byte bursts did not produce `NaN/Inf` or drop accuracy meaningfully below chance (`100.0%` clamped retention on both sides). Real value is bit-exact `memcmp == 0` storage recovery (`32/32`).
- **`XBT1` header overhead:** Packing tiny `XENO-SYNTH` tensors individually adds `36 B/tensor` (`579 B` vs `388 B` BF16); concatenating into one super-tile resolves this (`327 B`).
- **Inductive bias:** `XENO-SYNTH` achieves `99.56` by routing each task class to its domain-matched primitive (`LIE-KAN-SSM`, `TERNLOG-NET`, `OMEGA-ATTN`, `Vaektor`). Each specialist alone scores only `58–74`.
- **Licensing:** `Vaektor` remains `UNLICENSED – all rights reserved`.

## Reproduce

```bash
bash build_native_and_wasm.sh
/home/antigravity/repos/.venv-xl/bin/python -m xib_v1.run_benchmark
/home/antigravity/repos/.venv-xl/bin/python -m pytest -v tests
```
