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

## `XENO-VTRAIN` — Verified High-Speed Training Engine (`results/vtrain_certificate.json`)

Compiled with `gcc -O3 -march=native -fno-fast-math -fopenmp` (`native/libxeno_vtrain.so`, `94 KB`, **`20` AVX-512 `%zmm` instructions**, deterministic 4-shard reduction) and `clang --target=wasm32 -O3 -ffreestanding` (`native/xeno_vtrain.wasm`, **`36,518 B`, `0` imports**).

### Measured Speedups (Apples-to-Apples)

| Workload | NumPy | C99 `1T` | C99 `4T OpenMP` | Zero-Import `wasm32` | Peak Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`LIE-KAN-SSM` ($S_3$, 45 ep, 480 seqs)** | `81,911.04 ms` | `140.28 ms` (`583.9×`) | **`50.58 ms`** (`2.77×` vs 1T) | `350.44 ms` (70 ep) | **`1,619.6×`** |
| **`TERNLOG-NET` (`MAJ3+XOR3`, 450 ep)** | `164.06 ms` | **`1.37 ms`** | — | `4.00 ms` | **`119.5×`** |
| **`TinyLM` (`2L`, `23,112` p, 140 ep, `145.6K` tok)** | — | `4,747.09 ms` | **`1,496.95 ms`** (`97,264.5 tok/s`) | — | **`3.17×` (4 cores)** |

### 6/6 Formal Training Certificates (`all_6_certificates_pass = true`)

1. **Determinism (`1T == 4T SHA-256`):** **PASS** — `LIE-KAN-SSM` (`ffda47f1...`) & `TinyLM` (`43ca8fdc...`) bit-identical across thread counts.
2. **Freivalds $O(n^2)$ SDC Audit:** **PASS** — **`100/100` bit-flips caught, `0/100` false positives** (`128×128`: `8.02%`, `256×256`: `4.51%`, **`512×512`: `2.79%` overhead**); `45/45` LIE checks + `116/116` TinyLM checks passed.
3. **Forward & Adjoint $SO(3)$ Isometry:** **PASS** — `1.15e-14` fwd / `5.33e-15` bwd, **`100.0%` ID & `100.0%` OOD `L=64`**.
4. **Mid-Training `Lazarus` GF(2) Burst Healing:** **PASS** — 4-byte burst injected mid-epoch: unprotected diverges (`SHA-256 != clean`; `TinyLM` text breaks `"ons o"` → `"onler"`); healed matches **`SHA-256(healed) == SHA-256(clean)`** bit-for-bit on both models.
5. **Post-Training Bernstein Hull (`kernel-forge`):** **PASS** — `100.0%` exact rational containment.
6. **Zero-Import `wasm32` Live Training:** **PASS** — `0` imports, `100%` ID, `96.88%` OOD `L=64`, `82.81%` OOD `L=128`, `7.99e-15` / `5.33e-15` isometry, `CRC32C` `0xb4379f7e == 0xb4379f7e`, `TERNLOG 100% (0xE8, 0x96)`, Freivalds live fault catch.

`TinyLM` converges `4.7469 → 0.0137` and packs into lossless **`XBT1` (`46,224 B BF16 → 34,734 B`, `-24.86%` vs BF16 / `-62.43%` vs FP32, `memcmp == 0`)**.

## `XIB-v2` — 6 Hard Official Benchmarks & 5 Cross-Ecosystem Synergies (`results/xib_v2_official.json`)

Total wall-clock runtime: **`30.96 s`** (`23/23` `pytest` PASS). Adds `superspear`, `SpearVM` (`spear_ledger_v2.h`), `xeno-photon` (`CODEX-V5` Dual `AABB ∩ Ball`), and `brainlab` (`AffineModel` certified gate + `plato_adjoint.py`).

| # | Official Benchmark / Synergy | Verified Result | Control / Baseline |
| :---: | :--- | :--- | :--- |
| **1** | **Chomsky $\text{NC}^1$-Complete $A_5$** (`60` elems, `SYN-1` `LIE-A5-ICOSA`) | **`100.0%` ID / `100.0%` `L=64` / `100.0%` `L=256`** (`1,266` p, `915.36 ms` 4T / `3.18×`, iso `2.04e-14 / 3.55e-15`, `1T==4T SHA-256`, `70/70` Freivalds) | `StdTransformer` (`22,332` p): `2.0% / 1.17% / 0.78%` (McNemar **`p = 1.38e-76`**, gate **`A>B`**) |
| **2** | **`RULER / BABILong` `16K→262K`** (`SYN-2` `PHOTON-OMEGA` Dual `AABB ∩ Ball`) | `262K`: **`99.98%` top-4 pruned (`8.29×`)**, `0` drift, `0` violations; certified softmax (`τ=0.07, ε=1e-3`): **`16.75%` pruned (`1.93×`, err `1.74e-5`)** | AABB-only softmax: **`0.49%` pruned** (`34×` fewer!); diffuse 64K: `0.0%` pruned, exact, `0` violations |
| **3** | **`SRBench / AI-Feynman` + `Lorenz-63`** (`SYN-4` `SPEAR-FEYNMAN` → WASM) | **`6/6` exact laws recovered** (`OOD RMSE ≤ 4.42e-16`), compiled to **`spear_feynman.wasm` (`1,037 B`, `0` imports)** | `DenseMLP` 3× OOD RMSE: `0.17` to **`355.42`** (`Lorenz-63`) / **`56.79`** (`Coulomb`) |
| **4** | **`SPEAR-VTRAIN`** (`SYN-3`, zero-transcendental `SpearVM` training) | **`gelu_quintic`: `52.23×` micro (`166,164 tok/s`, `1.77×` e2e)**; **`gelu_erf`: `32.37×` micro (`137,903 tok/s`, `1.47×` e2e, `L∞=2.08e-5`)**, `1T==4T` PASS | `ieee_tanhf`: `93,981 tok/s` (`1,549.25 ms`, `L∞=4.73e-4`) |
| **5** | **Turing-Complete `Rule-110` & 4-bit Adder** (`TERNLOG-NET` AVX-512) | `Rule-110`: **`100.0%` (`0x6E`, `9` `vpternlog`, `2.44 GS/s`)**; **4-bit Adder: `512/512` (`100.0%`, `0x96/0xE8`, `13` `vpternlog`, `2.19 GS/s`)** | Bit-exact Python vs AVX-512 verified |
| **6** | **`PLATO-PHOTON` `16K` Telepathy + `BRAINLAB-GATE`** (`SYN-5`) | **`Adjoint R^T`: `100.0%` top-1 recall, `99.61%` pruned, `0` index rebuilds** | Forward `R`: **`0.0%`**, Identity: **`0.0%`**, Random: **`0.0%`**; noise gate: **`UNCERTIFIED`** (`n=8` power = `0.3%`) |

## XL v1.5 Single-Source Compiler Showdown (`results/xl_v15_showdown.json`)

One `.xl` source (`native/xl_v15_bench.xl`) compiled by `xeno-lang` (`xlc.py` v1.5.0, branch `feat/xlc-v15-avx512-synergies`) into:
- **`native/libxl_v15_native.so`** (`gcc -O3 -mavx512f -mfma -fopenmp -fno-fast-math`): **`541` `%zmm`**, **`4` `vpternlogd`**.
- **`native/xl_v15_bench.wasm`** (`clang --target=wasm32 -O3 -ffreestanding -nostdlib`): **`5,055 B`, `0` imports**.
- Compared head-to-head against authentic **XL v1.4 AVX2 1T** (`native/xl_v14_baseline.xl`, `0` `%zmm`, `0` `vpternlogd`) and **Hand-Written C99 AVX-512F + OpenMP** (`native/xl_v15_c99_ref.c`, `100` `%zmm`, `4` `vpternlogd`).

| Kernel | XL v1.4 AVX2 `1T` | XL v1.5 AVX-512 `4T` | Hand C99 AVX-512 `4T` | Same-Source `wasm32` | v1.5 vs v1.4 | v1.5 vs C99 | `1T == 4T` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ternlog_circuit`** (`131,072` bits) | `12.78 µs` | **`12.53 µs`** | `12.68 µs` | `21.60 µs` | `1.02×` | **`1.01×`** (win) | PASS |
| **`gelu_spear`** (`@spear_fast`, `16,384` f32) | `36.24 µs` | **`11.46 µs`** | `12.01 µs` | `49.10 µs` | **`3.16×`** | **`1.05×`** (win) | PASS |
| **`sgemm_verified`** (`128×128`, `@parallel_det` + `@verify_freivalds`) | `142.17 µs` | **`96.95 µs`** | `85.95 µs` | `2,280.57 µs` | **`1.47×`** | `0.89×` (`-11%`) | PASS |
| **`photon_dual_bounds`** (`4,096×64`, Dual `AABB ∩ Ball`) | `503.26 µs` | `135.26 µs` | **`52.80 µs`** | `682.08 µs` | **`3.72×`** | `0.39×` (gap: ternary select) | PASS |
| **`so3_batch`** (`4,096×3`, Rodrigues) | `98.69 µs` | **`32.05 µs`** | `32.37 µs` | `123.57 µs` | **`3.08×`** | **`1.01×`** (win) | PASS |

- **Audit & parity:** `freivalds_passed = 130, freivalds_failed = 0`; `ternlog` **bit-exact** vs C99 & WASM; `sgemm` **`0.0`** max diff vs C99 & NumPy (`1.49e-7` vs WASM); `so3` **`0.0`** max diff vs C99 (isometry err `7.15e-7`); `gelu_spear` $L_\infty = 0.01742$ vs exact `erf`.
- **Honest XL v1.6 gap:** `photon_dual_bounds` is `2.56×` slower than hand-written C99 because `xlc` does not yet lower ternary selects (`qv >= 0.0 ? qlo : qhi`) to AVX-512F masked `_mm512_mask_mov_ps`.

## Reproduce

```bash
bash build_native_and_wasm.sh
bash build_vtrain.sh
bash build_xl_v15.sh
/home/antigravity/repos/.venv-xl/bin/python -m xib_v1.run_benchmark
/home/antigravity/repos/.venv-xl/bin/python -m xib_v1.run_vtrain_bench
/home/antigravity/repos/.venv-xl/bin/python -m xib_v2.run_xib_v2
/home/antigravity/repos/.venv-xl/bin/python -m xib_v2.run_xl_v15_bench
/home/antigravity/repos/.venv-xl/bin/python -m pytest -v tests
```

