<div align="center">

# `xeno-arch` & `XIB-v1..v4` (`v1.0.0`)

**Silicon-Native Neuro-Symbolic AI · Zero-PyTorch `.xeno` CUDA Engine v2 (XVM) · Plato's Key Donor Bridge**

[![CI](https://github.com/bahira/xeno-arch/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-arch/actions/workflows/ci.yml)
[![Shift-Left Gate](https://github.com/bahira/xeno-arch/actions/workflows/shift-left.yml/badge.svg)](https://github.com/bahira/xeno-arch/actions/workflows/shift-left.yml)
[![CUDA Compile](https://github.com/bahira/xeno-arch/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-arch/actions/workflows/cuda-compile.yml)
[![XENO Runtime CI](https://github.com/bahira/xeno-arch/actions/workflows/xeno-runtime.yml/badge.svg)](https://github.com/bahira/xeno-arch/actions/workflows/xeno-runtime.yml)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-xeno--studio-F59E0B)](https://huggingface.co/spaces/ichibanm/xeno-studio)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20WASM%20Lab-1f6feb?logo=github)](https://bahira.github.io/xeno-arch/)
[![Lean 4](https://img.shields.io/badge/Lean%204-v4.16.0%203%2F3%20PASS-3fb950.svg)](results/lean4/)
[![WASM32](https://img.shields.io/badge/WASM32-12%2F12%20zero--import-a78bfa.svg)](https://bahira.github.io/xeno-arch/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno-arch/blob/main/notebooks/XENO_Real_Model_T4_Tracks_1_2.ipynb)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Commercial-1f6feb.svg)](LICENSE-COMMERCIAL.md)

**[Live WASM Playground](https://bahira.github.io/xeno-arch/)** · **[Release `v1.0.0`](https://github.com/bahira/xeno-arch/releases/tag/v1.0.0)** · **[Colab T4 Tracks 1–5](https://colab.research.google.com/github/bahira/xeno-arch/blob/main/notebooks/XENO_Real_Model_T4_Tracks_1_2.ipynb)** · **[Commercial License](LICENSE-COMMERCIAL.md)**

<br/>

<img src="docs/dashboard.svg" alt="xeno-arch Verified Tesla T4 Telemetry Dashboard" width="100%"/>

<br/>

<img src="docs/xvm_plato_showcase.svg" alt="Plato's Key x XVM v2 Animated Cross-Model Donor Bridge" width="100%"/>

<br/>

<img src="docs/terminal_demo.svg" alt="Verbatim Tesla T4 Terminal Replay — xeno_infer_engine v2" width="100%"/>

</div>

Novel silicon-native neuro-symbolic AI architectures and a 7-axis intelligence benchmark suite that directly composes real primitives from the `bahira/*` ecosystem:

- **`xeno-lang`** (`xlc.py`): XL kernels (`kan_cubic_eval_f32`, `ternlog_layer_u32`, `block_so3_rodrigues_f32`) compiled to both native x86-64 AVX-512 and zero-import freestanding `wasm32`.
- **`Vaektor`**: Float64 `SE(3)` `exp` / `compose` / `log` manifold integrators (`AGPL-3.0-only` / Commercial).
- **`xeno-jepa`**: Block-$SO(3)$ Rodrigues Lie transport (`lie_transport.py`) and exact branch-and-bound rollout pruning (`certified_rollout.py`).
- **`omega-inference`**: Certified `SuperPage` interval-pruned top-$k$ router (`superpage.py`).
- **`kernel-forge`**: Exact rational Bernstein-hull interval certificates (`bernstein.py`, `interval.py`, Lean 4 `v4.16.0` verified).
- **`xeno-osfs`**: `CRC32C` + GF(2) `xeno_crc32c_heal_4bytes` 4-byte burst recovery (`xeno_crc32c_heal.h`) and lossless BF16 `XBT1` LUT16 tile packing.
- **`xpv4-quantum-d128`**: Zero-materialization Ising Branch-and-Bound (`O(NQ)` RAM) + Edmundson-Madansky `THERMO_CERTIFIED(ε)` free-energy refinement (`B11`) and zero-MCMC exact Boltzmann sampler (`B12 OMEGA-BOLTZMANN`).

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
- **Licensing:** `Vaektor` is dual-licensed (`AGPL-3.0-only` for open-source / Commercial License for closed-source & enterprise use — see [`bahira/Vaektor/LICENSE-COMMERCIAL.md`](https://github.com/bahira/Vaektor/blob/main/LICENSE-COMMERCIAL.md)).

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

## XL v1.6 Single-Source Compiler Showdown (`results/xl_v15_showdown.json`)

One `.xl` source (`native/xl_v15_bench.xl`) compiled by `xeno-lang` (`xlc.py` **v1.6.0**, branch `feat/xlc-v15-avx512-synergies` @ `f3929b7`, adding AVX-512F `Ternary` `_mm512_mask_mov_ps` + multi-sum reductions) into:
- **`native/libxl_v15_native.so`** (`gcc -O3 -mavx512f -mfma -fopenmp -fno-fast-math`): **`582` `%zmm`** (up from `541` in v1.5), **`4` `vpternlogd`**.
- **`native/xl_v15_bench.wasm`** (`clang --target=wasm32 -O3 -ffreestanding -nostdlib`): **`5,055 B`, `0` imports**.
- Compared head-to-head against single-threaded AVX2 baseline (`native/xl_v14_baseline.xl`, `0` `%zmm`, `0` `vpternlogd`) and **Hand-Written C99 AVX-512F + OpenMP** (`native/xl_v15_c99_ref.c`, `100` `%zmm`, `4` `vpternlogd`).

| Kernel | XL AVX2 `1T` (v1.6) | XL v1.6 AVX-512 `4T` | Hand C99 AVX-512 `4T` | Same-Source `wasm32` | v1.6 vs AVX2 | v1.6 vs C99 | `1T == 4T` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`ternlog_circuit`** (`131,072` bits) | `12.57 µs` | **`12.20 µs`** | `12.64 µs` | `21.77 µs` | `1.03×` | **`1.04×`** (win) | PASS |
| **`gelu_spear`** (`@spear_fast`, `16,384` f32) | `35.60 µs` | **`10.60 µs`** | `11.76 µs` | `47.91 µs` | **`3.36×`** | **`1.11×`** (win) | PASS |
| **`sgemm_verified`** (`128×128`, det + Freivalds) | `141.75 µs` | **`95.58 µs`** | `82.03 µs` | `2,279.60 µs` | **`1.48×`** | `0.86×` (`-14%`) | PASS |
| **`photon_dual_bounds`** (`4,096×64`, Dual `AABB ∩ Ball`) | `179.51 µs` (was `503.26` in v1.4) | **`79.88 µs`** (was `135.26` in v1.5) | `52.17 µs` | `687.82 µs` | **`2.25×`** (`6.30×` vs v1.4) | **`0.65×`** (was `0.39×`) | PASS |
| **`so3_batch`** (`4,096×3`, Rodrigues) | `99.23 µs` | `33.83 µs` | **`32.42 µs`** | `123.15 µs` | **`2.93×`** | `0.96×` (parity) | PASS |

- **Audit & parity:** `freivalds_passed = 130, freivalds_failed = 0`; `ternlog` **bit-exact** vs C99 & WASM; `sgemm` **`0.0`** max diff vs C99 & NumPy (`1.49e-7` vs WASM); `so3` **`0.0`** max diff vs C99 (isometry err `7.15e-7`); `photon` `lb/ub` **`3.81e-6`** vs C99 (`7.63e-6` vs WASM); `gelu_spear` $L_\infty = 0.01742$ vs exact `erf`.

## `XIB-v3` — `XENO × SOMA` Synergies (`results/xib_v3_soma_synergies.json`)

Total runtime: **`7.613 s`** (`33/33` `pytest` PASS in `xeno-arch`, `157/157` in `xeno-lang`, `28/28` in `kernel-forge` = **`218/218`** across all 3 repos). Two new zero-import dual-mode WASM32 libraries (`native/xeno_soma_quant.wasm`: `22,416 B`, `0` imports; `native/xeno_soma_mem.wasm`: `12,015 B`, `0` imports).

| Pillar | Benchmark | Measured Result | Honest Trade-Off / Control |
| :--- | :--- | :--- | :--- |
| **`TCQ8`** | `256×512`, 8-state Ungerboeck + `Had128` Super-LUT | **`2.297 bpp` (`13.93×` vs FP32, `6.97×` vs BF16)**, cos **`0.9493`**, WASM diff `3.58e-7` | `98.14 µs` vs `13.39 µs` L2-hot BLAS (wins on compression) |
| **`T-MAC`** | `256×512`, 1.58-bit ternary, 81-entry LUT (`0` FP muls) | **`1.648 bpp` logical**, cos `0.8897`, WASM **`0.0` bit-exact** | `37.97 µs` vs `13.39 µs` OpenBLAS on small matrix |
| **`SwiGLU` Sparse** | `512×256`, 50% ternary sketch × `‖W_down‖` + `W_down^T` | **`61.24 µs` vs `88.67 µs` (`1.45×` speedup)**, WASM diff `5.96e-7` | `rel_l2 = 0.522` (cos `0.853`, ternary + 50% drop) |
| **`SuffixSpec`** | Zero-FLOP FNV-1a on held-out `xlc.py` (`41K→7.3K` tok) | **`45.11%` hit rate, `1.63×` lossless speedup**, `5.33 µs/q`, WASM exact | Cross-lang Python→XL: `18.29%` hit (`1.10×`) |
| **`O(1)-KV` Hybrid** | `Sink-4 + SW64 + Tail` (`T=256→65,536`) + `PHOTON-OMEGA` | **`51,468 B` constant (`651.95×` vs 32 MiB FP32 KV)**, cold needle **`20/20` (`100%`, `99.61%` pruned, `50.16 µs`)** | Pure O(1) cold-needle cos `0.126` (eviction decay) |
| **Tropical $L_\infty$** | `16,384×64` (`0` `exp`, `0` FP muls) + exact `AABB` | Clustered **`64/64` exact, `98.44%` pruned, `7.58×` vs softmax (`9.96×` WASM, `0.0` diff)** | Uniform adversarial: `0.0%` pruned (`6.01×` vs softmax) |
| **Jacobi `Procrustes`** | Zero-BLAS `f64` `r=16, d=256` (native + WASM32) | Orth **`8.59e-15`**, gauge **`1.54e-12`**, cos **`-0.039 → 1.0`**, WASM diff `8.88e-16` | `236.7 µs` native / `233.1 µs` WASM |
| **`LeJEPA` + JSD** | Single-enc `SIGReg` (clean-room) + `Logit-Lens` JSD | **`-50%` params**, **`133.5×`** collapse prevented, probe `R²=0.9748`; JSD **`-66.3%` compute** (`92.3%` vs `93.1%` BoN) | Control `R²=0.5951`, variance `0.0068` |
| **`HRR` 16 KB + `Lazarus`** | `1,000` triples + `200×3-hop` in `16,384 B` + GF(2) | **`80.3%`** (`143.5k q/s`), 3-hop **`85.0%` (`48.4k hops/s`)**, **`16/16` bursts healed (`memcmp==0`)** | One-shot Hebbian `39.2%` |
| **`HandbookFsm` + Loop** | $E=\infty$ masking (`+50.0` bias) + 3-tier breaker | **`0.0`** disallowed prob, **`100%`** compliance, **`100%`** loops broken, **`0%`** FP, **`-85.5%`** tokens | Unmasked compliance `0.0%` |
| **Lean 4 Bernstein** | `kernel-forge` (`feat/lean4-bernstein-export` @ `5b2c912`) | `exp_series` + cubic KAN + `xib4_gelu_hull` exported (no `sorry`/`axiom`), SHA-256 tamper rejected | **Verified by Lean 4 `v4.16.0` kernel in CI** ([run `51476383059`](https://github.com/bahira/xeno-arch/actions/runs/51476383059), 3/3 `LEAN4 KERNEL PASS`) |

## XIB-v4: Top 12 Empirically Validated Breakthroughs (`B1–B12`)

Every breakthrough ships with native C / XL v1.6, a **zero-import freestanding `wasm32` binary** (`12/12` `.wasm` modules = `212.81 KB` total, `0` imports), falsifiable negative controls, and automated `pytest` verification (**`45/45` PASS** across `xeno-arch`, incl. portable `B11`/`B12` on both `x86_64` and `aarch64`).

| # | Breakthrough | Headline Measured Result | Negative Control / Parity | WASM32 |
| :--- | :--- | :--- | :--- | ---: |
| **B1** | **`XBT1-Fused-AVX512`** | **`0 B`** unpacked RAM, **`2.665×`** vs FP32 (`2048×2048`), **`3.01×`** vs unpack+GEMV (`204.08 µs`), **`1.13×`** vs raw FP32 AVX-512F | `max_abs_err = 2.38e-7`, `lossless_bf16_exact = true`, `5,363`-exc stress passed | `18.4 KB` (`0` imp) |
| **B2** | **`PHOTON-TROPICAL-SOFTMAX`** | `T=4096` clustered **`20.42×`** (`96.87%` `exp()` cut, `L_inf=1.49e-8`); `T=16384` **`19.33×`** (`L_inf=1.46e-11`); Zipf **`4.88×` / `4.53×`** | Uniform adversarial: `0/64` & `0/256` pruned, `L_inf=0.0`, **`0` violations** | `16.1 KB` (`0` imp) |
| **B3** | **`SuffixTree-OMEGA`** | Real 23-file corpus (`144,260` tok): **`0.9781` draft acc** (`+13.9%` vs linear `0.8585`), **`28.60%` hit**, `0.705 µs/q` | Exact rational PMF **`TVD = 0.0`**, `20k` coupled samples `0` mismatches | shared w/ B2 |
| **B4** | **`Lazarus-ECC-Attention`** | HW SSE4.2 CRC32C **`10.04 GB/s`**, **`100/100`** 1–4 B SDCs healed (`max_err=0.0`), clean overhead **`2.13%`** | **`20/20`** 5-byte negative controls rejected (`0` silent corruption); unhealed: `22` NaN/Inf | `26.3 KB` (`0` imp) |
| **B5** | **`TCQ8-AVX512-Direct`** | `2.297 bpp` (**`13.932×`** vs FP32), `2048×2048`: **`22.85×`** vs scalar (`184.15 µs`), **`3.77×`** vs `xeno_soma_quant.so`, **`1.25×`** vs raw FP32 | `fwht128` diff `0.0` bit-exact, `matvec_cos=0.9511`, `max_err=2.86e-6` | shared w/ B1 |
| **B6** | **`XENO-PROOF-V1`** | `16`-step `1T == 4T` **bit-exact Merkle root**, Freivalds `F_{2^61-1}` **`4.73×`**, receipt verified in **`1.40 ms`** | **`5/5` tamper attacks rejected** (weight, grad, swap, Freivalds cheat, act envelope) | shared w/ B4 |
| **B7** | **`SE(3)-JEPA-SIGReg`** | 500-step rollout: **`34.79×`** lower RMSE vs Euclidean (`8.93` vs `310.58`), **`2.77×`** vs Gram-Schmidt (`24.75`), **`164.7×`** var preserved | `orth=5.10e-15`, `det=2.89e-15`; unreg control collapses (`var=0.00539`) | `22.9 KB` (`0` imp) |
| **B8** | **`Procrustes-LoRA-Merge`** | Rank-8 merge (`det(Q)=-1`): **`38.57×`** lower dual MSE vs Naive Avg (`0.01088` vs `0.4197`), **`17.37×`** vs Task-Arith (`0.1890`) | `orth=1.94e-15`, `75.10 µs`, rank-deficient control `orth=3.29e-15` | shared w/ B7 |
| **B9** | **3-Way `XL v1.6` Pipeline** | 1 source → `562 %zmm` / `5 vpternlogd` / `220 v128` + Lean 4 Bernstein hull (`0 sorry`, `0 axiom`) | `1T==4T` SHA-256 exact, Freivalds `25/25`, native vs WASM max `6.68e-6`, tamper rejected | `5.8 KB` (`0` imp) |
| **B10** | **`XENO-STACK` E2E** | `T=4096, D=64, 2L`: **`2.663×`** smaller, **`98.46%` `exp()` cut**, `55/64` drafts, **`2/2` live SDCs healed**, **`2.09×` step / `3.88×` effective** | `healed_vs_clean_bf16_max_err = 2.98e-8` (`cos=1.0`); unhealed hits `inf`/`NaN` | composed `.so` |
| **B11** | **`QUANTUM-THERMO-EBM`** | `NQ=20` (`1.0M` states, `ε=0.01`): **`99.9847%` pruned**, bracket `0.00999`; **`NQ=24` (`16.8M`): `12.47 ms` native / `14.08 ms` WASM, `99.9992%` pruned, bracket `0.04998`** | Native ↔ WASM **`0.0` exact diff**, `ferro`/`zero` degenerate controls exact | `35.7 KB` (`0` imp) |
| **B12** | **`OMEGA-BOLTZMANN`** | Zero-MCMC exact Boltzmann sampler: **`NQ=12`** `20k` draws **`97.98%` acc** (`28.23 ms`, `z=1.04`, `TVD=0.0343` vs i.i.d. `0.0376`); **`NQ=20`** `98.67%` acc (`20.05 ms`); **`NQ=24`** `90.74%` acc (`29.27 ms` / `35.06 ms` WASM) | Native ↔ WASM **`0/23,000` draw mismatches (bit-exact)** | shared w/ B11 |

## `xeno` CLI + Portable C11 CPU Runtime (`.xeno` v1 + v2, zero GPU)

```bash
pip install git+https://github.com/bahira/xeno-arch          # stdlib-only core; numpy optional
xeno selftest                                                # Kulisch + F61 + tamper, portable C11
xeno train --text-file corpus.txt --out m.xeno                  # ternary-STE micro-LM -> verified .xeno v2
xeno verify m.xeno                                           # CRC32C + Freivalds F61
xeno run m.xeno --prompt "XENO is" --mode exact-bucket       # bit-exact on any CPU
xeno serve m.xeno --port 8000                                # OpenAI-compatible /v1/chat/completions
xeno convert ./Qwen2.5-0.5B-Instruct --out out.xeno             # HF safetensors -> .xeno v2 (GQA, SwiGLU, RoPE, QKV bias)
```

- Engine: [`native/xeno_infer_cpu.c`](native/xeno_infer_cpu.c) (`gcc -O3 -std=c11 -Wall -Wextra -Werror`, no AVX-512, x86_64 + ARM64 in [`xeno-runtime.yml`](.github/workflows/xeno-runtime.yml)).
- `.xeno` v2: 96 B header, compact 1.60 bpw B243, RMSNorm + RoPE + GQA + SwiGLU, optional QKV bias / untied head, Proof Receipts (`*.xeno.cert.json`).
- Measured on the CI-class x86_64 sandbox (`tools/bench_vs_external.py`, 8 steps, no external-engine numbers claimed):

| Model | File | resident tok/s | exact-bucket tok/s | `det_bit_diffs` | `kulisch_err` |
|---|---|---|---|---|---|
| v1 640D 2L | 1.45 MB | 373.5 | 318.0 | 0 | 0.0 |
| v2 256D GQA 2L | 377 KB | 1453.96 | 1102.83 | 0 | 0.0 |

- Live: [HF Space `ichibanm/xeno-studio`](https://huggingface.co/spaces/ichibanm/xeno-studio) (in-browser tamper lab), [`XENO-Micro-Verified`](https://huggingface.co/ichibanm/XENO-Micro-Verified), [XENO Silicon-Native AI Suite collection](https://huggingface.co/collections/ichibanm/xeno-silicon-native-ai-suite-6b2d403793c0110ea7eeb748). The Gradio Studio source (chat, live training, tamper lab) is in [`space/`](space/) for PRO/local hosting.
- Plato warm-start fix: `whiten_alpha` default `0.5 → 0.0` (`recommend_warmstart_config`).

## Reproduce

```bash
bash build_native_and_wasm.sh
bash build_vtrain.sh
bash build_xl_v15.sh
bash native/build_xib4_xl.sh
bash native/build_b11_quantum.sh
python3 -m xib_v1.run_benchmark
python3 -m xib_v1.run_vtrain_bench
python3 -m xib_v2.run_xib_v2
python3 -m xib_v2.run_xl_v15_bench
python3 -m xib_v3.run_xib_v3
python3 -m xib_v4.run_xib_v4
python3 -m xib_v4.b11_quantum_thermo
python3 tools/build_pages.py
python3 -m pytest -v tests
```

## DGX Spark CUDA (`B12` + `XIB4` Suite + Master Runner on `GB10 sm_121`)

Zero-dependency CUDA C++17 suites targeting NVIDIA DGX Spark (`GB10 sm_121`, Grace ARM64 coherent unified memory):
- **`native/b12_boltzmann_cuda.cu`** — `B12 OMEGA-BOLTZMANN` exact zero-MCMC sampler (`1,048,576` draws, `TVD = 0.0`, `NQ=12/20/24`).
- **`native/xib4_dgx_spark_suite.cu`** — 4-kernel suite: `[A]` `B2 PHOTON-TROPICAL-FLASHATTN` (ball-bound pruning `>95%`, `L_inf < 1e-4`, `T=16384/65536`), `[B]` `TERNLOG-NET` (inline PTX `lop3.b32` `0xE8`/`0x96`/`0x6E` + C fallback, `16M` words, bit-exact parity), `[C]` `B6 XENO-PROOF-GPU` (deterministic tree GEMV `b1==b64` + Freivalds `F_{2^61-1}` tamper reject), `[D]` `NVFP4 + XBT1 Outlier Split` (`4096×4096`, `cos > 0.995` vs pure FP4 control).
- **`native/run_all_dgx_spark.sh`** — master one-shot runner invoking all **10** DGX Spark CUDA suites across the portfolio.
- **`native/xeno_fast_formats_cuda.cu`** — unified GPU format benchmark comparing `BF16` (`16 bpp`), `pure-FP4` (`4.5 bpp`), **`XENO-FP4X`** (`4.6 bpp`, single-pass per-32 E2M1 + inline row-CSR outliers, zero `atomicAdd`), and **`XENO-B243-DP4A`** (`1.60 bpp`, 5-plane `640`-weight warp-interleaved super-groups + INT8 `__dp4a`).
- **`native/xeno_infer_engine.cu` (v2.1)** — standalone zero-PyTorch `.xeno` v1 CUDA C++17 inference engine (`64B` header with `B4 CRC32C` + `B6 Freivalds61`, device-local VRAM, **CUDA Graph capture** for decode, **fused residual+LayerNorm+INT8 & B9 GELU+INT8 kernels**, double-buffered warp-shuffle KV attention, **16-lane half-warp `uint4`** 8-BF16 LM head, 2-stage argmax, `B243-DP4A` `1.60 bpp` backbone, `B9` Lean 4 quintic GELU) with **4 XVM execution modes**: `--mode resident` (default), `--mode xvm-ring` (2-slot async H2D/compute ring streaming from pinned host RAM), `--xvm-rr <K>` (`K`-worker concurrent round-robin pool sharing 1 read-only bank), and `--mode exact-bucket` (8-warp 4-bank striped `XENO-BUCKET-IEEE`).
- **`native/xeno_jeeves_bench.cu`** — standalone GB10 `sm_121` CUDA bench for **Jeeves-Small-95M** (`Looped Transformer` x6: 11 early + loop + 10 late, input injection, value residual, GQA 9/3, interleaved RoPE, SwiGLU, 114.75M params, 459 MB fp32 resident) — **252.4 tok/s**, exact greedy token parity with PyTorch fp32 (`8124 31401 299 275 4097 2284 296 275 852 31400`).
- **`native/xeno_qwen05b_bench.cu` + `native/xeno_lfm2_bench.cu`** — standalone zero-PyTorch `.xeno` v2/v3 CUDA inference benches for GB10 `sm_121` (payload copied once, GQA, RoPE, per-head LN, SwiGLU, BF16 LM-head): Qwen2.5-0.5B `.xeno` v2 (`B243 v2`), and **LFM2-350M `.xeno` v3** (192.9 MB payload resident, conv + attention layers, `304.5 tok/s` decode, tokens match C11 reference); `native/xeno_lfm2_cpu_ref.c` is the C11 reference.
- **`tools/build_agentic_code_dataset.py`** — deterministic stdlib-only synthetic Code + Agentic Tool-Use session dataset generator (`<|system|>`, `<|user|>`, `<|thought|>`, `<|tool_call|>`, `<|tool_result|>`, `<|assistant|>`, AST-checked Python blocks, strict JSON tool calls, secret redaction, optional `--mine-repo`).
- **`notebooks/T4_Portfolio_GPU_Suite.ipynb`** — Google Colab Tesla T4 (`sm_75`) verification notebook covering all **10** repos / **12** CUDA checks in one run: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno-arch/blob/main/notebooks/T4_Portfolio_GPU_Suite.ipynb)
- **`notebooks/XENO_Real_Model_T4_Tracks_1_2.ipynb`** — Real-model validation notebook: Benchmark 0 (`XENO-FP4X` + `XENO-B243-DP4A`), **Track 1** (`Qwen2.5-1.5B-Instruct` PPL + generation + `XBT1`/`FP4X`/Exact Dual `AABB ∩ Ball ∩ Norm` `OMEGA-LMHEAD`/`B6`), **Track 2** (`XENO-Mini` `800`-step `B243` STE QAT + `B9` Lean4 vs FP16/BF16), **Track 3** (`.xeno` v1 export + `xeno_infer_engine.cu` v2.1 across `resident`, `xvm-ring`, `xvm-rr 8`, `exact-bucket` + tamper check), **Track 4** (`XENO-Coder-Mini` trained on 4,000 synthetic Code + Agentic Tool-Use sessions), and **Track 5** (Plato's Key `.plato` v1 cross-model donor bridge with spectral whitening + row RMS match + 2-stage warmup): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahira/xeno-arch/blob/main/notebooks/XENO_Real_Model_T4_Tracks_1_2.ipynb)

```bash
git pull && bash native/dgx_spark_bench.sh
# Run all 10 portfolio DGX Spark CUDA suites:
bash native/run_all_dgx_spark.sh
```

CI compiles all **4** `.cu` files with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_75` (T4), `sm_80`, `sm_90`, and forward-compatible PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

### Verified Tesla T4 (`sm_75`, CUDA `13.0`, Driver `580.82.07`) Benchmark Results (`11/11` post-opt run; `xeno-jepa` `mask16` fix pushed)

Raw artifact: [`results/t4_portfolio_results.json`](results/t4_portfolio_results.json).

| Repo / Kernel | GPU Time (post-opt) | Key Verified Metric (incl. vs pre-opt) |
| :--- | :--- | :--- |
| `xeno-arch` `B12 OMEGA-BOLTZMANN` | `34.86` / `48.15` / **`87.89 ms`** | `NQ=12`: **`30.08 M/s`** (`3.85×`, `TVD=0.00356`) · `NQ=20`: **`21.78 M/s`** (`acc=90.51%`, **`21.0×`**) · `NQ=24`: **`11.93 M/s`** (`acc=74.19%`, **`262.7×`** vs `23.09 s`) |
| `xeno-arch` `B2 PHOTON-TROPICAL-FLASHATTN` | `0.606 ms` / `1.862 ms` | `T=16384`: **`27.00×`** (`99.61%` pruned) · `T=65536`: **`36.15×`** (`99.90%` pruned) · **`L_inf=0.000e+00`** |
| `xeno-arch` `TERNLOG-NET` (`lop3.b32`) | `1.133 ms` | **`45.51 TGates/s`** (`16M` words × 32 rds) · `mismatches=0` |
| `xeno-arch` `B6 XENO-PROOF-GPU` | `<1 ms` | `det_tree_gemv b1==b64`: **`bit_diffs=0`** · `Freivalds F_{2^61-1}`: `honest=PASS`, `tamper_1bit=REJECTED` |
| `xeno-arch` `NVFP4 + XBT1 Outlier Split` | `2.738 ms` | `4096×4096` (`0.299%` outliers): `pure_FP4 cos=0.984441` → **`split cos=0.999874`** |
| `xeno-osfs` `XVM v6` `XBT1` / `TCQ8` | **`0.584 ms`** / **`1.494 ms`** (`8192²`) | `XBT1`: **`229.8 eff-GB/s`** (`0.93×` BF16, **`1.69×`** vs pre-opt) · `TCQ8`: **`89.9 eff-GB/s`** (**`9.05×`** vs `13.52 ms`, `ratio=0.148`) · `B9/B4/B6 PASS` |
| `xeno-llamacpp` `XENO-B243` (`1.60 bpp`) | **`0.091 ms`** / `0.839 ms` | `4096×4160`: **`373.8 eff-GB/s`** (**`1.53×`** BF16) · `16384×8160`: **`318.8 eff-GB/s`** (**`1.30×`** BF16) · `ratio=0.100` |
| `omega-inference` `OMEGA-LMHEAD` SuperPage | `1.125 ms` / `2.996 ms` | `V=32768`: **`2.60×`** (`99.90%`) · `V=152064 D=4096` (`1188 MiB`): **`10.69×`** (`99.98%`, `8/8`) |
| `xpv4-quantum-d128` `HYBRID-C2C-QUANTUM` | `1.89` / `18.95` / `14.16 ms` | `NQ=28` (268M states): **`14.16 ms`** (`99.8093%` pruned, `500` nodes) |
| `xeno-db` `S8-GPU PLATO-DB` | `2.176 ms` (`1M` traces) | `P8`: `16/16` (`0/16` unaligned) · `J-55`: `diff=0.00e+00` · `N=1M`: **`5.28×`** (`99.99%` pruned) |
| `Vaektor` `SE(3)` FP64 (`exp+log`) | `5.664 ms` | **`185.1 M-poses/s`** (`1M`) · `max_err=4.22e-15` · `orth=6.66e-16` · `det_err=7.77e-16` |
| `kernel-forge` `LEAN4-TO-SASS` (`xib4_gelu`) | `2.277 ms` | **`7.37 Geval/s`** (`16.78M` pts) · `hull_violations=0` · **`max_cpu_gpu_diff=0.000e+00`** |
| `xeno-lang` `t4_gpu_verify` + `reduce2pass` | `0.0115 ms` / `1.015 ms` (`67M`) | `vec_silu_big`: **`53.51×`** vs CPU · `reduce2pass`: **`85.46×`** (**`264.6 GB/s`**) |
| `xeno-jepa` `MPPI` (`mask16` fix) | `10.944 ms` (`91 Hz`) | **`1.39×`** (`22.82%` pruned, `drift=1.01e-6`; `pruned ? 1e30f : cost` fix pushed `e7bf726`) |

### Verified Real-Model T4 Results (`Qwen2.5-1.5B-Instruct` + `XENO-Mini` + **`XENO-Coder-Mini`** + **Engine v2.1 XVM** + **`XENO-BUCKET-IEEE`**)

Raw artifact: [`results/xeno_real_model_t4_results.json`](results/xeno_real_model_t4_results.json) (Tesla T4 `sm_75`, CUDA `13.0`, `xeno-arch@b6ac3bb`, Engine v2.1 with CUDA Graphs + fused kernels + 16-lane LM-head + 8-warp 4-bank `XENO-BUCKET-IEEE`).

| Benchmark / Track | Format / Mode | Measured Metric |
| :--- | :--- | :--- |
| **Bench 0** `4480×4480` (`xeno_fast_formats_cuda.cu`) | `XENO-FP4X` / `XENO-B243-DP4A` vs `BF16` (`0.158 ms`) | **`0.113 ms` (`1.40×`, `355.5 eff-GB/s`, `cos=0.999707`)** / **`0.116 ms` (`1.37×`, `347.3 eff-GB/s`, `cos=0.999992`)** |
| **Bench 0** `8320×8320` (`xeno_fast_formats_cuda.cu`) | **`XENO-FP4X`** (`4.64 bpp`) / **`XENO-B243-DP4A`** (`1.60 bpp`) | **`0.480 ms` (`288.6 eff-GB/s`, `1.10×`, `cos=0.999699`)** / **`0.460 ms` (`301.1 eff-GB/s`, `1.15×` vs BF16 `0.527 ms`, `cos=0.999992`)** |
| **Track 1** `Qwen2.5-1.5B-Instruct` (`6,656` tok, `builtin_fallback`) | **`XBT1` lossless** + **`B6` Freivalds61** | **`ratio=0.7506` (`12.01 bpp`)**, **`0.025%` exceptions**, `dPPL=0.000` · **`B6 tag=1c3cdb5a31b07440` (`tamper_rejected=true`)** |
| **Track 1** `Qwen2.5-1.5B-Instruct` (`6,656` tok) | `FP16` / `Pure-FP4` / **`XENO-FP4X`** | PPL `3.290` (`23.6 tok/s`) / `3.450` (`4.50 bpp`) / **`3.423`** (`4.64 bpp`, coherent generation) |
| **Track 1** `S3 OMEGA-LMHEAD` (`AABB ∩ Ball ∩ Norm`, `16/16` exact) | `raw` / `norm-sorted` / `angular-K512` | `0.21%` / **`1.65%`** / **`0.87%`** pruned (`4,748` pages of `32`, `2.56×` angular gain) |
| **Track 2** `XENO-Mini 45M` (`13.1M` B243, `TinyStories 6000`, `800` steps) | Baseline (`FP16+GELU`) vs **`XENO-Native` (`B243` STE + `B9` Lean4)** | **`XENO-Native` `val_ppl=17.33` beats `FP16` `21.13` by `-3.80 PPL` (`-18.0%`)** (`22,928` vs `26,417 tok/s`) |
| **Track 2** Real `.b243` export (`1280×640`) | **`XENO-B243`** canonical v2 | `1,638,400 B` → **`163,840 B`** (**`10.0×`**, `1.60 bpp`, **`trit_mismatches=0`**) |
| **Track 3** `XENO-Mini` · **`xeno_infer_engine.cu` v2.1** (`resident`) | CUDA Graph + fused kernels vs PyTorch eager (`40` tok) | **`1,551.02 tok/s` (`25.145 ms`) vs `124.4 tok/s` (`313.56 ms`) = `12.47×`** · `38/40` (`prefix=38`) · `tamper_rej=true` · `B6=1eb5a368ca7f3c95` |
| **Track 3** `XENO-Mini` · **`xeno_infer_engine.cu` v2.1** (`xvm-ring`) | 2-slot async H2D/compute ring (`683,520 B/layer`) | **`1,528.21 tok/s` (`25.520 ms`, `12.28×` vs PyTorch)** · **`50.0%` layer VRAM saved** · `38/40` · `B6=1eb5a368ca7f3c95` |
| **Track 3** `XENO-Mini` · **`xeno_infer_engine.cu` v2.1** (`xvm-rr 8`) | 8 concurrent CUDA-Graph workers (1 read-only bank) | **`2,586.34 agg tok/s`** (`323.29/worker`, `120.634 ms`, **`20.79×`** vs PyTorch) · **`all_b6_match=1`** |
| **Track 3** `XENO-Mini` · **`xeno_infer_engine.cu` v2.1** (`exact-bucket`) | 8-warp 4-bank **`XENO-BUCKET-IEEE`** (`40` tok) | **`619.44 tok/s` (`62.960 ms`, `4.47×` vs v2, `4.98×` vs PyTorch)** · **`det_bit_diffs=0`** · **`kulisch_err=0.0`** · **`max_diff=2.384e-7`** · **`f61=1/1`** |
| **Track 4** **`XENO-Coder-Mini`** (`4,000` Code+Agentic docs, `800` st.) | Training + Tool-Call JSON eval (`8` unseen prompts) | **`val_loss=0.132` (`PPL=1.14`)** · **`tool_call_json_valid=7/7` (`100.0%`)** · `23,079 tok/s` (`142.0 s`, `3,600 MB`) |
| **Track 4** **`XENO-Coder-Mini`** · **`xeno_infer_engine.cu` v2.1** | `resident` / `xvm-ring` / `xvm-rr 8` / `exact-bucket` | **`1,719.6 tok/s` (`11.30×` vs PyTorch `152.1`, `40/40` `100%`)** · **`ring=1,700.6`** (`50%` VRAM) · **`rr8=2,523.9 agg`** (`b6_match=1`) · **`eb=612.6`** (`4.42×` vs v2, `max_diff=3.35e-7`, `f61=1/1`) |

## Cross-Model Tensor Reuse via Plato's Key & Adjoint Bridge

Built on verified primitives from [`bahira/xeno`](https://github.com/bahira/xeno) (`docs/data/transpose_adjoint_jeeves_lfm3.json`), [`bahira/xpv4-plato-telepathy`](https://github.com/bahira/xpv4-plato-telepathy), [`bahira/experiments`](https://github.com/bahira/experiments) (`P1–P7`, `M-06`, `J-51`), and [`bahira/brainlab`](https://github.com/bahira/brainlab):

- **What works natively (zero index rebuild):** [`tools/plato_donor_bridge.py`](tools/plato_donor_bridge.py) fits a closed-form **rectangular Orthogonal Procrustes** key (`R ∈ R^{d_a × d_b}`, `s = <A R, B> / ||A R||²`, serialized to **`.plato` v1** with `64B` header + Castagnoli `CRC32C`), mapping between `XENO-Mini`/`XENO-Coder` (`640D`) and frozen external donors in **both directions**:
  - `Qwen2.5-0.5B-Instruct` (`896D`), `Qwen3-0.6B/0.8B` (`1024D`), `Anurich/Jeeves-Small-95M` (`576D`), `LiquidAI/LFM2-350M` / `LFM3-1.7B` (`2048D`).
  - Reference proof from `bahira/xeno`: **`Jeeves-Small-95M (576D) ↔ LFM3-1.7B (2048D)`** achieves **`95.1%` Top-10 (`390/410` unseen tokens, `51.5%` Top-1, `orth_err=1.158e-13`)** with **0 index rebuild**.
  - Pure-Python stdlib verification (`tests/test_plato_donor_bridge.py`): `16→24` (`s=1.85`, `orth_err=3.33e-15`, `cos=1.0`, `100%` Top-1 vs `6.25%` raw) and `24→16` (`s=0.72`, `orth_err=1.55e-15`, `cos=1.0`, `100%` Top-1 vs `3.13%` raw).
- **What it does *not* do magically:** copying raw FFN/attention weights from a different architecture directly into a `B243` model fails without adaptation; **`transplant_shared_vocab_embeddings()`** provides SVD-projected, spectrally whitened (`whiten_alpha=0.5`), per-row RMS-matched shared-vocabulary **warm-start initialization** (Track 5 T4 run `b6ac3bb`: `orth_err=2.40e-13`, `donor_tx PPL=47.73` vs `rand_init=31.73`, improved `-6.71 PPL` vs prior `54.44`), while **Adjoint Plato's Key** gives immediate **zero-rebuild cross-model latent retrieval**.

## `XENO-BUCKET-IEEE` Mathematical Jewel (`--mode exact-bucket`)

Integrated directly from [`bahira/xeno`](https://github.com/bahira/xeno) (`papers/XENOTRUEPAPER.md` §3, `papers/XENO_PAPER_CODEX_v3.md` §4, `core/cuda/xeno_dp4a_exact.cu`, `core/exact/xeno_exact.h`) into [`native/xeno_infer_engine.cu`](native/xeno_infer_engine.cu) (v2.1: **8 warps/block, 4-way bank-conflict-free striped `s_buck[8][4][72]`, `uint4` 8-BF16 loads, grouped multi-byte `__dp4a`, register-only `lane_exc`, 32-lane parallel drain with zero-`ldexp` IEEE-754 bit-cast**) and verified by [`tests/test_xeno_bucket_ieee.py`](tests/test_xeno_bucket_ieee.py):

- **Exact BF16 exponent-bucket factoring** (`E=0` zero/subnormal guard): $\langle W, x \rangle = \sum_e 2^{e-268} \bigl(\sum_{E_W+E_X=e} \tilde{m}_W \tilde{m}_X\bigr) + \text{Exc}$, with $\tilde{m} = (-1)^S(128+M) = 128\,s + m'$.
- **Exact 9-bit → INT8 `__dp4a` split** (verified exhaustively over all **`65,536`** normal `(S, M)` pairs, `0` mismatches): $\tilde{m}_W \tilde{m}_X = 16384\,(s_W s_X) + 128\,(s_W m'_X + s_X m'_W) + (m'_W m'_X)$.
- **4 Live GPU Certificates (`--mode exact-bucket`, Tesla T4 `b6ac3bb` — `619.4 tok/s`, `4.47×` faster than v2):**
  1. **Kulisch anti-cancellation** (`k_kulisch_512_gpu`): `[+1e18, 3.1415927, -1e18]` → **`err = 0.000e+00`** (naive FP32/FP64 returns `0.0`).
  2. **Associative determinism:** N-block vs 1-block grid-stride `k_lm_head_bucket_dp4a_exact` → **`det_bit_diffs = 0`**.
  3. **FP64 oracle parity:** **`max|dy| = 2.384e-7..3.350e-7`** across real `tok_emb_bf16 × x_bf16` LM head.
  4. **Zero-tolerance Freivalds $\mathbb{F}_{2^{61}-1}$** (`2^61 ≡ 1 mod M61`): `r^T y == (r^T W) x mod M61` (**`1/1` honest PASS, 1-bit forgery REJECTED**).

## Dual Licensing (`AGPL-3.0-only` / Commercial)

| Option | Use Case | Terms |
| :--- | :--- | :--- |
| **Open Source (`AGPL-3.0-only`)** | Academic research, evaluation, AGPLv3-compatible open-source | Free under full GNU AGPLv3 (incl. §13 network disclosure) — see [`LICENSE`](LICENSE) |
| **Commercial License** | Closed-source products, proprietary AI/robotics/HPC/optimization engines, SaaS | Express Audit `€99` · Startup `$499/yr` · Growth `$2,490/yr` · Enterprise/Big Tech custom from `$9,900/yr` — see [`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md) |

Contact: **`romain@levier-ia.fr`** · Portal: **[ko-fi.com/bahira](https://ko-fi.com/bahira)**
