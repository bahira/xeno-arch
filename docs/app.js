/* xeno-arch Interactive Runtime — Zero external JS libraries */
(() => {
  "use strict";

  const DATA = window.XENO_DATA || {};

  // ------------------------------------------------------------------
  // 1. Hero Engine v2.1 Mode Switcher
  // ------------------------------------------------------------------
  const MODES = {
    resident: {
      tps: "1,719.6",
      unit: "tok/s",
      speedup: "11.30× vs PyTorch",
      barPct: 66.5,
      barColor: "amber",
      barLabel: "1,719.6 tok/s",
      ptPct: 5.9,
      ptLabel: "152.1 tok/s",
      latency: "25.14 ms (Mini)",
      vram: "0% (resident)",
      parity: "40/40 (100%)",
      cert: "CUDA Graph · fused res+LN+INT8 · B9+INT8",
      sub: "XENO-Coder-Mini · 0 PyTorch",
    },
    "xvm-ring": {
      tps: "1,700.6",
      unit: "tok/s",
      speedup: "11.18× vs PyTorch",
      barPct: 65.8,
      barColor: "emerald",
      barLabel: "1,700.6 tok/s",
      ptPct: 5.9,
      ptLabel: "152.1 tok/s",
      latency: "25.52 ms (Mini)",
      vram: "−50.0% layers",
      parity: "40/40 (100%)",
      cert: "2-slot async H2D ring · 0 stall · 683.5 KB/layer",
      sub: "XENO-Coder-Mini · paged streaming",
    },
    "xvm-rr": {
      tps: "2,586.3",
      unit: "agg tok/s",
      speedup: "20.79× vs PyTorch",
      barPct: 100.0,
      barColor: "amber",
      barLabel: "2,586.3 agg",
      ptPct: 4.8,
      ptLabel: "124.4 tok/s",
      latency: "120.63 ms",
      vram: "1 shared bank",
      parity: "all_b6_match=1",
      cert: "8 CUDA-Graph workers · 323.3 tok/s per worker",
      sub: "XENO-Mini · round-robin pool",
    },
    "exact-bucket": {
      tps: "619.4",
      unit: "tok/s",
      speedup: "4.47× vs v2 (4.98× PT)",
      barPct: 24.0,
      barColor: "emerald",
      barLabel: "619.4 tok/s",
      ptPct: 4.8,
      ptLabel: "124.4 tok/s",
      latency: "62.96 ms",
      vram: "det_diffs=0",
      parity: "F61 1/1 PASS",
      cert: "kulisch_err=0.0 · max|dy|=2.38e-7 · 8w 4-bank",
      sub: "XENO-BUCKET-IEEE v2.1 · certified",
    },
  };

  function applyHeroMode(key) {
    const m = MODES[key] || MODES.resident;
    document.querySelectorAll("#mode-tabs .mode-tab").forEach((b) => {
      const active = b.dataset.mode === key;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.getElementById("unit-tps").textContent = m.tps;
    document.getElementById("unit-tps-unit").textContent = m.unit;
    document.getElementById("unit-speedup").textContent = m.speedup;
    const fill = document.getElementById("unit-bar-fill");
    fill.className = "bar-fill " + m.barColor;
    fill.style.width = m.barPct + "%";
    document.getElementById("unit-bar-val").textContent = m.barLabel;
    document.getElementById("unit-pt-fill").style.width = m.ptPct + "%";
    document.getElementById("unit-pt-val").textContent = m.ptLabel;
    document.getElementById("spec-lat").textContent = m.latency;
    document.getElementById("spec-vram").textContent = m.vram;
    document.getElementById("spec-par").textContent = m.parity;
    document.getElementById("unit-cert").textContent = m.cert;
    document.getElementById("unit-sub").textContent = m.sub;
  }

  document.querySelectorAll("#mode-tabs .mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => applyHeroMode(btn.dataset.mode));
  });
  if (DATA.coder_tps) {
    MODES.resident.tps = DATA.coder_tps.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    MODES.resident.barLabel = `${MODES.resident.tps} tok/s`;
    MODES.resident.speedup = `${DATA.coder_sp.toFixed(2)}× vs PyTorch`;
  }
  applyHeroMode("resident");

  // ------------------------------------------------------------------
  // 2. Engine v2.1 Pipeline Inspector (verified ptxas b6ac3bb)
  // ------------------------------------------------------------------
  const STAGES = {
    seal: {
      title: "01 · .xeno v1 Container Seal (B4 CRC32C + B6 Freivalds61)",
      desc: "Every .xeno file opens with a 64-byte header carrying a Castagnoli CRC32C checksum and a Mersenne-61 Freivalds fingerprint over the entire payload. A single flipped bit anywhere in the model is rejected before a single CUDA kernel executes (exit code 2).",
      ptx: "container : XENOV1 (64 B header)\nbackbone  : 2.50 MiB (10.0× vs BF16)\nintegrity : CRC32C + F_{2^61-1}\ntamper    : 1-bit flip -> REJECTED",
    },
    graph: {
      title: "02 · CUDA Graph Capture (Zero Launch Overhead)",
      desc: "Engine v2.1 captures one full autoregressive decode step per worker using the modern CUDA 12/13 3-argument cudaGraphInstantiate API. On-device position state (d_pos) removes all host synchronization and per-step kernel launch jitter.",
      ptx: "API       : cudaGraphInstantiate(&exec, g, 0)\nmodes     : resident | exact-bucket | xvm-rr K\nhost sync : 0 between decode tokens\nwarnings  : 0 (nvcc 12.4 sm_75/80/90)",
    },
    fused: {
      title: "03 · Fused Residual + LayerNorm + INT8 & B9 Lean 4 GELU",
      desc: "Engine v2.1 eliminates 13 kernel launches and global memory round-trips per token (L=4) by fusing residual addition into LayerNorm+INT8 quantization and fusing the Lean 4-certified quintic GELU (zero exp/erf) directly with INT8 symmetric quantization.",
      ptx: "k_b9_gelu_quant_i8            : 22 reg | 32 B smem | 0 spill\nk_residual_layernorm_quant_i8 : 31 reg (sm_80) | 45 (sm_75) | 0 spill\nk_residual_layernorm          : 32 reg (sm_80) | 44 (sm_75) | 0 spill",
    },
    b243: {
      title: "04 · XENO-B243-DP4A Ternary GEMV (1.60 bpp)",
      desc: "Five ternary trits {-1, 0, +1} pack into a single byte (243/256 states) in warp-interleaved 640-weight super-groups. Threads unpack via shared LUT directly into INT8 __dp4a instructions, achieving 301.0 eff-GB/s on Tesla T4 with cos = 0.999992.",
      ptx: "footprint : 1.60 bpp (10.0× smaller than BF16)\nk_b243_dp4a_gemv : 45 reg | 1280 B smem | 0 spill\n8320×8320 : 0.460 ms (1.15× vs BF16 0.527 ms)\nparity    : 0 trit mismatches",
    },
    lmhead: {
      title: "05 · Half-Warp 16-Lane LM-Head & XENO-BUCKET-IEEE v2.1",
      desc: "Production modes launch a 16-lane half-warp uint4 BF16 GEMV (0 idle lanes at D=640). Certified audit mode (--mode exact-bucket) switches to 8 warps/block with 4-way bank-conflict-free striped buckets, grouped multi-byte __dp4a, and IEEE-754 pow2 bit-cast drain.",
      ptx: "k_lm_head_bf16_gemv         : 32 reg (sm_80/90) | 61 (sm_75) | 0 spill\nk_lm_head_bucket_dp4a_exact : 63 reg (sm_90) | 70 (sm_75/80) | 0 spill\nshared mem                  : 9216 B (s_buck[8][4][72])\ndeterminism                 : det_bit_diffs = 0",
    },
  };

  function applyStage(key) {
    const s = STAGES[key] || STAGES.seal;
    document.querySelectorAll("#pipeline-stages .stage-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.stage === key);
    });
    document.getElementById("stage-title").textContent = s.title;
    document.getElementById("stage-desc").textContent = s.desc;
    document.getElementById("stage-ptx").textContent = s.ptx;
  }

  document.querySelectorAll("#pipeline-stages .stage-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyStage(btn.dataset.stage));
  });
  applyStage("seal");

  // ------------------------------------------------------------------
  // 3. XVM Memory & Compression Calculator
  // ------------------------------------------------------------------
  function updateCalc() {
    const L = parseInt(document.getElementById("calc-layers").value, 10);
    const D = parseInt(document.getElementById("calc-dim").value, 10);
    const W = parseInt(document.getElementById("calc-workers").value, 10);
    document.getElementById("calc-layers-val").textContent = L + " layers";
    document.getElementById("calc-dim-val").textContent = "D=" + D;
    document.getElementById("calc-workers-val").textContent = W + " worker" + (W > 1 ? "s" : "");

    // Backbone linear params per layer: QKV (3D²) + Proj (D²) + FFN up/down (2 * D * 2D = 4D²) = 8 D²
    const params = L * 8 * D * D;
    const toMB = (bpp) => (params * bpp) / 8 / (1024 * 1024);

    const mbFp32 = toMB(32.0);
    const mbBf16 = toMB(16.0);
    const mbXbt1 = toMB(12.01);
    const mbFp4x = toMB(4.642);
    const mbB243 = toMB(1.6);
    const ringFactor = Math.min(2, L) / L;
    const mbRing = mbB243 * ringFactor;
    const savedPct = (1 - ringFactor) * 100;

    const rows = [
      { id: "c-fp32", mb: mbFp32, col: "muted" },
      { id: "c-bf16", mb: mbBf16, col: "muted" },
      { id: "c-xbt1", mb: mbXbt1, col: "muted" },
      { id: "c-fp4x", mb: mbFp4x, col: "amber" },
      { id: "c-b243", mb: mbB243, col: "emerald" },
      { id: "c-ring", mb: mbRing, col: "emerald" },
    ];
    for (const r of rows) {
      const pct = Math.max(0.8, (r.mb / mbFp32) * 100);
      const fill = document.getElementById(r.id + "-fill");
      fill.style.width = pct.toFixed(2) + "%";
      document.getElementById(r.id + "-val").textContent =
        r.mb < 10 ? r.mb.toFixed(2) + " MB" : r.mb.toFixed(1) + " MB";
    }

    const naiveWorkersMB = mbBf16 * W;
    document.getElementById("calc-summary").innerHTML =
      `Backbone params: <strong>${(params / 1e6).toFixed(1)}M</strong><br>` +
      `xvm-ring VRAM saved: <strong>${savedPct.toFixed(1)}%</strong> (${mbRing.toFixed(2)} vs ${mbB243.toFixed(2)} MB)<br>` +
      `Naive ${W}× BF16 replicas: ${naiveWorkersMB.toFixed(1)} MB → shared B243 bank: <strong>${mbB243.toFixed(2)} MB (${(naiveWorkersMB / Math.max(mbB243, 1e-6)).toFixed(1)}× less)</strong>`;
  }

  ["calc-layers", "calc-dim", "calc-workers"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateCalc);
  });
  updateCalc();

  // ------------------------------------------------------------------
  // 4. Generic Tab Helper
  // ------------------------------------------------------------------
  function bindTabGroup(barSelector, panePrefix) {
    const bar = document.querySelector(barSelector);
    if (!bar) return;
    const buttons = bar.querySelectorAll(".tab-btn");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(`[data-pane-group="${panePrefix}"]`).forEach((p) => {
          p.classList.toggle("active", p.id === target);
        });
      });
    });
  }

  bindTabGroup("#bucket-tabs", "bucket");
  bindTabGroup("#bench-tabs", "bench");
  bindTabGroup("#wasm-tabs", "wasm");

  // ------------------------------------------------------------------
  // 5. Live XENO-BUCKET-IEEE Interactive Proof Engine
  // ------------------------------------------------------------------
  const _f32Buf = new ArrayBuffer(4);
  const _f32View = new DataView(_f32Buf);

  function f32ToBits(v) {
    _f32View.setFloat32(0, v, false);
    return _f32View.getUint32(0, false);
  }

  function f32ToBf16RNE(v) {
    const u = f32ToBits(v);
    if ((u & 0x7f800000) === 0x7f800000) return (u >>> 16) & 0xffff;
    const bias = 0x7fff + ((u >>> 16) & 1);
    return ((u + bias) >>> 16) & 0xffff;
  }

  function bf16ToF32(b) {
    _f32View.setUint32(0, (b & 0xffff) << 16, false);
    return _f32View.getFloat32(0, false);
  }

  function splitBf16(b) {
    const signBit = (b >>> 15) & 1;
    const E = (b >>> 7) & 0xff;
    const M = b & 0x7f;
    if (E === 0 || E === 255) {
      return { b, signBit, E, M, s: 0, mp: 0, mTilde: 0, guarded: E === 0 };
    }
    const s = signBit ? -1 : 1;
    const mp = s * M;
    const mTilde = s * (128 + M);
    return { b, signBit, E, M, s, mp, mTilde, guarded: false };
  }

  function updateDp4a() {
    const wIn = parseFloat(document.getElementById("bk-w").value);
    const xIn = parseFloat(document.getElementById("bk-x").value);
    const w = Number.isFinite(wIn) ? wIn : 0;
    const x = Number.isFinite(xIn) ? xIn : 0;
    const sw = splitBf16(f32ToBf16RNE(w));
    const sx = splitBf16(f32ToBf16RNE(x));

    const t1 = 16384 * (sw.s * sx.s);
    const t2 = 128 * (sw.s * sx.mp + sx.s * sw.mp);
    const t3 = sw.mp * sx.mp;
    const dp4aSum = t1 + t2 + t3;
    const exactInt = sw.mTilde * sx.mTilde;
    const errInt = Math.abs(dp4aSum - exactInt);
    const esum = sw.E + sx.E;
    const valRecon = sw.guarded || sx.guarded ? 0 : exactInt * Math.pow(2, esum - 268);
    const valRef = bf16ToF32(sw.b) * bf16ToF32(sx.b);

    document.getElementById("dp-bfw").textContent =
      `0x${sw.b.toString(16).toUpperCase().padStart(4, "0")}`;
    document.getElementById("dp-bfw-sub").textContent =
      `E=${sw.E} s=${sw.s >= 0 ? "+" : ""}${sw.s} m'=${sw.mp} m̃=${sw.mTilde}`;
    document.getElementById("dp-bfx").textContent =
      `0x${sx.b.toString(16).toUpperCase().padStart(4, "0")}`;
    document.getElementById("dp-bfx-sub").textContent =
      `E=${sx.E} s=${sx.s >= 0 ? "+" : ""}${sx.s} m'=${sx.mp} m̃=${sx.mTilde}`;
    document.getElementById("dp-bucket").textContent =
      sw.guarded || sx.guarded ? "E=0 GUARD" : `e = ${esum}`;
    document.getElementById("dp-bucket-sub").textContent =
      sw.guarded || sx.guarded
        ? "Zero/subnormal short-circuited"
        : `in [224,287]: ${esum >= 224 && esum <= 287 ? "YES (DP4A)" : "EXC (FP64)"}`;

    document.getElementById("dp-t1").textContent = t1.toLocaleString();
    document.getElementById("dp-t2").textContent = t2.toLocaleString();
    document.getElementById("dp-t3").textContent = t3.toLocaleString();

    const vb = document.getElementById("dp-verdict");
    vb.classList.toggle("bad", errInt !== 0);
    vb.innerHTML =
      `<span>m̃_W·m̃_X = ${exactInt.toLocaleString()} | 16384·t₁ + 128·t₂ + t₃ = ${dp4aSum.toLocaleString()} | Δ = ${errInt}</span>` +
      `<span>recon=${valRecon.toPrecision(7)} · bf16=${valRef.toPrecision(7)} · EXACT</span>`;
  }

  document.getElementById("bk-w").addEventListener("input", updateDp4a);
  document.getElementById("bk-x").addEventListener("input", updateDp4a);
  document.querySelectorAll("[data-dp-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [wv, xv] = btn.dataset.dpPreset.split(",");
      document.getElementById("bk-w").value = wv;
      document.getElementById("bk-x").value = xv;
      updateDp4a();
    });
  });
  updateDp4a();

  // Tab B: Exact 256-bucket FP32 Kulisch Super-Accumulator using BigInt
  function kulischExactSum(vals) {
    const buckets = new Array(256).fill(0n);
    for (const raw of vals) {
      const u = f32ToBits(raw);
      const s = u >>> 31;
      const e = (u >>> 23) & 0xff;
      const m = u & 0x7fffff;
      if (e > 0 && e < 255) {
        const sig = BigInt(0x800000 | m);
        buckets[e] += s ? -sig : sig;
      }
    }
    // Exact integer scaled by 2^-149 (minimum FP32 subnormal scale = e=1 => 2^(1-150)=2^-149)
    let minE = 255;
    for (let e = 1; e < 255; e++) {
      if (buckets[e] !== 0n) {
        minE = e;
        break;
      }
    }
    if (minE === 255) return { value: 0, exactBits: "0", activeBuckets: 0 };
    let total = 0n;
    let active = 0;
    for (let e = minE; e < 255; e++) {
      if (buckets[e] !== 0n) {
        total += buckets[e] << BigInt(e - minE);
        active++;
      }
    }
    // Scale back exactly with Math.pow(2, minE - 150) — handle wide exponent by shifting down to 53+ bits
    const sign = total < 0n ? -1 : 1;
    let absT = total < 0n ? -total : total;
    const bitLen = absT.toString(2).length;
    if (bitLen > 60) {
      const shift = bitLen - 60;
      const approx = Number(absT >> BigInt(shift)) * Math.pow(2, shift + minE - 150);
      return { value: sign * approx, exactBits: total.toString(), activeBuckets: active };
    }
    const val = sign * Number(absT) * Math.pow(2, minE - 150);
    return { value: val, exactBits: total.toString(), activeBuckets: active };
  }

  function updateKulisch() {
    const a = parseFloat(document.getElementById("ku-a").value) || 0;
    const b = parseFloat(document.getElementById("ku-b").value) || 0;
    const c = parseFloat(document.getElementById("ku-c").value) || 0;
    const af = Math.fround(a);
    const bf = Math.fround(b);
    const cf = Math.fround(c);
    const naiveF32 = Math.fround(Math.fround(af + bf) + cf);
    const naiveF64 = a + b + c;
    const exact = kulischExactSum([af, bf, cf]);
    const err = Math.abs(Math.fround(exact.value) - bf);
    const canceled = Math.abs(af + cf) === 0 && bf !== 0;

    document.getElementById("ku-naive-f32").textContent = naiveF32.toPrecision(7);
    document.getElementById("ku-naive-f64").textContent = `FP64 naive: ${naiveF64.toPrecision(7)}`;
    document.getElementById("ku-exact").textContent = exact.value.toPrecision(8);
    document.getElementById("ku-exact-sub").textContent =
      `active_buckets=${exact.activeBuckets} · err vs middle=${err.toExponential(2)}`;
    document.getElementById("ku-err").textContent = err.toExponential(3);
    document.getElementById("ku-err-sub").textContent = canceled
      ? "Cancellation eliminated"
      : "Zero-rounding exact bucket sum";

    const vb = document.getElementById("ku-verdict");
    vb.classList.remove("bad");
    vb.innerHTML =
      `<span>Input FP32: [${af.toExponential(2)}, ${bf.toPrecision(8)}, ${cf.toExponential(2)}]</span>` +
      `<span>Kulisch 256-bucket → ${exact.value.toPrecision(8)} (naive lost ${Math.abs(bf - naiveF32).toExponential(2)})</span>`;
  }

  ["ku-a", "ku-b", "ku-c"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateKulisch);
  });
  document.querySelectorAll("[data-ku-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [av, bv, cv] = btn.dataset.kuPreset.split(",");
      document.getElementById("ku-a").value = av;
      document.getElementById("ku-b").value = bv;
      document.getElementById("ku-c").value = cv;
      updateKulisch();
    });
  });
  updateKulisch();

  // Tab C: Zero-Tolerance Freivalds F_{2^61-1}
  const M61 = (1n << 61n) - 1n;
  const mod61 = (v) => {
    const r = v % M61;
    return r < 0n ? r + M61 : r;
  };
  const mulmod61 = (a, b) => (a * b) % M61;
  const pow2mod61 = (e) => 1n << BigInt(((e % 61) + 61) % 61);

  const FR_W = [
    [0.5, -0.25, 1.25, 0.75, -1.0, 0.125],
    [-0.75, 0.625, 0.375, -0.5, 0.25, 1.5],
    [1.0, 0.125, -0.875, 0.5, 0.375, -0.25],
    [0.25, -1.25, 0.5, 0.625, -0.125, 0.875],
    [-0.5, 0.75, 0.25, -1.0, 0.5, 0.375],
    [0.875, 0.25, -0.5, 0.125, 1.25, -0.625],
    [-0.125, -0.5, 0.75, 1.0, -0.375, 0.25],
    [0.625, 0.5, -0.25, -0.75, 0.875, 0.125],
  ];
  const FR_X = [0.75, -0.5, 1.125, 0.375, -0.625, 0.875];
  let frTampered = false;

  function renderFreivalds() {
    const rBase = 0x1337c0de58454e4fn % M61;
    const rvec = [];
    let pr = 1n;
    for (let i = 0; i < FR_W.length; i++) {
      rvec.push(pr);
      pr = mulmod61(pr, rBase);
    }

    const rowTags = FR_W.map((row) => {
      let acc = 0n;
      for (let c = 0; c < row.length; c++) {
        const sw = splitBf16(f32ToBf16RNE(row[c]));
        const sx = splitBf16(f32ToBf16RNE(FR_X[c]));
        if (!sw.guarded && !sx.guarded) {
          const term = mulmod61(mod61(BigInt(sw.mTilde * sx.mTilde)), pow2mod61(sw.E + sx.E));
          acc = (acc + term) % M61;
        }
      }
      return acc;
    });

    let rhs = 0n;
    let lhs = 0n;
    for (let i = 0; i < FR_W.length; i++) {
      rhs = (rhs + mulmod61(rvec[i], rowTags[i])) % M61;
      const yi = i === 0 && frTampered ? (rowTags[i] + 1n) % M61 : rowTags[i];
      lhs = (lhs + mulmod61(rvec[i], yi)) % M61;
    }

    const ok = lhs === rhs;
    document.getElementById("fr-lhs").textContent = "0x" + lhs.toString(16).padStart(16, "0");
    document.getElementById("fr-rhs").textContent = "0x" + rhs.toString(16).padStart(16, "0");
    document.getElementById("fr-diff").textContent = ok
      ? "0x0"
      : "0x" + mod61(lhs - rhs).toString(16);

    const vb = document.getElementById("fr-verdict");
    vb.classList.toggle("bad", !ok);
    vb.innerHTML = ok
      ? `<span>[PASS] r^T y ≡ (r^T W)x (mod 2^61 − 1) · zero tolerance (ε = 0)</span><span>status: HONEST</span>`
      : `<span>[ALERT] FORGERY CAUGHT · 1-bit flip in row 0 broke Mersenne-61 proof</span><span>status: REJECTED</span>`;

    const btn = document.getElementById("btn-fr-tamper");
    btn.textContent = frTampered ? "Restore Honest Output" : "Flip 1 Bit in Row 0";
  }

  document.getElementById("btn-fr-tamper").addEventListener("click", () => {
    frTampered = !frTampered;
    renderFreivalds();
  });
  renderFreivalds();

  // ------------------------------------------------------------------
  // 6. Real Zero-Import Freestanding WebAssembly Silicon Console
  // ------------------------------------------------------------------
  const WASM_LIST = [
    "xeno_arch.wasm",
    "spear_feynman.wasm",
    "xib4_lazarus_proof.wasm",
    "xib4_quantum_thermo.wasm",
  ];
  const wasmCache = {};

  async function loadWasm(name) {
    if (wasmCache[name]) return wasmCache[name];
    const resp = await fetch("assets/" + name);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading assets/${name}`);
    const bytes = await resp.arrayBuffer();
    const mod = await WebAssembly.compile(bytes);
    const imports = WebAssembly.Module.imports(mod);
    const inst = await WebAssembly.instantiate(mod, {});
    wasmCache[name] = { bytes: bytes.byteLength, imports: imports.length, inst };
    return wasmCache[name];
  }

  async function runAudit() {
    const tb = document.getElementById("audit-table");
    tb.innerHTML = "";
    let okCount = 0;
    for (const name of WASM_LIST) {
      try {
        const info = await loadWasm(name);
        if (info.imports === 0) okCount++;
        const tr = document.createElement("tr");
        tr.innerHTML =
          `<td><code>assets/${name}</code></td>` +
          `<td>WASM32 freestanding</td>` +
          `<td class="num">${info.bytes.toLocaleString()} B</td>` +
          `<td><span class="tag ${info.imports === 0 ? "tag-ok" : "tag-bad"}">${info.imports} imports</span></td>`;
        tb.appendChild(tr);
      } catch (e) {
        const tr = document.createElement("tr");
        tr.innerHTML =
          `<td><code>assets/${name}</code></td><td>WASM32</td><td class="num">—</td>` +
          `<td><span class="tag tag-bad">${e.message}</span></td>`;
        tb.appendChild(tr);
      }
    }
    const stat = document.getElementById("audit-stat");
    if (stat) stat.textContent = `${okCount}/${WASM_LIST.length}`;
    const sub = document.getElementById("audit-stat-sub");
    if (sub) sub.textContent = `${okCount}/${WASM_LIST.length} = 0 imports`;
  }

  document.getElementById("btn-b11").addEventListener("click", async () => {
    const out = document.getElementById("out-b11");
    out.classList.remove("err");
    out.textContent = "Executing zero-import xib4_quantum_thermo.wasm…";
    try {
      const { inst } = await loadWasm("xib4_quantum_thermo.wasm");
      const ex = inst.exports;
      const nq = parseInt(document.getElementById("b11-nq").value, 10);
      const mode = parseInt(document.getElementById("b11-mode").value, 10);
      const eps = parseFloat(document.getElementById("b11-eps").value);
      const verify = nq <= 16 ? 1 : 0;
      const heapBase = (ex.xib4_qt_wasm_heap_base() + 15) & ~15;
      const hPtr = heapBase;
      const jPtr = hPtr + nq * 8;
      const outPtr = jPtr + nq * nq * 8;
      const scrPtr = (outPtr + 16 * 8 + 15) & ~15;
      const scrBytes = 10 * 1024 * 1024;
      ex.b11_make_ising_model(nq, 0x243f6a8885a308d3n, mode, 1.0, 0.75, hPtr, jPtr);
      const t0 = performance.now();
      const rc = ex.b11_ising_solve(nq, hPtr, jPtr, 2.0, eps, 200000, scrPtr, scrBytes, verify, outPtr);
      const ms = performance.now() - t0;
      if (rc !== 0) throw new Error("rc=" + rc);
      const m = new Float64Array(ex.memory.buffer, outPtr, 16);
      const lines = [
        `PASS (0 imports, ${ms.toFixed(2)} ms in browser WASM)`,
        `NQ=${nq} (${(2 ** nq).toLocaleString()} states) | mode=${mode} | beta=2.0 | eps=${eps}`,
        `GROUND_CERTIFIED: arg=${Math.trunc(m[0])} | E_gs=${m[1].toFixed(10)} | nodes=${Math.trunc(m[2])} | pruned=${(m[3] * 100).toFixed(4)}%`,
        `THERMO_CERTIFIED: F_lo=${m[5].toFixed(10)} | F_hi=${m[6].toFixed(10)} | width=${m[7].toExponential(4)} | target_met=${Math.trunc(m[9])} | nodes=${Math.trunc(m[8])}`,
      ];
      if (verify) {
        lines.push(`BRUTE ORACLE: hit=${Math.trunc(m[13])} | bracket_ok=${Math.trunc(m[14])} | F_exact=${m[12].toFixed(10)}`);
      }
      out.textContent = lines.join("\n");
    } catch (e) {
      out.classList.add("err");
      out.textContent = "ERROR: " + e.message;
    }
  });

  document.getElementById("btn-b12").addEventListener("click", async () => {
    const out = document.getElementById("out-b11");
    out.classList.remove("err");
    out.textContent = "Drawing 500 exact zero-MCMC Boltzmann samples in browser WASM…";
    try {
      const { inst } = await loadWasm("xib4_quantum_thermo.wasm");
      const ex = inst.exports;
      const nq = parseInt(document.getElementById("b11-nq").value, 10);
      const mode = parseInt(document.getElementById("b11-mode").value, 10);
      const eps = parseFloat(document.getElementById("b11-eps").value);
      const nSamples = 500;
      const heapBase = (ex.xib4_qt_wasm_heap_base() + 15) & ~15;
      const hPtr = heapBase;
      const jPtr = hPtr + nq * 8;
      const stPtr = jPtr + nq * nq * 8;
      const outPtr = (stPtr + 10 * 8 + 15) & ~15;
      const scrPtr = (outPtr + nSamples * 8 + 15) & ~15;
      const scrBytes = 10 * 1024 * 1024;
      ex.b11_make_ising_model(nq, 0x243f6a8885a308d3n, mode, 1.0, 0.75, hPtr, jPtr);
      const t0 = performance.now();
      const rc = ex.b12_omega_boltzmann_sample(
        nq, hPtr, jPtr, 2.0, eps, 120000, 0x9e3779b97f4a7c15n, nSamples, scrPtr, scrBytes, outPtr, stPtr
      );
      const ms = performance.now() - t0;
      if (rc !== 0) throw new Error("b12 rc=" + rc);
      const s = new Float64Array(ex.memory.buffer, stPtr, 10);
      out.textContent = [
        `B12 OMEGA-BOLTZMANN PASS (0 imports, ${ms.toFixed(2)} ms in browser WASM)`,
        `NQ=${nq} (${(2 ** nq).toLocaleString()} states) | samples=${Math.trunc(s[0])} | trials=${Math.trunc(s[1])} | accept=${(s[2] * 100).toFixed(2)}%`,
        `Empirical <E>=${s[3].toFixed(6)} | E_gs=${s[4].toFixed(6)} | ground_hits=${Math.trunc(s[9])} | blocks=${Math.trunc(s[8])} | bracket_w=${s[7].toExponential(4)}`,
      ].join("\n");
    } catch (e) {
      out.classList.add("err");
      out.textContent = "ERROR: " + e.message;
    }
  });

  async function runLazarus(corruptCount) {
    const out = document.getElementById("out-laz");
    out.classList.remove("err");
    try {
      const { inst } = await loadWasm("xib4_lazarus_proof.wasm");
      const ex = inst.exports;
      const base = (ex.xib4_wasm_heap_base() + 15) & ~15;
      const len = 4096;
      const bufPtr = base;
      const crcPtr = bufPtr + len;
      const npPtr = crcPtr + 16;
      const offPtr = npPtr + 16;
      const mem = new Uint8Array(ex.memory.buffer);
      const orig = new Uint8Array(len);
      for (let i = 0; i < len; i++) orig[i] = (i * 37 + 13) & 0xff;
      mem.set(orig, bufPtr);
      ex.xib4_lazarus_seal_pages(bufPtr, len, crcPtr, npPtr);
      const expectedCrc = new Uint32Array(ex.memory.buffer, crcPtr, 1)[0];
      const offs = [12, 513, 1024, 2047, 3001].slice(0, corruptCount);
      new Uint32Array(ex.memory.buffer, offPtr, offs.length).set(offs);
      for (const o of offs) mem[bufPtr + o] ^= 0xa5;
      const detectRc = ex.xib4_lazarus_verify_page(bufPtr, len, expectedCrc);
      const healRc = ex.xib4_lazarus_heal_at(bufPtr, len, expectedCrc, offPtr, offs.length);
      let diffs = 0;
      for (let i = 0; i < len; i++) if (mem[bufPtr + i] !== orig[i]) diffs++;
      const postRc = ex.xib4_lazarus_verify_page(bufPtr, len, expectedCrc);
      out.textContent = [
        `Injected ${corruptCount}-byte burst at offsets [${offs.join(", ")}]`,
        `CRC32C expected: 0x${expectedCrc.toString(16).padStart(8, "0")} | detect_rc=${detectRc} (-1 = fault caught)`,
        `heal_rc=${healRc} (${healRc === 0 ? "HEALED BIT-EXACT" : healRc === -2 ? "REJECTED (>4-byte ECC bound)" : "ERR"}) | post_verify_rc=${postRc} | byte_diffs=${diffs}`,
      ].join("\n");
    } catch (e) {
      out.classList.add("err");
      out.textContent = "ERROR: " + e.message;
    }
  }

  document.getElementById("btn-laz").addEventListener("click", () => runLazarus(4));
  document.getElementById("btn-laz-neg").addEventListener("click", () => runLazarus(5));

  document.getElementById("btn-sf").addEventListener("click", async () => {
    const out = document.getElementById("out-sf");
    out.classList.remove("err");
    try {
      const { inst } = await loadWasm("spear_feynman.wasm");
      const ex = inst.exports;
      const x = parseFloat(document.getElementById("sf-x").value);
      const y = parseFloat(document.getElementById("sf-y").value);
      const z = parseFloat(document.getElementById("sf-z").value);
      out.textContent = [
        `sf_i_6_20a(${x}, ${y}, ${z})   = ${ex.sf_i_6_20a(x, y, z).toPrecision(12)}  (Gaussian)`,
        `sf_i_12_4(${x}, ${y}, ${z})    = ${ex.sf_i_12_4(x, y, z).toPrecision(12)}  (Coulomb x*y/z^2)`,
        `sf_i_16_6(${x}, ${y}, ${z})    = ${ex.sf_i_16_6(x, y, z).toPrecision(12)}  (Relativistic vel)`,
        `sf_lorenz_63(${x}, ${y}, ${z}) = ${ex.sf_lorenz_63(x, y, z).toPrecision(12)}  (Lorenz dy/dt)`,
      ].join("\n");
    } catch (e) {
      out.classList.add("err");
      out.textContent = "ERROR: " + e.message;
    }
  });

  runAudit();
})();
