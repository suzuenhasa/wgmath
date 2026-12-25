# `wgnum` — WebGPU Numerics: The Complete 10-Pillar CUDA Math Toolkit for Every GPU

> **`wgBLAS` · `wgSOLVER` · `wgSPARSE` · `wgFFT` · `wgThrust` · `wgRAND` · `wgTENSOR` · `wgDNN` · `wgGRAPH` · `wgSPATIAL` · `df64`**
>
> **Zero-dependency, cross-vendor, pure-WGSL GPU computing toolkit (68 shaders)** — verified head-to-head on identical silicon (**RTX 2070**) against real NVIDIA `libcublas.so`, `libcusolver.so`, `libcusparse.so`, `libcufft.so`, `libcurand.so`, and **`cuDNN 9.10`**, and statically validated across **both** Chrome/Edge **Dawn/Tint** (DX12) and Rust **`wgpu` / `naga`** (Vulkan / Metal / DX12).

Built by `@suzuenhasa`.

### Documentation & Guides
- **[Getting Started (`docs/GETTING_STARTED.md`)](docs/GETTING_STARTED.md)** — Runnable Browser JS/TS & Native Rust `wgpu` examples, NumPy/SciPy/CUDA cheat-sheet, and the 5 WebGPU gotchas.
- **[Thinking in GPU (`docs/THINKING_IN_GPU.md`)](docs/THINKING_IN_GPU.md)** — **For scientists coming from CPU code (Python / SciPy / R / Fortran):** the 6 concrete transformations (AoS→SoA batching, Casorati SVD video stacking, selective `df64`, `SELL-32` & deadlock-free DAG level-sets, Top-$K$ subspace PCA, and VRAM residency) that turn sequential science loops into 50×–3,000× GPU speedups!
- **[Three.js WebGPU Integration (`docs/THREEJS_INTEGRATION.md`)](docs/THREEJS_INTEGRATION.md)** — Shared `GPUDevice`, zero-copy VRAM interop, `vec3` 16-byte padding traps, and large-world precision rules for 3D scientific viewers.
- **[Complete API & 67-Shader Reference (`docs/API_REFERENCE.md`)](docs/API_REFERENCE.md)** — Every JS SDK encoder, Rust host helper, and `.wgsl` shader catalog entry across all 10 CUDA-equivalent pillars.
- **[Standalone Runnable Examples & 3D Physical Showcases (`examples/`)](examples/index.html)** — **10 self-contained HTML+JS examples** (`bun run web/server.ts` → `http://localhost:8787/examples/`), including 4 GPU transformation tutorials (`01`–`04`) plus **6 live 100%-`wgnum` 3D physical showcases**: 8-$\lambda$ Spectral Ocean (`05`), Spectral Path-Traced Diamonds & Prisms (`06`), 65K-Star Colliding Galaxies & Geodesic Black Hole Lensing (`07`), Volumetric Cloudscape & Storm Sky (`08`), 32K Topological Starling Murmuration & Bioluminescent Abyss (`09`), and 24K 3D SPH Water & Molten Magma Tank (`10`).
- **[M7–M10 Complete CUDA Kit Arena (`web/m7_m10.html`)](web/m7_m10.html)** — Live verification & RTX 2070 head-to-head benchmark suite for `wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, and `wgSPATIAL` (`http://localhost:8787/m7_m10.html`).

---

## Headline Results — WebGPU vs. Real NVIDIA CUDA / cuRAND / cuDNN 9 (Exact Same RTX 2070!)

All WebGPU timings report **sustained median** hardware **`timestamp-query`** latency in Dawn/DX12 (`benchmarks/webgpu_rtx2070_m*.json`); all CUDA baselines are measured via CUDA Events on the exact same RTX 2070 against real `libcublas.so`, `libcusolver.so`, `libcusparse.so`, `libcufft.so`, `libcurand.so`, and PyTorch 2.10 **`cuDNN 9.10`** (`benchmarks/cuda_oracle/`). Every kernel is verified against independent FP64 / bit-exact ground truth.

### Milestones 0–6: Linear Algebra, Dense/Sparse Solvers, Spectral FFT & Parallel Primitives
| Pillar | Kernel | Problem Size | Real NVIDIA CUDA (`RTX 2070`) | Pure-WGSL WebGPU (Median) | **% of CUDA / Speedup** | Verified Error (vs FP64) |
|---|---|---|---:|---:|---:|---|
| **`wgSOLVER`** | **Batched SVD (`gesvdjBatched`)** | `10,000 × 16×16` | `466 kMat/s` (`21.46 ms`) | **`2,501 kMat/s`** (`4.00 ms`, p95 `4.46 ms`) | **🏆 `536.7%` (5.37×)** | `recon = 3.7e-6`, `orthoU = 7.3e-7` |
| **`wgSOLVER`** | **Batched Cholesky (`potrfBatched`)** | `100,000 × 16×16` | `25,617 kMat/s` (`3.90 ms`) | **`72,661 kMat/s`** (`1.38 ms`, p95 `1.64 ms`) | **🏆 `283.6%` (2.84×)** | `err = 1.4e-7`, `0` fails |
| **`wgSPARSE`** | **Batched Tridiagonal (`gtsv2`)** | `100,000 × 64` (SoA) | `88,816 kSys/s` (`1.13 ms`) | **`250,829 kSys/s`** (`0.40 ms`) | **🏆 `282.4%` (2.82×)** | `err = 8.5e-8` |
| **`wgBLAS`** | **Hardware-FMA `DF64-GEMM` (0 `f64` HW!)** | `1024×1024` | `236.4 GFLOPS` (`cuBLAS DGEMM`) | **`423.7 GFLOPS`** (`5.07 ms`) | **🏆 `179.3%` (1.79×)** | **`rel_L2 = 2.59e-14`** |
| **`wgFFT`** | **14-Digit `df64` 1D FFT (0 `f64` HW!)** | `1024 × 1,024` | `73.0 GFLOPS` (`0.719 ms`, `cuFFT Z2Z`) | **`89.7 GFLOPS`** (`0.584 ms`, p95 `0.688 ms`) | **🏆 `123.0%` (1.23×)** | **FMA & Dekker: `9.56e-15`!** |
| **`wgSOLVER`** | **Batched `3×3` Polar (`F = R S`)** | `1,000,000 × 3×3` | `3,386 MMat/s` (`0.30 ms`) | **`3,815 MMat/s`** (`0.26 ms`) | **🏆 `112.7%`** | `ortho = 4.2e-7`, `NaN = 0` |
| **`wgSPARSE`** | **CUDA 12/13 `SELL-32 SpMV`** | `1M rows` (`6.94M nnz`) | `313.4 GB/s` (`0.215 ms`) | **`332.3 GB/s`** (`0.203 ms`) | **🏆 `106.0%`** | `0.0` diff vs CSR (`117×` vs JS) |
| **`wgSPARSE`** | **GNN `CSR × Dense` `SpMM`** | `262k rows × 32 cols` | `140.3 GFLOPS` (`0.83 ms`) | **`121.9 GFLOPS`** (`0.95 ms`) | **`86.9%`** | `err = 5.1e-8` |
| **`wgBLAS`** | **Tiled `SGEMM v2`** | `1024` / `2048` | `5.12` / `5.86 TFLOPS` | **`4.37`** / **`4.41 TFLOPS`** | **`85.4%` / `75.2%`** | `3,857×` vs CPU JS, `17.6×` vs naive |
| **`wgFFT`** | **2D Complex FFT (`fft_2d_c2c`)** | `1024 × 1024` | `549.0 GFLOPS` (`0.191 ms`, `cuFFT 2D`) | **`372.1 GFLOPS`** (`0.282 ms`, p95 `0.284 ms`) | **`67.8%`** | Parseval `1.1e-6`, DC `6.5e-7` |
| **`wgSOLVER`** | **Batched SymEigen (`syevjBatched`)** | `10,000 × 16×16` | `3,957 kMat/s` (`2.53 ms`) | **`2,543 kMat/s`** (`3.93 ms`) | **`64.3%`** | `res = 3.4e-6`, sorted exact |
| **`wgFFT`** | **Fused 1D `R2C` / `C2R` (Single-Pass)** | `4096 × 1,024` reals | `1,303 GFLOPS` (`0.097 ms`, `cuFFT R2C`) | **`576.0 GFLOPS`** (`0.218 ms`, p95 `0.245 ms`) | **`44.2%`** | `R2C = 3.8e-7`, `C2R` rt `6.3e-7` |
| **`wgSOLVER`** | **Top-16 Large SymEigen (`syevdx` / PCA)** | `1024` / `2048` | `26.60` / `99.97 ms` (full `Ssyevd`) | **`12.31 ms`** / **`24.43 ms`** (±0.02 ms) | **🏆 `2.16×` / `4.09×` vs full `Ssyevd`** | `lam = 1.8e-6`, `res = 1.9e-6` |
| **`wgSOLVER`** | **Randomized Low-Rank SVD (`gesvdr`)** | `1024×1024` Rank-16 | `1,179.6 ms` (full `Sgesvd`) | **`18.98 ms`** (±0.00 ms) | **🏆 `62.1×` vs full `Sgesvd`** | `sig = 5.1e-7`, `res = 4.6e-7` |
| **`wgBLAS`** | **Exact `df64` `DOT` / `AXPY`** | `16M f32` | `363 GB/s` (`STREAM`) | **`431.2`** / **`409.6 GB/s`** | **`96.2%` of GDDR6 peak** | `2.6M×` more accurate than `f32` |
| **`wgSPARSE`** | **3D Poisson PDE `Jacobi-PCG` (`df64` dots)** | `262,144` unknowns (`120 it`) | Full 3D PDE | **`14.91 ms`** (`0.124 ms/it`) | **67 PDEs/sec** | **`‖r‖/‖b‖ = 1.46e-9`** |
| **`wgSPARSE`** | **Deadlock-Free Level-Set `IC(0)`** | `262k rows` (`190` waves) | Zero-fill SPD factor | **`1.73 ms`** (`600 Mnnz/s`) | **Zero spin-waits** | `IC(0)-PCG` → **`3.98e-18`** |
| **`wgSPARSE`** | **Parallel `csrcolor` / `BSR 3×3` / `SDDMM`** | `262k–298k` | Sparse Graph & 3D FEA | **`0.39 ms`** / **`215.4 GB/s`** / **`43.4 GF`** | — | `0` conflicts / `5.0e-8` / `8.8e-8` |
| **`wgThrust`** | **Deadlock-Free `Radix Sort KV` / `Scan`** | `4.19M` KV / `16M` u32 | Target `100–300 Mpairs/s` | **`168.9 Mpairs/s`** / **`188.3 GB/s`** | **Zero spin-waits** | **Bit-exact** |
| **`wgSOLVER`** | **Dense Blocked `potrf` / `getrf` / `geqrf`** | `2048×2048` | `cuSOLVER` | `20.8` / `113.6` / `171.0 ms` | Full Trinity | `5.8e-8` / `4.3e-6` / `1.1e-7` |

### Milestones 7–10: `wgRAND` (`cuRAND`), `wgTENSOR` (`cuTENSOR`), `wgDNN` (`cuDNN 9`), `wgGRAPH` (`cuGraph`) & `wgSPATIAL` (`cuSpatial` / LBVH)
All short kernels are multi-rep bracketed (`6–40×` per timestamp pair) past Dawn's 65.536 µs quantization mask (`benchmarks/webgpu_rtx2070_m7_m10.json`), LBVH refit uses strictly race-free double-buffered ping-pong waves, Sobol32 times real Owen scrambling, and PageRank verifies transposed $M^T$ + teleportation against full 262,144-node CPU FP64!

| Pillar | Kernel | Problem Size | Real NVIDIA CUDA / cuDNN 9 (`RTX 2070`) | Pure-WGSL WebGPU (Median) | **% of CUDA / Speedup** | Verified Accuracy (`25/25 PASS`) |
|---|---|---|---:|---:|---:|---|
| **`wgRAND`** | **`Philox4x32-10` Bit-Exact Oracle** | `16 u32` words | NVIDIA `curand_philox4x32_x.h` | **`0 bit diffs`** | **🏆 `100% BIT-EXACT`** | Exact match to NVIDIA cuRAND |
| **`wgRAND`** | **`Philox4x32` Poisson($\lambda=8$, SMEM CDF)** | `16M u32` (`64 MB`) | `2.505 ms` (`26.8 GB/s`, `cuRAND`) | **`0.508 ms`** (`132.1 GB/s`, 4×) | **🏆 `493.3%` (4.93×)** | `μ=7.997`, `σ²=7.990` (`1M` val) |
| **`wgRAND`** | **`Philox4x32` Box-Muller Normal** | `64M f32` (`256 MB`) | `2.947 ms` (`91.1 GB/s`, `cuRAND`) | **`1.114 ms`** (`240.9 GB/s`, 2×) | **🏆 `264.5%` (2.65×)** | `μ=-0.0008`, `σ=1.0001` (`2M` val) |
| **`wgRAND`** | **`Philox4x32` Uniform `(0, 1]`** | `64M f32` (`256 MB`) | `2.536 ms` (`105.8 GB/s`, `cuRAND`) | **`1.049 ms`** (`256.0 GB/s`, 2×) | **🏆 `241.9%` (2.42×)** | `μ=0.4999`, `σ²=0.0833` (`2M` val) |
| **`wgRAND`** | **`Sobol32` QMC (64D + Owen Scramble ON)** | `256K × 64D` (`16M`) | `0.672 ms` (`99.9 GB/s`, unscrambled) | **`0.694 ms`** (`96.8 GB/s`, 6×) | **`96.9%`** *(with Owen ON!)* | 8D QMC err = **`3.86e-5`** |
| **`wgTENSOR`** | **4D Permute `NCHW → NHWC` (SMEM)** | `64⁴` (`16.8M f32`) | `1.759 ms` (`76.3 GB/s`, CUDA) | **`0.341 ms`** (`393.8 GB/s`, 10×) | **🏆 `516.1%` (5.16×)** | **`maxErr = 0`** |
| **`wgTENSOR`** | **4D `einsum("ijkl,klmn->ijmn")`** | `16×16×32×32` | `0.306 ms` (`0.44 TF`, cuBLAS) | **`0.128 ms`** (`1.05 TFLOPS`, 20×) | **🏆 `239.5%` (2.40×)** | **`relL2 = 0.00e+0`** |
| **`wgTENSOR`** | **Batched `einsum("bhqd,bhkd->bhqk")`** | `96×256×256×64` | `0.447 ms` (`1.80 TF`, cuBLAS) | **`0.341 ms`** (`2.36 TFLOPS`, 10×) | **🏆 `131.1%`** | `relL2 = 1.48e-7` |
| **`wgTENSOR`** | **4D Mode Reduce (`df64` TwoSum)** | `64⁴ → 64²` (`16.8M`) | `0.508 ms` (`132.2 GB/s`, CUDA) | **`0.520 ms`** (`129.0 GB/s`, 8×) | **`97.6%`** | $\kappa=5\times 10^5$ err **`5.69e-11`** |
| **`wgDNN`** | **MaxPool2D `2×2` (+ Argmax)** | `16×64 @ 56×56` | `0.269 ms` (`59.8 GB/s`, `cuDNN 9`) | **`0.069 ms`** (`233.3 GB/s`, 40×) | **🏆 `390.3%` (3.90×)** | **`maxErr = 0`** |
| **`wgDNN`** | **LayerNorm / LLaMA RMSNorm** | `4096 × 1024` | `0.347 ms` (`96.8 GB/s`, PyTorch) | **`0.184 ms`** (`182.9 GB/s`, 20×) | **🏆 `188.9%` (1.89×)** | `maxErr = 9.36e-8` |
| **`wgDNN`** | **FlashAttention-2 (Causal, $O(N)$ VRAM)** | `4×8×1024×64` | `4.621 ms` (`0.93 TF`, PyTorch `MEM_EFF`*) | **`2.490 ms`** (`1.72 TFLOPS`, 2×) | **🏆 `185.6%` (1.86×)** | `relL2 = 2.30e-8` (`32` vs `128 MiB`) |
| **`wgDNN`** | **FlashAttention-2 Long Context (`4K` / `8K`)** | `4×8×{4096,8192}×64` | **Std Attn OOM (`2` / `8 GiB` scores!)** | **`47.35 ms`** / **`91.46 ms` (`3.01 TF`!)** | **🏆 `3.01 TFLOPS` in `256 MiB`!** | `relL2 = 4.35e-9` / **`2.14e-9`** |
| **`wgDNN`** | **DepthwiseConv2D `3×3` (SMEM Halo)** | `16×128 @ 56×56` | `0.853 ms` (`60.2 GB/s`, `cuDNN 9`) | **`0.606 ms`** (`84.8 GB/s`, 8×) | **🏆 `140.8%` (1.41×)** | `maxErr = 2.08e-7` |
| **`wgDNN`** | **Conv2D `3×3` + Bias + ReLU (ResNet)** | `8×64→128 @ 56×56` | `1.718 ms` (`2.15 TF`, `cuDNN 9`) | **`1.442 ms`** (`2.57 TFLOPS`) | **🏆 `119.1%`** | `relL2 = 5.97e-7` |
| **`wgDNN`** | **Online Safe Softmax (1-Warp `vec4`)** | `4096 × 1024` | `0.095 ms` (`351.4 GB/s`, `cuDNN 9`) | **`0.089 ms`** (`376.5 GB/s`, 25×) | **🏆 `107.1%`** | `maxErr = 4.42e-10` |
| **`wgGRAPH`** | **PageRank $M^T$ `SELL-32` + Teleport (30 it)** | `262K V / 1.8M E` | `4.673 ms` (`11.6 GE/s`, `cuSPARSE`+$M^T$) | **`1.922 ms`** (`28.3 GE/s`, 3×) | **🏆 `243.1%` (2.43×)** | **`relL2=2.42e-7` vs FP64**, `Σ=1.0000` |
| **`wgGRAPH`** | **Shiloach-Vishkin CC + Triangles + Jaccard** | `4K V / 4 comps` | `0.283 ms` (CUDA) | **`0.152 ms`** (25×) | **🏆 `186.4%` (1.86×)** | **4/4 comps, 4096/4096 tris** |
| **`wgGRAPH`** | **Frontier BFS (Fixed-Depth, 0 Host-Sync)** | `262K V / 1.8M E` | `0.488 ms` (`3.71 GTEPS`, 0-sync CUDA) | **`0.623 ms`** (`2.91 GTEPS`, 8×) | **`78.4%`** *(Dynamic: `50.2` vs `2.69 ms`)* | **`0` mismatches / 262,144 V** |
| **`wgSPATIAL`** | **Exact LBVH `k=8` k-NN Traversal** | `65K × 65K 3D` | `7.051 ms` (`9.3 Mq/s`, CUDA) | **`3.531 ms`** (`18.6 Mq/s`, 4×) | **🏆 `199.7%` (2.00×)** | **`100.0%` Exact Recall** (`1,024` checks) |
| **`wgSPATIAL`** | **Race-Free Double-Buf Morton+Karras LBVH** | `65,536` 3D pts | `1.719 ms` (`38.1 Mpts/s`, CUDA+Thrust) | **`1.475 ms`** (`44.4 Mpts/s`, 6×) | **🏆 `116.6%`** | Zero data races on AMD/Metal/Intel |
| **`wgSPATIAL`** | **Point-in-Polygon (64-Vertex)** | `1,048,576 pts` | `0.557 ms` (`1,884 Mpts/s`, CUDA) | **`0.465 ms`** (`2,254 Mpts/s`, 10×) | **🏆 `119.6%`** | **`0` diffs** (+ Haversine `2.8 m` err) |

*\*Note on Turing SM75 SDPA:* PyTorch 2.10+cu128 empirically rejects both FlashAttention (`sm80–sm121` required) and cuDNN 9 attention on RTX 2070 (SM75), executing CUTLASS `MEM_EFFICIENT` FP32 (`4.621 ms`). `wgnum`'s pure-WGSL FlashAttention-2 runs portable $O(N)$-VRAM causal attention in the browser at **`3.01 TFLOPS` for 8,192 tokens in 256 MiB** where materialized FP32 scores alone (`8 GiB`) exceed the card's entire VRAM!
---

## Core Engineering Guarantees

1. **100% Deadlock-Free Across Every GPU Vendor (NVIDIA, AMD, Intel & Apple Silicon Metal):**
   WebGPU does not guarantee forward progress across workgroups. Every primitive avoids cross-workgroup spin-waits — using **3-pass Reduce-Then-Scan**, **Topological DAG Level-Sets** (`SpSV` / `IC(0)`), **Ping-Pong Jones-Plassmann Graph Coloring** (`csrcolor`), and **Wavefront Bottom-Up LBVH AABB Refit** (`lbvh_refit_wave`).
2. **Automatic Compiler-Safe `df64` (~14.4 Decimal Digits, ZERO `f64` Hardware):**
   Runtime-uniform anti-reassociation guards + **automatic cached startup FMA-canary** inside `createWgNum()` (`detectDf64Capabilities()`). On true-FMA hardware (RTX/RDNA/Metal) it uses the single-rounding FMA fast path; on unfused-FMA backends (such as Chromium SwiftShader) the SDK **automatically switches to Veltkamp Dekker splitting**, maintaining `~1e-15` accuracy with zero caller configuration.
3. **Single Pure-WGSL Source of Truth (`shaders/`):**
   All **67 `.wgsl` shader files** (`1` shared `df64.wgsl` library + `66` compute & render modules) are shared verbatim between the zero-dependency **Browser TypeScript/JS SDK (`sdk/`)** and the **Native Rust `wgpu` crate (`rust/`)**, statically validated via both Chrome/Edge Dawn/Tint and Rust `naga`.

---

## Quickstart

### 1. Launch the Live Interactive 8-Showcase WebGPU Arena (Requires Bun + Chrome/Edge)
```bash
bun run web/server.ts
# Open http://localhost:8787 in Chrome or Edge!
```
Includes **8 live interactive Before-vs-After GPU showcases**:
- **Showcase G — Live 60 FPS `10,000 × 16×16` SVD Scientific Video Denoiser** — Draggable wipe pulling orbiting triple stars, spiral galaxy arms & Cryo-EM atomic lattices straight out of brutal sensor static using `gesvdj_batched_16.wgsl`!
- **Showcase H — Live 60 FPS 2D `wgFFT` Spectral Ocean & Optical Telescope Diffraction Lab** — Live Tessendorf Phillips 3D ocean waves (2D IFFT) & JWST 6-Hex / Hubble / EHT Fraunhofer diffraction PSF (2D FFT) vs. CPU JS!
- **Showcase F — 8,192-Strand (`262,144`-Vertex) 3D Hair & Fur (`gtsv2`)** — Implicit zero-stretch vs. melting explicit soft springs vs. exploding stiff explicit springs vs. CPU JS!
- **Showcase D — 294,912-Unknown HD Incompressible Neon Fluid (`768×384`)** — `wgSPARSE` 60 FPS swirling vortices vs. no-solver compressible mush vs. CPU JS slideshow!
- **Showcase E — Stiff Anisotropic 3D PDE Race (`1:1` → `1000:1`)** — Standard Jacobi-PCG vs. Deadlock-Free Level-Set `IC(0)-PCG`!
- **Showcase A — 8,192-Point Stiff Orbital Trajectory Fit (`deg 4..10`)** — Standard WebGPU `f32` crashing with `NaN` vs. exact `df64`!
- **Showcase B — 4-Way `2048×2048` Speed Shootout** — CPU JS (`15 s`) vs. Naive WGSL (`68 ms`) vs. Tiled `wgBLAS` (`3.89 ms`) vs. NVIDIA `cuBLAS` (`2.93 ms`)!
- **Showcase C — 11,970-Element Corotational Soft-Body FEM** — Interactive GPU vs. CPU toggle!

### 2. Run Automated Tests (Both JS SDK & Native Rust `naga` Validator)
```bash
# TypeScript/JS SDK manifest + math helpers + auto df64 FMA-canary fallback tests
cd sdk && bun test

# Native Rust crate — parses & validates ALL 67 WGSL shader files with `naga`!
cd rust && cargo test
```

### 3. Use in Browser TypeScript / JavaScript (`sdk/`)
```js
import { requestOptimalDevice, createWgNum } from "./sdk/index.js";

const { device } = await requestOptimalDevice();
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

// Optional eager probe (also runs automatically on first df64 call!)
const df64Caps = await wg.detectDf64Capabilities();

const enc = device.createCommandEncoder();
await wg.blas.encodeDf64Gemm(enc, { M: 1024, N: 1024, K: 1024, A, B, C });
await wg.solver.encodeGesvdjBatched16(enc, { batch: 10000, A: matA, U, S, V });
await wg.sparse.encodeGtsvBatched64(enc, { m: 64, batch: 100000, dl, d, du, rhs, x });
await wg.fft.encodeFft1dR2C(enc, { n: 4096, batch: 1024, input: realBuf, output: specBuf });
device.queue.submit([enc.finish()]);
```

### 4. Use in Native Rust `wgpu` (`rust/`)
```rust
use wgnum::{analyze_level_sets, csr_to_sell32, fft, solver};

let svd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgsolver_gesvdj_16"),
    source: wgpu::ShaderSource::Wgsl(solver::GESVDJ_BATCHED_16.into()),
});
let fft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgfft_r2c"),
    source: wgpu::ShaderSource::Wgsl(fft::FFT_1D_R2C_C2R.into()),
});
let sell = csr_to_sell32(rows, &row_ptr, &col_idx, &vals);
let sched = analyze_level_sets(rows, &l_row_ptr, &l_col_idx);
```

---

## Repository Layout
```text
├── README.md
├── THE_WEBGPU_JOURNEY.md          # Complete architecture & live RTX 2070 scoreboard
├── docs/                          # User guides, GPU mental models & 10-pillar CUDA parity specs
│   ├── GETTING_STARTED.md         # Zero-to-working Browser JS/TS & Rust wgpu guide
│   ├── THINKING_IN_GPU.md         # Scientist's guide: transforming CPU loops for GPUs
│   ├── THREEJS_INTEGRATION.md     # Shared GPUDevice & zero-copy Three.js WebGPU guide
│   ├── API_REFERENCE.md           # Full SDK, Rust & 67-shader lookup reference
│   ├── WGBLAS_SHARED_CORE_SPEC.md
│   ├── WGSOLVER_PARITY_SPEC.md
│   ├── WGSPARSE_PARITY_SPEC.md
│   ├── WGRAND_PARITY_SPEC.md
│   ├── WGTENSOR_PARITY_SPEC.md
│   ├── WGDNN_PARITY_SPEC.md
│   └── WGGRAPH_SPATIAL_PARITY_SPEC.md
├── shaders/                       # Single source of truth: 67 pure-WGSL shaders
│   ├── core/                      # df64, canary, stream_copy, exclusive_scan, radix_sort
│   ├── blas/                      # sgemm (v0/v2/nt), df64_gemm, ssyrk, strsm, level1
│   ├── solver/                    # polar3x3, potrf/syevj/gesvdj batched, potrf/getrf/geqrf, syevdx/gesvdr subspace
│   ├── sparse/                    # csr, sell32, bsr3x3, spmm, sddmm, gtsv2, spsv, ic0, csrcolor, pcg, bicgstab
│   ├── fft/                       # fft_1d_c2c (Radix-2/4), fft_1d_r2c_c2r, fft_2d_c2c (Four-Step), fft_1d_df64
│   ├── rand/                      # philox4x32 (bit-exact cuRAND), sobol32_qmc (Joe-Kuo + Owen scramble)
│   ├── tensor/                    # tensor_permute, tensor_permute_2d, elementwise, reduce (df64), batched_sgemm
│   ├── dnn/                       # conv2d_im2col, norm_softmax, pool2d, activation, flash_attention
│   ├── graph/                     # graph_traverse (BFS, SSSP, PageRank, Shiloach-Vishkin CC, Triangles/Jaccard)
│   ├── spatial/                   # lbvh_knn (Morton 3D, Karras LBVH, Wavefront Refit, k-NN, Radius), geo_ops (PIP, Haversine)
│   └── demos/                     # svd_video_denoiser, fft_spectral_lab, hair_gtsv2, fluid_sparse, orbital_fit, softbody
├── sdk/                           # Zero-dependency Browser/Bun ESM + TypeScript SDK + tests
├── rust/                          # Native Rust crate sharing ../shaders + naga 67-shader validator tests
├── examples/                      # 10 standalone runnable examples (4 GPU science tutorials + 6 live 3D physical showcases!)
├── web/                           # Zero-dependency Bun interactive M0–M6 & M7–M10 benchmark & demo arenas
└── benchmarks/                    # Real RTX 2070 CUDA + cuDNN 9 oracles (45 baselines) + verified WebGPU M0–M10 JSONs
```
