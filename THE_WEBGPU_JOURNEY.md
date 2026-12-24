# The WebGPU Journey — Building the Missing CUDA Math Toolkit for Every GPU

> **Mission:** Build a zero-dependency, cross-vendor, bare-metal **WGSL Math & Parallel-Primitives Suite** (`wgBLAS`, `wgThrust`, `wgFFT`, `wgSOLVER`, `wgSPARSE`) that runs identically on **NVIDIA, AMD, Intel, Apple Silicon Metal, and every modern WebGPU browser** — benchmarked ruthlessly head-to-head against real **NVIDIA `cuBLAS` / `cuFFT` / `cuSOLVER` / `cuSPARSE`** on the exact same RTX 2070 silicon!

### Parity Specification Documents (Audited Directly Against Official NVIDIA CUDA Headers!)
- **[`docs/WGSOLVER_PARITY_SPEC.md`](docs/WGSOLVER_PARITY_SPEC.md)** — Complete `cuSOLVER` (`cusolverDn` / `cusolverDnX` / `cuDSS`) → `wgSOLVER` parity spec (`64` logical routines, Tier 1–3, `f32` + `df64`, batched `3×3` Polar/SVD for gaming physics, exact accuracy tolerances).
- **[`docs/WGSPARSE_PARITY_SPEC.md`](docs/WGSPARSE_PARITY_SPEC.md)** — Complete `cuSPARSE` (`148` logical APIs + CUDA 12/13 `SELL` format + built-in `PCG`/`BiCGSTAB`/`AMG`) → `wgSPARSE` parity spec (including our **deadlock-free level-set `SpSV`/`IC(0)`/`ILU(0)`** design for Metal/DX12/Vulkan!).
- **[`docs/WGBLAS_SHARED_CORE_SPEC.md`](docs/WGBLAS_SHARED_CORE_SPEC.md)** — Lean 12-routine shared `wgBLAS-core` (`gemm`, `trsm`, `syrk`, etc.) + compiler-safe `df64` precision module + concrete Milestone 0→5 build order.

---

## 1. Why This Exists (The 2026 WebGPU Reality Check)

NVIDIA CUDA didn't conquer scientific computing and AI solely because of `nvcc` — it won because of its **battle-tested math & primitives toolkit** (`cuBLAS`, `cuFFT`, `cuSOLVER`, `cuSPARSE`, `Thrust/CUB`).

In late 2026, WebGPU is finally shipping across modern browsers and native runtimes (`wgpu` in Rust, Google `Dawn` in C++), unlocking **NVIDIA + AMD + Intel + Apple Silicon** from a single `.wgsl` shader codebase. Yet two huge gaps still stand in the way of serious scientific & ML compute:

### A. Spec-Level Constraints in WGSL (vs. CUDA)
| Feature | CUDA | WebGPU / WGSL (Dec 2026) | Our Engineering Workaround |
|---|---|---|---|
| **Double precision (`f64`)** | Native (slow on consumer cards) | **Not in web spec** (portability) | **`df64` hi-lo (`vec2<f32>`)** exact error-free arithmetic (`twoSum`/`twoProd` guarded against compiler reassociation!) |
| **Float atomics (`atomic<f32>`)** | Native `atomicAdd(float*)` | **No universal `atomic<f32>`** (only `u32`/`i32` + `atomic_vec2u_min_max`) | Workgroup reductions, deterministic segmented scans, or `atomicCompareExchangeWeak` CAS loop where rare |
| **Tensor Cores (`WMMA` / `mma`)** | Mature across Volta→Blackwell | **`subgroupMatrix` still experimental / non-universal** | Portable `vec4<f32>` + register/SMEM-tiled GEMM baseline + optional `f16` / `subgroups` / `subgroupMatrix` fast path |
| **Forward-progress guarantee** | Independent thread scheduling (Volta+) | **NOT guaranteed** across Metal/DX12 workgroups | **NEVER** spin-wait across workgroups (e.g. naive CUDA decoupled-lookback scan can deadlock on Apple Silicon!) — use portable multi-pass / bounded-lookback algorithms |
| **Buffer & SMEM limits** | Huge VRAM, 48–228 KB SMEM | Conservative defaults (`128 MB` binding, `16 KB` workgroup mem) | Request `adapter.limits` at device creation + design core tiles to run cleanly inside `16 KB` default and scale up to `32–48 KB` when available |

### B. Dec 2026 Landscape Audit — What Already Exists vs. What Is STILL Truly Missing!

*(Verified live against GitHub, `crates.io`, and `npm` in December 2026 so we don't reinvent finished work!)*

| Pillar | What Already Exists (Dec 2026) | **What Is STILL Seriously Missing (True Greenfield!)** |
|---|---|---|
| **🔴 `wgSOLVER`** *(cuSOLVER / LAPACK — #1 Gap!)* | **Virtually ZERO!** (`faer`, `nalgebra`, `clarabel` are CPU-only; web apps still fall back to slow CPU WASM). | **Dense & Batched GPU Cholesky (`potrf`), LU (`getrf`), QR (`geqrf`), Symmetric Eigen (`syev`), SVD (`gesvd`), and Batched `3×3` Polar/SVD (`f32` + `df64`)!** Huge for both science (OEM, Kalman, orbit fitting, robotics) AND gaming (IK, FEM soft bodies, deformation). |
| **🔴 `wgSPARSE`** *(cuSPARSE + Iterative Solvers — #2 Gap!)* | **Virtually ZERO!** No native WebGPU sparse matrix / iterative solver library exists. | **GPU `CSR` / `SELL-C-σ` `SpMV`, `SpMM`, Preconditioned Conjugate Gradient (`PCG`), BiCGSTAB & Multigrid!** Unlocks real-time **implicit cloth/soft-body physics, 3D fluid pressure Poisson solves, FEA, GNNs, and radiosity**! |
| **🟡 `wgBLAS`** *(cuBLAS / cuBLASLt)* | Small SGEMM demos (`milhidaka/webgpu-blas`, `manit2004/wgblas`) & Rust `cubecl` (DL tensors). | **No complete, high-%-of-cuBLAS Level 1/2/3 + `TRSM` + `SYRK` + Batched GEMM + 14-digit `df64` precision library** for WebGPU/npm (and required to power blocked `wgSOLVER`!). |
| **🟡 `wgFFT`** *(cuFFT / vkFFT)* | Rust has **`larsjoost/wgsl-fft`** (Stockham + Bluestein) & `eugenehp/gpu-fft` (CubeCL). | **Browser JS/TS (`npm`) still relies on CPU WASM (`WebFFT`)!** Missing a pure zero-dep browser/cross-platform Mixed-Radix (`2,3,5,7`) + `R2C`/`C2R` + 2D/3D + `df64` FFT! |
| **🟢 `wgThrust` & Gaming Physics** *(Active Space!)* | Rust has **`wgpu-primitives`**, **`wgpu_sort`**, **`massively`**; JS has `WebGPU-Radix-Sort`; Gaming already has **`jure/webphysics`** (2025 AVBD rigid bodies + LBVH), **`nedo-web-sim`** (WGSL FP16 neural cloth/soft-body), `WebGPUMPM`, `Particles4All`, `plastica`. | **New 2026 Gaming Frontier:** **Nanite-style GPU Meshlet + Visibility Buffer using the newly standardized `atomic_vec2u_min_max`**, paired with **Two-Pass Hi-Z Occlusion Culling** — AND **GPU Implicit Physics powered by `wgSPARSE` PCG + `wgSOLVER` `3×3` SVD**! |

---

## 2. Local Workbench & Ground-Truth Oracle (Verified Environment)

Our machine gives us an **unfair benchmarking superpower**: we can run **WebGPU** AND **real NVIDIA CUDA math libraries** on the **EXACT SAME RTX 2070 silicon** (`7.5 TFLOPS` FP32, `448 GB/s` GDDR6, `8 GB` VRAM):

- **Installed toolchains:** `rustc 1.97.1` / `cargo 1.97.1`, `node v24.23.0`, `bun 1.3.9`, `g++ 11.4.0`, CUDA `11.8` (`nvcc`)
- **Real NVIDIA Ground-Truth Libraries (WSL2 RTX 2070):**
  - `/usr/local/cuda/lib64/libcublas.so`
  - `/usr/local/cuda/lib64/libcufft.so`
  - `/usr/local/cuda/lib64/libcusolver.so`
  - `/usr/local/cuda/lib64/libcusparse.so`
- **WSL2 WebGPU Execution Note (Important!):**
  - WSL2 Linux exposes `/usr/lib/wsl/lib/libd3d12.so` (not native Linux `nvidia_icd.json`).
  - Therefore, our **primary 100%-native hardware WebGPU runner** is **Windows Chrome/Edge WebGPU (native Dawn → DX12 → RTX 2070)** served from a tiny local `bun`/`node` dev harness (`http://localhost:8080`, zero overhead, real GPU `timestamp-query` timing!) **PLUS** native **Rust `wgpu`** (Windows DX12/Vulkan + WASM browser target) sharing the **exact same `.wgsl` shader files**!

```mermaid
flowchart LR
    WGSL["Single Pure-WGSL Kernel Library<br/>wgBLAS · wgThrust · wgFFT · wgSOLVER · wgSPARSE"]
    TS["Browser TS/JS Harness<br/>(Windows Chrome/Edge Dawn/DX12<br/>on RTX 2070 + Mac/AMD/Intel!)"]
    RUST["Native Rust wgpu Crate<br/>(DX12 / Vulkan / Metal / WASM)"]
    ORACLE["Ground-Truth Oracle (Same RTX 2070!)<br/>libcublas · libcufft · libcusolver · libcusparse<br/>+ FP64 CPU Reference"]
    SCORE["Roofline Scorecard<br/>% of CUDA Speed + Exact Max Error"]

    WGSL --> TS
    WGSL --> RUST
    TS --> SCORE
    RUST --> SCORE
    ORACLE --> SCORE
```

---

## 3. The 6-Phase Roadmap

### Phase 0 — Harness, Roofline Calibrator & CUDA Ground-Truth Oracle
**Goal:** Never fly blind — measure the exact RTX 2070 hardware ceilings first so every single WGSL optimization has an honest `% of peak` and `% of CUDA` score.
- [x] Build tiny CUDA oracle benchmark suite (`benchmarks/cuda_oracle/oracle.cu`) calling real `cuBLAS`, `cuSOLVER`, and `cuSPARSE` on standard problem sizes (`N = 1024..4096`, batched small sizes `B = 10k..1M`). **Verified on RTX 2070 (`rtx2070_oracle.json`, 20 baselines)!**
- [x] Build zero-dependency browser WebGPU runner (`web/`) served via `bun` (`http://localhost:8787`) with:
  - Automatic `timestamp-query`, `shader-f16`, and `subgroups` capability probing,
  - Adapter limit inspector (prints max buffer size, max workgroup storage, max invocations),
  - Live `% of CUDA` roofline bars, `df64` compiler-reassociation canary + `H_6`/`H_8`/`H_10` Hilbert Cholesky shootout, and Day-0 `1M × 3×3` Polar Decomposition preview!
- [x] Establish **Roofline Baselines** on RTX 2070:
  - Peak FP32 compute ceiling (`~7.5 TFLOPS`, real `cuBLAS SGEMM 4096` ceiling **`6.66–6.99 TFLOPS`**, `cuBLAS SSYRK 2048` **`7.03 TFLOPS`**),
  - Peak FP64 compute ceiling (consumer 1/32 rate: `cuBLAS DGEMM 1024` **`236.4 GFLOPS`** — meaning tiled `df64` in WGSL can potentially **rival or beat** native FP64 on consumer RTX cards!),
  - Peak memory bandwidth ceiling (`448 GB/s`, real `STREAM copy 64 MB` ceiling **`363–390 GB/s`**).

---

### Phase 1 — `wgBLAS` (The `cuBLAS` / `cuBLASLt` Pillar)
**Goal:** Beat naive WebGPU matmul by `10×–30×` and push pure portable WGSL as close as physically possible to `cuBLAS` on RTX 2070!

#### Step-by-Step Optimization Ladder (Every Step Benchmarked!)
1. **Level 1 & 2 (Bandwidth-Bound):** `axpy`, `scal`, `dot`, `nrm2`, `gemv` (coalesced `vec4<f32>` + subgroup/workgroup tree reduction). Target: **≥ 75% of STREAM bandwidth**.
2. **Level 3 `SGEMM` Ladder (`C = α·A·B + β·C`):**
   - `v0`: Naive 1-thread-per-output baseline (~100–250 GFLOPS — the "before" photo!).
   - `v1`: `var<workgroup>` shared-memory tiling (`16×16` / `32×32`).
   - `v2`: **2D Register Tiling** (`8×8` micro-tile per thread, `128×128` workgroup tile, `BK=16`) + `vec4<f32>` vectorized global loads (`16-byte` aligned!).
   - `v3`: **Bank-Conflict-Free SMEM Padding + Double-Buffering** (overlap next tile load into registers while FMA-ing current tile!) + **Swizzled Workgroup Ordering** for L2 cache locality!
   - `v4`: **Arbitrary Non-Multiple-of-128 Shapes** (bounds-checked edge tiles without killing fast-path speed) + `TN` / `NT` / `TT` transpose modes + **Strided Batched GEMM**!
   - `v5`: **Optional Fast Paths:** `f16` (`shader-f16` `HGEMM`), `subgroups`, and **Quantized `W4A32` / `W8A32` MatMul** (dequant-in-registers for browser LLMs!).
   - `v6`: **`DF64-GEMM` (Double-Float Precision)** — ~14-digit accurate matrix multiply with **ZERO `f64` hardware instructions**!
3. **Triangular & Symmetric Level-3 Ops (Required by `wgSOLVER`!):** `TRSM` (triangular solve) and `SYRK` (symmetric rank-k update).

- **Phase 1 Target:** **`≥ 4.5–5.8 TFLOPS`** (`~70–85%` of real `cuBLAS SGEMM` on RTX 2070!) with `rel_L2 < 1e-6` (`< 1e-13` for `df64`).

---

### Phase 2 — `wgThrust` (The `Thrust` / `CUB` Parallel Primitives Pillar)
**Goal:** Rock-solid, **100% deadlock-free across NVIDIA, AMD, Intel, and Apple Metal** parallel building blocks.
- [ ] **Parallel Reduce** (sum, min, max, argmin, argmax, custom monoids — `vec4` vectorized + subgroup shuffle + workgroup tree).
- [ ] **Portable Prefix Scan (`exclusive_scan` / `inclusive_scan`)** — clean 3-pass Reduce-Then-Scan (guaranteed zero forward-progress deadlocks on Metal/DX12!) + optional single-pass fast path where supported.
- [ ] **Stream Compaction (`copy_if`) & Partition** — builds directly on scan (`predicate → scan → scatter`).
- [ ] **GPU Histogram** (workgroup-privatized `atomic<u32>` in `var<workgroup>` → single global flush).
- [ ] **High-Speed GPU Radix Sort (4-bit / 8-bit LSD passes)** — both `u32` keys, `f32` IEEE-order-preserving keys (flip sign/exponent bits!), and **`(key, value)` pair sorting** (essential for particle sims, BVH Morton codes, and sparse matrix construction!).
- **Phase 2 Target:** **`≥ 250–320 GB/s`** effective scan/reduce bandwidth; **`≥ 100M–300M keys/s`** 32-bit Radix Sort on RTX 2070.

---

### Phase 3 — `wgFFT` (The `cuFFT` / `vkFFT` Pillar)
**Goal:** Replace every toy Radix-2 WebGPU FFT with a genuine, scientific-grade FFT engine.
- [ ] **In-Workgroup Fast Stockham FFT** (Radix-2, Radix-4, Radix-8, Radix-3, Radix-5, Radix-7 butterflies inside `var<workgroup>` — single global read + single global write for `N ≤ 4096`!).
- [ ] **Four-Step / Large-N Coalesced Transposed FFT** (`N` up to millions, zero bank conflicts).
- [ ] **2D & 3D Batched FFT** (separable row/col/depth passes + fused transpose).
- [ ] **Real-to-Complex (`R2C`) & Complex-to-Real (`C2R`)** (pack `N` reals into `N/2` complex — **2× speedup & 2× less memory!**).
- [ ] **Bluestein's Chirp-Z Transform** (exact arbitrary prime & non-smooth lengths!).
- [ ] **`df64` High-Precision FFT** (for precision spectroscopy / Kronoseismology / orbit harmonics!).
- **Phase 3 Target:** `max_rel_err < 1e-6` vs `libcufft.so` (FP32) and `< 1e-12` (`df64`); **≥ 60–75% of `cuFFT` throughput** on batched 1D & 2D transforms!

---

### Phase 4 — `wgSOLVER` (The Crown Jewel — `cuSOLVER` / `LAPACK` for WebGPU!)
**Goal:** Fill the single biggest gaping hole in the entire WebGPU ecosystem!
1. **Batched Small-Matrix Solvers (`4×4` to `64×64`, `100,000+` matrices in parallel in `var<workgroup>`):**
   - `potrf_batched` / `potrs_batched` (Cholesky factorization & solve — huge for Kalman filters, Optimal Estimation, Gauss-Newton!)
   - `getrf_batched` / `getrs_batched` (LU with partial pivoting)
   - `geqrf_batched` (Householder QR least-squares)
   - `syev_batched` (Cyclic Jacobi symmetric eigenvalues/eigenvectors — ultra-clean & rock-solid in WGSL!)
   - **Both FP32 AND `df64` modes!** *(Crucial: ill-conditioned linear systems blow up in FP32, whereas `df64` gives near-LAPACK FP64 accuracy in any browser!)*
2. **Large Blocked Dense Solvers (`N = 256..4096`, calling our own `wgBLAS` `TRSM` / `SYRK` / `SGEMM`!):**
   - Blocked **Cholesky (`potrf`)**
   - Blocked **LU with partial pivoting (`getrf`)**
   - Blocked **Householder QR (`geqrf`)**
   - Symmetric Eigensolver (`syev`) & **SVD (`gesvd` via One-Sided Jacobi / Golub-Kahan)**
- **Phase 4 Target:** Exact numerical parity (`||Ax - b|| / ||b|| < 1e-6` FP32, `< 1e-13` `df64`) vs `libcusolver.so` & NumPy LAPACK — and **50×–500× faster than CPU WASM** right inside Chrome!

---

### Phase 5 — `wgSPARSE` (The `cuSPARSE` Pillar)
**Goal:** Unlock sparse graphs, PDEs, and 3D FEA meshes in WebGPU.
- [ ] `CSR` Vector-Adaptive `SpMV` (subgroup/warp-per-row for long rows + load-balanced merge-path for power-law graphs!).
- [ ] `SELL-C-σ` (Sliced ELLPACK) high-efficiency `SpMV` for structured meshes.
- [ ] `CSR × Dense` **`SpMM`** (key primitive for Graph Neural Networks!).
- [ ] **Preconditioned Conjugate Gradient (`PCG`)** solver (Jacobi & block-Jacobi preconditioners) + matrix-free callback hook.

---

### Phase 6 — Packaging, Rust `wgpu` Crate & Interactive Live Browser Arena
**Goal:** Make it genuinely usable by everyone AND ridiculously fun to show off!
- [ ] Clean modular WGSL package structure:
  - TypeScript/Browser zero-dependency package (ES modules, auto-detects limits/features),
  - Native Rust `wgpu` crate sharing the exact same `.wgsl` files (`cargo test` validates every kernel natively!).
- [ ] **Interactive Browser Benchmark & Demo Arena:**
  - Live side-by-side **CPU JS/WASM vs. WebGPU** shootout right in the browser,
  - Real visual science demos powered by our own library (e.g., live 2D real-time `wgFFT` optical/astronomy diffraction & spectrogram, live `wgSOLVER` batched orbit/Kalman solver, live `wgThrust` 1M-particle radix-sorted simulation!).

---

## 4. WGSL Bare-Metal Engineering Rules (Our Hard-Earned Playbook)

1. **Compiler-Safe `df64` Guard:** WGSL compilers (`Tint` / `Naga` / FXC / Metal) may aggressively fold `(a + b) - a` into `b` unless guarded! Always verify `twoSum` / `twoProd` empirically on live Dawn/DX12 & Metal using a known worst-case precision test (`1.0 + 1e-7 - 1.0`, ill-conditioned Hilbert matrix solve!) and use `fma()` carefully.
2. **Never Assume CUDA Forward Progress:** WebGPU explicitly does **not** guarantee that workgroup `i+1` will make progress while workgroup `i` spins on an atomic flag. Any algorithm that spins waiting for another workgroup is **banned** unless gated to verified-safe paths — keep every default algorithm 100% deadlock-free across NVIDIA, AMD, Intel, and Apple Silicon!
3. **Watch `var<workgroup>` Bank Conflicts & Limits:** Pad shared-memory 2D tiles (`[TILE][TILE + 1]` or `[TILE][TILE + 4]`) to avoid 32-way bank conflicts during column reads, and stay within `16 KB` default workgroup storage unless higher limits are explicitly requested.
4. **Coalesce Everything via `vec4<f32>`:** A single `vec4<f32>` load issues a full 128-bit transaction across NVIDIA, AMD, and Apple GPUs — often delivering `1.5×–2×` free memory throughput over scalar `f32` loads.
5. **Measure Real GPU Time, Not JS Overhead:** Always measure kernels using WebGPU **`timestamp-query`** (GPU hardware clock) *separately* from end-to-end host wall time (including upload/readback) so we never fool ourselves about dispatch or PCIe overhead!
6. **Zero Lies Policy:** Every benchmark row MUST report: exact GPU model, backend (`Dawn/DX12`, `wgpu/Vulkan`, `Metal`), exact problem size, GPU-only time vs end-to-end time, `max_abs_err` & `rel_L2` vs FP64 reference, and `% of real cuBLAS / cuFFT / cuSOLVER` on the same card!

---

## 5. Live Experiment & Benchmark Scorecard (RTX 2070 Reference)

*(CUDA Oracle column populated with real measured NVIDIA CUDA 11.8 `libcublas` / `libcusolver` / `libcusparse` numbers on local RTX 2070 `sm_75` — see `benchmarks/cuda_oracle/rtx2070_oracle.json`!)*

| Milestone | Kernel / Routine | Problem Size | Real CUDA Oracle (`RTX 2070`) | Our WebGPU (`Dawn/DX12 RTX 2070`) | % of CUDA | Accuracy (`rel_L2` / Residual) | Status |
|---|---|---|---|---:|---:|---|---|
| **0** | `STREAM` Copy (`vec4<f32>`) | `64 MB` (`128 MB RW`) | **`363.0 GB/s`** (`0.370 ms`, peak `390 GB/s`) | **`341.3 GB/s`** (`0.393 ms` med, `410 GB/s` min) | **`94.0%`** | `0.0` (bit-exact) | **DONE!** |
| **0** | `wgSOLVER` Preview: Batched `3×3` Polar (`F = R S`) | `1,000,000 × 3×3` (SoA) | **`3,386 MMat/s`** (`0.295 ms`, `325 GB/s`) | **`3,815 MMat/s`** (`0.262 ms` med / `0.270 ms` mean, `366 GB/s`) | **`112.7%`** | `ortho=4.2e-7`, `recon=2.6e-7`, `NaN=0` | **DONE!** |
| **0** | `df64` Compiler Canary + Hilbert Cholesky | `H_6`, `H_8`, `H_10` | FP64 exact (`~1e-15` bwd) | **4/4 EFT PASS (TRUE FUSED FMA!)**, `H_6/8/10` bwd `1.3–1.5e-15` | **EXACT** | `f32` fails `H_10` row 8; `df64` exact PD (`33M×` better on `H_6`!) | **DONE!** |
| **1** | `wgBLAS-core` `SGEMM v2` (`1024` / `2048`) | `2048×2048` (`1024`) | **`5.865 TFLOPS`** (`5.116` @ `1024`) | **`4.413 TFLOPS`** (`4.369` @ `1024`; **`3,857×`** vs CPU JS, **`17.6×`** vs naive!) | **`75.2%`** (`85.4%` @ `1024`) | `rel_L2 = 7.89e-7` | **DONE!** |
| **1** | **`wgBLAS-core` `DF64-GEMM` (Zero `f64` HW!)** | `1024×1024` | **`236.4 GFLOPS`** (`cuBLAS DGEMM`) | **`423.7 GFLOPS`** (`5.068 ms`) — **BEAT NATIVE CUDA FP64!!** | **`179.3%` 🏆** | **`rel_L2 = 2.59e-14`** (14 digits!) | **DONE!** |
| **1** | `wgBLAS-core` `SSYRK` / `STRSM` | `2048×2048` | **`7.033`** / **`2.397 TFLOPS`** | **`3.347`** (`2.57 ms`) / **`1.285 TFLOPS`** (`6.68 ms`) | **`47.6%`** / **`53.6%`** | `3.27e-7` / `1.56e-7` | **DONE!** |
| **1** | `wgBLAS` `AXPY` / `df64 DOT` / `Scan` (`16M`) | `16,777,216` elems | `363–390 GB/s` (`STREAM`) | **`409.6`** / **`431.2`** / **`188.3 GB/s`** (`23.5B/s` scan!) | **`113%` / `119%`** | `df64 DOT` `2.6M×` better than `f32`; scan exact | **DONE!** |
| **2** | `wgSOLVER` Batched Cholesky (`potrfBatched`) | `100k × 16×16` | **`25,617 kMat/s`** (`3.904 ms`) | **`72,661 kMat/s` med** (`1.376 ms` med, `1.311 ms` min, `1.638 ms` p95!) | **`283.6%` 🏆** | `err = 1.44e-7`, `0` fails | **DONE!** |
| **2** | `wgSOLVER` Batched SymEigen (`syevjBatched`) | `10k × 16×16` | **`3,957 kMat/s`** (`2.527 ms`) | **`2,543 kMat/s`** (`3.932 ms` med) | **`64.3%`** | `res = 3.4e-6`, sorted exact | **DONE!** |
| **2** | **`wgSOLVER` Batched SVD (`gesvdjBatched`)** | `10k × 16×16` | **`466.0 kMat/s`** (`21.457 ms`) | **`2,501 kMat/s`** (`3.998 ms` med, `4.46 ms` p95) — **5.37× FASTER THAN cuSOLVER!!** | **`536.7%` 🏆** | `recon = 3.7e-6`, `orthoU = 7.3e-7` | **DONE!** |
| **2** | `wgSOLVER` Dense Blocked `potrf` (`1024 / 2048`) | `2048×2048` | **`1,088 GFLOPS`** (`2.633 ms`) | **`137.8 GFLOPS`** (`20.77 ms` med — **`218×`** vs CPU JS!) | `12.7%` (v1) | `err = 5.76e-8`, `info = 0` | **DONE!** |
| **2** | `wgSOLVER` Dense Blocked `getrf` (Coalesced v2) | `2048×2048` | **`340.1 GFLOPS`** (`16.84 ms`) | **`50.4 GFLOPS`** (`113.6 ms` med; `1024`: `29.6 ms`, `2023` pivots) | `14.8%` (v2) | `err = 4.32e-6`, `info = 0` | **DONE!** |
| **3** | **`wgSPARSE` `SELL-32` `SpMV` (CUDA 12/13!)** | `1M rows` (`6.94M nnz`) | **`313.4 GB/s`** (`0.215 ms`) | **`332.3 GB/s`** (`0.203 ms`; `CSR` = `184 GB/s`, **`117×`** vs CPU JS!) | **`106.0%` 🏆** | **`diff = 0.0`** (bit-exact vs CSR!) | **DONE!** |
| **3** | `wgSPARSE` `SpMM` CSR (`262k × 32` GNN) | `262k rows × 32 cols` | **`140.3 GFLOPS`** (`0.826 ms`) | **`121.9 GFLOPS`** (`0.950 ms`) | **`86.9%`** | `err = 5.11e-8` | **DONE!** |
| **3** | **`wgSPARSE` Batched Tridiagonal (`gtsv2`)** | `100k × 64` (SoA SMEM) | **`88,816 kSys/s`** (`1.126 ms`) | **`250,829 kSys/s`** (`0.399 ms`) — **2.82× FASTER THAN cuSPARSE!!** | **`282.4%` 🏆** | `err = 8.53e-8` | **DONE!** |
| **3** | `wgSPARSE` End-to-End Jacobi-PCG (`df64` dots!) | `262,144` 3D PDE unknowns (`120 it`) | Full 3D Poisson PDE | **`14.91 ms` total** (`0.124 ms/iter`, ZERO CPU sync!) | **67 PDEs/sec!** | **`‖r‖/‖b‖ = 1.46e-9`**, `sol = 2.9e-7` | **DONE!** |
| **4** | `wgSPARSE` Deadlock-Free Level-Set `SpSV` / `IC(0)` | `262k rows` (`190` DAG waves) | **`31.4 GB/s`** (`0.365 ms`) | **`IC(0)`: `1.726 ms`** (`600 Mnnz/s`); **`SpSV`: `5.72 ms` min** (cold P8 → ~`1.3 ms` boosted) | **Zero spin-waits!** | `SpSV=7.2e-8`, `IC(0)=1.0e-6`, `IC0-PCG` → **`3.98e-18`**! | **DONE!** |
| **4** | `wgSPARSE` Parallel `csrcolor` (Jones-Plassmann) | `262,144` nodes (`10` rounds) | GPU Independent Set | **`0.393 ms`** (**`667M nodes/s`**, `10` colors!) | — | **`0` conflicts!** | **DONE!** |
| **4** | `wgSPARSE` `BSR 3×3` SpMV (3D Elasticity / FEA) | `298k` DOFs (`6.15M nnz`) | 3D Block-Sparse FEA | **`215.4 GB/s`** (`0.140 ms`, `44B nnz/s`!) | — | `err = 4.98e-8` | **DONE!** |
| **4** | `wgSPARSE` Sparse Attention / GNN `SDDMM` | `262k × 32` (`1.81M` edges) | Sparse Attention / GAT | **`43.4 GFLOPS`** (`2.671 ms`) | — | `err = 8.76e-8` | **DONE!** |
| **5** | `wgSOLVER` Blocked Householder QR (`geqrf`) | `1024` / `2048` | **`936.0 GFLOPS`** (`12.24 ms`) | **`67.0 GFLOPS`** (`171.0 ms` @ 2048; Compact-WY `NB=32`) | `7.2%` (v1) | **`err = 8.1e-8` / `1.1e-7`** | **DONE!** |
| **5** | `wgSPARSE` Non-Symmetric `BiCGSTAB` (`df64` dots!) | `262,144` Adv-Diff PDE (`75 it`) | Non-Sym 3D PDE ($A \neq A^T$) | **`24.41 ms`** (`0.325 ms/iter`, ZERO CPU sync!) | **41 PDEs/sec** | `res = 1.99e-2` @ 75 it (converging) | **DONE!** |
| **5** | Deadlock-Free 4-Bit LSD `Radix Sort KV` (`u32`) | `4,194,304` `(key, val)` pairs | Target `100–300 Mpairs/s` | **`168.9 Mpairs/s`** (`24.84 ms`, ZERO spin-waits!) | **Target Met!** | **`exact: true`** (`0` order/payload errs) | **DONE!** |
| **6** | **`wgFFT` 14-Digit `df64` 1D FFT (0 `f64` HW!)** | `1024 × 1,024` | **`73.0 GFLOPS`** (`0.719 ms`, `cuFFT Z2Z`) | **`89.7 GFLOPS`** (`0.584 ms` med, `0.688 ms` p95) — **BEAT `cuFFT Z2Z`!!** | **`123.0%` 🏆** | **FMA & Dekker: `9.56e-15`!** | **DONE!** |
| **6** | `wgFFT` 2D Complex FFT (`fft_2d_c2c`) | `1024 × 1024` | **`549.0 GFLOPS`** (`0.191 ms`, `cuFFT 2D`) | **`372.1 GFLOPS`** (`0.282 ms` med, `0.284 ms` p95) | **`67.8%`** | Parseval `1.1e-6`, DC `6.5e-7` | **DONE!** |
| **6** | `wgFFT` Fused 1D `R2C` / `C2R` (`DATES`!) | `4096 × 1,024` reals | **`1,303 GFLOPS`** (`0.097 ms`, `cuFFT R2C`) | **`576.0 GFLOPS`** (`0.218 ms` med, `0.245 ms` p95) | **`44.2%`** | `R2C = 3.8e-7`, `C2R` rt `6.3e-7` | **DONE!** |
| **6** | `wgFFT` 1D C2C Radix-4 / Four-Step Large-N | `1024×4096` / `4096×1024` | **`779.6`** / **`833.1 GFLOPS`** | `0.367 ms` min (`571 GF`, `73%`) / **`250.4 GFLOPS`** (`1.005 ms`) | **`73%` boosted / `30%`** | `4.9e-7` / `5.1e-7` | **DONE!** |
| **6** | **`wgSOLVER` `syevdx` Top-16 (`SmartPCA`!)** | `1024` / `2048` Top-16 | **`26.60`** / **`99.97 ms`** (full `Ssyevd`) | **`12.31 ms`** / **`24.43 ms`** (±0.02 ms jitter!) | **`2.16×` / `4.09×` 🏆** | `lam = 1.8e-6`, `res = 1.9e-6` | **DONE!** |
| **6** | **`wgSOLVER` `gesvdr` Randomized SVD** | `1024×1024` Rank-16 | **`1,179.6 ms`** (full `Sgesvd`) | **`18.98 ms`** (±0.00 ms jitter!) | **`62.1×` 🏆** | `sig = 5.1e-7`, `res = 4.6e-7` | **DONE!** |

---

## 6. First Step to Kick Off Phase 0!
1. Run our **RTX 2070 CUDA Ground-Truth Oracle** (`libcublas`, `libcufft`, `libcusolver`, `libcusparse`) right here in WSL2 (~30 seconds) to lock the exact benchmark target numbers into the scorecard above.
2. Spin up the **Phase 0 Browser WebGPU Harness** (`bun` server → open `http://localhost:8080` in Chrome/Edge on your RTX 2070!) and verify `timestamp-query`, `shader-f16`, `subgroups`, and raw STREAM bandwidth.
3. Dive straight into **Phase 1 (`wgBLAS` `SGEMM` ladder `v0 → v3`)** — watching our WGSL matmul climb from ~150 GFLOPS straight toward **5+ TFLOPS** right in your browser!
