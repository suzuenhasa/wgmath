# The WebGPU Journey — Building a Cross-Vendor CUDA Math & Compute Toolkit in Pure WGSL

> **Mission:** Build a zero-dependency, cross-vendor **WGSL numerical & GPU computing ecosystem** (`wgnum`) covering all 10 major pillars of NVIDIA's CUDA math stack — `wgThrust`, `wgBLAS`, `wgSOLVER`, `wgSPARSE`, `wgFFT`, `wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, and `wgSPATIAL` — running from a single pure-WGSL codebase (`78` shaders) across browsers (`sdk/`) and native Rust `wgpu` (`rust/`), verified against FP64 CPU references and real NVIDIA CUDA/cuDNN libraries on the same RTX 2070 silicon.

### Design & Reference Documents
- **[`README.md`](README.md)** — Library overview, module catalog, quickstart, and RTX 2070 benchmark summary.
- **[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)** — Complete JS/TS SDK encoders, turnkey orchestrators, Rust helpers, and all `78` WGSL shaders.
- **[`docs/WGSOLVER_PARITY_SPEC.md`](docs/WGSOLVER_PARITY_SPEC.md)** — `cuSOLVER` (`cusolverDn` / `cusolverDnX`) → `wgSOLVER` parity design (`f32` + `df64`, batched `3×3` Polar, batched `16×16`/`32×32`, blocked dense, `LDLᵀ`, randomized top-$K$ / low-rank).
- **[`docs/WGSPARSE_PARITY_SPEC.md`](docs/WGSPARSE_PARITY_SPEC.md)** — `cuSPARSE` (`CSR`, `SELL-32`, `BSR 3×3`, `SpMM`, `SDDMM`, `SpGEMM`, `gtsv2`) + deadlock-free level-set `SpSV` / `SpSM` / `IC(0)` / `ILU(0)` + turnkey `PCG` / `BiCGSTAB`.
- **[`docs/WGBLAS_SHARED_CORE_SPEC.md`](docs/WGBLAS_SHARED_CORE_SPEC.md)** — Shared `wgBLAS` core (`Level 1/2/3`, `df64` precision module with automatic FMA/Dekker canary, complex `CGEMM`).
- **[`docs/THINKING_IN_GPU.md`](docs/THINKING_IN_GPU.md)** & **[`docs/THREEJS_INTEGRATION.md`](docs/THREEJS_INTEGRATION.md)** — GPU-native algorithm patterns and zero-copy `Three.js` `WebGPURenderer` interop.

---

## 1. Why This Exists (The WebGPU Reality Check)

NVIDIA CUDA became the default substrate for scientific computing and machine learning not only because of `nvcc`, but because of its composable library stack (`cuBLAS`, `cuSOLVER`, `cuSPARSE`, `cuFFT`, `Thrust/CUB`, `cuRAND`, `cuTENSOR`, `cuDNN`, `cuGraph`, `cuSpatial`).

WebGPU now ships across modern browsers and native runtimes (`wgpu` in Rust, Google `Dawn` in C++), enabling NVIDIA, AMD, Intel, Apple Silicon, and mobile GPUs to execute the same `.wgsl` kernels. Four spec-level differences from CUDA shaped every kernel in `wgnum`:

| Constraint | CUDA | WebGPU / WGSL | How `wgnum` handles it |
|---|---|---|---|
| **Double precision (`f64`)** | Native (1/32 rate on consumer cards) | Not in core web spec | **`df64` (`vec2<f32>`)** ~48-bit mantissa (~14 decimal digits) with runtime-uniform anti-reassociation guards + automatic startup FMA canary (`detectDf64Capabilities()`) that falls back to Veltkamp–Dekker splitting when a backend does not fuse `fma` (e.g. SwiftShader). |
| **Float atomics (`atomic<f32>`)** | Native `atomicAdd(float*)` | Only integer atomics (`u32`/`i32`) | Deterministic workgroup reductions, race-free gather backward passes (e.g. `MaxPool2D`, `AvgPool2D`, `FA2` `dQ`/`dK`/`dV`), and level-set / two-pass schedules. |
| **Forward-progress guarantee** | Independent thread scheduling (Volta+) | **Not guaranteed** across workgroups on Metal/DX12/Vulkan | **Zero cross-workgroup spin-waits.** Prefix scan, radix sort, triangular `SpSV`/`SpSM`/`IC(0)`/`ILU(0)`, graph coloring, and LBVH AABB refit use multi-pass, topological level-set, or double-buffered ping-pong wavefronts. |
| **Baseline device limits** | 48–228 KiB SMEM, wide bindings | Guaranteed baseline: **`16,384 B` workgroup storage** & **`8` storage buffers/stage** | `requestOptimalDevice()` requests higher adapter limits when available, and **every SDK encoder automatically works within `16,384 B` / `8` storage buffers** (routing wide panel kernels to dedicated `≤ 10 KiB` fallback shaders on default-limit devices). |

---

## 2. Local Workbench & Ground-Truth Oracle

All hardware benchmarks in this repo were measured on one consumer **NVIDIA RTX 2070** (Turing, SM75 — `7.5 TFLOPS` FP32, `236 GFLOPS` FP64, `448 GB/s` GDDR6, `8 GB` VRAM) so WebGPU and native CUDA could be timed on the **exact same silicon**:

- **WebGPU Hardware Runner:** Chromium Dawn/DX12 served via `bun run web/server.ts` (`http://localhost:8787`), using hardware `timestamp-query` medians with multi-rep bracketing on sub-millisecond kernels to clear Dawn's `65.536 µs` timestamp quantization.
- **Native Rust `wgpu` Crate (`rust/`):** Packages the exact same `78` `.wgsl` files (`cargo test` parses and validates `78/78` modules with `naga`; `cargo package --offline` verifies a standalone crate).
- **CUDA / cuDNN Ground-Truth Oracle (`benchmarks/cuda_oracle/`):** Real `libcublas`, `libcusolver`, `libcusparse`, `libcufft`, `libcurand`, and PyTorch 2.10 / `cuDNN 9.10` timed with CUDA Events on the same RTX 2070.
- **Independent Correctness Verification:** Double-precision CPU references (plus headless Chromium SwiftShader functional & strict-`16 KiB` portability runs) and the browser-based **`http://localhost:8787/verify.html`** cross-vendor test harness.

```mermaid
flowchart LR
    WGSL["Single Pure-WGSL Source<br/>78 shaders across 10 pillars + demos"]
    SDK["Browser / Bun JS+TS SDK<br/>sdk/ + verify.html"]
    RUST["Native Rust wgpu Crate<br/>rust/ + naga validation"]
    ORACLE["Same-Silicon RTX 2070 Oracle<br/>cuBLAS · cuSOLVER · cuSPARSE · cuFFT<br/>cuRAND · cuDNN 9 + FP64 CPU Ref"]
    SCORE["Verified Scorecard & JSON Reports<br/>Hardware Timings + FP64 Error Checks"]

    WGSL --> SDK
    WGSL --> RUST
    SDK --> SCORE
    RUST --> SCORE
    ORACLE --> SCORE
```

---

## 3. Completed Milestones (M0 → M10 + Complete Parity Blitz)

### Milestone 0 — Harness, Roofline Calibrator & `df64` Canary
- [x] Built RTX 2070 CUDA ground-truth oracle (`benchmarks/cuda_oracle/oracle.cu`, `rtx2070_oracle.json`).
- [x] Built Bun local runner (`web/server.ts`, `http://localhost:8787`) with `timestamp-query`, `shader-f16`, `subgroups`, and adapter limit diagnostics.
- [x] Verified RTX 2070 ceilings (`STREAM` `363–390 GB/s`, `cuBLAS SGEMM` `5.86–6.99 TF`, `cuBLAS DGEMM` `236.4 GF`), `df64` FMA/Dekker compiler canary (Hilbert `H_6/H_8/H_10` Cholesky), and `1M × 3×3` Polar decomposition (`3.82G mats/s`).

### Milestone 1 — `wgBLAS` (`cuBLAS`)
- [x] **Level 1:** `AXPY`, `SCAL`, `SWAP`, `ROT`, `IAMAX`, `IAMIN`, and auto-Dekker `df64` `DOT` / `NRM2` / `ASUM`.
- [x] **Level 2:** `GEMV` (`N`/`T`), `GER`, `SYMV`, `TRMV`, and `TRSV`.
- [x] **Level 3:** Register- & SMEM-tiled `SGEMM` (`NN`/`NT` + bounds-checked fallback for arbitrary unaligned dimensions), **`df64` GEMM** (`423.7 GFLOPS` — `1.79×` native RTX 2070 FP64 `DGEMM` at `2.59e-14` relative L2!), `SSYRK`, `SYMM`, `TRMM`, general 8-mode `STRSM` (`side×uplo×trans×diag`), and complex FP32 `CGEMM`.

### Milestone 2 — `wgSOLVER` (`cuSOLVER` / `LAPACK`)
- [x] **Batched small solvers:** `100k × 16×16` `potrfBatched` (`1.38 ms`, `2.84×` cuSOLVER), `10k × 16×16` `syevjBatched`, scale-invariant null-space-complete `gesvdjBatched` (`4.00 ms`, `5.37×` cuSOLVER, fixed `1e-14·I` scale threshold & orthonormal null-space completion), single-WG `32×32` `syevj`/`gesvdj`, batched `3×3` Polar (`F = RS`), and symmetric indefinite Bunch–Kaufman **`LDLᵀ`** (`1×1` + `2×2` pivots + solve).
- [x] **Dense & turnkey solvers:** Turnkey blocked `potrf` / `getrf` / `geqrf`, turnkey `solveCholesky` & `solveLu` with optional **`df64` iterative refinement**, thin rectangular SVD (`M ≥ N`, `N ≤ 32`), and turnkey randomized top-$K$ symmetric eigensolver (`solveSyevTopK`) & low-rank SVD (`solveSvdLowRank`).

### Milestones 3–5 — `wgSPARSE` (`cuSPARSE`) & `wgThrust` (`Thrust` / `CUB`)
- [x] **Sparse formats & matmuls:** `CSR` (scalar & vectorized), `SELL-32` (`332 GB/s`, `1.06×` CSR cuSPARSE), `BSR 3×3` (`215 GB/s`), `CSR × Dense` `SpMM`, `SDDMM`, two-pass `CSR × CSR` **`SpGEMM`**, `COO → CSR`, and batched tridiagonal `gtsv2` (`0.40 ms`, `2.82×` cuSPARSE, with optional per-system zero-pivot `info` status).
- [x] **Deadlock-free triangular & iterative solvers:** Topological level-set `SpSV`, multi-RHS `SpSM`, scale-safe `IC(0)`, non-symmetric `ILU(0)`, parallel Jones–Plassmann graph coloring (`csrcolor`), and turnkey `solvePcgJacobi`, `solvePcgIc0`, and `solveBiCGSTAB` — all verifying and reporting **fresh-SpMV true residuals** (`‖b − Ax‖ / ‖b‖`) rather than drifting recursive residuals.
- [x] **`wgThrust` parallel primitives:** Arbitrary-`n` deadlock-free exclusive & inclusive prefix scan, `u32`/`f32`/`i32` key-value 4-bit LSD radix sort (`169 Mpairs/s`), `df64` parallel reductions (`sum`/`min`/`max`/`prod`/`sumSq`), stream compaction (`copy_if`), `unique`, `reduce_by_key`, `gather`, and `scatter`.

### Milestone 6 — `wgFFT` (`cuFFT`)
- [x] Power-of-two 1D C2C (`64..2048`), four-step large-N 1D C2C (`4096..4M`), fused 1D/2D `R2C`/`C2R`, 2D & **3D C2C FFT**, reusable FFT plans (`createPlan`), **`df64` 1D C2C FFT** (`89.7 GFLOPS` — `1.23×` native `cuFFT Z2Z` at `9.56e-15` error), and **arbitrary-length Bluestein Chirp-Z 1D C2C** (any `N ≥ 2`: primes, `96`, `100`, `1000`, etc.) — all upgraded to 24-bit Cody–Waite trig (improving SwiftShader FP32 FFT accuracy by `> 1,000×`!).

### Milestones 7–10 — `wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, `wgSPATIAL`
- [x] **`wgRAND` (`cuRAND`):** Bit-exact `Philox4x32-10` (0/12,324 bit diffs vs `curand_philox4x32_x.h`), uniform, `df64` uniform, Box–Muller normal (`241 GB/s`), log-normal, Poisson, exponential, gamma, Bernoulli, binomial, categorical, and 64D Joe–Kuo `Sobol32` QMC with Owen scrambling & inverse-normal transform.
- [x] **`wgTENSOR` (`cuTENSOR`):** General N-D permute (`394 GB/s`), tiled 2D transpose, broadcast elementwise, `df64` mode reduction (contig & strided), strided batched GEMM (`NN`/`NT`/`TN`/`TT`), validated TTGT `einsum` planner, and 1-call `encodeEinsum` executor.
- [x] **`wgDNN` (`cuDNN`):** Turnkey `encodeConv2d`, depthwise `3×3` conv, online safe Softmax/LogSoftmax (+ backward), two-pass centered LayerNorm & RMSNorm (fwd + backward), BatchNorm2D (infer + backward), MaxPool2D/AvgPool2D (fwd + race-free gather backward), activations + dual `SwiGLU` fwd/bwd, stateless Philox Dropout, and **O(N)-VRAM FlashAttention-2–style forward AND race-free backward (`dQ`, `dK`, `dV`, zero float atomics)** supporting `D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal masking, and `8K`-token context in `256 MiB` (where a materialized score matrix would take `8 GiB` and OOM an RTX 2070).
- [x] **`wgGRAPH` (`cuGraph`):** Turnkey `runBfs`, `runSssp`, `runConnectedComponents`, GPU `encodeCsrTranspose`, zero-CPU-sync GPU dangling-sink `runPageRank` (CSR & `SELL-32`, exact $M^T$ transpose verified to `2.42e-7` vs FP64), triangle counting & Jaccard similarity, Label Propagation (`LPA`), parallel `k`-Core peeling, and Katz centrality.
- [x] **`wgSPATIAL` (`cuSpatial` / LBVH):** Turnkey 1-call `buildLbvh` (Morton 3D + Radix Sort + Karras LBVH + race-free double-buffered ping-pong AABB refit with automatic full-tree depth passes), exact `k=1..8` & `k=1..32` LBVH k-NN, turnkey CSR fixed-radius neighbor lists (`queryRadiusLists`), arbitrary-dimension exact k-NN (`D = 1..128`), 2D single & multi-polygon-with-holes PIP, spherical Haversine, and ellipsoidal **WGS-84 Vincenty** geodesic distance (`0.1 m` error on NYC–London).

### Hardening, Portability & Packaging Blitz (Audit → Commit `b342a68`)
- [x] **100% baseline `16 KiB` WebGPU portability:** Added `≤ 10 KiB` fallback kernels (`gesvdj_batched_16_16k`, `potrf_diag_32`, `strsm_rlt_diag_32`, `strsm_lln_unit_32`) and trimmed `qr_apply_tw.wgsl` padding so every SDK encoder runs on default-limit WebGPU devices (`16,384 B` SMEM, `8` storage buffers/stage).
- [x] **Bug fixes caught by independent audit & live verification:** Fixed `LayerNorm` mean-cancellation (`1000 ± 1`), `Gamma`/`Exponential` parameter mapping, `SwiGLU` dual backward, `LBVH` default refit depth on degenerate 31-point trees, `PageRank` $M^T$ transpose + dangling sinks, `PCG` fresh-SpMV true residual, `gesvdj` scale-invariance & null-space completion, `df64` `DOT` Dekker fallback, missing `workgroupBarrier()` in `layernorm_backward_dx`, and rank-deficient FP32 noise amplification in `ts_orth_qr_32.wgsl`.
- [x] **Self-contained JS/TS & Rust distribution:** `npm pack` bundles all `78` `.wgsl` files (`82` files, `171.2 KiB`), `cargo package --offline` bundles & compiles cleanly (`83` files, `123.3 KiB`), `bun test` enforces `859` assertions + 100% TS/JS runtime parity, and `cargo test` validates `78/78` WGSL modules in `naga`.
- [x] **1-click cross-vendor validation page (`web/verify.html`):** Runs 11 independent FP64-checked checks across all 10 pillars + strict `16 KiB` device portability and exports a shareable hardware/accuracy JSON report.
- [x] **10 standalone browser examples (`examples/`):** 4 CPU-to-GPU tutorials + 6 interactive 3D/physics demos (spectral ocean, spectral prism/diamond ray tracer, 65K galaxy collision, volumetric clouds, 32K starling murmuration, 24K SPH liquid tank).

---

## 4. WGSL Bare-Metal Engineering Rules (Hard-Earned Playbook)

1. **Compiler-Safe `df64` + Runtime FMA Canary:** WGSL backends (`Tint`/`Naga`/FXC/Metal/SwiftShader) differ on whether `fma(a, b, c)` is hardware-fused and whether `(a + b) - a` gets algebraically simplified. Guard `twoSum` with runtime uniform `1.0` and probe FMA fusion at startup (`detectDf64Capabilities()`) to automatically switch to Veltkamp–Dekker splitting when needed.
2. **Never Assume CUDA Forward Progress:** Any kernel that spins waiting on another workgroup can deadlock on Apple Metal, DX12, or mobile Vulkan. Use multi-pass scans, topological level sets (`SpSV`/`SpSM`/`IC(0)`/`ILU(0)`), and double-buffered ping-pong refit waves (`LBVH`).
3. **Respect `16 KiB` SMEM & `8` Storage Buffers as First-Class Constraints:** Design core tiles to fit within the WebGPU guaranteed baseline (or auto-fallback to `≤ 10 KiB` tiles) and pack small metadata buffers cleanly when an entry point approaches 8 storage bindings.
4. **Watch Workgroup Barriers & Rank-Deficiency:** Always place `workgroupBarrier()` between reading a broadcast value out of shared memory and overwriting that slot in the next reduction phase; zero rank-deficient orthogonalization columns (`nrm ≤ max(nrm0 * 1e-5, 1e-30)`) before normalizing so FP32 rounding dust isn't amplified by `10⁷`.
5. **Coalesce via `vec4<f32>` & Bracket Sub-ms Timings:** 128-bit `vec4<f32>` loads unlock full GDDR6 bandwidth, and repeating fast kernels (`2×–40×`) inside a single `timestamp-query` bracket eliminates Dawn's `65.536 µs` clock quantization.
6. **Zero-Lies Benchmarking Policy:** Report exact GPU/backend, exact problem size, bracket repetitions, true recomputed residuals (`‖b − Ax‖ / ‖b‖`), validation sample counts, and explicit baseline caveats (e.g., SM75 CUTLASS `MEM_EFFICIENT` vs SM80+ cuDNN FA2, rank-16 randomized vs full dense baselines).

---

## 5. Complete RTX 2070 Benchmark Scorecard (M0–M10)

*(Measured on one NVIDIA RTX 2070 Turing SM75 via Chromium Dawn/DX12 `timestamp-query` medians vs real CUDA 11.8 / PyTorch 2.10 / `cuDNN 9.10` on the same card. Raw JSON recordings live in `benchmarks/`.)*

### Milestones 0–6 (Linear Algebra, Solvers, Sparse, FFT, Parallel Primitives)

| MS | Kernel / Routine | Problem Size | Real CUDA Oracle (`RTX 2070`) | WebGPU (`Dawn/DX12 RTX 2070`) | % of CUDA | Accuracy / Verification |
|---|---|---|---:|---:|---:|---|
| **M0** | `STREAM` Copy (`vec4<f32>`) | `64 MB` (`128 MB RW`) | `363.0 GB/s` (`0.370 ms`) | `341.3 GB/s` (`0.393 ms`) | `94.0%` | `0.0` (bit-exact) |
| **M0** | Batched `3×3` Polar (`F = RS`) | `1,000,000 × 3×3` | `3,386 MMat/s` (`0.295 ms`) | `3,815 MMat/s` (`0.262 ms`) | `112.7%` | `ortho=4.2e-7`, `NaN=0` |
| **M0** | `df64` Canary + Hilbert Cholesky | `H_6`, `H_8`, `H_10` | FP64 (`~1e-15`) | `4/4` EFT PASS, `1.3–1.5e-15` | Exact | `f32` fails `H_10`; `df64` exact PD |
| **M1** | Tiled `SGEMM` (`1024²` / `2048²`) | `2048×2048` (`1024²`) | `5.865 TF` (`5.116 TF`) | `4.413 TF` (`4.369 TF`) | `75.2%` (`85.4%`) | `rel L2 = 7.89e-7` |
| **M1** | **`df64` GEMM (Zero `f64` HW)** | `1024×1024` | `236.4 GF` (`DGEMM`) | **`423.7 GF` (`5.068 ms`)** | **`179.3%`** | **`rel L2 = 2.59e-14`** |
| **M1** | `SSYRK` / `STRSM` | `2048×2048` | `7.033` / `2.397 TF` | `3.347` / `1.285 TF` | `47.6%` / `53.6%` | `3.27e-7` / `1.56e-7` |
| **M1** | `AXPY` / `df64 DOT` / Scan | `16,777,216` elems | `363–390 GB/s` (`STREAM`) | `409.6` / `431.2` / `188.3 GB/s` | `113%` / `119%` | `df64` exact vs FP64 |
| **M2** | Batched Cholesky (`potrfBatched`) | `100k × 16×16` | `3.904 ms` (`cuSOLVER`) | **`1.376 ms`** (p95 `1.638`) | **`283.6%`** | `err = 1.44e-7`, `0` fails |
| **M2** | Batched SymEigen (`syevjBatched`) | `10k × 16×16` | `2.527 ms` (`cuSOLVER`) | `3.932 ms` | `64.3%` | `res = 3.4e-6`, sorted |
| **M2** | **Batched SVD (`gesvdjBatched`)** | `10k × 16×16` | `21.457 ms` (`cuSOLVER`) | **`3.998 ms`** (p95 `4.46`) | **`536.7%`** | `recon = 3.7e-6`, `orthoU = 7.3e-7` |
| **M2** | Dense Blocked `potrf` / `getrf` | `2048×2048` | `2.633` / `16.84 ms` | `20.77` / `113.6 ms` | `12.7%` / `14.8%` | `5.76e-8` / `4.32e-6` |
| **M3** | **`SELL-32` `SpMV`** | `1M rows` (`6.94M` nnz) | `0.215 ms` (`313.4 GB/s`) | **`0.203 ms` (`332.3 GB/s`)** | **`106.0%`** | `0.0` diff vs CSR |
| **M3** | `CSR × Dense` `SpMM` | `262k × 32` | `0.826 ms` (`140.3 GF`) | `0.950 ms` (`121.9 GF`) | `86.9%` | `err = 5.11e-8` |
| **M3** | **Batched Tridiagonal (`gtsv2`)** | `100k × 64` (SoA) | `1.126 ms` (`cuSPARSE`) | **`0.399 ms`** | **`282.4%`** | `err = 8.53e-8` |
| **M3** | 3D Poisson `Jacobi-PCG` (`120 it`) | `262,144` unknowns | — | `14.91 ms` (`0.124 ms/it`) | — | True SpMV `‖r‖/‖b‖ ≈ 1.3e-5` (sol `4.6e-7`)* |
| **M4** | Level-Set `IC(0)` / `SpSV` / `csrcolor` | `262k` rows (`190` waves) | `0.365 ms` (`SpSV`) | `1.73 ms` / `5.72 ms` / `0.393 ms` | Zero spin-waits | `SpSV=7.2e-8`, `0` color conflicts |
| **M4** | `BSR 3×3` SpMV / `SDDMM` | `262k–298k` | — | `215.4 GB/s` / `43.4 GF` | — | `4.98e-8` / `8.76e-8` |
| **M5** | Blocked QR (`geqrf`) / `BiCGSTAB` | `2048²` / `262k` (75 it) | `12.24 ms` (`geqrf`) | `171.0 ms` / `24.41 ms` | `7.2%` (`geqrf`) | `1.1e-7` / converging non-sym |
| **M5** | Deadlock-Free Radix Sort KV (`u32`) | `4,194,304` pairs | — | `24.84 ms` (`168.9 Mpairs/s`) | — | Bit-exact (`0` errors) |
| **M6** | **`df64` 1D C2C FFT (Zero `f64` HW)** | `1024 × 1,024` | `0.719 ms` (`cuFFT Z2Z`) | **`0.584 ms` (`89.7 GF`)** | **`123.0%`** | **`9.56e-15`** (FMA & Dekker) |
| **M6** | 2D C2C / Fused 1D `R2C` / Four-Step | `1024²` / `4096×1024` | `0.191` / `0.097` / `0.30 ms` | `0.282` / `0.218` / `1.005 ms` | `67.8%` / `44.2%` / `30%` | `1.1e-6` / `3.8e-7` / `5.1e-7` |
| **M6** | Top-16 SymEigen / Randomized SVD | `1024²` (`2048²`) | `26.6` (`100`) / `1,180 ms`* | `12.3` (`24.4`) / `19.0 ms` | `2.2×` (`4.1×`) / `62×`* | `1.8e-6` / `5.1e-7` |

### Milestones 7–10 (`wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, `wgSPATIAL`)

| MS | Kernel / Routine | Problem Size | Real CUDA / cuDNN 9 (`RTX 2070`) | WebGPU (`Dawn/DX12`, bracketed) | % of CUDA | Accuracy / Verification |
|---|---|---|---:|---:|---:|---|
| **M7** | `Philox4x32-10` Bit-Exact Oracle | `16` (`12,324` audit) `u32` | `curand_philox4x32_x.h` | `0 bit diffs` | Bit-exact | `100%` bit-identical to cuRAND |
| **M7** | `Philox4x32` Uniform / Normal | `64M` `f32` (`256 MB`) | `2.536` / `2.947 ms` | **`1.049`** / **`1.114 ms`** (`2×`) | **`242%`** / **`265%`** | `μ/σ` checked on `2M` samples |
| **M7** | `Philox4x32` Poisson($\lambda=8$) | `16M` `u32` (`64 MB`) | `2.505 ms` (`26.8 GB/s`) | **`0.508 ms` (`132.1 GB/s`, `4×`)** | **`493%`** | `μ=7.997, σ²=7.990` (`1M` val) |
| **M7** | `Sobol32` QMC (64D + Owen ON) | `256K × 64D` (`16M`) | `0.672 ms` (unscrambled) | `0.694 ms` (`96.8 GB/s`, `6×`) | `96.8%` | 8D QMC err `3.86e-5` |
| **M8** | 4D Permute `NCHW → NHWC` | `64⁴` (`16.8M` `f32`) | `1.759 ms` (`76.3 GB/s`) | **`0.341 ms` (`393.8 GB/s`, `10×`)** | **`516%`** | `maxErr = 0` |
| **M8** | 4D Mode Reduce (`df64` TwoSum) | `64⁴ → 64²` (`16.8M`) | `0.508 ms` (`132.2 GB/s`) | `0.520 ms` (`129.0 GB/s`, `8×`) | `97.7%` | $\kappa=5\times 10^5$ err `5.69e-11` |
| **M8** | 4D `einsum` / Batched `QKᵀ` | `16²×32²` / `96×256²×64` | `0.306` / `0.447 ms` | **`0.128`** / **`0.341 ms`** (`2.36 TF`) | **`239%`** / **`131%`** | `0` / `1.48e-7` |
| **M9** | Conv2D `3×3` / Depthwise `3×3` | `8×64→128` / `16×128 @ 56²` | `1.718` / `0.853 ms` (`cuDNN 9`) | **`1.442`** (`2.57 TF`) / **`0.606 ms`** | **`119%`** / **`141%`** | `5.97e-7` / `2.08e-7` |
| **M9** | Softmax / LayerNorm / MaxPool2D | `4096×1024` / `16×64 @ 56²` | `0.095` / `0.347` / `0.269 ms` | **`0.089`** / **`0.184`** / **`0.069 ms`** | **`107%`** / **`189%`** / **`390%`** | `4.4e-10` / `9.4e-8` / `0` |
| **M9** | **Causal FlashAttention-2 (`1K`)** | `4×8×1024×64` | `4.621 ms` (CUTLASS `MEM_EFF`*) | **`2.490 ms` (`1.72 TF`, `2×`)** | **`186%`** | `rel L2 = 2.30e-8`, `32 MiB` |
| **M9** | **Causal FlashAttention-2 (`4K`/`8K`)** | `4×8×{4096,8192}×64` | Materialized scores `2` / `8 GiB` | **`47.35`** / **`91.46 ms` (`3.01 TF`)** | O(N) VRAM | `4.35e-9` / `2.14e-9`, `256 MiB` @ 8K |
| **M10** | Frontier BFS (fixed-depth / dyn) | `262K` V / `1.8M` E | `0.488 ms` / `2.69 ms` | `0.623 ms` / `50.2 ms` | `78%` / `5.4%` | `0` mismatches |
| **M10** | PageRank $M^T$ `SELL-32` (`30 it`) | `262K` V / `1.8M` E | `4.673 ms` (`11.6 GE/s`) | **`1.922 ms` (`28.3 GE/s`, `3×`)** | **`243%`** | `rel L2 = 2.42e-7` vs FP64, `Σ=1` |
| **M10** | Shiloach–Vishkin CC + Triangles | `4K` V / `4` comps | `0.283 ms` | **`0.152 ms`** (`25×`) | **`186%`** | `4/4` comps, `4096/4096` tris |
| **M10** | LBVH Build (double-buf) + `k=8` k-NN | `65,536` 3D pts | `1.719` + `7.051 ms` | **`1.475`** + **`3.531 ms`** | **`117%`** / **`200%`** | `100%` recall (`1,024` checks) |
| **M10** | Point-in-Polygon (`64V`) + Geodesic | `1,048,576` pts | `0.557 ms` | **`0.465 ms` (`2.25 Bpts/s`, `10×`)** | **`120%`** | `0` diffs; WGS-84 `0.1 m` err |

*\*Important qualifications:*
- On Turing (SM75), PyTorch 2.10 / cuDNN 9 fused SDPA requires SM80+, so the `1K` CUDA baseline is PyTorch's CUTLASS `MEM_EFFICIENT` FP32 backend rather than upstream FlashAttention-2.
- Randomized top-$K$ symmetric eigen (`solveSyevTopK`) and rank-16 SVD (`solveSvdLowRank`) compare low-rank approximation against full dense `Ssyevd`/`Sgesvd` rather than matched randomized CUDA routines.
- `Jacobi-PCG` recursive residual drifts below the FP32 rounding floor (`~1.3e-5` true SpMV residual; `4.6e-7` solution error); `wg.sparse.solvePcgJacobi`, `solvePcgIc0`, and `solveBiCGSTAB` now verify and report the fresh-SpMV true residual.
- The 9 parity-blitz extension shaders (`thrust_ops`, `blas_extended`, `solver_extended`, `sparse_extended`, `fft_bluestein`, `rand_extended`, `dnn_training`, `graph_extended`, `spatial_extended`) are verified numerically across `22/22` live Chromium WebGPU FP64-checked tests (including `FA2` GQA causal backward `≤ 2.7e-7`, Bluestein prime-127 `4.3e-7`, 3D `64³` FFT `2.3e-7`, `LDLᵀ` `4.6e-8`, `SpGEMM` `3.3e-8`, `ILU(0)` `3.0e-7`, `IC(0)-PCG` `3.2e-7`, and strict `16 KiB` default-limit execution) and have not yet been individually hardware-timed against CUDA.

---

## 6. What's Next

1. **Cross-Vendor Hardware Verification:** Run `web/verify.html` and the benchmark suite on **Apple Silicon (Metal)**, **AMD Radeon (Vulkan/DX12)**, **Intel Arc / iGPU**, and **mobile GPUs**, and archive the JSON reports alongside the RTX 2070 baselines.
2. **Mixed Precision (`shader-f16`) & Subgroup Fast Paths:** Add FP16/BF16 FlashAttention-2 forward/backward, FP16 GEMM (`HGEMM`), and `subgroups`-accelerated reductions alongside the portable FP32 defaults.
3. **Real Scientific Applications:** Build full end-to-end browser science apps combining multiple pillars on the same GPU-resident buffers (e.g., Gaia uncertainty-aware moving-group discovery with `wgRAND` + `wgSOLVER` + `wgSPATIAL` + `wgGRAPH`, or browser-native GIS & spatial analytics).
