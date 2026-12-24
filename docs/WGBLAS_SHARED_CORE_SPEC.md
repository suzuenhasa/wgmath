# `wgBLAS-core` & `df64` — Shared Foundation Spec & Build Order

Both **`wgSOLVER`** (blocked Cholesky, LU, QR, Polar-SVD, generalized eigen) and **`wgSPARSE`** (Krylov solvers `PCG`/`BiCGSTAB`, format conversion, level-set analysis) depend on a **tiny, ultra-fast shared foundation** of **12 BLAS routines**, **2 parallel primitives**, and our **compiler-safe `df64` precision module**.

Building this lean shared core FIRST means we get maximum code reuse, zero duplication, and instant `cuBLAS`-grade speed inside every blocked `wgSOLVER` routine!

---

## 1. The Exact 12 Shared `wgBLAS-core` Primitives Needed

| Level | Routine | Exact Math | Who Uses It | Target Speed (RTX 2070) |
|---|---|---|---|---|
| **L1** | `scal` | `x = α x` | `wgSOLVER` (Householder), `wgSPARSE` (`PCG`/`BiCGSTAB`) | ≥ `80%` STREAM (`~320+ GB/s`) |
| **L1** | `axpy` | `y = α x + y` | `wgSPARSE` (`PCG`/`BiCGSTAB`), `wgSOLVER` | ≥ `80%` STREAM |
| **L1** | `dot` / `nrm2` | `s = xᵀ y`, `‖x‖₂` *(with `df64` option!)* | `wgSPARSE` (`PCG` orthogonality!), `wgSOLVER` (`geqrf`, `syev`, `gesvd`) | ≥ `75%` STREAM |
| **L1** | `iamax` | `argmax_i |x_i|` | `wgSOLVER` (`getrf` partial pivoting!) | ≥ `75%` STREAM |
| **L1** | `laswp` | Row-permutation swaps from `ipiv[]` | `wgSOLVER` (`getrf`, `getrs`) | Memory-bandwidth bound |
| **L2** | `gemv` | `y = α op(A) x + β y` | `wgSOLVER` (Householder panels, tridiagonal `sytrd`), `wgSPARSE` | ≥ `75%` STREAM |
| **L2** | `ger` | `A = α x yᵀ + A` | `wgSOLVER` (unblocked panel updates) | ≥ `75%` STREAM |
| **L2** | `trsv` | Solve `L x = b` / `U x = b` (dense triangular) | `wgSOLVER` (`potrs`, `getrs` single RHS) | High occupancy blocked |
| **L3** | **`gemm`** | `C = α op(A) op(B) + β C` (`NN/NT/TN/TT`, `f32` & `df64`) | **The engine of blocked `getrf`, `geqrf`, `gesvdp`, `gesvdr`!** | **≥ `4.5–5.8 TFLOPS` (`70–85%` of `cuBLAS`!)** |
| **L3** | **`trsm`** | Solve `L X = α B` / `X Lᵀ = α B` (dense matrix RHS!) | **The engine of blocked `potrf`, `getrf`, `potrs`, `getrs`, `sygvd`!** | **≥ `60–75%` of `cuBLAS TRSM`** |
| **L3** | **`syrk`** | Symmetric rank-k update `C = α A Aᵀ + β C` (lower/upper only!) | **The engine of blocked `potrf` (cuts trailing Cholesky FLOPs in HALF!)** | **≥ `65–80%` of `cuBLAS SYRK`** |
| **L3** | **`gemmStridedBatched`** | Batched small/medium dense matmuls | `wgSOLVER` batched refinements, multi-head/multi-body transforms | High occupancy |

### Plus 2 Portable Parallel Primitives (Deadlock-Free Across Metal/DX12/Vulkan!)
1. **`exclusive_scan_u32` (3-pass Reduce-Then-Scan):** Powers `coo2csr`, `csr2csc`, `csr2sell`, `spgemm` row-offset building, `prune`, and `spsv` level-set bucketing!
2. **`radix_sort_u32_kv` (4-bit/8-bit LSD):** Powers `csrsort`, `coo2csr` sorting, and `csr2csc`!

---

## 2. Compiler-Safe `df64` Module (`vec2<f32>` — Zero `f64` Hardware!)

WebGPU browsers do **not** expose `f64`. Many real `wgSOLVER` and `wgSPARSE` problems (ill-conditioned Cholesky, finite-element stiffness matrices with condition number `κ ~ 10⁸`, long `PCG` dot products) **fail or diverge in plain `f32`**.

Our shared `df64.wgsl` library represents every scalar as `vec2<f32>(hi, lo)` giving **`~48` bits of mantissa (`~14.4` decimal digits — nearly full IEEE `f64`!)** with pure `f32` hardware:
- **Exact Error-Free `twoSum(a, b)`** (Knuth 6-FLOP) and **`quickTwoSum(a, b)`** (Dekker 3-FLOP when `|a| ≥ |b|`).
- **Exact `twoProd(a, b)`** using WGSL's hardware **`fma(a, b, -p)`** (2 instructions on NVIDIA/AMD/Apple Silicon!).
- **CRITICAL COMPILER-REASSOCIATION GUARD:** Some WGSL→HLSL/MSL/SPIR-V backends can optimize `(a + b) - a` into `b`! We MUST run an automated **`df64` Canary Test** on startup on every GPU (`twoSum(1.0, 1e-7).y == 1e-7` and `10×10` Hilbert matrix Cholesky residual `< 1e-10`) and enforce WGSL volatile-style / uniform-zero `fma` barriers if any backend reassociates!

---

## 3. Concrete Execution Order (Zero Wasted Motion!)

```mermaid
flowchart TD
    M0["Milestone 0: Harness & RTX 2070 CUDA Oracle<br/>Measure real libcublas / libcusolver / libcusparse ceilings<br/>+ stand up bun -> Chrome/Edge WebGPU timestamp runner"]
    M1["Milestone 1: Shared Core (df64 + Scan/Sort + wgBLAS-core)<br/>Compiler-safe df64 canary + 5+ TFLOPS SGEMM + TRSM + SYRK"]
    M2["Milestone 2: wgSOLVER Tier 1 (Zero Competition!)<br/>Batched 3x3 Polar/SVD + Batched & Blocked Cholesky (potrf)<br/>+ LU (getrf) + QR (geqrf) + Batched Jacobi Eigen/SVD (syevj/gesvdj)"]
    M3["Milestone 3: wgSPARSE Tier 1 (Zero Competition!)<br/>CSR + SELL-C-sigma SpMV + SpMM + SDDMM + Tridiagonal gtsv2<br/>+ Fused PCG & BiCGSTAB solvers (f32 + df64 dots!)"]
    M4["Milestone 4: wgSPARSE Tier 2 (Deadlock-Free Preconditioners!)<br/>Level-Set SpSV/SpSM + IC(0)/ILU(0) + Parallel csrcolor + BSR 3x3"]
    M5["Milestone 5: Live Gaming & Science Showcase + Rust wgpu Crate<br/>1) Real-time WebGPU Implicit Soft-Body/Cloth + 3D Fluid Poisson Demo<br/>2) Live RTX 2070 vs libcusolver/libcusparse Benchmark Dashboard<br/>3) Dual npm (TS/JS) + Rust (wgpu) Packaging"]

    M0 --> M1 --> M2 --> M3 --> M4 --> M5
```

---

## 4. Proposed Repository Layout (`wgmath/`)

```text
webgpu-journey/
├── THE_WEBGPU_JOURNEY.md          # Master overview & live RTX 2070 scorecard
├── docs/
│   ├── WGSOLVER_PARITY_SPEC.md    # Complete cuSOLVER -> wgSOLVER parity spec
│   ├── WGSPARSE_PARITY_SPEC.md    # Complete cuSPARSE -> wgSPARSE parity spec
│   └── WGBLAS_SHARED_CORE_SPEC.md # Lean 12-routine shared core + df64 + build order
├── benchmarks/
│   └── cuda_oracle/               # Real RTX 2070 libcublas / libcusolver / libcusparse ground-truth binary
├── shaders/                       # Pure portable .wgsl kernels (shared by BOTH Browser TS & Rust wgpu!)
│   ├── core/                      # df64.wgsl, scan.wgsl, radix_sort.wgsl
│   ├── blas/                      # gemm.wgsl, trsm.wgsl, syrk.wgsl, gemv.wgsl, level1.wgsl
│   ├── solver/                    # potrf.wgsl, getrf.wgsl, geqrf.wgsl, syevj.wgsl, gesvdj.wgsl, svd3x3.wgsl
│   └── sparse/                    # spmv_csr.wgsl, spmv_sell.wgsl, spmm.wgsl, sddmm.wgsl, gtsv.wgsl, spsv.wgsl, ic0.wgsl, csrcolor.wgsl, pcg.wgsl
├── web/                           # Zero-dependency TypeScript/Browser WebGPU runtime + live benchmark & demo UI
└── rust/                          # Native Rust wgpu crate sharing ../shaders/*.wgsl
```
