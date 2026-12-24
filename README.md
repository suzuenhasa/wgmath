# `wgmath` — The Missing CUDA Math Toolkit for Every GPU (`wgSOLVER` · `wgSPARSE` · `wgBLAS` · `df64`)

> **Zero-dependency, cross-vendor, pure-WGSL GPU linear algebra & parallel primitives** — verified head-to-head on identical silicon (**RTX 2070**) against real NVIDIA `libcublas.so`, `libcusolver.so`, and `libcusparse.so`, and validated across **both** Google Chrome **Tint** (DX12) and Rust **`wgpu` / `naga`** (Vulkan / Metal / DX12).

Built by `@suzuenhasa`.

---

## Headline Results — Chrome WebGPU vs. Real NVIDIA CUDA (Exact Same RTX 2070!)

All WebGPU timings measured with hardware **`timestamp-query`** in Chrome (Dawn/DX12); all CUDA baselines measured with CUDA Events against real `libcublas.so`, `libcusolver.so`, and `libcusparse.so` (`benchmarks/cuda_oracle/oracle.cu`) on the exact same GPU. Every kernel verified against independent FP64 ground truth.

| Pillar | Kernel | Problem Size | Real NVIDIA CUDA (`RTX 2070`) | Pure-WGSL Chrome WebGPU | **% of CUDA** | Verified Error |
|---|---|---|---:|---:|---:|---|
| **`wgSOLVER`** | **Batched SVD (`gesvdjBatched`)** | `10,000 × 16×16` | `466 kMat/s` (`21.46 ms`) | **`2,631 kMat/s`** (`3.80 ms`) | **🏆 `564.5%` (5.64×)** | `recon = 3.7e-6` |
| **`wgSOLVER`** | **Batched Cholesky (`potrfBatched`)** | `100,000 × 16×16` | `25,617 kMat/s` (`3.90 ms`) | **`76,294 kMat/s` peak** (`1.31 ms`) | **🏆 `298%` peak** | `err = 1.4e-7`, `0` fails |
| **`wgSPARSE`** | **Batched Tridiagonal (`gtsv2`)** | `100,000 × 64` (SoA) | `88,816 kSys/s` (`1.13 ms`) | **`250,829 kSys/s`** (`0.40 ms`) | **🏆 `282.4%` (2.82×)** | `err = 8.5e-8` |
| **`wgBLAS`** | **Hardware-FMA `DF64-GEMM` (Zero `f64` HW!)** | `1024×1024` | `236.4 GFLOPS` (`cuBLAS DGEMM`) | **`423.7 GFLOPS`** (`5.07 ms`) | **🏆 `179.3%` (1.79×)** | **`rel_L2 = 2.59e-14`** |
| **`wgSOLVER`** | **Batched `3×3` Polar (`F = R S`)** | `1,000,000 × 3×3` | `3,386 MMat/s` (`0.30 ms`) | **`3,815 MMat/s`** (`0.26 ms`) | **🏆 `112.7%`** | `ortho = 4.2e-7`, `NaN = 0` |
| **`wgSPARSE`** | **CUDA 12/13 `SELL-32 SpMV`** | `1M rows` (`6.94M nnz`) | `313.4 GB/s` (`0.215 ms`) | **`332.3 GB/s`** (`0.203 ms`) | **🏆 `106.0%`** | `0.0` diff vs CSR (`117×` vs JS) |
| **`wgSPARSE`** | **GNN `CSR × Dense` `SpMM`** | `262k rows × 32 cols` | `140.3 GFLOPS` (`0.83 ms`) | **`121.9 GFLOPS`** (`0.95 ms`) | **`86.9%`** | `err = 5.1e-8` |
| **`wgBLAS`** | **Tiled `SGEMM v2`** | `1024` / `2048` | `5.12` / `5.86 TFLOPS` | **`4.37`** / **`4.41 TFLOPS`** | **`85.4%` / `75.2%`** | `3,857×` vs CPU JS, `17.6×` vs naive |
| **`wgBLAS`** | **Exact `df64` `DOT` / `AXPY`** | `16M f32` | `363 GB/s` (`STREAM`) | **`431.2`** / **`409.6 GB/s`** | **`96.2%` of GDDR6 peak!** | `2.6M×` more accurate than `f32` |
| **`wgSPARSE`** | **3D Poisson PDE `Jacobi-PCG` (`df64` dots)** | `262,144` unknowns (`120 it`) | Full 3D PDE | **`14.91 ms`** (`0.124 ms/it`) | **67 PDEs/sec** | **`‖r‖/‖b‖ = 1.46e-9`** |
| **`wgSPARSE`** | **Deadlock-Free Level-Set `IC(0)`** | `262k rows` (`190` waves) | Zero-fill SPD factor | **`1.73 ms`** (`600 Mnnz/s`) | **Zero spin-waits** | `IC(0)-PCG` → **`3.98e-18`** |
| **`wgSPARSE`** | **Parallel `csrcolor` (Jones-Plassmann)** | `262,144` nodes | GPU Independent Set | **`0.39 ms`** (`667M nodes/s`) | — | **`0` color conflicts** |
| **`wgSPARSE`** | **3D FEA `BSR 3×3` Block-Sparse `SpMV`** | `298k` DOFs (`6.15M nnz`) | 3D Elasticity / FEA | **`215.4 GB/s`** (`0.14 ms`) | **`44B nnz/s`** | `err = 4.98e-8` |
| **`wgSPARSE`** | **Sparse Attention / GNN `SDDMM`** | `262k × 32` (`1.81M` edges) | GAT / Sparse Attention | **`43.4 GFLOPS`** (`2.67 ms`) | — | `err = 8.76e-8` |
| **`wgThrust`** | **Deadlock-Free 4-Bit LSD `Radix Sort KV`** | `4.19M` `(u32, u32)` pairs | Target `100–300 Mpairs/s` | **`168.9 Mpairs/s`** (`24.8 ms`) | **Zero spin-waits** | **Bit-exact order + payload** |
| **`wgThrust`** | **Deadlock-Free 3-Pass `Exclusive Scan`** | `16M u32` | — | **`188.3 GB/s`** (`23.5B/s`) | **Zero spin-waits** | **Bit-exact** |
| **`wgSOLVER`** | **Dense Blocked `potrf` / `getrf` / `geqrf`** | `2048×2048` | `cuSOLVER` | Working (`445×` vs CPU JS `potrf`) | Verified Trinity | `5.8e-8` / `4.3e-6` / `1.1e-7` |

---

## Core Engineering Guarantees

1. **100% Deadlock-Free Across Every GPU Vendor (NVIDIA, AMD, Intel & Apple Silicon Metal):**
   WebGPU does not guarantee forward progress across workgroups. Every primitive here avoids cross-workgroup spin-waits — using **3-pass Reduce-Then-Scan**, **Topological DAG Level-Sets** (`SpSV` / `IC(0)`), and **Ping-Pong Jones-Plassmann Graph Coloring** (`csrcolor`).
2. **Compiler-Safe `df64` (~14.4 Decimal Digits, ZERO `f64` Hardware):**
   Runtime-uniform anti-reassociation barriers + startup hardware-FMA canary (auto-falls back to Veltkamp Dekker split if a driver lowers `fma()` to unfused `mad()`). Solves ill-conditioned matrices ($\kappa > 10^{13}$) where standard WebGPU `f32` crashes with `NaN`.
3. **Single Pure-WGSL Source of Truth (`shaders/`):**
   All **40 `.wgsl` shader files** (`1` shared `df64.wgsl` library + `39` compute & render modules) are shared verbatim between the zero-dependency **Browser TypeScript/JS SDK (`sdk/`)** and the **Native Rust `wgpu` crate (`rust/`)**.

---

## Quickstart

### 1. Launch the Live Interactive 6-Showcase WebGPU Arena (Requires Bun + Chrome/Edge)
```bash
bun run web/server.ts
# Open http://localhost:8787 in Chrome or Edge!
```
Includes **6 live interactive Before-vs-After GPU showcases**:
- **8,192-Strand (`262,144`-Vertex) 3D Hair & Fur (`gtsv2`)** — Implicit zero-stretch vs. melting explicit soft springs vs. exploding stiff explicit springs vs. CPU JS!
- **294,912-Unknown HD Incompressible Neon Fluid (`768×384`)** — `wgSPARSE` 60 FPS swirling vortices vs. no-solver compressible mush vs. CPU JS slideshow!
- **Stiff Anisotropic 3D PDE Race (`1:1` → `1000:1`)** — Standard Jacobi-PCG vs. Deadlock-Free Level-Set `IC(0)-PCG` + DAG wave histogram!
- **8,192-Point Stiff Orbital Trajectory Fit (`deg 4..10`)** — Standard WebGPU `f32` crashing with `NaN` vs. exact `df64`!
- **4-Way `2048×2048` Speed Shootout** — CPU JS (`15 s`) vs. Naive WGSL (`68 ms`) vs. Tiled `wgBLAS` (`3.89 ms`) vs. NVIDIA `cuBLAS` (`2.93 ms`)!
- **11,970-Element Corotational Soft-Body FEM** — Interactive GPU vs. CPU toggle!

### 2. Run Automated Tests (Both JS SDK & Native Rust `naga` Validator)
```bash
# TypeScript/JS SDK manifest + math helper tests
cd sdk && bun test

# Native Rust crate — parses & validates ALL 40 WGSL shader files with `naga`!
cd rust && cargo test
```

### 3. Use in Browser TypeScript / JavaScript (`sdk/`)
```js
import { requestOptimalDevice, createWgMath } from "./sdk/index.js";

const { device } = await requestOptimalDevice();
const wg = createWgMath(device, { shaderBaseUrl: "/shaders" });

const enc = device.createCommandEncoder();
await wg.blas.encodeDf64Gemm(enc, { M: 1024, N: 1024, K: 1024, A, B, C });
await wg.solver.encodeGesvdjBatched16(enc, { batch: 10000, A: matA, U, S, V });
await wg.sparse.encodeGtsvBatched64(enc, { m: 64, batch: 100000, dl, d, du, rhs, x });
device.queue.submit([enc.finish()]);
```

### 4. Use in Native Rust `wgpu` (`rust/`)
```rust
use wgmath::{analyze_level_sets, csr_to_sell32, solver};

let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgsolver_gesvdj_16"),
    source: wgpu::ShaderSource::Wgsl(solver::GESVDJ_BATCHED_16.into()),
});
let sell = csr_to_sell32(rows, &row_ptr, &col_idx, &vals);
let sched = analyze_level_sets(rows, &l_row_ptr, &l_col_idx);
```

---

## Repository Layout
```text
├── README.md
├── THE_WEBGPU_JOURNEY.md          # Complete architecture & live RTX 2070 scoreboard
├── docs/                          # Official-CUDA-header-audited parity specs
│   ├── WGSOLVER_PARITY_SPEC.md
│   ├── WGSPARSE_PARITY_SPEC.md
│   └── WGBLAS_SHARED_CORE_SPEC.md
├── shaders/                       # Single source of truth: 40 pure-WGSL shaders
│   ├── core/                      # df64, canary, stream_copy, exclusive_scan, radix_sort
│   ├── blas/                      # sgemm (v0/v2/nt), df64_gemm, ssyrk, strsm, level1
│   ├── solver/                    # polar3x3, potrf/syevj/gesvdj batched, potrf/getrf/geqrf blocked
│   ├── sparse/                    # csr, sell32, bsr3x3, spmm, sddmm, gtsv2, spsv, ic0, csrcolor, pcg, bicgstab
│   └── demos/                     # hair_gtsv2, fluid_sparse, orbital_fit, softbody
├── sdk/                           # Zero-dependency Browser/Bun ESM + TypeScript SDK + tests
├── rust/                          # Native Rust crate sharing ../shaders + naga WGSL validator tests
├── web/                           # Zero-dependency Bun interactive benchmark & demo arena
└── benchmarks/                    # Real RTX 2070 CUDA oracle + verified WebGPU JSON snapshots
```
