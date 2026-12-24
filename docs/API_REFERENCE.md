# `wgnum` API & Shader Reference

Complete lookup reference for the **Browser/Bun JS/TS SDK (`sdk/`)**, **Native Rust `wgpu` crate (`rust/`)**, and all **52 pure-WGSL shaders (`shaders/`)**.

---

## 1. Host Helpers (Zero-Dependency JS/TS & Rust)

| JS/TS (`@suzuenhasa/wgnum`) | Rust (`wgnum`) | Purpose |
|---|---|---|
| `f64ToDf64(x)` | `f64_to_df64(x: f64) -> [f32; 2]` | Splits IEEE-754 `f64` into exact `(hi, lo)` pair (~48-bit mantissa) |
| `packDf64Array(f64Arr)` | *(use `f64_to_df64`)* | Packs `Float64Array` → interleaved `Float32Array` `[hi0, lo0, ...]` |
| `unpackDf64Array(df64Arr)` | `hi as f64 + lo as f64` | Unpacks interleaved `df64` `Float32Array` → `Float64Array` |
| `buildDf64FftTwiddles(n)` | `build_df64_fft_twiddles(n) -> Vec<f32>` | Precomputes exact FP64-split `N/2` twiddles `[cos_hi, cos_lo, sin_hi, sin_lo]` for `fft_1d_df64` |
| `csrToSell32(rows, rp, ci, v)` | `csr_to_sell32(rows, &rp, &ci, &v)` | Converts CSR → CUDA 12/13 warp-coalesced `SELL-32` (`C = 32`) |
| `analyzeLevelSets(rows, rp, ci)` | `analyze_level_sets(rows, &rp, &ci)` | Computes topological DAG waves for deadlock-free GPU `SpSV` and `IC(0)` |
| `listAllShaders()` / `SHADER_MANIFEST` | `core`, `blas`, `solver`, `sparse`, `fft`, `demos` | Canonical registry of all 52 `.wgsl` shader files & entry points |

---

## 2. Browser / Bun Runtime (`sdk/index.js`)

### Device Setup & Runtime Creation
- **`requestOptimalDevice({ powerPreference = "high-performance" })`**
  Requests a `GPUAdapter` & `GPUDevice` with maximum adapter limits (`maxBufferSize`, `maxStorageBufferBindingSize`, `maxComputeWorkgroupStorageSize`, `maxComputeInvocationsPerWorkgroup`) and enables optional features (`timestamp-query`, `shader-f16`, `subgroups`, `float32-filterable`) when available.
- **`createWgNum(device, { shaderBaseUrl = "/shaders", loadShaderText, useFma })`**
  Creates a pipeline-cached `wgnum` runtime.
  - `wg.getSource(relPath)` / `wg.getModule(group, name)` / `wg.getPipeline(group, name, entryPoint)`
  - **`wg.detectDf64Capabilities()`**: Runs `core/df64_canary.wgsl` once per device (cached!) and returns `{ hasFusedFma, hasGuardedTwoSum, dekkerFallbackSafe, source }`. Automatically controls `useFma` in `encodeDf64Gemm` and `encodeFft1dDf64` whenever the caller omits `useFma`.

### High-Level Compute Encoders
Every encoder writes a uniform buffer, encodes its compute pass onto your `GPUCommandEncoder`, and **returns the created uniform `GPUBuffer`** so you can `.destroy()` it after submission.

| Namespace | Method | Required Buffers & Key Parameters |
|---|---|---|
| **`wg.blas`** | `encodeSgemm(enc, opts)` | `{ M, N, K, A, B, C, alpha=1, beta=0, ldA=K, ldB=N, ldC=N, offA=0, offB=0, offC=0 }` (row-major `f32`; `ld*`/`off*`/`K`/`N` multiples of 4) |
| **`wg.blas`** | `encodeDf64Gemm(enc, opts)` | `{ M, N, K, A, B, C, useFma? }` (interleaved `vec2<f32>` `df64` buffers; auto-selects FMA vs. Dekker when `useFma` omitted!) |
| **`wg.solver`** | `encodePolar3x3Batched(enc, opts)` | `{ count, F, R, S, iters=7 }` (SoA: `F`/`R` `9*count` floats, `S` `6*count` symmetric floats) |
| **`wg.solver`** | `encodePotrfBatched16(enc, opts)` | `{ batch, A, L, info }` (out-of-place `A -> L`, `batch * 256` floats, `info`: `batch` `u32`s) |
| **`wg.solver`** | `encodeSyevjBatched16(enc, opts)` | `{ batch, A, V, W, sweeps=6 }` (`A`/`V`: `batch * 256` floats, `W`: `batch * 16` ascending eigenvalues) |
| **`wg.solver`** | `encodeGesvdjBatched16(enc, opts)` | `{ batch, A, U, S, V, sweeps=7 }` (`A`/`U`/`V`: `batch * 256` floats, `S`: `batch * 16` descending singular values) |
| **`wg.solver`** | `encodeSyevj32(enc, opts)` | `{ A, V, W, sweeps=10, descending=true }` (single `32×32` symmetric matrix, 1 workgroup) |
| **`wg.solver`** | `encodeGesvdj32(enc, opts)` | `{ A, U, S, V, sweeps=10 }` (single `32×32` matrix, 1 workgroup, descending `S`) |
| **`wg.sparse`** | `encodeSpmvSell(enc, opts)` | `{ rows, numSlices, sliceOff, colIdx, vals, x, y, alpha=1, beta=0 }` (inputs from `csrToSell32`) |
| **`wg.sparse`** | `encodeGtsvBatched64(enc, opts)` | `{ m, batch, dl, d, du, rhs, x }` (**SoA** `row * batch + sys`, `m <= 64`, `<= 16 KB` SMEM) |
| **`wg.fft`** | `encodeFft1dC2C(enc, opts)` | `{ n, batch, input, output, inverse=false, scale? }` (`vec2<f32>` complex, `n` power of 2 in `64..2048`; auto-uses 5-barrier Radix-4 for `n=1024`) |
| **`wg.fft`** | `encodeFft1dR2C(enc, opts)` | `{ n, batch, input, output, scale=1 }` (`input`: `batch * n` reals, `output`: `batch * (n/2 + 1)` complex `vec2<f32>`, `n <= 4096`) |
| **`wg.fft`** | `encodeFft1dC2R(enc, opts)` | `{ n, batch, input, output, scale? }` (`input`: `batch * (n/2 + 1)` complex, `output`: `batch * n` reals; exact round-trip default `scale = 1 / (n/2)`) |
| **`wg.fft`** | `encodeTranspose2d(enc, opts)` | `{ H, W, batch=1, input, output, twiddleDir=0 }` (`twiddleDir = 0` pure transpose; `-1`/`+1` fused Four-Step twiddle-transpose!) |
| **`wg.fft`** | `encodeFft1dDf64(enc, opts)` | `{ n, batch, input, twiddles, output, inverse=false, scale?, useFma? }` (`vec4<f32>` complex `df64`, `twiddles` from `buildDf64FftTwiddles(n)`, auto FMA/Dekker!) |

---

## 3. Complete 52-Shader Catalog (`shaders/`)

Every shader below is validated on **both** Dawn/Tint (Chrome DX12) and Rust **`wgpu` / `naga`**, with **zero cross-workgroup spin-waits**.

### Core & `wgThrust` Parallel Primitives (`shaders/core/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `core/df64.wgsl` | *(library)* | Prepended to `df64` shaders; runtime-uniform `df_init(0.0, 1.0)` anti-reassociation guards + Dekker & FMA `twoProd` |
| `core/df64_canary.wgsl` | `main` | Empirically probes `fma()` single-rounding + Hilbert $H_6$/$H_8$/$H_{10}$ Cholesky |
| `core/stream_copy.wgsl` | `main` | Coalesced `vec4<f32>` memory bandwidth roofline kernel (`341 GB/s`) |
| `core/exclusive_scan_u32.wgsl` | `scan_local`, `add_offsets` | Deadlock-free 3-pass Reduce-Then-Scan (`188.3 GB/s`, `23.5B elems/s`) |
| `core/radix_sort_u32.wgsl` | `radix_hist`, `radix_scatter` | Deadlock-free 4-bit LSD `(u32, u32)` KV sort (`168.9 Mpairs/s`, 0 spin-waits) |

### `wgBLAS` (`shaders/blas/` — 7 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `blas/level1_vec.wgsl` | `axpy_main`, `dot_df64_pass1` | `409.6 GB/s` AXPY & `431.2 GB/s` `df64`-accumulated DOT (`2.6M×` more accurate than `f32`) |
| `blas/sgemm_v0_naive.wgsl` | `main` | Educational unoptimized baseline (`0.25 TFLOPS`) |
| `blas/sgemm_v2_tiled.wgsl` | `main` | `128×128×16` register-tiled + L2-swizzled `SGEMM NN` (`4.41 TFLOPS`, `16.06 KB` SMEM) |
| `blas/sgemm_nt_tiled.wgsl` | `main` | Transposed-B `SGEMM NT` (`A * B^T`) |
| `blas/df64_gemm.wgsl` | `main` | `64×64` tiled `DF64-GEMM` (`423.7 GFLOPS` = `179.3%` of `cuBLAS DGEMM`, `rel_L2 = 2.59e-14`) |
| `blas/ssyrk_lower.wgsl` | `main` | Symmetric rank-$k$ lower-triangle update (`3.35 TFLOPS`) |
| `blas/strsm_rlt_diag.wgsl` | `main` | Blocked right lower-triangular solve (`1.29 TFLOPS`) |

### `wgSOLVER` (`shaders/solver/` — 14 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `solver/polar3x3_batched.wgsl` | `main` | `1M × 3×3` Higham Newton Polar `F = R S` (`3,815 MMat/s` = `112.7%` of CUDA) |
| `solver/potrf_batched_16.wgsl` | `main` | Out-of-place `100k × 16×16` Batched Cholesky (`72,661 kMat/s` = `283.6%` of `cuSOLVER`) |
| `solver/syevj_batched_16.wgsl` | `main` | Brent–Luk parallel cyclic Jacobi `10k × 16×16` SymEigen (`2,543 kMat/s`) |
| `solver/gesvdj_batched_16.wgsl` | `main` | One-sided Jacobi `10k × 16×16` Batched SVD (`2,501 kMat/s` = `536.7%` of `cuSOLVER`) |
| `solver/potrf_diag_64.wgsl` | `main` | `64×64` diagonal Cholesky panel for large blocked `potrf` |
| `solver/getrf_panel_64.wgsl` | `main` | Coalesced L2-resident `64`-col partial-pivoting LU panel (`113.6 ms` @ `2048`) |
| `solver/laswp_rows.wgsl` | `main` | Parallel row permutation apply (`P A`) |
| `solver/strsm_lln_unit_64.wgsl` | `main` | Unit lower-triangular panel solve for blocked `getrf` |
| `solver/geqrf_panel_32.wgsl` | `main` | Compact-WY (`I - V T V^T`) `32`-col Householder QR panel |
| `solver/qr_apply_tw.wgsl` | `main` | Compact-WY trailing update for blocked `geqrf` |
| `solver/subspace_ops_32.wgsl` | `ts_gemm_nn_32`, `ts_gemm_tn_32`, `ts_gram_32`, `ts_lift_32`, `ts_transpose_32` | Tall-skinny `M×32` BLAS-3 subspace ops powering `syevdx` (SmartPCA) & `gesvdr` |
| `solver/ts_orth_qr_32.wgsl` | `main` | Twice-iterated DGKS reorthogonalized thin QR (`||Q^T Q - I|| ~ 1e-7`) |
| `solver/syevj_32.wgsl` | `main` | Single-WG `32×32` Brent–Luk Jacobi SymEigen (descending for PCA / `syevdx`) |
| `solver/gesvdj_32.wgsl` | `main` | Single-WG `32×32` One-Sided Jacobi SVD (descending for `gesvdr`) |

### `wgSPARSE` (`shaders/sparse/` — 11 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `sparse/spmv_csr.wgsl` | `spmv_csr_scalar`, `spmv_csr_vec8` | Standard CSR `SpMV` (`184 GB/s` @ 1M rows) |
| `sparse/spmv_sell.wgsl` | `main` | CUDA 12/13 warp-coalesced `SELL-32 SpMV` (`332.3 GB/s` = `106.0%` of `cuSPARSE`) |
| `sparse/spmm_csr.wgsl` | `main` | GNN `CSR × Dense` `SpMM` (`121.9 GFLOPS` = `86.9%` of `cuSPARSE`) |
| `sparse/gtsv_batched_64.wgsl` | `main` | SoA SMEM batched tridiagonal `gtsv2` (`250,829 kSys/s` = `282.4%` of `cuSPARSE`) |
| `sparse/pcg_ops.wgsl` | 10 fused PCG ops | Zero-CPU-sync `df64`-dot Jacobi & `IC(0)` Preconditioned Conjugate Gradient (`14.9 ms` / 262k PDE) |
| `sparse/bicgstab_ops.wgsl` | 10 fused BiCGSTAB ops | Zero-CPU-sync `df64`-dot non-symmetric `BiCGSTAB` (`24.4 ms` / 262k PDE) |
| `sparse/spsv_levelset.wgsl` | `spsv_lower`, `spsv_upper` | Deadlock-free topological DAG wave triangular solve (uses dynamic uniform offsets) |
| `sparse/ic0_levelset.wgsl` | `ic0_level_step`, `transpose_l_to_u` | Deadlock-free zero-fill Incomplete Cholesky `IC(0)` (`1.73 ms` / 262k rows) |
| `sparse/csrcolor_jp.wgsl` | `main` | Parallel Jones–Plassmann independent-set graph coloring (`0.39 ms` / 262k nodes, `0` conflicts) |
| `sparse/spmv_bsr3x3.wgsl` | `main` | 3D elasticity / FEA `3×3` Block-Sparse Row `SpMV` (`215.4 GB/s`) |
| `sparse/sddmm_csr.wgsl` | `main` | Sparse attention / GNN Sampled Dense-Dense MatMul (`43.4 GFLOPS`) |

### `wgFFT` (`shaders/fft/` — 4 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `fft/fft_1d_c2c.wgsl` | `fft_1d_smem`, `fft_1d_1024_r4`, `fft_1d_64_multi` | `<= 16 KB` SMEM 1D C2C (`64..2048`), 5-barrier Radix-4 `1024`, 16-FFT/WG `64`-pt Four-Step kernel |
| `fft/fft_1d_r2c_c2r.wgsl` | `fft_r2c_1d`, `fft_c2r_1d` | Fused single-pass `R2C`/`C2R` up to `N = 4096` reals (`576 GFLOPS`, `0.218 ms`, `<= 16 KB` SMEM) |
| `fft/fft_2d_c2c.wgsl` | `transpose_c2c`, `transpose_twiddle_c2c` | Bank-conflict-free `32×33` complex transpose + fused Four-Step twiddle-transpose (`372 GFLOPS` 2D) |
| `fft/fft_1d_df64.wgsl` | `main` | 14-digit `df64` 1D FFT (`89.7 GFLOPS` = `123.0%` of `cuFFT Z2Z`, **`9.56e-15`** FMA & Dekker!) |

### Interactive Demo Showcases (`shaders/demos/` — 11 files)
- `demos/svd_video_denoiser.wgsl` + `demos/svd_video_render.wgsl` — Live 60 FPS `10k × 16×16` SVD scientific video denoiser
- `demos/fft_spectral_lab.wgsl` + `demos/fft_spectral_render.wgsl` — Live 60 FPS 2D `wgFFT` ocean & JWST/Hubble diffraction lab
- `demos/hair_gtsv2.wgsl` + `demos/hair_render.wgsl` — Live 8,192-strand (`262k`-vertex) implicit 3D hair & plush fur
- `demos/fluid_sparse.wgsl` + `demos/fluid_render.wgsl` — Live 294,912-unknown HD incompressible neon fluid
- `demos/softbody_corotational.wgsl` + `demos/softbody_render.wgsl` — Live 11,970-element corotational soft-body FEM
- `demos/orbital_fit_showcase.wgsl` — Live 8,192-point stiff orbital fit (`f32` NaN crash vs. exact `df64`)
