# `wgnum` API & Shader Reference

Complete lookup reference for the **Browser/Bun JS/TS SDK (`sdk/`)**, **Native Rust `wgpu` crate (`rust/`)**, and all **69 pure-WGSL shaders (`shaders/`)** spanning all 10 CUDA-equivalent pillars.

---

## 1. Host Helpers (Zero-Dependency JS/TS & Rust)

| JS/TS (`@suzuenhasa/wgnum`) | Rust (`wgnum`) | Purpose |
|---|---|---|
| `f64ToDf64(x)` | `f64_to_df64(x: f64) -> [f32; 2]` | Splits IEEE-754 `f64` into exact `(hi, lo)` pair (~48-bit mantissa) |
| `packDf64Array(f64Arr)` | *(use `f64_to_df64`)* | Packs `Float64Array` → interleaved `Float32Array` `[hi0, lo0, ...]` |
| `unpackDf64Array(df64Arr)` | `hi as f64 + lo as f64` | Unpacks interleaved `df64` `Float32Array` → `Float64Array` |
| `buildDf64FftTwiddles(n)` | `build_df64_fft_twiddles(n) -> Vec<f32>` | Precomputes exact FP64-split `N/2` twiddles `[cos_hi, cos_lo, sin_hi, sin_lo]` for `fft_1d_df64` |
| `buildSobol32DirectionTable(dims)` | — | Generates Joe & Kuo (2010) 32-bit Sobol direction numbers for up to `64D` QMC (`wgRAND`) |
| `parseEinsumPlan(expr, sA, sB)` | — | Compiles binary Einstein summation strings (e.g. `"bhqd,bhkd->bhqk"`) into validated TTGT permute + batched SGEMM plans (`wgTENSOR`); rejects undeclared output modes, diagonals, and unilateral reductions |
| `csrToSell32(rows, rp, ci, v)` | `csr_to_sell32(rows, &rp, &ci, &v)` | Converts CSR → warp-coalesced `SELL-32` (`C = 32`) |
| `analyzeLevelSets(rows, rp, ci)` | `analyze_level_sets(rows, &rp, &ci)` | Computes topological DAG waves for deadlock-free GPU `SpSV` and `IC(0)` |
| `listAllShaders()` / `SHADER_MANIFEST` | `core`, `blas`, `solver`, `sparse`, `fft`, `rand`, `tensor`, `dnn`, `graph`, `spatial`, `demos` | Canonical registry of all 68 `.wgsl` shader files & entry points |

---

## 2. Browser / Bun Runtime (`sdk/index.js`)

### Device Setup & Runtime Creation
- **`requestOptimalDevice({ powerPreference = "high-performance" })`**
  Requests a `GPUAdapter` & `GPUDevice` with maximum adapter limits and enables optional features (`timestamp-query`, `shader-f16`, `subgroups`, `float32-filterable`) when available.
- **`createWgNum(device, { shaderBaseUrl, loadShaderText, useFma })`**
  Creates a pipeline-cached `wgnum` runtime.
  - `wg.getSource(relPath)` / `wg.getModule(group, name)` / `wg.getPipeline(group, name, entryPoint)`
  - **`wg.detectDf64Capabilities()`**: Runs `core/df64_canary.wgsl` once per device (cached) and returns `{ hasFusedFma, hasGuardedTwoSum, dekkerFallbackSafe, source }`. Automatically selects Dekker splitting on unfused-FMA backends (e.g. SwiftShader) whenever `useFma` is omitted.

### High-Level Compute Encoders (97 methods across 10 namespaces)
Every encoder writes its uniform buffer(s), encodes compute passes onto your `GPUCommandEncoder`, and returns a handle with `.destroy()` to release created uniform/scratch buffers after queue submission.

| Namespace | Methods | Key Parameters & Notes |
|---|---|---|
| **`wg.core`** | `encodeStreamCopy`, `encodeScanLocal`, `encodeScanAddOffsets`, `encodeExclusiveScan`, `encodeRadixHist`, `encodeRadixScatter`, `encodeRadixSortKV` | Deadlock-free 3-pass `u32` exclusive prefix scan (`n % 4 == 0`) & 4-bit LSD `(u32, u32)` KV radix sort (`bits` in `1..32`, lands in `(keysIn, valsIn)`) |
| **`wg.blas`** | `encodeSgemm`, `encodeSgemmNT`, `encodeDf64Gemm`, `encodeGemv` (`N`/`T`), `encodeGer`, `encodeAxpy`, `encodeScal`, `encodeDotDf64Pass1`, `encodeNrm2Pass1`, `encodeAsumPass1`, `encodeIamaxPass1`, `encodeSyrkLower`, `encodeTrsmRltDiag` | Level-1, Level-2 (`GEMV`/`GER`), and Level-3 (`SGEMM`/`DF64-GEMM`/`SSYRK` all `≤ 16 KiB` SMEM!). `encodeSgemm`/`NT` transparently fall back to scalar-safe 64×64 tiling for unaligned contiguous matrices; all `df64` reductions auto-select FMA vs. Dekker |
| **`wg.solver`** | `encodePolar3x3Batched`, `encodePotrfBatched16`, `encodeSyevjBatched16`, `encodeGesvdjBatched16`, `encodeSyevj32`, `encodeGesvdj32`, `encodePotrfDiag64`, `encodeGetrfPanel64`, `encodeLaswpRows`, `encodeStrsmLlnUnit64`, `encodeGeqrfPanel32`, `encodeQrApplyTw`, `encodeTsOrthQr32`, `encodeTsGemmNN32`, `encodeTsGemmTN32`, `encodeTsGram32`, `encodeTsLift32`, `encodeTsTranspose32` | Complete 18/18 solver entry-point coverage: batched small solvers, 32×32 single-WG eigensolve/SVD, blocked Cholesky/LU/QR panel kernels, and tall-skinny subspace ops |
| **`wg.sparse`** | `encodeSpmvCsr` (`"scalar"` \| `"vec8"`), `encodeSpmvSell`, `encodeSpmvBsr3x3`, `encodeSpmmCsr`, `encodeSddmmCsr`, `encodeGtsvBatched64`, `encodeCsrColorStep`, `encodeSpsvLevelStep` (`upper?`), `encodeIc0LevelStep`, `encodeTransposeLToU`, `solvePcgJacobi` | All standalone sparse algebra, level-set triangular solves (`SpSV` & scale-safe `IC(0)`), Jones–Plassmann graph coloring, and turnkey Jacobi-PCG with periodic residual refresh & mandatory fresh-SpMV true residual verification (`gtsv2` assumes no-pivot diagonal dominance) |
| **`wg.fft`** | `encodeFft1dC2C`, `encodeFft1d64Multi`, `encodeFft1dR2C`, `encodeFft1dC2R`, `encodeTranspose2d`, `encodeFft2dC2C`, `encodeFft1dDf64` | Power-of-two validated 1D/2D C2C, fused `R2C`/`C2R` (up to `4096`), 64-pt multi-FFT, and 14-digit `df64` 1D FFT |
| **`wg.rand`** | `encodePhiloxU32`, `encodePhiloxUniform`, `encodePhiloxUniformDf64`, `encodePhiloxNormal`, `encodePhiloxLogNormal`, `encodePhiloxPoisson`, `encodePhiloxExp`, `encodePhiloxGamma`, `encodeSobol32` | Bit-exact `Philox4x32-10`; `encodePhiloxExp` accepts `rate` or `lambda`; `encodePhiloxGamma` accepts `shape`/`alpha` and `scale` (`rate = 1/scale`) or `rate`; `encodeSobol32` supports 64D Joe–Kuo + Owen scrambling + `normal` |
| **`wg.tensor`** | `encodePermute`, `encodePermute2D`, `encodeElementwise`, `encodeReduceContig`, `encodeReduceStrided`, `encodeBatchedSgemm` | `encodePermute` accepts either `{ srcShape, perm }` or `{ dstShape, srcPermStrides }`; `encodeReduceContig`/`Strided` use `df64` Knuth TwoSum with consistent `beta != 0` accumulation for both `dst` and `dstDf64` |
| **`wg.dnn`** | `encodeIm2Col`, `encodeCol2Im`, `encodeConvBiasAct`, `encodeDepthwiseConv2d3x3`, `encodeSoftmax`, `encodeSoftmaxBackward`, `encodeLayerNorm`, `encodeRmsNorm`, `encodeBatchNorm2d`, `encodePool2d`, `encodeActivation`, `encodeSwiGLU`, `encodeFlashAttention` | Two-pass centered LayerNorm (cancellation-free); `encodeBatchNorm2d` supports packed `params` or split `{ mean, variance/invStd, gamma, beta }`; `encodeActivation` accepts `{ n, x, slope }` or `{ total, input, alpha }` and rejects unsupported SwiGLU backward; `encodeFlashAttention` supports `headDim ∈ {32, 64, 128}`, MHA/GQA/MQA (`numKvHeads`/`gqaRatio`), `causalAlign: "upper-left" \| "lower-right"`, and optional `lse` |
| **`wg.graph`** | `encodeBfsStep`, `encodeSsspStep`, `encodePageRankStep`, `encodePageRankSell32Step`, `encodeCcHook`, `encodeCcCompress`, `encodeTriangleJaccard` | Deadlock-free CSR & `SELL-32` graph analytics (weak-CAS retry BFS, IEEE-754 `atomicMin` SSSP, pull PageRank with optional `danglingMass` sink redistribution, Shiloach–Vishkin CC, exact sorted-CSR triangles & Jaccard) |
| **`wg.spatial`** | `encodeMorton3D`, `encodeReorderInitLeaves`, `encodeLbvhBuild`, `encodeLbvhRefitWaves`, `encodeLbvhKnn8`, `encodeLbvhRadiusCount`, `encodePointInPolygon`, `encodeHaversineKm` | Karras (2012) LBVH + race-free double-buffered refit (`waves` defaults to `min(nPts - 1, 64)`), exact `k=1..8` k-NN (`nQueries` defaults to `nPts`), radius count, PIP, and spherical great-circle distance (`R = 6,371.0088 km`, Vincenty `atan2`) |

---

## 3. Complete 69-Shader Catalog (`shaders/`)

Every shader below is validated on both Dawn/Tint and Rust `naga`, with zero cross-workgroup spin-waits.

### Core & `wgThrust` Parallel Primitives (`shaders/core/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `core/df64.wgsl` | *(library)* | Prepended to `df64` shaders; runtime-uniform `df_init(0.0, 1.0)` anti-reassociation guards + Dekker & FMA `twoProd` |
| `core/df64_canary.wgsl` | `main` | Empirically probes `fma()` single-rounding + Hilbert $H_6$/$H_8$/$H_{10}$ Cholesky |
| `core/stream_copy.wgsl` | `main` | Coalesced `vec4<f32>` copy kernel |
| `core/exclusive_scan_u32.wgsl` | `scan_local`, `add_offsets` | Deadlock-free multi-pass Reduce-Then-Scan over `vec4<u32>` |
| `core/radix_sort_u32.wgsl` | `radix_hist`, `radix_scatter` | Deadlock-free 4-bit LSD `(u32, u32)` KV sort |

### `wgBLAS` (`shaders/blas/` — 8 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `blas/level1_vec.wgsl` | `axpy_main`, `dot_df64_pass1` | Coalesced `vec4` AXPY & auto-Dekker `df64`-accumulated partial DOT |
| `blas/level2_gemv_ger.wgsl` | `gemv_n`, `gemv_t`, `ger`, `scal`, `nrm2_asum_pass1`, `iamax_pass1` | Arbitrary-shape Level-1/2 BLAS (`≤ 4 KB` SMEM, auto-Dekker `df64` NRM2/ASUM, deterministic IAMAX) |
| `blas/sgemm_v0_naive.wgsl` | `main` | Educational unoptimized baseline |
| `blas/sgemm_v2_tiled.wgsl` | `main` | `128×128×16` register-tiled + L2-swizzled `SGEMM NN` |
| `blas/sgemm_nt_tiled.wgsl` | `main` | Transposed-B `SGEMM NT` (`A * B^T`) |
| `blas/df64_gemm.wgsl` | `main` | `64×64` tiled `DF64-GEMM` (FMA & Dekker modes) |
| `blas/ssyrk_lower.wgsl` | `main` | Symmetric rank-$k$ lower-triangle update |
| `blas/strsm_rlt_diag.wgsl` | `main` | Blocked right lower-triangular diagonal panel solve (`nb <= 64`) |

### `wgSOLVER` (`shaders/solver/` — 14 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `solver/polar3x3_batched.wgsl` | `main` | Batched `3×3` Higham Newton Polar `F = R S` |
| `solver/potrf_batched_16.wgsl` | `main` | Out-of-place batched `16×16` Cholesky |
| `solver/syevj_batched_16.wgsl` | `main` | Brent–Luk parallel cyclic Jacobi batched `16×16` SymEigen |
| `solver/gesvdj_batched_16.wgsl` | `main` | One-sided Jacobi batched `16×16` SVD |
| `solver/potrf_diag_64.wgsl` | `main` | `64×64` diagonal Cholesky panel |
| `solver/getrf_panel_64.wgsl` | `main` | Coalesced `64`-col partial-pivoting LU panel |
| `solver/laswp_rows.wgsl` | `main` | Parallel row permutation apply (`P A`) |
| `solver/strsm_lln_unit_64.wgsl` | `main` | Unit lower-triangular panel solve |
| `solver/geqrf_panel_32.wgsl` | `main` | Compact-WY (`I - V T V^T`) `32`-col Householder QR panel |
| `solver/qr_apply_tw.wgsl` | `main` | Compact-WY trailing update helper |
| `solver/subspace_ops_32.wgsl` | `ts_gemm_nn_32`, `ts_gemm_tn_32`, `ts_gram_32`, `ts_lift_32`, `ts_transpose_32` | Tall-skinny `M×32` BLAS-3 subspace ops (`syevdx` & `gesvdr`) |
| `solver/ts_orth_qr_32.wgsl` | `main` | Twice-iterated DGKS reorthogonalized thin QR |
| `solver/syevj_32.wgsl` | `main` | Single-WG `32×32` Brent–Luk Jacobi SymEigen |
| `solver/gesvdj_32.wgsl` | `main` | Single-WG `32×32` One-Sided Jacobi SVD |

### `wgSPARSE` (`shaders/sparse/` — 11 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `sparse/spmv_csr.wgsl` | `spmv_csr_scalar`, `spmv_csr_vec8` | Scalar (short-row) & 8-lane vector CSR `SpMV` |
| `sparse/spmv_sell.wgsl` | `main` | Warp-coalesced `SELL-32 SpMV` |
| `sparse/spmm_csr.wgsl` | `main` | `CSR × Dense` `SpMM` |
| `sparse/gtsv_batched_64.wgsl` | `main` | SoA SMEM batched tridiagonal solver (`m <= 64`) |
| `sparse/pcg_ops.wgsl` | 10 fused PCG ops | Internal fused kernels for `df64`-dot Jacobi / `IC(0)` PCG |
| `sparse/bicgstab_ops.wgsl` | 10 fused BiCGSTAB ops | Internal fused kernels for `df64`-dot `BiCGSTAB` |
| `sparse/spsv_levelset.wgsl` | `spsv_lower`, `spsv_upper` | Deadlock-free topological DAG wave triangular solve |
| `sparse/ic0_levelset.wgsl` | `ic0_level_step`, `transpose_l_to_u` | Deadlock-free zero-fill Incomplete Cholesky `IC(0)` |
| `sparse/csrcolor_jp.wgsl` | `main` | Parallel Jones–Plassmann independent-set graph coloring |
| `sparse/spmv_bsr3x3.wgsl` | `main` | `3×3` Block-Sparse Row `SpMV` |
| `sparse/sddmm_csr.wgsl` | `main` | CSR-masked Sampled Dense-Dense MatMul (`K % 4 == 0`) |

### `wgFFT` (`shaders/fft/` — 4 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `fft/fft_1d_c2c.wgsl` | `fft_1d_smem`, `fft_1d_1024_r4`, `fft_1d_64_multi` | `<= 16 KB` SMEM 1D C2C (`64..2048`), Radix-4 `1024`, 16-FFT/WG `64`-pt kernel |
| `fft/fft_1d_r2c_c2r.wgsl` | `fft_r2c_1d`, `fft_c2r_1d` | Fused single-pass `R2C`/`C2R` (`128..4096`) |
| `fft/fft_2d_c2c.wgsl` | `transpose_c2c`, `transpose_twiddle_c2c` | Bank-conflict-free `32×33` complex transpose + Four-Step twiddle-transpose |
| `fft/fft_1d_df64.wgsl` | `main` | `df64` 1D C2C FFT (`64..1024`, FMA & Dekker) |

### `wgRAND` (`shaders/rand/` — 2 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `rand/philox4x32.wgsl` | `philox_u32`, `philox_uniform`, `philox_uniform_df64`, `philox_normal`, `philox_lognormal`, `philox_poisson`, `philox_gamma_exp` | Bit-exact `curand_Philox4x32_10` core & statistical samplers |
| `rand/sobol32_qmc.wgsl` | `main` | 64D Joe–Kuo `Sobol32` QMC with optional Laine–Karras Owen scrambling & Acklam inverse-normal |

### `wgTENSOR` (`shaders/tensor/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `tensor/tensor_permute.wgsl` | `main` | Arbitrary N-D (`<= 8D`) stride permutation |
| `tensor/tensor_permute_2d.wgsl` | `main` | Bank-conflict-free `32×33` SMEM batched 2D transpose |
| `tensor/tensor_elementwise.wgsl` | `main` | Up to 8D broadcast binary/trinary ops + fused activations |
| `tensor/tensor_reduce.wgsl` | `reduce_contig`, `reduce_strided_nd` | Arbitrary-axis reduction with `df64` Knuth TwoSum (consistent `dst` & `dst_df64` for `beta != 0`) |
| `tensor/batched_sgemm.wgsl` | `main` | `64×64×16` SMEM strided batched SGEMM (`transA`/`transB`, arbitrary shapes) |

### `wgDNN` (`shaders/dnn/` — 6 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `dnn/conv2d_im2col.wgsl` | `im2col_nchw`, `col2im_nchw`, `conv_bias_act_nchw`, `depthwise_conv2d_3x3` | Full NCHW Conv2D fwd/bwd + SMEM halo Depthwise `3×3` |
| `dnn/norm_softmax.wgsl` | `softmax_rows`, `softmax_backward`, `layernorm_rows`, `batchnorm2d_infer`, `batchnorm2d_infer_split` | Online safe Softmax/Bwd, 2-pass centered LayerNorm & RMSNorm, BatchNorm2D inference (packed & split) |
| `dnn/softmax_v4.wgsl` | `main` | Vectorized `vec4` online safe Softmax fast path (`cols % 4 == 0 && cols <= 1024`) |
| `dnn/pool2d.wgsl` | `main` | MaxPool2D (+ argmax) & AvgPool2D |
| `dnn/activation.wgsl` | `main` | ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh (fwd/bwd) & SwiGLU (fwd) |
| `dnn/flash_attention.wgsl` | `main`, `fa2_d32`, `fa2_d64`, `fa2_d128`, `fa2_d32_lse`, `fa2_d64_lse`, `fa2_d128_lse` | FlashAttention-2–style FP32 forward attention (`D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal, optional LSE, 8 KB SMEM) |

### `wgGRAPH` & `wgSPATIAL` (`shaders/graph/`, `shaders/spatial/` — 3 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `graph/graph_traverse.wgsl` | `bfs_level_step`, `sssp_relax_step`, `pagerank_pull_step`, `pagerank_sell32_step`, `cc_hook`, `cc_compress`, `triangle_jaccard_csr` | Weak-CAS retry BFS, IEEE-754 `atomicMin` SSSP, CSR & `SELL-32` PageRank, Shiloach–Vishkin CC, exact sorted-CSR triangles & Jaccard |
| `spatial/lbvh_knn.wgsl` | `morton_encode_3d`, `reorder_init_leaves`, `lbvh_build_karras`, `lbvh_refit_wave`, `lbvh_knn8_query`, `lbvh_radius_count` | Karras (2012) LBVH + race-free double-buffered refit + exact `k=1..8` k-NN & radius count |
| `spatial/geo_ops.wgsl` | `point_in_polygon`, `haversine_km` | 2D ray-casting PIP & WGS-84 Haversine geodesic distance |

### Interactive Demo Showcases (`shaders/demos/` — 11 files)
- `demos/svd_video_denoiser.wgsl` + `demos/svd_video_render.wgsl` — Live 60 FPS `10k × 16×16` SVD video denoiser
- `demos/fft_spectral_lab.wgsl` + `demos/fft_spectral_render.wgsl` — Live 60 FPS 2D `wgFFT` ocean & optical aperture lab
- `demos/hair_gtsv2.wgsl` + `demos/hair_render.wgsl` — Live 8,192-strand implicit 3D hair & fur
- `demos/fluid_sparse.wgsl` + `demos/fluid_render.wgsl` — Live incompressible 2D fluid solver
- `demos/softbody_corotational.wgsl` + `demos/softbody_render.wgsl` — Live corotational soft-body FEM
- `demos/orbital_fit_showcase.wgsl` — Live stiff orbital fit (`f32` vs. exact `df64`)
