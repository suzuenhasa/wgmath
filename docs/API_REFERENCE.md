# `wgnum` API & Shader Reference

Complete lookup reference for the **Browser/Bun JS/TS SDK (`sdk/`)**, **Native Rust `wgpu` crate (`rust/`)**, and all **78 pure-WGSL shaders (`shaders/`)** spanning all 10 CUDA-equivalent pillars.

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
| `listAllShaders()` / `SHADER_MANIFEST` | `core`, `blas`, `solver`, `sparse`, `fft`, `rand`, `tensor`, `dnn`, `graph`, `spatial`, `demos` | Canonical registry of all 78 `.wgsl` shader files & entry points |

---

## 2. Browser / Bun Runtime (`sdk/index.js`)

### Device Setup & Runtime Creation
- **`requestOptimalDevice({ powerPreference = "high-performance" })`**
  Requests a `GPUAdapter` & `GPUDevice` with maximum adapter limits and enables optional features (`timestamp-query`, `shader-f16`, `subgroups`, `float32-filterable`) when available.
- **`createWgNum(device, { shaderBaseUrl, loadShaderText, useFma })`**
  Creates a pipeline-cached `wgnum` runtime.
  - `wg.getSource(relPath)` / `wg.getModule(group, name)` / `wg.getPipeline(group, name, entryPoint)`
  - **`wg.detectDf64Capabilities()`**: Runs `core/df64_canary.wgsl` once per device (cached) and returns `{ hasFusedFma, hasGuardedTwoSum, dekkerFallbackSafe, source }`. Automatically selects Dekker splitting on unfused-FMA backends (e.g. SwiftShader) whenever `useFma` is omitted.

### High-Level Compute Encoders & Turnkey Orchestrators (160+ methods across 10 namespaces)
Every encoder writes its uniform buffer(s), encodes compute passes onto your `GPUCommandEncoder`, and returns a handle with `.destroy()` to release created uniform/scratch buffers after queue submission. High-level `solve*` / `run*` / `spgemmCsr` / `queryRadiusLists` methods orchestrate multi-pass GPU workflows end-to-end.

| Namespace | Methods | Key Parameters & Notes |
|---|---|---|
| **`wg.core`** | `encodeStreamCopy`, `encodeScanLocal`, `encodeScanAddOffsets`, `encodeExclusiveScan`, `encodeInclusiveScan`, `encodeReducePass1`, `encodeRadixHist`, `encodeRadixScatter`, `encodeRadixSortKV`, `encodeRadixSortF32KV`, `encodeRadixSortI32KV`, `encodeCompactF32`, `encodeCompactIndices`, `encodeUniqueU32`, `encodeReduceByKey`, `encodeGatherF32`, `encodeScatterF32` | Full `wgThrust` parity: arbitrary-`n` exclusive & inclusive prefix scan, `df64` reductions (`sum`/`min`/`max`/`prod`/`sumSq`), `u32`/`f32`/`i32` KV radix sort, stream compaction, `unique`, `reduce_by_key`, `gather`, `scatter` |
| **`wg.blas`** | `encodeSgemm`, `encodeSgemmNT`, `encodeDf64Gemm`, `encodeGemv` (`N`/`T`), `encodeGer`, `encodeSymv`, `encodeTrmv`, `encodeTrsv`, `encodeTrsm` (all 8 modes!), `encodeSymm`, `encodeTrmm`, `encodeCgemm`, `encodeAxpy`, `encodeScal`, `encodeSwap`, `encodeRot`, `encodeDotDf64Pass1`, `encodeNrm2Pass1`, `encodeAsumPass1`, `encodeIamaxPass1`, `encodeIaminPass1`, `encodeSyrkLower`, `encodeTrsmRltDiag` | Complete Level-1, Level-2, Level-3, and Complex FP32 (`CGEMM`) coverage; 100% baseline `16 KiB` safe (with automatic `32`-col panel routing on `16 KiB` devices) and auto-Dekker `df64` fallback |
| **`wg.solver`** | `encodePolar3x3Batched`, `encodePotrfBatched16`, `encodeSyevjBatched16`, `encodeGesvdjBatched16`, `encodeSyevj32`, `encodeGesvdj32`, `encodeLdlt32`, `encodeLdltSolve32`, `encodeRefineResidualDf64`, `encodeBlockedPotrf`, `encodeBlockedGetrf`, `encodeBlockedGeqrf`, `solveCholesky`, `solveLu`, `encodeSvdRectThin`, `solveSyevTopK`, `solveSvdLowRank`, plus all low-level panel & subspace encoders | Full dense, batched, symmetric indefinite (`LDLᵀ` Bunch–Kaufman `1×1`/`2×2`), thin rectangular SVD, and turnkey factor-and-solve APIs with optional `df64` iterative refinement; automatic `16 KiB` device fallback |
| **`wg.sparse`** | `encodeSpmvCsr`, `encodeSpmvSell`, `encodeSpmvBsr3x3`, `encodeSpmmCsr`, `encodeSddmmCsr`, `spgemmCsr`, `encodeCooToCsrPtr`, `encodeGtsvBatched64` (optional `info`), `encodeCsrColorStep`, `encodeSpsvLevelStep`, `encodeSpsmLevelStep`, `encodeIc0LevelStep`, `encodeIlu0LevelStep`, `encodeTransposeLToU`, `solvePcgJacobi`, `solvePcgIc0`, `solveBiCGSTAB` | Complete sparse BLAS (`SpMV`/`SpMM`/`SDDMM`/`SpGEMM`/`SpSV`/`SpSM`), `IC(0)` & non-symmetric `ILU(0)`, zero-pivot-checked `gtsv2`, and turnkey SPD (`Jacobi-PCG`, `IC(0)-PCG`) + non-symmetric (`BiCGSTAB`) iterative solvers with fresh-SpMV true residual verification |
| **`wg.fft`** | `encodeFft1dC2C`, `encodeFft1d64Multi`, `encodeFft1dFourStep`, `encodeFft1dArbitrary` (Bluestein!), `encodeFft1dR2C`, `encodeFft1dC2R`, `encodeTranspose2d`, `encodeFft2dC2C`, `encodeFft2dR2C`, `encodeFft2dC2R`, `encodeFft3dC2C`, `encodeFft1dDf64`, `createPlan` | Power-of-two (`64..4M`), arbitrary-length Bluestein Chirp-Z (any `n ≥ 2`), 1D/2D `R2C`/`C2R`, 2D & 3D C2C, reusable cuFFT-style plans, and 14-digit `df64` 1D FFT — all with 24-bit Cody–Waite trig |
| **`wg.rand`** | `encodePhiloxU32`, `encodePhiloxUniform`, `encodePhiloxUniformDf64`, `encodePhiloxNormal`, `encodePhiloxLogNormal`, `encodePhiloxPoisson`, `encodePhiloxExp`, `encodePhiloxGamma`, `encodePhiloxBernoulli`, `encodePhiloxBinomial`, `encodePhiloxCategorical`, `encodeSobol32` | Bit-exact `Philox4x32-10` continuous + discrete samplers + 64D Joe–Kuo Owen-scrambled `Sobol32` QMC |
| **`wg.tensor`** | `encodePermute`, `encodePermute2D`, `encodeElementwise`, `encodeReduceContig`, `encodeReduceStrided`, `encodeBatchedSgemm`, `encodeEinsum` | General N-D tensor ops + 1-call turnkey TTGT `encodeEinsum` supporting arbitrary binary Einstein summations (with automatic temp buffer management and `alpha`/`beta`) |
| **`wg.dnn`** | `encodeConv2d`, `encodeIm2Col`, `encodeCol2Im`, `encodeConvBiasAct`, `encodeDepthwiseConv2d3x3`, `encodeSoftmax`, `encodeSoftmaxBackward`, `encodeLayerNorm`, `encodeLayerNormBackward`, `encodeRmsNorm`, `encodeRmsNormBackward`, `encodeBatchNorm2d`, `encodeBatchNorm2dBackward`, `encodePool2d`, `encodePool2dBackward`, `encodeActivation`, `encodeSwiGLU`, `encodeSwiGLUBackward`, `encodeDropout`, `encodeFlashAttention`, `encodeFlashAttentionBackward` | Complete forward AND training backward suite: turnkey `encodeConv2d`, LayerNorm/RMSNorm/BatchNorm2D/Pool2D/SwiGLU backward, stateless Philox `Dropout`, and O(N)-VRAM race-free FlashAttention-2 forward + backward (`dQ, dK, dV`, `D ∈ {32, 64, 128}`, GQA/MQA, causal `0/1/2`) |
| **`wg.graph`** | `runBfs`, `runSssp`, `runPageRank`, `runConnectedComponents`, `encodeCsrTranspose`, `encodeLpaStep`, `encodeKcoreStep`, `encodeKatzStep`, plus all low-level step encoders | Turnkey graph orchestrators (including zero-sync GPU dangling-sink PageRank), GPU CSR transpose, community detection (`LPA`), parallel `k`-Core, Katz centrality, exact triangles & Jaccard |
| **`wg.spatial`** | `buildLbvh`, `queryRadiusLists`, `encodeLbvhKnn8`, `encodeLbvhKnn32`, `encodeKnnNd`, `encodePointInPolygon`, `encodePointInMultiPolygon`, `encodeHaversineKm`, `encodeWgs84VincentyKm`, plus low-level LBVH encoders | 1-call Karras LBVH builder, exact `k=1..32` 3D k-NN, CSR fixed-radius neighbor lists, exact `D=1..128` high-D k-NN, multi-polygon-with-holes PIP, spherical Haversine & true ellipsoidal WGS-84 Vincenty geodesic distance |

---

## 3. Complete 78-Shader Catalog (`shaders/`)

Every shader below is validated on both Dawn/Tint and Rust `naga`, with zero cross-workgroup spin-waits.

### Core & `wgThrust` Parallel Primitives (`shaders/core/` — 6 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `core/df64.wgsl` | *(library)* | Prepended to `df64` shaders; runtime-uniform `df_init(0.0, 1.0)` anti-reassociation guards + Dekker & FMA `twoProd` |
| `core/df64_canary.wgsl` | `main` | Empirically probes `fma()` single-rounding + Hilbert $H_6$/$H_8$/$H_{10}$ Cholesky |
| `core/stream_copy.wgsl` | `main` | Coalesced `vec4<f32>` copy kernel |
| `core/exclusive_scan_u32.wgsl` | `scan_local`, `add_offsets` | Deadlock-free multi-pass Reduce-Then-Scan over `vec4<u32>` |
| `core/radix_sort_u32.wgsl` | `radix_hist`, `radix_scatter` | Deadlock-free 4-bit LSD `(u32, u32)` KV sort |
| `core/thrust_ops.wgsl` | `reduce_f32_pass1`, `scan_inclusive_fix`, `radix_f32_encode`, `radix_f32_decode`, `radix_i32_flip`, `compact_scatter_f32`, `compact_scatter_u32`, `gather_f32`, `scatter_f32`, `unique_mark_u32`, `reduce_by_key_seg` | Complete `wgThrust` reductions (`df64`), float/int radix sort codecs, stream compaction, unique, reduce-by-key, gather/scatter |

### `wgBLAS` (`shaders/blas/` — 9 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `blas/level1_vec.wgsl` | `axpy_main`, `dot_df64_pass1` | Coalesced `vec4` AXPY & auto-Dekker `df64`-accumulated partial DOT |
| `blas/level2_gemv_ger.wgsl` | `gemv_n`, `gemv_t`, `ger`, `scal`, `nrm2_asum_pass1`, `iamax_pass1` | Arbitrary-shape Level-1/2 BLAS (`≤ 4 KB` SMEM, auto-Dekker `df64` NRM2/ASUM, deterministic IAMAX) |
| `blas/blas_extended.wgsl` | `swap_f32`, `rot_f32`, `iamin_pass1`, `symv_lower`, `trmv_general`, `trsv_general`, `trsm_general`, `symm_lower`, `trmm_general`, `cgemm_general` | Full L1/L2/L3 completion: `SWAP`, `ROT`, `IAMIN`, `SYMV`, `TRMV`, `TRSV`, all-8-mode `STRSM`, `SYMM`, `TRMM`, and tiled Complex FP32 `CGEMM` (`≤ 4 KB` SMEM) |
| `blas/sgemm_v0_naive.wgsl` | `main` | Educational unoptimized baseline |
| `blas/sgemm_v2_tiled.wgsl` | `main` | `128×128×16` register-tiled + L2-swizzled `SGEMM NN` |
| `blas/sgemm_nt_tiled.wgsl` | `main` | Transposed-B `SGEMM NT` (`A * B^T`) |
| `blas/df64_gemm.wgsl` | `main` | `64×64` tiled `DF64-GEMM` (FMA & Dekker modes) |
| `blas/ssyrk_lower.wgsl` | `main` | Symmetric rank-$k$ lower-triangle update |
| `blas/strsm_rlt_diag.wgsl` | `main` | Blocked right lower-triangular diagonal panel solve (`nb <= 64`) |

### `wgSOLVER` (`shaders/solver/` — 15 files)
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
| `solver/solver_extended.wgsl` | `sytrf_ldlt_32`, `ldlt_solve_32`, `refine_residual_df64`, `gesvdj_batched_16_16k`, `potrf_diag_32`, `strsm_rlt_diag_32`, `strsm_lln_unit_32` | Bunch–Kaufman symmetric indefinite `LDLᵀ`, `df64` iterative refinement residual, and `≤ 10 KiB` baseline-16KiB solver panel fallbacks |

### `wgSPARSE` (`shaders/sparse/` — 12 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `sparse/spmv_csr.wgsl` | `spmv_csr_scalar`, `spmv_csr_vec8` | Scalar (short-row) & 8-lane vector CSR `SpMV` |
| `sparse/spmv_sell.wgsl` | `main` | Warp-coalesced `SELL-32 SpMV` |
| `sparse/spmm_csr.wgsl` | `main` | `CSR × Dense` `SpMM` |
| `sparse/gtsv_batched_64.wgsl` | `main`, `gtsv_batched_64_checked` | SoA SMEM batched tridiagonal solver (`m <= 64`) + optional per-system zero-pivot status `info` |
| `sparse/pcg_ops.wgsl` | 10 fused PCG ops | Internal fused kernels for `df64`-dot Jacobi / `IC(0)` PCG |
| `sparse/bicgstab_ops.wgsl` | 10 fused BiCGSTAB ops | Internal fused kernels for `df64`-dot `BiCGSTAB` |
| `sparse/spsv_levelset.wgsl` | `spsv_lower`, `spsv_upper` | Deadlock-free topological DAG wave triangular solve |
| `sparse/ic0_levelset.wgsl` | `ic0_level_step`, `transpose_l_to_u` | Deadlock-free zero-fill Incomplete Cholesky `IC(0)` |
| `sparse/csrcolor_jp.wgsl` | `main` | Parallel Jones–Plassmann independent-set graph coloring |
| `sparse/spmv_bsr3x3.wgsl` | `main` | `3×3` Block-Sparse Row `SpMV` |
| `sparse/sddmm_csr.wgsl` | `main` | CSR-masked Sampled Dense-Dense MatMul (`K % 4 == 0`) |
| `sparse/sparse_extended.wgsl` | `ilu0_level_step`, `spsm_lower`, `spsm_upper`, `spgemm_count`, `spgemm_fill`, `coo_to_csr_ptr` | Non-symmetric level-set `ILU(0)`, multi-RHS `SpSM`, 2-phase `CSR × CSR` `SpGEMM`, and sorted `COO → CSR` |

### `wgFFT` (`shaders/fft/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `fft/fft_1d_c2c.wgsl` | `fft_1d_smem`, `fft_1d_1024_r4`, `fft_1d_64_multi` | `<= 16 KB` SMEM 1D C2C (`64..2048`), Radix-4 `1024`, 16-FFT/WG `64`-pt kernel |
| `fft/fft_1d_r2c_c2r.wgsl` | `fft_r2c_1d`, `fft_c2r_1d` | Fused single-pass `R2C`/`C2R` (`128..4096`) |
| `fft/fft_2d_c2c.wgsl` | `transpose_c2c`, `transpose_twiddle_c2c` | Bank-conflict-free `32×33` complex transpose + Four-Step twiddle-transpose |
| `fft/fft_1d_df64.wgsl` | `main` | `df64` 1D C2C FFT (`64..1024`, FMA & Dekker) |
| `fft/fft_bluestein.wgsl` | `bluestein_prep_a`, `bluestein_prep_b`, `bluestein_cmul`, `bluestein_post` | Arbitrary-length Bluestein Chirp-Z FFT for any `N ≥ 2` (24-bit Cody–Waite trig) |

### `wgRAND` (`shaders/rand/` — 3 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `rand/philox4x32.wgsl` | `philox_u32`, `philox_uniform`, `philox_uniform_df64`, `philox_normal`, `philox_lognormal`, `philox_poisson`, `philox_gamma_exp` | Bit-exact `curand_Philox4x32_10` core & statistical samplers |
| `rand/sobol32_qmc.wgsl` | `main` | 64D Joe–Kuo `Sobol32` QMC with optional Laine–Karras Owen scrambling & Acklam inverse-normal |
| `rand/rand_extended.wgsl` | `philox_bernoulli`, `philox_binomial`, `philox_categorical` | Bit-exact Philox discrete Bernoulli, Binomial, and `O(log K)` Categorical samplers |

### `wgTENSOR` (`shaders/tensor/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `tensor/tensor_permute.wgsl` | `main` | Arbitrary N-D (`<= 8D`) stride permutation |
| `tensor/tensor_permute_2d.wgsl` | `main` | Bank-conflict-free `32×33` SMEM batched 2D transpose |
| `tensor/tensor_elementwise.wgsl` | `main` | Up to 8D broadcast binary/trinary ops + fused activations |
| `tensor/tensor_reduce.wgsl` | `reduce_contig`, `reduce_strided_nd` | Arbitrary-axis reduction with `df64` Knuth TwoSum (consistent `dst` & `dst_df64` for `beta != 0`) |
| `tensor/batched_sgemm.wgsl` | `main` | `64×64×16` SMEM strided batched SGEMM (`transA`/`transB`, arbitrary shapes) |

### `wgDNN` (`shaders/dnn/` — 7 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `dnn/conv2d_im2col.wgsl` | `im2col_nchw`, `col2im_nchw`, `conv_bias_act_nchw`, `depthwise_conv2d_3x3` | Full NCHW Conv2D fwd/bwd + SMEM halo Depthwise `3×3` |
| `dnn/norm_softmax.wgsl` | `softmax_rows`, `softmax_backward`, `layernorm_rows`, `batchnorm2d_infer`, `batchnorm2d_infer_split` | Online safe Softmax/Bwd, 2-pass centered LayerNorm & RMSNorm, BatchNorm2D inference (packed & split) |
| `dnn/softmax_v4.wgsl` | `main` | Vectorized `vec4` online safe Softmax fast path (`cols % 4 == 0 && cols <= 1024`) |
| `dnn/pool2d.wgsl` | `main` | MaxPool2D (+ argmax) & AvgPool2D |
| `dnn/activation.wgsl` | `main` | ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh (fwd/bwd) & SwiGLU (fwd) |
| `dnn/flash_attention.wgsl` | `main`, `fa2_d32`, `fa2_d64`, `fa2_d128`, `fa2_d32_lse`, `fa2_d64_lse`, `fa2_d128_lse` | FlashAttention-2–style FP32 forward attention (`D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal, optional LSE, 8 KB SMEM) |
| `dnn/dnn_training.wgsl` | `layernorm_backward_dx`, `layernorm_backward_dgb`, `swiglu_backward`, `pool2d_backward`, `batchnorm2d_backward_dgb`, `batchnorm2d_backward_dx`, `dropout_fwd_bwd`, `fa2_bwd_dq`, `fa2_bwd_dkv` | Complete backward & training suite + race-free O(N)-VRAM FlashAttention-2 backward (`D ∈ {32, 64, 128}`, GQA, causal `0/1/2`, `9.3 KB` SMEM) |

### `wgGRAPH` & `wgSPATIAL` (`shaders/graph/`, `shaders/spatial/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `graph/graph_traverse.wgsl` | `bfs_level_step`, `sssp_relax_step`, `pagerank_pull_step`, `pagerank_sell32_step`, `cc_hook`, `cc_compress`, `triangle_jaccard_csr` | Weak-CAS retry BFS, IEEE-754 `atomicMin` SSSP, CSR & `SELL-32` PageRank, Shiloach–Vishkin CC, exact sorted-CSR triangles & Jaccard |
| `graph/graph_extended.wgsl` | `pagerank_dangling_sum`, `pagerank_dangling_finalize`, `pagerank_pull_dangling`, `lpa_step`, `kcore_peel_step`, `katz_step`, `csr_transpose_count`, `csr_transpose_fill` | Zero-sync GPU dangling-sink PageRank, Label Propagation (`LPA`), parallel `k`-Core, Katz centrality, and GPU CSR transpose |
| `spatial/lbvh_knn.wgsl` | `morton_encode_3d`, `reorder_init_leaves`, `lbvh_build_karras`, `lbvh_refit_wave`, `lbvh_knn8_query`, `lbvh_radius_count` | Karras (2012) LBVH + race-free double-buffered refit + exact `k=1..8` k-NN & radius count |
| `spatial/geo_ops.wgsl` | `point_in_polygon`, `haversine_km` | 2D ray-casting PIP & spherical Vincenty `atan2` great-circle distance |
| `spatial/spatial_extended.wgsl` | `lbvh_radius_fill`, `lbvh_knn32_query`, `knn_nd_exact`, `point_in_multipolygon`, `wgs84_vincenty_km` | Fixed-radius CSR neighbor lists, exact `k=1..32` LBVH k-NN, exact `D=1..128` high-D k-NN, multi-polygon-with-holes PIP, and ellipsoidal WGS-84 Vincenty geodesic distance |

### Interactive Demo Showcases (`shaders/demos/` — 11 files)
- `demos/svd_video_denoiser.wgsl` + `demos/svd_video_render.wgsl` — Live 60 FPS `10k × 16×16` SVD video denoiser
- `demos/fft_spectral_lab.wgsl` + `demos/fft_spectral_render.wgsl` — Live 60 FPS 2D `wgFFT` ocean & optical aperture lab
- `demos/hair_gtsv2.wgsl` + `demos/hair_render.wgsl` — Live 8,192-strand implicit 3D hair & fur
- `demos/fluid_sparse.wgsl` + `demos/fluid_render.wgsl` — Live incompressible 2D fluid solver
- `demos/softbody_corotational.wgsl` + `demos/softbody_render.wgsl` — Live corotational soft-body FEM
- `demos/orbital_fit_showcase.wgsl` — Live stiff orbital fit (`f32` vs. exact `df64`)
