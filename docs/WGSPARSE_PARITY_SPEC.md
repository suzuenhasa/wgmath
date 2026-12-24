# `wgSPARSE` — Complete NVIDIA `cuSPARSE` + Iterative Solvers Parity Specification for WebGPU

> **Reference Oracle Audited:** Official NVIDIA CUDA Toolkit header (`/usr/local/cuda/include/cusparse.h`, `327 KB`, `148` logical APIs) + CUDA 12/13 generic additions (`SELL` Sliced-ELLPACK, `SpSV_updateMatrix`, in-place solves).
> **Target Backends:** Pure WGSL running identically on **Browser WebGPU (TS/JS)** and **Native Rust `wgpu`** (NVIDIA, AMD, Intel, Apple Silicon Metal) — benchmarked head-to-head against real `libcusparse.so` on RTX 2070!

---

## 1. What Real NVIDIA `cuSPARSE` Actually Contains (and Our Bonus!)

Real `cuSPARSE` provides **sparse matrix formats**, **sparse linear algebra primitives** (`SpMV`, `SpMM`, `SpGEMM`, `SpSV`, `SpSM`, `SDDMM`), **incomplete factorization preconditioners** (`IC(0)`, `ILU(0)`), **tridiagonal solvers** (`gtsv2`, `gpsv`), **graph coloring** (`csrcolor`), and **format converters** — while leaving **iterative Krylov solvers** (`PCG`, `BiCGSTAB`, `GMRES`, `AMG`) to the user or external libraries (`AmgX`).

**`wgSPARSE` delivers BOTH:**
1. **True NVIDIA `cuSPARSE` Generic API Parity** (`SpVec`, `SpMat`, `DnVec`, `DnMat` descriptors + exact buffer-query / analysis / execute phases), **AND**
2. **Built-In GPU Krylov & Gaming/Physics Solvers** (`PCG`, `BiCGSTAB`, `GMRES`, `Red-Black / Colored Gauss-Seidel`, and `Geometric/Algebraic Multigrid`) directly wired on top of our kernels — zero glue code needed!

---

## 2. Sparse Matrix Formats Parity

| Format | `cuSPARSE` Descriptor | Best For | `wgSPARSE` Priority |
|---|---|---|---|
| **`CSR`** *(Compressed Sparse Row)* | `cusparseCreateCsr` | Universal standard (`rowPtr[m+1]`, `colInd[nnz]`, `val[nnz]`). Works for everything. | **Tier 1 (Required)** |
| **`CSC`** *(Compressed Sparse Column)* | `cusparseCreateCsc` | Transpose views & column-oriented algorithms (zero-copy view of `CSR` transpose!). | **Tier 1** |
| **`COO`** *(Coordinate List)* | `cusparseCreateCoo` | Easy assembly from meshes, particles, graphs (`row[nnz]`, `col[nnz]`, `val[nnz]`) → GPU convert/sort to `CSR`! | **Tier 1** |
| **`SELL-C-σ`** *(Sliced ELLPACK — CUDA 12/13!)* | `cusparseCreateSell` | **Peak GPU `SpMV` bandwidth (`1.5×–3×` faster than `CSR`!)** on structured/semi-structured PDE, fluid, cloth & FEA grids — 100% coalesced `vec4` memory loads! | **Tier 1 (Speed King!)** |
| **`BSR`** *(Block Sparse Row, `b×b` blocks)* | `cusparseCreateBsr` | **3D Physics & FEA!** Every 3D vertex has `3` DOFs (`3×3` blocks) or rigid body has `6` DOFs (`6×6` blocks) — `BSR` cuts index traffic by `9×–36×` and unlocks register-tiled `BsrMV`! | **Tier 2 (Huge for Gaming/FEA!)** |
| **`Blocked-ELL`** | `cusparseCreateBlockedEll` | Structured block-sparse ML / pruned neural nets & attention masks. | **Tier 3** |

*(Index types: `u32` standard; `indexBase` supports both 0-based C/WebGPU and 1-based Fortran/MATLAB.)*

---

## 3. Complete Function-by-Function Parity Matrix

### Tier 1 — Core `cuSPARSE` Generic API + Iterative Solvers (90% of Science & Gaming!)

| `wgSPARSE` API | NVIDIA `cuSPARSE` Equivalent | Math & Purpose | WGSL GPU Algorithm (Deadlock-Free & Portable!) | Gaming / Science Killer Use Cases |
|---|---|---|---|---|
| **`spvv` / `axpby` / `gather` / `scatter` / `rot`** | `cusparseSpVV`, `Axpby`, `Gather`, `Scatter`, `Rot` | **Sparse Level-1 vector ops:** `xᵀy`, `y = αx + βy`, indexed gather/scatter, Givens rotation. | Coalesced 1D compute shaders + subgroup/workgroup tree reduction (`f32` + `df64`). | Krylov solver inner steps, sparse gradient updates, particle/graph attribute gathers. |
| **`spmv` (`CSR` & `SELL` & `COO`)** | `cusparseSpMV` (`CSR_ALG1/2`, `SELL_ALG1`, `COO_ALG1`) | **Sparse Matrix × Vector:** `y = α op(A) x + β y`. | **3 specialized kernels auto-selected in `preprocess`:**<br>1. **CSR-Scalar / Subgroup-per-row** (uniform rows),<br>2. **CSR-Merge-Path Load-Balanced** (power-law graphs with giant hub rows — zero load imbalance!),<br>3. **`SELL-C-σ` Coalesced** (`C = 32`, sorted slice chunks — hits near-peak `448 GB/s`!). | Every iterative physics/FEA/fluid solver (`PCG`/`BiCGSTAB`), PageRank, graph diffusion, global illumination! |
| **`spmm` (`CSR` / `SELL` × Dense)** | `cusparseSpMM` | **Sparse Matrix × Dense Matrix:** `C = α op(A) op(B) + β C`. | Register-tiled along dense `N` columns (`vec4<f32>` vector loads of `B` rows reused across every nonzero of `A` — huge bandwidth savings!). | **Graph Neural Networks (GNNs)**, sparse transformers, multi-RHS physics solves, subspace iteration (`LOBPCG`)! |
| **`sddmm`** | `cusparseSDDMM` | **Sampled Dense-Dense MatMul:** `C_sparse = α (A·B) ⊙ spy(C) + β C_sparse` (computes dot products ONLY at sparse nonzero positions!). | 1 subgroup per nonzero `(i, j)` computing tiled `vec4` dot product of row `A[i,:]` and col `B[:,j]`. | **Sparse Attention** (block/local/windowed transformers in browser!), graph edge-feature scoring, collaborative filtering! |
| **`gtsv2` / `gtsv2StridedBatch`** | `cusparseSgtsv2`, `Sgtsv2_nopivot`, `Sgtsv2StridedBatch` | **Tridiagonal Linear Solver** (single & batched, `T x = b`). | **Parallel Cyclic Reduction (PCR) + Thomas hybrid** inside `var<workgroup>` (100% coalesced, `O(log N)` steps, zero spin-waits!). | **Gaming:** real-time **hair/rope/chain physics**, ADI fluid/heat diffusion, cubic spline interpolation, **1D/2D separable Gaussian blur**! |
| **Conversions (`coo2csr`, `csr2csc`, `csr2sell`, `dense2sparse`, `sparse2dense`, `csrsort`)** | `cusparseXcoo2csr`, `Csr2cscEx2`, `DenseToSparse`, `SparseToDense`, `Xcsrsort` | Convert & sort sparse layouts entirely on GPU without CPU roundtrips. | Built on portable GPU prefix-scan & radix sort (zero Metal/DX12 deadlocks!). | Dynamic mesh/contact graph assembly every frame on GPU! |
| **`pcg` & `bicgstab` *(Built-In Solvers!)* ** | *(Beyond cuSPARSE — `AmgX` equivalent!)* | **Preconditioned Conjugate Gradient (SPD)** & **BiCGSTAB (non-symmetric)** with Jacobi, Block-Jacobi, `IC(0)`/`ILU(0)`, or Matrix-Free callback! | **Fused Krylov kernels** (fuse `axpy + dot + norm` to cut global VRAM reads by `2×`!) + optional **`df64` dot-product accumulation** so CG never loses orthogonality on ill-conditioned grids! | **Gaming:** 3D fluid pressure Poisson solver, **implicit cloth & tetrahedral FEM**, real-time radiosity! **Science:** `nastran-gpu` FEA, PDEs! |

---

### Tier 2 — Triangular Solvers, Preconditioners & Parallel Graph Coloring (Full `cuSPARSE` Power!)

| `wgSPARSE` API | NVIDIA `cuSPARSE` Equivalent | Math & Purpose | **CRITICAL WebGPU Deadlock-Free Design!** | Gaming / Science Killer Use Cases |
|---|---|---|---|---|
| **`spsv` & `spsv_updateMatrix`** | `cusparseSpSV` (`_bufferSize`, `_analysis`, `_solve`, `_updateMatrix`) | **Sparse Triangular Solve:** `L y = α x` or `U x = α y` (single RHS). | **WARNING:** NVIDIA `cuSPARSE` uses spin-waiting atomic dependency counters between workgroups — **that DEADLOCKS on WebGPU/Apple Metal!**<br>**Our Portable Solution:** `spsv_analysis()` builds **explicit Topological Level Sets** (`levelPtr[]`, `levelRows[]`) on GPU/CPU once → `spsv_solve()` dispatches level-by-level (with fused multi-level workgroups for deep thin tails)! **100% deadlock-free on NVIDIA, AMD, Intel, AND Mac!** | Core engine for **IC(0) / ILU(0) preconditioned `PCG`/`BiCGSTAB`**, direct sparse triangular solves! |
| **`spsm`** | `cusparseSpSM` (`_analysis`, `_solve`) | **Sparse Triangular Solve with Multiple RHS:** `L Y = α X`. | Same deadlock-free level-set schedule, vectorized across `vec4<f32>` RHS columns! | Multi-RHS preconditioning & blocked sparse solves. |
| **`csric0` & `csrilu0`** | `cusparseScsric02` + `Scsrilu02` (`_analysis`, `_solve`, `_zeroPivot`, `_numericBoost`) | **Incomplete Cholesky `IC(0)`** & **Incomplete LU `ILU(0)`** zero-fill preconditioners (plus `numericBoost` diagonal shift for stability!). | **Level-Set Scheduled IC(0)/ILU(0)** (exact same level-set analysis graph as `spsv`!) — cuts `PCG`/`BiCGSTAB` iteration counts by **`5×–15×`** on stiff cloth, fluids & FEA! | Turning a 400-iteration Jacobi PCG solve into a **25-iteration real-time solve**! |
| **`csrcolor`** | `cusparseScsrcolor` | **Parallel GPU Graph Coloring** (assigns colors so no two adjacent rows/constraints share a color!). | **Jones–Plassmann / Luby parallel hash-priority coloring** in pure WGSL (`O(log V)` passes, zero CPU sync!). | **MASSIVE FOR GAMING:** Parallel Gauss-Seidel **XPBD / AVBD cloth, hair & rigid-body constraint coloring**, parallel Red-Black/multi-color SOR smoothers! |
| **`bsrmv` / `bsrmm` / `bsric0` / `bsrilu0` / `bsrsv`** | `cusparseSbsrmv`, `Sbsrmm`, `Sbsric02`, `Sbsrilu02`, `Sbsrsv2` | **Block-Sparse (`3×3`, `4×4`, `6×6`)** matrix ops & preconditioners. | Register-tiled small-block matvec (`mat3x3<f32>` native WGSL ops!) — `2×–4×` faster than scalar `CSR` for 3D vector PDEs & elasticity! | **3D Soft-Body FEM**, structural mechanics (`nastran`), cloth bending/stretching Hessians! |

---

### Tier 3 — Full Advanced Parity (`SpGEMM`, Multigrid & Pruning)

| `wgSPARSE` API | NVIDIA `cuSPARSE` Equivalent | Math & Purpose | WGSL GPU Algorithm |
|---|---|---|---|
| **`spgemm` & `spgemmReuse`** | `cusparseSpGEMM` + `SpGEMMreuse` (`workEstimation`, `compute`, `copy`) | **Sparse × Sparse Matrix Multiply (`C = A · B`)** — symbolic row-NNZ count + numeric hash accumulation + fast numeric reuse when sparsity pattern is fixed! | 2-phase **Workgroup Shared-Memory Hash Table** (binned by row FLOP count: small rows in SMEM hash, large rows in global hash) — zero dynamic allocation! **Unlocks Algebraic Multigrid (`R A P` Galerkin coarsening!)** & graph triangle/2-hop queries! |
| **`csrgeam`** | `cusparseScsrgeam2` | **Sparse Matrix Addition:** `C = α A + β B`. | Sorted two-pointer row merge in parallel (count NNZ → prefix scan → fill). |
| **`gpsvInterleavedBatch`** | `cusparseSgpsvInterleavedBatch` | **Batched Pentadiagonal Solver** (`5`-diagonal systems). | Interleaved-memory Thomas/PCR (100% coalesced across batch!). Used for **4th-order biharmonic cloth bending & spline curves**! |
| **`prune`** | `cusparseSpruneCsr2csr` / `ByPercentage` | Threshold-prune tiny nonzeros (`|a_ij| < tol`) to shrink sparse matrices. | Predicate → prefix scan → stream compaction. |
| **`amg` *(Bonus Solver!)* ** | *(Beyond cuSPARSE — `AmgX`!)* | **Geometric & Algebraic Multigrid (`V-cycle`)** preconditioner built straight from our `spgemm` + `spmv` + `csrcolor` smoother! | `O(N)` mesh-independent convergence for giant 3D fluid & elasticity meshes! |

---

## 4. Exact Parity Acceptance Tests (Must Pass Before Checking Any Box!)

Every kernel is tested on **5 diverse real matrix classes** (1. 2D/3D 5-pt/7-pt Poisson grids, 2. Stiff 3D elasticity/cloth FEM meshes, 3. Power-law social/web graphs with extreme hub rows, 4. Random uniform sparse matrices, 5. Empty/1-NNZ/diagonal corner cases) against **BOTH** FP64 CPU reference **AND** real **`libcusparse.so`** on RTX 2070:

| Routine Family | Required Accuracy (`f32`) | Required Accuracy (`df64`) | Performance Target vs `libcusparse.so` (RTX 2070) |
|---|---|---|---|
| **`SpMV` (`CSR` / `SELL`)** | `rel_L2 < 1e-6` | `< 1e-13` | `CSR`: ≥ `65–80%` of `cuSPARSE`; `SELL-C-σ`: ≥ `75–90%` of `448 GB/s` peak! |
| **`SpMM` & `SDDMM`** | `rel_L2 < 1e-6` | `< 1e-13` | ≥ `60–80%` of `libcusparse.so` |
| **`SpSV` / `SpSM` / `IC(0)` / `ILU(0)`** | `‖L y − x‖ / ‖x‖ < 1e-6` (`< 1e-5` ill-cond) | `< 1e-13` | Zero deadlocks on DX12/Vulkan/Metal; ≥ `50–70%` of `cuSPARSE` level-set speed |
| **`gtsv2` (Tridiagonal)** | `‖T x − b‖ / ‖b‖ < 1e-6` | `< 1e-13` | ≥ `70%` of `libcusparse.so` (`< 0.2 ms` for `100k` hair strands!) |
| **`csrcolor`** | **0 conflicting edges** (`color[u] ≠ color[v]` for all edges!) | — | Competitive chromatic count (`≤ Δ + 1`, typically ~4–8 colors on 3D meshes!) |
| **`PCG` / `BiCGSTAB` (with `IC(0)`/`ILU(0)`)** | Relative residual `‖Ax − b‖ / ‖b‖ < 1e-6` (`f32`) / `< 1e-12` (`df64`) | `< 1e-12` | **50×–300× faster than CPU WASM** on 3D Poisson & cloth/FEM grids! |
