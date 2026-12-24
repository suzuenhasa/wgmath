# `wgSOLVER` — Complete NVIDIA `cuSOLVER` / LAPACK Parity Specification for WebGPU

> **Reference Oracle Audited:** Official NVIDIA CUDA Toolkit headers (`/usr/local/cuda/include/cusolverDn.h`, `cusolverSp.h`) + CUDA 12/13 generic `cusolverDnX*` & `cuDSS` updates.
> **Target Backends:** Pure WGSL running identically on **Browser WebGPU (TS/JS)** and **Native Rust `wgpu`** (NVIDIA, AMD, Intel, Apple Silicon Metal) — benchmarked head-to-head against real `libcusolver.so` on RTX 2070!

---

## 1. What Real NVIDIA `cuSOLVER` Actually Contains

NVIDIA `cuSOLVER` splits into 4 sub-libraries (note: as of CUDA 12/13, NVIDIA deprecated `cuSolverSp` in favor of **`cuDSS`** for direct sparse factorization):

| NVIDIA Component | What It Does | `wgSOLVER` Parity Strategy |
|---|---|---|
| **`cusolverDn` & `cusolverDnX`** *(Dense & Batched — Core!)* | `64` logical routines across Cholesky, LU, QR, Symmetric/Hermitian Eigen, SVD, Generalized Eigen, Indefinite `LDLᵀ`, Mixed-Precision Iterative Refinement, and Batched small-matrix solvers. | **Full Tier 1 → Tier 2 Parity** in pure WGSL (`f32` + **`df64`** 14-digit double-float + `c64` complex!). |
| **`cusolverSp` → `cuDSS`** *(Direct Sparse)* | Reordering (`AMD`/`RCM`/`METIS`), symbolic + numeric sparse Cholesky/LU/QR. | Handled via **`wgSPARSE`** (iterative `PCG`/`BiCGSTAB` + `IC(0)`/`ILU(0)` + `SpSV` + `AMG`) first; lightweight host-symbolic / GPU-numeric sparse Cholesky/QR in Tier 3. |
| **`cusolverRf`** *(Fast Refactorization)* | Re-factorize sparse LU with identical sparsity pattern (circuit sims, nonlinear FEA). | Covered via `wgSPARSE` `SpSV_updateMatrix` + `ILU(0)` numeric re-factorization. |
| **`cusolverMg`** *(Multi-GPU)* | Distributed multi-GPU dense solvers. | Out of scope for single-device WebGPU v1. |

---

## 2. Exact API Architecture & Semantics Parity

To achieve **true drop-in conceptual parity** with modern CUDA 12/13 `cusolverDnX*`, `wgSOLVER` adopts the exact same clean **3-stage execution model**:

1. **Workspace Query (`*_bufferSize`)** — Returns exact byte sizes for device scratchpad (`deviceWorkspaceBytes`) and optional host scratchpad, allowing **zero per-frame allocations** inside real-time 120 FPS game loops!
2. **Factor / Solve Execution (`potrf`, `getrf`, `geqrf`, `syevj`, `gesvdj`, ...)** — Encodes pure WebGPU compute passes onto a caller-owned `GPUCommandEncoder` (zero forced CPU sync / zero pipeline stall!).
3. **Diagnostic `devInfo` Buffer** — Exact LAPACK/cuSOLVER convention written on GPU (`0` = success, `k > 0` = matrix not SPD at leading minor `k` / singular pivot at `U(k,k) = 0` / Jacobi did not converge).

### Data Types & Layout Parity
| Type | `cuSOLVER` Equivalent | `wgSOLVER` Support | Notes |
|---|---|---|---|
| **`f32`** | `S` (`CUDA_R_32F`) | **Tier 1 (Default)** | Native WebGPU speed everywhere. |
| **`df64`** | `D` (`CUDA_R_64F` replacement!) | **Tier 1 (Signature Feature!)** | `vec2<f32>` Dekker/Knuth hi-lo arithmetic (~48-bit mantissa ≈ **14.4 decimal digits**) with **0 `f64` hardware ops** — prevents ill-conditioned solves from blowing up in browsers! |
| **`c64`** | `C` (`CUDA_C_32F`, `vec2<f32>`) | **Tier 2** | Hermitian eigen (`heevd`/`heevj`), complex Cholesky/LU/SVD (quantum, radar, RF/acoustics). |
| **Layout** | Column-major (`lda`) | **Both Column-Major (LAPACK/cuSOLVER exact) & Row-Major** | Explicit stride/layout descriptor so JS/TS row-major callers AND LAPACK/CUDA porters both work cleanly. |

---

## 3. Complete Function-by-Function Parity Matrix

### Tier 1 — Core MVP Parity (Unlocks ~90% of Real Gaming + Scientific Workloads!)

| `wgSOLVER` API | NVIDIA `cuSOLVER` Equivalent | Math & Purpose | WGSL GPU Algorithm (Deadlock-Free!) | Gaming / Science Killer Use Cases |
|---|---|---|---|---|
| **`potrf` / `potrs`** | `cusolverDnSpotrf` / `Xpotrf` + `Spotrs` / `Xpotrs` | **Cholesky** `A = L Lᵀ` (or `Uᵀ U`) & solve `AX = B` for Symmetric Positive Definite (SPD) matrices. | **Right-looking Blocked Cholesky** (`nb = 32` or `64`): workgroup panel `potrf` in `var<workgroup>` → `wgBLAS::trsm` → `wgBLAS::syrk` trailing update. | Optimal Estimation (`OEM`), Gaussian Processes, Kalman covariance, implicit SPD physics, least squares normal equations. |
| **`potrfBatched` / `potrsBatched`** | `cusolverDnSpotrfBatched` + `SpotrsBatched` | **Batched Cholesky** for `10k–500k` small SPD systems (`n = 3..64`) simultaneously! | **1 workgroup (or 1 subgroup) per matrix**, entire `n×n` block resident in `var<workgroup>` — **single dispatch, zero global intermediates!** | Batched robotics/MPC, multi-character IK, per-pixel satellite retrievals (`ISOFIT`/`TEMPO`), astronomy orbit covariances! |
| **`getrf` / `getrs`** | `cusolverDnSgetrf` / `Xgetrf` + `Sgetrs` / `Xgetrs` | **LU with partial pivoting** `P A = L U` & general solve `AX = B`. | Blocked right-looking LU: panel pivot search (parallel reduction in workgroup) → `laswp` row swaps → `wgBLAS::trsm` → `wgBLAS::gemm` Schur complement. | General non-symmetric linear systems, circuit/network solves, finite-volume/control Jacobians. |
| **`getrfBatched` / `getrsBatched`** | *(cuBLAS `SgetrfBatched` / `SgetrsBatched`)* | **Batched Small LU** (`n = 3..64`) with partial pivoting. | 1 workgroup/matrix in `var<workgroup>`, register-cached pivot vector `ipiv`. | Multi-body articulated rigid-body / ragdoll constraints, batched Newton-Raphson solves! |
| **`geqrf` + `ormqr` / `orgqr`** | `cusolverDnSgeqrf` / `Xgeqrf` + `Sormqr` + `Sorgqr` | **Householder QR** `A = Q R` (tall/rectangular `m ≥ n`) + apply/form `Q` for linear least-squares `min ‖Ax − b‖₂`. | Blocked **Compact WY Householder** (`Q = I − Y T Yᵀ`): panel Householder reflections in SMEM → `wgBLAS::gemm` trailing update. | Overdetermined least squares, camera calibration/PnP, astronomy orbit fitting, orthogonalization. |
| **`syevj` & `syevjBatched`** | `cusolverDnSsyevj` + `SsyevjBatched` | **Symmetric Eigenvalues & Eigenvectors** `A V = V Λ` (Jacobi method, supports `n ≤ 32..64` batched & medium dense!). | **Parallel Cyclic Jacobi (Brent–Luk tournament pairing)** inside `var<workgroup>` — inherently parallel, ultra-accurate (better small-eigenvalue accuracy than tridiagonal!), zero branch divergence! | **Gaming:** inertia tensors, PCA, covariance ellipsoids, **3D Gaussian Splatting covariance eigen-decomp**, cloth/mesh skinning! |
| **`gesvdj` & `gesvdjBatched`** | `cusolverDnSgesvdj` + `SgesvdjBatched` | **SVD** `A = U Σ Vᵀ` via One-Sided Jacobi (both dense & batched `m, n ≤ 64`!). | Parallel **One-Sided Jacobi orthogonalization** of columns inside `var<workgroup>` + column-norm singular value extraction. | **Gaming:** soft-body FEM, animation retargeting, Procrustes alignment! **Science:** PCA, pseudoinverse, data compression. |
| **`polar3x3Batched` & `svd3x3Batched`** *(Gaming Superpower!)* | *(Beyond cuSOLVER — essential for GPU physics!)* | **Ultra-fast Batched `3×3` Polar Decomposition `F = R S` & Signed SVD `F = U Σ Vᵀ`** for `1M+` tetrahedra/particles per frame! | **1 thread per `3×3` matrix (pure registers, zero SMEM!)** using McAdams/Sifakis Givens-QR + fast symmetric `3×3` Jacobi (4–6 sweeps, `< 0.3 ms` for `1M` elements on RTX 2070!). | **Corotated FEM soft bodies, MPM snow/mud/jelly, destructible meshes, cloth strain limiting!** |

---

### Tier 2 — Full Dense `cuSOLVER` Parity

| `wgSOLVER` API | NVIDIA `cuSOLVER` Equivalent | Math & Purpose | WGSL GPU Algorithm |
|---|---|---|---|
| **`syevd` / `syevdx`** | `cusolverDnSsyevd` / `Xsyevd` + `Xsyevdx` | **Large Symmetric Eigen** (`n = 128..4096`, all or selective range of eigenvalues). | Householder tridiagonal reduction (`sytrd`) → Cuppen Divide-and-Conquer / QR tridiagonal eigensolver → back-transform (`ormtr`). |
| **`gesvd` / `gesvdp` / `gesvdr`** | `cusolverDnXgesvd` / `Xgesvdp` / `Xgesvdr` | **Large Dense SVD** + **Polar-Newton SVD (`gesvdp`)** + **Randomized Low-Rank SVD (`gesvdr`)**. | **`gesvdp` (QDWH / Newton-Schulz Polar + `syevd`)** & **`gesvdr` (Random projection + `geqrf` + small SVD)** are **100% BLAS-3 (`wgBLAS::gemm`) dominated** — ridiculously fast on WebGPU! |
| **`sygvd` / `sygvj`** | `cusolverDnSsygvd` / `Ssygvj` | **Generalized Symmetric Eigenproblem** `A x = λ B x` (e.g. structural modal vibration `K φ = ω² M φ`!). | Reduce via `potrf(B)` → `trsm` transform → `syevj` / `syevd` → back-transform! |
| **`sytrf` / `sytrs`** | `cusolverDnSsytrf` / `Xsytrs` | **Symmetric Indefinite `L D Lᵀ`** (Bunch–Kaufman pivoting) for non-SPD symmetric matrices (saddle-point / KKT systems!). | Blocked Bunch–Kaufman `1×1` / `2×2` diagonal pivoting + `wgBLAS::gemm` update. |
| **`potri` / `trtri` / `lauum`** | `cusolverDnSpotri` / `Xtrtri` / `Slauum` | **Matrix Inverse** of triangular & SPD matrices (`A⁻¹ = L⁻ᵀ L⁻¹`) — needed for covariance/uncertainty propagation! | Blocked triangular inversion (`trtri`) + `lauum` (`Lᵀ L`). |
| **`gesv` / `gels` (Mixed-Precision Iterative Refinement)** | `cusolverDnSSgesv` / `DSgesv` / `DHgesv` / `SSgels` | **Iterative Refinement Linear Solve:** Factor fast in `f32` (or `f16`), compute residual `r = b − A x` in **`df64`**, refine `2–4` steps → **14-digit accuracy at near-FP32 speed!** | Calls `getrf`/`geqrf` in `f32`, computes `r` & accumulates `x` in **`df64`**! *(Literally gives WebGPU `DSgesv` accuracy without `f64` hardware!)* |

---

### Tier 3 — Extended & Complex Parity
- Complex `c64` variants (`Cpotrf`, `Cgetrf`, `Cgeqrf`, `Cheevj`, `Cheevd`, `Cgesvdj`).
- `gesvdaStridedBatched` (approximate strided batched SVD).
- Lightweight sparse direct Cholesky/QR bridge (`csrlsvchol` / `csrlsvqr` host-symbolic + GPU-numeric) complementing `wgSPARSE`.

---

## 4. Exact Parity Acceptance Tests (Must Pass Before Checking Any Box!)

Every routine in `wgSOLVER` is validated automatically against **BOTH** FP64 CPU LAPACK (`scipy`/`numpy` or `faer`) **AND** real **`libcusolver.so`** on the same RTX 2070:

| Routine Family | Required Accuracy Metric (`f32`) | Required Accuracy Metric (`df64`) | Edge Cases Tested |
|---|---|---|---|
| **Cholesky (`potrf`/`potrs`)** | `‖A − LLᵀ‖_F / (n·‖A‖_F) < 5e-7`; residual `< 1e-6` | `< 1e-13` | Non-SPD detection (`devInfo = k > 0`), `UPLO = Upper/Lower`, non-power-of-2 `n` (`3, 7, 17, 63, 129, 1000`), Hilbert/ill-conditioned matrices (`df64`) |
| **LU (`getrf`/`getrs`)** | `‖PA − LU‖_F / (n·‖A‖_F) < 1e-6` | `< 1e-13` | Zero diagonal requiring row swaps, singular matrix (`devInfo > 0`), rectangular `m ≠ n`, multiple RHS `nrhs > 1` |
| **QR (`geqrf`/`ormqr`/`orgqr`)** | `‖A − QR‖_F / ‖A‖_F < 1e-6` AND `‖QᵀQ − I‖_F < 1e-6` | `< 1e-13` | Tall (`m > n`), square (`m = n`), rank-deficient |
| **Symmetric Eigen (`syevj`/`syevd`)** | `‖AV − VΛ‖_F / ‖A‖_F < 1e-6` AND `‖VᵀV − I‖_F < 1e-6` | `< 1e-12` | Repeated/degenerate eigenvalues, zero & negative eigenvalues, sorted ascending order |
| **SVD (`gesvdj`/`gesvdp`/`svd3x3`)** | `‖A − UΣVᵀ‖_F / ‖A‖_F < 1e-6` AND orthogonality `< 1e-6` | `< 1e-12` | Zero singular values, inverted/reflected `3×3` `det(F) < 0` (signed SVD for FEM!), rectangular `m > n` & `m < n` |
| **Performance Target** | **Batched small (`4..32`):** ≥ `70–100%` of `libcusolver.so` (often *beats* `cuSOLVER` on tiny `3×3`–`16×16` due to fused single-dispatch WGSL!)<br>**Large dense (`N = 1024..2048`):** ≥ `55–75%` of `libcusolver.so` | **10×–100× faster than CPU WASM FP64** | Measured via WebGPU `timestamp-query` vs CUDA Events on same RTX 2070! |
