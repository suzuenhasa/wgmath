# Thinking in GPU: A Scientist's Field Guide to Transforming CPU Code for WebGPU

> **Why this guide exists:** Most scientific software (NumPy, SciPy, R, MATLAB, Fortran) was designed for 1–8 fast CPU cores with huge caches and native 64-bit floating-point (`f64`). When scientists try to "port a CPU loop to a GPU" verbatim, it often runs **slower than CPU** — or silently returns `NaN`!
>
> Getting **50×–3,000× speedups** (and even **beating native NVIDIA CUDA** on consumer silicon!) isn't about writing clever syntax. It's about **6 concrete mental transformations** that reshape your math into the structure GPUs were physically built to devour.

Every transformation below is backed by real, verified benchmarks measured head-to-head on an RTX 2070 in Chrome WebGPU vs. NVIDIA `cuBLAS` / `cuSOLVER` / `cuSPARSE` / `cuFFT`!

---

## 1. Batch Everything — and Flip AoS → SoA!

### The CPU Habit (Why It Dies on a GPU)
On a CPU, solving 100,000 independent small problems (pixels, time series, orbits, hair strands, Kalman filters) looks like a loop over contiguous per-item structs (**Array-of-Structures, AoS**):

```python
# Classic CPU SciPy pattern: 100,000 pixels, each with 64 dates
# Memory layout (AoS): [px0_t0, px0_t1, ..., px0_t63,  px1_t0, px1_t1, ...]
for px in range(100_000):
    x[px] = scipy.linalg.solve_banded((1, 1), ab[px], y[px])
```

If you launch 100,000 GPU threads on that exact AoS array:
- At time step `t = 0`, thread 0 reads address `0`, thread 1 reads address `64`, thread 2 reads address `128`, ..., thread 31 reads address `1984`!
- A GPU warp (32 threads) fetches memory in **128-byte cache lines**. Because every thread jumps by `256 bytes`, the hardware must issue **32 separate memory transactions instead of 1** — throwing away **90%+ of your GPU's memory bandwidth**!

### The GPU Transformation: Structure-of-Arrays (SoA)
Transpose the array **once** so all systems at step `t` sit **side-by-side**:

```text
AoS (CPU-friendly, GPU-hostile):
  [sys0_r0, sys0_r1, ... sys0_r63] [sys1_r0, sys1_r1, ... sys1_r63] ...
   ^ thread 0                       ^ thread 1 (256 bytes away! cache thrash!)

SoA (GPU-native — 100% coalesced 128-byte warp reads!):
  row 0: [sys0_r0, sys1_r0, sys2_r0, ..., sys31_r0, ...]
          ^ tid 0  ^ tid 1  ^ tid 2       ^ tid 31  (1 single 128-byte load!)
  row 1: [sys0_r1, sys1_r1, sys2_r1, ..., sys31_r1, ...]
```

Now all 32 lanes of a warp march down rows `r = 0..63` in lockstep, keeping their temporary Thomas scratch arrays (`c'`, `d'`) 100% inside on-chip workgroup shared memory (`16 KB`, zero global scratch writes!).

### Real-World Proof in `wgnum`
- **Sentinel-2 Satellite Whittaker Smoothing (`101,000` simultaneous 64-date systems = `6.46M` values)** & **8,192-strand 3D implicit hair (`262,144` vertices)**:
  - Our SoA `gtsv_batched_64.wgsl` hits **`250,829 kSys/s` (`0.40 ms`)** — **`2.82×` faster than NVIDIA `cuSPARSE gtsv2StridedBatch`** (`88,816 kSys/s`), with `8.5e-8` error vs FP64!
- **Per-pixel atmospheric retrieval / Kalman / robotics (`100,000 × 16×16` Cholesky `potrfBatched`)**:
  - Keeping 8 matrices per workgroup inside on-chip SMEM hits **`72,661 kMat/s` (`1.38 ms` sustained median)** — **`2.84×` faster than NVIDIA `cuSOLVER`**!
- **1,000,000 `3×3` Polar Decompositions (`F = R·S`)** for FEM soft bodies:
  - Storing the 9 matrix entries in 9 separate SoA arrays hits **`3,815 MMat/s` (`0.26 ms`)** — **`1.13×` faster than CUDA**!

---

## 2. Turn Spatial/Temporal Filters into Batched Dense Matrix Problems

### The CPU Habit
Scientists often treat noisy video, microscopy, or hyperspectral cubes as ad-hoc pixel neighborhood loops or heavy global algorithms that are impossible to run at 60 FPS on CPU.

### The GPU Transformation: Casorati Patch Stacking → Batched `16×16` SVD
Take a noisy **`400 × 400`** scientific camera stream (faint orbiting stars, galaxy filaments, or cryo-EM atomic lattices) over a rolling **16-frame** window:
1. Partition the `400 × 400` frame into `100 × 100 = 10,000` non-overlapping `4×4` spatial patches (`16` pixels each).
2. Stack each patch across `16` consecutive frames → **literally `10,000` independent `16×16` matrices**!
3. Run `wg.solver.encodeGesvdjBatched16` on all `10,000` matrices in a **single dispatch**, apply Marchenko-Pastur singular-value soft-thresholding (crushing random noise while keeping low-rank coherent motion), and scatter back to the image!

### Real-World Proof in `wgnum`
- **`10,000 × 16×16` Batched SVD (`gesvdj_batched_16.wgsl`)**: **`4.00 ms`** (`2,501 kMat/s` — **`5.37×` faster than NVIDIA `cuSOLVER`** `21.46 ms`!), fitting comfortably inside a **`16.67 ms` 60 FPS frame budget** with `12.6 ms` to spare!
- You can literally drag the live split-screen wipe on **Showcase G** (`http://localhost:8787`) and watch faint stars & Cryo-EM atoms emerge from TV static at 60 FPS while CPU JS stalls!

---

## 3. Master Mixed Precision & `df64` (Zero `f64` Hardware Required!)

### The CPU Habit
On a CPU, you just declare everything `double` (`float64`) and forget about numerical stability.
**On WebGPU, `f64` does not exist in the web standard** — and even on desktop NVIDIA RTX / Apple Silicon GPUs, native `f64` ALUs are throttled to `1/32` or `1/64` of `f32` speed (or absent entirely on Apple Metal!).

### When Standard `f32` Quietly Destroys Your Science
| Scientific Problem | What Happens in Standard WebGPU `f32` | What `wgnum` `df64` (~48-bit / 14.4 Digits) Delivers |
|---|---|---|
| **TESS / Gaia Astronomical Timestamps** (BJD `2,457,000+`) | Adjacent `f32` floats are **`21,600 seconds` (6 hours!)** apart (`21.1 s` even in relative BTJD!) | **`~1.29 milliseconds`** spacing — cleanly resolves 190-second eclipse timing variations! |
| **Ill-Conditioned Normal Equations / Hilbert $H_{10}$** ($\kappa \approx 1.6 \times 10^{13}$) | Cholesky **crashes with `NaN`** at row 8! | Solves cleanly with **`1.33 × 10⁻¹⁵`** backward residual! |
| **Large Dot Products in `PCG` / `BiCGSTAB` / Population Genetics `f4`** (`16M` elements) | Catastrophic cancellation → `8.58 × 10⁻⁴` error (stalls Krylov convergence!) | **`3.23 × 10⁻¹⁰`** (`2.6M×` more accurate!) at **`431 GB/s`** (**96% of peak GDDR6!**) |
| **Precision 1D FFT (`1024 × 1024`)** | `f32` twiddles & sums floor out at `~1.9 × 10⁻⁸` | **`9.56 × 10⁻¹⁵`** (**2M× more accurate**, AND **`1.23×` faster than native `cuFFT Z2Z`**!) |

### The GPU Transformation: Selective Mixed Precision
Do **NOT** blindly convert every buffer to `df64` (which doubles memory bandwidth and uses ~8–12× more FLOPs):
- Keep bulk geometry, image pixels, sparse matrix values, and well-conditioned physics in **`f32`**.
- Elevate **only the numerically sensitive stages** to **`df64`**:
  - Krylov inner products (`r·r`, `p·Ap` in `PCG`/`BiCGSTAB`),
  - Normal equations & dense covariance multiplies (`DF64-GEMM` hits **`423.7 GFLOPS` = `1.79×` faster than native `cuBLAS DGEMM`** on RTX 2070!),
  - High-dynamic-range periodograms / spectroscopy (`fft_1d_df64`),
  - Astronomical epoch math & population-genetics `f2`/`f3`/`f4` jackknife sums.
- **Hidden Driver Trap (`wgnum` solves it automatically!):** The WGSL spec allows software/mobile backends (like Chromium SwiftShader) to lower `fma(a, b, c)` into *unfused* `a * b + c`, silently degrading `df64` from `6.46e-15` to `2.51e-8`! `wgnum`'s `createWgNum()` automatically runs `core/df64_canary.wgsl` once per device and **auto-switches to Veltkamp Dekker splitting** whenever true fused FMA is absent!

---

## 4. Eliminate Hidden Serial Loops in Sparse Solvers (`SELL-32`, DAG Level-Sets & Graph Coloring)

### The CPU Habit #1: Standard CSR `SpMV`
Standard Compressed Sparse Row (`CSR`) stores nonzeros row-by-row. On a GPU, when 32 threads in a warp each process a different row `r`, thread 0 and thread 1 read completely different memory locations (`vals[rowPtr[r] + k]`) — uncoalesced strided reads!

### The GPU Transformation #1: Host-Once `CSR → SELL-32`
Call `csrToSell32()` **once** when loading your mesh/graph. It groups rows into 32-row slices and interleaves column `k` across all 32 lanes so every warp read is a single coalesced 128-byte transaction!
- **Real-World Proof:** On a 1M-row 3D PDE (`6.94M` nonzeros), `CSR SpMV` hits `184 GB/s` → **`SELL-32 SpMV` jumps to `332.3 GB/s` (`106.0%` of NVIDIA `cuSPARSE`, `117×` faster than CPU JS)** with **bit-exact `0.0` difference**!

### The CPU Habit #2: Sequential Triangular Solves (`SpSV`) & Incomplete Cholesky (`IC(0)`)
In a lower-triangular solve $L x = b$:
```python
for r in range(N):
    x[r] = (b[r] - sum(L[r, c] * x[c] for c < r)) / L[r, r]
```
Row `r` depends on earlier rows `c < r`. Many CUDA libraries solve this by launching all rows at once and **busy-spinning on an atomic flag** until dependencies finish.
- **CRITICAL WEBGPU WARNING:** WebGPU (especially Apple Silicon Metal and DX12) **does NOT guarantee cross-workgroup forward progress**. A CUDA-style atomic spin-wait will **permanently freeze/deadlock** the user's GPU!

### The GPU Transformation #2: Topological DAG Level-Sets (`analyzeLevelSets`)
Treat the lower-triangular sparsity pattern as a Directed Acyclic Graph (DAG) and group independent rows into topological waves on the host once:
```text
level[r] = 0                          if row r has no off-diagonal dependencies
level[r] = 1 + max(level[c] for c<r)  otherwise
```
Every row in the same level is **100% mathematically independent** and executes completely in parallel with **ZERO spin-waits and ZERO deadlocks across NVIDIA, AMD, Intel & Apple Metal**!
- **Real-World Proof:** On a `262,144`-unknown 3D PDE (`64³` grid), `analyzeLevelSets()` finds `190` diagonal waves. Level-Set **`IC(0)` factors all 262k rows in `1.73 ms`** (`600 Mnnz/s`), and on a brutal **100:1 anisotropic composite PDE**, `IC(0)-PCG` plunges to **`3.98 × 10⁻¹⁸`** (hitting `1e-6` in just `16` iterations while standard Jacobi stalls!).

---

## 5. Never Compute a Full Eigendecomposition/SVD When You Only Need Top-$K$!

### The CPU Habit
In population genetics (`SmartPCA`), genomics, image compression, or spectral graph clustering, people instinctively call full dense `eigh(A)` or `svd(A)` on a `2048 × 2048` matrix — and then immediately slice `eigvecs[:, :16]` and throw away the other **2,032 eigenvectors**!
Full tridiagonalization (`syevd`) and bidiagonalization (`gesvd`) are dominated by slow bandwidth-bound BLAS-2 Householder panels (even NVIDIA `cuSOLVER` takes **`100 ms`** for `Ssyevd 2048` and **`1,180 ms`** for `Sgesvd 1024`!).

### The GPU Transformation: BLAS-3 Randomized Subspace Iteration (`syevdx` & `gesvdr`)
Instead of reducing a giant `2048 × 2048` matrix to tridiagonal form:
1. Multiply `A` against a skinny `2048 × 32` random sketch `Q` using **100% coalesced BLAS-3 matrix multiply** (`ts_gemm_nn_32`)!
2. Reorthogonalize the skinny `2048 × 32` block in-place (`ts_orth_qr_32`, 1 workgroup!).
3. Repeat 3–4 power iterations, project down to a tiny **`32 × 32`** matrix (`B = Q^T A Q`), solve the tiny `32 × 32` eigen/SVD in **`< 0.08 ms`** (`syevj_32` / `gesvdj_32`), and lift back `V = Q W`!

### Real-World Proof in `wgnum`
- **`syevdx` `2048 × 2048` Top-16 (exact `SmartPCA` workload!):** **`24.43 ms`** (**`4.09×` faster than full `cuSOLVER Ssyevd`** `99.97 ms`!), with `1.77e-6` eigenvalue accuracy and `1.87e-6` residual!
- **`gesvdr` `1024 × 1024` Rank-16 SVD:** **`18.98 ms`** (**`62.1×` faster than full `cuSOLVER Sgesvd`** `1,179.6 ms`!), with `5.07e-7` singular-value accuracy!

---

## 6. Keep Loops 100% Resident in VRAM — Kill Host Sync & Hidden Buffer Copies!

### A Real War Story Straight from `wgnum` Development
During Milestone 2 benchmarking of `potrf_batched_100k` (`100,000 × 16×16` matrices = **102 MB**):
- **Version 1 (in-place `A`):** Because Cholesky overwrote `A` in-place, the harness had to run a **102 MB `copyBufferToBuffer`** before each timed iteration.
  - Result: **`15.66 ms` median** (`26.89 ms` wall time!) — **11× slower than the kernel itself** because the copy choked the Windows WDDM queue!
- **Version 2 (out-of-place `A_in -> L_out`):** Separating read input and write output eliminated the 102 MB copy completely.
  - Result: **`1.376 ms` sustained median** (`1.638 ms` p95, `1.81 ms` wall time — **`283.6%` of NVIDIA `cuSOLVER`** and **14.9× faster end-to-end!**).

### The Three Golden Rules of GPU Memory Residency
1. **Zero CPU readbacks inside iterative solvers:** In `wgnum`'s `PCG` and `BiCGSTAB`, scalars (`alpha`, `beta`, `rho`, `omega`) stay in tiny GPU storage buffers and are computed by GPU reduction passes — all **120 PCG iterations on 262,144 unknowns execute in a single command submission in `14.91 ms` (`0.124 ms/iter`)** without ever calling `mapAsync()`!
2. **Use `R2C`/`C2R` for real signals:** Never pad a real time series with zeros into a complex buffer! `encodeFft1dR2C` packs `N` real floats into `N/2` complex pairs — instantly cutting memory traffic in **half** (`576 GFLOPS` / `0.218 ms` for `4096 × 1024` signals!).
3. **Stream multi-GB datasets zero-disk with HTTP `Range` or `File.slice()`:** Browser WebGPU apps don't need to download a 4 GB dataset into RAM! For structured formats (`TGENO`, `FITS`, chunked `HDF5`/NetCDF4 on CORS-enabled buckets like NOAA GOES-19 or NASA/STScI TESS S3, or user-selected local files via `File.slice()`), fetch *only* the exact byte slices needed for the active tile/populations directly into WebGPU buffers!

---

## Quick Decision Checklist Before Porting Any CPU Science Code

- [ ] **Is it a loop over many small independent items?** → Pack **SoA** and batch into 1 dispatch (`potrfBatched`, `gesvdjBatched`, `gtsv2`, `polar3x3`).
- [ ] **Is it a sparse mesh or graph?** → Convert CSR → **`SELL-32`** once on host; use **`analyzeLevelSets`** (never spin-waits!) for triangular solves / `IC(0)`.
- [ ] **Are you using `f64` everywhere out of habit?** → Keep bulk arrays `f32`, isolate critical inner products / normal equations / timestamps into **`df64`** (and let `wgnum` auto-select FMA vs. Dekker!).
- [ ] **Do you only need the top $K$ modes of a big matrix?** → Use **`syevdx`** / **`gesvdr`** instead of full `syevd` / `gesvd`.
- [ ] **Are you running an iterative loop (`PCG`, `BiCGSTAB`, EM, time-stepping)?** → Keep **all state & scalars in VRAM** across iterations; read back once at the end!
