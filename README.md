# `wgnum`

A zero-dependency WebGPU numerical computing library written in pure WGSL (`78` shaders), with a browser/Bun JavaScript & TypeScript SDK (`sdk/`) and a native Rust `wgpu` crate (`rust/`) sharing the same shader source.

Built by `@suzuenhasa`.

## What it does

`wgnum` provides reusable GPU compute kernels for numerical linear algebra, dense and sparse solvers, FFTs, random number generation, tensor operations, neural network primitives, graph algorithms, spatial indexing, and emulated double-precision (`df64`) arithmetic. It is designed for browser applications and native `wgpu` programs that need local GPU computation across vendors without requiring CUDA or a remote compute server.

The library implements partial equivalents of NVIDIA's CUDA math ecosystem. Kernels are verified against FP64 CPU references or CUDA baselines on an RTX 2070 (Dawn/DX12), statically validated with Rust `naga`, and functionally tested on Chromium SwiftShader. Performance numbers are hardware- and driver-dependent and have not yet been benchmarked across AMD, Intel, or Apple Silicon GPUs.

## Modules

| Module | CUDA counterpart | Included routines & shaders (`78` `.wgsl` total) |
|---|---|---|
| `core` / `wgThrust` | Thrust / CUB | Emulated `df64` arithmetic + automatic FMA/Dekker canary, arbitrary-`n` exclusive & inclusive prefix scan, `u32`/`f32`/`i32` key-value radix sort, `df64` parallel reductions (`sum`/`min`/`max`/`prod`/`sumSq`), stream compaction (`copy_if`), `unique`, `reduce_by_key`, `gather`/`scatter`, stream copy (`6` shaders) |
| `wgBLAS` | cuBLAS | Full Level-1 (`AXPY`, auto-Dekker `df64` `DOT`/`NRM2`/`ASUM`, `SCAL`, `SWAP`, `ROT`, `IAMAX`, `IAMIN`), Level-2 (`GEMV` `N`/`T`, `GER`, `SYMV`, `TRMV`, `TRSV`), Level-3 (`SGEMM NN`/`NT` with unaligned fallback, `df64` GEMM, `SSYRK`, `SYMM`, `TRMM`, general 8-mode `STRSM`, complex `CGEMM`) (`9` shaders) |
| `wgSOLVER` | cuSOLVER | Batched `16×16` `potrf` / `syevj` / scale-invariant null-space-complete `gesvdj` (+ 16 KiB auto-fallback), single-WG `32×32` `syevj` / `gesvdj`, symmetric indefinite Bunch–Kaufman `LDLᵀ` (`1×1` + `2×2` pivots), batched `3×3` polar decomposition, turnkey blocked `potrf`/`getrf`/`geqrf`, turnkey `solveCholesky` & `solveLu` with `df64` iterative refinement, thin rectangular SVD (`M ≥ N`, `N ≤ 32`), turnkey randomized top-$K$ symmetric eigensolver & low-rank SVD (`15` shaders) |
| `wgSPARSE` | cuSPARSE | `CSR` (scalar/vec8), `SELL-32`, and `BSR 3×3` SpMV; `CSR × Dense` `SpMM`, `SDDMM`, 2-phase `CSR × CSR` `SpGEMM`, `COO → CSR`, batched tridiagonal `gtsv2` (with optional per-system zero-pivot `info` status), level-set `SpSV`, multi-RHS `SpSM`, scale-safe `IC(0)`, non-symmetric level-set `ILU(0)`, graph coloring (`csrcolor`), turnkey Jacobi-`PCG`, `IC(0)-PCG`, and non-symmetric `BiCGSTAB` (all with fresh-SpMV true residual verification) (`12` shaders) |
| `wgFFT` | cuFFT | Power-of-two 1D C2C (`64..2048`), four-step large-N 1D C2C (`4096..4M`), **arbitrary-length Bluestein Chirp-Z 1D C2C** (any `N ≥ 2`: primes, `96`, `100`, `1000`, etc.), fused 1D/2D `R2C`/`C2R`, 2D & 3D C2C, reusable FFT plans (`createPlan`), and `df64` 1D C2C FFT — all using 24-bit Cody–Waite trig (`5` shaders) |
| `wgRAND` | cuRAND | Bit-exact `Philox4x32-10` (raw `u32`, uniform, `df64` uniform, Box–Muller normal, log-normal, Poisson, exponential, gamma, Bernoulli, binomial, categorical), `Sobol32` QMC (64D Joe–Kuo, optional Owen scrambling and inverse-normal transform) (`3` shaders) |
| `wgTENSOR` | cuTENSOR | General N-D permute, tiled 2D transpose, broadcast elementwise ops, `df64` mode reduction (contig & strided), strided batched SGEMM (`NN`/`NT`/`TN`/`TT`), validated TTGT `einsum` planner AND 1-call `encodeEinsum` executor (`5` shaders) |
| `wgDNN` | cuDNN | Turnkey `encodeConv2d` (`im2col`, `col2im`, bias+act), depthwise `3×3` conv, online safe Softmax / LogSoftmax (+ backward), two-pass centered LayerNorm & RMSNorm (fwd + backward), BatchNorm2D (infer + backward), `MaxPool2D` (+ argmax) / `AvgPool2D` (fwd + race-free gather backward), activations fwd/bwd + dual-output `SwiGLU` fwd/bwd, stateless Philox inverted `Dropout`, and **O(N)-VRAM FlashAttention-2–style forward AND backward (`dQ`, `dK`, `dV`, zero atomics)** in WGSL (FP32, $D \in \{32, 64, 128\}$, MHA/GQA/MQA, full / upper-left / lower-right causal) (`7` shaders) |
| `wgGRAPH` | cuGraph | Turnkey `runBfs`, `runSssp`, `runConnectedComponents`, GPU `encodeCsrTranspose`, zero-sync GPU dangling-sink `runPageRank` (CSR & `SELL-32`), triangle count & Jaccard similarity, Label Propagation (`LPA`), parallel `k`-Core peeling, and Katz centrality (`2` shaders, `15` entry points) |
| `wgSPATIAL` | cuSpatial / LBVH | Turnkey 1-call `buildLbvh` (Morton 3D + Radix Sort + Karras LBVH + race-free double-buffered refit), exact `k=1..8` & `k=1..32` LBVH k-NN, turnkey CSR fixed-radius neighbor lists (`queryRadiusLists`), arbitrary-dimension exact k-NN (`D = 1..128`, `k = 1..32`), 2D single & multi-polygon-with-holes PIP, spherical great-circle distance & true ellipsoidal **WGS-84 Vincenty** geodesic distance (`3` shaders) |
| `demos` | — | Interactive showcase shaders: batched SVD video denoiser, 2D FFT ocean & optical PSF lab, `gtsv2` hair simulation, sparse 2D fluid, `df64` orbital fit, corotational soft-body FEM (`11` shaders) |

Host helpers included in both `sdk/` and `rust/`: `f64ToDf64` / `packDf64Array` / `unpackDf64Array`, `buildDf64FftTwiddles`, `csrToSell32`, `analyzeLevelSets`, `buildSobol32DirectionTable`, and `parseEinsumPlan`.

## Design notes

- **No cross-workgroup spin-waits:** WebGPU does not guarantee forward progress across workgroups. Scan, radix sort, triangular solves (`SpSV`, `IC(0)`), graph coloring, and LBVH AABB refit use multi-pass, topological level-set, or double-buffered wavefront schedules so they do not deadlock across vendors.
- **Emulated extended precision (`df64`):** WebGPU lacks native `f64` compute. `df64` pairs two `f32` values (`~48`-bit mantissa, `~14` decimal digits) with runtime-uniform anti-reassociation guards. On first `df64` use, the SDK runs a small FMA canary (`detectDf64Capabilities()`) and automatically falls back to Veltkamp–Dekker splitting on backends that do not fuse `fma` (such as SwiftShader).
- **Single WGSL source of truth:** All `78` `.wgsl` files in `shaders/` are packaged into both `@suzuenhasa/wgnum` (`sdk/`) and the standalone `wgnum` Rust crate (`rust/`), with automated tests asserting byte-for-byte parity.
- **100% baseline `16 KiB` WebGPU portability:** Every SDK encoder runs within WebGPU's guaranteed `16,384`-byte workgroup storage and `8`-storage-buffer-per-stage limits. Where wider `64`-column panel shaders exist for desktop throughput (`gesvdj_batched_16`, `potrf_diag_64`, `strsm_rlt_diag`, `strsm_lln_unit_64`), the SDK automatically routes default-limit devices to dedicated `≤ 10 KiB` equivalents (`gesvdj_batched_16_16k`, `potrf_diag_32`, `strsm_rlt_diag_32`, `strsm_lln_unit_32`).

## Quickstart

### Run the local examples and test pages (Bun + WebGPU browser)
```bash
bun run web/server.ts
```
- `http://localhost:8787/verify.html` — **1-click cross-vendor verification page**: runs independent FP64-checked tests across all 10 pillars + strict `16 KiB` baseline device portability and exports a shareable JSON hardware/accuracy report
- `http://localhost:8787/examples/` — 11 standalone HTML examples (4 CPU-to-GPU tutorials and 7 interactive 3D/physics demos: spectral ocean, spectral prism/diamond ray tracer, 65K galaxy collision, volumetric clouds, 32K starling murmuration, 24K SPH liquid tank, and 131K Drucker–Prager wet sandcastle & crashing ocean surf)
- `http://localhost:8787/` — M0–M6 interactive demos and benchmark suite
- `http://localhost:8787/m7_m10.html` — M7–M10 verification and benchmark suite

### Run automated tests
```bash
# JS/TS SDK tests (manifest, host helpers, df64 FMA-canary fallback, TS/JS parity)
cd sdk && bun test

# Rust crate tests (parses and validates all 78 WGSL modules with naga)
cd rust && cargo test
```

### Browser / TypeScript usage (`sdk/`)
```js
import { requestOptimalDevice, createWgNum } from "./sdk/index.js";

const { device } = await requestOptimalDevice();
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

const enc = device.createCommandEncoder();
await wg.blas.encodeDf64Gemm(enc, { M: 1024, N: 1024, K: 1024, A, B, C });
await wg.solver.encodeGesvdjBatched16(enc, { batch: 10000, A: matA, U, S, V });
await wg.sparse.encodeGtsvBatched64(enc, { m: 64, batch: 100000, dl, d, du, rhs, x });
await wg.fft.encodeFft1dR2C(enc, { n: 4096, batch: 1024, input: realBuf, output: specBuf });
device.queue.submit([enc.finish()]);
```

### Native Rust `wgpu` usage (`rust/`)
```rust
use wgnum::{analyze_level_sets, csr_to_sell32, fft, solver};

let svd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgsolver_gesvdj_16"),
    source: wgpu::ShaderSource::Wgsl(solver::GESVDJ_BATCHED_16.into()),
});
let fft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgfft_r2c"),
    source: wgpu::ShaderSource::Wgsl(fft::FFT_1D_R2C_C2R.into()),
});
let sell = csr_to_sell32(rows, &row_ptr, &col_idx, &vals);
let sched = analyze_level_sets(rows, &l_row_ptr, &l_col_idx);
```

## Benchmarks (RTX 2070)

Measured on one NVIDIA RTX 2070 (Turing, SM75) using WebGPU `timestamp-query` medians in Chromium Dawn/DX12 (with multi-rep bracketing on sub-millisecond kernels) against CUDA Events on the same GPU (`cuBLAS`, `cuSOLVER`, `cuSPARSE`, `cuFFT`, `cuRAND`, and PyTorch 2.10 / `cuDNN 9.10`). Raw recordings and CUDA oracle sources live in [`benchmarks/`](benchmarks/) and [`THE_WEBGPU_JOURNEY.md`](THE_WEBGPU_JOURNEY.md).

### Summary (one representative op per module)

| Module | Operation | Problem size | WebGPU median | CUDA baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgThrust` | Radix Sort KV / Prefix Scan | `4.19M` KV / `16M` `u32` | `169 Mpairs/s` / `188 GB/s` | — | Bit-exact |
| `wgBLAS` | Tiled `SGEMM` / `df64` GEMM | `2048²` / `1024²` | `4.41 TF` / `5.07 ms` (`424 GF`) | `5.86 TF` / `236 GF` (`DGEMM`) | `df64 rel L2 = 2.59e-14` |
| `wgSOLVER` | Batched SVD (`gesvdj`) | `10,000 × 16×16` | `4.00 ms` | `21.46 ms` (`cuSOLVER`) | `recon = 3.7e-6` |
| `wgSPARSE` | `SELL-32` SpMV / Batched `gtsv2` | `1M` rows / `100K × 64` | `0.203 ms` / `0.40 ms` | `0.215 ms` / `1.13 ms` | `0.0` diff / `err = 8.5e-8` |
| `wgFFT` | 2D C2C / `df64` 1D FFT | `1024²` / `1024 × 1024` | `0.282 ms` / `0.584 ms` | `0.191 ms` / `0.719 ms` (`cuFFT`) | `1.1e-6` / `9.56e-15` |
| `wgRAND` | `Philox4x32` Normal | `64M` `f32` | `1.114 ms` (`241 GB/s`) | `2.947 ms` (`91 GB/s`, `cuRAND`) | Bit-exact `Philox` core |
| `wgTENSOR` | 4D Permute / `einsum` `bhqd,bhkd->bhqk` | `64⁴` / `96×256²×64` | `0.341 ms` / `0.341 ms` (`2.36 TF`) | `1.759 ms` / `0.447 ms` | `maxErr = 0` / `1.48e-7` |
| `wgDNN` | Conv2D `3×3` / FlashAttention-2–style fwd | `8×64→128` / `4×8×{1K,8K}×64` | `1.44 ms` / `2.49` & `91.5 ms` | `1.72 ms` / `4.62 ms` (`1K`*) | `5.97e-7` / `≤2.3e-8`, `256 MiB` @ 8K |
| `wgGRAPH` | PageRank ($M^T$, 30 iters) | `262K` V / `1.8M` E | `1.922 ms` | `4.673 ms` (`cuSPARSE`) | `rel L2 = 2.42e-7` vs FP64 |
| `wgSPATIAL` | LBVH build + exact `k=8` k-NN | `65,536` 3D pts | `1.48 ms` + `3.53 ms` | `1.72 ms` + `7.05 ms` | `100%` recall (`1,024` checks) |

*Benchmark qualifications:*
- On Turing (SM75), PyTorch 2.10 / cuDNN 9 fused SDPA requires SM80+, so the `1K` CUDA baseline runs PyTorch's CUTLASS `MEM_EFFICIENT` FP32 backend rather than upstream FlashAttention-2. `wgnum`'s attention implementation provides FlashAttention-2–style FP32 forward and race-free backward (`dQ`, `dK`, `dV`) kernels (`D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal, LSE; FP16/BF16 is not yet implemented).
- `SELL-32` SpMV benchmarks prepacked `SELL-32` (excluding packing time) against CSR `cuSPARSE`; `gtsv2` uses a structure-of-arrays no-pivot Thomas solver (requires diagonally dominant systems) vs. contiguous `gtsv2StridedBatch`.
- Randomized top-$K$ symmetric eigensolver (`syevdx` / SmartPCA, subspace iteration + Rayleigh–Ritz) and randomized rank-16 SVD (`gesvdr`) compare rank-16 approximation times against full dense `Ssyevd`/`Sgesvd` baselines rather than matched randomized CUDA solvers.
- `R2C / C2R` timings bracket the forward `R2C` pass (matching the CUDA `R2C` oracle); `df64` compares emulated double-float (`~48`-bit mantissa) against native `FP64` `DGEMM`/`Z2Z`; full dense factorizations (`potrf`/`getrf`/`geqrf` at `2048²`) and host-synchronized dynamic BFS are slower in WebGPU than CUDA.
- For the 262K 3D Poisson Jacobi-PCG solve, the final true residual recomputed via fresh SpMV (`‖b − Ax‖ / ‖b‖`) plateaus around `~1.3e-5` (FP32 rounding floor; solution error `4.6e-7`), whereas the unrefreshed recursive residual reported `1.7e-9`; `wg.sparse.solvePcgJacobi` and `web/m3.js`/`m5.js` now verify and report the true recomputed residual.

<details>
<summary>Full RTX 2070 benchmark table (all 43 recorded kernels, M0–M10)</summary>

#### Milestones 0–6 (Linear algebra, solvers, sparse, FFT, parallel primitives)
| Module | Kernel | Problem size | WebGPU median | CUDA baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgBLAS` | Tiled `SGEMM` | `1024²` / `2048²` | `4.37` / `4.41 TFLOPS` | `5.12` / `5.86 TFLOPS` | Matches FP64 ref |
| `wgBLAS` | `df64` GEMM | `1024 × 1024` | `5.07 ms` (`423.7 GF`) | `236.4 GF` (`DGEMM`) | `rel L2 = 2.59e-14` |
| `wgBLAS` | `df64` `DOT` / `AXPY` | `16M` `f32` | `431.2` / `409.6 GB/s` | `363 GB/s` (`STREAM`) | `df64` exact vs FP64 |
| `wgSOLVER` | Batched SVD (`gesvdj`) | `10,000 × 16×16` | `4.00 ms` (p95 `4.46`) | `21.46 ms` (`cuSOLVER`) | `recon = 3.7e-6`, `orthoU = 7.3e-7` |
| `wgSOLVER` | Batched Cholesky (`potrf`) | `100,000 × 16×16` | `1.38 ms` (p95 `1.64`) | `3.90 ms` (`cuSOLVER`) | `err = 1.4e-7`, `0` fails |
| `wgSOLVER` | Batched SymEigen (`syevj`) | `10,000 × 16×16` | `3.93 ms` | `2.53 ms` (`cuSOLVER`) | `res = 3.4e-6`, sorted |
| `wgSOLVER` | Batched `3×3` Polar (`F=RS`) | `1,000,000 × 3×3` | `0.26 ms` (`3.82G/s`) | `0.30 ms` (`3.39G/s`) | `ortho = 4.2e-7`, `0` NaN |
| `wgSOLVER` | Top-16 SymEigen (`syevdx` / PCA) | `1024²` / `2048²` | `12.31` / `24.43 ms` | `26.60` / `99.97 ms` (full `Ssyevd`) | `lam = 1.8e-6`, `res = 1.9e-6` |
| `wgSOLVER` | Randomized SVD (`gesvdr`) | `1024²`, rank `16` | `18.98 ms` | `1,179.6 ms` (full `Sgesvd`) | `sig = 5.1e-7`, `res = 4.6e-7` |
| `wgSOLVER` | Dense blocked `potrf` / `getrf` / `geqrf` | `2048 × 2048` | `20.8` / `113.6` / `171.0 ms` | Faster in `cuSOLVER` | `5.8e-8` / `4.3e-6` / `1.1e-7` |
| `wgSPARSE` | `SELL-32` SpMV | `1M` rows (`6.94M` nnz) | `0.203 ms` (`332.3 GB/s`) | `0.215 ms` (`313.4 GB/s`) | `0.0` diff vs CSR |
| `wgSPARSE` | Batched tridiagonal (`gtsv2`) | `100,000 × 64` (SoA) | `0.40 ms` | `1.13 ms` (`cuSPARSE`) | `err = 8.5e-8` |
| `wgSPARSE` | `CSR × Dense` `SpMM` | `262K × 32` | `0.95 ms` (`121.9 GF`) | `0.83 ms` (`140.3 GF`) | `err = 5.1e-8` |
| `wgSPARSE` | `BSR 3×3` SpMV / `SDDMM` / `csrcolor` | `262K–298K` | `215 GB/s` / `43.4 GF` / `0.39 ms` | — | `5.0e-8` / `8.8e-8` / `0` conflicts |
| `wgSPARSE` | Level-set `IC(0)` | `262K` rows (`190` waves) | `1.73 ms` (`600 Mnnz/s`) | — | `IC(0)-PCG` residual `3.98e-18` |
| `wgSPARSE` | 3D Poisson `Jacobi-PCG` (`df64` dots) | `262,144` unknowns (`120` it) | `14.91 ms` (`0.124 ms/it`) | — | `‖r‖/‖b‖ = 1.46e-9` |
| `wgFFT` | 1D C2C FFT (four-step) | `4096 × 1,024` | `1.005 ms` (`250.4 GF`) | `833 GF` (`cuFFT`) | `err = 5.1e-7` |
| `wgFFT` | 2D C2C FFT | `1024 × 1024` | `0.282 ms` (`372.1 GF`) | `0.191 ms` (`549.0 GF`) | Parseval `1.1e-6`, DC `6.5e-7` |
| `wgFFT` | Fused 1D `R2C` / `C2R` | `4096 × 1,024` reals | `0.218 ms` (`576.0 GF`) | `0.097 ms` (`1,303 GF`) | `R2C = 3.8e-7`, rt `6.3e-7` |
| `wgFFT` | `df64` 1D C2C FFT | `1024 × 1,024` | `0.584 ms` (`89.7 GF`) | `0.719 ms` (`73.0 GF`, `Z2Z`) | FMA & Dekker `9.56e-15` |
| `wgThrust` | Radix Sort KV / Exclusive Scan | `4.19M` KV / `16M` `u32` | `168.9 Mpairs/s` / `188.3 GB/s` | — | Bit-exact |

#### Milestones 7–10 (`wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, `wgSPATIAL`)
| Module | Kernel | Problem size | WebGPU median | CUDA / cuDNN 9 baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgRAND` | `Philox4x32-10` core oracle | `16` `u32` words | `0 bit diffs` | `curand_philox4x32_x.h` | Bit-exact vs cuRAND |
| `wgRAND` | `Philox4x32` Uniform `(0, 1]` | `64M` `f32` (`256 MB`) | `1.049 ms` (`256.0 GB/s`, 2×) | `2.536 ms` (`105.8 GB/s`) | `μ=0.4999`, `σ²=0.0833` (`2M` val) |
| `wgRAND` | `Philox4x32` Box-Muller Normal | `64M` `f32` (`256 MB`) | `1.114 ms` (`240.9 GB/s`, 2×) | `2.947 ms` (`91.1 GB/s`) | `μ=-0.0008`, `σ=1.0001` (`2M` val) |
| `wgRAND` | `Philox4x32` Poisson($\lambda=8$) | `16M` `u32` (`64 MB`) | `0.508 ms` (`132.1 GB/s`, 4×) | `2.505 ms` (`26.8 GB/s`) | `μ=7.997`, `σ²=7.990` (`1M` val) |
| `wgRAND` | `Sobol32` QMC (64D + Owen ON) | `256K × 64D` (`16M`) | `0.694 ms` (`96.8 GB/s`, 6×) | `0.672 ms` (unscrambled) | 8D QMC err `3.86e-5` |
| `wgTENSOR` | 4D Permute `NCHW → NHWC` | `64⁴` (`16.8M` `f32`) | `0.341 ms` (`393.8 GB/s`, 10×) | `1.759 ms` (`76.3 GB/s`) | `maxErr = 0` |
| `wgTENSOR` | 4D Mode Reduce (`df64` TwoSum) | `64⁴ → 64²` (`16.8M`) | `0.520 ms` (`129.0 GB/s`, 8×) | `0.508 ms` (`132.2 GB/s`) | $\kappa=5\times 10^5$ err `5.69e-11` |
| `wgTENSOR` | 4D `einsum("ijkl,klmn->ijmn")` | `16×16×32×32` | `0.128 ms` (`1.05 TF`, 20×) | `0.306 ms` (`0.44 TF`, cuBLAS) | `rel L2 = 0` |
| `wgTENSOR` | Batched `einsum("bhqd,bhkd->bhqk")` | `96×256×256×64` | `0.341 ms` (`2.36 TF`, 10×) | `0.447 ms` (`1.80 TF`, cuBLAS) | `rel L2 = 1.48e-7` |
| `wgDNN` | Conv2D `3×3` + Bias + ReLU | `8×64→128 @ 56×56` | `1.442 ms` (`2.57 TF`) | `1.718 ms` (`2.15 TF`, `cuDNN 9`) | `rel L2 = 5.97e-7` |
| `wgDNN` | DepthwiseConv2D `3×3` | `16×128 @ 56×56` | `0.606 ms` (`84.8 GB/s`, 8×) | `0.853 ms` (`60.2 GB/s`, `cuDNN 9`) | `maxErr = 2.08e-7` |
| `wgDNN` | Online Safe Softmax (`vec4`) | `4096 × 1024` | `0.089 ms` (`376.5 GB/s`, 25×) | `0.095 ms` (`351.4 GB/s`, `cuDNN 9`) | `maxErr = 4.42e-10` |
| `wgDNN` | LayerNorm / RMSNorm | `4096 × 1024` | `0.184 ms` (`182.9 GB/s`, 20×) | `0.347 ms` (`96.8 GB/s`, PyTorch) | `maxErr = 9.36e-8` |
| `wgDNN` | MaxPool2D `2×2` (+ argmax) | `16×64 @ 56×56` | `0.069 ms` (`233.3 GB/s`, 40×) | `0.269 ms` (`59.8 GB/s`, `cuDNN 9`) | `maxErr = 0` |
| `wgDNN` | Causal FlashAttention-2 (`1K`) | `4×8×1024×64` | `2.490 ms` (`1.72 TF`, 2×) | `4.621 ms` (CUTLASS `MEM_EFF`*) | `rel L2 = 2.30e-8`, `32 MiB` |
| `wgDNN` | Causal FlashAttention-2 (`4K` / `8K`) | `4×8×{4096,8192}×64` | `47.35` / `91.46 ms` (`3.01 TF`) | Materialized scores `2` / `8 GiB` | `rel L2 = 4.35e-9` / `2.14e-9`, `256 MiB` |
| `wgGRAPH` | Frontier BFS (fixed-depth / dynamic) | `262K` V / `1.8M` E | `0.623 ms` / `50.2 ms` | `0.488 ms` / `2.69 ms` | `0` mismatches / `262,144` V |
| `wgGRAPH` | PageRank $M^T$ `SELL-32` + teleport (30 it) | `262K` V / `1.8M` E | `1.922 ms` (`28.3 GE/s`, 3×) | `4.673 ms` (`11.6 GE/s`) | `rel L2 = 2.42e-7` vs FP64, `Σ=1.0000` |
| `wgGRAPH` | Shiloach–Vishkin CC + Triangles + Jaccard | `4K` V / `4` comps | `0.152 ms` (25×) | `0.283 ms` | `4/4` comps, `4096/4096` tris |
| `wgSPATIAL` | Morton + Karras LBVH (double-buf refit) | `65,536` 3D pts | `1.475 ms` (`44.4 Mpts/s`, 6×) | `1.719 ms` (`38.1 Mpts/s`) | Race-free ping-pong waves |
| `wgSPATIAL` | Exact LBVH `k=8` k-NN | `65K × 65K` 3D | `3.531 ms` (`18.6 Mq/s`, 4×) | `7.051 ms` (`9.3 Mq/s`) | `100%` recall (`1,024` checks) |
| `wgSPATIAL` | Point-in-Polygon (64V) + Haversine | `1,048,576` pts | `0.465 ms` (`2,254 Mpts/s`, 10×) | `0.557 ms` (`1,884 Mpts/s`) | `0` diffs; Haversine `2.8 m` err |

</details>

## Documentation

- [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) — Browser JS/TS and Rust `wgpu` setup, NumPy/SciPy/CUDA mapping, and common WebGPU pitfalls.
- [`docs/THINKING_IN_GPU.md`](docs/THINKING_IN_GPU.md) — Patterns for restructuring CPU scientific loops (AoS→SoA batching, selective `df64`, `SELL-32`, level-sets, low-rank subspace solvers, VRAM residency).
- [`docs/THREEJS_INTEGRATION.md`](docs/THREEJS_INTEGRATION.md) — Sharing a `GPUDevice` and storage buffers/textures with `Three.js` `WebGPURenderer`.
- [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) — SDK encoders, Rust helpers, and shader catalog.
- [`examples/index.html`](examples/index.html) — 11 standalone runnable browser examples.
- [`THE_WEBGPU_JOURNEY.md`](THE_WEBGPU_JOURNEY.md) — Full M0–M10 benchmark notes and architecture log.

## Repository layout

```text
├── README.md
├── THE_WEBGPU_JOURNEY.md   # Full M0–M10 benchmark tables and notes
├── docs/                   # Guides, API reference, and module parity specs
├── shaders/                # 78 pure-WGSL shaders (core, blas, solver, sparse, fft, rand, tensor, dnn, graph, spatial, demos)
├── sdk/                    # Zero-dependency JS/TS SDK and tests
├── rust/                   # Native Rust wgpu crate sharing ../shaders + naga validation tests
├── examples/               # 11 standalone runnable HTML/JS examples
├── web/                    # Local Bun server and interactive benchmark/demo pages
└── benchmarks/             # CUDA oracle benchmarks and recorded RTX 2070 WebGPU JSON outputs
```
