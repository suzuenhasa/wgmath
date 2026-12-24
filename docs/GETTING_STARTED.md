# Getting Started with `wgnum`

> **Zero-dependency, cross-vendor GPU numerics** (`wgBLAS` · `wgSOLVER` · `wgSPARSE` · `wgFFT` · `wgThrust` · `df64`) running from the **exact same 52 pure-WGSL shaders** in WebGPU browsers (Chrome, Edge, Safari/Firefox WebGPU) and native Rust `wgpu` (NVIDIA, AMD, Intel, Apple Silicon).

If you are coming from **NumPy, SciPy, MATLAB, R, or Fortran** and want to understand *how* to reshape CPU scientific workloads so they fly on a GPU, read **[Thinking in GPU: A Scientist's Guide](THINKING_IN_GPU.md)** right alongside this page!

---

## 1. The 4-Step `wgnum` Mental Model

Unlike NumPy (where every call runs synchronously on CPU and allocates a new array), GPUs are asynchronous batch processors connected over PCIe / unified memory. Every `wgnum` program follows **4 clean steps**:

1. **Acquire an optimal device once** (`requestOptimalDevice()` unlocks full adapter buffer sizes and optional `timestamp-query` / `subgroups` / `shader-f16`).
2. **Upload inputs once** into `GPUBuffer`s (`GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST`).
3. **Encode one or many compute passes** onto a single `GPUCommandEncoder` (`wg.blas.*`, `wg.solver.*`, `wg.sparse.*`, `wg.fft.*`) and submit once (`device.queue.submit([encoder.finish()])`) — **zero CPU stalls between stages!**
4. **Read back only the final result** via a staging `MAP_READ` buffer (or render it straight from VRAM without ever touching the CPU!).

---

## 2. Coming from NumPy / SciPy / MATLAB / CUDA?

| What you call on CPU / CUDA | `wgnum` Equivalent | Key Difference to Know |
|---|---|---|
| `np.matmul(A, B)` / `cublasSgemm` | `wg.blas.encodeSgemm(...)` | Row-major `f32` (`ldA/B/C` multiples of 4 for `vec4` fast path) |
| `np.matmul(A64, B64)` / `cublasDgemm` | `wg.blas.encodeDf64Gemm(...)` | Pack FP64 inputs with `packDf64Array()`; **auto-probes FMA canary** & falls back to Dekker if driver lacks fused FMA! |
| `for i: scipy.linalg.cholesky(A[i])` / `cusolverDnSpotrfBatched` | `wg.solver.encodePotrfBatched16(...)` | Solves **100,000 × `16×16`** SPD matrices in **1.38 ms** (out-of-place `A -> L`) |
| `for i: np.linalg.svd(A[i])` / `cusolverDnSgesvdjBatched` | `wg.solver.encodeGesvdjBatched16(...)` | Solves **10,000 × `16×16`** SVDs in **4.00 ms** (fits 60 FPS!) |
| `for i: np.linalg.eigh(A[i])` / `cusolverDnSsyevjBatched` | `wg.solver.encodeSyevjBatched16(...)` | Symmetric eigendecomposition of thousands of `16×16` matrices |
| `scipy.sparse.linalg.eigsh(A, k=16)` (SmartPCA!) | `solver/subspace_ops_32.wgsl` + `encodeSyevj32` | BLAS-3 subspace iteration: `2048×2048` Top-16 in **24.4 ms** |
| `sklearn.utils.extmath.randomized_svd` / `cusolverDnXgesvdr` | `solver/subspace_ops_32.wgsl` + `encodeGesvdj32` | Rank-16 SVD of `1024×1024` in **19.0 ms** (`62×` vs full `Sgesvd`) |
| `A @ x` (SciPy CSR) / `cusparseSpMV` | `csrToSell32(...)` + `wg.sparse.encodeSpmvSell(...)` | Convert CSR → `SELL-32` once on host for **`332 GB/s`** coalesced GPU reads |
| `for i: scipy.linalg.solve_banded(...)` / `cusparseSgtsv2StridedBatch` | `wg.sparse.encodeGtsvBatched64(...)` | Pack tridiagonal bands in **SoA** (`row * batch + sys`) for **`250,829 kSys/s`**! |
| `scipy.sparse.linalg.spsolve_triangular` / `IC(0)` | `analyzeLevelSets(...)` + `sparse/spsv_levelset.wgsl` / `ic0_levelset.wgsl` | Deadlock-free topological DAG waves (safe on Apple Metal / DX12 / Vulkan!) |
| `np.fft.fft` / `cufftExecC2C` | `wg.fft.encodeFft1dC2C(...)` | Single-pass `<= 16 KB` SMEM (`64..2048`), 5-barrier Radix-4 at `1024` |
| `np.fft.rfft` / `irfft` / `cufftExecR2C` | `wg.fft.encodeFft1dR2C(...)` / `encodeFft1dC2R(...)` | Packs `N` reals (`<= 4096`) into `N/2` complex — **2× faster, half memory** |
| `np.fft.fft2` / `cufftPlan2d` | `encodeFft1dC2C` + `encodeTranspose2d` | `1024×1024` 2D complex FFT in **0.282 ms** (`67.8%` of `cuFFT 2D`) |
| `np.fft.fft` (FP64) / `cufftExecZ2Z` | `buildDf64FftTwiddles(n)` + `wg.fft.encodeFft1dDf64(...)` | **`9.56e-15`** error with zero `f64` hardware (**1.23× faster than `cuFFT Z2Z`**!) |

---

## 3. Browser JavaScript / TypeScript Quickstart

### Minimal Helper: Upload & Readback Buffers

WebGPU requires explicit `usage` flags when allocating buffers. Keep these two tiny helpers handy:

```js
import { requestOptimalDevice, createWgNum } from "./sdk/index.js";

function uploadStorage(device, typedArray, extraUsage = 0) {
  const buf = device.createBuffer({
    size: Math.max(4, typedArray.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
  });
  device.queue.writeBuffer(buf, 0, typedArray);
  return buf;
}

async function readbackBuffer(device, srcBuf, byteLength, TypedArrayCtor = Float32Array) {
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(srcBuf, 0, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new TypedArrayCtor(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return copy;
}
```

---

### Example 1: Solve 100,000 Independent Tridiagonal Systems (`gtsv2`) in < 0.5 ms

*Use cases: Satellite time-series Whittaker smoothing, 1D implicit thermal diffusion (`LunarIce`), hair/strand physics, cubic splines.*

> **Crucial GPU Layout Rule:** Pack `dl`, `d`, `du`, `rhs`, and `x` in **Structure-of-Arrays (SoA)**: `index(row, sys) = row * batch + sys` (NOT `sys * m + row`!). See [Thinking in GPU §1](THINKING_IN_GPU.md#1-batch-everything-and-flip-aos--soa).

```js
const { device } = await requestOptimalDevice();
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

const m = 64;        // rows per system (<= 64)
const batch = 100000;
const n = m * batch;

// Build SoA tridiagonal bands: -1 * x[r-1] + 4 * x[r] - 1 * x[r+1] = rhs[r]
const dl = new Float32Array(n).fill(-1.0);
const d  = new Float32Array(n).fill(4.0);
const du = new Float32Array(n).fill(-1.0);
const rhs = new Float32Array(n).fill(1.0);
// Zero boundary sub/super-diagonals
dl.fill(0.0, 0, batch);
du.fill(0.0, (m - 1) * batch, n);

const bufDl  = uploadStorage(device, dl);
const bufD   = uploadStorage(device, d);
const bufDu  = uploadStorage(device, du);
const bufRhs = uploadStorage(device, rhs);
const bufX   = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

const enc = device.createCommandEncoder();
const uniformBuf = await wg.sparse.encodeGtsvBatched64(enc, {
  m, batch, dl: bufDl, d: bufD, du: bufDu, rhs: bufRhs, x: bufX,
});
device.queue.submit([enc.finish()]);

const xOut = await readbackBuffer(device, bufX, n * 4);
uniformBuf.destroy();
console.log("System 0, row 0..3:", xOut[0], xOut[batch], xOut[2 * batch], xOut[3 * batch]);
```

---

### Example 2: 14-Digit Double-Float (`df64`) Matrix Multiply — Automatic FMA/Dekker Safety!

*Use cases: Ill-conditioned normal equations, orbital covariance propagation, population-genetics `G_pool` covariance matrices, anything where `f32` loses accuracy.*

```js
import { requestOptimalDevice, createWgNum, packDf64Array, unpackDf64Array } from "./sdk/index.js";

const { device } = await requestOptimalDevice();
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

// Optional: inspect what the automatic startup canary detected on this GPU/driver!
const caps = await wg.detectDf64Capabilities();
console.log("Driver df64 mode:", caps.hasFusedFma ? "Hardware FMA" : "Automatic Dekker Fallback");

const M = 256, N = 256, K = 256;
const aF64 = Float64Array.from({ length: M * K }, (_, i) => Math.sin(i * 0.12345678901234));
const bF64 = Float64Array.from({ length: K * N }, (_, i) => Math.cos(i * 0.98765432109876));

// Pack each float64 into [hi, lo] f32 pairs (~48-bit mantissa = ~14.4 decimal digits!)
const bufA = uploadStorage(device, packDf64Array(aF64));
const bufB = uploadStorage(device, packDf64Array(bF64));
const bufC = device.createBuffer({ size: M * N * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

const enc = device.createCommandEncoder();
// Omit `useFma` -> automatically uses hardware FMA if verified, Dekker if unfused (e.g. SwiftShader)!
const u = await wg.blas.encodeDf64Gemm(enc, { M, N, K, A: bufA, B: bufB, C: bufC });
device.queue.submit([enc.finish()]);

const cDf64 = await readbackBuffer(device, bufC, M * N * 8);
const cF64 = unpackDf64Array(cDf64); // Float64Array matching CPU FP64 to ~1e-14!
u.destroy();
```

---

### Example 3: Fast Real-to-Complex (`R2C`) & `C2R` Batched 1D FFT (`wgFFT`)

*Use cases: Genetics admixture dating (`DATES`), audio/RF spectrograms, astronomy periodograms, fast 1D convolution.*

```js
const n = 4096;       // real samples per signal (power of 2, 64..4096)
const batch = 1024;   // 1,024 independent signals simultaneously!
const realData = new Float32Array(n * batch);
for (let i = 0; i < realData.length; i++) realData[i] = Math.sin(i * 0.05);

const bufIn   = uploadStorage(device, realData);
const bufSpec = device.createBuffer({ size: (n / 2 + 1) * batch * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
const bufBack = device.createBuffer({ size: n * batch * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

const enc = device.createCommandEncoder();
const uFwd = await wg.fft.encodeFft1dR2C(enc, { n, batch, input: bufIn, output: bufSpec });
const uInv = await wg.fft.encodeFft1dC2R(enc, { n, batch, input: bufSpec, output: bufBack });
device.queue.submit([enc.finish()]);

const roundTrip = await readbackBuffer(device, bufBack, n * batch * 4);
// roundTrip matches realData to ~6e-7 relative L2 error!
uFwd.destroy(); uInv.destroy();
```

---

### Example 4: Sparse Matrix-Vector Multiply via CUDA 12/13 `SELL-32`

*Use cases: 3D finite-element/finite-difference PDEs, iterative solvers (`PCG`/`BiCGSTAB`), graph analytics.*

```js
import { csrToSell32 } from "./sdk/index.js";

// Convert standard CSR (rowPtr, colIdx, vals) ONCE on host -> warp-coalesced SELL-32!
const sell = csrToSell32(rows, rowPtr, colIdx, vals);

const bufSliceOff = uploadStorage(device, sell.sliceOff);
const bufColIdx   = uploadStorage(device, sell.sellCol);
const bufVals     = uploadStorage(device, sell.sellVal);
const bufX        = uploadStorage(device, xVec);
const bufY        = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

const enc = device.createCommandEncoder();
const u = await wg.sparse.encodeSpmvSell(enc, {
  rows: sell.rows,
  numSlices: sell.numSlices,
  sliceOff: bufSliceOff,
  colIdx: bufColIdx,
  vals: bufVals,
  x: bufX,
  y: bufY,
});
device.queue.submit([enc.finish()]);
const yOut = await readbackBuffer(device, bufY, rows * 4);
u.destroy();
```

---

## 4. Native Rust `wgpu` Quickstart

The `rust/` crate embeds the **exact same 52 `.wgsl` files** via `include_str!` with zero runtime dependencies, plus matching host helpers (`f64_to_df64`, `build_df64_fft_twiddles`, `csr_to_sell32`, `analyze_level_sets`):

```toml
# Cargo.toml
[dependencies]
wgnum = { path = "../wgnum/rust" }
wgpu = "24"
```

```rust
use wgnum::{analyze_level_sets, build_df64_fft_twiddles, core, csr_to_sell32, fft, solver};

// 1. Load any pure-WGSL shader verbatim into wgpu:
let svd_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgnum_gesvdj_16"),
    source: wgpu::ShaderSource::Wgsl(solver::GESVDJ_BATCHED_16.into()),
});

// 2. Compose df64 shaders with the shared core/df64.wgsl library:
let df64_fft_src = core::compose_df64(fft::FFT_1D_DF64_BODY);
let df64_fft_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgnum_fft_1d_df64"),
    source: wgpu::ShaderSource::Wgsl(df64_fft_src.into()),
});

// 3. Prepare exact FP64-split twiddles, SELL-32 sparse layout, or DAG level-sets:
let twiddles = build_df64_fft_twiddles(1024);
let sell = csr_to_sell32(rows, &row_ptr, &col_idx, &vals);
let schedule = analyze_level_sets(rows, &lower_row_ptr, &lower_col_idx);
```

Run the built-in `naga` validator test suite at any time to confirm all 52 `.wgsl` shaders parse and validate cleanly:
```bash
cd rust && cargo test
```

---

## 5. Five WebGPU Gotchas Every New User Should Know

1. **Always check validation errors during development:** Wrap pipeline/bind-group creation in `device.pushErrorScope("validation")` → `const err = await device.popErrorScope()` so WebGPU tells you immediately if a buffer size, alignment, or usage flag is wrong.
2. **Never alias the same `GPUBuffer` as both `read` and `read_write` in one compute pass:** WebGPU strictly forbids binding the same buffer read-only and read-write simultaneously in a single pass. Always use separate input and output buffers (or ping-pong `bufA` / `bufB`).
3. **Destroy temporary uniform buffers — or better, reuse them in hot loops:** The `encode*` convenience wrappers return the uniform `GPUBuffer` they created so you can `.destroy()` it after `submit()`. Inside a 60 FPS loop or 100-iteration solver, pre-allocate your uniform buffers once and call `device.queue.writeBuffer(...)` instead of allocating per frame!
4. **Never allocate/readback inside an iteration loop:** Keep `x`, `r`, `p`, `z` resident in VRAM for the entire solve (like our zero-CPU-sync `PCG` / `BiCGSTAB` and `syevdx` / `gesvdr` pipelines!) and only `mapAsync` at the very end.
5. **Respect `device.limits.maxBufferSize`:** Default WebGPU limits are conservative (`128 MB` binding / `16 KB` workgroup storage). Always use `requestOptimalDevice()` (which unlocks up to `2 GB` on desktop GPUs) — and note that every `wgnum` core shader is designed to fit comfortably inside `16–24 KB` workgroup memory so it remains portable across desktop, laptop, and Apple Silicon!
