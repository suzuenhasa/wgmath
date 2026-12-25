# `wgTENSOR` — Complete NVIDIA `cuTENSOR` 2.0 Parity Specification for WebGPU

> **Reference Oracle Audited:** Official NVIDIA `cuTENSOR` 2.0 API (`cutensorCreateContraction`, `cutensorContract`, `cutensorPermute`, `cutensorReduce`, `cutensorElementwiseBinaryExecute`, `cutensorElementwiseTrinaryExecute`) + CUDA `cublasSgemm` / PyTorch `torch.einsum` ground-truth oracle on RTX 2070.
> **Target Backends:** Pure WGSL running identically on **Browser WebGPU (TS/JS)** and **Native Rust `wgpu`** (NVIDIA, AMD, Intel, Apple Silicon Metal) — powered by **`wgBLAS`** (`SGEMM` / `df64 GEMM`) for peak tensor contraction TFLOPS!

---

## 1. What Real NVIDIA `cuTENSOR` 2.0 Actually Contains

NVIDIA `cuTENSOR` generalizes BLAS from 2D matrices to **arbitrary N-dimensional tensors** (up to rank 8+) with arbitrary strides, index permutations, reductions, and Einstein-summation (`einsum`) contractions — using a clean 3-stage plan/execute architecture:

| `cuTENSOR` 2.0 Primitive | Mathematical Operation | `wgTENSOR` Parity Strategy |
|---|---|---|
| **`cutensorPermute`** | Arbitrary N-D axis transposition & stride re-layout: $B_{\pi(i_0,\dots,i_{r-1})} = \alpha\,\text{op}(A_{i_0,\dots,i_{r-1}})$ | **Tier 1:** General rank-1..8 coalesced WGSL permuter with **2D SMEM-tiled fast-path** when the fastest axis changes (eliminates uncoalesced DRAM writes → 80%+ peak `448 GB/s`!). |
| **`cutensorElementwiseBinary` / `Trinary`** | Broadcasted & permuted elementwise ops: $D = \text{op}(\alpha A, \beta B, \gamma C)$ with fused activations (`add`, `mul`, `fma`, `max`, `min`, `relu`, `gelu`, `silu`, `sigmoid`, `tanh`). | **Tier 1:** Single-dispatch N-D strided broadcast kernel (supports NumPy/PyTorch broadcasting + fused unary/binary/trinary ops with zero intermediate buffers!). |
| **`cutensorReduce`** | Reduce arbitrary subset of modes of an N-D tensor (`sum`, `mean`, `max`, `min`, `sumSq`, `L2`, `prod`) with optional **`df64` Knuth TwoSum accumulation**! | **Tier 1:** 2-stage workgroup-reduced general mode reducer (1 workgroup per output slice when inner dim is large, tiled across output when small) — exact 14-digit `df64` reduction prevents catastrophic cancellation! |
| **`cutensorContract`** (`einsum`!) | General Einstein summation contraction: $D_{\text{out}} = \alpha \sum_{\text{contracted}} A_{\text{modes}_A} B_{\text{modes}_B} + \beta C_{\text{out}}$ (including **batched contractions**, outer products, trace, bilinear forms, multi-head projections!). | **Tier 1 — TTGT Engine on `wgBLAS`!** Parses arbitrary Einstein strings (`"bij,bjk->bik"`, `"bhqd,bhkd->bhqk"`, `"ijkl,klmn->ijmn"`, `"bchw,ocrs->..."`), automatically classifies modes into `(Batch, Free-M, Free-N, Contracted-K)`, permutes only when non-contiguous (`cutensorPermute`), runs our **4.4+ TFLOPS tiled `wgBLAS` GEMM / Batched GEMM** (or `df64_gemm`!), and unpermutes! Plus a **Direct Fused Small-K Contraction** kernel for tiny inner dimensions! |

---

## 2. Exact API Architecture & Semantics Parity

`wgTENSOR` supports BOTH:
1. **Explicit `cuTENSOR` 2.0 Plan/Execute API** (`createTensorDesc`, `planPermute`, `planReduce`, `planContract`, `execute`) for zero-allocation hot loops, AND
2. **High-Level `einsum(expr, A, B, opts)` Ergonomic API** (e.g. `wg.tensor.einsum("bij,bjk->bik", descA, descB, ...)`) that compiles & caches the contraction plan automatically!

### Supported Tensor Ranks, Types & Strides
- **Ranks:** `1D` through `8D` (arbitrary shape & arbitrary non-negative strides, supporting zero-stride NumPy broadcasting!).
- **Data Types:** `f32` (default) and **`df64`** (`vec2<f32>` extended precision for quantum chemistry / tensor networks / ill-conditioned physics contractions!).

---

## 3. Complete Function-by-Function Parity Matrix

### Tier 1 — Complete `cuTENSOR` 2.0 Core (Milestone 8)

| `wgTENSOR` API | NVIDIA `cuTENSOR` 2.0 Equivalent | Math & Purpose | WGSL GPU Algorithm |
|---|---|---|---|
| **`permute`** | `cutensorPermute` | General N-D transpose (`NCHW ↔ NHWC`, `BHSD ↔ BSHD`, 4D tensor index swaps) with scaling $\alpha$. | **Fast-path 32×32 SMEM padded tile** when inner-most axes swap (zero bank conflicts, coalesced reads & writes!) + general rank-8 index decoder for arbitrary permutations. |
| **`elementwiseBinary` / `Trinary`** | `cutensorElementwiseBinaryExecute` / `TrinaryExecute` | Broadcasted N-D `add`, `sub`, `mul`, `div`, `fma`, `max`, `min`, `pow`, plus fused `ReLU`/`GELU`/`SiLU`/`Tanh` activations. | Fast integer divmod stride decomposition (up to rank 8) with zero-stride broadcast support. |
| **`reduce`** | `cutensorReduce` | Arbitrary-axis reduction (`sum`, `mean`, `max`, `min`, `l2`, `var`) across any subset of modes (`keepdims` optional). | Permute-free strided reduction with **workgroup shared-memory tree reduction** + **`df64` Knuth TwoSum accumulator** so reducing millions of elements stays accurate to `< 1e-13`! |
| **`contract` (`einsum`)** | `cutensorContract` | Arbitrary N-D Einstein summation contraction $D = \alpha (A \times B) + \beta C$, including **batched contractions** (`b` modes) & **multi-mode contractions** (`kl` modes)! | **TTGT (`Transpose-Transpose-GEMM-Transpose`)** orchestrated automatically on top of **`wgBLAS` `sgemm_v2_tiled` / `batched_sgemm` / `df64_gemm`** (skipping any transpose that is already contiguous!) + **Direct Fused 3D/4D Contraction** for small `K ≤ 32`. |
| **`batchedGemm`** | *(cuBLAS `gemmStridedBatched` / batched `cuTENSOR`)* | Strided Batched `C[b] = α A[b]·B[b] + β C[b]` with optional transpose flags `(transA, transB)`. | 3D-dispatched (`grid.z = batch`) register-tiled `64×64` shared-memory GEMM — powers BOTH `wgTENSOR` batched contractions AND `wgDNN` Multi-Head Attention! |

---

## 4. Exact Parity Acceptance Tests (Milestone 8 Gate)

Validated against **FP64 CPU reference** AND **CUDA RTX 2070 Oracle** (`cublasSgemmStridedBatched` + CUDA N-D permute/reduce):

| Routine | Benchmark Shape | Accuracy Target | Performance Target (RTX 2070) |
|---|---|---|---|
| **`permute` (4D `NCHW → NHWC`)** | `64 × 64 × 64 × 64` (`16.8M` floats = `67 MB`) | **Exact `0.0` error** | **≥ 240–340 GB/s** (SMEM-tiled coalesced!) |
| **`elementwiseTrinary` (Broadcast FMA)** | `[32, 64, 64, 64]` + `[1, 64, 1, 1]` bias + residual | `rel_L2 < 1e-7` | **≥ 300 GB/s** (memory-bound peak!) |
| **`reduce` (Multi-Axis Sum + `df64`)** | `[64, 64, 64, 64]` → `[64, 64]` | `f32`: `< 1e-6`; **`df64`: `< 1e-13`** | **≥ 250 GB/s** |
| **`contract` (`"ijkl,klmn->ijmn"` 4D Quantum/Physics)** | `[16, 16, 32, 32] × [32, 32, 16, 16]` (`256×1024 × 1024×256` + permute) | `rel_L2 < 1e-6` | **≥ 3.0–4.2 TFLOPS** (via `wgBLAS` TTGT!) |
| **`contract` Batched (`"bhqd,bhkd->bhqk"`)** | `[8, 12, 256, 64] × [8, 12, 256, 64]` (96 batches!) | `rel_L2 < 1e-6` | **≥ 2.5–3.8 TFLOPS** (`≥ 60%` of cuBLAS strided batched!) |
