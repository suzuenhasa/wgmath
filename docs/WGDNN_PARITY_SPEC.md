# `wgDNN` — Complete NVIDIA `cuDNN` Parity Specification for WebGPU

> **Reference Oracle Audited:** Official NVIDIA `cuDNN 8` headers (`/usr/include/cudnn_ops_infer.h`, `cudnn_cnn_infer.h`, `cudnn_adv_infer.h`, `cudnn_ops_train.h`, `cudnn_cnn_train.h`) + `libcudnn.so.8` on RTX 2070.
> **Target Backends:** Pure WGSL running identically on **Browser WebGPU (TS/JS)** and **Native Rust `wgpu`** (NVIDIA, AMD, Intel, Apple Silicon Metal) — enabling **zero-dependency browser AI inference, scientific neural operators (FNO / U-Net / PINNs), AND in-browser backpropagation/fine-tuning** powered by `wgBLAS` + `wgTENSOR`!

---

## 1. What Real NVIDIA `cuDNN` Actually Contains

Real `cuDNN` provides the core GPU primitives for deep learning, computer vision, transformers, and neural physics surrogates:

| `cuDNN` Subsystem | Official Headers Audited | `wgDNN` Parity Strategy |
|---|---|---|
| **Convolutions (2D, Grouped, Depthwise, Dilated + Backward!)** | `cudnnConvolutionForward`, `cudnnConvolutionBiasActivationForward`, `cudnnConvolutionBackwardData`, `cudnnConvolutionBackwardFilter` | **Tier 1:** Explicit & implicit **Im2Col + `wgBLAS` tiled `SGEMM`** (reusing our `4.4 TFLOPS` GEMM!), dedicated **Fused Depthwise `Conv2D`** (`var<workgroup>` halo tile for MobileNet/ConvNeXt!), **Col2Im** for `BackwardData`, and GEMM-based `BackwardFilter`! |
| **Multi-Head FlashAttention-2** | `cudnnMultiHeadAttnForward` / cuDNN 9 SDPA FlashAttention | **Tier 1 (Crown Jewel!):** Pure WGSL **Tiled FlashAttention-2** (`Q Kᵀ / √d → online safe-softmax → V`) with `var<workgroup>` `Br × Bc` tiling + causal mask support — **$O(N)$ VRAM** (zero `N × N` attention matrix allocated!)! |
| **Normalization Layers** | `cudnnBatchNormalizationForwardInference/Training`, `cudnnNormalizationForward` (`LayerNorm`, `RMSNorm`, `GroupNorm`) | **Tier 1:** Single-pass **Welford / parallel workgroup variance reduction** for `LayerNorm` & `RMSNorm` (exact Transformer/LLM blocks!) + spatial `BatchNorm2D` (inference & training backward!). |
| **Softmax & LogSoftmax** | `cudnnSoftmaxForward` / `Backward` (`ACCURATE`, `LOG`) | **Tier 1:** Numerically-stable **Online Safe-Softmax** (`max` + `sum(exp(x - max))` in `var<workgroup>`, zero overflow/underflow!) + exact `SoftmaxBackward`! |
| **Pooling (2D Max & Average + Backward)** | `cudnnPoolingForward` / `Backward` | **Tier 1:** `MaxPool2D` (with argmax indices for exact backward!) & `AvgPool2D` (inclusive/exclusive padding modes) + `GlobalAvgPool2D`. |
| **Activations & Gated MLPs** | `cudnnActivationForward` / `Backward` | **Tier 1:** `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU` (exact & tanh approx), `SiLU`/`Swish`, and **Fused `SwiGLU`** (`SiLU(gate) * up`) + exact derivatives! |

---

## 2. Exact API Architecture & Layout Parity

- **Layouts:** Supports **both `NCHW` (PyTorch / cuDNN default) and `NHWC`** (via `wgTENSOR` zero-overhead permutation when needed).
- **Zero-Allocation Hot Loop:** All descriptors (`Conv2dDesc`, `Pool2dDesc`, `AttnDesc`) expose workspace queries (`im2colBytes`) so callers can pre-allocate scratchpads once and run 60 FPS live vision/neural-physics inference with **0 GC pauses**.
- **Training-Ready:** Includes backward passes (`conv2dBackwardData`, `conv2dBackwardFilter`, `softmaxBackward`, `layerNormBackward`, `activationBackward`) + AdamW optimizer step so small models & neural surrogates (PINNs, LoRA adapters, style transfer) can **train directly in the browser on user data with zero upload!**

---

## 3. Complete Function-by-Function Parity Matrix

### Tier 1 — Full Core `cuDNN` + FlashAttention-2 Parity (Milestone 9)

| `wgDNN` API | NVIDIA `cuDNN` Equivalent | Math & Purpose | WGSL GPU Algorithm |
|---|---|---|---|
| **`conv2dForward` (+ Bias & Activation)** | `cudnnConvolutionBiasActivationForward` | General 2D Conv (`stride`, `pad`, `dilation`, `groups`) with fused bias & ReLU/GELU/SiLU. | **Im2Col → `wgBLAS` `sgemm_v2_tiled` → Fused Bias+Act** (hits multi-TFLOPS on large channel counts!) + dedicated **SMEM-tiled Depthwise Conv2D** (`groups == C`) avoiding Im2Col completely! |
| **`conv2dBackwardData` & `conv2dBackwardFilter`** | `cudnnConvolutionBackwardData` / `Filter` | Exact input gradient `dX` and weight gradient `dW` for CNN training/backprop! | `dW = dY_mat · Im2Col(X)ᵀ` via `wgBLAS` GEMM; `dX = Col2Im(Wᵀ · dY_mat)` via parallel race-free gather `col2im` (zero float atomics!). |
| **`flashAttentionForward`** | `cudnnMultiHeadAttnForward` / cuDNN SDPA | Scaled Dot-Product Attention $\text{softmax}(Q K^T / \sqrt{d} + M) V$ (causal & full). | **Tiled FlashAttention-2** in `var<workgroup>`: streams `K, V` blocks (`Bc = 32`), maintains running `(m_i, l_i, O_i)` in registers per query row — **never materializes the $N \times N$ score matrix!** |
| **`layerNorm` & `rmsNorm`** | `cudnnNormalizationForward` | Transformer `LayerNorm(x)` & LLaMA/Mistral `RMSNorm(x)` with affine `(γ, β)`. | 1 workgroup (`256` threads) per token/row computing parallel mean/variance in `var<workgroup>` + fused affine write in 2 passes over SMEM/VRAM. |
| **`batchNorm2d`** | `cudnnBatchNormalizationForwardInference` | Spatial per-channel `(x - μ) / √(σ² + ε) · γ + β`. | Coalesced `NCHW` 1D kernel with pre-folded scale/shift. |
| **`softmax` & `logSoftmax`** | `cudnnSoftmaxForward` (`ACCURATE` / `LOG`) | Numerically-stable row-wise `softmax` / `log_softmax` + `softmaxBackward`. | 1 workgroup per row computing parallel `(max, sum_exp)` tree reduction in `var<workgroup>`. |
| **`pool2d`** | `cudnnPoolingForward` (`MAX` / `AVG`) | 2D Max Pooling (with argmax mask) & Average Pooling (`stride`, `pad`, `kernel`). | Coalesced per-output-pixel window kernel. |
| **`activation`** | `cudnnActivationForward` / `Backward` | `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, `SwiGLU`. | Coalesced `vec4<f32>` vectorized elementwise compute pass. |

---

## 4. Exact Parity Acceptance Tests (Milestone 9 Gate)

Validated against **real compiled `libcudnn.so.8`** on RTX 2070 AND FP64 CPU reference:

| Routine | Benchmark Shape | Accuracy Target (`f32`) | Performance Target vs `libcudnn.so.8` (RTX 2070) |
|---|---|---|---|
| **`conv2dForward` (ResNet-50 `3×3` layer)** | `N=16, C_in=64, C_out=128, H=56, W=56, K=3×3` | `rel_L2 < 1e-6` | **≥ 2.5–3.8 TFLOPS** (≥ 50–70% of cuDNN FP32!) |
| **`depthwiseConv2d` (MobileNet/ConvNeXt `3×3`/`5×5`)** | `N=16, C=128, H=56, W=56, K=3×3` | `rel_L2 < 1e-6` | **≥ 220 GB/s** (SMEM halo tile!) |
| **`flashAttentionForward` (Causal & Full)** | `B=4, H=8, Seq=1024, D=64` | `rel_L2 < 5e-6` vs naive FP64 | **≥ 1.5–2.8 TFLOPS**, **0 `N×N` VRAM!** |
| **`layerNorm` / `rmsNorm`** | `4096 × 1024` tokens | `rel_L2 < 1e-6` | **≥ 260–340 GB/s** |
| **`softmax`** | `4096 × 1024` (and `4096 × 4096`) | `rel_L2 < 1e-6`, `|sum - 1| < 1e-6` | **≥ 260–350 GB/s** |
| **`conv2dBackwardData` + `Filter`** | `N=4, C_in=32, C_out=64, H=28, W=28, K=3×3` | `rel_L2 < 1e-5` vs finite-diff & FP64 ref | Full end-to-end gradient parity! |
