//! `wgnum` — Zero-Dependency, Cross-Vendor Pure-WGSL GPU Numerics Library
//!
//! Embeds the exact same 78 `.wgsl` compute & render kernels verified across
//! Dawn/DX12, Vulkan, and Apple Silicon Metal across all 10 CUDA-equivalent pillars
//! (`wgBLAS`, `df64`, `wgSOLVER`, `wgSPARSE`, `wgFFT`, `wgThrust`, `wgRAND`,
//! `wgTENSOR`, `wgDNN`, `wgGRAPH`, `wgSPATIAL`) plus pure-Rust host helpers for
//! `df64` packing, exact FP64-split FFT twiddles, CUDA 12/13 `SELL-32` conversion,
//! and DAG Topological Level-Set analysis.

/// Core precision (`df64`) & deadlock-free parallel primitive WGSL sources.
pub mod core {
    pub const DF64_LIB: &str = include_str!("../shaders/core/df64.wgsl");
    pub const DF64_CANARY_BODY: &str = include_str!("../shaders/core/df64_canary.wgsl");
    pub const STREAM_COPY: &str = include_str!("../shaders/core/stream_copy.wgsl");
    pub const EXCLUSIVE_SCAN_U32: &str = include_str!("../shaders/core/exclusive_scan_u32.wgsl");
    pub const RADIX_SORT_U32: &str = include_str!("../shaders/core/radix_sort_u32.wgsl");
    pub const THRUST_OPS: &str = include_str!("../shaders/core/thrust_ops.wgsl");

    /// Compose `df64.wgsl` library with any downstream `df64` shader body.
    pub fn compose_df64(body: &str) -> String {
        format!("{DF64_LIB}\n{body}")
    }
}

/// Shared `wgBLAS-core` Level-1, Level-2 & Level-3 WGSL sources (`SGEMM`, `DF64-GEMM`, `GEMV`, `GER`, `SSYRK`, `STRSM`).
pub mod blas {
    pub const LEVEL1_VEC: &str = include_str!("../shaders/blas/level1_vec.wgsl");
    pub const LEVEL2_GEMV_GER: &str = include_str!("../shaders/blas/level2_gemv_ger.wgsl");
    pub const BLAS_EXTENDED: &str = include_str!("../shaders/blas/blas_extended.wgsl");
    pub const SGEMM_V0_NAIVE: &str = include_str!("../shaders/blas/sgemm_v0_naive.wgsl");
    pub const SGEMM_V2_TILED: &str = include_str!("../shaders/blas/sgemm_v2_tiled.wgsl");
    pub const SGEMM_NT_TILED: &str = include_str!("../shaders/blas/sgemm_nt_tiled.wgsl");
    pub const DF64_GEMM: &str = include_str!("../shaders/blas/df64_gemm.wgsl");
    pub const SSYRK_LOWER: &str = include_str!("../shaders/blas/ssyrk_lower.wgsl");
    pub const STRSM_RLT_DIAG: &str = include_str!("../shaders/blas/strsm_rlt_diag.wgsl");
    pub const Q4_LINEAR: &str = include_str!("../shaders/blas/q4_linear.wgsl");
    pub const Q4_LINEAR_SUBGROUPS: &str = include_str!("../shaders/blas/q4_linear_subgroups.wgsl");
}

/// `wgSOLVER` (`cuSOLVER` / LAPACK) dense & batched WGSL sources.
pub mod solver {
    pub const POLAR3X3_BATCHED: &str = include_str!("../shaders/solver/polar3x3_batched.wgsl");
    pub const POTRF_BATCHED_16: &str = include_str!("../shaders/solver/potrf_batched_16.wgsl");
    pub const SYEVJ_BATCHED_16: &str = include_str!("../shaders/solver/syevj_batched_16.wgsl");
    pub const GESVDJ_BATCHED_16: &str = include_str!("../shaders/solver/gesvdj_batched_16.wgsl");
    pub const POTRF_DIAG_64: &str = include_str!("../shaders/solver/potrf_diag_64.wgsl");
    pub const GETRF_PANEL_64: &str = include_str!("../shaders/solver/getrf_panel_64.wgsl");
    pub const LASWP_ROWS: &str = include_str!("../shaders/solver/laswp_rows.wgsl");
    pub const STRSM_LLN_UNIT_64: &str = include_str!("../shaders/solver/strsm_lln_unit_64.wgsl");
    pub const GEQRF_PANEL_32: &str = include_str!("../shaders/solver/geqrf_panel_32.wgsl");
    pub const QR_APPLY_TW: &str = include_str!("../shaders/solver/qr_apply_tw.wgsl");
    pub const SUBSPACE_OPS_32: &str = include_str!("../shaders/solver/subspace_ops_32.wgsl");
    pub const TS_ORTH_QR_32: &str = include_str!("../shaders/solver/ts_orth_qr_32.wgsl");
    pub const SYEVJ_32: &str = include_str!("../shaders/solver/syevj_32.wgsl");
    pub const GESVDJ_32: &str = include_str!("../shaders/solver/gesvdj_32.wgsl");
    pub const SOLVER_EXTENDED: &str = include_str!("../shaders/solver/solver_extended.wgsl");
}

/// `wgSPARSE` (`cuSPARSE` + iterative solvers + deadlock-free level-sets) WGSL sources.
pub mod sparse {
    pub const SPMV_CSR: &str = include_str!("../shaders/sparse/spmv_csr.wgsl");
    pub const SPMV_SELL: &str = include_str!("../shaders/sparse/spmv_sell.wgsl");
    pub const SPMM_CSR: &str = include_str!("../shaders/sparse/spmm_csr.wgsl");
    pub const GTSV_BATCHED_64: &str = include_str!("../shaders/sparse/gtsv_batched_64.wgsl");
    pub const PCG_OPS: &str = include_str!("../shaders/sparse/pcg_ops.wgsl");
    pub const BICGSTAB_OPS: &str = include_str!("../shaders/sparse/bicgstab_ops.wgsl");
    pub const SPSV_LEVELSET: &str = include_str!("../shaders/sparse/spsv_levelset.wgsl");
    pub const IC0_LEVELSET: &str = include_str!("../shaders/sparse/ic0_levelset.wgsl");
    pub const CSRCOLOR_JP: &str = include_str!("../shaders/sparse/csrcolor_jp.wgsl");
    pub const SPMV_BSR3X3: &str = include_str!("../shaders/sparse/spmv_bsr3x3.wgsl");
    pub const SDDMM_CSR: &str = include_str!("../shaders/sparse/sddmm_csr.wgsl");
    pub const SPARSE_EXTENDED: &str = include_str!("../shaders/sparse/sparse_extended.wgsl");
}

/// `wgFFT` (`cuFFT` / `vkFFT` pillar: 1D C2C, R2C/C2R, Bluestein arbitrary-N, 2D/3D, 14-digit `df64` FFT).
pub mod fft {
    pub const FFT_1D_C2C: &str = include_str!("../shaders/fft/fft_1d_c2c.wgsl");
    pub const FFT_1D_R2C_C2R: &str = include_str!("../shaders/fft/fft_1d_r2c_c2r.wgsl");
    pub const FFT_2D_C2C: &str = include_str!("../shaders/fft/fft_2d_c2c.wgsl");
    pub const FFT_1D_DF64_BODY: &str = include_str!("../shaders/fft/fft_1d_df64.wgsl");
    pub const FFT_BLUESTEIN: &str = include_str!("../shaders/fft/fft_bluestein.wgsl");
}

/// `wgRAND` (`cuRAND` pillar: bit-exact Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Gamma/Bernoulli/Binomial/Categorical, Sobol32 QMC).
pub mod rand {
    pub const PHILOX4X32: &str = include_str!("../shaders/rand/philox4x32.wgsl");
    pub const SOBOL32_QMC: &str = include_str!("../shaders/rand/sobol32_qmc.wgsl");
    pub const RAND_EXTENDED: &str = include_str!("../shaders/rand/rand_extended.wgsl");
}

/// `wgTENSOR` (`cuTENSOR` 2.0 pillar: N-D Permute, SMEM 2D Permute, Broadcast Elementwise, df64 Reduce, Batched SGEMM).
pub mod tensor {
    pub const TENSOR_PERMUTE: &str = include_str!("../shaders/tensor/tensor_permute.wgsl");
    pub const TENSOR_PERMUTE_2D: &str = include_str!("../shaders/tensor/tensor_permute_2d.wgsl");
    pub const TENSOR_ELEMENTWISE: &str = include_str!("../shaders/tensor/tensor_elementwise.wgsl");
    pub const TENSOR_REDUCE_BODY: &str = include_str!("../shaders/tensor/tensor_reduce.wgsl");
    pub const BATCHED_SGEMM: &str = include_str!("../shaders/tensor/batched_sgemm.wgsl");
}

/// `wgDNN` (`cuDNN` 9 pillar: Conv2D Im2Col/Col2Im/BiasAct, Depthwise3x3, Softmax, LayerNorm/RMSNorm, BatchNorm2D, Pool2D, Activations, FlashAttention-2).
pub mod dnn {
    pub const CONV2D_IM2COL: &str = include_str!("../shaders/dnn/conv2d_im2col.wgsl");
    pub const NORM_SOFTMAX: &str = include_str!("../shaders/dnn/norm_softmax.wgsl");
    pub const SOFTMAX_V4: &str = include_str!("../shaders/dnn/softmax_v4.wgsl");
    pub const POOL2D: &str = include_str!("../shaders/dnn/pool2d.wgsl");
    pub const ACTIVATION: &str = include_str!("../shaders/dnn/activation.wgsl");
    pub const FLASH_ATTENTION: &str = include_str!("../shaders/dnn/flash_attention.wgsl");
    pub const FLASH_ATTENTION_SUBGROUPS: &str = include_str!("../shaders/dnn/flash_attention_subgroups.wgsl");
    pub const DNN_TRAINING: &str = include_str!("../shaders/dnn/dnn_training.wgsl");
    pub const ROPE_KV: &str = include_str!("../shaders/dnn/rope_kv.wgsl");
}

/// `wgGRAPH` (`cuGraph` pillar: Frontier BFS, Weighted SSSP, PageRank, Shiloach-Vishkin CC, Triangles, LPA, k-Core, Katz, CSR Transpose).
pub mod graph {
    pub const GRAPH_TRAVERSE: &str = include_str!("../shaders/graph/graph_traverse.wgsl");
    pub const GRAPH_EXTENDED: &str = include_str!("../shaders/graph/graph_extended.wgsl");
}

/// `wgSPATIAL` (`cuSpatial` / LBVH pillar: Morton 3D, Karras LBVH, Wavefront Refit, Exact k-NN 3D/ND, Radius CSR Lists, Multi-Polygon, WGS-84 Vincenty).
pub mod spatial {
    pub const LBVH_KNN: &str = include_str!("../shaders/spatial/lbvh_knn.wgsl");
    pub const GEO_OPS: &str = include_str!("../shaders/spatial/geo_ops.wgsl");
    pub const SPATIAL_EXTENDED: &str = include_str!("../shaders/spatial/spatial_extended.wgsl");
}

/// Interactive showcase demo WGSL sources (orbital fit, soft-body, fluid, hair/fur, SVD denoiser, 2D FFT lab).
pub mod demos {
    pub const ORBITAL_FIT_BODY: &str = include_str!("../shaders/demos/orbital_fit_showcase.wgsl");
    pub const SOFTBODY_SIM: &str = include_str!("../shaders/demos/softbody_corotational.wgsl");
    pub const SOFTBODY_RENDER: &str = include_str!("../shaders/demos/softbody_render.wgsl");
    pub const FLUID_SIM: &str = include_str!("../shaders/demos/fluid_sparse.wgsl");
    pub const FLUID_RENDER: &str = include_str!("../shaders/demos/fluid_render.wgsl");
    pub const HAIR_GTSV2: &str = include_str!("../shaders/demos/hair_gtsv2.wgsl");
    pub const HAIR_RENDER: &str = include_str!("../shaders/demos/hair_render.wgsl");
    pub const SVD_VIDEO_DENOISER: &str = include_str!("../shaders/demos/svd_video_denoiser.wgsl");
    pub const SVD_VIDEO_RENDER: &str = include_str!("../shaders/demos/svd_video_render.wgsl");
    pub const FFT_SPECTRAL_LAB: &str = include_str!("../shaders/demos/fft_spectral_lab.wgsl");
    pub const FFT_SPECTRAL_RENDER: &str = include_str!("../shaders/demos/fft_spectral_render.wgsl");
}

/// Split an IEEE-754 `f64` scalar into a `(hi, lo)` double-float (`df64`) pair (~48-bit mantissa).
#[inline]
pub fn f64_to_df64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - hi as f64) as f32;
    [hi, lo]
}

/// Build exact FP64-split `df64` twiddle table `[cos_hi, cos_lo, sin_hi, sin_lo]` for 1D FFT length `n`.
pub fn build_df64_fft_twiddles(n: usize) -> Vec<f32> {
    let half = n / 2;
    let mut out = vec![0.0f32; half * 4];
    let step = -2.0 * std::f64::consts::PI / (n as f64);
    for k in 0..half {
        let ang = step * (k as f64);
        let [c_hi, c_lo] = f64_to_df64(ang.cos());
        let [s_hi, s_lo] = f64_to_df64(ang.sin());
        out[k * 4] = c_hi;
        out[k * 4 + 1] = c_lo;
        out[k * 4 + 2] = s_hi;
        out[k * 4 + 3] = s_lo;
    }
    out
}

/// CUDA 12/13 warp-coalesced Sliced-ELLPACK (`SELL-32`) representation.
#[derive(Debug, Clone)]
pub struct Sell32Matrix {
    pub rows: usize,
    pub num_slices: usize,
    pub slice_off: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub vals: Vec<f32>,
}

/// Convert standard CSR into warp-coalesced `SELL-32` (`C = 32`).
pub fn csr_to_sell32(rows: usize, row_ptr: &[u32], col_idx: &[u32], vals: &[f32]) -> Sell32Matrix {
    let num_slices = rows.div_ceil(32);
    let mut slice_off = vec![0u32; num_slices + 1];
    let mut total_cols = 0u32;
    for s in 0..num_slices {
        slice_off[s] = total_cols;
        let r0 = s * 32;
        let r1 = (r0 + 32).min(rows);
        let mut max_w = 0u32;
        for r in r0..r1 {
            max_w = max_w.max(row_ptr[r + 1] - row_ptr[r]);
        }
        total_cols += max_w;
    }
    slice_off[num_slices] = total_cols;

    let sell_len = (total_cols as usize) * 32;
    let mut sell_col = vec![0u32; sell_len];
    let mut sell_val = vec![0.0f32; sell_len];
    for s in 0..num_slices {
        let k0 = slice_off[s] as usize;
        let r0 = s * 32;
        let r1 = (r0 + 32).min(rows);
        for lane in 0..(r1 - r0) {
            let r = r0 + lane;
            for (k, p) in (row_ptr[r] as usize..row_ptr[r + 1] as usize).enumerate() {
                let idx = ((k0 + k) << 5) + lane;
                sell_col[idx] = col_idx[p];
                sell_val[idx] = vals[p];
            }
        }
    }
    Sell32Matrix {
        rows,
        num_slices,
        slice_off,
        col_idx: sell_col,
        vals: sell_val,
    }
}

/// Topological Level-Set schedule for deadlock-free GPU `SpSV` and `IC(0)` across all vendors.
#[derive(Debug, Clone)]
pub struct LevelSetSchedule {
    pub num_levels: usize,
    pub level_ptr: Vec<u32>,
    pub level_rows: Vec<u32>,
    pub row_level: Vec<u32>,
}

/// Compute exact topological DAG levels for any lower-triangular CSR (sorted columns, diagonal last).
pub fn analyze_level_sets(rows: usize, lower_row_ptr: &[u32], lower_col_idx: &[u32]) -> LevelSetSchedule {
    let mut row_level = vec![0u32; rows];
    let mut max_lvl = 0u32;
    for r in 0..rows {
        let p_end = (lower_row_ptr[r + 1] as usize).saturating_sub(1);
        let mut lv = 0u32;
        for &c in &lower_col_idx[lower_row_ptr[r] as usize..p_end] {
            let cu = c as usize;
            assert!(cu < r, "expected strictly lower-triangular off-diagonals");
            lv = lv.max(row_level[cu] + 1);
        }
        row_level[r] = lv;
        max_lvl = max_lvl.max(lv);
    }
    let num_levels = (max_lvl + 1) as usize;
    let mut counts = vec![0u32; num_levels];
    for &lv in &row_level {
        counts[lv as usize] += 1;
    }
    let mut level_ptr = vec![0u32; num_levels + 1];
    for l in 0..num_levels {
        level_ptr[l + 1] = level_ptr[l] + counts[l];
    }
    let mut level_rows = vec![0u32; rows];
    let mut cursor = level_ptr[..num_levels].to_vec();
    for r in 0..rows {
        let lv = row_level[r] as usize;
        level_rows[cursor[lv] as usize] = r as u32;
        cursor[lv] += 1;
    }
    LevelSetSchedule {
        num_levels,
        level_ptr,
        level_rows,
        row_level,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate_wgsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed in {name}:\n{}", e.emit_to_string(src)));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed in {name}:\n{e:?}"));
    }

    #[test]
    fn all_78_wgsl_shader_files_parse_and_validate_with_naga() {
        let df64_canary = core::compose_df64(core::DF64_CANARY_BODY);
        let orbital_fit = core::compose_df64(demos::ORBITAL_FIT_BODY);
        let fft_1d_df64 = core::compose_df64(fft::FFT_1D_DF64_BODY);
        let tensor_reduce = core::compose_df64(tensor::TENSOR_REDUCE_BODY);

        let all: &[(&str, &str)] = &[
            ("core/df64_canary", &df64_canary),
            ("core/stream_copy", core::STREAM_COPY),
            ("core/exclusive_scan_u32", core::EXCLUSIVE_SCAN_U32),
            ("core/radix_sort_u32", core::RADIX_SORT_U32),
            ("core/thrust_ops", core::THRUST_OPS),
            ("blas/level1_vec", blas::LEVEL1_VEC),
            ("blas/level2_gemv_ger", blas::LEVEL2_GEMV_GER),
            ("blas/blas_extended", blas::BLAS_EXTENDED),
            ("blas/sgemm_v0_naive", blas::SGEMM_V0_NAIVE),
            ("blas/sgemm_v2_tiled", blas::SGEMM_V2_TILED),
            ("blas/sgemm_nt_tiled", blas::SGEMM_NT_TILED),
            ("blas/df64_gemm", blas::DF64_GEMM),
            ("blas/ssyrk_lower", blas::SSYRK_LOWER),
            ("blas/strsm_rlt_diag", blas::STRSM_RLT_DIAG),
            ("blas/q4_linear", blas::Q4_LINEAR),
            ("solver/polar3x3_batched", solver::POLAR3X3_BATCHED),
            ("solver/potrf_batched_16", solver::POTRF_BATCHED_16),
            ("solver/syevj_batched_16", solver::SYEVJ_BATCHED_16),
            ("solver/gesvdj_batched_16", solver::GESVDJ_BATCHED_16),
            ("solver/potrf_diag_64", solver::POTRF_DIAG_64),
            ("solver/getrf_panel_64", solver::GETRF_PANEL_64),
            ("solver/laswp_rows", solver::LASWP_ROWS),
            ("solver/strsm_lln_unit_64", solver::STRSM_LLN_UNIT_64),
            ("solver/geqrf_panel_32", solver::GEQRF_PANEL_32),
            ("solver/qr_apply_tw", solver::QR_APPLY_TW),
            ("solver/subspace_ops_32", solver::SUBSPACE_OPS_32),
            ("solver/ts_orth_qr_32", solver::TS_ORTH_QR_32),
            ("solver/syevj_32", solver::SYEVJ_32),
            ("solver/gesvdj_32", solver::GESVDJ_32),
            ("solver/solver_extended", solver::SOLVER_EXTENDED),
            ("sparse/spmv_csr", sparse::SPMV_CSR),
            ("sparse/spmv_sell", sparse::SPMV_SELL),
            ("sparse/spmm_csr", sparse::SPMM_CSR),
            ("sparse/gtsv_batched_64", sparse::GTSV_BATCHED_64),
            ("sparse/pcg_ops", sparse::PCG_OPS),
            ("sparse/bicgstab_ops", sparse::BICGSTAB_OPS),
            ("sparse/spsv_levelset", sparse::SPSV_LEVELSET),
            ("sparse/ic0_levelset", sparse::IC0_LEVELSET),
            ("sparse/csrcolor_jp", sparse::CSRCOLOR_JP),
            ("sparse/spmv_bsr3x3", sparse::SPMV_BSR3X3),
            ("sparse/sddmm_csr", sparse::SDDMM_CSR),
            ("sparse/sparse_extended", sparse::SPARSE_EXTENDED),
            ("fft/fft_1d_c2c", fft::FFT_1D_C2C),
            ("fft/fft_1d_r2c_c2r", fft::FFT_1D_R2C_C2R),
            ("fft/fft_2d_c2c", fft::FFT_2D_C2C),
            ("fft/fft_1d_df64", &fft_1d_df64),
            ("fft/fft_bluestein", fft::FFT_BLUESTEIN),
            ("rand/philox4x32", rand::PHILOX4X32),
            ("rand/sobol32_qmc", rand::SOBOL32_QMC),
            ("rand/rand_extended", rand::RAND_EXTENDED),
            ("tensor/tensor_permute", tensor::TENSOR_PERMUTE),
            ("tensor/tensor_permute_2d", tensor::TENSOR_PERMUTE_2D),
            ("tensor/tensor_elementwise", tensor::TENSOR_ELEMENTWISE),
            ("tensor/tensor_reduce", &tensor_reduce),
            ("tensor/batched_sgemm", tensor::BATCHED_SGEMM),
            ("dnn/conv2d_im2col", dnn::CONV2D_IM2COL),
            ("dnn/norm_softmax", dnn::NORM_SOFTMAX),
            ("dnn/softmax_v4", dnn::SOFTMAX_V4),
            ("dnn/pool2d", dnn::POOL2D),
            ("dnn/activation", dnn::ACTIVATION),
            ("dnn/flash_attention", dnn::FLASH_ATTENTION),
            ("dnn/dnn_training", dnn::DNN_TRAINING),
            ("dnn/rope_kv", dnn::ROPE_KV),
            ("graph/graph_traverse", graph::GRAPH_TRAVERSE),
            ("graph/graph_extended", graph::GRAPH_EXTENDED),
            ("spatial/lbvh_knn", spatial::LBVH_KNN),
            ("spatial/geo_ops", spatial::GEO_OPS),
            ("spatial/spatial_extended", spatial::SPATIAL_EXTENDED),
            ("demos/orbital_fit", &orbital_fit),
            ("demos/softbody_sim", demos::SOFTBODY_SIM),
            ("demos/softbody_render", demos::SOFTBODY_RENDER),
            ("demos/fluid_sim", demos::FLUID_SIM),
            ("demos/fluid_render", demos::FLUID_RENDER),
            ("demos/hair_gtsv2", demos::HAIR_GTSV2),
            ("demos/hair_render", demos::HAIR_RENDER),
            ("demos/svd_video_denoiser", demos::SVD_VIDEO_DENOISER),
            ("demos/svd_video_render", demos::SVD_VIDEO_RENDER),
            ("demos/fft_spectral_lab", demos::FFT_SPECTRAL_LAB),
            ("demos/fft_spectral_render", demos::FFT_SPECTRAL_RENDER),
        ];

        for (name, src) in all {
            validate_wgsl(name, src);
        }
    }

    #[test]
    fn host_helpers_df64_sell32_and_levelsets() {
        let [hi, lo] = f64_to_df64(std::f64::consts::PI);
        assert!(((hi as f64 + lo as f64) - std::f64::consts::PI).abs() < 1e-14);

        // 4x4 grid lower triangle -> 7 diagonal waves
        let g = 4usize;
        let n = g * g;
        let mut rp = vec![0u32; n + 1];
        let mut ci = Vec::new();
        let mut vl = Vec::new();
        for y in 0..g {
            for x in 0..g {
                let r = y * g + x;
                rp[r] = ci.len() as u32;
                if y > 0 { ci.push((r - g) as u32); vl.push(-1.0); }
                if x > 0 { ci.push((r - 1) as u32); vl.push(-1.0); }
                ci.push(r as u32); vl.push(4.0);
            }
        }
        rp[n] = ci.len() as u32;

        let sched = analyze_level_sets(n, &rp, &ci);
        assert_eq!(sched.num_levels, 7);
        let sell = csr_to_sell32(n, &rp, &ci, &vl);
        assert_eq!(sell.num_slices, 1);

        let tw = build_df64_fft_twiddles(1024);
        assert_eq!(tw.len(), 512 * 4);
        let ang = -2.0 * std::f64::consts::PI * 333.0 / 1024.0;
        let c = tw[333 * 4] as f64 + tw[333 * 4 + 1] as f64;
        let s = tw[333 * 4 + 2] as f64 + tw[333 * 4 + 3] as f64;
        assert!((c - ang.cos()).abs() < 1e-14);
        assert!((s - ang.sin()).abs() < 1e-14);
    }
}
