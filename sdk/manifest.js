// ============================================================================
// @suzuenhasa/wgnum — Canonical WGSL Shader Manifest (Complete 10-Pillar CUDA Kit)
// Single source of truth shared between Browser TS/JS SDK and Rust `wgpu` crate!
// ============================================================================

export const SHADER_MANIFEST = {
  core: {
    df64:             { path: "core/df64.wgsl",             entryPoints: [], library: true },
    df64_canary:      { path: "core/df64_canary.wgsl",      entryPoints: ["main"], prepend: ["core/df64.wgsl"] },
    stream_copy:      { path: "core/stream_copy.wgsl",      entryPoints: ["main"] },
    exclusive_scan:   { path: "core/exclusive_scan_u32.wgsl", entryPoints: ["scan_local", "add_offsets"] },
    radix_sort_kv:    { path: "core/radix_sort_u32.wgsl",   entryPoints: ["radix_hist", "radix_scatter"] },
    thrust_ops:       { path: "core/thrust_ops.wgsl",       entryPoints: ["reduce_f32_pass1", "scan_inclusive_fix", "radix_f32_encode", "radix_f32_decode", "radix_i32_flip", "compact_scatter_f32", "compact_scatter_u32", "gather_f32", "scatter_f32", "unique_mark_u32", "reduce_by_key_seg"] },
  },
  blas: {
    level1_vec:       { path: "blas/level1_vec.wgsl",       entryPoints: ["axpy_main", "dot_df64_pass1"] },
    level2_gemv_ger:  { path: "blas/level2_gemv_ger.wgsl",  entryPoints: ["gemv_n", "gemv_t", "ger", "scal", "nrm2_asum_pass1", "iamax_pass1"] },
    blas_extended:    { path: "blas/blas_extended.wgsl",    entryPoints: ["swap_f32", "rot_f32", "iamin_pass1", "symv_lower", "trmv_general", "trsv_general", "trsm_general", "symm_lower", "trmm_general", "cgemm_general"] },
    sgemm_naive:      { path: "blas/sgemm_v0_naive.wgsl",   entryPoints: ["main"] },
    sgemm_nn:         { path: "blas/sgemm_v2_tiled.wgsl",   entryPoints: ["main"] },
    sgemm_nt:         { path: "blas/sgemm_nt_tiled.wgsl",   entryPoints: ["main"] },
    df64_gemm:        { path: "blas/df64_gemm.wgsl",        entryPoints: ["main"] },
    ssyrk_lower:      { path: "blas/ssyrk_lower.wgsl",      entryPoints: ["main"] },
    strsm_rlt_diag:   { path: "blas/strsm_rlt_diag.wgsl",   entryPoints: ["main"] },
    q4_linear:        { path: "blas/q4_linear.wgsl",        entryPoints: ["q4_gemv", "q4_gate_up_swiglu", "q4_gemm", "q4_embed"] },
    q4_linear_subgroups: { path: "blas/q4_linear_subgroups.wgsl", entryPoints: ["q4_gemv_sg", "q4_gate_up_swiglu_sg", "q4_gemv_w32_sg", "q4_gemv_w32_r8_sg", "q4_gate_up_swiglu_w32_sg", "q4_rmsnorm_gate_up_swiglu_w32_sg"], optionalFeature: "subgroups" },
  },
  solver: {
    polar3x3_batched: { path: "solver/polar3x3_batched.wgsl", entryPoints: ["main"] },
    potrf_batched_16: { path: "solver/potrf_batched_16.wgsl", entryPoints: ["main"] },
    syevj_batched_16: { path: "solver/syevj_batched_16.wgsl", entryPoints: ["main"] },
    gesvdj_batched_16:{ path: "solver/gesvdj_batched_16.wgsl", entryPoints: ["main"] },
    potrf_diag_64:    { path: "solver/potrf_diag_64.wgsl",    entryPoints: ["main"] },
    getrf_panel_64:   { path: "solver/getrf_panel_64.wgsl",   entryPoints: ["main"] },
    laswp_rows:       { path: "solver/laswp_rows.wgsl",       entryPoints: ["main"] },
    strsm_lln_unit_64:{ path: "solver/strsm_lln_unit_64.wgsl", entryPoints: ["main"] },
    geqrf_panel_32:   { path: "solver/geqrf_panel_32.wgsl",   entryPoints: ["main"] },
    qr_apply_tw:      { path: "solver/qr_apply_tw.wgsl",      entryPoints: ["main"] },
    subspace_ops_32:  { path: "solver/subspace_ops_32.wgsl",  entryPoints: ["ts_gemm_nn_32", "ts_gemm_tn_32", "ts_gram_32", "ts_lift_32", "ts_transpose_32"] },
    ts_orth_qr_32:    { path: "solver/ts_orth_qr_32.wgsl",    entryPoints: ["main"] },
    syevj_32:         { path: "solver/syevj_32.wgsl",         entryPoints: ["main"] },
    gesvdj_32:        { path: "solver/gesvdj_32.wgsl",        entryPoints: ["main"] },
    solver_extended:  { path: "solver/solver_extended.wgsl",  entryPoints: ["sytrf_ldlt_32", "ldlt_solve_32", "refine_residual_df64", "gesvdj_batched_16_16k", "potrf_diag_32", "strsm_rlt_diag_32", "strsm_lln_unit_32"] },
  },
  sparse: {
    spmv_csr:         { path: "sparse/spmv_csr.wgsl",       entryPoints: ["spmv_csr_scalar", "spmv_csr_vec8"] },
    spmv_sell:        { path: "sparse/spmv_sell.wgsl",      entryPoints: ["main"] },
    spmm_csr:         { path: "sparse/spmm_csr.wgsl",       entryPoints: ["main"] },
    gtsv_batched_64:  { path: "sparse/gtsv_batched_64.wgsl",entryPoints: ["main", "gtsv_batched_64_checked"] },
    pcg_ops:          { path: "sparse/pcg_ops.wgsl",        entryPoints: ["pcg_init", "pcg_reduce_init", "pcg_dot_pap", "pcg_reduce_pap", "pcg_update_xr_dot", "pcg_reduce_rz_beta", "pcg_update_p", "pcg_update_xr_only", "pcg_dot_rz_rr_only", "pcg_init_from_z"] },
    bicgstab_ops:     { path: "sparse/bicgstab_ops.wgsl",   entryPoints: ["bicg_dot_r0r", "bicg_reduce_rho_beta", "bicg_update_p", "bicg_dot_r0v", "bicg_reduce_alpha", "bicg_compute_s", "bicg_dot_ts_tt", "bicg_reduce_omega", "bicg_update_xr_norm", "bicg_reduce_rnorm"] },
    spsv_levelset:    { path: "sparse/spsv_levelset.wgsl",  entryPoints: ["spsv_lower", "spsv_upper"] },
    ic0_levelset:     { path: "sparse/ic0_levelset.wgsl",   entryPoints: ["ic0_level_step", "transpose_l_to_u"] },
    csrcolor_jp:      { path: "sparse/csrcolor_jp.wgsl",    entryPoints: ["main"] },
    spmv_bsr3x3:      { path: "sparse/spmv_bsr3x3.wgsl",    entryPoints: ["main"] },
    sddmm_csr:        { path: "sparse/sddmm_csr.wgsl",      entryPoints: ["main"] },
    sparse_extended:  { path: "sparse/sparse_extended.wgsl",entryPoints: ["ilu0_level_step", "spsm_lower", "spsm_upper", "spgemm_count", "spgemm_fill", "coo_to_csr_ptr", "spgemm_esc_count_prods", "spgemm_esc_expand", "spgemm_esc_prep_col", "spgemm_esc_gather_row", "spgemm_esc_mark", "spgemm_esc_compress"] },
  },
  fft: {
    fft_1d_c2c:       { path: "fft/fft_1d_c2c.wgsl",        entryPoints: ["fft_1d_smem", "fft_1d_1024_r4", "fft_1d_64_multi"] },
    fft_1d_r2c_c2r:   { path: "fft/fft_1d_r2c_c2r.wgsl",    entryPoints: ["fft_r2c_1d", "fft_c2r_1d"] },
    fft_2d_c2c:       { path: "fft/fft_2d_c2c.wgsl",        entryPoints: ["transpose_c2c", "transpose_twiddle_c2c"] },
    fft_1d_df64:      { path: "fft/fft_1d_df64.wgsl",       entryPoints: ["main"], prepend: ["core/df64.wgsl"] },
    fft_bluestein:    { path: "fft/fft_bluestein.wgsl",     entryPoints: ["bluestein_prep_a", "bluestein_prep_b", "bluestein_cmul", "bluestein_post"] },
  },
  rand: {
    philox4x32:       { path: "rand/philox4x32.wgsl",       entryPoints: ["philox_u32", "philox_uniform", "philox_uniform_df64", "philox_normal", "philox_lognormal", "philox_poisson", "philox_gamma_exp"] },
    sobol32_qmc:      { path: "rand/sobol32_qmc.wgsl",      entryPoints: ["main"] },
    rand_extended:    { path: "rand/rand_extended.wgsl",    entryPoints: ["philox_bernoulli", "philox_binomial", "philox_categorical"] },
  },
  tensor: {
    permute_nd:       { path: "tensor/tensor_permute.wgsl",     entryPoints: ["main"] },
    permute_tile_2d:  { path: "tensor/tensor_permute_2d.wgsl",  entryPoints: ["main"] },
    elementwise:      { path: "tensor/tensor_elementwise.wgsl", entryPoints: ["main"] },
    reduce:           { path: "tensor/tensor_reduce.wgsl",      entryPoints: ["reduce_contig", "reduce_strided_nd"], prepend: ["core/df64.wgsl"] },
    batched_sgemm:    { path: "tensor/batched_sgemm.wgsl",      entryPoints: ["main"] },
  },
  dnn: {
    conv2d_im2col:    { path: "dnn/conv2d_im2col.wgsl",     entryPoints: ["im2col_nchw", "col2im_nchw", "conv_bias_act_nchw", "depthwise_conv2d_3x3"] },
    norm_softmax:     { path: "dnn/norm_softmax.wgsl",      entryPoints: ["softmax_rows", "softmax_backward", "layernorm_rows", "batchnorm2d_infer", "batchnorm2d_infer_split"] },
    softmax_v4:       { path: "dnn/softmax_v4.wgsl",        entryPoints: ["main"] },
    pool2d:           { path: "dnn/pool2d.wgsl",            entryPoints: ["main"] },
    activation:       { path: "dnn/activation.wgsl",        entryPoints: ["main"] },
    flash_attention:  { path: "dnn/flash_attention.wgsl",   entryPoints: ["main", "fa2_d32", "fa2_d64", "fa2_d128", "fa2_d32_lse", "fa2_d64_lse", "fa2_d128_lse", "fa2_d32_decode", "fa2_d64_decode", "fa2_d128_decode"] },
    flash_attention_subgroups: { path: "dnn/flash_attention_subgroups.wgsl", entryPoints: ["fa2_d128_decode_w32_sg"], optionalFeature: "subgroups" },
    dnn_training:     { path: "dnn/dnn_training.wgsl",      entryPoints: ["layernorm_backward_dx", "layernorm_backward_dgb", "swiglu_backward", "pool2d_backward", "batchnorm2d_backward_dgb", "batchnorm2d_backward_dx", "dropout_fwd_bwd", "fa2_bwd_dq", "fa2_bwd_dkv"] },
    rope_kv:          { path: "dnn/rope_kv.wgsl",           entryPoints: ["rope_kv_scatter", "head_merge", "apply_rep_penalty", "logit_argmax_reduce", "qk_norm_rope_kv"] },
  },
  graph: {
    graph_traverse:   { path: "graph/graph_traverse.wgsl",  entryPoints: ["bfs_level_step", "sssp_relax_step", "pagerank_pull_step", "pagerank_sell32_step", "cc_hook", "cc_compress", "triangle_jaccard_csr"] },
    graph_extended:   { path: "graph/graph_extended.wgsl",  entryPoints: ["pagerank_dangling_sum", "pagerank_dangling_finalize", "pagerank_pull_dangling", "lpa_step", "kcore_peel_step", "katz_step", "csr_transpose_count", "csr_transpose_fill"] },
  },
  spatial: {
    lbvh_knn:         { path: "spatial/lbvh_knn.wgsl",      entryPoints: ["morton_encode_3d", "reorder_init_leaves", "lbvh_build_karras", "lbvh_refit_wave", "lbvh_knn8_query", "lbvh_radius_count"] },
    geo_ops:          { path: "spatial/geo_ops.wgsl",       entryPoints: ["point_in_polygon", "haversine_km"] },
    spatial_extended: { path: "spatial/spatial_extended.wgsl", entryPoints: ["lbvh_radius_fill", "lbvh_knn32_query", "knn_nd_exact", "point_in_multipolygon", "wgs84_vincenty_km"] },
  },
  demos: {
    orbital_fit:      { path: "demos/orbital_fit_showcase.wgsl", entryPoints: ["main"], prepend: ["core/df64.wgsl"] },
    softbody_sim:     { path: "demos/softbody_corotational.wgsl", entryPoints: ["compute_elements", "integrate_nodes"] },
    softbody_render:  { path: "demos/softbody_render.wgsl", entryPoints: ["vs_main", "fs_main"], render: true },
    fluid_sim:        { path: "demos/fluid_sparse.wgsl",    entryPoints: ["advect_and_splat", "compute_divergence", "poisson_rb_sor", "project_velocity"] },
    fluid_render:     { path: "demos/fluid_render.wgsl",    entryPoints: ["vs_main", "fs_main"], render: true },
    hair_gtsv2:       { path: "demos/hair_gtsv2.wgsl",      entryPoints: ["main"] },
    hair_render:      { path: "demos/hair_render.wgsl",     entryPoints: ["vs_hair", "fs_hair", "vs_sphere", "fs_sphere"], render: true },
    svd_denoiser:     { path: "demos/svd_video_denoiser.wgsl", entryPoints: ["gen_frame", "pack_casorati", "reconstruct_denoise"] },
    svd_render:       { path: "demos/svd_video_render.wgsl", entryPoints: ["vs_main", "fs_main"], render: true },
    fft_lab:          { path: "demos/fft_spectral_lab.wgsl", entryPoints: ["gen_ocean_spectrum", "gen_optical_aperture"] },
    fft_render:       { path: "demos/fft_spectral_render.wgsl", entryPoints: ["vs_main", "fs_main"], render: true },
  },
};

export function listAllShaders() {
  const out = [];
  for (const [group, entries] of Object.entries(SHADER_MANIFEST)) {
    for (const [name, meta] of Object.entries(entries)) {
      out.push({ group, name, ...meta });
    }
  }
  return out;
}
