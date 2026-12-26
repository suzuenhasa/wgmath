// ============================================================================
// wgBLAS — Subgroup-Accelerated Group-32 W4A32 Decode GEMV & Fused Gate+Up+SwiGLU
// Automatically selected by wgnum when device.features.has("subgroups")!
//
// Peak-bandwidth GPU optimizations:
//   - Warp-32 paths (NVIDIA / Apple Silicon):
//       * q4_gemv_w32_sg               (16 rows/WG, ideal for large N like LM-Head)
//       * q4_gemv_w32_r8_sg            (8 rows/WG = 2x SM parallelism for N <= 2048!)
//       * q4_gate_up_swiglu_w32_sg     (8 outputs/WG, 8 KB full-X SMEM tile)
//       * q4_rmsnorm_gate_up_swiglu_w32_sg (Fused RMSNorm + Gate + Up + SwiGLU -> 0 postNorm pass!)
//   - Pre-swizzled (even, odd) sm_X + hardware unpack4xU8() cuts INT32 ALU by ~35%!
//   - Full-rate IEEE-754 bitcast nibble->f32 (eliminates 1/4-rate I2F on Turing!)
// ============================================================================
enable subgroups;

struct Q4Params {
  M: u32,
  N: u32,
  K: u32,
  flags: u32,       // bit 0: add_residual; for rmsnorm entry: rms_eps bitcast in _p0
  out_stride: u32,
  out_col_off: u32,
  x_row_off: u32,
  eps_bits: u32,    // bitcast<u32>(rms_eps) for fused rmsnorm_gate_up_swiglu
}

@group(0) @binding(0) var<uniform> qp: Q4Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qweight: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read> qweight2: array<u32>;
@group(0) @binding(6) var<storage, read> scales2: array<u32>;
@group(0) @binding(7) var<storage, read> norm_gamma: array<vec4<f32>>;

var<workgroup> sm_sg: array<vec4<f32>, 16>;  // 256 B (generic subgroup fallback / rmsnorm reduce)
var<workgroup> sm_X: array<vec4<f32>, 512>;  // 8 KB (full 2048-float X tile -> 1 barrier!)

// Standard contiguous dot_word8 (for un-swizzled X)
fn dot_word8(w: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
  let magic = vec4<u32>(0x4B000000u);
  let bias = vec4<f32>(8388608.0);
  let sh0 = vec4<u32>(0u, 4u, 8u, 12u);
  let sh1 = vec4<u32>(16u, 20u, 24u, 28u);
  let q0 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh0) & vec4<u32>(15u)) | magic) - bias;
  let q1 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh1) & vec4<u32>(15u)) | magic) - bias;
  return dot(q0, x0) + dot(q1, x1);
}

// Fast unpack4xU8 dot_word8 for pre-swizzled (even, odd) sm_X!
// 1 SHR + 2 AND + 2 unpack4xU8 instead of 8 SHR + 8 AND!
fn dot_word8_eo(w: u32, xe: vec4<f32>, xo: vec4<f32>) -> f32 {
  let magic = vec4<u32>(0x4B000000u);
  let bias = vec4<f32>(8388608.0);
  let qe = bitcast<vec4<f32>>(unpack4xU8(w & 0x0F0F0F0Fu) | magic) - bias;
  let qo = bitcast<vec4<f32>>(unpack4xU8((w >> 4u) & 0x0F0F0F0Fu) | magic) - bias;
  return dot(qe, xe) + dot(qo, xo);
}

// ----------------------------------------------------------------------------
// 1. Generic Subgroup-Size (8/16/32/64) GEMV: 4 rows/WG, 64 threads/WG
// ----------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn q4_gemv_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) sg_id: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let tid = lid.x;
  let r0 = wgid.x * 4u;
  let m = wgid.y;
  if (r0 >= qp.N || m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;

  let v1 = (r0 + 1u) < qp.N;
  let v2 = (r0 + 2u) < qp.N;
  let v3 = (r0 + 3u) < qp.N;
  let b0 = r0 * n_groups;
  let b1 = select(b0, (r0 + 1u) * n_groups, v1);
  let b2 = select(b0, (r0 + 2u) * n_groups, v2);
  let b3 = select(b0, (r0 + 3u) * n_groups, v3);
  let w0b = r0 * k_words;
  let w1b = select(w0b, (r0 + 1u) * k_words, v1);
  let w2b = select(w0b, (r0 + 2u) * k_words, v2);
  let w3b = select(w0b, (r0 + 3u) * k_words, v3);

  var acc = vec4<f32>(0.0);
  let ones4 = vec4<f32>(1.0);
  for (var g: u32 = tid; g < n_groups; g = g + 64u) {
    let xb = x_row_base + g * 8u;
    let gw = g * 4u;
    var sx: f32 = 0.0;
    var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let x0 = X[xb + p * 2u];
      let x1 = X[xb + p * 2u + 1u];
      sx = sx + dot(x0 + x1, ones4);
      d0 = d0 + dot_word8(qweight[w0b + gw + p], x0, x1);
      d1 = d1 + dot_word8(qweight[w1b + gw + p], x0, x1);
      d2 = d2 + dot_word8(qweight[w2b + gw + p], x0, x1);
      d3 = d3 + dot_word8(qweight[w3b + gw + p], x0, x1);
    }
    let sm0 = unpack2x16float(scales[b0 + g]);
    let sm1 = unpack2x16float(scales[b1 + g]);
    let sm2 = unpack2x16float(scales[b2 + g]);
    let sm3 = unpack2x16float(scales[b3 + g]);
    acc.x = fma(d0, sm0.x, fma(sx, sm0.y, acc.x));
    acc.y = fma(d1, sm1.x, fma(sx, sm1.y, acc.y));
    acc.z = fma(d2, sm2.x, fma(sx, sm2.y, acc.z));
    acc.w = fma(d3, sm3.x, fma(sx, sm3.y, acc.w));
  }

  let s = subgroupAdd(acc);
  let sg_idx = tid / sg_size;
  let num_sg = (64u + sg_size - 1u) / sg_size;
  if (sg_id == 0u && sg_idx < 16u) { sm_sg[sg_idx] = s; }
  workgroupBarrier();

  if (tid == 0u) {
    var res = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < num_sg; i = i + 1u) { res = res + sm_sg[i]; }
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    let add_res = (qp.flags & 1u) != 0u;
    Y[y_base + 0u] = select(res.x, Y[y_base + 0u] + res.x, add_res);
    if (v1) { Y[y_base + 1u] = select(res.y, Y[y_base + 1u] + res.y, add_res); }
    if (v2) { Y[y_base + 2u] = select(res.z, Y[y_base + 2u] + res.z, add_res); }
    if (v3) { Y[y_base + 3u] = select(res.w, Y[y_base + 3u] + res.w, add_res); }
  }
}

// ----------------------------------------------------------------------------
// 2. Generic Subgroup-Size (8/16/32/64) Fused Gate+Up+SwiGLU: 2 pairs/WG
// ----------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn q4_gate_up_swiglu_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_invocation_id) sg_id: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let tid = lid.x;
  let r0 = wgid.x * 2u;
  let m = wgid.y;
  if (r0 >= qp.N || m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;
  let v1 = (r0 + 1u) < qp.N;
  let b0 = r0 * n_groups;
  let b1 = select(b0, (r0 + 1u) * n_groups, v1);
  let w0b = r0 * k_words;
  let w1b = select(w0b, (r0 + 1u) * k_words, v1);

  var acc = vec4<f32>(0.0);
  let ones4 = vec4<f32>(1.0);
  for (var g: u32 = tid; g < n_groups; g = g + 64u) {
    let xb = x_row_base + g * 8u;
    let gw = g * 4u;
    var sx: f32 = 0.0;
    var dg0: f32 = 0.0; var du0: f32 = 0.0; var dg1: f32 = 0.0; var du1: f32 = 0.0;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let x0 = X[xb + p * 2u];
      let x1 = X[xb + p * 2u + 1u];
      sx = sx + dot(x0 + x1, ones4);
      dg0 = dg0 + dot_word8(qweight[w0b + gw + p], x0, x1);
      du0 = du0 + dot_word8(qweight2[w0b + gw + p], x0, x1);
      dg1 = dg1 + dot_word8(qweight[w1b + gw + p], x0, x1);
      du1 = du1 + dot_word8(qweight2[w1b + gw + p], x0, x1);
    }
    let sg0 = unpack2x16float(scales[b0 + g]);  let su0 = unpack2x16float(scales2[b0 + g]);
    let sg1 = unpack2x16float(scales[b1 + g]);  let su1 = unpack2x16float(scales2[b1 + g]);
    acc.x = fma(dg0, sg0.x, fma(sx, sg0.y, acc.x));
    acc.y = fma(du0, su0.x, fma(sx, su0.y, acc.y));
    acc.z = fma(dg1, sg1.x, fma(sx, sg1.y, acc.z));
    acc.w = fma(du1, su1.x, fma(sx, su1.y, acc.w));
  }

  let s = subgroupAdd(acc);
  let sg_idx = tid / sg_size;
  let num_sg = (64u + sg_size - 1u) / sg_size;
  if (sg_id == 0u && sg_idx < 16u) { sm_sg[sg_idx] = s; }
  workgroupBarrier();

  if (tid == 0u) {
    var res = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < num_sg; i = i + 1u) { res = res + sm_sg[i]; }
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    Y[y_base + 0u] = (res.x / (1.0 + exp(-res.x))) * res.y;
    if (v1) { Y[y_base + 1u] = (res.z / (1.0 + exp(-res.z))) * res.w; }
  }
}

// Helper: load 512 vec4 (2048 floats) into sm_X pre-swizzled as (even4, odd4) pairs for unpack4xU8!
fn load_smx_eo(tid: u32, x_row_base: u32, base_v4: u32, k_vec4: u32) {
  // 128 threads x 2 pairs of vec4 (= 4 vec4 = 16 floats/thread = 2048 floats total!)
  for (var p: u32 = 0u; p < 2u; p = p + 1u) {
    let pair = p * 128u + tid; // 0..255
    let loc = pair * 2u;       // 0..510
    let gk4 = base_v4 + loc;
    let a = select(vec4<f32>(0.0), X[x_row_base + min(gk4, k_vec4 - 1u)], gk4 < k_vec4);
    let b = select(vec4<f32>(0.0), X[x_row_base + min(gk4 + 1u, k_vec4 - 1u)], (gk4 + 1u) < k_vec4);
    sm_X[loc + 0u] = vec4<f32>(a.x, a.z, b.x, b.z); // even indices (0, 2, 4, 6)
    sm_X[loc + 1u] = vec4<f32>(a.y, a.w, b.y, b.w); // odd  indices (1, 3, 5, 7)
  }
}

// ----------------------------------------------------------------------------
// 3. Warp-32 16-Row/WG GEMV (8 KB Pre-Swizzled sm_X + unpack4xU8, ideal for LM-Head!)
//    Dispatch: (ceil(N / 16), M, 1), workgroup_size(128, 1, 1)
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_gemv_w32_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let warp = tid >> 5u;
  let lane = tid & 31u;
  let r0 = wgid.x * 16u + warp * 4u;
  let m = wgid.y;
  if (m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;

  let v0 = (r0 + 0u) < qp.N;
  let v1 = (r0 + 1u) < qp.N;
  let v2 = (r0 + 2u) < qp.N;
  let v3 = (r0 + 3u) < qp.N;
  let w0b = select(0u, (r0 + 0u) * k_words, v0);
  let w1b = select(0u, (r0 + 1u) * k_words, v1);
  let w2b = select(0u, (r0 + 2u) * k_words, v2);
  let w3b = select(0u, (r0 + 3u) * k_words, v3);
  let s0b = select(0u, (r0 + 0u) * n_groups, v0);
  let s1b = select(0u, (r0 + 1u) * n_groups, v1);
  let s2b = select(0u, (r0 + 2u) * n_groups, v2);
  let s3b = select(0u, (r0 + 3u) * n_groups, v3);

  let g_lane = lane >> 2u;
  let ones4 = vec4<f32>(1.0);
  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;

  for (var tile_g: u32 = 0u; tile_g < n_groups; tile_g = tile_g + 64u) {
    load_smx_eo(tid, x_row_base, tile_g * 8u, k_vec4);
    workgroupBarrier();

    let sub_tiles = min(8u, (n_groups - tile_g + 7u) >> 3u);
    for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
      let g0 = tile_g + st * 8u;
      let g = g0 + g_lane;
      if (g < n_groups) {
        let w_off = (g0 << 2u) + lane;
        let x_loc = st * 64u + (lane << 1u);
        let xe = sm_X[x_loc];
        let xo = sm_X[x_loc + 1u];
        let sx = dot(xe + xo, ones4);

        if (v0) {
          let sm = unpack2x16float(scales[s0b + g]);
          a0 = fma(dot_word8_eo(qweight[w0b + w_off], xe, xo), sm.x, fma(sx, sm.y, a0));
        }
        if (v1) {
          let sm = unpack2x16float(scales[s1b + g]);
          a1 = fma(dot_word8_eo(qweight[w1b + w_off], xe, xo), sm.x, fma(sx, sm.y, a1));
        }
        if (v2) {
          let sm = unpack2x16float(scales[s2b + g]);
          a2 = fma(dot_word8_eo(qweight[w2b + w_off], xe, xo), sm.x, fma(sx, sm.y, a2));
        }
        if (v3) {
          let sm = unpack2x16float(scales[s3b + g]);
          a3 = fma(dot_word8_eo(qweight[w3b + w_off], xe, xo), sm.x, fma(sx, sm.y, a3));
        }
      }
    }
    if (tile_g + 64u < n_groups) { workgroupBarrier(); }
  }

  let s0 = subgroupAdd(a0); let s1 = subgroupAdd(a1);
  let s2 = subgroupAdd(a2); let s3 = subgroupAdd(a3);

  if (lane == 0u) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    let add_res = (qp.flags & 1u) != 0u;
    if (v0) { Y[y_base + 0u] = select(s0, Y[y_base + 0u] + s0, add_res); }
    if (v1) { Y[y_base + 1u] = select(s1, Y[y_base + 1u] + s1, add_res); }
    if (v2) { Y[y_base + 2u] = select(s2, Y[y_base + 2u] + s2, add_res); }
    if (v3) { Y[y_base + 3u] = select(s3, Y[y_base + 3u] + s3, add_res); }
  }
}

// ----------------------------------------------------------------------------
// 4. Warp-32 8-Row/WG GEMV (2x SM Workgroup Count for N <= 2048: Q/K/V/O/Down!)
//    Dispatch: (ceil(N / 8), M, 1), workgroup_size(128, 1, 1) -> 4 warps x 2 rows
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_gemv_w32_r8_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let warp = tid >> 5u;
  let lane = tid & 31u;
  let r0 = wgid.x * 8u + warp * 2u;
  let m = wgid.y;
  if (m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;

  let v0 = (r0 + 0u) < qp.N;
  let v1 = (r0 + 1u) < qp.N;
  let w0b = select(0u, (r0 + 0u) * k_words, v0);
  let w1b = select(0u, (r0 + 1u) * k_words, v1);
  let s0b = select(0u, (r0 + 0u) * n_groups, v0);
  let s1b = select(0u, (r0 + 1u) * n_groups, v1);

  let g_lane = lane >> 2u;
  let ones4 = vec4<f32>(1.0);
  var a0: f32 = 0.0; var a1: f32 = 0.0;

  for (var tile_g: u32 = 0u; tile_g < n_groups; tile_g = tile_g + 64u) {
    load_smx_eo(tid, x_row_base, tile_g * 8u, k_vec4);
    workgroupBarrier();

    let sub_tiles = min(8u, (n_groups - tile_g + 7u) >> 3u);
    for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
      let g0 = tile_g + st * 8u;
      let g = g0 + g_lane;
      if (g < n_groups) {
        let w_off = (g0 << 2u) + lane;
        let x_loc = st * 64u + (lane << 1u);
        let xe = sm_X[x_loc];
        let xo = sm_X[x_loc + 1u];
        let sx = dot(xe + xo, ones4);

        if (v0) {
          let sm = unpack2x16float(scales[s0b + g]);
          a0 = fma(dot_word8_eo(qweight[w0b + w_off], xe, xo), sm.x, fma(sx, sm.y, a0));
        }
        if (v1) {
          let sm = unpack2x16float(scales[s1b + g]);
          a1 = fma(dot_word8_eo(qweight[w1b + w_off], xe, xo), sm.x, fma(sx, sm.y, a1));
        }
      }
    }
    if (tile_g + 64u < n_groups) { workgroupBarrier(); }
  }

  let s0 = subgroupAdd(a0);
  let s1 = subgroupAdd(a1);

  if (lane == 0u) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    let add_res = (qp.flags & 1u) != 0u;
    if (v0) { Y[y_base + 0u] = select(s0, Y[y_base + 0u] + s0, add_res); }
    if (v1) { Y[y_base + 1u] = select(s1, Y[y_base + 1u] + s1, add_res); }
  }
}

// ----------------------------------------------------------------------------
// 5. Warp-32 Fused Gate+Up+SwiGLU (8 outputs/WG, 8 KB Pre-Swizzled sm_X!)
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_gate_up_swiglu_w32_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let warp = tid >> 5u;
  let lane = tid & 31u;
  let r0 = wgid.x * 8u + warp * 2u;
  let m = wgid.y;
  if (m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;

  let v0 = (r0 + 0u) < qp.N;
  let v1 = (r0 + 1u) < qp.N;
  let w0b = select(0u, (r0 + 0u) * k_words, v0);
  let w1b = select(0u, (r0 + 1u) * k_words, v1);
  let s0b = select(0u, (r0 + 0u) * n_groups, v0);
  let s1b = select(0u, (r0 + 1u) * n_groups, v1);

  let g_lane = lane >> 2u;
  let ones4 = vec4<f32>(1.0);
  var ag0: f32 = 0.0; var au0: f32 = 0.0; var ag1: f32 = 0.0; var au1: f32 = 0.0;

  for (var tile_g: u32 = 0u; tile_g < n_groups; tile_g = tile_g + 64u) {
    load_smx_eo(tid, x_row_base, tile_g * 8u, k_vec4);
    workgroupBarrier();

    let sub_tiles = min(8u, (n_groups - tile_g + 7u) >> 3u);
    for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
      let g0 = tile_g + st * 8u;
      let g = g0 + g_lane;
      if (g < n_groups) {
        let w_off = (g0 << 2u) + lane;
        let x_loc = st * 64u + (lane << 1u);
        let xe = sm_X[x_loc];
        let xo = sm_X[x_loc + 1u];
        let sx = dot(xe + xo, ones4);

        if (v0) {
          let sg = unpack2x16float(scales[s0b + g]);
          let su = unpack2x16float(scales2[s0b + g]);
          ag0 = fma(dot_word8_eo(qweight[w0b + w_off], xe, xo), sg.x, fma(sx, sg.y, ag0));
          au0 = fma(dot_word8_eo(qweight2[w0b + w_off], xe, xo), su.x, fma(sx, su.y, au0));
        }
        if (v1) {
          let sg = unpack2x16float(scales[s1b + g]);
          let su = unpack2x16float(scales2[s1b + g]);
          ag1 = fma(dot_word8_eo(qweight[w1b + w_off], xe, xo), sg.x, fma(sx, sg.y, ag1));
          au1 = fma(dot_word8_eo(qweight2[w1b + w_off], xe, xo), su.x, fma(sx, su.y, au1));
        }
      }
    }
    if (tile_g + 64u < n_groups) { workgroupBarrier(); }
  }

  let g0_s = subgroupAdd(ag0); let u0_s = subgroupAdd(au0);
  let g1_s = subgroupAdd(ag1); let u1_s = subgroupAdd(au1);

  if (lane == 0u) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    if (v0) { Y[y_base + 0u] = (g0_s / (1.0 + exp(-g0_s))) * u0_s; }
    if (v1) { Y[y_base + 1u] = (g1_s / (1.0 + exp(-g1_s))) * u1_s; }
  }
}

// ----------------------------------------------------------------------------
// 6. Warp-32 Fused RMSNorm + Gate + Up + SwiGLU (K <= 2048)!
//    Computes RMSNorm directly while loading X into 8 KB sm_X -> eliminates
//    28 post_attention_layernorm dispatches & 28 full-GPU barriers per token!
//    Dispatch: (ceil(N / 8), M, 1), workgroup_size(128, 1, 1)
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_rmsnorm_gate_up_swiglu_w32_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let warp = tid >> 5u;
  let lane = tid & 31u;
  let r0 = wgid.x * 8u + warp * 2u;
  let m = wgid.y;
  if (m >= qp.M) { return; }

  let k_vec4 = qp.K >> 2u;
  let k_words = qp.K >> 3u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;
  let eps = bitcast<f32>(qp.eps_bits);

  // Load X & compute RMS sum-of-squares in parallel across 128 threads (K <= 2048)
  var ss: f32 = 0.0;
  var a0_x = vec4<f32>(0.0); var b0_x = vec4<f32>(0.0);
  var a1_x = vec4<f32>(0.0); var b1_x = vec4<f32>(0.0);
  {
    let l0 = tid * 2u;
    if (l0 < k_vec4) { a0_x = X[x_row_base + l0]; ss = ss + dot(a0_x, a0_x); }
    if (l0 + 1u < k_vec4) { b0_x = X[x_row_base + l0 + 1u]; ss = ss + dot(b0_x, b0_x); }
    let l1 = (128u + tid) * 2u;
    if (l1 < k_vec4) { a1_x = X[x_row_base + l1]; ss = ss + dot(a1_x, a1_x); }
    if (l1 + 1u < k_vec4) { b1_x = X[x_row_base + l1 + 1u]; ss = ss + dot(b1_x, b1_x); }
  }
  let w_ss = subgroupAdd(ss);
  if (lane == 0u) { sm_sg[warp] = vec4<f32>(w_ss, 0.0, 0.0, 0.0); }
  workgroupBarrier();
  let tot_ss = (sm_sg[0u].x + sm_sg[1u].x) + (sm_sg[2u].x + sm_sg[3u].x);
  let inv_rms = inverseSqrt(tot_ss / f32(qp.K) + eps);

  // Apply gamma & write pre-swizzled (even, odd) into 8 KB sm_X
  {
    let l0 = tid * 2u;
    let ga0 = select(vec4<f32>(0.0), norm_gamma[min(l0, k_vec4 - 1u)], l0 < k_vec4);
    let gb0 = select(vec4<f32>(0.0), norm_gamma[min(l0 + 1u, k_vec4 - 1u)], l0 + 1u < k_vec4);
    let na0 = a0_x * inv_rms * ga0;
    let nb0 = b0_x * inv_rms * gb0;
    sm_X[l0 + 0u] = vec4<f32>(na0.x, na0.z, nb0.x, nb0.z);
    sm_X[l0 + 1u] = vec4<f32>(na0.y, na0.w, nb0.y, nb0.w);

    let l1 = (128u + tid) * 2u;
    let ga1 = select(vec4<f32>(0.0), norm_gamma[min(l1, k_vec4 - 1u)], l1 < k_vec4);
    let gb1 = select(vec4<f32>(0.0), norm_gamma[min(l1 + 1u, k_vec4 - 1u)], l1 + 1u < k_vec4);
    let na1 = a1_x * inv_rms * ga1;
    let nb1 = b1_x * inv_rms * gb1;
    sm_X[l1 + 0u] = vec4<f32>(na1.x, na1.z, nb1.x, nb1.z);
    sm_X[l1 + 1u] = vec4<f32>(na1.y, na1.w, nb1.y, nb1.w);
  }
  workgroupBarrier();

  let v0 = (r0 + 0u) < qp.N;
  let v1 = (r0 + 1u) < qp.N;
  let w0b = select(0u, (r0 + 0u) * k_words, v0);
  let w1b = select(0u, (r0 + 1u) * k_words, v1);
  let s0b = select(0u, (r0 + 0u) * n_groups, v0);
  let s1b = select(0u, (r0 + 1u) * n_groups, v1);

  let g_lane = lane >> 2u;
  let ones4 = vec4<f32>(1.0);
  var ag0: f32 = 0.0; var au0: f32 = 0.0; var ag1: f32 = 0.0; var au1: f32 = 0.0;

  let sub_tiles = (n_groups + 7u) >> 3u;
  for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
    let g0 = st * 8u;
    let g = g0 + g_lane;
    if (g < n_groups) {
      let w_off = (g0 << 2u) + lane;
      let x_loc = st * 64u + (lane << 1u);
      let xe = sm_X[x_loc];
      let xo = sm_X[x_loc + 1u];
      let sx = dot(xe + xo, ones4);

      if (v0) {
        let sg = unpack2x16float(scales[s0b + g]);
        let su = unpack2x16float(scales2[s0b + g]);
        ag0 = fma(dot_word8_eo(qweight[w0b + w_off], xe, xo), sg.x, fma(sx, sg.y, ag0));
        au0 = fma(dot_word8_eo(qweight2[w0b + w_off], xe, xo), su.x, fma(sx, su.y, au0));
      }
      if (v1) {
        let sg = unpack2x16float(scales[s1b + g]);
        let su = unpack2x16float(scales2[s1b + g]);
        ag1 = fma(dot_word8_eo(qweight[w1b + w_off], xe, xo), sg.x, fma(sx, sg.y, ag1));
        au1 = fma(dot_word8_eo(qweight2[w1b + w_off], xe, xo), su.x, fma(sx, su.y, au1));
      }
    }
  }

  let g0_s = subgroupAdd(ag0); let u0_s = subgroupAdd(au0);
  let g1_s = subgroupAdd(ag1); let u1_s = subgroupAdd(au1);

  if (lane == 0u) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    if (v0) { Y[y_base + 0u] = (g0_s / (1.0 + exp(-g0_s))) * u0_s; }
    if (v1) { Y[y_base + 1u] = (g1_s / (1.0 + exp(-g1_s))) * u1_s; }
  }
}
