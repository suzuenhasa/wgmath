// ============================================================================
// wgBLAS — Subgroup-Accelerated Group-32 W4A32 Decode GEMV & Fused Gate+Up+SwiGLU
// Automatically selected by wgnum when device.features.has("subgroups")!
//
// Peak-bandwidth GPU optimizations:
//   - Warp-32 path (NVIDIA / Apple Silicon): 16 rows/WG (4 warps x 4 rows) sharing an
//     8 KB sm_X super-tile (2048 floats -> ONLY 1 barrier total for K=2048, 3 for K=6144!)
//   - Direct 32-bit coalesced LDG.E.U32 (32 lanes x 4 B = exact 128-byte cache line/warp!)
//   - Full-rate IEEE-754 bitcast nibble->f32 (eliminates 1/4-rate I2F bottleneck on Turing!)
//   - Zero end-of-kernel barriers via hardware subgroupAdd()!
// ============================================================================
enable subgroups;

struct Q4Params {
  M: u32,
  N: u32,
  K: u32,
  flags: u32,
  out_stride: u32,
  out_col_off: u32,
  x_row_off: u32,
  _p0: u32,
}

@group(0) @binding(0) var<uniform> qp: Q4Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qweight: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read> qweight2: array<u32>;
@group(0) @binding(6) var<storage, read> scales2: array<u32>;

var<workgroup> sm_sg: array<vec4<f32>, 16>;  // 256 B (generic subgroup fallback)
var<workgroup> sm_X: array<vec4<f32>, 512>;  // 8 KB (full 2048-float X tile -> 1 barrier!)

fn dot_word8(w: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
  let magic = vec4<u32>(0x4B000000u);
  let bias = vec4<f32>(8388608.0);
  let sh0 = vec4<u32>(0u, 4u, 8u, 12u);
  let sh1 = vec4<u32>(16u, 20u, 24u, 28u);
  let q0 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh0) & vec4<u32>(15u)) | magic) - bias;
  let q1 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh1) & vec4<u32>(15u)) | magic) - bias;
  return dot(q0, x0) + dot(q1, x1);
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

// ----------------------------------------------------------------------------
// 3. Warp-32 Peak-Bandwidth 16-Row/WG GEMV with 8 KB Full-X Super-Tile!
//    - 1 barrier total for K=2048 (3 barriers for K=6144)!
//    - 100% coalesced 128-byte LDG.E.U32 warp loads!
//    - Zero end-of-kernel reduction barriers via hardware subgroupAdd()!
//    Dispatch: (ceil(N / 16), M, 1), workgroup_size(128, 1, 1)
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_gemv_w32_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let warp = tid >> 5u; // 0..3
  let lane = tid & 31u; // 0..31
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

  let g_lane = lane >> 2u; // 0..7
  let ones4 = vec4<f32>(1.0);
  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;

  // Super-tile 2048 floats (64 groups = 512 vec4) into 8 KB sm_X ONCE!
  for (var tile_g: u32 = 0u; tile_g < n_groups; tile_g = tile_g + 64u) {
    let base_v4 = tile_g * 8u;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let loc = p * 128u + tid;
      let gk4 = base_v4 + loc;
      sm_X[loc] = select(vec4<f32>(0.0), X[x_row_base + min(gk4, k_vec4 - 1u)], gk4 < k_vec4);
    }
    workgroupBarrier();

    let sub_tiles = min(8u, (n_groups - tile_g + 7u) >> 3u);
    for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
      let g0 = tile_g + st * 8u;
      let g = g0 + g_lane;
      if (g < n_groups) {
        let w_off = (g0 << 2u) + lane;
        let x_loc = st * 64u + (lane << 1u);
        let x0 = sm_X[x_loc];
        let x1 = sm_X[x_loc + 1u];
        let sx = dot(x0 + x1, ones4);

        if (v0) {
          let sm = unpack2x16float(scales[s0b + g]);
          a0 = fma(dot_word8(qweight[w0b + w_off], x0, x1), sm.x, fma(sx, sm.y, a0));
        }
        if (v1) {
          let sm = unpack2x16float(scales[s1b + g]);
          a1 = fma(dot_word8(qweight[w1b + w_off], x0, x1), sm.x, fma(sx, sm.y, a1));
        }
        if (v2) {
          let sm = unpack2x16float(scales[s2b + g]);
          a2 = fma(dot_word8(qweight[w2b + w_off], x0, x1), sm.x, fma(sx, sm.y, a2));
        }
        if (v3) {
          let sm = unpack2x16float(scales[s3b + g]);
          a3 = fma(dot_word8(qweight[w3b + w_off], x0, x1), sm.x, fma(sx, sm.y, a3));
        }
      }
    }
    if (tile_g + 64u < n_groups) {
      workgroupBarrier();
    }
  }

  let s0 = subgroupAdd(a0);
  let s1 = subgroupAdd(a1);
  let s2 = subgroupAdd(a2);
  let s3 = subgroupAdd(a3);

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
// 4. Warp-32 Peak-Bandwidth Fused Gate+Up+SwiGLU (8 outputs/WG, 8 KB Full-X Tile!)
//    Dispatch: (ceil(N / 8), M, 1), workgroup_size(128, 1, 1)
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
    let base_v4 = tile_g * 8u;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let loc = p * 128u + tid;
      let gk4 = base_v4 + loc;
      sm_X[loc] = select(vec4<f32>(0.0), X[x_row_base + min(gk4, k_vec4 - 1u)], gk4 < k_vec4);
    }
    workgroupBarrier();

    let sub_tiles = min(8u, (n_groups - tile_g + 7u) >> 3u);
    for (var st: u32 = 0u; st < sub_tiles; st = st + 1u) {
      let g0 = tile_g + st * 8u;
      let g = g0 + g_lane;
      if (g < n_groups) {
        let w_off = (g0 << 2u) + lane;
        let x_loc = st * 64u + (lane << 1u);
        let x0 = sm_X[x_loc];
        let x1 = sm_X[x_loc + 1u];
        let sx = dot(x0 + x1, ones4);

        if (v0) {
          let sg = unpack2x16float(scales[s0b + g]);
          let su = unpack2x16float(scales2[s0b + g]);
          ag0 = fma(dot_word8(qweight[w0b + w_off], x0, x1), sg.x, fma(sx, sg.y, ag0));
          au0 = fma(dot_word8(qweight2[w0b + w_off], x0, x1), su.x, fma(sx, su.y, au0));
        }
        if (v1) {
          let sg = unpack2x16float(scales[s1b + g]);
          let su = unpack2x16float(scales2[s1b + g]);
          ag1 = fma(dot_word8(qweight[w1b + w_off], x0, x1), sg.x, fma(sx, sg.y, ag1));
          au1 = fma(dot_word8(qweight2[w1b + w_off], x0, x1), su.x, fma(sx, su.y, au1));
        }
      }
    }
    if (tile_g + 64u < n_groups) {
      workgroupBarrier();
    }
  }

  let g0_s = subgroupAdd(ag0);
  let u0_s = subgroupAdd(au0);
  let g1_s = subgroupAdd(ag1);
  let u1_s = subgroupAdd(au1);

  if (lane == 0u) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    if (v0) { Y[y_base + 0u] = (g0_s / (1.0 + exp(-g0_s))) * u0_s; }
    if (v1) { Y[y_base + 1u] = (g1_s / (1.0 + exp(-g1_s))) * u1_s; }
  }
}
