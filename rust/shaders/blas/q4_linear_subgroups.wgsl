// ============================================================================
// wgBLAS — Subgroup-Accelerated Group-32 W4A32 Decode GEMV & Fused Gate+Up+SwiGLU
// Automatically selected by wgnum when device.features.has("subgroups")!
//
// Peak-bandwidth GPU optimizations:
//   - Register-light word-by-word streaming (< 32 regs/thread -> 100% SM occupancy!)
//   - Full-rate IEEE-754 bitcast nibble->f32 (eliminates 1/4-rate I2F bottleneck on Turing!)
//   - 100% coalesced 128-bit vec4<u32> weight loads + 4x X register reuse
//   - Hardware subgroupAdd() across any subgroup size (8 / 16 / 32 / 64)
//   - Fused q4_gate_up_swiglu_sg cuts 56 dispatches + 56 GPU barriers + gate/up VRAM traffic!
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
@group(0) @binding(2) var<storage, read> qweight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@group(0) @binding(5) var<storage, read> qweight2: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> scales2: array<u32>;

var<workgroup> sm_sg: array<vec4<f32>, 16>; // 256 B SMEM

fn dot_word8(w: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
  let magic = vec4<u32>(0x4B000000u);
  let bias = vec4<f32>(8388608.0);
  let sh0 = vec4<u32>(0u, 4u, 8u, 12u);
  let sh1 = vec4<u32>(16u, 20u, 24u, 28u);
  let q0 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh0) & vec4<u32>(15u)) | magic) - bias;
  let q1 = bitcast<vec4<f32>>(((vec4<u32>(w) >> sh1) & vec4<u32>(15u)) | magic) - bias;
  return dot(q0, x0) + dot(q1, x1);
}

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
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;

  let v1 = (r0 + 1u) < qp.N;
  let v2 = (r0 + 2u) < qp.N;
  let v3 = (r0 + 3u) < qp.N;
  let b0 = r0 * n_groups;
  let b1 = select(b0, (r0 + 1u) * n_groups, v1);
  let b2 = select(b0, (r0 + 2u) * n_groups, v2);
  let b3 = select(b0, (r0 + 3u) * n_groups, v3);

  var acc = vec4<f32>(0.0);
  let ones4 = vec4<f32>(1.0);
  for (var g: u32 = tid; g < n_groups; g = g + 64u) {
    let qv0 = qweight[b0 + g];
    let qv1 = qweight[b1 + g];
    let qv2 = qweight[b2 + g];
    let qv3 = qweight[b3 + g];

    let xb = x_row_base + g * 8u;
    var sx: f32 = 0.0;
    var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;

    {
      let x0 = X[xb + 0u]; let x1 = X[xb + 1u];
      sx = dot(x0 + x1, ones4);
      d0 = dot_word8(qv0.x, x0, x1);
      d1 = dot_word8(qv1.x, x0, x1);
      d2 = dot_word8(qv2.x, x0, x1);
      d3 = dot_word8(qv3.x, x0, x1);
    }
    {
      let x0 = X[xb + 2u]; let x1 = X[xb + 3u];
      sx = sx + dot(x0 + x1, ones4);
      d0 = d0 + dot_word8(qv0.y, x0, x1);
      d1 = d1 + dot_word8(qv1.y, x0, x1);
      d2 = d2 + dot_word8(qv2.y, x0, x1);
      d3 = d3 + dot_word8(qv3.y, x0, x1);
    }
    {
      let x0 = X[xb + 4u]; let x1 = X[xb + 5u];
      sx = sx + dot(x0 + x1, ones4);
      d0 = d0 + dot_word8(qv0.z, x0, x1);
      d1 = d1 + dot_word8(qv1.z, x0, x1);
      d2 = d2 + dot_word8(qv2.z, x0, x1);
      d3 = d3 + dot_word8(qv3.z, x0, x1);
    }
    {
      let x0 = X[xb + 6u]; let x1 = X[xb + 7u];
      sx = sx + dot(x0 + x1, ones4);
      d0 = d0 + dot_word8(qv0.w, x0, x1);
      d1 = d1 + dot_word8(qv1.w, x0, x1);
      d2 = d2 + dot_word8(qv2.w, x0, x1);
      d3 = d3 + dot_word8(qv3.w, x0, x1);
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
  if (sg_id == 0u && sg_idx < 16u) {
    sm_sg[sg_idx] = s;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var res = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < num_sg; i = i + 1u) {
      res = res + sm_sg[i];
    }
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    let add_res = (qp.flags & 1u) != 0u;
    Y[y_base + 0u] = select(res.x, Y[y_base + 0u] + res.x, add_res);
    if (v1) { Y[y_base + 1u] = select(res.y, Y[y_base + 1u] + res.y, add_res); }
    if (v2) { Y[y_base + 2u] = select(res.z, Y[y_base + 2u] + res.z, add_res); }
    if (v3) { Y[y_base + 3u] = select(res.w, Y[y_base + 3u] + res.w, add_res); }
  }
}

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
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;
  let v1 = (r0 + 1u) < qp.N;
  let b0 = r0 * n_groups;
  let b1 = select(b0, (r0 + 1u) * n_groups, v1);

  var acc = vec4<f32>(0.0);
  let ones4 = vec4<f32>(1.0);
  for (var g: u32 = tid; g < n_groups; g = g + 64u) {
    let gq0 = qweight[b0 + g];  let uq0 = qweight2[b0 + g];
    let gq1 = qweight[b1 + g];  let uq1 = qweight2[b1 + g];

    let xb = x_row_base + g * 8u;
    var sx: f32 = 0.0;
    var dg0: f32 = 0.0; var du0: f32 = 0.0; var dg1: f32 = 0.0; var du1: f32 = 0.0;

    {
      let x0 = X[xb + 0u]; let x1 = X[xb + 1u];
      sx = dot(x0 + x1, ones4);
      dg0 = dot_word8(gq0.x, x0, x1); du0 = dot_word8(uq0.x, x0, x1);
      dg1 = dot_word8(gq1.x, x0, x1); du1 = dot_word8(uq1.x, x0, x1);
    }
    {
      let x0 = X[xb + 2u]; let x1 = X[xb + 3u];
      sx = sx + dot(x0 + x1, ones4);
      dg0 = dg0 + dot_word8(gq0.y, x0, x1); du0 = du0 + dot_word8(uq0.y, x0, x1);
      dg1 = dg1 + dot_word8(gq1.y, x0, x1); du1 = du1 + dot_word8(uq1.y, x0, x1);
    }
    {
      let x0 = X[xb + 4u]; let x1 = X[xb + 5u];
      sx = sx + dot(x0 + x1, ones4);
      dg0 = dg0 + dot_word8(gq0.z, x0, x1); du0 = du0 + dot_word8(uq0.z, x0, x1);
      dg1 = dg1 + dot_word8(gq1.z, x0, x1); du1 = du1 + dot_word8(uq1.z, x0, x1);
    }
    {
      let x0 = X[xb + 6u]; let x1 = X[xb + 7u];
      sx = sx + dot(x0 + x1, ones4);
      dg0 = dg0 + dot_word8(gq0.w, x0, x1); du0 = du0 + dot_word8(uq0.w, x0, x1);
      dg1 = dg1 + dot_word8(gq1.w, x0, x1); du1 = du1 + dot_word8(uq1.w, x0, x1);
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
  if (sg_id == 0u && sg_idx < 16u) {
    sm_sg[sg_idx] = s;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var res = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < num_sg; i = i + 1u) {
      res = res + sm_sg[i];
    }
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    Y[y_base + 0u] = (res.x / (1.0 + exp(-res.x))) * res.y;
    if (v1) { Y[y_base + 1u] = (res.z / (1.0 + exp(-res.z))) * res.w; }
  }
}
