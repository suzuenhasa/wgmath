// ============================================================================
// wgBLAS — Subgroup-Accelerated Group-32 W4A32 Decode GEMV
// Automatically selected by wgnum when device.features.has("subgroups")!
// Works identically across ANY subgroup size (8 / 16 / 32 / 64):
//   - 64 threads/WG process 4 output rows in lockstep (4x X register reuse)
//   - 100% coalesced 128-bit vec4<u32> weight loads
//   - Hardware subgroupAdd() reduces each warp in 1 shuffle, only 1 barrier across warps!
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

var<workgroup> sm_sg: array<vec4<f32>, 16>; // supports subgroup_size down to 4 (256 B SMEM!)

fn dot_q4_group(qv: vec4<u32>, sc_packed: u32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>, x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec4<f32>, sx: f32) -> f32 {
  let sm = unpack2x16float(sc_packed);
  let w0 = qv.x; let w1 = qv.y; let w2 = qv.z; let w3 = qv.w;
  let q0 = vec4<f32>(f32(w0 & 15u), f32((w0 >> 4u) & 15u), f32((w0 >> 8u) & 15u), f32((w0 >> 12u) & 15u));
  let q1 = vec4<f32>(f32((w0 >> 16u) & 15u), f32((w0 >> 20u) & 15u), f32((w0 >> 24u) & 15u), f32((w0 >> 28u) & 15u));
  let q2 = vec4<f32>(f32(w1 & 15u), f32((w1 >> 4u) & 15u), f32((w1 >> 8u) & 15u), f32((w1 >> 12u) & 15u));
  let q3 = vec4<f32>(f32((w1 >> 16u) & 15u), f32((w1 >> 20u) & 15u), f32((w1 >> 24u) & 15u), f32((w1 >> 28u) & 15u));
  let q4 = vec4<f32>(f32(w2 & 15u), f32((w2 >> 4u) & 15u), f32((w2 >> 8u) & 15u), f32((w2 >> 12u) & 15u));
  let q5 = vec4<f32>(f32((w2 >> 16u) & 15u), f32((w2 >> 20u) & 15u), f32((w2 >> 24u) & 15u), f32((w2 >> 28u) & 15u));
  let q6 = vec4<f32>(f32(w3 & 15u), f32((w3 >> 4u) & 15u), f32((w3 >> 8u) & 15u), f32((w3 >> 12u) & 15u));
  let q7 = vec4<f32>(f32((w3 >> 16u) & 15u), f32((w3 >> 20u) & 15u), f32((w3 >> 24u) & 15u), f32((w3 >> 28u) & 15u));
  let dq = (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3))
         + (dot(q4, x4) + dot(q5, x5)) + (dot(q6, x6) + dot(q7, x7));
  return fma(dq, sm.x, sx * sm.y);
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
    let xb = x_row_base + g * 8u;
    let x0 = X[xb + 0u]; let x1 = X[xb + 1u];
    let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
    let x4 = X[xb + 4u]; let x5 = X[xb + 5u];
    let x6 = X[xb + 6u]; let x7 = X[xb + 7u];
    let sx = dot(((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)), ones4);

    acc.x = acc.x + dot_q4_group(qweight[b0 + g], scales[b0 + g], x0, x1, x2, x3, x4, x5, x6, x7, sx);
    if (v1) { acc.y = acc.y + dot_q4_group(qweight[b1 + g], scales[b1 + g], x0, x1, x2, x3, x4, x5, x6, x7, sx); }
    if (v2) { acc.z = acc.z + dot_q4_group(qweight[b2 + g], scales[b2 + g], x0, x1, x2, x3, x4, x5, x6, x7, sx); }
    if (v3) { acc.w = acc.w + dot_q4_group(qweight[b3 + g], scales[b3 + g], x0, x1, x2, x3, x4, x5, x6, x7, sx); }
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
