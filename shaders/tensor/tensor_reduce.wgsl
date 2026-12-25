// ============================================================================
// wgTENSOR — Arbitrary-Axis N-D Reduction with Exact df64 Knuth TwoSum!
// NVIDIA cuTENSOR 2.0 `cutensorReduce` Parity
//
// Prepend: `core/df64.wgsl`
// Reduces an arbitrary tensor reshaped/strided into [M_out, K_red]:
//   - op == 0: Sum (exact df64 Knuth TwoSum!)
//   - op == 1: Mean (exact df64 Sum / K_red!)
//   - op == 2: Max
//   - op == 3: Min
//   - op == 4: L2 Norm (sqrt(exact df64 sum of squares!))
//   - op == 5: SumSq
//
// Entry points:
//   - reduce_contig:    Fast coalesced 2D reduction [M_out, K_red] -> [M_out]
//   - reduce_strided_nd: General N-D strided reduction across any subset of axes!
// ============================================================================

struct ReduceParams {
  m_out: u32,
  k_red: u32,
  op: u32,
  alpha_f32: f32,
  beta_f32: f32,
  out_rank: u32,
  red_rank: u32,
  df_zero: f32,
  out_shape: vec4<u32>,
  out_in_stride: vec4<u32>,
  red_shape: vec4<u32>,
  red_in_stride: vec4<u32>,
}

@group(0) @binding(0) var<uniform> rp: ReduceParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_df64: array<vec2<f32>>;

var<workgroup> sm_df: array<vec2<f32>, 256>;
var<workgroup> sm_f: array<f32, 256>;

fn get4(v: vec4<u32>, i: u32) -> u32 {
  switch (i) {
    case 0u: { return v.x; }
    case 1u: { return v.y; }
    case 2u: { return v.z; }
    default: { return v.w; }
  }
}

fn finish_op(df_acc: vec2<f32>, f_acc: f32) -> vec2<f32> {
  if (rp.op == 0u || rp.op == 5u) { return df_acc; }
  if (rp.op == 1u) {
    let inv_k = 1.0 / f32(max(rp.k_red, 1u));
    return df_mul_f32_dekker(df_acc, inv_k);
  }
  if (rp.op == 4u) {
    return vec2<f32>(sqrt(max(df_acc.x + df_acc.y, 0.0)), 0.0);
  }
  return vec2<f32>(f_acc, 0.0);
}

fn df_mul_f32_dekker(a: vec2<f32>, s: f32) -> vec2<f32> {
  return df_mul(a, vec2<f32>(s, 0.0));
}

// 1. Coalesced [M_out, K_red] -> [M_out] (1 workgroup of 256 threads per output row!)
@compute @workgroup_size(256)
fn reduce_contig(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  df_init(rp.df_zero, 1.0 + rp.df_zero);
  let row = wgid.x;
  if (row >= rp.m_out) { return; }
  let tid = lid.x;
  let base = row * rp.k_red;
  let is_minmax = (rp.op == 2u || rp.op == 3u);
  let is_sq = (rp.op == 4u || rp.op == 5u);

  var acc_df = vec2<f32>(0.0, 0.0);
  var acc_f = select(-3.402823e38, 3.402823e38, rp.op == 3u);

  for (var k = tid; k < rp.k_red; k = k + 256u) {
    let v = src[base + k];
    if (is_minmax) {
      acc_f = select(max(acc_f, v), min(acc_f, v), rp.op == 3u);
    } else {
      let term = select(vec2<f32>(v, 0.0), df_mul(vec2<f32>(v, 0.0), vec2<f32>(v, 0.0)), is_sq);
      acc_df = df_add(acc_df, term);
    }
  }

  sm_df[tid] = acc_df;
  sm_f[tid] = acc_f;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      if (is_minmax) {
        sm_f[tid] = select(max(sm_f[tid], sm_f[tid + stride]), min(sm_f[tid], sm_f[tid + stride]), rp.op == 3u);
      } else {
        sm_df[tid] = df_add(sm_df[tid], sm_df[tid + stride]);
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    let res = finish_op(sm_df[0], sm_f[0]);
    let scaled = df_mul_f32_dekker(res, rp.alpha_f32);
    var out_df = scaled;
    if (rp.beta_f32 != 0.0) {
      let old_raw = dst_df64[row];
      let has_df = (old_raw.x != 0.0) || (old_raw.y != 0.0);
      let old_df = select(vec2<f32>(dst[row], 0.0), old_raw, has_df);
      out_df = df_add(scaled, df_mul_f32_dekker(old_df, rp.beta_f32));
    }
    dst[row] = out_df.x + out_df.y;
    dst_df64[row] = out_df;
  }
}

// 2. General arbitrary-axis N-D strided reduction (no transpose required!)
@compute @workgroup_size(256)
fn reduce_strided_nd(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  df_init(rp.df_zero, 1.0 + rp.df_zero);
  let out_idx = wgid.x;
  if (out_idx >= rp.m_out) { return; }
  let tid = lid.x;

  // Decode output coordinate -> base offset in input tensor
  var rem_o = out_idx;
  var base_off: u32 = 0u;
  var d = i32(rp.out_rank) - 1;
  loop {
    if (d < 0) { break; }
    let ud = u32(d);
    let dim = get4(rp.out_shape, ud);
    let q = rem_o / dim;
    let coord = rem_o - q * dim;
    rem_o = q;
    base_off = base_off + coord * get4(rp.out_in_stride, ud);
    d = d - 1;
  }

  let is_minmax = (rp.op == 2u || rp.op == 3u);
  let is_sq = (rp.op == 4u || rp.op == 5u);
  var acc_df = vec2<f32>(0.0, 0.0);
  var acc_f = select(-3.402823e38, 3.402823e38, rp.op == 3u);

  for (var k = tid; k < rp.k_red; k = k + 256u) {
    var rem_r = k;
    var r_off: u32 = base_off;
    var rd = i32(rp.red_rank) - 1;
    loop {
      if (rd < 0) { break; }
      let urd = u32(rd);
      let dim = get4(rp.red_shape, urd);
      let q = rem_r / dim;
      let coord = rem_r - q * dim;
      rem_r = q;
      r_off = r_off + coord * get4(rp.red_in_stride, urd);
      rd = rd - 1;
    }
    let v = src[r_off];
    if (is_minmax) {
      acc_f = select(max(acc_f, v), min(acc_f, v), rp.op == 3u);
    } else {
      let term = select(vec2<f32>(v, 0.0), df_mul(vec2<f32>(v, 0.0), vec2<f32>(v, 0.0)), is_sq);
      acc_df = df_add(acc_df, term);
    }
  }

  sm_df[tid] = acc_df;
  sm_f[tid] = acc_f;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      if (is_minmax) {
        sm_f[tid] = select(max(sm_f[tid], sm_f[tid + stride]), min(sm_f[tid], sm_f[tid + stride]), rp.op == 3u);
      } else {
        sm_df[tid] = df_add(sm_df[tid], sm_df[tid + stride]);
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    let res = finish_op(sm_df[0], sm_f[0]);
    let scaled = df_mul_f32_dekker(res, rp.alpha_f32);
    var out_df = scaled;
    if (rp.beta_f32 != 0.0) {
      let old_raw = dst_df64[out_idx];
      let has_df = (old_raw.x != 0.0) || (old_raw.y != 0.0);
      let old_df = select(vec2<f32>(dst[out_idx], 0.0), old_raw, has_df);
      out_df = df_add(scaled, df_mul_f32_dekker(old_df, rp.beta_f32));
    }
    dst[out_idx] = out_df.x + out_df.y;
    dst_df64[out_idx] = out_df;
  }
}
