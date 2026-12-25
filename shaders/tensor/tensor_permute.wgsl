// ============================================================================
// wgTENSOR — General N-D Tensor Permutation (Rank 1..8, cuTENSOR `cutensorPermute`)
// ============================================================================

struct PermuteNdParams {
  total: u32,
  rank: u32,
  alpha: f32,
  _p0: u32,
  out_shape0: vec4<u32>,
  out_shape1: vec4<u32>,
  in_stride0: vec4<u32>,
  in_stride1: vec4<u32>,
}

@group(0) @binding(0) var<uniform> pp: PermuteNdParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn get_u8(v0: vec4<u32>, v1: vec4<u32>, i: u32) -> u32 {
  switch (i) {
    case 0u: { return v0.x; }
    case 1u: { return v0.y; }
    case 2u: { return v0.z; }
    case 3u: { return v0.w; }
    case 4u: { return v1.x; }
    case 5u: { return v1.y; }
    case 6u: { return v1.z; }
    default: { return v1.w; }
  }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= pp.total) { return; }
  var rem = idx;
  var src_off: u32 = 0u;
  var d = i32(pp.rank) - 1;
  loop {
    if (d < 0) { break; }
    let ud = u32(d);
    let dim = get_u8(pp.out_shape0, pp.out_shape1, ud);
    let q = rem / dim;
    let coord = rem - q * dim;
    rem = q;
    src_off = src_off + coord * get_u8(pp.in_stride0, pp.in_stride1, ud);
    d = d - 1;
  }
  dst[idx] = pp.alpha * src[src_off];
}
