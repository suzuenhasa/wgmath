// ============================================================================
// wgBLAS — Asymmetric Group-32 W4A32 Quantized Linear (GEMV, Fused SwiGLU, GEMM, Embed)
// 100% Portable Core WGSL (zero shader-f16 / subgroups required — uses unpack2x16float!)
//
// Register-light word-streaming unpack + IEEE-754 bitcast float trick (zero slow I2F!)
// ============================================================================

struct Q4Params {
  M: u32,           // batch / sequence tokens (or num_tokens for embed)
  N: u32,           // output rows in this weight shard
  K: u32,           // input hidden dim (multiple of 32)
  flags: u32,       // bit 0: add_residual (Y += X*W^T)
  out_stride: u32,  // row stride of Y (0 => N)
  out_col_off: u32, // column offset into Y (or row_offset for sharded q4_embed)
  x_row_off: u32,   // starting row offset into X (in rows of K)
  _p0: u32,
}

@group(0) @binding(0) var<uniform> qp: Q4Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> qweight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
// Optional extra bindings used only by fused q4_gate_up_swiglu
@group(0) @binding(5) var<storage, read> qweight2: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> scales2: array<u32>;

var<workgroup> sm_red: array<vec4<f32>, 64>; // 1 KB
var<workgroup> sm_X: array<f32, 512>;        // 2 KB
var<workgroup> sm_W: array<f32, 1024>;       // 4 KB -> 7 KB total (< 16 KiB!)

// Fast full-rate IEEE-754 nibble->f32 dot (exact for q in 0..15, zero slow integer-to-float!)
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
// 1. Register-Light Coalesced Decode GEMV (64 threads/WG, 4 rows in lockstep)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn q4_gemv(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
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

    // Stream 1 word (8 weights = 2 vec4s of X) at a time -> <32 regs/thread, 100% occupancy!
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

  sm_red[tid] = acc;
  workgroupBarrier();
  if (tid < 32u) { sm_red[tid] = sm_red[tid] + sm_red[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sm_red[tid] = sm_red[tid] + sm_red[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 2u]; }
  workgroupBarrier();

  if (tid == 0u) {
    let res = sm_red[0u] + sm_red[1u];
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
// 2. Fused Gate + Up + SwiGLU Decode: Y[n] = silu(dot(X, W_gate[n])) * dot(X, W_up[n])
//    Dispatch: (ceil(N / 2), M, 1), workgroup_size(64, 1, 1)
//    Reads X ONCE for both gate & up and eliminates intermediate gate/up buffers!
// ----------------------------------------------------------------------------
@compute @workgroup_size(64, 1, 1)
fn q4_gate_up_swiglu(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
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

  // acc = (gate0, up0, gate1, up1)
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

  sm_red[tid] = acc;
  workgroupBarrier();
  if (tid < 32u) { sm_red[tid] = sm_red[tid] + sm_red[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sm_red[tid] = sm_red[tid] + sm_red[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u)  { sm_red[tid] = sm_red[tid] + sm_red[tid + 2u]; }
  workgroupBarrier();

  if (tid == 0u) {
    let res = sm_red[0u] + sm_red[1u];
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_base = m * stride + qp.out_col_off + r0;
    Y[y_base + 0u] = (res.x / (1.0 + exp(-res.x))) * res.y;
    if (v1) { Y[y_base + 1u] = (res.z / (1.0 + exp(-res.z))) * res.w; }
  }
}

// ----------------------------------------------------------------------------
// 3. Shared-Memory Tiled Prefill GEMM: Y[M, N] = X[M, K] * W[N, K]^T
//    Dispatch: (ceil(N / 32), ceil(M / 16), 1), workgroup_size(16, 16, 1)
// ----------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn q4_gemm(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;

  let m_base = wgid.y * 16u;
  let n_base = wgid.x * 32u;
  let k_vec4 = qp.K >> 2u;
  let n_groups = qp.K >> 5u;

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;

  let x_r = tid >> 3u;
  let x_v4 = tid & 7u;
  let w_r = tid >> 3u;
  let w_half = tid & 7u;
  let w_word = w_half >> 1u;
  let w_shift = (w_half & 1u) * 16u;
  let n_load = n_base + w_r;
  let valid_w = n_load < qp.N;
  let g_row_off = select(0u, n_load * n_groups, valid_w);

  for (var g: u32 = 0u; g < n_groups; g = g + 1u) {
    if (tid < 128u) {
      let gm = m_base + x_r;
      let v = select(vec4<f32>(0.0), X[(qp.x_row_off + gm) * k_vec4 + g * 8u + x_v4], gm < qp.M);
      let dst = x_r * 32u + x_v4 * 4u;
      sm_X[dst + 0u] = v.x; sm_X[dst + 1u] = v.y;
      sm_X[dst + 2u] = v.z; sm_X[dst + 3u] = v.w;
    }

    let dst_w = w_r * 32u + w_half * 4u;
    if (valid_w) {
      let sm = unpack2x16float(scales[g_row_off + g]);
      let sc = sm.x;
      let mn = sm.y;
      let qv = qweight[g_row_off + g];
      let word = select(select(qv.x, qv.y, w_word == 1u), select(qv.z, qv.w, w_word == 3u), w_word >= 2u);
      let packed = word >> w_shift;
      sm_W[dst_w + 0u] = fma(f32(packed & 15u), sc, mn);
      sm_W[dst_w + 1u] = fma(f32((packed >> 4u) & 15u), sc, mn);
      sm_W[dst_w + 2u] = fma(f32((packed >> 8u) & 15u), sc, mn);
      sm_W[dst_w + 3u] = fma(f32((packed >> 12u) & 15u), sc, mn);
    } else {
      sm_W[dst_w + 0u] = 0.0; sm_W[dst_w + 1u] = 0.0;
      sm_W[dst_w + 2u] = 0.0; sm_W[dst_w + 3u] = 0.0;
    }
    workgroupBarrier();

    let xb = ly * 32u;
    let wb0 = lx * 32u;
    let wb1 = (lx + 16u) * 32u;
    for (var k: u32 = 0u; k < 32u; k = k + 4u) {
      let xv0 = sm_X[xb + k + 0u]; let xv1 = sm_X[xb + k + 1u];
      let xv2 = sm_X[xb + k + 2u]; let xv3 = sm_X[xb + k + 3u];
      acc0 = fma(xv0, sm_W[wb0 + k + 0u], fma(xv1, sm_W[wb0 + k + 1u], fma(xv2, sm_W[wb0 + k + 2u], fma(xv3, sm_W[wb0 + k + 3u], acc0))));
      acc1 = fma(xv0, sm_W[wb1 + k + 0u], fma(xv1, sm_W[wb1 + k + 1u], fma(xv2, sm_W[wb1 + k + 2u], fma(xv3, sm_W[wb1 + k + 3u], acc1))));
    }
    workgroupBarrier();
  }

  let gm = m_base + ly;
  if (gm < qp.M) {
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let gn0 = n_base + lx;
    let gn1 = gn0 + 16u;
    let add_res = (qp.flags & 1u) != 0u;
    if (gn0 < qp.N) {
      let idx0 = gm * stride + qp.out_col_off + gn0;
      Y[idx0] = select(acc0, Y[idx0] + acc0, add_res);
    }
    if (gn1 < qp.N) {
      let idx1 = gm * stride + qp.out_col_off + gn1;
      Y[idx1] = select(acc1, Y[idx1] + acc1, add_res);
    }
  }
}

// ----------------------------------------------------------------------------
// 4. Direct Quantized Token Embedding Lookup: Y[t, 0..K) = dequant(W[ids[t] - row_off, :])
// ----------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn q4_embed(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let k = wgid.x * 256u + lid.x;
  let t = wgid.y;
  if (k >= qp.K || t >= qp.M) { return; }

  let v4 = X[t >> 2u];
  let lane = t & 3u;
  var tok_f = v4.x;
  if (lane == 1u) { tok_f = v4.y; }
  else if (lane == 2u) { tok_f = v4.z; }
  else if (lane == 3u) { tok_f = v4.w; }
  let tok_id = bitcast<u32>(tok_f);

  if (tok_id < qp.out_col_off || tok_id >= qp.out_col_off + qp.N) { return; }
  let local_row = tok_id - qp.out_col_off;

  let g = k >> 5u;
  let in_g = k & 31u;
  let word_idx = in_g >> 3u;
  let nib_shift = (in_g & 7u) * 4u;
  let n_groups = qp.K >> 5u;

  let sm = unpack2x16float(scales[local_row * n_groups + g]);
  let qv = qweight[local_row * n_groups + g];
  let packed = select(select(qv.x, qv.y, word_idx == 1u), select(qv.z, qv.w, word_idx == 3u), word_idx >= 2u);
  let q = f32((packed >> nib_shift) & 15u);
  Y[t * qp.K + k] = fma(q, sm.x, sm.y);
}
