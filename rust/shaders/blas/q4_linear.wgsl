// ============================================================================
// wgBLAS — Asymmetric Group-32 W4A32 Quantized Linear (GEMV, Tiled GEMM, Embed)
// 100% Portable Core WGSL (zero shader-f16 / subgroups required — uses unpack2x16float!)
//
// Weight Layout for W[N, K] (K must be a positive multiple of 32):
//   - qweight: array<vec4<u32>> of length N * (K / 32)
//       128-bit coalesced load per 32-weight group (4 u32 words x 8 unsigned 4-bit nibbles).
//   - scales:  array<u32> of length N * (K / 32)
//       1 u32 per group = pack2x16float(vec2<f32>(scale, zero_min)),
//       dequant: w = f32(nibble) * scale + zero_min.
//
// Entry points:
//   - q4_gemv  : Fast M=1..4 decode GEMV (64 threads/WG compute 4 output rows in lockstep,
//                reusing X 4x in registers + 128-bit coalesced vec4<u32> weight loads!)
//   - q4_gemm  : Shared-memory tiled 16x32 prefill GEMM (6 KB SMEM, 16x32 weight/act reuse)
//   - q4_embed : Direct quantized token embedding lookup into FP32 [T, K]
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

var<workgroup> sm_red: array<vec4<f32>, 64>; // 1 KB (64-thread 4-row parallel reduction)
var<workgroup> sm_X: array<f32, 512>;        // 2 KB (16 x 32 prefill tile)
var<workgroup> sm_W: array<f32, 1024>;       // 4 KB (32 x 32 prefill tile) -> 7 KB total (< 16 KiB!)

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

// ----------------------------------------------------------------------------
// 1. Fast Decode GEMV: Y[m, out_col_off + n] = dot(X[m, :], W[n, :])
//    Dispatch: (ceil(N / 4), M, 1), workgroup_size(64, 1, 1)
//    All 64 threads stride across 32-weight groups in lockstep across 4 output rows!
//    - 4x fewer X reads (shared across rows r0..r3 in registers!)
//    - 100% coalesced 128-bit vec4<u32> weight loads!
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
// 2. Shared-Memory Tiled Prefill GEMM: Y[M, N] = X[M, K] * W[N, K]^T
//    Dispatch: (ceil(N / 32), ceil(M / 16), 1), workgroup_size(16, 16, 1)
// ----------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn q4_gemm(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let lx = lid.x; // 0..15 (N half-tile)
  let ly = lid.y; // 0..15 (M tile)
  let tid = ly * 16u + lx; // 0..255

  let m_base = wgid.y * 16u;
  let n_base = wgid.x * 32u;
  let k_vec4 = qp.K >> 2u;
  let n_groups = qp.K >> 5u;

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;

  let x_r = tid >> 3u;
  let x_v4 = tid & 7u;

  // 128 threads load 32 rows x 1 group (4 u32 words -> 32 floats/row: 32*4 = 128 threads x 8 floats?
  // Even better: 32 threads (tid < 32) each do 1 coalesced 128-bit vec4<u32> load? No, 256 threads x 4 floats:
  // each row r in 0..31 has 8 half-words (4 floats each) -> 256 threads balanced!)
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
// 3. Direct Quantized Token Embedding Lookup: Y[t, 0..K) = dequant(W[ids[t] - row_off, :])
//    Dispatch: (ceil(K / 256), M, 1), workgroup_size(256, 1, 1)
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
