// ============================================================================
// wgBLAS — Asymmetric Group-32 W4A32 Quantized Linear (GEMV, Tiled GEMM, Embed)
// 100% Portable Core WGSL (zero shader-f16 required — uses unpack2x16float!)
//
// Weight Layout for W[N, K] (K must be a positive multiple of 32):
//   - qweight: array<u32> of length N * (K / 8)
//       Each group of 32 weights = 4 consecutive u32 words (8 unsigned 4-bit nibbles/u32,
//       nibble j in 0..7 at bits [4*j .. 4*j+3], value 0..15).
//   - scales:  array<u32> of length N * (K / 32)
//       1 u32 per group = pack2x16float(vec2<f32>(scale, zero_min)),
//       dequant: w = f32(nibble) * scale + zero_min.
//
// Entry points:
//   - q4_gemv  : Fast M=1..4 decode GEMV (4 rows/WG, 32 threads/row, fused scale/min algebra)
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
@group(0) @binding(2) var<storage, read> qweight: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

var<workgroup> sm_red: array<f32, 128>;
var<workgroup> sm_X: array<f32, 512>;   // 16 x 32 (2 KB)
var<workgroup> sm_W: array<f32, 1024>;  // 32 x 32 (4 KB) -> total SMEM = 6.5 KB (< 16 KiB!)

// ----------------------------------------------------------------------------
// 1. Fast Decode GEMV: Y[m, out_col_off + n] = dot(X[m, :], W[n, :])
//    Dispatch: (ceil(N / 4), M, 1), workgroup_size(128, 1, 1)
//    4 output rows/WG, 32 threads/row striding across 32-weight groups.
//    Fused algebra: sum(x * (q*s + mn)) = s * sum(x*q) + mn * sum(x) -> 2 FMAs/group!
// ----------------------------------------------------------------------------
@compute @workgroup_size(128, 1, 1)
fn q4_gemv(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let sub_row = lid.x >> 5u; // 0..3
  let lane = lid.x & 31u;    // 0..31
  let n = wgid.x * 4u + sub_row;
  let m = wgid.y;
  let valid = (n < qp.N) && (m < qp.M);

  let k_vec4 = qp.K >> 2u;
  let n_groups = qp.K >> 5u;
  let x_row_base = (qp.x_row_off + m) * k_vec4;
  let w_row_base = select(0u, n * (qp.K >> 3u), valid);
  let s_row_base = select(0u, n * n_groups, valid);

  var acc: f32 = 0.0;
  if (valid) {
    let ones4 = vec4<f32>(1.0);
    for (var g: u32 = lane; g < n_groups; g = g + 32u) {
      let sm = unpack2x16float(scales[s_row_base + g]);
      let sc = sm.x;
      let mn = sm.y;

      let wb = w_row_base + g * 4u;
      let xb = x_row_base + g * 8u;

      let w0 = qweight[wb + 0u];
      let w1 = qweight[wb + 1u];
      let w2 = qweight[wb + 2u];
      let w3 = qweight[wb + 3u];

      let x0 = X[xb + 0u]; let x1 = X[xb + 1u];
      let x2 = X[xb + 2u]; let x3 = X[xb + 3u];
      let x4 = X[xb + 4u]; let x5 = X[xb + 5u];
      let x6 = X[xb + 6u]; let x7 = X[xb + 7u];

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
      let sx = dot(((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)), ones4);
      acc = fma(dq, sc, fma(sx, mn, acc));
    }
  }

  sm_red[lid.x] = acc;
  workgroupBarrier();
  if (lane < 16u) { sm_red[lid.x] = sm_red[lid.x] + sm_red[lid.x + 16u]; }
  workgroupBarrier();
  if (lane < 8u)  { sm_red[lid.x] = sm_red[lid.x] + sm_red[lid.x + 8u]; }
  workgroupBarrier();
  if (lane < 4u)  { sm_red[lid.x] = sm_red[lid.x] + sm_red[lid.x + 4u]; }
  workgroupBarrier();
  if (lane < 2u)  { sm_red[lid.x] = sm_red[lid.x] + sm_red[lid.x + 2u]; }
  workgroupBarrier();

  if (lane == 0u && valid) {
    let val = sm_red[lid.x] + sm_red[lid.x + 1u];
    let stride = select(qp.out_stride, qp.N, qp.out_stride == 0u);
    let y_idx = m * stride + qp.out_col_off + n;
    if ((qp.flags & 1u) != 0u) {
      Y[y_idx] = Y[y_idx] + val;
    } else {
      Y[y_idx] = val;
    }
  }
}

// ----------------------------------------------------------------------------
// 2. Shared-Memory Tiled Prefill GEMM: Y[M, N] = X[M, K] * W[N, K]^T
//    Dispatch: (ceil(N / 32), ceil(M / 16), 1), workgroup_size(16, 16, 1)
//    Each workgroup computes a 16 (M) x 32 (N) output tile stepping in BK=32 (1 group).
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

  // Thread mapping for loading sm_X[16 x 32] (128 vec4 loads by threads 0..127 -> 512 floats)
  let x_r = tid >> 3u;     // 0..15 (when tid < 128)
  let x_v4 = tid & 7u;     // 0..7  (each vec4 = 4 floats)

  // Thread mapping for loading & dequantizing sm_W[32 x 32] (256 threads x 4 floats = 1024)
  let w_r = tid >> 3u;           // 0..31
  let w_half = tid & 7u;         // 0..7 (8 half-words of 4 nibbles = 32 floats)
  let w_word = w_half >> 1u;     // 0..3 (which of the 4 u32 words in group g)
  let w_shift = (w_half & 1u) * 16u; // 0 or 16
  let n_load = n_base + w_r;
  let valid_w = n_load < qp.N;
  let w_row_off = select(0u, n_load * (qp.K >> 3u), valid_w);
  let s_row_off = select(0u, n_load * n_groups, valid_w);

  for (var g: u32 = 0u; g < n_groups; g = g + 1u) {
    // Load 16x32 tile of X
    if (tid < 128u) {
      let gm = m_base + x_r;
      let v = select(vec4<f32>(0.0), X[(qp.x_row_off + gm) * k_vec4 + g * 8u + x_v4], gm < qp.M);
      let dst = x_r * 32u + x_v4 * 4u;
      sm_X[dst + 0u] = v.x;
      sm_X[dst + 1u] = v.y;
      sm_X[dst + 2u] = v.z;
      sm_X[dst + 3u] = v.w;
    }

    // Load & dequantize 32x32 tile of W
    let dst_w = w_r * 32u + w_half * 4u;
    if (valid_w) {
      let sm = unpack2x16float(scales[s_row_off + g]);
      let sc = sm.x;
      let mn = sm.y;
      let packed = qweight[w_row_off + g * 4u + w_word] >> w_shift;
      sm_W[dst_w + 0u] = fma(f32(packed & 15u), sc, mn);
      sm_W[dst_w + 1u] = fma(f32((packed >> 4u) & 15u), sc, mn);
      sm_W[dst_w + 2u] = fma(f32((packed >> 8u) & 15u), sc, mn);
      sm_W[dst_w + 3u] = fma(f32((packed >> 12u) & 15u), sc, mn);
    } else {
      sm_W[dst_w + 0u] = 0.0;
      sm_W[dst_w + 1u] = 0.0;
      sm_W[dst_w + 2u] = 0.0;
      sm_W[dst_w + 3u] = 0.0;
    }
    workgroupBarrier();

    // Inner product across BK = 32 for both output columns (lx and lx + 16)
    let xb = ly * 32u;
    let wb0 = lx * 32u;
    let wb1 = (lx + 16u) * 32u;
    for (var k: u32 = 0u; k < 32u; k = k + 4u) {
      let xv0 = sm_X[xb + k + 0u];
      let xv1 = sm_X[xb + k + 1u];
      let xv2 = sm_X[xb + k + 2u];
      let xv3 = sm_X[xb + k + 3u];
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
//    Note: reuses binding 1 as token_ids: array<u32> via bitcast? NO — clean separate
//    entry point reads token_ids via bitcast<u32>(X[t >> 2u][t & 3u]) OR dedicated
//    binding! Using bitcast on binding 1 keeps the exact same 5-binding layout!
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

  // Sharded vocab check: only write if tok_id falls in [out_col_off, out_col_off + N)
  if (tok_id < qp.out_col_off || tok_id >= qp.out_col_off + qp.N) { return; }
  let local_row = tok_id - qp.out_col_off;

  let g = k >> 5u;
  let in_g = k & 31u;
  let word_idx = in_g >> 3u;
  let nib_shift = (in_g & 7u) * 4u;
  let n_groups = qp.K >> 5u;

  let sm = unpack2x16float(scales[local_row * n_groups + g]);
  let packed = qweight[local_row * (qp.K >> 3u) + g * 4u + word_idx];
  let q = f32((packed >> nib_shift) & 15u);
  Y[t * qp.K + k] = fma(q, sm.x, sm.y);
}
