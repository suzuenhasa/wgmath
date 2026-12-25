// ============================================================================
// wgDNN — Zero-Spill Tiled FlashAttention-2 (Pure WGSL, O(N) VRAM!)
// NVIDIA cuDNN 9 SDPA / FlashAttention Parity (supports D = 64, Causal & Full!)
//
// Computes O = softmax(Q * K^T * scale + causal_mask) * V
// Layout: [B * H, Seq, 64] packed as vec4<f32> ([B * H, Seq, 16])!
//
// Workgroup: (16, 16, 1) = 256 threads handling Br = 16 query rows x D = 64:
//   - lid.y = qr (0..15): query row within tile
//   - lid.x = d4 (0..15): vec4 slice of head_dim D=64 -> ZERO register spills!
//   - Streams K & V in Bc = 16 blocks into ~9.5 KB SMEM (high SM occupancy!)
//   - Never materializes the N x N attention matrix in VRAM!
// ============================================================================

struct FlashAttnParams {
  batch_heads: u32, // B * H
  seq_q: u32,
  seq_k: u32,
  is_causal: u32,   // 1 = causal mask (k_idx > q_idx masked to -inf)
  scale: f32,       // 1 / sqrt(64) = 0.125
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> fp: FlashAttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4<f32>>;

// Shared memory: Ks[16][16] (4 KB) + Vs[16][16] (4 KB) + sm_dot[16][16] (1 KB) = 9 KB!
var<workgroup> Ks: array<vec4<f32>, 256>;
var<workgroup> Vs: array<vec4<f32>, 256>;
var<workgroup> sm_dot: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }

  let qr = lid.y; // 0..15
  let d4 = lid.x; // 0..15 (covers 64 floats as 16 vec4s)
  let q_idx = wgid.x * 16u + qr;
  let valid_q = q_idx < fp.seq_q;

  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 16u;
  let kv_bh_base = bh * fp.seq_k * 16u;

  // Keep Q slice and running output accumulator strictly in registers (ZERO spills!)
  let q_reg = select(vec4<f32>(0.0), Q[q_base + d4], valid_q);
  var o_reg = vec4<f32>(0.0);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  // Early causal cutoff: skip all K/V blocks strictly beyond max query row in this tile!
  let max_q_in_tile = min((wgid.x + 1u) * 16u, fp.seq_q);
  let k_limit = select(fp.seq_k, min(fp.seq_k, max_q_in_tile), fp.is_causal != 0u);
  let num_k_tiles = (k_limit + 15u) >> 4u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 16u;
    let k_row = k_base_idx + qr;
    let valid_k = k_row < fp.seq_k;

    // Coalesced cooperative load of 16x64 K tile and 16x64 V tile
    let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 16u + d4;
    Ks[qr * 16u + d4] = select(vec4<f32>(0.0), K[kv_off], valid_k);
    Vs[qr * 16u + d4] = select(vec4<f32>(0.0), V[kv_off], valid_k);
    workgroupBarrier();

    // Process all 16 key/value rows in this tile
    let valid_cols = min(16u, fp.seq_k - k_base_idx);
    for (var j: u32 = 0u; j < valid_cols; j = j + 1u) {
      let k_idx = k_base_idx + j;

      // Parallel 16-lane dot product across D=64 for query row qr vs key row j
      let p_dot = dot(q_reg, Ks[j * 16u + d4]);
      sm_dot[qr * 16u + d4] = p_dot;
      workgroupBarrier();

      // 4-step tree reduction within row qr (16 -> 8 -> 4 -> 2 -> 1)
      if (d4 < 8u) { sm_dot[qr * 16u + d4] = sm_dot[qr * 16u + d4] + sm_dot[qr * 16u + d4 + 8u]; }
      workgroupBarrier();
      if (d4 < 4u) { sm_dot[qr * 16u + d4] = sm_dot[qr * 16u + d4] + sm_dot[qr * 16u + d4 + 4u]; }
      workgroupBarrier();
      if (d4 < 2u) { sm_dot[qr * 16u + d4] = sm_dot[qr * 16u + d4] + sm_dot[qr * 16u + d4 + 2u]; }
      workgroupBarrier();

      let raw_score = (sm_dot[qr * 16u + 0u] + sm_dot[qr * 16u + 1u]) * fp.scale;
      let masked = (fp.is_causal != 0u) && (k_idx > q_idx);

      if (!masked && valid_q) {
        let m_new = max(m_i, raw_score);
        let alpha_scale = select(0.0, exp(m_i - m_new), l_i > 0.0);
        let p_ij = exp(raw_score - m_new);
        l_i = l_i * alpha_scale + p_ij;
        o_reg = o_reg * alpha_scale + Vs[j * 16u + d4] * p_ij;
        m_i = m_new;
      }
      workgroupBarrier();
    }
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    O[q_base + d4] = o_reg * inv_l;
  }
}
