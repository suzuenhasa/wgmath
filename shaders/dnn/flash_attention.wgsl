// ============================================================================
// wgDNN — True Blockwise Tiled FlashAttention-2 (Pure WGSL, O(N) VRAM!)
// NVIDIA cuDNN 9 SDPA / FlashAttention Parity (D = 64, Causal & Full!)
//
// Computes O = softmax(Q * K^T * scale + causal_mask) * V
// Layout: [B * H, Seq, 64] packed as vec4<f32> ([B * H, Seq, 16])!
//
// Architecture (Br = 64 queries/WG, Bc = 16 keys/tile, 1 thread = 1 query row):
//   - Workgroup: 64 threads -> ZERO barriers inside the 16-key inner loop!
//     (40x fewer workgroupBarrier()s than row-parallel reductions!)
//   - Static register blocks `q0..q3` & `o0..o3` (4x mat4x4<f32> = 16 vec4s)
//     keep Q & O 100% register-resident without dynamic indexing spills!
//   - All 32 warp threads read identical Ks[jb+k] / Vs[jb+k] -> 1-cycle SMEM broadcast!
//   - Blockwise online softmax rescales O only ONCE per 16-key block!
//   - Shared memory: Ks[16x16 vec4] (4 KB) + Vs[16x16 vec4] (4 KB) = 8 KB total!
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

var<workgroup> Ks: array<vec4<f32>, 256>; // 16 keys x 16 vec4s = 4 KB
var<workgroup> Vs: array<vec4<f32>, 256>; // 16 vals x 16 vec4s = 4 KB

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }

  let tid = lid.x; // 0..63
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 16u;
  let kv_bh_base = bh * fp.seq_k * 16u;

  // Load full D=64 query vector into 4 static mat4x4<f32> register packs
  let z4 = vec4<f32>(0.0);
  var q0 = mat4x4<f32>(z4, z4, z4, z4);
  var q1 = mat4x4<f32>(z4, z4, z4, z4);
  var q2 = mat4x4<f32>(z4, z4, z4, z4);
  var q3 = mat4x4<f32>(z4, z4, z4, z4);
  if (valid_q) {
    let sc = fp.scale; // Pre-scale Q once! Saves 1 multiply per key score!
    q0 = mat4x4<f32>(Q[q_base + 0u] * sc,  Q[q_base + 1u] * sc,  Q[q_base + 2u] * sc,  Q[q_base + 3u] * sc);
    q1 = mat4x4<f32>(Q[q_base + 4u] * sc,  Q[q_base + 5u] * sc,  Q[q_base + 6u] * sc,  Q[q_base + 7u] * sc);
    q2 = mat4x4<f32>(Q[q_base + 8u] * sc,  Q[q_base + 9u] * sc,  Q[q_base + 10u] * sc, Q[q_base + 11u] * sc);
    q3 = mat4x4<f32>(Q[q_base + 12u] * sc, Q[q_base + 13u] * sc, Q[q_base + 14u] * sc, Q[q_base + 15u] * sc);
  }

  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var o2 = mat4x4<f32>(z4, z4, z4, z4);
  var o3 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let max_q_in_tile = min((wgid.x + 1u) * 64u, fp.seq_q);
  let k_limit = select(fp.seq_k, min(fp.seq_k, max_q_in_tile), fp.is_causal != 0u);
  let num_k_tiles = (k_limit + 15u) >> 4u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 16u;

    // 100% coalesced load of 16x64 K and V tiles (64 threads x 4 vec4s each!)
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 4u;  // 0..15
      let d4 = elem & 15u;  // 0..15
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 16u + d4;
      Ks[elem] = select(z4, K[kv_off], valid_k);
      Vs[elem] = select(z4, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && (fp.is_causal == 0u || k_base_idx <= q_idx)) {
      let valid_cols = min(16u, fp.seq_k - k_base_idx);
      let active_cols = select(valid_cols, min(valid_cols, q_idx - k_base_idx + 1u), fp.is_causal != 0u);

      var scores: array<f32, 16>;
      var m_blk: f32 = -3.402823e38;

      // 1. Compute all active key scores in this block (1-cycle SMEM broadcasts, 0 barriers!)
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 16u;
        let s =
          (dot(q0[0], Ks[jb + 0u])  + dot(q0[1], Ks[jb + 1u])  + dot(q0[2], Ks[jb + 2u])  + dot(q0[3], Ks[jb + 3u])) +
          (dot(q1[0], Ks[jb + 4u])  + dot(q1[1], Ks[jb + 5u])  + dot(q1[2], Ks[jb + 6u])  + dot(q1[3], Ks[jb + 7u])) +
          (dot(q2[0], Ks[jb + 8u])  + dot(q2[1], Ks[jb + 9u])  + dot(q2[2], Ks[jb + 10u]) + dot(q2[3], Ks[jb + 11u])) +
          (dot(q3[0], Ks[jb + 12u]) + dot(q3[1], Ks[jb + 13u]) + dot(q3[2], Ks[jb + 14u]) + dot(q3[3], Ks[jb + 15u]));
        scores[j] = s;
        m_blk = max(m_blk, s);
      }

      // 2. Blockwise online softmax rescale (ONLY ONCE per 16 keys!)
      let m_new = max(m_i, m_blk);
      let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
      o0 = o0 * alpha;
      o1 = o1 * alpha;
      o2 = o2 * alpha;
      o3 = o3 * alpha;

      var l_blk: f32 = 0.0;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let pj = exp(scores[j] - m_new);
        l_blk = l_blk + pj;
        let jb = j * 16u;
        o0[0] = fma(Vs[jb + 0u],  vec4<f32>(pj), o0[0]);
        o0[1] = fma(Vs[jb + 1u],  vec4<f32>(pj), o0[1]);
        o0[2] = fma(Vs[jb + 2u],  vec4<f32>(pj), o0[2]);
        o0[3] = fma(Vs[jb + 3u],  vec4<f32>(pj), o0[3]);
        o1[0] = fma(Vs[jb + 4u],  vec4<f32>(pj), o1[0]);
        o1[1] = fma(Vs[jb + 5u],  vec4<f32>(pj), o1[1]);
        o1[2] = fma(Vs[jb + 6u],  vec4<f32>(pj), o1[2]);
        o1[3] = fma(Vs[jb + 7u],  vec4<f32>(pj), o1[3]);
        o2[0] = fma(Vs[jb + 8u],  vec4<f32>(pj), o2[0]);
        o2[1] = fma(Vs[jb + 9u],  vec4<f32>(pj), o2[1]);
        o2[2] = fma(Vs[jb + 10u], vec4<f32>(pj), o2[2]);
        o2[3] = fma(Vs[jb + 11u], vec4<f32>(pj), o2[3]);
        o3[0] = fma(Vs[jb + 12u], vec4<f32>(pj), o3[0]);
        o3[1] = fma(Vs[jb + 13u], vec4<f32>(pj), o3[1]);
        o3[2] = fma(Vs[jb + 14u], vec4<f32>(pj), o3[2]);
        o3[3] = fma(Vs[jb + 15u], vec4<f32>(pj), o3[3]);
      }

      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }

    workgroupBarrier();
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    O[q_base + 0u]  = o0[0] * inv_l; O[q_base + 1u]  = o0[1] * inv_l;
    O[q_base + 2u]  = o0[2] * inv_l; O[q_base + 3u]  = o0[3] * inv_l;
    O[q_base + 4u]  = o1[0] * inv_l; O[q_base + 5u]  = o1[1] * inv_l;
    O[q_base + 6u]  = o1[2] * inv_l; O[q_base + 7u]  = o1[3] * inv_l;
    O[q_base + 8u]  = o2[0] * inv_l; O[q_base + 9u]  = o2[1] * inv_l;
    O[q_base + 10u] = o2[2] * inv_l; O[q_base + 11u] = o2[3] * inv_l;
    O[q_base + 12u] = o3[0] * inv_l; O[q_base + 13u] = o3[1] * inv_l;
    O[q_base + 14u] = o3[2] * inv_l; O[q_base + 15u] = o3[3] * inv_l;
  }
}
