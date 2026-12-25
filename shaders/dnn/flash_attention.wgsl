// ============================================================================
// wgDNN — FlashAttention-2-Style Forward Attention (Pure WGSL, O(N) VRAM!)
// Supports FP32, D = 32 / 64 / 128, MHA / GQA / MQA, Full / Upper-Left Causal /
// Lower-Right Causal (FA 2.1+ KV-cache decoding), and optional Log-Sum-Exp (LSE)!
//
// Computes O = softmax(Q * K^T * scale + mask) * V
// Layout: Q, O: [B * H_q,  SeqQ, D] packed as vec4<f32> ([B * H_q,  SeqQ, D/4])
//         K, V: [B * H_kv, SeqK, D] packed as vec4<f32> ([B * H_kv, SeqK, D/4])
//         Lse:  [B * H_q,  SeqQ]    f32 (optional, only bound by *_lse entry points)
//
// Architecture (Br = 64 queries/WG, Bc = 16 for D=32/64, Bc = 8 for D=128):
//   - Split-Q work partitioning (64 threads/WG, 1 query row/thread) -> ZERO
//     barriers inside the inner key-tile loop!
//   - Unnormalized output accumulators rescaled ONCE per key tile and divided
//     once at the end (FlashAttention-2 forward algorithm).
//   - Shared memory: Ks[256 vec4] (4 KB) + Vs[256 vec4] (4 KB) = 8 KB total
//     (fits inside the universal 16 KB WebGPU workgroup storage guarantee!).
//   - Entry points:
//       * main / fa2_d64  (D = 64, 5 bindings — backwards compatible)
//       * fa2_d32         (D = 32, 5 bindings)
//       * fa2_d128        (D = 128, 5 bindings)
//       * fa2_d32_lse / fa2_d64_lse / fa2_d128_lse (6 bindings, writes LSE)
// ============================================================================

struct FlashAttnParams {
  batch_heads: u32, // B * H_q
  seq_q: u32,
  seq_k: u32,
  causal_mode: u32, // 0 = full, 1 = upper-left (k <= q), 2 = lower-right (k <= q + seq_k - seq_q)
  scale: f32,       // 1 / sqrt(D)
  gqa_ratio: u32,   // max(H_q / H_kv, 1); 0 or 1 = standard MHA
  kv_stride: u32,   // KV-cache stride per head (0 => seq_k, for zero-copy KV-cache!)
  _p2: u32,
}

@group(0) @binding(0) var<uniform> fp: FlashAttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Lse: array<f32>;

var<workgroup> Ks: array<vec4<f32>, 256>; // 4 KB (16x8 for D=32, 16x16 for D=64, 8x32 for D=128)
var<workgroup> Vs: array<vec4<f32>, 256>; // 4 KB
var<workgroup> sm_m: array<f32, 64>;      // 256 B (decode parallel softmax merge)
var<workgroup> sm_l: array<f32, 64>;      // 256 B (8.5 KB total SMEM < 16 KiB!)

fn visible_k_count(q_idx: u32) -> u32 {
  if (fp.causal_mode == 0u) {
    return fp.seq_k;
  }
  if (fp.causal_mode == 1u) {
    return min(fp.seq_k, q_idx + 1u);
  }
  // causal_mode == 2u: lower-right causal alignment (FA 2.1+ KV-cache decoding)
  let end_i = i32(q_idx) + i32(fp.seq_k) - i32(fp.seq_q) + 1;
  return u32(clamp(end_i, 0, i32(fp.seq_k)));
}

// ---------------- D = 32 Core (8 vec4s/row, Bc = 16 keys/tile) ----------------
fn run_fa2_d32(wgid: vec3<u32>, lid: vec3<u32>) -> f32 {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 8u;
  let kv_bh_base = kv_bh * kv_s * 8u;

  let z4 = vec4<f32>(0.0);
  var q0 = mat4x4<f32>(z4, z4, z4, z4);
  var q1 = mat4x4<f32>(z4, z4, z4, z4);
  if (valid_q) {
    let sc = fp.scale;
    q0 = mat4x4<f32>(Q[q_base + 0u] * sc, Q[q_base + 1u] * sc, Q[q_base + 2u] * sc, Q[q_base + 3u] * sc);
    q1 = mat4x4<f32>(Q[q_base + 4u] * sc, Q[q_base + 5u] * sc, Q[q_base + 6u] * sc, Q[q_base + 7u] * sc);
  }

  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 15u) >> 4u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 16u;

    // Coalesced load of 16x32 K and V tiles (64 threads x 2 vec4s each = 128 vec4s)
    for (var p: u32 = 0u; p < 2u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 3u;  // 0..15
      let d4 = elem & 7u;   // 0..7
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 8u + d4;
      Ks[elem] = select(z4, K[kv_off], valid_k);
      Vs[elem] = select(z4, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(16u, my_vis_k - k_base_idx);
      var scores: array<f32, 16>;
      var m_blk: f32 = -3.402823e38;

      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 8u;
        let s =
          (dot(q0[0], Ks[jb + 0u]) + dot(q0[1], Ks[jb + 1u]) + dot(q0[2], Ks[jb + 2u]) + dot(q0[3], Ks[jb + 3u])) +
          (dot(q1[0], Ks[jb + 4u]) + dot(q1[1], Ks[jb + 5u]) + dot(q1[2], Ks[jb + 6u]) + dot(q1[3], Ks[jb + 7u]));
        scores[j] = s;
        m_blk = max(m_blk, s);
      }

      let m_new = max(m_i, m_blk);
      let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
      o0 = o0 * alpha;
      o1 = o1 * alpha;

      var l_blk: f32 = 0.0;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let pj = exp(scores[j] - m_new);
        l_blk = l_blk + pj;
        let jb = j * 8u;
        let vp = vec4<f32>(pj);
        o0[0] = fma(Vs[jb + 0u], vp, o0[0]);
        o0[1] = fma(Vs[jb + 1u], vp, o0[1]);
        o0[2] = fma(Vs[jb + 2u], vp, o0[2]);
        o0[3] = fma(Vs[jb + 3u], vp, o0[3]);
        o1[0] = fma(Vs[jb + 4u], vp, o1[0]);
        o1[1] = fma(Vs[jb + 5u], vp, o1[1]);
        o1[2] = fma(Vs[jb + 6u], vp, o1[2]);
        o1[3] = fma(Vs[jb + 7u], vp, o1[3]);
      }

      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }

    workgroupBarrier();
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    O[q_base + 0u] = o0[0] * inv_l; O[q_base + 1u] = o0[1] * inv_l;
    O[q_base + 2u] = o0[2] * inv_l; O[q_base + 3u] = o0[3] * inv_l;
    O[q_base + 4u] = o1[0] * inv_l; O[q_base + 5u] = o1[1] * inv_l;
    O[q_base + 6u] = o1[2] * inv_l; O[q_base + 7u] = o1[3] * inv_l;
  }
  return select(-3.402823e38, m_i + log(l_i), l_i > 0.0);
}

// ---------------- D = 64 Core (16 vec4s/row, Bc = 16 keys/tile) ----------------
fn run_fa2_d64(wgid: vec3<u32>, lid: vec3<u32>) -> f32 {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 16u;
  let kv_bh_base = kv_bh * kv_s * 16u;

  let z4 = vec4<f32>(0.0);
  var q0 = mat4x4<f32>(z4, z4, z4, z4);
  var q1 = mat4x4<f32>(z4, z4, z4, z4);
  var q2 = mat4x4<f32>(z4, z4, z4, z4);
  var q3 = mat4x4<f32>(z4, z4, z4, z4);
  if (valid_q) {
    let sc = fp.scale;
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

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 15u) >> 4u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 16u;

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

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(16u, my_vis_k - k_base_idx);
      var scores: array<f32, 16>;
      var m_blk: f32 = -3.402823e38;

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
        let vp = vec4<f32>(pj);
        o0[0] = fma(Vs[jb + 0u],  vp, o0[0]);
        o0[1] = fma(Vs[jb + 1u],  vp, o0[1]);
        o0[2] = fma(Vs[jb + 2u],  vp, o0[2]);
        o0[3] = fma(Vs[jb + 3u],  vp, o0[3]);
        o1[0] = fma(Vs[jb + 4u],  vp, o1[0]);
        o1[1] = fma(Vs[jb + 5u],  vp, o1[1]);
        o1[2] = fma(Vs[jb + 6u],  vp, o1[2]);
        o1[3] = fma(Vs[jb + 7u],  vp, o1[3]);
        o2[0] = fma(Vs[jb + 8u],  vp, o2[0]);
        o2[1] = fma(Vs[jb + 9u],  vp, o2[1]);
        o2[2] = fma(Vs[jb + 10u], vp, o2[2]);
        o2[3] = fma(Vs[jb + 11u], vp, o2[3]);
        o3[0] = fma(Vs[jb + 12u], vp, o3[0]);
        o3[1] = fma(Vs[jb + 13u], vp, o3[1]);
        o3[2] = fma(Vs[jb + 14u], vp, o3[2]);
        o3[3] = fma(Vs[jb + 15u], vp, o3[3]);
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
  return select(-3.402823e38, m_i + log(l_i), l_i > 0.0);
}

// ---------------- D = 128 Core (32 vec4s/row, Bc = 8 keys/tile, 8 KB SMEM) ----------------
fn run_fa2_d128(wgid: vec3<u32>, lid: vec3<u32>) -> f32 {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 32u;
  let kv_bh_base = kv_bh * kv_s * 32u;
  let sc = fp.scale;

  let z4 = vec4<f32>(0.0);
  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var o2 = mat4x4<f32>(z4, z4, z4, z4);
  var o3 = mat4x4<f32>(z4, z4, z4, z4);
  var o4 = mat4x4<f32>(z4, z4, z4, z4);
  var o5 = mat4x4<f32>(z4, z4, z4, z4);
  var o6 = mat4x4<f32>(z4, z4, z4, z4);
  var o7 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 7u) >> 3u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 8u;

    // Coalesced load of 8x128 K and V tiles (64 threads x 4 vec4s each = 256 vec4s)
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 5u;  // 0..7
      let d4 = elem & 31u;  // 0..31
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 32u + d4;
      Ks[elem] = select(z4, K[kv_off], valid_k);
      Vs[elem] = select(z4, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(8u, my_vis_k - k_base_idx);
      var scores: array<f32, 8>;

      // Split Q loads into two L1-cached 64-wide halves to keep peak live registers low
      let ql0 = mat4x4<f32>(Q[q_base + 0u] * sc,  Q[q_base + 1u] * sc,  Q[q_base + 2u] * sc,  Q[q_base + 3u] * sc);
      let ql1 = mat4x4<f32>(Q[q_base + 4u] * sc,  Q[q_base + 5u] * sc,  Q[q_base + 6u] * sc,  Q[q_base + 7u] * sc);
      let ql2 = mat4x4<f32>(Q[q_base + 8u] * sc,  Q[q_base + 9u] * sc,  Q[q_base + 10u] * sc, Q[q_base + 11u] * sc);
      let ql3 = mat4x4<f32>(Q[q_base + 12u] * sc, Q[q_base + 13u] * sc, Q[q_base + 14u] * sc, Q[q_base + 15u] * sc);
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 32u;
        scores[j] =
          (dot(ql0[0], Ks[jb + 0u])  + dot(ql0[1], Ks[jb + 1u])  + dot(ql0[2], Ks[jb + 2u])  + dot(ql0[3], Ks[jb + 3u])) +
          (dot(ql1[0], Ks[jb + 4u])  + dot(ql1[1], Ks[jb + 5u])  + dot(ql1[2], Ks[jb + 6u])  + dot(ql1[3], Ks[jb + 7u])) +
          (dot(ql2[0], Ks[jb + 8u])  + dot(ql2[1], Ks[jb + 9u])  + dot(ql2[2], Ks[jb + 10u]) + dot(ql2[3], Ks[jb + 11u])) +
          (dot(ql3[0], Ks[jb + 12u]) + dot(ql3[1], Ks[jb + 13u]) + dot(ql3[2], Ks[jb + 14u]) + dot(ql3[3], Ks[jb + 15u]));
      }

      let qh0 = mat4x4<f32>(Q[q_base + 16u] * sc, Q[q_base + 17u] * sc, Q[q_base + 18u] * sc, Q[q_base + 19u] * sc);
      let qh1 = mat4x4<f32>(Q[q_base + 20u] * sc, Q[q_base + 21u] * sc, Q[q_base + 22u] * sc, Q[q_base + 23u] * sc);
      let qh2 = mat4x4<f32>(Q[q_base + 24u] * sc, Q[q_base + 25u] * sc, Q[q_base + 26u] * sc, Q[q_base + 27u] * sc);
      let qh3 = mat4x4<f32>(Q[q_base + 28u] * sc, Q[q_base + 29u] * sc, Q[q_base + 30u] * sc, Q[q_base + 31u] * sc);
      var m_blk: f32 = -3.402823e38;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 32u + 16u;
        let s = scores[j] +
          (dot(qh0[0], Ks[jb + 0u])  + dot(qh0[1], Ks[jb + 1u])  + dot(qh0[2], Ks[jb + 2u])  + dot(qh0[3], Ks[jb + 3u])) +
          (dot(qh1[0], Ks[jb + 4u])  + dot(qh1[1], Ks[jb + 5u])  + dot(qh1[2], Ks[jb + 6u])  + dot(qh1[3], Ks[jb + 7u])) +
          (dot(qh2[0], Ks[jb + 8u])  + dot(qh2[1], Ks[jb + 9u])  + dot(qh2[2], Ks[jb + 10u]) + dot(qh2[3], Ks[jb + 11u])) +
          (dot(qh3[0], Ks[jb + 12u]) + dot(qh3[1], Ks[jb + 13u]) + dot(qh3[2], Ks[jb + 14u]) + dot(qh3[3], Ks[jb + 15u]));
        scores[j] = s;
        m_blk = max(m_blk, s);
      }

      let m_new = max(m_i, m_blk);
      let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
      o0 = o0 * alpha; o1 = o1 * alpha; o2 = o2 * alpha; o3 = o3 * alpha;
      o4 = o4 * alpha; o5 = o5 * alpha; o6 = o6 * alpha; o7 = o7 * alpha;

      var l_blk: f32 = 0.0;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let pj = exp(scores[j] - m_new);
        l_blk = l_blk + pj;
        let jb = j * 32u;
        let vp = vec4<f32>(pj);
        o0[0] = fma(Vs[jb + 0u],  vp, o0[0]); o0[1] = fma(Vs[jb + 1u],  vp, o0[1]);
        o0[2] = fma(Vs[jb + 2u],  vp, o0[2]); o0[3] = fma(Vs[jb + 3u],  vp, o0[3]);
        o1[0] = fma(Vs[jb + 4u],  vp, o1[0]); o1[1] = fma(Vs[jb + 5u],  vp, o1[1]);
        o1[2] = fma(Vs[jb + 6u],  vp, o1[2]); o1[3] = fma(Vs[jb + 7u],  vp, o1[3]);
        o2[0] = fma(Vs[jb + 8u],  vp, o2[0]); o2[1] = fma(Vs[jb + 9u],  vp, o2[1]);
        o2[2] = fma(Vs[jb + 10u], vp, o2[2]); o2[3] = fma(Vs[jb + 11u], vp, o2[3]);
        o3[0] = fma(Vs[jb + 12u], vp, o3[0]); o3[1] = fma(Vs[jb + 13u], vp, o3[1]);
        o3[2] = fma(Vs[jb + 14u], vp, o3[2]); o3[3] = fma(Vs[jb + 15u], vp, o3[3]);
        o4[0] = fma(Vs[jb + 16u], vp, o4[0]); o4[1] = fma(Vs[jb + 17u], vp, o4[1]);
        o4[2] = fma(Vs[jb + 18u], vp, o4[2]); o4[3] = fma(Vs[jb + 19u], vp, o4[3]);
        o5[0] = fma(Vs[jb + 20u], vp, o5[0]); o5[1] = fma(Vs[jb + 21u], vp, o5[1]);
        o5[2] = fma(Vs[jb + 22u], vp, o5[2]); o5[3] = fma(Vs[jb + 23u], vp, o5[3]);
        o6[0] = fma(Vs[jb + 24u], vp, o6[0]); o6[1] = fma(Vs[jb + 25u], vp, o6[1]);
        o6[2] = fma(Vs[jb + 26u], vp, o6[2]); o6[3] = fma(Vs[jb + 27u], vp, o6[3]);
        o7[0] = fma(Vs[jb + 28u], vp, o7[0]); o7[1] = fma(Vs[jb + 29u], vp, o7[1]);
        o7[2] = fma(Vs[jb + 30u], vp, o7[2]); o7[3] = fma(Vs[jb + 31u], vp, o7[3]);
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
    O[q_base + 16u] = o4[0] * inv_l; O[q_base + 17u] = o4[1] * inv_l;
    O[q_base + 18u] = o4[2] * inv_l; O[q_base + 19u] = o4[3] * inv_l;
    O[q_base + 20u] = o5[0] * inv_l; O[q_base + 21u] = o5[1] * inv_l;
    O[q_base + 22u] = o5[2] * inv_l; O[q_base + 23u] = o5[3] * inv_l;
    O[q_base + 24u] = o6[0] * inv_l; O[q_base + 25u] = o6[1] * inv_l;
    O[q_base + 26u] = o6[2] * inv_l; O[q_base + 27u] = o6[3] * inv_l;
    O[q_base + 28u] = o7[0] * inv_l; O[q_base + 29u] = o7[1] * inv_l;
    O[q_base + 30u] = o7[2] * inv_l; O[q_base + 31u] = o7[3] * inv_l;
  }
  return select(-3.402823e38, m_i + log(l_i), l_i > 0.0);
}

// ---------------- 5-Binding Entry Points (Zero LSE Overhead) ----------------

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let _lse = run_fa2_d64(wgid, lid);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d32(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let _lse = run_fa2_d32(wgid, lid);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d64(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let _lse = run_fa2_d64(wgid, lid);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d128(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let _lse = run_fa2_d128(wgid, lid);
}

// ---------------- 6-Binding Entry Points (Also Writes Log-Sum-Exp) ----------------

@compute @workgroup_size(64, 1, 1)
fn fa2_d32_lse(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let lse = run_fa2_d32(wgid, lid);
  let q_idx = wgid.x * 64u + lid.x;
  if (q_idx < fp.seq_q) { Lse[wgid.z * fp.seq_q + q_idx] = lse; }
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d64_lse(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let lse = run_fa2_d64(wgid, lid);
  let q_idx = wgid.x * 64u + lid.x;
  if (q_idx < fp.seq_q) { Lse[wgid.z * fp.seq_q + q_idx] = lse; }
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d128_lse(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  if (wgid.z >= fp.batch_heads || wgid.x * 64u >= fp.seq_q) { return; }
  let lse = run_fa2_d128(wgid, lid);
  let q_idx = wgid.x * 64u + lid.x;
  if (q_idx < fp.seq_q) { Lse[wgid.z * fp.seq_q + q_idx] = lse; }
}

// ---------------- Parallel Single-Query FlashDecoding (seq_q == 1) ----------------
// All 64 threads per head split across seq_k in parallel -> 64x faster KV-cache decode!

fn reduce_decode_chunk4(tid: u32, v: mat4x4<f32>, inv_l: f32, out_off: u32) {
  Ks[tid * 4u + 0u] = v[0];
  Ks[tid * 4u + 1u] = v[1];
  Ks[tid * 4u + 2u] = v[2];
  Ks[tid * 4u + 3u] = v[3];
  workgroupBarrier();
  var stride: u32 = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      let dst = tid * 4u;
      let src = (tid + stride) * 4u;
      Ks[dst + 0u] = Ks[dst + 0u] + Ks[src + 0u];
      Ks[dst + 1u] = Ks[dst + 1u] + Ks[src + 1u];
      Ks[dst + 2u] = Ks[dst + 2u] + Ks[src + 2u];
      Ks[dst + 3u] = Ks[dst + 3u] + Ks[src + 3u];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (tid == 0u) {
    O[out_off + 0u] = Ks[0u] * inv_l;
    O[out_off + 1u] = Ks[1u] * inv_l;
    O[out_off + 2u] = Ks[2u] * inv_l;
    O[out_off + 3u] = Ks[3u] * inv_l;
  }
  workgroupBarrier();
}

fn reduce_decode_ml(tid: u32, m_in: f32, l_in: f32) -> vec2<f32> {
  sm_m[tid] = m_in;
  workgroupBarrier();
  var stride: u32 = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { sm_m[tid] = max(sm_m[tid], sm_m[tid + stride]); }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let m_glob = sm_m[0];
  let scale_t = select(0.0, exp(m_in - m_glob), l_in > 0.0);
  sm_l[tid] = l_in * scale_t;
  workgroupBarrier();
  stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { sm_l[tid] = sm_l[tid] + sm_l[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let l_glob = sm_l[0];
  let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
  return vec2<f32>(scale_t, inv_l);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d32_decode(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }
  let tid = lid.x;
  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = bh * 8u;
  let kv_base = kv_bh * kv_s * 8u;
  let sc = fp.scale;
  let vis_k = visible_k_count(0u);

  let q0 = mat4x4<f32>(Q[q_base + 0u] * sc, Q[q_base + 1u] * sc, Q[q_base + 2u] * sc, Q[q_base + 3u] * sc);
  let q1 = mat4x4<f32>(Q[q_base + 4u] * sc, Q[q_base + 5u] * sc, Q[q_base + 6u] * sc, Q[q_base + 7u] * sc);

  let z4 = vec4<f32>(0.0);
  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  for (var k: u32 = tid; k < vis_k; k = k + 64u) {
    let kb = kv_base + k * 8u;
    let s =
      (dot(q0[0], K[kb + 0u]) + dot(q0[1], K[kb + 1u]) + dot(q0[2], K[kb + 2u]) + dot(q0[3], K[kb + 3u])) +
      (dot(q1[0], K[kb + 4u]) + dot(q1[1], K[kb + 5u]) + dot(q1[2], K[kb + 6u]) + dot(q1[3], K[kb + 7u]));
    let m_new = max(m_i, s);
    let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
    let p = exp(s - m_new);
    let vp = vec4<f32>(p);
    o0 = o0 * alpha; o1 = o1 * alpha;
    o0[0] = fma(V[kb + 0u], vp, o0[0]); o0[1] = fma(V[kb + 1u], vp, o0[1]);
    o0[2] = fma(V[kb + 2u], vp, o0[2]); o0[3] = fma(V[kb + 3u], vp, o0[3]);
    o1[0] = fma(V[kb + 4u], vp, o1[0]); o1[1] = fma(V[kb + 5u], vp, o1[1]);
    o1[2] = fma(V[kb + 6u], vp, o1[2]); o1[3] = fma(V[kb + 7u], vp, o1[3]);
    l_i = l_i * alpha + p;
    m_i = m_new;
  }

  let ml = reduce_decode_ml(tid, m_i, l_i);
  reduce_decode_chunk4(tid, o0 * ml.x, ml.y, q_base + 0u);
  reduce_decode_chunk4(tid, o1 * ml.x, ml.y, q_base + 4u);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d64_decode(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }
  let tid = lid.x;
  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = bh * 16u;
  let kv_base = kv_bh * kv_s * 16u;
  let sc = fp.scale;
  let vis_k = visible_k_count(0u);

  let q0 = mat4x4<f32>(Q[q_base + 0u] * sc,  Q[q_base + 1u] * sc,  Q[q_base + 2u] * sc,  Q[q_base + 3u] * sc);
  let q1 = mat4x4<f32>(Q[q_base + 4u] * sc,  Q[q_base + 5u] * sc,  Q[q_base + 6u] * sc,  Q[q_base + 7u] * sc);
  let q2 = mat4x4<f32>(Q[q_base + 8u] * sc,  Q[q_base + 9u] * sc,  Q[q_base + 10u] * sc, Q[q_base + 11u] * sc);
  let q3 = mat4x4<f32>(Q[q_base + 12u] * sc, Q[q_base + 13u] * sc, Q[q_base + 14u] * sc, Q[q_base + 15u] * sc);

  let z4 = vec4<f32>(0.0);
  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var o2 = mat4x4<f32>(z4, z4, z4, z4);
  var o3 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  for (var k: u32 = tid; k < vis_k; k = k + 64u) {
    let kb = kv_base + k * 16u;
    let s =
      (dot(q0[0], K[kb + 0u])  + dot(q0[1], K[kb + 1u])  + dot(q0[2], K[kb + 2u])  + dot(q0[3], K[kb + 3u])) +
      (dot(q1[0], K[kb + 4u])  + dot(q1[1], K[kb + 5u])  + dot(q1[2], K[kb + 6u])  + dot(q1[3], K[kb + 7u])) +
      (dot(q2[0], K[kb + 8u])  + dot(q2[1], K[kb + 9u])  + dot(q2[2], K[kb + 10u]) + dot(q2[3], K[kb + 11u])) +
      (dot(q3[0], K[kb + 12u]) + dot(q3[1], K[kb + 13u]) + dot(q3[2], K[kb + 14u]) + dot(q3[3], K[kb + 15u]));
    let m_new = max(m_i, s);
    let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
    let p = exp(s - m_new);
    let vp = vec4<f32>(p);
    o0 = o0 * alpha; o1 = o1 * alpha; o2 = o2 * alpha; o3 = o3 * alpha;
    o0[0] = fma(V[kb + 0u],  vp, o0[0]); o0[1] = fma(V[kb + 1u],  vp, o0[1]);
    o0[2] = fma(V[kb + 2u],  vp, o0[2]); o0[3] = fma(V[kb + 3u],  vp, o0[3]);
    o1[0] = fma(V[kb + 4u],  vp, o1[0]); o1[1] = fma(V[kb + 5u],  vp, o1[1]);
    o1[2] = fma(V[kb + 6u],  vp, o1[2]); o1[3] = fma(V[kb + 7u],  vp, o1[3]);
    o2[0] = fma(V[kb + 8u],  vp, o2[0]); o2[1] = fma(V[kb + 9u],  vp, o2[1]);
    o2[2] = fma(V[kb + 10u], vp, o2[2]); o2[3] = fma(V[kb + 11u], vp, o2[3]);
    o3[0] = fma(V[kb + 12u], vp, o3[0]); o3[1] = fma(V[kb + 13u], vp, o3[1]);
    o3[2] = fma(V[kb + 14u], vp, o3[2]); o3[3] = fma(V[kb + 15u], vp, o3[3]);
    l_i = l_i * alpha + p;
    m_i = m_new;
  }

  let ml = reduce_decode_ml(tid, m_i, l_i);
  reduce_decode_chunk4(tid, o0 * ml.x, ml.y, q_base + 0u);
  reduce_decode_chunk4(tid, o1 * ml.x, ml.y, q_base + 4u);
  reduce_decode_chunk4(tid, o2 * ml.x, ml.y, q_base + 8u);
  reduce_decode_chunk4(tid, o3 * ml.x, ml.y, q_base + 12u);
}

@compute @workgroup_size(64, 1, 1)
fn fa2_d128_decode(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }
  let tid = lid.x;
  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = bh * 32u;
  let kv_base = kv_bh * kv_s * 32u;
  let sc = fp.scale;
  let vis_k = visible_k_count(0u);

  // Cache scaled Q[0..31] into Vs[0..31] (shared across all 64 threads -> zero register pressure!)
  if (tid < 32u) {
    Vs[tid] = Q[q_base + tid] * sc;
  }
  workgroupBarrier();

  let z4 = vec4<f32>(0.0);
  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var o2 = mat4x4<f32>(z4, z4, z4, z4);
  var o3 = mat4x4<f32>(z4, z4, z4, z4);
  var o4 = mat4x4<f32>(z4, z4, z4, z4);
  var o5 = mat4x4<f32>(z4, z4, z4, z4);
  var o6 = mat4x4<f32>(z4, z4, z4, z4);
  var o7 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  for (var k: u32 = tid; k < vis_k; k = k + 64u) {
    let kb = kv_base + k * 32u;
    var s: f32 = 0.0;
    for (var d: u32 = 0u; d < 32u; d = d + 4u) {
      s = s + (dot(Vs[d + 0u], K[kb + d + 0u]) + dot(Vs[d + 1u], K[kb + d + 1u]))
            + (dot(Vs[d + 2u], K[kb + d + 2u]) + dot(Vs[d + 3u], K[kb + d + 3u]));
    }
    let m_new = max(m_i, s);
    let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
    let p = exp(s - m_new);
    let vp = vec4<f32>(p);
    o0 = o0 * alpha; o1 = o1 * alpha; o2 = o2 * alpha; o3 = o3 * alpha;
    o4 = o4 * alpha; o5 = o5 * alpha; o6 = o6 * alpha; o7 = o7 * alpha;
    o0[0] = fma(V[kb + 0u],  vp, o0[0]); o0[1] = fma(V[kb + 1u],  vp, o0[1]);
    o0[2] = fma(V[kb + 2u],  vp, o0[2]); o0[3] = fma(V[kb + 3u],  vp, o0[3]);
    o1[0] = fma(V[kb + 4u],  vp, o1[0]); o1[1] = fma(V[kb + 5u],  vp, o1[1]);
    o1[2] = fma(V[kb + 6u],  vp, o1[2]); o1[3] = fma(V[kb + 7u],  vp, o1[3]);
    o2[0] = fma(V[kb + 8u],  vp, o2[0]); o2[1] = fma(V[kb + 9u],  vp, o2[1]);
    o2[2] = fma(V[kb + 10u], vp, o2[2]); o2[3] = fma(V[kb + 11u], vp, o2[3]);
    o3[0] = fma(V[kb + 12u], vp, o3[0]); o3[1] = fma(V[kb + 13u], vp, o3[1]);
    o3[2] = fma(V[kb + 14u], vp, o3[2]); o3[3] = fma(V[kb + 15u], vp, o3[3]);
    o4[0] = fma(V[kb + 16u], vp, o4[0]); o4[1] = fma(V[kb + 17u], vp, o4[1]);
    o4[2] = fma(V[kb + 18u], vp, o4[2]); o4[3] = fma(V[kb + 19u], vp, o4[3]);
    o5[0] = fma(V[kb + 20u], vp, o5[0]); o5[1] = fma(V[kb + 21u], vp, o5[1]);
    o5[2] = fma(V[kb + 22u], vp, o5[2]); o5[3] = fma(V[kb + 23u], vp, o5[3]);
    o6[0] = fma(V[kb + 24u], vp, o6[0]); o6[1] = fma(V[kb + 25u], vp, o6[1]);
    o6[2] = fma(V[kb + 26u], vp, o6[2]); o6[3] = fma(V[kb + 27u], vp, o6[3]);
    o7[0] = fma(V[kb + 28u], vp, o7[0]); o7[1] = fma(V[kb + 29u], vp, o7[1]);
    o7[2] = fma(V[kb + 30u], vp, o7[2]); o7[3] = fma(V[kb + 31u], vp, o7[3]);
    l_i = l_i * alpha + p;
    m_i = m_new;
  }

  let ml = reduce_decode_ml(tid, m_i, l_i);
  reduce_decode_chunk4(tid, o0 * ml.x, ml.y, q_base + 0u);
  reduce_decode_chunk4(tid, o1 * ml.x, ml.y, q_base + 4u);
  reduce_decode_chunk4(tid, o2 * ml.x, ml.y, q_base + 8u);
  reduce_decode_chunk4(tid, o3 * ml.x, ml.y, q_base + 12u);
  reduce_decode_chunk4(tid, o4 * ml.x, ml.y, q_base + 16u);
  reduce_decode_chunk4(tid, o5 * ml.x, ml.y, q_base + 20u);
  reduce_decode_chunk4(tid, o6 * ml.x, ml.y, q_base + 24u);
  reduce_decode_chunk4(tid, o7 * ml.x, ml.y, q_base + 28u);
}
