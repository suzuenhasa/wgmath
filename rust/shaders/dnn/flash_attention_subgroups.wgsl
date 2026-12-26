// ============================================================================
// wgDNN — Subgroup-Accelerated Zero-Barrier Coalesced D=128 FlashDecoding
// Automatically used on Warp-32 GPUs (NVIDIA / Apple Silicon) when `subgroups` is enabled!
//
//   - @workgroup_size(256, 1, 1) = 8 warps of 32 lanes processing 8 KV positions in parallel
//   - All 32 lanes of a warp load K[k, 0..31] & V[k, 0..31] 100% contiguously (128-bit coalesced!)
//   - Hardware subgroupAdd() computes Q*K dot product with ZERO workgroupBarrier() inside the loop!
//   - Only ~16 registers/thread -> 100% occupancy!
// ============================================================================
enable subgroups;

struct FlashAttnParams {
  batch_heads: u32,
  seq_q: u32,
  seq_k: u32,
  causal_mode: u32,
  scale: f32,
  gqa_ratio: u32,
  kv_stride: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> fp: FlashAttnParams;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4<f32>>;

var<workgroup> sm_O: array<vec4<f32>, 256>; // 4 KB (8 warps x 32 vec4)
var<workgroup> sm_m: array<f32, 8>;
var<workgroup> sm_l: array<f32, 8>;

fn visible_k_count() -> u32 {
  if (fp.causal_mode == 1u) { return min(fp.seq_k, 1u); }
  return fp.seq_k;
}

@compute @workgroup_size(256, 1, 1)
fn fa2_d128_decode_w32_sg(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let bh = wgid.z;
  if (bh >= fp.batch_heads) { return; }
  let tid = lid.x;
  let warp = tid >> 5u; // 0..7
  let lane = tid & 31u; // 0..31 (1 vec4<f32> of D=128)
  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = bh * 32u;
  let kv_base = kv_bh * kv_s * 32u;
  let vis_k = visible_k_count();

  let q_val = Q[q_base + lane] * fp.scale;
  var o_val = vec4<f32>(0.0);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  // ZERO workgroupBarriers inside the entire KV loop!
  // Uniform k0 stride keeps subgroupAdd() in strictly subgroup-uniform control flow for Dawn/Tint.
  for (var k0: u32 = 0u; k0 < vis_k; k0 = k0 + 8u) {
    let k = k0 + warp;
    let valid = k < vis_k;
    let kb = kv_base + min(k, vis_k - 1u) * 32u + lane;
    let score = subgroupAdd(dot(q_val, K[kb]));
    if (valid) {
      let m_new = max(m_i, score);
      let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
      let p = exp(score - m_new);
      o_val = fma(V[kb], vec4<f32>(p), o_val * alpha);
      l_i = l_i * alpha + p;
      m_i = m_new;
    }
  }

  // Merge 8 warps with only 2 barriers total!
  if (lane == 0u) {
    sm_m[warp] = m_i;
    sm_l[warp] = l_i;
  }
  workgroupBarrier();

  let m01 = max(sm_m[0u], sm_m[1u]); let m23 = max(sm_m[2u], sm_m[3u]);
  let m45 = max(sm_m[4u], sm_m[5u]); let m67 = max(sm_m[6u], sm_m[7u]);
  let m_glob = max(max(m01, m23), max(m45, m67));

  let w_s = select(0.0, exp(m_i - m_glob), l_i > 0.0);
  sm_O[warp * 32u + lane] = o_val * w_s;
  if (lane == 0u) { sm_l[warp] = l_i * w_s; }
  workgroupBarrier();

  if (warp == 0u) {
    let l_glob = ((sm_l[0u] + sm_l[1u]) + (sm_l[2u] + sm_l[3u]))
               + ((sm_l[4u] + sm_l[5u]) + (sm_l[6u] + sm_l[7u]));
    let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
    let o_sum = ((sm_O[lane] + sm_O[32u + lane]) + (sm_O[64u + lane] + sm_O[96u + lane]))
              + ((sm_O[128u + lane] + sm_O[160u + lane]) + (sm_O[192u + lane] + sm_O[224u + lane]));
    O[q_base + lane] = o_sum * inv_l;
  }
}
