// ============================================================================
// wgDNN — 1D NeoX RoPE + KV-Cache Scatter, Head Merge & Fast GPU Logit Reduction
// 100% Portable Core WGSL (< 2.5 KiB SMEM, zero extensions required)
//
// Entry points:
//   - rope_kv_scatter     : Applies split-half 1D RoPE to Q & K, transposes Q [T,Hq,D]->[Hq,T,D],
//                           and scatters K,V [T,Hkv,D] into K_cache/V_cache [Hkv, maxSeq, D]
//   - head_merge          : Transposes attention output O [Hq, T, D] -> [T, Hq*D]
//   - apply_rep_penalty   : In-place repetition penalty over recent token IDs
//   - logit_argmax_reduce : Interleaved 256-bucket GPU reduction -> exact argmax + top candidates
// ============================================================================

struct RopeKvParams {
  seq_len: u32,    // T (tokens in this step)
  pos_offset: u32, // starting sequence position in KV cache
  max_seq: u32,    // stride of K_cache / V_cache per head
  num_q_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,   // even (e.g. 64 or 128)
  rope_theta: f32, // e.g. 1000000.0 for Qwen3 / 500000.0 for LLaMA-3
  rms_eps: f32,    // epsilon for fused qk_norm_rope_kv (e.g. 1e-6)
}

@group(0) @binding(0) var<uniform> rp: RopeKvParams;
@group(0) @binding(1) var<storage, read> Q_in: array<f32>;
@group(0) @binding(2) var<storage, read> K_in: array<f32>;
@group(0) @binding(3) var<storage, read> V_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> Q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> K_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> V_cache: array<f32>;
@group(0) @binding(7) var<storage, read> q_gamma: array<f32>;
@group(0) @binding(8) var<storage, read> k_gamma: array<f32>;

// 1. NeoX split-half RoPE + Q transpose + KV-cache append
//    Dispatch: (ceil(total_pairs / 256), 1, 1) where
//      total_pairs = seq_len * (num_q_heads + num_kv_heads) * (head_dim / 2)
@compute @workgroup_size(256, 1, 1)
fn rope_kv_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_d = rp.head_dim >> 1u;
  let total_heads = rp.num_q_heads + rp.num_kv_heads;
  let per_tok = total_heads * half_d;
  let total = rp.seq_len * per_tok;
  let idx = gid.x;
  if (idx >= total) { return; }

  let t = idx / per_tok;
  let rem = idx - t * per_tok;
  let h = rem / half_d;
  let j = rem - h * half_d;

  let pos = f32(rp.pos_offset + t);
  let inv_freq = exp2(-log2(rp.rope_theta) * f32(2u * j) / f32(rp.head_dim));
  let angle = pos * inv_freq;
  let c = cos(angle);
  let s = sin(angle);

  if (h < rp.num_q_heads) {
    let in_base = (t * rp.num_q_heads + h) * rp.head_dim;
    let x0 = Q_in[in_base + j];
    let x1 = Q_in[in_base + j + half_d];
    let out_base = (h * rp.seq_len + t) * rp.head_dim;
    Q_out[out_base + j] = x0 * c - x1 * s;
    Q_out[out_base + j + half_d] = x1 * c + x0 * s;
  } else {
    let kh = h - rp.num_q_heads;
    let in_base = (t * rp.num_kv_heads + kh) * rp.head_dim;
    let cache_base = (kh * rp.max_seq + (rp.pos_offset + t)) * rp.head_dim;
    let k0 = K_in[in_base + j];
    let k1 = K_in[in_base + j + half_d];
    K_cache[cache_base + j] = k0 * c - k1 * s;
    K_cache[cache_base + j + half_d] = k1 * c + k0 * s;
    V_cache[cache_base + j] = V_in[in_base + j];
    V_cache[cache_base + j + half_d] = V_in[in_base + j + half_d];
  }
}

// 2. Transpose [H_q, T, D] -> [T, H_q * D]
//    Reuses bindings: Q_in = O_in [H_q, T, D], Q_out = O_out [T, H_q * D]
@compute @workgroup_size(256, 1, 1)
fn head_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
  let hidden = rp.num_q_heads * rp.head_dim;
  let total = rp.seq_len * hidden;
  let idx = gid.x;
  if (idx >= total) { return; }

  let t = idx / hidden;
  let rem = idx - t * hidden;
  let h = rem / rp.head_dim;
  let d = rem - h * rp.head_dim;
  Q_out[idx] = Q_in[(h * rp.seq_len + t) * rp.head_dim + d];
}

// 3. Apply repetition penalty to seen token IDs (stored as bitcast f32 in Q_in!)
//    rp.seq_len = n_seen, rp.num_q_heads = vocab_size, rp.rope_theta = rep_penalty
//    Q_out = logits[vocab_size]
@compute @workgroup_size(256, 1, 1)
fn apply_rep_penalty(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= rp.seq_len) { return; }
  let tok = bitcast<u32>(Q_in[i]);
  if (tok >= rp.num_q_heads) { return; }
  let pen = rp.rope_theta;
  let v = Q_out[tok];
  Q_out[tok] = select(v / pen, v * pen, v < 0.0);
}

// 4. Interleaved 256-bucket GPU Logit Reduction (100% exact argmax + top candidates in 2 KB!)
//    rp.num_q_heads = vocab_size, rp.seq_len = num_buckets (e.g. 256)
//    Q_in = logits[vocab_size]
//    Q_out = out_pairs[2 * num_buckets] where [2*b] = max_val, [2*b+1] = bitcast<f32>(max_id)
var<workgroup> sm_val: array<f32, 256>;
var<workgroup> sm_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn logit_argmax_reduce(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let bucket = wgid.x;
  let num_buckets = rp.seq_len;
  if (bucket >= num_buckets) { return; }
  let vocab = rp.num_q_heads;
  let tid = lid.x;

  var best_v: f32 = -3.402823e38;
  var best_i: u32 = 0u;
  let step = num_buckets * 256u;
  var idx = bucket + tid * num_buckets;
  loop {
    if (idx >= vocab) { break; }
    let v = Q_in[idx];
    if (v > best_v) {
      best_v = v;
      best_i = idx;
    }
    idx = idx + step;
  }

  sm_val[tid] = best_v;
  sm_idx[tid] = best_i;
  workgroupBarrier();

  var stride: u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      let ov = sm_val[tid + stride];
      if (ov > sm_val[tid]) {
        sm_val[tid] = ov;
        sm_idx[tid] = sm_idx[tid + stride];
      }
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (tid == 0u) {
    Q_out[bucket * 2u + 0u] = sm_val[0];
    Q_out[bucket * 2u + 1u] = bitcast<f32>(sm_idx[0]);
  }
}

// 5. Fused Per-Head QK-RMSNorm + NeoX 1D RoPE + Q Transpose + Zero-Copy KV-Cache Scatter!
//    Eliminates 2 extra passes, 2 GPU barriers & qNormed/kNormed VRAM round-trips per layer!
//    Dispatch: (num_q_heads + num_kv_heads, seq_len, 1), workgroup_size(128, 1, 1)
//    Supports head_dim <= 128 (exact 1 thread/dim for D=128!).
@compute @workgroup_size(128, 1, 1)
fn qk_norm_rope_kv(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let h = wgid.x;
  let t = wgid.y;
  let tid = lid.x;
  let total_h = rp.num_q_heads + rp.num_kv_heads;
  if (h >= total_h || t >= rp.seq_len) { return; }

  let D = rp.head_dim;
  let half_d = D >> 1u;
  let is_q = h < rp.num_q_heads;
  let valid = tid < D;

  var x: f32 = 0.0;
  if (valid) {
    if (is_q) {
      x = Q_in[(t * rp.num_q_heads + h) * D + tid];
    } else {
      let kh = h - rp.num_q_heads;
      let in_idx = (t * rp.num_kv_heads + kh) * D + tid;
      x = K_in[in_idx];
      let cache_idx = (kh * rp.max_seq + (rp.pos_offset + t)) * D + tid;
      V_cache[cache_idx] = V_in[in_idx];
    }
  }

  // Parallel RMSNorm reduction over head_dim <= 128 using sm_val[0..127]
  sm_val[tid] = x * x;
  workgroupBarrier();
  if (tid < 64u) { sm_val[tid] = sm_val[tid] + sm_val[tid + 64u]; }
  workgroupBarrier();
  if (tid < 32u) { sm_val[tid] = sm_val[tid] + sm_val[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sm_val[tid] = sm_val[tid] + sm_val[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u)  { sm_val[tid] = sm_val[tid] + sm_val[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u)  { sm_val[tid] = sm_val[tid] + sm_val[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u)  { sm_val[tid] = sm_val[tid] + sm_val[tid + 2u]; }
  workgroupBarrier();
  let inv_rms = inverseSqrt((sm_val[0u] + sm_val[1u]) / f32(D) + rp.rms_eps);

  // Store scaled normed values into sm_val[128..255] so split-half RoPE reads pairs cleanly
  if (valid) {
    let g = select(k_gamma[tid], q_gamma[tid], is_q);
    sm_val[128u + tid] = x * inv_rms * g;
  }
  workgroupBarrier();

  if (tid < half_d) {
    let x0 = sm_val[128u + tid];
    let x1 = sm_val[128u + tid + half_d];
    let pos = f32(rp.pos_offset + t);
    let inv_freq = exp2(-log2(rp.rope_theta) * f32(2u * tid) / f32(D));
    let angle = pos * inv_freq;
    let c = cos(angle);
    let s = sin(angle);
    let r0 = x0 * c - x1 * s;
    let r1 = x1 * c + x0 * s;
    if (is_q) {
      let out_base = (h * rp.seq_len + t) * D;
      Q_out[out_base + tid] = r0;
      Q_out[out_base + tid + half_d] = r1;
    } else {
      let kh = h - rp.num_q_heads;
      let cache_base = (kh * rp.max_seq + (rp.pos_offset + t)) * D;
      K_cache[cache_base + tid] = r0;
      K_cache[cache_base + tid + half_d] = r1;
    }
  }
}
