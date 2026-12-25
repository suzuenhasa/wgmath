// ============================================================================
// wgDNN Training & Backward Suite — cuDNN Training + FlashAttention-2 Backward
//
// Strictly <= 16 KiB SMEM (9.2 KB total!) and <= 8 storage buffers per entry point!
//   - layernorm_backward_dx:   LayerNorm (mode=0) & RMSNorm (mode=1) dX + [mean, inv_std]
//   - layernorm_backward_dgb:  LayerNorm / RMSNorm dGamma & dBeta reduction across rows
//   - swiglu_backward:         Exact dual-output SwiGLU backward (dGate, dUp)
//   - pool2d_backward:         Race-free gather MaxPool2D (mode=0) & AvgPool2D (mode=1) dX
//   - batchnorm2d_backward_dgb: Spatial BatchNorm2D dGamma & dBeta across N*H*W
//   - batchnorm2d_backward_dx:  Spatial BatchNorm2D dX
//   - dropout_fwd_bwd:         Stateless Philox4x32-10 inverted dropout (fwd & bwd)
//   - fa2_bwd_dq:              O(N)-VRAM FlashAttention-2 backward dQ (D=32/64/128, GQA, causal 0/1/2)
//   - fa2_bwd_dkv:             O(N)-VRAM FlashAttention-2 backward dK & dV (zero atomics, D=32/64/128, GQA!)
// ============================================================================

struct TrainParams {
  p0: u32, p1: u32, p2: u32, p3: u32,
  p4: u32, p5: u32, p6: u32, p7: u32,
  f0: f32, f1: f32, f2: f32, f3: f32,
  p8: u32, p9: u32, p10: u32, p11: u32,
}

@group(0) @binding(0) var<uniform> tp: TrainParams;
@group(0) @binding(1) var<storage, read> in0: array<f32>;
@group(0) @binding(2) var<storage, read> in1: array<f32>;
@group(0) @binding(3) var<storage, read> in2: array<f32>;
@group(0) @binding(4) var<storage, read> in3: array<f32>;
@group(0) @binding(5) var<storage, read> in4: array<f32>;
@group(0) @binding(6) var<storage, read> in5: array<f32>;
@group(0) @binding(7) var<storage, read_write> out0: array<f32>;
@group(0) @binding(8) var<storage, read_write> out1: array<f32>;
@group(0) @binding(9) var<storage, read> in_u0: array<u32>;
@group(0) @binding(10) var<storage, read> in6: array<f32>;

// Total SMEM across entire module: 9.28 KiB (<= 16 KiB WebGPU universal!)
var<workgroup> sm_a: array<f32, 1024>;
var<workgroup> sm_b: array<f32, 1024>;
var<workgroup> sm_r: array<f32, 256>;
var<workgroup> sm_lse: array<f32, 8>;
var<workgroup> sm_di: array<f32, 8>;

// ---------------- 1A. LayerNorm / RMSNorm Backward dX (+ stats out1[2*row]) ----------------
// p0 = rows, p1 = cols, p2 = mode (0=LayerNorm, 1=RMSNorm), f0 = eps
// in0 = x, in1 = gamma, in2 = dY, out0 = dX, out1 = stats [2*rows: mean, inv_std]
@compute @workgroup_size(256)
fn layernorm_backward_dx(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wgid.x;
  if (row >= tp.p0) { return; }
  let tid = lid.x;
  let cols = tp.p1;
  let base = row * cols;
  let inv_cols = 1.0 / f32(max(cols, 1u));
  let is_rms = (tp.p2 == 1u);

  var mean = 0.0;
  var vari = 0.0;

  if (is_rms) {
    var s2 = 0.0;
    for (var c = tid; c < cols; c = c + 256u) {
      let v = in0[base + c];
      s2 = fma(v, v, s2);
    }
    sm_r[tid] = s2;
    workgroupBarrier();
    var st = 128u;
    loop {
      if (st == 0u) { break; }
      if (tid < st) { sm_r[tid] = sm_r[tid] + sm_r[tid + st]; }
      workgroupBarrier();
      st = st >> 1u;
    }
    vari = max(sm_r[0] * inv_cols, 0.0);
  } else {
    var s1 = 0.0;
    for (var c = tid; c < cols; c = c + 256u) { s1 = s1 + in0[base + c]; }
    sm_r[tid] = s1;
    workgroupBarrier();
    var st = 128u;
    loop {
      if (st == 0u) { break; }
      if (tid < st) { sm_r[tid] = sm_r[tid] + sm_r[tid + st]; }
      workgroupBarrier();
      st = st >> 1u;
    }
    mean = sm_r[0] * inv_cols;
    workgroupBarrier();

    var s2 = 0.0;
    for (var c = tid; c < cols; c = c + 256u) {
      let d = in0[base + c] - mean;
      s2 = fma(d, d, s2);
    }
    sm_r[tid] = s2;
    workgroupBarrier();
    st = 128u;
    loop {
      if (st == 0u) { break; }
      if (tid < st) { sm_r[tid] = sm_r[tid] + sm_r[tid + st]; }
      workgroupBarrier();
      st = st >> 1u;
    }
    vari = max(sm_r[0] * inv_cols, 0.0);
  }

  let inv_std = inverseSqrt(vari + tp.f0);
  if (tid == 0u) {
    out1[row * 2u] = mean;
    out1[row * 2u + 1u] = inv_std;
  }

  var p_sum1 = 0.0;
  var p_sum2 = 0.0;
  for (var c = tid; c < cols; c = c + 256u) {
    let xh = (in0[base + c] - mean) * inv_std;
    let dyg = in2[base + c] * in1[c];
    p_sum1 = p_sum1 + dyg;
    p_sum2 = fma(dyg, xh, p_sum2);
  }
  sm_a[tid] = p_sum1;
  sm_b[tid] = p_sum2;
  workgroupBarrier();

  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (tid < st) {
      sm_a[tid] = sm_a[tid] + sm_a[tid + st];
      sm_b[tid] = sm_b[tid] + sm_b[tid + st];
    }
    workgroupBarrier();
    st = st >> 1u;
  }

  let sum1 = select(sm_a[0] * inv_cols, 0.0, is_rms);
  let sum2 = sm_b[0] * inv_cols;

  for (var c = tid; c < cols; c = c + 256u) {
    let xh = (in0[base + c] - mean) * inv_std;
    let dyg = in2[base + c] * in1[c];
    out0[base + c] = inv_std * (dyg - sum1 - xh * sum2);
  }
}

// ---------------- 1B. LayerNorm / RMSNorm Backward dGamma & dBeta ----------------
// p0 = rows, p1 = cols, p2 = mode (0=LayerNorm, 1=RMSNorm)
// in0 = x, in1 = dY, in2 = stats [2*rows], out0 = dGamma [cols], out1 = dBeta [cols]
// Dispatch: cols workgroups of 256 threads!
@compute @workgroup_size(256)
fn layernorm_backward_dgb(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let c = wgid.x;
  let cols = tp.p1;
  if (c >= cols) { return; }
  let tid = lid.x;
  let rows = tp.p0;
  let is_rms = (tp.p2 == 1u);

  var dg = 0.0;
  var db = 0.0;
  for (var r = tid; r < rows; r = r + 256u) {
    let mean = select(in2[r * 2u], 0.0, is_rms);
    let inv_std = in2[r * 2u + 1u];
    let idx = r * cols + c;
    let dy = in1[idx];
    let xh = (in0[idx] - mean) * inv_std;
    dg = fma(dy, xh, dg);
    db = db + dy;
  }
  sm_a[tid] = dg;
  sm_b[tid] = db;
  workgroupBarrier();

  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (tid < st) {
      sm_a[tid] = sm_a[tid] + sm_a[tid + st];
      sm_b[tid] = sm_b[tid] + sm_b[tid + st];
    }
    workgroupBarrier();
    st = st >> 1u;
  }

  if (tid == 0u) {
    out0[c] = sm_a[0];
    out1[c] = select(sm_b[0], 0.0, is_rms);
  }
}

// ---------------- 2. Exact Dual-Output SwiGLU Backward ----------------
// Forward: y = silu(gate) * up
// p0 = n; in0 = gate, in1 = up, in2 = dY, out0 = dGate, out1 = dUp
@compute @workgroup_size(256)
fn swiglu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= tp.p0) { return; }
  let g = in0[i];
  let u = in1[i];
  let dy = in2[i];
  let sig = 1.0 / (1.0 + exp(-g));
  let silu = g * sig;
  let dsilu = sig * (1.0 + g * (1.0 - sig));
  out0[i] = dy * u * dsilu;
  out1[i] = dy * silu;
}

// ---------------- 3. Race-Free Gather-Based Pool2D Backward (MaxPool & AvgPool) ----------------
// p0=N, p1=C, p2=Hin, p3=Win, p4=Hout, p5=Wout, p6=Kh, p7=Kw,
// p8=strideH, p9=strideW, p10=padH, p11=padW, f0=mode (0.0=MaxPool, 1.0=AvgPool)
// in0 = dY, in_u0 = argmax (unused for AvgPool), out0 = dX
@compute @workgroup_size(256)
fn pool2d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = tp.p0;
  let C = tp.p1;
  let Hin = tp.p2;
  let Win = tp.p3;
  let total = N * C * Hin * Win;
  let idx = gid.x;
  if (idx >= total) { return; }

  let wi = idx % Win;
  let tmp0 = idx / Win;
  let hi = tmp0 % Hin;
  let nc = tmp0 / Hin;

  let Hout = tp.p4;
  let Wout = tp.p5;
  let Kh = i32(tp.p6);
  let Kw = i32(tp.p7);
  let sH = i32(tp.p8);
  let sW = i32(tp.p9);
  let pH = i32(tp.p10);
  let pW = i32(tp.p11);
  let is_avg = (tp.f0 >= 0.5);

  let hi_p = i32(hi) + pH;
  let wi_p = i32(wi) + pW;
  let ho_start = max(0, (hi_p - Kh + sH) / sH);
  let ho_end = min(i32(Hout) - 1, hi_p / sH);
  let wo_start = max(0, (wi_p - Kw + sW) / sW);
  let wo_end = min(i32(Wout) - 1, wi_p / sW);

  let out_plane = nc * Hout * Wout;
  let p_idx = hi * Win + wi;
  var acc = 0.0;

  for (var ho = ho_start; ho <= ho_end; ho = ho + 1) {
    let h_lo = ho * sH - pH;
    let h_hi = h_lo + Kh;
    if (i32(hi) < h_lo || i32(hi) >= h_hi) { continue; }
    let valid_h = max(0, min(i32(Hin), h_hi) - max(0, h_lo));

    for (var wo = wo_start; wo <= wo_end; wo = wo + 1) {
      let w_lo = wo * sW - pW;
      let w_hi = w_lo + Kw;
      if (i32(wi) < w_lo || i32(wi) >= w_hi) { continue; }

      let o_idx = out_plane + u32(ho) * Wout + u32(wo);
      if (is_avg) {
        let valid_w = max(0, min(i32(Win), w_hi) - max(0, w_lo));
        let cnt = f32(max(valid_h * valid_w, 1));
        acc = acc + in0[o_idx] / cnt;
      } else {
        if (in_u0[o_idx] == p_idx) {
          acc = acc + in0[o_idx];
        }
      }
    }
  }
  out0[idx] = acc;
}

// ---------------- 4A. Spatial BatchNorm2D Backward dGamma & dBeta ----------------
// p0 = N, p1 = C, p2 = HW, f0 = eps
// in0 = x, in1 = dY, in2 = mean [C], in3 = var [C], out0 = dGamma [C], out1 = dBeta [C]
// Dispatch: C workgroups of 256 threads!
@compute @workgroup_size(256)
fn batchnorm2d_backward_dgb(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let c = wgid.x;
  let C = tp.p1;
  if (c >= C) { return; }
  let tid = lid.x;
  let N = tp.p0;
  let HW = tp.p2;
  let M = N * HW;
  let mu = in2[c];
  let inv_std = inverseSqrt(in3[c] + tp.f0);

  var dg = 0.0;
  var db = 0.0;
  for (var i = tid; i < M; i = i + 256u) {
    let n = i / HW;
    let hw = i % HW;
    let idx = (n * C + c) * HW + hw;
    let dy = in1[idx];
    let xh = (in0[idx] - mu) * inv_std;
    dg = fma(dy, xh, dg);
    db = db + dy;
  }
  sm_a[tid] = dg;
  sm_b[tid] = db;
  workgroupBarrier();

  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (tid < st) {
      sm_a[tid] = sm_a[tid] + sm_a[tid + st];
      sm_b[tid] = sm_b[tid] + sm_b[tid + st];
    }
    workgroupBarrier();
    st = st >> 1u;
  }
  if (tid == 0u) {
    out0[c] = sm_a[0];
    out1[c] = sm_b[0];
  }
}

// ---------------- 4B. Spatial BatchNorm2D Backward dX ----------------
// p0 = N, p1 = C, p2 = HW, f0 = eps
// in0 = x, in1 = dY, in2 = gamma, in3 = mean, in4 = var, in5 = dGamma, in6 = dBeta, out0 = dX
@compute @workgroup_size(256)
fn batchnorm2d_backward_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = tp.p0;
  let C = tp.p1;
  let HW = tp.p2;
  let total = N * C * HW;
  let idx = gid.x;
  if (idx >= total) { return; }

  let c = (idx / HW) % C;
  let inv_std = inverseSqrt(in4[c] + tp.f0);
  let xh = (in0[idx] - in3[c]) * inv_std;
  let M = f32(N * HW);
  let scale = in2[c] * inv_std / M;
  out0[idx] = scale * (M * in1[idx] - in6[c] - xh * in5[c]);
}

// ---------------- 5. Stateless Philox4x32-10 Inverted Dropout (Fwd & Bwd) ----------------
fn mulhilo32_d(a: u32, b: u32) -> vec2<u32> {
  let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
  let p0 = a_lo * b_lo; let p1 = a_lo * b_hi; let p2 = a_hi * b_lo; let p3 = a_hi * b_hi;
  let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
  let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
  return vec2<u32>(lo, hi);
}

fn philox_d(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
  var c = ctr_in;
  var k = key_in;
  for (var r = 0u; r < 10u; r = r + 1u) {
    let m0 = mulhilo32_d(0xD2511F53u, c.x);
    let m1 = mulhilo32_d(0xCD9E8D57u, c.z);
    c = vec4<u32>(m1.y ^ c.y ^ k.x, m1.x, m0.y ^ c.w ^ k.y, m0.x);
    k = vec2<u32>(k.x + 0x9E3779B9u, k.y + 0xBB67AE85u);
  }
  return c;
}

// p0 = n, p1 = seed_lo, p2 = seed_hi, p3 = offset, f0 = p_drop
// in0 = x (or dY), out0 = y (or dX). Dispatch: ceil(ceil(n/4) / 256) workgroups!
@compute @workgroup_size(256)
fn dropout_fwd_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
  let base = gid.x * 4u;
  let n = tp.p0;
  if (base >= n) { return; }
  let r = philox_d(vec4<u32>(gid.x, tp.p3, 0u, 0u), vec2<u32>(tp.p1, tp.p2));
  let p = tp.f0;
  let inv_keep = select(0.0, 1.0 / (1.0 - p), p < 0.999999);
  const SCALE_U: f32 = 2.3283064365386963e-10;
  let u = vec4<f32>(f32(r.x), f32(r.y), f32(r.z), f32(r.w)) * SCALE_U;
  if (base + 0u < n) { out0[base + 0u] = select(0.0, in0[base + 0u] * inv_keep, u.x >= p); }
  if (base + 1u < n) { out0[base + 1u] = select(0.0, in0[base + 1u] * inv_keep, u.y >= p); }
  if (base + 2u < n) { out0[base + 2u] = select(0.0, in0[base + 2u] * inv_keep, u.z >= p); }
  if (base + 3u < n) { out0[base + 3u] = select(0.0, in0[base + 3u] * inv_keep, u.w >= p); }
}

// ---------------- 6. FlashAttention-2 Backward Pass (O(N) VRAM, Zero Atomics!) ----------------
// Supports D = 32 / 64 / 128, MHA / GQA / MQA, causal_mode = 0 (full) / 1 (upper-left) / 2 (lower-right)!
// p0 = batch_heads_q (B * H_q), p1 = seq_q, p2 = seq_k, p3 = head_dim (<= 128),
// p4 = causal_mode (0/1/2), p5 = gqa_ratio (>= 1), f0 = scale (1/sqrt(D))
fn fa2_vis_k(q_idx: u32, seq_q: u32, seq_k: u32, causal_mode: u32) -> u32 {
  if (causal_mode == 0u) { return seq_k; }
  if (causal_mode == 1u) { return min(seq_k, q_idx + 1u); }
  let end_i = i32(q_idx) + i32(seq_k) - i32(seq_q) + 1;
  return u32(clamp(end_i, 0, i32(seq_k)));
}

// 6A. Backward dQ (7 storage buffers: in0=Q, in1=K, in2=V, in3=O, in4=dO, in5=Lse, out0=dQ)
// Dispatch: (ceil(seq_q / 64), 1, batch_heads_q) workgroups of 64 threads!
@compute @workgroup_size(64, 1, 1)
fn fa2_bwd_dq(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let bh = wgid.z;
  let seq_q = tp.p1;
  let seq_k = tp.p2;
  let D = tp.p3;
  if (bh >= tp.p0 || wgid.x * 64u >= seq_q) { return; }

  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < seq_q;
  let gqa = max(tp.p5, 1u);
  let kv_bh = bh / gqa;
  let scale = tp.f0;

  let q_off = (bh * seq_q + min(q_idx, seq_q - 1u)) * D;
  let kv_bh_off = kv_bh * seq_k * D;

  var q_reg: array<f32, 128>;
  var do_reg: array<f32, 128>;
  var dq_reg: array<f32, 128>;
  var D_i = 0.0;
  var lse_i = 0.0;
  if (valid_q) {
    lse_i = in5[bh * seq_q + q_idx];
    for (var d = 0u; d < D; d = d + 1u) {
      let qv = in0[q_off + d];
      let dov = in4[q_off + d];
      let ov = in3[q_off + d];
      q_reg[d] = qv * scale;
      do_reg[d] = dov;
      dq_reg[d] = 0.0;
      D_i = fma(dov, ov, D_i);
    }
  }

  let my_vis_k = select(0u, fa2_vis_k(q_idx, seq_q, seq_k, tp.p4), valid_q);
  let max_q_wg = min((wgid.x + 1u) * 64u, seq_q) - 1u;
  let k_limit = fa2_vis_k(max_q_wg, seq_q, seq_k, tp.p4);
  let num_kt = (k_limit + 7u) >> 3u;

  // Tile Bc = 8 keys/values into sm_a / sm_b (8 * 128 = 1024 floats each = 8 KB SMEM)
  for (var kt = 0u; kt < num_kt; kt = kt + 1u) {
    let k_base = kt * 8u;
    let total_load = 8u * D;
    for (var elem = tid; elem < total_load; elem = elem + 64u) {
      let kr = elem / D;
      let d = elem % D;
      let k_row = k_base + kr;
      let vk = k_row < seq_k;
      let off = kv_bh_off + min(k_row, seq_k - 1u) * D + d;
      sm_a[elem] = select(0.0, in1[off], vk); // K tile
      sm_b[elem] = select(0.0, in2[off], vk); // V tile
    }
    workgroupBarrier();

    if (valid_q && k_base < my_vis_k) {
      let active_k = min(8u, my_vis_k - k_base);
      for (var j = 0u; j < active_k; j = j + 1u) {
        let jb = j * D;
        var s = 0.0;
        var dp = 0.0;
        for (var d = 0u; d < D; d = d + 1u) {
          s = fma(q_reg[d], sm_a[jb + d], s);
          dp = fma(do_reg[d], sm_b[jb + d], dp);
        }
        let p = exp(s - lse_i);
        let ds = p * (dp - D_i);
        for (var d = 0u; d < D; d = d + 1u) {
          dq_reg[d] = fma(ds, sm_a[jb + d], dq_reg[d]);
        }
      }
    }
    workgroupBarrier();
  }

  if (valid_q) {
    for (var d = 0u; d < D; d = d + 1u) {
      out0[q_off + d] = dq_reg[d] * scale;
    }
  }
}

// 6B. Backward dK & dV (8 storage buffers: in0=Q, in1=K, in2=V, in3=O, in4=dO, in5=Lse, out0=dK, out1=dV)
//     Parallel over KV rows -> ZERO float atomics, supports GQA/MQA natively!
// Dispatch: (ceil(seq_k / 64), 1, batch_heads_kv) workgroups of 64 threads!
@compute @workgroup_size(64, 1, 1)
fn fa2_bwd_dkv(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let kv_bh = wgid.z;
  let gqa = max(tp.p5, 1u);
  let batch_heads_kv = tp.p0 / gqa;
  let seq_q = tp.p1;
  let seq_k = tp.p2;
  let D = tp.p3;
  if (kv_bh >= batch_heads_kv || wgid.x * 64u >= seq_k) { return; }

  let tid = lid.x;
  let k_idx = wgid.x * 64u + tid;
  let valid_k = k_idx < seq_k;
  let scale = tp.f0;
  let kv_off = (kv_bh * seq_k + min(k_idx, seq_k - 1u)) * D;

  var k_reg: array<f32, 128>;
  var v_reg: array<f32, 128>;
  var dk_reg: array<f32, 128>;
  var dv_reg: array<f32, 128>;
  if (valid_k) {
    for (var d = 0u; d < D; d = d + 1u) {
      k_reg[d] = in1[kv_off + d] * scale;
      v_reg[d] = in2[kv_off + d];
      dk_reg[d] = 0.0;
      dv_reg[d] = 0.0;
    }
  }

  let num_qt = (seq_q + 7u) >> 3u;
  let r_grp = tid >> 3u; // 0..7 query row within 8-row tile
  let r_ln = tid & 7u;   // 0..7 lane within query row

  // Accumulate across all query heads sharing this KV head (GQA / MQA)
  for (var gh = 0u; gh < gqa; gh = gh + 1u) {
    let bh = kv_bh * gqa + gh;
    let q_bh_off = bh * seq_q * D;

    for (var qt = 0u; qt < num_qt; qt = qt + 1u) {
      let q_base = qt * 8u;

      // Cooperatively load 8xD Q & dO into SMEM AND compute D_i = dot(dO_i, O_i) & Lse_i!
      let q_row_l = q_base + r_grp;
      let vq_l = q_row_l < seq_q;
      let q_row_off = q_bh_off + min(q_row_l, seq_q - 1u) * D;
      var part_di = 0.0;
      for (var d = r_ln; d < D; d = d + 8u) {
        let qv = select(0.0, in0[q_row_off + d], vq_l);
        let dov = select(0.0, in4[q_row_off + d], vq_l);
        let ov = select(0.0, in3[q_row_off + d], vq_l);
        sm_a[r_grp * D + d] = qv;
        sm_b[r_grp * D + d] = dov;
        part_di = fma(dov, ov, part_di);
      }
      sm_r[tid] = part_di;
      workgroupBarrier();

      if (r_ln == 0u) {
        var di_tot = 0.0;
        let rb = r_grp * 8u;
        for (var j = 0u; j < 8u; j = j + 1u) { di_tot = di_tot + sm_r[rb + j]; }
        sm_di[r_grp] = di_tot;
        sm_lse[r_grp] = select(0.0, in5[bh * seq_q + q_row_l], vq_l);
      }
      workgroupBarrier();

      if (valid_k) {
        let active_q = min(8u, seq_q - q_base);
        for (var i = 0u; i < active_q; i = i + 1u) {
          let q_row = q_base + i;
          let vis_k = fa2_vis_k(q_row, seq_q, seq_k, tp.p4);
          if (k_idx >= vis_k) { continue; }
          let ib = i * D;
          var s = 0.0;
          var dp = 0.0;
          for (var d = 0u; d < D; d = d + 1u) {
            s = fma(sm_a[ib + d], k_reg[d], s);
            dp = fma(sm_b[ib + d], v_reg[d], dp);
          }
          let p = exp(s - sm_lse[i]);
          let ds = p * (dp - sm_di[i]);
          for (var d = 0u; d < D; d = d + 1u) {
            dv_reg[d] = fma(p, sm_b[ib + d], dv_reg[d]);
            dk_reg[d] = fma(ds, sm_a[ib + d], dk_reg[d]);
          }
        }
      }
      workgroupBarrier();
    }
  }

  if (valid_k) {
    for (var d = 0u; d < D; d = d + 1u) {
      out0[kv_off + d] = dk_reg[d] * scale;
      out1[kv_off + d] = dv_reg[d];
    }
  }
}
