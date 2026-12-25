// ============================================================================
// wgDNN — Numerically-Stable Softmax, LayerNorm, RMSNorm & BatchNorm2D
// NVIDIA cuDNN `cudnnSoftmaxForward/Backward`, `Normalization`, `BatchNorm2D`
//
// Entry points:
//   - softmax_rows      (mode=0: Softmax, mode=1: LogSoftmax)
//   - softmax_backward  (dX = Y * (dY - sum(Y * dY)))
//   - layernorm_rows    (mode=0: LayerNorm, mode=1: LLaMA RMSNorm!)
//   - batchnorm2d_infer (NCHW spatial per-channel inference)
// ============================================================================

struct NormParams {
  rows: u32,
  cols: u32,
  mode: u32,   // Softmax: 0=probs, 1=log_probs | Norm: 0=LayerNorm, 1=RMSNorm
  C: u32,      // channel count for BatchNorm2D
  eps: f32,
  HW: u32,     // H * W for BatchNorm2D
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> aux0: array<f32>; // gamma / Y (softmax_bwd) / bn_params [4*C]
@group(0) @binding(3) var<storage, read> aux1: array<f32>; // beta  / dY (softmax_bwd)
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;

var<workgroup> sm_a: array<f32, 256>;
var<workgroup> sm_b: array<f32, 256>;

// 1. Online Safe Softmax / LogSoftmax (1 workgroup of 256 threads per row!)
@compute @workgroup_size(256)
fn softmax_rows(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wgid.x;
  if (row >= np.rows) { return; }
  let tid = lid.x;
  let base = row * np.cols;

  // Pass 1: parallel max
  var local_max = -3.402823e38;
  for (var c = tid; c < np.cols; c = c + 256u) {
    local_max = max(local_max, x_in[base + c]);
  }
  sm_a[tid] = local_max;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { sm_a[tid] = max(sm_a[tid], sm_a[tid + stride]); }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let row_max = sm_a[0];

  // Pass 2: sum(exp(x - row_max))
  var local_sum = 0.0;
  for (var c = tid; c < np.cols; c = c + 256u) {
    local_sum = local_sum + exp(x_in[base + c] - row_max);
  }
  sm_b[tid] = local_sum;
  workgroupBarrier();
  stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { sm_b[tid] = sm_b[tid] + sm_b[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let row_sum = max(sm_b[0], 1e-30);
  let inv_sum = 1.0 / row_sum;
  let log_sum = log(row_sum);

  // Pass 3: write normalized probabilities or log-probabilities
  for (var c = tid; c < np.cols; c = c + 256u) {
    let shifted = x_in[base + c] - row_max;
    y_out[base + c] = select(exp(shifted) * inv_sum, shifted - log_sum, np.mode == 1u);
  }
}

// 2. Softmax Backward: dX = Y * (dY - dot(Y, dY))
@compute @workgroup_size(256)
fn softmax_backward(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wgid.x;
  if (row >= np.rows) { return; }
  let tid = lid.x;
  let base = row * np.cols;

  var acc = 0.0;
  for (var c = tid; c < np.cols; c = c + 256u) {
    acc = fma(aux0[base + c], aux1[base + c], acc);
  }
  sm_a[tid] = acc;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) { sm_a[tid] = sm_a[tid] + sm_a[tid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let dot_ydy = sm_a[0];
  for (var c = tid; c < np.cols; c = c + 256u) {
    y_out[base + c] = aux0[base + c] * (aux1[base + c] - dot_ydy);
  }
}

// 3. LayerNorm (mode=0) & LLaMA RMSNorm (mode=1) (1 workgroup per token/row!)
@compute @workgroup_size(256)
fn layernorm_rows(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let row = wgid.x;
  if (row >= np.rows) { return; }
  let tid = lid.x;
  let base = row * np.cols;
  let inv_cols = 1.0 / f32(max(np.cols, 1u));

  // Single-pass sum & sumSq (shifted mean-variance or direct RMS)
  var s1 = 0.0;
  var s2 = 0.0;
  for (var c = tid; c < np.cols; c = c + 256u) {
    let v = x_in[base + c];
    s1 = s1 + v;
    s2 = fma(v, v, s2);
  }
  sm_a[tid] = s1;
  sm_b[tid] = s2;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      sm_a[tid] = sm_a[tid] + sm_a[tid + stride];
      sm_b[tid] = sm_b[tid] + sm_b[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let is_rms = (np.mode == 1u);
  let mean = select(sm_a[0] * inv_cols, 0.0, is_rms);
  let ex2 = sm_b[0] * inv_cols;
  let vari = max(ex2 - mean * mean, 0.0);
  let inv_std = inverseSqrt(vari + np.eps);

  for (var c = tid; c < np.cols; c = c + 256u) {
    let norm = (x_in[base + c] - mean) * inv_std;
    let g = aux0[c];
    let b = select(aux1[c], 0.0, is_rms);
    y_out[base + c] = fma(norm, g, b);
  }
}

// 4. Spatial BatchNorm2D Inference: aux0 packs [mean(C), var(C), gamma(C), beta(C)]
@compute @workgroup_size(256)
fn batchnorm2d_infer(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = np.rows * np.C * np.HW; // rows = N
  let idx = gid.x;
  if (idx >= total) { return; }
  let c = (idx / np.HW) % np.C;
  let mu = aux0[c];
  let vr = aux0[np.C + c];
  let ga = aux0[2u * np.C + c];
  let be = aux0[3u * np.C + c];
  y_out[idx] = fma((x_in[idx] - mu) * inverseSqrt(vr + np.eps), ga, be);
}
