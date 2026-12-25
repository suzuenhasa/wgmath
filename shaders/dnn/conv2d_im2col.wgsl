// ============================================================================
// wgDNN — Conv2D (Im2Col, Race-Free Col2Im Backward, Bias+Act, Depthwise 3x3)
// NVIDIA cuDNN `cudnnConvolutionForward`, `BiasActivation`, `BackwardData` Parity
// ============================================================================

struct ConvParams {
  N: u32,
  Cin: u32,
  Hin: u32,
  Win: u32,
  Cout: u32,
  Hout: u32,
  Wout: u32,
  Kh: u32,
  Kw: u32,
  strideH: u32,
  strideW: u32,
  padH: u32,
  padW: u32,
  dilH: u32,
  dilW: u32,
  act: u32, // 0=none, 1=ReLU, 2=GELU, 3=SiLU, 4=Sigmoid
}

@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> srcA: array<f32>;
@group(0) @binding(2) var<storage, read> srcB: array<f32>; // bias or weight (depthwise)
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn dnn_act(x: f32, act: u32) -> f32 {
  switch (act) {
    case 1u: { return max(x, 0.0); }
    case 2u: {
      let c = 0.7978845608 * (x + 0.044715 * x * x * x);
      return 0.5 * x * (1.0 + tanh(c));
    }
    case 3u: { return x / (1.0 + exp(-x)); }
    case 4u: { return 1.0 / (1.0 + exp(-x)); }
    default: { return x; }
  }
}

// 1. Im2Col: NCHW [N, Cin, Hin, Win] -> [Cin*Kh*Kw, N*Hout*Wout]
//    Followed by wgBLAS SGEMM: [Cout, Cin*Kh*Kw] x [Cin*Kh*Kw, N*Hout*Wout] = [Cout, N*Hout*Wout]
@compute @workgroup_size(256)
fn im2col_nchw(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let col_cols = cp.N * cp.Hout * cp.Wout;
  let k_rows = cp.Cin * cp.Kh * cp.Kw;
  let total = k_rows * col_cols;
  let stride = nwg.x * 256u;
  for (var idx = gid.x; idx < total; idx = idx + stride) {
    let row = idx / col_cols;
    let col = idx - row * col_cols;

    let kw = row % cp.Kw;
    let tmp_r = row / cp.Kw;
    let kh = tmp_r % cp.Kh;
    let cin = tmp_r / cp.Kh;

    let wo = col % cp.Wout;
    let tmp_c = col / cp.Wout;
    let ho = tmp_c % cp.Hout;
    let n = tmp_c / cp.Hout;

    let hi = i32(ho * cp.strideH + kh * cp.dilH) - i32(cp.padH);
    let wi = i32(wo * cp.strideW + kw * cp.dilW) - i32(cp.padW);

    var v = 0.0;
    if (hi >= 0 && hi < i32(cp.Hin) && wi >= 0 && wi < i32(cp.Win)) {
      let in_idx = ((n * cp.Cin + cin) * cp.Hin + u32(hi)) * cp.Win + u32(wi);
      v = srcA[in_idx];
    }
    dst[idx] = v;
  }
}

// 2. Race-Free Gather Col2Im (for Conv2D BackwardData dX — zero float atomics!)
//    srcA = dCol [Cin*Kh*Kw, N*Hout*Wout] -> dst = dX [N, Cin, Hin, Win]
@compute @workgroup_size(256)
fn col2im_nchw(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = cp.N * cp.Cin * cp.Hin * cp.Win;
  let idx = gid.x;
  if (idx >= total) { return; }

  let wi = idx % cp.Win;
  let tmp0 = idx / cp.Win;
  let hi = tmp0 % cp.Hin;
  let tmp1 = tmp0 / cp.Hin;
  let cin = tmp1 % cp.Cin;
  let n = tmp1 / cp.Cin;

  let col_cols = cp.N * cp.Hout * cp.Wout;
  var acc = 0.0;

  for (var kh: u32 = 0u; kh < cp.Kh; kh = kh + 1u) {
    let h_num = i32(hi + cp.padH) - i32(kh * cp.dilH);
    if (h_num < 0 || (u32(h_num) % cp.strideH) != 0u) { continue; }
    let ho = u32(h_num) / cp.strideH;
    if (ho >= cp.Hout) { continue; }
    for (var kw: u32 = 0u; kw < cp.Kw; kw = kw + 1u) {
      let w_num = i32(wi + cp.padW) - i32(kw * cp.dilW);
      if (w_num < 0 || (u32(w_num) % cp.strideW) != 0u) { continue; }
      let wo = u32(w_num) / cp.strideW;
      if (wo >= cp.Wout) { continue; }
      let row = (cin * cp.Kh + kh) * cp.Kw + kw;
      let col = (n * cp.Hout + ho) * cp.Wout + wo;
      acc = acc + srcA[row * col_cols + col];
    }
  }
  dst[idx] = acc;
}

// 3. Reshape GEMM output [Cout, N*Hout*Wout] -> NCHW [N, Cout, Hout, Wout] + Bias + Activation!
@compute @workgroup_size(256)
fn conv_bias_act_nchw(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let hw = cp.Hout * cp.Wout;
  let col_cols = cp.N * hw;
  let total = cp.Cout * col_cols;
  let stride = nwg.x * 256u;
  for (var idx = gid.x; idx < total; idx = idx + stride) {
    let pos = idx % hw;
    let tmp = idx / hw;
    let co = tmp % cp.Cout;
    let n = tmp / cp.Cout;

    let gemm_idx = co * col_cols + (n * hw + pos);
    let val = srcA[gemm_idx] + srcB[co];
    dst[idx] = dnn_act(val, cp.act);
  }
}

// 4. Dedicated SMEM Halo-Tiled 3x3 Depthwise Conv2D (stride=1, pad=1, groups=C!)
//    16x16 output tile loads an 18x18 shared-memory halo tile -> zero Im2Col overhead!
var<workgroup> dw_tile: array<f32, 324>; // 18 * 18

@compute @workgroup_size(16, 16, 1)
fn depthwise_conv2d_3x3(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let nc = wgid.z;
  let total_nc = cp.N * cp.Cin;
  if (nc >= total_nc) { return; }
  let c = nc % cp.Cin;
  let plane_off = nc * cp.Hin * cp.Win;

  let tile_y = i32(wgid.y * 16u) - 1;
  let tile_x = i32(wgid.x * 16u) - 1;
  let tid = lid.y * 16u + lid.x; // 0..255

  // Cooperative load of 18x18 = 324 halo elements using 256 threads (1-2 loads/thread!)
  for (var i = tid; i < 324u; i = i + 256u) {
    let sy = i / 18u;
    let sx = i - sy * 18u;
    let gy = tile_y + i32(sy);
    let gx = tile_x + i32(sx);
    var v = 0.0;
    if (gy >= 0 && gy < i32(cp.Hin) && gx >= 0 && gx < i32(cp.Win)) {
      v = srcA[plane_off + u32(gy) * cp.Win + u32(gx)];
    }
    dw_tile[i] = v;
  }
  workgroupBarrier();

  let oy = wgid.y * 16u + lid.y;
  let ox = wgid.x * 16u + lid.x;
  if (oy >= cp.Hout || ox >= cp.Wout) { return; }

  let w_base = c * 9u;
  var acc = 0.0;
  for (var ky: u32 = 0u; ky < 3u; ky = ky + 1u) {
    let r = (lid.y + ky) * 18u + lid.x;
    acc = fma(dw_tile[r + 0u], srcB[w_base + ky * 3u + 0u], acc);
    acc = fma(dw_tile[r + 1u], srcB[w_base + ky * 3u + 1u], acc);
    acc = fma(dw_tile[r + 2u], srcB[w_base + ky * 3u + 2u], acc);
  }
  dst[nc * cp.Hout * cp.Wout + oy * cp.Wout + ox] = dnn_act(acc, cp.act);
}
