// ============================================================================
// wgDNN — 2D Pooling (MaxPool + Argmax, AvgPool) — NVIDIA cuDNN Parity
// ============================================================================

struct PoolParams {
  N: u32,
  C: u32,
  Hin: u32,
  Win: u32,
  Hout: u32,
  Wout: u32,
  Kh: u32,
  Kw: u32,
  strideH: u32,
  strideW: u32,
  padH: u32,
  padW: u32,
  mode: u32, // 0=MaxPool, 1=AvgPool
  _p0: u32, _p1: u32, _p2: u32,
}

@group(0) @binding(0) var<uniform> pp: PoolParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> argmax_out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = pp.N * pp.C * pp.Hout * pp.Wout;
  let idx = gid.x;
  if (idx >= total) { return; }

  let wo = idx % pp.Wout;
  let tmp0 = idx / pp.Wout;
  let ho = tmp0 % pp.Hout;
  let nc = tmp0 / pp.Hout;
  let plane_off = nc * pp.Hin * pp.Win;

  if (pp.mode == 0u) {
    var best = -3.402823e38;
    var best_idx: u32 = 0u;
    for (var kh: u32 = 0u; kh < pp.Kh; kh = kh + 1u) {
      let hi = i32(ho * pp.strideH + kh) - i32(pp.padH);
      if (hi < 0 || hi >= i32(pp.Hin)) { continue; }
      for (var kw: u32 = 0u; kw < pp.Kw; kw = kw + 1u) {
        let wi = i32(wo * pp.strideW + kw) - i32(pp.padW);
        if (wi < 0 || wi >= i32(pp.Win)) { continue; }
        let p_idx = u32(hi) * pp.Win + u32(wi);
        let v = x_in[plane_off + p_idx];
        if (v > best) {
          best = v;
          best_idx = p_idx;
        }
      }
    }
    y_out[idx] = best;
    argmax_out[idx] = best_idx;
  } else {
    var sum = 0.0;
    var cnt: u32 = 0u;
    for (var kh: u32 = 0u; kh < pp.Kh; kh = kh + 1u) {
      let hi = i32(ho * pp.strideH + kh) - i32(pp.padH);
      if (hi < 0 || hi >= i32(pp.Hin)) { continue; }
      for (var kw: u32 = 0u; kw < pp.Kw; kw = kw + 1u) {
        let wi = i32(wo * pp.strideW + kw) - i32(pp.padW);
        if (wi < 0 || wi >= i32(pp.Win)) { continue; }
        sum = sum + x_in[plane_off + u32(hi) * pp.Win + u32(wi)];
        cnt = cnt + 1u;
      }
    }
    y_out[idx] = sum / f32(max(cnt, 1u));
  }
}
