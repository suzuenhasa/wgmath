// ============================================================================
// wgTENSOR — Broadcasted N-D Elementwise Binary & Trinary Ops + Fused Activations
// NVIDIA cuTENSOR 2.0 `cutensorElementwiseBinaryExecute` / `TrinaryExecute`
//
// Supports up to rank 8 with arbitrary zero-stride broadcasting:
//   op == 0: alpha*A + beta*B + gamma*C     (affine / residual + bias)
//   op == 1: (alpha*A) * (beta*B) + gamma*C (broadcasted Hadamard FMA)
//   op == 2: max(alpha*A, beta*B)
//   op == 3: min(alpha*A, beta*B)
//   act == 0: none | 1: ReLU | 2: GELU | 3: SiLU | 4: Sigmoid | 5: Tanh
// ============================================================================

struct ElemParams {
  total: u32,
  rank: u32,
  op: u32,
  act: u32,
  alpha: f32,
  beta: f32,
  gamma: f32,
  _p0: f32,
  shape0: vec4<u32>,
  shape1: vec4<u32>,
  strA0: vec4<u32>,
  strA1: vec4<u32>,
  strB0: vec4<u32>,
  strB1: vec4<u32>,
  strC0: vec4<u32>,
  strC1: vec4<u32>,
}

@group(0) @binding(0) var<uniform> ep: ElemParams;
@group(0) @binding(1) var<storage, read> bufA: array<f32>;
@group(0) @binding(2) var<storage, read> bufB: array<f32>;
@group(0) @binding(3) var<storage, read> bufC: array<f32>;
@group(0) @binding(4) var<storage, read_write> bufD: array<f32>;

fn get8(v0: vec4<u32>, v1: vec4<u32>, i: u32) -> u32 {
  switch (i) {
    case 0u: { return v0.x; }
    case 1u: { return v0.y; }
    case 2u: { return v0.z; }
    case 3u: { return v0.w; }
    case 4u: { return v1.x; }
    case 5u: { return v1.y; }
    case 6u: { return v1.z; }
    default: { return v1.w; }
  }
}

fn apply_act(x: f32, act: u32) -> f32 {
  switch (act) {
    case 1u: { return max(x, 0.0); } // ReLU
    case 2u: { // GELU (tanh approximation matching PyTorch/cuDNN)
      let c = 0.7978845608 * (x + 0.044715 * x * x * x);
      return 0.5 * x * (1.0 + tanh(c));
    }
    case 3u: { return x / (1.0 + exp(-x)); } // SiLU / Swish
    case 4u: { return 1.0 / (1.0 + exp(-x)); } // Sigmoid
    case 5u: { return tanh(x); }
    default: { return x; }
  }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= ep.total) { return; }

  var rem = idx;
  var offA: u32 = 0u;
  var offB: u32 = 0u;
  var offC: u32 = 0u;
  var d = i32(ep.rank) - 1;
  loop {
    if (d < 0) { break; }
    let ud = u32(d);
    let dim = get8(ep.shape0, ep.shape1, ud);
    let q = rem / dim;
    let coord = rem - q * dim;
    rem = q;
    offA = offA + coord * get8(ep.strA0, ep.strA1, ud);
    offB = offB + coord * get8(ep.strB0, ep.strB1, ud);
    offC = offC + coord * get8(ep.strC0, ep.strC1, ud);
    d = d - 1;
  }

  let a = ep.alpha * bufA[offA];
  let b = select(0.0, ep.beta * bufB[offB], ep.beta != 0.0);
  let c = select(0.0, ep.gamma * bufC[offC], ep.gamma != 0.0);

  var y: f32 = 0.0;
  switch (ep.op) {
    case 0u: { y = a + b + c; }
    case 1u: { y = a * b + c; }
    case 2u: { y = max(a, b); }
    case 3u: { y = min(a, b); }
    default: { y = a + b + c; }
  }
  bufD[idx] = apply_act(y, ep.act);
}
