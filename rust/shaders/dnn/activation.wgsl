// ============================================================================
// wgDNN — Vectorized Activations (Forward, Backward & Fused SwiGLU)
// NVIDIA cuDNN `cudnnActivationForward` / `Backward` Parity
// ============================================================================

struct ActParams {
  n: u32,
  act: u32,   // 0=ReLU, 1=LeakyReLU, 2=GELU, 3=SiLU, 4=Sigmoid, 5=Tanh, 6=SwiGLU
  is_bwd: u32,
  slope: f32,
}

@group(0) @binding(0) var<uniform> ap: ActParams;
@group(0) @binding(1) var<storage, read> a_x: array<f32>;
@group(0) @binding(2) var<storage, read> a_aux: array<f32>;
@group(0) @binding(3) var<storage, read_write> a_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= ap.n) { return; }
  let x = a_x[i];

  if (ap.is_bwd == 0u) {
    var y = x;
    switch (ap.act) {
      case 0u: { y = max(x, 0.0); }
      case 1u: { y = select(x * ap.slope, x, x > 0.0); }
      case 2u: {
        let c = 0.7978845608 * (x + 0.044715 * x * x * x);
        y = 0.5 * x * (1.0 + tanh(c));
      }
      case 3u: { y = x / (1.0 + exp(-x)); }
      case 4u: { y = 1.0 / (1.0 + exp(-x)); }
      case 5u: { y = tanh(x); }
      case 6u: { y = (x / (1.0 + exp(-x))) * a_aux[i]; }
      default: { y = x; }
    }
    a_out[i] = y;
  } else {
    let dy = a_aux[i];
    var dx = dy;
    switch (ap.act) {
      case 0u: { dx = select(0.0, dy, x > 0.0); }
      case 1u: { dx = select(dy * ap.slope, dy, x > 0.0); }
      case 2u: {
        let k = 0.7978845608;
        let inner = k * (x + 0.044715 * x * x * x);
        let t = tanh(inner);
        let dt = (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x * x);
        dx = dy * (0.5 * (1.0 + t) + 0.5 * x * dt);
      }
      case 3u: {
        let s = 1.0 / (1.0 + exp(-x));
        dx = dy * (s * (1.0 + x * (1.0 - s)));
      }
      case 4u: {
        let s = 1.0 / (1.0 + exp(-x));
        dx = dy * (s * (1.0 - s));
      }
      case 5u: {
        let t = tanh(x);
        dx = dy * (1.0 - t * t);
      }
      default: { dx = dy; }
    }
    a_out[i] = dx;
  }
}
