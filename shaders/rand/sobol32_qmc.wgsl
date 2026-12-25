// ============================================================================
// wgRAND — Sobol32 & Owen-Scrambled Sobol32 Quasi-Monte Carlo (cuRAND Parity!)
//
// Direct O(1) Gray-code Sobol sequence generator up to 64 dimensions using
// Joe & Kuo (2010) direction numbers uploaded in `dir_table[dim * 32 + bit]`,
// plus optional Laine-Karras (2020) Owen scrambling and Acklam inverse-normal
// transform for QMC Gaussian integration!
// ============================================================================

struct SobolParams {
  n_points: u32,    // number of d-dimensional QMC points
  dims: u32,        // dimension count (1..64)
  offset: u32,      // starting sequence index (skip 0 if desired -> offset = 1)
  scramble_seed: u32,
  do_scramble: u32, // 0 = Sobol32, 1 = Scrambled Sobol32 (Owen hash!)
  do_normal: u32,   // 0 = Uniform (0, 1), 1 = Inverse-Normal Phi^-1(u)
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> sp: SobolParams;
@group(0) @binding(1) var<storage, read> dir_table: array<u32>; // [dims * 32]
@group(0) @binding(2) var<storage, read_write> out_qmc: array<f32>; // [n_points * dims] (point-major)

fn reverse_bits32(x_in: u32) -> u32 {
  var x = x_in;
  x = ((x & 0x55555555u) << 1u) | ((x & 0xAAAAAAAAu) >> 1u);
  x = ((x & 0x33333333u) << 2u) | ((x & 0xCCCCCCCCu) >> 2u);
  x = ((x & 0x0F0F0F0Fu) << 4u) | ((x & 0xF0F0F0F0u) >> 4u);
  x = ((x & 0x00FF00FFu) << 8u) | ((x & 0xFF00FF00u) >> 8u);
  return (x << 16u) | (x >> 16u);
}

// Laine & Karras (2020) fast nested Owen scramble in pure u32!
fn owen_scramble(x_in: u32, seed: u32) -> u32 {
  var x = reverse_bits32(x_in);
  x = x + seed;
  x = x ^ (x * 0x6c50b47cu);
  x = x ^ (x * 0xb82f1e52u);
  x = x ^ (x * 0xc7afe638u);
  x = x ^ (x * 0x8d22f6e6u);
  return reverse_bits32(x);
}

// Acklam rational inverse-normal CDF Phi^-1(p), max abs error < 1.2e-7 in f32
fn inv_norm_cdf(p_in: f32) -> f32 {
  let p = clamp(p_in, 1e-7, 1.0 - 1e-7);
  let a1 = -3.969683028665376e+01;
  let a2 =  2.209460984245205e+02;
  let a3 = -2.759285104469687e+02;
  let a4 =  1.383577518672690e+02;
  let a5 = -3.066479806614716e+01;
  let a6 =  2.506628277459239e+00;

  let b1 = -5.447609879822406e+01;
  let b2 =  1.615858368580409e+02;
  let b3 = -1.556989798598866e+02;
  let b4 =  6.680131188771972e+01;
  let b5 = -1.328068155288572e+01;

  let c1 = -7.784894002430293e-03;
  let c2 = -3.223964580411365e-01;
  let c3 = -2.400758277161838e+00;
  let c4 = -2.549732539343734e+00;
  let c5 =  4.374664141464968e+00;
  let c6 =  2.938163982698783e+00;

  let d1 =  7.784695709041462e-03;
  let d2 =  3.224671290700398e-01;
  let d3 =  2.445134137142996e+00;
  let d4 =  3.754408661907416e+00;

  if (p < 0.02425) {
    let q = sqrt(-2.0 * log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (p > 0.97575) {
    let q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  let q = p - 0.5;
  let r = q * q;
  return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
         (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let total = sp.n_points * sp.dims;
  let stride = nwg.x * 256u;
  for (var tid = gid.x; tid < total; tid = tid + stride) {
    let dim = tid / sp.n_points;
    let pt  = tid - dim * sp.n_points;
    let idx = pt + sp.offset;
    var g = idx ^ (idx >> 1u);

    var v: u32 = 0u;
    let base = dim * 32u;
    var bit: u32 = 0u;
    loop {
      if (g == 0u || bit >= 32u) { break; }
      if ((g & 1u) != 0u) {
        v = v ^ dir_table[base + bit];
      }
      g = g >> 1u;
      bit = bit + 1u;
    }

    if (sp.do_scramble != 0u) {
      v = owen_scramble(v, sp.scramble_seed ^ (dim * 0x9E3779B9u + 0x85EBCA6Bu));
    }

    let u = (f32(v) + 0.5) * 2.3283064365386963e-10;
    out_qmc[tid] = select(u, inv_norm_cdf(u), sp.do_normal != 0u);
  }
}
