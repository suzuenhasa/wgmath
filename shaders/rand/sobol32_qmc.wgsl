// ============================================================================
// wgRAND — Sobol32 & Owen-Scrambled Sobol32 Quasi-Monte Carlo (cuRAND Parity!)
//
// Ultra-fast incremental Gray-code Sobol generator up to 64 dimensions:
//   - Caches the active dimension's 32 Joe & Kuo (2010) direction numbers in SMEM
//   - Each thread generates 8 coalesced points (stride 256) using O(1) incremental
//     Gray-code delta XOR (just 1-2 hardware `countTrailingZeros` XORs per point!)
//   - Optional Laine-Karras (2020) Owen scrambling via hardware `reverseBits()`
//   - Optional Acklam inverse-normal CDF Phi^-1(u) for QMC Gaussian integration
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
@group(0) @binding(2) var<storage, read_write> out_qmc: array<f32>; // [dims * n_points] (dim-major)

var<workgroup> sm_dir: array<u32, 32>;

// Laine & Karras (2020) fast nested Owen scramble using hardware reverseBits()!
fn owen_scramble(x_in: u32, seed: u32) -> u32 {
  var x = reverseBits(x_in);
  x = x + seed;
  x = x ^ (x * 0x6c50b47cu);
  x = x ^ (x * 0xb82f1e52u);
  x = x ^ (x * 0xc7afe638u);
  x = x ^ (x * 0x8d22f6e6u);
  return reverseBits(x);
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

// 2D dispatch: (ceil(n_points / 2048), dims, 1), 256 threads x 8 coalesced points/thread!
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let dim = wgid.y;
  if (dim >= sp.dims) { return; }

  if (lid.x < 32u) {
    sm_dir[lid.x] = dir_table[dim * 32u + lid.x];
  }
  workgroupBarrier();

  let dim_base = dim * sp.n_points;
  let scram_key = sp.scramble_seed ^ (dim * 0x9E3779B9u + 0x85EBCA6Bu);
  let do_scram = sp.do_scramble != 0u;
  let do_norm = sp.do_normal != 0u;

  let pt0 = wgid.x * 2048u + lid.x;
  if (pt0 >= sp.n_points) { return; }

  // Initial point via Kernighan bit-clear (~6 iterations avg instead of 32!)
  var idx = pt0 + sp.offset;
  var g_prev = idx ^ (idx >> 1u);
  var v: u32 = 0u;
  var g = g_prev;
  loop {
    if (g == 0u) { break; }
    v = v ^ sm_dir[countTrailingZeros(g)];
    g = g & (g - 1u);
  }

  // Emit 8 fully-coalesced points: each step +256 flips only 1-2 Gray-code bits!
  for (var k: u32 = 0u; k < 8u; k = k + 1u) {
    let pt = pt0 + k * 256u;
    if (pt >= sp.n_points) { break; }
    if (k > 0u) {
      idx = idx + 256u;
      let g_curr = idx ^ (idx >> 1u);
      var delta = g_curr ^ g_prev;
      g_prev = g_curr;
      loop {
        if (delta == 0u) { break; }
        v = v ^ sm_dir[countTrailingZeros(delta)];
        delta = delta & (delta - 1u);
      }
    }

    let vs = select(v, owen_scramble(v, scram_key), do_scram);
    let u = (f32(vs) + 0.5) * 2.3283064365386963e-10;
    out_qmc[dim_base + pt] = select(u, inv_norm_cdf(u), do_norm);
  }
}
