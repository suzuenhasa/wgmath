// ============================================================================
// wgFFT — Arbitrary-Length Bluestein Chirp-Z FFT Kernels (`fft_bluestein.wgsl`)
// Unlocks EXACT arbitrary-length 1D C2C FFT for ANY N (primes, 96, 100, 300,
// 1000, 1536, etc.) by reducing DFT_N to a power-of-2 cyclic convolution of
// length M >= 2*N - 1 using 24-bit Cody-Waite exact_cossin()!
//
// Pipeline (orchestrated by `wg.fft.encodeFft1dArbitrary`):
//   1. `bluestein_prep_a` : pads & multiplies x[n] * exp(dir * i*pi*n^2/N) -> A[0..M-1]
//   2. `bluestein_prep_b` : builds wrapped chirp kernel exp(-dir * i*pi*k^2/N) -> B[0..M-1]
//   3. Power-of-2 Forward C2C FFT on A and B -> FA, FB
//   4. `bluestein_cmul`   : FA[k] = FA[k] * FB[k]
//   5. Power-of-2 Inverse C2C FFT on FA -> conv[0..M-1]
//   6. `bluestein_post`   : out[k] = scale * conv[k] * exp(dir * i*pi*k^2/N) for k < N!
// ============================================================================

const PI: f32 = 3.14159265358979323846;
const INV_HALF_PI: f32 = 0.63661977236758134308;
const HALF_PI_HI: f32 = 1.5703125;
const HALF_PI_LO: f32 = 0.000483826794896619;

struct BluesteinParams {
    n: u32,      // arbitrary transform length N >= 1
    m: u32,      // padded power-of-2 convolution length M >= 2*N - 1
    batch: u32,
    _pad: u32,
    dir: f32,    // -1.0 Forward, +1.0 Inverse
    scale: f32,  // 1.0 Forward, 1.0/N Inverse
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> bp: BluesteinParams;
@group(0) @binding(1) var<storage, read> buf_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> buf_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<vec2<f32>>;

fn exact_cossin(ang: f32) -> vec2<f32> {
    let kf = round(ang * INV_HALF_PI);
    let t = (ang - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    let t2 = t * t;
    let c = fma(t2, fma(t2, fma(t2, fma(t2, 2.4801587e-5, -1.3888889e-3), 4.1666668e-2), -0.5), 1.0);
    let s = t * fma(t2, fma(t2, fma(t2, fma(t2, 2.7557319e-6, -1.9841270e-4), 8.3333338e-3), -0.16666667), 1.0);
    let q = u32(i32(kf) & 3);
    switch (q) {
        case 0u: { return vec2<f32>(c, s); }
        case 1u: { return vec2<f32>(-s, c); }
        case 2u: { return vec2<f32>(-c, -s); }
        default: { return vec2<f32>(s, -c); }
    }
}

// Exact modular reduction (k*k) mod (2*N) in u32 avoids f32 precision loss AND u32 overflow!
// The SDK caps N <= 2,097,152 (2*N <= 2^22). For km >= 65536, base-512 Horner reduction
// guarantees every intermediate ((rem << 9) + digit * km) <= 4,290,771,969 < 2^32.
fn chirp_angle(k: u32, n: u32, sign: f32) -> f32 {
    let two_n = 2u * n;
    let km = k % two_n;
    var k_sq_mod: u32;
    if (km < 65536u) {
        k_sq_mod = (km * km) % two_n;
    } else {
        let hi  = ((km >> 18u) * km) % two_n;
        let mid = ((hi << 9u) + ((km >> 9u) & 511u) * km) % two_n;
        k_sq_mod = ((mid << 9u) + (km & 511u) * km) % two_n;
    }
    return sign * PI * f32(k_sq_mod) / f32(n);
}

fn cmul_bl(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

// 1. Prepare zero-padded chirped input A[b, 0..M-1] from x[b, 0..N-1]
@compute @workgroup_size(256)
fn bluestein_prep_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = bp.batch * bp.m;
    let idx = gid.x;
    if (idx >= total) { return; }
    let b = idx / bp.m;
    let k = idx - b * bp.m;
    if (k < bp.n) {
        let w = exact_cossin(chirp_angle(k, bp.n, bp.dir));
        buf_out[idx] = cmul_bl(buf_a[b * bp.n + k], w);
    } else {
        buf_out[idx] = vec2<f32>(0.0, 0.0);
    }
}

// 2. Build 1D wrapped chirp kernel B[0..M-1] (single batch, shared across all batches!)
@compute @workgroup_size(256)
fn bluestein_prep_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= bp.m) { return; }
    if (k < bp.n) {
        buf_out[k] = exact_cossin(chirp_angle(k, bp.n, -bp.dir));
    } else if (k > bp.m - bp.n) {
        let d = bp.m - k;
        buf_out[k] = exact_cossin(chirp_angle(d, bp.n, -bp.dir));
    } else {
        buf_out[k] = vec2<f32>(0.0, 0.0);
    }
}

// 3. Pointwise spectrum multiply: out[b, k] = FA[b, k] * FB[k]
@compute @workgroup_size(256)
fn bluestein_cmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = bp.batch * bp.m;
    let idx = gid.x;
    if (idx >= total) { return; }
    let k = idx % bp.m;
    buf_out[idx] = cmul_bl(buf_a[idx], buf_b[k]);
}

// 4. Post-multiply & extract N output bins: out[b, k] = scale * conv[b, k] * chirp(k)
@compute @workgroup_size(256)
fn bluestein_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = bp.batch * bp.n;
    let idx = gid.x;
    if (idx >= total) { return; }
    let b = idx / bp.n;
    let k = idx - b * bp.n;
    let w = exact_cossin(chirp_angle(k, bp.n, bp.dir));
    buf_out[idx] = cmul_bl(buf_a[b * bp.m + k], w) * bp.scale;
}
