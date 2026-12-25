// ============================================================================
// Showcase H — Live 2D `wgFFT` Spectral Lab (`fft_spectral_lab.wgsl`)
// ============================================================================
// Generates 512x512 frequency/aperture fields directly on GPU to feed our
// real 2D `wgFFT` (`fft_1d_smem` + `transpose_c2c` + `fft_1d_smem`) at 60 FPS!
//
// Entry points:
//   1. gen_ocean_spectrum   : Tessendorf Phillips ocean wave spectrum h(k, t)
//                             -> 2D Inverse `wgFFT` = live animated ocean waves!
//   2. gen_optical_aperture : Telescope pupil masks (JWST Hex, Hubble Spider,
//                             Double Slit, EHT Sparse Array) -> 2D Forward `wgFFT`
//                             = exact live Fraunhofer diffraction PSF!
// ============================================================================

const TWO_PI: f32 = 6.28318530717958647692;

struct SpectralParams {
    N: u32,          // 512
    mode: u32,       // 0 = JWST Hex, 1 = Hubble, 2 = Double Slit, 3 = Sparse Array
    _pad0: u32,
    _pad1: u32,
    sim_time: f32,
    wind_speed: f32, // 8..35 m/s
    wind_dir: f32,   // radians
    amp: f32,        // wave amplitude / aperture scale
}

@group(0) @binding(0) var<uniform> params: SpectralParams;
@group(0) @binding(1) var<storage, read_write> field_out: array<vec2<f32>>; // N * N complex

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

fn u01(seed: u32) -> f32 {
    return (f32(hash_u32(seed) & 0x00ffffffu) + 0.5) * (1.0 / 16777216.0);
}

fn gauss2(ix: u32, iy: u32) -> vec2<f32> {
    let s0 = ix * 1973u + iy * 9277u + 26699u;
    let a = max(u01(s0), 1e-6);
    let b = u01(s0 ^ 0x517cc1b7u);
    let r = sqrt(-2.0 * log(a));
    return vec2<f32>(r * cos(TWO_PI * b), r * sin(TWO_PI * b));
}

fn phillips(kx: f32, ky: f32, V: f32, wx: f32, wy: f32, A: f32) -> f32 {
    let k2 = kx * kx + ky * ky;
    if (k2 < 1e-6) { return 0.0; }
    let g = 9.81;
    let L = (V * V) / g;
    let kL2 = k2 * L * L;
    let kdotw = (kx * wx + ky * wy) / sqrt(k2);
    let dir_term = kdotw * kdotw;
    let damp = exp(-k2 * 0.0018);
    return A * (exp(-1.0 / kL2) / (k2 * k2)) * dir_term * damp;
}

// ----------------------------------------------------------------------------
// 1. Live Tessendorf Ocean Spectrum h(k, t) on 512x512 grid (ready for 2D IFFT!)
// Dispatch: (ceil(N/16), ceil(N/16)), workgroup_size(16, 16)
// ----------------------------------------------------------------------------
@compute @workgroup_size(16, 16)
fn gen_ocean_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let N = params.N;
    if (gid.x >= N || gid.y >= N) { return; }

    let half = i32(N >> 1u);
    let nx = select(i32(gid.x), i32(gid.x) - i32(N), i32(gid.x) >= half);
    let ny = select(i32(gid.y), i32(gid.y) - i32(N), i32(gid.y) >= half);

    let L_domain = 180.0;
    let kx = TWO_PI * f32(nx) / L_domain;
    let ky = TWO_PI * f32(ny) / L_domain;
    let kmag = sqrt(kx * kx + ky * ky);
    let omega = sqrt(9.81 * kmag);

    let wx = cos(params.wind_dir);
    let wy = sin(params.wind_dir);
    let p_pos = sqrt(phillips(kx, ky, params.wind_speed, wx, wy, params.amp) * 0.5);
    let p_neg = sqrt(phillips(-kx, -ky, params.wind_speed, wx, wy, params.amp) * 0.5);

    let mx = (N - gid.x) % N;
    let my = (N - gid.y) % N;
    let h0_pos = gauss2(gid.x, gid.y) * p_pos;
    let h0_neg = gauss2(mx, my) * p_neg;
    let h0_neg_conj = vec2<f32>(h0_neg.x, -h0_neg.y);

    let wt = omega * params.sim_time;
    let c = cos(wt);
    let s = sin(wt);

    // h(k, t) = h0(k)*exp(i*wt) + conj(h0(-k))*exp(-i*wt)
    let e_pos = vec2<f32>(h0_pos.x * c - h0_pos.y * s, h0_pos.x * s + h0_pos.y * c);
    let e_neg = vec2<f32>(h0_neg_conj.x * c + h0_neg_conj.y * s, -h0_neg_conj.x * s + h0_neg_conj.y * c);

    field_out[gid.y * N + gid.x] = e_pos + e_neg;
}

// ----------------------------------------------------------------------------
// 2. Optical Telescope Aperture Masks on 512x512 (ready for 2D Forward FFT!)
// Dispatch: (ceil(N/16), ceil(N/16)), workgroup_size(16, 16)
// ----------------------------------------------------------------------------
fn sd_hex(p: vec2<f32>, r: f32) -> f32 {
    let q = abs(p);
    return max(q.x * 0.8660254 + q.y * 0.5, q.y) - r;
}

@compute @workgroup_size(16, 16)
fn gen_optical_aperture(@builtin(global_invocation_id) gid: vec3<u32>) {
    let N = params.N;
    if (gid.x >= N || gid.y >= N) { return; }

    let x = (f32(gid.x) / f32(N) - 0.5) * 2.0;
    let y = (f32(gid.y) / f32(N) - 0.5) * 2.0;
    let ca = cos(params.sim_time * 0.35);
    let sa = sin(params.sim_time * 0.35);
    let p = vec2<f32>(x * ca - y * sa, x * sa + y * ca) / max(params.amp, 0.2);

    var mask = 0.0;
    let m = params.mode;
    if (m == 0u) {
        // JWST 6-fold hexagonal mirror + 3-strut secondary support!
        let outer = sd_hex(p, 0.24);
        let inner = sd_hex(p, 0.055);
        if (outer < 0.0 && inner > 0.0) {
            mask = 1.0;
            // 3 secondary mirror struts (top vertical + 2 bottom 120-deg arms)
            if (p.y > 0.0 && abs(p.x) < 0.008) { mask = 0.0; }
            let d1 = abs(p.x * 0.5 + p.y * 0.8660254);
            let d2 = abs(-p.x * 0.5 + p.y * 0.8660254);
            if (p.y < 0.02 && (d1 < 0.008 || d2 < 0.008)) { mask = 0.0; }
        }
    } else if (m == 1u) {
        // Hubble circular mirror + 4-vane spider
        let r = length(p);
        if (r < 0.24 && r > 0.07) {
            mask = 1.0;
            if (abs(p.x) < 0.009 || abs(p.y) < 0.009) { mask = 0.0; }
        }
    } else if (m == 2u) {
        // Young's Double-Slit + fine grating modulation
        if (abs(p.y) < 0.26 && (abs(p.x - 0.09) < 0.024 || abs(p.x + 0.09) < 0.024)) {
            mask = 1.0;
        }
    } else {
        // Event Horizon Telescope / VLTI 7-dish sparse interferometric array!
        for (var i = 0u; i < 7u; i = i + 1u) {
            let a = TWO_PI * f32(i) / 7.0 + 0.2 * f32(i % 2u);
            let rad = select(0.20, 0.12, (i & 1u) == 0u);
            let c = vec2<f32>(cos(a) * rad, sin(a) * rad);
            if (length(p - c) < 0.032) { mask = 1.0; }
        }
    }

    field_out[gid.y * N + gid.x] = vec2<f32>(mask, 0.0);
}
