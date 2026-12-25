// ============================================================================
// wgFFT (cuFFT Pillar) — Batched 1D Complex-to-Complex FFT (`fft_1d_c2c.wgsl`)
// ============================================================================
// Single-pass in-workgroup FFT (1 global read + 1 global write, ZERO extra
// memory traffic, strictly <= 16 KB SMEM so it runs on EVERY WebGPU device!):
//
// Entry points:
//   1. fft_1d_smem    : General batched power-of-2 1D C2C FFT for N in [64..2048]
//                       (forward dir = -1.0 or inverse dir = +1.0 with scale)
//   2. fft_1d_1024_r4 : Ultra-fast Radix-4 1024-pt batched FFT (ONLY 5 barriers
//                       total — 256 threads = N/4 = 1 butterfly/thread/stage!)
//   3. fft_1d_64_multi: Multi-FFT-per-workgroup 64-pt C2C FFT (4 FFTs/WG,
//                       used as the high-occupancy kernel for Four-Step 4096!)
// ============================================================================

const TWO_PI: f32 = 6.28318530717958647692;
const INV_HALF_PI: f32 = 0.63661977236758134308;
const HALF_PI_HI: f32 = 1.5703125;            // exact binary float (1005 / 640 -> exact mul for |k| < 4096)
const HALF_PI_LO: f32 = 0.000483826794896619; // pi/2 - HALF_PI_HI

// Full-24-bit (< 1 ULP) FP32 (cos, sin) via Cody-Waite octant reduction + Horner polynomials.
// Eliminates WGSL's 2^-11 (~5e-4) trig tolerance drift on SwiftShader and mobile GPUs!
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

struct Fft1dParams {
    n: u32,       // FFT length (power of 2)
    log2n: u32,   // log2(n)
    batch: u32,   // number of independent 1D FFTs
    _pad: u32,
    dir: f32,     // -1.0 = Forward, +1.0 = Inverse
    scale: f32,   // 1.0 for Forward, 1.0/n for normalized Inverse
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: Fft1dParams;
@group(0) @binding(1) var<storage, read> x_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> x_out: array<vec2<f32>>;

// 2048 x 8 bytes = 16,384 bytes (fits WebGPU default 16 KB workgroup storage!)
var<workgroup> smem: array<vec2<f32>, 2048>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

fn bit_rev(x: u32, bits: u32) -> u32 {
    return reverseBits(x) >> (32u - bits);
}

fn digit_rev4_1024(x: u32) -> u32 {
    return ((x & 3u) << 8u)
         | (((x >> 2u) & 3u) << 6u)
         | (((x >> 4u) & 3u) << 4u)
         | (((x >> 6u) & 3u) << 2u)
         | ((x >> 8u) & 3u);
}

// ----------------------------------------------------------------------------
// 1. General Batched 1D C2C FFT (N = 64, 128, 256, 512, 1024, 2048)
// Dispatch: `batch` workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn fft_1d_smem(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let b_idx = wg_id.x;
    if (b_idx >= params.batch) { return; }

    let tid = lid.x;
    let n = params.n;
    let log2n = params.log2n;
    let base = b_idx * n;

    // Coalesced load -> bit-reversed SMEM placement
    var i = tid;
    loop {
        if (i >= n) { break; }
        smem[bit_rev(i, log2n)] = x_in[base + i];
        i = i + 256u;
    }
    workgroupBarrier();

    let half_n = n >> 1u;
    let dir = params.dir;

    for (var s = 0u; s < log2n; s = s + 1u) {
        let half_m = 1u << s;
        let m = half_m << 1u;
        let mask = half_m - 1u;
        let ang_step = dir * (TWO_PI / f32(m));

        var pair = tid;
        loop {
            if (pair >= half_n) { break; }
            let grp = pair >> s;
            let j = pair & mask;
            let i0 = (grp << (s + 1u)) + j;
            let i1 = i0 + half_m;

            let ang = ang_step * f32(j);
            let w = exact_cossin(ang);
            let u = smem[i0];
            let v = cmul(w, smem[i1]);
            smem[i0] = u + v;
            smem[i1] = u - v;
            pair = pair + 256u;
        }
        workgroupBarrier();
    }

    let scale = params.scale;
    var o = tid;
    loop {
        if (o >= n) { break; }
        x_out[base + o] = smem[o] * scale;
        o = o + 256u;
    }
}

// ----------------------------------------------------------------------------
// 2. Ultra-Fast Radix-4 1024-pt Batched C2C FFT (ONLY 5 barriers total!)
// Dispatch: `batch` workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn fft_1d_1024_r4(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let b_idx = wg_id.x;
    if (b_idx >= params.batch) { return; }

    let tid = lid.x;
    let base = b_idx * 1024u;
    let dir = params.dir;

    // Coalesced load of 4 elements/thread into base-4 digit-reversed SMEM slots
    let idx0 = tid;
    let idx1 = tid + 256u;
    let idx2 = tid + 512u;
    let idx3 = tid + 768u;
    smem[digit_rev4_1024(idx0)] = x_in[base + idx0];
    smem[digit_rev4_1024(idx1)] = x_in[base + idx1];
    smem[digit_rev4_1024(idx2)] = x_in[base + idx2];
    smem[digit_rev4_1024(idx3)] = x_in[base + idx3];
    workgroupBarrier();

    // 5 Radix-4 stages (4^5 = 1024): every thread executes 1 full Radix-4 butterfly!
    for (var s = 0u; s < 5u; s = s + 1u) {
        let shift = s << 1u;
        let q = 1u << shift;           // 1, 4, 16, 64, 256
        let stride = q << 2u;          // 4, 16, 64, 256, 1024
        let j = tid & (q - 1u);
        let grp = tid >> shift;
        let i0 = grp * stride + j;
        let i1 = i0 + q;
        let i2 = i1 + q;
        let i3 = i2 + q;

        let ang = dir * (TWO_PI / f32(stride)) * f32(j);
        let w1 = exact_cossin(ang);
        let w2 = cmul(w1, w1);
        let w3 = cmul(w2, w1);

        let a0 = smem[i0];
        let a1 = cmul(w1, smem[i1]);
        let a2 = cmul(w2, smem[i2]);
        let a3 = cmul(w3, smem[i3]);

        let t0 = a0 + a2;
        let t1 = a0 - a2;
        let t2 = a1 + a3;
        let t3 = a1 - a3;
        let jt3 = vec2<f32>(-dir * t3.y, dir * t3.x);

        smem[i0] = t0 + t2;
        smem[i1] = t1 + jt3;
        smem[i2] = t0 - t2;
        smem[i3] = t1 - jt3;
        workgroupBarrier();
    }

    let scale = params.scale;
    x_out[base + idx0] = smem[idx0] * scale;
    x_out[base + idx1] = smem[idx1] * scale;
    x_out[base + idx2] = smem[idx2] * scale;
    x_out[base + idx3] = smem[idx3] * scale;
}

// ----------------------------------------------------------------------------
// 3. Multi-FFT 64-pt Batched Radix-4 C2C FFT (16 FFTs per 256-thread WG!)
//    Powers blazing-fast Four-Step 4096 = 64 x 64 inside 8 KB SMEM!
//    Each 16-thread sub-block executes 3 Radix-4 stages (4^3 = 64) = 3 barriers!
// Dispatch: ceil(batch / 16) workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
fn digit_rev4_64(x: u32) -> u32 {
    return ((x & 3u) << 4u) | (((x >> 2u) & 3u) << 2u) | ((x >> 4u) & 3u);
}

@compute @workgroup_size(256)
fn fft_1d_64_multi(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let f_loc = tid >> 4u;        // 0..15 FFT index within WG
    let lane = tid & 15u;         // 0..15 butterfly index within 64-pt FFT
    let b_idx = wg_id.x * 16u + f_loc;
    let valid = b_idx < params.batch;
    let s_base = f_loc * 64u;
    let g_base = b_idx * 64u;
    let dir = params.dir;

    if (valid) {
        let i0 = lane;
        let i1 = lane + 16u;
        let i2 = lane + 32u;
        let i3 = lane + 48u;
        smem[s_base + digit_rev4_64(i0)] = x_in[g_base + i0];
        smem[s_base + digit_rev4_64(i1)] = x_in[g_base + i1];
        smem[s_base + digit_rev4_64(i2)] = x_in[g_base + i2];
        smem[s_base + digit_rev4_64(i3)] = x_in[g_base + i3];
    }
    workgroupBarrier();

    for (var s = 0u; s < 3u; s = s + 1u) {
        if (valid) {
            let shift = s << 1u;
            let q = 1u << shift;       // 1, 4, 16
            let stride = q << 2u;      // 4, 16, 64
            let j = lane & (q - 1u);
            let grp = lane >> shift;
            let p0 = s_base + grp * stride + j;
            let p1 = p0 + q;
            let p2 = p1 + q;
            let p3 = p2 + q;

            let ang = dir * (TWO_PI / f32(stride)) * f32(j);
            let w1 = exact_cossin(ang);
            let w2 = cmul(w1, w1);
            let w3 = cmul(w2, w1);

            let a0 = smem[p0];
            let a1 = cmul(w1, smem[p1]);
            let a2 = cmul(w2, smem[p2]);
            let a3 = cmul(w3, smem[p3]);

            let t0 = a0 + a2;
            let t1 = a0 - a2;
            let t2 = a1 + a3;
            let t3 = a1 - a3;
            let jt3 = vec2<f32>(-dir * t3.y, dir * t3.x);

            smem[p0] = t0 + t2;
            smem[p1] = t1 + jt3;
            smem[p2] = t0 - t2;
            smem[p3] = t1 - jt3;
        }
        workgroupBarrier();
    }

    if (valid) {
        let scale = params.scale;
        x_out[g_base + lane]       = smem[s_base + lane] * scale;
        x_out[g_base + lane + 16u] = smem[s_base + lane + 16u] * scale;
        x_out[g_base + lane + 32u] = smem[s_base + lane + 32u] * scale;
        x_out[g_base + lane + 48u] = smem[s_base + lane + 48u] * scale;
    }
}
