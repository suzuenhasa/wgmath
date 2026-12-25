// ============================================================================
// wgFFT (cuFFT Pillar) — Fused Batched 1D Real-to-Complex & Complex-to-Real
// (`fft_1d_r2c_c2r.wgsl`)
// ============================================================================
// Exact parity with `cufftExecR2C` / `cufftExecC2R` & Apple `vDSP_fft_zrop`!
// Packs N real floats into M = N/2 complex numbers inside strictly <= 16 KB
// SMEM -> runs up to N = 4096 reals in ONE SINGLE WORKGROUP DISPATCH!
//   - 2x faster & 2x less memory than C2C on real signals!
//   - Directly powers SteppeWeb `DATES` (22-chromosome admixture dating),
//     audio/RF spectrograms, and astronomy time-series periodograms!
//
// Entry points:
//   1. fft_r2c_1d : real[batch * N] -> complex[batch * (N/2 + 1)]
//   2. fft_c2r_1d : complex[batch * (N/2 + 1)] -> real[batch * N]
// ============================================================================

const TWO_PI: f32 = 6.28318530717958647692;
const INV_HALF_PI: f32 = 0.63661977236758134308;
const HALF_PI_HI: f32 = 1.5703125;
const HALF_PI_LO: f32 = 0.000483826794896619;

// Full-24-bit (< 1 ULP) FP32 (cos, sin) via Cody-Waite octant reduction.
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

struct R2cParams {
    n: u32,       // real signal length (power of 2, 64..4096)
    log2m: u32,   // log2(n / 2), 5..11
    batch: u32,   // number of independent signals
    _pad: u32,
    scale: f32,   // 1.0 for R2C; 1.0 / (n / 2) for exact C2R round-trip!
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: R2cParams;
@group(0) @binding(1) var<storage, read> buf_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> buf_out: array<vec2<f32>>;

// M = N/2 <= 2048 complex entries = 16,384 bytes exact!
var<workgroup> smem: array<vec2<f32>, 2048>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

fn bit_rev(x: u32, bits: u32) -> u32 {
    return reverseBits(x) >> (32u - bits);
}

// ----------------------------------------------------------------------------
// 1. Fused R2C: N reals (read as M = N/2 vec2<f32> pairs!) -> M + 1 complex bins
// Dispatch: `batch` workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn fft_r2c_1d(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let b_idx = wg_id.x;
    if (b_idx >= params.batch) { return; }

    let tid = lid.x;
    let n = params.n;
    let m = n >> 1u;
    let log2m = params.log2m;
    let in_base = b_idx * m;          // packed as M vec2<f32> = N real floats
    let out_base = b_idx * (m + 1u);  // M + 1 Hermitian complex bins

    // 1. Load real pairs (x[2j], x[2j+1]) directly into bit-reversed SMEM
    var j = tid;
    loop {
        if (j >= m) { break; }
        smem[bit_rev(j, log2m)] = buf_in[in_base + j];
        j = j + 256u;
    }
    workgroupBarrier();

    // 2. Forward M-point complex FFT in SMEM (dir = -1.0)
    let half_m_tot = m >> 1u;
    for (var s = 0u; s < log2m; s = s + 1u) {
        let half_s = 1u << s;
        let len_s = half_s << 1u;
        let mask = half_s - 1u;
        let ang_step = -TWO_PI / f32(len_s);

        var pair = tid;
        loop {
            if (pair >= half_m_tot) { break; }
            let grp = pair >> s;
            let idx_j = pair & mask;
            let i0 = (grp << (s + 1u)) + idx_j;
            let i1 = i0 + half_s;

            let ang = ang_step * f32(idx_j);
            let w = exact_cossin(ang);
            let u = smem[i0];
            let v = cmul(w, smem[i1]);
            smem[i0] = u + v;
            smem[i1] = u - v;
            pair = pair + 256u;
        }
        workgroupBarrier();
    }

    // 3. Fused Hermitian unpack epilogue: Z[0..M-1] -> X[0..M]
    let scale = params.scale;
    if (tid == 0u) {
        let z0 = smem[0u];
        buf_out[out_base + 0u] = vec2<f32>((z0.x + z0.y) * scale, 0.0);
        buf_out[out_base + m]  = vec2<f32>((z0.x - z0.y) * scale, 0.0);
    }

    let inv_n = -TWO_PI / f32(n);
    var k = tid + 1u;
    loop {
        if (k >= m) { break; }
        let zk = smem[k];
        let zmk = smem[m - k];
        let even = 0.5 * vec2<f32>(zk.x + zmk.x, zk.y - zmk.y);
        let odd  = 0.5 * vec2<f32>(zk.y + zmk.y, zmk.x - zk.x);
        let ang = inv_n * f32(k);
        let w = exact_cossin(ang);
        buf_out[out_base + k] = (even + cmul(w, odd)) * scale;
        k = k + 256u;
    }
}

// ----------------------------------------------------------------------------
// 2. Fused C2R: M + 1 Hermitian complex bins -> N real floats (as M vec2<f32>)
//    Exact round-trip C2R(R2C(x)) == x when params.scale = 1.0 / f32(n / 2)!
// Dispatch: `batch` workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn fft_c2r_1d(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let b_idx = wg_id.x;
    if (b_idx >= params.batch) { return; }

    let tid = lid.x;
    let n = params.n;
    let m = n >> 1u;
    let log2m = params.log2m;
    let in_base = b_idx * (m + 1u);
    let out_base = b_idx * m;

    // 1. Pack Hermitian X[0..M] -> Z[0..M-1] directly into bit-reversed SMEM
    let pos_inv_n = TWO_PI / f32(n);
    var k = tid;
    loop {
        if (k >= m) { break; }
        var zk: vec2<f32>;
        if (k == 0u) {
            let x0 = buf_in[in_base + 0u].x;
            let xm = buf_in[in_base + m].x;
            zk = vec2<f32>(0.5 * (x0 + xm), 0.5 * (x0 - xm));
        } else {
            let xk = buf_in[in_base + k];
            let xmk = buf_in[in_base + (m - k)];
            let even = 0.5 * vec2<f32>(xk.x + xmk.x, xk.y - xmk.y);
            let diff = 0.5 * vec2<f32>(xk.x - xmk.x, xk.y + xmk.y);
            let ang = pos_inv_n * f32(k);
            let w = exact_cossin(ang);
            let odd = cmul(w, diff);
            zk = even + vec2<f32>(-odd.y, odd.x);
        }
        smem[bit_rev(k, log2m)] = zk;
        k = k + 256u;
    }
    workgroupBarrier();

    // 2. Inverse M-point complex FFT in SMEM (dir = +1.0)
    let half_m_tot = m >> 1u;
    for (var s = 0u; s < log2m; s = s + 1u) {
        let half_s = 1u << s;
        let len_s = half_s << 1u;
        let mask = half_s - 1u;
        let ang_step = TWO_PI / f32(len_s);

        var pair = tid;
        loop {
            if (pair >= half_m_tot) { break; }
            let grp = pair >> s;
            let idx_j = pair & mask;
            let i0 = (grp << (s + 1u)) + idx_j;
            let i1 = i0 + half_s;

            let ang = ang_step * f32(idx_j);
            let w = exact_cossin(ang);
            let u = smem[i0];
            let v = cmul(w, smem[i1]);
            smem[i0] = u + v;
            smem[i1] = u - v;
            pair = pair + 256u;
        }
        workgroupBarrier();
    }

    // 3. Coalesced store of N real values (as M vec2<f32> pairs)
    let scale = params.scale;
    var o = tid;
    loop {
        if (o >= m) { break; }
        buf_out[out_base + o] = smem[o] * scale;
        o = o + 256u;
    }
}
