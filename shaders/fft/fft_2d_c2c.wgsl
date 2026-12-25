// ============================================================================
// wgFFT (cuFFT Pillar) — 2D Complex Transpose & Four-Step Twiddle (`fft_2d_c2c.wgsl`)
// ============================================================================
// Bank-conflict-free 32x33 SMEM complex transpose supporting BOTH:
//   1. `transpose_c2c`         : High-bandwidth 2D FFT row<->col transpose (batched!)
//   2. `transpose_twiddle_c2c` : Fused Four-Step Large-N FFT twiddle multiply +
//                                transpose (`N = H * W`, e.g. 4096 = 64 x 64,
//                                65536 = 256 x 256, 1M = 1024 x 1024!) with
//                                ZERO extra global memory pass!
// ============================================================================

const TWO_PI: f32 = 6.28318530717958647692;
const INV_HALF_PI: f32 = 0.63661977236758134308;
const HALF_PI_HI: f32 = 1.5703125;
const HALF_PI_LO: f32 = 0.000483826794896619;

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

struct TransposeParams {
    H: u32,       // input rows
    W: u32,       // input cols
    batch: u32,   // number of H x W matrices
    _pad: u32,
    dir: f32,     // -1.0 Forward / +1.0 Inverse (for Four-Step twiddle!)
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: TransposeParams;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;

// 32 x 33 x 8 bytes = 8,448 bytes -> ZERO 32-way bank conflicts!
var<workgroup> tile: array<vec2<f32>, 1056>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

// Dispatch: (ceil(W / 32), ceil(H / 32), batch), workgroup_size(32, 8)
@compute @workgroup_size(32, 8)
fn transpose_c2c(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let H = params.H;
    let W = params.W;
    let b = wg_id.z;
    if (b >= params.batch) { return; }
    let base = b * H * W;

    let in_x = wg_id.x * 32u + tx;
    let in_y0 = wg_id.y * 32u + ty;

    for (var k = 0u; k < 32u; k = k + 8u) {
        let y = in_y0 + k;
        if (in_x < W && y < H) {
            tile[(ty + k) * 33u + tx] = src[base + y * W + in_x];
        }
    }
    workgroupBarrier();

    let out_x = wg_id.y * 32u + tx; // transposed col (original row)
    let out_y0 = wg_id.x * 32u + ty; // transposed row (original col)
    for (var k = 0u; k < 32u; k = k + 8u) {
        let y = out_y0 + k;
        if (out_x < H && y < W) {
            dst[base + y * H + out_x] = tile[tx * 33u + (ty + k)];
        }
    }
}

// Fused Four-Step Twiddle Multiply + Transpose:
// Multiplies src[r, c] by exp(dir * 2*pi*i * (r * c) / (H * W)) and writes dst[c, r]!
// Dispatch: (ceil(W / 32), ceil(H / 32), batch), workgroup_size(32, 8)
@compute @workgroup_size(32, 8)
fn transpose_twiddle_c2c(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let H = params.H;
    let W = params.W;
    let b = wg_id.z;
    if (b >= params.batch) { return; }
    let base = b * H * W;
    let inv_N = params.dir * TWO_PI / f32(H * W);

    let in_x = wg_id.x * 32u + tx;
    let in_y0 = wg_id.y * 32u + ty;

    for (var k = 0u; k < 32u; k = k + 8u) {
        let y = in_y0 + k;
        if (in_x < W && y < H) {
            let v = src[base + y * W + in_x];
            let ang = inv_N * f32(y * in_x);
            let tw = exact_cossin(ang);
            tile[(ty + k) * 33u + tx] = cmul(v, tw);
        }
    }
    workgroupBarrier();

    let out_x = wg_id.y * 32u + tx;
    let out_y0 = wg_id.x * 32u + ty;
    for (var k = 0u; k < 32u; k = k + 8u) {
        let y = out_y0 + k;
        if (out_x < H && y < W) {
            dst[base + y * H + out_x] = tile[tx * 33u + (ty + k)];
        }
    }
}
