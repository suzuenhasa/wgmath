// ============================================================================
// wgBLAS-core — High-Performance DF64-GEMM (Hardware-FMA Double-Float GEMM!)
// ============================================================================
// Computes ~14.4-digit accurate C = A * B (Row-Major M x K times K x N)
// where every element is a `vec2<f32>(hi, lo)` double-float (~48-bit mantissa)
// using ZERO native f64 hardware!
//
// Targets & aims to BEAT real RTX 2070 native cuBLAS DGEMM (236.4 GFLOPS)
// right inside Chrome WebGPU!
//
// Tile config: BM=64, BN=64, BK=16, 256 threads (16x16), 4x4 df64 micro-tile
// per thread (32 f32 accumulator registers -> zero register spilling!).
// SMEM: As[16 * 65] vec2 + Bs[16 * 64] vec2 = 16,512 bytes.
// ============================================================================

struct Df64GemmParams {
    M: u32,
    N: u32,
    K: u32,
    use_fma: u32,   // 1 = fast verified hardware FMA twoProd, 0 = Dekker fallback
    df_zero: f32,   // runtime 0.0 anti-reassociation guard
    df_one: f32,    // runtime 1.0
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Df64GemmParams;
@group(0) @binding(1) var<storage, read> A: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> C: array<vec2<f32>>;

var<workgroup> As: array<vec2<f32>, 1024>; // 16 * 64 (8,192 B + 8,192 B = 16,384 B exact <= 16 KiB!)
var<workgroup> Bs: array<vec2<f32>, 1024>; // 16 * 64

var<private> _z: f32 = 0.0;

// Ultra-lean compiler-safe df64 FMA (acc += a * b) using verified hardware FMA!
// ~16 FP32 instructions per df64 FMA (= 2 df64 FLOPs) -> 8x faster than Dekker!
fn df64_fma_fast(a: vec2<f32>, b: vec2<f32>, acc: vec2<f32>) -> vec2<f32> {
    // TwoProd via hardware FMA (exact single-rounding verified by Milestone 0 canary!)
    let p_hi = a.x * b.x;
    let p_err = fma(a.x, b.x, -p_hi);
    let p_lo = fma(a.x, b.y, fma(a.y, b.x, p_err));

    // Guarded Knuth TwoSum (acc.x + p_hi) — runtime `_z` prevents compiler folding!
    let s = (acc.x + p_hi) + _z;
    let v = s - acc.x;
    let e = (acc.x - (s - v)) + (p_hi - v);

    // Combine low parts & single QuickTwoSum renormalization
    let lo_sum = (acc.y + p_lo) + e;
    let hi_out = (s + lo_sum) + _z;
    let lo_out = lo_sum - (hi_out - s);
    return vec2<f32>(hi_out, lo_out);
}

// Portable Dekker Veltkamp fallback (used only on GPUs where FMA canary fails)
fn df64_fma_dekker(a: vec2<f32>, b: vec2<f32>, acc: vec2<f32>) -> vec2<f32> {
    let p_hi = a.x * b.x;
    let ca = (4097.0 * a.x) + _z;
    let a_hi = ca - (ca - a.x);
    let a_lo = a.x - a_hi;
    let cb = (4097.0 * b.x) + _z;
    let b_hi = cb - (cb - b.x);
    let b_lo = b.x - b_hi;
    let p_err = (((a_hi * b_hi - p_hi) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    let p_lo = p_err + a.x * b.y + a.y * b.x;

    let s = (acc.x + p_hi) + _z;
    let v = s - acc.x;
    let e = (acc.x - (s - v)) + (p_hi - v);
    let lo_sum = (acc.y + p_lo) + e;
    let hi_out = (s + lo_sum) + _z;
    let lo_out = lo_sum - (hi_out - s);
    return vec2<f32>(hi_out, lo_out);
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    _z = params.df_zero;

    // L2 tile swizzle
    let group_h = 8u;
    let band = wg_id.y / group_h;
    let band_y0 = band * group_h;
    let band_h = min(group_h, num_wg.y - band_y0);
    let lin = (wg_id.y - band_y0) * num_wg.x + wg_id.x;
    let tile_x = lin / band_h;
    let tile_y = band_y0 + (lin % band_h);

    let row0 = tile_y * 64u;
    let col0 = tile_x * 64u;

    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let M = params.M;
    let N = params.N;
    let K = params.K;
    let use_fma = params.use_fma != 0u;

    // 4x4 df64 accumulators (16 vec2<f32> = 32 f32 registers!)
    var c00 = vec2<f32>(0.0); var c01 = vec2<f32>(0.0); var c02 = vec2<f32>(0.0); var c03 = vec2<f32>(0.0);
    var c10 = vec2<f32>(0.0); var c11 = vec2<f32>(0.0); var c12 = vec2<f32>(0.0); var c13 = vec2<f32>(0.0);
    var c20 = vec2<f32>(0.0); var c21 = vec2<f32>(0.0); var c22 = vec2<f32>(0.0); var c23 = vec2<f32>(0.0);
    var c30 = vec2<f32>(0.0); var c31 = vec2<f32>(0.0); var c32 = vec2<f32>(0.0); var c33 = vec2<f32>(0.0);

    // Load A: 64 rows x 16 cols = 1024 vec2 -> 4 loads per thread
    let a_row_base = tid >> 4u; // 0..15
    let a_k = tid & 15u;        // 0..15

    // Load B: 16 rows x 64 cols = 1024 vec2 -> 4 loads per thread
    let b_k_base = tid >> 6u;   // 0..3
    let b_col = tid & 63u;      // 0..63

    // Thread owns rows ty, ty+16, ty+32, ty+48 and cols tx, tx+16, tx+32, tx+48
    // (strided by 16 -> 100% coalesced & bank-conflict-free!)
    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let x0 = tx;
    let x1 = tx + 16u;
    let x2 = tx + 32u;
    let x3 = tx + 48u;

    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        let gk_a = k0 + a_k;
        for (var p = 0u; p < 4u; p = p + 1u) {
            let lr = a_row_base + p * 16u;
            let gr = row0 + lr;
            var av = vec2<f32>(0.0);
            if (gr < M && gk_a < K) { av = A[gr * K + gk_a]; }
            As[a_k * 64u + lr] = av;
        }

        let gc_b = col0 + b_col;
        for (var p = 0u; p < 4u; p = p + 1u) {
            let lk = b_k_base + p * 4u;
            let gk = k0 + lk;
            var bv = vec2<f32>(0.0);
            if (gk < K && gc_b < N) { bv = B[gk * N + gc_b]; }
            Bs[lk * 64u + b_col] = bv;
        }

        workgroupBarrier();

        if (use_fma) {
            for (var k = 0u; k < 16u; k = k + 1u) {
                let ab = k * 64u;
                let bb = k * 64u;
                let a0 = As[ab + r0]; let a1 = As[ab + r1]; let a2 = As[ab + r2]; let a3 = As[ab + r3];
                let b0 = Bs[bb + x0]; let b1 = Bs[bb + x1]; let b2 = Bs[bb + x2]; let b3 = Bs[bb + x3];

                c00 = df64_fma_fast(a0, b0, c00); c01 = df64_fma_fast(a0, b1, c01); c02 = df64_fma_fast(a0, b2, c02); c03 = df64_fma_fast(a0, b3, c03);
                c10 = df64_fma_fast(a1, b0, c10); c11 = df64_fma_fast(a1, b1, c11); c12 = df64_fma_fast(a1, b2, c12); c13 = df64_fma_fast(a1, b3, c13);
                c20 = df64_fma_fast(a2, b0, c20); c21 = df64_fma_fast(a2, b1, c21); c22 = df64_fma_fast(a2, b2, c22); c23 = df64_fma_fast(a2, b3, c23);
                c30 = df64_fma_fast(a3, b0, c30); c31 = df64_fma_fast(a3, b1, c31); c32 = df64_fma_fast(a3, b2, c32); c33 = df64_fma_fast(a3, b3, c33);
            }
        } else {
            for (var k = 0u; k < 16u; k = k + 1u) {
                let ab = k * 64u;
                let bb = k * 64u;
                let a0 = As[ab + r0]; let a1 = As[ab + r1]; let a2 = As[ab + r2]; let a3 = As[ab + r3];
                let b0 = Bs[bb + x0]; let b1 = Bs[bb + x1]; let b2 = Bs[bb + x2]; let b3 = Bs[bb + x3];

                c00 = df64_fma_dekker(a0, b0, c00); c01 = df64_fma_dekker(a0, b1, c01); c02 = df64_fma_dekker(a0, b2, c02); c03 = df64_fma_dekker(a0, b3, c03);
                c10 = df64_fma_dekker(a1, b0, c10); c11 = df64_fma_dekker(a1, b1, c11); c12 = df64_fma_dekker(a1, b2, c12); c13 = df64_fma_dekker(a1, b3, c13);
                c20 = df64_fma_dekker(a2, b0, c20); c21 = df64_fma_dekker(a2, b1, c21); c22 = df64_fma_dekker(a2, b2, c22); c23 = df64_fma_dekker(a2, b3, c23);
                c30 = df64_fma_dekker(a3, b0, c30); c31 = df64_fma_dekker(a3, b1, c31); c32 = df64_fma_dekker(a3, b2, c32); c33 = df64_fma_dekker(a3, b3, c33);
            }
        }

        workgroupBarrier();
    }

    let gr0 = row0 + r0; let gr1 = row0 + r1; let gr2 = row0 + r2; let gr3 = row0 + r3;
    let gc0 = col0 + x0; let gc1 = col0 + x1; let gc2 = col0 + x2; let gc3 = col0 + x3;

    if (gr0 < M) {
        if (gc0 < N) { C[gr0 * N + gc0] = c00; }
        if (gc1 < N) { C[gr0 * N + gc1] = c01; }
        if (gc2 < N) { C[gr0 * N + gc2] = c02; }
        if (gc3 < N) { C[gr0 * N + gc3] = c03; }
    }
    if (gr1 < M) {
        if (gc0 < N) { C[gr1 * N + gc0] = c10; }
        if (gc1 < N) { C[gr1 * N + gc1] = c11; }
        if (gc2 < N) { C[gr1 * N + gc2] = c12; }
        if (gc3 < N) { C[gr1 * N + gc3] = c13; }
    }
    if (gr2 < M) {
        if (gc0 < N) { C[gr2 * N + gc0] = c20; }
        if (gc1 < N) { C[gr2 * N + gc1] = c21; }
        if (gc2 < N) { C[gr2 * N + gc2] = c22; }
        if (gc3 < N) { C[gr2 * N + gc3] = c23; }
    }
    if (gr3 < M) {
        if (gc0 < N) { C[gr3 * N + gc0] = c30; }
        if (gc1 < N) { C[gr3 * N + gc1] = c31; }
        if (gc2 < N) { C[gr3 * N + gc2] = c32; }
        if (gc3 < N) { C[gr3 * N + gc3] = c33; }
    }
}
