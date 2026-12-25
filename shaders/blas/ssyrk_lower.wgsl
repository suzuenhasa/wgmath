// ============================================================================
// wgBLAS-core — High-Performance SSYRK Lower (C = alpha * A * A^T + beta * C)
// ============================================================================
// Updates ONLY the lower triangle (row >= col) of symmetric N x N matrix C
// using A (N x K, row-major). Cuts trailing Cholesky FLOPs in HALF!
// Launches exact packed lower-triangular workgroup grid (T*(T+1)/2 blocks)
// via closed-form triangular index decoding — ZERO wasted upper-triangle WGs!
// ============================================================================

struct SyrkParams {
    N: u32,
    K: u32,
    ldA: u32,
    ldC: u32,
    offA: u32,
    offC: u32,
    alpha: f32,
    beta: f32,
}

@group(0) @binding(0) var<uniform> params: SyrkParams;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

var<workgroup> As: array<f32, 2048>; // 16 * 128 (8,192 B + 8,192 B = 16,384 B exact <= 16 KiB!)
var<workgroup> Bs: array<f32, 2048>; // 16 * 128

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    // Decode linear lower-triangular tile index k_tri -> (tile_y, tile_x) with tile_y >= tile_x
    let k_tri = wg_id.x;
    var tile_y = u32(floor((sqrt(8.0 * f32(k_tri) + 1.0) - 1.0) * 0.5));
    // Exact integer adjustment to guard against float rounding for large k_tri
    while ((tile_y + 1u) * (tile_y + 2u) / 2u <= k_tri) {
        tile_y = tile_y + 1u;
    }
    while (tile_y * (tile_y + 1u) / 2u > k_tri) {
        tile_y = tile_y - 1u;
    }
    let tile_x = k_tri - (tile_y * (tile_y + 1u) / 2u);

    let row0 = tile_y * 128u;
    let col0 = tile_x * 128u;

    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let N = params.N;
    let K = params.K;
    let K4 = K >> 2u;
    let ldA4 = params.ldA >> 2u;
    let offA4 = params.offA >> 2u;
    let ldC = params.ldC;
    let offC = params.offC;

    var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);
    var c40 = vec4<f32>(0.0); var c41 = vec4<f32>(0.0);
    var c50 = vec4<f32>(0.0); var c51 = vec4<f32>(0.0);
    var c60 = vec4<f32>(0.0); var c61 = vec4<f32>(0.0);
    var c70 = vec4<f32>(0.0); var c71 = vec4<f32>(0.0);

    let l_row_lo = tid >> 2u;
    let l_row_hi = l_row_lo + 64u;
    let l_k4 = tid & 3u;
    let l_k = l_k4 << 2u;

    let g_a_row0 = row0 + l_row_lo;
    let g_a_row1 = row0 + l_row_hi;
    let g_b_row0 = col0 + l_row_lo;
    let g_b_row1 = col0 + l_row_hi;
    let is_diag = (tile_x == tile_y);

    let r_lo = ty * 4u;
    let r_hi = r_lo + 64u;
    let c_lo = tx * 4u;
    let c_hi = c_lo + 64u;

    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        let g_k4 = (k0 >> 2u) + l_k4;

        var av0 = vec4<f32>(0.0);
        if (g_a_row0 < N && g_k4 < K4) { av0 = A[offA4 + g_a_row0 * ldA4 + g_k4]; }
        var av1 = vec4<f32>(0.0);
        if (g_a_row1 < N && g_k4 < K4) { av1 = A[offA4 + g_a_row1 * ldA4 + g_k4]; }

        As[(l_k + 0u) * 128u + l_row_lo] = av0.x;
        As[(l_k + 1u) * 128u + l_row_lo] = av0.y;
        As[(l_k + 2u) * 128u + l_row_lo] = av0.z;
        As[(l_k + 3u) * 128u + l_row_lo] = av0.w;
        As[(l_k + 0u) * 128u + l_row_hi] = av1.x;
        As[(l_k + 1u) * 128u + l_row_hi] = av1.y;
        As[(l_k + 2u) * 128u + l_row_hi] = av1.z;
        As[(l_k + 3u) * 128u + l_row_hi] = av1.w;

        if (is_diag) {
            Bs[(l_k + 0u) * 128u + l_row_lo] = av0.x;
            Bs[(l_k + 1u) * 128u + l_row_lo] = av0.y;
            Bs[(l_k + 2u) * 128u + l_row_lo] = av0.z;
            Bs[(l_k + 3u) * 128u + l_row_lo] = av0.w;
            Bs[(l_k + 0u) * 128u + l_row_hi] = av1.x;
            Bs[(l_k + 1u) * 128u + l_row_hi] = av1.y;
            Bs[(l_k + 2u) * 128u + l_row_hi] = av1.z;
            Bs[(l_k + 3u) * 128u + l_row_hi] = av1.w;
        } else {
            var bv0 = vec4<f32>(0.0);
            if (g_b_row0 < N && g_k4 < K4) { bv0 = A[offA4 + g_b_row0 * ldA4 + g_k4]; }
            var bv1 = vec4<f32>(0.0);
            if (g_b_row1 < N && g_k4 < K4) { bv1 = A[offA4 + g_b_row1 * ldA4 + g_k4]; }
            Bs[(l_k + 0u) * 128u + l_row_lo] = bv0.x;
            Bs[(l_k + 1u) * 128u + l_row_lo] = bv0.y;
            Bs[(l_k + 2u) * 128u + l_row_lo] = bv0.z;
            Bs[(l_k + 3u) * 128u + l_row_lo] = bv0.w;
            Bs[(l_k + 0u) * 128u + l_row_hi] = bv1.x;
            Bs[(l_k + 1u) * 128u + l_row_hi] = bv1.y;
            Bs[(l_k + 2u) * 128u + l_row_hi] = bv1.z;
            Bs[(l_k + 3u) * 128u + l_row_hi] = bv1.w;
        }

        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            let base = k * 128u;
            let b0 = vec4<f32>(Bs[base + c_lo + 0u], Bs[base + c_lo + 1u], Bs[base + c_lo + 2u], Bs[base + c_lo + 3u]);
            let b1 = vec4<f32>(Bs[base + c_hi + 0u], Bs[base + c_hi + 1u], Bs[base + c_hi + 2u], Bs[base + c_hi + 3u]);

            let a0 = vec4<f32>(As[base + r_lo + 0u]);
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
            let a1 = vec4<f32>(As[base + r_lo + 1u]);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
            let a2 = vec4<f32>(As[base + r_lo + 2u]);
            c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21);
            let a3 = vec4<f32>(As[base + r_lo + 3u]);
            c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31);

            let a4 = vec4<f32>(As[base + r_hi + 0u]);
            c40 = fma(a4, b0, c40); c41 = fma(a4, b1, c41);
            let a5 = vec4<f32>(As[base + r_hi + 1u]);
            c50 = fma(a5, b0, c50); c51 = fma(a5, b1, c51);
            let a6 = vec4<f32>(As[base + r_hi + 2u]);
            c60 = fma(a6, b0, c60); c61 = fma(a6, b1, c61);
            let a7 = vec4<f32>(As[base + r_hi + 3u]);
            c70 = fma(a7, b0, c70); c71 = fma(a7, b1, c71);
        }

        workgroupBarrier();
    }

    let alpha = params.alpha;
    let beta = params.beta;
    let gc0 = col0 + c_lo;
    let gc1 = col0 + c_hi;

    var rows = array<u32, 8>(
        row0 + r_lo + 0u, row0 + r_lo + 1u, row0 + r_lo + 2u, row0 + r_lo + 3u,
        row0 + r_hi + 0u, row0 + r_hi + 1u, row0 + r_hi + 2u, row0 + r_hi + 3u,
    );
    var v_lo = array<vec4<f32>, 8>(c00, c10, c20, c30, c40, c50, c60, c70);
    var v_hi = array<vec4<f32>, 8>(c01, c11, c21, c31, c41, c51, c61, c71);

    for (var i = 0u; i < 8u; i = i + 1u) {
        let r = rows[i];
        if (r >= N) { continue; }
        let row_off = offC + r * ldC;

        let vl = v_lo[i];
        var a_lo = array<f32, 4>(vl.x, vl.y, vl.z, vl.w);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = gc0 + j;
            if (c <= r && c < N) {
                let idx = row_off + c;
                C[idx] = select(fma(alpha, a_lo[j], beta * C[idx]), alpha * a_lo[j], beta == 0.0);
            }
        }

        let vh = v_hi[i];
        var a_hi = array<f32, 4>(vh.x, vh.y, vh.z, vh.w);
        for (var j = 0u; j < 4u; j = j + 1u) {
            let c = gc1 + j;
            if (c <= r && c < N) {
                let idx = row_off + c;
                C[idx] = select(fma(alpha, a_hi[j], beta * C[idx]), alpha * a_hi[j], beta == 0.0);
            }
        }
    }
}
