// ============================================================================
// wgBLAS-core — High-Performance SGEMM v2 (NN: C = alpha * A * B + beta * C)
// ============================================================================
// Bare-metal Turing/RDNA/Apple-Silicon tiled SGEMM:
//   - Block tile: BM=128, BN=128, BK=16 (256 threads = 16x16)
//   - Thread micro-tile: 8x8 (64 FMA accumulators in registers as 16 vec4<f32>)
//   - Coalesced 128-bit vec4<f32> global loads & stores
//   - Bank-conflict-free SMEM: As[16 * 129] f32 + Bs[16 * 32] vec4 (16.06 KB!)
//   - Exact bijection L2 workgroup tile swizzling (8-row vertical bands)
//   - Full submatrix stride/offset support (ldA, ldB, ldC, offA, offB, offC)
//
// Alignment requirement for fast vec4 path: ldA, ldB, ldC, offA, offB, offC,
// K, N multiples of 4.
// ============================================================================

struct GemmParams {
    M: u32,
    N: u32,
    K: u32,
    ldA: u32,
    ldB: u32,
    ldC: u32,
    offA: u32,
    offB: u32,
    offC: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;

var<workgroup> As: array<f32, 2048>;        // 16 * 128 (8,192 B + 8,192 B Bs = 16,384 B exact <= 16 KiB!)
var<workgroup> Bs: array<vec4<f32>, 512>;   // 16 * 32 vec4 (128 floats per k)

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    // Exact bijection L2 swizzle: 8-row vertical strips reuse B tiles in L2
    let group_h = 8u;
    let band = wg_id.y / group_h;
    let band_y0 = band * group_h;
    let band_h = min(group_h, num_wg.y - band_y0);
    let lin = (wg_id.y - band_y0) * num_wg.x + wg_id.x;
    let tile_x = lin / band_h;
    let tile_y = band_y0 + (lin % band_h);

    let row0 = tile_y * 128u;
    let col0 = tile_x * 128u;
    let col0_4 = col0 >> 2u;

    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let M = params.M;
    let N4 = params.N >> 2u;
    let K = params.K;
    let K4 = K >> 2u;
    let ldA4 = params.ldA >> 2u;
    let ldB4 = params.ldB >> 2u;
    let ldC4 = params.ldC >> 2u;
    let offA4 = params.offA >> 2u;
    let offB4 = params.offB >> 2u;
    let offC4 = params.offC >> 2u;

    // 8x8 thread micro-tile accumulators (rows ty*4..+3 & ty*4+64..+67, cols tx & tx+16 vec4s)
    var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);
    var c40 = vec4<f32>(0.0); var c41 = vec4<f32>(0.0);
    var c50 = vec4<f32>(0.0); var c51 = vec4<f32>(0.0);
    var c60 = vec4<f32>(0.0); var c61 = vec4<f32>(0.0);
    var c70 = vec4<f32>(0.0); var c71 = vec4<f32>(0.0);

    // Precompute cooperative load indices
    let a_row_lo = tid >> 2u;       // 0..63
    let a_row_hi = a_row_lo + 64u;  // 64..127
    let a_k4 = tid & 3u;            // 0..3 (vec4 along K)
    let a_k = a_k4 << 2u;           // 0, 4, 8, 12

    let b_k_lo = tid >> 5u;         // 0..7
    let b_k_hi = b_k_lo + 8u;       // 8..15
    let b_col4 = tid & 31u;         // 0..31 (vec4 along N)

    let g_a_row0 = row0 + a_row_lo;
    let g_a_row1 = row0 + a_row_hi;
    let g_b_col4 = col0_4 + b_col4;

    let r_lo = ty * 4u;
    let r_hi = r_lo + 64u;

    for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
        let k0_4 = k0 >> 2u;
        let g_ak4 = k0_4 + a_k4;

        // Cooperative 128-bit load of A (128x16) -> transposed As[k * 129 + r]
        var av0 = vec4<f32>(0.0);
        if (g_a_row0 < M && g_ak4 < K4) {
            av0 = A[offA4 + g_a_row0 * ldA4 + g_ak4];
        }
        var av1 = vec4<f32>(0.0);
        if (g_a_row1 < M && g_ak4 < K4) {
            av1 = A[offA4 + g_a_row1 * ldA4 + g_ak4];
        }
        As[(a_k + 0u) * 128u + a_row_lo] = av0.x;
        As[(a_k + 1u) * 128u + a_row_lo] = av0.y;
        As[(a_k + 2u) * 128u + a_row_lo] = av0.z;
        As[(a_k + 3u) * 128u + a_row_lo] = av0.w;

        As[(a_k + 0u) * 128u + a_row_hi] = av1.x;
        As[(a_k + 1u) * 128u + a_row_hi] = av1.y;
        As[(a_k + 2u) * 128u + a_row_hi] = av1.z;
        As[(a_k + 3u) * 128u + a_row_hi] = av1.w;

        // Cooperative 128-bit load of B (16x128) -> Bs[k * 32 + col4]
        let g_bk0 = k0 + b_k_lo;
        let g_bk1 = k0 + b_k_hi;
        var bv0 = vec4<f32>(0.0);
        if (g_bk0 < K && g_b_col4 < N4) {
            bv0 = B[offB4 + g_bk0 * ldB4 + g_b_col4];
        }
        var bv1 = vec4<f32>(0.0);
        if (g_bk1 < K && g_b_col4 < N4) {
            bv1 = B[offB4 + g_bk1 * ldB4 + g_b_col4];
        }
        Bs[b_k_lo * 32u + b_col4] = bv0;
        Bs[b_k_hi * 32u + b_col4] = bv1;

        workgroupBarrier();

        // 8x8 register micro-tile FMA inner loop (64 FMAs per k, 1024 FMAs per tile)
        for (var k = 0u; k < 16u; k = k + 1u) {
            let b0 = Bs[k * 32u + tx];
            let b1 = Bs[k * 32u + tx + 16u];
            let a_base = k * 128u;

            let a0 = vec4<f32>(As[a_base + r_lo + 0u]);
            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
            let a1 = vec4<f32>(As[a_base + r_lo + 1u]);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
            let a2 = vec4<f32>(As[a_base + r_lo + 2u]);
            c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21);
            let a3 = vec4<f32>(As[a_base + r_lo + 3u]);
            c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31);

            let a4 = vec4<f32>(As[a_base + r_hi + 0u]);
            c40 = fma(a4, b0, c40); c41 = fma(a4, b1, c41);
            let a5 = vec4<f32>(As[a_base + r_hi + 1u]);
            c50 = fma(a5, b0, c50); c51 = fma(a5, b1, c51);
            let a6 = vec4<f32>(As[a_base + r_hi + 2u]);
            c60 = fma(a6, b0, c60); c61 = fma(a6, b1, c61);
            let a7 = vec4<f32>(As[a_base + r_hi + 3u]);
            c70 = fma(a7, b0, c70); c71 = fma(a7, b1, c71);
        }

        workgroupBarrier();
    }

    // Coalesced 128-bit vec4<f32> writeback
    let alpha = params.alpha;
    let beta = params.beta;
    let c_col0 = col0_4 + tx;
    let c_col1 = c_col0 + 16u;
    let do_c0 = c_col0 < N4;
    let do_c1 = c_col1 < N4;

    var rows = array<u32, 8>(
        row0 + r_lo + 0u, row0 + r_lo + 1u, row0 + r_lo + 2u, row0 + r_lo + 3u,
        row0 + r_hi + 0u, row0 + r_hi + 1u, row0 + r_hi + 2u, row0 + r_hi + 3u,
    );
    var v_lo = array<vec4<f32>, 8>(c00, c10, c20, c30, c40, c50, c60, c70);
    var v_hi = array<vec4<f32>, 8>(c01, c11, c21, c31, c41, c51, c61, c71);

    if (beta == 0.0) {
        for (var i = 0u; i < 8u; i = i + 1u) {
            let r = rows[i];
            if (r < M) {
                let base = offC4 + r * ldC4;
                if (do_c0) { C[base + c_col0] = alpha * v_lo[i]; }
                if (do_c1) { C[base + c_col1] = alpha * v_hi[i]; }
            }
        }
    } else {
        for (var i = 0u; i < 8u; i = i + 1u) {
            let r = rows[i];
            if (r < M) {
                let base = offC4 + r * ldC4;
                if (do_c0) { C[base + c_col0] = fma(vec4<f32>(alpha), v_lo[i], beta * C[base + c_col0]); }
                if (do_c1) { C[base + c_col1] = fma(vec4<f32>(alpha), v_hi[i], beta * C[base + c_col1]); }
            }
        }
    }
}
