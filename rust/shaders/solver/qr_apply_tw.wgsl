// ============================================================================
// wgSOLVER Tier 1 — Compact WY Trailing Reflector Prep (`qr_apply_tw`)
// Computes W = T^T * (V^T * A_22) (32 x rem) for blocked Householder QR:
//   A_22 <- A_22 - V * W   (trailing update then runs inside 4.4-TFLOPS sgemm_v2!)
//
// Each 256-thread workgroup (32 cols x 8 row-striders) handles 32 columns of A_22:
//   - Caches T (32x32 = 4 KB) in SMEM once
//   - Computes Z = V^T * A_22[:, c0:c0+32] (32x32) via tiled coalesced loads
//   - Multiplies W = T^T * Z completely in SMEM -> writes contiguous W_panel (32 x rem)!
// ============================================================================

struct QrTwParams {
    rows: u32,  // M - j
    rem: u32,   // N - j - 32
    ldA: u32,
    offA: u32,  // j * ldA + (j + 32)
}

@group(0) @binding(0) var<uniform> params: QrTwParams;
@group(0) @binding(1) var<storage, read> V_panel: array<f32>; // rows x 32
@group(0) @binding(2) var<storage, read> T_mat: array<f32>;   // 32 x 32 (upper tri)
@group(0) @binding(3) var<storage, read> A: array<f32>;       // global matrix (read-only!)
@group(0) @binding(4) var<storage, read_write> W_panel: array<f32>; // 32 x rem contiguous!

var<workgroup> Ts: array<f32, 1024>;   // 32 x 32
var<workgroup> Vs: array<f32, 1056>;   // 32 x 33 (block of 32 rows of V)
var<workgroup> As: array<f32, 1056>;   // 32 x 33 (block of 32 rows x 32 cols of A_22)
var<workgroup> Zs: array<f32, 1056>;   // 32 x 33 accumulated V^T * A_22

@compute @workgroup_size(32, 8)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tx = lid.x; // 0..31 column within 32-col tile
    let ty = lid.y; // 0..7 (each thread owns 4 rows of Z: ty, ty+8, ty+16, ty+24!)
    let tid = ty * 32u + tx;

    let rows = params.rows;
    let rem = params.rem;
    let ldA = params.ldA;
    let offA = params.offA;
    let col0 = wg_id.x * 32u;
    let gcol = col0 + tx;
    let valid_col = gcol < rem;

    // Load 32x32 T_mat into SMEM once
    for (var i = tid; i < 1024u; i = i + 256u) {
        Ts[i] = T_mat[i];
    }

    var z0 = 0.0; var z1 = 0.0; var z2 = 0.0; var z3 = 0.0;
    let r0 = ty; let r1 = ty + 8u; let r2 = ty + 16u; let r3 = ty + 24u;

    // Tile along `rows` in chunks of 32 -> 100% coalesced reads of BOTH V_panel & A_22!
    for (var k0 = 0u; k0 < rows; k0 = k0 + 32u) {
        for (var p = 0u; p < 4u; p = p + 1u) {
            let lr = ty + p * 8u;
            let gr = k0 + lr;
            let vv = select(0.0, V_panel[gr * 32u + tx], gr < rows);
            let av = select(0.0, A[offA + gr * ldA + gcol], gr < rows && valid_col);
            Vs[lr * 33u + tx] = vv;
            As[lr * 33u + tx] = av;
        }
        workgroupBarrier();

        // Accumulate Z[r, tx] += sum_{k=0..31} V[k0+k, r] * A[k0+k, gcol]
        for (var k = 0u; k < 32u; k = k + 1u) {
            let ak = As[k * 33u + tx];
            let vb = k * 33u;
            z0 = fma(Vs[vb + r0], ak, z0);
            z1 = fma(Vs[vb + r1], ak, z1);
            z2 = fma(Vs[vb + r2], ak, z2);
            z3 = fma(Vs[vb + r3], ak, z3);
        }
        workgroupBarrier();
    }

    // Store Z into SMEM
    Zs[r0 * 33u + tx] = z0;
    Zs[r1 * 33u + tx] = z1;
    Zs[r2 * 33u + tx] = z2;
    Zs[r3 * 33u + tx] = z3;
    workgroupBarrier();

    // Compute W = T^T * Z (T is upper triangular -> T^T is lower triangular: k = 0..r!)
    if (valid_col) {
        var r_arr = array<u32, 4>(r0, r1, r2, r3);
        for (var p = 0u; p < 4u; p = p + 1u) {
            let r = r_arr[p];
            var acc = 0.0;
            for (var k = 0u; k <= r; k = k + 1u) {
                acc = fma(Ts[k * 32u + r], Zs[k * 33u + tx], acc);
            }
            W_panel[r * rem + gcol] = acc;
        }
    }
}
