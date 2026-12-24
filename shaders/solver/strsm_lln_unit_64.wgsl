// ============================================================================
// wgBLAS / wgSOLVER — Left Lower Unit-Diagonal TRSM Panel (`strsm_lln_unit_64`)
// Solves L_11 * U_12 = A_12 for unit lower-triangular nb x nb L_11 (nb <= 64)
// and nb x rem matrix A_12 = A[j:j+nb, j+nb:N].
//
// Writes solved U_12 BOTH back to global A AND contiguous `U_panel` (nb x rem)
// for zero-aliasing 4.4-TFLOPS `sgemm_v2_tiled` trailing LU update!
// SMEM: Ls[64*64] (16 KB) + Us[64*33] (8.4 KB) = 24.4 KB (< 32 KB).
// ============================================================================

struct TrsmLlnParams {
    nb: u32,     // <= 64
    rem: u32,    // N - j - nb
    ldA: u32,
    offA: u32,   // j * ldA + (j + nb)
}

@group(0) @binding(0) var<uniform> params: TrsmLlnParams;
@group(0) @binding(1) var<storage, read> L_diag: array<f32>;      // nb x nb (unit lower)
@group(0) @binding(2) var<storage, read_write> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> U_panel: array<f32>; // nb x rem contiguous

var<workgroup> Ls: array<f32, 4096>; // 64 * 64
var<workgroup> Us: array<f32, 2112>; // 64 * 33 (+1 pad eliminates bank conflicts)

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let nb = params.nb;
    let rem = params.rem;
    let ldA = params.ldA;
    let offA = params.offA;

    // 1. Coalesced load of L_diag (nb x nb) into Ls
    if (tid < nb) {
        for (var r = 0u; r < nb; r = r + 1u) {
            Ls[r * 64u + tid] = L_diag[r * nb + tid];
        }
    }

    // 2. Coalesced load of 32 columns of A_12 into Us[64 * 33]
    let col0 = wg_id.x * 32u;
    let gcol = col0 + tid;
    if (tid < 32u && gcol < rem) {
        for (var r = 0u; r < nb; r = r + 1u) {
            Us[r * 33u + tid] = A[offA + r * ldA + gcol];
        }
    }
    workgroupBarrier();

    // 3. First 32 threads solve 32 columns forward in SMEM (unit diagonal -> zero divides!)
    if (tid < 32u && gcol < rem) {
        for (var r = 0u; r < nb; r = r + 1u) {
            var rhs = Us[r * 33u + tid];
            let l_row = r * 64u;
            for (var k = 0u; k < r; k = k + 1u) {
                rhs = fma(-Ls[l_row + k], Us[k * 33u + tid], rhs);
            }
            Us[r * 33u + tid] = rhs;
        }
    }
    workgroupBarrier();

    // 4. Coalesced writeback to global A AND contiguous U_panel (nb x rem)
    if (tid < 32u && gcol < rem) {
        for (var r = 0u; r < nb; r = r + 1u) {
            let val = Us[r * 33u + tid];
            A[offA + r * ldA + gcol] = val;
            U_panel[r * rem + gcol] = val;
        }
    }
}
