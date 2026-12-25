// ============================================================================
// wgBLAS-core — STRSM Right Lower-Transposed Diagonal Panel Kernel (SMEM Coalesced)
// Solves X * L_jj^T = alpha * B_j in-place for panel width nb <= 64 across all M rows.
//
// Each workgroup of 64 threads handles 32 rows x nb cols:
//   1. Coalesced cooperative load of L_jj (nb x nb) -> Ls[64*64] (16 KB)
//   2. Coalesced cooperative load of B_panel (32 x nb) -> Bs[32*65] (8.3 KB)
//   3. First 32 threads (1 single warp!) solve all 32 rows simultaneously inside
//      bank-conflict-free SMEM (zero local-memory spills, 100% Ls warp broadcast!)
//   4. Coalesced cooperative store of Bs -> global B_panel!
// Total SMEM = 24.1 KB (< 32 KB on RTX 2070).
// ============================================================================

struct TrsmDiagParams {
    M: u32,
    nb: u32,      // panel width <= 64
    ldL: u32,
    ldB: u32,
    offL: u32,    // offset to L[j, j]
    offB: u32,    // offset to B[0, j]
    alpha: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: TrsmDiagParams;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> X_panel: array<f32>; // Contiguous M x nb scratch for zero-aliasing trailing GEMM!

var<workgroup> Ls: array<f32, 4096>; // 64 * 64 (16 KB)
var<workgroup> Bs: array<f32, 2080>; // 32 * 65 (8.1 KB, +1 pad eliminates bank conflicts!)

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let nb = params.nb;
    let M = params.M;
    let ldL = params.ldL;
    let ldB = params.ldB;
    let offL = params.offL;
    let offB = params.offB;
    let alpha = params.alpha;

    // 1. Coalesced load of lower triangle of L_jj (tid runs across columns!)
    for (var r = 0u; r < nb; r = r + 1u) {
        if (tid <= r) {
            let val = L[offL + r * ldL + tid];
            Ls[r * 64u + tid] = select(val, 1.0 / val, tid == r);
        }
    }

    // 2. Coalesced load of 32 rows of B_panel into Bs[32 * 65] (tid runs across nb cols!)
    let row0 = wg_id.x * 32u;
    if (tid < nb) {
        for (var r = 0u; r < 32u; r = r + 1u) {
            let gr = row0 + r;
            if (gr < M) {
                Bs[r * 65u + tid] = alpha * B[offB + gr * ldB + tid];
            }
        }
    }
    workgroupBarrier();

    // 3. First 32 threads solve 32 rows in parallel in SMEM (zero bank conflicts, 100% Ls broadcast!)
    if (tid < 32u && (row0 + tid) < M) {
        let b_row = tid * 65u;
        for (var c = 0u; c < nb; c = c + 1u) {
            var rhs = Bs[b_row + c];
            let l_row = c * 64u;
            for (var k = 0u; k < c; k = k + 1u) {
                rhs = fma(-Ls[l_row + k], Bs[b_row + k], rhs);
            }
            Bs[b_row + c] = rhs * Ls[l_row + c];
        }
    }
    workgroupBarrier();

    // 4. Coalesced store of solved 32 rows back to global B AND contiguous X_panel (M x nb)
    if (tid < nb) {
        for (var r = 0u; r < 32u; r = r + 1u) {
            let gr = row0 + r;
            if (gr < M) {
                let val = Bs[r * 65u + tid];
                B[offB + gr * ldB + tid] = val;
                X_panel[gr * nb + tid] = val;
            }
        }
    }
}
