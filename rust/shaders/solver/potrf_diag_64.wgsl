// ============================================================================
// wgSOLVER Tier 1 — Blocked Cholesky 64x64 Diagonal Panel Kernel (`potrf_diag_64`)
// Factors A[j:j+nb, j:j+nb] = L_jj * L_jj^T (nb <= 64) completely in SMEM
// and writes L_jj back to BOTH global A AND contiguous 16 KB `L_diag` (so the
// subsequent `strsm_rlt_diag` pass has zero WebGPU buffer aliasing!).
// ============================================================================

struct PotrfDiagParams {
    nb: u32,     // <= 64
    ldA: u32,
    offA: u32,   // j * ldA + j
    step_j: u32, // global row/col index j (for LAPACK 1-based info)
}

@group(0) @binding(0) var<uniform> params: PotrfDiagParams;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> L_diag: array<f32>; // nb x nb contiguous (ld = nb)
@group(0) @binding(3) var<storage, read_write> info: array<u32>;   // [0] = 0 if SPD, else 1-based fail index

var<workgroup> S: array<f32, 4160>; // 64 * 65 (16.6 KB, bank-conflict-free)
var<workgroup> inv_piv: f32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let nb = params.nb;
    let ldA = params.ldA;
    let offA = params.offA;

    // Coalesced load of nb x nb diagonal block into SMEM
    if (tid < nb) {
        for (var r = 0u; r < nb; r = r + 1u) {
            S[r * 65u + tid] = A[offA + r * ldA + tid];
        }
    }
    workgroupBarrier();

    // Right-looking parallel in-SMEM Cholesky (k = 0..nb-1)
    for (var k = 0u; k < nb; k = k + 1u) {
        if (tid == k) {
            let d = S[k * 65u + k];
            if (d > 0.0) {
                let s = sqrt(d);
                S[k * 65u + k] = s;
                inv_piv = 1.0 / s;
            } else {
                if (info[0] == 0u) {
                    info[0] = params.step_j + k + 1u;
                }
                S[k * 65u + k] = 0.0;
                inv_piv = 0.0;
            }
        }
        workgroupBarrier();

        // Scale column k below diagonal: L[tid, k] = S[tid, k] * inv_piv
        let inv_d = inv_piv;
        var l_rk = 0.0;
        if (tid > k && tid < nb) {
            l_rk = S[tid * 65u + k] * inv_d;
            S[tid * 65u + k] = l_rk;
        }
        workgroupBarrier();

        // Trailing lower-triangle update: thread `tid` owns row `tid` (> k)
        if (tid > k && tid < nb) {
            let row_off = tid * 65u;
            for (var c = k + 1u; c <= tid; c = c + 1u) {
                S[row_off + c] = fma(-l_rk, S[c * 65u + k], S[row_off + c]);
            }
        }
        workgroupBarrier();
    }

    // Coalesced writeback to global A (lower triangle) AND contiguous L_diag
    if (tid < nb) {
        for (var r = 0u; r < nb; r = r + 1u) {
            let val = select(0.0, S[r * 65u + tid], tid <= r);
            if (tid <= r) {
                A[offA + r * ldA + tid] = val;
            }
            L_diag[r * nb + tid] = val;
        }
    }
}
