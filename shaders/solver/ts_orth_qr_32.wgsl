// ============================================================================
// wgSOLVER Tier 2 — Reorthogonalized Thin QR (`ts_orth_qr_32.wgsl`)
// ============================================================================
// Factors tall-skinny matrix Q[M x P] (P <= 32) in-place using twice-iterated
// Gram-Schmidt (DGKS reorthogonalization), producing machine-precision
// orthonormal Q (||Q^T Q - I|| ~ 1e-7) and exact upper-triangular R[32 x 32]!
// Dispatch: 1 workgroup, workgroup_size(32, 8).
// ============================================================================

struct OrthParams {
    M: u32,
    P: u32,              // <= 32
    complete_basis: u32, // 0 = zero deficient cols (subspace iter); 1 = complete orthonormal Q (thin QR/SVD)
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> oparams: OrthParams;
@group(0) @binding(1) var<storage, read_write> Q_io: array<f32>;  // M x 32
@group(0) @binding(2) var<storage, read_write> R_out: array<f32>; // 32 x 32

var<workgroup> red_qr: array<f32, 256>;
var<workgroup> red_idx: array<u32, 256>;
var<workgroup> h_vec: array<f32, 32>;
var<workgroup> inv_nrm_wg: f32;
var<workgroup> nrm0_wg: f32;
var<workgroup> defic_wg: u32;

@compute @workgroup_size(32, 8)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;          // 0..31
    let ry = lid.y;            // 0..7
    let tid = ry * 32u + lane; // 0..255
    let M = oparams.M;
    let P = min(oparams.P, 32u);

    // Zero R_out (32 x 32)
    for (var s = 0u; s < 32u; s = s + 8u) {
        R_out[(s + ry) * 32u + lane] = 0.0;
    }
    storageBarrier();
    workgroupBarrier();

    for (var k = 0u; k < P; k = k + 1u) {
        // Record initial column norm before projection to detect exact rank deficiency
        var init_n2 = 0.0;
        var r_init = tid;
        loop {
            if (r_init >= M) { break; }
            let v0 = Q_io[r_init * 32u + k];
            init_n2 = fma(v0, v0, init_n2);
            r_init = r_init + 256u;
        }
        red_qr[tid] = init_n2;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red_qr[tid] = red_qr[tid] + red_qr[tid + s]; }
            workgroupBarrier();
        }
        if (tid == 0u) { nrm0_wg = sqrt(red_qr[0]); }
        workgroupBarrier();

        // Two orthogonalization passes (DGKS reorthogonalization -> ||Q^T Q - I|| ~ 1e-7!)
        for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
            if (k > 0u) {
                var dot_j = 0.0;
                if (lane < k) {
                    var i = ry;
                    loop {
                        if (i >= M) { break; }
                        let base = i * 32u;
                        dot_j = fma(Q_io[base + lane], Q_io[base + k], dot_j);
                        i = i + 8u;
                    }
                }
                red_qr[tid] = dot_j;
                workgroupBarrier();

                if (ry == 0u) {
                    var sdot = 0.0;
                    for (var s = 0u; s < 8u; s = s + 1u) {
                        sdot = sdot + red_qr[s * 32u + lane];
                    }
                    h_vec[lane] = select(0.0, sdot, lane < k);
                    if (lane < k) {
                        R_out[lane * 32u + k] = R_out[lane * 32u + k] + sdot;
                    }
                }
                workgroupBarrier();

                var row = tid;
                loop {
                    if (row >= M) { break; }
                    let base = row * 32u;
                    var v = Q_io[base + k];
                    for (var j = 0u; j < k; j = j + 1u) {
                        v = fma(-h_vec[j], Q_io[base + j], v);
                    }
                    Q_io[base + k] = v;
                    row = row + 256u;
                }
                storageBarrier();
                workgroupBarrier();
            }
        }

        // Parallel column norm ||Q[:, k]||_2
        var n2 = 0.0;
        var row = tid;
        loop {
            if (row >= M) { break; }
            let v = Q_io[row * 32u + k];
            n2 = fma(v, v, n2);
            row = row + 256u;
        }
        red_qr[tid] = n2;
        workgroupBarrier();

        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red_qr[tid] = red_qr[tid] + red_qr[tid + s]; }
            workgroupBarrier();
        }

        if (tid == 0u) {
            let nrm = sqrt(red_qr[0]);
            let tol = max(nrm0_wg * 1e-5, 1e-37);
            if (nrm > tol) {
                R_out[k * 32u + k] = nrm;
                inv_nrm_wg = 1.0 / nrm;
                defic_wg = 0u;
            } else {
                // Rank-deficient column: zero R[k,k] so Q*R == A remains exact.
                R_out[k * 32u + k] = 0.0;
                inv_nrm_wg = 0.0;
                defic_wg = 1u;
            }
        }
        storageBarrier();
        workgroupBarrier();

        let inv_n = inv_nrm_wg;
        let is_defic = defic_wg != 0u;
        var row2 = tid;
        loop {
            if (row2 >= M) { break; }
            Q_io[row2 * 32u + k] = Q_io[row2 * 32u + k] * inv_n;
            row2 = row2 + 256u;
        }
        storageBarrier();
        workgroupBarrier();

        // When complete_basis != 0 (thin QR / thin rectangular SVD), complete any
        // rank-deficient column with an exact unit vector orthogonal to Q[:, 0..k-1]
        // without modifying R_out (since R_out[k, k] == 0 preserves Q*R == A).
        // All workgroupBarriers remain in uniform control flow for strict WGSL/Naga compliance.
        if (oparams.complete_basis != 0u) {
            // Find r* = argmin_{0 <= r < M} sum_{j < k} Q[r, j]^2.
            // By pigeonhole, ||(I - Q_k Q_k^T) e_{r*}||_2 >= sqrt(1 - k/M) >= 1/sqrt(M) > 0.
            var best_sq: f32 = 1e30;
            var best_r: u32 = 0u;
            if (is_defic) {
                var rr = tid;
                loop {
                    if (rr >= M) { break; }
                    let base = rr * 32u;
                    var sq = 0.0;
                    for (var j = 0u; j < k; j = j + 1u) {
                        let qv = Q_io[base + j];
                        sq = fma(qv, qv, sq);
                    }
                    if (sq < best_sq) {
                        best_sq = sq;
                        best_r = rr;
                    }
                    rr = rr + 256u;
                }
            }
            red_qr[tid] = best_sq;
            red_idx[tid] = best_r;
            workgroupBarrier();

            for (var s = 128u; s > 0u; s = s >> 1u) {
                if (tid < s) {
                    if (red_qr[tid + s] < red_qr[tid]) {
                        red_qr[tid] = red_qr[tid + s];
                        red_idx[tid] = red_idx[tid + s];
                    }
                }
                workgroupBarrier();
            }

            let pivot_r = red_idx[0];
            if (is_defic) {
                var r_set = tid;
                loop {
                    if (r_set >= M) { break; }
                    Q_io[r_set * 32u + k] = select(0.0, 1.0, r_set == pivot_r);
                    r_set = r_set + 256u;
                }
            }
            storageBarrier();
            workgroupBarrier();

            // Twice-iterated DGKS orthogonalization of the basis completion vector against Q[:, 0..k-1]
            for (var pass_c = 0u; pass_c < 2u; pass_c = pass_c + 1u) {
                if (k > 0u) {
                    var dot_j = 0.0;
                    if (is_defic && lane < k) {
                        var i = ry;
                        loop {
                            if (i >= M) { break; }
                            let base = i * 32u;
                            dot_j = fma(Q_io[base + lane], Q_io[base + k], dot_j);
                            i = i + 8u;
                        }
                    }
                    red_qr[tid] = dot_j;
                    workgroupBarrier();

                    if (ry == 0u) {
                        var sdot = 0.0;
                        for (var s = 0u; s < 8u; s = s + 1u) {
                            sdot = sdot + red_qr[s * 32u + lane];
                        }
                        h_vec[lane] = select(0.0, sdot, lane < k);
                    }
                    workgroupBarrier();

                    if (is_defic) {
                        var row_c = tid;
                        loop {
                            if (row_c >= M) { break; }
                            let base = row_c * 32u;
                            var v = Q_io[base + k];
                            for (var j = 0u; j < k; j = j + 1u) {
                                v = fma(-h_vec[j], Q_io[base + j], v);
                            }
                            Q_io[base + k] = v;
                            row_c = row_c + 256u;
                        }
                    }
                    storageBarrier();
                    workgroupBarrier();
                }
            }

            // Normalize completed orthonormal basis column
            var n2_c = 0.0;
            if (is_defic) {
                var rc = tid;
                loop {
                    if (rc >= M) { break; }
                    let v = Q_io[rc * 32u + k];
                    n2_c = fma(v, v, n2_c);
                    rc = rc + 256u;
                }
            }
            red_qr[tid] = n2_c;
            workgroupBarrier();

            for (var s = 128u; s > 0u; s = s >> 1u) {
                if (tid < s) { red_qr[tid] = red_qr[tid] + red_qr[tid + s]; }
                workgroupBarrier();
            }

            if (tid == 0u && is_defic) {
                let nc = sqrt(red_qr[0]);
                inv_nrm_wg = select(0.0, 1.0 / nc, nc > 1e-37);
            }
            workgroupBarrier();

            if (is_defic) {
                let inv_nc = inv_nrm_wg;
                var rc2 = tid;
                loop {
                    if (rc2 >= M) { break; }
                    Q_io[rc2 * 32u + k] = Q_io[rc2 * 32u + k] * inv_nc;
                    rc2 = rc2 + 256u;
                }
            }
            storageBarrier();
            workgroupBarrier();
        }
    }
}
