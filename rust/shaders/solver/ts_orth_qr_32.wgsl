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
    P: u32,     // <= 32
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> oparams: OrthParams;
@group(0) @binding(1) var<storage, read_write> Q_io: array<f32>;  // M x 32
@group(0) @binding(2) var<storage, read_write> R_out: array<f32>; // 32 x 32

var<workgroup> red_qr: array<f32, 256>;
var<workgroup> h_vec: array<f32, 32>;
var<workgroup> inv_nrm_wg: f32;
var<workgroup> nrm0_wg: f32;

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
            let tol = max(nrm0_wg * 1e-5, 1e-30);
            if (nrm > tol) {
                R_out[k * 32u + k] = nrm;
                inv_nrm_wg = 1.0 / nrm;
            } else {
                // Rank-deficient column: zero cleanly instead of amplifying FP32 rounding noise!
                R_out[k * 32u + k] = 0.0;
                inv_nrm_wg = 0.0;
            }
        }
        storageBarrier();
        workgroupBarrier();

        let inv_n = inv_nrm_wg;
        var row2 = tid;
        loop {
            if (row2 >= M) { break; }
            Q_io[row2 * 32u + k] = Q_io[row2 * 32u + k] * inv_n;
            row2 = row2 + 256u;
        }
        storageBarrier();
        workgroupBarrier();
    }
}
