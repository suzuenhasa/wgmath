// ============================================================================
// wgSOLVER Tier 1 — Batched 16x16 Symmetric Eigensolver (`syevjBatched`)
// Computes A_m = V_m * diag(W_m) * V_m^T for B independent symmetric 16x16
// matrices in parallel using Brent-Luk Parallel Round-Robin Cyclic Jacobi!
//
// Bare-metal occupancy design:
//   - 4 matrices per 64-thread workgroup (16 threads per matrix, 2 warps)
//   - All 8 disjoint (p, q) pairs per round computed simultaneously in SMEM
//   - All 16 threads stay 100% active during EVERY row & column rotation!
//   - 6 sweeps x 15 rounds = 90 parallel rounds -> full FP32 precision (~1e-6)!
//   - Sorts eigenvalues W ascending (matching LAPACK / cuSOLVER convention!)
//   - Total SMEM: ~9.2 KB -> high occupancy across NVIDIA, AMD, Intel & Metal!
// ============================================================================

struct BatchEigenParams {
    batch: u32,
    sweeps: u32,  // default 6
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: BatchEigenParams;
@group(0) @binding(1) var<storage, read> A_in: array<f32>;        // batch * 256 (symmetric 16x16)
@group(0) @binding(2) var<storage, read_write> V_out: array<f32>; // batch * 256 (eigenvectors in columns)
@group(0) @binding(3) var<storage, read_write> W_out: array<f32>; // batch * 16  (sorted ascending eigenvalues)

// 4 matrices x 16 rows x 17 padded cols = 1088 floats each for A and V
var<workgroup> As: array<f32, 1088>;
var<workgroup> Vs: array<f32, 1088>;

// Shared round-robin 1-factorization schedule (identical for all 4 matrices)
var<workgroup> rr: array<u32, 16>;
// Per-matrix 8 parallel rotation tuples (p, q, c, s)
var<workgroup> rot_p: array<u32, 32>; // 4 * 8
var<workgroup> rot_q: array<u32, 32>;
var<workgroup> rot_c: array<f32, 32>;
var<workgroup> rot_s: array<f32, 32>;
// Sorting helpers (4 * 16)
var<workgroup> evals: array<f32, 64>;
var<workgroup> eperm: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let m_loc = tid >> 4u;      // 0..3 matrix within workgroup
    let lane = tid & 15u;       // 0..15 thread within matrix
    let mat_idx = wg_id.x * 4u + m_loc;
    let valid = mat_idx < params.batch;
    let s_base = m_loc * 272u;  // 16 * 17
    let g_base = mat_idx * 256u;
    let r_base = m_loc * 8u;

    // Initialize shared round-robin permutation once (lanes 0..15 of matrix 0)
    if (tid < 16u) {
        rr[tid] = tid;
    }

    // Coalesced load A -> As and initialize V = Identity
    if (valid) {
        for (var r = 0u; r < 16u; r = r + 1u) {
            As[s_base + r * 17u + lane] = A_in[g_base + r * 16u + lane];
            Vs[s_base + r * 17u + lane] = select(0.0, 1.0, r == lane);
        }
    }
    workgroupBarrier();

    let sweeps = params.sweeps;
    for (var sw = 0u; sw < sweeps; sw = sw + 1u) {
        for (var round = 0u; round < 15u; round = round + 1u) {
            // 1. First 8 threads of each matrix compute the 8 exact Jacobi rotations in parallel!
            if (valid && lane < 8u) {
                let ia = rr[lane];
                let ib = rr[15u - lane];
                let p = min(ia, ib);
                let q = max(ia, ib);

                let app = As[s_base + p * 17u + p];
                let aqq = As[s_base + q * 17u + q];
                let apq = As[s_base + p * 17u + q];

                var c = 1.0;
                var s = 0.0;
                if (abs(apq) > 1e-12 * sqrt(abs(app * aqq) + 1e-24)) {
                    let tau = (aqq - app) / (2.0 * apq);
                    let root = sqrt(1.0 + tau * tau);
                    let t = select(1.0 / (tau + root), -1.0 / (-tau + root), tau < 0.0);
                    c = inverseSqrt(1.0 + t * t);
                    s = t * c;
                }
                rot_p[r_base + lane] = p;
                rot_q[r_base + lane] = q;
                rot_c[r_base + lane] = c;
                rot_s[r_base + lane] = s;
            }
            workgroupBarrier();

            // 2. Apply all 8 disjoint row rotations to A: A <- G^T A (lane owns column `lane`!)
            if (valid) {
                for (var k = 0u; k < 8u; k = k + 1u) {
                    let p = rot_p[r_base + k];
                    let q = rot_q[r_base + k];
                    let c = rot_c[r_base + k];
                    let s = rot_s[r_base + k];
                    let ap = As[s_base + p * 17u + lane];
                    let aq = As[s_base + q * 17u + lane];
                    As[s_base + p * 17u + lane] = fma(c, ap, -s * aq);
                    As[s_base + q * 17u + lane] = fma(s, ap,  c * aq);
                }
            }
            workgroupBarrier();

            // 3. Apply all 8 disjoint column rotations to A and V: A <- A G, V <- V G (lane owns row `lane`!)
            if (valid) {
                let row_off = s_base + lane * 17u;
                for (var k = 0u; k < 8u; k = k + 1u) {
                    let p = rot_p[r_base + k];
                    let q = rot_q[r_base + k];
                    let c = rot_c[r_base + k];
                    let s = rot_s[r_base + k];

                    let ap = As[row_off + p];
                    let aq = As[row_off + q];
                    As[row_off + p] = fma(c, ap, -s * aq);
                    As[row_off + q] = fma(s, ap,  c * aq);

                    let vp = Vs[row_off + p];
                    let vq = Vs[row_off + q];
                    Vs[row_off + p] = fma(c, vp, -s * vq);
                    Vs[row_off + q] = fma(s, vp,  c * vq);
                }
            }

            // Advance round-robin schedule (keep rr[0]=0 fixed, rotate rr[1..15] right by 1)
            if (tid == 0u) {
                let last = rr[15];
                for (var i = 15u; i > 1u; i = i - 1u) {
                    rr[i] = rr[i - 1u];
                }
                rr[1] = last;
            }
            workgroupBarrier();
        }
    }

    // Extract eigenvalues & sort ascending via 16-element odd-even sort in SMEM
    let e_base = m_loc * 16u;
    if (valid) {
        evals[e_base + lane] = As[s_base + lane * 17u + lane];
        eperm[e_base + lane] = lane;
    }
    workgroupBarrier();

    for (var phase = 0u; phase < 16u; phase = phase + 1u) {
        let parity = phase & 1u;
        if (valid && ((lane & 1u) == parity) && (lane + 1u < 16u)) {
            let a = evals[e_base + lane];
            let b = evals[e_base + lane + 1u];
            if (a > b) {
                evals[e_base + lane] = b;
                evals[e_base + lane + 1u] = a;
                let pa = eperm[e_base + lane];
                eperm[e_base + lane] = eperm[e_base + lane + 1u];
                eperm[e_base + lane + 1u] = pa;
            }
        }
        workgroupBarrier();
    }

    // Coalesced writeback of sorted eigenvalues W and column-permuted eigenvectors V
    if (valid) {
        W_out[mat_idx * 16u + lane] = evals[e_base + lane];
        let src_col = eperm[e_base + lane];
        for (var r = 0u; r < 16u; r = r + 1u) {
            V_out[g_base + r * 16u + lane] = Vs[s_base + r * 17u + src_col];
        }
    }
}
