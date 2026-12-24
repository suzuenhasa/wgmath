// ============================================================================
// wgSOLVER Tier 1 — Batched 16x16 SVD (`gesvdjBatched`)
// Computes A_m = U_m * diag(S_m) * V_m^T for B independent 16x16 matrices
// using Hestenes One-Sided Parallel Cyclic Jacobi SVD (same algorithm as
// NVIDIA cuSOLVER `SgesvdjBatched`!).
//
// Ultra-lean 100%-occupied architecture:
//   - 8 matrices per 64-thread workgroup (8 threads per matrix!)
//   - Each thread owns 1 of the 8 disjoint round-robin column pairs (p, q)
//   - Computes exact column dot products + Jacobi angle + updates BOTH U & V
//     columns in ONE barrier per round — ZERO idle threads on ANY instruction!
//   - Column-major padded SMEM U[col*17+row], V[col*17+row] (17.4 KB total)
//   - Sorts singular values descending (standard LAPACK/cuSOLVER convention!)
// ============================================================================

struct BatchSvdParams {
    batch: u32,
    sweeps: u32,  // default 7
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: BatchSvdParams;
@group(0) @binding(1) var<storage, read> A_in: array<f32>;        // batch * 256 (row-major 16x16)
@group(0) @binding(2) var<storage, read_write> U_out: array<f32>; // batch * 256 (row-major 16x16)
@group(0) @binding(3) var<storage, read_write> S_out: array<f32>; // batch * 16  (descending singular values)
@group(0) @binding(4) var<storage, read_write> V_out: array<f32>; // batch * 256 (row-major 16x16, V cols)

// 8 matrices x 16 cols x 17 padded rows = 2176 floats each (total 17.4 KB!)
var<workgroup> Us: array<f32, 2176>;
var<workgroup> Vs: array<f32, 2176>;
var<workgroup> rr: array<u32, 16>;
var<workgroup> svals: array<f32, 128>; // 8 * 16
var<workgroup> sperm: array<u32, 128>; // 8 * 16

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let m_loc = tid >> 3u;      // 0..7 matrix within workgroup
    let pair = tid & 7u;        // 0..7 pair thread within matrix (owns 2 cols!)
    let mat_idx = wg_id.x * 8u + m_loc;
    let valid = mat_idx < params.batch;
    let s_base = m_loc * 272u;  // 16 * 17 (column-major: col * 17 + row)
    let g_base = mat_idx * 256u;

    if (tid < 16u) {
        rr[tid] = tid;
    }

    // Load A_in (row-major) -> Us (column-major Us[col*17 + row]) & init Vs = I
    if (valid) {
        let c0 = pair;
        let c1 = pair + 8u;
        for (var r = 0u; r < 16u; r = r + 1u) {
            Us[s_base + c0 * 17u + r] = A_in[g_base + r * 16u + c0];
            Us[s_base + c1 * 17u + r] = A_in[g_base + r * 16u + c1];
            Vs[s_base + c0 * 17u + r] = select(0.0, 1.0, r == c0);
            Vs[s_base + c1 * 17u + r] = select(0.0, 1.0, r == c1);
        }
    }
    workgroupBarrier();

    // Hestenes One-Sided Parallel Cyclic Jacobi sweeps (1 barrier per round!)
    let sweeps = params.sweeps;
    for (var sw = 0u; sw < sweeps; sw = sw + 1u) {
        for (var round = 0u; round < 15u; round = round + 1u) {
            if (valid) {
                let ia = rr[pair];
                let ib = rr[15u - pair];
                let p = min(ia, ib);
                let q = max(ia, ib);
                let p_off = s_base + p * 17u;
                let q_off = s_base + q * 17u;

                var alpha = 0.0;
                var beta = 0.0;
                var gamma = 0.0;
                for (var r = 0u; r < 16u; r = r + 1u) {
                    let up = Us[p_off + r];
                    let uq = Us[q_off + r];
                    alpha = fma(up, up, alpha);
                    beta  = fma(uq, uq, beta);
                    gamma = fma(up, uq, gamma);
                }

                if (gamma * gamma > 1e-14 * alpha * beta) {
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let root = sqrt(1.0 + zeta * zeta);
                    let t = select(1.0 / (zeta + root), -1.0 / (-zeta + root), zeta < 0.0);
                    let c = inverseSqrt(1.0 + t * t);
                    let s = t * c;

                    for (var r = 0u; r < 16u; r = r + 1u) {
                        let up = Us[p_off + r];
                        let uq = Us[q_off + r];
                        Us[p_off + r] = fma(c, up, -s * uq);
                        Us[q_off + r] = fma(s, up,  c * uq);

                        let vp = Vs[p_off + r];
                        let vq = Vs[q_off + r];
                        Vs[p_off + r] = fma(c, vp, -s * vq);
                        Vs[q_off + r] = fma(s, vp,  c * vq);
                    }
                }
            }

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

    // Compute singular values sigma_j = ||U[:, j]||_2 and normalize columns of U
    let e_base = m_loc * 16u;
    if (valid) {
        for (var half = 0u; half < 2u; half = half + 1u) {
            let col = pair + half * 8u;
            let c_off = s_base + col * 17u;
            var n2 = 0.0;
            for (var r = 0u; r < 16u; r = r + 1u) {
                let v = Us[c_off + r];
                n2 = fma(v, v, n2);
            }
            let sig = sqrt(n2);
            svals[e_base + col] = sig;
            sperm[e_base + col] = col;
            if (sig > 1e-12) {
                let inv_s = 1.0 / sig;
                for (var r = 0u; r < 16u; r = r + 1u) {
                    Us[c_off + r] = Us[c_off + r] * inv_s;
                }
            }
        }
    }
    workgroupBarrier();

    // Sort singular values descending (1 thread per matrix does ultra-fast 16-elem insertion sort in SMEM)
    if (valid && pair == 0u) {
        for (var i = 1u; i < 16u; i = i + 1u) {
            let key_s = svals[e_base + i];
            let key_p = sperm[e_base + i];
            var j = i;
            while (j > 0u && svals[e_base + j - 1u] < key_s) {
                svals[e_base + j] = svals[e_base + j - 1u];
                sperm[e_base + j] = sperm[e_base + j - 1u];
                j = j - 1u;
            }
            svals[e_base + j] = key_s;
            sperm[e_base + j] = key_p;
        }
    }
    workgroupBarrier();

    // Write back sorted S (descending), U (row-major), V (row-major)
    if (valid) {
        let c0 = pair;
        let c1 = pair + 8u;
        S_out[mat_idx * 16u + c0] = svals[e_base + c0];
        S_out[mat_idx * 16u + c1] = svals[e_base + c1];
        let p0 = sperm[e_base + c0];
        let p1 = sperm[e_base + c1];
        for (var r = 0u; r < 16u; r = r + 1u) {
            U_out[g_base + r * 16u + c0] = Us[s_base + p0 * 17u + r];
            U_out[g_base + r * 16u + c1] = Us[s_base + p1 * 17u + r];
            V_out[g_base + r * 16u + c0] = Vs[s_base + p0 * 17u + r];
            V_out[g_base + r * 16u + c1] = Vs[s_base + p1 * 17u + r];
        }
    }
}
