// ============================================================================
// wgSOLVER Tier 1 — Batched 16x16 SVD (`gesvdjBatched`)
// Computes A_m = U_m * diag(S_m) * V_m^T for B independent 16x16 matrices
// using Hestenes One-Sided Parallel Cyclic Jacobi SVD (same algorithm as
// NVIDIA cuSOLVER `SgesvdjBatched`!).
//
// Numerically hardened for full-rank, rank-deficient (zero singular values),
// and arbitrarily scaled matrices (10^-30 .. 10^+30):
//   - Scale-invariant pre-normalization eliminates absolute threshold failure
//   - Twice-iterated Modified Gram-Schmidt (DGKS) completes an orthonormal
//     null-space basis in U whenever singular values vanish (||U^T U - I|| < 1e-6)
//   - Sorts singular values descending (standard LAPACK/cuSOLVER convention)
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

// 8 matrices x 16 cols x 17 padded rows = 2176 floats each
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
    let e_base = m_loc * 16u;
    let g_base = mat_idx * 256u;

    if (tid < 16u) {
        rr[tid] = tid;
    }

    // 1. Load A_in -> Us (column-major), init Vs = I, and compute per-matrix max|A| for scale invariance
    var local_max = 0.0;
    if (valid) {
        let c0 = pair;
        let c1 = pair + 8u;
        for (var r = 0u; r < 16u; r = r + 1u) {
            let a0 = A_in[g_base + r * 16u + c0];
            let a1 = A_in[g_base + r * 16u + c1];
            Us[s_base + c0 * 17u + r] = a0;
            Us[s_base + c1 * 17u + r] = a1;
            local_max = max(local_max, max(abs(a0), abs(a1)));
            Vs[s_base + c0 * 17u + r] = select(0.0, 1.0, r == c0);
            Vs[s_base + c1 * 17u + r] = select(0.0, 1.0, r == c1);
        }
        svals[e_base + pair] = local_max;
    }
    workgroupBarrier();

    if (valid && pair == 0u) {
        var mx = svals[e_base];
        for (var k = 1u; k < 8u; k = k + 1u) {
            mx = max(mx, svals[e_base + k]);
        }
        svals[e_base] = mx;
    }
    workgroupBarrier();

    let mat_scale = select(0.0, svals[e_base], valid);
    if (valid) {
        let c0 = pair;
        let c1 = pair + 8u;
        if (mat_scale > 0.0) {
            let inv_scale = 1.0 / mat_scale;
            for (var r = 0u; r < 16u; r = r + 1u) {
                Us[s_base + c0 * 17u + r] = Us[s_base + c0 * 17u + r] * inv_scale;
                Us[s_base + c1 * 17u + r] = Us[s_base + c1 * 17u + r] * inv_scale;
            }
        } else {
            // Exact zero matrix: U = I, V = I, S = 0
            for (var r = 0u; r < 16u; r = r + 1u) {
                Us[s_base + c0 * 17u + r] = select(0.0, 1.0, r == c0);
                Us[s_base + c1 * 17u + r] = select(0.0, 1.0, r == c1);
            }
        }
    }
    workgroupBarrier();

    // 2. Hestenes One-Sided Parallel Cyclic Jacobi sweeps on unit-scaled matrix
    let sweeps = params.sweeps;
    for (var sw = 0u; sw < sweeps; sw = sw + 1u) {
        for (var round = 0u; round < 15u; round = round + 1u) {
            if (valid && mat_scale > 0.0) {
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

                if (gamma * gamma > 1e-16 * alpha * beta) {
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

    // 3. Compute scaled singular values sigma_j = ||U[:, j]||_2
    if (valid) {
        for (var half = 0u; half < 2u; half = half + 1u) {
            let col = pair + half * 8u;
            let c_off = s_base + col * 17u;
            var n2 = 0.0;
            if (mat_scale > 0.0) {
                for (var r = 0u; r < 16u; r = r + 1u) {
                    let v = Us[c_off + r];
                    n2 = fma(v, v, n2);
                }
            }
            svals[e_base + col] = sqrt(n2);
            sperm[e_base + col] = col;
        }
    }
    workgroupBarrier();

    // 4. Sort singular values descending (1 thread per matrix)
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

    // 5. Normalize full-rank columns using relative threshold (scale-invariant!)
    let s_max = select(0.0, svals[e_base], valid);
    let rank_tol = max(s_max * 1e-7, 1e-30);
    if (valid && mat_scale > 0.0) {
        for (var half = 0u; half < 2u; half = half + 1u) {
            let k = pair + half * 8u;
            let sig = svals[e_base + k];
            if (sig > rank_tol) {
                let c_off = s_base + sperm[e_base + k] * 17u;
                let inv_s = 1.0 / sig;
                for (var r = 0u; r < 16u; r = r + 1u) {
                    Us[c_off + r] = Us[c_off + r] * inv_s;
                }
            }
        }
    }
    workgroupBarrier();

    // 6. Orthonormal null-space completion in U for rank-deficient matrices (zero cost when full rank!)
    if (valid && pair == 0u && mat_scale > 0.0 && svals[e_base + 15u] <= rank_tol) {
        var rank: u32 = 0u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            if (svals[e_base + k] > rank_tol) { rank = k + 1u; }
        }
        for (var k = rank; k < 16u; k = k + 1u) {
            let dst_off = s_base + sperm[e_base + k] * 17u;
            var best_w: array<f32, 16>;
            var best_nrm = -1.0;
            for (var b = 0u; b < 16u; b = b + 1u) {
                var w: array<f32, 16>;
                for (var r = 0u; r < 16u; r = r + 1u) { w[r] = select(0.0, 1.0, r == b); }
                for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
                    for (var j = 0u; j < k; j = j + 1u) {
                        let q_off = s_base + sperm[e_base + j] * 17u;
                        var dot_qw = 0.0;
                        for (var r = 0u; r < 16u; r = r + 1u) { dot_qw = fma(Us[q_off + r], w[r], dot_qw); }
                        for (var r = 0u; r < 16u; r = r + 1u) { w[r] = fma(-dot_qw, Us[q_off + r], w[r]); }
                    }
                }
                var n2 = 0.0;
                for (var r = 0u; r < 16u; r = r + 1u) { n2 = fma(w[r], w[r], n2); }
                let nrm = sqrt(n2);
                if (nrm > best_nrm) {
                    best_nrm = nrm;
                    best_w = w;
                    if (nrm > 0.5) { break; }
                }
            }
            let inv_n = select(0.0, 1.0 / best_nrm, best_nrm > 1e-12);
            for (var r = 0u; r < 16u; r = r + 1u) {
                Us[dst_off + r] = best_w[r] * inv_n;
            }
        }
    }
    workgroupBarrier();

    // 7. Normalize V columns (removes accumulated Givens drift) and write back unscaled S, U, V
    if (valid) {
        let c0 = pair;
        let c1 = pair + 8u;
        S_out[mat_idx * 16u + c0] = svals[e_base + c0] * mat_scale;
        S_out[mat_idx * 16u + c1] = svals[e_base + c1] * mat_scale;
        let p0 = sperm[e_base + c0];
        let p1 = sperm[e_base + c1];
        var vn0 = 0.0;
        var vn1 = 0.0;
        for (var r = 0u; r < 16u; r = r + 1u) {
            let v0 = Vs[s_base + p0 * 17u + r];
            let v1 = Vs[s_base + p1 * 17u + r];
            vn0 = fma(v0, v0, vn0);
            vn1 = fma(v1, v1, vn1);
        }
        let iv0 = select(1.0, inverseSqrt(vn0), vn0 > 0.0);
        let iv1 = select(1.0, inverseSqrt(vn1), vn1 > 0.0);
        for (var r = 0u; r < 16u; r = r + 1u) {
            U_out[g_base + r * 16u + c0] = Us[s_base + p0 * 17u + r];
            U_out[g_base + r * 16u + c1] = Us[s_base + p1 * 17u + r];
            V_out[g_base + r * 16u + c0] = Vs[s_base + p0 * 17u + r] * iv0;
            V_out[g_base + r * 16u + c1] = Vs[s_base + p1 * 17u + r] * iv1;
        }
    }
}
