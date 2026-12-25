// ============================================================================
// wgSOLVER Tier 2 — Exact 32x32 One-Sided Jacobi SVD (`gesvdj_32`)
// ============================================================================
// Computes A = U * diag(S) * V^T for a 32x32 matrix inside ONE 32-thread warp
// workgroup using Brent-Luk 31-round parallel column orthogonalization!
//   - Scale-invariant pre-normalization (handles 10^-30 .. 10^+30 matrices)
//   - DGKS Modified Gram-Schmidt orthonormal null-space completion for U on
//     rank-deficient matrices (||U^T U - I|| < 1e-6 even with zero singular values!)
//   - Sorts singular values S DESCENDING (exact LAPACK / cuSOLVER order!)
//   - Total SMEM: ~8.8 KB (<= 16 KiB WebGPU baseline safe!)
// ============================================================================

struct Svd32Params {
    sweeps: u32,   // default 10
    n_active: u32, // 0 or 32 = full 32x32; 1..31 = exact top-left n_active x n_active SVD (no zero-padding leakage!)
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Svd32Params;
@group(0) @binding(1) var<storage, read> A_in: array<f32>;        // 32 x 32
@group(0) @binding(2) var<storage, read_write> U_out: array<f32>; // 32 x 32
@group(0) @binding(3) var<storage, read_write> S_out: array<f32>; // 32 (descending)
@group(0) @binding(4) var<storage, read_write> V_out: array<f32>; // 32 x 32

var<workgroup> As: array<f32, 1056>; // 32 * 33
var<workgroup> Vs: array<f32, 1056>; // 32 * 33
var<workgroup> rr: array<u32, 32>;
var<workgroup> rot_p: array<u32, 16>;
var<workgroup> rot_q: array<u32, 16>;
var<workgroup> rot_c: array<f32, 16>;
var<workgroup> rot_s: array<f32, 16>;
var<workgroup> svals: array<f32, 32>;
var<workgroup> sperm: array<u32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let n_act = select(min(params.n_active, 32u), 32u, params.n_active == 0u);
    rr[lane] = lane;

    // 1. Load active n_act x n_act block of A_in and compute max|A| for scale-invariant normalization
    var col_max = 0.0;
    for (var r = 0u; r < 32u; r = r + 1u) {
        let active_elem = (r < n_act) && (lane < n_act);
        let av = select(0.0, A_in[r * 32u + lane], active_elem);
        As[r * 33u + lane] = av;
        col_max = max(col_max, abs(av));
        Vs[r * 33u + lane] = select(0.0, 1.0, r == lane);
    }
    svals[lane] = col_max;
    workgroupBarrier();

    if (lane == 0u) {
        var mx = 0.0;
        for (var k = 0u; k < n_act; k = k + 1u) { mx = max(mx, svals[k]); }
        svals[0] = mx;
    }
    workgroupBarrier();

    let mat_scale = svals[0];
    if (mat_scale > 0.0) {
        let inv_scale = 1.0 / mat_scale;
        for (var r = 0u; r < 32u; r = r + 1u) {
            As[r * 33u + lane] = As[r * 33u + lane] * inv_scale;
        }
    } else {
        for (var r = 0u; r < 32u; r = r + 1u) {
            As[r * 33u + lane] = select(0.0, 1.0, r == lane && lane < n_act);
        }
    }
    workgroupBarrier();

    // 2. Brent-Luk one-sided Jacobi sweeps strictly on active n_act x n_act block
    let sweeps = max(params.sweeps, 1u);
    for (var sw = 0u; sw < sweeps; sw = sw + 1u) {
        for (var round = 0u; round < 31u; round = round + 1u) {
            if (lane < 16u) {
                let ia = rr[lane];
                let ib = rr[31u - lane];
                let p = min(ia, ib);
                let q = max(ia, ib);

                var c = 1.0;
                var s = 0.0;
                if (mat_scale > 0.0 && p < n_act && q < n_act) {
                    var alpha = 0.0;
                    var beta = 0.0;
                    var gamma = 0.0;
                    for (var r = 0u; r < n_act; r = r + 1u) {
                        let ap = As[r * 33u + p];
                        let aq = As[r * 33u + q];
                        alpha = fma(ap, ap, alpha);
                        beta  = fma(aq, aq, beta);
                        gamma = fma(ap, aq, gamma);
                    }
                    if (gamma * gamma > 1e-16 * alpha * beta) {
                        let zeta = (beta - alpha) / (2.0 * gamma);
                        let root = sqrt(1.0 + zeta * zeta);
                        let t = select(1.0 / (zeta + root), -1.0 / (-zeta + root), zeta < 0.0);
                        c = inverseSqrt(1.0 + t * t);
                        s = t * c;
                    }
                }
                rot_p[lane] = p;
                rot_q[lane] = q;
                rot_c[lane] = c;
                rot_s[lane] = s;
            }
            workgroupBarrier();

            if (mat_scale > 0.0 && lane < n_act) {
                let row_off = lane * 33u;
                for (var k = 0u; k < 16u; k = k + 1u) {
                    let p = rot_p[k];
                    let q = rot_q[k];
                    let c = rot_c[k];
                    let s = rot_s[k];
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
            workgroupBarrier();

            if (lane == 0u) {
                let last = rr[31u];
                for (var i = 31u; i > 1u; i = i - 1u) {
                    rr[i] = rr[i - 1u];
                }
                rr[1u] = last;
            }
            workgroupBarrier();
        }
    }

    // 3. Column norms = scaled singular values (restricted to 0..n_act-1)
    var n2 = 0.0;
    if (mat_scale > 0.0 && lane < n_act) {
        for (var r = 0u; r < n_act; r = r + 1u) {
            let v = As[r * 33u + lane];
            n2 = fma(v, v, n2);
        }
    }
    svals[lane] = select(0.0, sqrt(n2), lane < n_act);
    sperm[lane] = lane;
    workgroupBarrier();

    // 4. Sort active singular values DESCENDING (never mixes inactive indices n_act..31!)
    if (lane == 0u) {
        for (var i = 0u; i < n_act; i = i + 1u) {
            var best = i;
            for (var j = i + 1u; j < n_act; j = j + 1u) {
                if (svals[j] > svals[best]) { best = j; }
            }
            if (best != i) {
                let tv = svals[i]; svals[i] = svals[best]; svals[best] = tv;
                let tp = sperm[i]; sperm[i] = sperm[best]; sperm[best] = tp;
            }
        }
    }
    workgroupBarrier();

    // 5. Normalize valid active columns using scale-relative threshold
    let s_max = svals[0];
    let rank_tol = max(s_max * 1e-7, 1e-37);
    if (lane < n_act && mat_scale > 0.0 && svals[lane] > rank_tol) {
        let col = sperm[lane];
        let inv_s = 1.0 / svals[lane];
        for (var r = 0u; r < n_act; r = r + 1u) {
            As[r * 33u + col] = As[r * 33u + col] * inv_s;
        }
    }
    workgroupBarrier();

    // 6. Orthonormal null-space completion in U strictly inside R^{n_act} for rank-deficient matrices
    if (lane == 0u && mat_scale > 0.0 && svals[n_act - 1u] <= rank_tol) {
        var rank: u32 = 0u;
        for (var k = 0u; k < n_act; k = k + 1u) {
            if (svals[k] > rank_tol) { rank = k + 1u; }
        }
        for (var k = rank; k < n_act; k = k + 1u) {
            let dst_col = sperm[k];
            var best_w: array<f32, 32>;
            var best_nrm = -1.0;
            for (var b = 0u; b < n_act; b = b + 1u) {
                var w: array<f32, 32>;
                for (var r = 0u; r < n_act; r = r + 1u) { w[r] = select(0.0, 1.0, r == b); }
                for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
                    for (var j = 0u; j < k; j = j + 1u) {
                        let q_col = sperm[j];
                        var dot_qw = 0.0;
                        for (var r = 0u; r < n_act; r = r + 1u) { dot_qw = fma(As[r * 33u + q_col], w[r], dot_qw); }
                        for (var r = 0u; r < n_act; r = r + 1u) { w[r] = fma(-dot_qw, As[r * 33u + q_col], w[r]); }
                    }
                }
                var n2_w = 0.0;
                for (var r = 0u; r < n_act; r = r + 1u) { n2_w = fma(w[r], w[r], n2_w); }
                let nrm = sqrt(n2_w);
                if (nrm > best_nrm) {
                    best_nrm = nrm;
                    best_w = w;
                    if (nrm > 0.5) { break; }
                }
            }
            let inv_n = select(0.0, 1.0 / best_nrm, best_nrm > 1e-12);
            for (var r = 0u; r < n_act; r = r + 1u) {
                As[r * 33u + dst_col] = best_w[r] * inv_n;
            }
            for (var r = n_act; r < 32u; r = r + 1u) {
                As[r * 33u + dst_col] = 0.0;
            }
        }
    }
    workgroupBarrier();

    S_out[lane] = select(0.0, svals[lane] * mat_scale, lane < n_act);
    let src_col = sperm[lane];
    var vn2 = 0.0;
    for (var r = 0u; r < 32u; r = r + 1u) {
        let vv = Vs[r * 33u + src_col];
        vn2 = fma(vv, vv, vn2);
    }
    let inv_vn = select(1.0, inverseSqrt(vn2), vn2 > 0.0);
    for (var r = 0u; r < 32u; r = r + 1u) {
        U_out[r * 32u + lane] = As[r * 33u + src_col];
        V_out[r * 32u + lane] = Vs[r * 33u + src_col] * inv_vn;
    }
}
