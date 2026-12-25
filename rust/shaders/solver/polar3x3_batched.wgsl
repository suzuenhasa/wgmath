// ============================================================================
// wgSOLVER Day-0 Gaming Preview — Batched 3x3 Polar Decomposition (F = R * S)
// ============================================================================
// Computes the exact polar decomposition F = R * S (R orthogonal, S symmetric
// positive semi-definite) for 1,000,000+ 3x3 deformation gradients in parallel
// using pure per-thread registers and 100%-coalesced Structure-of-Arrays (SoA)
// memory layout.
//
// Algorithm:
//   - Primary path: Higham's Frobenius-scaled Newton iteration:
//       R_{k+1} = 0.5 * (gamma * R_k + (1/gamma) * R_k^{-T})
//       gamma   = (||R_k^{-1}||_F / ||R_k||_F)^(1/2)
//     Converges quadratically to full FP32 machine precision (~1e-7) in 7 steps
//     with zero branches across arbitrary rotations & aspect ratios!
//   - Degenerate fallback (|det(F)| < 1e-10): 4-tetrahedral-init Muller
//     quaternion extraction, guaranteeing zero NaNs on collapsed meshes!
//
// Memory layout (SoA, N matrices):
//   F_in:  9 * N floats (col0.x, col0.y, col0.z, col1.x, ..., col2.z)
//   R_out: 9 * N floats (same SoA layout)
//   S_out: 6 * N floats (s00, s11, s22, s01, s02, s12 symmetric upper)
// ============================================================================

struct PolarParams {
    n: u32,
    iters: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: PolarParams;
@group(0) @binding(1) var<storage, read> F_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> R_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> S_out: array<f32>;

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;
    let wx = w * x; let wy = w * y; let wz = w * z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz),       2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy),       2.0 * (yz - wx),       1.0 - 2.0 * (xx + yy)),
    );
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}

fn muller_fallback(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>) -> mat3x3<f32> {
    // Choose best canonical SO(3) seed (tetrahedral cover guarantees <= 109.5 deg)
    let t0 =  a0.x + a1.y + a2.z;
    let t1 =  a0.x - a1.y - a2.z;
    let t2 = -a0.x + a1.y - a2.z;
    let t3 = -a0.x - a1.y + a2.z;
    var q = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var best = t0;
    if (t1 > best) { best = t1; q = vec4<f32>(1.0, 0.0, 0.0, 0.0); }
    if (t2 > best) { best = t2; q = vec4<f32>(0.0, 1.0, 0.0, 0.0); }
    if (t3 > best) { q = vec4<f32>(0.0, 0.0, 1.0, 0.0); }

    for (var it = 0u; it < 16u; it = it + 1u) {
        let R = quat_to_mat3(q);
        let num = cross(R[0], a0) + cross(R[1], a1) + cross(R[2], a2);
        let den = abs(dot(R[0], a0) + dot(R[1], a1) + dot(R[2], a2)) + 1e-9;
        let omega = num / den;
        let wlen = length(omega);
        if (wlen < 1e-7) {
            break;
        }
        let ang = min(wlen, 1.2);
        let half_ang = 0.5 * ang;
        let axis = omega / wlen;
        let dq = vec4<f32>(axis * sin(half_ang), cos(half_ang));
        q = normalize(quat_mul(dq, q));
    }
    return quat_to_mat3(q);
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    let stride = num_wg.x * 256u;
    let iters = params.iters;

    var idx = gid.x;
    loop {
        if (idx >= n) {
            break;
        }

        // Coalesced SoA loads (all 32 threads in a warp read contiguous f32s!)
        let f0 = vec3<f32>(F_in[idx],          F_in[idx + n],      F_in[idx + 2u * n]);
        let f1 = vec3<f32>(F_in[idx + 3u * n], F_in[idx + 4u * n], F_in[idx + 5u * n]);
        let f2 = vec3<f32>(F_in[idx + 6u * n], F_in[idx + 7u * n], F_in[idx + 8u * n]);

        var r0 = f0;
        var r1 = f1;
        var r2 = f2;

        // Check initial determinant for degenerate/collapsed elements
        let c0_init = cross(r1, r2);
        let det_init = dot(r0, c0_init);

        if (abs(det_init) < 1e-10) {
            let Rm = muller_fallback(f0, f1, f2);
            r0 = Rm[0];
            r1 = Rm[1];
            r2 = Rm[2];
        } else {
            // Frobenius-scaled Higham Newton iteration (quadratic convergence!)
            for (var k = 0u; k < iters; k = k + 1u) {
                let c0 = cross(r1, r2);
                let c1 = cross(r2, r0);
                let c2 = cross(r0, r1);
                let det = dot(r0, c0);
                let inv_det = 1.0 / det;

                let i0 = c0 * inv_det;
                let i1 = c1 * inv_det;
                let i2 = c2 * inv_det;

                let norm2_r = dot(r0, r0) + dot(r1, r1) + dot(r2, r2);
                let norm2_i = dot(i0, i0) + dot(i1, i1) + dot(i2, i2);
                let gamma = sqrt(sqrt(norm2_i / norm2_r));
                let g_half = 0.5 * gamma;
                let ig_half = 0.5 / gamma;

                r0 = g_half * r0 + ig_half * i0;
                r1 = g_half * r1 + ig_half * i1;
                r2 = g_half * r2 + ig_half * i2;
            }
        }

        // Compute symmetric stretch S = 0.5 * (R^T F + F^T R)
        let s00 = dot(r0, f0);
        let s11 = dot(r1, f1);
        let s22 = dot(r2, f2);
        let s01 = 0.5 * (dot(r0, f1) + dot(r1, f0));
        let s02 = 0.5 * (dot(r0, f2) + dot(r2, f0));
        let s12 = 0.5 * (dot(r1, f2) + dot(r2, f1));

        // Coalesced SoA stores
        R_out[idx]          = r0.x;
        R_out[idx + n]      = r0.y;
        R_out[idx + 2u * n] = r0.z;
        R_out[idx + 3u * n] = r1.x;
        R_out[idx + 4u * n] = r1.y;
        R_out[idx + 5u * n] = r1.z;
        R_out[idx + 6u * n] = r2.x;
        R_out[idx + 7u * n] = r2.y;
        R_out[idx + 8u * n] = r2.z;

        S_out[idx]          = s00;
        S_out[idx + n]      = s11;
        S_out[idx + 2u * n] = s22;
        S_out[idx + 3u * n] = s01;
        S_out[idx + 4u * n] = s02;
        S_out[idx + 5u * n] = s12;

        idx = idx + stride;
    }
}
