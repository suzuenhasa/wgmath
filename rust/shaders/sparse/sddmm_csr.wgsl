// ============================================================================
// wgSPARSE Tier 2 — Sampled Dense-Dense Matrix Multiply (`SDDMM`, CSR Mask)
// ============================================================================
// Computes `C_val[p] = alpha * dot(A[row, 0..K-1], B[col_idx[p], 0..K-1]) + beta * C_val[p]`
// for every sparse edge p in CSR mask S!
// The exact core kernel powering Sparse Transformers & Graph Attention (GAT)!
//
// Register-reusing vec4<f32> design (K = 32 -> 8 vec4<f32>s!):
//   - 1 thread per sparse row loads A[row, 0..31] ONCE into 8 vec4 registers
//   - Reuses A across ALL edges of row r -> ~7x VRAM bandwidth reduction for A!
// ============================================================================

struct SddmmParams {
    rows: u32,
    K_vec4: u32, // K / 4 (e.g. 8 for K = 32)
    alpha: f32,
    beta: f32,
}

@group(0) @binding(0) var<uniform> params: SddmmParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> A: array<vec4<f32>>;         // rows x K_vec4
@group(0) @binding(4) var<storage, read> B: array<vec4<f32>>;         // cols x K_vec4
@group(0) @binding(5) var<storage, read_write> C_vals: array<f32>;    // nnz

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let rows = params.rows;
    let K4 = params.K_vec4;
    let stride = num_wg.x * 256u;
    let alpha = params.alpha;
    let beta = params.beta;

    var r = gid.x;
    loop {
        if (r >= rows) { break; }
        let p_start = row_ptr[r];
        let p_end = row_ptr[r + 1u];
        let a_base = r * K4;

        // Fast register-resident path for K = 32 (K4 == 8): loads A[r] ONCE for all edges!
        if (K4 == 8u) {
            let a0 = A[a_base + 0u]; let a1 = A[a_base + 1u];
            let a2 = A[a_base + 2u]; let a3 = A[a_base + 3u];
            let a4 = A[a_base + 4u]; let a5 = A[a_base + 5u];
            let a6 = A[a_base + 6u]; let a7 = A[a_base + 7u];

            for (var p = p_start; p < p_end; p = p + 1u) {
                let b_base = col_idx[p] * 8u;
                var d = dot(a0, B[b_base + 0u]) + dot(a1, B[b_base + 1u])
                      + dot(a2, B[b_base + 2u]) + dot(a3, B[b_base + 3u])
                      + dot(a4, B[b_base + 4u]) + dot(a5, B[b_base + 5u])
                      + dot(a6, B[b_base + 6u]) + dot(a7, B[b_base + 7u]);
                if (beta == 0.0) {
                    C_vals[p] = alpha * d;
                } else {
                    C_vals[p] = fma(alpha, d, beta * C_vals[p]);
                }
            }
        } else {
            for (var p = p_start; p < p_end; p = p + 1u) {
                let b_base = col_idx[p] * K4;
                var d = 0.0;
                for (var k = 0u; k < K4; k = k + 1u) {
                    d = d + dot(A[a_base + k], B[b_base + k]);
                }
                if (beta == 0.0) {
                    C_vals[p] = alpha * d;
                } else {
                    C_vals[p] = fma(alpha, d, beta * C_vals[p]);
                }
            }
        }
        r = r + stride;
    }
}
