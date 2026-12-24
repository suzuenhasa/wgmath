// ============================================================================
// wgSPARSE Tier 2 — Block-Sparse Row `BSR 3x3` SpMV (3D FEA / Elasticity / Robotics)
// ============================================================================
// Computes y = alpha * A_bsr * x + beta * y where A consists of dense 3x3 blocks
// (row-major 9 floats per block, 1 column index per 9 floats -> 9x less index
// traffic and ~38% lower total memory footprint than scalar CSR!).
// Each thread processes 1 block-row (3 DOFs simultaneously), reusing loaded
// vec3<f32> of x across all 3 rows of every 3x3 block!
// ============================================================================

struct BsrParams {
    block_rows: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: BsrParams;
@group(0) @binding(1) var<storage, read> bsr_row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> bsr_col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> bsr_vals: array<f32>; // 9 * nnz_blocks (row-major 3x3 each)
@group(0) @binding(4) var<storage, read> x: array<f32>;        // 3 * block_cols
@group(0) @binding(5) var<storage, read_write> y: array<f32>;  // 3 * block_rows

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let brows = params.block_rows;
    let stride = num_wg.x * 256u;
    let alpha = params.alpha;
    let beta = params.beta;

    var br = gid.x;
    loop {
        if (br >= brows) { break; }
        let p_start = bsr_row_ptr[br];
        let p_end = bsr_row_ptr[br + 1u];

        var acc = vec3<f32>(0.0, 0.0, 0.0);
        for (var p = p_start; p < p_end; p = p + 1u) {
            let bc = bsr_col_idx[p] * 3u;
            let xv = vec3<f32>(x[bc], x[bc + 1u], x[bc + 2u]);
            let vbase = p * 9u;
            let r0 = vec3<f32>(bsr_vals[vbase + 0u], bsr_vals[vbase + 1u], bsr_vals[vbase + 2u]);
            let r1 = vec3<f32>(bsr_vals[vbase + 3u], bsr_vals[vbase + 4u], bsr_vals[vbase + 5u]);
            let r2 = vec3<f32>(bsr_vals[vbase + 6u], bsr_vals[vbase + 7u], bsr_vals[vbase + 8u]);
            acc.x = acc.x + dot(r0, xv);
            acc.y = acc.y + dot(r1, xv);
            acc.z = acc.z + dot(r2, xv);
        }

        let yo = br * 3u;
        if (beta == 0.0) {
            y[yo + 0u] = alpha * acc.x;
            y[yo + 1u] = alpha * acc.y;
            y[yo + 2u] = alpha * acc.z;
        } else {
            y[yo + 0u] = fma(alpha, acc.x, beta * y[yo + 0u]);
            y[yo + 1u] = fma(alpha, acc.y, beta * y[yo + 1u]);
            y[yo + 2u] = fma(alpha, acc.z, beta * y[yo + 2u]);
        }
        br = br + stride;
    }
}
