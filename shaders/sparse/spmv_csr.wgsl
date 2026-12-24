// ============================================================================
// wgSPARSE Tier 1 — High-Throughput CSR SpMV (y = alpha * A * x + beta * y)
// ============================================================================
// Provides TWO entry points:
//   1. `spmv_csr_scalar`: 1 thread/row, optimal for PDE / FEM / cloth meshes
//      with short uniform rows (nnz/row <= 16), grid-stride coalesced.
//   2. `spmv_csr_vec8`:   8 threads/row with workgroup tree reduction, optimal
//      for denser / irregular graph rows (nnz/row > 16).
// ============================================================================

struct SpmvParams {
    rows: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: SpmvParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn spmv_csr_scalar(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let rows = params.rows;
    let stride = num_wg.x * 256u;
    let alpha = params.alpha;
    let beta = params.beta;

    var r = gid.x;
    loop {
        if (r >= rows) { break; }
        let start = row_ptr[r];
        let end = row_ptr[r + 1u];
        var sum = 0.0;
        for (var p = start; p < end; p = p + 1u) {
            sum = fma(vals[p], x[col_idx[p]], sum);
        }
        if (beta == 0.0) {
            y[r] = alpha * sum;
        } else {
            y[r] = fma(alpha, sum, beta * y[r]);
        }
        r = r + stride;
    }
}

var<workgroup> v_red: array<f32, 256>;

@compute @workgroup_size(256)
fn spmv_csr_vec8(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let lane = tid & 7u;       // 0..7 within 8-thread row team
    let r_loc = tid >> 3u;     // 0..31 rows per workgroup
    let r = wg_id.x * 32u + r_loc;

    var sum = 0.0;
    if (r < params.rows) {
        let start = row_ptr[r];
        let end = row_ptr[r + 1u];
        var p = start + lane;
        loop {
            if (p >= end) { break; }
            sum = fma(vals[p], x[col_idx[p]], sum);
            p = p + 8u;
        }
    }
    v_red[tid] = sum;
    workgroupBarrier();

    if (lane < 4u) { v_red[tid] = v_red[tid] + v_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { v_red[tid] = v_red[tid] + v_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && r < params.rows) {
        let total = v_red[tid] + v_red[tid + 1u];
        if (params.beta == 0.0) {
            y[r] = params.alpha * total;
        } else {
            y[r] = fma(params.alpha, total, params.beta * y[r]);
        }
    }
}
