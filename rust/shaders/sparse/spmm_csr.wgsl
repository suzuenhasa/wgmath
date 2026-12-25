// ============================================================================
// wgSPARSE Tier 1 — High-Throughput CSR x Dense `SpMM` (C = A * B)
// ============================================================================
// The core primitive for Graph Neural Networks (GNNs) & Multi-RHS PDE solvers!
// Architecture: 1 warp (32 threads) per sparse row (8 rows per 256-thread WG).
//   - All 32 warp lanes share identical `col_idx[p]` & `vals[p]` (100% L1
//     warp broadcast, ZERO shared memory overhead, ZERO barrier stalls!)
//   - All 32 lanes read contiguous `B[col * N + lane]` in ONE 128-byte
//     coalesced transaction and write `C[row * N + lane]` 100% coalesced!
// ============================================================================

struct SpmmParams {
    rows: u32,
    N: u32,      // dense RHS columns (e.g. 32, 64, 128)
    alpha: f32,
    beta: f32,
}

@group(0) @binding(0) var<uniform> params: SpmmParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<f32>;
@group(0) @binding(4) var<storage, read> B: array<f32>;        // K x N row-major
@group(0) @binding(5) var<storage, read_write> C: array<f32>;  // rows x N row-major

@compute @workgroup_size(32, 8)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lane = lid.x;         // 0..31 along dense columns N
    let r_loc = lid.y;        // 0..7 row within workgroup
    let row = wg_id.x * 8u + r_loc;
    let col = wg_id.y * 32u + lane;
    let N = params.N;

    if (row >= params.rows || col >= N) {
        return;
    }

    let start = row_ptr[row];
    let end = row_ptr[row + 1u];
    var acc = 0.0;
    for (var p = start; p < end; p = p + 1u) {
        let c = col_idx[p];
        let v = vals[p];
        acc = fma(v, B[c * N + col], acc);
    }

    let out_idx = row * N + col;
    if (params.beta == 0.0) {
        C[out_idx] = params.alpha * acc;
    } else {
        C[out_idx] = fma(params.alpha, acc, params.beta * C[out_idx]);
    }
}
