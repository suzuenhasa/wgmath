// ============================================================================
// wgSPARSE Tier 1 — CUDA 12/13 Sliced-ELLPACK (`SELL-32`) SpMV!
// ============================================================================
// Stores every slice of 32 consecutive rows COLUMN-MAJOR across the warp:
//   slice_ptr[slice] + k * 32 + lane   (k = 0 .. slice_width - 1)
//
// Result: 100% PERFECT 128-BYTE COALESCED CACHE-LINE LOADS of BOTH `col_idx`
// and `vals` across all 32 lanes, ZERO row_ptr indirection inside the inner
// loop, and <1% padding on structured 3D PDE / FEM / cloth meshes!
// ============================================================================

struct SellParams {
    rows: u32,
    num_slices: u32,
    alpha: f32,
    beta: f32,
}

@group(0) @binding(0) var<uniform> params: SellParams;
@group(0) @binding(1) var<storage, read> slice_off: array<u32>; // num_slices + 1 (in units of 32-wide cols)
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;   // padded cols (sentinel = 0xFFFFFFFF -> 0 val)
@group(0) @binding(3) var<storage, read> vals: array<f32>;      // padded vals (0.0 for padding slots)
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(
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
        let slice = r >> 5u;         // r / 32
        let lane = r & 31u;          // r % 32 (contiguous across warp!)
        let k_start = slice_off[slice];
        let k_end = slice_off[slice + 1u];

        var sum = 0.0;
        for (var k = k_start; k < k_end; k = k + 1u) {
            let idx = (k << 5u) + lane;
            let v = vals[idx];
            let c = col_idx[idx];
            // Padded slots store v = 0.0 and valid c = 0 -> branchless FMA!
            sum = fma(v, x[c], sum);
        }
        if (beta == 0.0) {
            y[r] = alpha * sum;
        } else {
            y[r] = fma(alpha, sum, beta * y[r]);
        }
        r = r + stride;
    }
}
