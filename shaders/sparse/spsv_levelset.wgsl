// ============================================================================
// wgSPARSE Tier 2 — 100% Deadlock-Free Topological Level-Set `SpSV`
// ============================================================================
// Solves sparse triangular systems `L x = b` (`spsv_lower`) and `U x = b`
// (`spsv_upper`, where U = L^T in CSR) across topological dependency waves.
//
// ZERO cross-workgroup atomic spin-waits -> 100% deadlock-free on NVIDIA,
// AMD, Intel, AND Apple Silicon Metal!
// Uses WebGPU dynamic uniform buffer offsets (256-byte aligned) so ALL 190+
// waves share ONE single uniform buffer and ONE single GPUBindGroup!
// ============================================================================

struct LevelParams {
    level_start: u32,
    level_count: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: LevelParams;
@group(0) @binding(1) var<storage, read> level_rows: array<u32>; // rows grouped by topological level
@group(0) @binding(2) var<storage, read> row_ptr: array<u32>;    // lower-CSR (or upper-CSR)
@group(0) @binding(3) var<storage, read> col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> vals: array<f32>;
@group(0) @binding(5) var<storage, read> rhs: array<f32>;
@group(0) @binding(6) var<storage, read_write> x: array<f32>;

// Lower triangular solve L * x = rhs (diagonal is the LAST entry of each sorted row!)
@compute @workgroup_size(256)
fn spsv_lower(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.level_count) {
        return;
    }
    let r = level_rows[params.level_start + idx];
    let p_start = row_ptr[r];
    let p_end = row_ptr[r + 1u];
    let p_diag = p_end - 1u;

    var sum = rhs[r];
    for (var p = p_start; p < p_diag; p = p + 1u) {
        sum = fma(-vals[p], x[col_idx[p]], sum);
    }
    x[r] = sum / vals[p_diag];
}

// Upper triangular solve U * x = rhs (diagonal is the FIRST entry of each sorted row!)
@compute @workgroup_size(256)
fn spsv_upper(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.level_count) {
        return;
    }
    let r = level_rows[params.level_start + idx];
    let p_start = row_ptr[r];
    let p_end = row_ptr[r + 1u];

    var sum = rhs[r];
    for (var p = p_start + 1u; p < p_end; p = p + 1u) {
        sum = fma(-vals[p], x[col_idx[p]], sum);
    }
    x[r] = sum / vals[p_start];
}
