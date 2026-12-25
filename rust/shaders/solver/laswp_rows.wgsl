// ============================================================================
// wgBLAS / wgSOLVER — Row Permutation Kernel (`laswp_rows`)
// Applies `nb` sequential row swaps `ipiv[j .. j+nb-1]` to ALL columns
// outside the current LU panel (`col < j || col >= j + nb`).
// 1 thread per column -> 100% coalesced across all columns!
// ============================================================================

struct LaswpParams {
    N: u32,
    ldA: u32,
    j: u32,
    nb: u32,
}

@group(0) @binding(0) var<uniform> params: LaswpParams;
@group(0) @binding(1) var<storage, read> ipiv: array<u32>;
@group(0) @binding(2) var<storage, read_write> A: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let N = params.N;
    let j = params.j;
    let nb = params.nb;
    if (col >= N || (col >= j && col < j + nb)) {
        return;
    }

    let ldA = params.ldA;
    for (var k = 0u; k < nb; k = k + 1u) {
        let r1 = j + k;
        let r2 = ipiv[r1];
        if (r2 != r1) {
            let i1 = r1 * ldA + col;
            let i2 = r2 * ldA + col;
            let tmp = A[i1];
            A[i1] = A[i2];
            A[i2] = tmp;
        }
    }
}
