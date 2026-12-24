// ============================================================================
// wgBLAS-core — SGEMM v0 Naive Baseline ("What Standard Tutorials Write")
// C = alpha * A * B + beta * C  (Row-Major M x K times K x N -> M x N)
// 1 thread per output element, uncached global memory reads (~150-400 GFLOPS).
// ============================================================================

struct GemmParams {
    M: u32,
    N: u32,
    K: u32,
    ldA: u32,
    ldB: u32,
    ldC: u32,
    offA: u32,
    offB: u32,
    offC: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= params.M || col >= params.N) {
        return;
    }

    var acc = 0.0;
    let a_row = params.offA + row * params.ldA;
    let b_col = params.offB + col;
    let ldB = params.ldB;
    let K = params.K;

    for (var k = 0u; k < K; k = k + 1u) {
        acc = fma(A[a_row + k], B[b_col + k * ldB], acc);
    }

    let c_idx = params.offC + row * params.ldC + col;
    if (params.beta == 0.0) {
        C[c_idx] = params.alpha * acc;
    } else {
        C[c_idx] = params.alpha * acc + params.beta * C[c_idx];
    }
}
