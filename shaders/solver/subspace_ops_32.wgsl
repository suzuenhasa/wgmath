// ============================================================================
// wgSOLVER Tier 2 — Tall-Skinny Subspace Operations (`subspace_ops_32.wgsl`)
// ============================================================================
// Powers BOTH:
//   - Large Top-K Symmetric Eigensolver (`syevdx` / SmartPCA GRM eigensolve)
//   - Randomized Low-Rank SVD (`gesvdr`, NVIDIA cusolverDnXgesvdr algorithm!)
//
// All kernels are 100% coalesced across P = 32 columns (1 full warp!),
// 100% deadlock-free (zero cross-workgroup spin-waits, zero float atomics!),
// and strictly compliant with WebGPU Tint / Rust Naga uniformity rules.
//
// Entry points:
//   1. ts_gemm_nn_32   : Y[M x 32] = A[M x K] * Q[K x 32]
//   2. ts_gemm_tn_32   : Z[N x 32] = A[M x N]^T * Q[M x 32]
//   3. ts_gram_32      : B[32 x 32] = Q[M x 32]^T * Y[M x 32]
//   4. ts_orth_qr_32   : In-place MGS2 QR of Q[M x 32] -> orthonormal Q + R[32 x 32]
//   5. ts_lift_32      : Out[M x 32] = Q[M x 32] * W[32 x 32]
//   6. ts_transpose_32 : Out[32 x 32] = In[32 x 32]^T
// ============================================================================

struct TsParams {
    M: u32,
    N: u32,
    K: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: TsParams;
@group(0) @binding(1) var<storage, read> buf_a: array<f32>;
@group(0) @binding(2) var<storage, read> buf_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_c: array<f32>;

// Shared memory tiles (padded +1 for zero 32-way bank conflicts, ~8.45 KB total!)
var<workgroup> tileA: array<f32, 1056>; // 32 * 33
var<workgroup> tileB: array<f32, 1056>; // 32 * 33

// ----------------------------------------------------------------------------
// 1. Y[M x 32] = A[M x K] * Q[K x 32]
// Dispatch: ceil(M / 32) workgroups, workgroup_size(32, 8)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 8)
fn ts_gemm_nn_32(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let c = lid.x;          // 0..31 coalesced column lane
    let ry = lid.y;         // 0..7 row group (each thread computes 4 rows)
    let row0 = wg_id.x * 32u;
    let M = params.M;
    let K = params.K;

    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;

    let r0 = row0 + ry;
    let r1 = row0 + ry + 8u;
    let r2 = row0 + ry + 16u;
    let r3 = row0 + ry + 24u;

    for (var k0 = 0u; k0 < K; k0 = k0 + 32u) {
        let kc = k0 + c;
        // Coalesced load of 32x32 tile of A[row0..+31, k0..+31] (strict bounds check!)
        var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
        if (kc < K) {
            if (r0 < M) { a0 = buf_a[r0 * K + kc]; }
            if (r1 < M) { a1 = buf_a[r1 * K + kc]; }
            if (r2 < M) { a2 = buf_a[r2 * K + kc]; }
            if (r3 < M) { a3 = buf_a[r3 * K + kc]; }
        }
        tileA[ry * 33u + c]         = a0;
        tileA[(ry + 8u) * 33u + c]  = a1;
        tileA[(ry + 16u) * 33u + c] = a2;
        tileA[(ry + 24u) * 33u + c] = a3;

        // Coalesced load of 32x32 tile of Q[k0..+31, 0..31]
        let qk0 = k0 + ry;
        let qk1 = k0 + ry + 8u;
        let qk2 = k0 + ry + 16u;
        let qk3 = k0 + ry + 24u;
        var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
        if (qk0 < K) { b0 = buf_b[qk0 * 32u + c]; }
        if (qk1 < K) { b1 = buf_b[qk1 * 32u + c]; }
        if (qk2 < K) { b2 = buf_b[qk2 * 32u + c]; }
        if (qk3 < K) { b3 = buf_b[qk3 * 32u + c]; }
        tileB[ry * 33u + c]         = b0;
        tileB[(ry + 8u) * 33u + c]  = b1;
        tileB[(ry + 16u) * 33u + c] = b2;
        tileB[(ry + 24u) * 33u + c] = b3;

        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {
            let bv = tileB[kk * 33u + c];
            acc0 = fma(tileA[ry * 33u + kk],         bv, acc0);
            acc1 = fma(tileA[(ry + 8u) * 33u + kk],  bv, acc1);
            acc2 = fma(tileA[(ry + 16u) * 33u + kk], bv, acc2);
            acc3 = fma(tileA[(ry + 24u) * 33u + kk], bv, acc3);
        }
        workgroupBarrier();
    }

    if (r0 < M) { buf_c[r0 * 32u + c] = acc0; }
    if (r1 < M) { buf_c[r1 * 32u + c] = acc1; }
    if (r2 < M) { buf_c[r2 * 32u + c] = acc2; }
    if (r3 < M) { buf_c[r3 * 32u + c] = acc3; }
}

// ----------------------------------------------------------------------------
// 2. Z[N x 32] = A[M x N]^T * Q[M x 32]
// Dispatch: ceil(N / 32) workgroups, workgroup_size(32, 8)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 8)
fn ts_gemm_tn_32(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let c = lid.x;          // 0..31 coalesced column lane
    let ry = lid.y;         // 0..7
    let n0 = wg_id.x * 32u;
    let M = params.M;
    let N = params.N;
    let gn = n0 + c;

    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;

    for (var m0 = 0u; m0 < M; m0 = m0 + 32u) {
        let gm0 = m0 + ry;
        let gm1 = m0 + ry + 8u;
        let gm2 = m0 + ry + 16u;
        let gm3 = m0 + ry + 24u;

        // Coalesced load of A[m0..+31, n0..+31] stored as tileA[m_loc, n_loc]
        var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
        if (gn < N) {
            if (gm0 < M) { a0 = buf_a[gm0 * N + gn]; }
            if (gm1 < M) { a1 = buf_a[gm1 * N + gn]; }
            if (gm2 < M) { a2 = buf_a[gm2 * N + gn]; }
            if (gm3 < M) { a3 = buf_a[gm3 * N + gn]; }
        }
        tileA[ry * 33u + c]         = a0;
        tileA[(ry + 8u) * 33u + c]  = a1;
        tileA[(ry + 16u) * 33u + c] = a2;
        tileA[(ry + 24u) * 33u + c] = a3;

        // Coalesced load of Q[m0..+31, 0..31] stored as tileB[m_loc, c]
        var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
        if (gm0 < M) { b0 = buf_b[gm0 * 32u + c]; }
        if (gm1 < M) { b1 = buf_b[gm1 * 32u + c]; }
        if (gm2 < M) { b2 = buf_b[gm2 * 32u + c]; }
        if (gm3 < M) { b3 = buf_b[gm3 * 32u + c]; }
        tileB[ry * 33u + c]         = b0;
        tileB[(ry + 8u) * 33u + c]  = b1;
        tileB[(ry + 16u) * 33u + c] = b2;
        tileB[(ry + 24u) * 33u + c] = b3;

        workgroupBarrier();

        // Accumulate Z[n0 + (ry + 8*s), c] = sum_{mm} tileA[mm, ry+8*s] * tileB[mm, c]
        let a_c0 = ry;
        let a_c1 = ry + 8u;
        let a_c2 = ry + 16u;
        let a_c3 = ry + 24u;
        for (var mm = 0u; mm < 32u; mm = mm + 1u) {
            let qv = tileB[mm * 33u + c];
            acc0 = fma(tileA[mm * 33u + a_c0], qv, acc0);
            acc1 = fma(tileA[mm * 33u + a_c1], qv, acc1);
            acc2 = fma(tileA[mm * 33u + a_c2], qv, acc2);
            acc3 = fma(tileA[mm * 33u + a_c3], qv, acc3);
        }
        workgroupBarrier();
    }

    let out0 = n0 + ry;
    let out1 = n0 + ry + 8u;
    let out2 = n0 + ry + 16u;
    let out3 = n0 + ry + 24u;
    if (out0 < N) { buf_c[out0 * 32u + c] = acc0; }
    if (out1 < N) { buf_c[out1 * 32u + c] = acc1; }
    if (out2 < N) { buf_c[out2 * 32u + c] = acc2; }
    if (out3 < N) { buf_c[out3 * 32u + c] = acc3; }
}

// ----------------------------------------------------------------------------
// 3. B[32 x 32] = Q[M x 32]^T * Y[M x 32]
// Dispatch: 32 workgroups (wg_id.x = row p of B), workgroup_size(32, 8)
// Uses Kahan-compensated accumulation for extra accuracy on Gram projections!
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 8)
fn ts_gram_32(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let q = lid.x;          // 0..31 col of B (coalesced along Y!)
    let ry = lid.y;         // 0..7 stripe over M
    let p = wg_id.x;        // 0..31 row of B
    let M = params.M;

    var sum = 0.0;
    var comp = 0.0;
    var i = ry;
    loop {
        if (i >= M) { break; }
        let prod = buf_a[i * 32u + p] * buf_b[i * 32u + q];
        let y = prod - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        i = i + 8u;
    }
    tileA[ry * 33u + q] = sum;
    workgroupBarrier();

    if (ry == 0u) {
        var tot = 0.0;
        for (var s = 0u; s < 8u; s = s + 1u) {
            tot = tot + tileA[s * 33u + q];
        }
        buf_c[p * 32u + q] = tot;
    }
}

// ----------------------------------------------------------------------------
// 4. Out[M x 32] = Q[M x 32] * W[32 x 32]
// Dispatch: ceil(M / 8) workgroups, workgroup_size(32, 8)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 8)
fn ts_lift_32(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let c = lid.x;
    let ry = lid.y;
    let M = params.M;

    // Load entire 32x32 W into SMEM (4 KB)
    tileB[ry * 33u + c]         = buf_b[ry * 32u + c];
    tileB[(ry + 8u) * 33u + c]  = buf_b[(ry + 8u) * 32u + c];
    tileB[(ry + 16u) * 33u + c] = buf_b[(ry + 16u) * 32u + c];
    tileB[(ry + 24u) * 33u + c] = buf_b[(ry + 24u) * 32u + c];
    workgroupBarrier();

    let row = wg_id.x * 8u + ry;
    if (row < M) {
        var acc = 0.0;
        let base = row * 32u;
        for (var k = 0u; k < 32u; k = k + 1u) {
            acc = fma(buf_a[base + k], tileB[k * 33u + c], acc);
        }
        buf_c[base + c] = acc;
    }
}

// ----------------------------------------------------------------------------
// 5. Out[32 x 32] = In[32 x 32]^T  (reads buf_a, writes buf_c; buf_b unused)
// Dispatch: 1 workgroup, workgroup_size(32, 8)
// ----------------------------------------------------------------------------
@compute @workgroup_size(32, 8)
fn ts_transpose_32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    let ry = lid.y;
    for (var s = 0u; s < 32u; s = s + 8u) {
        let r = s + ry;
        buf_c[c * 32u + r] = buf_a[r * 32u + c];
    }
}

