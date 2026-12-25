// ============================================================================
// wgBLAS — Extended Level-1, Level-2 & Level-3 Parity (`blas_extended.wgsl`)
// Completes NVIDIA cuBLAS coverage (all strictly <= 16 KiB SMEM!):
//
// Entry points:
//   1. swap_f32      : swaps X[i] <-> Y[i]
//   2. rot_f32       : Givens plane rotation (X', Y') = (c*X + s*Y, -s*X + c*Y)
//   3. iamin_pass1   : per-WG argmin |X[i]| with deterministic smallest-index tie-break
//   4. symv_lower    : y = alpha * A_sym * x + beta * y (reads lower triangle of N x N A)
//   5. trmv_general  : y = op(A_tri) * x (all 4 uplo x trans modes + unit/non-unit diag!)
//   6. trsv_general  : solves op(A_tri) * x = b (single-WG tiled forward/back solve, N <= 2048!)
//   7. trsm_general  : solves ALL 8 side(L/R) x uplo(L/U) x trans(N/T) x diag(N/U) modes!
//   8. symm_lower    : C = alpha * A_sym * B + beta * C (left/right symmetric matmul)
//   9. trmm_general  : C = alpha * op(A_tri) * B (all 8 side/uplo/trans/diag modes)
//  10. cgemm_general : Complex FP32 GEMM C = alpha * op(A) * op(B) + beta * C (NN/NT/TN/TT!)
// ============================================================================

struct BlasExtParams {
    M: u32,
    N: u32,
    K: u32,
    ldA: u32,
    ldB: u32,
    ldC: u32,
    flags: u32, // bit0: right(1)/left(0), bit1: upper(1)/lower(0), bit2: transA(1)/no(0), bit3: unitDiag(1)/nonUnit(0), bit4: transB(1)/no(0)
    _pad: u32,
    alpha_re: f32, // alpha (or Givens c)
    alpha_im: f32, // imag alpha (or Givens s)
    beta_re: f32,
    beta_im: f32,
}

@group(0) @binding(0) var<uniform> p: BlasExtParams;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_idx: array<u32>;

var<workgroup> sm_f: array<f32, 256>;
var<workgroup> sm_u: array<u32, 256>;
var<workgroup> sm_cA: array<vec2<f32>, 256>; // 16 x 16 complex tile (2 KB)
var<workgroup> sm_cB: array<vec2<f32>, 256>; // 16 x 16 complex tile (2 KB)

// 1. SWAP: X[i] <-> Y[i] (length M)
@compute @workgroup_size(256)
fn swap_f32(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let stride = nwg.x * 256u;
    var i = gid.x;
    loop {
        if (i >= p.M) { break; }
        let t = A[i];
        A[i] = B[i];
        B[i] = t;
        i = i + stride;
    }
}

// 2. ROT: Givens plane rotation (c = alpha_re, s = alpha_im)
@compute @workgroup_size(256)
fn rot_f32(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let stride = nwg.x * 256u;
    let c = p.alpha_re;
    let s = p.alpha_im;
    var i = gid.x;
    loop {
        if (i >= p.M) { break; }
        let xi = A[i];
        let yi = B[i];
        A[i] = fma(c, xi, s * yi);
        B[i] = fma(c, yi, -s * xi);
        i = i + stride;
    }
}

// 3. IAMIN Pass 1: per-WG argmin |A[i]| (smallest index wins ties!)
@compute @workgroup_size(256)
fn iamin_pass1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = p.M;
    let stride = nwg.x * 256u;
    var best_v: f32 = 3.402823e38;
    var best_i: u32 = 0xFFFFFFFFu;
    var i = wgid.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let av = abs(A[i]);
        if (av < best_v || (av == best_v && i < best_i)) {
            best_v = av;
            best_i = i;
        }
        i = i + stride;
    }
    sm_f[lid.x] = best_v;
    sm_u[lid.x] = best_i;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let rv = sm_f[lid.x + s];
            let ri = sm_u[lid.x + s];
            let lv = sm_f[lid.x];
            let li = sm_u[lid.x];
            if (rv < lv || (rv == lv && ri < li)) {
                sm_f[lid.x] = rv;
                sm_u[lid.x] = ri;
            }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        C[wgid.x] = sm_f[0];
        out_idx[wgid.x] = sm_u[0];
    }
}

fn read_sym(r: u32, c: u32, upper: bool) -> f32 {
    if (upper) {
        let rr = min(r, c);
        let cc = max(r, c);
        return A[rr * p.ldA + cc];
    }
    let rr = max(r, c);
    let cc = min(r, c);
    return A[rr * p.ldA + cc];
}

// 4. SYMV: y[N] = alpha * A_sym[N x N] * x[N] + beta * y[N] (A=A, B=x, C=y)
@compute @workgroup_size(32, 8)
fn symv_lower(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let lane = lid.x;
    let r_loc = lid.y;
    let row = wgid.x * 8u + r_loc;
    let tid = r_loc * 32u + lane;
    let upper = (p.flags & 2u) != 0u;
    var acc = 0.0;
    if (row < p.N) {
        var col = lane;
        loop {
            if (col >= p.N) { break; }
            acc = fma(read_sym(row, col, upper), B[col], acc);
            col = col + 32u;
        }
    }
    sm_f[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { sm_f[tid] = sm_f[tid] + sm_f[tid + 16u]; } workgroupBarrier();
    if (lane < 8u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 8u]; }  workgroupBarrier();
    if (lane < 4u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 4u]; }  workgroupBarrier();
    if (lane < 2u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 2u]; }  workgroupBarrier();
    if (lane == 0u && row < p.N) {
        let sum = sm_f[tid] + sm_f[tid + 1u];
        C[row] = select(fma(p.alpha_re, sum, p.beta_re * C[row]), p.alpha_re * sum, p.beta_re == 0.0);
    }
}

fn read_tri_entry(r: u32, c: u32, upper: bool, trans: bool, unit_d: bool) -> f32 {
    // Effective matrix T = trans ? A^T : A; entry (r, c) of T is A[rr, cc]
    let rr = select(r, c, trans);
    let cc = select(c, r, trans);
    let in_tri = select(rr >= cc, rr <= cc, upper);
    if (!in_tri) { return 0.0; }
    if (unit_d && rr == cc) { return 1.0; }
    return A[rr * p.ldA + cc];
}

// 5. TRMV: y[N] = op(A_tri[N x N]) * x[N] (out-of-place: A=A, B=x, C=y)
@compute @workgroup_size(32, 8)
fn trmv_general(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let lane = lid.x;
    let r_loc = lid.y;
    let row = wgid.x * 8u + r_loc;
    let tid = r_loc * 32u + lane;
    let upper = (p.flags & 2u) != 0u;
    let trans = (p.flags & 4u) != 0u;
    let unit_d = (p.flags & 8u) != 0u;
    var acc = 0.0;
    if (row < p.N) {
        var col = lane;
        loop {
            if (col >= p.N) { break; }
            let a_rc = read_tri_entry(row, col, upper, trans, unit_d);
            acc = fma(a_rc, B[col], acc);
            col = col + 32u;
        }
    }
    sm_f[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { sm_f[tid] = sm_f[tid] + sm_f[tid + 16u]; } workgroupBarrier();
    if (lane < 8u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 8u]; }  workgroupBarrier();
    if (lane < 4u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 4u]; }  workgroupBarrier();
    if (lane < 2u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 2u]; }  workgroupBarrier();
    if (lane == 0u && row < p.N) {
        C[row] = sm_f[tid] + sm_f[tid + 1u];
    }
}

// 6. TRSV: solves op(A_tri[N x N]) * x = b (A=A, B=b, C=x; 1 workgroup of 256 threads!)
@compute @workgroup_size(256)
fn trsv_general(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let N = p.N;
    let upper = (p.flags & 2u) != 0u;
    let trans = (p.flags & 4u) != 0u;
    let unit_d = (p.flags & 8u) != 0u;
    // Effective matrix T = op(A) is upper-triangular iff (upper != trans)!
    let eff_upper = (upper != trans);

    // Copy b -> x
    var i = tid;
    loop {
        if (i >= N) { break; }
        C[i] = B[i];
        i = i + 256u;
    }
    storageBarrier();
    workgroupBarrier();

    if (!eff_upper) {
        // Forward substitution
        for (var k = 0u; k < N; k = k + 1u) {
            if (tid == 0u) {
                let diag = select(A[k * p.ldA + k], 1.0, unit_d);
                C[k] = C[k] / diag;
            }
            storageBarrier();
            workgroupBarrier();
            let xk = C[k];
            var r = k + 1u + tid;
            loop {
                if (r >= N) { break; }
                let a_rk = read_tri_entry(r, k, upper, trans, unit_d);
                C[r] = fma(-a_rk, xk, C[r]);
                r = r + 256u;
            }
            storageBarrier();
            workgroupBarrier();
        }
    } else {
        // Backward substitution
        var step = N;
        loop {
            if (step == 0u) { break; }
            let k = step - 1u;
            if (tid == 0u) {
                let diag = select(A[k * p.ldA + k], 1.0, unit_d);
                C[k] = C[k] / diag;
            }
            storageBarrier();
            workgroupBarrier();
            let xk = C[k];
            var r = tid;
            loop {
                if (r >= k) { break; }
                let a_rk = read_tri_entry(r, k, upper, trans, unit_d);
                C[r] = fma(-a_rk, xk, C[r]);
                r = r + 256u;
            }
            storageBarrier();
            workgroupBarrier();
            step = step - 1u;
        }
    }
}

// 7. General TRSM (ALL 8 side x uplo x trans x diag modes! <= 1 KB SMEM, arbitrary M x N!)
//    Left  (right=0): op(A[M x M]) * X = alpha * B[M x N]   -> 1 thread per col of X (dispatch ceil(N/256))
//    Right (right=1): X * op(A[N x N]) = alpha * B[M x N]   -> 1 thread per row of X (dispatch ceil(M/256))
//    Stores result in C (may alias B or be distinct; pass B = C for in-place!)
@compute @workgroup_size(256)
fn trsm_general(@builtin(global_invocation_id) gid: vec3<u32>) {
    let right = (p.flags & 1u) != 0u;
    let upper = (p.flags & 2u) != 0u;
    let trans = (p.flags & 4u) != 0u;
    let unit_d = (p.flags & 8u) != 0u;
    let eff_upper = (upper != trans);
    let alpha = p.alpha_re;

    if (!right) {
        let col = gid.x;
        if (col >= p.N) { return; }
        let M = p.M;
        if (!eff_upper) {
            for (var r = 0u; r < M; r = r + 1u) {
                var rhs = alpha * B[r * p.ldB + col];
                for (var k = 0u; k < r; k = k + 1u) {
                    rhs = fma(-read_tri_entry(r, k, upper, trans, unit_d), C[k * p.ldC + col], rhs);
                }
                let diag = select(A[r * p.ldA + r], 1.0, unit_d);
                C[r * p.ldC + col] = rhs / diag;
            }
        } else {
            var step = M;
            loop {
                if (step == 0u) { break; }
                let r = step - 1u;
                var rhs = alpha * B[r * p.ldB + col];
                for (var k = r + 1u; k < M; k = k + 1u) {
                    rhs = fma(-read_tri_entry(r, k, upper, trans, unit_d), C[k * p.ldC + col], rhs);
                }
                let diag = select(A[r * p.ldA + r], 1.0, unit_d);
                C[r * p.ldC + col] = rhs / diag;
                step = step - 1u;
            }
        }
    } else {
        let row = gid.x;
        if (row >= p.M) { return; }
        let N = p.N;
        // X * T = alpha * B: row_r(X) * T = alpha * row_r(B)
        // If T is upper-triangular: solve c = 0..N-1 forward (sum_{k<c} X[r,k]*T[k,c])
        // If T is lower-triangular: solve c = N-1..0 backward (sum_{k>c} X[r,k]*T[k,c])
        if (eff_upper) {
            for (var c = 0u; c < N; c = c + 1u) {
                var rhs = alpha * B[row * p.ldB + c];
                for (var k = 0u; k < c; k = k + 1u) {
                    rhs = fma(-C[row * p.ldC + k], read_tri_entry(k, c, upper, trans, unit_d), rhs);
                }
                let diag = select(A[c * p.ldA + c], 1.0, unit_d);
                C[row * p.ldC + c] = rhs / diag;
            }
        } else {
            var step = N;
            loop {
                if (step == 0u) { break; }
                let c = step - 1u;
                var rhs = alpha * B[row * p.ldB + c];
                for (var k = c + 1u; k < N; k = k + 1u) {
                    rhs = fma(-C[row * p.ldC + k], read_tri_entry(k, c, upper, trans, unit_d), rhs);
                }
                let diag = select(A[c * p.ldA + c], 1.0, unit_d);
                C[row * p.ldC + c] = rhs / diag;
                step = step - 1u;
            }
        }
    }
}

// 8. SYMM: C = alpha * A_sym * B + beta * C (left) or alpha * B * A_sym + beta * C (right)
@compute @workgroup_size(16, 16)
fn symm_lower(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= p.M || col >= p.N) { return; }
    let right = (p.flags & 1u) != 0u;
    let upper = (p.flags & 2u) != 0u;
    var acc = 0.0;
    if (!right) {
        for (var k = 0u; k < p.M; k = k + 1u) {
            acc = fma(read_sym(row, k, upper), B[k * p.ldB + col], acc);
        }
    } else {
        for (var k = 0u; k < p.N; k = k + 1u) {
            acc = fma(B[row * p.ldB + k], read_sym(k, col, upper), acc);
        }
    }
    let idx = row * p.ldC + col;
    C[idx] = select(fma(p.alpha_re, acc, p.beta_re * C[idx]), p.alpha_re * acc, p.beta_re == 0.0);
}

// 9. TRMM: C = alpha * op(A_tri) * B (left) or alpha * B * op(A_tri) (right)
@compute @workgroup_size(16, 16)
fn trmm_general(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= p.M || col >= p.N) { return; }
    let right = (p.flags & 1u) != 0u;
    let upper = (p.flags & 2u) != 0u;
    let trans = (p.flags & 4u) != 0u;
    let unit_d = (p.flags & 8u) != 0u;
    var acc = 0.0;
    if (!right) {
        for (var k = 0u; k < p.M; k = k + 1u) {
            acc = fma(read_tri_entry(row, k, upper, trans, unit_d), B[k * p.ldB + col], acc);
        }
    } else {
        for (var k = 0u; k < p.N; k = k + 1u) {
            acc = fma(B[row * p.ldB + k], read_tri_entry(k, col, upper, trans, unit_d), acc);
        }
    }
    C[row * p.ldC + col] = p.alpha_re * acc;
}

fn cmul_b(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}

// 10. Complex FP32 GEMM (CGEMM): C = alpha * op(A) * op(B) + beta * C (interleaved re, im in A, B, C!)
//     flags: bit2 = transA, bit4 = transB, bit5 = conjA, bit6 = conjB
//     Tiled 16x16 SMEM (4 KB total, 100% <= 16 KiB baseline safe!)
@compute @workgroup_size(16, 16)
fn cgemm_general(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let row = wgid.y * 16u + ty;
    let col = wgid.x * 16u + tx;
    let transA = (p.flags & 4u) != 0u;
    let transB = (p.flags & 16u) != 0u;
    let conjA  = (p.flags & 32u) != 0u;
    let conjB  = (p.flags & 64u) != 0u;

    var acc = vec2<f32>(0.0, 0.0);
    let tiles = (p.K + 15u) >> 4u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let kA = t * 16u + tx;
        var av = vec2<f32>(0.0, 0.0);
        if (row < p.M && kA < p.K) {
            let idx = select(row * p.ldA + kA, kA * p.ldA + row, transA) * 2u;
            av = vec2<f32>(A[idx], select(A[idx + 1u], -A[idx + 1u], conjA));
        }
        sm_cA[ty * 16u + tx] = av;

        let kB = t * 16u + ty;
        var bv = vec2<f32>(0.0, 0.0);
        if (kB < p.K && col < p.N) {
            let idx = select(kB * p.ldB + col, col * p.ldB + kB, transB) * 2u;
            bv = vec2<f32>(B[idx], select(B[idx + 1u], -B[idx + 1u], conjB));
        }
        sm_cB[ty * 16u + tx] = bv;
        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = acc + cmul_b(sm_cA[ty * 16u + k], sm_cB[k * 16u + tx]);
        }
        workgroupBarrier();
    }

    if (row < p.M && col < p.N) {
        let alpha = vec2<f32>(p.alpha_re, p.alpha_im);
        let beta = vec2<f32>(p.beta_re, p.beta_im);
        let out_v = cmul_b(alpha, acc);
        let idx = (row * p.ldC + col) * 2u;
        if (beta.x == 0.0 && beta.y == 0.0) {
            C[idx] = out_v.x;
            C[idx + 1u] = out_v.y;
        } else {
            let prev = vec2<f32>(C[idx], C[idx + 1u]);
            let res = out_v + cmul_b(beta, prev);
            C[idx] = res.x;
            C[idx + 1u] = res.y;
        }
    }
}
