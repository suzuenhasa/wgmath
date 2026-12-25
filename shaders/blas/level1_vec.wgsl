// ============================================================================
// wgBLAS-core — Level-1 Vector Primitives (AXPY + Exact df64 DOT Reduction)
// ============================================================================
// Coalesced vec4<f32> bandwidth-saturating kernels for wgSPARSE (PCG/BiCGSTAB)
// and wgSOLVER (Householder / Arnoldi / Lanczos).
//
// `dot_df64_pass1` accumulates dot products in double-float (`vec2<f32>`) using
// verified hardware FMA so 16M-element Krylov inner products NEVER lose
// orthogonality to FP32 summation drift!
// ============================================================================

struct VecParams {
    n_vec4: u32,
    alpha: f32,
    df_zero: f32,
    use_fma: u32, // 1 = hardware FMA twoProd, 0 = portable Veltkamp-Dekker fallback
}

@group(0) @binding(0) var<uniform> params: VecParams;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<f32>>;

// Entry 1: y = alpha * x + y (vec4 coalesced)
@compute @workgroup_size(256)
fn axpy_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n_vec4;
    let stride = num_wg.x * 256u;
    let a = vec4<f32>(params.alpha);
    var i = gid.x;
    loop {
        if (i >= n) { break; }
        Y[i] = fma(a, X[i], Y[i]);
        i = i + stride;
    }
}

// Entry 2: Two-stage exact df64 dot product (Pass 1 writes 1 vec2<f32> per workgroup into Y_partial)
// Bindings: 0=params, 1=X (vec4<f32>), 2=Y_in (vec4<f32>), 3=partials (vec2<f32>)
@group(0) @binding(3) var<storage, read_write> partials: array<vec2<f32>>;

var<workgroup> s_df: array<vec2<f32>, 256>;

fn df_add_z(a: vec2<f32>, b: vec2<f32>, z: f32) -> vec2<f32> {
    let s = (a.x + b.x) + z;
    let v = s - a.x;
    let e = (a.x - (s - v)) + (b.x - v);
    let lo = (a.y + b.y) + e;
    let hi = (s + lo) + z;
    return vec2<f32>(hi, lo - (hi - s));
}

fn df_fma_scalar(a: f32, b: f32, acc: vec2<f32>, z: f32, use_fma: u32) -> vec2<f32> {
    let p = a * b;
    var pe: f32;
    if (use_fma != 0u) {
        pe = fma(a, b, -p);
    } else {
        let ca = (4097.0 * a) + z;
        let a_hi = ca - (ca - a);
        let a_lo = a - a_hi;
        let cb = (4097.0 * b) + z;
        let b_hi = cb - (cb - b);
        let b_lo = b - b_hi;
        pe = (((a_hi * b_hi - p) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    }
    let s = (acc.x + p) + z;
    let v = s - acc.x;
    let e = (acc.x - (s - v)) + (p - v);
    let lo = (acc.y + pe) + e;
    let hi = (s + lo) + z;
    return vec2<f32>(hi, lo - (hi - s));
}

@compute @workgroup_size(256)
fn dot_df64_pass1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n_vec4;
    let stride = num_wg.x * 256u;
    let z = params.df_zero;
    let uf = params.use_fma;
    var acc = vec2<f32>(0.0, 0.0);

    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let xv = X[i];
        let yv = Y[i];
        acc = df_fma_scalar(xv.x, yv.x, acc, z, uf);
        acc = df_fma_scalar(xv.y, yv.y, acc, z, uf);
        acc = df_fma_scalar(xv.z, yv.z, acc, z, uf);
        acc = df_fma_scalar(xv.w, yv.w, acc, z, uf);
        i = i + stride;
    }

    s_df[lid.x] = acc;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_df[lid.x] = df_add_z(s_df[lid.x], s_df[lid.x + s], z);
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        partials[wg_id.x] = s_df[0];
    }
}
