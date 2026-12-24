// ============================================================================
// REAL-WORLD SHOWCASE: Stiff Orbital / Signal Least-Squares Fitting on GPU
// Standard WebGPU `f32` vs. Our Hardware-FMA `df64` Engine (ZERO f64 HW!)
// ============================================================================
// Concatenated AFTER `shaders/core/df64.wgsl`.
//
// Solves the Normal Equations (A^T A) c = A^T y across M = 8,192 observations
// for a polynomial trajectory basis [1, t, t^2, ..., t^deg] (deg = 4..10)
// completely on the GPU:
//   - Standard WebGPU `f32`: squaring cond(A) -> cond(A^T A) ~ 10^8..10^13
//     causes catastrophic oscillation & Cholesky NaN breakdown at deg >= 7-8!
//   - Our `wgBLAS`/`wgSOLVER` `df64` engine: retains ~14.4 decimal digits and
//     locks pixel-perfect onto the true trajectory!
// ============================================================================

struct FitParams {
    num_points: u32,  // e.g. 8192
    num_params: u32,  // deg + 1 (5..11, max 12)
    df_zero: f32,     // runtime 0.0
    df_one: f32,      // runtime 1.0
    use_fma: u32,     // 1 = hardware FMA df64, 0 = Dekker
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct FitOut {
    f32_failed: u32,
    f32_fail_row: u32,
    df64_failed: u32,
    df64_fail_row: u32,
    f32_rms_err: f32,
    df64_rms_err: f32,
    f32_bwd_err: f32,
    df64_bwd_err: f32,
    c_f32: array<f32, 12>,
    c_df64_hi: array<f32, 12>,
    c_df64_lo: array<f32, 12>,
    // Sampled curve points (256 evenly spaced points) for instant live Canvas plot!
    plot_t: array<f32, 256>,
    plot_true: array<f32, 256>,
    plot_f32: array<f32, 256>,
    plot_df64: array<f32, 256>,
}

@group(0) @binding(0) var<uniform> params: FitParams;
@group(0) @binding(1) var<storage, read> obs_t: array<vec2<f32>>; // df64 timestamps
@group(0) @binding(2) var<storage, read> obs_y: array<vec2<f32>>; // df64 measurements
@group(0) @binding(3) var<storage, read_write> out: FitOut;

// Workgroup reduction accumulators for normal equations (up to 12x12 = 144 + 12 = 156 entries)
var<workgroup> g32_wg: array<f32, 256>;
var<workgroup> g64_wg: array<vec2<f32>, 256>;
var<workgroup> G32: array<f32, 144>;
var<workgroup> r32: array<f32, 12>;
var<workgroup> G64: array<vec2<f32>, 144>;
var<workgroup> r64: array<vec2<f32>, 12>;

fn df_mul_auto(a: vec2<f32>, b: vec2<f32>, use_fma: bool) -> vec2<f32> {
    if (use_fma) {
        return df_mul_fma(a, b);
    }
    return df_mul(a, b);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    df_init(params.df_zero, params.df_one);
    let tid = lid.x;
    let M = params.num_points;
    let P = min(params.num_params, 12u);
    let use_fma = params.use_fma != 0u;

    // Step 1: Each thread accumulates its strided slice of moments:
    //   m_k = sum_i t_i^k  (k = 0..2*P-2, max 22) -> fills entire Hankel Gram matrix G[a,b] = m_{a+b}!
    //   rhs_k = sum_i t_i^k * y_i (k = 0..P-1)
    var m32: array<f32, 24>;
    var b32_loc: array<f32, 12>;
    var m64: array<vec2<f32>, 24>;
    var b64_loc: array<vec2<f32>, 12>;

    for (var k = 0u; k < 24u; k = k + 1u) {
        m32[k] = 0.0;
        m64[k] = vec2<f32>(0.0, 0.0);
    }
    for (var k = 0u; k < 12u; k = k + 1u) {
        b32_loc[k] = 0.0;
        b64_loc[k] = vec2<f32>(0.0, 0.0);
    }

    let max_pow = 2u * P - 1u;
    var i = tid;
    loop {
        if (i >= M) { break; }
        let t64 = obs_t[i];
        let y64 = obs_y[i];
        let t32 = t64.x;
        let y32 = y64.x;

        var p32 = 1.0;
        var p64 = vec2<f32>(1.0, 0.0);
        for (var k = 0u; k < max_pow; k = k + 1u) {
            m32[k] = m32[k] + p32;
            m64[k] = df_add(m64[k], p64);
            if (k < P) {
                b32_loc[k] = fma(p32, y32, b32_loc[k]);
                b64_loc[k] = df_add(b64_loc[k], df_mul_auto(p64, y64, use_fma));
            }
            p32 = p32 * t32;
            p64 = df_mul_auto(p64, t64, use_fma);
        }
        i = i + 256u;
    }

    // Reduce all 2*P-1 moments across the 256 threads in workgroup SMEM
    var mom32: array<f32, 24>;
    var mom64: array<vec2<f32>, 24>;
    for (var k = 0u; k < max_pow; k = k + 1u) {
        g32_wg[tid] = m32[k];
        g64_wg[tid] = m64[k];
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                g32_wg[tid] = g32_wg[tid] + g32_wg[tid + s];
                g64_wg[tid] = df_add(g64_wg[tid], g64_wg[tid + s]);
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            mom32[k] = g32_wg[0];
            mom64[k] = g64_wg[0];
        }
        workgroupBarrier();
    }

    // Reduce P RHS entries across 256 threads
    for (var k = 0u; k < P; k = k + 1u) {
        g32_wg[tid] = b32_loc[k];
        g64_wg[tid] = b64_loc[k];
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                g32_wg[tid] = g32_wg[tid] + g32_wg[tid + s];
                g64_wg[tid] = df_add(g64_wg[tid], g64_wg[tid + s]);
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            r32[k] = g32_wg[0];
            r64[k] = g64_wg[0];
        }
        workgroupBarrier();
    }

    // Thread 0 builds G = A^T A & solves BOTH f32 Cholesky and df64 Cholesky!
    if (tid == 0u) {
        var L32: array<f32, 144>;
        var y32_s: array<f32, 12>;
        var c32: array<f32, 12>;

        var L64: array<vec2<f32>, 144>;
        var y64_s: array<vec2<f32>, 12>;
        var c64: array<vec2<f32>, 12>;

        for (var a = 0u; a < P; a = a + 1u) {
            for (var b = 0u; b < P; b = b + 1u) {
                G32[a * 12u + b] = mom32[a + b];
                L32[a * 12u + b] = mom32[a + b];
                G64[a * 12u + b] = mom64[a + b];
                L64[a * 12u + b] = mom64[a + b];
            }
        }

        // ---- Standard WebGPU f32 Cholesky ----
        var fail32 = 0u;
        var fail32_row = 0u;
        for (var r = 0u; r < P; r = r + 1u) {
            for (var c = 0u; c <= r; c = c + 1u) {
                var sum = L32[r * 12u + c];
                for (var k = 0u; k < c; k = k + 1u) {
                    sum = sum - L32[r * 12u + k] * L32[c * 12u + k];
                }
                if (r == c) {
                    if (!(sum > 0.0)) {
                        if (fail32 == 0u) { fail32 = 1u; fail32_row = r; }
                        L32[r * 12u + r] = 1e-30;
                    } else {
                        L32[r * 12u + r] = sqrt(sum);
                    }
                } else {
                    L32[r * 12u + c] = sum / L32[c * 12u + c];
                }
            }
        }
        for (var r = 0u; r < P; r = r + 1u) {
            var sum = r32[r];
            for (var k = 0u; k < r; k = k + 1u) { sum = sum - L32[r * 12u + k] * y32_s[k]; }
            y32_s[r] = sum / L32[r * 12u + r];
        }
        for (var rr = 0u; rr < P; rr = rr + 1u) {
            let r = P - 1u - rr;
            var sum = y32_s[r];
            for (var k = r + 1u; k < P; k = k + 1u) { sum = sum - L32[k * 12u + r] * c32[k]; }
            c32[r] = sum / L32[r * 12u + r];
        }

        // ---- Our Hardware-FMA df64 Cholesky ----
        var fail64 = 0u;
        var fail64_row = 0u;
        for (var r = 0u; r < P; r = r + 1u) {
            for (var c = 0u; c <= r; c = c + 1u) {
                var sum = L64[r * 12u + c];
                for (var k = 0u; k < c; k = k + 1u) {
                    sum = df_sub(sum, df_mul_auto(L64[r * 12u + k], L64[c * 12u + k], use_fma));
                }
                if (r == c) {
                    if (!(sum.x > 0.0)) {
                        if (fail64 == 0u) { fail64 = 1u; fail64_row = r; }
                        L64[r * 12u + r] = df_from_f32(1e-30);
                    } else {
                        L64[r * 12u + r] = df_sqrt(sum);
                    }
                } else {
                    L64[r * 12u + c] = df_div(sum, L64[c * 12u + c]);
                }
            }
        }
        for (var r = 0u; r < P; r = r + 1u) {
            var sum = r64[r];
            for (var k = 0u; k < r; k = k + 1u) {
                sum = df_sub(sum, df_mul_auto(L64[r * 12u + k], y64_s[k], use_fma));
            }
            y64_s[r] = df_div(sum, L64[r * 12u + r]);
        }
        for (var rr = 0u; rr < P; rr = rr + 1u) {
            let r = P - 1u - rr;
            var sum = y64_s[r];
            for (var k = r + 1u; k < P; k = k + 1u) {
                sum = df_sub(sum, df_mul_auto(L64[k * 12u + r], c64[k], use_fma));
            }
            c64[r] = df_div(sum, L64[r * 12u + r]);
        }

        // Compute Normal-Equation relative backward errors ||G c - r|| / ||r||
        var bwd32 = 0.0; var r32_n = 0.0;
        var bwd64 = 0.0; var r64_n = 0.0;
        for (var r = 0u; r < P; r = r + 1u) {
            out.c_f32[r] = c32[r];
            out.c_df64_hi[r] = c64[r].x;
            out.c_df64_lo[r] = c64[r].y;
            var gc32 = 0.0;
            var gc64 = vec2<f32>(0.0, 0.0);
            for (var c = 0u; c < P; c = c + 1u) {
                gc32 = fma(G32[r * 12u + c], c32[c], gc32);
                gc64 = df_add(gc64, df_mul_auto(G64[r * 12u + c], c64[c], use_fma));
            }
            bwd32 = max(bwd32, abs(gc32 - r32[r]));
            r32_n = max(r32_n, abs(r32[r]));
            let d64 = df_abs(df_sub(gc64, r64[r]));
            bwd64 = max(bwd64, d64.x + d64.y);
            r64_n = max(r64_n, abs(r64[r].x));
        }

        out.f32_failed = fail32;
        out.f32_fail_row = fail32_row;
        out.df64_failed = fail64;
        out.df64_fail_row = fail64_row;
        out.f32_bwd_err = bwd32 / max(r32_n, 1e-30);
        out.df64_bwd_err = bwd64 / max(r64_n, 1e-30);
    }
    storageBarrier();
    workgroupBarrier();

    // Step 2: All 256 threads evaluate the fitted curves in parallel for live plot & RMS!
    let sample_idx = (tid * (M - 1u)) / 255u;
    let t64 = obs_t[sample_idx];
    let y64 = obs_y[sample_idx];
    let t32 = t64.x;

    // Horner's method for BOTH f32 and df64
    var pred32 = out.c_f32[P - 1u];
    var pred64 = vec2<f32>(out.c_df64_hi[P - 1u], out.c_df64_lo[P - 1u]);
    for (var kk = 1u; kk < P; kk = kk + 1u) {
        let k = P - 1u - kk;
        pred32 = fma(pred32, t32, out.c_f32[k]);
        pred64 = df_add(df_mul_auto(pred64, t64, use_fma), vec2<f32>(out.c_df64_hi[k], out.c_df64_lo[k]));
    }

    out.plot_t[tid] = t32;
    out.plot_true[tid] = y64.x;
    out.plot_f32[tid] = pred32;
    out.plot_df64[tid] = pred64.x + pred64.y;

    let err32 = pred32 - y64.x;
    let err64 = (pred64.x + pred64.y) - y64.x;
    g32_wg[tid] = err32 * err32;
    g64_wg[tid] = vec2<f32>(err64 * err64, 0.0);
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            g32_wg[tid] = g32_wg[tid] + g32_wg[tid + s];
            g64_wg[tid] = vec2<f32>(g64_wg[tid].x + g64_wg[tid + s].x, 0.0);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out.f32_rms_err = sqrt(g32_wg[0] / 256.0);
        out.df64_rms_err = sqrt(g64_wg[0].x / 256.0);
    }
}
