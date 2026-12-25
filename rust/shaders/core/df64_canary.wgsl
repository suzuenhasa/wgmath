// ============================================================================
// Milestone 0 — df64 Compiler-Reassociation Canary & Hilbert Cholesky Shootout
// ============================================================================
// Concatenated AFTER `shaders/core/df64.wgsl`.
//
// Proves empirically on live Dawn/DX12 / Vulkan / Metal whether the GPU shader
// compiler breaks Dekker/Knuth transforms, whether WGSL `fma()` is true single-
// rounding FMA, and demonstrates real-world `f32` vs `df64` Cholesky solving
// on notoriously ill-conditioned Hilbert matrices H_6, H_8, and H_10!
// ============================================================================

struct CanaryParams {
    df_zero: f32,     // runtime 0.0
    df_one: f32,      // runtime 1.0
    a_sum: f32,       // runtime 1.0
    b_sum: f32,       // runtime 1e-7
    a_prod: f32,      // runtime 1.0 + 2^-12 (4097/4096)
    b_prod: f32,      // runtime 1.0 + 2^-12 (4097/4096)
    hilbert_n: u32,   // 6, 8, or 10
    _pad: u32,
}

struct CanaryOut {
    // Scalar EFT canary outputs:
    raw_sum_hi: f32,
    raw_sum_lo: f32,
    guard_sum_hi: f32,
    guard_sum_lo: f32,
    dekker_prod_hi: f32,
    dekker_prod_lo: f32,
    fma_prod_hi: f32,
    fma_prod_lo: f32,

    // Hilbert Cholesky (H * x = b, exact x = [1, 1, ..., 1]):
    f32_failed: u32,       // 1 if Cholesky hit non-positive pivot or NaN
    f32_fail_row: u32,
    df64_failed: u32,
    df64_fail_row: u32,

    f32_max_fwd_err: f32,  // max |x_i - 1|
    f32_rel_bwd_err: f32,  // ||Hx - b||_inf / ||b||_inf
    df64_max_fwd_err: f32, // max |x_i - 1|
    df64_rel_bwd_err: f32, // ||Hx - b||_inf / ||b||_inf (evaluated in df64!)

    // Solution vectors (up to N = 12) for host inspection vs FP64 reference:
    x_f32: array<f32, 12>,
    x_df64_hi: array<f32, 12>,
    x_df64_lo: array<f32, 12>,
}

@group(0) @binding(0) var<uniform> params: CanaryParams;
@group(0) @binding(1) var<storage, read_write> out: CanaryOut;

// Unguarded raw Knuth TwoSum (intentionally exposed to compiler reassociation!)
fn raw_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

@compute @workgroup_size(1)
fn main() {
    df_init(params.df_zero, params.df_one);

    // --- 1. Scalar TwoSum Canary (unguarded vs guarded) ---
    let raw_s = raw_two_sum(params.a_sum, params.b_sum);
    let grd_s = df_two_sum(params.a_sum, params.b_sum);
    out.raw_sum_hi = raw_s.x;
    out.raw_sum_lo = raw_s.y;
    out.guard_sum_hi = grd_s.x;
    out.guard_sum_lo = grd_s.y;

    // --- 2. Scalar TwoProd Canary (Dekker Veltkamp vs WGSL fma) ---
    // Exact product of (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24.
    // f32 rounds to 1 + 2^-11 (hi) and drops 2^-24 (exact lo = 5.960464477539063e-8)!
    let dek_p = df_two_prod_dekker(params.a_prod, params.b_prod);
    let fma_p = df_two_prod_fma(params.a_prod, params.b_prod);
    out.dekker_prod_hi = dek_p.x;
    out.dekker_prod_lo = dek_p.y;
    out.fma_prod_hi = fma_p.x;
    out.fma_prod_lo = fma_p.y;

    // --- 3. Ill-Conditioned Hilbert Matrix Cholesky Shootout (f32 vs df64) ---
    let n = min(params.hilbert_n, 12u);

    // ---------------- f32 Cholesky ----------------
    var L32: array<f32, 144>;
    var b32: array<f32, 12>;
    var y32: array<f32, 12>;
    var x32: array<f32, 12>;

    for (var i = 0u; i < n; i = i + 1u) {
        var row_sum = 0.0;
        for (var j = 0u; j < n; j = j + 1u) {
            let hij = 1.0 / f32(i + j + 1u);
            L32[i * 12u + j] = hij;
            row_sum = row_sum + hij;
        }
        b32[i] = row_sum;
    }

    var fail32 = 0u;
    var fail32_row = 0u;
    for (var i = 0u; i < n; i = i + 1u) {
        for (var j = 0u; j <= i; j = j + 1u) {
            var sum = L32[i * 12u + j];
            for (var k = 0u; k < j; k = k + 1u) {
                sum = sum - L32[i * 12u + k] * L32[j * 12u + k];
            }
            if (i == j) {
                if (!(sum > 0.0)) {
                    if (fail32 == 0u) {
                        fail32 = 1u;
                        fail32_row = i;
                    }
                    L32[i * 12u + i] = 1e-30;
                } else {
                    L32[i * 12u + i] = sqrt(sum);
                }
            } else {
                L32[i * 12u + j] = sum / L32[j * 12u + j];
            }
        }
    }

    // Forward solve L y = b
    for (var i = 0u; i < n; i = i + 1u) {
        var sum = b32[i];
        for (var k = 0u; k < i; k = k + 1u) {
            sum = sum - L32[i * 12u + k] * y32[k];
        }
        y32[i] = sum / L32[i * 12u + i];
    }
    // Backward solve L^T x = y
    for (var ii = 0u; ii < n; ii = ii + 1u) {
        let i = n - 1u - ii;
        var sum = y32[i];
        for (var k = i + 1u; k < n; k = k + 1u) {
            sum = sum - L32[k * 12u + i] * x32[k];
        }
        x32[i] = sum / L32[i * 12u + i];
    }

    var fwd32 = 0.0;
    var bwd32 = 0.0;
    var bnorm32 = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        out.x_f32[i] = x32[i];
        fwd32 = max(fwd32, abs(x32[i] - 1.0));
        var hx = 0.0;
        for (var j = 0u; j < n; j = j + 1u) {
            hx = hx + (1.0 / f32(i + j + 1u)) * x32[j];
        }
        bwd32 = max(bwd32, abs(hx - b32[i]));
        bnorm32 = max(bnorm32, abs(b32[i]));
    }
    out.f32_failed = fail32;
    out.f32_fail_row = fail32_row;
    out.f32_max_fwd_err = fwd32;
    out.f32_rel_bwd_err = bwd32 / max(bnorm32, 1e-30);

    // ---------------- df64 Cholesky ----------------
    var L64: array<vec2<f32>, 144>;
    var b64: array<vec2<f32>, 12>;
    var y64: array<vec2<f32>, 12>;
    var x64: array<vec2<f32>, 12>;
    let one64 = df_from_f32(1.0);

    for (var i = 0u; i < n; i = i + 1u) {
        var row_sum = vec2<f32>(0.0, 0.0);
        for (var j = 0u; j < n; j = j + 1u) {
            let hij = df_div(one64, df_from_f32(f32(i + j + 1u)));
            L64[i * 12u + j] = hij;
            row_sum = df_add(row_sum, hij);
        }
        b64[i] = row_sum;
    }

    var fail64 = 0u;
    var fail64_row = 0u;
    for (var i = 0u; i < n; i = i + 1u) {
        for (var j = 0u; j <= i; j = j + 1u) {
            var sum = L64[i * 12u + j];
            for (var k = 0u; k < j; k = k + 1u) {
                sum = df_sub(sum, df_mul(L64[i * 12u + k], L64[j * 12u + k]));
            }
            if (i == j) {
                if (!(sum.x > 0.0)) {
                    if (fail64 == 0u) {
                        fail64 = 1u;
                        fail64_row = i;
                    }
                    L64[i * 12u + i] = df_from_f32(1e-30);
                } else {
                    L64[i * 12u + i] = df_sqrt(sum);
                }
            } else {
                L64[i * 12u + j] = df_div(sum, L64[j * 12u + j]);
            }
        }
    }

    // Forward solve L y = b
    for (var i = 0u; i < n; i = i + 1u) {
        var sum = b64[i];
        for (var k = 0u; k < i; k = k + 1u) {
            sum = df_sub(sum, df_mul(L64[i * 12u + k], y64[k]));
        }
        y64[i] = df_div(sum, L64[i * 12u + i]);
    }
    // Backward solve L^T x = y
    for (var ii = 0u; ii < n; ii = ii + 1u) {
        let i = n - 1u - ii;
        var sum = y64[i];
        for (var k = i + 1u; k < n; k = k + 1u) {
            sum = df_sub(sum, df_mul(L64[k * 12u + i], x64[k]));
        }
        x64[i] = df_div(sum, L64[i * 12u + i]);
    }

    var fwd64 = 0.0;
    var bwd64 = 0.0;
    var bnorm64 = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        out.x_df64_hi[i] = x64[i].x;
        out.x_df64_lo[i] = x64[i].y;
        let diff = df_abs(df_sub(x64[i], one64));
        fwd64 = max(fwd64, diff.x + diff.y);

        var hx = vec2<f32>(0.0, 0.0);
        for (var j = 0u; j < n; j = j + 1u) {
            let hij = df_div(one64, df_from_f32(f32(i + j + 1u)));
            hx = df_add(hx, df_mul(hij, x64[j]));
        }
        let res = df_abs(df_sub(hx, b64[i]));
        bwd64 = max(bwd64, res.x + res.y);
        bnorm64 = max(bnorm64, abs(b64[i].x));
    }
    out.df64_failed = fail64;
    out.df64_fail_row = fail64_row;
    out.df64_max_fwd_err = fwd64;
    out.df64_rel_bwd_err = bwd64 / max(bnorm64, 1e-30);
}
