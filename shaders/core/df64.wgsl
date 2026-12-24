// ============================================================================
// wgBLAS / wgSOLVER / wgSPARSE — Core Double-Float (df64 = vec2<f32>) Library
// ============================================================================
// Emulates ~48 bits of mantissa (~14.4 decimal digits) using pairs of IEEE-754
// binary32 floats (hi, lo) with |lo| <= 0.5 * ulp(hi), requiring ZERO f64
// hardware instructions and running identically on NVIDIA, AMD, Intel & Apple!
//
// COMPILER-REASSOCIATION GUARD:
// Shader compilers (Tint / DXC / MSL / SPIR-V) may fold `(a + b) - a` into `b`,
// silently destroying Dekker/Knuth error-free transforms. To prevent folding
// without owning any @group/@binding slot, callers MUST call `df_init(u0, u1)`
// at the start of their compute entry point using runtime uniform values
// `u0 = 0.0` and `u1 = 1.0`.
// ============================================================================

var<private> _df_zero: f32 = 0.0;
var<private> _df_one: f32 = 1.0;

fn df_init(runtime_zero: f32, runtime_one: f32) {
    _df_zero = runtime_zero;
    _df_one = runtime_one;
}

// Runtime-guarded barrier that prevents compile-time algebraic reassociation.
fn df_keep(x: f32) -> f32 {
    return x * _df_one + _df_zero;
}

fn df_from_f32(x: f32) -> vec2<f32> {
    return vec2<f32>(x, 0.0);
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.x, -a.y);
}

fn df_abs(a: vec2<f32>) -> vec2<f32> {
    return select(a, vec2<f32>(-a.x, -a.y), a.x < 0.0);
}

// Knuth's TwoSum (exact for any IEEE-754 f32 inputs, no magnitude ordering needed).
fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = df_keep(a + b);
    let v = df_keep(s - a);
    let e = df_keep(a - df_keep(s - v)) + df_keep(b - v);
    return vec2<f32>(s, e);
}

// Dekker's QuickTwoSum (requires |a| >= |b|).
fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = df_keep(a + b);
    let e = df_keep(b - df_keep(s - a));
    return vec2<f32>(s, e);
}

// Veltkamp 12-bit split (4097 = 2^12 + 1) — 100% portable even if backend
// lowers fma() to unfused mad().
fn df_split(a: f32) -> vec2<f32> {
    let c = df_keep(4097.0 * a);
    let a_big = df_keep(c - a);
    let a_hi = df_keep(c - a_big);
    let a_lo = df_keep(a - a_hi);
    return vec2<f32>(a_hi, a_lo);
}

// Dekker's TwoProd via Veltkamp splitting (exact without hardware FMA).
fn df_two_prod_dekker(a: f32, b: f32) -> vec2<f32> {
    let p = df_keep(a * b);
    let sa = df_split(a);
    let sb = df_split(b);
    let e1 = df_keep(sa.x * sb.x - p);
    let e2 = df_keep(e1 + sa.x * sb.y);
    let e3 = df_keep(e2 + sa.y * sb.x);
    let err = df_keep(e3 + sa.y * sb.y);
    return vec2<f32>(p, err);
}

// Hardware FMA TwoProd (only exact if backend implements true single-rounding FMA).
fn df_two_prod_fma(a: f32, b: f32) -> vec2<f32> {
    let p = df_keep(a * b);
    let err = fma(a, b, -p);
    return vec2<f32>(p, err);
}

// Default portable TwoProd: Dekker split (safe everywhere; can switch to FMA
// fast path after runtime canary passes on target device).
fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
    return df_two_prod_dekker(a, b);
}

// Full IEEE-accurate df64 addition (Hida / Li / Bailey `ieee_add` style).
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = df_two_sum(a.y, b.y);
    let c = df_quick_two_sum(s.x, df_keep(s.y + t.x));
    return df_quick_two_sum(c.x, df_keep(c.y + t.y));
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let cross = df_keep(a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p.x, df_keep(p.y + cross));
}

fn df_mul_fma(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod_fma(a.x, b.x);
    let cross = df_keep(a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p.x, df_keep(p.y + cross));
}

// High-accuracy df64 division (3-term long division for full ~48-bit accuracy).
fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = df_keep(a.x / b.x);
    let r1 = df_sub(a, df_mul(df_from_f32(q1), b));
    let q2 = df_keep(r1.x / b.x);
    let r2 = df_sub(r1, df_mul(df_from_f32(q2), b));
    let q3 = df_keep(r2.x / b.x);
    let q12 = df_quick_two_sum(q1, q2);
    return df_add(q12, df_from_f32(q3));
}

// High-accuracy df64 square root (1 Newton step in df64 doubles precision 24 -> 48 bits).
fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
    if (a.x <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let x0 = df_from_f32(sqrt(a.x));
    let ax = df_div(a, x0);
    let sum = df_add(x0, ax);
    return vec2<f32>(sum.x * 0.5, sum.y * 0.5);
}

// High-accuracy df64 comparison helpers.
fn df_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}
