// ============================================================================
// wgRAND — Extended Discrete Samplers (`rand_extended.wgsl`)
// Bit-Exact Philox4x32-10 Bernoulli, Binomial & Categorical/Multinomial!
// ============================================================================

struct RandExtParams {
    n: u32,
    key0: u32,
    key1: u32,
    ctr_offset: u32,
    p_prob: f32,     // Bernoulli / Binomial success probability p in [0, 1]
    n_trials: u32,   // Binomial trials OR Categorical num_classes K
    subseq: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> rp: RandExtParams;
@group(0) @binding(1) var<storage, read> cdf_in: array<f32>;     // Categorical CDF[K] (monotone, cdf[K-1] = 1)
@group(0) @binding(2) var<storage, read_write> out_u32: array<u32>;

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

fn mulhilo32(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu; let ah = a >> 16u;
    let bl = b & 0xFFFFu; let bh = b >> 16u;
    let p0 = al * bl; let p1 = al * bh; let p2 = ah * bl; let p3 = ah * bh;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    return vec2<u32>(lo, hi);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var ctr = ctr_in;
    var key = key_in;
    for (var r: u32 = 0u; r < 10u; r = r + 1u) {
        let p0 = mulhilo32(PHILOX_M0, ctr.x);
        let p1 = mulhilo32(PHILOX_M1, ctr.z);
        ctr = vec4<u32>(p1.y ^ ctr.y ^ key.x, p1.x, p0.y ^ ctr.w ^ key.y, p0.x);
        key = vec2<u32>(key.x + PHILOX_W0, key.y + PHILOX_W1);
    }
    return ctr;
}

fn u32_to_u01(x: u32) -> f32 {
    return (f32(x >> 8u) + 0.5) * 5.960464477539063e-8;
}

// 1. Bernoulli(p) -> 0u or 1u per element
@compute @workgroup_size(256)
fn philox_bernoulli(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.n) { return; }
    let r = philox4x32_10(vec4<u32>(rp.ctr_offset + (i >> 2u), rp.subseq, 0u, 0u), vec2<u32>(rp.key0, rp.key1));
    var w: u32;
    switch (i & 3u) {
        case 0u: { w = r.x; }
        case 1u: { w = r.y; }
        case 2u: { w = r.z; }
        default: { w = r.w; }
    }
    out_u32[i] = select(0u, 1u, u32_to_u01(w) < rp.p_prob);
}

// 2. Binomial(n_trials, p) -> count in [0..n_trials]
@compute @workgroup_size(256)
fn philox_binomial(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.n) { return; }
    let key = vec2<u32>(rp.key0, rp.key1);
    let nt = rp.n_trials;
    let p = rp.p_prob;
    var cnt: u32 = 0u;
    var blk: u32 = 0u;
    var t: u32 = 0u;
    loop {
        if (t >= nt) { break; }
        let r = philox4x32_10(vec4<u32>(rp.ctr_offset + i, rp.subseq, blk, 1u), key);
        if (t < nt && u32_to_u01(r.x) < p) { cnt = cnt + 1u; }
        if (t + 1u < nt && u32_to_u01(r.y) < p) { cnt = cnt + 1u; }
        if (t + 2u < nt && u32_to_u01(r.z) < p) { cnt = cnt + 1u; }
        if (t + 3u < nt && u32_to_u01(r.w) < p) { cnt = cnt + 1u; }
        t = t + 4u;
        blk = blk + 1u;
    }
    out_u32[i] = cnt;
}

// 3. Categorical(cdf[0..K-1]) via O(log K) binary search -> class index in [0..K-1]
@compute @workgroup_size(256)
fn philox_categorical(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.n) { return; }
    let r = philox4x32_10(vec4<u32>(rp.ctr_offset + (i >> 2u), rp.subseq, 2u, 0u), vec2<u32>(rp.key0, rp.key1));
    var w: u32;
    switch (i & 3u) {
        case 0u: { w = r.x; }
        case 1u: { w = r.y; }
        case 2u: { w = r.z; }
        default: { w = r.w; }
    }
    let u = u32_to_u01(w);
    let K = rp.n_trials;
    var lo: u32 = 0u;
    var hi: u32 = K - 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) >> 1u;
        if (cdf_in[mid] < u) { lo = mid + 1u; } else { hi = mid; }
    }
    out_u32[i] = lo;
}
