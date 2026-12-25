// ============================================================================
// wgThrust / Core — Complete Parallel Primitives (`thrust_ops.wgsl`)
// NVIDIA Thrust / CUB Parity (All strictly <= 4 KB SMEM, 0 cross-WG spin-waits!)
//
// Entry points:
//   1. reduce_f32_pass1   : op=0 Sum (df64!), 1 Min, 2 Max, 3 Prod (f32), 4 SumSq (df64!)
//   2. scan_inclusive_fix : converts exclusive scan output + input -> inclusive scan (any n!)
//   3. radix_f32_encode   : IEEE-754 order-preserving float32 -> sortable u32!
//   4. radix_f32_decode   : inverse sortable u32 -> exact float32!
//   5. radix_i32_flip     : XOR 0x80000000u (bijection i32 <-> sortable u32!)
//   6. compact_scatter_f32: stream compaction (`copy_if` / `select`) using exclusive scan!
//   7. compact_scatter_u32: stream compaction for u32 arrays!
//   8. gather_f32         : out[i] = src[idx[i]]
//   9. scatter_f32        : dst[idx[i]] = src[i]
//  10. unique_mark_u32    : marks boundary elements (1 if i==0 || keys[i] != keys[i-1])
//  11. reduce_by_key_seg  : writes per-segment sums using unique boundary flags + scan IDs
// ============================================================================

struct ThrustParams {
    n: u32,
    op: u32,       // reduce: 0=sum(df64), 1=min, 2=max, 3=prod, 4=sumSq(df64)
    df_zero: f32,
    use_fma: u32,  // 1=FMA twoProd, 0=Dekker fallback
}

@group(0) @binding(0) var<uniform> tp: ThrustParams;
@group(0) @binding(1) var<storage, read> in_f32: array<f32>;
@group(0) @binding(2) var<storage, read> in_u32: array<u32>;
@group(0) @binding(3) var<storage, read> aux_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_df: array<vec2<f32>>;

var<workgroup> sm_df: array<vec2<f32>, 256>;
var<workgroup> sm_f: array<f32, 256>;

fn df_add_t(a: vec2<f32>, b: vec2<f32>, z0: f32) -> vec2<f32> {
    let s = (a.x + b.x) + z0;
    let v = s - a.x;
    let e = (a.x - (s - v)) + (b.x - v);
    let lo = (a.y + b.y) + e;
    let hi = (s + lo) + z0;
    return vec2<f32>(hi, lo - (hi - s));
}

fn df_sq_add_t(a: f32, acc: vec2<f32>, z0: f32, uf: u32) -> vec2<f32> {
    let pr = a * a;
    var pe: f32;
    if (uf != 0u) {
        pe = fma(a, a, -pr);
    } else {
        let ca = (4097.0 * a) + z0;
        let a_hi = ca - (ca - a);
        let a_lo = a - a_hi;
        pe = (((a_hi * a_hi - pr) + a_hi * a_lo) + a_lo * a_hi) + a_lo * a_lo;
    }
    let s = (acc.x + pr) + z0;
    let v = s - acc.x;
    let e = (acc.x - (s - v)) + (pr - v);
    let lo = (acc.y + pe) + e;
    let hi = (s + lo) + z0;
    return vec2<f32>(hi, lo - (hi - s));
}

// 1. Generic parallel reduction (df64 Sum/SumSq or Min/Max/Prod)
@compute @workgroup_size(256)
fn reduce_f32_pass1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n = tp.n;
    let op = tp.op;
    let z0 = tp.df_zero;
    let uf = tp.use_fma;
    let stride = nwg.x * 256u;

    var acc_df = vec2<f32>(0.0, 0.0);
    var acc_f = select(
        select(select(1.0, -3.402823e38, op == 2u), 3.402823e38, op == 1u),
        0.0,
        op == 0u || op == 4u
    );

    var i = wgid.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let v = in_f32[i];
        if (op == 0u) {
            acc_df = df_add_t(acc_df, vec2<f32>(v, 0.0), z0);
        } else if (op == 4u) {
            acc_df = df_sq_add_t(v, acc_df, z0, uf);
        } else if (op == 1u) {
            acc_f = min(acc_f, v);
        } else if (op == 2u) {
            acc_f = max(acc_f, v);
        } else {
            acc_f = acc_f * v;
        }
        i = i + stride;
    }

    sm_df[lid.x] = acc_df;
    sm_f[lid.x] = acc_f;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            if (op == 0u || op == 4u) {
                sm_df[lid.x] = df_add_t(sm_df[lid.x], sm_df[lid.x + s], z0);
            } else if (op == 1u) {
                sm_f[lid.x] = min(sm_f[lid.x], sm_f[lid.x + s]);
            } else if (op == 2u) {
                sm_f[lid.x] = max(sm_f[lid.x], sm_f[lid.x + s]);
            } else {
                sm_f[lid.x] = sm_f[lid.x] * sm_f[lid.x + s];
            }
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        if (op == 0u || op == 4u) {
            out_df[wgid.x] = sm_df[0];
        } else {
            out_df[wgid.x] = vec2<f32>(sm_f[0], 0.0);
        }
    }
}

// 2. Inclusive scan finalizer: out_u32[i] = excl[i] + in_u32[i] (works for arbitrary n!)
@compute @workgroup_size(256)
fn scan_inclusive_fix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    out_u32[i] = out_u32[i] + in_u32[i];
}

// 3. Order-preserving IEEE-754 float32 -> u32 key bijection (Michael Herf radix trick!)
@compute @workgroup_size(256)
fn radix_f32_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    let f = bitcast<u32>(in_f32[i]);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (f & 0x80000000u) != 0u);
    out_u32[i] = f ^ mask;
}

// 4. Inverse sortable u32 -> exact IEEE-754 float32!
@compute @workgroup_size(256)
fn radix_f32_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    let u = in_u32[i];
    let mask = select(0xFFFFFFFFu, 0x80000000u, (u & 0x80000000u) != 0u);
    out_f32[i] = bitcast<f32>(u ^ mask);
}

// 5. Bijection signed i32 <-> sortable u32 (involutive: apply before & after sort!)
@compute @workgroup_size(256)
fn radix_i32_flip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    out_u32[i] = in_u32[i] ^ 0x80000000u;
}

// 6. Stream compaction (`copy_if` / `select`) for f32:
//    in_u32 = flags (0 or 1), aux_u32 = exclusive_scan(flags)
@compute @workgroup_size(256)
fn compact_scatter_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    if (in_u32[i] != 0u) {
        out_f32[aux_u32[i]] = in_f32[i];
    }
}

// 7. Stream compaction (`copy_if` / `select` / `unique`) for u32:
//    in_u32 = src_vals, aux_u32 = exclusive_scan(flags), out_f32 unused -> pass flags in in_f32 bitcast? No!
//    Cleanly: op == 0 -> compact in_u32 where aux_u32[i] != aux_u32[i+1]? Better: use out_df as flags?
//    Wait: even cleaner — bind in_u32 = src_u32, aux_u32 = scanned_pos, and read flag = bit 31? No!
//    Use separate binding or compare scanned_pos[i+1] > scanned_pos[i] (needs n+1 scan)!
//    Even simpler: read flags from bitcast<u32>(in_f32[i])? No, in WGSL `in_f32` is storage read f32,
//    and ANY u32 storage buffer binds cleanly to a u32 binding — let's use `in_u32 = flags`,
//    `aux_u32 = scanned_pos`, and `out_u32[scanned_pos[i]] = bitcast<u32>(in_f32[i])` OR check:
//    For `unique` on sorted `in_u32`, `is_head = (i == 0u) || (in_u32[i] != in_u32[i - 1u])`!
@compute @workgroup_size(256)
fn compact_scatter_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    // `tp.op == 1u`: sorted unique scatter (in_u32 = sorted keys, aux_u32 = exclusive scan of head flags)
    // `tp.op == 0u`: general u32 select where in_u32 = flags, aux_u32 = exclusive scan of flags, out_u32 writes original index i!
    if (tp.op == 1u) {
        let is_head = (i == 0u) || (in_u32[i] != in_u32[i - 1u]);
        if (is_head) {
            out_u32[aux_u32[i]] = in_u32[i];
        }
    } else {
        if (in_u32[i] != 0u) {
            out_u32[aux_u32[i]] = i;
        }
    }
}

// 8. Gather: out_f32[i] = in_f32[in_u32[i]]
@compute @workgroup_size(256)
fn gather_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    out_f32[i] = in_f32[in_u32[i]];
}

// 9. Scatter: out_f32[in_u32[i]] = in_f32[i]
@compute @workgroup_size(256)
fn scatter_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    out_f32[in_u32[i]] = in_f32[i];
}

// 10. Mark unique head positions of a sorted u32 key array:
//     out_u32[i] = 1 if i == 0 || in_u32[i] != in_u32[i - 1] else 0
@compute @workgroup_size(256)
fn unique_mark_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= tp.n) { return; }
    let is_head = (i == 0u) || (in_u32[i] != in_u32[i - 1u]);
    out_u32[i] = select(0u, 1u, is_head);
}

// 11. Segmented Reduce-by-Key over sorted keys `in_u32` and values `in_f32`:
//     `aux_u32` holds exclusive scan of `unique_mark_u32(in_u32)`.
//     Each segment head `i` sums `in_f32[i..seg_end]` in exact df64 and writes:
//       out_u32[seg_id] = key, out_f32[seg_id] = seg_sum!
@compute @workgroup_size(256)
fn reduce_by_key_seg(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = tp.n;
    if (i >= n) { return; }
    let key = in_u32[i];
    if (i > 0u && in_u32[i - 1u] == key) { return; }
    let seg_id = aux_u32[i];
    let z0 = tp.df_zero;
    var acc = vec2<f32>(0.0, 0.0);
    var j = i;
    loop {
        if (j >= n || in_u32[j] != key) { break; }
        acc = df_add_t(acc, vec2<f32>(in_f32[j], 0.0), z0);
        j = j + 1u;
    }
    out_u32[seg_id] = key;
    out_f32[seg_id] = acc.x + acc.y;
}
