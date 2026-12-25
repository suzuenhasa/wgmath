// ============================================================================
// wgSPARSE / wgThrust Core — 100% Deadlock-Free 4-Bit LSD GPU Radix Sort (KV)
// ============================================================================
// Sorts N (key: u32, val: u32) pairs across 8 passes (4 bits/pass = 16 buckets).
// Uses our 100% Deadlock-Free 3-Pass Exclusive Scan on the global bucket
// histogram — ZERO cross-workgroup spin-waits (NVIDIA, AMD, Intel & Metal safe)!
//
// Powers wgSPARSE `coo2csr`, `csrsort`, `csr2csc`, and BVH Morton code sorting!
// ============================================================================

struct RadixParams {
    n: u32,
    shift: u32,     // 0, 4, 8, 12, 16, 20, 24, 28
    num_wgs: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> hist: array<u32>; // 16 * num_wgs (digit-major!)

var<workgroup> wg_hist: array<atomic<u32>, 16>;

// Pass 1: Workgroup-privatized 16-bucket digit histogram (column-major by digit!)
@compute @workgroup_size(256)
fn radix_hist(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    if (tid < 16u) {
        atomicStore(&wg_hist[tid], 0u);
    }
    workgroupBarrier();

    let idx = wg_id.x * 256u + tid;
    if (idx < params.n) {
        let d = (keys_in[idx] >> params.shift) & 15u;
        atomicAdd(&wg_hist[d], 1u);
    }
    workgroupBarrier();

    if (tid < 16u) {
        hist[tid * params.num_wgs + wg_id.x] = atomicLoad(&wg_hist[tid]);
    }
}

// Pass 3 (after exclusive_scan_u32 scans `hist` -> global offsets):
// Stable deterministic per-block scatter into globally sorted positions!
var<workgroup> s_digits: array<u32, 256>;
var<workgroup> s_g_off: array<u32, 16>;
var<workgroup> s_l_scan: array<u32, 256>;

@compute @workgroup_size(256)
fn radix_scatter(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wg_id.x * 256u + tid;
    let valid = idx < params.n;

    if (tid < 16u) {
        s_g_off[tid] = hist[tid * params.num_wgs + wg_id.x];
    }

    var k = 0u;
    var v = 0u;
    var my_d = 16u;
    if (valid) {
        k = keys_in[idx];
        v = vals_in[idx];
        my_d = (k >> params.shift) & 15u;
    }
    s_digits[tid] = my_d;
    workgroupBarrier();

    // Stable exact local rank within workgroup for each of the 16 digits via 8-step Blelloch scan
    var my_rank = 0u;
    for (var d = 0u; d < 16u; d = d + 1u) {
        let bit = select(0u, 1u, my_d == d);
        s_l_scan[tid] = bit;
        workgroupBarrier();

        // Fast Hillis-Steele / Blelloch inclusive scan on 256 threads (8 steps)
        for (var off = 1u; off < 256u; off = off << 1u) {
            var add_v = 0u;
            if (tid >= off) { add_v = s_l_scan[tid - off]; }
            workgroupBarrier();
            s_l_scan[tid] = s_l_scan[tid] + add_v;
            workgroupBarrier();
        }

        if (my_d == d) {
            my_rank = s_l_scan[tid] - 1u; // exact stable exclusive rank!
        }
        workgroupBarrier();
    }

    if (valid) {
        let dst = s_g_off[my_d] + my_rank;
        keys_out[dst] = k;
        vals_out[dst] = v;
    }
}
