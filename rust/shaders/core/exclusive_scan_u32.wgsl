// ============================================================================
// wgSPARSE / wgThrust Core — 100% Deadlock-Free 3-Pass Exclusive Scan (u32)
// ============================================================================
// Reduce-Then-Scan over vec4<u32> (1024 elements per 256-thread workgroup).
// ZERO cross-workgroup atomic spin-waits -> guaranteed 100% deadlock-free on
// NVIDIA, AMD, Intel, AND Apple Silicon Metal!
//
// Powers wgSPARSE CSR row-pointer building (coo2csr, csr2csc, spgemm) and
// deadlock-free Level-Set SpSV/IC(0)/ILU(0) bucketing!
//
// Usage for N <= 1,048,576 * 1024 (up to 1B elements via recursive block sums):
//   Pass 1 (`scan_local`):  in -> out (per-block exclusive scan) + block_sums[]
//   Pass 2 (recurse `scan_local` on block_sums -> block_offsets)
//   Pass 3 (`add_offsets`): out[block] += block_offsets[block]
// ============================================================================

struct ScanParams {
    n_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ScanParams;
@group(0) @binding(1) var<storage, read> input_v4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> output_v4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> block_sums: array<u32>;

var<workgroup> sdata: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_local(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wg_id.x * 256u + tid;
    let n4 = params.n_vec4;

    var v = vec4<u32>(0u);
    if (idx < n4) {
        v = input_v4[idx];
    }

    // Local 4-element exclusive scan in registers
    let s0 = 0u;
    let s1 = v.x;
    let s2 = s1 + v.y;
    let s3 = s2 + v.z;
    let thread_sum = s3 + v.w;

    sdata[tid] = thread_sum;
    workgroupBarrier();

    // Blelloch up-sweep (reduction tree)
    var offset = 1u;
    for (var d = 128u; d > 0u; d = d >> 1u) {
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            sdata[bi] = sdata[bi] + sdata[ai];
        }
        offset = offset << 1u;
        workgroupBarrier();
    }

    // Record block total & clear root for exclusive down-sweep
    if (tid == 0u) {
        block_sums[wg_id.x] = sdata[255];
        sdata[255] = 0u;
    }
    workgroupBarrier();

    // Blelloch down-sweep
    for (var d = 1u; d < 256u; d = d << 1u) {
        offset = offset >> 1u;
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let tmp = sdata[ai];
            sdata[ai] = sdata[bi];
            sdata[bi] = sdata[bi] + tmp;
        }
        workgroupBarrier();
    }

    let base = sdata[tid];
    if (idx < n4) {
        output_v4[idx] = vec4<u32>(base + s0, base + s1, base + s2, base + s3);
    }
}

@compute @workgroup_size(256)
fn add_offsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let idx = wg_id.x * 256u + lid.x;
    if (idx >= params.n_vec4) {
        return;
    }
    let off = block_sums[wg_id.x];
    output_v4[idx] = output_v4[idx] + vec4<u32>(off);
}
