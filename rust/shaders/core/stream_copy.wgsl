// Milestone 0 — STREAM Copy Bandwidth Calibrator (vec4<f32> coalesced)
// Benchmarks raw global memory bandwidth (Read + Write = 2 * N_bytes)
// directly against our RTX 2070 CUDA STREAM oracle (390.0 GB/s at 64 MB).

struct Params {
    count_vec4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    let n = params.count_vec4;
    // Grid-stride loop keeps launch grid well below 65535 workgroups on all GPUs
    // while saturating memory bandwidth with 128-bit coalesced vec4 transactions.
    loop {
        if (i >= n) {
            break;
        }
        dst[i] = src[i];
        i = i + stride;
    }
}
