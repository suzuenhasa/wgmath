// ============================================================================
// wgSPARSE Tier 2 — Parallel Graph Coloring (`csrcolor` via Jones-Plassmann)
// ============================================================================
// Colors ANY arbitrary symmetric sparse CSR graph completely on GPU with
// ZERO color conflicts (color[u] != color[v] for every edge u != v)!
//
// Each color round assigns `round_color` to all uncolored vertices that hold
// the strict maximum Wang-hash priority among their uncolored neighbors
// (guaranteed parallel independent set!). Ping-pong buffers eliminate all
// read/write hazards across NVIDIA, AMD, Intel & Apple Metal!
// ============================================================================

struct ColorParams {
    rows: u32,
    round_color: u32,
    seed: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: ColorParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> color_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> color_out: array<u32>;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = (x ^ 61u) ^ (x >> 16u);
    x = x + (x << 3u);
    x = x ^ (x >> 4u);
    x = x * 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = gid.x;
    if (u >= params.rows) {
        return;
    }

    let c_u = color_in[u];
    if (c_u != 0u) {
        color_out[u] = c_u;
        return;
    }

    let prio_u = hash_u32(u ^ params.seed);
    let p_start = row_ptr[u];
    let p_end = row_ptr[u + 1u];

    var is_max = true;
    for (var p = p_start; p < p_end; p = p + 1u) {
        let v = col_idx[p];
        if (v == u) { continue; }
        if (color_in[v] == 0u) {
            let prio_v = hash_u32(v ^ params.seed);
            if (prio_v > prio_u || (prio_v == prio_u && v > u)) {
                is_max = false;
                break;
            }
        }
    }

    color_out[u] = select(0u, params.round_color, is_max);
}
