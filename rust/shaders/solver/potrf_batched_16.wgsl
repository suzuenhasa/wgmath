// ============================================================================
// wgSOLVER Tier 1 — Batched 16x16 Cholesky (`potrfBatched` — Out-of-Place Turbo)
// Reads A_in (read-only) -> writes L_out (read_write) with ZERO 102 MB copy
// stalls! 8 matrices per 128-thread workgroup, 8.7 KB padded SMEM.
// ============================================================================

struct BatchParams {
    batch: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: BatchParams;
@group(0) @binding(1) var<storage, read> A_in: array<f32>;        // batch * 256
@group(0) @binding(2) var<storage, read_write> L_out: array<f32>; // batch * 256
@group(0) @binding(3) var<storage, read_write> info: array<u32>;  // batch

var<workgroup> smem: array<f32, 2176>;
var<workgroup> inv_piv: array<f32, 8>;
var<workgroup> fail_flag: array<u32, 8>;

@compute @workgroup_size(128)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let m_loc = tid >> 4u;
    let lane = tid & 15u;
    let mat_idx = wg_id.x * 8u + m_loc;
    let valid = mat_idx < params.batch;
    let s_base = m_loc * 272u;
    let g_base = mat_idx * 256u;

    if (lane == 0u) { fail_flag[m_loc] = 0u; }

    if (valid) {
        for (var r = 0u; r < 16u; r = r + 1u) {
            smem[s_base + r * 17u + lane] = A_in[g_base + r * 16u + lane];
        }
    }
    workgroupBarrier();

    for (var k = 0u; k < 16u; k = k + 1u) {
        if (valid && lane == k) {
            let d = smem[s_base + k * 17u + k];
            if (d > 0.0) {
                let s = sqrt(d);
                smem[s_base + k * 17u + k] = s;
                inv_piv[m_loc] = 1.0 / s;
            } else {
                if (fail_flag[m_loc] == 0u) { fail_flag[m_loc] = k + 1u; }
                smem[s_base + k * 17u + k] = 0.0;
                inv_piv[m_loc] = 0.0;
            }
        }
        workgroupBarrier();

        let inv_d = inv_piv[m_loc];
        var l_rk = 0.0;
        if (valid && lane > k) {
            l_rk = smem[s_base + lane * 17u + k] * inv_d;
            smem[s_base + lane * 17u + k] = l_rk;
        }
        workgroupBarrier();

        if (valid && lane > k) {
            let row_off = s_base + lane * 17u;
            for (var c = k + 1u; c <= lane; c = c + 1u) {
                smem[row_off + c] = fma(-l_rk, smem[s_base + c * 17u + k], smem[row_off + c]);
            }
        }
        workgroupBarrier();
    }

    if (valid) {
        for (var r = 0u; r < 16u; r = r + 1u) {
            L_out[g_base + r * 16u + lane] = select(0.0, smem[s_base + r * 17u + lane], lane <= r);
        }
        if (lane == 0u) { info[mat_idx] = fail_flag[m_loc]; }
    }
}
