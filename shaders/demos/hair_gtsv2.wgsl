// ============================================================================
// Showcase F — 8,192-Strand (262,144-Vertex) Interactive 3D Hair & Fur Engine!
// ============================================================================
// SMEM budget: 24.1 KB (< 32 KB on RTX 2070!) — 32-thread full warp!
//   Mode 0: wgSPARSE `gtsv2` Implicit Tridiagonal Solver (alpha = 120, zero stretch!)
//   Mode 1: Normal WebGPU Explicit Soft Springs (alpha = 0.18 -> 200%+ taffy sag!)
//   Mode 2: Normal WebGPU Explicit Stiff Springs (alpha = 0.88 -> CFL EXPLOSION!)
// ============================================================================

struct HairParams {
    n_strands: u32,      // 8192
    n_segs: u32,         // 32
    mode: u32,           // 0 = wgSPARSE gtsv2 Implicit, 1 = Explicit Soft, 2 = Explicit Stiff
    preset: u32,         // 0 = Flowing Hair Mane, 1 = Plush Fur Ball
    dt: f32,
    seg_len: f32,
    gravity: f32,
    wind_x: f32,
    wind_z: f32,
    time: f32,
    head_x: f32,
    head_y: f32,
    head_z: f32,
    head_radius: f32,
    damping: f32,
    bend_stiff: f32,
}

@group(0) @binding(0) var<uniform> params: HairParams;
@group(0) @binding(1) var<storage, read> root_dir: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> metrics: array<u32>;

// 6 * 1024 * 4 = 24,576 bytes + 128 bytes = 24.1 KB total SMEM (zero bank conflicts!)
var<workgroup> c_s: array<f32, 32>;
var<workgroup> px: array<f32, 1024>;
var<workgroup> py: array<f32, 1024>;
var<workgroup> pz: array<f32, 1024>;
var<workgroup> qx: array<f32, 1024>;
var<workgroup> qy: array<f32, 1024>;
var<workgroup> qz: array<f32, 1024>;

@compute @workgroup_size(32)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lane = lid.x;
    let s = wg_id.x * 32u + lane;
    let N = params.n_strands;
    let M = params.n_segs; // 32

    // Precompute shared Thomas upper-diagonal factor c_s[0..31] once per WG (constant alpha=120!)
    if (lane == 0u) {
        let alpha = 120.0;
        c_s[0] = 0.0;
        var cp = 0.0;
        for (var r = 1u; r < M; r = r + 1u) {
            let diag = select(1.0 + alpha, 1.0 + 2.0 * alpha, r + 1u < M);
            let du = select(0.0, -alpha, r + 1u < M);
            cp = du / fma(alpha, cp, diag);
            c_s[r] = cp;
        }
    }
    workgroupBarrier();

    if (s >= N) {
        return;
    }

    let dt = params.dt;
    let L0 = params.seg_len;
    let head = vec3<f32>(params.head_x, params.head_y, params.head_z);
    let r_head = params.head_radius;
    let rd = root_dir[s];
    let n_root = rd.xyz;
    let tint = rd.w;

    let root_pos = head + n_root * r_head;
    px[lane] = root_pos.x; py[lane] = root_pos.y; pz[lane] = root_pos.z;
    qx[lane] = root_pos.x; qy[lane] = root_pos.y; qz[lane] = root_pos.z;

    let gust = 0.65 + 0.55 * sin(params.time * 2.1 + tint * 6.283 + n_root.x * 2.5);
    let wind_vec = vec3<f32>(
        params.wind_x * gust,
        0.18 * params.wind_x * sin(params.time * 3.3 + tint * 9.0),
        params.wind_z * gust + 0.35 * params.wind_x * cos(params.time * 1.7 + tint * 5.0),
    );
    let is_fur = params.preset == 1u;
    let bend_k = params.bend_stiff;

    for (var r = 1u; r < M; r = r + 1u) {
        let g = r * N + s;
        let cur_p = pos[g].xyz;
        let cur_v = vel[g].xyz;

        let frac = f32(r) / f32(M - 1u);
        let root_falloff = select((1.0 - frac) * (1.0 - frac), 1.0 - 0.55 * frac, is_fur);
        let rest_p = root_pos + n_root * (f32(r) * L0);
        let bend_acc = (rest_p - cur_p) * (bend_k * root_falloff);

        let acc = vec3<f32>(0.0, params.gravity, 0.0) + wind_vec * (0.25 + 0.75 * frac) + bend_acc;
        let p_p = cur_p + cur_v * dt + acc * (dt * dt);

        let si = (r << 5u) + lane;
        px[si] = cur_p.x; py[si] = cur_p.y; pz[si] = cur_p.z;
        qx[si] = p_p.x;   qy[si] = p_p.y;   qz[si] = p_p.z;
    }

    if (params.mode == 0u) {
        // MODE 0: wgSPARSE gtsv2 Implicit Tridiagonal Solver (2 Gauss-Newton sweeps, alpha=120!)
        let alpha = 120.0;
        for (var it = 0u; it < 2u; it = it + 1u) {
            var d_prev = root_pos;
            var prev_p_old = root_pos;
            let s1 = (1u << 5u) + lane;
            var curr_p_old = vec3<f32>(px[s1], py[s1], pz[s1]);

            var diff_prev = curr_p_old - prev_p_old;
            var len_prev = length(diff_prev);
            var t_prev = select(n_root * L0, diff_prev * (L0 / len_prev), len_prev > 1e-6);

            for (var r = 1u; r < M; r = r + 1u) {
                let si = (r << 5u) + lane;
                let p_pred = vec3<f32>(qx[si], qy[si], qz[si]);

                var rhs = p_pred + alpha * t_prev;
                var diag = 1.0 + alpha;
                var t_next = vec3<f32>(0.0);

                if (r + 1u < M) {
                    let sn = ((r + 1u) << 5u) + lane;
                    let next_p_old = vec3<f32>(px[sn], py[sn], pz[sn]);
                    let diff_next = next_p_old - curr_p_old;
                    let len_next = length(diff_next);
                    t_next = select(n_root * L0, diff_next * (L0 / len_next), len_next > 1e-6);
                    rhs = rhs - alpha * t_next;
                    diag = 1.0 + 2.0 * alpha;
                    prev_p_old = curr_p_old;
                    curr_p_old = next_p_old;
                }

                let inv = 1.0 / fma(alpha, c_s[r - 1u], diag);
                d_prev = (rhs + alpha * d_prev) * inv;
                px[si] = d_prev.x; py[si] = d_prev.y; pz[si] = d_prev.z;
                t_prev = t_next;
            }

            var p_next = d_prev;
            {
                let d_h = p_next - head;
                let dist = length(d_h);
                if (dist < r_head * 1.03) {
                    p_next = head + d_h * ((r_head * 1.03) / max(dist, 1e-5));
                    let st = ((M - 1u) << 5u) + lane;
                    px[st] = p_next.x; py[st] = p_next.y; pz[st] = p_next.z;
                }
            }
            for (var rr = 1u; rr < M - 1u; rr = rr + 1u) {
                let r = M - 1u - rr;
                let si = (r << 5u) + lane;
                var pr = vec3<f32>(px[si], py[si], pz[si]) - c_s[r] * p_next;
                let d_h = pr - head;
                let dist = length(d_h);
                if (dist < r_head * 1.03) {
                    pr = head + d_h * ((r_head * 1.03) / max(dist, 1e-5));
                }
                px[si] = pr.x; py[si] = pr.y; pz[si] = pr.z;
                p_next = pr;
            }
        }
    } else {
        // MODE 1 (Explicit Soft alpha=0.18 -> taffy sag!) & MODE 2 (Explicit Stiff alpha=0.88 -> CFL Explosion!)
        let alpha_exp = select(0.18, 0.88, params.mode == 2u);
        for (var r = 1u; r < M; r = r + 1u) {
            let si = (r << 5u) + lane;
            let p_cur = pos[r * N + s].xyz;
            let p_prev = pos[(r - 1u) * N + s].xyz;
            let d1 = p_cur - p_prev;
            let l1 = length(d1);
            let t1 = select(n_root * L0, d1 * (L0 / l1), l1 > 1e-6);
            var spring_corr = (p_prev - p_cur + t1) * alpha_exp;

            if (r + 1u < M) {
                let p_next = pos[(r + 1u) * N + s].xyz;
                let d2 = p_next - p_cur;
                let l2 = length(d2);
                let t2 = select(n_root * L0, d2 * (L0 / l2), l2 > 1e-6);
                spring_corr = spring_corr + (p_next - p_cur - t2) * alpha_exp;
            }

            var p_new = vec3<f32>(qx[si], qy[si], qz[si]) + spring_corr;

            if (params.mode == 2u) {
                let offset = p_new - head;
                let rad = length(offset);
                if (rad > 1.75 || !(rad == rad)) {
                    p_new = head + normalize(select(n_root, offset, rad == rad && rad > 1e-5)) * 1.75;
                }
            }

            let d_h = p_new - head;
            let dist = length(d_h);
            if (dist < r_head * 1.03) {
                p_new = head + d_h * ((r_head * 1.03) / max(dist, 1e-5));
            }
            px[si] = p_new.x; py[si] = p_new.y; pz[si] = p_new.z;
        }
    }

    pos[s] = vec4<f32>(root_pos, 0.0);
    vel[s] = vec4<f32>(0.0);

    var total_len = 0.0;
    var prev_w = root_pos;
    let inv_dt = 1.0 / dt;
    let damp = params.damping;
    for (var r = 1u; r < M; r = r + 1u) {
        let g = r * N + s;
        let si = (r << 5u) + lane;
        let p_old = pos[g].xyz;
        let p_new = vec3<f32>(px[si], py[si], pz[si]);
        var v_new = (p_new - p_old) * (inv_dt * damp);
        let vlen = length(v_new);
        if (vlen > 28.0) { v_new = v_new * (28.0 / vlen); }
        pos[g] = vec4<f32>(p_new, 0.0);
        vel[g] = vec4<f32>(v_new, 0.0);
        total_len = total_len + length(p_new - prev_w);
        prev_w = p_new;
    }

    if (s < 256u) {
        let rest_total = f32(M - 1u) * L0;
        let stretch_pct = abs(total_len - rest_total) / rest_total * 100.0;
        metrics[s] = u32(clamp(stretch_pct * 100.0, 0.0, 999999.0));
    }
}
