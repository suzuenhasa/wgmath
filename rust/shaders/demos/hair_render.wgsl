// ============================================================================
// Showcase F — Silky 3D Kajiya-Kay Anisotropic Hair & Fur Renderer + Head Sphere
// Renders 8,192 strands x 31 segments = 253,952 depth-tested 3D hair segments
// straight from VRAM storage buffers (ZERO CPU readback in GPU mode!)
// ============================================================================

struct RenParams {
    aspect: f32,
    head_x: f32,
    head_y: f32,
    head_z: f32,
    head_radius: f32,
    n_strands: u32,
    n_segs: u32,
    preset: u32,   // 0 = Golden-Rose Flowing Hair, 1 = Iridescent Plush Fur
}

@group(0) @binding(0) var<uniform> rp: RenParams;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> root_dir: array<vec4<f32>>;

// Simple perspective projection camera at (0, -0.08, 2.35) looking at (0, -0.10, 0)
fn project3d(p: vec3<f32>) -> vec4<f32> {
    let cam_z = 2.30;
    let z_rel = cam_z - p.z;
    let fov_scale = 1.65;
    let x = (p.x * fov_scale) / (z_rel * rp.aspect);
    let y = ((p.y + 0.08) * fov_scale) / z_rel;
    // Map z_rel in [0.5 .. 4.5] -> depth [0 .. 1]
    let z = clamp((z_rel - 0.5) / 4.0, 0.0, 1.0);
    return vec4<f32>(x, y, z, 1.0);
}

// ---------------- Pass A: Hair/Fur Strands (line-list, 2 verts per segment) ----------------
struct HairVSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
}

@vertex
fn vs_hair(@builtin(vertex_index) vid: u32) -> HairVSOut {
    let segs_per_strand = rp.n_segs - 1u; // 31
    let seg_pair = vid >> 1u;             // which segment [0 .. n_strands*31 - 1]
    let is_end = vid & 1u;
    let strand = seg_pair / segs_per_strand;
    let seg = seg_pair % segs_per_strand;
    let r = seg + is_end;

    let p0 = pos[seg * rp.n_strands + strand].xyz;
    let p1 = pos[(seg + 1u) * rp.n_strands + strand].xyz;
    let p = select(p0, p1, is_end == 1u);

    // Kajiya-Kay anisotropic hair highlight: sin(T, L) & sin(T, H)!
    let T = normalize(p1 - p0 + vec3<f32>(0.0, -1e-4, 0.0));
    let L1 = normalize(vec3<f32>(0.65, 0.80, 0.85));
    let L2 = normalize(vec3<f32>(-0.75, 0.35, 0.55));
    let V = normalize(vec3<f32>(0.0, 0.0, 2.3) - p);
    let H1 = normalize(L1 + V);

    let td_l1 = dot(T, L1);
    let sin_tl1 = sqrt(max(0.0, 1.0 - td_l1 * td_l1));
    let td_h1 = dot(T, H1);
    let sin_th1 = sqrt(max(0.0, 1.0 - td_h1 * td_h1));
    let spec1 = pow(sin_th1, 22.0) * 0.75;

    let td_l2 = dot(T, L2);
    let sin_tl2 = sqrt(max(0.0, 1.0 - td_l2 * td_l2));

    let frac = f32(r) / f32(rp.n_segs - 1u);
    let tint = root_dir[strand].w;

    // Rich root-to-tip gradient palette
    var base_col: vec3<f32>;
    if (rp.preset == 0u) {
        // Flowing Hair: deep auburn-violet roots -> warm honey-gold & rose tips!
        let root_c = vec3<f32>(0.24, 0.11, 0.30);
        let mid_c  = mix(vec3<f32>(0.76, 0.36, 0.22), vec3<f32>(0.92, 0.54, 0.26), tint);
        let tip_c  = mix(vec3<f32>(1.00, 0.78, 0.44), vec3<f32>(0.98, 0.48, 0.68), tint);
        base_col = select(mix(mid_c, tip_c, (frac - 0.35) / 0.65), mix(root_c, mid_c, frac / 0.35), frac < 0.35);
    } else {
        // Plush Fur Ball: deep midnight-teal roots -> electric cyan & orchid fluffy tips!
        let root_c = vec3<f32>(0.06, 0.14, 0.28);
        let mid_c  = mix(vec3<f32>(0.14, 0.68, 0.85), vec3<f32>(0.55, 0.36, 0.92), tint);
        let tip_c  = mix(vec3<f32>(0.65, 0.96, 1.00), vec3<f32>(1.00, 0.62, 0.92), tint);
        base_col = select(mix(mid_c, tip_c, (frac - 0.3) / 0.7), mix(root_c, mid_c, frac / 0.3), frac < 0.3);
    }

    // Ambient occlusion near the scalp root makes volume pop dramatically!
    let ao = 0.42 + 0.58 * smoothstep(0.0, 0.45, frac);
    let lit = base_col * (0.28 + 0.62 * sin_tl1 + 0.25 * sin_tl2) * ao
            + vec3<f32>(1.0, 0.92, 0.84) * spec1 * ao;

    var out: HairVSOut;
    out.clip_pos = project3d(p);
    out.color = lit;
    return out;
}

@fragment
fn fs_hair(in: HairVSOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// ---------------- Pass B: Shaded 3D Head / Core Sphere (Procedural UV Sphere!) ----------------
struct SphereVSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
}

@vertex
fn vs_sphere(@builtin(vertex_index) vid: u32) -> SphereVSOut {
    // 24 lat x 36 lon procedural sphere (6 verts per quad)
    let n_lon = 36u;
    let n_lat = 24u;
    let quad = vid / 6u;
    let corner = vid % 6u;
    let ilat = quad / n_lon;
    let ilon = quad % n_lon;

    var dlat = 0u; var dlon = 0u;
    if (corner == 1u || corner == 4u) { dlon = 1u; }
    if (corner == 2u || corner == 3u) { dlat = 1u; }
    if (corner == 5u) { dlat = 1u; dlon = 1u; }

    let phi = (f32(ilat + dlat) / f32(n_lat)) * 3.14159265;
    let theta = (f32(ilon + dlon) / f32(n_lon)) * 6.2831853;
    let n = vec3<f32>(sin(phi) * cos(theta), cos(phi), sin(phi) * sin(theta));
    let world = vec3<f32>(rp.head_x, rp.head_y, rp.head_z) + n * (rp.head_radius * 0.985);

    var out: SphereVSOut;
    out.clip_pos = project3d(world);
    out.normal = n;
    return out;
}

@fragment
fn fs_sphere(in: SphereVSOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    let L = normalize(vec3<f32>(0.6, 0.8, 0.9));
    let V = vec3<f32>(0.0, 0.0, 1.0);
    let diff = max(dot(n, L), 0.0);
    let rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    let col = vec3<f32>(0.11, 0.13, 0.20) * (0.35 + 0.75 * diff) + vec3<f32>(0.32, 0.56, 0.95) * rim * 0.45;
    return vec4<f32>(col, 1.0);
}
