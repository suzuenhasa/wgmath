// ============================================================================
// WebGPU Direct-from-VRAM Triangle Renderer for Corotational Soft-Body Demo
// Reads `pos` and `node_stress` straight from compute storage buffers (ZERO
// CPU readback in GPU wgSOLVER mode!) and renders vibrant von Mises stress
// heatmap coloring with crisp faceted highlight shading.
// ============================================================================

struct RenderParams {
    aspect: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> rparams: RenderParams;
@group(0) @binding(1) var<storage, read> pos: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> node_stress: array<f32>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;

struct VSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) stress: f32,
    @location(1) bary: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
    let node_idx = indices[vid];
    let p = pos[node_idx];
    let st = node_stress[node_idx];

    var out: VSOut;
    // Scale X by inverse aspect so the jelly stays geometrically square on widescreen canvas
    out.clip_pos = vec4<f32>(p.x / rparams.aspect, p.y, 0.0, 1.0);
    out.stress = st;
    let corner = vid % 3u;
    if (corner == 0u) { out.bary = vec2<f32>(1.0, 0.0); }
    else if (corner == 1u) { out.bary = vec2<f32>(0.0, 1.0); }
    else { out.bary = vec2<f32>(0.0, 0.0); }
    return out;
}

// Perceptual stress heatmap: calm teal-cyan -> vivid violet -> glowing gold-coral!
fn stress_colormap(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.08, 0.45, 0.68); // relaxed cyan-blue
    let c1 = vec3<f32>(0.16, 0.80, 0.68); // gentle emerald
    let c2 = vec3<f32>(0.96, 0.72, 0.18); // medium stress gold
    let c3 = vec3<f32>(0.98, 0.24, 0.42); // extreme stress magenta-red
    if (t < 0.33) { return mix(c0, c1, t / 0.33); }
    if (t < 0.66) { return mix(c1, c2, (t - 0.33) / 0.33); }
    return mix(c2, c3, (t - 0.66) / 0.34);
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let b3 = 1.0 - in.bary.x - in.bary.y;
    let edge = min(min(in.bary.x, in.bary.y), b3);
    // Subtle translucent finite-element mesh grid lines so you can see all 12,000+ triangles deform!
    let wire = smoothstep(0.0, 0.09, edge);
    let col = stress_colormap(in.stress * 2.4);
    let shaded = col * mix(0.76, 1.04, wire);
    return vec4<f32>(shaded, 1.0);
}
