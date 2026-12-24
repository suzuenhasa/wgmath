// ============================================================================
// Direct-from-VRAM WebGPU Fullscreen Fluid & Vorticity Glow Renderer
// ============================================================================

struct RenParams {
    nx: u32,
    ny: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> rparams: RenParams;
@group(0) @binding(1) var<storage, read> dye: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec2<f32>>;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),
    );
    var out: VSOut;
    out.pos = vec4<f32>(pts[vid], 0.0, 1.0);
    out.uv = pts[vid] * 0.5 + vec2<f32>(0.5);
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let nx = rparams.nx;
    let ny = rparams.ny;
    let fx = clamp(in.uv.x * f32(nx - 1u), 0.0, f32(nx) - 1.001);
    let fy = clamp(in.uv.y * f32(ny - 1u), 0.0, f32(ny) - 1.001);
    let x0 = u32(floor(fx)); let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, nx - 1u); let y1 = min(y0 + 1u, ny - 1u);
    let sx = fx - f32(x0); let sy = fy - f32(y0);

    let d00 = dye[y0 * nx + x0].rgb; let d10 = dye[y0 * nx + x1].rgb;
    let d01 = dye[y1 * nx + x0].rgb; let d11 = dye[y1 * nx + x1].rgb;
    let rgb = mix(mix(d00, d10, sx), mix(d01, d11, sx), sy);

    // Subtle velocity sheen so fluid motion is visible even in dark regions
    let v = vel[y0 * nx + x0];
    let spd = min(length(v) * 0.015, 0.22);
    let bg = vec3<f32>(0.025, 0.035, 0.065) + vec3<f32>(0.06, 0.14, 0.24) * spd;
    // Filmic soft tone-map so bright overlapping neon inks glow instead of clipping harshly
    let raw = bg + rgb * 1.15;
    let mapped = raw / (vec3<f32>(1.0) + raw * 0.45);
    return vec4<f32>(pow(mapped, vec3<f32>(0.92)), 1.0);
}
