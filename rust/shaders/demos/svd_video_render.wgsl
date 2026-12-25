// ============================================================================
// Showcase G — Split-Screen Scientific Video Denoiser Renderer (`svd_video_render.wgsl`)
// ============================================================================
// Renders direct-from-VRAM 400x400 Noisy Raw Camera | wgSOLVER 60 FPS SVD Denoised
// | Optional Clean Ground Truth with a glowing interactive wipe divider!
// ============================================================================

struct SvdRenderParams {
    split_x: f32,      // 0..1 interactive divider position
    show_truth: u32,   // 0 = 2-way (Noisy | SVD Denoised), 1 = 3-way (Noisy | SVD | Truth)
    palette: u32,      // 0 = Astro Inferno/Cyan, 1 = Cryo-EM Grayscale
    _pad: u32,
}

@group(0) @binding(0) var<uniform> rparams: SvdRenderParams;
@group(0) @binding(1) var<storage, read> noisy_img: array<f32>;
@group(0) @binding(2) var<storage, read> denoise_img: array<f32>;
@group(0) @binding(3) var<storage, read> clean_img: array<f32>;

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
    out.uv = vec2<f32>(pts[vid].x * 0.5 + 0.5, 0.5 - pts[vid].y * 0.5);
    return out;
}

fn colormap(v_in: f32, pal: u32) -> vec3<f32> {
    let v = clamp(v_in, 0.0, 1.0);
    if (pal == 1u) {
        let g = pow(v, 0.85);
        return vec3<f32>(g * 0.90, g * 0.98, g * 1.04);
    }
    // Deep-space JWST / Inferno-Cyan ramp (deep navy -> violet -> amber -> bright star white)
    let c0 = vec3<f32>(0.02, 0.03, 0.08);
    let c1 = vec3<f32>(0.18, 0.08, 0.38);
    let c2 = vec3<f32>(0.78, 0.28, 0.24);
    let c3 = vec3<f32>(0.98, 0.78, 0.30);
    let c4 = vec3<f32>(0.96, 0.99, 1.00);
    let t = v * 4.0;
    if (t < 1.0) { return mix(c0, c1, t); }
    if (t < 2.0) { return mix(c1, c2, t - 1.0); }
    if (t < 3.0) { return mix(c2, c3, t - 2.0); }
    return mix(c3, c4, t - 3.0);
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let x = min(u32(clamp(in.uv.x, 0.0, 0.9999) * 400.0), 399u);
    let y = min(u32(clamp(in.uv.y, 0.0, 0.9999) * 400.0), 399u);
    let idx = y * 400u + x;

    var val = 0.0;
    var divider = 0.0;

    if (rparams.show_truth != 0u) {
        // 3-way view: [0..0.333] Noisy | [0.333..0.666] SVD Denoised | [0.666..1] Truth
        if (in.uv.x < 0.3333) {
            val = noisy_img[idx];
        } else if (in.uv.x < 0.6667) {
            val = denoise_img[idx];
        } else {
            val = clean_img[idx];
        }
        let d1 = abs(in.uv.x - 0.3333);
        let d2 = abs(in.uv.x - 0.6667);
        if (min(d1, d2) < 0.003) { divider = 1.0; }
    } else {
        if (in.uv.x < rparams.split_x) {
            val = noisy_img[idx];
        } else {
            val = denoise_img[idx];
        }
        if (abs(in.uv.x - rparams.split_x) < 0.0035) { divider = 1.0; }
    }

    var rgb = colormap(val, rparams.palette);
    if (divider > 0.5) {
        rgb = vec3<f32>(0.40, 0.88, 1.00);
    }
    return vec4<f32>(rgb, 1.0);
}
