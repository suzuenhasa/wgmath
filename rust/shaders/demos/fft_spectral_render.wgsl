// ============================================================================
// Showcase H — Direct-from-VRAM 2D `wgFFT` Spectral Ocean & Optics Renderer
// (`fft_spectral_render.wgsl`)
// ============================================================================

struct FftRenderParams {
    N: u32,          // 512
    vis_mode: u32,   // 0 = Sunlit 3D Ocean Surface, 1 = Optical PSF Diffraction
    _pad0: u32,
    _pad1: u32,
    gain: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
}

@group(0) @binding(0) var<uniform> rparams: FftRenderParams;
@group(0) @binding(1) var<storage, read> fft_out: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> src_field: array<vec2<f32>>;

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

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let N = rparams.N;
    let x = min(u32(clamp(in.uv.x, 0.0, 0.9999) * f32(N)), N - 1u);
    let y = min(u32(clamp(in.uv.y, 0.0, 0.9999) * f32(N)), N - 1u);

    if (rparams.vis_mode == 0u) {
        // --- 3D Normal-Mapped Sunlit Ocean Waves from Live 2D IFFT Heights! ---
        let xm = (x + N - 1u) % N;
        let xp = (x + 1u) % N;
        let ym = (y + N - 1u) % N;
        let yp = (y + 1u) % N;

        let h  = fft_out[y * N + x].x * rparams.gain;
        let hx = (fft_out[y * N + xp].x - fft_out[y * N + xm].x) * rparams.gain * 2.2;
        let hy = (fft_out[yp * N + x].x - fft_out[ym * N + x].x) * rparams.gain * 2.2;
        let nrm = normalize(vec3<f32>(-hx, -hy, 1.0));

        let view = normalize(vec3<f32>(0.0, -0.55, 0.85));
        let sun  = normalize(vec3<f32>(0.55, -0.50, 0.66));
        let hvec = normalize(view + sun);

        let ndotl = max(dot(nrm, sun), 0.0);
        let spec  = pow(max(dot(nrm, hvec), 0.0), 96.0);
        let fres  = pow(1.0 - max(dot(nrm, view), 0.0), 3.0);

        let deep_col = vec3<f32>(0.015, 0.095, 0.185);
        let shallow  = vec3<f32>(0.04, 0.34, 0.44);
        let sky_col  = vec3<f32>(0.42, 0.72, 0.95);
        let crest    = clamp((h - 0.55) * 1.4, 0.0, 1.0);

        var col = mix(deep_col, shallow, clamp(0.35 + h * 0.45 + ndotl * 0.3, 0.0, 1.0));
        col = mix(col, sky_col, fres * 0.52);
        col = col + vec3<f32>(1.0, 0.94, 0.78) * spec * 1.45;
        col = mix(col, vec3<f32>(0.88, 0.96, 1.0), crest * crest * 0.55);
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // --- Live Optical Telescope Fraunhofer Diffraction PSF (fftshift log power!) ---
    // Picture-in-picture aperture pupil in top-left corner (0..0.24 x 0..0.24)
    if (in.uv.x < 0.24 && in.uv.y < 0.24) {
        let ax = min(u32((in.uv.x / 0.24) * f32(N)), N - 1u);
        let ay = min(u32((in.uv.y / 0.24) * f32(N)), N - 1u);
        let m = src_field[ay * N + ax].x;
        let border = (in.uv.x > 0.233 || in.uv.y > 0.233);
        let col = select(mix(vec3<f32>(0.03, 0.05, 0.10), vec3<f32>(0.45, 0.92, 1.0), m), vec3<f32>(0.40, 0.85, 1.0), border);
        return vec4<f32>(col, 1.0);
    }

    // fftshift coordinates -> DC diffraction core dead center!
    let sx = (x + (N >> 1u)) % N;
    let sy = (y + (N >> 1u)) % N;
    let c = fft_out[sy * N + sx];
    let pwr = c.x * c.x + c.y * c.y;
    let v = clamp(log(1.0 + pwr * rparams.gain) * 0.105, 0.0, 1.0);

    let c0 = vec3<f32>(0.015, 0.02, 0.06);
    let c1 = vec3<f32>(0.10, 0.20, 0.52);
    let c2 = vec3<f32>(0.25, 0.78, 0.92);
    let c3 = vec3<f32>(0.99, 0.82, 0.35);
    let c4 = vec3<f32>(1.00, 0.99, 0.98);
    let t = v * 4.0;
    var rgb = c4;
    if (t < 1.0) { rgb = mix(c0, c1, t); }
    else if (t < 2.0) { rgb = mix(c1, c2, t - 1.0); }
    else if (t < 3.0) { rgb = mix(c2, c3, t - 2.0); }
    else { rgb = mix(c3, c4, t - 3.0); }
    return vec4<f32>(rgb, 1.0);
}
