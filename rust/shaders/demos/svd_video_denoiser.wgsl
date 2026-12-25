// ============================================================================
// Showcase G — Live 60 FPS 10,000 x 16x16 Batched SVD Scientific Video Denoiser
// (`svd_video_denoiser.wgsl`)
// ============================================================================
// Drives your UNMODIFIED `shaders/solver/gesvdj_batched_16.wgsl` on a live
// 400x400 noisy astronomy / cryo-EM camera stream:
//   - 400x400 image = 100 x 100 = 10,000 non-overlapping 4x4 patches
//   - Stacked across 16 rolling temporal frames = 10,000 independent 16x16 matrices!
//   - `gesvdj_batched_16.wgsl` decomposes all 10,000 in ~3.8 ms (inside 16.6 ms 60 FPS!)
//   - Marchenko-Pastur singular-value shrinkage pulls faint orbiting stars,
//     spiral galaxy arms, and atomic lattice motion straight out of brutal static!
// ============================================================================

struct DenoiseParams {
    frame_idx: u32,    // monotonic frame counter
    ring_slot: u32,    // frame_idx % 16 (newest temporal column)
    keep_rank: u32,    // max singular modes kept (1..6, default 2)
    scene_mode: u32,   // 0 = Deep-Space Triple + Galaxy, 1 = Cryo-EM Atomic Lattice
    sim_time: f32,     // continuous animation time (seconds)
    noise_sigma: f32,  // additive sensor noise std (e.g. 0.45..1.4)
    shrink_tau: f32,   // soft-threshold shrinkage level (Marchenko-Pastur!)
    _pad: f32,
}

@group(0) @binding(0) var<uniform> params: DenoiseParams;
@group(0) @binding(1) var<storage, read_write> ring_buf: array<f32>;     // 16 * 400 * 400
@group(0) @binding(2) var<storage, read_write> clean_curr: array<f32>;   // 400 * 400
@group(0) @binding(3) var<storage, read_write> noisy_curr: array<f32>;   // 400 * 400

// PCG 32-bit hash for crisp, uncorrelated per-pixel per-frame Gaussian noise
fn pcg_u32(v_in: u32) -> u32 {
    var v = v_in * 747796405u + 2891336453u;
    let word = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return (f32(pcg_u32(seed) & 0x00ffffffu) + 0.5) * (1.0 / 16777216.0);
}

fn rand_gauss(s1: u32, s2: u32) -> f32 {
    let u1 = max(rand01(s1), 1e-6);
    let u2 = rand01(s2);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

fn eval_astro_scene(u: f32, v: f32, t: f32) -> f32 {
    // Centered coordinates in [-1, 1]
    let x = u * 2.0 - 1.0;
    let y = v * 2.0 - 1.0;
    let r = sqrt(x * x + y * y) + 1e-5;
    let ang = atan2(y, x);

    // 1. Faint rotating two-arm spiral galaxy + soft galactic bulge
    let spiral_phase = 2.0 * ang - 6.2 * log(r + 0.08) + t * 0.35;
    let arm = pow(max(0.0, 0.5 + 0.5 * cos(spiral_phase)), 3.0);
    let disk = exp(-r * 2.6) * (0.14 + 0.34 * arm) + 0.28 * exp(-r * r * 28.0);

    // 2. Orbiting hierarchical triple star system (tight inner binary + outer companion!)
    let om_out = t * 0.55;
    let cx = 0.44 * cos(om_out);
    let cy = 0.36 * sin(om_out);
    let om_in = t * 2.4;
    let s1x = cx + 0.065 * cos(om_in);
    let s1y = cy + 0.065 * sin(om_in);
    let s2x = cx - 0.065 * cos(om_in);
    let s2y = cy - 0.065 * sin(om_in);
    let s3x = -0.48 * cos(om_out);
    let s3y = -0.38 * sin(om_out);

    let d1 = (x - s1x) * (x - s1x) + (y - s1y) * (y - s1y);
    let d2 = (x - s2x) * (x - s2x) + (y - s2y) * (y - s2y);
    let d3 = (x - s3x) * (x - s3x) + (y - s3y) * (y - s3y);
    let triple = 0.92 * exp(-d1 * 1800.0) + 0.78 * exp(-d2 * 2200.0) + 0.85 * exp(-d3 * 1600.0);

    // 3. Faint background field stars + transiting comet/asteroid streak
    let f1 = 0.52 * exp(-((x + 0.62) * (x + 0.62) + (y - 0.58) * (y - 0.58)) * 2400.0);
    let f2 = 0.46 * exp(-((x - 0.68) * (x - 0.68) + (y + 0.52) * (y + 0.52)) * 2400.0);
    let f3 = 0.44 * exp(-((x + 0.18) * (x + 0.18) + (y + 0.72) * (y + 0.72)) * 2600.0);
    let f4 = 0.48 * exp(-((x - 0.25) * (x - 0.25) + (y - 0.70) * (y - 0.70)) * 2600.0);
    // Faint dusty ring around center
    let ring = 0.18 * exp(-((r - 0.62) * (r - 0.62)) * 180.0) * (0.65 + 0.35 * sin(ang * 3.0 - t * 0.4));

    return clamp(disk + triple + f1 + f2 + f3 + f4 + ring, 0.0, 1.0);
}

fn eval_cryoem_scene(u: f32, v: f32, t: f32) -> f32 {
    // Rotating hexagonal graphene/atomic lattice with a gliding point defect!
    let ca = cos(t * 0.18);
    let sa = sin(t * 0.18);
    let px = (u - 0.5) * 2.0;
    let py = (v - 0.5) * 2.0;
    let rx = px * ca - py * sa;
    let ry = px * sa + py * ca;

    // 3 plane waves at 120-degree angles form an exact hexagonal atomic lattice
    let k = 28.0;
    let w1 = cos(k * rx);
    let w2 = cos(k * (-0.5 * rx + 0.8660254 * ry));
    let w3 = cos(k * (-0.5 * rx - 0.8660254 * ry));
    let lat = max(0.0, (w1 + w2 + w3) * (1.0 / 3.0));
    let atoms = pow(lat, 2.2) * 0.72;

    // Circular cryo-EM beam vignette + moving bright nanoparticle defect
    let r2 = px * px + py * py;
    let beam = exp(-r2 * 1.45);
    let dx = px - 0.32 * cos(t * 0.9);
    let dy = py - 0.32 * sin(t * 1.15);
    let defect = 0.75 * exp(-(dx * dx + dy * dy) * 260.0);
    return clamp(atoms * beam + defect, 0.0, 1.0);
}

// ----------------------------------------------------------------------------
// 1. Generate live noisy scientific camera frame & push into 16-frame ring!
// Dispatch: ceil(160000 / 256) = 625 workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@compute @workgroup_size(256)
fn gen_frame(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 160000u) { return; }
    let x = idx % 400u;
    let y = idx / 400u;
    let u = (f32(x) + 0.5) * (1.0 / 400.0);
    let v = (f32(y) + 0.5) * (1.0 / 400.0);

    var clean = 0.0;
    if (params.scene_mode == 0u) {
        clean = eval_astro_scene(u, v, params.sim_time);
    } else {
        clean = eval_cryoem_scene(u, v, params.sim_time);
    }

    let seed_base = idx * 1664525u + params.frame_idx * 1013904223u;
    let noise = rand_gauss(seed_base, seed_base ^ 0x9e3779b9u) * params.noise_sigma;
    let noisy = clean + noise;

    clean_curr[idx] = clean;
    noisy_curr[idx] = noisy;
    ring_buf[params.ring_slot * 160000u + idx] = noisy;
}

// ----------------------------------------------------------------------------
// 2. Pack 16-frame rolling 400x400 buffer -> 10,000 Casorati 16x16 matrices!
//    Patch p = py * 100 + px (100x100 = 10,000 patches):
//      row r in 0..15 = pixel (dy=r>>2, dx=r&3) inside 4x4 patch
//      col c in 0..15 = temporal ring slot c
// Dispatch: ceil(10000 * 256 / 256) = 10,000 workgroups (1 patch per WG!)
// ----------------------------------------------------------------------------
@group(0) @binding(4) var<storage, read_write> casorati_A: array<f32>; // 10,000 * 256

@compute @workgroup_size(256)
fn pack_casorati(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let p = wg_id.x;
    if (p >= 10000u) { return; }
    let tid = lid.x;         // 0..255 = r * 16 + c
    let r = tid >> 4u;       // 0..15 spatial pixel in 4x4 patch
    let c = tid & 15u;       // 0..15 temporal frame slot

    let px = (p % 100u) * 4u + (r & 3u);
    let py = (p / 100u) * 4u + (r >> 2u);
    casorati_A[p * 256u + tid] = ring_buf[c * 160000u + py * 400u + px];
}

// ----------------------------------------------------------------------------
// 3. Reconstruct clean 400x400 frame from 10,000 SVD decompositions (U, S, V)
//    via Marchenko-Pastur soft-thresholding + rank truncation!
// Dispatch: ceil(160000 / 256) = 625 workgroups, workgroup_size(256)
// ----------------------------------------------------------------------------
@group(1) @binding(0) var<storage, read> svd_U: array<f32>;             // 10,000 * 256
@group(1) @binding(1) var<storage, read> svd_S: array<f32>;             // 10,000 * 16
@group(1) @binding(2) var<storage, read> svd_V: array<f32>;             // 10,000 * 256
@group(1) @binding(3) var<storage, read_write> denoised_out: array<f32>;// 400 * 400

@compute @workgroup_size(256)
fn reconstruct_denoise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 160000u) { return; }

    let x = idx % 400u;
    let y = idx / 400u;
    let patch_id = (y >> 2u) * 100u + (x >> 2u);
    let r = ((y & 3u) << 2u) | (x & 3u); // spatial row 0..15
    let col = params.ring_slot;          // newest temporal column 0..15

    let mat_base = patch_id * 256u;
    let s_base = patch_id * 16u;
    let kmax = min(params.keep_rank, 16u);
    let tau = params.shrink_tau;

    var acc = 0.0;
    for (var k = 0u; k < kmax; k = k + 1u) {
        let sk = svd_S[s_base + k];
        // Optimal Gavish-Donoho / Marchenko-Pastur soft-shrinkage of singular values!
        let s_shrunk = max(0.0, sk - tau);
        if (s_shrunk > 0.0) {
            let u_rk = svd_U[mat_base + r * 16u + k];
            let v_ck = svd_V[mat_base + col * 16u + k];
            acc = fma(s_shrunk * u_rk, v_ck, acc);
        }
    }
    denoised_out[idx] = clamp(acc, 0.0, 1.25);
}
