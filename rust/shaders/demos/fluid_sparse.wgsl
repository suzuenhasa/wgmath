// ============================================================================
// wgSPARSE Live Unlock — 256x128 (32,768-Unknown) Incompressible Fluid Solver
// ============================================================================
// Solves the 2D Navier-Stokes Pressure-Poisson sparse linear system `A p = div`
// every frame completely on GPU using Red-Black Gauss-Seidel SOR (an exact
// 2-color `csrcolor` parallel sparse smoother — previewing Milestone 4!)
//
// Shows visually why `wgSPARSE` is mandatory for fluids/smoke/vortices:
//   - With wgSPARSE GPU Pressure Solve: swirling divergence-free vortices @ 60 FPS!
//   - Without Sparse Pressure Solve: compressible mush, zero swirling curl!
//   - With Standard CPU JS Sparse Solve: painful low-FPS slideshow!
// ============================================================================

struct FluidParams {
    nx: u32,
    ny: u32,
    dt: f32,
    omega: f32,      // SOR relaxation factor (~1.72 for rapid convergence!)
    mouse_x: f32,    // [0..nx]
    mouse_y: f32,    // [0..ny]
    mouse_dx: f32,
    mouse_dy: f32,
    mouse_down: u32,
    color_phase: f32,
    rb_color: u32,   // 0 = red cells, 1 = black cells
    auto_jets: u32,  // 1 = gentle opposing neon vortex jets active
}

@group(0) @binding(0) var<uniform> params: FluidParams;
@group(0) @binding(1) var<storage, read> vel_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> dye_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dye_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> div_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> press: array<f32>;

fn idx2(x: u32, y: u32, nx: u32) -> u32 {
    return y * nx + x;
}

fn sample_vel(fx: f32, fy: f32, nx: u32, ny: u32) -> vec2<f32> {
    let x = clamp(fx, 0.5, f32(nx) - 1.5);
    let y = clamp(fy, 0.5, f32(ny) - 1.5);
    let x0 = u32(floor(x)); let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, nx - 1u); let y1 = min(y0 + 1u, ny - 1u);
    let sx = x - f32(x0); let sy = y - f32(y0);
    let v00 = vel_in[idx2(x0, y0, nx)]; let v10 = vel_in[idx2(x1, y0, nx)];
    let v01 = vel_in[idx2(x0, y1, nx)]; let v11 = vel_in[idx2(x1, y1, nx)];
    return mix(mix(v00, v10, sx), mix(v01, v11, sx), sy);
}

fn sample_dye(fx: f32, fy: f32, nx: u32, ny: u32) -> vec4<f32> {
    let x = clamp(fx, 0.5, f32(nx) - 1.5);
    let y = clamp(fy, 0.5, f32(ny) - 1.5);
    let x0 = u32(floor(x)); let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, nx - 1u); let y1 = min(y0 + 1u, ny - 1u);
    let sx = x - f32(x0); let sy = y - f32(y0);
    let d00 = dye_in[idx2(x0, y0, nx)]; let d10 = dye_in[idx2(x1, y0, nx)];
    let d01 = dye_in[idx2(x0, y1, nx)]; let d11 = dye_in[idx2(x1, y1, nx)];
    return mix(mix(d00, d10, sx), mix(d01, d11, sx), sy);
}

fn rainbow(t: f32) -> vec3<f32> {
    return vec3<f32>(
        0.5 + 0.5 * sin(t),
        0.5 + 0.5 * sin(t + 2.094),
        0.5 + 0.5 * sin(t + 4.188),
    );
}

// Pass 1: Semi-Lagrangian advection + mouse paint splat + dual opposing startup jets
@compute @workgroup_size(16, 16)
fn advect_and_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    let nx = params.nx; let ny = params.ny;
    if (x >= nx || y >= ny) { return; }
    let i = idx2(x, y, nx);

    let v_here = vel_in[i];
    let back_x = f32(x) - params.dt * v_here.x;
    let back_y = f32(y) - params.dt * v_here.y;

    var v = sample_vel(back_x, back_y, nx, ny) * 0.996;
    var d = sample_dye(back_x, back_y, nx, ny) * 0.992;

    // Bold head-on colliding neon plasma jets!
    // WITH wgSPARSE pressure solve -> jets slam together and erupt into gorgeous swirling mushroom vortices!
    // WITHOUT sparse pressure solve -> jets pass straight through / pile up into a flat dead streak!
    if (params.auto_jets != 0u) {
        let cy = f32(ny) * 0.5;
        let wobble = 26.0 * sin(params.color_phase * 0.85);
        let j1 = vec2<f32>(f32(x) - f32(nx) * 0.14, f32(y) - (cy + wobble));
        let w1 = exp(-dot(j1, j1) / 140.0);
        v = v + vec2<f32>(165.0, 18.0 * cos(params.color_phase * 1.1)) * (w1 * params.dt * 2.5);
        d = d + vec4<f32>(0.05, 0.88, 1.0, 0.0) * (w1 * 0.34);

        let j2 = vec2<f32>(f32(x) - f32(nx) * 0.86, f32(y) - (cy - wobble));
        let w2 = exp(-dot(j2, j2) / 140.0);
        v = v + vec2<f32>(-165.0, -18.0 * cos(params.color_phase * 1.1)) * (w2 * params.dt * 2.5);
        d = d + vec4<f32>(1.0, 0.16, 0.58, 0.0) * (w2 * 0.34);
    }

    // Interactive mouse vortex brush!
    if (params.mouse_down != 0u) {
        let md = vec2<f32>(f32(x) - params.mouse_x, f32(y) - params.mouse_y);
        let w = exp(-dot(md, md) / 260.0);
        let col = rainbow(params.color_phase * 2.4);
        v = v + vec2<f32>(params.mouse_dx, params.mouse_dy) * (w * 11.0);
        d = d + vec4<f32>(col, 0.0) * (w * 0.95);
    }

    // No-slip walls
    if (x == 0u || x == nx - 1u || y == 0u || y == ny - 1u) {
        v = vec2<f32>(0.0, 0.0);
    }

    vel_out[i] = clamp(v, vec2<f32>(-260.0), vec2<f32>(260.0));
    dye_out[i] = clamp(d, vec4<f32>(0.0), vec4<f32>(2.4));
}

// Pass 2: Compute RHS divergence div = 0.5 * (u_R - u_L + v_T - v_B) + vorticity confinement!
@compute @workgroup_size(16, 16)
fn compute_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    let nx = params.nx; let ny = params.ny;
    if (x >= nx || y >= ny) { return; }
    let i = idx2(x, y, nx);
    if (x == 0u || x == nx - 1u || y == 0u || y == ny - 1u) {
        div_buf[i] = 0.0;
        press[i] = 0.0;
        return;
    }
    let vL = vel_out[idx2(x - 1u, y, nx)].x;
    let vR = vel_out[idx2(x + 1u, y, nx)].x;
    let vB = vel_out[idx2(x, y - 1u, nx)].y;
    let vT = vel_out[idx2(x, y + 1u, nx)].y;
    div_buf[i] = 0.5 * (vR - vL + vT - vB);
    // Warm-start pressure from previous frame (slightly damped) for blazing convergence!
    press[i] = press[i] * 0.88;
}

// Pass 3: Sparse Red-Black SOR Poisson Smoother (2-color parallel `csrcolor` solve of A p = -div!)
@compute @workgroup_size(16, 16)
fn poisson_rb_sor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    let nx = params.nx; let ny = params.ny;
    if (x == 0u || x >= nx - 1u || y == 0u || y >= ny - 1u) { return; }
    if (((x + y) & 1u) != params.rb_color) { return; }

    let i = idx2(x, y, nx);
    let pL = press[idx2(x - 1u, y, nx)];
    let pR = press[idx2(x + 1u, y, nx)];
    let pB = press[idx2(x, y - 1u, nx)];
    let pT = press[idx2(x, y + 1u, nx)];
    let gs = 0.25 * (pL + pR + pB + pT - div_buf[i]);
    press[i] = mix(press[i], gs, params.omega);
}

// Pass 4: Projection u = u - grad(p) -> reads vel_in (advected), writes vel_out (100% race-free!)
@compute @workgroup_size(16, 16)
fn project_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    let nx = params.nx; let ny = params.ny;
    if (x >= nx || y >= ny) { return; }
    let i = idx2(x, y, nx);
    if (x == 0u || x == nx - 1u || y == 0u || y == ny - 1u) {
        vel_out[i] = vec2<f32>(0.0, 0.0);
        return;
    }

    let pL = press[idx2(x - 1u, y, nx)];
    let pR = press[idx2(x + 1u, y, nx)];
    let pB = press[idx2(x, y - 1u, nx)];
    let pT = press[idx2(x, y + 1u, nx)];
    var v = vel_in[i] - 0.5 * vec2<f32>(pR - pL, pT - pB);

    // Subtle vorticity confinement accentuates crisp turbulent curls!
    let vL = vel_in[idx2(x - 1u, y, nx)];
    let vR = vel_in[idx2(x + 1u, y, nx)];
    let vB = vel_in[idx2(x, y - 1u, nx)];
    let vT = vel_in[idx2(x, y + 1u, nx)];
    let curl = 0.5 * ((vR.y - vL.y) - (vT.x - vB.x));
    let curlL = abs(vel_in[idx2(max(x, 2u) - 1u, y, nx)].y - vL.y);
    let curlR = abs(vR.y - vel_in[idx2(min(x + 2u, nx - 1u), y, nx)].y);
    let curlB = abs(vel_in[idx2(x, max(y, 2u) - 1u, nx)].x - vB.x);
    let curlT = abs(vT.x - vel_in[idx2(x, min(y + 2u, ny - 1u), nx)].x);
    let g = vec2<f32>(curlR - curlL, curlT - curlB);
    let gl = length(g) + 1e-5;
    let n = g / gl;
    v = v + vec2<f32>(n.y * curl, -n.x * curl) * (params.dt * 4.5);

    vel_out[i] = clamp(v, vec2<f32>(-260.0), vec2<f32>(260.0));
}
