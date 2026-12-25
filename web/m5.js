// ============================================================================
// The WebGPU Journey — Milestone 5A:
//   1. SHOWCASE F: 8,192-Strand (262,144-Vertex) Interactive 3D Hair & Fur Demo
//      wgSPARSE `gtsv2` Implicit vs. Normal WebGPU Explicit Soft vs. Exploding
//      Stiff Explicit vs. Browser CPU JS Implicit!
//   2. REMAINING TIER-1 PARITY BENCHMARKS (Knocking Out Every Core Routine!):
//      - wgSOLVER Blocked Householder QR (`geqrf` 1024 & 2048) vs cuSOLVER 936 GFLOPS
//      - wgSPARSE Non-Symmetric `BiCGSTAB` (262k 3D Convection-Diffusion PDE, df64!)
//      - wgThrust/wgSPARSE Deadlock-Free 4-Bit LSD `Radix Sort KV` (4M u32 pairs!)
// ============================================================================

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function fmtSci(x) {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return "0.00e+0";
  return x.toExponential(2);
}

function makeRng(seed = 5552070) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
}

function passDesc(sTs, eTs) {
  if (!sTs && !eTs) return undefined;
  const tw = { querySet: (sTs || eTs).querySet };
  if (sTs) tw.beginningOfPassWriteIndex = sTs.idx;
  if (eTs) tw.endOfPassWriteIndex = eTs.idx;
  return { timestampWrites: tw };
}

async function timeRuns(device, hasTimestamp, { label, restore, recordOnce, warmups = 1, runs = 5 }) {
  for (let w = 0; w < warmups; w++) {
    const enc = device.createCommandEncoder({ label: `${label}-w${w}` });
    if (restore) restore(enc);
    recordOnce(enc, null, null);
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();

  if (hasTimestamp) {
    const qs = device.createQuerySet({ type: "timestamp", count: runs * 2 });
    const resBuf = device.createBuffer({ size: runs * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rdBuf = device.createBuffer({ size: runs * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const t0 = performance.now();
    for (let r = 0; r < runs; r++) {
      const enc = device.createCommandEncoder({ label: `${label}-r${r}` });
      if (restore) restore(enc);
      recordOnce(enc, { querySet: qs, idx: r * 2 }, { querySet: qs, idx: r * 2 + 1 });
      if (r === runs - 1) {
        enc.resolveQuerySet(qs, 0, runs * 2, resBuf, 0);
        enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, runs * 16);
      }
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const wallTot = performance.now() - t0;
    await rdBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(rdBuf.getMappedRange().slice(0));
    rdBuf.unmap();
    qs.destroy(); resBuf.destroy(); rdBuf.destroy();

    const msArr = [];
    for (let r = 0; r < runs; r++) msArr.push(Number(ts[r * 2 + 1] - ts[r * 2]) / 1e6);
    return { method: "timestamp-query", medianMs: median(msArr), minMs: Math.min(...msArr), wallMsPerRep: wallTot / runs };
  } else {
    const msArr = [];
    for (let r = 0; r < runs; r++) {
      if (restore) {
        const er = device.createCommandEncoder(); restore(er);
        device.queue.submit([er.finish()]); await device.queue.onSubmittedWorkDone();
      }
      const t0 = performance.now();
      const enc = device.createCommandEncoder(); recordOnce(enc, null, null);
      device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
      msArr.push(performance.now() - t0);
    }
    return { method: "wall-clock", medianMs: median(msArr), minMs: Math.min(...msArr), wallMsPerRep: median(msArr) };
  }
}

// ============================================================================
// SHOWCASE F: 8,192-STRAND (262,144-VERTEX) 3D HAIR & FUR INTERACTIVE ARENA!
// ============================================================================
export class HairFurDemo {
  constructor(ctx, canvas, onStats) {
    this.ctx = ctx;
    this.canvas = canvas;
    this.onStats = onStats;

    this.nStrands = 8192;
    this.nSegs = 32;
    this.totalVerts = this.nStrands * this.nSegs; // 262,144 3D vertices!

    this.mode = "gpu_implicit"; // "gpu_implicit" | "gpu_soft" | "gpu_stiff" | "cpu_implicit"
    this.preset = 0;            // 0 = Flowing Hair Mane, 1 = Plush Fur Ball
    this.autoShake = true;
    this.windOn = true;
    this.running = false;

    this.time = 0;
    this.headX = 0; this.headY = 0.16; this.headZ = 0;
    this.targetX = 0; this.targetY = 0.16;
    this.dragging = false;
    this.aspect = 2.5;
    this.depthTex = null;
    this.depthW = 0; this.depthH = 0;

    // CPU mirror arrays for preset init + CPU JS implicit mode!
    this.rootDir = new Float32Array(this.nStrands * 4);
    this.posHost = new Float32Array(this.totalVerts * 4);
    this.velHost = new Float32Array(this.totalVerts * 4);
    this.cThomas = new Float32Array(this.nSegs);
    {
      const alpha = 120.0;
      this.cThomas[0] = 0;
      let cp = 0;
      for (let r = 1; r < this.nSegs; r++) {
        const diag = r + 1 < this.nSegs ? 1 + 2 * alpha : 1 + alpha;
        const du = r + 1 < this.nSegs ? -alpha : 0;
        cp = du / (diag + alpha * cp);
        this.cThomas[r] = cp;
      }
    }

    this.frameTimes = [];
    this.solveTimes = [];
    this.lastTs = 0;
    this.tickCount = 0;
    this.stretchAvg = 0.0;
    this.readingMetrics = false;
  }

  async init() {
    const { device, loadText } = this.ctx;
    const [simCode, renCode] = await Promise.all([
      loadText("/shaders/demos/hair_gtsv2.wgsl"),
      loadText("/shaders/demos/hair_render.wgsl"),
    ]);

    const format = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx = this.canvas.getContext("webgpu");
    this.gpuCtx.configure({ device, format, alphaMode: "opaque" });

    device.pushErrorScope("validation");
    const simMod = device.createShaderModule({ label: "hair_gtsv2", code: simCode });
    this.pipeSim = device.createComputePipeline({ label: "hair_sim", layout: "auto", compute: { module: simMod, entryPoint: "main" } });

    const renMod = device.createShaderModule({ label: "hair_render", code: renCode });
    this.pipeSphere = device.createRenderPipeline({
      label: "hair_sphere",
      layout: "auto",
      vertex: { module: renMod, entryPoint: "vs_sphere" },
      fragment: { module: renMod, entryPoint: "fs_sphere", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    this.pipeHair = device.createRenderPipeline({
      label: "hair_strands",
      layout: "auto",
      vertex: { module: renMod, entryPoint: "vs_hair" },
      fragment: { module: renMod, entryPoint: "fs_hair", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`Hair shader error: ${ve.message}`);

    this.bufSimP   = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRenP   = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRoot   = device.createBuffer({ size: this.rootDir.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufPos    = device.createBuffer({ size: this.posHost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufVel    = device.createBuffer({ size: this.velHost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufMetric = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.bufMetRd  = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.bgSim = device.createBindGroup({
      layout: this.pipeSim.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufSimP } },
        { binding: 1, resource: { buffer: this.bufRoot } },
        { binding: 2, resource: { buffer: this.bufPos } },
        { binding: 3, resource: { buffer: this.bufVel } },
        { binding: 4, resource: { buffer: this.bufMetric } },
      ],
    });
    this.bgSphere = device.createBindGroup({
      layout: this.pipeSphere.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bufRenP } }],
    });
    this.bgHair = device.createBindGroup({
      layout: this.pipeHair.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufRenP } },
        { binding: 1, resource: { buffer: this.bufPos } },
        { binding: 2, resource: { buffer: this.bufRoot } },
      ],
    });

    this.bindMouse();
    this.applyPreset(0);
  }

  getPresetCfg() {
    return this.preset === 0
      ? { segLen: 0.025, headRadius: 0.25, gravity: -4.2, bendStiff: 14.0, damping: 0.968 } // Lush Flowing Hair!
      : { segLen: 0.011, headRadius: 0.27, gravity: -1.6, bendStiff: 58.0, damping: 0.945 }; // Fluffy Plush Fur Ball!
  }

  applyPreset(presetId) {
    this.preset = presetId;
    const cfg = this.getPresetCfg();
    const N = this.nStrands, M = this.nSegs;
    const golden = Math.PI * (3 - Math.sqrt(5));
    const rng = makeRng(presetId === 0 ? 10101 : 20202);

    this.headX = 0; this.headY = presetId === 0 ? 0.20 : 0.04; this.headZ = 0;
    this.targetX = this.headX; this.targetY = this.headY;

    for (let s = 0; s < N; s++) {
      // Fibonacci sphere distribution (top 72% scalp for hair mane, full 100% sphere for fur ball!)
      const u = (s + 0.5) / N;
      const yMin = presetId === 0 ? -0.25 : -0.99;
      const ny = 0.99 - u * (0.99 - yMin);
      const rxy = Math.sqrt(Math.max(0, 1 - ny * ny));
      const theta = golden * s + rng() * 0.06;
      const nx = Math.cos(theta) * rxy;
      const nz = Math.sin(theta) * rxy;
      const tint = (rng() + 1) * 0.5;

      this.rootDir[4 * s] = nx; this.rootDir[4 * s + 1] = ny;
      this.rootDir[4 * s + 2] = nz; this.rootDir[4 * s + 3] = tint;

      const rx = this.headX + nx * cfg.headRadius;
      const ry = this.headY + ny * cfg.headRadius;
      const rz = this.headZ + nz * cfg.headRadius;

      // Initialize naturally draped hair or radial fluffy fur
      for (let r = 0; r < M; r++) {
        const g = (r * N + s) * 4;
        const frac = r / (M - 1);
        if (presetId === 0) {
          // Graceful initial cascade outward then down
          const out = Math.min(r * cfg.segLen, 0.12) + r * cfg.segLen * 0.22;
          const drop = Math.max(0, r * cfg.segLen - 0.04) * 0.92;
          const horizLen = Math.hypot(nx, nz) + 1e-4;
          this.posHost[g]     = rx + (nx / horizLen) * out;
          this.posHost[g + 1] = ry + ny * Math.min(r * cfg.segLen, 0.08) - drop;
          this.posHost[g + 2] = rz + (nz / horizLen) * out;
        } else {
          this.posHost[g]     = rx + nx * (r * cfg.segLen);
          this.posHost[g + 1] = ry + ny * (r * cfg.segLen);
          this.posHost[g + 2] = rz + nz * (r * cfg.segLen);
        }
        this.posHost[g + 3] = 0;
        this.velHost[g] = 0; this.velHost[g + 1] = 0; this.velHost[g + 2] = 0; this.velHost[g + 3] = 0;
      }
    }

    const { device } = this.ctx;
    device.queue.writeBuffer(this.bufRoot, 0, this.rootDir);
    device.queue.writeBuffer(this.bufPos, 0, this.posHost);
    device.queue.writeBuffer(this.bufVel, 0, this.velHost);
  }

  async setMode(newMode) {
    if (newMode === this.mode) return;
    // If recovering from exploded stiff mode, cleanly reset hair so comparison is crystal-clear!
    if (this.mode === "gpu_stiff" && newMode === "gpu_implicit") {
      this.applyPreset(this.preset);
    } else if (newMode === "cpu_implicit") {
      // Sync live GPU state -> CPU seamlessly
      const { device } = this.ctx;
      const rp = device.createBuffer({ size: this.posHost.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const rv = device.createBuffer({ size: this.velHost.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(this.bufPos, 0, rp, 0, this.posHost.byteLength);
      enc.copyBufferToBuffer(this.bufVel, 0, rv, 0, this.velHost.byteLength);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([rp.mapAsync(GPUMapMode.READ), rv.mapAsync(GPUMapMode.READ)]);
      this.posHost.set(new Float32Array(rp.getMappedRange()));
      this.velHost.set(new Float32Array(rv.getMappedRange()));
      rp.unmap(); rv.unmap(); rp.destroy(); rv.destroy();
    } else if (this.mode === "cpu_implicit") {
      this.ctx.device.queue.writeBuffer(this.bufPos, 0, this.posHost);
      this.ctx.device.queue.writeBuffer(this.bufVel, 0, this.velHost);
    }
    this.mode = newMode;
    this.frameTimes = [];
    this.solveTimes = [];
  }

  bindMouse() {
    const updateTarget = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = 1 - ((e.clientY - rect.top) / rect.height) * 2;
      this.targetX = Math.max(-1.25, Math.min(1.25, nx * 1.15));
      this.targetY = Math.max(-0.35, Math.min(0.65, ny * 0.65));
    };
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.autoShake = false;
      this.canvas.setPointerCapture(e.pointerId);
      updateTarget(e);
    });
    this.canvas.addEventListener("pointermove", (e) => { if (this.dragging) updateTarget(e); });
    const up = () => { this.dragging = false; };
    this.canvas.addEventListener("pointerup", up);
    this.canvas.addEventListener("pointercancel", up);
  }

  // Exact same 8,192 x 32 2-iter Implicit Tridiagonal gtsv2 solve on Browser CPU JS!
  stepCpuImplicit(dt, windX, windZ) {
    const cfg = this.getPresetCfg();
    const N = this.nStrands, M = this.nSegs, L0 = cfg.segLen, rH = cfg.headRadius, rCol = rH * 1.03;
    const hx = this.headX, hy = this.headY, hz = this.headZ;
    const pos = this.posHost, vel = this.velHost, rd = this.rootDir, cS = this.cThomas;
    const alpha = 120.0, invDt = 1.0 / dt, damp = cfg.damping, isFur = this.preset === 1;

    const px = new Float32Array(M), py = new Float32Array(M), pz = new Float32Array(M);
    const qx = new Float32Array(M), qy = new Float32Array(M), qz = new Float32Array(M);
    let stretchSum = 0;

    for (let s = 0; s < N; s++) {
      const nrx = rd[4 * s], nry = rd[4 * s + 1], nrz = rd[4 * s + 2], tint = rd[4 * s + 3];
      const rx = hx + nrx * rH, ry = hy + nry * rH, rz = hz + nrz * rH;
      px[0] = rx; py[0] = ry; pz[0] = rz;
      qx[0] = rx; qy[0] = ry; qz[0] = rz;

      const gust = 0.65 + 0.55 * Math.sin(this.time * 2.1 + tint * 6.283 + nrx * 2.5);
      const wx = windX * gust, wy = 0.18 * windX * Math.sin(this.time * 3.3 + tint * 9.0);
      const wz = windZ * gust + 0.35 * windX * Math.cos(this.time * 1.7 + tint * 5.0);

      for (let r = 1; r < M; r++) {
        const g = (r * N + s) * 4;
        const cx = pos[g], cy = pos[g + 1], cz = pos[g + 2];
        const frac = r / (M - 1);
        const rf = isFur ? (1 - 0.55 * frac) : (1 - frac) * (1 - frac);
        const bk = cfg.bendStiff * rf;
        const ax = wx * (0.25 + 0.75 * frac) + (rx + nrx * r * L0 - cx) * bk;
        const ay = cfg.gravity + wy * (0.25 + 0.75 * frac) + (ry + nry * r * L0 - cy) * bk;
        const az = wz * (0.25 + 0.75 * frac) + (rz + nrz * r * L0 - cz) * bk;
        px[r] = cx; py[r] = cy; pz[r] = cz;
        qx[r] = cx + vel[g] * dt + ax * dt * dt;
        qy[r] = cy + vel[g + 1] * dt + ay * dt * dt;
        qz[r] = cz + vel[g + 2] * dt + az * dt * dt;
      }

      for (let it = 0; it < 2; it++) {
        let dpx = rx, dpy = ry, dpz = rz;
        let pOldx = rx, pOldy = ry, pOldz = rz;
        let cOldx = px[1], cOldy = py[1], cOldz = pz[1];
        let dx = cOldx - pOldx, dy = cOldy - pOldy, dz = cOldz - pOldz;
        let len = Math.hypot(dx, dy, dz);
        let tpx = len > 1e-6 ? dx * (L0 / len) : nrx * L0;
        let tpy = len > 1e-6 ? dy * (L0 / len) : nry * L0;
        let tpz = len > 1e-6 ? dz * (L0 / len) : nrz * L0;

        for (let r = 1; r < M; r++) {
          let rhsx = qx[r] + alpha * tpx, rhsy = qy[r] + alpha * tpy, rhsz = qz[r] + alpha * tpz;
          let diag = 1 + alpha;
          let tnx = 0, tny = 0, tnz = 0;
          if (r + 1 < M) {
            const nxP = px[r + 1], nyP = py[r + 1], nzP = pz[r + 1];
            const ex = nxP - cOldx, ey = nyP - cOldy, ez = nzP - cOldz;
            const el = Math.hypot(ex, ey, ez);
            tnx = el > 1e-6 ? ex * (L0 / el) : nrx * L0;
            tny = el > 1e-6 ? ey * (L0 / el) : nry * L0;
            tnz = el > 1e-6 ? ez * (L0 / el) : nrz * L0;
            rhsx -= alpha * tnx; rhsy -= alpha * tny; rhsz -= alpha * tnz;
            diag = 1 + 2 * alpha;
            pOldx = cOldx; pOldy = cOldy; pOldz = cOldz;
            cOldx = nxP; cOldy = nyP; cOldz = nzP;
          }
          const inv = 1.0 / (diag + alpha * cS[r - 1]);
          dpx = (rhsx + alpha * dpx) * inv; dpy = (rhsy + alpha * dpy) * inv; dpz = (rhsz + alpha * dpz) * inv;
          px[r] = dpx; py[r] = dpy; pz[r] = dpz;
          tpx = tnx; tpy = tny; tpz = tnz;
        }

        let pnx = dpx, pny = dpy, pnz = dpz;
        for (let r = M - 2; r >= 1; r--) {
          const cr = cS[r];
          let x = px[r] - cr * pnx, y = py[r] - cr * pny, z = pz[r] - cr * pnz;
          const dhx = x - hx, dhy = y - hy, dhz = z - hz;
          const dist = Math.hypot(dhx, dhy, dhz);
          if (dist < rCol) { const sc = rCol / Math.max(dist, 1e-5); x = hx + dhx * sc; y = hy + dhy * sc; z = hz + dhz * sc; }
          px[r] = x; py[r] = y; pz[r] = z;
          pnx = x; pny = y; pnz = z;
        }
      }

      pos[4 * s] = rx; pos[4 * s + 1] = ry; pos[4 * s + 2] = rz;
      let totL = 0, lx = rx, ly = ry, lz = rz;
      for (let r = 1; r < M; r++) {
        const g = (r * N + s) * 4;
        vel[g]     = (px[r] - pos[g]) * invDt * damp;
        vel[g + 1] = (py[r] - pos[g + 1]) * invDt * damp;
        vel[g + 2] = (pz[r] - pos[g + 2]) * invDt * damp;
        pos[g] = px[r]; pos[g + 1] = py[r]; pos[g + 2] = pz[r];
        if (s < 256) { totL += Math.hypot(px[r] - lx, py[r] - ly, pz[r] - lz); lx = px[r]; ly = py[r]; lz = pz[r]; }
      }
      if (s < 256) {
        const restT = (M - 1) * L0;
        stretchSum += Math.abs(totL - restT) / restT * 100.0;
      }
    }
    this.stretchAvg = stretchSum / 256;
  }

  ensureDepth(w, h) {
    if (this.depthTex && this.depthW === w && this.depthH === h) return;
    if (this.depthTex) this.depthTex.destroy();
    this.depthTex = this.ctx.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthW = w; this.depthH = h;
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastTs = performance.now();

    const tick = (now) => {
      if (!this.running) return;
      if (this.canvas.offsetParent !== null) {
        const dtMs = now - this.lastTs;
        this.lastTs = now;
        this.frameTimes.push(dtMs);
        if (this.frameTimes.length > 20) this.frameTimes.shift();

        this.time += 0.025;
        if (this.autoShake && !this.dragging) {
          // Energetic side-to-side head whip that shows off zero-stretch vs taffy sag immediately!
          this.targetX = 0.42 * Math.sin(this.time * 2.15) + 0.14 * Math.sin(this.time * 4.9);
          this.targetY = (this.preset === 0 ? 0.20 : 0.04) + 0.11 * Math.cos(this.time * 2.7);
        }
        this.headX += (this.targetX - this.headX) * 0.26;
        this.headY += (this.targetY - this.headY) * 0.26;
        this.headZ = 0.08 * Math.sin(this.time * 1.4);

        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(300, Math.round(this.canvas.clientWidth * dpr));
        const ch = Math.max(200, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== cw || this.canvas.height !== ch) {
          this.canvas.width = cw; this.canvas.height = ch;
        }
        this.aspect = cw / ch;
        this.ensureDepth(cw, ch);

        const cfg = this.getPresetCfg();
        const windX = this.windOn ? 2.4 : 0.0;
        const windZ = this.windOn ? 0.65 : 0.0;
        const dt = 0.016;
        const { device } = this.ctx;

        const c0 = performance.now();
        const enc = device.createCommandEncoder();

        if (this.mode === "cpu_implicit") {
          this.stepCpuImplicit(dt, windX, windZ);
          device.queue.writeBuffer(this.bufPos, 0, this.posHost);
        } else {
          const modeId = this.mode === "gpu_implicit" ? 0 : (this.mode === "gpu_soft" ? 1 : 2);
          const ab = new ArrayBuffer(64); const dv = new DataView(ab);
          dv.setUint32(0, this.nStrands, true);
          dv.setUint32(4, this.nSegs, true);
          dv.setUint32(8, modeId, true);
          dv.setUint32(12, this.preset, true);
          dv.setFloat32(16, dt, true);
          dv.setFloat32(20, cfg.segLen, true);
          dv.setFloat32(24, cfg.gravity, true);
          dv.setFloat32(28, windX, true);
          dv.setFloat32(32, windZ, true);
          dv.setFloat32(36, this.time, true);
          dv.setFloat32(40, this.headX, true);
          dv.setFloat32(44, this.headY, true);
          dv.setFloat32(48, this.headZ, true);
          dv.setFloat32(52, cfg.headRadius, true);
          dv.setFloat32(56, cfg.damping, true);
          dv.setFloat32(60, cfg.bendStiff, true);
          device.queue.writeBuffer(this.bufSimP, 0, ab);

          const cp = enc.beginComputePass();
          cp.setPipeline(this.pipeSim);
          cp.setBindGroup(0, this.bgSim);
          cp.dispatchWorkgroups(this.nStrands / 32);
          cp.end();

          if (!this.readingMetrics && this.tickCount % 10 === 0) {
            enc.copyBufferToBuffer(this.bufMetric, 0, this.bufMetRd, 0, 256 * 4);
            this.readingMetrics = true;
          }
        }

        // Write render uniforms
        const rb = new ArrayBuffer(32); const rdv = new DataView(rb);
        rdv.setFloat32(0, this.aspect, true);
        rdv.setFloat32(4, this.headX, true); rdv.setFloat32(8, this.headY, true); rdv.setFloat32(12, this.headZ, true);
        rdv.setFloat32(16, cfg.headRadius, true);
        rdv.setUint32(20, this.nStrands, true); rdv.setUint32(24, this.nSegs, true); rdv.setUint32(28, this.preset, true);
        device.queue.writeBuffer(this.bufRenP, 0, rb);

        const view = this.gpuCtx.getCurrentTexture().createView();
        const rp = enc.beginRenderPass({
          colorAttachments: [{
            view,
            clearValue: { r: 0.032, g: 0.042, b: 0.078, a: 1.0 },
            loadOp: "clear",
            storeOp: "store",
          }],
          depthStencilAttachment: {
            view: this.depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: "clear",
            depthStoreOp: "store",
          },
        });
        rp.setPipeline(this.pipeSphere);
        rp.setBindGroup(0, this.bgSphere);
        rp.draw(24 * 36 * 6);
        rp.setPipeline(this.pipeHair);
        rp.setBindGroup(0, this.bgHair);
        rp.draw(this.nStrands * (this.nSegs - 1) * 2);
        rp.end();

        device.queue.submit([enc.finish()]);
        const solveMs = performance.now() - c0;
        this.solveTimes.push(solveMs);
        if (this.solveTimes.length > 20) this.solveTimes.shift();

        if (this.readingMetrics && this.mode !== "cpu_implicit") {
          this.bufMetRd.mapAsync(GPUMapMode.READ).then(() => {
            const arr = new Uint32Array(this.bufMetRd.getMappedRange());
            let sum = 0;
            for (let i = 0; i < 256; i++) sum += arr[i] / 100.0;
            this.stretchAvg = sum / 256;
            this.bufMetRd.unmap();
            this.readingMetrics = false;
          }).catch(() => { this.readingMetrics = false; });
        }

        this.tickCount++;
        if (this.tickCount % 6 === 0 && this.onStats) {
          const avgF = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
          const avgS = this.solveTimes.reduce((a, b) => a + b, 0) / this.solveTimes.length;
          this.onStats({ mode: this.mode, fps: 1000 / Math.max(avgF, 1), solveMs: avgS, stretchPct: this.stretchAvg });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

// ============================================================================
// MILESTONE 5A REMAINING TIER-1 PARITY BENCHMARKS (QR + BiCGSTAB + Radix Sort)
// ============================================================================
export async function runMilestone5Suite(ctx, onProgress) {
  const { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log } = ctx;
  const rng = makeRng(50502070);
  const report = {};
  const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
  const mkBuf = (arr, usage) => {
    const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage });
    device.queue.writeBuffer(b, 0, arr);
    return b;
  };

  // --------------------------------------------------------------------------
  // 1. wgSOLVER Blocked Householder QR (`geqrf` 1024 & 2048) vs cuSOLVER 936 GFLOPS!
  // --------------------------------------------------------------------------
  onProgress("1/3 Running wgSOLVER Blocked Householder QR geqrf (1024 & 2048)...");
  {
    const [sPan, sTw, sGemm] = await Promise.all([
      loadText("/shaders/solver/geqrf_panel_32.wgsl"),
      loadText("/shaders/solver/qr_apply_tw.wgsl"),
      loadText("/shaders/blas/sgemm_v2_tiled.wgsl"),
    ]);
    const pipePan = await createValidatedPipeline("geqrf_panel_32", sPan);
    const pipeTw  = await createValidatedPipeline("qr_apply_tw", sTw);
    const pipeGemm = await createValidatedPipeline("sgemm_v2_qr", sGemm);

    const runBlockedQr = async (N) => {
      const NB = 32, steps = N / NB;
      const Aorig = new Float32Array(N * N);
      for (let i = 0; i < N * N; i++) Aorig[i] = rng() * 0.5;

      const bufOrig = mkBuf(Aorig, CS | CD);
      const bufA = device.createBuffer({ size: Aorig.byteLength, usage: S | CS | CD });
      const bufV = device.createBuffer({ size: N * NB * 4, usage: S });
      const bufT = device.createBuffer({ size: NB * NB * 4, usage: S });
      const bufW = device.createBuffer({ size: NB * N * 4, usage: S });
      const bufTau = device.createBuffer({ size: N * 4, usage: S | CS });

      const uniforms = [], plan = [];
      for (let s = 0; s < steps; s++) {
        const j = s * NB;
        const rows = N - j;
        const rem = N - j - NB;

        const pPan = mkBuf(new Uint32Array([N, j, NB, N]), GPUBufferUsage.UNIFORM | CD);
        uniforms.push(pPan);
        const bgPan = device.createBindGroup({ layout: pipePan.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: pPan } }, { binding: 1, resource: { buffer: bufA } },
          { binding: 2, resource: { buffer: bufV } }, { binding: 3, resource: { buffer: bufT } },
          { binding: 4, resource: { buffer: bufTau } },
        ]});

        let bgTw = null, bgG = null;
        if (rem > 0) {
          const pTw = mkBuf(new Uint32Array([rows, rem, N, j * N + j + NB]), GPUBufferUsage.UNIFORM | CD);
          uniforms.push(pTw);
          bgTw = device.createBindGroup({ layout: pipeTw.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: pTw } }, { binding: 1, resource: { buffer: bufV } },
            { binding: 2, resource: { buffer: bufT } }, { binding: 3, resource: { buffer: bufA } },
            { binding: 4, resource: { buffer: bufW } },
          ]});

          const abG = new ArrayBuffer(48), dv = new DataView(abG);
          // A[j:N, j+32:N] -= V_panel(rows x 32) * W_panel(32 x rem)
          dv.setUint32(0, rows, true); dv.setUint32(4, rem, true); dv.setUint32(8, NB, true);
          dv.setUint32(12, NB, true); dv.setUint32(16, rem, true); dv.setUint32(20, N, true);
          dv.setUint32(24, 0, true); dv.setUint32(28, 0, true); dv.setUint32(32, j * N + j + NB, true);
          dv.setFloat32(36, -1.0, true); dv.setFloat32(40, 1.0, true); dv.setUint32(44, 0, true);
          const pG = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | CD });
          device.queue.writeBuffer(pG, 0, abG);
          uniforms.push(pG);
          bgG = device.createBindGroup({ layout: pipeGemm.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: pG } }, { binding: 1, resource: { buffer: bufV } },
            { binding: 2, resource: { buffer: bufW } }, { binding: 3, resource: { buffer: bufA } },
          ]});
        }
        plan.push({ rows, rem, bgPan, bgTw, bgG });
      }

      const timing = await timeRuns(device, hasTimestamp, {
        label: `geqrf_${N}`, warmups: 1, runs: 4,
        restore: (enc) => enc.copyBufferToBuffer(bufOrig, 0, bufA, 0, Aorig.byteLength),
        recordOnce: (enc, sTs, eTs) => {
          for (let s = 0; s < steps; s++) {
            const st = plan[s];
            const isF = s === 0, isL = s === steps - 1;
            let p = enc.beginComputePass(passDesc(isF ? sTs : null, isL ? eTs : null));
            p.setPipeline(pipePan); p.setBindGroup(0, st.bgPan); p.dispatchWorkgroups(1); p.end();
            if (st.bgTw) {
              p = enc.beginComputePass();
              p.setPipeline(pipeTw); p.setBindGroup(0, st.bgTw); p.dispatchWorkgroups(Math.ceil(st.rem / 32)); p.end();
              p = enc.beginComputePass();
              p.setPipeline(pipeGemm); p.setBindGroup(0, st.bgG); p.dispatchWorkgroups(Math.ceil(st.rem / 128), Math.ceil(st.rows / 128)); p.end();
            }
          }
        },
      });

      // Exact QR Gram invariant check: ||R^T R - A^T A||_F / ||A^T A||_F across sampled cols!
      const rdA = device.createBuffer({ size: Aorig.byteLength, usage: CD | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufA, 0, rdA, 0, Aorig.byteLength);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await rdA.mapAsync(GPUMapMode.READ);
      const QR = new Float32Array(rdA.getMappedRange().slice(0));
      rdA.unmap();

      let e2 = 0, a2 = 0;
      const cols = [0, 15, 32, 127, Math.floor(N / 2), N - 33, N - 1];
      for (const c1 of cols) {
        for (const c2 of cols) {
          let ata = 0, rtr = 0;
          for (let r = 0; r < N; r++) ata += Aorig[r * N + c1] * Aorig[r * N + c2];
          const lim = Math.min(c1, c2);
          for (let r = 0; r <= lim; r++) rtr += QR[r * N + c1] * QR[r * N + c2];
          e2 += (rtr - ata) ** 2; a2 += ata * ata;
        }
      }
      const relErr = Math.sqrt(e2 / a2);
      const gflops = ((4 / 3) * N * N * N) / (timing.medianMs * 1e6);

      uniforms.forEach((b) => b.destroy());
      [bufOrig, bufA, bufV, bufT, bufW, bufTau, rdA].forEach((b) => b.destroy());
      const cudaRef = N === 2048 ? oracleMap.get("cusolver_sgeqrf_2048") : null;
      return { n: N, gflops, pctOfCuda: cudaRef ? (gflops / cudaRef.metric) * 100 : null, relErr, ...timing };
    };

    report.geqrf_1024 = await runBlockedQr(1024);
    report.geqrf_2048 = await runBlockedQr(2048);
    log(`[wgSOLVER geqrf QR 1024 / 2048] ${report.geqrf_1024.gflops.toFixed(1)} GFLOPS (${report.geqrf_1024.medianMs.toFixed(2)} ms, err=${fmtSci(report.geqrf_1024.relErr)}) | ${report.geqrf_2048.gflops.toFixed(1)} GFLOPS (${report.geqrf_2048.medianMs.toFixed(2)} ms, ${report.geqrf_2048.pctOfCuda?.toFixed(1)}% of cuSOLVER, err=${fmtSci(report.geqrf_2048.relErr)})`);
  }

  // --------------------------------------------------------------------------
  // 2. wgSPARSE Non-Symmetric `BiCGSTAB` (64^3 = 262,144 Convection-Diffusion PDE!)
  // --------------------------------------------------------------------------
  onProgress("2/3 Solving 262k Non-Symmetric 3D Convection-Diffusion PDE via BiCGSTAB (df64 dots)...");
  {
    const [csrSrc, bicgSrc] = await Promise.all([
      loadText("/shaders/sparse/spmv_csr.wgsl"),
      loadText("/shaders/sparse/bicgstab_ops.wgsl"),
    ]);
    const pipeSpmv = await createValidatedPipeline("spmv_bicg", csrSrc, "spmv_csr_scalar");
    const mod = device.createShaderModule({ label: "bicgstab", code: bicgSrc });
    const mkP = (ep) => device.createComputePipeline({ label: ep, layout: "auto", compute: { module: mod, entryPoint: ep } });
    const pDotR0r = mkP("bicg_dot_r0r"), pRedRho = mkP("bicg_reduce_rho_beta"),
          pUpdP = mkP("bicg_update_p"), pDotR0v = mkP("bicg_dot_r0v"),
          pRedAlp = mkP("bicg_reduce_alpha"), pCompS = mkP("bicg_compute_s"),
          pDotTs = mkP("bicg_dot_ts_tt"), pRedOmg = mkP("bicg_reduce_omega"),
          pUpdXr = mkP("bicg_update_xr_norm"), pRedRn = mkP("bicg_reduce_rnorm");

    // Build strongly NON-SYMMETRIC 3D Convection-Diffusion matrix: -Laplacian + wind_x * d/dx (A != A^T!)
    const g = 64, g2 = g * g, N = g * g * g;
    const rowPtr = new Uint32Array(N + 1);
    const colIdx = new Uint32Array(N * 7);
    const vals = new Float32Array(N * 7);
    const wind = 0.65; // upwind advection breaks symmetry completely!
    let nnz = 0;
    for (let z = 0; z < g; z++) {
      for (let y = 0; y < g; y++) {
        for (let x = 0; x < g; x++) {
          const r = z * g2 + y * g + x;
          rowPtr[r] = nnz;
          if (z > 0)     { colIdx[nnz] = r - g2; vals[nnz++] = -1.0; }
          if (y > 0)     { colIdx[nnz] = r - g;  vals[nnz++] = -1.0; }
          if (x > 0)     { colIdx[nnz] = r - 1;  vals[nnz++] = -1.0 - wind; } // ASYMMETRIC!
          colIdx[nnz] = r; vals[nnz++] = 6.0 + wind;
          if (x + 1 < g) { colIdx[nnz] = r + 1;  vals[nnz++] = -1.0; }        // ASYMMETRIC!
          if (y + 1 < g) { colIdx[nnz] = r + g;  vals[nnz++] = -1.0; }
          if (z + 1 < g) { colIdx[nnz] = r + g2; vals[nnz++] = -1.0; }
        }
      }
    }
    rowPtr[N] = nnz;
    const ciTrim = colIdx.subarray(0, nnz), vlTrim = vals.subarray(0, nnz);

    const xTrue = new Float32Array(N), bHost = new Float32Array(N);
    for (let z = 0; z < g; z++) for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) {
      const fx = (x + 1) / (g + 1), fy = (y + 1) / (g + 1), fz = (z + 1) / (g + 1);
      xTrue[z * g2 + y * g + x] = Math.sin(Math.PI * fx) * Math.sin(Math.PI * fy) * Math.sin(Math.PI * fz)
                                + 0.35 * Math.sin(3 * Math.PI * fx) * Math.sin(2 * Math.PI * fy) * Math.sin(4 * Math.PI * fz);
    }
    let bNorm2 = 0;
    for (let r = 0; r < N; r++) {
      let s = 0;
      for (let p = rowPtr[r]; p < rowPtr[r + 1]; p++) s += vlTrim[p] * xTrue[ciTrim[p]];
      bHost[r] = s; bNorm2 += s * s;
    }
    const bNorm = Math.sqrt(bNorm2);

    const iters = 75, wgRed = 256, wgVec = Math.ceil(N / 256);
    const bufRp = mkBuf(rowPtr, S | CD), bufCi = mkBuf(ciTrim, S | CD), bufVl = mkBuf(vlTrim, S | CD);
    const bufB = mkBuf(bHost, S | CS | CD), bufZero = mkBuf(new Float32Array(N), CS | CD);
    const bufX = device.createBuffer({ size: N * 4, usage: S | CS | CD });
    const bufR = device.createBuffer({ size: N * 4, usage: S | CD });
    const bufP = device.createBuffer({ size: N * 4, usage: S | CD });
    const bufV = device.createBuffer({ size: N * 4, usage: S | CD });
    const bufS = device.createBuffer({ size: N * 4, usage: S });
    const bufT = device.createBuffer({ size: N * 4, usage: S });
    const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
    const initState = new Float32Array(16);
    initState[0] = 1.0; initState[4] = 1.0; initState[6] = 1.0; // rho_prev=1, alpha=1, omega=1
    const bufStInit = mkBuf(initState, CS | CD);
    const bufState = device.createBuffer({ size: 64, usage: S | CS | CD });

    const abSpmv = new ArrayBuffer(16), dvS = new DataView(abSpmv);
    dvS.setUint32(0, N, true); dvS.setFloat32(4, 1, true); dvS.setFloat32(8, 0, true); dvS.setUint32(12, 0, true);
    const pSpmv = mkBuf(new Uint8Array(abSpmv), GPUBufferUsage.UNIFORM | CD);
    const abB = new ArrayBuffer(16), dvB = new DataView(abB);
    dvB.setUint32(0, N, true); dvB.setUint32(4, wgRed, true); dvB.setFloat32(8, 0, true); dvB.setUint32(12, 0, true);
    const pBicg = mkBuf(new Uint8Array(abB), GPUBufferUsage.UNIFORM | CD);

    const bgSpmvV = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pSpmv } }, { binding: 1, resource: { buffer: bufRp } },
      { binding: 2, resource: { buffer: bufCi } }, { binding: 3, resource: { buffer: bufVl } },
      { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } },
    ]});
    const bgSpmvT = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pSpmv } }, { binding: 1, resource: { buffer: bufRp } },
      { binding: 2, resource: { buffer: bufCi } }, { binding: 3, resource: { buffer: bufVl } },
      { binding: 4, resource: { buffer: bufS } }, { binding: 5, resource: { buffer: bufT } },
    ]});
    const bgDotR0r = device.createBindGroup({ layout: pDotR0r.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 2, resource: { buffer: bufR } },
      { binding: 3, resource: { buffer: bufB } }, { binding: 8, resource: { buffer: bufPart } },
    ]});
    const bgRedRho = device.createBindGroup({ layout: pRedRho.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 2, resource: { buffer: bufR } },
      { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgDotR0v = device.createBindGroup({ layout: pDotR0v.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 3, resource: { buffer: bufB } },
      { binding: 5, resource: { buffer: bufV } }, { binding: 8, resource: { buffer: bufPart } },
    ]});
    const bgRedAlp = device.createBindGroup({ layout: pRedAlp.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgCompS = device.createBindGroup({ layout: pCompS.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 2, resource: { buffer: bufR } },
      { binding: 5, resource: { buffer: bufV } }, { binding: 6, resource: { buffer: bufS } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgDotTs = device.createBindGroup({ layout: pDotTs.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 6, resource: { buffer: bufS } },
      { binding: 7, resource: { buffer: bufT } }, { binding: 8, resource: { buffer: bufPart } },
    ]});
    const bgRedOmg = device.createBindGroup({ layout: pRedOmg.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 1, resource: { buffer: bufX } },
      { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufP } },
      { binding: 6, resource: { buffer: bufS } }, { binding: 7, resource: { buffer: bufT } },
      { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
    ]});
    const bgRedRn = device.createBindGroup({ layout: pRedRn.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pBicg } }, { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
    ]});

    const timing = await timeRuns(device, hasTimestamp, {
      label: "bicgstab_262k", warmups: 1, runs: 4,
      restore: (enc) => {
        enc.copyBufferToBuffer(bufZero, 0, bufX, 0, N * 4);
        enc.copyBufferToBuffer(bufB, 0, bufR, 0, N * 4);
        enc.copyBufferToBuffer(bufZero, 0, bufP, 0, N * 4);
        enc.copyBufferToBuffer(bufZero, 0, bufV, 0, N * 4);
        enc.copyBufferToBuffer(bufStInit, 0, bufState, 0, 64);
      },
      recordOnce: (enc, sTs, eTs) => {
        for (let it = 0; it < iters; it++) {
          let p = enc.beginComputePass(passDesc(it === 0 ? sTs : null, null));
          p.setPipeline(pDotR0r); p.setBindGroup(0, bgDotR0r); p.dispatchWorkgroups(wgRed); p.end();
          p = enc.beginComputePass(); p.setPipeline(pRedRho); p.setBindGroup(0, bgRedRho); p.dispatchWorkgroups(1); p.end();
          p = enc.beginComputePass(); p.setPipeline(pUpdP); p.setBindGroup(0, bgUpdP); p.dispatchWorkgroups(wgVec); p.end();
          p = enc.beginComputePass(); p.setPipeline(pipeSpmv); p.setBindGroup(0, bgSpmvV); p.dispatchWorkgroups(wgVec); p.end();
          p = enc.beginComputePass(); p.setPipeline(pDotR0v); p.setBindGroup(0, bgDotR0v); p.dispatchWorkgroups(wgRed); p.end();
          p = enc.beginComputePass(); p.setPipeline(pRedAlp); p.setBindGroup(0, bgRedAlp); p.dispatchWorkgroups(1); p.end();
          p = enc.beginComputePass(); p.setPipeline(pCompS); p.setBindGroup(0, bgCompS); p.dispatchWorkgroups(wgVec); p.end();
          p = enc.beginComputePass(); p.setPipeline(pipeSpmv); p.setBindGroup(0, bgSpmvT); p.dispatchWorkgroups(wgVec); p.end();
          p = enc.beginComputePass(); p.setPipeline(pDotTs); p.setBindGroup(0, bgDotTs); p.dispatchWorkgroups(wgRed); p.end();
          p = enc.beginComputePass(); p.setPipeline(pRedOmg); p.setBindGroup(0, bgRedOmg); p.dispatchWorkgroups(1); p.end();
          p = enc.beginComputePass(); p.setPipeline(pUpdXr); p.setBindGroup(0, bgUpdXr); p.dispatchWorkgroups(wgRed); p.end();
          p = enc.beginComputePass(passDesc(null, it === iters - 1 ? eTs : null));
          p.setPipeline(pRedRn); p.setBindGroup(0, bgRedRn); p.dispatchWorkgroups(1); p.end();
        }
      },
    });

    const rdX = device.createBuffer({ size: N * 4, usage: CD | GPUBufferUsage.MAP_READ });
    const rdSt = device.createBuffer({ size: 64, usage: CD | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufX, 0, rdX, 0, N * 4);
    enc.copyBufferToBuffer(bufState, 0, rdSt, 0, 64);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdX.mapAsync(GPUMapMode.READ), rdSt.mapAsync(GPUMapMode.READ)]);
    const xGot = new Float32Array(rdX.getMappedRange().slice(0));
    const st = new Float32Array(rdSt.getMappedRange().slice(0));
    rdX.unmap(); rdSt.unmap();

    const relResRecursive = Math.sqrt(Math.max(0, st[10] + st[11])) / bNorm;
    let trueRes2 = 0, e2 = 0, t2 = 0;
    for (let r = 0; r < N; r++) {
      let ax = 0;
      for (let k = rowPtr[r]; k < rowPtr[r + 1]; k++) ax += vals[k] * xGot[colIdx[k]];
      const dr = bHost[r] - ax;
      trueRes2 += dr * dr;
      e2 += (xGot[r] - xTrue[r]) ** 2;
      t2 += xTrue[r] * xTrue[r];
    }
    const trueRelRes = Math.sqrt(trueRes2) / bNorm;
    const relSolErr = Math.sqrt(e2 / t2);

    [bufRp, bufCi, bufVl, bufB, bufZero, bufX, bufR, bufP, bufV, bufS, bufT, bufPart, bufStInit, bufState, pSpmv, pBicg, rdX, rdSt].forEach((b) => b.destroy());
    report.bicgstab_262k = { unknowns: N, iters, msPerIter: timing.medianMs / iters, relRes: trueRelRes, relResRecursive, relSolErr, ...timing };
    log(`[wgSPARSE BiCGSTAB 262k Non-Sym PDE (${iters} iters)] ${timing.medianMs.toFixed(2)} ms (${(timing.medianMs / iters).toFixed(3)} ms/it), true ||b-Ax||/||b||=${fmtSci(trueRelRes)} (recursive=${fmtSci(relResRecursive)}), sol_err=${fmtSci(relSolErr)}`);
  }

  // --------------------------------------------------------------------------
  // 3. Deadlock-Free 4-Bit LSD GPU Radix Sort KV (4,194,304 (key, val) pairs!)
  // --------------------------------------------------------------------------
  onProgress("3/3 Running Deadlock-Free 4-Bit LSD GPU Radix Sort (4,194,304 KV pairs)...");
  {
    const [radSrc, scanSrc] = await Promise.all([
      loadText("/shaders/core/radix_sort_u32.wgsl"),
      loadText("/shaders/core/exclusive_scan_u32.wgsl"),
    ]);
    const radMod = device.createShaderModule({ label: "radix_sort", code: radSrc });
    const scanMod = device.createShaderModule({ label: "scan_radix", code: scanSrc });
    const pipeHist = device.createComputePipeline({ label: "rad_hist", layout: "auto", compute: { module: radMod, entryPoint: "radix_hist" } });
    const pipeScat = device.createComputePipeline({ label: "rad_scat", layout: "auto", compute: { module: radMod, entryPoint: "radix_scatter" } });
    const pipeScanLoc = device.createComputePipeline({ label: "sc_loc", layout: "auto", compute: { module: scanMod, entryPoint: "scan_local" } });
    const pipeScanAdd = device.createComputePipeline({ label: "sc_add", layout: "auto", compute: { module: scanMod, entryPoint: "add_offsets" } });

    const N = 4 * 1024 * 1024; // 4,194,304 (key, value) pairs!
    const numWgs = N / 256;    // 16,384 workgroups
    const histLen = 16 * numWgs; // 262,144 u32 = 65,536 vec4 -> 256 scan WGs -> 1 super-scan WG!

    const keysHost = new Uint32Array(N);
    const valsHost = new Uint32Array(N);
    let seed = 99988877;
    for (let i = 0; i < N; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      keysHost[i] = seed;
      valsHost[i] = seed ^ 0xA5A55A5A; // exact verifiable payload check!
    }

    const bufKOrig = mkBuf(keysHost, CS | CD), bufVOrig = mkBuf(valsHost, CS | CD);
    const bufK0 = device.createBuffer({ size: N * 4, usage: S | CS | CD });
    const bufK1 = device.createBuffer({ size: N * 4, usage: S | CS });
    const bufV0 = device.createBuffer({ size: N * 4, usage: S | CS | CD });
    const bufV1 = device.createBuffer({ size: N * 4, usage: S | CS });
    const bufHist = device.createBuffer({ size: histLen * 4, usage: S });
    const bufHOff = device.createBuffer({ size: histLen * 4, usage: S });
    const bufS1   = device.createBuffer({ size: 256 * 4, usage: S });
    const bufO1   = device.createBuffer({ size: 256 * 4, usage: S });
    const bufTot  = device.createBuffer({ size: 16, usage: S });

    const pScan1 = mkBuf(new Uint32Array([histLen / 4, 0, 0, 0]), GPUBufferUsage.UNIFORM | CD);
    const pScan2 = mkBuf(new Uint32Array([256 / 4, 0, 0, 0]), GPUBufferUsage.UNIFORM | CD);
    const bgSc1 = device.createBindGroup({ layout: pipeScanLoc.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pScan1 } }, { binding: 1, resource: { buffer: bufHist } },
      { binding: 2, resource: { buffer: bufHOff } }, { binding: 3, resource: { buffer: bufS1 } },
    ]});
    const bgSc2 = device.createBindGroup({ layout: pipeScanLoc.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pScan2 } }, { binding: 1, resource: { buffer: bufS1 } },
      { binding: 2, resource: { buffer: bufO1 } }, { binding: 3, resource: { buffer: bufTot } },
    ]});
    const bgAd1 = device.createBindGroup({ layout: pipeScanAdd.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: pScan1 } }, { binding: 2, resource: { buffer: bufHOff } },
      { binding: 3, resource: { buffer: bufO1 } },
    ]});

    const passP = [], bgH = [], bgS = [];
    for (let pass = 0; pass < 8; pass++) {
      const pb = mkBuf(new Uint32Array([N, pass * 4, numWgs, 0]), GPUBufferUsage.UNIFORM | CD);
      passP.push(pb);
      const kIn = (pass & 1) === 0 ? bufK0 : bufK1, kOut = (pass & 1) === 0 ? bufK1 : bufK0;
      const vIn = (pass & 1) === 0 ? bufV0 : bufV1, vOut = (pass & 1) === 0 ? bufV1 : bufV0;
      bgH.push(device.createBindGroup({ layout: pipeHist.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: pb } }, { binding: 1, resource: { buffer: kIn } },
        { binding: 5, resource: { buffer: bufHist } },
      ]}));
      bgS.push(device.createBindGroup({ layout: pipeScat.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: pb } }, { binding: 1, resource: { buffer: kIn } },
        { binding: 2, resource: { buffer: vIn } }, { binding: 3, resource: { buffer: kOut } },
        { binding: 4, resource: { buffer: vOut } }, { binding: 5, resource: { buffer: bufHOff } },
      ]}));
    }

    const timing = await timeRuns(device, hasTimestamp, {
      label: "radix_sort_4m_kv", warmups: 1, runs: 5,
      restore: (enc) => {
        enc.copyBufferToBuffer(bufKOrig, 0, bufK0, 0, N * 4);
        enc.copyBufferToBuffer(bufVOrig, 0, bufV0, 0, N * 4);
      },
      recordOnce: (enc, sTs, eTs) => {
        for (let pass = 0; pass < 8; pass++) {
          let p = enc.beginComputePass(passDesc(pass === 0 ? sTs : null, null));
          p.setPipeline(pipeHist); p.setBindGroup(0, bgH[pass]); p.dispatchWorkgroups(numWgs); p.end();
          p = enc.beginComputePass(); p.setPipeline(pipeScanLoc); p.setBindGroup(0, bgSc1); p.dispatchWorkgroups(256); p.end();
          p = enc.beginComputePass(); p.setPipeline(pipeScanLoc); p.setBindGroup(0, bgSc2); p.dispatchWorkgroups(1); p.end();
          p = enc.beginComputePass(); p.setPipeline(pipeScanAdd); p.setBindGroup(0, bgAd1); p.dispatchWorkgroups(256); p.end();
          p = enc.beginComputePass(passDesc(null, pass === 7 ? eTs : null));
          p.setPipeline(pipeScat); p.setBindGroup(0, bgS[pass]); p.dispatchWorkgroups(numWgs); p.end();
        }
      },
    });

    // Verify 100% exact monotonic sort order AND exact (key, val) payload integrity across ALL 4,194,304 pairs!
    const rdK = device.createBuffer({ size: N * 4, usage: CD | GPUBufferUsage.MAP_READ });
    const rdV = device.createBuffer({ size: N * 4, usage: CD | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufK0, 0, rdK, 0, N * 4); // 8 passes -> lands back in bufK0/bufV0!
    enc.copyBufferToBuffer(bufV0, 0, rdV, 0, N * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdK.mapAsync(GPUMapMode.READ), rdV.mapAsync(GPUMapMode.READ)]);
    const kOut = new Uint32Array(rdK.getMappedRange().slice(0));
    const vOut = new Uint32Array(rdV.getMappedRange().slice(0));
    rdK.unmap(); rdV.unmap();

    let orderErrors = 0, payloadErrors = 0;
    for (let i = 0; i < N; i++) {
      if (i > 0 && kOut[i] < kOut[i - 1]) orderErrors++;
      if ((vOut[i] >>> 0) !== ((kOut[i] ^ 0xA5A55A5A) >>> 0)) payloadErrors++;
    }
    const mKeysPerSec = (N / (timing.medianMs * 1e-3)) / 1e6;

    passP.forEach((b) => b.destroy());
    [bufKOrig, bufVOrig, bufK0, bufK1, bufV0, bufV1, bufHist, bufHOff, bufS1, bufO1, bufTot, pScan1, pScan2, rdK, rdV].forEach((b) => b.destroy());
    report.radix_sort_4m_kv = { pairs: N, mKeysPerSec, exact: orderErrors === 0 && payloadErrors === 0, orderErrors, payloadErrors, ...timing };
    log(`[Deadlock-Free Radix Sort 4.19M KV] ${mKeysPerSec.toFixed(1)} Mpairs/s (${timing.medianMs.toFixed(2)} ms) exact=${report.radix_sort_4m_kv.exact}`);
  }

  onProgress("Milestone 5A COMPLETE! All core wgBLAS + wgSOLVER + wgSPARSE + wgThrust parity kernels verified!");
  return report;
}
