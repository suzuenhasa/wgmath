// ============================================================================
// The WebGPU Journey — Milestone 2: wgSOLVER Tier 1 + Live Corotational FEM Demo
// ============================================================================
// 1. LIVE INTERACTIVE GAMING/SCIENCE UNLOCK:
//    12,034-Element Corotational Elastic Soft-Body Jelly (F = R*S Polar Decomp)
//    with instant [wgSOLVER WebGPU] <-> [Standard Browser CPU JS] live toggle!
// 2. FULL wgSOLVER TIER 1 BENCHMARK SUITE vs. REAL RTX 2070 libcusolver.so:
//    - Browser CPU JS Cholesky baseline (512x512 -> projected 2048x2048)
//    - potrf_batched_16   (100,000 x 16x16) vs cuSOLVER 25,617 kMat/s
//    - syevj_batched_16   (10,000  x 16x16) vs cuSOLVER  3,957 kMat/s
//    - gesvdj_batched_16  (10,000  x 16x16) vs cuSOLVER    466 kMat/s
//    - potrf_blocked      (1024 & 2048)     vs cuSOLVER 333 / 1,088 GFLOPS
//    - getrf_blocked (LU) (1024 & 2048)     vs cuSOLVER 340 GFLOPS (16.84 ms)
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

function makeRng(seed = 7772070) {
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

// Exact timestamp timer supporting restore-before-each-run (crucial for in-place potrf/getrf!)
async function timeSolverRuns(device, hasTimestamp, { label, restore, recordOnce, warmups = 2, runs = 6 }) {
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
    const sorted = [...msArr].sort((a, b) => a - b);
    const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    return { method: "timestamp-query", medianMs: median(msArr), minMs: sorted[0], p95Ms, maxMs: sorted[sorted.length - 1], wallMsPerRep: wallTot / runs };
  } else {
    const msArr = [];
    for (let r = 0; r < runs; r++) {
      if (restore) {
        const er = device.createCommandEncoder();
        restore(er);
        device.queue.submit([er.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      recordOnce(enc, null, null);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      msArr.push(performance.now() - t0);
    }
    const sorted = [...msArr].sort((a, b) => a - b);
    const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    return { method: "wall-clock", medianMs: median(msArr), minMs: sorted[0], p95Ms, maxMs: sorted[sorted.length - 1], wallMsPerRep: median(msArr) };
  }
}

// ============================================================================
// LIVE INTERACTIVE SHOWCASE C: 12,034-Element Corotational Soft-Body Playground
// ============================================================================
export class CorotationalSoftBodyDemo {
  constructor(ctx, canvas, onStats) {
    this.ctx = ctx;
    this.canvas = canvas;
    this.onStats = onStats;
    this.nx = 96;
    this.ny = 64;
    this.numNodes = this.nx * this.ny;                    // 6,144 nodes
    this.numCells = (this.nx - 1) * (this.ny - 1);        // 5,985 cells
    this.numTris = this.numCells * 2;                     // 11,970 finite-element triangles!
    this.substeps = 10;                                   // 119,700 polar FEM solves per frame!

    this.mode = "gpu"; // "gpu" | "cpu"
    this.running = false;
    this.mouseDown = false;
    this.mouseX = 0;
    this.mouseY = 0;
    this.aspect = 2.0;

    // CPU mirror arrays (for exact identical CPU JS comparison when toggled!)
    this.posCpu = new Float32Array(this.numNodes * 2);
    this.velCpu = new Float32Array(this.numNodes * 2);
    this.triForcesCpu = new Float32Array(this.numCells * 12);
    this.stressCpu = new Float32Array(this.numNodes);
    this.hRest = 0.88 / (this.nx - 1);

    this.frameTimes = [];
    this.computeTimes = [];
    this.lastFrameTs = 0;
    this.statsTick = 0;
  }

  async init() {
    const { device, loadText } = this.ctx;
    const [simCode, renCode] = await Promise.all([
      loadText("/shaders/demos/softbody_corotational.wgsl"),
      loadText("/shaders/demos/softbody_render.wgsl"),
    ]);

    const format = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx = this.canvas.getContext("webgpu");
    this.gpuCtx.configure({ device, format, alphaMode: "opaque" });

    device.pushErrorScope("validation");
    const simMod = device.createShaderModule({ label: "softbody_sim", code: simCode });
    this.pipeElem = device.createComputePipeline({ label: "sb_elem", layout: "auto", compute: { module: simMod, entryPoint: "compute_elements" } });
    this.pipeNode = device.createComputePipeline({ label: "sb_node", layout: "auto", compute: { module: simMod, entryPoint: "integrate_nodes" } });

    const renMod = device.createShaderModule({ label: "softbody_ren", code: renCode });
    this.pipeRender = device.createRenderPipeline({
      label: "sb_render",
      layout: "auto",
      vertex: { module: renMod, entryPoint: "vs_main" },
      fragment: { module: renMod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`SoftBody shader error: ${ve.message}`);

    // Build static triangle index buffer (11,970 triangles = 35,910 indices)
    const indices = new Uint32Array(this.numTris * 3);
    let ptr = 0;
    for (let iy = 0; iy < this.ny - 1; iy++) {
      for (let ix = 0; ix < this.nx - 1; ix++) {
        const i00 = iy * this.nx + ix;
        const i10 = i00 + 1;
        const i01 = i00 + this.nx;
        const i11 = i01 + 1;
        indices[ptr++] = i00; indices[ptr++] = i10; indices[ptr++] = i01;
        indices[ptr++] = i11; indices[ptr++] = i01; indices[ptr++] = i10;
      }
    }

    this.bufParams = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRParams = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufPos = device.createBuffer({ size: this.numNodes * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufVel = device.createBuffer({ size: this.numNodes * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufTriF = device.createBuffer({ size: this.numCells * 48, usage: GPUBufferUsage.STORAGE });
    this.bufStress = device.createBuffer({ size: this.numNodes * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufIdx = device.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.bufIdx, 0, indices);

    this.bgElem = device.createBindGroup({
      layout: this.pipeElem.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufParams } },
        { binding: 1, resource: { buffer: this.bufPos } },
        { binding: 3, resource: { buffer: this.bufTriF } },
        { binding: 4, resource: { buffer: this.bufStress } },
      ],
    });
    this.bgNode = device.createBindGroup({
      layout: this.pipeNode.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufParams } },
        { binding: 1, resource: { buffer: this.bufPos } },
        { binding: 2, resource: { buffer: this.bufVel } },
        { binding: 3, resource: { buffer: this.bufTriF } },
      ],
    });
    this.bgRender = device.createBindGroup({
      layout: this.pipeRender.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufRParams } },
        { binding: 1, resource: { buffer: this.bufPos } },
        { binding: 2, resource: { buffer: this.bufStress } },
        { binding: 3, resource: { buffer: this.bufIdx } },
      ],
    });

    this.bindMouse();
    this.resetDrop();
  }

  bindMouse() {
    const toWorld = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const nx = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = 1 - ((ev.clientY - rect.top) / rect.height) * 2;
      this.mouseX = nx * this.aspect;
      this.mouseY = ny;
    };
    this.canvas.addEventListener("pointerdown", (e) => {
      this.mouseDown = true;
      this.canvas.setPointerCapture(e.pointerId);
      toWorld(e);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (this.mouseDown) toWorld(e);
    });
    this.canvas.addEventListener("pointerup", () => { this.mouseDown = false; });
    this.canvas.addEventListener("pointercancel", () => { this.mouseDown = false; });
  }

  resetDrop(angleRad = 0.24) {
    const h = this.hRest;
    const w = (this.nx - 1) * h;
    const ht = (this.ny - 1) * h;
    const ca = Math.cos(angleRad), sa = Math.sin(angleRad);
    for (let iy = 0; iy < this.ny; iy++) {
      for (let ix = 0; ix < this.nx; ix++) {
        const idx = iy * this.nx + ix;
        const lx = ix * h - 0.5 * w;
        const ly = iy * h - 0.5 * ht;
        this.posCpu[2 * idx] = ca * lx - sa * ly;
        this.posCpu[2 * idx + 1] = sa * lx + ca * ly + 0.24;
        this.velCpu[2 * idx] = 0.28;
        this.velCpu[2 * idx + 1] = -0.35;
        this.stressCpu[idx] = 0;
      }
    }
    this.ctx.device.queue.writeBuffer(this.bufPos, 0, this.posCpu);
    this.ctx.device.queue.writeBuffer(this.bufVel, 0, this.velCpu);
    this.ctx.device.queue.writeBuffer(this.bufStress, 0, this.stressCpu);
  }

  async setMode(newMode) {
    if (newMode === this.mode) return;
    // Seamlessly sync live GPU state -> CPU when switching to CPU mode so jelly doesn't teleport!
    if (newMode === "cpu") {
      const { device } = this.ctx;
      const rPos = device.createBuffer({ size: this.posCpu.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const rVel = device.createBuffer({ size: this.velCpu.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(this.bufPos, 0, rPos, 0, this.posCpu.byteLength);
      enc.copyBufferToBuffer(this.bufVel, 0, rVel, 0, this.velCpu.byteLength);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([rPos.mapAsync(GPUMapMode.READ), rVel.mapAsync(GPUMapMode.READ)]);
      this.posCpu.set(new Float32Array(rPos.getMappedRange()));
      this.velCpu.set(new Float32Array(rVel.getMappedRange()));
      rPos.unmap(); rVel.unmap(); rPos.destroy(); rVel.destroy();
    } else {
      this.ctx.device.queue.writeBuffer(this.bufPos, 0, this.posCpu);
      this.ctx.device.queue.writeBuffer(this.bufVel, 0, this.velCpu);
    }
    this.mode = newMode;
    this.frameTimes = [];
    this.computeTimes = [];
  }

  // Exact same 11,970-element Corotational Polar FEM physics in standard Browser CPU JS!
  stepCpu() {
    const nx = this.nx, ny = this.ny, cxN = nx - 1, cyN = ny - 1;
    const invH = 1.0 / this.hRest, h = this.hRest;
    const mu = 95.0, lam = 70.0, dt = 0.0045, damp = 0.9992, grav = -2.8;
    const pos = this.posCpu, vel = this.velCpu, tf = this.triForcesCpu, st = this.stressCpu;

    const evalTri = (p0x, p0y, p1x, p1y, p2x, p2y, sgn, outArr, base) => {
      const e1x = (p1x - p0x) * sgn * invH, e1y = (p1y - p0y) * sgn * invH;
      const e2x = (p2x - p0x) * sgn * invH, e2y = (p2y - p0y) * sgn * invH;
      const a = e1x + e2y, b = e1y - e2x;
      const norm = Math.hypot(a, b);
      const c = norm > 1e-8 ? a / norm : 1.0;
      const s = norm > 1e-8 ? b / norm : 0.0;
      const r0x = c, r0y = s, r1x = -s, r1y = c;
      const trS = r0x * e1x + r0y * e1y + r1x * e2x + r1y * e2y;
      const bulk = lam * (trS - 2.0);
      const p0cx = 2 * mu * (e1x - r0x) + bulk * r0x;
      const p0cy = 2 * mu * (e1y - r0y) + bulk * r0y;
      const p1cx = 2 * mu * (e2x - r1x) + bulk * r1x;
      const p1cy = 2 * mu * (e2y - r1y) + bulk * r1y;
      const sc = -0.5 * h * sgn;
      const f1x = p0cx * sc, f1y = p0cy * sc;
      const f2x = p1cx * sc, f2y = p1cy * sc;
      outArr[base] = -(f1x + f2x); outArr[base + 1] = -(f1y + f2y);
      outArr[base + 2] = f1x;      outArr[base + 3] = f1y;
      outArr[base + 4] = f2x;      outArr[base + 5] = f2y;
      const d0x = e1x - r0x, d0y = e1y - r0y, d1x = e2x - r1x, d1y = e2y - r1y;
      return Math.sqrt(d0x * d0x + d0y * d0y + d1x * d1x + d1y * d1y);
    };

    for (let sub = 0; sub < this.substeps; sub++) {
      for (let iy = 0; iy < cyN; iy++) {
        for (let ix = 0; ix < cxN; ix++) {
          const cell = iy * cxN + ix;
          const i00 = iy * nx + ix, i10 = i00 + 1, i01 = i00 + nx, i11 = i01 + 1;
          const b = cell * 12;
          const sA = evalTri(pos[2*i00], pos[2*i00+1], pos[2*i10], pos[2*i10+1], pos[2*i01], pos[2*i01+1],  1.0, tf, b);
          const sB = evalTri(pos[2*i11], pos[2*i11+1], pos[2*i01], pos[2*i01+1], pos[2*i10], pos[2*i10+1], -1.0, tf, b + 6);
          st[i00] = 0.5 * (sA + sB);
        }
      }
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const idx = iy * nx + ix;
          let fx = 0, fy = grav;
          if (ix < cxN && iy < cyN) { const c = (iy * cxN + ix) * 12; fx += tf[c]; fy += tf[c + 1]; }
          if (ix > 0 && iy < cyN)   { const c = (iy * cxN + ix - 1) * 12; fx += tf[c + 2] + tf[c + 10]; fy += tf[c + 3] + tf[c + 11]; }
          if (ix < cxN && iy > 0)   { const c = ((iy - 1) * cxN + ix) * 12; fx += tf[c + 4] + tf[c + 8]; fy += tf[c + 5] + tf[c + 9]; }
          if (ix > 0 && iy > 0)     { const c = ((iy - 1) * cxN + ix - 1) * 12; fx += tf[c + 6]; fy += tf[c + 7]; }

          let px = pos[2 * idx], py = pos[2 * idx + 1];
          let vx = vel[2 * idx], vy = vel[2 * idx + 1];
          if (this.mouseDown) {
            const dx = this.mouseX - px, dy = this.mouseY - py;
            const d2 = dx * dx + dy * dy;
            if (d2 < 0.28 * 0.28) {
              const w = 1.0 - Math.sqrt(d2) / 0.28;
              fx += dx * 220 * w - vx * 6 * w;
              fy += dy * 220 * w - vy * 6 * w;
            }
          }
          const fl = Math.hypot(fx, fy);
          if (fl > 600) { fx *= 600 / fl; fy *= 600 / fl; }
          vx = (vx + fx * dt) * damp; vy = (vy + fy * dt) * damp;
          px += vx * dt; py += vy * dt;
          const wx = this.aspect * 0.94;
          if (py < -0.88) { py = -0.88; vy = Math.abs(vy) * 0.45; vx *= 0.92; }
          if (py >  0.92) { py =  0.92; vy = -Math.abs(vy) * 0.45; }
          if (px < -wx)   { px = -wx;   vx = Math.abs(vx) * 0.45; }
          if (px >  wx)   { px =  wx;   vx = -Math.abs(vx) * 0.45; }
          pos[2 * idx] = px; pos[2 * idx + 1] = py;
          vel[2 * idx] = vx; vel[2 * idx + 1] = vy;
        }
      }
    }
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastFrameTs = performance.now();
    const tick = (now) => {
      if (!this.running) return;
      // Pause animation work if tab is hidden to never skew benchmarks
      if (this.canvas.offsetParent !== null) {
        const dtFrame = now - this.lastFrameTs;
        this.lastFrameTs = now;
        this.frameTimes.push(dtFrame);
        if (this.frameTimes.length > 24) this.frameTimes.shift();

        // Sync canvas DPI size
        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(300, Math.round(this.canvas.clientWidth * dpr));
        const ch = Math.max(200, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== cw || this.canvas.height !== ch) {
          this.canvas.width = cw; this.canvas.height = ch;
        }
        this.aspect = cw / ch;
        const { device } = this.ctx;
        device.queue.writeBuffer(this.bufRParams, 0, new Float32Array([this.aspect, 0, 0, 0]));

        const c0 = performance.now();
        const enc = device.createCommandEncoder();

        if (this.mode === "gpu") {
          const ab = new ArrayBuffer(48); const dv = new DataView(ab);
          dv.setUint32(0, this.nx, true); dv.setUint32(4, this.ny, true);
          dv.setFloat32(8, 0.0045, true);
          dv.setFloat32(12, 95.0, true); dv.setFloat32(16, 70.0, true);
          dv.setFloat32(20, 0.9992, true); dv.setFloat32(24, -2.8, true);
          dv.setFloat32(28, 1.0 / this.hRest, true);
          dv.setFloat32(32, this.mouseX, true); dv.setFloat32(36, this.mouseY, true);
          dv.setUint32(40, this.mouseDown ? 1 : 0, true); dv.setFloat32(44, this.aspect * 0.94, true);
          device.queue.writeBuffer(this.bufParams, 0, ab);

          const wgElem = Math.ceil(this.numCells / 256);
          const wgNode = Math.ceil(this.numNodes / 256);
          for (let sub = 0; sub < this.substeps; sub++) {
            let p = enc.beginComputePass();
            p.setPipeline(this.pipeElem); p.setBindGroup(0, this.bgElem); p.dispatchWorkgroups(wgElem); p.end();
            p = enc.beginComputePass();
            p.setPipeline(this.pipeNode); p.setBindGroup(0, this.bgNode); p.dispatchWorkgroups(wgNode); p.end();
          }
        } else {
          this.stepCpu();
          device.queue.writeBuffer(this.bufPos, 0, this.posCpu);
          device.queue.writeBuffer(this.bufStress, 0, this.stressCpu);
        }

        // Direct hardware triangle render pass
        const view = this.gpuCtx.getCurrentTexture().createView();
        const rp = enc.beginRenderPass({
          colorAttachments: [{
            view,
            clearValue: { r: 0.035, g: 0.05, b: 0.095, a: 1.0 },
            loadOp: "clear",
            storeOp: "store",
          }],
        });
        rp.setPipeline(this.pipeRender);
        rp.setBindGroup(0, this.bgRender);
        rp.draw(this.numTris * 3);
        rp.end();

        device.queue.submit([enc.finish()]);
        const compMs = performance.now() - c0;
        this.computeTimes.push(compMs);
        if (this.computeTimes.length > 24) this.computeTimes.shift();

        this.statsTick++;
        if (this.statsTick % 8 === 0 && this.onStats) {
          const avgFrame = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
          const avgComp = this.computeTimes.reduce((a, b) => a + b, 0) / this.computeTimes.length;
          this.onStats({
            mode: this.mode,
            fps: 1000 / Math.max(avgFrame, 1),
            frameMs: avgFrame,
            computeMs: avgComp,
            solvesPerSec: (this.numTris * this.substeps) * (1000 / Math.max(avgFrame, 1)),
          });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

// ============================================================================
// MILESTONE 2: FULL wgSOLVER TIER 1 BENCHMARK SUITE vs. RTX 2070 cuSOLVER!
// ============================================================================
export async function runMilestone2Suite(ctx, onProgress) {
  const { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log } = ctx;
  const rng = makeRng(20262070);
  const report = {};

  // --------------------------------------------------------------------------
  // 1. Browser CPU JS Cholesky Baseline (512x512 -> projected 2048x2048)
  // --------------------------------------------------------------------------
  onProgress("1/6 Measuring Browser CPU JS Cholesky baseline (512x512)...");
  {
    const N = 512;
    const A = new Float64Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c <= r; c++) {
        const v = r === c ? N * 1.2 + Math.abs(rng()) : rng() * 0.2;
        A[r * N + c] = v; A[c * N + r] = v;
      }
    }
    const t0 = performance.now();
    for (let k = 0; k < N; k++) {
      const diag = Math.sqrt(A[k * N + k]);
      A[k * N + k] = diag;
      const invD = 1.0 / diag;
      for (let i = k + 1; i < N; i++) A[i * N + k] *= invD;
      for (let i = k + 1; i < N; i++) {
        const lik = A[i * N + k];
        const iN = i * N;
        for (let j = k + 1; j <= i; j++) A[iN + j] -= lik * A[j * N + k];
      }
    }
    const ms512 = performance.now() - t0;
    const gflops = (N * N * N / 3) / (ms512 * 1e6);
    const estMs2048 = ms512 * 64;
    report.cpu_js_potrf = { n: N, ms512, gflops, estMs2048 };
    log(`[CPU JS potrf 512] ${ms512.toFixed(1)} ms -> ${gflops.toFixed(2)} GFLOPS (est 2048x2048: ${(estMs2048 / 1000).toFixed(2)} sec!)`);
  }

  // --------------------------------------------------------------------------
  // 2. wgSOLVER potrf_batched_16 (100,000 x 16x16) vs cuSOLVER 25,617 kMat/s
  // --------------------------------------------------------------------------
  onProgress("2/6 Running wgSOLVER potrfBatched (100,000 x 16x16 SPD matrices)...");
  {
    const src = await loadText("/shaders/solver/potrf_batched_16.wgsl");
    const pipe = await createValidatedPipeline("potrf_batched_16", src);

    const B = 100_000, n = 16;
    const Aorig = new Float32Array(B * n * n);
    // Generate 100,000 distinct well-conditioned SPD 16x16 matrices cleanly & fast
    for (let m = 0; m < B; m++) {
      const base = m * 256;
      const jitter = 0.05 * ((m % 17) + 1);
      for (let r = 0; r < n; r++) {
        for (let c = 0; c <= r; c++) {
          const v = r === c
            ? 8.0 + ((m + r * 3) % 7) * 0.35
            : (((r * 13 + c * 7 + m) & 31) / 31 - 0.5) * 0.45 + (c === r - 1 ? jitter : 0);
          Aorig[base + r * n + c] = v;
          Aorig[base + c * n + r] = v;
        }
      }
    }

    const bufIn = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOut = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufInfo = device.createBuffer({ size: B * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufIn, 0, Aorig);
    device.queue.writeBuffer(bufP, 0, new Uint32Array([B, 0, 0, 0]));

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufIn } },
        { binding: 2, resource: { buffer: bufOut } },
        { binding: 3, resource: { buffer: bufInfo } },
      ],
    });
    const wgs = Math.ceil(B / 8); // 12,500 workgroups (8 matrices/WG)

    const timing = await timeSolverRuns(device, hasTimestamp, {
      label: "potrf_batched_100k",
      warmups: 3, runs: 10,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wgs); p.end();
      },
    });

    // Verify ALL 100k info[] == 0 AND check ||L L^T - A|| / ||A|| across first 128 matrices!
    const V = 128;
    const rdL = device.createBuffer({ size: V * 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdInfo = device.createBuffer({ size: B * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufOut, 0, rdL, 0, V * 256 * 4);
    enc.copyBufferToBuffer(bufInfo, 0, rdInfo, 0, B * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdL.mapAsync(GPUMapMode.READ), rdInfo.mapAsync(GPUMapMode.READ)]);
    const Lgot = new Float32Array(rdL.getMappedRange().slice(0));
    const infos = new Uint32Array(rdInfo.getMappedRange().slice(0));
    rdL.unmap(); rdInfo.unmap();

    let nonZeroInfo = 0;
    for (let m = 0; m < B; m++) if (infos[m] !== 0) nonZeroInfo++;
    let maxRelErr = 0;
    for (let m = 0; m < V; m++) {
      const b = m * 256;
      let e2 = 0, a2 = 0;
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          let llt = 0;
          const lim = Math.min(r, c);
          for (let k = 0; k <= lim; k++) llt += Lgot[b + r * 16 + k] * Lgot[b + c * 16 + k];
          const d = llt - Aorig[b + r * 16 + c];
          e2 += d * d; a2 += Aorig[b + r * 16 + c] ** 2;
        }
      }
      maxRelErr = Math.max(maxRelErr, Math.sqrt(e2 / a2));
    }

    [bufIn, bufOut, bufInfo, bufP, rdL, rdInfo].forEach((b) => b.destroy());
    const kMatPerSec = (B / (timing.medianMs * 1e-3)) / 1e3;
    const cudaRef = oracleMap.get("cusolver_spotrf_batched_100k_16");
    report.potrf_batched_100k = {
      batch: B, kMatPerSec, pctOfCuda: cudaRef ? (kMatPerSec / cudaRef.metric) * 100 : null,
      nonZeroInfo, maxRelErr, ...timing,
    };
    log(`[wgSOLVER potrfBatched 100k x 16x16] ${kMatPerSec.toFixed(0)} kMat/s (${timing.medianMs.toFixed(3)} ms) -> ${report.potrf_batched_100k.pctOfCuda?.toFixed(1)}% of cuSOLVER! err=${fmtSci(maxRelErr)}, infoFails=${nonZeroInfo}`);
  }

  // --------------------------------------------------------------------------
  // 3. wgSOLVER syevj_batched_16 (10,000 x 16x16) vs cuSOLVER 3,957 kMat/s
  // --------------------------------------------------------------------------
  onProgress("3/6 Running wgSOLVER syevjBatched (10,000 x 16x16 Symmetric Eigen)...");
  {
    const src = await loadText("/shaders/solver/syevj_batched_16.wgsl");
    const pipe = await createValidatedPipeline("syevj_batched_16", src);

    const B = 10_000, n = 16;
    const A = new Float32Array(B * 256);
    for (let m = 0; m < B; m++) {
      const b = m * 256;
      for (let r = 0; r < n; r++) {
        for (let c = 0; c <= r; c++) {
          const v = rng() * 0.5 + (r === c ? (r - 7.5) * 0.3 : 0);
          A[b + r * n + c] = v; A[b + c * n + r] = v;
        }
      }
    }

    const bufA = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufV = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufW = device.createBuffer({ size: B * 16 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, A);
    device.queue.writeBuffer(bufP, 0, new Uint32Array([B, 6, 0, 0])); // 6 sweeps

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } }, { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufV } }, { binding: 3, resource: { buffer: bufW } },
      ],
    });
    const wgs = Math.ceil(B / 4); // 2,500 workgroups (4 matrices/WG)

    const timing = await timeSolverRuns(device, hasTimestamp, {
      label: "syevj_batched_10k",
      warmups: 2, runs: 8,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wgs); p.end();
      },
    });

    // Verify eigen-residual ||A V - V W|| / ||A||, orthogonality ||V^T V - I||, & ascending W!
    const Vcnt = 64;
    const rdV = device.createBuffer({ size: Vcnt * 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdW = device.createBuffer({ size: Vcnt * 16 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufV, 0, rdV, 0, Vcnt * 256 * 4);
    enc.copyBufferToBuffer(bufW, 0, rdW, 0, Vcnt * 16 * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdV.mapAsync(GPUMapMode.READ), rdW.mapAsync(GPUMapMode.READ)]);
    const Vg = new Float32Array(rdV.getMappedRange().slice(0));
    const Wg = new Float32Array(rdW.getMappedRange().slice(0));
    rdV.unmap(); rdW.unmap();

    let maxRes = 0, maxOrtho = 0, sortedOk = true;
    for (let m = 0; m < Vcnt; m++) {
      const b = m * 256, wb = m * 16;
      for (let k = 1; k < 16; k++) if (Wg[wb + k] < Wg[wb + k - 1] - 1e-6) sortedOk = false;
      let r2 = 0, a2 = 0, o2 = 0;
      for (let i = 0; i < 16; i++) {
        for (let j = 0; j < 16; j++) {
          let av = 0, vtv = 0;
          for (let k = 0; k < 16; k++) {
            av += A[b + i * 16 + k] * Vg[b + k * 16 + j];
            vtv += Vg[b + k * 16 + i] * Vg[b + k * 16 + j];
          }
          const d = av - Vg[b + i * 16 + j] * Wg[wb + j];
          r2 += d * d; a2 += A[b + i * 16 + j] ** 2;
          o2 += (vtv - (i === j ? 1 : 0)) ** 2;
        }
      }
      maxRes = Math.max(maxRes, Math.sqrt(r2 / a2));
      maxOrtho = Math.max(maxOrtho, Math.sqrt(o2));
    }

    [bufA, bufV, bufW, bufP, rdV, rdW].forEach((b) => b.destroy());
    const kMatPerSec = (B / (timing.medianMs * 1e-3)) / 1e3;
    const cudaRef = oracleMap.get("cusolver_ssyevj_batched_10k_16");
    report.syevj_batched_10k = {
      batch: B, kMatPerSec, pctOfCuda: cudaRef ? (kMatPerSec / cudaRef.metric) * 100 : null,
      maxRes, maxOrtho, sortedOk, ...timing,
    };
    log(`[wgSOLVER syevjBatched 10k x 16x16] ${kMatPerSec.toFixed(0)} kMat/s (${timing.medianMs.toFixed(3)} ms) -> ${report.syevj_batched_10k.pctOfCuda?.toFixed(1)}% of cuSOLVER! res=${fmtSci(maxRes)}, ortho=${fmtSci(maxOrtho)}, sorted=${sortedOk}`);
  }

  // --------------------------------------------------------------------------
  // 4. wgSOLVER gesvdj_batched_16 (10,000 x 16x16) vs cuSOLVER 466 kMat/s
  // --------------------------------------------------------------------------
  onProgress("4/6 Running wgSOLVER gesvdjBatched (10,000 x 16x16 Batched SVD)...");
  {
    const src = await loadText("/shaders/solver/gesvdj_batched_16.wgsl");
    const pipe = await createValidatedPipeline("gesvdj_batched_16", src);

    const B = 10_000;
    const A = new Float32Array(B * 256);
    for (let i = 0; i < A.length; i++) A[i] = rng() * 0.5;

    const bufA = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufU = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufS = device.createBuffer({ size: B * 16 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufV = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, A);
    device.queue.writeBuffer(bufP, 0, new Uint32Array([B, 7, 0, 0])); // 7 sweeps

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } }, { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufU } }, { binding: 3, resource: { buffer: bufS } },
        { binding: 4, resource: { buffer: bufV } },
      ],
    });
    const wgs = Math.ceil(B / 8); // 1,250 workgroups (8 matrices/WG)

    const timing = await timeSolverRuns(device, hasTimestamp, {
      label: "gesvdj_batched_10k",
      warmups: 2, runs: 8,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wgs); p.end();
      },
    });

    const Vcnt = 64;
    const rdU = device.createBuffer({ size: Vcnt * 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdS = device.createBuffer({ size: Vcnt * 16 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdV = device.createBuffer({ size: Vcnt * 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufU, 0, rdU, 0, Vcnt * 256 * 4);
    enc.copyBufferToBuffer(bufS, 0, rdS, 0, Vcnt * 16 * 4);
    enc.copyBufferToBuffer(bufV, 0, rdV, 0, Vcnt * 256 * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdU.mapAsync(GPUMapMode.READ), rdS.mapAsync(GPUMapMode.READ), rdV.mapAsync(GPUMapMode.READ)]);
    const Ug = new Float32Array(rdU.getMappedRange().slice(0));
    const Sg = new Float32Array(rdS.getMappedRange().slice(0));
    const Vg = new Float32Array(rdV.getMappedRange().slice(0));
    rdU.unmap(); rdS.unmap(); rdV.unmap();

    let maxRecon = 0, maxOrthoU = 0, maxOrthoV = 0, sortedOk = true;
    for (let m = 0; m < Vcnt; m++) {
      const b = m * 256, sb = m * 16;
      for (let k = 1; k < 16; k++) if (Sg[sb + k] > Sg[sb + k - 1] + 1e-6) sortedOk = false;
      let r2 = 0, a2 = 0, ou2 = 0, ov2 = 0;
      for (let i = 0; i < 16; i++) {
        for (let j = 0; j < 16; j++) {
          let usv = 0, utu = 0, vtv = 0;
          for (let k = 0; k < 16; k++) {
            usv += Ug[b + i * 16 + k] * Sg[sb + k] * Vg[b + j * 16 + k];
            utu += Ug[b + k * 16 + i] * Ug[b + k * 16 + j];
            vtv += Vg[b + k * 16 + i] * Vg[b + k * 16 + j];
          }
          r2 += (usv - A[b + i * 16 + j]) ** 2;
          a2 += A[b + i * 16 + j] ** 2;
          ou2 += (utu - (i === j ? 1 : 0)) ** 2;
          ov2 += (vtv - (i === j ? 1 : 0)) ** 2;
        }
      }
      maxRecon = Math.max(maxRecon, Math.sqrt(r2 / a2));
      maxOrthoU = Math.max(maxOrthoU, Math.sqrt(ou2));
      maxOrthoV = Math.max(maxOrthoV, Math.sqrt(ov2));
    }

    [bufA, bufU, bufS, bufV, bufP, rdU, rdS, rdV].forEach((b) => b.destroy());
    const kMatPerSec = (B / (timing.medianMs * 1e-3)) / 1e3;
    const cudaRef = oracleMap.get("cusolver_sgesvdj_batched_10k_16");
    report.gesvdj_batched_10k = {
      batch: B, kMatPerSec, pctOfCuda: cudaRef ? (kMatPerSec / cudaRef.metric) * 100 : null,
      maxRecon, maxOrthoU, maxOrthoV, sortedOk, ...timing,
    };
    log(`[wgSOLVER gesvdjBatched 10k x 16x16] ${kMatPerSec.toFixed(0)} kMat/s (${timing.medianMs.toFixed(3)} ms) -> ${report.gesvdj_batched_10k.pctOfCuda?.toFixed(1)}% of cuSOLVER! recon=${fmtSci(maxRecon)}, orthoU=${fmtSci(maxOrthoU)}`);
  }

  // --------------------------------------------------------------------------
  // 5. wgSOLVER Blocked Dense Cholesky `potrf` (1024x1024 & 2048x2048)
  //    Snaps together potrf_diag_64 + Milestone 1 strsm_rlt_diag + ssyrk_lower!
  // --------------------------------------------------------------------------
  onProgress("5/6 Running wgSOLVER Blocked Dense Cholesky potrf (1024 & 2048)...");
  {
    const [sDiag, sTrsm, sSyrk] = await Promise.all([
      loadText("/shaders/solver/potrf_diag_64.wgsl"),
      loadText("/shaders/blas/strsm_rlt_diag.wgsl"),
      loadText("/shaders/blas/ssyrk_lower.wgsl"),
    ]);
    const pipeDiag = await createValidatedPipeline("potrf_diag_64", sDiag);
    const pipeTrsm = await createValidatedPipeline("strsm_rlt_diag", sTrsm);
    const pipeSyrk = await createValidatedPipeline("ssyrk_lower", sSyrk);

    const runBlockedPotrf = async (N) => {
      const NB = 64, steps = N / NB;
      const Aorig = new Float32Array(N * N);
      for (let r = 0; r < N; r++) {
        for (let c = 0; c <= r; c++) {
          const v = r === c ? N * 0.6 + 10.0 : rng() * 0.15;
          Aorig[r * N + c] = v; Aorig[c * N + r] = v;
        }
      }

      const bufOrig = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const bufA = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const bufDiagL = device.createBuffer({ size: NB * NB * 4, usage: GPUBufferUsage.STORAGE });
      const bufPanel = device.createBuffer({ size: N * NB * 4, usage: GPUBufferUsage.STORAGE });
      const bufInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(bufOrig, 0, Aorig);
      device.queue.writeBuffer(bufInfo, 0, new Uint32Array([0, 0, 0, 0]));

      const allUniforms = [];
      const plan = [];
      for (let s = 0; s < steps; s++) {
        const j = s * NB;
        const rem = N - j - NB;

        const pD = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(pD, 0, new Uint32Array([NB, N, j * N + j, j]));
        allUniforms.push(pD);
        const bgD = device.createBindGroup({
          layout: pipeDiag.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pD } }, { binding: 1, resource: { buffer: bufA } },
            { binding: 2, resource: { buffer: bufDiagL } }, { binding: 3, resource: { buffer: bufInfo } },
          ],
        });

        let bgT = null, bgS = null, triWgs = 0;
        if (rem > 0) {
          const pT = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const abT = new ArrayBuffer(32); const dvT = new DataView(abT);
          dvT.setUint32(0, rem, true); dvT.setUint32(4, NB, true);
          dvT.setUint32(8, NB, true); dvT.setUint32(12, N, true);
          dvT.setUint32(16, 0, true); dvT.setUint32(20, (j + NB) * N + j, true);
          dvT.setFloat32(24, 1.0, true); dvT.setUint32(28, 0, true);
          device.queue.writeBuffer(pT, 0, abT);
          allUniforms.push(pT);
          bgT = device.createBindGroup({
            layout: pipeTrsm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pT } }, { binding: 1, resource: { buffer: bufDiagL } },
              { binding: 2, resource: { buffer: bufA } }, { binding: 3, resource: { buffer: bufPanel } },
            ],
          });

          const pS = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const abS = new ArrayBuffer(32); const dvS = new DataView(abS);
          dvS.setUint32(0, rem, true); dvS.setUint32(4, NB, true);
          dvS.setUint32(8, NB, true); dvS.setUint32(12, N, true);
          dvS.setUint32(16, 0, true); dvS.setUint32(20, (j + NB) * N + (j + NB), true);
          dvS.setFloat32(24, -1.0, true); dvS.setFloat32(28, 1.0, true);
          device.queue.writeBuffer(pS, 0, abS);
          allUniforms.push(pS);
          bgS = device.createBindGroup({
            layout: pipeSyrk.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pS } }, { binding: 1, resource: { buffer: bufPanel } },
              { binding: 2, resource: { buffer: bufA } },
            ],
          });
          const tiles = Math.ceil(rem / 128);
          triWgs = (tiles * (tiles + 1)) / 2;
        }
        plan.push({ rem, bgD, bgT, bgS, triWgs });
      }

      const timing = await timeSolverRuns(device, hasTimestamp, {
        label: `potrf_blocked_${N}`,
        warmups: 2, runs: 6,
        restore: (enc) => enc.copyBufferToBuffer(bufOrig, 0, bufA, 0, Aorig.byteLength),
        recordOnce: (enc, sTs, eTs) => {
          for (let s = 0; s < steps; s++) {
            const st = plan[s];
            const isFirst = s === 0, isLast = s === steps - 1;
            let p = enc.beginComputePass(passDesc(isFirst ? sTs : null, isLast ? eTs : null));
            p.setPipeline(pipeDiag); p.setBindGroup(0, st.bgD); p.dispatchWorkgroups(1); p.end();
            if (st.bgT) {
              p = enc.beginComputePass();
              p.setPipeline(pipeTrsm); p.setBindGroup(0, st.bgT); p.dispatchWorkgroups(Math.ceil(st.rem / 32)); p.end();
              p = enc.beginComputePass();
              p.setPipeline(pipeSyrk); p.setBindGroup(0, st.bgS); p.dispatchWorkgroups(st.triWgs); p.end();
            }
          }
        },
      });

      // Verify full L * L^T == Aorig across rows in early, mid & final blocks!
      const rdA = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufA, 0, rdA, 0, Aorig.byteLength);
      enc.copyBufferToBuffer(bufInfo, 0, rdInfo, 0, 16);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([rdA.mapAsync(GPUMapMode.READ), rdInfo.mapAsync(GPUMapMode.READ)]);
      const L = new Float32Array(rdA.getMappedRange().slice(0));
      const info0 = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
      rdA.unmap(); rdInfo.unmap();

      let e2 = 0, a2 = 0;
      const sampleRows = [0, 63, 64, 128, Math.floor(N / 2), N - 65, N - 1];
      for (const r of sampleRows) {
        for (let c = 0; c <= r; c += 13) {
          let llt = 0;
          for (let k = 0; k <= c; k++) llt += L[r * N + k] * L[c * N + k];
          const d = llt - Aorig[r * N + c];
          e2 += d * d; a2 += Aorig[r * N + c] ** 2;
        }
      }
      const relErr = Math.sqrt(e2 / a2);
      const gflops = (N * N * N / 3) / (timing.medianMs * 1e6);

      allUniforms.forEach((b) => b.destroy());
      [bufOrig, bufA, bufDiagL, bufPanel, bufInfo, rdA, rdInfo].forEach((b) => b.destroy());

      const cudaRef = oracleMap.get(`cusolver_spotrf_${N}`);
      return { n: N, gflops, pctOfCuda: cudaRef ? (gflops / cudaRef.metric) * 100 : null, info: info0, relErr, ...timing };
    };

    report.potrf_1024 = await runBlockedPotrf(1024);
    report.potrf_2048 = await runBlockedPotrf(2048);
    report.potrf_2048.speedupVsCpuJs = report.cpu_js_potrf.estMs2048 / report.potrf_2048.medianMs;
    log(`[wgSOLVER potrf 1024] ${report.potrf_1024.gflops.toFixed(1)} GFLOPS (${report.potrf_1024.medianMs.toFixed(2)} ms -> ${report.potrf_1024.pctOfCuda?.toFixed(1)}% of cuSOLVER) err=${fmtSci(report.potrf_1024.relErr)}`);
    log(`[wgSOLVER potrf 2048] ${report.potrf_2048.gflops.toFixed(1)} GFLOPS (${report.potrf_2048.medianMs.toFixed(2)} ms -> ${report.potrf_2048.pctOfCuda?.toFixed(1)}% of cuSOLVER, ${report.potrf_2048.speedupVsCpuJs.toFixed(0)}x vs CPU JS!) err=${fmtSci(report.potrf_2048.relErr)}`);
  }

  // --------------------------------------------------------------------------
  // 6. wgSOLVER Blocked Dense LU with Partial Pivoting `getrf` (1024 & 2048)
  //    Snaps together getrf_panel_64 + laswp_rows + strsm_lln_unit_64 + sgemm_v2_tiled!
  // --------------------------------------------------------------------------
  onProgress("6/6 Running wgSOLVER Blocked Dense LU getrf (1024 & 2048) with Partial Pivoting...");
  {
    const [sPanel, sLaswp, sTrsm, sGemm] = await Promise.all([
      loadText("/shaders/solver/getrf_panel_64.wgsl"),
      loadText("/shaders/solver/laswp_rows.wgsl"),
      loadText("/shaders/solver/strsm_lln_unit_64.wgsl"),
      loadText("/shaders/blas/sgemm_v2_tiled.wgsl"),
    ]);
    const pipePanel = await createValidatedPipeline("getrf_panel_64", sPanel);
    const pipeLaswp = await createValidatedPipeline("laswp_rows", sLaswp);
    const pipeTrsm = await createValidatedPipeline("strsm_lln_unit_64", sTrsm);
    const pipeGemm = await createValidatedPipeline("sgemm_v2_tiled", sGemm);

    const runBlockedGetrf = async (N) => {
      const NB = 64, steps = N / NB;
      const Aorig = new Float32Array(N * N);
      // General NON-symmetric random matrix (forces real partial pivoting every single column!)
      for (let i = 0; i < N * N; i++) Aorig[i] = rng();
      for (let i = 0; i < N; i++) Aorig[i * N + i] += 2.0;

      const bufOrig = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const bufA = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const bufIpiv = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const bufDiagL = device.createBuffer({ size: NB * NB * 4, usage: GPUBufferUsage.STORAGE });
      const bufPanelL = device.createBuffer({ size: N * NB * 4, usage: GPUBufferUsage.STORAGE });
      const bufPanelU = device.createBuffer({ size: NB * N * 4, usage: GPUBufferUsage.STORAGE });
      const bufInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(bufOrig, 0, Aorig);
      device.queue.writeBuffer(bufInfo, 0, new Uint32Array([0, 0, 0, 0]));

      const allUniforms = [];
      const plan = [];
      for (let s = 0; s < steps; s++) {
        const j = s * NB;
        const rem = N - j - NB;

        const pPan = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(pPan, 0, new Uint32Array([N, j, NB, N]));
        allUniforms.push(pPan);
        const bgPan = device.createBindGroup({
          layout: pipePanel.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pPan } }, { binding: 1, resource: { buffer: bufA } },
            { binding: 2, resource: { buffer: bufIpiv } }, { binding: 3, resource: { buffer: bufDiagL } },
            { binding: 4, resource: { buffer: bufPanelL } }, { binding: 5, resource: { buffer: bufInfo } },
          ],
        });

        const pSwp = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(pSwp, 0, new Uint32Array([N, N, j, NB]));
        allUniforms.push(pSwp);
        const bgSwp = device.createBindGroup({
          layout: pipeLaswp.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: pSwp } }, { binding: 1, resource: { buffer: bufIpiv } },
            { binding: 2, resource: { buffer: bufA } },
          ],
        });

        let bgT = null, bgG = null;
        if (rem > 0) {
          const pT = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(pT, 0, new Uint32Array([NB, rem, N, j * N + (j + NB)]));
          allUniforms.push(pT);
          bgT = device.createBindGroup({
            layout: pipeTrsm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pT } }, { binding: 1, resource: { buffer: bufDiagL } },
              { binding: 2, resource: { buffer: bufA } }, { binding: 3, resource: { buffer: bufPanelU } },
            ],
          });

          const pG = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const abG = new ArrayBuffer(48); const dvG = new DataView(abG);
          // A[j+NB:N, j+NB:N] -= L_panel(rem x NB) * U_panel(NB x rem)
          dvG.setUint32(0, rem, true); dvG.setUint32(4, rem, true); dvG.setUint32(8, NB, true);
          dvG.setUint32(12, NB, true); dvG.setUint32(16, rem, true); dvG.setUint32(20, N, true);
          dvG.setUint32(24, 0, true); dvG.setUint32(28, 0, true); dvG.setUint32(32, (j + NB) * N + (j + NB), true);
          dvG.setFloat32(36, -1.0, true); dvG.setFloat32(40, 1.0, true); dvG.setUint32(44, 0, true);
          device.queue.writeBuffer(pG, 0, abG);
          allUniforms.push(pG);
          bgG = device.createBindGroup({
            layout: pipeGemm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: pG } }, { binding: 1, resource: { buffer: bufPanelL } },
              { binding: 2, resource: { buffer: bufPanelU } }, { binding: 3, resource: { buffer: bufA } },
            ],
          });
        }
        plan.push({ rem, bgPan, bgSwp, bgT, bgG });
      }

      const timing = await timeSolverRuns(device, hasTimestamp, {
        label: `getrf_blocked_${N}`,
        warmups: 1, runs: 5,
        restore: (enc) => enc.copyBufferToBuffer(bufOrig, 0, bufA, 0, Aorig.byteLength),
        recordOnce: (enc, sTs, eTs) => {
          for (let s = 0; s < steps; s++) {
            const st = plan[s];
            const isFirst = s === 0, isLast = s === steps - 1;
            let p = enc.beginComputePass(passDesc(isFirst ? sTs : null, null));
            p.setPipeline(pipePanel); p.setBindGroup(0, st.bgPan); p.dispatchWorkgroups(1); p.end();

            p = enc.beginComputePass(passDesc(null, isLast ? eTs : null));
            p.setPipeline(pipeLaswp); p.setBindGroup(0, st.bgSwp); p.dispatchWorkgroups(Math.ceil(N / 256)); p.end();

            if (st.bgT) {
              p = enc.beginComputePass();
              p.setPipeline(pipeTrsm); p.setBindGroup(0, st.bgT); p.dispatchWorkgroups(Math.ceil(st.rem / 32)); p.end();
              p = enc.beginComputePass();
              p.setPipeline(pipeGemm); p.setBindGroup(0, st.bgG); p.dispatchWorkgroups(Math.ceil(st.rem / 128), Math.ceil(st.rem / 128)); p.end();
            }
          }
        },
      });

      // Verify exact pivoted residual ||L * U - P * Aorig||_F / ||Aorig||_F!
      const rdA = device.createBuffer({ size: Aorig.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const rdIpiv = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufA, 0, rdA, 0, Aorig.byteLength);
      enc.copyBufferToBuffer(bufIpiv, 0, rdIpiv, 0, N * 4);
      enc.copyBufferToBuffer(bufInfo, 0, rdInfo, 0, 16);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([rdA.mapAsync(GPUMapMode.READ), rdIpiv.mapAsync(GPUMapMode.READ), rdInfo.mapAsync(GPUMapMode.READ)]);
      const LU = new Float32Array(rdA.getMappedRange().slice(0));
      const ipiv = new Uint32Array(rdIpiv.getMappedRange().slice(0));
      const info0 = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
      rdA.unmap(); rdIpiv.unmap(); rdInfo.unmap();

      // Build permutation vector perm[r] = original row index now sitting at row r
      const perm = new Uint32Array(N);
      for (let r = 0; r < N; r++) perm[r] = r;
      let swaps = 0;
      for (let r = 0; r < N; r++) {
        const pr = ipiv[r];
        if (pr !== r) {
          const tmp = perm[r]; perm[r] = perm[pr]; perm[pr] = tmp;
          swaps++;
        }
      }

      let e2 = 0, a2 = 0;
      const sampleRows = [0, 31, 64, 192, Math.floor(N / 2), N - 65, N - 1];
      for (const r of sampleRows) {
        const origR = perm[r];
        for (let c = 0; c < N; c += 17) {
          let lu = 0;
          const lim = Math.min(r, c);
          for (let k = 0; k <= lim; k++) {
            const l_rk = k === r ? 1.0 : LU[r * N + k];
            const u_kc = LU[k * N + c];
            lu += l_rk * u_kc;
          }
          const ref = Aorig[origR * N + c];
          e2 += (lu - ref) ** 2; a2 += ref * ref;
        }
      }
      const relErr = Math.sqrt(e2 / a2);
      const gflops = ((2 / 3) * N * N * N) / (timing.medianMs * 1e6);

      allUniforms.forEach((b) => b.destroy());
      [bufOrig, bufA, bufIpiv, bufDiagL, bufPanelL, bufPanelU, bufInfo, rdA, rdIpiv, rdInfo].forEach((b) => b.destroy());

      const cudaRef = N === 2048 ? oracleMap.get("cusolver_sgetrf_2048") : null;
      return { n: N, gflops, pctOfCuda: cudaRef ? (gflops / cudaRef.metric) * 100 : null, info: info0, swaps, relErr, ...timing };
    };

    report.getrf_1024 = await runBlockedGetrf(1024);
    report.getrf_2048 = await runBlockedGetrf(2048);
    log(`[wgSOLVER getrf 1024] ${report.getrf_1024.gflops.toFixed(1)} GFLOPS (${report.getrf_1024.medianMs.toFixed(2)} ms, ${report.getrf_1024.swaps} pivots) err=${fmtSci(report.getrf_1024.relErr)}`);
    log(`[wgSOLVER getrf 2048] ${report.getrf_2048.gflops.toFixed(1)} GFLOPS (${report.getrf_2048.medianMs.toFixed(2)} ms -> ${report.getrf_2048.pctOfCuda?.toFixed(1)}% of cuSOLVER! ${report.getrf_2048.swaps} pivots) err=${fmtSci(report.getrf_2048.relErr)}`);
  }

  onProgress("Milestone 2 wgSOLVER Tier 1 complete! Check your scores vs. real NVIDIA cuSOLVER & click 'Copy Milestone 2 JSON'!");
  return report;
}
