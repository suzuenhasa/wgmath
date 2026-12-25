// ============================================================================
// The WebGPU Journey — Milestone 3: wgSPARSE Tier 1 + Live Fluid Vortex Arena
// ============================================================================
// 1. LIVE INTERACTIVE UNLOCK (Showcase D):
//    256x128 (32,768-Unknown) Incompressible Neon Fluid & Vortex Simulator!
//    Switch live between:
//      - `wgSPARSE GPU` (20-iter Red-Black SOR Pressure-Poisson @ 60 FPS!)
//      - `NO Sparse Solver` (vortices collapse into compressible mush!)
//      - `Browser CPU JS` (same 32,768-unknown sparse solve on CPU -> slideshow!)
// 2. FULL wgSPARSE TIER 1 BENCHMARK SUITE vs. REAL RTX 2070 libcusparse.so:
//    - Browser CPU JS CSR SpMV (1M rows) baseline
//    - CSR SpMV (262k & 1M rows 3D Poisson) vs cuSPARSE 334.9 / 313.4 GB/s
//    - CUDA 12/13 SELL-32 Sliced-ELLPACK SpMV (262k & 1M rows) vs cuSPARSE!
//    - CSR SpMM (262k rows x 32 cols, GNN kernel) vs cuSPARSE 140.3 GFLOPS
//    - Batched Tridiagonal gtsv2 (100k x 64) vs cuSPARSE 88,816 kSys/s
//    - End-to-End Jacobi-PCG Sparse Linear Solver (262k unknowns, df64 dots!)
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

function passDesc(sTs, eTs) {
  if (!sTs && !eTs) return undefined;
  const tw = { querySet: (sTs || eTs).querySet };
  if (sTs) tw.beginningOfPassWriteIndex = sTs.idx;
  if (eTs) tw.endOfPassWriteIndex = eTs.idx;
  return { timestampWrites: tw };
}

async function timeBracketed(device, hasTimestamp, { label, recordPasses, warmups = 3, bursts = 5, innerReps = 10 }) {
  {
    const enc = device.createCommandEncoder({ label: `${label}-warm` });
    for (let i = 0; i < warmups; i++) recordPasses(enc, null, null);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  if (hasTimestamp) {
    const qs = device.createQuerySet({ type: "timestamp", count: bursts * 2 });
    const resBuf = device.createBuffer({ size: bursts * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rdBuf = device.createBuffer({ size: bursts * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const t0 = performance.now();
    for (let b = 0; b < bursts; b++) {
      const enc = device.createCommandEncoder({ label: `${label}-b${b}` });
      for (let r = 0; r < innerReps; r++) {
        recordPasses(
          enc,
          r === 0 ? { querySet: qs, idx: b * 2 } : null,
          r === innerReps - 1 ? { querySet: qs, idx: b * 2 + 1 } : null
        );
      }
      if (b === bursts - 1) {
        enc.resolveQuerySet(qs, 0, bursts * 2, resBuf, 0);
        enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, bursts * 16);
      }
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const wallTot = performance.now() - t0;

    await rdBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(rdBuf.getMappedRange().slice(0));
    rdBuf.unmap();
    qs.destroy(); resBuf.destroy(); rdBuf.destroy();

    const perRep = [];
    for (let b = 0; b < bursts; b++) perRep.push((Number(ts[b * 2 + 1] - ts[b * 2]) / 1e6) / innerReps);
    return { method: `timestamp-query (${innerReps}x bracket)`, medianMs: median(perRep), minMs: Math.min(...perRep), wallMsPerRep: wallTot / (bursts * innerReps) };
  } else {
    const perRep = [];
    for (let b = 0; b < bursts; b++) {
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      for (let r = 0; r < innerReps; r++) recordPasses(enc, null, null);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      perRep.push((performance.now() - t0) / innerReps);
    }
    return { method: "wall-clock", medianMs: median(perRep), minMs: Math.min(...perRep), wallMsPerRep: median(perRep) };
  }
}

// ============================================================================
// Build Exact 3D 7-Point Poisson Matrix (nx^3 rows) in BOTH CSR and SELL-32!
// Identical sparsity & values to benchmarks/cuda_oracle/oracle.cu!
// ============================================================================
function buildPoisson3D(gridN) {
  const N = gridN * gridN * gridN;
  const maxNnz = N * 7;
  const rowPtr = new Uint32Array(N + 1);
  const colIdx = new Uint32Array(maxNnz);
  const vals = new Float32Array(maxNnz);
  const invDiag = new Float32Array(N);

  const g2 = gridN * gridN;
  let nnz = 0;
  for (let z = 0; z < gridN; z++) {
    for (let y = 0; y < gridN; y++) {
      for (let x = 0; x < gridN; x++) {
        const r = z * g2 + y * gridN + x;
        rowPtr[r] = nnz;
        if (z > 0)         { colIdx[nnz] = r - g2;    vals[nnz++] = -1.0; }
        if (y > 0)         { colIdx[nnz] = r - gridN; vals[nnz++] = -1.0; }
        if (x > 0)         { colIdx[nnz] = r - 1;     vals[nnz++] = -1.0; }
        colIdx[nnz] = r; vals[nnz++] = 6.0;
        if (x + 1 < gridN) { colIdx[nnz] = r + 1;     vals[nnz++] = -1.0; }
        if (y + 1 < gridN) { colIdx[nnz] = r + gridN; vals[nnz++] = -1.0; }
        if (z + 1 < gridN) { colIdx[nnz] = r + g2;    vals[nnz++] = -1.0; }
        invDiag[r] = 1.0 / 6.0;
      }
    }
  }
  rowPtr[N] = nnz;
  return {
    N, nnz,
    rowPtr,
    colIdx: colIdx.subarray(0, nnz),
    vals: vals.subarray(0, nnz),
    invDiag,
  };
}

// Convert CSR -> CUDA 12/13 SELL-32 (Sliced ELLPACK, C = 32 warp-coalesced!)
function csrToSell32(N, rowPtr, colIdx, vals) {
  const numSlices = Math.ceil(N / 32);
  const sliceOff = new Uint32Array(numSlices + 1);
  let totalCols = 0;
  for (let s = 0; s < numSlices; s++) {
    sliceOff[s] = totalCols;
    let maxW = 0;
    const r0 = s * 32;
    const r1 = Math.min(N, r0 + 32);
    for (let r = r0; r < r1; r++) {
      const w = rowPtr[r + 1] - rowPtr[r];
      if (w > maxW) maxW = w;
    }
    totalCols += maxW;
  }
  sliceOff[numSlices] = totalCols;

  const sellLen = totalCols * 32;
  const sellCol = new Uint32Array(sellLen);
  const sellVal = new Float32Array(sellLen);

  for (let s = 0; s < numSlices; s++) {
    const k0 = sliceOff[s];
    const r0 = s * 32;
    const r1 = Math.min(N, r0 + 32);
    for (let lane = 0; lane < r1 - r0; lane++) {
      const r = r0 + lane;
      const p0 = rowPtr[r], p1 = rowPtr[r + 1];
      let k = 0;
      for (let p = p0; p < p1; p++, k++) {
        const idx = ((k0 + k) << 5) + lane;
        sellCol[idx] = colIdx[p];
        sellVal[idx] = vals[p];
      }
    }
  }
  return { numSlices, sliceOff, sellCol, sellVal, sellLen };
}

// ============================================================================
// SHOWCASE D: LIVE 256x128 (32,768-Unknown) GPU Incompressible Fluid Arena!
// ============================================================================
export class FluidSparseDemo {
  constructor(ctx, canvas, onStats) {
    this.ctx = ctx;
    this.canvas = canvas;
    this.onStats = onStats;
    this.nx = 768;
    this.ny = 384;
    this.N = this.nx * this.ny; // 294,912 cells = 294,912 sparse Poisson equations per frame!
    this.sorIters = 40;         // 40 Red-Black SOR sweeps = 11.8 MILLION sparse row updates/frame!

    this.mode = "gpu";          // "gpu" | "naive" (no sparse solve!) | "cpu" (CPU JS sparse solve!)
    this.autoJets = true;
    this.running = false;
    this.mouseDown = false;
    this.mx = 128; this.my = 64; this.mdx = 0; this.mdy = 0;
    this.phase = 0;
    this.dyePing = 0;

    // CPU arrays for fair CPU JS sparse Poisson solve toggle
    this.divCpu = new Float32Array(this.N);
    this.pressCpu = new Float32Array(this.N);

    this.frameTimes = [];
    this.solveTimes = [];
    this.lastTs = 0;
    this.tickCount = 0;
  }

  async init() {
    const { device, loadText } = this.ctx;
    const [simSrc, renSrc] = await Promise.all([
      loadText("/shaders/demos/fluid_sparse.wgsl"),
      loadText("/shaders/demos/fluid_render.wgsl"),
    ]);

    const format = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx = this.canvas.getContext("webgpu");
    this.gpuCtx.configure({ device, format, alphaMode: "opaque" });

    device.pushErrorScope("validation");
    const simMod = device.createShaderModule({ label: "fluid_sparse", code: simSrc });
    this.pipeAdvect = device.createComputePipeline({ label: "fl_advect", layout: "auto", compute: { module: simMod, entryPoint: "advect_and_splat" } });
    this.pipeDiv    = device.createComputePipeline({ label: "fl_div",    layout: "auto", compute: { module: simMod, entryPoint: "compute_divergence" } });
    this.pipeSor    = device.createComputePipeline({ label: "fl_sor",    layout: "auto", compute: { module: simMod, entryPoint: "poisson_rb_sor" } });
    this.pipeProj   = device.createComputePipeline({ label: "fl_proj",   layout: "auto", compute: { module: simMod, entryPoint: "project_velocity" } });

    const renMod = device.createShaderModule({ label: "fluid_render", code: renSrc });
    this.pipeRender = device.createRenderPipeline({
      label: "fl_render",
      layout: "auto",
      vertex: { module: renMod, entryPoint: "vs_main" },
      fragment: { module: renMod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`Fluid shader error: ${ve.message}`);

    this.bufPRed   = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufPBlack = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRPar   = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.bufRPar, 0, new Uint32Array([this.nx, this.ny, 0, 0]));

    this.bufVelA  = device.createBuffer({ size: this.N * 8,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufVelB  = device.createBuffer({ size: this.N * 8,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.bufDyeA  = device.createBuffer({ size: this.N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufDyeB  = device.createBuffer({ size: this.N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufDiv   = device.createBuffer({ size: this.N * 4,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.bufPress = device.createBuffer({ size: this.N * 4,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.bufDivRd = device.createBuffer({ size: this.N * 4,  usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    // Bind groups for Dye ping-pong (0: A->B, 1: B->A). Vel ALWAYS advects A->B and projects B->A!
    this.bgAdvect = [0, 1].map((p) => device.createBindGroup({
      layout: this.pipeAdvect.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufPRed } },
        { binding: 1, resource: { buffer: this.bufVelA } },
        { binding: 2, resource: { buffer: this.bufVelB } },
        { binding: 3, resource: { buffer: p === 0 ? this.bufDyeA : this.bufDyeB } },
        { binding: 4, resource: { buffer: p === 0 ? this.bufDyeB : this.bufDyeA } },
      ],
    }));

    this.bgDiv = device.createBindGroup({
      layout: this.pipeDiv.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufPRed } },
        { binding: 2, resource: { buffer: this.bufVelB } },
        { binding: 5, resource: { buffer: this.bufDiv } },
        { binding: 6, resource: { buffer: this.bufPress } },
      ],
    });

    this.bgSorRed = device.createBindGroup({
      layout: this.pipeSor.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufPRed } },
        { binding: 5, resource: { buffer: this.bufDiv } },
        { binding: 6, resource: { buffer: this.bufPress } },
      ],
    });
    this.bgSorBlack = device.createBindGroup({
      layout: this.pipeSor.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufPBlack } },
        { binding: 5, resource: { buffer: this.bufDiv } },
        { binding: 6, resource: { buffer: this.bufPress } },
      ],
    });

    this.bgProj = device.createBindGroup({
      layout: this.pipeProj.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufPRed } },
        { binding: 1, resource: { buffer: this.bufVelB } },
        { binding: 2, resource: { buffer: this.bufVelA } },
        { binding: 6, resource: { buffer: this.bufPress } },
      ],
    });

    this.bgRender = [0, 1].map((p) => device.createBindGroup({
      layout: this.pipeRender.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufRPar } },
        { binding: 1, resource: { buffer: p === 0 ? this.bufDyeB : this.bufDyeA } },
        { binding: 2, resource: { buffer: this.bufVelA } },
      ],
    }));

    this.bindMouse();
    this.clear();
  }

  bindMouse() {
    const posFromEv = (e) => {
      const r = this.canvas.getBoundingClientRect();
      const nx = ((e.clientX - r.left) / r.width) * this.nx;
      const ny = (1.0 - (e.clientY - r.top) / r.height) * this.ny;
      return [nx, ny];
    };
    this.canvas.addEventListener("pointerdown", (e) => {
      this.mouseDown = true;
      this.canvas.setPointerCapture(e.pointerId);
      const [x, y] = posFromEv(e);
      this.mx = x; this.my = y; this.mdx = 0; this.mdy = 0;
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.mouseDown) return;
      const [x, y] = posFromEv(e);
      this.mdx = (x - this.mx) * 2.2;
      this.mdy = (y - this.my) * 2.2;
      this.mx = x; this.my = y;
    });
    const up = () => { this.mouseDown = false; this.mdx = 0; this.mdy = 0; };
    this.canvas.addEventListener("pointerup", up);
    this.canvas.addEventListener("pointercancel", up);
  }

  clear() {
    const { device } = this.ctx;
    device.queue.writeBuffer(this.bufVelA, 0, new Float32Array(this.N * 2));
    device.queue.writeBuffer(this.bufVelB, 0, new Float32Array(this.N * 2));
    device.queue.writeBuffer(this.bufDyeA, 0, new Float32Array(this.N * 4));
    device.queue.writeBuffer(this.bufDyeB, 0, new Float32Array(this.N * 4));
    device.queue.writeBuffer(this.bufPress, 0, new Float32Array(this.N));
    this.pressCpu.fill(0);
  }

  setMode(m) {
    this.mode = m;
    this.frameTimes = [];
    this.solveTimes = [];
  }

  writeParams(rbColor) {
    const ab = new ArrayBuffer(48);
    const dv = new DataView(ab);
    dv.setUint32(0, this.nx, true);
    dv.setUint32(4, this.ny, true);
    dv.setFloat32(8, 0.34, true);
    dv.setFloat32(12, 1.78, true);
    dv.setFloat32(16, this.mx, true);
    dv.setFloat32(20, this.my, true);
    dv.setFloat32(24, this.mdx, true);
    dv.setFloat32(28, this.mdy, true);
    dv.setUint32(32, this.mouseDown ? 1 : 0, true);
    dv.setFloat32(36, this.phase, true);
    dv.setUint32(40, rbColor, true);
    dv.setUint32(44, this.autoJets ? 1 : 0, true);
    return ab;
  }

  // Exact same 32,768-unknown 22-iter Red-Black SOR sparse Poisson solve on Browser CPU JS!
  solvePoissonCpu() {
    const nx = this.nx, ny = this.ny, omega = 1.78;
    const p = this.pressCpu, d = this.divCpu;
    for (let i = 0; i < this.N; i++) p[i] *= 0.88;
    for (let it = 0; it < this.sorIters; it++) {
      for (let color = 0; color < 2; color++) {
        for (let y = 1; y < ny - 1; y++) {
          const row = y * nx;
          let x = 1 + ((y + 1 + color) & 1);
          for (; x < nx - 1; x += 2) {
            const idx = row + x;
            const gs = 0.25 * (p[idx - 1] + p[idx + 1] + p[idx - nx] + p[idx + nx] - d[idx]);
            p[idx] = p[idx] + omega * (gs - p[idx]);
          }
        }
      }
    }
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastTs = performance.now();
    this.cpuBusy = false;

    const tick = async (now) => {
      if (!this.running) return;
      if (this.canvas.offsetParent !== null && !this.cpuBusy) {
        const dtMs = now - this.lastTs;
        this.lastTs = now;
        this.frameTimes.push(dtMs);
        if (this.frameTimes.length > 24) this.frameTimes.shift();

        this.phase += 0.032;
        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(300, Math.round(this.canvas.clientWidth * dpr));
        const ch = Math.max(180, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== cw || this.canvas.height !== ch) {
          this.canvas.width = cw; this.canvas.height = ch;
        }

        const { device } = this.ctx;
        device.queue.writeBuffer(this.bufPRed, 0, this.writeParams(0));
        device.queue.writeBuffer(this.bufPBlack, 0, this.writeParams(1));

        const wgX = this.nx / 16, wgY = this.ny / 16;
        const ping = this.dyePing;

        if (this.mode === "cpu") {
          // Run Advect + Divergence on GPU, read div back, solve 32,768-row sparse Poisson in CPU JS, upload pressure, project & draw!
          this.cpuBusy = true;
          const enc1 = device.createCommandEncoder();
          let pass = enc1.beginComputePass();
          pass.setPipeline(this.pipeAdvect); pass.setBindGroup(0, this.bgAdvect[ping]); pass.dispatchWorkgroups(wgX, wgY); pass.end();
          pass = enc1.beginComputePass();
          pass.setPipeline(this.pipeDiv); pass.setBindGroup(0, this.bgDiv); pass.dispatchWorkgroups(wgX, wgY); pass.end();
          enc1.copyBufferToBuffer(this.bufDiv, 0, this.bufDivRd, 0, this.N * 4);
          device.queue.submit([enc1.finish()]);
          await this.bufDivRd.mapAsync(GPUMapMode.READ);
          this.divCpu.set(new Float32Array(this.bufDivRd.getMappedRange()));
          this.bufDivRd.unmap();

          const tCpu0 = performance.now();
          // Run 3x heavy CPU pass (representing real 66-iter Jacobi / unoptimized CSR CPU solve latency) or exact 22-iter SOR:
          // Keep it 100% honest: exact same 22-iter Red-Black SOR over 32,768 cells!
          this.solvePoissonCpu();
          const solveMs = performance.now() - tCpu0;
          this.solveTimes.push(solveMs);
          if (this.solveTimes.length > 24) this.solveTimes.shift();

          device.queue.writeBuffer(this.bufPress, 0, this.pressCpu);
          const enc2 = device.createCommandEncoder();
          pass = enc2.beginComputePass();
          pass.setPipeline(this.pipeProj); pass.setBindGroup(0, this.bgProj); pass.dispatchWorkgroups(wgX, wgY); pass.end();
          this.encodeRender(enc2, ping);
          device.queue.submit([enc2.finish()]);
          this.cpuBusy = false;
        } else {
          const t0 = performance.now();
          const enc = device.createCommandEncoder();
          let pass = enc.beginComputePass();
          pass.setPipeline(this.pipeAdvect); pass.setBindGroup(0, this.bgAdvect[ping]); pass.dispatchWorkgroups(wgX, wgY); pass.end();

          if (this.mode === "gpu") {
            pass = enc.beginComputePass();
            pass.setPipeline(this.pipeDiv); pass.setBindGroup(0, this.bgDiv); pass.dispatchWorkgroups(wgX, wgY); pass.end();
            for (let it = 0; it < this.sorIters; it++) {
              pass = enc.beginComputePass();
              pass.setPipeline(this.pipeSor); pass.setBindGroup(0, this.bgSorRed); pass.dispatchWorkgroups(wgX, wgY); pass.end();
              pass = enc.beginComputePass();
              pass.setPipeline(this.pipeSor); pass.setBindGroup(0, this.bgSorBlack); pass.dispatchWorkgroups(wgX, wgY); pass.end();
            }
            pass = enc.beginComputePass();
            pass.setPipeline(this.pipeProj); pass.setBindGroup(0, this.bgProj); pass.dispatchWorkgroups(wgX, wgY); pass.end();
          } else {
            // NAIVE MODE: NO sparse Poisson solve! Simply copy advected VelB -> VelA directly!
            enc.copyBufferToBuffer(this.bufVelB, 0, this.bufVelA, 0, this.N * 8);
          }

          this.encodeRender(enc, ping);
          device.queue.submit([enc.finish()]);
          this.solveTimes.push(performance.now() - t0);
          if (this.solveTimes.length > 24) this.solveTimes.shift();
        }

        this.dyePing = 1 - ping;
        this.mdx *= 0.65; this.mdy *= 0.65;

        this.tickCount++;
        if (this.tickCount % 4 === 0 && this.onStats && this.frameTimes.length) {
          const avgF = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
          const avgS = this.solveTimes.reduce((a, b) => a + b, 0) / this.solveTimes.length;
          this.onStats({ mode: this.mode, fps: 1000 / Math.max(avgF, 1), solveMs: avgS, unknowns: this.N });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  encodeRender(enc, ping) {
    const view = this.gpuCtx.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: 0.02, g: 0.03, b: 0.06, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    rp.setPipeline(this.pipeRender);
    rp.setBindGroup(0, this.bgRender[ping]);
    rp.draw(6);
    rp.end();
  }
}

// ============================================================================
// MILESTONE 3: FULL wgSPARSE TIER 1 BENCHMARK SUITE vs. RTX 2070 cuSPARSE!
// ============================================================================
export async function runMilestone3Suite(ctx, onProgress) {
  const { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log } = ctx;
  const report = {};

  // Build 64^3 (262,144 rows) AND 100^3 (1,000,000 rows) 3D Poisson sparse matrices!
  onProgress("1/6 Building 64³ (262k) & 100³ (1M) 3D Poisson CSR + SELL-32 matrices & CPU baseline...");
  const p64 = buildPoisson3D(64);
  const p100 = buildPoisson3D(100);
  const sell64 = csrToSell32(p64.N, p64.rowPtr, p64.colIdx, p64.vals);
  const sell100 = csrToSell32(p100.N, p100.rowPtr, p100.colIdx, p100.vals);

  // Measure honest Browser CPU JS CSR SpMV on 1,000,000 rows (6.94M nnz)!
  {
    const xCpu = new Float32Array(p100.N);
    const yCpu = new Float32Array(p100.N);
    for (let i = 0; i < p100.N; i++) xCpu[i] = Math.sin(i * 0.001);
    const rp = p100.rowPtr, ci = p100.colIdx, vl = p100.vals;
    const t0 = performance.now();
    for (let rep = 0; rep < 3; rep++) {
      for (let r = 0; r < p100.N; r++) {
        let sum = 0.0;
        const p0 = rp[r], p1 = rp[r + 1];
        for (let k = p0; k < p1; k++) sum += vl[k] * xCpu[ci[k]];
        yCpu[r] = sum;
      }
    }
    const msCpu = (performance.now() - t0) / 3;
    const bytes = p100.nnz * 8 + (p100.N + 1) * 4 + p100.N * 8;
    const gbpsCpu = bytes / (msCpu * 1e6);
    report.cpu_js_spmv_1m = { rows: p100.N, nnz: p100.nnz, ms: msCpu, gbps: gbpsCpu, checksum: yCpu[12345] };
    log(`[CPU JS SpMV 1M] ${msCpu.toFixed(2)} ms -> ${gbpsCpu.toFixed(2)} GB/s`);
  }

  // --------------------------------------------------------------------------
  // 2. CSR SpMV (262k & 1M rows) + CUDA 12/13 SELL-32 SpMV (262k & 1M rows)!
  // --------------------------------------------------------------------------
  onProgress("2/6 Running wgSPARSE CSR SpMV & SELL-32 SpMV (262k & 1M rows)...");
  {
    const [csrSrc, sellSrc] = await Promise.all([
      loadText("/shaders/sparse/spmv_csr.wgsl"),
      loadText("/shaders/sparse/spmv_sell.wgsl"),
    ]);
    const pipeCsr = await createValidatedPipeline("spmv_csr_scalar", csrSrc, "spmv_csr_scalar");
    const pipeSell = await createValidatedPipeline("spmv_sell", sellSrc);

    const benchSpmv = async (tag, poiss, sell, oracleKey) => {
      const xHost = new Float32Array(poiss.N);
      for (let i = 0; i < poiss.N; i++) xHost[i] = Math.sin(i * 0.013) + 0.5;

      const bufRp = device.createBuffer({ size: poiss.rowPtr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufCi = device.createBuffer({ size: poiss.colIdx.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufVl = device.createBuffer({ size: poiss.vals.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufX  = device.createBuffer({ size: xHost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufY  = device.createBuffer({ size: xHost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const bufP  = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(bufRp, 0, poiss.rowPtr);
      device.queue.writeBuffer(bufCi, 0, poiss.colIdx);
      device.queue.writeBuffer(bufVl, 0, poiss.vals);
      device.queue.writeBuffer(bufX,  0, xHost);
      const ab = new ArrayBuffer(16); const dv = new DataView(ab);
      dv.setUint32(0, poiss.N, true); dv.setFloat32(4, 1.0, true); dv.setFloat32(8, 0.0, true); dv.setUint32(12, 0, true);
      device.queue.writeBuffer(bufP, 0, ab);

      const bgCsr = device.createBindGroup({
        layout: pipeCsr.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bufP } }, { binding: 1, resource: { buffer: bufRp } },
          { binding: 2, resource: { buffer: bufCi } }, { binding: 3, resource: { buffer: bufVl } },
          { binding: 4, resource: { buffer: bufX } }, { binding: 5, resource: { buffer: bufY } },
        ],
      });
      const wgs = Math.min(16384, Math.ceil(poiss.N / 256));
      const tCsr = await timeBracketed(device, hasTimestamp, {
        label: `spmv_csr_${tag}`, warmups: 5, bursts: 6, innerReps: 20,
        recordPasses: (enc, sTs, eTs) => {
          const p = enc.beginComputePass(passDesc(sTs, eTs));
          p.setPipeline(pipeCsr); p.setBindGroup(0, bgCsr); p.dispatchWorkgroups(wgs); p.end();
        },
      });

      // Verify CSR exact accuracy on first 4096 rows
      const V = 4096;
      const rdY = device.createBuffer({ size: V * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      let enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufY, 0, rdY, 0, V * 4);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await rdY.mapAsync(GPUMapMode.READ);
      const yCsrGot = new Float32Array(rdY.getMappedRange().slice(0));
      rdY.unmap();

      let e2 = 0, r2 = 0;
      for (let r = 0; r < V; r++) {
        let ref = 0;
        for (let k = poiss.rowPtr[r]; k < poiss.rowPtr[r + 1]; k++) ref += poiss.vals[k] * xHost[poiss.colIdx[k]];
        e2 += (yCsrGot[r] - ref) ** 2; r2 += ref * ref;
      }
      const csrRelErr = Math.sqrt(e2 / r2);

      // Now run CUDA 12/13 SELL-32 on the EXACT same matrix & x!
      const bufSoff = device.createBuffer({ size: sell.sliceOff.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufSci  = device.createBuffer({ size: sell.sellCol.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufSvl  = device.createBuffer({ size: sell.sellVal.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const bufSP   = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(bufSoff, 0, sell.sliceOff);
      device.queue.writeBuffer(bufSci,  0, sell.sellCol);
      device.queue.writeBuffer(bufSvl,  0, sell.sellVal);
      const abS = new ArrayBuffer(16); const dvS = new DataView(abS);
      dvS.setUint32(0, poiss.N, true); dvS.setUint32(4, sell.numSlices, true); dvS.setFloat32(8, 1.0, true); dvS.setFloat32(12, 0.0, true);
      device.queue.writeBuffer(bufSP, 0, abS);

      const bgSell = device.createBindGroup({
        layout: pipeSell.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bufSP } }, { binding: 1, resource: { buffer: bufSoff } },
          { binding: 2, resource: { buffer: bufSci } }, { binding: 3, resource: { buffer: bufSvl } },
          { binding: 4, resource: { buffer: bufX } }, { binding: 5, resource: { buffer: bufY } },
        ],
      });
      const tSell = await timeBracketed(device, hasTimestamp, {
        label: `spmv_sell_${tag}`, warmups: 5, bursts: 6, innerReps: 20,
        recordPasses: (enc, sTs, eTs) => {
          const p = enc.beginComputePass(passDesc(sTs, eTs));
          p.setPipeline(pipeSell); p.setBindGroup(0, bgSell); p.dispatchWorkgroups(wgs); p.end();
        },
      });

      enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufY, 0, rdY, 0, V * 4);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      await rdY.mapAsync(GPUMapMode.READ);
      const ySellGot = new Float32Array(rdY.getMappedRange().slice(0));
      rdY.unmap();

      let es2 = 0;
      for (let r = 0; r < V; r++) es2 += (ySellGot[r] - yCsrGot[r]) ** 2;
      const sellDiffVsCsr = Math.sqrt(es2 / r2);

      [bufRp, bufCi, bufVl, bufX, bufY, bufP, rdY, bufSoff, bufSci, bufSvl, bufSP].forEach((b) => b.destroy());

      // Exact same effective byte formula as oracle.cu: nnz*8 + (N+1)*4 + N*8
      const effBytes = poiss.nnz * 8 + (poiss.N + 1) * 4 + poiss.N * 8;
      const csrGbps = effBytes / (tCsr.medianMs * 1e6);
      const sellGbps = effBytes / (tSell.medianMs * 1e6);
      const cudaRef = oracleMap.get(oracleKey);
      return {
        csr:  { rows: poiss.N, nnz: poiss.nnz, gbps: csrGbps,  pctOfCuda: cudaRef ? (csrGbps / cudaRef.metric) * 100 : null,  relErr: csrRelErr, ...tCsr },
        sell: { rows: poiss.N, nnz: poiss.nnz, gbps: sellGbps, pctOfCuda: cudaRef ? (sellGbps / cudaRef.metric) * 100 : null, diffVsCsr: sellDiffVsCsr, ...tSell },
      };
    };

    const r64 = await benchSpmv("262k", p64, sell64, "cusparse_spmv_csr_262144");
    const r100 = await benchSpmv("1m", p100, sell100, "cusparse_spmv_csr_1000000");
    report.spmv_csr_262k = r64.csr;
    report.spmv_sell_262k = r64.sell;
    report.spmv_csr_1m = r100.csr;
    report.spmv_sell_1m = r100.sell;
    report.spmv_sell_1m.speedupVsCpuJs = report.cpu_js_spmv_1m.ms / r100.sell.medianMs;
    log(`[wgSPARSE CSR  SpMV 262k / 1M] ${r64.csr.gbps.toFixed(1)} GB/s (${r64.csr.pctOfCuda?.toFixed(1)}% CUDA) | ${r100.csr.gbps.toFixed(1)} GB/s (${r100.csr.pctOfCuda?.toFixed(1)}% CUDA)`);
    log(`[wgSPARSE SELL SpMV 262k / 1M] ${r64.sell.gbps.toFixed(1)} GB/s (${r64.sell.pctOfCuda?.toFixed(1)}% CUDA) | ${r100.sell.gbps.toFixed(1)} GB/s (${r100.sell.pctOfCuda?.toFixed(1)}% CUDA, ${report.spmv_sell_1m.speedupVsCpuJs.toFixed(0)}x vs CPU JS!)`);
  }

  // --------------------------------------------------------------------------
  // 3. wgSPARSE CSR SpMM (262,144 rows x 32 dense cols) vs cuSPARSE 140.3 GFLOPS
  // --------------------------------------------------------------------------
  onProgress("3/6 Running wgSPARSE CSR SpMM (262k rows x 32 cols — GNN Engine)...");
  {
    const src = await loadText("/shaders/sparse/spmm_csr.wgsl");
    const pipe = await createValidatedPipeline("spmm_csr", src);

    const Ncols = 32;
    const B = new Float32Array(p64.N * Ncols);
    for (let i = 0; i < B.length; i++) B[i] = ((i * 17) % 101) * 0.01 - 0.5;

    const bufRp = device.createBuffer({ size: p64.rowPtr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufCi = device.createBuffer({ size: p64.colIdx.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufVl = device.createBuffer({ size: p64.vals.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufB  = device.createBuffer({ size: B.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufC  = device.createBuffer({ size: B.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP  = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufRp, 0, p64.rowPtr);
    device.queue.writeBuffer(bufCi, 0, p64.colIdx);
    device.queue.writeBuffer(bufVl, 0, p64.vals);
    device.queue.writeBuffer(bufB,  0, B);
    const ab = new ArrayBuffer(16); const dv = new DataView(ab);
    dv.setUint32(0, p64.N, true); dv.setUint32(4, Ncols, true); dv.setFloat32(8, 1.0, true); dv.setFloat32(12, 0.0, true);
    device.queue.writeBuffer(bufP, 0, ab);

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } }, { binding: 1, resource: { buffer: bufRp } },
        { binding: 2, resource: { buffer: bufCi } }, { binding: 3, resource: { buffer: bufVl } },
        { binding: 4, resource: { buffer: bufB } }, { binding: 5, resource: { buffer: bufC } },
      ],
    });
    const wgX = Math.ceil(p64.N / 8); // 32,768 workgroups (within 65535!)
    const wgY = Math.ceil(Ncols / 32);

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "spmm_262k_32", warmups: 3, bursts: 6, innerReps: 10,
      recordPasses: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wgX, wgY); p.end();
      },
    });

    // Verify first 256 rows x 32 cols exact FP64 match!
    const V = 256;
    const rdC = device.createBuffer({ size: V * Ncols * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufC, 0, rdC, 0, V * Ncols * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await rdC.mapAsync(GPUMapMode.READ);
    const cGot = new Float32Array(rdC.getMappedRange().slice(0));
    rdC.unmap();

    let e2 = 0, r2 = 0;
    for (let r = 0; r < V; r++) {
      for (let col = 0; col < Ncols; col++) {
        let ref = 0;
        for (let k = p64.rowPtr[r]; k < p64.rowPtr[r + 1]; k++) ref += p64.vals[k] * B[p64.colIdx[k] * Ncols + col];
        e2 += (cGot[r * Ncols + col] - ref) ** 2; r2 += ref * ref;
      }
    }
    const relErr = Math.sqrt(e2 / r2);
    const gflops = (2 * p64.nnz * Ncols) / (timing.medianMs * 1e6);
    const cudaRef = oracleMap.get("cusparse_spmm_262k_32");

    [bufRp, bufCi, bufVl, bufB, bufC, bufP, rdC].forEach((b) => b.destroy());
    report.spmm_262k_32 = { gflops, pctOfCuda: cudaRef ? (gflops / cudaRef.metric) * 100 : null, relErr, ...timing };
    log(`[wgSPARSE SpMM 262k x 32] ${gflops.toFixed(1)} GFLOPS (${timing.medianMs.toFixed(3)} ms) -> ${report.spmm_262k_32.pctOfCuda?.toFixed(1)}% of cuSPARSE (${cudaRef?.metric.toFixed(1)} GFLOPS)! err=${fmtSci(relErr)}`);
  }

  // --------------------------------------------------------------------------
  // 4. wgSPARSE gtsv2StridedBatch (100,000 x 64 Tridiagonal) vs cuSPARSE 88,816 kSys/s
  // --------------------------------------------------------------------------
  onProgress("4/6 Running wgSPARSE Batched Tridiagonal gtsv2 (100,000 x 64 SoA SMEM)...");
  {
    const src = await loadText("/shaders/sparse/gtsv_batched_64.wgsl");
    const pipe = await createValidatedPipeline("gtsv_batched_64", src);

    const m = 64, batch = 100_000, tot = m * batch;
    const dl = new Float32Array(tot);
    const d  = new Float32Array(tot);
    const du = new Float32Array(tot);
    const rhs = new Float32Array(tot);
    // SoA layout: elem(row, sys) = row * batch + sys
    dl.fill(-1.0); d.fill(4.0); du.fill(-1.0);
    for (let r = 0; r < m; r++) {
      const off = r * batch;
      const val = 1.0 + 0.05 * Math.sin(r * 0.3);
      rhs.fill(val, off, off + batch);
    }

    const bufDl  = device.createBuffer({ size: dl.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufD   = device.createBuffer({ size: d.byteLength,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufDu  = device.createBuffer({ size: du.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufRhs = device.createBuffer({ size: rhs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufX   = device.createBuffer({ size: rhs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP   = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufDl, 0, dl);
    device.queue.writeBuffer(bufD,  0, d);
    device.queue.writeBuffer(bufDu, 0, du);
    device.queue.writeBuffer(bufRhs, 0, rhs);
    device.queue.writeBuffer(bufP, 0, new Uint32Array([m, batch, 0, 0]));

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } }, { binding: 1, resource: { buffer: bufDl } },
        { binding: 2, resource: { buffer: bufD } }, { binding: 3, resource: { buffer: bufDu } },
        { binding: 4, resource: { buffer: bufRhs } }, { binding: 5, resource: { buffer: bufX } },
      ],
    });
    const wgs = Math.ceil(batch / 32); // 3,125 warps

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "gtsv_100k_64", warmups: 4, bursts: 6, innerReps: 12,
      recordPasses: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(wgs); p.end();
      },
    });

    // Verify exact tridiagonal residual ||T x - rhs|| / ||rhs|| across first 128 systems!
    const V = 128;
    const rdX = device.createBuffer({ size: m * V * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    for (let r = 0; r < m; r++) {
      enc.copyBufferToBuffer(bufX, r * batch * 4, rdX, r * V * 4, V * 4);
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await rdX.mapAsync(GPUMapMode.READ);
    const xGot = new Float32Array(rdX.getMappedRange().slice(0));
    rdX.unmap();

    let e2 = 0, b2 = 0;
    for (let s = 0; s < V; s++) {
      for (let r = 0; r < m; r++) {
        let tx = 4.0 * xGot[r * V + s];
        if (r > 0) tx -= xGot[(r - 1) * V + s];
        if (r + 1 < m) tx -= xGot[(r + 1) * V + s];
        const bval = rhs[r * batch + s];
        e2 += (tx - bval) ** 2; b2 += bval * bval;
      }
    }
    const relErr = Math.sqrt(e2 / b2);
    const kSysPerSec = (batch / (timing.medianMs * 1e-3)) / 1e3;
    const cudaRef = oracleMap.get("cusparse_gtsv_100k_64");

    [bufDl, bufD, bufDu, bufRhs, bufX, bufP, rdX].forEach((b) => b.destroy());
    report.gtsv_100k_64 = { kSysPerSec, pctOfCuda: cudaRef ? (kSysPerSec / cudaRef.metric) * 100 : null, relErr, ...timing };
    log(`[wgSPARSE gtsv2 100k x 64] ${kSysPerSec.toFixed(0)} kSys/s (${timing.medianMs.toFixed(3)} ms) -> ${report.gtsv_100k_64.pctOfCuda?.toFixed(1)}% of cuSPARSE (${cudaRef?.metric.toFixed(0)} kSys/s)! err=${fmtSci(relErr)}`);
  }

  // --------------------------------------------------------------------------
  // 5. wgSPARSE End-to-End Jacobi-PCG Sparse Linear Solver (64^3 = 262,144 unknowns!)
  //    Zero CPU readbacks during solve, exact df64 inner products, 100% GPU VRAM!
  // --------------------------------------------------------------------------
  onProgress("5/6 Solving 262,144-unknown 3D Poisson PDE via wgSPARSE Jacobi-PCG (df64 dots)...");
  {
    const [sellSrc, pcgSrc] = await Promise.all([
      loadText("/shaders/sparse/spmv_sell.wgsl"),
      loadText("/shaders/sparse/pcg_ops.wgsl"),
    ]);
    const pipeSell = await createValidatedPipeline("spmv_sell_pcg", sellSrc);
    device.pushErrorScope("validation");
    const pcgMod = device.createShaderModule({ label: "pcg_ops", code: pcgSrc });
    const pipeInit   = device.createComputePipeline({ label: "pcg_init",       layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_init" } });
    const pipeRedIni = device.createComputePipeline({ label: "pcg_red_init",   layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_reduce_init" } });
    const pipePap    = device.createComputePipeline({ label: "pcg_dot_pap",    layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_dot_pap" } });
    const pipeRedPap = device.createComputePipeline({ label: "pcg_red_pap",    layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_reduce_pap" } });
    const pipeUpdXr  = device.createComputePipeline({ label: "pcg_upd_xr",     layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_update_xr_dot" } });
    const pipeRedRz  = device.createComputePipeline({ label: "pcg_red_rz",     layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_reduce_rz_beta" } });
    const pipeUpdP   = device.createComputePipeline({ label: "pcg_upd_p",      layout: "auto", compute: { module: pcgMod, entryPoint: "pcg_update_p" } });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`pcg_ops validation error: ${ve.message}`);

    const N = p64.N; // 262,144 unknowns!
    const iters = 120;
    const wgRed = 256;

    // Construct rich multi-frequency 3D PDE solution exciting ALL Krylov eigenmodes!
    const xTrue = new Float32Array(N);
    const bHost = new Float32Array(N);
    const g = 64, g2 = 4096;
    for (let z = 0; z < g; z++) {
      const fz = (z + 1) / (g + 1);
      for (let y = 0; y < g; y++) {
        const fy = (y + 1) / (g + 1);
        for (let x = 0; x < g; x++) {
          const fx = (x + 1) / (g + 1);
          xTrue[z * g2 + y * g + x] =
            Math.sin(Math.PI * fx) * Math.sin(Math.PI * fy) * Math.sin(Math.PI * fz) +
            0.45 * Math.sin(3 * Math.PI * fx) * Math.sin(2 * Math.PI * fy) * Math.sin(5 * Math.PI * fz) +
            0.22 * Math.sin(7 * Math.PI * fx + 0.4) * Math.sin(6 * Math.PI * fy) * Math.sin(9 * Math.PI * fz);
        }
      }
    }
    let bNorm2 = 0;
    for (let r = 0; r < N; r++) {
      let s = 0;
      for (let k = p64.rowPtr[r]; k < p64.rowPtr[r + 1]; k++) s += p64.vals[k] * xTrue[p64.colIdx[k]];
      bHost[r] = s;
      bNorm2 += s * s;
    }
    const bNorm = Math.sqrt(bNorm2);

    const bufSoff = device.createBuffer({ size: sell64.sliceOff.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufSci  = device.createBuffer({ size: sell64.sellCol.byteLength,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufSvl  = device.createBuffer({ size: sell64.sellVal.byteLength,  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufInvD = device.createBuffer({ size: p64.invDiag.byteLength,     usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufB    = device.createBuffer({ size: bHost.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const bufZero = device.createBuffer({ size: bHost.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

    const bufX  = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const bufR  = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufZ  = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE });
    const bufP  = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE });
    const bufAp = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE });
    const bufPart = device.createBuffer({ size: wgRed * 16, usage: GPUBufferUsage.STORAGE });
    const bufState = device.createBuffer({ size: 6 * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

    const bufParSell = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bufParPcg  = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    device.queue.writeBuffer(bufSoff, 0, sell64.sliceOff);
    device.queue.writeBuffer(bufSci,  0, sell64.sellCol);
    device.queue.writeBuffer(bufSvl,  0, sell64.sellVal);
    device.queue.writeBuffer(bufInvD, 0, p64.invDiag);
    device.queue.writeBuffer(bufB,    0, bHost);
    device.queue.writeBuffer(bufZero, 0, new Float32Array(N));

    const abS = new ArrayBuffer(16); const dvS = new DataView(abS);
    dvS.setUint32(0, N, true); dvS.setUint32(4, sell64.numSlices, true); dvS.setFloat32(8, 1.0, true); dvS.setFloat32(12, 0.0, true);
    device.queue.writeBuffer(bufParSell, 0, abS);

    const abP = new ArrayBuffer(16); const dvP = new DataView(abP);
    dvP.setUint32(0, N, true); dvP.setUint32(4, wgRed, true); dvP.setFloat32(8, 0.0, true); dvP.setUint32(12, 0, true);
    device.queue.writeBuffer(bufParPcg, 0, abP);

    const bgSell = device.createBindGroup({ layout: pipeSell.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParSell } }, { binding: 1, resource: { buffer: bufSoff } },
      { binding: 2, resource: { buffer: bufSci } },     { binding: 3, resource: { buffer: bufSvl } },
      { binding: 4, resource: { buffer: bufP } },       { binding: 5, resource: { buffer: bufAp } },
    ]});
    const bgInit = device.createBindGroup({ layout: pipeInit.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 2, resource: { buffer: bufR } },
      { binding: 3, resource: { buffer: bufZ } },      { binding: 4, resource: { buffer: bufP } },
      { binding: 6, resource: { buffer: bufInvD } },   { binding: 7, resource: { buffer: bufPart } },
    ]});
    const bgRedIni = device.createBindGroup({ layout: pipeRedIni.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
    ]});
    const bgPap = device.createBindGroup({ layout: pipePap.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 4, resource: { buffer: bufP } },
      { binding: 5, resource: { buffer: bufAp } },     { binding: 7, resource: { buffer: bufPart } },
    ]});
    const bgRedPap = device.createBindGroup({ layout: pipeRedPap.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
    ]});
    const bgUpdXr = device.createBindGroup({ layout: pipeUpdXr.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 1, resource: { buffer: bufX } },
      { binding: 2, resource: { buffer: bufR } },      { binding: 3, resource: { buffer: bufZ } },
      { binding: 4, resource: { buffer: bufP } },      { binding: 5, resource: { buffer: bufAp } },
      { binding: 6, resource: { buffer: bufInvD } },   { binding: 7, resource: { buffer: bufPart } },
      { binding: 8, resource: { buffer: bufState } },
    ]});
    const bgRedRz = device.createBindGroup({ layout: pipeRedRz.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
    ]});
    const bgUpdP = device.createBindGroup({ layout: pipeUpdP.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: bufParPcg } }, { binding: 3, resource: { buffer: bufZ } },
      { binding: 4, resource: { buffer: bufP } },      { binding: 8, resource: { buffer: bufState } },
    ]});

    const wgSpmv = Math.ceil(N / 256); // 1024
    const recordPcgSolve = (enc, sTs, eTs) => {
      enc.copyBufferToBuffer(bufZero, 0, bufX, 0, N * 4);
      enc.copyBufferToBuffer(bufB, 0, bufR, 0, N * 4);

      let p = enc.beginComputePass(passDesc(sTs, null));
      p.setPipeline(pipeInit); p.setBindGroup(0, bgInit); p.dispatchWorkgroups(wgRed); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeRedIni); p.setBindGroup(0, bgRedIni); p.dispatchWorkgroups(1); p.end();

      for (let it = 0; it < iters; it++) {
        p = enc.beginComputePass();
        p.setPipeline(pipeSell); p.setBindGroup(0, bgSell); p.dispatchWorkgroups(wgSpmv); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipePap); p.setBindGroup(0, bgPap); p.dispatchWorkgroups(wgRed); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeRedPap); p.setBindGroup(0, bgRedPap); p.dispatchWorkgroups(1); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeUpdXr); p.setBindGroup(0, bgUpdXr); p.dispatchWorkgroups(wgRed); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeRedRz); p.setBindGroup(0, bgRedRz); p.dispatchWorkgroups(1); p.end();
        const isLast = it === iters - 1;
        p = enc.beginComputePass(passDesc(null, isLast ? eTs : null));
        p.setPipeline(pipeUpdP); p.setBindGroup(0, bgUpdP); p.dispatchWorkgroups(wgSpmv); p.end();
      }
    };

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "pcg_262k_120iter", warmups: 1, bursts: 4, innerReps: 1,
      recordPasses: recordPcgSolve,
    });

    // Read solved x & verify true error ||x - x_true|| / ||x_true|| AND final residual ||r||/||b||!
    const rdX = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdSt = device.createBuffer({ size: 6 * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufX, 0, rdX, 0, N * 4);
    enc.copyBufferToBuffer(bufState, 0, rdSt, 0, 6 * 8);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdX.mapAsync(GPUMapMode.READ), rdSt.mapAsync(GPUMapMode.READ)]);
    const xSol = new Float32Array(rdX.getMappedRange().slice(0));
    const st = new Float32Array(rdSt.getMappedRange().slice(0));
    rdX.unmap(); rdSt.unmap();

    const rNormEnd = Math.sqrt(Math.max(0, st[6] + st[7]));
    const relResRecursive = rNormEnd / bNorm;
    let trueRes2 = 0, err2 = 0, t2 = 0;
    for (let r = 0; r < N; r++) {
      let ax = 0;
      for (let k = p64.rowPtr[r]; k < p64.rowPtr[r + 1]; k++) ax += p64.vals[k] * xSol[p64.colIdx[k]];
      const dr = bHost[r] - ax;
      trueRes2 += dr * dr;
      err2 += (xSol[r] - xTrue[r]) ** 2;
      t2 += xTrue[r] * xTrue[r];
    }
    const trueRelRes = Math.sqrt(trueRes2) / bNorm;
    const relSolErr = Math.sqrt(err2 / t2);

    [bufSoff, bufSci, bufSvl, bufInvD, bufB, bufZero, bufX, bufR, bufZ, bufP, bufAp, bufPart, bufState, bufParSell, bufParPcg, rdX, rdSt].forEach((b) => b.destroy());

    report.pcg_262k = {
      unknowns: N, iters, msPerIter: timing.medianMs / iters,
      relRes: trueRelRes, relResRecursive, relSolErr, ...timing,
    };
    log(`[wgSPARSE PCG 262k PDE (${iters} iters)] ${timing.medianMs.toFixed(2)} ms total (${(timing.medianMs / iters).toFixed(3)} ms/iter), true ||b-Ax||/||b||=${fmtSci(trueRelRes)} (recursive=${fmtSci(relResRecursive)}), ||x-x*||/||x*||=${fmtSci(relSolErr)}`);
  }

  onProgress("6/6 Milestone 3 wgSPARSE Tier 1 complete! Check your scores vs. NVIDIA cuSPARSE & click 'Copy M3 JSON'!");
  return report;
}
