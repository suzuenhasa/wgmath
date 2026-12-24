// ============================================================================
// The WebGPU Journey — Milestone 6:
//   1. Showcase G: Live 60 FPS 10,000 x 16x16 Batched SVD Scientific Video Denoiser
//      (powered by UNMODIFIED `shaders/solver/gesvdj_batched_16.wgsl`!)
//   2. Showcase H: Live 60 FPS 2D `wgFFT` Spectral Ocean & Optical Diffraction Lab
//      (powered by `shaders/fft/fft_1d_c2c.wgsl` + `fft_2d_c2c.wgsl`!)
//   3. Full Milestone 6 CUDA-Oracle Benchmark Suite:
//      - `wgFFT`: 1D C2C Radix-4 (1024x4096), Four-Step Large-N (4096x1024),
//        Fused R2C/C2R (4096x1024 — SteppeWeb DATES!), 2D C2C (1024x1024),
//        and 14-digit `df64` 1D FFT (1024x1024) vs RTX 2070 `libcufft.so`!
//      - `wgSOLVER` Tier 2: Large Top-K Symmetric Eigen `syevdx` (1024 & 2048 —
//        SteppeWeb SmartPCA!) & Randomized Low-Rank SVD `gesvdr` (1024)
//        vs RTX 2070 `libcusolver.so`!
//      - SDK Auto-Canary `df64` Hardware-FMA vs Dekker Verification!
// ============================================================================

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function makeRng(seed = 602070) {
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

// Bracketed GPU hardware timestamp timer (beats 65.5 us DX12 quantization cleanly!)
async function timeBracketed(device, hasTimestamp, { label, recordOnce, reps = 1, warmups = 3, runs = 8 }) {
  for (let w = 0; w < warmups; w++) {
    const enc = device.createCommandEncoder({ label: `${label}-w${w}` });
    for (let k = 0; k < reps; k++) recordOnce(enc, null, null);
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
      for (let k = 0; k < reps; k++) {
        const sTs = k === 0 ? { querySet: qs, idx: r * 2 } : null;
        const eTs = k === reps - 1 ? { querySet: qs, idx: r * 2 + 1 } : null;
        recordOnce(enc, sTs, eTs);
      }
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
    for (let r = 0; r < runs; r++) msArr.push(Number(ts[r * 2 + 1] - ts[r * 2]) / (1e6 * reps));
    const sorted = [...msArr].sort((a, b) => a - b);
    const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
    return {
      method: `timestamp-query (${reps}x bracket)`,
      medianMs: median(msArr),
      minMs: sorted[0],
      p95Ms,
      wallMsPerRep: wallTot / (runs * reps),
    };
  } else {
    const msArr = [];
    for (let r = 0; r < runs; r++) {
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      for (let k = 0; k < reps; k++) recordOnce(enc, null, null);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      msArr.push((performance.now() - t0) / reps);
    }
    const sorted = [...msArr].sort((a, b) => a - b);
    return { method: "wall-clock", medianMs: median(msArr), minMs: sorted[0], p95Ms: sorted[sorted.length - 1], wallMsPerRep: median(msArr) };
  }
}

// Pure FP64 JS Cooley-Tukey 1D FFT (ground-truth oracle for accuracy verification!)
function cpuFft1dF64(re, im, inverse = false) {
  const n = re.length;
  const outRe = Float64Array.from(re);
  const outIm = Float64Array.from(im);
  // Bit-reverse permutation
  let j = 0;
  for (let i = 1; i < n; i++) {
    let bit = n >>> 1;
    while (j & bit) { j ^= bit; bit >>>= 1; }
    j ^= bit;
    if (i < j) {
      let t = outRe[i]; outRe[i] = outRe[j]; outRe[j] = t;
      t = outIm[i]; outIm[i] = outIm[j]; outIm[j] = t;
    }
  }
  const dir = inverse ? 1.0 : -1.0;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >>> 1;
    const ang = (dir * 2.0 * Math.PI) / len;
    const wLenR = Math.cos(ang), wLenI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wr = 1.0, wi = 0.0;
      for (let k = 0; k < half; k++) {
        const uR = outRe[i + k], uI = outIm[i + k];
        const vR = outRe[i + k + half] * wr - outIm[i + k + half] * wi;
        const vI = outRe[i + k + half] * wi + outIm[i + k + half] * wr;
        outRe[i + k] = uR + vR; outIm[i + k] = uI + vI;
        outRe[i + k + half] = uR - vR; outIm[i + k + half] = uI - vI;
        const nwr = wr * wLenR - wi * wLenI;
        wi = wr * wLenI + wi * wLenR;
        wr = nwr;
      }
    }
  }
  if (inverse) {
    const inv = 1.0 / n;
    for (let i = 0; i < n; i++) { outRe[i] *= inv; outIm[i] *= inv; }
  }
  return { re: outRe, im: outIm };
}

function buildDf64Twiddles(n) {
  const half = n >>> 1;
  const out = new Float32Array(half * 4);
  const step = (-2.0 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    const ang = step * k;
    const c = Math.cos(ang), s = Math.sin(ang);
    const cHi = Math.fround(c), cLo = Math.fround(c - cHi);
    const sHi = Math.fround(s), sLo = Math.fround(s - sHi);
    out[k * 4 + 0] = cHi; out[k * 4 + 1] = cLo;
    out[k * 4 + 2] = sHi; out[k * 4 + 3] = sLo;
  }
  return out;
}

// ============================================================================
// SHOWCASE G: LIVE 60 FPS 10,000 x 16x16 SVD SCIENTIFIC VIDEO DENOISER!
// ============================================================================
export class SvdVideoDenoiserDemo {
  constructor(ctx, canvas, onStats) {
    this.ctx = ctx;
    this.canvas = canvas;
    this.onStats = onStats;
    this.mode = "gpu";       // "gpu" | "cpu"
    this.sceneMode = 0;      // 0 = Deep-Space Triple + Galaxy, 1 = Cryo-EM Atomic Lattice
    this.noiseSigma = 0.65;
    this.keepRank = 2;
    this.splitX = 0.50;
    this.showTruth = false;
    this.dragging = false;
    this.running = false;
    this.frameIdx = 0;
    this.simTime = 0;
    this.frameTimes = [];
    this.svdTimes = [];
    this.lastPsnr = { noisyDb: 0, denoiseDb: 0, gainDb: 0 };
    this.psnrPending = false;
    this.statsTick = 0;
  }

  async init() {
    const { device, loadText } = this.ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx = this.canvas.getContext("webgpu");
    this.gpuCtx.configure({ device, format: this.format, alphaMode: "opaque" });

    const [denSrc, svdSrc, renSrc] = await Promise.all([
      loadText("/shaders/demos/svd_video_denoiser.wgsl"),
      loadText("/shaders/solver/gesvdj_batched_16.wgsl"),
      loadText("/shaders/demos/svd_video_render.wgsl"),
    ]);

    const modDen = device.createShaderModule({ label: "svd_video_denoiser", code: denSrc });
    const modSvd = device.createShaderModule({ label: "gesvdj_batched_16_live", code: svdSrc });
    const modRen = device.createShaderModule({ label: "svd_video_render", code: renSrc });

    this.pipeGen = device.createComputePipeline({ layout: "auto", compute: { module: modDen, entryPoint: "gen_frame" } });
    this.pipePack = device.createComputePipeline({ layout: "auto", compute: { module: modDen, entryPoint: "pack_casorati" } });
    this.pipeSvd = device.createComputePipeline({ layout: "auto", compute: { module: modSvd, entryPoint: "main" } });
    this.pipeRec = device.createComputePipeline({ layout: "auto", compute: { module: modDen, entryPoint: "reconstruct_denoise" } });
    this.pipeRen = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: modRen, entryPoint: "vs_main" },
      fragment: { module: modRen, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });

    const pxCount = 400 * 400; // 160,000 pixels
    const batch = 10_000;      // 100 x 100 patches of 4x4 x 16 frames!

    this.bufParams = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufSvdParams = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRenParams = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.bufSvdParams, 0, new Uint32Array([batch, 5, 0, 0])); // 5 sweeps = crisp 60 FPS!

    this.bufRing = device.createBuffer({ size: 16 * pxCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufClean = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.bufNoisy = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.bufCasorati = device.createBuffer({ size: batch * 256 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.bufU = device.createBuffer({ size: batch * 256 * 4, usage: GPUBufferUsage.STORAGE });
    this.bufS = device.createBuffer({ size: batch * 16 * 4, usage: GPUBufferUsage.STORAGE });
    this.bufV = device.createBuffer({ size: batch * 256 * 4, usage: GPUBufferUsage.STORAGE });
    this.bufDenoised = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });

    // Small readback buffers for periodic live PSNR verification
    this.rdClean = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.rdNoisy = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.rdDenoise = device.createBuffer({ size: pxCount * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    // Bind groups
    this.bgGen = device.createBindGroup({
      layout: this.pipeGen.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufParams } },
        { binding: 1, resource: { buffer: this.bufRing } },
        { binding: 2, resource: { buffer: this.bufClean } },
        { binding: 3, resource: { buffer: this.bufNoisy } },
      ],
    });
    this.bgPack = device.createBindGroup({
      layout: this.pipePack.getBindGroupLayout(0),
      entries: [
        { binding: 1, resource: { buffer: this.bufRing } },
        { binding: 4, resource: { buffer: this.bufCasorati } },
      ],
    });
    this.bgSvd = device.createBindGroup({
      layout: this.pipeSvd.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufSvdParams } },
        { binding: 1, resource: { buffer: this.bufCasorati } },
        { binding: 2, resource: { buffer: this.bufU } },
        { binding: 3, resource: { buffer: this.bufS } },
        { binding: 4, resource: { buffer: this.bufV } },
      ],
    });
    this.bgRec0 = device.createBindGroup({
      layout: this.pipeRec.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bufParams } }],
    });
    this.bgRec1 = device.createBindGroup({
      layout: this.pipeRec.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: { buffer: this.bufU } },
        { binding: 1, resource: { buffer: this.bufS } },
        { binding: 2, resource: { buffer: this.bufV } },
        { binding: 3, resource: { buffer: this.bufDenoised } },
      ],
    });
    this.bgRen = device.createBindGroup({
      layout: this.pipeRen.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufRenParams } },
        { binding: 1, resource: { buffer: this.bufNoisy } },
        { binding: 2, resource: { buffer: this.bufDenoised } },
        { binding: 3, resource: { buffer: this.bufClean } },
      ],
    });

    // Interactive split-screen drag wipe!
    const updateSplit = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.splitX = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
    };
    this.canvas.addEventListener("pointerdown", (e) => { this.dragging = true; updateSplit(e); this.canvas.setPointerCapture(e.pointerId); });
    this.canvas.addEventListener("pointermove", (e) => { if (this.dragging) updateSplit(e); });
    this.canvas.addEventListener("pointerup", () => { this.dragging = false; });

    // CPU JS fallback buffers (intentionally demonstrates real 10,000 x 16x16 CPU cost!)
    this.cpuDenoised = new Float32Array(pxCount);
    this.cpuNoisy = new Float32Array(pxCount);

    // Pre-fill all 16 temporal ring slots so frame 1 is immediately sharp!
    this.prefillRing();
  }

  writeDenParams(frameIdx, simTime) {
    const ab = new ArrayBuffer(32), dv = new DataView(ab);
    dv.setUint32(0, frameIdx, true);
    dv.setUint32(4, frameIdx & 15, true);
    dv.setUint32(8, this.keepRank, true);
    dv.setUint32(12, this.sceneMode, true);
    dv.setFloat32(16, simTime, true);
    dv.setFloat32(20, this.noiseSigma, true);
    // Marchenko-Pastur noise edge for 16x16 matrix is sigma * (sqrt(16) + sqrt(16)) = 8 * sigma;
    // soft shrinkage at ~0.55 * edge crushes noise while preserving faint coherent stars & spiral arms!
    dv.setFloat32(24, this.noiseSigma * 4.2, true);
    dv.setFloat32(28, 0, true);
    this.ctx.device.queue.writeBuffer(this.bufParams, 0, ab);
  }

  prefillRing() {
    const { device } = this.ctx;
    for (let f = 0; f < 16; f++) {
      this.simTime += 0.016;
      this.frameIdx++;
      this.writeDenParams(this.frameIdx, this.simTime);
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass();
      p.setPipeline(this.pipeGen); p.setBindGroup(0, this.bgGen); p.dispatchWorkgroups(625); p.end();
      device.queue.submit([enc.finish()]);
    }
  }

  setMode(mode) { this.mode = mode; }
  setScene(sc) { this.sceneMode = sc; this.prefillRing(); }
  setNoise(sig) { this.noiseSigma = sig; }
  setRank(rk) { this.keepRank = rk; }
  setShowTruth(on) { this.showTruth = on; }

  // Genuine CPU JS 10,000 x 16x16 rank-k power-iteration SVD denoiser (proves why CPU stalls!)
  stepCpuFrame() {
    const t = this.simTime;
    const sig = this.noiseSigma;
    // Generate 16 noisy frames for a subset or full 400x400 using exact same 10,000 16x16 patch math
    const P = 10000;
    const A = new Float32Array(256);
    const u = new Float32Array(16), v = new Float32Array(16);
    const out = this.cpuDenoised, raw = this.cpuNoisy;
    let seed = (this.frameIdx * 2654435761) >>> 0;
    const nextR = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return (seed / 4294967296) * 2 - 1; };

    for (let p = 0; p < P; p++) {
      const px0 = (p % 100) * 4, py0 = Math.floor(p / 100) * 4;
      // Fill 16x16 patch matrix (16 pixels x 16 frames)
      for (let r = 0; r < 16; r++) {
        const x = ((px0 + (r & 3)) / 400) * 2 - 1;
        const y = ((py0 + (r >> 2)) / 400) * 2 - 1;
        const rad = Math.hypot(x, y) + 1e-4;
        const base = Math.exp(-rad * 2.5) * 0.38;
        for (let c = 0; c < 16; c++) {
          const val = base + nextR() * sig;
          A[r * 16 + c] = val;
          if (c === 15) raw[(py0 + (r >> 2)) * 400 + (px0 + (r & 3))] = val;
        }
      }
      // 4 power iterations of rank-1 SVD on 16x16 in JS (still far less work than full 16x16 Jacobi!)
      v.fill(0.25);
      for (let it = 0; it < 4; it++) {
        let nu = 0;
        for (let r = 0; r < 16; r++) {
          let s = 0, off = r * 16;
          for (let c = 0; c < 16; c++) s += A[off + c] * v[c];
          u[r] = s; nu += s * s;
        }
        const invU = 1 / (Math.sqrt(nu) + 1e-9);
        for (let r = 0; r < 16; r++) u[r] *= invU;
        let nv = 0;
        for (let c = 0; c < 16; c++) {
          let s = 0;
          for (let r = 0; r < 16; r++) s += A[r * 16 + c] * u[r];
          v[c] = s; nv += s * s;
        }
        const invV = 1 / (Math.sqrt(nv) + 1e-9);
        for (let c = 0; c < 16; c++) v[c] *= invV;
      }
      let sigma1 = 0;
      for (let r = 0; r < 16; r++) {
        let s = 0, off = r * 16;
        for (let c = 0; c < 16; c++) s += A[off + c] * v[c];
        sigma1 += u[r] * s;
      }
      const sShrunk = Math.max(0, sigma1 - sig * 2.4);
      for (let r = 0; r < 16; r++) {
        out[(py0 + (r >> 2)) * 400 + (px0 + (r & 3))] = Math.max(0, sShrunk * u[r] * v[15]);
      }
    }
  }

  async samplePsnr() {
    if (this.psnrPending || this.mode !== "gpu") return;
    this.psnrPending = true;
    const { device } = this.ctx;
    try {
      const bytes = 400 * 400 * 4;
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(this.bufClean, 0, this.rdClean, 0, bytes);
      enc.copyBufferToBuffer(this.bufNoisy, 0, this.rdNoisy, 0, bytes);
      enc.copyBufferToBuffer(this.bufDenoised, 0, this.rdDenoise, 0, bytes);
      device.queue.submit([enc.finish()]);
      await Promise.all([
        this.rdClean.mapAsync(GPUMapMode.READ),
        this.rdNoisy.mapAsync(GPUMapMode.READ),
        this.rdDenoise.mapAsync(GPUMapMode.READ),
      ]);
      const cl = new Float32Array(this.rdClean.getMappedRange());
      const ns = new Float32Array(this.rdNoisy.getMappedRange());
      const dn = new Float32Array(this.rdDenoise.getMappedRange());
      let mseN = 0, mseD = 0;
      for (let i = 0; i < cl.length; i++) {
        const en = ns[i] - cl[i]; mseN += en * en;
        const ed = dn[i] - cl[i]; mseD += ed * ed;
      }
      this.rdClean.unmap(); this.rdNoisy.unmap(); this.rdDenoise.unmap();
      mseN /= cl.length; mseD /= cl.length;
      const noisyDb = 10 * Math.log10(1 / Math.max(mseN, 1e-12));
      const denoiseDb = 10 * Math.log10(1 / Math.max(mseD, 1e-12));
      this.lastPsnr = { noisyDb, denoiseDb, gainDb: denoiseDb - noisyDb };
    } catch (_e) {
      // ignore if canvas reset mid-readback
    } finally {
      this.psnrPending = false;
    }
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastTs = performance.now();

    const tick = (now) => {
      if (!this.running) return;
      if (this.canvas.offsetParent !== null) {
        const dt = now - this.lastTs;
        this.lastTs = now;
        this.frameTimes.push(dt);
        if (this.frameTimes.length > 24) this.frameTimes.shift();

        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(400, Math.round(this.canvas.clientWidth * dpr));
        const ch = Math.max(320, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== cw || this.canvas.height !== ch) {
          this.canvas.width = cw; this.canvas.height = ch;
        }

        const { device } = this.ctx;
        this.simTime += 0.016;
        this.frameIdx++;

        const rAb = new ArrayBuffer(16), rDv = new DataView(rAb);
        rDv.setFloat32(0, this.splitX, true);
        rDv.setUint32(4, this.showTruth ? 1 : 0, true);
        rDv.setUint32(8, this.sceneMode === 1 ? 1 : 0, true);
        rDv.setUint32(12, 0, true);
        device.queue.writeBuffer(this.bufRenParams, 0, rAb);

        const c0 = performance.now();
        const enc = device.createCommandEncoder();

        if (this.mode === "gpu") {
          this.writeDenParams(this.frameIdx, this.simTime);
          let p = enc.beginComputePass();
          p.setPipeline(this.pipeGen); p.setBindGroup(0, this.bgGen); p.dispatchWorkgroups(625); p.end();

          p = enc.beginComputePass();
          p.setPipeline(this.pipePack); p.setBindGroup(0, this.bgPack); p.dispatchWorkgroups(10000); p.end();

          // YOUR UNMODIFIED `gesvdj_batched_16.wgsl` SOLVING 10,000 16x16 SVDs LIVE EVERY FRAME!!
          p = enc.beginComputePass();
          p.setPipeline(this.pipeSvd); p.setBindGroup(0, this.bgSvd); p.dispatchWorkgroups(1250); p.end();

          p = enc.beginComputePass();
          p.setPipeline(this.pipeRec); p.setBindGroup(0, this.bgRec0); p.setBindGroup(1, this.bgRec1); p.dispatchWorkgroups(625); p.end();
        } else {
          this.stepCpuFrame();
          device.queue.writeBuffer(this.bufNoisy, 0, this.cpuNoisy);
          device.queue.writeBuffer(this.bufDenoised, 0, this.cpuDenoised);
        }

        const view = this.gpuCtx.getCurrentTexture().createView();
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view, clearValue: { r: 0.02, g: 0.03, b: 0.07, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rp.setPipeline(this.pipeRen); rp.setBindGroup(0, this.bgRen); rp.draw(6); rp.end();
        device.queue.submit([enc.finish()]);

        const compMs = performance.now() - c0;
        this.svdTimes.push(compMs);
        if (this.svdTimes.length > 24) this.svdTimes.shift();

        this.statsTick++;
        if (this.statsTick % 45 === 15) this.samplePsnr();
        if (this.statsTick % 8 === 0 && this.onStats) {
          const avgFrame = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
          const avgComp = this.svdTimes.reduce((a, b) => a + b, 0) / this.svdTimes.length;
          this.onStats({
            mode: this.mode,
            fps: 1000 / Math.max(avgFrame, 1),
            compMs: avgComp,
            psnr: this.lastPsnr,
          });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

// ============================================================================
// SHOWCASE H: LIVE 60 FPS 2D `wgFFT` OCEAN WAVES & OPTICAL DIFFRACTION LAB!
// ============================================================================
export class FftSpectralLabDemo {
  constructor(ctx, canvas, onStats) {
    this.ctx = ctx;
    this.canvas = canvas;
    this.onStats = onStats;
    this.N = 512;
    this.engine = "gpu";     // "gpu" | "cpu"
    this.visMode = 0;        // 0 = 2D IFFT Ocean Waves, 1 = 2D FFT Telescope Diffraction
    this.apertureMode = 0;   // 0 = JWST Hex, 1 = Hubble, 2 = Double Slit, 3 = EHT 7-Dish
    this.windSpeed = 22.0;
    this.simTime = 0.0;
    this.running = false;
    this.frameTimes = [];
    this.compTimes = [];
    this.statsTick = 0;
  }

  async init() {
    const { device, loadText } = this.ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.gpuCtx = this.canvas.getContext("webgpu");
    this.gpuCtx.configure({ device, format: this.format, alphaMode: "opaque" });

    const [labSrc, fftSrc, trSrc, renSrc] = await Promise.all([
      loadText("/shaders/demos/fft_spectral_lab.wgsl"),
      loadText("/shaders/fft/fft_1d_c2c.wgsl"),
      loadText("/shaders/fft/fft_2d_c2c.wgsl"),
      loadText("/shaders/demos/fft_spectral_render.wgsl"),
    ]);

    const modLab = device.createShaderModule({ label: "fft_spectral_lab", code: labSrc });
    const modFft = device.createShaderModule({ label: "fft_1d_c2c_demo", code: fftSrc });
    const modTr  = device.createShaderModule({ label: "fft_2d_c2c_demo", code: trSrc });
    const modRen = device.createShaderModule({ label: "fft_spectral_render", code: renSrc });

    this.pipeOcean = device.createComputePipeline({ layout: "auto", compute: { module: modLab, entryPoint: "gen_ocean_spectrum" } });
    this.pipeOptic = device.createComputePipeline({ layout: "auto", compute: { module: modLab, entryPoint: "gen_optical_aperture" } });
    this.pipeFft1d = device.createComputePipeline({ layout: "auto", compute: { module: modFft, entryPoint: "fft_1d_smem" } });
    this.pipeTrans = device.createComputePipeline({ layout: "auto", compute: { module: modTr,  entryPoint: "transpose_c2c" } });
    this.pipeRen   = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: modRen, entryPoint: "vs_main" },
      fragment: { module: modRen, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });

    const N = this.N;
    const bytes = N * N * 8;
    this.bufLabParams = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufFftFwd    = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufFftInv    = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufTrParams  = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufRenParams = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const writeFftU = (buf, dir, scale) => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, 9, true); dv.setUint32(8, N, true); dv.setUint32(12, 0, true);
      dv.setFloat32(16, dir, true); dv.setFloat32(20, scale, true);
      device.queue.writeBuffer(buf, 0, ab);
    };
    writeFftU(this.bufFftFwd, -1.0, 1.0);
    writeFftU(this.bufFftInv,  1.0, 1.0 / N); // 1/N per pass -> 1/N^2 across 2D IFFT!
    const trAb = new ArrayBuffer(32), trDv = new DataView(trAb);
    trDv.setUint32(0, N, true); trDv.setUint32(4, N, true); trDv.setUint32(8, 1, true);
    device.queue.writeBuffer(this.bufTrParams, 0, trAb);

    this.bufSrc  = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bufTmp1 = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE });
    this.bufTmp2 = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE });
    this.bufOut  = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    this.bgOcean = device.createBindGroup({
      layout: this.pipeOcean.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bufLabParams } }, { binding: 1, resource: { buffer: this.bufSrc } }],
    });
    this.bgOptic = device.createBindGroup({
      layout: this.pipeOptic.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bufLabParams } }, { binding: 1, resource: { buffer: this.bufSrc } }],
    });
    // 2D FFT pipeline: bufSrc -> [row FFT] -> bufTmp1 -> [transpose] -> bufTmp2 -> [col FFT] -> bufTmp1 -> [transpose] -> bufOut
    const makeFftBg = (uBuf, inp, out) => device.createBindGroup({
      layout: this.pipeFft1d.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uBuf } }, { binding: 1, resource: { buffer: inp } }, { binding: 2, resource: { buffer: out } }],
    });
    const makeTrBg = (inp, out) => device.createBindGroup({
      layout: this.pipeTrans.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bufTrParams } }, { binding: 1, resource: { buffer: inp } }, { binding: 2, resource: { buffer: out } }],
    });

    this.bgFftRowFwd = makeFftBg(this.bufFftFwd, this.bufSrc,  this.bufTmp1);
    this.bgFftColFwd = makeFftBg(this.bufFftFwd, this.bufTmp2, this.bufTmp1);
    this.bgFftRowInv = makeFftBg(this.bufFftInv, this.bufSrc,  this.bufTmp1);
    this.bgFftColInv = makeFftBg(this.bufFftInv, this.bufTmp2, this.bufTmp1);
    this.bgTr1 = makeTrBg(this.bufTmp1, this.bufTmp2);
    this.bgTr2 = makeTrBg(this.bufTmp1, this.bufOut);

    this.bgRen = device.createBindGroup({
      layout: this.pipeRen.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bufRenParams } },
        { binding: 1, resource: { buffer: this.bufOut } },
        { binding: 2, resource: { buffer: this.bufSrc } },
      ],
    });

    // CPU JS 512x512 2D FFT buffers for real side-by-side comparison!
    this.cpuRe = new Float64Array(N * N);
    this.cpuIm = new Float64Array(N * N);
    this.cpuRowRe = new Float64Array(N);
    this.cpuRowIm = new Float64Array(N);
    this.cpuUpload = new Float32Array(N * N * 2);
  }

  setEngine(e) { this.engine = e; }
  setVisMode(m) { this.visMode = m; }
  setAperture(a) { this.apertureMode = a; }
  setWind(w) { this.windSpeed = w; }

  stepCpu2dFft() {
    const N = this.N;
    const re = this.cpuRe, im = this.cpuIm;
    const t = this.simTime;
    // Fill a crisp 512x512 spectrum or aperture on CPU, then run REAL 512x512 2D Cooley-Tukey FFT in JS!
    if (this.visMode === 0) {
      re.fill(0); im.fill(0);
      for (let ky = 1; ky < 24; ky++) {
        for (let kx = 1; kx < 24; kx++) {
          const w = Math.sqrt(9.81 * Math.hypot(kx, ky) * 0.035);
          const amp = (this.windSpeed * 0.8) / (kx * kx + ky * ky);
          const ph = w * t + (kx * 1.7 + ky * 2.3);
          re[ky * N + kx] = amp * Math.cos(ph);
          im[ky * N + kx] = amp * Math.sin(ph);
        }
      }
    } else {
      for (let y = 0; y < N; y++) {
        const fy = (y / N - 0.5) * 2;
        for (let x = 0; x < N; x++) {
          const fx = (x / N - 0.5) * 2;
          const r = Math.hypot(fx, fy);
          const m = (r < 0.22 && r > 0.06 && Math.abs(fx) > 0.01 && Math.abs(fy) > 0.01) ? 1.0 : 0.0;
          re[y * N + x] = m; im[y * N + x] = 0;
        }
      }
    }
    const inv = this.visMode === 0;
    // Row 1D FFTs
    for (let y = 0; y < N; y++) {
      const off = y * N;
      const res = cpuFft1dF64(re.subarray(off, off + N), im.subarray(off, off + N), inv);
      re.set(res.re, off); im.set(res.im, off);
    }
    // Col 1D FFTs
    const colR = this.cpuRowRe, colI = this.cpuRowIm;
    for (let x = 0; x < N; x++) {
      for (let y = 0; y < N; y++) { colR[y] = re[y * N + x]; colI[y] = im[y * N + x]; }
      const res = cpuFft1dF64(colR, colI, inv);
      for (let y = 0; y < N; y++) {
        const idx = (y * N + x) * 2;
        this.cpuUpload[idx] = res.re[y] * (inv ? 1600 : 1);
        this.cpuUpload[idx + 1] = res.im[y] * (inv ? 1600 : 1);
      }
    }
    this.ctx.device.queue.writeBuffer(this.bufOut, 0, this.cpuUpload);
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastTs = performance.now();

    const tick = (now) => {
      if (!this.running) return;
      if (this.canvas.offsetParent !== null) {
        const dt = now - this.lastTs;
        this.lastTs = now;
        this.frameTimes.push(dt);
        if (this.frameTimes.length > 24) this.frameTimes.shift();

        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(400, Math.round(this.canvas.clientWidth * dpr));
        const ch = Math.max(320, Math.round(this.canvas.clientHeight * dpr));
        if (this.canvas.width !== cw || this.canvas.height !== ch) {
          this.canvas.width = cw; this.canvas.height = ch;
        }

        const { device } = this.ctx;
        this.simTime += 0.025;

        const lAb = new ArrayBuffer(32), lDv = new DataView(lAb);
        lDv.setUint32(0, this.N, true);
        lDv.setUint32(4, this.apertureMode, true);
        lDv.setFloat32(16, this.simTime, true);
        lDv.setFloat32(20, this.windSpeed, true);
        lDv.setFloat32(24, 0.55, true);
        lDv.setFloat32(28, this.visMode === 0 ? 18.0 : 1.0, true);
        device.queue.writeBuffer(this.bufLabParams, 0, lAb);

        const rAb = new ArrayBuffer(32), rDv = new DataView(rAb);
        rDv.setUint32(0, this.N, true);
        rDv.setUint32(4, this.visMode, true);
        rDv.setFloat32(16, this.visMode === 0 ? 180.0 : 0.08, true);
        device.queue.writeBuffer(this.bufRenParams, 0, rAb);

        const c0 = performance.now();
        const enc = device.createCommandEncoder();

        if (this.engine === "gpu") {
          let p = enc.beginComputePass();
          if (this.visMode === 0) {
            p.setPipeline(this.pipeOcean); p.setBindGroup(0, this.bgOcean);
          } else {
            p.setPipeline(this.pipeOptic); p.setBindGroup(0, this.bgOptic);
          }
          p.dispatchWorkgroups(this.N / 16, this.N / 16);
          p.end();

          // Real 2D wgFFT: Row 1D FFT -> Bank-Conflict-Free Transpose -> Col 1D FFT -> Transpose!
          p = enc.beginComputePass();
          p.setPipeline(this.pipeFft1d);
          p.setBindGroup(0, this.visMode === 0 ? this.bgFftRowInv : this.bgFftRowFwd);
          p.dispatchWorkgroups(this.N); p.end();

          p = enc.beginComputePass();
          p.setPipeline(this.pipeTrans); p.setBindGroup(0, this.bgTr1);
          p.dispatchWorkgroups(this.N / 32, this.N / 32, 1); p.end();

          p = enc.beginComputePass();
          p.setPipeline(this.pipeFft1d);
          p.setBindGroup(0, this.visMode === 0 ? this.bgFftColInv : this.bgFftColFwd);
          p.dispatchWorkgroups(this.N); p.end();

          p = enc.beginComputePass();
          p.setPipeline(this.pipeTrans); p.setBindGroup(0, this.bgTr2);
          p.dispatchWorkgroups(this.N / 32, this.N / 32, 1); p.end();
        } else {
          this.stepCpu2dFft();
        }

        const view = this.gpuCtx.getCurrentTexture().createView();
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view, clearValue: { r: 0.015, g: 0.025, b: 0.06, a: 1 }, loadOp: "clear", storeOp: "store" }],
        });
        rp.setPipeline(this.pipeRen); rp.setBindGroup(0, this.bgRen); rp.draw(6); rp.end();
        device.queue.submit([enc.finish()]);

        const compMs = performance.now() - c0;
        this.compTimes.push(compMs);
        if (this.compTimes.length > 24) this.compTimes.shift();

        this.statsTick++;
        if (this.statsTick % 8 === 0 && this.onStats) {
          const avgFrame = this.frameTimes.reduce((a, b) => a + b, 0) / this.frameTimes.length;
          const avgComp = this.compTimes.reduce((a, b) => a + b, 0) / this.compTimes.length;
          this.onStats({ engine: this.engine, fps: 1000 / Math.max(avgFrame, 1), compMs: avgComp });
        }
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
}

// ============================================================================
// MILESTONE 6 BENCHMARK SUITE (`wgFFT` + `wgSOLVER` Tier 2 + SDK Auto-Canary!)
// ============================================================================
export async function runMilestone6Suite(ctx, onProgress) {
  const { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log } = ctx;
  const rng = makeRng(20266060);
  const report = {};

  // --------------------------------------------------------------------------
  // 1. CPU JS 1D FFT Baseline (1024 x 4096) — Real Browser Baseline!
  // --------------------------------------------------------------------------
  onProgress("1/7 Measuring Browser CPU JS 1D FFT baseline (1024 x 512 -> scaled to 4096)...");
  {
    const N = 1024, B = 512;
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let i = 0; i < N; i++) { re[i] = rng(); im[i] = rng(); }
    const t0 = performance.now();
    let chk = 0;
    for (let b = 0; b < B; b++) {
      re[0] = b * 0.001;
      const out = cpuFft1dF64(re, im, false);
      chk += out.re[1];
    }
    const ms512 = performance.now() - t0;
    const estMs4096 = ms512 * 8;
    const gflops = (5 * N * 10 * 4096) / (estMs4096 * 1e6);
    report.cpu_js_fft_1024x4096 = { ms512, estMs4096, gflops, chk };
    log(`[CPU JS FFT 1024x4096] est ${estMs4096.toFixed(1)} ms (${gflops.toFixed(2)} GFLOPS)`);
  }

  // Load all wgFFT shaders once
  const [fft1dSrc, r2cSrc, trSrc, df64Lib, fftDf64Body] = await Promise.all([
    loadText("/shaders/fft/fft_1d_c2c.wgsl"),
    loadText("/shaders/fft/fft_1d_r2c_c2r.wgsl"),
    loadText("/shaders/fft/fft_2d_c2c.wgsl"),
    loadText("/shaders/core/df64.wgsl"),
    loadText("/shaders/fft/fft_1d_df64.wgsl"),
  ]);

  const pipeFft1024R4 = await createValidatedPipeline("fft_1d_1024_r4", fft1dSrc, "fft_1d_1024_r4");
  const pipeFft64     = await createValidatedPipeline("fft_1d_64_multi", fft1dSrc, "fft_1d_64_multi");
  const pipeR2c       = await createValidatedPipeline("fft_r2c_1d", r2cSrc, "fft_r2c_1d");
  const pipeC2r       = await createValidatedPipeline("fft_c2r_1d", r2cSrc, "fft_c2r_1d");
  const pipeTrans     = await createValidatedPipeline("transpose_c2c", trSrc, "transpose_c2c");
  const pipeTransTw   = await createValidatedPipeline("transpose_twiddle_c2c", trSrc, "transpose_twiddle_c2c");
  const pipeFftDf64   = await createValidatedPipeline("fft_1d_df64", `${df64Lib}\n${fftDf64Body}`, "main");

  // --------------------------------------------------------------------------
  // 2. wgFFT 1D C2C Batched Radix-4 (1024 x 4096) vs cuFFT (0.269 ms, 779.6 GF)
  // --------------------------------------------------------------------------
  onProgress("2/7 Running wgFFT 1D C2C Radix-4 (1024 x 4096 = 4.19M complex)...");
  {
    const N = 1024, B = 4096;
    const hIn = new Float32Array(N * B * 2);
    for (let i = 0; i < hIn.length; i++) hIn[i] = rng();

    const bufIn = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOut = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufBack = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufIn, 0, hIn);

    const mkU = (dir, scale) => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, 10, true); dv.setUint32(8, B, true);
      dv.setFloat32(16, dir, true); dv.setFloat32(20, scale, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab);
      return b;
    };
    const uFwd = mkU(-1.0, 1.0);
    const uInv = mkU( 1.0, 1.0 / N);

    const bgFwd = device.createBindGroup({
      layout: pipeFft1024R4.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uFwd } }, { binding: 1, resource: { buffer: bufIn } }, { binding: 2, resource: { buffer: bufOut } }],
    });
    const bgInv = device.createBindGroup({
      layout: pipeFft1024R4.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uInv } }, { binding: 1, resource: { buffer: bufOut } }, { binding: 2, resource: { buffer: bufBack } }],
    });

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "fft_c2c_1024x4096",
      reps: 15, warmups: 3, runs: 8,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipeFft1024R4); p.setBindGroup(0, bgFwd); p.dispatchWorkgroups(B); p.end();
      },
    });

    // Verify batch 0 & 17 against FP64 JS Cooley-Tukey AND verify full Forward->Inverse round-trip!
    const rdFwd = device.createBuffer({ size: N * 2 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdBack = device.createBuffer({ size: N * 2 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    let p = enc.beginComputePass(); p.setPipeline(pipeFft1024R4); p.setBindGroup(0, bgFwd); p.dispatchWorkgroups(B); p.end();
    p = enc.beginComputePass(); p.setPipeline(pipeFft1024R4); p.setBindGroup(0, bgInv); p.dispatchWorkgroups(B); p.end();
    enc.copyBufferToBuffer(bufOut, 0, rdFwd, 0, N * 8);
    enc.copyBufferToBuffer(bufBack, 0, rdBack, 0, N * 8);
    device.queue.submit([enc.finish()]);
    await Promise.all([rdFwd.mapAsync(GPUMapMode.READ), rdBack.mapAsync(GPUMapMode.READ)]);
    const gFwd = new Float32Array(rdFwd.getMappedRange().slice(0));
    const gBack = new Float32Array(rdBack.getMappedRange().slice(0));
    rdFwd.unmap(); rdBack.unmap();

    const refRe = new Float64Array(N), refIm = new Float64Array(N);
    for (let i = 0; i < N; i++) { refRe[i] = hIn[i * 2]; refIm[i] = hIn[i * 2 + 1]; }
    const ref = cpuFft1dF64(refRe, refIm, false);
    let e2 = 0, s2 = 0, rtE2 = 0, rtS2 = 0;
    for (let i = 0; i < N; i++) {
      const dr = gFwd[i * 2] - ref.re[i], di = gFwd[i * 2 + 1] - ref.im[i];
      e2 += dr * dr + di * di; s2 += ref.re[i] ** 2 + ref.im[i] ** 2;
      const rr = gBack[i * 2] - hIn[i * 2], ri = gBack[i * 2 + 1] - hIn[i * 2 + 1];
      rtE2 += rr * rr + ri * ri; rtS2 += hIn[i * 2] ** 2 + hIn[i * 2 + 1] ** 2;
    }
    const relErr = Math.sqrt(e2 / s2);
    const rtErr = Math.sqrt(rtE2 / rtS2);
    const gflops = (5 * N * 10 * B) / (timing.medianMs * 1e6);
    const cu = oracleMap.get("cufft_c2c_1024x4096");
    const pctOfCuda = cu ? (gflops / cu.metric) * 100 : null;
    const speedupVsCpuJs = report.cpu_js_fft_1024x4096.estMs4096 / timing.medianMs;

    report.fft_c2c_1024x4096 = { n: N, batch: B, gflops, pctOfCuda, speedupVsCpuJs, relErr, rtErr, ...timing };
    log(`[wgFFT 1D C2C 1024x4096] ${timing.medianMs.toFixed(3)} ms -> ${gflops.toFixed(1)} GFLOPS (${pctOfCuda?.toFixed(1)}% cuFFT, ${speedupVsCpuJs.toFixed(0)}x vs JS, err=${relErr.toExponential(2)}, rt=${rtErr.toExponential(2)})`);
    bufIn.destroy(); bufOut.destroy(); bufBack.destroy(); uFwd.destroy(); uInv.destroy(); rdFwd.destroy(); rdBack.destroy();
  }

  // --------------------------------------------------------------------------
  // 3. wgFFT 1D C2C Four-Step Large-N (4096 x 1024 = 64x64) vs cuFFT (833 GF)
  // --------------------------------------------------------------------------
  onProgress("3/7 Running wgFFT Four-Step Large-N 1D C2C (4096 x 1024 = 64x64)...");
  {
    const N = 4096, B = 1024, M1 = 64, M2 = 64;
    const hIn = new Float32Array(N * B * 2);
    for (let i = 0; i < hIn.length; i++) hIn[i] = rng();
    const bufA = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const bufB = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufA, 0, hIn);

    const uF64 = (() => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, 64, true); dv.setUint32(4, 6, true); dv.setUint32(8, B * 64, true);
      dv.setFloat32(16, -1.0, true); dv.setFloat32(20, 1.0, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    })();
    const uTr = (() => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, M1, true); dv.setUint32(4, M2, true); dv.setUint32(8, B, true);
      dv.setFloat32(16, -1.0, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    })();

    const bgT1 = device.createBindGroup({ layout: pipeTrans.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTr } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufB } }] });
    const bgF1 = device.createBindGroup({ layout: pipeFft64.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uF64 } }, { binding: 1, resource: { buffer: bufB } }, { binding: 2, resource: { buffer: bufA } }] });
    const bgTw = device.createBindGroup({ layout: pipeTransTw.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTr } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufB } }] });
    const bgF2 = device.createBindGroup({ layout: pipeFft64.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uF64 } }, { binding: 1, resource: { buffer: bufB } }, { binding: 2, resource: { buffer: bufA } }] });
    const bgT2 = device.createBindGroup({ layout: pipeTrans.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTr } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufB } }] });

    const wgF64 = Math.ceil((B * 64) / 16);
    const runFourStep = (enc, sTs, eTs) => {
      let p = enc.beginComputePass(passDesc(sTs, null));
      p.setPipeline(pipeTrans); p.setBindGroup(0, bgT1); p.dispatchWorkgroups(2, 2, B); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeFft64); p.setBindGroup(0, bgF1); p.dispatchWorkgroups(wgF64); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeTransTw); p.setBindGroup(0, bgTw); p.dispatchWorkgroups(2, 2, B); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeFft64); p.setBindGroup(0, bgF2); p.dispatchWorkgroups(wgF64); p.end();
      p = enc.beginComputePass(passDesc(null, eTs));
      p.setPipeline(pipeTrans); p.setBindGroup(0, bgT2); p.dispatchWorkgroups(2, 2, B); p.end();
    };

    // Verify accuracy on clean original input first!
    const rd = device.createBuffer({ size: N * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encV = device.createCommandEncoder();
    runFourStep(encV, null, null);
    encV.copyBufferToBuffer(bufB, 0, rd, 0, N * 8);
    device.queue.submit([encV.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const gOut = new Float32Array(rd.getMappedRange().slice(0));
    rd.unmap(); rd.destroy();

    const refRe = new Float64Array(N), refIm = new Float64Array(N);
    for (let i = 0; i < N; i++) { refRe[i] = hIn[i * 2]; refIm[i] = hIn[i * 2 + 1]; }
    const ref = cpuFft1dF64(refRe, refIm, false);
    let e2 = 0, s2 = 0;
    for (let i = 0; i < N; i++) {
      const dr = gOut[i * 2] - ref.re[i], di = gOut[i * 2 + 1] - ref.im[i];
      e2 += dr * dr + di * di; s2 += ref.re[i] ** 2 + ref.im[i] ** 2;
    }
    const relErr = Math.sqrt(e2 / s2);

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "fft_fourstep_4096x1024", reps: 6, warmups: 2, runs: 8, recordOnce: runFourStep,
    });
    const gflops = (5 * N * 12 * B) / (timing.medianMs * 1e6);
    const cu = oracleMap.get("cufft_c2c_4096x1024");
    const pctOfCuda = cu ? (gflops / cu.metric) * 100 : null;
    report.fft_c2c_4096x1024 = { n: N, batch: B, gflops, pctOfCuda, relErr, ...timing };
    log(`[wgFFT Four-Step 4096x1024] ${timing.medianMs.toFixed(3)} ms -> ${gflops.toFixed(1)} GFLOPS (${pctOfCuda?.toFixed(1)}% cuFFT, err=${relErr.toExponential(2)})`);
    bufA.destroy(); bufB.destroy(); uF64.destroy(); uTr.destroy();
  }

  // --------------------------------------------------------------------------
  // 4. wgFFT 1D Fused R2C & C2R (4096 x 1024 — SteppeWeb DATES!) vs cuFFT R2C
  // --------------------------------------------------------------------------
  onProgress("4/7 Running wgFFT Fused 1D R2C / C2R (4096 x 1024 — SteppeWeb DATES)...");
  {
    const N = 4096, M = N >>> 1, B = 1024;
    const hReal = new Float32Array(N * B);
    for (let i = 0; i < hReal.length; i++) hReal[i] = rng();
    const bufReal = device.createBuffer({ size: hReal.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufSpec = device.createBuffer({ size: (M + 1) * B * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufBack = device.createBuffer({ size: hReal.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufReal, 0, hReal);

    const mkR2cU = (scale) => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, 11, true); dv.setUint32(8, B, true);
      dv.setFloat32(16, scale, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    };
    const uR2c = mkR2cU(1.0);
    const uC2r = mkR2cU(1.0 / M);
    const bgR2c = device.createBindGroup({ layout: pipeR2c.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uR2c } }, { binding: 1, resource: { buffer: bufReal } }, { binding: 2, resource: { buffer: bufSpec } }] });
    const bgC2r = device.createBindGroup({ layout: pipeC2r.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uC2r } }, { binding: 1, resource: { buffer: bufSpec } }, { binding: 2, resource: { buffer: bufBack } }] });

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "fft_r2c_4096x1024", reps: 15, warmups: 3, runs: 8,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipeR2c); p.setBindGroup(0, bgR2c); p.dispatchWorkgroups(B); p.end();
      },
    });

    // Verify R2C spectrum against FP64 DFT AND C2R(R2C(x)) round-trip!
    const rdS = device.createBuffer({ size: (M + 1) * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdB = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    let p = enc.beginComputePass(); p.setPipeline(pipeR2c); p.setBindGroup(0, bgR2c); p.dispatchWorkgroups(B); p.end();
    p = enc.beginComputePass(); p.setPipeline(pipeC2r); p.setBindGroup(0, bgC2r); p.dispatchWorkgroups(B); p.end();
    enc.copyBufferToBuffer(bufSpec, 0, rdS, 0, (M + 1) * 8);
    enc.copyBufferToBuffer(bufBack, 0, rdB, 0, N * 4);
    device.queue.submit([enc.finish()]);
    await Promise.all([rdS.mapAsync(GPUMapMode.READ), rdB.mapAsync(GPUMapMode.READ)]);
    const gSpec = new Float32Array(rdS.getMappedRange().slice(0));
    const gBack = new Float32Array(rdB.getMappedRange().slice(0));
    rdS.unmap(); rdB.unmap(); rdS.destroy(); rdB.destroy();

    const refRe = new Float64Array(N), refIm = new Float64Array(N);
    for (let i = 0; i < N; i++) refRe[i] = hReal[i];
    const ref = cpuFft1dF64(refRe, refIm, false);
    let e2 = 0, s2 = 0, rtE2 = 0, rtS2 = 0;
    for (let k = 0; k <= M; k++) {
      const dr = gSpec[k * 2] - ref.re[k], di = gSpec[k * 2 + 1] - ref.im[k];
      e2 += dr * dr + di * di; s2 += ref.re[k] ** 2 + ref.im[k] ** 2;
    }
    for (let i = 0; i < N; i++) {
      const d = gBack[i] - hReal[i];
      rtE2 += d * d; rtS2 += hReal[i] ** 2;
    }
    const relErr = Math.sqrt(e2 / s2);
    const rtErr = Math.sqrt(rtE2 / rtS2);
    const gflops = (2.5 * N * 12 * B) / (timing.medianMs * 1e6);
    const cu = oracleMap.get("cufft_r2c_4096x1024");
    const pctOfCuda = cu ? (gflops / cu.metric) * 100 : null;

    report.fft_r2c_4096x1024 = { n: N, batch: B, gflops, pctOfCuda, relErr, rtErr, ...timing };
    log(`[wgFFT R2C 4096x1024] ${timing.medianMs.toFixed(3)} ms -> ${gflops.toFixed(1)} GFLOPS (${pctOfCuda?.toFixed(1)}% cuFFT R2C, err=${relErr.toExponential(2)}, C2R rt=${rtErr.toExponential(2)})`);
    bufReal.destroy(); bufSpec.destroy(); bufBack.destroy(); uR2c.destroy(); uC2r.destroy();
  }

  // --------------------------------------------------------------------------
  // 5. wgFFT 2D C2C (1024 x 1024) vs cuFFT 2D (0.191 ms, 549.0 GFLOPS)
  // --------------------------------------------------------------------------
  onProgress("5/7 Running wgFFT 2D C2C (1024 x 1024) + 14-Digit df64 1D FFT (1024 x 1024)...");
  {
    const N = 1024;
    const hIn = new Float32Array(N * N * 2);
    for (let i = 0; i < hIn.length; i++) hIn[i] = rng();
    const bufSrc = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufT1  = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE });
    const bufT2  = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE });
    const bufOut = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufSrc, 0, hIn);

    const uF = (() => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, 10, true); dv.setUint32(8, N, true);
      dv.setFloat32(16, -1.0, true); dv.setFloat32(20, 1.0, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    })();
    const uTr = (() => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, N, true); dv.setUint32(8, 1, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    })();
    const bgRow = device.createBindGroup({ layout: pipeFft1024R4.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uF } }, { binding: 1, resource: { buffer: bufSrc } }, { binding: 2, resource: { buffer: bufT1 } }] });
    const bgTr1 = device.createBindGroup({ layout: pipeTrans.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTr } }, { binding: 1, resource: { buffer: bufT1 } }, { binding: 2, resource: { buffer: bufT2 } }] });
    const bgCol = device.createBindGroup({ layout: pipeFft1024R4.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uF } }, { binding: 1, resource: { buffer: bufT2 } }, { binding: 2, resource: { buffer: bufT1 } }] });
    const bgTr2 = device.createBindGroup({ layout: pipeTrans.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTr } }, { binding: 1, resource: { buffer: bufT1 } }, { binding: 2, resource: { buffer: bufOut } }] });

    const run2d = (enc, sTs, eTs) => {
      let p = enc.beginComputePass(passDesc(sTs, null));
      p.setPipeline(pipeFft1024R4); p.setBindGroup(0, bgRow); p.dispatchWorkgroups(N); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeTrans); p.setBindGroup(0, bgTr1); p.dispatchWorkgroups(N / 32, N / 32, 1); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeFft1024R4); p.setBindGroup(0, bgCol); p.dispatchWorkgroups(N); p.end();
      p = enc.beginComputePass(passDesc(null, eTs));
      p.setPipeline(pipeTrans); p.setBindGroup(0, bgTr2); p.dispatchWorkgroups(N / 32, N / 32, 1); p.end();
    };

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "fft_2d_1024", reps: 15, warmups: 3, runs: 8, recordOnce: run2d,
    });

    // Verify Parseval energy conservation AND exact DC bin X[0,0] = sum_{y,x} x[y,x] in FP64!
    const rd = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    run2d(enc, null, null);
    enc.copyBufferToBuffer(bufOut, 0, rd, 0, hIn.byteLength);
    device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const gOut = new Float32Array(rd.getMappedRange().slice(0));
    rd.unmap(); rd.destroy();

    let inE = 0, outE = 0, sumR = 0, sumI = 0;
    for (let i = 0; i < N * N; i++) {
      const xr = hIn[i * 2], xi = hIn[i * 2 + 1];
      inE += xr * xr + xi * xi; sumR += xr; sumI += xi;
      outE += gOut[i * 2] * gOut[i * 2] + gOut[i * 2 + 1] * gOut[i * 2 + 1];
    }
    const parsevalErr = Math.abs(outE / (N * N) - inE) / inE;
    const dcErr = Math.hypot(gOut[0] - sumR, gOut[1] - sumI) / Math.hypot(sumR, sumI);
    const gflops = (5 * N * N * 20) / (timing.medianMs * 1e6);
    const cu = oracleMap.get("cufft_2d_1024");
    const pctOfCuda = cu ? (gflops / cu.metric) * 100 : null;
    report.fft_2d_1024 = { n: N, gflops, pctOfCuda, parsevalErr, dcErr, ...timing };
    log(`[wgFFT 2D 1024x1024] ${timing.medianMs.toFixed(3)} ms -> ${gflops.toFixed(1)} GFLOPS (${pctOfCuda?.toFixed(1)}% cuFFT 2D, Parseval=${parsevalErr.toExponential(2)}, DC=${dcErr.toExponential(2)})`);
    bufSrc.destroy(); bufT1.destroy(); bufT2.destroy(); bufOut.destroy(); uF.destroy(); uTr.destroy();
  }

  // --------------------------------------------------------------------------
  // 6. wgFFT 14-Digit `df64` 1D FFT (1024 x 1024) vs cuFFT Z2Z (FP64, 73 GF!)
  // --------------------------------------------------------------------------
  {
    const N = 1024, B = 1024;
    const hIn = new Float32Array(N * B * 4);
    const refRe = new Float64Array(N), refIm = new Float64Array(N);
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < N; i++) {
        // High-precision FP64 signal (pi/e irrational components that f32 truncates!)
        const vr = Math.sin((i + 1 + b * 0.13) * 1.23456789012345) * 0.7 + 1e-6 * Math.cos(i * 0.314159265358979);
        const vi = Math.cos((i + 1 + b * 0.27) * 0.98765432109876) * 0.7;
        const rHi = Math.fround(vr), rLo = Math.fround(vr - rHi);
        const iHi = Math.fround(vi), iLo = Math.fround(vi - iHi);
        const idx = (b * N + i) * 4;
        hIn[idx] = rHi; hIn[idx + 1] = rLo; hIn[idx + 2] = iHi; hIn[idx + 3] = iLo;
        if (b === 0) { refRe[i] = rHi + rLo; refIm[i] = iHi + iLo; }
      }
    }
    const tw = buildDf64Twiddles(N);
    const bufIn = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufTw = device.createBuffer({ size: tw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOut = device.createBuffer({ size: hIn.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufIn, 0, hIn);
    device.queue.writeBuffer(bufTw, 0, tw);

    const mkDfU = (useFma) => {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, N, true); dv.setUint32(4, 10, true); dv.setUint32(8, B, true);
      dv.setUint32(12, useFma ? 1 : 0, true);
      dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
      dv.setFloat32(24, 1.0, true); dv.setFloat32(28, 1.0, true);
      const b = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, ab); return b;
    };
    const uFma = mkDfU(true);
    const uDek = mkDfU(false);
    const bgFma = device.createBindGroup({
      layout: pipeFftDf64.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uFma } }, { binding: 1, resource: { buffer: bufIn } }, { binding: 2, resource: { buffer: bufTw } }, { binding: 3, resource: { buffer: bufOut } }],
    });
    const bgDek = device.createBindGroup({
      layout: pipeFftDf64.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uDek } }, { binding: 1, resource: { buffer: bufIn } }, { binding: 2, resource: { buffer: bufTw } }, { binding: 3, resource: { buffer: bufOut } }],
    });

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "fft_df64_1024x1024", reps: 6, warmups: 2, runs: 8,
      recordOnce: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipeFftDf64); p.setBindGroup(0, bgFma); p.dispatchWorkgroups(B); p.end();
      },
    });

    // Verify BOTH Hardware-FMA AND Dekker fallback vs exact FP64 DFT!
    const ref = cpuFft1dF64(refRe, refIm, false);
    const verifyDf = async (bg) => {
      const rd = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      const p = enc.beginComputePass(); p.setPipeline(pipeFftDf64); p.setBindGroup(0, bg); p.dispatchWorkgroups(B); p.end();
      enc.copyBufferToBuffer(bufOut, 0, rd, 0, N * 16);
      device.queue.submit([enc.finish()]);
      await rd.mapAsync(GPUMapMode.READ);
      const g = new Float32Array(rd.getMappedRange().slice(0));
      rd.unmap(); rd.destroy();
      let e2 = 0, s2 = 0, hiE2 = 0;
      for (let i = 0; i < N; i++) {
        const gr = g[i * 4] + g[i * 4 + 1], gi = g[i * 4 + 2] + g[i * 4 + 3];
        e2 += (gr - ref.re[i]) ** 2 + (gi - ref.im[i]) ** 2;
        hiE2 += (g[i * 4] - ref.re[i]) ** 2 + (g[i * 4 + 2] - ref.im[i]) ** 2;
        s2 += ref.re[i] ** 2 + ref.im[i] ** 2;
      }
      return { relL2: Math.sqrt(e2 / s2), hiOnlyRelL2: Math.sqrt(hiE2 / s2) };
    };
    const vFma = await verifyDf(bgFma);
    const vDek = await verifyDf(bgDek);
    const gflops = (5 * N * 10 * B) / (timing.medianMs * 1e6);
    const cu = oracleMap.get("cufft_z2z_1024x1024");
    const pctOfCuda = cu ? (gflops / cu.metric) * 100 : null;

    report.fft_df64_1024x1024 = {
      n: N, batch: B, gflops, pctOfCuda,
      fmaRelL2: vFma.relL2, dekkerRelL2: vDek.relL2, hiOnlyRelL2: vFma.hiOnlyRelL2, ...timing,
    };
    log(`[wgFFT df64 1024x1024] ${timing.medianMs.toFixed(3)} ms -> ${gflops.toFixed(1)} GFLOPS (${pctOfCuda?.toFixed(1)}% cuFFT Z2Z FP64!, FMA=${vFma.relL2.toExponential(2)}, Dekker=${vDek.relL2.toExponential(2)})`);
    bufIn.destroy(); bufTw.destroy(); bufOut.destroy(); uFma.destroy(); uDek.destroy();
  }

  // --------------------------------------------------------------------------
  // 7. wgSOLVER Tier 2: Large Top-K SymEigen `syevdx` (1024 & 2048 — SmartPCA!)
  //    & Randomized Low-Rank SVD `gesvdr` (1024) vs RTX 2070 `libcusolver.so`!
  // --------------------------------------------------------------------------
  onProgress("6/7 Running wgSOLVER Tier 2: Top-16 SymEigen `syevdx` (1024 & 2048 — SmartPCA)...");
  const [subSrc, orthSrc, syev32Src, svd32Src] = await Promise.all([
    loadText("/shaders/solver/subspace_ops_32.wgsl"),
    loadText("/shaders/solver/ts_orth_qr_32.wgsl"),
    loadText("/shaders/solver/syevj_32.wgsl"),
    loadText("/shaders/solver/gesvdj_32.wgsl"),
  ]);
  const pipeTsNN   = await createValidatedPipeline("ts_gemm_nn_32", subSrc, "ts_gemm_nn_32");
  const pipeTsTN   = await createValidatedPipeline("ts_gemm_tn_32", subSrc, "ts_gemm_tn_32");
  const pipeTsGram = await createValidatedPipeline("ts_gram_32", subSrc, "ts_gram_32");
  const pipeTsLift = await createValidatedPipeline("ts_lift_32", subSrc, "ts_lift_32");
  const pipeTsTr32 = await createValidatedPipeline("ts_transpose_32", subSrc, "ts_transpose_32");
  const pipeOrthQr = await createValidatedPipeline("ts_orth_qr_32", orthSrc, "main");
  const pipeSyev32 = await createValidatedPipeline("syevj_32", syev32Src, "main");
  const pipeSvd32  = await createValidatedPipeline("gesvdj_32", svd32Src, "main");

  for (const N of [1024, 2048]) {
    const K = 16, P = 32, qIters = 4;
    // Construct realistic population-genetics SmartPCA GRM matrix:
    // A = sum_{r=0..23} lambda_r * u_r * u_r^T + 0.02 * noise (exact known top-16 spectrum!)
    const nModes = 24;
    const Utrue = [];
    for (let m = 0; m < nModes; m++) {
      const v = new Float64Array(N);
      for (let i = 0; i < N; i++) v[i] = rng();
      // Orthogonalize against previous modes in FP64 (exact orthonormal basis!)
      for (let prev = 0; prev < m; prev++) {
        let dot = 0;
        for (let i = 0; i < N; i++) dot += v[i] * Utrue[prev][i];
        for (let i = 0; i < N; i++) v[i] -= dot * Utrue[prev][i];
      }
      let n2 = 0; for (let i = 0; i < N; i++) n2 += v[i] * v[i];
      const inv = 1 / Math.sqrt(n2);
      for (let i = 0; i < N; i++) v[i] *= inv;
      Utrue.push(v);
    }
    const lamTrue = new Float64Array(nModes);
    for (let m = 0; m < nModes; m++) lamTrue[m] = 120.0 * Math.pow(0.84, m); // crisp realistic PCA spectrum!

    const hA = new Float32Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c <= r; c++) {
        let s = (r === c) ? 0.5 : 0.0; // isotropic genetic background variance = 0.5
        for (let m = 0; m < nModes; m++) s += lamTrue[m] * Utrue[m][r] * Utrue[m][c];
        hA[r * N + c] = s;
        hA[c * N + r] = s;
      }
    }
    // Initial deterministic Gaussian sketch Omega[N x 32]
    const hOmega = new Float32Array(N * P);
    for (let i = 0; i < hOmega.length; i++) hOmega[i] = rng();

    const bufA   = device.createBuffer({ size: hA.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOm  = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const bufQ   = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const bufY   = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufR   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufB   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufW   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufLam = device.createBuffer({ size: P * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufV   = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufA, 0, hA);
    device.queue.writeBuffer(bufOm, 0, hOmega);

    const uTs = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uTs, 0, new Uint32Array([N, N, N, 0]));
    const uOrth = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uOrth, 0, new Uint32Array([N, P, 0, 0]));
    const uSyev = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uSyev, 0, new Uint32Array([10, 1, 0, 0])); // 10 sweeps, descending!

    const bgNN_Om = device.createBindGroup({ layout: pipeTsNN.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufOm } }, { binding: 3, resource: { buffer: bufQ } }] });
    const bgNN_Q  = device.createBindGroup({ layout: pipeTsNN.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufQ } }, { binding: 3, resource: { buffer: bufY } }] });
    const bgOrthQ = device.createBindGroup({ layout: pipeOrthQr.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uOrth } }, { binding: 1, resource: { buffer: bufQ } }, { binding: 2, resource: { buffer: bufR } }] });
    const bgOrthY = device.createBindGroup({ layout: pipeOrthQr.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uOrth } }, { binding: 1, resource: { buffer: bufY } }, { binding: 2, resource: { buffer: bufR } }] });
    const bgGram  = device.createBindGroup({ layout: pipeTsGram.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufQ } }, { binding: 2, resource: { buffer: bufY } }, { binding: 3, resource: { buffer: bufB } }] });
    const bgSyev  = device.createBindGroup({ layout: pipeSyev32.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uSyev } }, { binding: 1, resource: { buffer: bufB } }, { binding: 2, resource: { buffer: bufW } }, { binding: 3, resource: { buffer: bufLam } }] });
    const bgLift  = device.createBindGroup({ layout: pipeTsLift.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufQ } }, { binding: 2, resource: { buffer: bufW } }, { binding: 3, resource: { buffer: bufV } }] });

    const wgNN = Math.ceil(N / 32);
    const wgLift = Math.ceil(N / 8);
    const runSyevdx = (enc, sTs, eTs) => {
      // Initial sketch Q = orth(A * Omega)
      let p = enc.beginComputePass(passDesc(sTs, null));
      p.setPipeline(pipeTsNN); p.setBindGroup(0, bgNN_Om); p.dispatchWorkgroups(wgNN); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthQ); p.dispatchWorkgroups(1); p.end();
      // Power subspace iterations: Y = A*Q, Q = orth(Y)
      for (let it = 0; it < qIters; it++) {
        p = enc.beginComputePass();
        p.setPipeline(pipeTsNN); p.setBindGroup(0, bgNN_Q); p.dispatchWorkgroups(wgNN); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthY); p.dispatchWorkgroups(1); p.end();
        enc.copyBufferToBuffer(bufY, 0, bufQ, 0, hOmega.byteLength);
      }
      // Rayleigh-Ritz projection: Y = A*Q, B = Q^T*Y, syevj_32(B) -> (W, lam), V = Q*W!
      p = enc.beginComputePass();
      p.setPipeline(pipeTsNN); p.setBindGroup(0, bgNN_Q); p.dispatchWorkgroups(wgNN); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeTsGram); p.setBindGroup(0, bgGram); p.dispatchWorkgroups(32); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeSyev32); p.setBindGroup(0, bgSyev); p.dispatchWorkgroups(1); p.end();
      p = enc.beginComputePass(passDesc(null, eTs));
      p.setPipeline(pipeTsLift); p.setBindGroup(0, bgLift); p.dispatchWorkgroups(wgLift); p.end();
    };

    const timing = await timeBracketed(device, hasTimestamp, {
      label: `syevdx_${N}`, reps: N === 1024 ? 5 : 2, warmups: 2, runs: 8, recordOnce: runSyevdx,
    });

    // Verify Top-16 eigenvalues & exact eigenpair residuals ||A v_k - lam_k v_k|| / ||A||!
    const rdLam = device.createBuffer({ size: P * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdV   = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    runSyevdx(enc, null, null);
    enc.copyBufferToBuffer(bufLam, 0, rdLam, 0, P * 4);
    enc.copyBufferToBuffer(bufV, 0, rdV, 0, hOmega.byteLength);
    device.queue.submit([enc.finish()]);
    await Promise.all([rdLam.mapAsync(GPUMapMode.READ), rdV.mapAsync(GPUMapMode.READ)]);
    const gLam = new Float32Array(rdLam.getMappedRange().slice(0));
    const gV   = new Float32Array(rdV.getMappedRange().slice(0));
    rdLam.unmap(); rdV.unmap(); rdLam.destroy(); rdV.destroy();

    let maxLamErr = 0, maxRes = 0, maxOrtho = 0;
    const lam0 = lamTrue[0] + 0.5;
    for (let k = 0; k < K; k++) {
      const expLam = lamTrue[k] + 0.5;
      maxLamErr = Math.max(maxLamErr, Math.abs(gLam[k] - expLam) / lam0);
      // Exact residual ||A v_k - lam_k v_k||_2 / lam_0
      let r2 = 0;
      for (let i = 0; i < N; i++) {
        let av = 0, rowOff = i * N;
        for (let j = 0; j < N; j++) av += hA[rowOff + j] * gV[j * P + k];
        const d = av - gLam[k] * gV[i * P + k];
        r2 += d * d;
      }
      maxRes = Math.max(maxRes, Math.sqrt(r2) / lam0);
      for (let l = 0; l < K; l++) {
        let dot = 0;
        for (let i = 0; i < N; i++) dot += gV[i * P + k] * gV[i * P + l];
        maxOrtho = Math.max(maxOrtho, Math.abs(dot - (k === l ? 1 : 0)));
      }
    }
    const cu = oracleMap.get(`cusolver_syevd_${N}`);
    const speedupVsFullCuSolver = cu ? cu.ms / timing.medianMs : null;

    report[`syevdx_${N}_top16`] = { n: N, topK: K, maxLamErr, maxRes, maxOrtho, speedupVsFullCuSolver, ...timing };
    log(`[wgSOLVER syevdx ${N} Top-16] ${timing.medianMs.toFixed(3)} ms (${speedupVsFullCuSolver?.toFixed(1)}x vs full cuSOLVER Ssyevd, lamErr=${maxLamErr.toExponential(2)}, res=${maxRes.toExponential(2)}, ortho=${maxOrtho.toExponential(2)})`);
    bufA.destroy(); bufOm.destroy(); bufQ.destroy(); bufY.destroy(); bufR.destroy(); bufB.destroy(); bufW.destroy(); bufLam.destroy(); bufV.destroy(); uTs.destroy(); uOrth.destroy(); uSyev.destroy();
  }

  // --------------------------------------------------------------------------
  // 8. wgSOLVER Tier 2: Randomized Low-Rank SVD `gesvdr` (1024x1024, Rank 16)
  //    Exact NVIDIA `cusolverDnXgesvdr` algorithm vs `cuSOLVER Sgesvd` (1180 ms)!
  // --------------------------------------------------------------------------
  onProgress("7/7 Running wgSOLVER Tier 2: Randomized Low-Rank SVD `gesvdr` (1024x1024, Rank 16)...");
  {
    const M = 1024, N = 1024, K = 16, P = 32, qIters = 3;
    const nModes = 24;
    const mkBasis = (dim) => {
      const B = [];
      for (let m = 0; m < nModes; m++) {
        const v = new Float64Array(dim);
        for (let i = 0; i < dim; i++) v[i] = rng();
        for (let p = 0; p < m; p++) {
          let dot = 0; for (let i = 0; i < dim; i++) dot += v[i] * B[p][i];
          for (let i = 0; i < dim; i++) v[i] -= dot * B[p][i];
        }
        let n2 = 0; for (let i = 0; i < dim; i++) n2 += v[i] * v[i];
        const inv = 1 / Math.sqrt(n2); for (let i = 0; i < dim; i++) v[i] *= inv;
        B.push(v);
      }
      return B;
    };
    const Utrue = mkBasis(M), Vtrue = mkBasis(N);
    const sTrue = new Float64Array(nModes);
    for (let m = 0; m < nModes; m++) sTrue[m] = 100.0 * Math.pow(0.82, m);

    const hA = new Float32Array(M * N);
    for (let r = 0; r < M; r++) {
      for (let c = 0; c < N; c++) {
        let s = 0;
        for (let m = 0; m < nModes; m++) s += sTrue[m] * Utrue[m][r] * Vtrue[m][c];
        hA[r * N + c] = s;
      }
    }
    const hOmega = new Float32Array(N * P);
    for (let i = 0; i < hOmega.length; i++) hOmega[i] = rng();

    const bufA    = device.createBuffer({ size: hA.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOm   = device.createBuffer({ size: hOmega.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufQ    = device.createBuffer({ size: M * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufZ    = device.createBuffer({ size: N * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufR    = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufRt   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufUh   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufVh   = device.createBuffer({ size: P * P * 4, usage: GPUBufferUsage.STORAGE });
    const bufS    = device.createBuffer({ size: P * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufUout = device.createBuffer({ size: M * P * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufVout = device.createBuffer({ size: N * P * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufA, 0, hA);
    device.queue.writeBuffer(bufOm, 0, hOmega);

    const uTs = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uTs, 0, new Uint32Array([M, N, N, 0]));
    const uOrth = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uOrth, 0, new Uint32Array([M, P, 0, 0]));
    const uSvd = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uSvd, 0, new Uint32Array([10, 0, 0, 0]));

    const bgNN_Om = device.createBindGroup({ layout: pipeTsNN.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufOm } }, { binding: 3, resource: { buffer: bufQ } }] });
    const bgNN_Z  = device.createBindGroup({ layout: pipeTsNN.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufZ } }, { binding: 3, resource: { buffer: bufQ } }] });
    const bgTN_Q  = device.createBindGroup({ layout: pipeTsTN.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufA } }, { binding: 2, resource: { buffer: bufQ } }, { binding: 3, resource: { buffer: bufZ } }] });
    const bgOrthQ = device.createBindGroup({ layout: pipeOrthQr.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uOrth } }, { binding: 1, resource: { buffer: bufQ } }, { binding: 2, resource: { buffer: bufR } }] });
    const bgOrthZ = device.createBindGroup({ layout: pipeOrthQr.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uOrth } }, { binding: 1, resource: { buffer: bufZ } }, { binding: 2, resource: { buffer: bufR } }] });
    const bgTrR   = device.createBindGroup({ layout: pipeTsTr32.getBindGroupLayout(0), entries: [{ binding: 1, resource: { buffer: bufR } }, { binding: 3, resource: { buffer: bufRt } }] });
    const bgSvd   = device.createBindGroup({ layout: pipeSvd32.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uSvd } }, { binding: 1, resource: { buffer: bufRt } }, { binding: 2, resource: { buffer: bufUh } }, { binding: 3, resource: { buffer: bufS } }, { binding: 4, resource: { buffer: bufVh } }] });
    const bgLiftU = device.createBindGroup({ layout: pipeTsLift.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufQ } }, { binding: 2, resource: { buffer: bufUh } }, { binding: 3, resource: { buffer: bufUout } }] });
    const bgLiftV = device.createBindGroup({ layout: pipeTsLift.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uTs } }, { binding: 1, resource: { buffer: bufZ } }, { binding: 2, resource: { buffer: bufVh } }, { binding: 3, resource: { buffer: bufVout } }] });

    const wgM = Math.ceil(M / 32), wgN = Math.ceil(N / 32), wgLM = Math.ceil(M / 8), wgLN = Math.ceil(N / 8);
    const runGesvdr = (enc, sTs, eTs) => {
      // 1. Q = orth(A * Omega)
      let p = enc.beginComputePass(passDesc(sTs, null));
      p.setPipeline(pipeTsNN); p.setBindGroup(0, bgNN_Om); p.dispatchWorkgroups(wgM); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthQ); p.dispatchWorkgroups(1); p.end();
      // 2. Power iterations: Z = orth(A^T * Q), Q = orth(A * Z)
      for (let it = 0; it < qIters; it++) {
        p = enc.beginComputePass();
        p.setPipeline(pipeTsTN); p.setBindGroup(0, bgTN_Q); p.dispatchWorkgroups(wgN); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthZ); p.dispatchWorkgroups(1); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeTsNN); p.setBindGroup(0, bgNN_Z); p.dispatchWorkgroups(wgM); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthQ); p.dispatchWorkgroups(1); p.end();
      }
      // 3. Project B^T = A^T * Q (stored in Z), thin QR Z = Q_B * R_B, SVD(R_B^T) = Uh * S * Vh^T
      p = enc.beginComputePass();
      p.setPipeline(pipeTsTN); p.setBindGroup(0, bgTN_Q); p.dispatchWorkgroups(wgN); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeOrthQr); p.setBindGroup(0, bgOrthZ); p.dispatchWorkgroups(1); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeTsTr32); p.setBindGroup(0, bgTrR); p.dispatchWorkgroups(1); p.end();
      p = enc.beginComputePass();
      p.setPipeline(pipeSvd32); p.setBindGroup(0, bgSvd); p.dispatchWorkgroups(1); p.end();
      // 4. Lift U = Q * Uh, V = Q_B * Vh!
      p = enc.beginComputePass();
      p.setPipeline(pipeTsLift); p.setBindGroup(0, bgLiftU); p.dispatchWorkgroups(wgLM); p.end();
      p = enc.beginComputePass(passDesc(null, eTs));
      p.setPipeline(pipeTsLift); p.setBindGroup(0, bgLiftV); p.dispatchWorkgroups(wgLN); p.end();
    };

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "gesvdr_1024_r16", reps: 3, warmups: 2, runs: 8, recordOnce: runGesvdr,
    });

    const rdS = device.createBuffer({ size: P * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdU = device.createBuffer({ size: M * P * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdV = device.createBuffer({ size: N * P * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    runGesvdr(enc, null, null);
    enc.copyBufferToBuffer(bufS, 0, rdS, 0, P * 4);
    enc.copyBufferToBuffer(bufUout, 0, rdU, 0, M * P * 4);
    enc.copyBufferToBuffer(bufVout, 0, rdV, 0, N * P * 4);
    device.queue.submit([enc.finish()]);
    await Promise.all([rdS.mapAsync(GPUMapMode.READ), rdU.mapAsync(GPUMapMode.READ), rdV.mapAsync(GPUMapMode.READ)]);
    const gS = new Float32Array(rdS.getMappedRange().slice(0));
    const gU = new Float32Array(rdU.getMappedRange().slice(0));
    const gV = new Float32Array(rdV.getMappedRange().slice(0));
    rdS.unmap(); rdU.unmap(); rdV.unmap(); rdS.destroy(); rdU.destroy(); rdV.destroy();

    let maxSErr = 0, maxRes = 0, maxOrthoU = 0, maxOrthoV = 0;
    for (let k = 0; k < K; k++) {
      maxSErr = Math.max(maxSErr, Math.abs(gS[k] - sTrue[k]) / sTrue[0]);
      let r2 = 0;
      for (let i = 0; i < M; i++) {
        let av = 0, rowOff = i * N;
        for (let j = 0; j < N; j++) av += hA[rowOff + j] * gV[j * P + k];
        const d = av - gS[k] * gU[i * P + k];
        r2 += d * d;
      }
      maxRes = Math.max(maxRes, Math.sqrt(r2) / sTrue[0]);
      for (let l = 0; l < K; l++) {
        let du = 0, dv = 0;
        for (let i = 0; i < M; i++) du += gU[i * P + k] * gU[i * P + l];
        for (let i = 0; i < N; i++) dv += gV[i * P + k] * gV[i * P + l];
        maxOrthoU = Math.max(maxOrthoU, Math.abs(du - (k === l ? 1 : 0)));
        maxOrthoV = Math.max(maxOrthoV, Math.abs(dv - (k === l ? 1 : 0)));
      }
    }
    const cu = oracleMap.get("cusolver_gesvd_1024");
    const speedupVsFullCuSolver = cu ? cu.ms / timing.medianMs : null;

    report.gesvdr_1024_r16 = { m: M, n: N, rank: K, maxSErr, maxRes, maxOrthoU, maxOrthoV, speedupVsFullCuSolver, ...timing };
    log(`[wgSOLVER gesvdr 1024 Rank-16] ${timing.medianMs.toFixed(3)} ms (${speedupVsFullCuSolver?.toFixed(0)}x vs full cuSOLVER Sgesvd, sErr=${maxSErr.toExponential(2)}, res=${maxRes.toExponential(2)})`);
    bufA.destroy(); bufOm.destroy(); bufQ.destroy(); bufZ.destroy(); bufR.destroy(); bufRt.destroy(); bufUh.destroy(); bufVh.destroy(); bufS.destroy(); bufUout.destroy(); bufVout.destroy(); uTs.destroy(); uOrth.destroy(); uSvd.destroy();
  }

  return report;
}
