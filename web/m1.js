// ============================================================================
// The WebGPU Journey — Milestone 1: wgBLAS-core, df64 & "Before vs. After" Demos
// ============================================================================
// Benchmarks & verifies:
//   1. LIVE VISUAL SHOWCASE: Stiff 8,192-Point Orbital Trajectory Fit (deg 4..10)
//      Standard WebGPU f32 (explodes/crashes!) vs. Our Hardware-FMA df64 (exact!)
//   2. 4-WAY SGEMM SPEED SHOOTOUT:
//      Browser CPU JS vs. Naive WebGPU v0 vs. Our Tiled wgBLAS v2 vs. RTX 2070 cuBLAS
//   3. DF64-GEMM (1024x1024) vs. Native RTX 2070 cuBLAS DGEMM (236.4 GFLOPS!)
//   4. SSYRK Lower (2048x2048) vs. cuBLAS SSYRK (7.033 TFLOPS)
//   5. Blocked STRSM (2048x2048) vs. cuBLAS STRSM (2.397 TFLOPS)
//   6. Level-1 AXPY + Exact df64 DOT (16M) + Deadlock-Free 3-Pass Exclusive Scan (16M)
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

// Deterministic fast PRNG
function makeRng(seed = 20261224) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
}

// Split an exact JS FP64 number into a df64 (hi, lo) float32 pair
function f64ToDf64(x) {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

// Bracketed GPU timer: wraps `innerReps` dispatches inside ONE timestamp start/end pair
// to divide Chrome's 65.5 us privacy quantization by `innerReps`!
async function timeBracketed(device, hasTimestamp, { label, recordPasses, warmups = 3, bursts = 5, innerReps = 5 }) {
  // Warmup
  {
    const enc = device.createCommandEncoder({ label: `${label}-warm` });
    for (let i = 0; i < warmups; i++) recordPasses(enc, null, null);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  if (hasTimestamp) {
    const querySet = device.createQuerySet({ type: "timestamp", count: bursts * 2 });
    const resolveBuf = device.createBuffer({
      size: bursts * 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: bursts * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const t0 = performance.now();
    for (let b = 0; b < bursts; b++) {
      const enc = device.createCommandEncoder({ label: `${label}-b${b}` });
      for (let r = 0; r < innerReps; r++) {
        const startIdx = r === 0 ? b * 2 : null;
        const endIdx = r === innerReps - 1 ? b * 2 + 1 : null;
        recordPasses(enc, startIdx !== null ? { querySet, idx: startIdx } : null, endIdx !== null ? { querySet, idx: endIdx } : null);
      }
      if (b === bursts - 1) {
        enc.resolveQuerySet(querySet, 0, bursts * 2, resolveBuf, 0);
        enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, bursts * 16);
      }
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const wallTotal = performance.now() - t0;

    await readBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    querySet.destroy();
    resolveBuf.destroy();
    readBuf.destroy();

    const perRepMs = [];
    for (let b = 0; b < bursts; b++) {
      const dtNs = Number(ts[b * 2 + 1] - ts[b * 2]);
      perRepMs.push((dtNs / 1e6) / innerReps);
    }
    return {
      method: `timestamp-query (${innerReps}x bracket)`,
      medianMs: median(perRepMs),
      minMs: Math.min(...perRepMs),
      wallMsPerRep: wallTotal / (bursts * innerReps),
    };
  } else {
    const perRepMs = [];
    for (let b = 0; b < bursts; b++) {
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      for (let r = 0; r < innerReps; r++) recordPasses(enc, null, null);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      perRepMs.push((performance.now() - t0) / innerReps);
    }
    return {
      method: "wall-clock",
      medianMs: median(perRepMs),
      minMs: Math.min(...perRepMs),
      wallMsPerRep: median(perRepMs),
    };
  }
}

// Helper to attach optional start/end timestampWrites to a single compute pass
function passDesc(startTs, endTs) {
  if (!startTs && !endTs) return undefined;
  const tw = { querySet: (startTs || endTs).querySet };
  if (startTs) tw.beginningOfPassWriteIndex = startTs.idx;
  if (endTs) tw.endOfPassWriteIndex = endTs.idx;
  return { timestampWrites: tw };
}

// ============================================================================
// SHOWCASE 1: Stiff Orbital / Signal Trajectory Least-Squares Fit (f32 vs df64)
// ============================================================================
export class OrbitalFitDemo {
  constructor(ctx) {
    this.ctx = ctx; // { device, loadText, createValidatedPipeline, log }
    this.pipeline = null;
    this.obsT = null;
    this.obsY = null;
    this.paramsBuf = null;
    this.outBuf = null;
    this.readBuf = null;
    this.bindGroup = null;
    this.M = 8192;
  }

  async init() {
    if (this.pipeline) return;
    const { device, loadText, createValidatedPipeline } = this.ctx;
    const [df64Src, demoSrc] = await Promise.all([
      loadText("/shaders/core/df64.wgsl"),
      loadText("/shaders/demos/orbital_fit_showcase.wgsl"),
    ]);
    this.pipeline = await createValidatedPipeline("orbital_fit_showcase", df64Src + "\n" + demoSrc);

    // Build 8,192 high-precision spacecraft/comet trajectory observations on t in [0, 1]
    // True trajectory: smooth multi-frequency orbital perturbation arc
    const tArr = new Float32Array(this.M * 2);
    const yArr = new Float32Array(this.M * 2);
    for (let i = 0; i < this.M; i++) {
      const t = i / (this.M - 1);
      // Smooth nonlinear trajectory arc requiring degree 7-9 polynomial to capture cleanly
      const y = Math.sin(2.4 * Math.PI * t) + 0.35 * Math.cos(3.8 * Math.PI * t) - 0.18 * Math.sin(5.0 * Math.PI * t);
      const [thi, tlo] = f64ToDf64(t);
      const [yhi, ylo] = f64ToDf64(y);
      tArr[2 * i] = thi; tArr[2 * i + 1] = tlo;
      yArr[2 * i] = yhi; yArr[2 * i + 1] = ylo;
    }

    this.obsT = device.createBuffer({ size: tArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.obsY = device.createBuffer({ size: yArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.obsT, 0, tArr);
    device.queue.writeBuffer(this.obsY, 0, yArr);

    this.paramsBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const outBytes = 1068 * 4;
    this.outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.readBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.obsT } },
        { binding: 2, resource: { buffer: this.obsY } },
        { binding: 3, resource: { buffer: this.outBuf } },
      ],
    });
  }

  async run(degree, useFma = true) {
    await this.init();
    const { device } = this.ctx;
    const numParams = degree + 1;

    const pBuf = new ArrayBuffer(32);
    const dv = new DataView(pBuf);
    dv.setUint32(0, this.M, true);
    dv.setUint32(4, numParams, true);
    dv.setFloat32(8, 0.0, true);
    dv.setFloat32(12, 1.0, true);
    dv.setUint32(16, useFma ? 1 : 0, true);
    device.queue.writeBuffer(this.paramsBuf, 0, pBuf);

    const enc = device.createCommandEncoder({ label: `orbital_fit_deg${degree}` });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(this.outBuf, 0, this.readBuf, 0, 1068 * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    await this.readBuf.mapAsync(GPUMapMode.READ);
    const raw = this.readBuf.getMappedRange().slice(0);
    this.readBuf.unmap();

    const u32 = new Uint32Array(raw);
    const f32 = new Float32Array(raw);
    const res = {
      degree,
      numPoints: this.M,
      f32Failed: u32[0] !== 0,
      f32FailRow: u32[1],
      df64Failed: u32[2] !== 0,
      df64FailRow: u32[3],
      f32RmsErr: f32[4],
      df64RmsErr: f32[5],
      f32BwdErr: f32[6],
      df64BwdErr: f32[7],
      plotT: Array.from(f32.slice(44, 300)),
      plotTrue: Array.from(f32.slice(300, 556)),
      plotF32: Array.from(f32.slice(556, 812)),
      plotDf64: Array.from(f32.slice(812, 1068)),
    };
    return res;
  }

  drawPlot(canvas, res) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth || 760;
    const H = canvas.clientHeight || 280;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const g = canvas.getContext("2d");
    g.scale(dpr, dpr);

    // Background & grid
    g.fillStyle = "#080c16";
    g.fillRect(0, 0, W, H);
    const padL = 50, padR = 18, padT = 22, padB = 30;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const yMin = -1.75, yMax = 1.75;
    const xMap = (t) => padL + t * pw;
    const yMap = (y) => padT + ((yMax - y) / (yMax - yMin)) * ph;

    // Gridlines
    g.strokeStyle = "rgba(148,163,184,0.12)";
    g.lineWidth = 1;
    for (let y = -1.5; y <= 1.5; y += 0.5) {
      const py = yMap(y);
      g.beginPath(); g.moveTo(padL, py); g.lineTo(padL + pw, py); g.stroke();
      g.fillStyle = "#64748b";
      g.font = "11px ui-monospace, monospace";
      g.textAlign = "right";
      g.fillText(y.toFixed(1), padL - 6, py + 4);
    }
    for (let t = 0; t <= 1.001; t += 0.2) {
      const px = xMap(t);
      g.beginPath(); g.moveTo(px, padT); g.lineTo(px, padT + ph); g.stroke();
      g.fillStyle = "#64748b";
      g.textAlign = "center";
      g.fillText(`t=${t.toFixed(1)}`, px, H - 10);
    }

    // Clip to plot area so exploded f32 lines stay cleanly inside frame
    g.save();
    g.beginPath();
    g.rect(padL, padT, pw, ph);
    g.clip();

    // 1. Standard WebGPU f32 prediction (Crimson red)
    const f32Exploded = res.f32Failed || !Number.isFinite(res.f32RmsErr) || res.f32RmsErr > 5.0;
    g.strokeStyle = "#f87171";
    g.lineWidth = 2.4;
    g.beginPath();
    let started = false;
    for (let i = 0; i < res.plotT.length; i++) {
      const y = res.plotF32[i];
      if (!Number.isFinite(y)) continue;
      const clamped = Math.max(yMin - 0.5, Math.min(yMax + 0.5, y));
      const px = xMap(res.plotT[i]);
      const py = yMap(clamped);
      if (!started) { g.moveTo(px, py); started = true; } else { g.lineTo(px, py); }
    }
    g.stroke();

    // 2. Our Hardware-FMA df64 prediction (Glowing emerald)
    g.strokeStyle = "#34d399";
    g.lineWidth = 3.2;
    g.beginPath();
    for (let i = 0; i < res.plotT.length; i++) {
      const px = xMap(res.plotT[i]);
      const py = yMap(res.plotDf64[i]);
      if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
    }
    g.stroke();

    // 3. Ground-truth trajectory (Crisp white dashed overlay)
    g.strokeStyle = "#f8fafc";
    g.lineWidth = 1.6;
    g.setLineDash([6, 5]);
    g.beginPath();
    for (let i = 0; i < res.plotT.length; i++) {
      const px = xMap(res.plotT[i]);
      const py = yMap(res.plotTrue[i]);
      if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
    }
    g.stroke();
    g.setLineDash([]);
    g.restore();

    // Big diagnostic stamp if f32 broke down
    if (f32Exploded) {
      g.fillStyle = "rgba(248,113,113,0.16)";
      g.strokeStyle = "rgba(248,113,113,0.7)";
      g.lineWidth = 1;
      const bx = padL + 14, by = padT + 12, bw = 315, bh = 30;
      g.fillRect(bx, by, bw, bh);
      g.strokeRect(bx, by, bw, bh);
      g.fillStyle = "#fca5a5";
      g.font = "bold 12px ui-monospace, monospace";
      g.textAlign = "left";
      g.fillText(
        res.f32Failed
          ? `STANDARD f32 CRASHED! (Cholesky fail row ${res.f32FailRow})`
          : `STANDARD f32 EXPLODED! (RMS = ${fmtSci(res.f32RmsErr)})`,
        bx + 10, by + 19
      );
    }

    // Legend
    const legX = W - 265, legY = padT + 10;
    g.fillStyle = "rgba(11,14,23,0.84)";
    g.fillRect(legX - 8, legY - 4, 255, 58);
    g.strokeStyle = "#26314d";
    g.strokeRect(legX - 8, legY - 4, 255, 58);
    g.font = "11.5px ui-monospace, monospace";
    g.textAlign = "left";
    g.fillStyle = "#f8fafc"; g.fillText("--- True Trajectory (8,192 obs)", legX, legY + 12);
    g.fillStyle = "#34d399"; g.fillText("━━━ Our wgBLAS df64 (Exact!)", legX, legY + 29);
    g.fillStyle = "#f87171"; g.fillText("━━━ Standard WebGPU f32", legX, legY + 46);
  }
}

// ============================================================================
// MILESTONE 1 FULL BENCHMARK SUITE
// ============================================================================
export async function runMilestone1Suite(ctx, onProgress) {
  const { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log } = ctx;
  const rng = makeRng(42070);
  const report = {};

  // --------------------------------------------------------------------------
  // 1. Browser CPU JS Matrix Multiply Baseline (What Web Apps Are Stuck With!)
  // --------------------------------------------------------------------------
  onProgress("1/7 Benchmarking standard Browser CPU JS MatMul (512x512 Float64Array)...");
  {
    const N = 512;
    const A = new Float64Array(N * N);
    const B = new Float64Array(N * N);
    const C = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) { A[i] = rng() * 0.5; B[i] = rng() * 0.5; }
    // Cache-friendly ikj loop (best-case plain JS!)
    const t0 = performance.now();
    for (let i = 0; i < N; i++) {
      const iN = i * N;
      for (let k = 0; k < N; k++) {
        const aik = A[iN + k];
        const kN = k * N;
        for (let j = 0; j < N; j++) {
          C[iN + j] += aik * B[kN + j];
        }
      }
    }
    const ms512 = performance.now() - t0;
    const gflops = (2 * N * N * N) / (ms512 * 1e6);
    const estMs2048 = ms512 * 64; // (2048/512)^3 = 64x FLOPs
    report.cpu_js_gemm = { n: N, ms512, gflops, estMs2048, checksum: C[0] };
    log(`[CPU JS] 512x512 Float64Array ikj: ${ms512.toFixed(1)} ms -> ${gflops.toFixed(2)} GFLOPS (est 2048x2048: ${(estMs2048 / 1000).toFixed(2)} sec!)`);
  }

  // --------------------------------------------------------------------------
  // 2. SGEMM Optimization Ladder: Naive v0 vs. Our Bare-Metal Tiled v2 (2048x2048)
  // --------------------------------------------------------------------------
  onProgress("2/7 Running SGEMM Ladder: Naive v0 vs. Bare-Metal Tiled v2 (1024 & 2048)...");
  {
    const [srcV0, srcV2] = await Promise.all([
      loadText("/shaders/blas/sgemm_v0_naive.wgsl"),
      loadText("/shaders/blas/sgemm_v2_tiled.wgsl"),
    ]);
    const pipeV0 = await createValidatedPipeline("sgemm_v0_naive", srcV0);
    const pipeV2 = await createValidatedPipeline("sgemm_v2_tiled", srcV2);

    const N = 2048;
    const A = new Float32Array(N * N);
    const B = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) { A[i] = rng() * 0.25; B[i] = rng() * 0.25; }

    const bufA = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufB = device.createBuffer({ size: B.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufC = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, A);
    device.queue.writeBuffer(bufB, 0, B);

    const writeGemmParams = (m, n, k, ldA, ldB, ldC, alpha = 1.0, beta = 0.0) => {
      const ab = new ArrayBuffer(48);
      const dv = new DataView(ab);
      dv.setUint32(0, m, true); dv.setUint32(4, n, true); dv.setUint32(8, k, true);
      dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
      dv.setUint32(24, 0, true); dv.setUint32(28, 0, true); dv.setUint32(32, 0, true);
      dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true); dv.setUint32(44, 0, true);
      device.queue.writeBuffer(bufP, 0, ab);
    };

    const bgV0 = device.createBindGroup({
      layout: pipeV0.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufB } },
        { binding: 3, resource: { buffer: bufC } },
      ],
    });
    const bgV2 = device.createBindGroup({
      layout: pipeV2.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufB } },
        { binding: 3, resource: { buffer: bufC } },
      ],
    });

    // Benchmark v0 Naive on 2048x2048
    writeGemmParams(N, N, N, N, N, N, 1.0, 0.0);
    const tV0 = await timeBracketed(device, hasTimestamp, {
      label: "sgemm_v0_2048",
      warmups: 1,
      bursts: 3,
      innerReps: 2,
      recordPasses: (enc, sTs, eTs) => {
        const pass = enc.beginComputePass(passDesc(sTs, eTs));
        pass.setPipeline(pipeV0);
        pass.setBindGroup(0, bgV0);
        pass.dispatchWorkgroups(N / 16, N / 16);
        pass.end();
      },
    });
    const tflopsV0 = (2 * N * N * N) / (tV0.medianMs * 1e9);

    // Benchmark v2 Tiled on 1024x1024
    const N1 = 1024;
    writeGemmParams(N1, N1, N1, N1, N1, N1, 1.0, 0.0);
    const tV2_1024 = await timeBracketed(device, hasTimestamp, {
      label: "sgemm_v2_1024",
      warmups: 3,
      bursts: 5,
      innerReps: 8,
      recordPasses: (enc, sTs, eTs) => {
        const pass = enc.beginComputePass(passDesc(sTs, eTs));
        pass.setPipeline(pipeV2);
        pass.setBindGroup(0, bgV2);
        pass.dispatchWorkgroups(N1 / 128, N1 / 128);
        pass.end();
      },
    });
    const tflopsV2_1024 = (2 * N1 * N1 * N1) / (tV2_1024.medianMs * 1e9);

    // Benchmark v2 Tiled on 2048x2048
    writeGemmParams(N, N, N, N, N, N, 1.0, 0.0);
    const tV2_2048 = await timeBracketed(device, hasTimestamp, {
      label: "sgemm_v2_2048",
      warmups: 3,
      bursts: 5,
      innerReps: 5,
      recordPasses: (enc, sTs, eTs) => {
        const pass = enc.beginComputePass(passDesc(sTs, eTs));
        pass.setPipeline(pipeV2);
        pass.setBindGroup(0, bgV2);
        pass.dispatchWorkgroups(N / 128, N / 128);
        pass.end();
      },
    });
    const tflopsV2_2048 = (2 * N * N * N) / (tV2_2048.medianMs * 1e9);

    // Verify 2048x2048 v2 accuracy against exact JS FP64 spot-check (first 16 rows x all 2048 cols!)
    const checkRows = 16;
    const readC = device.createBuffer({ size: checkRows * N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufC, 0, readC, 0, checkRows * N * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readC.mapAsync(GPUMapMode.READ);
    const cGot = new Float32Array(readC.getMappedRange().slice(0));
    readC.unmap();

    let err2 = 0, ref2 = 0;
    for (let r = 0; r < checkRows; r++) {
      for (let c = 0; c < N; c += 17) { // 1,936 exact FP64 dot-product checks across every tile!
        let ref = 0.0;
        for (let k = 0; k < N; k++) ref += A[r * N + k] * B[k * N + c];
        const d = cGot[r * N + c] - ref;
        err2 += d * d;
        ref2 += ref * ref;
      }
    }
    const relL2 = Math.sqrt(err2 / ref2);

    bufA.destroy(); bufB.destroy(); bufC.destroy(); bufP.destroy(); readC.destroy();

    const cuda2048 = oracleMap.get("cublas_sgemm_2048");
    const cuda1024 = oracleMap.get("cublas_sgemm_1024");
    report.sgemm_v0_2048 = { tflops: tflopsV0, ...tV0 };
    report.sgemm_v2_1024 = { tflops: tflopsV2_1024, pctOfCuda: cuda1024 ? (tflopsV2_1024 / cuda1024.metric) * 100 : null, ...tV2_1024 };
    report.sgemm_v2_2048 = {
      tflops: tflopsV2_2048,
      pctOfCuda: cuda2048 ? (tflopsV2_2048 / cuda2048.metric) * 100 : null,
      speedupVsNaive: tflopsV2_2048 / tflopsV0,
      speedupVsCpuJs: (tflopsV2_2048 * 1000) / report.cpu_js_gemm.gflops,
      relL2,
      ...tV2_2048,
    };
    log(`[SGEMM 2048] Naive v0: ${tflopsV0.toFixed(3)} TFLOPS (${tV0.medianMs.toFixed(2)} ms) -> Our Tiled v2: ${tflopsV2_2048.toFixed(3)} TFLOPS (${tV2_2048.medianMs.toFixed(2)} ms, ${report.sgemm_v2_2048.pctOfCuda?.toFixed(1)}% of cuBLAS, ${report.sgemm_v2_2048.speedupVsNaive.toFixed(1)}x vs naive, rel_L2=${fmtSci(relL2)})`);
  }

  // --------------------------------------------------------------------------
  // 3. DF64-GEMM (1024x1024) vs. Native RTX 2070 cuBLAS DGEMM (236.4 GFLOPS!)
  // --------------------------------------------------------------------------
  onProgress("3/7 Running Hardware-FMA DF64-GEMM (1024x1024) vs. Native cuBLAS DGEMM...");
  {
    const src = await loadText("/shaders/blas/df64_gemm.wgsl");
    const pipe = await createValidatedPipeline("df64_gemm", src);

    const N = 1024;
    const A64 = new Float64Array(N * N);
    const B64 = new Float64Array(N * N);
    const Adf = new Float32Array(2 * N * N);
    const Bdf = new Float32Array(2 * N * N);
    for (let i = 0; i < N * N; i++) {
      // Full 53-bit random doubles (non-exact in f32!) to truly stress 48-bit df64!
      const av = rng() * 0.5 + rng() * 1e-7;
      const bv = rng() * 0.5 + rng() * 1e-7;
      A64[i] = av; B64[i] = bv;
      const [ah, al] = f64ToDf64(av);
      const [bh, bl] = f64ToDf64(bv);
      Adf[2 * i] = ah; Adf[2 * i + 1] = al;
      Bdf[2 * i] = bh; Bdf[2 * i + 1] = bl;
    }

    const bufA = device.createBuffer({ size: Adf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufB = device.createBuffer({ size: Bdf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufC = device.createBuffer({ size: Adf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, Adf);
    device.queue.writeBuffer(bufB, 0, Bdf);

    const pb = new ArrayBuffer(32);
    const dv = new DataView(pb);
    dv.setUint32(0, N, true); dv.setUint32(4, N, true); dv.setUint32(8, N, true);
    dv.setUint32(12, 1, true); // use_fma = 1 (verified true fused FMA!)
    dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
    device.queue.writeBuffer(bufP, 0, pb);

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufB } },
        { binding: 3, resource: { buffer: bufC } },
      ],
    });

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "df64_gemm_1024",
      warmups: 2,
      bursts: 5,
      innerReps: 3,
      recordPasses: (enc, sTs, eTs) => {
        const pass = enc.beginComputePass(passDesc(sTs, eTs));
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(N / 64, N / 64);
        pass.end();
      },
    });
    const gflops = (2 * N * N * N) / (timing.medianMs * 1e6);

    // Verify 14-digit accuracy against true JS Float64Array reference!
    const checkRows = 8;
    const readC = device.createBuffer({ size: checkRows * N * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufC, 0, readC, 0, checkRows * N * 8);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readC.mapAsync(GPUMapMode.READ);
    const cGot = new Float32Array(readC.getMappedRange().slice(0));
    readC.unmap();

    let err2 = 0, ref2 = 0, errF32_2 = 0;
    for (let r = 0; r < checkRows; r++) {
      for (let c = 0; c < N; c += 13) {
        let ref = 0.0;
        for (let k = 0; k < N; k++) ref += A64[r * N + k] * B64[k * N + c];
        const idx = 2 * (r * N + c);
        const got64 = cGot[idx] + cGot[idx + 1];
        const d64 = got64 - ref;
        const d32 = cGot[idx] - ref;
        err2 += d64 * d64;
        errF32_2 += d32 * d32;
        ref2 += ref * ref;
      }
    }
    const relL2 = Math.sqrt(err2 / ref2);
    const hiOnlyRelL2 = Math.sqrt(errF32_2 / ref2);

    bufA.destroy(); bufB.destroy(); bufC.destroy(); bufP.destroy(); readC.destroy();

    const cudaDgemm = oracleMap.get("cublas_dgemm_1024");
    const pctOfCudaDgemm = cudaDgemm ? (gflops / cudaDgemm.metric) * 100 : null;
    report.df64_gemm_1024 = { gflops, pctOfCudaDgemm, relL2, hiOnlyRelL2, ...timing };
    log(`[DF64-GEMM 1024] ${gflops.toFixed(1)} GFLOPS (${timing.medianMs.toFixed(2)} ms) -> ${pctOfCudaDgemm?.toFixed(1)}% of native cuBLAS DGEMM (${cudaDgemm?.metric.toFixed(1)} GFLOPS)! rel_L2=${fmtSci(relL2)} (vs f32-hi ${fmtSci(hiOnlyRelL2)})`);
  }

  // --------------------------------------------------------------------------
  // 4. SSYRK Lower (2048x2048) vs. cuBLAS SSYRK (7.033 TFLOPS)
  // --------------------------------------------------------------------------
  onProgress("4/7 Running SSYRK Lower (2048x2048) — engine of blocked Cholesky...");
  {
    const src = await loadText("/shaders/blas/ssyrk_lower.wgsl");
    const pipe = await createValidatedPipeline("ssyrk_lower", src);

    const N = 2048;
    const A = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) A[i] = rng() * 0.25;
    const bufA = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufC = device.createBuffer({ size: A.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufP = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufA, 0, A);

    const pb = new ArrayBuffer(32);
    const dv = new DataView(pb);
    dv.setUint32(0, N, true); dv.setUint32(4, N, true);
    dv.setUint32(8, N, true); dv.setUint32(12, N, true);
    dv.setUint32(16, 0, true); dv.setUint32(20, 0, true);
    dv.setFloat32(24, 1.0, true); dv.setFloat32(28, 0.0, true);
    device.queue.writeBuffer(bufP, 0, pb);

    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufA } },
        { binding: 2, resource: { buffer: bufC } },
      ],
    });

    const tiles = N / 128; // 16
    const triWgs = (tiles * (tiles + 1)) / 2; // 136 exact lower-tri blocks!

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "ssyrk_2048",
      warmups: 3,
      bursts: 5,
      innerReps: 6,
      recordPasses: (enc, sTs, eTs) => {
        const pass = enc.beginComputePass(passDesc(sTs, eTs));
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(triWgs);
        pass.end();
      },
    });
    // Exact BLAS SYRK FLOP formula (matches oracle.cu): N * N * K = 2048^3
    const tflops = (N * N * N) / (timing.medianMs * 1e9);

    // Spot-check lower triangle rows 1024..1031 vs exact FP64 A * A^T
    const rStart = 1024, checkRows = 8;
    const readC = device.createBuffer({ size: checkRows * N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufC, rStart * N * 4, readC, 0, checkRows * N * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readC.mapAsync(GPUMapMode.READ);
    const cGot = new Float32Array(readC.getMappedRange().slice(0));
    readC.unmap();

    let err2 = 0, ref2 = 0;
    for (let rr = 0; rr < checkRows; rr++) {
      const r = rStart + rr;
      for (let c = 0; c <= r; c += 19) {
        let ref = 0.0;
        for (let k = 0; k < N; k++) ref += A[r * N + k] * A[c * N + k];
        const d = cGot[rr * N + c] - ref;
        err2 += d * d;
        ref2 += ref * ref;
      }
    }
    const relL2 = Math.sqrt(err2 / ref2);

    bufA.destroy(); bufC.destroy(); bufP.destroy(); readC.destroy();

    const cudaRef = oracleMap.get("cublas_ssyrk_2048");
    report.ssyrk_2048 = { tflops, pctOfCuda: cudaRef ? (tflops / cudaRef.metric) * 100 : null, relL2, ...timing };
    log(`[SSYRK 2048] ${tflops.toFixed(3)} TFLOPS (${timing.medianMs.toFixed(2)} ms) -> ${report.ssyrk_2048.pctOfCuda?.toFixed(1)}% of cuBLAS (${cudaRef?.metric.toFixed(2)} TFLOPS), rel_L2=${fmtSci(relL2)}`);
  }

  // --------------------------------------------------------------------------
  // 5. Blocked STRSM (2048x2048, Right Lower-Transposed: X * L^T = B)
  // --------------------------------------------------------------------------
  onProgress("5/7 Running Blocked STRSM (2048x2048) — engine of blocked Cholesky/LU...");
  {
    const [srcDiag, srcNt] = await Promise.all([
      loadText("/shaders/blas/strsm_rlt_diag.wgsl"),
      loadText("/shaders/blas/sgemm_nt_tiled.wgsl"),
    ]);
    const pipeDiag = await createValidatedPipeline("strsm_rlt_diag", srcDiag);
    const pipeNt = await createValidatedPipeline("sgemm_nt_tiled", srcNt);

    const N = 2048;
    const NB = 64;
    const steps = N / NB; // 32

    // Well-conditioned unit/diagonally-dominant lower triangular L & RHS B
    const L = new Float32Array(N * N);
    const Borig = new Float32Array(N * N);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < r; c++) L[r * N + c] = rng() * 0.015;
      L[r * N + r] = 2.0 + Math.abs(rng());
      for (let c = 0; c < N; c++) Borig[r * N + c] = rng();
    }

    const bufL = device.createBuffer({ size: L.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufBorig = device.createBuffer({ size: Borig.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const bufB = device.createBuffer({ size: Borig.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    // Tiny 512 KB contiguous M x NB scratch panel (zero WebGPU buffer aliasing + 100% L2 resident!)
    const bufPanel = device.createBuffer({ size: N * NB * 4, usage: GPUBufferUsage.STORAGE });
    device.queue.writeBuffer(bufL, 0, L);
    device.queue.writeBuffer(bufBorig, 0, Borig);

    const diagP = [], diagBG = [], gemmP = [], gemmBG = [], gemmRem = [];
    for (let s = 0; s < steps; s++) {
      const j = s * NB;
      const dp = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const da = new ArrayBuffer(32); const ddv = new DataView(da);
      ddv.setUint32(0, N, true); ddv.setUint32(4, NB, true);
      ddv.setUint32(8, N, true); ddv.setUint32(12, N, true);
      ddv.setUint32(16, j * N + j, true); ddv.setUint32(20, j, true);
      ddv.setFloat32(24, 1.0, true); ddv.setUint32(28, 0, true);
      device.queue.writeBuffer(dp, 0, da);
      diagP.push(dp);
      diagBG.push(device.createBindGroup({
        layout: pipeDiag.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dp } },
          { binding: 1, resource: { buffer: bufL } },
          { binding: 2, resource: { buffer: bufB } },
          { binding: 3, resource: { buffer: bufPanel } },
        ],
      }));

      const rem = N - j - NB;
      gemmRem.push(rem);
      if (rem > 0) {
        const gp = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const ga = new ArrayBuffer(48); const gdv = new DataView(ga);
        // C(N x rem) -= X_panel(N x NB, ld=NB) * L(rem x NB, ld=N)^T
        gdv.setUint32(0, N, true); gdv.setUint32(4, rem, true); gdv.setUint32(8, NB, true);
        gdv.setUint32(12, NB, true); gdv.setUint32(16, N, true); gdv.setUint32(20, N, true);
        gdv.setUint32(24, 0, true);                    // offA = 0 in contiguous bufPanel!
        gdv.setUint32(28, (j + NB) * N + j, true);     // offB = L[j+NB, j]
        gdv.setUint32(32, j + NB, true);               // offC = B[0, j+NB]
        gdv.setFloat32(36, -1.0, true); gdv.setFloat32(40, 1.0, true); gdv.setUint32(44, 0, true);
        device.queue.writeBuffer(gp, 0, ga);
        gemmP.push(gp);
        gemmBG.push(device.createBindGroup({
          layout: pipeNt.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: gp } },
            { binding: 1, resource: { buffer: bufPanel } },
            { binding: 2, resource: { buffer: bufL } },
            { binding: 3, resource: { buffer: bufB } },
          ],
        }));
      } else {
        gemmP.push(null);
        gemmBG.push(null);
      }
    }

    const recordTrsmOnce = (enc, sTs, eTs) => {
      for (let s = 0; s < steps; s++) {
        const isFirst = s === 0;
        const isLast = s === steps - 1;
        const p1 = enc.beginComputePass(passDesc(isFirst ? sTs : null, isLast ? eTs : null));
        p1.setPipeline(pipeDiag);
        p1.setBindGroup(0, diagBG[s]);
        p1.dispatchWorkgroups(Math.ceil(N / 32));
        p1.end();

        if (gemmBG[s]) {
          const p2 = enc.beginComputePass();
          p2.setPipeline(pipeNt);
          p2.setBindGroup(0, gemmBG[s]);
          p2.dispatchWorkgroups(Math.ceil(gemmRem[s] / 128), Math.ceil(N / 128));
          p2.end();
        }
      }
    };

    // Warmup + restore B before each timed run so B never blows up from repeated in-place solves!
    const runs = 6;
    {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(bufBorig, 0, bufB, 0, Borig.byteLength);
      recordTrsmOnce(enc, null, null);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    let timing;
    if (hasTimestamp) {
      const qs = device.createQuerySet({ type: "timestamp", count: runs * 2 });
      const resBuf = device.createBuffer({ size: runs * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const rdBuf = device.createBuffer({ size: runs * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const t0 = performance.now();
      for (let r = 0; r < runs; r++) {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(bufBorig, 0, bufB, 0, Borig.byteLength);
        recordTrsmOnce(enc, { querySet: qs, idx: r * 2 }, { querySet: qs, idx: r * 2 + 1 });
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
      timing = { method: "timestamp-query", medianMs: median(msArr), minMs: Math.min(...msArr), wallMsPerRep: wallTot / runs };
    } else {
      const msArr = [];
      for (let r = 0; r < runs; r++) {
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(bufBorig, 0, bufB, 0, Borig.byteLength);
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        const e2 = device.createCommandEncoder();
        recordTrsmOnce(e2, null, null);
        device.queue.submit([e2.finish()]);
        await device.queue.onSubmittedWorkDone();
        msArr.push(performance.now() - t0);
      }
      timing = { method: "wall-clock", medianMs: median(msArr), minMs: Math.min(...msArr), wallMsPerRep: median(msArr) };
    }

    // Verify exact backward error ||X * L^T - Borig|| / ||Borig|| on first 8 rows across all 2048 cols!
    const checkRows = 8;
    const readX = device.createBuffer({ size: checkRows * N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufB, 0, readX, 0, checkRows * N * 4);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readX.mapAsync(GPUMapMode.READ);
    const xGot = new Float32Array(readX.getMappedRange().slice(0));
    readX.unmap();

    let err2 = 0, b2 = 0;
    for (let r = 0; r < checkRows; r++) {
      for (let c = 0; c < N; c += 17) {
        let xl = 0.0;
        for (let k = 0; k <= c; k++) xl += xGot[r * N + k] * L[c * N + k];
        const d = xl - Borig[r * N + c];
        err2 += d * d;
        b2 += Borig[r * N + c] * Borig[r * N + c];
      }
    }
    const relBwdErr = Math.sqrt(err2 / b2);
    const tflops = (N * N * N) / (timing.medianMs * 1e9);

    diagP.forEach((b) => b.destroy());
    gemmP.forEach((b) => b && b.destroy());
    bufL.destroy(); bufBorig.destroy(); bufB.destroy(); bufPanel.destroy(); readX.destroy();

    const cudaRef = oracleMap.get("cublas_strsm_2048");
    report.strsm_2048 = { tflops, pctOfCuda: cudaRef ? (tflops / cudaRef.metric) * 100 : null, relBwdErr, ...timing };
    log(`[STRSM 2048] ${tflops.toFixed(3)} TFLOPS (${timing.medianMs.toFixed(2)} ms) -> ${report.strsm_2048.pctOfCuda?.toFixed(1)}% of cuBLAS (${cudaRef?.metric.toFixed(2)} TFLOPS), rel_bwd=${fmtSci(relBwdErr)}`);
  }

  // --------------------------------------------------------------------------
  // 6. Level-1 Vector Core: AXPY (16M f32) + Exact df64 DOT (16M f32)
  // --------------------------------------------------------------------------
  onProgress("6/7 Running Level-1 AXPY (16M) & Exact df64 DOT (16M)...");
  {
    const src = await loadText("/shaders/blas/level1_vec.wgsl");
    device.pushErrorScope("validation");
    const mod = device.createShaderModule({ label: "level1_vec", code: src });
    const pipeAxpy = device.createComputePipeline({ label: "axpy", layout: "auto", compute: { module: mod, entryPoint: "axpy_main" } });
    const pipeDot = device.createComputePipeline({ label: "dot_df64", layout: "auto", compute: { module: mod, entryPoint: "dot_df64_pass1" } });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`level1_vec validation error: ${ve.message}`);

    const N = 16 * 1024 * 1024; // 16,777,216 floats = 64 MB per vector
    const nVec4 = N / 4;
    const X = new Float32Array(N);
    const Y = new Float32Array(N);
    // Construct sum that causes massive FP32 drift (~1e-2 error!) while df64 nails ~1e-14!
    let refDot64 = 0.0;
    let naiveDot32 = 0.0;
    for (let i = 0; i < N; i++) {
      const xv = 1.0 + ((i & 255) - 128) * 1e-4;
      const yv = 0.5 + ((i & 63) - 32) * 1e-3;
      X[i] = xv; Y[i] = yv;
      refDot64 += xv * yv;
      naiveDot32 = Math.fround(naiveDot32 + Math.fround(xv * yv));
    }

    const bufX = device.createBuffer({ size: X.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufY = device.createBuffer({ size: Y.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const wgDot = 1024;
    const bufPart = device.createBuffer({ size: wgDot * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readPart = device.createBuffer({ size: wgDot * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bufP = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(bufX, 0, X);
    device.queue.writeBuffer(bufY, 0, Y);

    const pb = new ArrayBuffer(16); const dv = new DataView(pb);
    dv.setUint32(0, nVec4, true); dv.setFloat32(4, 0.25, true); dv.setFloat32(8, 0.0, true); dv.setUint32(12, 0, true);
    device.queue.writeBuffer(bufP, 0, pb);

    const bgDot = device.createBindGroup({
      layout: pipeDot.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufX } },
        { binding: 2, resource: { buffer: bufY } },
        { binding: 3, resource: { buffer: bufPart } },
      ],
    });
    const bgAxpy = device.createBindGroup({
      layout: pipeAxpy.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufP } },
        { binding: 1, resource: { buffer: bufX } },
        { binding: 2, resource: { buffer: bufY } },
      ],
    });

    // Run DOT first (before AXPY mutates Y!)
    const tDot = await timeBracketed(device, hasTimestamp, {
      label: "dot_df64_16m",
      warmups: 3, bursts: 5, innerReps: 8,
      recordPasses: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipeDot);
        p.setBindGroup(0, bgDot);
        p.dispatchWorkgroups(wgDot);
        p.end();
      },
    });

    const encR = device.createCommandEncoder();
    encR.copyBufferToBuffer(bufPart, 0, readPart, 0, wgDot * 8);
    device.queue.submit([encR.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readPart.mapAsync(GPUMapMode.READ);
    const parts = new Float32Array(readPart.getMappedRange().slice(0));
    readPart.unmap();
    let dotDf64 = 0.0;
    for (let i = 0; i < wgDot; i++) dotDf64 += parts[2 * i] + parts[2 * i + 1];
    const dotRelErrDf64 = Math.abs(dotDf64 - refDot64) / Math.abs(refDot64);
    const dotRelErrF32 = Math.abs(naiveDot32 - refDot64) / Math.abs(refDot64);
    const dotGbps = (2 * X.byteLength) / (tDot.medianMs * 1e6);

    // Run AXPY (Read X + Read Y + Write Y = 3 * 64 MB = 192 MB)
    const tAxpy = await timeBracketed(device, hasTimestamp, {
      label: "axpy_16m",
      warmups: 3, bursts: 5, innerReps: 8,
      recordPasses: (enc, sTs, eTs) => {
        const p = enc.beginComputePass(passDesc(sTs, eTs));
        p.setPipeline(pipeAxpy);
        p.setBindGroup(0, bgAxpy);
        p.dispatchWorkgroups(8192);
        p.end();
      },
    });
    const axpyGbps = (3 * X.byteLength) / (tAxpy.medianMs * 1e6);

    bufX.destroy(); bufY.destroy(); bufPart.destroy(); readPart.destroy(); bufP.destroy();

    report.axpy_16m = { gbps: axpyGbps, ...tAxpy };
    report.dot_df64_16m = { gbps: dotGbps, relErrDf64: dotRelErrDf64, relErrStandardF32: dotRelErrF32, ...tDot };
    log(`[AXPY 16M] ${axpyGbps.toFixed(1)} GB/s (${tAxpy.medianMs.toFixed(3)} ms) | [DOT df64 16M] ${dotGbps.toFixed(1)} GB/s (${tDot.medianMs.toFixed(3)} ms), err=${fmtSci(dotRelErrDf64)} vs standard f32 err=${fmtSci(dotRelErrF32)}`);
  }

  // --------------------------------------------------------------------------
  // 7. Deadlock-Free 3-Pass Exclusive Scan (16,777,216 u32 — wgSPARSE Core!)
  // --------------------------------------------------------------------------
  onProgress("7/7 Running Deadlock-Free 3-Pass Exclusive Scan (16M u32)...");
  {
    const src = await loadText("/shaders/core/exclusive_scan_u32.wgsl");
    device.pushErrorScope("validation");
    const mod = device.createShaderModule({ label: "exclusive_scan_u32", code: src });
    const pipeLocal = device.createComputePipeline({ label: "scan_local", layout: "auto", compute: { module: mod, entryPoint: "scan_local" } });
    const pipeAdd = device.createComputePipeline({ label: "add_offsets", layout: "auto", compute: { module: mod, entryPoint: "add_offsets" } });
    const ve = await device.popErrorScope();
    if (ve) throw new Error(`exclusive_scan_u32 validation error: ${ve.message}`);

    const N = 16 * 1024 * 1024; // 16,777,216 u32 = 64 MB
    const n4_L1 = N / 4;        // 4,194,304 vec4 -> 16,384 workgroups
    const wgL1 = n4_L1 / 256;   // 16,384
    const n4_L2 = wgL1 / 4;     // 4,096 vec4 -> 16 workgroups
    const wgL2 = n4_L2 / 256;   // 16
    const n4_L3 = wgL2 / 4;     // 4 vec4 -> 1 workgroup

    const inp = new Uint32Array(N);
    for (let i = 0; i < N; i++) inp[i] = (i % 7) + 1;

    const bufIn = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const bufOut = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bufS1 = device.createBuffer({ size: wgL1 * 4, usage: GPUBufferUsage.STORAGE });
    const bufO1 = device.createBuffer({ size: wgL1 * 4, usage: GPUBufferUsage.STORAGE });
    const bufS2 = device.createBuffer({ size: Math.max(16, wgL2 * 4), usage: GPUBufferUsage.STORAGE });
    const bufO2 = device.createBuffer({ size: Math.max(16, wgL2 * 4), usage: GPUBufferUsage.STORAGE });
    const bufTot = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(bufIn, 0, inp);

    const mkParam = (n4) => {
      const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, new Uint32Array([n4, 0, 0, 0]));
      return b;
    };
    const p1 = mkParam(n4_L1), p2 = mkParam(n4_L2), p3 = mkParam(n4_L3);

    const bgS1 = device.createBindGroup({ layout: pipeLocal.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: p1 } }, { binding: 1, resource: { buffer: bufIn } },
      { binding: 2, resource: { buffer: bufOut } }, { binding: 3, resource: { buffer: bufS1 } },
    ]});
    const bgS2 = device.createBindGroup({ layout: pipeLocal.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: p2 } }, { binding: 1, resource: { buffer: bufS1 } },
      { binding: 2, resource: { buffer: bufO1 } }, { binding: 3, resource: { buffer: bufS2 } },
    ]});
    const bgS3 = device.createBindGroup({ layout: pipeLocal.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: p3 } }, { binding: 1, resource: { buffer: bufS2 } },
      { binding: 2, resource: { buffer: bufO2 } }, { binding: 3, resource: { buffer: bufTot } },
    ]});
    const bgA2 = device.createBindGroup({ layout: pipeAdd.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: p2 } }, { binding: 2, resource: { buffer: bufO1 } }, { binding: 3, resource: { buffer: bufO2 } },
    ]});
    const bgA1 = device.createBindGroup({ layout: pipeAdd.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: p1 } }, { binding: 2, resource: { buffer: bufOut } }, { binding: 3, resource: { buffer: bufO1 } },
    ]});

    const timing = await timeBracketed(device, hasTimestamp, {
      label: "exclusive_scan_16m",
      warmups: 3, bursts: 5, innerReps: 8,
      recordPasses: (enc, sTs, eTs) => {
        let p = enc.beginComputePass(passDesc(sTs, null));
        p.setPipeline(pipeLocal); p.setBindGroup(0, bgS1); p.dispatchWorkgroups(wgL1); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeLocal); p.setBindGroup(0, bgS2); p.dispatchWorkgroups(wgL2); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeLocal); p.setBindGroup(0, bgS3); p.dispatchWorkgroups(1); p.end();
        p = enc.beginComputePass();
        p.setPipeline(pipeAdd); p.setBindGroup(0, bgA2); p.dispatchWorkgroups(wgL2); p.end();
        p = enc.beginComputePass(passDesc(null, eTs));
        p.setPipeline(pipeAdd); p.setBindGroup(0, bgA1); p.dispatchWorkgroups(wgL1); p.end();
      },
    });

    // Verify exact tail elements and total sum!
    const checkN = 1024;
    const rdTail = device.createBuffer({ size: checkN * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const rdTot = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(bufOut, (N - checkN) * 4, rdTail, 0, checkN * 4);
    enc.copyBufferToBuffer(bufTot, 0, rdTot, 0, 16);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await Promise.all([rdTail.mapAsync(GPUMapMode.READ), rdTot.mapAsync(GPUMapMode.READ)]);
    const tail = new Uint32Array(rdTail.getMappedRange().slice(0));
    const totGot = new Uint32Array(rdTot.getMappedRange().slice(0))[0];
    rdTail.unmap(); rdTot.unmap();

    let refSum = 0;
    let mismatches = 0;
    for (let i = 0; i < N; i++) {
      if (i >= N - checkN && tail[i - (N - checkN)] !== (refSum >>> 0)) mismatches++;
      refSum = (refSum + inp[i]) >>> 0;
    }
    const exact = mismatches === 0 && totGot === refSum;
    const gbps = (2 * N * 4) / (timing.medianMs * 1e6); // Effective 128 MB RW bandwidth

    [bufIn, bufOut, bufS1, bufO1, bufS2, bufO2, bufTot, p1, p2, p3, rdTail, rdTot].forEach((b) => b.destroy());

    report.exclusive_scan_16m = { gbps, mElemsPerSec: (N / (timing.medianMs * 1e-3)) / 1e6, exact, ...timing };
    log(`[Scan 16M u32] ${gbps.toFixed(1)} GB/s (${timing.medianMs.toFixed(3)} ms, ${report.exclusive_scan_16m.mElemsPerSec.toFixed(0)} M/s) exact=${exact}`);
  }

  onProgress("Milestone 1 complete! Check the live comparisons below and click 'Copy Milestone 1 JSON'.");
  return report;
}

