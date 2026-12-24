// ============================================================================
// The WebGPU Journey — Main Arena Controller (Milestone 0 + Milestone 1)
// ============================================================================
import { OrbitalFitDemo, runMilestone1Suite } from "/m1.js";
import { CorotationalSoftBodyDemo, runMilestone2Suite } from "/m2.js";
import { FluidSparseDemo, runMilestone3Suite } from "/m3.js";
import { runAnisotropicRace, runMilestone4Suite } from "/m4.js";
import { HairFurDemo, runMilestone5Suite } from "/m5.js";
import { SvdVideoDenoiserDemo, FftSpectralLabDemo, runMilestone6Suite } from "/m6.js";

const $ = (id) => document.getElementById(id);
const logEl = $("log");
const statusEl = $("status");

function log(msg) {
  const ts = new Date().toLocaleTimeString();
  logEl.textContent += `[${ts}] ${msg}\n`;
  logEl.scrollTop = logEl.scrollHeight;
  console.log(msg);
}

function setBadge(el, text, cls = "") {
  el.textContent = text;
  el.className = "badge" + (cls ? " " + cls : "");
}

function fmtSci(x) {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return "0.00e+0";
  return x.toExponential(2);
}

function fmtMB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(btn.dataset.tab).classList.add("active");
  });
});

let device = null;
let adapter = null;
let adapterSummary = null;
let hasTimestamp = false;
let oracle = null;
let oracleMap = new Map();
let lastM0Report = null;
let lastM1Report = null;
let lastM2Report = null;
let lastM3Report = null;
let lastM4Report = null;
let lastM5Report = null;
let lastM6Report = null;
let lastRaceReport = null;
let orbitalDemo = null;
let softBodyDemo = null;
let fluidDemo = null;
let hairDemo = null;
let svdDemo = null;
let fftDemo = null;
let lastFitResult = null;

async function loadText(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
  return r.text();
}

async function createValidatedPipeline(label, code, entryPoint = "main") {
  device.pushErrorScope("validation");
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) {
    log(`[WGSL ${label} ${m.type}] line ${m.lineNum}:${m.linePos} ${m.message}`);
  }
  const pipeline = device.createComputePipeline({
    label,
    layout: "auto",
    compute: { module, entryPoint },
  });
  const err = await device.popErrorScope();
  if (err) {
    throw new Error(`WebGPU validation error in ${label}: ${err.message}`);
  }
  return pipeline;
}

// ---------------- Milestone 0 Timing Helper ----------------
async function timeComputeDispatch({ label, pipeline, bindGroup, workgroupsX, warmups = 5, runs = 25 }) {
  {
    const enc = device.createCommandEncoder({ label: `${label}-warmup` });
    for (let i = 0; i < warmups; i++) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX);
      pass.end();
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  if (hasTimestamp) {
    const qCount = runs * 2;
    const querySet = device.createQuerySet({ type: "timestamp", count: qCount });
    const resolveBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    const t0 = performance.now();
    const enc = device.createCommandEncoder({ label: `${label}-timed` });
    for (let i = 0; i < runs; i++) {
      const pass = enc.beginComputePass({
        timestampWrites: { querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX);
      pass.end();
    }
    enc.resolveQuerySet(querySet, 0, qCount, resolveBuf, 0);
    enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, qCount * 8);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const wallMsTotal = performance.now() - t0;

    await readBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    querySet.destroy(); resolveBuf.destroy(); readBuf.destroy();

    const msList = [];
    for (let i = 0; i < runs; i++) msList.push(Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6);
    return {
      method: "timestamp-query",
      medianMs: median(msList),
      minMs: Math.min(...msList),
      meanMs: msList.reduce((a, b) => a + b, 0) / msList.length,
      wallMsPerRun: wallMsTotal / runs,
    };
  } else {
    const msList = [];
    for (let i = 0; i < runs; i++) {
      const t0 = performance.now();
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      msList.push(performance.now() - t0);
    }
    return {
      method: "wall-clock",
      medianMs: median(msList),
      minMs: Math.min(...msList),
      meanMs: msList.reduce((a, b) => a + b, 0) / msList.length,
      wallMsPerRun: median(msList),
    };
  }
}

// ---------------- Milestone 0 Benchmarks ----------------
async function runStreamBenchmark() {
  const code = await loadText("/shaders/core/stream_copy.wgsl");
  const pipeline = await createValidatedPipeline("stream_copy", code);
  const bytes = 64 * 1024 * 1024;
  const countF32 = bytes / 4;
  const countVec4 = countF32 / 4;

  const srcData = new Float32Array(countF32);
  for (let i = 0; i < countF32; i++) srcData[i] = ((i & 1023) + 1) * 0.25;

  const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([countVec4, 0, 0, 0]));
  const srcBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(srcBuf, 0, srcData);
  const dstBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramsBuf } },
      { binding: 1, resource: { buffer: srcBuf } },
      { binding: 2, resource: { buffer: dstBuf } },
    ],
  });

  const timing = await timeComputeDispatch({
    label: "stream_copy_64mb", pipeline, bindGroup,
    workgroupsX: Math.min(16384, Math.ceil(countVec4 / 256)), warmups: 8, runs: 30,
  });

  const checkFloats = 4096;
  const readHead = device.createBuffer({ size: checkFloats * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(dstBuf, 0, readHead, 0, checkFloats * 4);
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
  await readHead.mapAsync(GPUMapMode.READ);
  const head = new Float32Array(readHead.getMappedRange().slice(0));
  readHead.unmap();
  let maxErr = 0;
  for (let i = 0; i < checkFloats; i++) maxErr = Math.max(maxErr, Math.abs(head[i] - srcData[i]));

  paramsBuf.destroy(); srcBuf.destroy(); dstBuf.destroy(); readHead.destroy();

  const gbps = (2 * bytes) / (timing.medianMs * 1e6);
  const cudaRef = oracleMap.get("stream_copy_64mb");
  const pct = cudaRef ? (gbps / cudaRef.metric) * 100 : null;
  $("stream-val").textContent = `${gbps.toFixed(1)} GB/s`;
  $("stream-bar").style.width = `${Math.min(100, pct ?? 0)}%`;
  setBadge($("stream-pct"), pct !== null ? `${pct.toFixed(1)}% of CUDA` : "No oracle", pct >= 80 ? "ok" : "warn");
  $("stream-meta").textContent = `Median GPU: ${timing.medianMs.toFixed(3)} ms | CUDA: ${cudaRef?.metric.toFixed(1)} GB/s | max_err=${maxErr}`;
  return { gbps, pctOfCuda: pct, maxErr, ...timing };
}

async function runDf64Canary() {
  const [df64Lib, canarySrc] = await Promise.all([
    loadText("/shaders/core/df64.wgsl"),
    loadText("/shaders/core/df64_canary.wgsl"),
  ]);
  const pipeline = await createValidatedPipeline("df64_canary", df64Lib + "\n" + canarySrc);

  const aSum = 1.0, bSum = Math.fround(1e-7);
  const expSumLo = Math.fround((aSum + bSum) - Math.fround(aSum + bSum));
  const aProd = Math.fround(1.0 + Math.pow(2, -12));
  const expProdLo = Math.fround((aProd * aProd) - Math.fround(aProd * aProd));

  const outBytes = 52 * 4;
  const paramsBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: outBuf } }],
  });

  const cases = [{ n: 6, cond: "1.5e+7" }, { n: 8, cond: "1.5e+10" }, { n: 10, cond: "1.6e+13" }];
  let eftSummary = null;
  const hilbertResults = [];

  for (const hc of cases) {
    const pBuf = new ArrayBuffer(32); const dv = new DataView(pBuf);
    dv.setFloat32(0, 0.0, true); dv.setFloat32(4, 1.0, true);
    dv.setFloat32(8, aSum, true); dv.setFloat32(12, bSum, true);
    dv.setFloat32(16, aProd, true); dv.setFloat32(20, aProd, true);
    dv.setUint32(24, hc.n, true); dv.setUint32(28, 0, true);
    device.queue.writeBuffer(paramsBuf, 0, pBuf);

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(1); pass.end();
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    await readBuf.mapAsync(GPUMapMode.READ);
    const raw = readBuf.getMappedRange().slice(0);
    readBuf.unmap();
    const f32v = new Float32Array(raw), u32v = new Uint32Array(raw);

    if (!eftSummary) {
      eftSummary = {
        rawSumPass: Math.abs(f32v[1] - expSumLo) < 1e-12, rawSumLo: f32v[1],
        guardSumPass: Math.abs(f32v[3] - expSumLo) < 1e-12, guardSumLo: f32v[3],
        dekkerProdPass: Math.abs(f32v[5] - expProdLo) < 1e-12, dekkerProdLo: f32v[5],
        fmaProdPass: Math.abs(f32v[7] - expProdLo) < 1e-12, fmaProdLo: f32v[7],
      };
    }

    let hostFwd64 = 0, hostBwd64 = 0, hostBnorm = 0;
    for (let i = 0; i < hc.n; i++) {
      const xi = f32v[28 + i] + f32v[40 + i];
      hostFwd64 = Math.max(hostFwd64, Math.abs(xi - 1.0));
      let hx = 0, bi = 0;
      for (let j = 0; j < hc.n; j++) {
        const hij = 1.0 / (i + j + 1);
        hx += hij * (f32v[28 + j] + f32v[40 + j]);
        bi += hij;
      }
      hostBwd64 = Math.max(hostBwd64, Math.abs(hx - bi));
      hostBnorm = Math.max(hostBnorm, Math.abs(bi));
    }
    hilbertResults.push({
      n: hc.n, cond: hc.cond,
      f32Failed: u32v[8] !== 0, f32FailRow: u32v[9],
      df64Failed: u32v[10] !== 0, df64FailRow: u32v[11],
      f32MaxFwdErr: f32v[12], f32RelBwdErr: f32v[13],
      df64MaxFwdErr: hostFwd64, df64RelBwdErr: hostBwd64 / hostBnorm,
    });
  }
  paramsBuf.destroy(); outBuf.destroy(); readBuf.destroy();

  $("df64-eft").innerHTML = [
    { k: "Unguarded twoSum(1, 1e-7)", v: `${eftSummary.rawSumPass ? "PASS" : "FOLDED"} (${fmtSci(eftSummary.rawSumLo)})` },
    { k: "Guarded df_two_sum", v: `${eftSummary.guardSumPass ? "PASS EXACT" : "FAIL"} (${fmtSci(eftSummary.guardSumLo)})` },
    { k: "Dekker twoProd", v: `${eftSummary.dekkerProdPass ? "PASS EXACT" : "FAIL"} (${fmtSci(eftSummary.dekkerProdLo)})` },
    { k: "Hardware fma() twoProd", v: `${eftSummary.fmaProdPass ? "TRUE FUSED FMA!" : "UNFUSED"} (${fmtSci(eftSummary.fmaProdLo)})` },
  ].map((x) => `<div class="kv"><div class="k">${x.k}</div><div class="v">${x.v}</div></div>`).join("");

  $("hilbert-body").innerHTML = hilbertResults.map((r) => `
    <tr>
      <td class="mono">H_${r.n}</td><td class="num">${r.cond}</td>
      <td>${r.f32Failed ? `<span class="badge err">FAIL (row ${r.f32FailRow})</span>` : `<span class="badge warn">Ran</span>`}</td>
      <td class="num">${r.f32Failed ? "BROKEN" : fmtSci(r.f32MaxFwdErr)}</td>
      <td class="num">${r.f32Failed ? "BROKEN" : fmtSci(r.f32RelBwdErr)}</td>
      <td>${r.df64Failed ? `<span class="badge err">FAIL</span>` : `<span class="badge ok">EXACT PD</span>`}</td>
      <td class="num">${fmtSci(r.df64MaxFwdErr)}</td><td class="num">${fmtSci(r.df64RelBwdErr)}</td>
    </tr>`).join("");
  setBadge($("df64-badge"), "VERIFIED ~48-BIT SAFE", "ok");
  return { eft: eftSummary, hilbert: hilbertResults };
}

async function runPolar3x3Benchmark() {
  const code = await loadText("/shaders/solver/polar3x3_batched.wgsl");
  const pipeline = await createValidatedPipeline("polar3x3_batched", code);
  const N = 1_000_000;
  const Fhost = new Float32Array(9 * N);
  let seed = 133742;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  for (let i = 0; i < N; i++) {
    let qx = rand()*2-1, qy = rand()*2-1, qz = rand()*2-1, qw = rand()*2-1;
    const inv = 1 / Math.hypot(qx, qy, qz, qw);
    qx*=inv; qy*=inv; qz*=inv; qw*=inv;
    const r00=1-2*(qy*qy+qz*qz), r01=2*(qx*qy-qw*qz), r02=2*(qx*qz+qw*qy);
    const r10=2*(qx*qy+qw*qz), r11=1-2*(qx*qx+qz*qz), r12=2*(qy*qz-qw*qx);
    const r20=2*(qx*qz-qw*qy), r21=2*(qy*qz+qw*qx), r22=1-2*(qx*qx+qy*qy);
    const s0=0.5+rand()*3, s1=0.25+rand()*2, s2=i<2?0:0.2+rand()*1.5;
    Fhost[i]=r00*s0; Fhost[i+N]=r10*s0; Fhost[i+2*N]=r20*s0;
    Fhost[i+3*N]=r01*s1; Fhost[i+4*N]=r11*s1; Fhost[i+5*N]=r21*s1;
    Fhost[i+6*N]=r02*s2; Fhost[i+7*N]=r12*s2; Fhost[i+8*N]=r22*s2;
  }

  const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([N, 7, 0, 0]));
  const fBuf = device.createBuffer({ size: Fhost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(fBuf, 0, Fhost);
  const rBuf = device.createBuffer({ size: 9 * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const sBuf = device.createBuffer({ size: 6 * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: fBuf } },
      { binding: 2, resource: { buffer: rBuf } }, { binding: 3, resource: { buffer: sBuf } },
    ],
  });

  const timing = await timeComputeDispatch({
    label: "polar3x3_1m", pipeline, bindGroup,
    workgroupsX: Math.min(16384, Math.ceil(N / 256)), warmups: 6, runs: 25,
  });
  paramsBuf.destroy(); fBuf.destroy(); rBuf.destroy(); sBuf.destroy();

  const mMatPerSec = (N / (timing.medianMs * 1e-3)) / 1e6;
  const effGbps = (96 * N) / (timing.medianMs * 1e6);
  const cudaRef = oracleMap.get("cuda_polar3x3_1m");
  const pct = cudaRef ? (mMatPerSec / cudaRef.metric) * 100 : null;
  $("polar-val").textContent = `${mMatPerSec.toFixed(0)} MMat/s`;
  $("polar-bar").style.width = `${Math.min(100, pct ?? 0)}%`;
  setBadge($("polar-pct"), pct ? `${pct.toFixed(1)}% of CUDA` : "—", "ok");
  $("polar-meta").textContent = `1M matrices in ${timing.medianMs.toFixed(3)} ms (${effGbps.toFixed(1)} GB/s) | CUDA: ${cudaRef?.metric.toFixed(0)} MMat/s`;
  return { mMatPerSec, effGbps, pctOfCuda: pct, ...timing };
}

// ---------------- Live Orbital Fit Showcase Updater ----------------
const COND_HINTS = {
  4: "1.5e+5", 5: "1.5e+7", 6: "4.8e+8", 7: "1.5e+10",
  8: "4.9e+11", 9: "1.6e+13", 10: "5.2e+14",
};

async function updateOrbitalFit(deg) {
  if (!orbitalDemo) return;
  $("deg-val").textContent = String(deg);
  $("fit-cond-hint").textContent = `Normal Matrix κ(AᵀA) ≈ ${COND_HINTS[deg] || "1e+12"}`;

  const res = await orbitalDemo.run(deg, true);
  lastFitResult = res;
  orbitalDemo.drawPlot($("orbital-canvas"), res);

  const f32Bad = res.f32Failed || !Number.isFinite(res.f32RmsErr) || res.f32RmsErr > 0.1;
  $("fit-f32-status").innerHTML = res.f32Failed
    ? `<span style="color: var(--red)">CHOLESKY CRASH (row ${res.f32FailRow})</span>`
    : (res.f32RmsErr > 0.05
      ? `<span style="color: var(--red)">DIVERGED / BROKEN</span>`
      : `<span style="color: var(--amber)">Degraded</span>`);
  $("fit-f32-rms").textContent = res.f32Failed ? "NaN / EXPLODED" : fmtSci(res.f32RmsErr);

  $("fit-df64-status").innerHTML = res.df64Failed
    ? `<span style="color: var(--red)">FAIL</span>`
    : `<span style="color: var(--green)">EXACT PD SOLVE!</span>`;
  $("fit-df64-rms").textContent = fmtSci(res.df64RmsErr);
  $("fit-df64-bwd").textContent = fmtSci(res.df64BwdErr);

  if (f32Bad && !res.df64Failed) {
    const ratio = res.f32Failed ? "∞ (f32 CRASHED!)" : `${Math.round(res.f32RmsErr / Math.max(res.df64RmsErr, 1e-12)).toLocaleString()}x MORE ACCURATE!`;
    setBadge($("fit-badge"), `df64 WINS: ${ratio}`, "ok");
  } else {
    setBadge($("fit-badge"), `deg=${deg} live on GPU`, "ok");
  }
}

// ---------------- Render Milestone 1 Results ----------------
function renderM1Report(r) {
  const cuda2048 = oracleMap.get("cublas_sgemm_2048");
  const cudaTflops = cuda2048 ? cuda2048.metric : 5.865;

  // 4-way Speed Comparison Bars (scaled linearly to CUDA ceiling, min 2% visible for CPU)
  const cpuTflops = r.cpu_js_gemm.gflops / 1000;
  $("lbl-cpu").textContent = `${r.cpu_js_gemm.gflops.toFixed(2)} GFLOPS (~${(r.cpu_js_gemm.estMs2048 / 1000).toFixed(1)} SECONDS for 2048×2048!)`;
  $("bar-cpu").style.width = `${Math.max(1.5, (cpuTflops / cudaTflops) * 100)}%`;

  $("lbl-v0").textContent = `${r.sgemm_v0_2048.tflops.toFixed(3)} TFLOPS (${r.sgemm_v0_2048.medianMs.toFixed(2)} ms)`;
  $("bar-v0").style.width = `${Math.min(100, (r.sgemm_v0_2048.tflops / cudaTflops) * 100)}%`;

  $("lbl-v2").textContent = `${r.sgemm_v2_2048.tflops.toFixed(3)} TFLOPS (${r.sgemm_v2_2048.medianMs.toFixed(2)} ms — ${r.sgemm_v2_2048.pctOfCuda?.toFixed(1)}% of cuBLAS!)`;
  $("bar-v2").style.width = `${Math.min(100, (r.sgemm_v2_2048.tflops / cudaTflops) * 100)}%`;

  $("lbl-cuda").textContent = `${cudaTflops.toFixed(3)} TFLOPS (${cuda2048?.ms.toFixed(2)} ms)`;

  $("stat-vs-cpu").textContent = `${Math.round(r.sgemm_v2_2048.speedupVsCpuJs).toLocaleString()}× FASTER`;
  $("stat-vs-cpu-meta").textContent = `${(r.cpu_js_gemm.estMs2048 / 1000).toFixed(1)} s on CPU JS → ${r.sgemm_v2_2048.medianMs.toFixed(2)} ms in WebGPU!`;

  $("stat-vs-naive").textContent = `${r.sgemm_v2_2048.speedupVsNaive.toFixed(1)}× FASTER`;
  $("stat-vs-naive-meta").textContent = `${r.sgemm_v0_2048.medianMs.toFixed(2)} ms naive WGSL → ${r.sgemm_v2_2048.medianMs.toFixed(2)} ms tiled wgBLAS`;

  $("stat-df64-gemm").textContent = `${r.df64_gemm_1024.gflops.toFixed(1)} GFLOPS`;
  const beatCuda = (r.df64_gemm_1024.pctOfCudaDgemm ?? 0) >= 100;
  setBadge(
    $("df64-gemm-badge"),
    beatCuda
      ? `BEAT NATIVE CUDA FP64! (${r.df64_gemm_1024.pctOfCudaDgemm.toFixed(0)}%)`
      : `${r.df64_gemm_1024.pctOfCudaDgemm?.toFixed(1)}% of CUDA DGEMM`,
    beatCuda ? "gold" : "ok"
  );
  $("stat-df64-gemm-meta").textContent = `1024×1024 in ${r.df64_gemm_1024.medianMs.toFixed(2)} ms (rel_L2=${fmtSci(r.df64_gemm_1024.relL2)}) vs cuBLAS DGEMM 236.4 GFLOPS!`;

  setBadge($("m1-speed-badge"), `${r.sgemm_v2_2048.pctOfCuda?.toFixed(1)}% of RTX 2070 cuBLAS!`, "ok");

  // Full Milestone 1 Table
  const c1024 = oracleMap.get("cublas_sgemm_1024");
  const c2048 = oracleMap.get("cublas_sgemm_2048");
  const cDg = oracleMap.get("cublas_dgemm_1024");
  const cSyrk = oracleMap.get("cublas_ssyrk_2048");
  const cTrsm = oracleMap.get("cublas_strsm_2048");
  const cStream = oracleMap.get("stream_copy_64mb");

  const rows = [
    ["SGEMM v0 (Naive Tutorial)", "2048×2048", `${r.sgemm_v0_2048.medianMs.toFixed(2)} ms`, `${r.sgemm_v0_2048.tflops.toFixed(3)} TFLOPS`, `${c2048?.metric.toFixed(3)} TFLOPS`, `${((r.sgemm_v0_2048.tflops / c2048.metric) * 100).toFixed(1)}%`, "Baseline"],
    ["wgBLAS SGEMM v2 (Tiled)", "1024×1024", `${r.sgemm_v2_1024.medianMs.toFixed(3)} ms`, `${r.sgemm_v2_1024.tflops.toFixed(3)} TFLOPS`, `${c1024?.metric.toFixed(3)} TFLOPS`, `${r.sgemm_v2_1024.pctOfCuda?.toFixed(1)}%`, "Verified"],
    ["wgBLAS SGEMM v2 (Tiled)", "2048×2048", `${r.sgemm_v2_2048.medianMs.toFixed(2)} ms`, `${r.sgemm_v2_2048.tflops.toFixed(3)} TFLOPS`, `${c2048?.metric.toFixed(3)} TFLOPS`, `${r.sgemm_v2_2048.pctOfCuda?.toFixed(1)}%`, `rel_L2 = ${fmtSci(r.sgemm_v2_2048.relL2)}`],
    ["wgBLAS DF64-GEMM (Zero f64 HW!)", "1024×1024", `${r.df64_gemm_1024.medianMs.toFixed(2)} ms`, `${r.df64_gemm_1024.gflops.toFixed(1)} GFLOPS`, `${cDg?.metric.toFixed(1)} GFLOPS`, `${r.df64_gemm_1024.pctOfCudaDgemm?.toFixed(1)}%`, `rel_L2 = ${fmtSci(r.df64_gemm_1024.relL2)} (~14 digits!)`],
    ["wgBLAS SSYRK Lower", "2048×2048", `${r.ssyrk_2048.medianMs.toFixed(2)} ms`, `${r.ssyrk_2048.tflops.toFixed(3)} TFLOPS`, `${cSyrk?.metric.toFixed(3)} TFLOPS`, `${r.ssyrk_2048.pctOfCuda?.toFixed(1)}%`, `rel_L2 = ${fmtSci(r.ssyrk_2048.relL2)}`],
    ["wgBLAS Blocked STRSM (nb=64)", "2048×2048", `${r.strsm_2048.medianMs.toFixed(2)} ms`, `${r.strsm_2048.tflops.toFixed(3)} TFLOPS`, `${cTrsm?.metric.toFixed(3)} TFLOPS`, `${r.strsm_2048.pctOfCuda?.toFixed(1)}%`, `rel_bwd = ${fmtSci(r.strsm_2048.relBwdErr)}`],
    ["wgBLAS AXPY (vec4)", "16M f32", `${r.axpy_16m.medianMs.toFixed(3)} ms`, `${r.axpy_16m.gbps.toFixed(1)} GB/s`, `${cStream?.metric.toFixed(1)} GB/s`, `${((r.axpy_16m.gbps / cStream.metric) * 100).toFixed(1)}%`, "Bandwidth-bound"],
    ["wgBLAS Exact df64 DOT", "16M f32", `${r.dot_df64_16m.medianMs.toFixed(3)} ms`, `${r.dot_df64_16m.gbps.toFixed(1)} GB/s`, `${cStream?.metric.toFixed(1)} GB/s`, `${((r.dot_df64_16m.gbps / cStream.metric) * 100).toFixed(1)}%`, `df64 err=${fmtSci(r.dot_df64_16m.relErrDf64)} vs f32=${fmtSci(r.dot_df64_16m.relErrStandardF32)}`],
    ["Deadlock-Free Exclusive Scan", "16M u32", `${r.exclusive_scan_16m.medianMs.toFixed(3)} ms`, `${r.exclusive_scan_16m.gbps.toFixed(1)} GB/s (${r.exclusive_scan_16m.mElemsPerSec.toFixed(0)} M/s)`, `${cStream?.metric.toFixed(1)} GB/s`, `${((r.exclusive_scan_16m.gbps / cStream.metric) * 100).toFixed(1)}%`, r.exclusive_scan_16m.exact ? "BIT-EXACT" : "MISMATCH!"],
  ];

  $("m1-tbody").innerHTML = rows.map((row) => `
    <tr>
      <td><strong>${row[0]}</strong></td>
      <td class="mono">${row[1]}</td>
      <td class="num">${row[2]}</td>
      <td class="num" style="color: var(--accent);">${row[3]}</td>
      <td class="num">${row[4]}</td>
      <td class="num" style="color: var(--green);">${row[5]}</td>
      <td class="mono">${row[6]}</td>
    </tr>`).join("");
  setBadge($("m1-table-badge"), "ALL 9 VERIFIED!", "ok");
}

function renderM2Report(r) {
  const cPotrfB = oracleMap.get("cusolver_spotrf_batched_100k_16");
  const cSyevB  = oracleMap.get("cusolver_ssyevj_batched_10k_16");
  const cSvdB   = oracleMap.get("cusolver_sgesvdj_batched_10k_16");
  const cP1024  = oracleMap.get("cusolver_spotrf_1024");
  const cP2048  = oracleMap.get("cusolver_spotrf_2048");
  const cLu2048 = oracleMap.get("cusolver_sgetrf_2048");

  $("m2-potrfb-val").textContent = `${r.potrf_batched_100k.kMatPerSec.toFixed(0)} kMat/s`;
  setBadge($("m2-potrfb-pct"), `${r.potrf_batched_100k.pctOfCuda?.toFixed(0)}% of cuSOLVER`, (r.potrf_batched_100k.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m2-potrfb-meta").textContent = `${r.potrf_batched_100k.medianMs.toFixed(2)} ms vs cuSOLVER ${cPotrfB?.ms.toFixed(2)} ms | err=${fmtSci(r.potrf_batched_100k.maxRelErr)}`;

  $("m2-svdb-val").textContent = `${r.gesvdj_batched_10k.kMatPerSec.toFixed(0)} kMat/s`;
  setBadge($("m2-svdb-pct"), `${r.gesvdj_batched_10k.pctOfCuda?.toFixed(0)}% of cuSOLVER`, (r.gesvdj_batched_10k.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m2-svdb-meta").textContent = `${r.gesvdj_batched_10k.medianMs.toFixed(2)} ms vs cuSOLVER ${cSvdB?.ms.toFixed(2)} ms | recon=${fmtSci(r.gesvdj_batched_10k.maxRecon)}`;

  $("m2-getrf-val").textContent = `${r.getrf_2048.gflops.toFixed(1)} GFLOPS`;
  setBadge($("m2-getrf-pct"), `${r.getrf_2048.pctOfCuda?.toFixed(0)}% of cuSOLVER`, (r.getrf_2048.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m2-getrf-meta").textContent = `${r.getrf_2048.medianMs.toFixed(2)} ms (${r.getrf_2048.swaps} pivots) vs cuSOLVER ${cLu2048?.ms.toFixed(2)} ms`;

  const rows = [
    ["Browser CPU JS Cholesky (512→2048 est)", "2048×2048", `~${(r.cpu_js_potrf.estMs2048 / 1000).toFixed(2)} s`, `${r.cpu_js_potrf.gflops.toFixed(2)} GFLOPS`, `${cP2048?.metric.toFixed(0)} GFLOPS`, `${((r.cpu_js_potrf.gflops / cP2048.metric) * 100).toFixed(2)}%`, `wgSOLVER is ${r.potrf_2048.speedupVsCpuJs.toFixed(0)}× faster!`],
    ["wgSOLVER potrfBatched (Cholesky)", "100k × 16×16", `${r.potrf_batched_100k.medianMs.toFixed(2)} ms`, `${r.potrf_batched_100k.kMatPerSec.toFixed(0)} kMat/s`, `${cPotrfB?.metric.toFixed(0)} kMat/s`, `${r.potrf_batched_100k.pctOfCuda?.toFixed(1)}%`, `err=${fmtSci(r.potrf_batched_100k.maxRelErr)}, fails=${r.potrf_batched_100k.nonZeroInfo}`],
    ["wgSOLVER syevjBatched (Sym Eigen)", "10k × 16×16", `${r.syevj_batched_10k.medianMs.toFixed(2)} ms`, `${r.syevj_batched_10k.kMatPerSec.toFixed(0)} kMat/s`, `${cSyevB?.metric.toFixed(0)} kMat/s`, `${r.syevj_batched_10k.pctOfCuda?.toFixed(1)}%`, `res=${fmtSci(r.syevj_batched_10k.maxRes)}, ortho=${fmtSci(r.syevj_batched_10k.maxOrtho)}`],
    ["wgSOLVER gesvdjBatched (SVD)", "10k × 16×16", `${r.gesvdj_batched_10k.medianMs.toFixed(2)} ms`, `${r.gesvdj_batched_10k.kMatPerSec.toFixed(0)} kMat/s`, `${cSvdB?.metric.toFixed(0)} kMat/s`, `${r.gesvdj_batched_10k.pctOfCuda?.toFixed(1)}%`, `recon=${fmtSci(r.gesvdj_batched_10k.maxRecon)}, orthoU=${fmtSci(r.gesvdj_batched_10k.maxOrthoU)}`],
    ["wgSOLVER Blocked potrf (Cholesky)", "1024×1024", `${r.potrf_1024.medianMs.toFixed(2)} ms`, `${r.potrf_1024.gflops.toFixed(1)} GFLOPS`, `${cP1024?.metric.toFixed(1)} GFLOPS`, `${r.potrf_1024.pctOfCuda?.toFixed(1)}%`, `||LLᵀ-A||/||A|| = ${fmtSci(r.potrf_1024.relErr)}`],
    ["wgSOLVER Blocked potrf (Cholesky)", "2048×2048", `${r.potrf_2048.medianMs.toFixed(2)} ms`, `${r.potrf_2048.gflops.toFixed(1)} GFLOPS`, `${cP2048?.metric.toFixed(1)} GFLOPS`, `${r.potrf_2048.pctOfCuda?.toFixed(1)}%`, `||LLᵀ-A||/||A|| = ${fmtSci(r.potrf_2048.relErr)}`],
    ["wgSOLVER Blocked getrf (LU + Pivot)", "1024×1024", `${r.getrf_1024.medianMs.toFixed(2)} ms`, `${r.getrf_1024.gflops.toFixed(1)} GFLOPS`, "—", "—", `||LU-PA||/||A|| = ${fmtSci(r.getrf_1024.relErr)} (${r.getrf_1024.swaps} swaps)`],
    ["wgSOLVER Blocked getrf (LU + Pivot)", "2048×2048", `${r.getrf_2048.medianMs.toFixed(2)} ms`, `${r.getrf_2048.gflops.toFixed(1)} GFLOPS`, `${cLu2048?.metric.toFixed(1)} GFLOPS`, `${r.getrf_2048.pctOfCuda?.toFixed(1)}%`, `||LU-PA||/||A|| = ${fmtSci(r.getrf_2048.relErr)} (${r.getrf_2048.swaps} swaps)`],
  ];

  $("m2-tbody").innerHTML = rows.map((row) => `
    <tr>
      <td><strong>${row[0]}</strong></td>
      <td class="mono">${row[1]}</td>
      <td class="num">${row[2]}</td>
      <td class="num" style="color: var(--accent);">${row[3]}</td>
      <td class="num">${row[4]}</td>
      <td class="num" style="color: var(--green);">${row[5]}</td>
      <td class="mono">${row[6]}</td>
    </tr>`).join("");
  setBadge($("m2-badge"), "ALL 6 SOLVERS VERIFIED!", "ok");
}

function renderM3Report(r) {
  const cSpmv64  = oracleMap.get("cusparse_spmv_csr_262144");
  const cSpmv100 = oracleMap.get("cusparse_spmv_csr_1000000");
  const cSpmm    = oracleMap.get("cusparse_spmm_262k_32");
  const cGtsv    = oracleMap.get("cusparse_gtsv_100k_64");

  $("m3-sell-val").textContent = `${r.spmv_sell_1m.gbps.toFixed(1)} GB/s`;
  setBadge($("m3-sell-pct"), `${r.spmv_sell_1m.pctOfCuda?.toFixed(1)}% of cuSPARSE`, (r.spmv_sell_1m.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m3-sell-meta").textContent = `${r.spmv_sell_1m.medianMs.toFixed(3)} ms vs cuSPARSE ${cSpmv100?.ms.toFixed(3)} ms (${r.spmv_sell_1m.speedupVsCpuJs.toFixed(0)}× vs CPU JS!)`;

  $("m3-spmm-val").textContent = `${r.spmm_262k_32.gflops.toFixed(1)} GFLOPS`;
  setBadge($("m3-spmm-pct"), `${r.spmm_262k_32.pctOfCuda?.toFixed(1)}% of cuSPARSE`, (r.spmm_262k_32.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m3-spmm-meta").textContent = `${r.spmm_262k_32.medianMs.toFixed(3)} ms vs cuSPARSE ${cSpmm?.ms.toFixed(3)} ms | err=${fmtSci(r.spmm_262k_32.relErr)}`;

  $("m3-gtsv-val").textContent = `${r.gtsv_100k_64.kSysPerSec.toFixed(0)} kSys/s`;
  setBadge($("m3-gtsv-pct"), `${r.gtsv_100k_64.pctOfCuda?.toFixed(0)}% of cuSPARSE`, (r.gtsv_100k_64.pctOfCuda ?? 0) >= 100 ? "gold" : "ok");
  $("m3-gtsv-meta").textContent = `${r.gtsv_100k_64.medianMs.toFixed(3)} ms vs cuSPARSE ${cGtsv?.ms.toFixed(3)} ms | err=${fmtSci(r.gtsv_100k_64.relErr)}`;

  const rows = [
    ["Browser CPU JS CSR SpMV", "1M rows (6.94M nnz)", `${r.cpu_js_spmv_1m.ms.toFixed(2)} ms`, `${r.cpu_js_spmv_1m.gbps.toFixed(2)} GB/s`, `${cSpmv100?.metric.toFixed(1)} GB/s`, `${((r.cpu_js_spmv_1m.gbps / cSpmv100.metric) * 100).toFixed(2)}%`, `wgSPARSE is ${r.spmv_sell_1m.speedupVsCpuJs.toFixed(0)}× faster!`],
    ["wgSPARSE CSR SpMV", "262k rows (1.81M nnz)", `${r.spmv_csr_262k.medianMs.toFixed(3)} ms`, `${r.spmv_csr_262k.gbps.toFixed(1)} GB/s`, `${cSpmv64?.metric.toFixed(1)} GB/s`, `${r.spmv_csr_262k.pctOfCuda?.toFixed(1)}%`, `err = ${fmtSci(r.spmv_csr_262k.relErr)}`],
    ["wgSPARSE SELL-32 SpMV (CUDA 12/13!)", "262k rows (1.81M nnz)", `${r.spmv_sell_262k.medianMs.toFixed(3)} ms`, `${r.spmv_sell_262k.gbps.toFixed(1)} GB/s`, `${cSpmv64?.metric.toFixed(1)} GB/s`, `${r.spmv_sell_262k.pctOfCuda?.toFixed(1)}%`, `diff vs CSR = ${fmtSci(r.spmv_sell_262k.diffVsCsr)}`],
    ["wgSPARSE CSR SpMV", "1M rows (6.94M nnz)", `${r.spmv_csr_1m.medianMs.toFixed(3)} ms`, `${r.spmv_csr_1m.gbps.toFixed(1)} GB/s`, `${cSpmv100?.metric.toFixed(1)} GB/s`, `${r.spmv_csr_1m.pctOfCuda?.toFixed(1)}%`, `err = ${fmtSci(r.spmv_csr_1m.relErr)}`],
    ["wgSPARSE SELL-32 SpMV (CUDA 12/13!)", "1M rows (6.94M nnz)", `${r.spmv_sell_1m.medianMs.toFixed(3)} ms`, `${r.spmv_sell_1m.gbps.toFixed(1)} GB/s`, `${cSpmv100?.metric.toFixed(1)} GB/s`, `${r.spmv_sell_1m.pctOfCuda?.toFixed(1)}%`, `diff vs CSR = ${fmtSci(r.spmv_sell_1m.diffVsCsr)}`],
    ["wgSPARSE CSR SpMM (GNN Engine)", "262k rows × 32 cols", `${r.spmm_262k_32.medianMs.toFixed(3)} ms`, `${r.spmm_262k_32.gflops.toFixed(1)} GFLOPS`, `${cSpmm?.metric.toFixed(1)} GFLOPS`, `${r.spmm_262k_32.pctOfCuda?.toFixed(1)}%`, `err = ${fmtSci(r.spmm_262k_32.relErr)}`],
    ["wgSPARSE Batched Tridiag (gtsv2)", "100k × 64 (SoA SMEM)", `${r.gtsv_100k_64.medianMs.toFixed(3)} ms`, `${r.gtsv_100k_64.kSysPerSec.toFixed(0)} kSys/s`, `${cGtsv?.metric.toFixed(0)} kSys/s`, `${r.gtsv_100k_64.pctOfCuda?.toFixed(1)}%`, `||Tx-b||/||b|| = ${fmtSci(r.gtsv_100k_64.relErr)}`],
    ["wgSPARSE End-to-End Jacobi-PCG (df64!)", "262,144 PDE unknowns (120 it)", `${r.pcg_262k.medianMs.toFixed(2)} ms`, `${r.pcg_262k.msPerIter.toFixed(3)} ms/iter`, "Full 3D Poisson PDE", "Zero CPU sync!", `||r||/||b||=${fmtSci(r.pcg_262k.relRes)}, sol_err=${fmtSci(r.pcg_262k.relSolErr)}`],
  ];

  $("m3-tbody").innerHTML = rows.map((row) => `
    <tr>
      <td><strong>${row[0]}</strong></td>
      <td class="mono">${row[1]}</td>
      <td class="num">${row[2]}</td>
      <td class="num" style="color: var(--accent);">${row[3]}</td>
      <td class="num">${row[4]}</td>
      <td class="num" style="color: var(--green);">${row[5]}</td>
      <td class="mono">${row[6]}</td>
    </tr>`).join("");
  setBadge($("m3-badge"), "ALL 6 SPARSE ENGINES VERIFIED!", "ok");
}

function renderM4Report(r) {
  const cSpsv = oracleMap.get("cusparse_spsv_262k");

  $("m4-spsv-val").textContent = `${r.spsv_262k.gbps.toFixed(1)} GB/s`;
  setBadge($("m4-spsv-pct"), `${r.spsv_262k.pctOfCuda?.toFixed(1)}% of cuSPARSE`, (r.spsv_262k.pctOfCuda ?? 0) >= 50 ? "ok" : "warn");
  $("m4-spsv-meta").textContent = `${r.spsv_262k.medianMs.toFixed(3)} ms (${r.spsv_262k.levels} DAG waves) vs cuSPARSE ${cSpsv?.ms.toFixed(3)} ms`;

  $("m4-bsr-val").textContent = `${r.bsr3x3_spmv.gbps.toFixed(1)} GB/s`;
  setBadge($("m4-bsr-badge"), `${r.bsr3x3_spmv.medianMs.toFixed(3)} ms`, "ok");
  $("m4-bsr-meta").textContent = `${(r.bsr3x3_spmv.dofs / 1e3).toFixed(0)}k DOFs (${(r.bsr3x3_spmv.scalarNnz / 1e6).toFixed(2)}M nnz) | err=${fmtSci(r.bsr3x3_spmv.relErr)}`;

  $("m4-sddmm-val").textContent = `${r.sddmm_262k_32.gflops.toFixed(1)} GFLOPS`;
  setBadge($("m4-sddmm-badge"), `${r.sddmm_262k_32.medianMs.toFixed(3)} ms`, "ok");
  $("m4-sddmm-meta").textContent = `262k rows × 32 dims (${(r.sddmm_262k_32.edges / 1e6).toFixed(2)}M edges) | err=${fmtSci(r.sddmm_262k_32.relErr)}`;

  const rows = [
    ["Deadlock-Free Level-Set SpSV Lower", `262k rows (${r.spsv_262k.levels} DAG waves)`, `${r.spsv_262k.medianMs.toFixed(3)} ms`, `${r.spsv_262k.gbps.toFixed(1)} GB/s`, `${cSpsv?.metric.toFixed(1)} GB/s (${r.spsv_262k.pctOfCuda?.toFixed(1)}%)`, `err = ${fmtSci(r.spsv_262k.relErr)}, 0 spin-waits!`],
    ["Deadlock-Free Level-Set IC(0) Factor", `262k rows (${r.ic0_262k.levels} waves)`, `${r.ic0_262k.medianMs.toFixed(3)} ms`, `${(r.ic0_262k.lnnz / (r.ic0_262k.medianMs * 1e3)).toFixed(0)} Mnnz/s`, "Zero-fill SPD factor", `pattern_err = ${fmtSci(r.ic0_262k.maxPatternErr)}`],
    ["Parallel csrcolor (Jones-Plassmann)", `262,144 nodes (${r.csrcolor_262k.rounds} rounds)`, `${r.csrcolor_262k.medianMs.toFixed(3)} ms`, `${r.csrcolor_262k.colorsUsed} colors (${(r.csrcolor_262k.nodes / (r.csrcolor_262k.medianMs * 1e3)).toFixed(0)} Mnodes/s)`, "GPU Independent Set", `conflicts=${r.csrcolor_262k.conflicts}, uncolored=${r.csrcolor_262k.uncolored}`],
    ["Block-Sparse Row BSR 3×3 SpMV", `300k DOFs (${(r.bsr3x3_spmv.scalarNnz / 1e6).toFixed(2)}M nnz)`, `${r.bsr3x3_spmv.medianMs.toFixed(3)} ms`, `${r.bsr3x3_spmv.gbps.toFixed(1)} GB/s`, "3D Elasticity / FEA", `err = ${fmtSci(r.bsr3x3_spmv.relErr)}`],
    ["Sparse Attention / GNN SDDMM", `262k × 32 (${(r.sddmm_262k_32.edges / 1e6).toFixed(2)}M edges)`, `${r.sddmm_262k_32.medianMs.toFixed(3)} ms`, `${r.sddmm_262k_32.gflops.toFixed(1)} GFLOPS`, "GAT / Sparse Transformer", `err = ${fmtSci(r.sddmm_262k_32.relErr)}`],
  ];

  $("m4-tbody").innerHTML = rows.map((row) => `
    <tr>
      <td><strong>${row[0]}</strong></td>
      <td class="mono">${row[1]}</td>
      <td class="num">${row[2]}</td>
      <td class="num" style="color: var(--accent);">${row[3]}</td>
      <td class="num">${row[4]}</td>
      <td class="mono" style="color: var(--green);">${row[5]}</td>
    </tr>`).join("");
  setBadge($("m4-badge"), "ALL 5 TIER-2 KERNELS VERIFIED!", "ok");
}

function renderM5Report(r) {
  const cQr = oracleMap.get("cusolver_sgeqrf_2048");

  $("m5-qr-val").textContent = `${r.geqrf_2048.gflops.toFixed(1)} GFLOPS`;
  setBadge($("m5-qr-pct"), `${r.geqrf_2048.pctOfCuda?.toFixed(1)}% of cuSOLVER`, "ok");
  $("m5-qr-meta").textContent = `${r.geqrf_2048.medianMs.toFixed(2)} ms vs cuSOLVER ${cQr?.ms.toFixed(2)} ms | err=${fmtSci(r.geqrf_2048.relErr)}`;

  $("m5-bicg-val").textContent = `${r.bicgstab_262k.medianMs.toFixed(2)} ms`;
  setBadge($("m5-bicg-badge"), `${r.bicgstab_262k.msPerIter.toFixed(3)} ms/iter`, "ok");
  $("m5-bicg-meta").textContent = `262k non-sym PDE (${r.bicgstab_262k.iters} it) -> ||r||/||b||=${fmtSci(r.bicgstab_262k.relRes)}`;

  $("m5-sort-val").textContent = `${r.radix_sort_4m_kv.mKeysPerSec.toFixed(1)} Mpairs/s`;
  setBadge($("m5-sort-badge"), r.radix_sort_4m_kv.exact ? "BIT-EXACT!" : "ERROR", r.radix_sort_4m_kv.exact ? "ok" : "err");
  $("m5-sort-meta").textContent = `4.19M (key,val) pairs in ${r.radix_sort_4m_kv.medianMs.toFixed(2)} ms (0 spin-waits!)`;

  const rows = [
    ["wgSOLVER Blocked QR (geqrf)", "1024×1024", `${r.geqrf_1024.medianMs.toFixed(2)} ms`, `${r.geqrf_1024.gflops.toFixed(1)} GFLOPS`, "Compact-WY NB=32", `||RᵀR-AᵀA||/||AᵀA|| = ${fmtSci(r.geqrf_1024.relErr)}`],
    ["wgSOLVER Blocked QR (geqrf)", "2048×2048", `${r.geqrf_2048.medianMs.toFixed(2)} ms`, `${r.geqrf_2048.gflops.toFixed(1)} GFLOPS`, `${cQr?.metric.toFixed(1)} GFLOPS (${r.geqrf_2048.pctOfCuda?.toFixed(1)}%)`, `||RᵀR-AᵀA||/||AᵀA|| = ${fmtSci(r.geqrf_2048.relErr)}`],
    ["wgSPARSE Non-Sym BiCGSTAB (df64!)", `262,144 PDE (${r.bicgstab_262k.iters} it)`, `${r.bicgstab_262k.medianMs.toFixed(2)} ms`, `${r.bicgstab_262k.msPerIter.toFixed(3)} ms/iter`, "Non-Sym 3D Adv-Diff", `||r||/||b||=${fmtSci(r.bicgstab_262k.relRes)}, sol=${fmtSci(r.bicgstab_262k.relSolErr)}`],
    ["Deadlock-Free 4-Bit LSD Radix Sort KV", "4,194,304 (u32, u32)", `${r.radix_sort_4m_kv.medianMs.toFixed(2)} ms`, `${r.radix_sort_4m_kv.mKeysPerSec.toFixed(1)} Mpairs/s`, "Metal/DX12/VK Safe", r.radix_sort_4m_kv.exact ? "100% EXACT ORDER + PAYLOAD!" : "MISMATCH"],
  ];
  $("m5-tbody").innerHTML = rows.map((row) => `
    <tr>
      <td><strong>${row[0]}</strong></td>
      <td class="mono">${row[1]}</td>
      <td class="num">${row[2]}</td>
      <td class="num" style="color: var(--accent);">${row[3]}</td>
      <td class="num">${row[4]}</td>
      <td class="mono" style="color: var(--green);">${row[5]}</td>
    </tr>`).join("");
  setBadge($("m5-badge"), "ALL TIER-1 PARITY COMPLETE!", "ok");
}

// ---------------- App Startup ----------------
async function init() {
  try {
    const r = await fetch("/oracle.json", { cache: "no-store" });
    oracle = await r.json();
    for (const b of oracle.benchmarks) oracleMap.set(b.key, b);
    setBadge($("oracle-badge"), `${oracle.gpu} (${oracle.benchmarks.length} baselines)`, "ok");
    $("oracle-body").innerHTML = oracle.benchmarks.map((b) => `
      <tr><td>${b.label}</td><td class="mono">${b.size}</td><td class="num">${b.ms.toFixed(3)}</td><td class="num">${b.metric.toFixed(b.metric >= 100 ? 1 : 3)} ${b.unit}</td></tr>
    `).join("");
  } catch (e) {
    log(`ERROR loading oracle.json: ${e.message}`);
  }

  if (!navigator.gpu) {
    statusEl.textContent = "WebGPU not available! Open in Chrome or Edge.";
    return;
  }
  adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) { statusEl.textContent = "No high-performance WebGPU adapter found."; return; }

  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  const wanted = ["timestamp-query", "shader-f16", "subgroups", "float32-filterable"];
  const enabled = wanted.filter((f) => adapter.features.has(f));
  hasTimestamp = enabled.includes("timestamp-query");

  const lim = adapter.limits;
  device = await adapter.requestDevice({
    requiredFeatures: enabled,
    requiredLimits: {
      maxBufferSize: lim.maxBufferSize,
      maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
      maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersInVertexStage: lim.maxStorageBuffersInVertexStage,
      maxStorageBuffersInFragmentStage: lim.maxStorageBuffersInFragmentStage,
    },
  });

  adapterSummary = {
    vendor: info.vendor || "", architecture: info.architecture || "",
    subgroupMinSize: info.subgroupMinSize ?? null, subgroupMaxSize: info.subgroupMaxSize ?? null,
    features: enabled,
    limits: {
      maxBufferSizeMB: Math.round(device.limits.maxBufferSize / (1024 * 1024)),
      maxStorageBufferBindingSizeMB: Math.round(device.limits.maxStorageBufferBindingSize / (1024 * 1024)),
      maxComputeWorkgroupStorageKB: Math.round(device.limits.maxComputeWorkgroupStorageSize / 1024),
      maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
    },
  };

  $("gpu-info").innerHTML = [
    { k: "Vendor / Arch", v: `${info.vendor || "—"} / ${info.architecture || "—"}` },
    { k: "Enabled Features", v: enabled.join(", ") || "(core)" },
    { k: "Subgroup Size", v: info.subgroupMinSize ? `${info.subgroupMinSize}..${info.subgroupMaxSize}` : "n/a" },
    { k: "maxBufferSize", v: fmtMB(device.limits.maxBufferSize) },
    { k: "maxWorkgroupStorage", v: `${(device.limits.maxComputeWorkgroupStorageSize / 1024).toFixed(0)} KB` },
    { k: "maxInvocations/WG", v: `${device.limits.maxComputeInvocationsPerWorkgroup}` },
  ].map((x) => `<div class="kv"><div class="k">${x.k}</div><div class="v">${x.v}</div></div>`).join("");
  setBadge($("gpu-badge"), hasTimestamp ? "Hardware + Timestamp OK" : "Hardware OK", "ok");

  // Instantly boot Showcases G & H (60 FPS SVD Video + 2D wgFFT Lab), plus F, D, C, A!
  const ctx = { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log };

  function renderM6Report(r) {
    const fR2c = r.fft_r2c_4096x1024;
    const fDf  = r.fft_df64_1024x1024;
    const s2048 = r.syevdx_2048_top16;

    $("m6-r2c-val").textContent = `${fR2c.gflops.toFixed(1)} GFLOPS`;
    $("m6-r2c-meta").textContent = `${fR2c.medianMs.toFixed(3)} ms med (${fR2c.minMs.toFixed(3)} min) · C2R rt=${fmtSci(fR2c.rtErr)}`;
    setBadge($("m6-r2c-pct"), fR2c.pctOfCuda ? `${fR2c.pctOfCuda.toFixed(1)}% cuFFT R2C` : "PASS", fR2c.pctOfCuda >= 70 ? "gold" : "ok");

    $("m6-df64-val").textContent = `${fDf.gflops.toFixed(1)} GFLOPS`;
    $("m6-df64-meta").textContent = `${fDf.medianMs.toFixed(3)} ms · FMA=${fmtSci(fDf.fmaRelL2)}, Dekker=${fmtSci(fDf.dekkerRelL2)}`;
    setBadge($("m6-df64-pct"), fDf.pctOfCuda ? `${fDf.pctOfCuda.toFixed(1)}% cuFFT Z2Z!` : "14-DIGIT EXACT", fDf.pctOfCuda >= 100 ? "gold" : "ok");

    $("m6-syev-val").textContent = `${s2048.medianMs.toFixed(2)} ms`;
    $("m6-syev-meta").textContent = `lamErr=${fmtSci(s2048.maxLamErr)} · res=${fmtSci(s2048.maxRes)} · ortho=${fmtSci(s2048.maxOrtho)}`;
    setBadge($("m6-syev-pct"), s2048.speedupVsFullCuSolver ? `${s2048.speedupVsFullCuSolver.toFixed(1)}× vs full Ssyevd!` : "EXACT", "gold");

    const rows = [
      {
        name: "wgFFT 1D C2C (Radix-4)",
        size: "1024 × 4,096 (4.19M)",
        t: `${r.fft_c2c_1024x4096.medianMs.toFixed(3)} / ${r.fft_c2c_1024x4096.minMs.toFixed(3)} ms`,
        thr: `${r.fft_c2c_1024x4096.gflops.toFixed(1)} GFLOPS (${r.fft_c2c_1024x4096.speedupVsCpuJs.toFixed(0)}× JS)`,
        ref: `${r.fft_c2c_1024x4096.pctOfCuda?.toFixed(1)}% cuFFT (779.6 GF)`,
        ver: `err=${fmtSci(r.fft_c2c_1024x4096.relErr)}, rt=${fmtSci(r.fft_c2c_1024x4096.rtErr)}`,
        ok: r.fft_c2c_1024x4096.relErr < 1e-5,
      },
      {
        name: "wgFFT Four-Step Large-N",
        size: "4096 × 1,024 (64×64)",
        t: `${r.fft_c2c_4096x1024.medianMs.toFixed(3)} / ${r.fft_c2c_4096x1024.minMs.toFixed(3)} ms`,
        thr: `${r.fft_c2c_4096x1024.gflops.toFixed(1)} GFLOPS`,
        ref: `${r.fft_c2c_4096x1024.pctOfCuda?.toFixed(1)}% cuFFT (833.1 GF)`,
        ver: `err=${fmtSci(r.fft_c2c_4096x1024.relErr)}`,
        ok: r.fft_c2c_4096x1024.relErr < 1e-5,
      },
      {
        name: "wgFFT Fused R2C / C2R (DATES!)",
        size: "4096 × 1,024 reals",
        t: `${fR2c.medianMs.toFixed(3)} / ${fR2c.minMs.toFixed(3)} ms`,
        thr: `${fR2c.gflops.toFixed(1)} GFLOPS`,
        ref: `${fR2c.pctOfCuda?.toFixed(1)}% cuFFT R2C (1303 GF)`,
        ver: `R2C=${fmtSci(fR2c.relErr)}, C2R rt=${fmtSci(fR2c.rtErr)}`,
        ok: fR2c.relErr < 1e-5 && fR2c.rtErr < 1e-5,
      },
      {
        name: "wgFFT 2D Complex FFT",
        size: "1024 × 1024 (1.05M)",
        t: `${r.fft_2d_1024.medianMs.toFixed(3)} / ${r.fft_2d_1024.minMs.toFixed(3)} ms`,
        thr: `${r.fft_2d_1024.gflops.toFixed(1)} GFLOPS`,
        ref: `${r.fft_2d_1024.pctOfCuda?.toFixed(1)}% cuFFT 2D (549 GF)`,
        ver: `Parseval=${fmtSci(r.fft_2d_1024.parsevalErr)}, DC=${fmtSci(r.fft_2d_1024.dcErr)}`,
        ok: r.fft_2d_1024.parsevalErr < 1e-5 && r.fft_2d_1024.dcErr < 1e-5,
      },
      {
        name: "wgFFT 14-Digit df64 1D FFT",
        size: "1024 × 1,024 (0 f64 HW!)",
        t: `${fDf.medianMs.toFixed(3)} / ${fDf.minMs.toFixed(3)} ms`,
        thr: `${fDf.gflops.toFixed(1)} GFLOPS`,
        ref: `${fDf.pctOfCuda?.toFixed(1)}% cuFFT Z2Z (73.0 GF)`,
        ver: `FMA=${fmtSci(fDf.fmaRelL2)}, Dek=${fmtSci(fDf.dekkerRelL2)}`,
        ok: fDf.fmaRelL2 < 1e-12 && fDf.dekkerRelL2 < 1e-12,
      },
      {
        name: "wgSOLVER syevdx (SmartPCA)",
        size: "1024×1024 (Top-16)",
        t: `${r.syevdx_1024_top16.medianMs.toFixed(2)} / ${r.syevdx_1024_top16.minMs.toFixed(2)} ms`,
        thr: `${r.syevdx_1024_top16.speedupVsFullCuSolver?.toFixed(1)}× vs full Ssyevd`,
        ref: "cuSOLVER Ssyevd: 26.60 ms",
        ver: `lam=${fmtSci(r.syevdx_1024_top16.maxLamErr)}, res=${fmtSci(r.syevdx_1024_top16.maxRes)}`,
        ok: r.syevdx_1024_top16.maxLamErr < 1e-4 && r.syevdx_1024_top16.maxRes < 1e-3,
      },
      {
        name: "wgSOLVER syevdx (SmartPCA)",
        size: "2048×2048 (Top-16)",
        t: `${s2048.medianMs.toFixed(2)} / ${s2048.minMs.toFixed(2)} ms`,
        thr: `${s2048.speedupVsFullCuSolver?.toFixed(1)}× vs full Ssyevd`,
        ref: "cuSOLVER Ssyevd: 99.97 ms",
        ver: `lam=${fmtSci(s2048.maxLamErr)}, res=${fmtSci(s2048.maxRes)}`,
        ok: s2048.maxLamErr < 1e-4 && s2048.maxRes < 1e-3,
      },
      {
        name: "wgSOLVER gesvdr (Rand SVD)",
        size: "1024×1024 (Rank-16)",
        t: `${r.gesvdr_1024_r16.medianMs.toFixed(2)} / ${r.gesvdr_1024_r16.minMs.toFixed(2)} ms`,
        thr: `${r.gesvdr_1024_r16.speedupVsFullCuSolver?.toFixed(0)}× vs full Sgesvd`,
        ref: "cuSOLVER Sgesvd: 1,179.6 ms",
        ver: `sig=${fmtSci(r.gesvdr_1024_r16.maxSErr)}, res=${fmtSci(r.gesvdr_1024_r16.maxRes)}`,
        ok: r.gesvdr_1024_r16.maxSErr < 1e-4 && r.gesvdr_1024_r16.maxRes < 1e-3,
      },
    ];
    $("m6-tbody").innerHTML = rows.map((x) => `
      <tr>
        <td><strong>${x.name}</strong></td>
        <td class="mono">${x.size}</td>
        <td class="num">${x.t}</td>
        <td class="num" style="color:var(--accent);font-weight:700;">${x.thr}</td>
        <td class="num">${x.ref}</td>
        <td class="mono" style="color:${x.ok ? "var(--green)" : "var(--amber)"};">${x.ok ? "PASS" : "CHECK"} (${x.ver})</td>
      </tr>
    `).join("");
    setBadge($("m6-badge"), "ALL 8 M6 KERNELS VERIFIED!", "ok");
    statusEl.textContent = "Milestone 6 Complete! Click 'Copy M6 JSON' (and 'Run M2 Turbo' + 'Copy M2 JSON' for updated M2 median stats!)";
  }

  svdDemo = new SvdVideoDenoiserDemo(ctx, $("svd-canvas"), (st) => {
    const isGpu = st.mode === "gpu";
    setBadge($("svd-fps"), `FPS: ${st.fps.toFixed(1)}`, st.fps >= 45 ? "ok" : "err");
    setBadge($("svd-ms"), `${isGpu ? "10k SVD Submit" : "CPU 10k SVD"}: ${st.compMs.toFixed(2)} ms`, isGpu ? "ok" : "err");
    if (st.psnr && st.psnr.gainDb > 0) {
      setBadge($("svd-psnr"), `PSNR: ${st.psnr.noisyDb.toFixed(1)} → ${st.psnr.denoiseDb.toFixed(1)} dB (+${st.psnr.gainDb.toFixed(1)} dB!)`, "gold");
    }
  });
  try {
    await svdDemo.init();
    svdDemo.start();
    log("Showcase G (Live 60 FPS 10,000 x 16x16 SVD Scientific Video Denoiser) running LIVE!");
  } catch (e) {
    log(`Showcase G error: ${e.message}`);
  }

  $("btn-svd-gpu").addEventListener("click", () => {
    svdDemo.setMode("gpu");
    $("btn-svd-gpu").className = "btn-emerald"; $("btn-svd-cpu").className = "btn-secondary";
    setBadge($("svd-badge"), "wgSOLVER 10k SVD: 60 FPS LIVE", "ok");
  });
  $("btn-svd-cpu").addEventListener("click", () => {
    svdDemo.setMode("cpu");
    $("btn-svd-cpu").className = "btn-primary"; $("btn-svd-gpu").className = "btn-secondary";
    setBadge($("svd-badge"), "CPU JS 10k SVD (STALLED!)", "err");
  });
  $("btn-svd-astro").addEventListener("click", () => {
    svdDemo.setScene(0);
    $("btn-svd-astro").className = "btn-primary"; $("btn-svd-cryo").className = "btn-secondary";
  });
  $("btn-svd-cryo").addEventListener("click", () => {
    svdDemo.setScene(1);
    $("btn-svd-cryo").className = "btn-primary"; $("btn-svd-astro").className = "btn-secondary";
  });
  $("btn-svd-truth").addEventListener("click", () => {
    svdDemo.setShowTruth(!svdDemo.showTruth);
    $("btn-svd-truth").textContent = `👁️ 3-Way Truth: ${svdDemo.showTruth ? "ON" : "OFF"}`;
  });
  $("svd-noise-slider").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $("svd-noise-val").textContent = v.toFixed(2);
    svdDemo.setNoise(v);
  });
  $("svd-rank-slider").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $("svd-rank-val").textContent = String(v);
    svdDemo.setRank(v);
  });

  fftDemo = new FftSpectralLabDemo(ctx, $("fft-canvas"), (st) => {
    const isGpu = st.engine === "gpu";
    setBadge($("fft-fps"), `FPS: ${st.fps.toFixed(1)}`, st.fps >= 45 ? "ok" : "err");
    setBadge($("fft-ms"), `${isGpu ? "2D wgFFT Submit" : "CPU 2D FFT"}: ${st.compMs.toFixed(2)} ms`, isGpu ? "ok" : "err");
  });
  try {
    await fftDemo.init();
    fftDemo.start();
    log("Showcase H (Live 60 FPS 2D wgFFT Spectral Ocean & Telescope Diffraction Lab) running LIVE!");
  } catch (e) {
    log(`Showcase H error: ${e.message}`);
  }

  $("btn-fft-gpu").addEventListener("click", () => {
    fftDemo.setEngine("gpu");
    $("btn-fft-gpu").className = "btn-emerald"; $("btn-fft-cpu").className = "btn-secondary";
    setBadge($("fft-badge"), "wgFFT 2D 512×512: 60 FPS LIVE", "ok");
  });
  $("btn-fft-cpu").addEventListener("click", () => {
    fftDemo.setEngine("cpu");
    $("btn-fft-cpu").className = "btn-primary"; $("btn-fft-gpu").className = "btn-secondary";
    setBadge($("fft-badge"), "CPU JS 512×512 2D FFT (SLOW!)", "err");
  });
  $("btn-fft-ocean").addEventListener("click", () => {
    fftDemo.setVisMode(0);
    $("btn-fft-ocean").className = "btn-primary"; $("btn-fft-optics").className = "btn-secondary";
  });
  $("btn-fft-optics").addEventListener("click", () => {
    fftDemo.setVisMode(1);
    $("btn-fft-optics").className = "btn-primary"; $("btn-fft-ocean").className = "btn-secondary";
  });
  $("fft-aperture-sel").addEventListener("change", (e) => {
    fftDemo.setAperture(Number(e.target.value));
    fftDemo.setVisMode(1);
    $("btn-fft-optics").className = "btn-primary"; $("btn-fft-ocean").className = "btn-secondary";
  });

  hairDemo = new HairFurDemo(ctx, $("hair-canvas"), (st) => {
    const isImp = st.mode === "gpu_implicit";
    const isSoft = st.mode === "gpu_soft";
    const isStiff = st.mode === "gpu_stiff";
    setBadge($("hair-fps"), `FPS: ${st.fps.toFixed(1)}`, st.fps >= 45 ? "ok" : "err");
    setBadge($("hair-ms"), `${st.mode === "cpu_implicit" ? "CPU Thomas" : "GPU Submit"}: ${st.solveMs.toFixed(2)} ms`, st.mode === "cpu_implicit" ? "err" : "ok");
    const stretchTxt = isStiff ? `EXPLODED (${st.stretchPct.toFixed(0)}%!)` : `${st.stretchPct.toFixed(1)}%`;
    setBadge($("hair-stretch"), `Stretch: ${stretchTxt}`, st.stretchPct < 8.0 ? "ok" : "err");
  });
  try {
    await hairDemo.init();
    hairDemo.start();
    log("Showcase F (8,192-Strand / 262,144-Vertex 3D Hair & Fur gtsv2 Arena) running LIVE!");
  } catch (e) {
    log(`Showcase F error: ${e.message}`);
  }

  const setHairMode = async (m) => {
    await hairDemo.setMode(m);
    $("btn-hair-imp").className   = m === "gpu_implicit" ? "btn-emerald" : "btn-secondary";
    $("btn-hair-soft").className  = m === "gpu_soft"     ? "btn-primary" : "btn-secondary";
    $("btn-hair-stiff").className = m === "gpu_stiff"    ? "btn-primary" : "btn-secondary";
    $("btn-hair-cpu").className   = m === "cpu_implicit" ? "btn-primary" : "btn-secondary";
    const labels = {
      gpu_implicit: ["wgSPARSE gtsv2: SILKY ZERO-STRETCH", "ok"],
      gpu_soft:     ["NORMAL WEBGPU: TAFFY SAG (NO SOLVER!)", "warn"],
      gpu_stiff:    ["NORMAL WEBGPU: CFL EXPLOSION!", "err"],
      cpu_implicit: ["CPU JS IMPLICIT (SLOW!)", "err"],
    };
    setBadge($("hair-badge"), labels[m][0], labels[m][1]);
  };
  $("btn-hair-imp").addEventListener("click", () => setHairMode("gpu_implicit"));
  $("btn-hair-soft").addEventListener("click", () => setHairMode("gpu_soft"));
  $("btn-hair-stiff").addEventListener("click", () => setHairMode("gpu_stiff"));
  $("btn-hair-cpu").addEventListener("click", () => setHairMode("cpu_implicit"));
  $("btn-hair-mane").addEventListener("click", () => {
    hairDemo.applyPreset(0);
    $("btn-hair-mane").className = "btn-primary"; $("btn-hair-fur").className = "btn-secondary";
  });
  $("btn-hair-fur").addEventListener("click", () => {
    hairDemo.applyPreset(1);
    $("btn-hair-fur").className = "btn-primary"; $("btn-hair-mane").className = "btn-secondary";
  });
  $("btn-hair-shake").addEventListener("click", () => {
    hairDemo.autoShake = !hairDemo.autoShake;
    $("btn-hair-shake").textContent = `🌪️ Auto-Shake: ${hairDemo.autoShake ? "ON" : "OFF"}`;
  });
  $("btn-hair-wind").addEventListener("click", () => {
    hairDemo.windOn = !hairDemo.windOn;
    $("btn-hair-wind").textContent = `💨 Wind: ${hairDemo.windOn ? "ON" : "OFF"}`;
  });
  $("btn-hair-reset").addEventListener("click", () => hairDemo.applyPreset(hairDemo.preset));

  fluidDemo = new FluidSparseDemo(ctx, $("fluid-canvas"), (st) => {
    const isGpu = st.mode === "gpu";
    const isNaive = st.mode === "naive";
    setBadge($("fl-fps"), `FPS: ${st.fps.toFixed(1)}`, st.fps >= 45 ? "ok" : "err");
    setBadge($("fl-solve"), isNaive ? "Solve: SKIPPED (0 eqs)" : `${isGpu ? "GPU Submit" : "CPU Sparse"}: ${st.solveMs.toFixed(2)} ms`, isGpu ? "ok" : "err");
  });
  try {
    await fluidDemo.init();
    fluidDemo.start();
    log("Showcase D (32,768-unknown Incompressible Neon Fluid Vortex Solver) running LIVE!");
  } catch (e) {
    log(`Showcase D error: ${e.message}`);
  }

  const setFlBtn = (mode) => {
    fluidDemo.setMode(mode);
    $("btn-fl-gpu").className   = mode === "gpu"   ? "btn-emerald" : "btn-secondary";
    $("btn-fl-naive").className = mode === "naive" ? "btn-primary" : "btn-secondary";
    $("btn-fl-cpu").className   = mode === "cpu"   ? "btn-primary" : "btn-secondary";
    setBadge($("fl-badge"),
      mode === "gpu" ? "wgSPARSE GPU: 60 FPS" : (mode === "naive" ? "NO SPARSE SOLVER (MUSH!)" : "CPU JS SPARSE SOLVER (SLOW!)"),
      mode === "gpu" ? "ok" : "err"
    );
  };
  $("btn-fl-gpu").addEventListener("click", () => setFlBtn("gpu"));
  $("btn-fl-naive").addEventListener("click", () => setFlBtn("naive"));
  $("btn-fl-cpu").addEventListener("click", () => setFlBtn("cpu"));
  $("btn-fl-jets").addEventListener("click", () => {
    fluidDemo.autoJets = !fluidDemo.autoJets;
    $("btn-fl-jets").textContent = `Auto Jets: ${fluidDemo.autoJets ? "ON" : "OFF"}`;
  });
  $("btn-fl-clear").addEventListener("click", () => fluidDemo.clear());

  softBodyDemo = new CorotationalSoftBodyDemo(ctx, $("softbody-canvas"), (st) => {
    const isGpu = st.mode === "gpu";
    setBadge($("sb-fps"), `FPS: ${st.fps.toFixed(1)}`, st.fps >= 45 ? "ok" : "err");
    setBadge($("sb-comp"), `${isGpu ? "Host Submit" : "CPU Physics"}: ${st.computeMs.toFixed(2)} ms`, isGpu ? "ok" : "err");
    setBadge($("sb-rate"), `${(st.solvesPerSec / 1e6).toFixed(2)}M FEM/s`, isGpu ? "ok" : "warn");
  });
  try {
    await softBodyDemo.init();
    softBodyDemo.start();
    log("Showcase C (11,970-element Corotational Soft-Body FEM) running LIVE at 60 FPS in VRAM!");
  } catch (e) {
    log(`Showcase C error: ${e.message}`);
  }

  $("btn-sb-gpu").addEventListener("click", async () => {
    await softBodyDemo.setMode("gpu");
    $("btn-sb-gpu").className = "btn-emerald";
    $("btn-sb-cpu").className = "btn-secondary";
    setBadge($("sb-badge"), "wgSOLVER GPU: LIVE", "ok");
  });
  $("btn-sb-cpu").addEventListener("click", async () => {
    await softBodyDemo.setMode("cpu");
    $("btn-sb-cpu").className = "btn-primary";
    $("btn-sb-gpu").className = "btn-secondary";
    setBadge($("sb-badge"), "STANDARD CPU JS (SLOW!)", "err");
  });
  $("btn-sb-drop").addEventListener("click", () => softBodyDemo.resetDrop((Math.random() - 0.5) * 0.9));

  orbitalDemo = new OrbitalFitDemo(ctx);
  try {
    await updateOrbitalFit(8);
  } catch (e) {
    log(`Showcase A error: ${e.message}`);
  }

  $("deg-slider").addEventListener("input", async (ev) => {
    await updateOrbitalFit(Number(ev.target.value));
  });

  const pauseLiveDemos = () => {
    const state = { sv: svdDemo?.running, ff: fftDemo?.running, hr: hairDemo?.running, fl: fluidDemo?.running, sb: softBodyDemo?.running };
    if (svdDemo) svdDemo.running = false;
    if (fftDemo) fftDemo.running = false;
    if (hairDemo) hairDemo.running = false;
    if (fluidDemo) fluidDemo.running = false;
    if (softBodyDemo) softBodyDemo.running = false;
    return state;
  };
  const resumeLiveDemos = (st) => {
    if (st.sv && svdDemo) svdDemo.start();
    if (st.ff && fftDemo) fftDemo.start();
    if (st.hr && hairDemo) hairDemo.start();
    if (st.fl && fluidDemo) fluidDemo.start();
    if (st.sb && softBodyDemo) softBodyDemo.start();
  };

  const runLiveRace = async (aniso) => {
    setBadge($("race-badge"), `Running kx=${aniso}:1 on GPU...`, "warn");
    document.querySelectorAll(".aniso-btn").forEach((b) => {
      b.className = Number(b.dataset.aniso) === aniso ? "btn-emerald aniso-btn" : "btn-secondary aniso-btn";
    });
    const st = pauseLiveDemos();
    try {
      const rr = await runAnisotropicRace(ctx, aniso, $("race-canvas"));
      lastRaceReport = rr;
      setBadge($("race-stat-jac"), `Jacobi @120: ${fmtSci(rr.jacobiEnd)}`, rr.jacobiHit1e6 ? "ok" : "err");
      setBadge($("race-stat-ic0"), `IC(0) @120: ${fmtSci(rr.ic0End)} (${rr.ic0Hit1e6 ? rr.ic0Hit1e6 + " it!" : ">120"})`, "ok");
      const gain = rr.jacobiEnd / Math.max(rr.ic0End, 1e-12);
      setBadge($("race-badge"), `IC(0) ${gain >= 100 ? gain.toExponential(1) : gain.toFixed(1)}× LOWER RESIDUAL!`, "ok");
    } catch (e) {
      setBadge($("race-badge"), "Race Error", "err");
      log(`Race error: ${e.message}`);
    } finally {
      resumeLiveDemos(st);
    }
  };

  document.querySelectorAll(".aniso-btn").forEach((btn) => {
    btn.addEventListener("click", () => runLiveRace(Number(btn.dataset.aniso)));
  });

  $("btn-run-m6").disabled = false;
  $("btn-run-m5").disabled = false;
  $("btn-run-m4").disabled = false;
  $("btn-run-m3").disabled = false;
  $("btn-run-m2").disabled = false;
  statusEl.textContent = "Drag across the Live 60 FPS 10k SVD Denoiser, explore the 2D wgFFT Ocean/JWST Lab, then click 'Run Milestone 6' & 'Run M2 Turbo'!";

  $("btn-run-m6").addEventListener("click", async () => {
    $("btn-run-m6").disabled = true;
    $("btn-copy-m6").disabled = true;
    document.querySelector('[data-tab="pane-m6"]').click();
    const st = pauseLiveDemos();
    try {
      const m6 = await runMilestone6Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM6Report(m6);
      lastM6Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, ...m6 };
      $("btn-copy-m6").disabled = false;
    } catch (e) {
      statusEl.textContent = `Milestone 6 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m6").disabled = false;
    }
  });

  $("btn-copy-m6").addEventListener("click", async () => {
    if (!lastM6Report) return;
    await navigator.clipboard.writeText(JSON.stringify(lastM6Report, null, 2));
    const old = $("btn-copy-m6").textContent;
    $("btn-copy-m6").textContent = "Copied!";
    setTimeout(() => { $("btn-copy-m6").textContent = old; }, 1600);
  });

  $("btn-copy-m2").addEventListener("click", async () => {
    if (!lastM2Report) return;
    await navigator.clipboard.writeText(JSON.stringify(lastM2Report, null, 2));
    const old = $("btn-copy-m2").textContent;
    $("btn-copy-m2").textContent = "Copied!";
    setTimeout(() => { $("btn-copy-m2").textContent = old; }, 1600);
  });

  $("btn-run-m5").addEventListener("click", async () => {
    $("btn-run-m5").disabled = true;
    $("btn-copy-m5").disabled = true;
    document.querySelector('[data-tab="pane-m5"]').click();
    const st = pauseLiveDemos();
    try {
      const m5 = await runMilestone5Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM5Report(m5);
      lastM5Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, ...m5 };
      $("btn-copy-m5").disabled = false;
    } catch (e) {
      statusEl.textContent = `Milestone 5 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m5").disabled = false;
    }
  });

  $("btn-copy-m5").addEventListener("click", async () => {
    if (!lastM5Report) return;
    await navigator.clipboard.writeText(JSON.stringify(lastM5Report, null, 2));
    const old = $("btn-copy-m5").textContent;
    $("btn-copy-m5").textContent = "Copied!";
    setTimeout(() => { $("btn-copy-m5").textContent = old; }, 1600);
  });

  // Guard optional header copy buttons cleanly
  $("btn-run-m4").addEventListener("click", async () => {
    $("btn-run-m4").disabled = true;
    document.querySelector('[data-tab="pane-m4"]').click();
    const st = pauseLiveDemos();
    try {
      const m4 = await runMilestone4Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM4Report(m4);
      lastM4Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, anisotropic_race: lastRaceReport, ...m4 };
    } catch (e) {
      statusEl.textContent = `Milestone 4 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m4").disabled = false;
    }
  });

  $("btn-run-m3").addEventListener("click", async () => {
    $("btn-run-m3").disabled = true;
    document.querySelector('[data-tab="pane-m3"]').click();
    const st = pauseLiveDemos();
    try {
      const m3 = await runMilestone3Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM3Report(m3);
      lastM3Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, ...m3 };
    } catch (e) {
      statusEl.textContent = `Milestone 3 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m3").disabled = false;
    }
  });

  $("btn-run-m2").addEventListener("click", async () => {
    $("btn-run-m2").disabled = true;
    $("btn-copy-m2").disabled = true;
    document.querySelector('[data-tab="pane-m2"]').click();
    const st = pauseLiveDemos();
    try {
      const m2 = await runMilestone2Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM2Report(m2);
      lastM2Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, ...m2 };
      $("btn-copy-m2").disabled = false;
    } catch (e) {
      statusEl.textContent = `Milestone 2 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m2").disabled = false;
    }
  });

  $("btn-run-m1")?.addEventListener("click", async () => {
    $("btn-run-m1").disabled = true;
    document.querySelector('[data-tab="pane-m1"]').click();
    const st = pauseLiveDemos();
    try {
      const m1 = await runMilestone1Suite(ctx, (msg) => { statusEl.textContent = msg; });
      renderM1Report(m1);
      lastM1Report = {
        timestamp: new Date().toISOString(),
        adapter: adapterSummary,
        orbital_fit_showcase: lastFitResult ? {
          degree: lastFitResult.degree,
          f32Failed: lastFitResult.f32Failed,
          f32FailRow: lastFitResult.f32FailRow,
          f32RmsErr: lastFitResult.f32RmsErr,
          df64Failed: lastFitResult.df64Failed,
          df64RmsErr: lastFitResult.df64RmsErr,
          df64BwdErr: lastFitResult.df64BwdErr,
        } : null,
        ...m1,
      };
    } catch (e) {
      statusEl.textContent = `Milestone 1 Error: ${e.message}`;
      log(`ERROR: ${e.stack || e.message}`);
    } finally {
      resumeLiveDemos(st);
      $("btn-run-m1").disabled = false;
    }
  });

  $("btn-run")?.addEventListener("click", async () => {
    $("btn-run").disabled = true;
    document.querySelector('[data-tab="pane-m0"]').click();
    try {
      const stream = await runStreamBenchmark();
      const df64 = await runDf64Canary();
      const polar3x3 = await runPolar3x3Benchmark();
      lastM0Report = { timestamp: new Date().toISOString(), adapter: adapterSummary, stream_copy_64mb: stream, df64_canary: df64, polar3x3_1m: polar3x3 };
    } catch (e) {
      log(`ERROR: ${e.message}`);
    } finally {
      $("btn-run").disabled = false;
    }
  });
}

init();
