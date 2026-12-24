// ============================================================================
// @suzuenhasa/wgnum — Zero-Dependency WebGPU Numerics Toolkit SDK
// Provides clean, pipeline-cached GPU APIs for:
//   - wgBLAS   (SGEMM, DF64-GEMM, SSYRK, STRSM, AXPY, exact df64 DOT)
//   - wgSOLVER (Polar 3x3, Batched potrf/syevj/gesvdj, Blocked potrf/getrf/geqrf,
//               Large Top-K syevdx / SmartPCA & Randomized SVD gesvdr)
//   - wgSPARSE (CSR, CUDA 12/13 SELL-32, BSR 3x3, SpMM, SDDMM, gtsv2,
//               Deadlock-Free Level-Set SpSV & IC(0), csrcolor, PCG, BiCGSTAB)
//   - wgFFT    (1D Radix-2/4 C2C, Fused R2C/C2R, 2D & Four-Step, 14-digit df64)
//   - Core     (df64 auto-canary helpers, Deadlock-Free Scan & Radix Sort KV)
// ============================================================================

import { SHADER_MANIFEST, listAllShaders } from "./manifest.js";

export { SHADER_MANIFEST, listAllShaders };

// ---------------- Pure Host Precision & Sparse Format Helpers ----------------

/** Split an IEEE-754 float64 scalar into an exact double-float (hi, lo) pair (~48-bit mantissa). */
export function f64ToDf64(x) {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

/** Pack a Float64Array into an interleaved df64 Float32Array ([hi0, lo0, hi1, lo1, ...]). */
export function packDf64Array(srcF64) {
  const out = new Float32Array(srcF64.length * 2);
  for (let i = 0; i < srcF64.length; i++) {
    const hi = Math.fround(srcF64[i]);
    out[2 * i] = hi;
    out[2 * i + 1] = Math.fround(srcF64[i] - hi);
  }
  return out;
}

/** Unpack an interleaved df64 Float32Array back into a Float64Array. */
export function unpackDf64Array(srcDf64) {
  const n = srcDf64.length >>> 1;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = srcDf64[2 * i] + srcDf64[2 * i + 1];
  }
  return out;
}

/** Build exact FP64-split df64 twiddle table [cos_hi, cos_lo, sin_hi, sin_lo] for 1D FFT length N. */
export function buildDf64FftTwiddles(n) {
  const half = n >>> 1;
  const out = new Float32Array(half * 4);
  const step = (-2.0 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    const ang = step * k;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const cHi = Math.fround(c), cLo = Math.fround(c - cHi);
    const sHi = Math.fround(s), sLo = Math.fround(s - sHi);
    out[k * 4 + 0] = cHi; out[k * 4 + 1] = cLo;
    out[k * 4 + 2] = sHi; out[k * 4 + 3] = sLo;
  }
  return out;
}

/** Convert standard CSR into CUDA 12/13 warp-coalesced SELL-32 (Sliced ELLPACK, C = 32). */
export function csrToSell32(rows, rowPtr, colIdx, vals) {
  const numSlices = Math.ceil(rows / 32);
  const sliceOff = new Uint32Array(numSlices + 1);
  let totalCols = 0;
  for (let s = 0; s < numSlices; s++) {
    sliceOff[s] = totalCols;
    let maxW = 0;
    const r0 = s * 32;
    const r1 = Math.min(rows, r0 + 32);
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
    const r1 = Math.min(rows, r0 + 32);
    for (let lane = 0; lane < r1 - r0; lane++) {
      const r = r0 + lane;
      for (let p = rowPtr[r], k = 0; p < rowPtr[r + 1]; p++, k++) {
        const idx = ((k0 + k) << 5) + lane;
        sellCol[idx] = colIdx[p];
        sellVal[idx] = vals[p];
      }
    }
  }
  return { rows, numSlices, sliceOff, sellCol, sellVal, sellLen };
}

/**
 * General DAG Topological Level-Set Analysis for ANY lower-triangular CSR matrix
 * (sorted ascending columns per row, diagonal last).
 * Produces deadlock-free parallel waves guaranteed safe across NVIDIA, AMD, Intel & Apple Metal!
 */
export function analyzeLevelSets(rows, lowerRowPtr, lowerColIdx) {
  const rowLevel = new Uint32Array(rows);
  let maxLvl = 0;
  for (let r = 0; r < rows; r++) {
    let lv = 0;
    const pEnd = lowerRowPtr[r + 1] - 1; // exclude diagonal entry
    for (let p = lowerRowPtr[r]; p < pEnd; p++) {
      const c = lowerColIdx[p];
      if (c >= r) throw new Error(`analyzeLevelSets expects strictly lower-triangular off-diagonals (row ${r} col ${c})`);
      const cLv = rowLevel[c] + 1;
      if (cLv > lv) lv = cLv;
    }
    rowLevel[r] = lv;
    if (lv > maxLvl) maxLvl = lv;
  }

  const numLevels = maxLvl + 1;
  const levelCounts = new Uint32Array(numLevels);
  for (let r = 0; r < rows; r++) levelCounts[rowLevel[r]]++;

  const levelPtr = new Uint32Array(numLevels + 1);
  for (let l = 0; l < numLevels; l++) levelPtr[l + 1] = levelPtr[l] + levelCounts[l];

  const levelRows = new Uint32Array(rows);
  const cursor = new Uint32Array(levelPtr.subarray(0, numLevels));
  for (let r = 0; r < rows; r++) {
    levelRows[cursor[rowLevel[r]]++] = r;
  }
  return { rows, numLevels, levelPtr, levelCounts, levelRows, rowLevel };
}

// ---------------- WebGPU Device Runtime & Pipeline Cache ----------------

/** Request a WebGPU device with highest adapter limits & optional math features unlocked. */
export async function requestOptimalDevice(options = {}) {
  if (!globalThis.navigator?.gpu) {
    throw new Error("WebGPU (navigator.gpu) is not available in this runtime.");
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: options.powerPreference ?? "high-performance",
  });
  if (!adapter) throw new Error("Failed to acquire WebGPU adapter.");

  const optional = ["timestamp-query", "shader-f16", "subgroups", "float32-filterable"];
  const requiredFeatures = optional.filter((f) => adapter.features.has(f));
  const lim = adapter.limits;
  const requiredLimits = {
    maxBufferSize: lim.maxBufferSize,
    maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
    maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersInVertexStage: lim.maxStorageBuffersInVertexStage,
    maxStorageBuffersInFragmentStage: lim.maxStorageBuffersInFragmentStage,
  };
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  return { adapter, device, features: requiredFeatures };
}

/**
 * Create a `@suzuenhasa/wgnum` GPU runtime bound to a `GPUDevice`.
 * Caches compiled WGSL shader modules & compute pipelines automatically, and
 * auto-probes `df64` hardware-FMA support on first `df64` use (falling back to
 * exact Veltkamp Dekker splitting on unfused-FMA backends like SwiftShader).
 */
export function createWgNum(device, options = {}) {
  const shaderBaseUrl = (options.shaderBaseUrl ?? "/shaders").replace(/\/$/, "");
  const loadShaderText = options.loadShaderText ?? (async (relPath) => {
    const r = await fetch(`${shaderBaseUrl}/${relPath}`, { cache: "no-store" });
    if (!r.ok) throw new Error(`HTTP ${r.status} loading WGSL shader ${relPath}`);
    return r.text();
  });

  const textCache = new Map();
  const moduleCache = new Map();
  const pipeCache = new Map();
  let df64CapsPromise = null;

  async function getSource(relPath) {
    if (!textCache.has(relPath)) textCache.set(relPath, await loadShaderText(relPath));
    return textCache.get(relPath);
  }

  async function getModule(group, name) {
    const key = `${group}/${name}`;
    if (moduleCache.has(key)) return moduleCache.get(key);
    const spec = SHADER_MANIFEST[group]?.[name];
    if (!spec) throw new Error(`Unknown wgnum shader: ${key}`);
    let code = "";
    if (spec.prepend) {
      for (const p of spec.prepend) code += (await getSource(p)) + "\n";
    }
    code += await getSource(spec.path);
    const mod = device.createShaderModule({ label: `wgnum:${key}`, code });
    moduleCache.set(key, mod);
    return mod;
  }

  async function getPipeline(group, name, entryPoint = "main") {
    const key = `${group}/${name}:${entryPoint}`;
    if (pipeCache.has(key)) return pipeCache.get(key);
    const module = await getModule(group, name);
    const pipe = device.createComputePipeline({
      label: `wgnum:${key}`,
      layout: "auto",
      compute: { module, entryPoint },
    });
    pipeCache.set(key, pipe);
    return pipe;
  }

  function makeUniform(data) {
    const bytes = Math.max(16, data.byteLength);
    const buf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  /**
   * Empirically probe the active GPU driver using `core/df64_canary.wgsl` to detect
   * whether WGSL `fma()` is true single-rounding hardware FMA or lowered to unfused
   * mul+add (e.g. SwiftShader / older software backends). Cached once per device!
   */
  async function detectDf64Capabilities() {
    if (typeof options.useFma === "boolean") {
      return {
        hasFusedFma: options.useFma,
        hasGuardedTwoSum: true,
        dekkerFallbackSafe: true,
        source: "option-override",
      };
    }
    if (df64CapsPromise) return df64CapsPromise;
    df64CapsPromise = (async () => {
      const aProd = 1.0 + 2 ** -12; // 4097/4096; exact square lo = 2^-24
      const expectedProdLo = 2 ** -24;
      const expectedSumLo = Math.fround(1e-7 - (Math.fround(1.0 + 1e-7) - 1.0));
      let uBuf = null, outBuf = null, rdBuf = null;
      try {
        const pipe = await getPipeline("core", "df64_canary");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setFloat32(0, 0.0, true);
        dv.setFloat32(4, 1.0, true);
        dv.setFloat32(8, 1.0, true);
        dv.setFloat32(12, 1e-7, true);
        dv.setFloat32(16, aProd, true);
        dv.setFloat32(20, aProd, true);
        dv.setUint32(24, 6, true);
        dv.setUint32(28, 0, true);
        uBuf = makeUniform(new Uint8Array(ab));
        outBuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        rdBuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: outBuf } },
          ],
        });
        const enc = device.createCommandEncoder({ label: "wgnum:df64_canary" });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1);
        pass.end();
        enc.copyBufferToBuffer(outBuf, 0, rdBuf, 0, 208);
        device.queue.submit([enc.finish()]);
        await rdBuf.mapAsync(GPUMapMode.READ);
        const f32 = new Float32Array(rdBuf.getMappedRange().slice(0));
        rdBuf.unmap();
        const guardSumLo = f32[3];
        const dekkerProdLo = f32[5];
        const fmaProdLo = f32[7];
        return {
          hasFusedFma: Math.abs(fmaProdLo - expectedProdLo) < 1e-12,
          hasGuardedTwoSum: Math.abs(guardSumLo - expectedSumLo) < 1e-12,
          dekkerFallbackSafe: Math.abs(dekkerProdLo - expectedProdLo) < 1e-12,
          fmaProdLo,
          dekkerProdLo,
          source: "gpu-canary",
        };
      } catch (_err) {
        // Safe fallback: if canary cannot run, always default to Dekker split (never silent f32 loss!)
        return {
          hasFusedFma: false,
          hasGuardedTwoSum: true,
          dekkerFallbackSafe: true,
          source: "safe-fallback",
        };
      } finally {
        uBuf?.destroy?.();
        outBuf?.destroy?.();
        rdBuf?.destroy?.();
      }
    })();
    return df64CapsPromise;
  }

  async function resolveUseFma(useFma) {
    if (typeof useFma === "boolean") return useFma;
    const caps = await detectDf64Capabilities();
    return caps.hasFusedFma;
  }

  return {
    device,
    getSource,
    getModule,
    getPipeline,
    detectDf64Capabilities,

    /** Encode wgBLAS routines onto a `GPUCommandEncoder`. */
    blas: {
      async encodeSgemm(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0, ldA = K, ldB = N, ldC = N, offA = 0, offB = 0, offC = 0 }) {
        const pipe = await getPipeline("blas", "sgemm_nn");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
        pass.end();
        return u;
      },

      async encodeDf64Gemm(encoder, { M, N, K, A, B, C, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const pipe = await getPipeline("blas", "df64_gemm");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true); dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64));
        pass.end();
        return u;
      },
    },

    /** Encode wgSOLVER batched dense routines onto a `GPUCommandEncoder`. */
    solver: {
      async encodePolar3x3Batched(encoder, { count, F, R, S, iters = 7 }) {
        const pipe = await getPipeline("solver", "polar3x3_batched");
        const u = makeUniform(new Uint32Array([count, iters, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: F } },
            { binding: 2, resource: { buffer: R } }, { binding: 3, resource: { buffer: S } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(count / 256)));
        pass.end();
        return u;
      },

      async encodePotrfBatched16(encoder, { batch, A, L, info }) {
        const pipe = await getPipeline("solver", "potrf_batched_16");
        const u = makeUniform(new Uint32Array([batch, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: L } }, { binding: 3, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 8));
        pass.end();
        return u;
      },

      async encodeSyevjBatched16(encoder, { batch, A, V, W, sweeps = 6 }) {
        const pipe = await getPipeline("solver", "syevj_batched_16");
        const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: V } }, { binding: 3, resource: { buffer: W } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 4));
        pass.end();
        return u;
      },

      async encodeGesvdjBatched16(encoder, { batch, A, U, S, V, sweeps = 7 }) {
        const pipe = await getPipeline("solver", "gesvdj_batched_16");
        const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: U } }, { binding: 3, resource: { buffer: S } },
            { binding: 4, resource: { buffer: V } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 8));
        pass.end();
        return u;
      },

      async encodeSyevj32(encoder, { A, V, W, sweeps = 10, descending = true }) {
        const pipe = await getPipeline("solver", "syevj_32");
        const u = makeUniform(new Uint32Array([sweeps, descending ? 1 : 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: V } }, { binding: 3, resource: { buffer: W } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1);
        pass.end();
        return u;
      },

      async encodeGesvdj32(encoder, { A, U, S, V, sweeps = 10 }) {
        const pipe = await getPipeline("solver", "gesvdj_32");
        const u = makeUniform(new Uint32Array([sweeps, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: U } }, { binding: 3, resource: { buffer: S } },
            { binding: 4, resource: { buffer: V } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1);
        pass.end();
        return u;
      },
    },

    /** Encode wgSPARSE high-throughput sparse routines onto a `GPUCommandEncoder`. */
    sparse: {
      csrToSell32,
      analyzeLevelSets,

      async encodeSpmvSell(encoder, { rows, numSlices, sliceOff, colIdx, vals, x, y, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmv_sell");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, numSlices, true);
        dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: sliceOff } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

      async encodeGtsvBatched64(encoder, { m, batch, dl, d, du, rhs, x }) {
        const pipe = await getPipeline("sparse", "gtsv_batched_64");
        const u = makeUniform(new Uint32Array([m, batch, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: dl } },
            { binding: 2, resource: { buffer: d } }, { binding: 3, resource: { buffer: du } },
            { binding: 4, resource: { buffer: rhs } }, { binding: 5, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 32));
        pass.end();
        return u;
      },
    },

    /** Encode wgFFT (cuFFT pillar: 1D C2C, R2C/C2R, 2D Transpose, 14-digit df64 1D FFT). */
    fft: {
      buildDf64FftTwiddles,

      async encodeFft1dC2C(encoder, { n, batch, input, output, inverse = false, scale }) {
        const log2n = Math.round(Math.log2(n));
        const ep = n === 1024 ? "fft_1d_1024_r4" : "fft_1d_smem";
        const pipe = await getPipeline("fft", "fft_1d_c2c", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2n, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(batch);
        pass.end();
        return u;
      },

      async encodeFft1dR2C(encoder, { n, batch, input, output, scale = 1.0 }) {
        const log2m = Math.round(Math.log2(n >>> 1));
        const pipe = await getPipeline("fft", "fft_1d_r2c_c2r", "fft_r2c_1d");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, scale, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(batch);
        pass.end();
        return u;
      },

      async encodeFft1dC2R(encoder, { n, batch, input, output, scale }) {
        const m = n >>> 1;
        const log2m = Math.round(Math.log2(m));
        const pipe = await getPipeline("fft", "fft_1d_r2c_c2r", "fft_c2r_1d");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, scale ?? (1.0 / m), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(batch);
        pass.end();
        return u;
      },

      async encodeTranspose2d(encoder, { H, W, batch = 1, input, output, twiddleDir = 0 }) {
        const ep = twiddleDir !== 0 ? "transpose_twiddle_c2c" : "transpose_c2c";
        const pipe = await getPipeline("fft", "fft_2d_c2c", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, H, true); dv.setUint32(4, W, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, twiddleDir, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(W / 32), Math.ceil(H / 32), batch);
        pass.end();
        return u;
      },

      async encodeFft1dDf64(encoder, { n, batch, input, twiddles, output, inverse = false, scale, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const log2n = Math.round(Math.log2(n));
        const pipe = await getPipeline("fft", "fft_1d_df64", "main");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2n, true); dv.setUint32(8, batch, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true);
        dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
        dv.setFloat32(24, inverse ? -1.0 : 1.0, true);
        dv.setFloat32(28, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: twiddles } },
            { binding: 3, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(batch);
        pass.end();
        return u;
      },
    },
  };
}
