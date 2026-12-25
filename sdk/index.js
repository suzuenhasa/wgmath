// ============================================================================
// @suzuenhasa/wgnum — Zero-Dependency WebGPU Numerics Toolkit SDK
// Provides clean, pipeline-cached GPU APIs for:
//   - wgBLAS   (SGEMM, DF64-GEMM, SSYRK, STRSM, AXPY, exact df64 DOT)
//   - wgSOLVER (Polar 3x3, Batched potrf/syevj/gesvdj, Blocked potrf/getrf/geqrf,
//               Large Top-K syevdx / SmartPCA & Randomized SVD gesvdr)
//   - wgSPARSE (CSR, CUDA 12/13 SELL-32, BSR 3x3, SpMM, SDDMM, gtsv2,
//               Deadlock-Free Level-Set SpSV & IC(0), csrcolor, PCG, BiCGSTAB)
//   - wgFFT     (1D Radix-2/4 C2C, Fused R2C/C2R, 2D & Four-Step, 14-digit df64)
//   - wgRAND    (Bit-Exact cuRAND Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Gamma, Sobol32 QMC)
//   - wgTENSOR  (cuTENSOR 2.0: N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce, Batched SGEMM & einsum)
//   - wgDNN     (cuDNN: Conv2D Im2Col/Col2Im, Depthwise 3x3, Softmax, LayerNorm/RMSNorm, BatchNorm2D, Pool2D, SwiGLU, FlashAttention-2)
//   - wgGRAPH   (cuGraph: Frontier BFS, Weighted SSSP, PageRank, Shiloach-Vishkin CC, Triangle Count & Jaccard)
//   - wgSPATIAL (cuSpatial/LBVH: Morton 3D, Karras LBVH, Exact k-NN, Radius Search, Point-in-Polygon, Haversine)
//   - Core      (df64 auto-canary helpers, Deadlock-Free Scan & Radix Sort KV)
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

/**
 * Build 32-bit Sobol direction number table [dims * 32] using exact Joe & Kuo (2010)
 * primitive polynomials over GF(2) up to 64 dimensions (cuRAND `CURAND_RNG_QUASI_SOBOL32` parity).
 */
export function buildSobol32DirectionTable(dims = 64) {
  // [degree s, polynomial bits a (interior coeffs), initial odd m_1..m_s] (Joe & Kuo 2010, dims 2..64)
  const JK = [
    [1,0,[1]], [2,1,[1,3]], [3,1,[1,3,1]], [3,2,[1,1,1]], [4,1,[1,1,3,3]], [4,4,[1,3,5,13]],
    [5,2,[1,1,5,5,17]], [5,4,[1,1,5,5,5]], [5,7,[1,1,7,11,19]], [5,11,[1,1,5,1,1]],
    [5,13,[1,1,1,3,11]], [5,14,[1,3,5,5,31]], [6,1,[1,3,3,9,7,49]], [6,13,[1,1,1,15,21,21]],
    [6,16,[1,3,1,13,27,49]], [6,19,[1,1,1,15,7,5]], [6,22,[1,3,1,15,13,25]], [6,25,[1,1,5,5,19,61]],
    [7,1,[1,3,7,11,23,15,103]], [7,4,[1,3,7,13,13,15,69]], [7,7,[1,1,3,13,7,35,63]],
    [7,8,[1,3,5,9,1,25,53]], [7,14,[1,3,1,13,9,35,107]], [7,19,[1,3,5,15,17,19,21]],
    [7,21,[1,1,7,11,13,29,3]], [7,28,[1,3,7,7,21,61,55]], [7,31,[1,1,1,9,23,37,97]],
    [7,32,[1,3,3,5,19,33,3]], [7,37,[1,1,3,13,11,7,37]], [7,41,[1,1,7,13,25,5,83]],
    [7,42,[1,3,5,11,7,11,103]], [7,50,[1,1,1,3,13,39,27]], [7,55,[1,3,1,15,17,63,13]],
    [7,56,[1,1,5,5,1,27,33]], [7,59,[1,3,3,3,25,17,115]], [7,62,[1,1,3,15,29,15,41]],
    [8,14,[1,3,1,7,3,23,79,105]], [8,21,[1,3,7,9,31,29,17,135]], [8,22,[1,1,5,13,11,3,29,115]],
    [8,38,[1,3,1,7,13,1,89,119]], [8,47,[1,1,3,7,31,15,45,23]], [8,49,[1,3,3,11,27,31,73,235]],
    [8,50,[1,1,7,11,19,29,113,115]], [8,52,[1,3,5,5,21,9,7,147]], [8,56,[1,1,1,15,5,49,59,239]],
    [8,67,[1,1,1,1,1,33,65,129]], [8,70,[1,3,5,15,27,45,35,135]], [8,84,[1,1,7,13,9,37,83,103]],
    [8,97,[1,3,1,5,27,61,95,215]], [8,103,[1,1,3,11,15,27,59,185]], [8,115,[1,3,5,9,25,15,7,19]],
    [8,122,[1,1,5,3,19,35,75,247]], [9,8,[1,3,7,13,23,29,77,119,337]], [9,13,[1,1,1,9,17,45,89,233,153]],
    [9,16,[1,3,3,7,9,55,103,149,405]], [9,22,[1,1,5,13,15,25,113,217,315]], [9,25,[1,3,5,1,21,59,35,163,477]],
    [9,44,[1,1,3,15,27,13,57,171,39]], [9,47,[1,3,1,11,13,43,105,69,243]], [9,52,[1,1,7,5,25,35,29,187,311]],
    [9,55,[1,3,7,3,7,61,119,141,471]], [9,59,[1,1,3,9,29,51,19,251,383]], [9,62,[1,3,5,13,3,11,93,125,31]],
  ];
  const D = Math.max(1, Math.min(dims, 64));
  const table = new Uint32Array(D * 32);
  // Dimension 0: classic binary van der Corput (v_i = 1 << (31 - i))
  for (let i = 0; i < 32; i++) table[i] = (1 << (31 - i)) >>> 0;
  for (let d = 1; d < D; d++) {
    const [s, a, m] = JK[d - 1];
    const base = d * 32;
    const v = new Uint32Array(32);
    for (let i = 0; i < s; i++) v[i] = (m[i] << (31 - i)) >>> 0;
    for (let i = s; i < 32; i++) {
      let val = (v[i - s] ^ (v[i - s] >>> s)) >>> 0;
      for (let k = 1; k < s; k++) {
        if ((a >>> (s - 1 - k)) & 1) val = (val ^ v[i - k]) >>> 0;
      }
      v[i] = val;
    }
    table.set(v, base);
  }
  return table;
}

/**
 * Parse a binary Einstein summation expression (e.g. "bhqd,bhkd->bhqk", "ijkl,klmn->ijmn")
 * into an exact TTGT (`Transpose-Transpose-GEMM-Transpose`) plan for `wg.tensor` + `wg.blas`!
 */
export function parseEinsumPlan(expr, shapeA, shapeB) {
  const cleaned = expr.replace(/\s+/g, "");
  const [lhs, outModesStr] = cleaned.split("->");
  const [aStr, bStr] = lhs.split(",");
  if (!aStr || !bStr || outModesStr === undefined) {
    throw new Error(`Invalid einsum expression: "${expr}"`);
  }
  const aModes = [...aStr], bModes = [...bStr], oModes = [...outModesStr];
  if (aModes.length !== shapeA.length || bModes.length !== shapeB.length) {
    throw new Error(`Einsum rank mismatch: ${expr} vs [${shapeA}] and [${shapeB}]`);
  }
  const dimSize = new Map();
  aModes.forEach((m, i) => {
    if (dimSize.has(m) && dimSize.get(m) !== shapeA[i]) throw new Error(`Mode ${m} size mismatch`);
    dimSize.set(m, shapeA[i]);
  });
  bModes.forEach((m, i) => {
    if (dimSize.has(m) && dimSize.get(m) !== shapeB[i]) throw new Error(`Mode ${m} size mismatch`);
    dimSize.set(m, shapeB[i]);
  });

  const aSet = new Set(aModes), bSet = new Set(bModes), oSet = new Set(oModes);
  const batchModes = oModes.filter((m) => aSet.has(m) && bSet.has(m));
  const freeAModes = oModes.filter((m) => aSet.has(m) && !bSet.has(m));
  const freeBModes = oModes.filter((m) => !aSet.has(m) && bSet.has(m));
  const contractModes = [...aSet].filter((m) => bSet.has(m) && !oSet.has(m));

  const prod = (ms) => ms.reduce((acc, m) => acc * dimSize.get(m), 1);
  const permFor = (srcModes, targetOrder) => targetOrder.map((m) => srcModes.indexOf(m));
  const isIdentity = (perm) => perm.every((p, i) => p === i);

  const targetA = [...batchModes, ...freeAModes, ...contractModes];
  const targetB = [...batchModes, ...contractModes, ...freeBModes];
  const targetC = [...batchModes, ...freeAModes, ...freeBModes];

  const permA = permFor(aModes, targetA);
  const permB = permFor(bModes, targetB);
  const permCOut = permFor(targetC, oModes);

  return {
    expr: cleaned,
    batchModes, freeAModes, freeBModes, contractModes,
    batch: prod(batchModes), M: prod(freeAModes), N: prod(freeBModes), K: prod(contractModes),
    outShape: oModes.map((m) => dimSize.get(m)),
    permA, needsPermA: !isIdentity(permA), targetAShape: targetA.map((m) => dimSize.get(m)),
    permB, needsPermB: !isIdentity(permB), targetBShape: targetB.map((m) => dimSize.get(m)),
    permCOut, needsPermC: !isIdentity(permCOut), targetCShape: targetC.map((m) => dimSize.get(m)),
  };
}

// ---------------- WebGPU Device Runtime & Pipeline Cache ----------------

/** Request a WebGPU device with highest adapter limits & optional math features unlocked. */
export async function requestOptimalDevice(options = {}) {
  if (!globalThis.navigator?.gpu) {
    throw new Error("WebGPU (navigator.gpu) is not available in this runtime.");
  }
  let adapter = await navigator.gpu.requestAdapter({
    powerPreference: options.powerPreference ?? "high-performance",
  });
  if (!adapter) adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("Failed to acquire WebGPU adapter.");

  const optional = ["timestamp-query", "shader-f16", "subgroups", "float32-filterable"];
  const requiredFeatures = optional.filter((f) => adapter.features.has(f));
  const lim = adapter.limits;
  const limitKeys = [
    "maxBufferSize",
    "maxStorageBufferBindingSize",
    "maxStorageBuffersPerShaderStage",
    "maxBindingsPerBindGroup",
    "maxDynamicUniformBuffersPerPipelineLayout",
    "maxComputeWorkgroupStorageSize",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupsPerDimension",
    "maxStorageBuffersInVertexStage",
    "maxStorageBuffersInFragmentStage",
  ];
  const requiredLimits = {};
  for (const k of limitKeys) {
    if (typeof lim[k] === "number") requiredLimits[k] = lim[k];
  }
  let device;
  try {
    device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  } catch {
    device = await adapter.requestDevice({ requiredFeatures });
  }
  return { adapter, device, features: requiredFeatures };
}

/**
 * Create a `@suzuenhasa/wgnum` GPU runtime bound to a `GPUDevice`.
 * Caches compiled WGSL shader modules & compute pipelines automatically, and
 * auto-probes `df64` hardware-FMA support on first `df64` use (falling back to
 * exact Veltkamp Dekker splitting on unfused-FMA backends like SwiftShader).
 */
export function createWgNum(device, options = {}) {
  const explicitBase = options.shaderBaseUrl ? options.shaderBaseUrl.replace(/\/$/, "") : null;
  const pkgShaderBase = new URL("./shaders", import.meta.url).href.replace(/\/$/, "");
  const loadShaderText = options.loadShaderText ?? (async (relPath) => {
    if (explicitBase) {
      const r = await fetch(`${explicitBase}/${relPath}`, { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status} loading WGSL shader ${relPath}`);
      return r.text();
    }
    // Try bundled package shaders first (npm install @suzuenhasa/wgnum), then fall back to /shaders (dev server)
    let r = await fetch(`${pkgShaderBase}/${relPath}`, { cache: "no-store" });
    if (!r.ok) r = await fetch(`/shaders/${relPath}`, { cache: "no-store" });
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

    /** Encode wgRAND (cuRAND parity: Bit-Exact Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Gamma, Sobol32 QMC). */
    rand: {
      buildSobol32DirectionTable,

      async _encodePhilox(encoder, ep, outBinding, { nVec4, output, seed = 12345n, offset = 0, p0 = 0, p1 = 1, mode = 0, subseq = 0 }) {
        const pipe = await getPipeline("rand", "philox4x32", ep);
        const sBig = BigInt(seed);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true);
        dv.setUint32(4, Number(sBig & 0xFFFFFFFFn), true);
        dv.setUint32(8, Number((sBig >> 32n) & 0xFFFFFFFFn), true);
        dv.setUint32(12, offset >>> 0, true);
        dv.setFloat32(16, p0, true);
        dv.setFloat32(20, p1, true);
        dv.setUint32(24, mode >>> 0, true);
        dv.setUint32(28, subseq >>> 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: outBinding, resource: { buffer: output } }],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(nVec4 / 256)));
        pass.end();
        return u;
      },

      encodePhiloxU32(enc, opts)         { return this._encodePhilox(enc, "philox_u32", 1, opts); },
      encodePhiloxUniform(enc, opts)     { return this._encodePhilox(enc, "philox_uniform", 2, opts); },
      encodePhiloxUniformDf64(enc, opts) { return this._encodePhilox(enc, "philox_uniform_df64", 2, opts); },
      encodePhiloxNormal(enc, opts)      { return this._encodePhilox(enc, "philox_normal", 2, { p0: opts.mean ?? 0, p1: opts.stddev ?? 1, ...opts }); },
      encodePhiloxLogNormal(enc, opts)   { return this._encodePhilox(enc, "philox_lognormal", 2, { p0: opts.mean ?? 0, p1: opts.stddev ?? 1, ...opts }); },
      encodePhiloxPoisson(enc, opts)     { return this._encodePhilox(enc, "philox_poisson", 1, { p0: opts.lambda ?? 1, ...opts }); },
      encodePhiloxExp(enc, opts)         { return this._encodePhilox(enc, "philox_gamma_exp", 2, { p0: opts.rate ?? 1, mode: 0, ...opts }); },
      encodePhiloxGamma(enc, opts)       { return this._encodePhilox(enc, "philox_gamma_exp", 2, { p0: opts.alpha ?? 2, p1: opts.rate ?? 1, mode: 1, ...opts }); },

      async encodeSobol32(encoder, { nPoints, dims, dirTable, output, offset = 1, scramble = false, scrambleSeed = 0x1337, normal = false }) {
        const pipe = await getPipeline("rand", "sobol32_qmc", "main");
        const u = makeUniform(new Uint32Array([nPoints, dims, offset, scrambleSeed >>> 0, scramble ? 1 : 0, normal ? 1 : 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: dirTable } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(nPoints / 2048), dims, 1);
        pass.end();
        return u;
      },
    },

    /** Encode wgTENSOR (cuTENSOR 2.0: N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce, Batched SGEMM & einsum). */
    tensor: {
      parseEinsumPlan,

      async encodePermute(encoder, { srcShape, perm, src, dst, alpha = 1.0 }) {
        const rank = srcShape.length;
        const srcStrides = new Array(rank).fill(1);
        for (let i = rank - 2; i >= 0; i--) srcStrides[i] = srcStrides[i + 1] * srcShape[i + 1];
        const outShape = perm.map((p) => srcShape[p]);
        const inStrideForOut = perm.map((p) => srcStrides[p]);
        const total = outShape.reduce((a, b) => a * b, 1);

        const pipe = await getPipeline("tensor", "permute_nd", "main");
        const ab = new ArrayBuffer(80), dv = new DataView(ab);
        dv.setUint32(0, total, true); dv.setUint32(4, rank, true); dv.setFloat32(8, alpha, true); dv.setUint32(12, 0, true);
        for (let i = 0; i < 8; i++) {
          dv.setUint32(16 + i * 4, i < rank ? outShape[i] : 1, true);
          dv.setUint32(48 + i * 4, i < rank ? inStrideForOut[i] : 0, true);
        }
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
        pass.end();
        return u;
      },

      async encodePermute2D(encoder, { outer = 1, rows, cols, src, dst, alpha = 1.0 }) {
        const pipe = await getPipeline("tensor", "permute_tile_2d", "main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, outer, true); dv.setUint32(4, rows, true); dv.setUint32(8, cols, true); dv.setFloat32(12, alpha, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(cols / 32), Math.ceil(rows / 32), outer);
        pass.end();
        return u;
      },

      async encodeElementwise(encoder, { shape, strA, strB, strC, A, B, C, D, op = 0, act = 0, alpha = 1.0, beta = 1.0, gamma = 0.0 }) {
        const rank = shape.length;
        const total = shape.reduce((a, b) => a * b, 1);
        const pipe = await getPipeline("tensor", "elementwise", "main");
        const ab = new ArrayBuffer(160), dv = new DataView(ab);
        dv.setUint32(0, total, true); dv.setUint32(4, rank, true); dv.setUint32(8, op, true); dv.setUint32(12, act, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true); dv.setFloat32(24, gamma, true); dv.setFloat32(28, 0.0, true);
        for (let i = 0; i < 8; i++) {
          dv.setUint32(32 + i * 4, i < rank ? shape[i] : 1, true);
          dv.setUint32(64 + i * 4, i < rank ? strA[i] : 0, true);
          dv.setUint32(96 + i * 4, i < rank ? strB[i] : 0, true);
          dv.setUint32(128 + i * 4, i < rank ? (strC ? strC[i] : 0) : 0, true);
        }
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C ?? B } },
            { binding: 4, resource: { buffer: D } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
        pass.end();
        return u;
      },

      async encodeReduceContig(encoder, { mOut, kRed, src, dst, dstDf64, op = 0, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("tensor", "reduce", "reduce_contig");
        const ab = new ArrayBuffer(96), dv = new DataView(ab);
        dv.setUint32(0, mOut, true); dv.setUint32(4, kRed, true); dv.setUint32(8, op, true);
        dv.setFloat32(12, alpha, true); dv.setFloat32(16, beta, true);
        dv.setUint32(20, 1, true); dv.setUint32(24, 1, true); dv.setFloat32(28, 0.0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
            { binding: 3, resource: { buffer: dstDf64 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(mOut);
        pass.end();
        return u;
      },

      async encodeBatchedSgemm(encoder, { batch, M, N, K, A, B, C, strideA = M * K, strideB = K * N, strideC = M * N, transA = false, transB = false, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("tensor", "batched_sgemm", "main");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, batch, true); dv.setUint32(4, M, true); dv.setUint32(8, N, true); dv.setUint32(12, K, true);
        dv.setUint32(16, strideA, true); dv.setUint32(20, strideB, true); dv.setUint32(24, strideC, true);
        dv.setUint32(28, (transA ? 1 : 0) | (transB ? 2 : 0), true);
        dv.setFloat32(32, alpha, true); dv.setFloat32(36, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64), batch);
        pass.end();
        return u;
      },
    },

    /** Encode wgDNN (cuDNN parity: Conv2D, Depthwise3x3, Softmax, LayerNorm, RMSNorm, BatchNorm2D, Pool2D, Activations, FlashAttention-2). */
    dnn: {
      _packConv(opts) {
        const { N, Cin, Hin, Win, Cout = Cin, Kh = 3, Kw = 3, strideH = 1, strideW = 1, padH = 1, padW = 1, dilH = 1, dilW = 1, act = 0 } = opts;
        const Hout = opts.Hout ?? Math.floor((Hin + 2 * padH - dilH * (Kh - 1) - 1) / strideH) + 1;
        const Wout = opts.Wout ?? Math.floor((Win + 2 * padW - dilW * (Kw - 1) - 1) / strideW) + 1;
        return {
          Hout, Wout,
          uni: makeUniform(new Uint32Array([N, Cin, Hin, Win, Cout, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, act])),
        };
      },

      async encodeIm2Col(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "im2col_nchw");
        const { Hout, Wout, uni } = this._packConv(opts);
        const total = opts.Cin * (opts.Kh ?? 3) * (opts.Kw ?? 3) * opts.N * Hout * Wout;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.input } },
            { binding: 3, resource: { buffer: opts.colOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(total / 256)));
        pass.end();
        return uni;
      },

      async encodeCol2Im(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "col2im_nchw");
        const { uni } = this._packConv(opts);
        const total = opts.N * opts.Cin * opts.Hin * opts.Win;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.dCol } },
            { binding: 3, resource: { buffer: opts.dXOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
        pass.end();
        return uni;
      },

      async encodeConvBiasAct(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "conv_bias_act_nchw");
        const { Hout, Wout, uni } = this._packConv(opts);
        const total = opts.N * opts.Cout * Hout * Wout;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.gemmOut } },
            { binding: 2, resource: { buffer: opts.bias } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(total / 256)));
        pass.end();
        return uni;
      },

      async encodeDepthwiseConv2d3x3(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "depthwise_conv2d_3x3");
        const { Hout, Wout, uni } = this._packConv({ ...opts, Kh: 3, Kw: 3, strideH: 1, strideW: 1, padH: 1, padW: 1 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.input } },
            { binding: 2, resource: { buffer: opts.weight } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Wout / 16), Math.ceil(Hout / 16), opts.N * opts.Cin);
        pass.end();
        return uni;
      },

      async encodeSoftmax(encoder, { rows, cols, input, output, logSoftmax = false }) {
        if ((cols & 3) === 0 && cols <= 1024) {
          const pipe = await getPipeline("dnn", "softmax_v4", "main");
          const u = makeUniform(new Uint32Array([rows, cols >>> 2, logSoftmax ? 1 : 0, 0]));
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
          pass.dispatchWorkgroups(rows);
          pass.end();
          return u;
        }
        const pipe = await getPipeline("dnn", "norm_softmax", "softmax_rows");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true); dv.setUint32(8, logSoftmax ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 4, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(rows);
        pass.end();
        return u;
      },

      async encodeLayerNorm(encoder, { rows, cols, input, gamma, beta, output, eps = 1e-5, rmsOnly = false }) {
        const pipe = await getPipeline("dnn", "norm_softmax", "layernorm_rows");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true); dv.setUint32(8, rmsOnly ? 1 : 0, true);
        dv.setFloat32(16, eps, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: gamma } },
            { binding: 3, resource: { buffer: beta ?? gamma } },
            { binding: 4, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(rows);
        pass.end();
        return u;
      },

      async encodePool2d(encoder, { N, C, Hin, Win, Kh = 2, Kw = 2, strideH = 2, strideW = 2, padH = 0, padW = 0, mode = 0, input, output, argmax }) {
        const Hout = Math.floor((Hin + 2 * padH - Kh) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - Kw) / strideW) + 1;
        const pipe = await getPipeline("dnn", "pool2d", "main");
        const u = makeUniform(new Uint32Array([N, C, Hin, Win, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, mode, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
            { binding: 3, resource: { buffer: argmax } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((N * C * Hout * Wout) / 256));
        pass.end();
        return u;
      },

      async encodeActivation(encoder, { n, act = 0, isBackward = false, slope = 0.01, x, aux, output }) {
        const pipe = await getPipeline("dnn", "activation", "main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, act, true); dv.setUint32(8, isBackward ? 1 : 0, true); dv.setFloat32(12, slope, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: x } },
            { binding: 2, resource: { buffer: aux ?? x } },
            { binding: 3, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(n / 256));
        pass.end();
        return u;
      },

      async encodeFlashAttention(encoder, { batchHeads, seqQ, seqK = seqQ, causal = true, scale = 0.125, Q, K, V, O }) {
        const pipe = await getPipeline("dnn", "flash_attention", "main");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, batchHeads, true); dv.setUint32(4, seqQ, true); dv.setUint32(8, seqK, true);
        dv.setUint32(12, causal ? 1 : 0, true); dv.setFloat32(16, scale, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } },
            { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();
        return u;
      },
    },

    /** Encode wgGRAPH (cuGraph parity: Frontier BFS, Weighted SSSP, PageRank, Connected Components, Triangle Count & Jaccard). */
    graph: {
      _packG({ nVerts, nnz = 0, level = 0, alpha = 0.85 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVerts, true); dv.setUint32(4, nnz, true); dv.setUint32(8, level, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, (1.0 - alpha) / Math.max(nVerts, 1), true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeBfsStep(encoder, { nVerts, level, rowPtr, colInd, dist, parent, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "bfs_level_step");
        const u = this._packG({ nVerts, level });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: dist } },
            { binding: 5, resource: { buffer: parent } }, { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeSsspStep(encoder, { nVerts, rowPtr, colInd, edgeW, distU32, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "sssp_relax_step");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: edgeW } },
            { binding: 4, resource: { buffer: distU32 } }, { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodePageRankStep(encoder, { nVerts, alpha = 0.85, rowPtr, colInd, edgeW, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_pull_step");
        const u = this._packG({ nVerts, alpha });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: edgeW } },
            { binding: 7, resource: { buffer: rankIn } }, { binding: 8, resource: { buffer: rankOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodePageRankSell32Step(encoder, { nVerts, alpha = 0.85, sliceOff, sellCol, sellVal, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_sell32_step");
        const u = this._packG({ nVerts, alpha });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: sliceOff } },
            { binding: 2, resource: { buffer: sellCol } }, { binding: 3, resource: { buffer: sellVal } },
            { binding: 7, resource: { buffer: rankIn } }, { binding: 8, resource: { buffer: rankOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeCcHook(encoder, { nVerts, rowPtr, colInd, parent, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "cc_hook");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: parent } },
            { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeCcCompress(encoder, { nVerts, parent }) {
        const pipe = await getPipeline("graph", "graph_traverse", "cc_compress");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 4, resource: { buffer: parent } }],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeTriangleJaccard(encoder, { nVerts, rowPtr, colInd, triCountBuf, jaccardOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "triangle_jaccard_csr");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: triCountBuf } },
            { binding: 8, resource: { buffer: jaccardOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },
    },

    /** Encode wgSPATIAL (cuSpatial / LBVH parity: Morton 3D, Karras LBVH, Exact k-NN, Radius Search, PIP, Haversine). */
    spatial: {
      _packSp({ nPts, nQueries = nPts, kNn = 8, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1], radius = 0.1 }) {
        const ab = new ArrayBuffer(64), dv = new DataView(ab);
        dv.setUint32(0, nPts, true); dv.setUint32(4, nQueries, true); dv.setUint32(8, kNn, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, bboxMin[0], true); dv.setFloat32(20, bboxMin[1], true); dv.setFloat32(24, bboxMin[2], true); dv.setFloat32(28, 0, true);
        dv.setFloat32(32, 1.0 / Math.max(bboxMax[0] - bboxMin[0], 1e-6), true);
        dv.setFloat32(36, 1.0 / Math.max(bboxMax[1] - bboxMin[1], 1e-6), true);
        dv.setFloat32(40, 1.0 / Math.max(bboxMax[2] - bboxMin[2], 1e-6), true);
        dv.setFloat32(44, 0, true);
        dv.setFloat32(48, radius * radius, true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeMorton3D(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "morton_encode_3d");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: opts.ptsIn } },
            { binding: 2, resource: { buffer: opts.keysOut } }, { binding: 3, resource: { buffer: opts.valsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nPts / 256)); pass.end();
        return u;
      },

      async encodeReorderInitLeaves(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "reorder_init_leaves");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: opts.ptsIn } },
            { binding: 3, resource: { buffer: opts.sortedIdx } }, { binding: 4, resource: { buffer: opts.ptsSorted } },
            { binding: 5, resource: { buffer: opts.nodes } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nPts / 256)); pass.end();
        return u;
      },

      async encodeLbvhBuild(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_build_karras");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: opts.sortedKeys } },
            { binding: 5, resource: { buffer: opts.nodes } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil((opts.nPts - 1) / 256)); pass.end();
        return u;
      },

      async encodeLbvhRefitWaves(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_refit_wave");
        const u = this._packSp(opts);
        const flagBytes = Math.max(16, (opts.nPts - 1) * 4);
        const tmpA = opts.readyA ? null : device.createBuffer({ size: flagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const tmpB = opts.readyB ? null : device.createBuffer({ size: flagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const rA = opts.readyA ?? tmpA;
        const rB = opts.readyB ?? tmpB;
        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(rA, 0, flagBytes);
        }
        const layout = pipe.getBindGroupLayout(0);
        const bgAB = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 9, resource: { buffer: rA } }, { binding: 10, resource: { buffer: rB } },
          ],
        });
        const bgBA = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 9, resource: { buffer: rB } }, { binding: 10, resource: { buffer: rA } },
          ],
        });
        const waves = opts.waves ?? 28;
        const wg = Math.ceil((opts.nPts - 1) / 256);
        for (let w = 0; w < waves; w++) {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, (w & 1) === 0 ? bgAB : bgBA); pass.dispatchWorkgroups(wg); pass.end();
        }
        if (tmpA || tmpB) {
          const origDestroy = u.destroy.bind(u);
          u.destroy = () => { origDestroy(); tmpA?.destroy(); tmpB?.destroy(); };
        }
        return u;
      },

      async encodeLbvhKnn8(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_knn8_query");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.knnIdx } },
            { binding: 8, resource: { buffer: opts.knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nQueries / 256)); pass.end();
        return u;
      },

      async encodeLbvhRadiusCount(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_radius_count");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.countsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nQueries / 256)); pass.end();
        return u;
      },

      async encodePointInPolygon(encoder, { nPts, nVerts, pts, poly, outU32 }) {
        const pipe = await getPipeline("spatial", "geo_ops", "point_in_polygon");
        const u = makeUniform(new Uint32Array([nPts, nVerts, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: pts } },
            { binding: 2, resource: { buffer: poly } }, { binding: 3, resource: { buffer: outU32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      async encodeHaversineKm(encoder, { nPts, ptsA, ptsB, outF32 }) {
        const pipe = await getPipeline("spatial", "geo_ops", "haversine_km");
        const u = makeUniform(new Uint32Array([nPts, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: ptsA } },
            { binding: 2, resource: { buffer: ptsB } }, { binding: 4, resource: { buffer: outF32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },
    },
  };
}
