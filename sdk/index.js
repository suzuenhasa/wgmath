// ============================================================================
// @suzuenhasa/wgnum — Zero-Dependency WebGPU Numerics Toolkit SDK
// Provides clean, pipeline-cached GPU APIs for:
//   - Core     (df64 auto-canary helpers, Stream Copy, Deadlock-Free Scan & Radix Sort KV)
//   - wgBLAS   (SGEMM NN/NT, DF64-GEMM, SSYRK, STRSM, AXPY, exact df64 DOT)
//   - wgSOLVER (Polar 3x3, Batched potrf/syevj/gesvdj, Single-WG 32x32 syevj/gesvdj,
//               Blocked potrf/getrf/laswp/strsm/geqrf/qr_apply_tw, Tall-Skinny Subspace Ops)
//   - wgSPARSE (CSR/SELL-32/BSR 3x3 SpMV, SpMM, SDDMM, gtsv2,
//               Deadlock-Free Level-Set SpSV & IC(0), csrcolor)
//   - wgFFT    (1D Radix-2/4 & multi-64 C2C, Fused R2C/C2R, 2D C2C & Transpose, 14-digit df64)
//   - wgRAND   (Bit-Exact cuRAND Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Exp/Gamma, Sobol32 QMC)
//   - wgTENSOR (N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce Contig/Strided, Batched SGEMM & einsum)
//   - wgDNN    (Conv2D Im2Col/Col2Im/BiasAct, Depthwise 3x3, Softmax/Bwd, LayerNorm/RMSNorm, BatchNorm2D,
//               Pool2D, Activations/SwiGLU, O(N) VRAM FlashAttention-2 D=32/64/128 + GQA + Lower-Right Causal + LSE)
//   - wgGRAPH  (Frontier BFS, Weighted SSSP, PageRank CSR/SELL-32, Shiloach-Vishkin CC, Triangle Count & Jaccard)
//   - wgSPATIAL(Morton 3D, Karras LBVH, Race-Free Double-Buffered Refit, Exact k-NN, Radius Search, PIP, Haversine)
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
 * Strictly validates syntax, rejects undeclared output indices, repeated/diagonal indices,
 * and unilateral single-operand reductions that cannot be executed as binary TTGT GEMM.
 */
export function parseEinsumPlan(expr, shapeA, shapeB) {
  if (typeof expr !== "string") throw new Error("parseEinsumPlan: expr must be a string");
  const cleaned = expr.replace(/\s+/g, "");
  const arrowParts = cleaned.split("->");
  if (arrowParts.length !== 2) {
    throw new Error(`Invalid einsum expression (expected exactly one '->'): "${expr}"`);
  }
  const [lhs, outModesStr] = arrowParts;
  const lhsParts = lhs.split(",");
  if (lhsParts.length !== 2) {
    throw new Error(`Invalid binary einsum expression (expected exactly two operands): "${expr}"`);
  }
  const [aStr, bStr] = lhsParts;
  if (!aStr || !bStr || !/^[a-zA-Z]+$/.test(aStr) || !/^[a-zA-Z]+$/.test(bStr) || (outModesStr.length > 0 && !/^[a-zA-Z]+$/.test(outModesStr))) {
    throw new Error(`Invalid einsum mode labels: "${expr}"`);
  }
  const aModes = [...aStr], bModes = [...bStr], oModes = [...outModesStr];
  if (!Array.isArray(shapeA) || !Array.isArray(shapeB) || aModes.length !== shapeA.length || bModes.length !== shapeB.length) {
    throw new Error(`Einsum rank mismatch: ${expr} vs [${shapeA}] and [${shapeB}]`);
  }
  if (new Set(aModes).size !== aModes.length) {
    throw new Error(`Unsupported repeated/diagonal index in left operand of "${expr}"`);
  }
  if (new Set(bModes).size !== bModes.length) {
    throw new Error(`Unsupported repeated/diagonal index in right operand of "${expr}"`);
  }
  if (new Set(oModes).size !== oModes.length) {
    throw new Error(`Invalid repeated index in output of "${expr}"`);
  }

  const dimSize = new Map();
  aModes.forEach((m, i) => {
    const s = shapeA[i];
    if (!Number.isInteger(s) || s <= 0) throw new Error(`Invalid dimension size ${s} for mode ${m}`);
    dimSize.set(m, s);
  });
  bModes.forEach((m, i) => {
    const s = shapeB[i];
    if (!Number.isInteger(s) || s <= 0) throw new Error(`Invalid dimension size ${s} for mode ${m}`);
    if (dimSize.has(m) && dimSize.get(m) !== s) throw new Error(`Mode ${m} size mismatch (${dimSize.get(m)} vs ${s})`);
    dimSize.set(m, s);
  });

  const aSet = new Set(aModes), bSet = new Set(bModes), oSet = new Set(oModes);
  for (const m of oModes) {
    if (!aSet.has(m) && !bSet.has(m)) {
      throw new Error(`Output mode "${m}" in "${expr}" does not appear in either input operand`);
    }
  }
  for (const m of aModes) {
    if (!bSet.has(m) && !oSet.has(m)) {
      throw new Error(`Unsupported unilateral reduction of mode "${m}" in left operand of "${expr}" (reduce first with encodeReduceContig/Strided)`);
    }
  }
  for (const m of bModes) {
    if (!aSet.has(m) && !oSet.has(m)) {
      throw new Error(`Unsupported unilateral reduction of mode "${m}" in right operand of "${expr}" (reduce first with encodeReduceContig/Strided)`);
    }
  }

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
  const permC = permFor(targetC, oModes);

  return {
    expr: cleaned,
    batchModes, freeAModes, freeBModes, contractModes,
    batch: prod(batchModes), M: prod(freeAModes), N: prod(freeBModes), K: prod(contractModes),
    outShape: oModes.map((m) => dimSize.get(m)),
    permA, needsPermA: !isIdentity(permA), targetAShape: targetA.map((m) => dimSize.get(m)),
    permB, needsPermB: !isIdentity(permB), targetBShape: targetB.map((m) => dimSize.get(m)),
    permC, permCOut: permC, needsPermC: !isIdentity(permC), targetCShape: targetC.map((m) => dimSize.get(m)),
  };
}

// ---------------- Internal Validation Helpers ----------------

function isPow2(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

function assertMinBufSize(fnName, bufName, buf, minBytes) {
  if (!buf) throw new TypeError(`${fnName}: missing required buffer "${bufName}"`);
  if (typeof buf.size === "number" && buf.size < minBytes) {
    throw new RangeError(`${fnName}: buffer "${bufName}" is too small (${buf.size} B < required ${minBytes} B)`);
  }
}

function makeCompositeHandle(buffers) {
  const first = buffers[0];
  if (!first) return { destroy() {} };
  if (buffers.length === 1) return first;
  const extras = buffers.slice(1);
  const origDestroy = typeof first.destroy === "function" ? first.destroy.bind(first) : () => {};
  first.destroy = () => {
    origDestroy();
    for (const b of extras) b?.destroy?.();
  };
  return first;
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
      const aProd = 1.0 + 2 ** -12;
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

  // Forward reference helpers shared between namespaces
  async function encodeBatchedSgemmInternal(encoder, { batch, M, N, K, A, B, C, strideA = M * K, strideB = K * N, strideC = M * N, transA = false, transB = false, alpha = 1.0, beta = 0.0 }) {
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
  }

  const coreApi = {
    async encodeStreamCopy(encoder, { countVec4, src, dst }) {
      const pipe = await getPipeline("core", "stream_copy", "main");
      const u = makeUniform(new Uint32Array([countVec4, 0, 0, 0]));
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
      pass.dispatchWorkgroups(Math.min(32768, Math.ceil(countVec4 / 256)));
      pass.end();
      return u;
    },

    async encodeScanLocal(encoder, { nVec4, input, output, blockSums }) {
      const pipe = await getPipeline("core", "exclusive_scan", "scan_local");
      const u = makeUniform(new Uint32Array([nVec4, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: blockSums } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(nVec4 / 256));
      pass.end();
      return u;
    },

    async encodeScanAddOffsets(encoder, { nVec4, output, blockOffsets }) {
      const pipe = await getPipeline("core", "exclusive_scan", "add_offsets");
      const u = makeUniform(new Uint32Array([nVec4, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: blockOffsets } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(nVec4 / 256));
      pass.end();
      return u;
    },

    /** Full deadlock-free multi-pass exclusive scan over `n` u32 elements (supports ANY positive integer n!). */
    async encodeExclusiveScan(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n <= 0) {
        throw new RangeError(`encodeExclusiveScan: n must be a positive integer (got ${n})`);
      }
      if ((n & 3) !== 0) {
        const nPad = Math.ceil(n / 4) * 4;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const inPad = device.createBuffer({ size: nPad * 4, usage: S });
        const outPad = device.createBuffer({ size: nPad * 4, usage: S });
        encoder.copyBufferToBuffer(input, 0, inPad, 0, n * 4);
        const h = await this.encodeExclusiveScan(encoder, { n: nPad, input: inPad, output: outPad });
        encoder.copyBufferToBuffer(outPad, 0, output, 0, n * 4);
        return makeCompositeHandle([h, inPad, outPad]);
      }
      const nVec4 = n >>> 2;
      const numWgs = Math.ceil(nVec4 / 256);
      const cleanup = [];
      const makeBlk = (elems) => {
        const padded = Math.max(4, Math.ceil(elems / 4) * 4);
        const b = device.createBuffer({ size: padded * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        cleanup.push(b);
        return b;
      };
      if (numWgs === 1) {
        const dummy = makeBlk(4);
        cleanup.unshift(await this.encodeScanLocal(encoder, { nVec4, input, output, blockSums: dummy }));
        return makeCompositeHandle(cleanup);
      }
      const blk1 = makeBlk(numWgs);
      const blk1Off = makeBlk(numWgs);
      cleanup.unshift(await this.encodeScanLocal(encoder, { nVec4, input, output, blockSums: blk1 }));
      const blk1Pad = Math.ceil(numWgs / 4) * 4;
      cleanup.push(await this.encodeExclusiveScan(encoder, { n: blk1Pad, input: blk1, output: blk1Off }));
      cleanup.push(await this.encodeScanAddOffsets(encoder, { nVec4, output, blockOffsets: blk1Off }));
      return makeCompositeHandle(cleanup);
    },

    /** Full deadlock-free inclusive scan over `n` u32 elements (any positive integer n). */
    async encodeInclusiveScan(encoder, { n, input, output }) {
      const h1 = await this.encodeExclusiveScan(encoder, { n, input, output });
      const pipe = await getPipeline("core", "thrust_ops", "scan_inclusive_fix");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(n / 256));
      pass.end();
      return makeCompositeHandle([h1, u]);
    },

    /** Parallel reduction pass 1 (op: "sum" | "min" | "max" | "prod" | "sumSq"; sum/sumSq use df64!). */
    async encodeReducePass1(encoder, { n, input, partials, op = "sum", numWorkgroups, useFma }) {
      const opMap = { sum: 0, min: 1, max: 2, prod: 3, sumSq: 4 };
      const opCode = typeof op === "number" ? op : opMap[op];
      if (opCode === undefined || opCode < 0 || opCode > 4) {
        throw new RangeError(`encodeReducePass1: unsupported op "${op}"`);
      }
      const effectiveFma = await resolveUseFma(useFma);
      const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
      const pipe = await getPipeline("core", "thrust_ops", "reduce_f32_pass1");
      const ab = new ArrayBuffer(16), dv = new DataView(ab);
      dv.setUint32(0, n, true); dv.setUint32(4, opCode, true);
      dv.setFloat32(8, 0.0, true); dv.setUint32(12, effectiveFma ? 1 : 0, true);
      const u = makeUniform(new Uint8Array(ab));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 6, resource: { buffer: partials } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wgs);
      pass.end();
      u.numWorkgroups = wgs;
      return u;
    },

    async encodeRadixHist(encoder, { n, shift, numWgs = Math.ceil(n / 256), keysIn, hist }) {
      const pipe = await getPipeline("core", "radix_sort_kv", "radix_hist");
      const u = makeUniform(new Uint32Array([n, shift, numWgs, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: hist } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(numWgs);
      pass.end();
      return u;
    },

    async encodeRadixScatter(encoder, { n, shift, numWgs = Math.ceil(n / 256), keysIn, valsIn, keysOut, valsOut, hist }) {
      const pipe = await getPipeline("core", "radix_sort_kv", "radix_scatter");
      const u = makeUniform(new Uint32Array([n, shift, numWgs, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 2, resource: { buffer: valsIn } },
          { binding: 3, resource: { buffer: keysOut } },
          { binding: 4, resource: { buffer: valsOut } },
          { binding: 5, resource: { buffer: hist } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(numWgs);
      pass.end();
      return u;
    },

    /** Complete deadlock-free 4-bit LSD GPU Radix Sort for `(u32, u32)` key-value pairs. Result lands in `(keysIn, valsIn)`. */
    async encodeRadixSortKV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp, bits = 32 }) {
      if (!Number.isInteger(n) || n <= 0) throw new RangeError(`encodeRadixSortKV: n must be positive (got ${n})`);
      if (!Number.isInteger(bits) || bits < 1 || bits > 32) throw new RangeError(`encodeRadixSortKV: bits must be in 1..32 (got ${bits})`);
      let numPasses = Math.ceil(bits / 4);
      if ((numPasses & 1) === 1) numPasses = Math.min(8, numPasses + 1); // even passes -> output lands back in (keysIn, valsIn)!
      const numWgs = Math.ceil(n / 256);
      const histLen = 16 * numWgs;
      const histBuf = device.createBuffer({ size: histLen * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const histOff = device.createBuffer({ size: histLen * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const cleanup = [histBuf, histOff];

      for (let p = 0; p < numPasses; p++) {
        const even = (p & 1) === 0;
        const kSrc = even ? keysIn : keysTmp;
        const vSrc = even ? valsIn : valsTmp;
        const kDst = even ? keysTmp : keysIn;
        const vDst = even ? valsTmp : valsIn;
        cleanup.push(await this.encodeRadixHist(encoder, { n, shift: p * 4, numWgs, keysIn: kSrc, hist: histBuf }));
        cleanup.push(await this.encodeExclusiveScan(encoder, { n: histLen, input: histBuf, output: histOff }));
        cleanup.push(await this.encodeRadixScatter(encoder, { n, shift: p * 4, numWgs, keysIn: kSrc, valsIn: vSrc, keysOut: kDst, valsOut: vDst, hist: histOff }));
      }
      return makeCompositeHandle(cleanup);
    },

    /** Complete IEEE-754 order-preserving FP32 Key-Value GPU Radix Sort (handles negative & positive floats!). */
    async encodeRadixSortF32KV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const uKeys = device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const uKeysTmp = keysTmp ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const uValsTmp = valsTmp ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pEnc = await getPipeline("core", "thrust_ops", "radix_f32_encode");
      const pDec = await getPipeline("core", "thrust_ops", "radix_f32_decode");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      const bgEnc = device.createBindGroup({
        layout: pEnc.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: uKeys } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pEnc); pass.setBindGroup(0, bgEnc); pass.dispatchWorkgroups(wgs); pass.end();

      const hSort = await this.encodeRadixSortKV(encoder, { n, keysIn: uKeys, valsIn, keysTmp: uKeysTmp, valsTmp: uValsTmp, bits: 32 });

      const bgDec = device.createBindGroup({
        layout: pDec.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: uKeys } },
          { binding: 4, resource: { buffer: keysIn } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pDec); pass.setBindGroup(0, bgDec); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u, hSort, uKeys];
      if (!keysTmp) cleanup.push(uKeysTmp);
      if (!valsTmp) cleanup.push(uValsTmp);
      return makeCompositeHandle(cleanup);
    },

    /** Complete signed INT32 Key-Value GPU Radix Sort (XOR sign-bit flip before & after 32-bit sort). */
    async encodeRadixSortI32KV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const uKeys = device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const uKeysTmp = keysTmp ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const uValsTmp = valsTmp ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pFlip = await getPipeline("core", "thrust_ops", "radix_i32_flip");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pFlip.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: uKeys } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pFlip); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hSort = await this.encodeRadixSortKV(encoder, { n, keysIn: uKeys, valsIn, keysTmp: uKeysTmp, valsTmp: uValsTmp, bits: 32 });

      bg = device.createBindGroup({
        layout: pFlip.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: uKeys } },
          { binding: 5, resource: { buffer: keysIn } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pFlip); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u, hSort, uKeys];
      if (!keysTmp) cleanup.push(uKeysTmp);
      if (!valsTmp) cleanup.push(uValsTmp);
      return makeCompositeHandle(cleanup);
    },

    /** Stream compaction (`copy_if` / `select`) for f32 arrays using binary 0/1 flags. */
    async encodeCompactF32(encoder, { n, input, flags, output, scannedOut }) {
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });
      const pipe = await getPipeline("core", "thrust_ops", "compact_scatter_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: flags } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 4, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      const cleanup = [u, hScan];
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Stream compaction of indices `i` where `flags[i] != 0`. */
    async encodeCompactIndices(encoder, { n, flags, output, scannedOut }) {
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });
      const pipe = await getPipeline("core", "thrust_ops", "compact_scatter_u32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: flags } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      const cleanup = [u, hScan];
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Deduplicate a sorted u32 key array (`thrust::unique`). Optional `scannedOut` receives head offsets. */
    async encodeUniqueU32(encoder, { n, sortedKeys, uniqueOut, flagsOut, scannedOut }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const flags = flagsOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pMark = await getPipeline("core", "thrust_ops", "unique_mark_u32");
      const pScat = await getPipeline("core", "thrust_ops", "compact_scatter_u32");
      const u0 = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const u1 = makeUniform(new Uint32Array([n, 1, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pMark.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u0 } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 5, resource: { buffer: flags } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pMark); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });

      bg = device.createBindGroup({
        layout: pScat.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u1 } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 5, resource: { buffer: uniqueOut } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pScat); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u0, u1, hScan];
      if (!flagsOut) cleanup.push(flags);
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Segmented `reduce_by_key` over sorted u32 keys and f32 values (exact df64 per-segment sum!). */
    async encodeReduceByKey(encoder, { n, sortedKeys, values, uniqueKeysOut, sumsOut, flagsOut, scannedOut }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const flags = flagsOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pMark = await getPipeline("core", "thrust_ops", "unique_mark_u32");
      const pSeg = await getPipeline("core", "thrust_ops", "reduce_by_key_seg");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pMark.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 5, resource: { buffer: flags } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pMark); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });

      bg = device.createBindGroup({
        layout: pSeg.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: values } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 4, resource: { buffer: sumsOut } },
          { binding: 5, resource: { buffer: uniqueKeysOut } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pSeg); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u, hScan];
      if (!flagsOut) cleanup.push(flags);
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Gather `dst[i] = src[indices[i]]` for f32 arrays. */
    async encodeGatherF32(encoder, { n, src, indices, dst }) {
      const pipe = await getPipeline("core", "thrust_ops", "gather_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: indices } },
          { binding: 4, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Scatter `dst[indices[i]] = src[i]` for f32 arrays. */
    async encodeScatterF32(encoder, { n, src, indices, dst }) {
      const pipe = await getPipeline("core", "thrust_ops", "scatter_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: indices } },
          { binding: 4, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      return u;
    },
  };

  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

  const maxSmem = device.limits?.maxComputeWorkgroupStorageSize ?? 32768;

  const wg = {
    device,
    getSource,
    getModule,
    getPipeline,
    detectDf64Capabilities,

    /** Encode Core / wgThrust deadlock-free parallel primitives (Stream Copy, Exclusive Scan, Radix Sort KV). */
    core: coreApi,

    /** Encode wgBLAS Level-1 & Level-3 routines onto a `GPUCommandEncoder`. */
    blas: {
      async encodeSgemm(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0, ldA = K, ldB = N, ldC = N, offA = 0, offB = 0, offC = 0 }) {
        const aligned4 = ((N | K | ldA | ldB | ldC | offA | offB | offC) & 3) === 0;
        if (!aligned4) {
          const packed = (ldA === K && ldB === N && ldC === N && offA === 0 && offB === 0 && offC === 0);
          if (packed) {
            return encodeBatchedSgemmInternal(encoder, { batch: 1, M, N, K, A, B, C, transA: false, transB: false, alpha, beta });
          }
          throw new RangeError(
            `encodeSgemm: strided/offset submatrix SGEMM requires N, K, ldA, ldB, ldC, offA, offB, offC to be multiples of 4 ` +
            `(got N=${N}, K=${K}, ldA=${ldA}, ldB=${ldB}, ldC=${ldC}, offA=${offA}, offB=${offB}, offC=${offC})`
          );
        }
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

      async encodeSgemmNT(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0, ldA = K, ldB = K, ldC = N, offA = 0, offB = 0, offC = 0 }) {
        const aligned4 = ((N | K | ldA | ldB | ldC | offA | offB | offC) & 3) === 0;
        if (!aligned4) {
          const packed = (ldA === K && ldB === K && ldC === N && offA === 0 && offB === 0 && offC === 0);
          if (packed) {
            return encodeBatchedSgemmInternal(encoder, { batch: 1, M, N, K, A, B, C, transA: false, transB: true, alpha, beta });
          }
          throw new RangeError(
            `encodeSgemmNT: strided/offset submatrix SGEMM NT requires N, K, ldA, ldB, ldC, offA, offB, offC to be multiples of 4`
          );
        }
        const pipe = await getPipeline("blas", "sgemm_nt");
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

      async encodeAxpy(encoder, { n, alpha = 1.0, X, Y }) {
        if (!Number.isInteger(n) || n <= 0 || (n & 3) !== 0) {
          throw new RangeError(`encodeAxpy: n must be a positive multiple of 4 (got ${n})`);
        }
        const nVec4 = n >>> 2;
        const pipe = await getPipeline("blas", "level1_vec", "axpy_main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, 0.0, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(nVec4 / 256)));
        pass.end();
        return u;
      },

      async encodeDotDf64Pass1(encoder, { n, X, Y, partials, numWorkgroups, useFma }) {
        if (!Number.isInteger(n) || n <= 0 || (n & 3) !== 0) {
          throw new RangeError(`encodeDotDf64Pass1: n must be a positive multiple of 4 (got ${n})`);
        }
        const effectiveFma = await resolveUseFma(useFma);
        const nVec4 = n >>> 2;
        const wgs = numWorkgroups ?? Math.min(256, Math.ceil(nVec4 / 256));
        const pipe = await getPipeline("blas", "level1_vec", "dot_df64_pass1");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true); dv.setFloat32(4, 1.0, true); dv.setFloat32(8, 0.0, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
            { binding: 3, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeGemv(encoder, { M, N, A, x, y, trans = false, alpha = 1.0, beta = 0.0, ldA = N }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", trans ? "gemv_t" : "gemv_n");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, ldA, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true); dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(trans ? Math.ceil(N / 256) : Math.ceil(M / 8));
        pass.end();
        return u;
      },

      async encodeGer(encoder, { M, N, A, x, y, alpha = 1.0, ldA = N }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", "ger");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, ldA, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, 0.0, true); dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      async encodeScal(encoder, { n, alpha, x }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", "scal");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setFloat32(16, alpha, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeNrm2Pass1(encoder, { n, x, partials, numWorkgroups, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(12, 0, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 4, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeAsumPass1(encoder, { n, x, partials, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(12, 1, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 4, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeIamaxPass1(encoder, { n, x, maxVals, maxIdx, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "iamax_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: maxVals } },
            { binding: 5, resource: { buffer: maxIdx } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeSyrkLower(encoder, { N, K, A, C, alpha = 1.0, beta = 0.0, ldA = K, ldC = N, offA = 0, offC = 0 }) {
        if (((K | ldA | offA) & 3) !== 0) {
          throw new RangeError(`encodeSyrkLower: K, ldA, offA must be multiples of 4 (got K=${K}, ldA=${ldA}, offA=${offA})`);
        }
        const pipe = await getPipeline("blas", "ssyrk_lower");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, N, true); dv.setUint32(4, K, true);
        dv.setUint32(8, ldA, true); dv.setUint32(12, ldC, true);
        dv.setUint32(16, offA, true); dv.setUint32(20, offC, true);
        dv.setFloat32(24, alpha, true); dv.setFloat32(28, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: C } },
          ],
        });
        const tiles = Math.ceil(N / 128);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups((tiles * (tiles + 1)) / 2);
        pass.end();
        return u;
      },

      async encodeTrsmRltDiag(encoder, { M, nb, L, B, XPanel, ldL, ldB, offL = 0, offB = 0, alpha = 1.0 }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) {
          throw new RangeError(`encodeTrsmRltDiag: nb must be in 1..64 (got ${nb})`);
        }
        if (maxSmem < 24704) {
          if (nb > 32) {
            throw new RangeError(`encodeTrsmRltDiag: nb=${nb} > 32 requires 24,704 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "strsm_rlt_diag_32");
          const ab = new ArrayBuffer(32), dv = new DataView(ab);
          dv.setUint32(0, M, true); dv.setUint32(4, nb, true);
          dv.setUint32(8, ldL, true); dv.setUint32(12, ldB, true);
          dv.setUint32(16, offL, true); dv.setUint32(20, offB, true);
          dv.setFloat32(24, alpha, true); dv.setUint32(28, 0, true);
          const u = makeUniform(new Uint8Array(ab));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: L } },
              { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: XPanel } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(M / 32));
          pass.end();
          return u;
        }
        const pipe = await getPipeline("blas", "strsm_rlt_diag");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, nb, true);
        dv.setUint32(8, ldL, true); dv.setUint32(12, ldB, true);
        dv.setUint32(16, offL, true); dv.setUint32(20, offB, true);
        dv.setFloat32(24, alpha, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: L } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: XPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(M / 32));
        pass.end();
        return u;
      },

      _packBlasExt({ M = 0, N = 0, K = 0, ldA = 0, ldB = 0, ldC = 0, flags = 0, alphaRe = 1.0, alphaIm = 0.0, betaRe = 0.0, betaIm = 0.0 }) {
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, flags >>> 0, true); dv.setUint32(28, 0, true);
        dv.setFloat32(32, alphaRe, true); dv.setFloat32(36, alphaIm, true);
        dv.setFloat32(40, betaRe, true); dv.setFloat32(44, betaIm, true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeSwap(encoder, { n, X, Y }) {
        const pipe = await getPipeline("blas", "blas_extended", "swap_f32");
        const u = this._packBlasExt({ M: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeRot(encoder, { n, X, Y, c, s }) {
        const pipe = await getPipeline("blas", "blas_extended", "rot_f32");
        const u = this._packBlasExt({ M: n, alphaRe: c, alphaIm: s });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeIaminPass1(encoder, { n, x, minVals, minIdx, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "blas_extended", "iamin_pass1");
        const u = this._packBlasExt({ M: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: x } },
            { binding: 3, resource: { buffer: minVals } },
            { binding: 4, resource: { buffer: minIdx } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeSymv(encoder, { N, A, x, y, upper = false, alpha = 1.0, beta = 0.0, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "symv_lower");
        const u = this._packBlasExt({ N, ldA, flags: upper ? 2 : 0, alphaRe: alpha, betaRe: beta });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } }, { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 8)); pass.end();
        return u;
      },

      async encodeTrmv(encoder, { N, A, x, y, upper = false, trans = false, unitDiag = false, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "trmv_general");
        const flags = (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const u = this._packBlasExt({ N, ldA, flags });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } }, { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 8)); pass.end();
        return u;
      },

      async encodeTrsv(encoder, { N, A, b, x, upper = false, trans = false, unitDiag = false, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "trsv_general");
        const flags = (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const u = this._packBlasExt({ N, ldA, flags });
        const cleanup = [u];
        let bBuf = b;
        if (b === x) {
          bBuf = device.createBuffer({ size: Math.max(16, N * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(b, 0, bBuf, 0, N * 4);
          cleanup.push(bBuf);
        }
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: bBuf } }, { binding: 3, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return makeCompositeHandle(cleanup);
      },

      /** General STRSM supporting ALL 8 side(left/right) x uplo(lower/upper) x trans(false/true) x diag(non-unit/unit) modes! */
      async encodeTrsm(encoder, { M, N, A, B, C = B, side = "left", upper = false, trans = false, unitDiag = false, alpha = 1.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "trsm_general");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha });
        const cleanup = [u];
        let bBuf = B;
        if (B === C) {
          const bytes = Math.max(16, M * ldB * 4);
          bBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(B, 0, bBuf, 0, bytes);
          cleanup.push(bBuf);
        }
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: bBuf } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((right ? M : N) / 256));
        pass.end();
        return makeCompositeHandle(cleanup);
      },

      async encodeSymm(encoder, { M, N, A, B, C, side = "left", upper = false, alpha = 1.0, beta = 0.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "symm_lower");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha, betaRe: beta });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      async encodeTrmm(encoder, { M, N, A, B, C, side = "left", upper = false, trans = false, unitDiag = false, alpha = 1.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "trmm_general");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /** Complex FP32 GEMM (`CGEMM`): C = alpha * op(A) * op(B) + beta * C (interleaved [re, im] f32). */
      async encodeCgemm(encoder, { M, N, K, A, B, C, transA = false, transB = false, conjA = false, conjB = false, alphaRe = 1.0, alphaIm = 0.0, betaRe = 0.0, betaIm = 0.0, ldA, ldB, ldC = N }) {
        const effLdA = ldA ?? (transA ? M : K);
        const effLdB = ldB ?? (transB ? K : N);
        const flags = (transA ? 4 : 0) | (transB ? 16 : 0) | (conjA ? 32 : 0) | (conjB ? 64 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "cgemm_general");
        const u = this._packBlasExt({ M, N, K, ldA: effLdA, ldB: effLdB, ldC, flags, alphaRe, alphaIm, betaRe, betaIm });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /**
       * Asymmetric Group-32 W4A32 Quantized Linear (`Y = X * W^T`, optional residual add).
       * Automatically selects fused 4-row/WG `q4_gemv` for `M <= 4` decode and 16x32 SMEM-tiled `q4_gemm` for `M > 4` prefill.
       */
      async encodeQ4Linear(encoder, { M, N, K, X, qweight, scales, Y, addResidual = false, outStride = 0, outColOff = 0, xRowOff = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4Linear: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        const useGemv = M <= 4;
        const useSg = useGemv && Boolean(device.features?.has?.("subgroups"));
        const pipe = useSg
          ? await getPipeline("blas", "q4_linear_subgroups", "q4_gemv_sg")
          : await getPipeline("blas", "q4_linear", useGemv ? "q4_gemv" : "q4_gemm");
        const u = makeUniform(new Uint32Array([M, N, K, addResidual ? 1 : 0, outStride, outColOff, xRowOff, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: qweight } },
            { binding: 3, resource: { buffer: scales } },
            { binding: 4, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        if (useGemv) pass.dispatchWorkgroups(Math.ceil(N / 4), M, 1);
        else pass.dispatchWorkgroups(Math.ceil(N / 32), Math.ceil(M / 16), 1);
        pass.end();
        return u;
      },

      /** Direct Group-32 W4A32 Token Embedding Gather (`tokenIds: u32[M]` -> `Y: f32[M, K]`, supports vocab sharding via `rowOffset`). */
      async encodeQ4Embed(encoder, { M, N, K, tokenIds, qweight, scales, Y, rowOffset = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4Embed: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        const pipe = await getPipeline("blas", "q4_linear", "q4_embed");
        const u = makeUniform(new Uint32Array([M, N, K, 0, 0, rowOffset, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: tokenIds } },
            { binding: 2, resource: { buffer: qweight } },
            { binding: 3, resource: { buffer: scales } },
            { binding: 4, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(K / 256), M, 1);
        pass.end();
        return u;
      },

      /** Fused W4A32 Gate + Up + SwiGLU (`Y = silu(X*W_gate^T) * (X*W_up^T)` for M <= 4 decode, automatically uses subgroups). */
      async encodeQ4GateUpSwiGLU(encoder, { M, N, K, X, gateQweight, gateScales, upQweight, upScales, Y, outStride = 0, outColOff = 0, xRowOff = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4GateUpSwiGLU: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        const useSg = Boolean(device.features?.has?.("subgroups"));
        const pipe = useSg
          ? await getPipeline("blas", "q4_linear_subgroups", "q4_gate_up_swiglu_sg")
          : await getPipeline("blas", "q4_linear", "q4_gate_up_swiglu");
        const u = makeUniform(new Uint32Array([M, N, K, 0, outStride, outColOff, xRowOff, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: gateQweight } },
            { binding: 3, resource: { buffer: gateScales } },
            { binding: 4, resource: { buffer: Y } },
            { binding: 5, resource: { buffer: upQweight } },
            { binding: 6, resource: { buffer: upScales } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 2), M, 1);
        pass.end();
        return u;
      },
    },

    /** Encode wgSOLVER dense, batched, blocked panel, and subspace routines onto a `GPUCommandEncoder`. */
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
        if (maxSmem < 18496) {
          // 16 KiB baseline portable path: 4 matrices/WG (9.1 KB SMEM, identical numerics!)
          const pipe = await getPipeline("solver", "solver_extended", "gesvdj_batched_16_16k");
          const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
              { binding: 4, resource: { buffer: U } }, { binding: 5, resource: { buffer: S } },
              { binding: 6, resource: { buffer: V } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(batch / 4));
          pass.end();
          return u;
        }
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

      async encodeGesvdj32(encoder, { A, U, S, V, sweeps = 10, nActive = 0 }) {
        const pipe = await getPipeline("solver", "gesvdj_32");
        const u = makeUniform(new Uint32Array([sweeps, nActive, 0, 0]));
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

      async encodePotrfDiag64(encoder, { nb, ldA, offA = 0, stepJ = 0, A, LDiag, info }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodePotrfDiag64: nb must be in 1..64`);
        if (maxSmem < 16656) {
          if (nb > 32) {
            throw new RangeError(`encodePotrfDiag64: nb=${nb} > 32 requires 16,656 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "potrf_diag_32");
          const u = makeUniform(new Uint32Array([nb, ldA, offA, stepJ, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 4, resource: { buffer: A } },
              { binding: 5, resource: { buffer: LDiag } }, { binding: 7, resource: { buffer: info } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
          return u;
        }
        const pipe = await getPipeline("solver", "potrf_diag_64");
        const u = makeUniform(new Uint32Array([nb, ldA, offA, stepJ]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: LDiag } }, { binding: 3, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeGetrfPanel64(encoder, { N, j = 0, nb, ldA = N, A, ipiv, LDiag, LPanel, info }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodeGetrfPanel64: nb must be in 1..64`);
        const pipe = await getPipeline("solver", "getrf_panel_64");
        const u = makeUniform(new Uint32Array([N, j, nb, ldA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: ipiv } }, { binding: 3, resource: { buffer: LDiag } },
            { binding: 4, resource: { buffer: LPanel } }, { binding: 5, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeLaswpRows(encoder, { N, ldA = N, j = 0, nb, ipiv, A }) {
        const pipe = await getPipeline("solver", "laswp_rows");
        const u = makeUniform(new Uint32Array([N, ldA, j, nb]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: ipiv } },
            { binding: 2, resource: { buffer: A } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 256)); pass.end();
        return u;
      },

      async encodeStrsmLlnUnit64(encoder, { nb, rem, ldA, offA = 0, LDiag, A, UPanel }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodeStrsmLlnUnit64: nb must be in 1..64`);
        if (maxSmem < 24832) {
          if (nb > 32) {
            throw new RangeError(`encodeStrsmLlnUnit64: nb=${nb} > 32 requires 24,832 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "strsm_lln_unit_32");
          const u = makeUniform(new Uint32Array([nb, rem, ldA, offA, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: LDiag } },
              { binding: 4, resource: { buffer: A } }, { binding: 5, resource: { buffer: UPanel } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
          return u;
        }
        const pipe = await getPipeline("solver", "strsm_lln_unit_64");
        const u = makeUniform(new Uint32Array([nb, rem, ldA, offA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: LDiag } },
            { binding: 2, resource: { buffer: A } }, { binding: 3, resource: { buffer: UPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
        return u;
      },

      async encodeGeqrfPanel32(encoder, { M, j = 0, nb = 32, ldA, A, VPanel, TMat, tauOut }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 32) throw new RangeError(`encodeGeqrfPanel32: nb must be in 1..32`);
        const pipe = await getPipeline("solver", "geqrf_panel_32");
        const u = makeUniform(new Uint32Array([M, j, nb, ldA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: VPanel } }, { binding: 3, resource: { buffer: TMat } },
            { binding: 4, resource: { buffer: tauOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeQrApplyTw(encoder, { rows, rem, ldA, offA = 0, VPanel, TMat, A, WPanel }) {
        const pipe = await getPipeline("solver", "qr_apply_tw");
        const u = makeUniform(new Uint32Array([rows, rem, ldA, offA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: VPanel } },
            { binding: 2, resource: { buffer: TMat } }, { binding: 3, resource: { buffer: A } },
            { binding: 4, resource: { buffer: WPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
        return u;
      },

      async encodeTsOrthQr32(encoder, { M, P = 32, Q, R, completeBasis = false }) {
        if (!Number.isInteger(P) || P < 1 || P > 32) throw new RangeError(`encodeTsOrthQr32: P must be in 1..32`);
        const pipe = await getPipeline("solver", "ts_orth_qr_32");
        const u = makeUniform(new Uint32Array([M, P, completeBasis ? 1 : 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: R } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeTsGemmNN32(encoder, { M, K, A, Q, Y }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gemm_nn_32");
        const u = makeUniform(new Uint32Array([M, 32, K, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: Q } }, { binding: 3, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(M / 32)); pass.end();
        return u;
      },

      async encodeTsGemmTN32(encoder, { M, N, A, Q, Z }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gemm_tn_32");
        const u = makeUniform(new Uint32Array([M, N, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: Q } }, { binding: 3, resource: { buffer: Z } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 32)); pass.end();
        return u;
      },

      async encodeTsGram32(encoder, { M, Q, Y, B }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gram_32");
        const u = makeUniform(new Uint32Array([M, 32, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: Y } }, { binding: 3, resource: { buffer: B } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(32); pass.end();
        return u;
      },

      async encodeTsLift32(encoder, { M, Q, W, out }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_lift_32");
        const u = makeUniform(new Uint32Array([M, 32, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: W } }, { binding: 3, resource: { buffer: out } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(M / 8)); pass.end();
        return u;
      },

      async encodeTsTranspose32(encoder, { input, output }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_transpose_32");
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 1, resource: { buffer: input } },
            { binding: 3, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return { destroy() {} };
      },

      /** Bunch-Kaufman symmetric indefinite factorization P A P^T = L * D * L^T (n <= 32, 1x1 + 2x2 pivots!). */
      async encodeLdlt32(encoder, { n, A, L, D, piv, ldA = n }) {
        if (!Number.isInteger(n) || n < 1 || n > 32) throw new RangeError(`encodeLdlt32: n must be in 1..32 (got ${n})`);
        const pipe = await getPipeline("solver", "solver_extended", "sytrf_ldlt_32");
        const u = makeUniform(new Uint32Array([n, ldA, 0, 0, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 4, resource: { buffer: L } }, { binding: 5, resource: { buffer: D } },
            { binding: 7, resource: { buffer: piv } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      /** Solve A * X = B using symmetric indefinite LDL^T factors from `encodeLdlt32`. */
      async encodeLdltSolve32(encoder, { n, nrhs = 1, L, D, piv, B, X, ldB = nrhs, ldX = nrhs }) {
        if (!Number.isInteger(n) || n < 1 || n > 32) throw new RangeError(`encodeLdltSolve32: n must be in 1..32 (got ${n})`);
        const pipe = await getPipeline("solver", "solver_extended", "ldlt_solve_32");
        const u = makeUniform(new Uint32Array([n, nrhs, ldB, ldX, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: L } },
            { binding: 2, resource: { buffer: D } }, { binding: 3, resource: { buffer: B } },
            { binding: 4, resource: { buffer: X } }, { binding: 8, resource: { buffer: piv } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nrhs / 32)); pass.end();
        return u;
      },

      /** Compute exact extended-precision df64 residual R = B - A * X (with auto-canary Dekker fallback). */
      async encodeRefineResidualDf64(encoder, { M, N, nrhs = 1, A, X, B, R, ldA = N, ldX = nrhs, ldB = nrhs, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const pipe = await getPipeline("solver", "solver_extended", "refine_residual_df64");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, nrhs, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldX, true); dv.setUint32(20, ldB, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: X } }, { binding: 3, resource: { buffer: B } },
            { binding: 4, resource: { buffer: R } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((M * nrhs) / 256));
        pass.end();
        return u;
      },

      /** Turnkey blocked Cholesky factorization A = L * L^T (in-place lower triangle of A, 16 KiB device safe!). */
      async encodeBlockedPotrf(encoder, { N, A, info, ldA = N }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedPotrf: N must be positive (got ${N})`);
        const blockSz = (maxSmem >= 24704 && (N & 3) === 0 && (ldA & 3) === 0) ? 64 : 32;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const LDiag = device.createBuffer({ size: Math.max(16, blockSz * blockSz * 4), usage: S });
        const XPanel = device.createBuffer({ size: Math.max(16, N * blockSz * 4), usage: S });
        const cleanup = [LDiag, XPanel];
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          cleanup.push(await this.encodePotrfDiag64(encoder, { nb, ldA, offA: j * ldA + j, stepJ: j, A, LDiag, info }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await wg.blas.encodeTrsmRltDiag(encoder, {
              M: rem, nb, L: LDiag, B: A, XPanel, ldL: nb, ldB: ldA, offL: 0, offB: (j + nb) * ldA + j, alpha: 1.0,
            }));
            if ((nb & 3) === 0 && (ldA & 3) === 0 && (rem & 3) === 0 && (((j + nb) * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSyrkLower(encoder, {
                N: rem, K: nb, A: XPanel, C: A, alpha: -1.0, beta: 1.0, ldA: nb, ldC: ldA, offA: 0, offC: (j + nb) * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rem * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(A, ((j + nb + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rem, N: rem, K: nb, A: XPanel, B: XPanel, C: trail, transA: false, transB: true, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + nb + r) * ldA + (j + nb)) * 4, (r + 1) * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey blocked LU factorization with partial pivoting P * A = L * U (in-place A, 16 KiB device safe!). */
      async encodeBlockedGetrf(encoder, { N, A, ipiv, info, ldA = N }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedGetrf: N must be positive (got ${N})`);
        const blockSz = (maxSmem >= 24832 && (N & 3) === 0 && (ldA & 3) === 0) ? 64 : 32;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const LDiag = device.createBuffer({ size: Math.max(16, blockSz * blockSz * 4), usage: S });
        const LPanel = device.createBuffer({ size: Math.max(16, N * blockSz * 4), usage: S });
        const UPanel = device.createBuffer({ size: Math.max(16, blockSz * N * 4), usage: S });
        const cleanup = [LDiag, LPanel, UPanel];
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          cleanup.push(await this.encodeGetrfPanel64(encoder, { N, j, nb, ldA, A, ipiv, LDiag, LPanel, info }));
          cleanup.push(await this.encodeLaswpRows(encoder, { N, ldA, j, nb, ipiv, A }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await this.encodeStrsmLlnUnit64(encoder, { nb, rem, ldA, offA: j * ldA + (j + nb), LDiag, A, UPanel }));
            if ((rem & 3) === 0 && (nb & 3) === 0 && (ldA & 3) === 0 && (((j + nb) * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSgemm(encoder, {
                M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: A,
                alpha: -1.0, beta: 1.0, ldA: nb, ldB: rem, ldC: ldA, offA: 0, offB: 0, offC: (j + nb) * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rem * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(A, ((j + nb + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + nb + r) * ldA + (j + nb)) * 4, rem * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey blocked Householder QR factorization A = Q * R (in-place R + reflectors in A, tau in tauOut). */
      async encodeBlockedGeqrf(encoder, { M, N, A, tauOut, ldA = N }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || M < N || N < 1) {
          throw new RangeError(`encodeBlockedGeqrf: requires M >= N >= 1 (got ${M}x${N})`);
        }
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const VPanel = device.createBuffer({ size: Math.max(16, M * 32 * 4), usage: S });
        const TMat = device.createBuffer({ size: 32 * 32 * 4, usage: S });
        const WPanel = device.createBuffer({ size: Math.max(16, 32 * N * 4), usage: S });
        const cleanup = [VPanel, TMat, WPanel];

        for (let j = 0; j < N; j += 32) {
          const nb = Math.min(32, N - j);
          const rows = M - j;
          cleanup.push(await this.encodeGeqrfPanel32(encoder, { M, j, nb, ldA, A, VPanel, TMat, tauOut }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await this.encodeQrApplyTw(encoder, { rows, rem, ldA, offA: j * ldA + (j + nb), VPanel, TMat, A, WPanel }));
            if ((rem & 3) === 0 && (ldA & 3) === 0 && ((j * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSgemm(encoder, {
                M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: A,
                alpha: -1.0, beta: 1.0, ldA: nb, ldB: rem, ldC: ldA, offA: 0, offB: 0, offC: j * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rows * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rows; r++) {
                encoder.copyBufferToBuffer(A, ((j + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rows; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + r) * ldA + (j + nb)) * 4, rem * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey SPD linear solver A * X = B via Blocked Cholesky + TRSM + optional df64 Iterative Refinement! */
      async solveCholesky({ N, A, B, X, nrhs = 1, refineIters = 0, useFma }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const AWork = device.createBuffer({ size: Math.max(16, N * N * 4), usage: S });
        const YBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const infoBuf = device.createBuffer({ size: 16, usage: S });
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const RBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const dXBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveCholesky" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 4);
          handles.push(await this.encodeBlockedPotrf(enc, { N, A: AWork, info: infoBuf }));
          handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B, C: YBuf, side: "left", upper: false, trans: false }));
          handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: YBuf, C: X, side: "left", upper: false, trans: true }));

          for (let it = 0; it < refineIters; it++) {
            handles.push(await this.encodeRefineResidualDf64(enc, { M: N, N, nrhs, A, X, B, R: RBuf, useFma }));
            handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: RBuf, C: YBuf, side: "left", upper: false, trans: false }));
            handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: YBuf, C: dXBuf, side: "left", upper: false, trans: true }));
            handles.push(await wg.tensor.encodeElementwise(enc, {
              shape: [N * nrhs], strA: [1], strB: [1], A: X, B: dXBuf, D: YBuf, op: 0, alpha: 1.0, beta: 1.0,
            }));
            enc.copyBufferToBuffer(YBuf, 0, X, 0, N * nrhs * 4);
          }
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          device.queue.submit([enc.finish()]);
          await rdInfo.mapAsync(GPUMapMode.READ);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          rdInfo.unmap();
          return { info };
        } finally {
          for (const h of handles) h?.destroy?.();
          [AWork, YBuf, infoBuf, rdInfo, RBuf, dXBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Turnkey general non-symmetric linear solver A * X = B via Blocked LU + Partial Pivoting + TRSM + optional df64 Iterative Refinement! */
      async solveLu({ N, A, B, X, nrhs = 1, refineIters = 0, useFma }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const AWork = device.createBuffer({ size: Math.max(16, N * N * 4), usage: S });
        const PBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const YBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const ipivBuf = device.createBuffer({ size: Math.max(16, N * 4), usage: S });
        const infoBuf = device.createBuffer({ size: 16, usage: S });
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const rdIpiv = device.createBuffer({ size: Math.max(16, N * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const RBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const dXBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveLu" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 4);
          handles.push(await this.encodeBlockedGetrf(enc, { N, A: AWork, ipiv: ipivBuf, info: infoBuf }));
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          enc.copyBufferToBuffer(ipivBuf, 0, rdIpiv, 0, N * 4);
          device.queue.submit([enc.finish()]);

          await Promise.all([rdInfo.mapAsync(GPUMapMode.READ), rdIpiv.mapAsync(GPUMapMode.READ)]);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          const ipiv = new Uint32Array(rdIpiv.getMappedRange().slice(0));
          rdInfo.unmap(); rdIpiv.unmap();

          const perm = new Uint32Array(N);
          for (let i = 0; i < N; i++) perm[i] = i;
          for (let i = 0; i < N; i++) {
            const p = ipiv[i];
            if (p !== i && p < N) { const t = perm[i]; perm[i] = perm[p]; perm[p] = t; }
          }
          const idxFlat = new Uint32Array(N * nrhs);
          for (let r = 0; r < N; r++) {
            for (let c = 0; c < nrhs; c++) idxFlat[r * nrhs + c] = perm[r] * nrhs + c;
          }
          const idxBuf = device.createBuffer({ size: Math.max(16, idxFlat.byteLength), usage: S });
          device.queue.writeBuffer(idxBuf, 0, idxFlat);

          try {
            const enc2 = device.createCommandEncoder({ label: "wgnum:solveLu_trisolve" });
            handles.push(await wg.core.encodeGatherF32(enc2, { n: N * nrhs, src: B, indices: idxBuf, dst: PBuf }));
            handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: PBuf, C: YBuf, side: "left", upper: false, trans: false, unitDiag: true }));
            handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: YBuf, C: X, side: "left", upper: true, trans: false, unitDiag: false }));

            for (let it = 0; it < refineIters; it++) {
              handles.push(await this.encodeRefineResidualDf64(enc2, { M: N, N, nrhs, A, X, B, R: RBuf, useFma }));
              handles.push(await wg.core.encodeGatherF32(enc2, { n: N * nrhs, src: RBuf, indices: idxBuf, dst: PBuf }));
              handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: PBuf, C: YBuf, side: "left", upper: false, trans: false, unitDiag: true }));
              handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: YBuf, C: dXBuf, side: "left", upper: true, trans: false, unitDiag: false }));
              handles.push(await wg.tensor.encodeElementwise(enc2, {
                shape: [N * nrhs], strA: [1], strB: [1], A: X, B: dXBuf, D: YBuf, op: 0, alpha: 1.0, beta: 1.0,
              }));
              enc2.copyBufferToBuffer(YBuf, 0, X, 0, N * nrhs * 4);
            }
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { info };
          } finally {
            idxBuf.destroy();
          }
        } finally {
          for (const h of handles) h?.destroy?.();
          [AWork, PBuf, YBuf, ipivBuf, infoBuf, rdInfo, rdIpiv, RBuf, dXBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Thin rectangular SVD A (M x N) = U (M x N) * diag(S[N]) * V^T (N x N) for M >= N, N <= 32! */
      async encodeSvdRectThin(encoder, { M, N, A, U, S, V, sweeps = 10 }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || N < 1 || N > 32 || M < N) {
          throw new RangeError(`encodeSvdRectThin: requires M >= N and N in 1..32 (got ${M}x${N})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Q32 = device.createBuffer({ size: Math.max(16, M * 32 * 4), usage: SB });
        const R32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Ur32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const S32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const V32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const U32 = N === 32 ? U : device.createBuffer({ size: Math.max(16, M * 32 * 4), usage: SB });
        const cleanup = [Q32, R32, Ur32, S32, V32];
        if (N !== 32) cleanup.push(U32);

        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(Q32, 0, M * 32 * 4);
          encoder.clearBuffer(R32, 0, 32 * 32 * 4);
        }
        if (N === 32) {
          encoder.copyBufferToBuffer(A, 0, Q32, 0, M * 32 * 4);
        } else {
          for (let r = 0; r < M; r++) {
            encoder.copyBufferToBuffer(A, r * N * 4, Q32, r * 32 * 4, N * 4);
          }
        }
        cleanup.push(await this.encodeTsOrthQr32(encoder, { M, P: N, Q: Q32, R: R32, completeBasis: true }));
        cleanup.push(await this.encodeGesvdj32(encoder, { A: R32, U: Ur32, S: S32, V: V32, sweeps, nActive: N }));
        cleanup.push(await this.encodeTsLift32(encoder, { M, Q: Q32, W: Ur32, out: U32 }));

        encoder.copyBufferToBuffer(S32, 0, S, 0, N * 4);
        if (N === 32) {
          encoder.copyBufferToBuffer(V32, 0, V, 0, 32 * 32 * 4);
        } else {
          for (let r = 0; r < M; r++) encoder.copyBufferToBuffer(U32, r * 32 * 4, U, r * N * 4, N * 4);
          for (let r = 0; r < N; r++) encoder.copyBufferToBuffer(V32, r * 32 * 4, V, r * N * 4, N * 4);
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey randomized Top-K symmetric eigensolver (Rayleigh-Ritz subspace iteration, K <= 32). */
      async solveSyevTopK({ N, A, V, W, k = 16, powerIters = 2, sweeps = 10, seed = 42n }) {
        if (!Number.isInteger(k) || k < 1 || k > 32 || N < 32) {
          throw new RangeError(`solveSyevTopK: requires N >= 32 and k in 1..32 (got N=${N}, k=${k})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Q = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const Y = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const R = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const B = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const V32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const W32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const VFull = k === 32 ? V : device.createBuffer({ size: N * 32 * 4, usage: SB });
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveSyevTopK" });
          handles.push(await wg.rand.encodePhiloxNormal(enc, { nVec4: (N * 32) >>> 2, output: Q, seed }));
          handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q, R }));
          for (let it = 0; it < powerIters; it++) {
            handles.push(await this.encodeTsGemmNN32(enc, { M: N, K: N, A, Q, Y }));
            enc.copyBufferToBuffer(Y, 0, Q, 0, N * 32 * 4);
            handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q, R }));
          }
          handles.push(await this.encodeTsGemmNN32(enc, { M: N, K: N, A, Q, Y }));
          handles.push(await this.encodeTsGram32(enc, { M: N, Q, Y, B }));
          handles.push(await this.encodeSyevj32(enc, { A: B, V: V32, W: W32, sweeps, descending: true }));
          handles.push(await this.encodeTsLift32(enc, { M: N, Q, W: V32, out: VFull }));
          enc.copyBufferToBuffer(W32, 0, W, 0, k * 4);
          if (k < 32) {
            for (let r = 0; r < N; r++) enc.copyBufferToBuffer(VFull, r * 32 * 4, V, r * k * 4, k * 4);
          }
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        } finally {
          for (const h of handles) h?.destroy?.();
          [Q, Y, R, B, V32, W32].forEach((b) => b.destroy());
          if (k !== 32) VFull.destroy();
        }
      },

      /** Turnkey randomized low-rank SVD (Halko-Martinsson-Tropp, rank <= 32, A is M x N). */
      async solveSvdLowRank({ M, N, A, U, S, V, rank = 16, powerIters = 1, sweeps = 10, seed = 42n }) {
        if (!Number.isInteger(rank) || rank < 1 || rank > 32 || M < 32 || N < 32) {
          throw new RangeError(`solveSvdLowRank: requires M, N >= 32 and rank in 1..32 (got ${M}x${N}, rank=${rank})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Omega = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const Q = device.createBuffer({ size: M * 32 * 4, usage: SB });
        const Z = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const R = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const B = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Ub = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Vb = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const S32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const U32 = rank === 32 ? U : device.createBuffer({ size: M * 32 * 4, usage: SB });
        const V32 = rank === 32 ? V : device.createBuffer({ size: N * 32 * 4, usage: SB });
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveSvdLowRank" });
          handles.push(await wg.rand.encodePhiloxNormal(enc, { nVec4: (N * 32) >>> 2, output: Omega, seed }));
          handles.push(await this.encodeTsGemmNN32(enc, { M, K: N, A, Q: Omega, Y: Q }));
          handles.push(await this.encodeTsOrthQr32(enc, { M, P: 32, Q, R }));
          for (let it = 0; it < powerIters; it++) {
            handles.push(await this.encodeTsGemmTN32(enc, { M, N, A, Q, Z }));
            handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q: Z, R }));
            handles.push(await this.encodeTsGemmNN32(enc, { M, K: N, A, Q: Z, Y: Q }));
            handles.push(await this.encodeTsOrthQr32(enc, { M, P: 32, Q, R }));
          }
          handles.push(await this.encodeTsGemmTN32(enc, { M, N, A, Q, Z }));
          handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q: Z, R }));
          handles.push(await this.encodeTsTranspose32(enc, { input: R, output: B }));
          handles.push(await this.encodeGesvdj32(enc, { A: B, U: Ub, S: S32, V: Vb, sweeps }));
          handles.push(await this.encodeTsLift32(enc, { M, Q, W: Ub, out: U32 }));
          handles.push(await this.encodeTsLift32(enc, { M: N, Q: Z, W: Vb, out: V32 }));
          enc.copyBufferToBuffer(S32, 0, S, 0, rank * 4);
          if (rank < 32) {
            for (let r = 0; r < M; r++) enc.copyBufferToBuffer(U32, r * 32 * 4, U, r * rank * 4, rank * 4);
            for (let r = 0; r < N; r++) enc.copyBufferToBuffer(V32, r * 32 * 4, V, r * rank * 4, rank * 4);
          }
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        } finally {
          for (const h of handles) h?.destroy?.();
          [Omega, Q, Z, R, B, Ub, Vb, S32].forEach((b) => b.destroy());
          if (rank !== 32) { U32.destroy(); V32.destroy(); }
        }
      },
    },

    /** Encode wgSPARSE high-throughput sparse routines onto a `GPUCommandEncoder`. */
    sparse: {
      csrToSell32,
      analyzeLevelSets,

      async encodeSpmvCsr(encoder, { rows, rowPtr, colIdx, vals, x, y, alpha = 1.0, beta = 0.0, mode = "scalar" }) {
        if (mode !== "scalar" && mode !== "vec8") {
          throw new RangeError(`encodeSpmvCsr: mode must be "scalar" or "vec8" (got "${mode}")`);
        }
        const ep = mode === "vec8" ? "spmv_csr_vec8" : "spmv_csr_scalar";
        const pipe = await getPipeline("sparse", "spmv_csr", ep);
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, beta, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(mode === "vec8" ? Math.ceil(rows / 32) : Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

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

      async encodeSpmvBsr3x3(encoder, { blockRows, rowPtr, colIdx, vals, x, y, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmv_bsr3x3");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, blockRows, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, beta, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(blockRows / 256)));
        pass.end();
        return u;
      },

      async encodeSpmmCsr(encoder, { rows, N, rowPtr, colIdx, vals, B, C, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmm_csr");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, N, true); dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(rows / 8), Math.ceil(N / 32));
        pass.end();
        return u;
      },

      async encodeSddmmCsr(encoder, { rows, K, rowPtr, colIdx, A, B, CVals, alpha = 1.0, beta = 0.0 }) {
        if (!Number.isInteger(K) || K <= 0 || (K & 3) !== 0) {
          throw new RangeError(`encodeSddmmCsr: K must be a positive multiple of 4 (got ${K})`);
        }
        const pipe = await getPipeline("sparse", "sddmm_csr");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, K >>> 2, true); dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: A } },
            { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: CVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

      async encodeGtsvBatched64(encoder, { m, batch, dl, d, du, rhs, x, info }) {
        if (!Number.isInteger(m) || m < 2 || m > 64) {
          throw new RangeError(`encodeGtsvBatched64: m must be in 2..64 (got ${m})`);
        }
        const pipe = await getPipeline("sparse", "gtsv_batched_64", info ? "gtsv_batched_64_checked" : "main");
        const u = makeUniform(new Uint32Array([m, batch, 0, 0]));
        const entries = [
          { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: dl } },
          { binding: 2, resource: { buffer: d } }, { binding: 3, resource: { buffer: du } },
          { binding: 4, resource: { buffer: rhs } }, { binding: 5, resource: { buffer: x } },
        ];
        if (info) entries.push({ binding: 6, resource: { buffer: info } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 32));
        pass.end();
        return u;
      },

      async encodeCsrColorStep(encoder, { rows, roundColor, seed = 0x9e3779b9, rowPtr, colIdx, colorIn, colorOut }) {
        const pipe = await getPipeline("sparse", "csrcolor_jp");
        const u = makeUniform(new Uint32Array([rows, roundColor >>> 0, seed >>> 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: colorIn } },
            { binding: 4, resource: { buffer: colorOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(rows / 256));
        pass.end();
        return u;
      },

      async encodeSpsvLevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, vals, rhs, x, upper = false }) {
        const pipe = await getPipeline("sparse", "spsv_levelset", upper ? "spsv_upper" : "spsv_lower");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: vals } }, { binding: 5, resource: { buffer: rhs } },
            { binding: 6, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      async encodeIc0LevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, AVals, LVals }) {
        const pipe = await getPipeline("sparse", "ic0_levelset", "ic0_level_step");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: AVals } }, { binding: 5, resource: { buffer: LVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      async encodeTransposeLToU(encoder, { nnz, l2uMap, LIn, UOut }) {
        const pipe = await getPipeline("sparse", "ic0_levelset", "transpose_l_to_u");
        const u = makeUniform(new Uint32Array([nnz, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: l2uMap } },
            { binding: 2, resource: { buffer: LIn } }, { binding: 3, resource: { buffer: UOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(nnz / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey GPU Jacobi-Preconditioned Conjugate Gradient solver for SPD CSR matrices A*x = b.
       * Uses auto-canary df64 inner products (Dekker fallback on unfused-FMA devices), periodic
       * residual replacement (`r = b - A*x` every `refreshEvery` iterations), and ALWAYS computes
       * a fresh SpMV true residual `||b - A*x||_2 / ||b||_2` on exit!
       */
      async solvePcgJacobi({ rows, rowPtr, colIdx, vals, b, invDiag, x, maxIters = 120, refreshEvery = 40, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const [pipeSpmv, pInit, pRedIni, pPap, pRedPap, pUpdXr, pRedRz, pUpdP, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "pcg_ops", "pcg_init"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_init"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_update_xr_dot"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_rz_beta"),
          getPipeline("sparse", "pcg_ops", "pcg_update_p"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufZ = device.createBuffer({ size: rows * 4, usage: S });
        const bufP = device.createBuffer({ size: rows * 4, usage: S });
        const bufAp = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 48, usage: S | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 48, usage: CD | GPUBufferUsage.MAP_READ });
        const rdNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const abPcg = new ArrayBuffer(16), dvP = new DataView(abPcg);
        dvP.setUint32(0, rows, true); dvP.setUint32(4, wgRed, true);
        dvP.setFloat32(8, 0.0, true); dvP.setUint32(12, effectiveFma ? 1 : 0, true);
        const uPcg = makeUniform(new Uint8Array(abPcg));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true); // r = -1*A*x + 1*r (= b - A*x)
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpmv = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } },   { binding: 5, resource: { buffer: bufAp } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } },      { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgInit = device.createBindGroup({ layout: pInit.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 6, resource: { buffer: invDiag } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedIni = device.createBindGroup({ layout: pRedIni.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgPap = device.createBindGroup({ layout: pPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedPap = device.createBindGroup({ layout: pRedPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufAp } },
          { binding: 6, resource: { buffer: invDiag } }, { binding: 7, resource: { buffer: bufPart } },
          { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgRedRz = device.createBindGroup({ layout: pRedRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solvePcgJacobi" });
          // Compute ||b||_2^2 in df64
          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          // Initial true residual r = b - A*x
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pInit); pass.setBindGroup(0, bgInit); pass.dispatchWorkgroups(wgRed); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass();
            pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpmv); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pPap); pass.setBindGroup(0, bgPap); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pRedPap); pass.setBindGroup(0, bgRedPap); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pRedRz); pass.setBindGroup(0, bgRedRz); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();

            // Periodic true residual replacement (eliminates recursive residual drift!)
            if (refreshEvery > 0 && (it + 1) < maxIters && ((it + 1) % refreshEvery) === 0) {
              enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
              pass = enc.beginComputePass();
              pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
              pass = enc.beginComputePass();
              pass.setPipeline(pInit); pass.setBindGroup(0, bgInit); pass.dispatchWorkgroups(wgRed); pass.end();
              pass = enc.beginComputePass();
              pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();
            }
          }

          // Snapshot recursive state before final true residual SpMV
          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 48);

          // Mandatory fresh SpMV true residual r_true = b - A*x -> df64 norm!
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([
            rdState.mapAsync(GPUMapMode.READ),
            rdBNrm.mapAsync(GPUMapMode.READ),
            rdNrm.mapAsync(GPUMapMode.READ),
          ]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          const trueRelRes = Math.sqrt(Math.max(rTrue2, 0)) / denom;
          const recursiveRelRes = Math.sqrt(Math.max(st[6] + st[7], 0)) / denom;
          return { iterations: maxIters, trueRelRes, recursiveRelRes, bNorm };
        } finally {
          [bufR, bufZ, bufP, bufAp, bufPart, bufState, bufNrm, rdState, rdNrm, rdBNrm, uPcg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },

      /** Deadlock-free topological level-set ILU(0) factorization step for general non-symmetric CSR. */
      async encodeIlu0LevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, diagPos, AVals, LUVals }) {
        const pipe = await getPipeline("sparse", "sparse_extended", "ilu0_level_step");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: diagPos } }, { binding: 5, resource: { buffer: AVals } },
            { binding: 8, resource: { buffer: LUVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      /** Multi-RHS level-set sparse triangular solve (`SpSM`): L*X = B or U*X = B (row-major rows x nrhs). */
      async encodeSpsmLevelStep(encoder, { levelStart, levelCount, nrhs, levelRows, rowPtr, colIdx, vals, B, X, upper = false, unitDiag = false }) {
        const pipe = await getPipeline("sparse", "sparse_extended", upper ? "spsm_upper" : "spsm_lower");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, nrhs, unitDiag ? 1 : 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 5, resource: { buffer: B } }, { binding: 6, resource: { buffer: vals } },
            { binding: 8, resource: { buffer: X } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 8), Math.ceil(nrhs / 32));
        pass.end();
        return u;
      },

      /** Sorted COO row indices -> CSR `rowPtr[0..rows]` (race-free lower-bound binary search). */
      async encodeCooToCsrPtr(encoder, { rows, nnz, sortedCooRows, rowPtrOut }) {
        const pipe = await getPipeline("sparse", "sparse_extended", "coo_to_csr_ptr");
        const u = makeUniform(new Uint32Array([rows, nnz, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: sortedCooRows } },
            { binding: 7, resource: { buffer: rowPtrOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((rows + 1) / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey CSR x CSR Sparse Matrix-Matrix Multiply (SpGEMM): returns `{ rowPtrC, colIdxC, valsC, nnzC }`.
       * Fast 2-pass register path for <= 64 distinct output columns per row; automatically falls back to
       * 100% GPU Expand-Sort-Compress (ESC) for arbitrary-width output rows (no 64-column truncation!).
       */
      async spgemmCsr({ rowsA, rowPtrA, colIdxA, valsA, rowPtrB, colIdxB, valsB }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const rowPtrC = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
        if (rowsA === 0) {
          const colIdxC = device.createBuffer({ size: 16, usage: S });
          const valsC = device.createBuffer({ size: 16, usage: S });
          return { rowPtrC, colIdxC, valsC, nnzC: 0 };
        }
        const pCnt = await getPipeline("sparse", "sparse_extended", "spgemm_count");
        const pFill = await getPipeline("sparse", "sparse_extended", "spgemm_fill");
        const countsBuf = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
        const overflow = device.createBuffer({ size: 16, usage: S });
        const rdLast = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const uCnt = makeUniform(new Uint32Array([rowsA, 0, 0, 0]));
        const temps = [countsBuf, overflow, rdLast, uCnt];
        try {
          const enc1 = device.createCommandEncoder({ label: "wgnum:spgemm_symbolic" });
          if (typeof enc1.clearBuffer === "function") {
            enc1.clearBuffer(countsBuf, 0, (rowsA + 1) * 4);
            enc1.clearBuffer(overflow, 0, 16);
          }
          const bgCnt = device.createBindGroup({
            layout: pCnt.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uCnt } }, { binding: 1, resource: { buffer: rowPtrA } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 4, resource: { buffer: colIdxB } }, { binding: 7, resource: { buffer: countsBuf } },
              { binding: 9, resource: { buffer: overflow } },
            ],
          });
          const pass1 = enc1.beginComputePass();
          pass1.setPipeline(pCnt); pass1.setBindGroup(0, bgCnt); pass1.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass1.end();
          temps.push(await wg.core.encodeExclusiveScan(enc1, { n: rowsA + 1, input: countsBuf, output: rowPtrC }));
          enc1.copyBufferToBuffer(rowPtrC, rowsA * 4, rdLast, 0, 4);
          enc1.copyBufferToBuffer(overflow, 0, rdLast, 4, 4);
          device.queue.submit([enc1.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const [nnzFast, overflowRow] = new Uint32Array(rdLast.getMappedRange().slice(0));
          rdLast.unmap();

          if (overflowRow === 0) {
            // Fast path: every row has <= 64 distinct output columns
            const colIdxC = device.createBuffer({ size: Math.max(16, nnzFast * 4), usage: S });
            const valsC = device.createBuffer({ size: Math.max(16, nnzFast * 4), usage: S });
            if (nnzFast === 0) return { rowPtrC, colIdxC, valsC, nnzC: 0 };

            const ptrStride = rowsA + 1;
            const packedPtr = device.createBuffer({ size: Math.max(16, 2 * ptrStride * 4), usage: S });
            const uFill = makeUniform(new Uint32Array([rowsA, 0, ptrStride, 0]));
            temps.push(packedPtr, uFill);

            const enc2 = device.createCommandEncoder({ label: "wgnum:spgemm_numeric" });
            enc2.copyBufferToBuffer(rowPtrA, 0, packedPtr, 0, ptrStride * 4);
            enc2.copyBufferToBuffer(rowPtrC, 0, packedPtr, ptrStride * 4, ptrStride * 4);
            const bgFill = device.createBindGroup({
              layout: pFill.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uFill } }, { binding: 1, resource: { buffer: packedPtr } },
                { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
                { binding: 4, resource: { buffer: colIdxB } }, { binding: 5, resource: { buffer: valsA } },
                { binding: 6, resource: { buffer: valsB } }, { binding: 7, resource: { buffer: colIdxC } },
                { binding: 8, resource: { buffer: valsC } },
              ],
            });
            const pass2 = enc2.beginComputePass();
            pass2.setPipeline(pFill); pass2.setBindGroup(0, bgFill); pass2.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass2.end();
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { rowPtrC, colIdxC, valsC, nnzC: nnzFast };
          }

          // Unlimited GPU Expand-Sort-Compress (ESC) path for rows with > 64 distinct output columns!
          const [pEscCnt, pEscExp, pEscPrep, pEscGather, pEscMark, pEscComp] = await Promise.all([
            getPipeline("sparse", "sparse_extended", "spgemm_esc_count_prods"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_expand"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_prep_col"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_gather_row"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_mark"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_compress"),
          ]);

          const prodCounts = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
          const prodOff = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
          temps.push(prodCounts, prodOff);

          // ESC Stage 1: count expanded products per row & exclusive scan -> totalProds
          const encE1 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_count" });
          if (typeof encE1.clearBuffer === "function") encE1.clearBuffer(prodCounts, 0, (rowsA + 1) * 4);
          const bgE1 = device.createBindGroup({
            layout: pEscCnt.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uCnt } }, { binding: 1, resource: { buffer: rowPtrA } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 7, resource: { buffer: prodCounts } },
            ],
          });
          let pass = encE1.beginComputePass();
          pass.setPipeline(pEscCnt); pass.setBindGroup(0, bgE1); pass.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass.end();
          temps.push(await wg.core.encodeExclusiveScan(encE1, { n: rowsA + 1, input: prodCounts, output: prodOff }));
          encE1.copyBufferToBuffer(prodOff, rowsA * 4, rdLast, 0, 4);
          device.queue.submit([encE1.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const totalProds = new Uint32Array(rdLast.getMappedRange().slice(0))[0];
          rdLast.unmap();

          if (totalProds === 0) {
            const colIdxC = device.createBuffer({ size: 16, usage: S });
            const valsC = device.createBuffer({ size: 16, usage: S });
            const encZ = device.createCommandEncoder({ label: "wgnum:spgemm_esc_zero" });
            if (typeof encZ.clearBuffer === "function") encZ.clearBuffer(rowPtrC, 0, (rowsA + 1) * 4);
            device.queue.submit([encZ.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { rowPtrC, colIdxC, valsC, nnzC: 0 };
          }

          // ESC Stage 2: expand raw (col, row, val), stable 2-key radix sort by (row, col), mark unique runs
          const ptrStride = rowsA + 1;
          const packedPtr = device.createBuffer({ size: Math.max(16, 2 * ptrStride * 4), usage: S });
          const rawColRow = device.createBuffer({ size: Math.max(16, 2 * totalProds * 4), usage: S });
          const rawVal = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortKey = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortIdx = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortKeyTmp = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortIdxTmp = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const flags = device.createBuffer({ size: Math.max(16, (totalProds + 1) * 4), usage: S });
          const outOff = device.createBuffer({ size: Math.max(16, (totalProds + 1) * 4), usage: S });
          const uExp = makeUniform(new Uint32Array([rowsA, 0, ptrStride, totalProds]));
          const uProds = makeUniform(new Uint32Array([totalProds, 0, 0, 0]));
          temps.push(packedPtr, rawColRow, rawVal, sortKey, sortIdx, sortKeyTmp, sortIdxTmp, flags, outOff, uExp, uProds);

          const wgsP = Math.ceil(totalProds / 256);
          const encE2 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_sort" });
          encE2.copyBufferToBuffer(rowPtrA, 0, packedPtr, 0, ptrStride * 4);
          encE2.copyBufferToBuffer(prodOff, 0, packedPtr, ptrStride * 4, ptrStride * 4);

          const bgExp = device.createBindGroup({
            layout: pEscExp.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uExp } }, { binding: 1, resource: { buffer: packedPtr } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 4, resource: { buffer: colIdxB } }, { binding: 5, resource: { buffer: valsA } },
              { binding: 6, resource: { buffer: valsB } }, { binding: 7, resource: { buffer: rawColRow } },
              { binding: 8, resource: { buffer: rawVal } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscExp); pass.setBindGroup(0, bgExp); pass.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass.end();

          // Sort Pass 1 (stable): key = raw_col, val = 0..totalProds-1
          encE2.copyBufferToBuffer(rawColRow, 0, sortKey, 0, totalProds * 4);
          const bgPrep = device.createBindGroup({
            layout: pEscPrep.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: uProds } }, { binding: 7, resource: { buffer: sortIdx } }],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscPrep); pass.setBindGroup(0, bgPrep); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeRadixSortKV(encE2, {
            n: totalProds, keysIn: sortKey, valsIn: sortIdx, keysTmp: sortKeyTmp, valsTmp: sortIdxTmp, bits: 32,
          }));

          // Sort Pass 2 (stable): key = raw_row[sortIdx[i]], val = sortIdx[i] -> globally sorted by (row, col)!
          const bgGather = device.createBindGroup({
            layout: pEscGather.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uProds } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 7, resource: { buffer: sortKey } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscGather); pass.setBindGroup(0, bgGather); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeRadixSortKV(encE2, {
            n: totalProds, keysIn: sortKey, valsIn: sortIdx, keysTmp: sortKeyTmp, valsTmp: sortIdxTmp, bits: 32,
          }));

          // Mark unique (row, col) starts & scan -> nnzC
          if (typeof encE2.clearBuffer === "function") encE2.clearBuffer(flags, 0, (totalProds + 1) * 4);
          const bgMark = device.createBindGroup({
            layout: pEscMark.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uProds } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 7, resource: { buffer: flags } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscMark); pass.setBindGroup(0, bgMark); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeExclusiveScan(encE2, { n: totalProds + 1, input: flags, output: outOff }));
          encE2.copyBufferToBuffer(outOff, totalProds * 4, rdLast, 0, 4);
          device.queue.submit([encE2.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const nnzC = new Uint32Array(rdLast.getMappedRange().slice(0))[0];
          rdLast.unmap();

          // ESC Stage 3: compress duplicate (row, col) runs & build CSR rowPtrC
          const colIdxC = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const valsC = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const outColRow = device.createBuffer({ size: Math.max(16, 2 * nnzC * 4), usage: S });
          const outRows = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const uComp = makeUniform(new Uint32Array([totalProds, nnzC, 0, 0]));
          temps.push(outColRow, outRows, uComp);

          const encE3 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_compress" });
          const bgComp = device.createBindGroup({
            layout: pEscComp.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uComp } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 3, resource: { buffer: flags } },
              { binding: 4, resource: { buffer: outOff } }, { binding: 5, resource: { buffer: rawVal } },
              { binding: 7, resource: { buffer: outColRow } }, { binding: 8, resource: { buffer: valsC } },
            ],
          });
          pass = encE3.beginComputePass();
          pass.setPipeline(pEscComp); pass.setBindGroup(0, bgComp); pass.dispatchWorkgroups(wgsP); pass.end();
          encE3.copyBufferToBuffer(outColRow, 0, colIdxC, 0, nnzC * 4);
          encE3.copyBufferToBuffer(outColRow, nnzC * 4, outRows, 0, nnzC * 4);
          temps.push(await this.encodeCooToCsrPtr(encE3, { rows: rowsA, nnz: nnzC, sortedCooRows: outRows, rowPtrOut: rowPtrC }));
          device.queue.submit([encE3.finish()]);
          await device.queue.onSubmittedWorkDone();
          return { rowPtrC, colIdxC, valsC, nnzC };
        } finally {
          for (const t of temps) t?.destroy?.();
        }
      },

      /**
       * Turnkey GPU BiCGSTAB solver for general NON-SYMMETRIC CSR systems A * x = b.
       * Uses exact df64 inner products (Dekker fallback on unfused-FMA devices) and
       * ALWAYS computes a fresh SpMV true residual `||b - A*x||_2 / ||b||_2` on exit!
       */
      async solveBiCGSTAB({ rows, rowPtr, colIdx, vals, b, x, maxIters = 120, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const [pipeSpmv, pDotR0R, pRedRho, pUpdP, pDotR0V, pRedAlp, pCompS, pDotTsTt, pRedOmg, pUpdXr, pRedRn, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_r0r"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_rho_beta"),
          getPipeline("sparse", "bicgstab_ops", "bicg_update_p"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_r0v"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_alpha"),
          getPipeline("sparse", "bicgstab_ops", "bicg_compute_s"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_ts_tt"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_omega"),
          getPipeline("sparse", "bicgstab_ops", "bicg_update_xr_norm"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_rnorm"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufR0 = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufP = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufV = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufS = device.createBuffer({ size: rows * 4, usage: S });
        const bufT = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 64, usage: S | CD | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 64, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdRNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const initState = new Float32Array(16);
        initState[0] = 1.0; initState[4] = 1.0; initState[6] = 1.0;
        device.queue.writeBuffer(bufState, 0, initState);

        const abB = new ArrayBuffer(16), dvB = new DataView(abB);
        dvB.setUint32(0, rows, true); dvB.setUint32(4, wgRed, true);
        dvB.setFloat32(8, 0.0, true); dvB.setUint32(12, effectiveFma ? 1 : 0, true);
        const uBicg = makeUniform(new Uint8Array(abB));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true);
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpV = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } },
        ]});
        const bgSpT = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufS } }, { binding: 5, resource: { buffer: bufT } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgDotR0R = device.createBindGroup({ layout: pDotR0R.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufR0 } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedRho = device.createBindGroup({ layout: pRedRho.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgDotR0V = device.createBindGroup({ layout: pDotR0V.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 3, resource: { buffer: bufR0 } },
          { binding: 5, resource: { buffer: bufV } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedAlp = device.createBindGroup({ layout: pRedAlp.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgCompS = device.createBindGroup({ layout: pCompS.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 5, resource: { buffer: bufV } }, { binding: 6, resource: { buffer: bufS } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgDotTsTt = device.createBindGroup({ layout: pDotTsTt.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 6, resource: { buffer: bufS } },
          { binding: 7, resource: { buffer: bufT } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedOmg = device.createBindGroup({ layout: pRedOmg.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 6, resource: { buffer: bufS } }, { binding: 7, resource: { buffer: bufT } },
          { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgRedRn = device.createBindGroup({ layout: pRedRn.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveBiCGSTAB" });
          if (typeof enc.clearBuffer === "function") {
            enc.clearBuffer(bufP, 0, rows * 4);
            enc.clearBuffer(bufV, 0, rows * 4);
          }
          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          enc.copyBufferToBuffer(bufR, 0, bufR0, 0, rows * 4);

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass(); pass.setPipeline(pDotR0R); pass.setBindGroup(0, bgDotR0R); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRho); pass.setBindGroup(0, bgRedRho); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpV); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pDotR0V); pass.setBindGroup(0, bgDotR0V); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedAlp); pass.setBindGroup(0, bgRedAlp); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pCompS); pass.setBindGroup(0, bgCompS); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpT); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pDotTsTt); pass.setBindGroup(0, bgDotTsTt); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedOmg); pass.setBindGroup(0, bgRedOmg); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRn); pass.setBindGroup(0, bgRedRn); pass.dispatchWorkgroups(1); pass.end();
          }

          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 64);
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdRNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([rdState.mapAsync(GPUMapMode.READ), rdBNrm.mapAsync(GPUMapMode.READ), rdRNrm.mapAsync(GPUMapMode.READ)]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdRNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdRNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          return {
            iterations: maxIters,
            trueRelRes: Math.sqrt(Math.max(rTrue2, 0)) / denom,
            recursiveRelRes: Math.sqrt(Math.max(st[10] + st[11], 0)) / denom,
            bNorm,
          };
        } finally {
          [bufR, bufR0, bufP, bufV, bufS, bufT, bufPart, bufState, bufNrm, rdState, rdBNrm, rdRNrm, uBicg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },

      /**
       * Turnkey IC(0)-Preconditioned Conjugate Gradient solver for SPD CSR matrices.
       * Automatically runs deadlock-free topological level-set IC(0) factorization,
       * L -> U transpose, level-set SpSV preconditioning inside PCG, periodic true-residual
       * refresh, and mandatory final true residual verification!
       */
      async solvePcgIc0({ rows, rowPtr, colIdx, vals, lowerRowPtr, lowerColIdx, lowerVals, upperRowPtr, upperColIdx, l2uMap, lowerSchedule, upperSchedule, b, x, maxIters = 60, refreshEvery = 25, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;

        const nnzLower = l2uMap.size >>> 2;
        const LVals = device.createBuffer({ size: Math.max(16, nnzLower * 4), usage: S | CD | CS });
        const UVals = device.createBuffer({ size: Math.max(16, nnzLower * 4), usage: S | CD | CS });
        const lowerLvlRowsBuf = device.createBuffer({ size: Math.max(16, lowerSchedule.levelRows.byteLength), usage: S | CD });
        const upperLvlRowsBuf = device.createBuffer({ size: Math.max(16, upperSchedule.levelRows.byteLength), usage: S | CD });
        device.queue.writeBuffer(lowerLvlRowsBuf, 0, lowerSchedule.levelRows);
        device.queue.writeBuffer(upperLvlRowsBuf, 0, upperSchedule.levelRows);

        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufY = device.createBuffer({ size: rows * 4, usage: S });
        const bufZ = device.createBuffer({ size: rows * 4, usage: S });
        const bufP = device.createBuffer({ size: rows * 4, usage: S });
        const bufAp = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 48, usage: S | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 48, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdRNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const [pipeSpmv, pInitZ, pRedIni, pPap, pRedPap, pUpdXr, pDotRz, pRedRz, pUpdP, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "pcg_ops", "pcg_init_from_z"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_init"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_update_xr_only"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_rz_rr_only"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_rz_beta"),
          getPipeline("sparse", "pcg_ops", "pcg_update_p"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const abPcg = new ArrayBuffer(16), dvP = new DataView(abPcg);
        dvP.setUint32(0, rows, true); dvP.setUint32(4, wgRed, true);
        dvP.setFloat32(8, 0.0, true); dvP.setUint32(12, effectiveFma ? 1 : 0, true);
        const uPcg = makeUniform(new Uint8Array(abPcg));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true);
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpmv = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufAp } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgInitZ = device.createBindGroup({ layout: pInitZ.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedIni = device.createBindGroup({ layout: pRedIni.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgPap = device.createBindGroup({ layout: pPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedPap = device.createBindGroup({ layout: pRedPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgDotRz = device.createBindGroup({ layout: pDotRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedRz = device.createBindGroup({ layout: pRedRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        const handles = [];
        const applyIc0Precond = async (enc) => {
          for (let lv = 0; lv < lowerSchedule.numLevels; lv++) {
            const st = lowerSchedule.levelPtr[lv], cnt = lowerSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeSpsvLevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: lowerLvlRowsBuf,
              rowPtr: lowerRowPtr, colIdx: lowerColIdx, vals: LVals, rhs: bufR, x: bufY, upper: false,
            }));
          }
          for (let lv = 0; lv < upperSchedule.numLevels; lv++) {
            const st = upperSchedule.levelPtr[lv], cnt = upperSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeSpsvLevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: upperLvlRowsBuf,
              rowPtr: upperRowPtr, colIdx: upperColIdx, vals: UVals, rhs: bufY, x: bufZ, upper: true,
            }));
          }
        };

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solvePcgIc0" });
          for (let lv = 0; lv < lowerSchedule.numLevels; lv++) {
            const st = lowerSchedule.levelPtr[lv], cnt = lowerSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeIc0LevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: lowerLvlRowsBuf,
              rowPtr: lowerRowPtr, colIdx: lowerColIdx, AVals: lowerVals, LVals,
            }));
          }
          handles.push(await this.encodeTransposeLToU(enc, { nnz: nnzLower, l2uMap, LIn: LVals, UOut: UVals }));

          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          await applyIc0Precond(enc);
          pass = enc.beginComputePass(); pass.setPipeline(pInitZ); pass.setBindGroup(0, bgInitZ); pass.dispatchWorkgroups(wgRed); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpmv); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pPap); pass.setBindGroup(0, bgPap); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedPap); pass.setBindGroup(0, bgRedPap); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgVec); pass.end();
            await applyIc0Precond(enc);
            pass = enc.beginComputePass(); pass.setPipeline(pDotRz); pass.setBindGroup(0, bgDotRz); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRz); pass.setBindGroup(0, bgRedRz); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();

            if (refreshEvery > 0 && (it + 1) < maxIters && ((it + 1) % refreshEvery) === 0) {
              enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
              pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
              await applyIc0Precond(enc);
              pass = enc.beginComputePass(); pass.setPipeline(pInitZ); pass.setBindGroup(0, bgInitZ); pass.dispatchWorkgroups(wgRed); pass.end();
              pass = enc.beginComputePass(); pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();
            }
          }

          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 48);
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdRNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([rdState.mapAsync(GPUMapMode.READ), rdBNrm.mapAsync(GPUMapMode.READ), rdRNrm.mapAsync(GPUMapMode.READ)]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdRNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdRNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          return {
            iterations: maxIters,
            trueRelRes: Math.sqrt(Math.max(rTrue2, 0)) / denom,
            recursiveRelRes: Math.sqrt(Math.max(st[6] + st[7], 0)) / denom,
            bNorm,
          };
        } finally {
          for (const h of handles) h?.destroy?.();
          [LVals, UVals, lowerLvlRowsBuf, upperLvlRowsBuf, bufR, bufY, bufZ, bufP, bufAp, bufPart, bufState, bufNrm, rdState, rdBNrm, rdRNrm, uPcg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },
    },

    /** Encode wgFFT (cuFFT pillar: 1D C2C, R2C/C2R, 2D C2C & Transpose, 14-digit df64 1D FFT). */
    fft: {
      buildDf64FftTwiddles,

      async encodeFft1dC2C(encoder, { n, batch, input, output, inverse = false, scale }) {
        if (!isPow2(n) || n < 64 || n > 2048) {
          throw new RangeError(`encodeFft1dC2C: n must be a power of 2 in 64..2048 (got ${n})`);
        }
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

      async encodeFft1d64Multi(encoder, { batch, input, output, inverse = false, scale }) {
        const pipe = await getPipeline("fft", "fft_1d_c2c", "fft_1d_64_multi");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, 64, true); dv.setUint32(4, 6, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / 64 : 1.0), true);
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
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(batch / 16));
        pass.end();
        return u;
      },

      async encodeFft1dR2C(encoder, { n, batch, input, output, scale = 1.0 }) {
        if (!isPow2(n) || n < 128 || n > 4096) {
          throw new RangeError(`encodeFft1dR2C: n must be a power of 2 in 128..4096 (got ${n})`);
        }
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
        if (!isPow2(n) || n < 128 || n > 4096) {
          throw new RangeError(`encodeFft1dC2R: n must be a power of 2 in 128..4096 (got ${n})`);
        }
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

      /** Full 2D Complex-to-Complex FFT (row 1D FFT -> transpose -> col 1D FFT -> transpose). Supports input === output; scratch must be distinct. */
      async encodeFft2dC2C(encoder, { H, W, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 64 || W > 2048) {
          throw new RangeError(`encodeFft2dC2C: H and W must be powers of 2 in 64..2048 (got ${H}x${W})`);
        }
        if (scratch === input || scratch === output) {
          throw new RangeError("encodeFft2dC2C: scratch buffer must be distinct from input and output");
        }
        const sRow = inverse ? 1.0 / W : 1.0;
        const sCol = scale ?? (inverse ? 1.0 / H : 1.0);
        const u1 = await this.encodeFft1dC2C(encoder, { n: W, batch: batch * H, input, output: scratch, inverse, scale: sRow });
        const u2 = await this.encodeTranspose2d(encoder, { H, W, batch, input: scratch, output });
        const u3 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * W, input: output, output: scratch, inverse, scale: sCol });
        const u4 = await this.encodeTranspose2d(encoder, { H: W, W: H, batch, input: scratch, output });
        return makeCompositeHandle([u1, u2, u3, u4]);
      },

      async encodeFft1dDf64(encoder, { n, batch, input, twiddles, output, inverse = false, scale, useFma }) {
        if (!isPow2(n) || n < 64 || n > 1024) {
          throw new RangeError(`encodeFft1dDf64: n must be a power of 2 in 64..1024 (got ${n})`);
        }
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

      /**
       * Four-Step Large-N 1D Complex-to-Complex FFT (4,096 .. 4,194,304!).
       * Uses Bailey's 4-step algorithm with fused `transpose_twiddle_c2c` (24-bit Cody-Waite trig).
       * Supports `input === output`; `scratch` must be distinct (`batch * n * 8` bytes).
       */
      async encodeFft1dFourStep(encoder, { n, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(n) || n < 4096 || n > 4194304) {
          throw new RangeError(`encodeFft1dFourStep: n must be a power of 2 in 4096..4194304 (got ${n})`);
        }
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({
          size: batch * n * 8,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft1dFourStep: scratch buffer must be distinct from input and output");
        }
        const logN = Math.round(Math.log2(n));
        const n1 = 1 << (logN >>> 1);
        const n2 = n / n1;
        const dir = inverse ? 1.0 : -1.0;
        const effScale = scale ?? (inverse ? 1.0 / n : 1.0);

        const u1 = await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input, output: scBuf });
        const u2 = await this.encodeFft1dC2C(encoder, { n: n1, batch: batch * n2, input: scBuf, output, inverse, scale: 1.0 });
        const u3 = await this.encodeTranspose2d(encoder, { H: n2, W: n1, batch, input: output, output: scBuf, twiddleDir: dir });
        const u4 = await this.encodeFft1dC2C(encoder, { n: n2, batch: batch * n1, input: scBuf, output, inverse, scale: effScale });
        const u5 = await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input: output, output: scBuf });
        encoder.copyBufferToBuffer(scBuf, 0, output, 0, batch * n * 8);
        const handles = [u1, u2, u3, u4, u5];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /**
       * Arbitrary-Length 1D Complex-to-Complex FFT (ANY integer n >= 2: primes, 96, 100, 300, 1000, ...!).
       * Automatically routes power-of-2 sizes to direct/four-step FFT and all non-power-of-2 or
       * small sizes through exact Bluestein Chirp-Z convolution with 24-bit Cody-Waite trig!
       */
      async encodeFft1dArbitrary(encoder, { n, batch = 1, input, output, inverse = false, scale }) {
        if (!Number.isInteger(n) || n < 2) {
          throw new RangeError(`encodeFft1dArbitrary: n must be an integer >= 2 (got ${n})`);
        }
        if (isPow2(n) && n >= 64 && n <= 2048) {
          return this.encodeFft1dC2C(encoder, { n, batch, input, output, inverse, scale });
        }
        if (isPow2(n) && n >= 4096 && n <= 4194304) {
          return this.encodeFft1dFourStep(encoder, { n, batch, input, output, inverse, scale });
        }
        // Bluestein padded power-of-2 length M >= max(64, 2*n - 1), capped at N <= 2,097,152 (M <= 4,194,304)
        if (n > 2097152) throw new RangeError(`encodeFft1dArbitrary: n=${n} exceeds max Bluestein length (2,097,152)`);
        let m = 64;
        while (m < 2 * n - 1) m *= 2;

        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const bufA = device.createBuffer({ size: batch * m * 8, usage: S });
        const bufFA = device.createBuffer({ size: batch * m * 8, usage: S });
        const bufB = device.createBuffer({ size: m * 8, usage: S });
        const bufFB = device.createBuffer({ size: m * 8, usage: S });

        const [pA, pB, pMul, pPost] = await Promise.all([
          getPipeline("fft", "fft_bluestein", "bluestein_prep_a"),
          getPipeline("fft", "fft_bluestein", "bluestein_prep_b"),
          getPipeline("fft", "fft_bluestein", "bluestein_cmul"),
          getPipeline("fft", "fft_bluestein", "bluestein_post"),
        ]);

        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));

        const runPow2 = (inB, outB, bCnt, inv, sc) =>
          m <= 2048
            ? this.encodeFft1dC2C(encoder, { n: m, batch: bCnt, input: inB, output: outB, inverse: inv, scale: sc })
            : this.encodeFft1dFourStep(encoder, { n: m, batch: bCnt, input: inB, output: outB, inverse: inv, scale: sc });

        const bgA = device.createBindGroup({
          layout: pA.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } }, { binding: 3, resource: { buffer: bufA } }],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pA); pass.setBindGroup(0, bgA); pass.dispatchWorkgroups(Math.ceil((batch * m) / 256)); pass.end();

        const bgB = device.createBindGroup({
          layout: pB.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 3, resource: { buffer: bufB } }],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pB); pass.setBindGroup(0, bgB); pass.dispatchWorkgroups(Math.ceil(m / 256)); pass.end();

        const hFA = await runPow2(bufA, bufFA, batch, false, 1.0);
        const hFB = await runPow2(bufB, bufFB, 1, false, 1.0);

        const bgMul = device.createBindGroup({
          layout: pMul.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: bufFA } },
            { binding: 2, resource: { buffer: bufFB } }, { binding: 3, resource: { buffer: bufA } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pMul); pass.setBindGroup(0, bgMul); pass.dispatchWorkgroups(Math.ceil((batch * m) / 256)); pass.end();

        const hInv = await runPow2(bufA, bufFA, batch, true, 1.0 / m);

        const bgPost = device.createBindGroup({
          layout: pPost.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: bufFA } }, { binding: 3, resource: { buffer: output } }],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pPost); pass.setBindGroup(0, bgPost); pass.dispatchWorkgroups(Math.ceil((batch * n) / 256)); pass.end();

        return makeCompositeHandle([u, hFA, hFB, hInv, bufA, bufFA, bufB, bufFB]);
      },

      /** Full 2D Real-to-Complex FFT: real `[batch, H, W]` -> complex `[batch, H, W/2 + 1]`. */
      async encodeFft2dR2C(encoder, { H, W, batch = 1, input, scratch, output, scale = 1.0 }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 128 || W > 4096) {
          throw new RangeError(`encodeFft2dR2C: requires H in 64..2048 and W in 128..4096 (powers of 2; got ${H}x${W})`);
        }
        const halfW = (W >>> 1) + 1;
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({
          size: batch * H * halfW * 8,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft2dR2C: scratch must be distinct from input and output");
        }
        const u1 = await this.encodeFft1dR2C(encoder, { n: W, batch: batch * H, input, output: scBuf, scale: 1.0 });
        const u2 = await this.encodeTranspose2d(encoder, { H, W: halfW, batch, input: scBuf, output });
        const u3 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * halfW, input: output, output: scBuf, inverse: false, scale });
        const u4 = await this.encodeTranspose2d(encoder, { H: halfW, W: H, batch, input: scBuf, output });
        const handles = [u1, u2, u3, u4];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /** Full 2D Complex-to-Real Inverse FFT: complex `[batch, H, W/2 + 1]` -> real `[batch, H, W]`. */
      async encodeFft2dC2R(encoder, { H, W, batch = 1, input, scratch, output, scale }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 128 || W > 4096) {
          throw new RangeError(`encodeFft2dC2R: requires H in 64..2048 and W in 128..4096 (powers of 2; got ${H}x${W})`);
        }
        const halfW = (W >>> 1) + 1;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({ size: batch * H * halfW * 8, usage: S });
        const tmpC = device.createBuffer({ size: batch * H * halfW * 8, usage: S });
        const u1 = await this.encodeTranspose2d(encoder, { H, W: halfW, batch, input, output: scBuf });
        const u2 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * halfW, input: scBuf, output: tmpC, inverse: true, scale: 1.0 / H });
        const u3 = await this.encodeTranspose2d(encoder, { H: halfW, W: H, batch, input: tmpC, output: scBuf });
        const u4 = await this.encodeFft1dC2R(encoder, { n: W, batch: batch * H, input: scBuf, output, scale: scale ?? (1.0 / (W >>> 1)) });
        const handles = [u1, u2, u3, u4, tmpC];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /** Full 3D Complex-to-Complex FFT `[batch, D, H, W]` (D, H, W powers of 2 in 64..2048). */
      async encodeFft3dC2C(encoder, { D, H, W, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(D) || D < 64 || D > 2048 || !isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 64 || W > 2048) {
          throw new RangeError(`encodeFft3dC2C: D, H, W must be powers of 2 in 64..2048 (got ${D}x${H}x${W})`);
        }
        const ownScratch = !scratch;
        const totalBytes = batch * D * H * W * 8;
        const scBuf = scratch ?? device.createBuffer({
          size: totalBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft3dC2C: scratch must be distinct from input and output");
        }
        const sD = scale ?? (inverse ? 1.0 / D : 1.0);
        const u2d = await this.encodeFft2dC2C(encoder, { H, W, batch: batch * D, input, scratch: scBuf, output, inverse });
        const uT1 = await this.encodeTranspose2d(encoder, { H: D, W: H * W, batch, input: output, output: scBuf });
        const u1d = await this.encodeFft1dC2C(encoder, { n: D, batch: batch * H * W, input: scBuf, output, inverse, scale: sD });
        const uT2 = await this.encodeTranspose2d(encoder, { H: H * W, W: D, batch, input: output, output: scBuf });
        encoder.copyBufferToBuffer(scBuf, 0, output, 0, totalBytes);
        const handles = [u2d, uT1, u1d, uT2];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /**
       * cuFFT-style reusable FFT Plan: pre-warms pipelines and allocates persistent scratch
       * once, exposing `.encode(encoder, { input, output })` and `.destroy()`.
       */
      async createPlan(config) {
        const { type = "1d", n, H, W, D, batch = 1, inverse = false, scale } = config;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        let scratch = null;
        if (type === "1d" && isPow2(n) && n >= 4096) {
          scratch = device.createBuffer({ size: batch * n * 8, usage: S });
        } else if (type === "2d") {
          scratch = device.createBuffer({ size: batch * H * W * 8, usage: S });
        } else if (type === "2d_r2c" || type === "2d_c2r") {
          scratch = device.createBuffer({ size: batch * H * ((W >>> 1) + 1) * 8, usage: S });
        } else if (type === "3d") {
          scratch = device.createBuffer({ size: batch * D * H * W * 8, usage: S });
        }
        const fftApi = this;
        return {
          config: { ...config },
          scratch,
          async encode(encoder, { input, output }) {
            if (type === "1d") {
              if (isPow2(n) && n >= 64 && n <= 2048) return fftApi.encodeFft1dC2C(encoder, { n, batch, input, output, inverse, scale });
              if (isPow2(n) && n >= 4096) return fftApi.encodeFft1dFourStep(encoder, { n, batch, input, scratch, output, inverse, scale });
              return fftApi.encodeFft1dArbitrary(encoder, { n, batch, input, output, inverse, scale });
            }
            if (type === "r2c") return fftApi.encodeFft1dR2C(encoder, { n, batch, input, output, scale });
            if (type === "c2r") return fftApi.encodeFft1dC2R(encoder, { n, batch, input, output, scale });
            if (type === "2d") return fftApi.encodeFft2dC2C(encoder, { H, W, batch, input, scratch, output, inverse, scale });
            if (type === "2d_r2c") return fftApi.encodeFft2dR2C(encoder, { H, W, batch, input, scratch, output, scale });
            if (type === "2d_c2r") return fftApi.encodeFft2dC2R(encoder, { H, W, batch, input, scratch, output, scale });
            if (type === "3d") return fftApi.encodeFft3dC2C(encoder, { D, H, W, batch, input, scratch, output, inverse, scale });
            throw new RangeError(`createPlan: unsupported FFT plan type "${type}"`);
          },
          destroy() { scratch?.destroy?.(); },
        };
      },
    },

    /** Encode wgRAND (cuRAND parity: Bit-Exact Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Exp/Gamma, Sobol32 QMC). */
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
      encodePhiloxNormal(enc, opts)      { return this._encodePhilox(enc, "philox_normal", 2, { ...opts, p0: opts.mean ?? 0, p1: opts.stddev ?? 1 }); },
      encodePhiloxLogNormal(enc, opts)   { return this._encodePhilox(enc, "philox_lognormal", 2, { ...opts, p0: opts.mean ?? 0, p1: opts.stddev ?? 1 }); },

      encodePhiloxPoisson(enc, opts) {
        const lam = opts.lambda ?? 1;
        if (!(lam >= 0) || !Number.isFinite(lam)) {
          throw new RangeError(`encodePhiloxPoisson: lambda must be finite and >= 0 (got ${lam})`);
        }
        return this._encodePhilox(enc, "philox_poisson", 1, { ...opts, p0: lam });
      },

      encodePhiloxExp(enc, opts) {
        if (opts.rate !== undefined && opts.lambda !== undefined && opts.rate !== opts.lambda) {
          throw new RangeError(`encodePhiloxExp: conflicting rate (${opts.rate}) and lambda (${opts.lambda})`);
        }
        const rate = opts.rate ?? opts.lambda ?? 1;
        if (!(rate > 0) || !Number.isFinite(rate)) {
          throw new RangeError(`encodePhiloxExp: rate/lambda must be finite and > 0 (got ${rate})`);
        }
        return this._encodePhilox(enc, "philox_gamma_exp", 2, { ...opts, p0: rate, mode: 0 });
      },

      encodePhiloxGamma(enc, opts) {
        if (opts.shape !== undefined && opts.alpha !== undefined && opts.shape !== opts.alpha) {
          throw new RangeError(`encodePhiloxGamma: conflicting shape (${opts.shape}) and alpha (${opts.alpha})`);
        }
        if (opts.scale !== undefined && opts.rate !== undefined) {
          throw new RangeError("encodePhiloxGamma: specify either scale (theta = 1/rate) or rate, not both");
        }
        const shape = opts.shape ?? opts.alpha ?? 2;
        const rate = opts.scale !== undefined ? (1.0 / opts.scale) : (opts.rate ?? 1);
        if (!(shape > 0) || !Number.isFinite(shape)) {
          throw new RangeError(`encodePhiloxGamma: shape/alpha must be finite and > 0 (got ${shape})`);
        }
        if (!(rate > 0) || !Number.isFinite(rate)) {
          throw new RangeError(`encodePhiloxGamma: scale/rate must be finite and > 0`);
        }
        return this._encodePhilox(enc, "philox_gamma_exp", 2, { ...opts, p0: shape, p1: rate, mode: 1 });
      },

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

      async _encodeRandExt(encoder, ep, { n, p = 0.5, trials = 1, cdf, output, seed = 12345n, offset = 0, subseq = 0 }) {
        const pipe = await getPipeline("rand", "rand_extended", ep);
        const sBig = BigInt(seed);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true);
        dv.setUint32(4, Number(sBig & 0xFFFFFFFFn), true);
        dv.setUint32(8, Number((sBig >> 32n) & 0xFFFFFFFFn), true);
        dv.setUint32(12, offset >>> 0, true);
        dv.setFloat32(16, p, true);
        dv.setUint32(20, trials >>> 0, true);
        dv.setUint32(24, subseq >>> 0, true);
        dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const entries = [{ binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: output } }];
        if (cdf) entries.push({ binding: 1, resource: { buffer: cdf } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(n / 256));
        pass.end();
        return u;
      },

      encodePhiloxBernoulli(enc, opts) {
        const p = opts.p ?? 0.5;
        if (!(p >= 0 && p <= 1)) throw new RangeError(`encodePhiloxBernoulli: p must be in [0, 1] (got ${p})`);
        return this._encodeRandExt(enc, "philox_bernoulli", { ...opts, p });
      },

      encodePhiloxBinomial(enc, opts) {
        const p = opts.p ?? 0.5;
        const trials = opts.trials ?? 10;
        if (!(p >= 0 && p <= 1) || !Number.isInteger(trials) || trials < 1) {
          throw new RangeError(`encodePhiloxBinomial: invalid p=${p}, trials=${trials}`);
        }
        return this._encodeRandExt(enc, "philox_binomial", { ...opts, p, trials });
      },

      encodePhiloxCategorical(enc, opts) {
        const K = opts.numClasses;
        if (!Number.isInteger(K) || K < 1 || !opts.cdf) {
          throw new RangeError(`encodePhiloxCategorical: requires numClasses >= 1 and cdf buffer`);
        }
        return this._encodeRandExt(enc, "philox_categorical", { ...opts, trials: K, cdf: opts.cdf });
      },
    },

    /** Encode wgTENSOR (cuTENSOR 2.0: N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce, Batched SGEMM & einsum). */
    tensor: {
      parseEinsumPlan,

      async encodePermute(encoder, opts) {
        let outShape, inStrideForOut;
        if (opts.srcShape && opts.perm) {
          const rank = opts.srcShape.length;
          if (rank < 1 || rank > 8 || opts.perm.length !== rank) {
            throw new RangeError(`encodePermute: invalid rank/perm (${opts.srcShape} vs ${opts.perm})`);
          }
          const seen = new Set(opts.perm);
          if (seen.size !== rank || opts.perm.some((p) => !Number.isInteger(p) || p < 0 || p >= rank)) {
            throw new RangeError(`encodePermute: perm must be a permutation of 0..${rank - 1}`);
          }
          const srcStrides = new Array(rank).fill(1);
          for (let i = rank - 2; i >= 0; i--) srcStrides[i] = srcStrides[i + 1] * opts.srcShape[i + 1];
          outShape = opts.perm.map((p) => opts.srcShape[p]);
          inStrideForOut = opts.perm.map((p) => srcStrides[p]);
        } else if (opts.dstShape && opts.srcPermStrides) {
          const rank = opts.dstShape.length;
          if (rank < 1 || rank > 8 || opts.srcPermStrides.length !== rank) {
            throw new RangeError("encodePermute: dstShape and srcPermStrides must have matching rank 1..8");
          }
          outShape = opts.dstShape;
          inStrideForOut = opts.srcPermStrides;
        } else {
          throw new RangeError("encodePermute: requires either { srcShape, perm } or { dstShape, srcPermStrides }");
        }
        const rank = outShape.length;
        const total = outShape.reduce((a, b) => a * b, 1);
        const alpha = opts.alpha ?? 1.0;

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
            { binding: 1, resource: { buffer: opts.src } },
            { binding: 2, resource: { buffer: opts.dst } },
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

      async encodeReduceStrided(encoder, { outShape, outInStride, redShape, redInStride, src, dst, dstDf64, op = 0, alpha = 1.0, beta = 0.0 }) {
        if (outShape.length < 1 || outShape.length > 4 || redShape.length < 1 || redShape.length > 4) {
          throw new RangeError("encodeReduceStrided: outShape and redShape must each have rank 1..4");
        }
        const mOut = outShape.reduce((a, b) => a * b, 1);
        const kRed = redShape.reduce((a, b) => a * b, 1);
        const pipe = await getPipeline("tensor", "reduce", "reduce_strided_nd");
        const ab = new ArrayBuffer(96), dv = new DataView(ab);
        dv.setUint32(0, mOut, true); dv.setUint32(4, kRed, true); dv.setUint32(8, op, true);
        dv.setFloat32(12, alpha, true); dv.setFloat32(16, beta, true);
        dv.setUint32(20, outShape.length, true); dv.setUint32(24, redShape.length, true); dv.setFloat32(28, 0.0, true);
        for (let i = 0; i < 4; i++) {
          dv.setUint32(32 + i * 4, i < outShape.length ? outShape[i] : 1, true);
          dv.setUint32(48 + i * 4, i < outInStride.length ? outInStride[i] : 0, true);
          dv.setUint32(64 + i * 4, i < redShape.length ? redShape[i] : 1, true);
          dv.setUint32(80 + i * 4, i < redInStride.length ? redInStride[i] : 0, true);
        }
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

      encodeBatchedSgemm: encodeBatchedSgemmInternal,

      /**
       * Turnkey binary Einstein summation executor (`TTGT`: Permute -> Batched SGEMM -> Permute).
       * Supports ANY valid binary einsum expression (e.g. `"bhqd,bhkd->bhqk"`, `"ijkl,klmn->ijmn"`, `"ij,jk->ik"`).
       * Automatically allocates & destroys only the temporary permuted buffers needed!
       */
      async encodeEinsum(encoder, { expr, shapeA, shapeB, A, B, C, alpha = 1.0, beta = 0.0 }) {
        const plan = parseEinsumPlan(expr, shapeA, shapeB);
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];

        let bufA = A;
        if (plan.needsPermA) {
          const nA = shapeA.reduce((a, b) => a * b, 1);
          bufA = device.createBuffer({ size: Math.max(16, nA * 4), usage: S });
          cleanup.push(bufA);
          cleanup.push(await this.encodePermute(encoder, { srcShape: shapeA, perm: plan.permA, src: A, dst: bufA }));
        }

        let bufB = B;
        if (plan.needsPermB) {
          const nB = shapeB.reduce((a, b) => a * b, 1);
          bufB = device.createBuffer({ size: Math.max(16, nB * 4), usage: S });
          cleanup.push(bufB);
          cleanup.push(await this.encodePermute(encoder, { srcShape: shapeB, perm: plan.permB, src: B, dst: bufB }));
        }

        const nC = plan.batch * plan.M * plan.N;
        if (!plan.needsPermC) {
          cleanup.push(await encodeBatchedSgemmInternal(encoder, {
            batch: plan.batch, M: plan.M, N: plan.N, K: plan.K, A: bufA, B: bufB, C, alpha, beta,
          }));
        } else {
          const tmpC = device.createBuffer({ size: Math.max(16, nC * 4), usage: S });
          cleanup.push(tmpC);
          cleanup.push(await encodeBatchedSgemmInternal(encoder, {
            batch: plan.batch, M: plan.M, N: plan.N, K: plan.K, A: bufA, B: bufB, C: tmpC, alpha, beta: 0.0,
          }));
          if (beta === 0.0) {
            cleanup.push(await this.encodePermute(encoder, { srcShape: plan.targetCShape, perm: plan.permC, src: tmpC, dst: C }));
          } else {
            const permOut = device.createBuffer({ size: Math.max(16, nC * 4), usage: S });
            const cCopy = device.createBuffer({ size: Math.max(16, nC * 4), usage: S });
            cleanup.push(permOut, cCopy);
            cleanup.push(await this.encodePermute(encoder, { srcShape: plan.targetCShape, perm: plan.permC, src: tmpC, dst: permOut }));
            encoder.copyBufferToBuffer(C, 0, cCopy, 0, nC * 4);
            cleanup.push(await this.encodeElementwise(encoder, {
              shape: [nC], strA: [1], strB: [1], A: permOut, B: cCopy, D: C, op: 0, alpha: 1.0, beta,
            }));
          }
        }
        const handle = makeCompositeHandle(cleanup);
        handle.plan = plan;
        return handle;
      },
    },

    /** Encode wgDNN (cuDNN parity: Conv2D, Depthwise3x3, Softmax/Bwd, LayerNorm, RMSNorm, BatchNorm2D, Pool2D, Activations/SwiGLU, FlashAttention-2). */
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

      async encodeSoftmaxBackward(encoder, { rows, cols, y, dy, dx }) {
        const pipe = await getPipeline("dnn", "norm_softmax", "softmax_backward");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: y } },
            { binding: 3, resource: { buffer: dy } },
            { binding: 4, resource: { buffer: dx } },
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

      encodeRmsNorm(encoder, { rows, cols, input, gamma, output, eps = 1e-5 }) {
        return this.encodeLayerNorm(encoder, { rows, cols, input, gamma, beta: gamma, output, eps, rmsOnly: true });
      },

      async encodeBatchNorm2d(encoder, opts) {
        const { N, C, HW, input, output, eps = 1e-5 } = opts;
        const total = N * C * HW;
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, N, true); dv.setUint32(4, 0, true);
        dv.setUint32(12, C, true); dv.setFloat32(16, eps, true); dv.setUint32(20, HW, true);

        if (opts.params) {
          dv.setUint32(8, 0, true);
          const u = makeUniform(new Uint8Array(ab));
          const pipe = await getPipeline("dnn", "norm_softmax", "batchnorm2d_infer");
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: { buffer: input } },
              { binding: 2, resource: { buffer: opts.params } },
              { binding: 4, resource: { buffer: output } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(total / 256));
          pass.end();
          return u;
        }

        const hasInvStd = opts.invStd !== undefined || opts.invVar !== undefined;
        const varBuf = opts.variance ?? opts.invStd ?? opts.invVar;
        if (!opts.mean || !varBuf || !opts.gamma || !opts.beta) {
          throw new TypeError("encodeBatchNorm2d: pass either packed `params` or `{ mean, variance (or invStd/invVar), gamma, beta }`");
        }
        dv.setUint32(8, opts.variance !== undefined ? 0 : (hasInvStd ? 1 : 0), true);
        const u = makeUniform(new Uint8Array(ab));
        const pipe = await getPipeline("dnn", "norm_softmax", "batchnorm2d_infer_split");
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: opts.gamma } },
            { binding: 3, resource: { buffer: opts.beta } },
            { binding: 4, resource: { buffer: output } },
            { binding: 5, resource: { buffer: opts.mean } },
            { binding: 6, resource: { buffer: varBuf } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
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

      async encodeActivation(encoder, opts) {
        const count = opts.n ?? opts.total;
        const act = opts.act ?? 0;
        const isBackward = Boolean(opts.isBackward ?? false);
        const slope = opts.slope ?? opts.alpha ?? 0.01;
        const xBuf = opts.x ?? opts.input;
        const auxBuf = opts.aux ?? xBuf;
        if (!Number.isInteger(count) || count <= 0) {
          throw new RangeError(`encodeActivation: n/total must be a positive integer (got ${count})`);
        }
        if (act === 6 && isBackward) {
          throw new RangeError(
            "encodeActivation: SwiGLU backward (act=6, isBackward=true) requires two gradient outputs (dGate, dUp) and is not supported by single-output encodeActivation"
          );
        }
        const pipe = await getPipeline("dnn", "activation", "main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, count, true); dv.setUint32(4, act, true); dv.setUint32(8, isBackward ? 1 : 0, true); dv.setFloat32(12, slope, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: xBuf } },
            { binding: 2, resource: { buffer: auxBuf } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(count / 256));
        pass.end();
        return u;
      },

      encodeSwiGLU(encoder, opts) {
        const count = opts.total ?? opts.n;
        return this.encodeActivation(encoder, { n: count, act: 6, isBackward: false, x: opts.gate, aux: opts.up, output: opts.output });
      },

      async encodeFlashAttention(encoder, opts) {
        const {
          batchHeads,
          seqQ,
          seqK = seqQ,
          kvStride = 0,
          headDim = 64,
          causal = true,
          causalAlign = "upper-left",
          scale = 1.0 / Math.sqrt(headDim),
          numQHeads,
          numKvHeads,
          gqaRatio,
          Q, K, V, O, lse,
        } = opts;

        if (headDim !== 32 && headDim !== 64 && headDim !== 128) {
          throw new RangeError(`encodeFlashAttention: unsupported headDim=${headDim} (supported headDim values are 32, 64, 128)`);
        }
        if (!Number.isInteger(batchHeads) || batchHeads <= 0 || !Number.isInteger(seqQ) || seqQ <= 0 || !Number.isInteger(seqK) || seqK < 0) {
          throw new RangeError(`encodeFlashAttention: invalid shape (batchHeads=${batchHeads}, seqQ=${seqQ}, seqK=${seqK})`);
        }
        if (!Number.isInteger(kvStride) || kvStride < 0 || (kvStride > 0 && kvStride < seqK)) {
          throw new RangeError(`encodeFlashAttention: kvStride (${kvStride}) must be 0 or >= seqK (${seqK})`);
        }
        let causalMode = 0;
        if (causal) {
          if (causalAlign === "upper-left") causalMode = 1;
          else if (causalAlign === "lower-right") causalMode = 2;
          else throw new RangeError(`encodeFlashAttention: causalAlign must be "upper-left" or "lower-right" (got "${causalAlign}")`);
        }

        let effGqa = 1;
        if (gqaRatio !== undefined) {
          if (!Number.isInteger(gqaRatio) || gqaRatio < 1 || batchHeads % gqaRatio !== 0) {
            throw new RangeError(`encodeFlashAttention: gqaRatio (${gqaRatio}) must be a positive integer dividing batchHeads (${batchHeads})`);
          }
          effGqa = gqaRatio;
        } else if (numKvHeads !== undefined) {
          const qH = numQHeads ?? batchHeads;
          if (!Number.isInteger(numKvHeads) || numKvHeads < 1 || !Number.isInteger(qH) || qH % numKvHeads !== 0 || batchHeads % qH !== 0) {
            throw new RangeError(`encodeFlashAttention: invalid GQA head counts (batchHeads=${batchHeads}, numQHeads=${qH}, numKvHeads=${numKvHeads})`);
          }
          effGqa = qH / numKvHeads;
        }

        const kvBatchHeads = batchHeads / effGqa;
        const effKvStride = kvStride > 0 ? kvStride : Math.max(seqK, 1);
        assertMinBufSize("encodeFlashAttention", "Q", Q, batchHeads * seqQ * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "K", K, kvBatchHeads * effKvStride * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "V", V, kvBatchHeads * effKvStride * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "O", O, batchHeads * seqQ * headDim * 4);
        if (lse) assertMinBufSize("encodeFlashAttention", "lse", lse, batchHeads * seqQ * 4);

        const useDecode = (seqQ === 1 && !lse && seqK > 0);
        const ep = lse
          ? (headDim === 32 ? "fa2_d32_lse" : headDim === 128 ? "fa2_d128_lse" : "fa2_d64_lse")
          : useDecode
            ? (headDim === 32 ? "fa2_d32_decode" : headDim === 128 ? "fa2_d128_decode" : "fa2_d64_decode")
            : (headDim === 32 ? "fa2_d32" : headDim === 128 ? "fa2_d128" : "main");
        const pipe = await getPipeline("dnn", "flash_attention", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, batchHeads, true); dv.setUint32(4, seqQ, true); dv.setUint32(8, seqK, true);
        dv.setUint32(12, causalMode, true); dv.setFloat32(16, scale, true); dv.setUint32(20, effGqa, true);
        dv.setUint32(24, kvStride, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const entries = [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: Q } },
          { binding: 2, resource: { buffer: K } },
          { binding: 3, resource: { buffer: V } },
          { binding: 4, resource: { buffer: O } },
        ];
        if (lse) entries.push({ binding: 5, resource: { buffer: lse } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(useDecode ? 1 : Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();
        return u;
      },

      /**
       * Turnkey 2D Convolution (`im2col -> SGEMM -> optional bias + activation`).
       * Supports arbitrary `N, Cin, Hin, Win, Cout, Kh, Kw, stride, pad, dil, act`!
       */
      async encodeConv2d(encoder, opts) {
        const { N, Cin, Hin, Win, Cout, Kh = 3, Kw = 3, strideH = 1, strideW = 1, padH = 1, padW = 1, dilH = 1, dilW = 1, act = 0, input, weight, bias, output } = opts;
        const Hout = Math.floor((Hin + 2 * padH - dilH * (Kh - 1) - 1) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - dilW * (Kw - 1) - 1) / strideW) + 1;
        const K = Cin * Kh * Kw;
        const colCols = N * Hout * Wout;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const colBuf = device.createBuffer({ size: Math.max(16, K * colCols * 4), usage: S });
        const gemmBuf = device.createBuffer({ size: Math.max(16, Cout * colCols * 4), usage: S });
        const zeroBias = bias ? null : device.createBuffer({ size: Math.max(16, Cout * 4), usage: S });
        const cleanup = [colBuf, gemmBuf];
        if (zeroBias) {
          cleanup.push(zeroBias);
          if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(zeroBias, 0, Math.max(16, Cout * 4));
        }

        cleanup.push(await this.encodeIm2Col(encoder, { N, Cin, Hin, Win, Cout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, input, colOut: colBuf }));
        cleanup.push(await wg.blas.encodeSgemm(encoder, { M: Cout, N: colCols, K, A: weight, B: colBuf, C: gemmBuf, alpha: 1.0, beta: 0.0 }));
        cleanup.push(await this.encodeConvBiasAct(encoder, { N, Cin, Hin, Win, Cout, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, act, gemmOut: gemmBuf, bias: bias ?? zeroBias, output }));
        return makeCompositeHandle(cleanup);
      },

      _packTrain({ p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, p8 = 0, p9 = 0, p10 = 0, p11 = 0 }) {
        const ab = new ArrayBuffer(64), dv = new DataView(ab);
        dv.setUint32(0, p0, true); dv.setUint32(4, p1, true); dv.setUint32(8, p2, true); dv.setUint32(12, p3, true);
        dv.setUint32(16, p4, true); dv.setUint32(20, p5, true); dv.setUint32(24, p6, true); dv.setUint32(28, p7, true);
        dv.setFloat32(32, f0, true); dv.setFloat32(36, f1, true); dv.setFloat32(40, f2, true); dv.setFloat32(44, f3, true);
        dv.setUint32(48, p8, true); dv.setUint32(52, p9, true); dv.setUint32(56, p10, true); dv.setUint32(60, p11, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** Exact LayerNorm (rmsOnly=false) or RMSNorm (rmsOnly=true) backward producing dX, dGamma, and dBeta! */
      async encodeLayerNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, dBeta, eps = 1e-5, rmsOnly = false }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const statsBuf = device.createBuffer({ size: Math.max(16, rows * 8), usage: S });
        const betaOut = dBeta ?? device.createBuffer({ size: Math.max(16, cols * 4), usage: S });
        const pDx = await getPipeline("dnn", "dnn_training", "layernorm_backward_dx");
        const pDgb = await getPipeline("dnn", "dnn_training", "layernorm_backward_dgb");
        const u = this._packTrain({ p0: rows, p1: cols, p2: rmsOnly ? 1 : 0, f0: eps });

        const bgDx = device.createBindGroup({
          layout: pDx.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: gamma } }, { binding: 3, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dX } }, { binding: 8, resource: { buffer: statsBuf } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDx); pass.setBindGroup(0, bgDx); pass.dispatchWorkgroups(rows); pass.end();

        const bgDgb = device.createBindGroup({
          layout: pDgb.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: statsBuf } },
            { binding: 7, resource: { buffer: dGamma } }, { binding: 8, resource: { buffer: betaOut } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDgb); pass.setBindGroup(0, bgDgb); pass.dispatchWorkgroups(cols); pass.end();

        const cleanup = [u, statsBuf];
        if (!dBeta) cleanup.push(betaOut);
        return makeCompositeHandle(cleanup);
      },

      encodeRmsNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, eps = 1e-5 }) {
        return this.encodeLayerNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, eps, rmsOnly: true });
      },

      /** Exact dual-output SwiGLU backward: `(gate, up, dY) -> (dGate, dUp)`. */
      async encodeSwiGLUBackward(encoder, { n, gate, up, dY, dGate, dUp }) {
        const pipe = await getPipeline("dnn", "dnn_training", "swiglu_backward");
        const u = this._packTrain({ p0: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: gate } },
            { binding: 2, resource: { buffer: up } }, { binding: 3, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dGate } }, { binding: 8, resource: { buffer: dUp } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
        return u;
      },

      /** Race-free gather-based 2D Pooling backward (`mode=0` MaxPool via argmax, `mode=1` AvgPool). */
      async encodePool2dBackward(encoder, { N, C, Hin, Win, Kh = 2, Kw = 2, strideH = 2, strideW = 2, padH = 0, padW = 0, mode = 0, dY, argmax, dX }) {
        const Hout = Math.floor((Hin + 2 * padH - Kh) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - Kw) / strideW) + 1;
        const pipe = await getPipeline("dnn", "dnn_training", "pool2d_backward");
        const u = this._packTrain({ p0: N, p1: C, p2: Hin, p3: Win, p4: Hout, p5: Wout, p6: Kh, p7: Kw, p8: strideH, p9: strideW, p10: padH, p11: padW, f0: mode ? 1.0 : 0.0 });
        const dummyArgmax = argmax ? null : device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dX } }, { binding: 9, resource: { buffer: argmax ?? dummyArgmax } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((N * C * Hin * Win) / 256));
        pass.end();
        return dummyArgmax ? makeCompositeHandle([u, dummyArgmax]) : u;
      },

      /** Exact Spatial BatchNorm2D Backward producing `(dX, dGamma, dBeta)`. */
      async encodeBatchNorm2dBackward(encoder, { N, C, HW, input, dY, gamma, mean, variance, dX, dGamma, dBeta, eps = 1e-5 }) {
        const pDgb = await getPipeline("dnn", "dnn_training", "batchnorm2d_backward_dgb");
        const pDx = await getPipeline("dnn", "dnn_training", "batchnorm2d_backward_dx");
        const u = this._packTrain({ p0: N, p1: C, p2: HW, f0: eps });

        const bgDgb = device.createBindGroup({
          layout: pDgb.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: mean } },
            { binding: 4, resource: { buffer: variance } }, { binding: 7, resource: { buffer: dGamma } },
            { binding: 8, resource: { buffer: dBeta } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDgb); pass.setBindGroup(0, bgDgb); pass.dispatchWorkgroups(C); pass.end();

        const bgDx = device.createBindGroup({
          layout: pDx.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: gamma } },
            { binding: 4, resource: { buffer: mean } }, { binding: 5, resource: { buffer: variance } },
            { binding: 6, resource: { buffer: dGamma } }, { binding: 7, resource: { buffer: dX } },
            { binding: 10, resource: { buffer: dBeta } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDx); pass.setBindGroup(0, bgDx); pass.dispatchWorkgroups(Math.ceil((N * C * HW) / 256)); pass.end();
        return u;
      },

      /** Stateless Philox4x32-10 Inverted Dropout (identical call for forward & backward with same seed/offset!). */
      async encodeDropout(encoder, { n, pDrop = 0.1, input, output, seed = 12345n, offset = 0 }) {
        if (!(pDrop >= 0 && pDrop < 1)) throw new RangeError(`encodeDropout: pDrop must be in [0, 1) (got ${pDrop})`);
        const pipe = await getPipeline("dnn", "dnn_training", "dropout_fwd_bwd");
        const sBig = BigInt(seed);
        const u = this._packTrain({
          p0: n, p1: Number(sBig & 0xFFFFFFFFn), p2: Number((sBig >> 32n) & 0xFFFFFFFFn), p3: offset >>> 0, f0: pDrop,
        });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 7, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Math.ceil(n / 4) / 256));
        pass.end();
        return u;
      },

      /**
       * O(N)-VRAM FlashAttention-2 Backward Pass (zero float atomics, <= 10 KiB SMEM!).
       * Supports D = 32 / 64 / 128, MHA / GQA / MQA, and full / upper-left / lower-right causal masking.
       * Computes exact `(dQ, dK, dV)` from `(Q, K, V, O, dO, lse)`.
       */
      async encodeFlashAttentionBackward(encoder, opts) {
        const {
          batchHeads, seqQ, seqK = seqQ, headDim = 64, causal = true, causalAlign = "upper-left",
          scale = 1.0 / Math.sqrt(headDim), numQHeads, numKvHeads, gqaRatio,
          Q, K, V, O, dO, lse, dQ, dK, dV,
        } = opts;
        if (headDim !== 32 && headDim !== 64 && headDim !== 128) {
          throw new RangeError(`encodeFlashAttentionBackward: unsupported headDim=${headDim} (supported: 32, 64, 128)`);
        }
        let causalMode = 0;
        if (causal) {
          if (causalAlign === "upper-left") causalMode = 1;
          else if (causalAlign === "lower-right") causalMode = 2;
          else throw new RangeError(`encodeFlashAttentionBackward: invalid causalAlign "${causalAlign}"`);
        }
        let effGqa = 1;
        if (gqaRatio !== undefined) {
          if (!Number.isInteger(gqaRatio) || gqaRatio < 1 || batchHeads % gqaRatio !== 0) {
            throw new RangeError(`encodeFlashAttentionBackward: invalid gqaRatio=${gqaRatio}`);
          }
          effGqa = gqaRatio;
        } else if (numKvHeads !== undefined) {
          const qH = numQHeads ?? batchHeads;
          if (!Number.isInteger(numKvHeads) || numKvHeads < 1 || qH % numKvHeads !== 0 || batchHeads % qH !== 0) {
            throw new RangeError(`encodeFlashAttentionBackward: invalid GQA counts`);
          }
          effGqa = qH / numKvHeads;
        }
        const kvBatchHeads = batchHeads / effGqa;

        const [pDq, pDkv] = await Promise.all([
          getPipeline("dnn", "dnn_training", "fa2_bwd_dq"),
          getPipeline("dnn", "dnn_training", "fa2_bwd_dkv"),
        ]);
        const u = this._packTrain({ p0: batchHeads, p1: seqQ, p2: seqK, p3: headDim, p4: causalMode, p5: effGqa, f0: scale });

        const bgDq = device.createBindGroup({
          layout: pDq.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } }, { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } }, { binding: 5, resource: { buffer: dO } },
            { binding: 6, resource: { buffer: lse } }, { binding: 7, resource: { buffer: dQ } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDq); pass.setBindGroup(0, bgDq);
        pass.dispatchWorkgroups(Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();

        const bgDkv = device.createBindGroup({
          layout: pDkv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } }, { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } }, { binding: 5, resource: { buffer: dO } },
            { binding: 6, resource: { buffer: lse } }, { binding: 7, resource: { buffer: dK } },
            { binding: 8, resource: { buffer: dV } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDkv); pass.setBindGroup(0, bgDkv);
        pass.dispatchWorkgroups(Math.ceil(seqK / 64), 1, kvBatchHeads);
        pass.end();

        return u;
      },

      /** NeoX split-half 1D RoPE + Q transpose `[T,Hq,D]->[Hq,T,D]` + KV-cache scatter `[T,Hkv,D]->[Hkv,maxSeq,D]`. */
      async encodeRopeKv(encoder, { seqLen, posOffset = 0, maxSeq, numQHeads, numKvHeads, headDim, ropeTheta = 1000000.0, qIn, kIn, vIn, qOut, kCache, vCache }) {
        const pipe = await getPipeline("dnn", "rope_kv", "rope_kv_scatter");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(4, posOffset, true); dv.setUint32(8, maxSeq, true);
        dv.setUint32(12, numQHeads, true); dv.setUint32(16, numKvHeads, true); dv.setUint32(20, headDim, true);
        dv.setFloat32(24, ropeTheta, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: qIn } }, { binding: 2, resource: { buffer: kIn } },
            { binding: 3, resource: { buffer: vIn } }, { binding: 4, resource: { buffer: qOut } },
            { binding: 5, resource: { buffer: kCache } }, { binding: 6, resource: { buffer: vCache } },
          ],
        });
        const totalPairs = seqLen * (numQHeads + numKvHeads) * (headDim >> 1);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(totalPairs / 256)); pass.end();
        return u;
      },

      /** Transpose FlashAttention output `[Hq, T, D] -> [T, Hq*D]`. */
      async encodeHeadMerge(encoder, { seqLen, numQHeads, headDim, input, output }) {
        const pipe = await getPipeline("dnn", "rope_kv", "head_merge");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(12, numQHeads, true); dv.setUint32(20, headDim, true);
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
        pass.dispatchWorkgroups(Math.ceil((seqLen * numQHeads * headDim) / 256));
        pass.end();
        return u;
      },

      /** In-place GPU repetition penalty over a list of seen token IDs. */
      async encodeApplyRepPenalty(encoder, { nSeen, vocabSize, penalty = 1.1, seenIds, logits }) {
        if (nSeen <= 0 || penalty === 1.0) return makeCompositeHandle([]);
        const pipe = await getPipeline("dnn", "rope_kv", "apply_rep_penalty");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nSeen, true); dv.setUint32(12, vocabSize, true); dv.setFloat32(24, penalty, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: seenIds } },
            { binding: 4, resource: { buffer: logits } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nSeen / 256)); pass.end();
        return u;
      },

      /** Interleaved GPU Logit Reduction (exact global argmax + top candidates in `numBuckets * 8` bytes!). */
      async encodeLogitArgmax(encoder, { vocabSize, numBuckets = 256, logits, outPairs }) {
        const pipe = await getPipeline("dnn", "rope_kv", "logit_argmax_reduce");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, numBuckets, true); dv.setUint32(12, vocabSize, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: logits } },
            { binding: 4, resource: { buffer: outPairs } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(numBuckets); pass.end();
        return u;
      },

      /** Fused Per-Head QK-RMSNorm + NeoX 1D RoPE + Q transpose + zero-copy KV-cache scatter (headDim <= 128). */
      async encodeQkNormRopeKv(encoder, { seqLen, posOffset = 0, maxSeq, numQHeads, numKvHeads, headDim, ropeTheta = 1000000.0, rmsEps = 1e-6, qIn, kIn, vIn, qGamma, kGamma, qOut, kCache, vCache }) {
        if (headDim > 128 || (headDim & 1) !== 0) {
          throw new RangeError(`encodeQkNormRopeKv: headDim must be an even integer <= 128 (got ${headDim})`);
        }
        const pipe = await getPipeline("dnn", "rope_kv", "qk_norm_rope_kv");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(4, posOffset, true); dv.setUint32(8, maxSeq, true);
        dv.setUint32(12, numQHeads, true); dv.setUint32(16, numKvHeads, true); dv.setUint32(20, headDim, true);
        dv.setFloat32(24, ropeTheta, true); dv.setFloat32(28, rmsEps, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: qIn } }, { binding: 2, resource: { buffer: kIn } },
            { binding: 3, resource: { buffer: vIn } }, { binding: 4, resource: { buffer: qOut } },
            { binding: 5, resource: { buffer: kCache } }, { binding: 6, resource: { buffer: vCache } },
            { binding: 7, resource: { buffer: qGamma } }, { binding: 8, resource: { buffer: kGamma } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(numQHeads + numKvHeads, seqLen, 1);
        pass.end();
        return u;
      },
    },

    /** Encode wgGRAPH (cuGraph parity: Frontier BFS, Weighted SSSP, PageRank, Connected Components, Triangle Count & Jaccard). */
    graph: {
      _packG({ nVerts, nnz = 0, level = 0, alpha = 0.85, danglingMass = 0.0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVerts, true); dv.setUint32(4, nnz, true); dv.setUint32(8, level, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true);
        dv.setFloat32(20, (1.0 - alpha + alpha * danglingMass) / Math.max(nVerts, 1), true);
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

      async encodePageRankStep(encoder, { nVerts, alpha = 0.85, danglingMass = 0.0, rowPtr, colInd, edgeW, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_pull_step");
        const u = this._packG({ nVerts, alpha, danglingMass });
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

      async encodePageRankSell32Step(encoder, { nVerts, alpha = 0.85, danglingMass = 0.0, sliceOff, sellCol, sellVal, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_sell32_step");
        const u = this._packG({ nVerts, alpha, danglingMass });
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

      _packGExt({ nVerts = 0, nnz = 0, paramU0 = 0, paramU1 = 0, alpha = 0.85, beta = 1.0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVerts, true); dv.setUint32(4, nnz, true);
        dv.setUint32(8, paramU0, true); dv.setUint32(12, paramU1, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true);
        dv.setFloat32(24, 0.0, true); dv.setFloat32(28, 0.0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** GPU CSR Transpose (with optional `normalizeByOutDeg=true` to construct PageRank incoming-edge weights!). */
      async encodeCsrTranspose(encoder, { nRows, nCols = nRows, nnz, rowPtr, colInd, vals, tRowPtr, tColInd, tVals, normalizeByOutDeg = false }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const counts = device.createBuffer({ size: Math.max(16, (nCols + 1) * 4), usage: S });
        const cursors = device.createBuffer({ size: Math.max(16, nCols * 4), usage: S });
        const dummyVals = vals ? null : device.createBuffer({ size: Math.max(16, nnz * 4), usage: S });
        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(counts, 0, (nCols + 1) * 4);
          encoder.clearBuffer(cursors, 0, nCols * 4);
        }
        const pCnt = await getPipeline("graph", "graph_extended", "csr_transpose_count");
        const pFill = await getPipeline("graph", "graph_extended", "csr_transpose_fill");
        const uCnt = this._packGExt({ nVerts: nRows, nnz });
        const uFill = this._packGExt({ nVerts: nRows, nnz, paramU0: normalizeByOutDeg ? 1 : 0 });

        const bgCnt = device.createBindGroup({
          layout: pCnt.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uCnt } }, { binding: 2, resource: { buffer: colInd } },
            { binding: 7, resource: { buffer: counts } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pCnt); pass.setBindGroup(0, bgCnt); pass.dispatchWorkgroups(Math.ceil(Math.max(nnz, 1) / 256)); pass.end();

        const hScan = await wg.core.encodeExclusiveScan(encoder, { n: nCols + 1, input: counts, output: tRowPtr });

        const bgFill = device.createBindGroup({
          layout: pFill.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uFill } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: vals ?? dummyVals } },
            { binding: 5, resource: { buffer: tVals } }, { binding: 6, resource: { buffer: tColInd } },
            { binding: 7, resource: { buffer: cursors } }, { binding: 8, resource: { buffer: tRowPtr } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pFill); pass.setBindGroup(0, bgFill); pass.dispatchWorkgroups(Math.ceil(nRows / 256)); pass.end();

        const cleanup = [uCnt, uFill, hScan, counts, cursors];
        if (dummyVals) cleanup.push(dummyVals);
        return makeCompositeHandle(cleanup);
      },

      /** Parallel Label Propagation Community Detection (LPA) step. */
      async encodeLpaStep(encoder, { nVerts, rowPtr, colInd, labelsIn, labelsOut, changed }) {
        const pipe = await getPipeline("graph", "graph_extended", "lpa_step");
        const u = this._packGExt({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 6, resource: { buffer: labelsOut } },
            { binding: 7, resource: { buffer: changed } }, { binding: 8, resource: { buffer: labelsIn } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Double-buffered parallel k-Core peeling step. */
      async encodeKcoreStep(encoder, { nVerts, k, rowPtr, colInd, activeIn, activeOut, changed }) {
        const pipe = await getPipeline("graph", "graph_extended", "kcore_peel_step");
        const u = this._packGExt({ nVerts, paramU0: k });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 6, resource: { buffer: activeOut } },
            { binding: 7, resource: { buffer: changed } }, { binding: 8, resource: { buffer: activeIn } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Katz Centrality iteration: `c_out[v] = alpha * sum(w * c_in[nbr]) + beta`. */
      async encodeKatzStep(encoder, { nVerts, alpha = 0.1, beta = 1.0, rowPtr, colInd, edgeW, cIn, cOut, weighted = false }) {
        const pipe = await getPipeline("graph", "graph_extended", "katz_step");
        const u = this._packGExt({ nVerts, paramU0: weighted ? 1 : 0, alpha, beta });
        const wBuf = edgeW ?? cIn;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: wBuf } },
            { binding: 4, resource: { buffer: cIn } }, { binding: 5, resource: { buffer: cOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Turnkey full GPU Breadth-First Search until convergence (returns `{ levels }`). */
      async runBfs({ nVerts, source = 0, rowPtr, colInd, dist, parent, maxLevels = nVerts }) {
        const initDist = new Uint32Array(nVerts).fill(0xFFFFFFFF);
        initDist[source] = 0;
        const initPar = new Uint32Array(nVerts).fill(0xFFFFFFFF);
        initPar[source] = source;
        device.queue.writeBuffer(dist, 0, initDist);
        device.queue.writeBuffer(parent, 0, initPar);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let levels = 0;
        try {
          for (let lv = 0; lv < maxLevels; lv++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runBfs" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h = await this.encodeBfsStep(enc, { nVerts, level: lv, rowPtr, colInd, dist, parent, changed });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h.destroy();
            if (chg === 0) break;
            levels++;
          }
          return { levels };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
      },

      /** Turnkey full GPU Weighted Single-Source Shortest Paths (non-negative weights, returns `{ iterations }`). */
      async runSssp({ nVerts, source = 0, rowPtr, colInd, edgeW, dist, maxIters = nVerts }) {
        const initDist = new Float32Array(nVerts).fill(Infinity);
        initDist[source] = 0.0;
        device.queue.writeBuffer(dist, 0, initDist);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let iterations = 0;
        try {
          for (let it = 0; it < maxIters; it++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runSssp" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h = await this.encodeSsspStep(enc, { nVerts, rowPtr, colInd, edgeW, distU32: dist, changed });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h.destroy();
            iterations++;
            if (chg === 0) break;
          }
          return { iterations };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
      },

      /**
       * Turnkey GPU PageRank orchestrator with automatic GPU dangling-sink handling!
       * Pass `outRowPtr` (original outgoing CSR row pointers) to automatically collect & redistribute
       * dangling-sink probability mass 100% on GPU (ZERO CPU readbacks per iteration!).
       */
      async runPageRank({ nVerts, inRowPtr, inColInd, inWeights, outRowPtr, rankOut, alpha = 0.85, maxIters = 50 }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const rankA = device.createBuffer({ size: Math.max(16, nVerts * 4), usage: S });
        const rankB = device.createBuffer({ size: Math.max(16, nVerts * 4), usage: S });
        const initR = new Float32Array(nVerts).fill(1.0 / nVerts);
        device.queue.writeBuffer(rankA, 0, initR);

        const handles = [];
        let partBuf = null, infoBuf = null;
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:runPageRank" });
          if (outRowPtr) {
            const wgD = Math.min(256, Math.max(1, Math.ceil(nVerts / 256)));
            partBuf = device.createBuffer({ size: wgD * 8, usage: S });
            infoBuf = device.createBuffer({ size: 16, usage: S });
            const [pSum, pFin, pPull] = await Promise.all([
              getPipeline("graph", "graph_extended", "pagerank_dangling_sum"),
              getPipeline("graph", "graph_extended", "pagerank_dangling_finalize"),
              getPipeline("graph", "graph_extended", "pagerank_pull_dangling"),
            ]);
            const uSum = this._packGExt({ nVerts, alpha });
            const uFin = this._packGExt({ nVerts, paramU0: wgD, alpha });
            handles.push(uSum, uFin);

            for (let it = 0; it < maxIters; it++) {
              const rIn = (it & 1) === 0 ? rankA : rankB;
              const rOut = (it & 1) === 0 ? rankB : rankA;
              const bgSum = device.createBindGroup({
                layout: pSum.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSum } }, { binding: 1, resource: { buffer: outRowPtr } },
                  { binding: 3, resource: { buffer: rIn } }, { binding: 5, resource: { buffer: partBuf } },
                ],
              });
              let pass = enc.beginComputePass();
              pass.setPipeline(pSum); pass.setBindGroup(0, bgSum); pass.dispatchWorkgroups(wgD); pass.end();

              const bgFin = device.createBindGroup({
                layout: pFin.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uFin } }, { binding: 3, resource: { buffer: partBuf } },
                  { binding: 5, resource: { buffer: infoBuf } },
                ],
              });
              pass = enc.beginComputePass();
              pass.setPipeline(pFin); pass.setBindGroup(0, bgFin); pass.dispatchWorkgroups(1); pass.end();

              const bgPull = device.createBindGroup({
                layout: pPull.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSum } }, { binding: 1, resource: { buffer: inRowPtr } },
                  { binding: 2, resource: { buffer: inColInd } }, { binding: 3, resource: { buffer: inWeights } },
                  { binding: 4, resource: { buffer: rIn } }, { binding: 5, resource: { buffer: rOut } },
                  { binding: 8, resource: { buffer: infoBuf } },
                ],
              });
              pass = enc.beginComputePass();
              pass.setPipeline(pPull); pass.setBindGroup(0, bgPull); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
            }
          } else {
            for (let it = 0; it < maxIters; it++) {
              const rIn = (it & 1) === 0 ? rankA : rankB;
              const rOut = (it & 1) === 0 ? rankB : rankA;
              handles.push(await this.encodePageRankStep(enc, {
                nVerts, alpha, rowPtr: inRowPtr, colInd: inColInd, edgeW: inWeights, rankIn: rIn, rankOut: rOut,
              }));
            }
          }
          const finalSrc = (maxIters & 1) === 0 ? rankA : rankB;
          enc.copyBufferToBuffer(finalSrc, 0, rankOut, 0, nVerts * 4);
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
          return { iterations: maxIters };
        } finally {
          for (const h of handles) h?.destroy?.();
          [rankA, rankB, partBuf, infoBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Turnkey Shiloach-Vishkin GPU Connected Components until convergence (returns `{ iterations }`). */
      async runConnectedComponents({ nVerts, rowPtr, colInd, parent, maxIters = 64 }) {
        const initP = new Uint32Array(nVerts);
        for (let i = 0; i < nVerts; i++) initP[i] = i;
        device.queue.writeBuffer(parent, 0, initP);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let iterations = 0;
        try {
          for (let it = 0; it < maxIters; it++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runConnectedComponents" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h1 = await this.encodeCcHook(enc, { nVerts, rowPtr, colInd, parent, changed });
            const h2 = await this.encodeCcCompress(enc, { nVerts, parent });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h1.destroy(); h2.destroy();
            iterations++;
            if (chg === 0) break;
          }
          return { iterations };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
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
        if (opts.nPts <= 1) return { destroy() {} };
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
        if (opts.nPts <= 1) return { destroy() {} };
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
        // Worst-case Karras LBVH depth is min(nPts - 1, 64) (30-bit Morton + up to 32-bit index tie-break)
        const waves = opts.waves ?? Math.min(Math.max(opts.nPts - 1, 1), 64);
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
        const nQueries = opts.nQueries ?? opts.nPts;
        const kNn = opts.kNn ?? 8;
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 8) {
          throw new RangeError(`encodeLbvhKnn8: kNn must be an integer in 1..8 (got ${kNn})`);
        }
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_knn8_query");
        const u = this._packSp({ ...opts, nQueries, kNn });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.knnIdx } },
            { binding: 8, resource: { buffer: opts.knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      async encodeLbvhRadiusCount(encoder, opts) {
        const nQueries = opts.nQueries ?? opts.nPts;
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_radius_count");
        const u = this._packSp({ ...opts, nQueries });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.countsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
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

      _packSpExt({ p0 = 0, p1 = 0, p2 = 0, p3 = 0, f0 = 0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, p0, true); dv.setUint32(4, p1, true); dv.setUint32(8, p2, true); dv.setUint32(12, p3, true);
        dv.setFloat32(16, f0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /**
       * Turnkey 1-call Karras (2012) LBVH Builder:
       * Morton3D -> 30-bit Radix Sort KV -> Reorder & Init Leaves -> Karras Build -> Race-Free Double-Buffered Refit!
       */
      async buildLbvh(encoder, { nPts, ptsIn, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1], keysOut, valsOut, ptsSorted, nodes, waves }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const kBuf = keysOut ?? device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const vBuf = valsOut ?? device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const kTmp = device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const vTmp = device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const pSort = ptsSorted ?? device.createBuffer({ size: Math.max(16, nPts * 16), usage: S });
        const cleanup = [kTmp, vTmp];
        if (!keysOut) cleanup.push(kBuf);
        if (!valsOut) cleanup.push(vBuf);
        if (!ptsSorted) cleanup.push(pSort);

        cleanup.push(await this.encodeMorton3D(encoder, { nPts, bboxMin, bboxMax, ptsIn, keysOut: kBuf, valsOut: vBuf }));
        cleanup.push(await wg.core.encodeRadixSortKV(encoder, { n: nPts, keysIn: kBuf, valsIn: vBuf, keysTmp: kTmp, valsTmp: vTmp, bits: 30 }));
        cleanup.push(await this.encodeReorderInitLeaves(encoder, { nPts, ptsIn, sortedIdx: vBuf, ptsSorted: pSort, nodes }));
        cleanup.push(await this.encodeLbvhBuild(encoder, { nPts, sortedKeys: kBuf, nodes }));
        cleanup.push(await this.encodeLbvhRefitWaves(encoder, { nPts, nodes, waves }));
        return makeCompositeHandle(cleanup);
      },

      /** Pass 2 of fixed-radius CSR neighbor-list extraction (writes `nbrIdx` & `nbrD2` using scanned `offsets`). */
      async encodeLbvhRadiusFill(encoder, { nPts, nQueries = nPts, radius, nodes, queries, offsets, maxOut, nbrIdx, nbrD2 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "lbvh_radius_fill");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p3: maxOut, f0: radius * radius });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: nodes } },
            { binding: 2, resource: { buffer: queries } }, { binding: 3, resource: { buffer: offsets } },
            { binding: 7, resource: { buffer: nbrIdx } }, { binding: 8, resource: { buffer: nbrD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /**
       * Turnkey exact fixed-radius CSR neighbor-list query (Baysor / SPH / molecular cutoffs!).
       * Runs `lbvh_radius_count -> exclusive scan -> allocate exact CSR -> lbvh_radius_fill`.
       * Returns `{ offsets, nbrIdx, nbrD2, totalEdges }` (caller destroys returned buffers).
       */
      async queryRadiusLists({ nPts, nQueries = nPts, radius, nodes, queries }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const counts = device.createBuffer({ size: Math.max(16, (nQueries + 1) * 4), usage: S });
        const offsets = device.createBuffer({ size: Math.max(16, (nQueries + 1) * 4), usage: S });
        const rdTot = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let h1 = null, h2 = null, h3 = null;
        try {
          const enc1 = device.createCommandEncoder({ label: "wgnum:queryRadiusLists_count" });
          if (typeof enc1.clearBuffer === "function") enc1.clearBuffer(counts, 0, (nQueries + 1) * 4);
          h1 = await this.encodeLbvhRadiusCount(enc1, { nPts, nQueries, radius, nodes, queries, countsOut: counts });
          h2 = await wg.core.encodeExclusiveScan(enc1, { n: nQueries + 1, input: counts, output: offsets });
          enc1.copyBufferToBuffer(offsets, nQueries * 4, rdTot, 0, 4);
          device.queue.submit([enc1.finish()]);

          await rdTot.mapAsync(GPUMapMode.READ);
          const totalEdges = new Uint32Array(rdTot.getMappedRange().slice(0))[0];
          rdTot.unmap();

          const nbrIdx = device.createBuffer({ size: Math.max(16, totalEdges * 4), usage: S });
          const nbrD2 = device.createBuffer({ size: Math.max(16, totalEdges * 4), usage: S });
          if (totalEdges > 0) {
            const enc2 = device.createCommandEncoder({ label: "wgnum:queryRadiusLists_fill" });
            h3 = await this.encodeLbvhRadiusFill(enc2, { nPts, nQueries, radius, nodes, queries, offsets, maxOut: totalEdges, nbrIdx, nbrD2 });
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          return { offsets, nbrIdx, nbrD2, totalEdges };
        } finally {
          [h1, h2, h3, counts, rdTot].forEach((b) => b?.destroy?.());
        }
      },

      /** Exact priority-order LBVH k-NN for `k = 1..32`! */
      async encodeLbvhKnn32(encoder, { nPts, nQueries = nPts, kNn = 16, nodes, queries, knnIdx, knnD2 }) {
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 32) {
          throw new RangeError(`encodeLbvhKnn32: kNn must be in 1..32 (got ${kNn})`);
        }
        const pipe = await getPipeline("spatial", "spatial_extended", "lbvh_knn32_query");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p2: kNn });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: nodes } },
            { binding: 2, resource: { buffer: queries } }, { binding: 7, resource: { buffer: knnIdx } },
            { binding: 8, resource: { buffer: knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /** Exact high-dimensional Euclidean k-NN (`dim = 1..128`, `kNn = 1..32`) for Gaia 5D/6D & embeddings! */
      async encodeKnnNd(encoder, { nPts, nQueries = nPts, dim, kNn = 8, refPts, queryPts, knnIdx, knnD2 }) {
        if (!Number.isInteger(dim) || dim < 1 || dim > 128) throw new RangeError(`encodeKnnNd: dim must be in 1..128 (got ${dim})`);
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 32) throw new RangeError(`encodeKnnNd: kNn must be in 1..32 (got ${kNn})`);
        const pipe = await getPipeline("spatial", "spatial_extended", "knn_nd_exact");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p2: kNn, p3: dim });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: refPts } },
            { binding: 6, resource: { buffer: queryPts } }, { binding: 7, resource: { buffer: knnIdx } },
            { binding: 8, resource: { buffer: knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /** Multi-polygon with holes point-in-polygon (even-odd parity across CSR rings per polygon). */
      async encodePointInMultiPolygon(encoder, { nPts, nPolys, pts, verts, polyRingOff, ringVertOff, outU32 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "point_in_multipolygon");
        const u = this._packSpExt({ p0: nPts, p1: nPolys });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 3, resource: { buffer: polyRingOff } },
            { binding: 4, resource: { buffer: ringVertOff } }, { binding: 5, resource: { buffer: pts } },
            { binding: 6, resource: { buffer: verts } }, { binding: 7, resource: { buffer: outU32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      /** True ellipsoidal WGS-84 Vincenty inverse geodesic distance (km, `a=6378.137, f=1/298.257223563`). */
      async encodeWgs84VincentyKm(encoder, { nPts, ptsA, ptsB, outF32 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "wgs84_vincenty_km");
        const u = this._packSpExt({ p0: nPts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: ptsA } },
            { binding: 6, resource: { buffer: ptsB } }, { binding: 8, resource: { buffer: outF32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },
    },
  };
  return wg;
}
