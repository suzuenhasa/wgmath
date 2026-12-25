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
  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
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
  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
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

  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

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
  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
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
      function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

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
        function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

  return {
          hasFusedFma: Math.abs(fmaProdLo - expectedProdLo) < 1e-12,
          hasGuardedTwoSum: Math.abs(guardSumLo - expectedSumLo) < 1e-12,
          dekkerFallbackSafe: Math.abs(dekkerProdLo - expectedProdLo) < 1e-12,
          fmaProdLo,
          dekkerProdLo,
          source: "gpu-canary",
        };
      } catch (_err) {
        function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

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

    /** Full deadlock-free multi-pass exclusive scan over `n` u32 elements (n must be a multiple of 4, <= 67,108,864). */
    async encodeExclusiveScan(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n <= 0 || (n & 3) !== 0) {
        throw new RangeError(`encodeExclusiveScan: n must be a positive multiple of 4 (got ${n})`);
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

  return {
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
        assertWorkgroupStorage("encodeTrsmRltDiag", 24704);
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) {
          throw new RangeError(`encodeTrsmRltDiag: nb must be in 1..64 (got ${nb})`);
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
        assertWorkgroupStorage("encodeGesvdjBatched16", 18496);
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

      async encodePotrfDiag64(encoder, { nb, ldA, offA = 0, stepJ = 0, A, LDiag, info }) {
        assertWorkgroupStorage("encodePotrfDiag64", 16656);
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodePotrfDiag64: nb must be in 1..64`);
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
        assertWorkgroupStorage("encodeStrsmLlnUnit64", 24832);
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodeStrsmLlnUnit64: nb must be in 1..64`);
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
        assertWorkgroupStorage("encodeQrApplyTw", 16768);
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

      async encodeTsOrthQr32(encoder, { M, P = 32, Q, R }) {
        if (!Number.isInteger(P) || P < 1 || P > 32) throw new RangeError(`encodeTsOrthQr32: P must be in 1..32`);
        const pipe = await getPipeline("solver", "ts_orth_qr_32");
        const u = makeUniform(new Uint32Array([M, P, 0, 0]));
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
        function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

  return { destroy() {} };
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

      async encodeGtsvBatched64(encoder, { m, batch, dl, d, du, rhs, x }) {
        if (!Number.isInteger(m) || m < 2 || m > 64) {
          throw new RangeError(`encodeGtsvBatched64: m must be in 2..64 (got ${m})`);
        }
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
    },

    /** Encode wgDNN (cuDNN parity: Conv2D, Depthwise3x3, Softmax/Bwd, LayerNorm, RMSNorm, BatchNorm2D, Pool2D, Activations/SwiGLU, FlashAttention-2). */
    dnn: {
      _packConv(opts) {
        const { N, Cin, Hin, Win, Cout = Cin, Kh = 3, Kw = 3, strideH = 1, strideW = 1, padH = 1, padW = 1, dilH = 1, dilW = 1, act = 0 } = opts;
        const Hout = opts.Hout ?? Math.floor((Hin + 2 * padH - dilH * (Kh - 1) - 1) / strideH) + 1;
        const Wout = opts.Wout ?? Math.floor((Win + 2 * padW - dilW * (Kw - 1) - 1) / strideW) + 1;
        function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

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
        assertMinBufSize("encodeFlashAttention", "Q", Q, batchHeads * seqQ * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "K", K, kvBatchHeads * Math.max(seqK, 1) * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "V", V, kvBatchHeads * Math.max(seqK, 1) * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "O", O, batchHeads * seqQ * headDim * 4);
        if (lse) assertMinBufSize("encodeFlashAttention", "lse", lse, batchHeads * seqQ * 4);

        const ep = lse
          ? (headDim === 32 ? "fa2_d32_lse" : headDim === 128 ? "fa2_d128_lse" : "fa2_d64_lse")
          : (headDim === 32 ? "fa2_d32" : headDim === 128 ? "fa2_d128" : "main");
        const pipe = await getPipeline("dnn", "flash_attention", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, batchHeads, true); dv.setUint32(4, seqQ, true); dv.setUint32(8, seqK, true);
        dv.setUint32(12, causalMode, true); dv.setFloat32(16, scale, true); dv.setUint32(20, effGqa, true);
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
        pass.dispatchWorkgroups(Math.ceil(seqQ / 64), 1, batchHeads);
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
    },
  };
}
