import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "fs";
import { resolve } from "path";
import {
  listAllShaders,
  f64ToDf64,
  packDf64Array,
  unpackDf64Array,
  buildDf64FftTwiddles,
  csrToSell32,
  analyzeLevelSets,
  buildSobol32DirectionTable,
  parseEinsumPlan,
  createWgNum,
} from "./index.js";

const SHADERS_ROOT = resolve(import.meta.dir, "../shaders");

describe("@suzuenhasa/wgnum SDK integrity & math helpers", () => {
  test("every shader in manifest exists on disk and declares all listed entry points", () => {
    const all = listAllShaders();
    expect(all.length).toBeGreaterThanOrEqual(34);
    for (const s of all) {
      const full = resolve(SHADERS_ROOT, s.path);
      expect(existsSync(full)).toBe(true);
      const src = readFileSync(full, "utf8");
      for (const ep of s.entryPoints) {
        expect(src.includes(`fn ${ep}(`)).toBe(true);
      }
      // Verify zero personal paths leak into public shaders!
      expect(src.includes("/home/")).toBe(false);
      expect(src.includes("/mnt/c/")).toBe(false);
    }
  });

  test("df64 pack/unpack preserves ~48 bits (~14.4 decimal digits)", () => {
    const vals = new Float64Array([Math.PI, Math.E, 1.0 + 1e-13, -123456.789012345]);
    const packed = packDf64Array(vals);
    const roundTrip = unpackDf64Array(packed);
    for (let i = 0; i < vals.length; i++) {
      const relErr = Math.abs(roundTrip[i] - vals[i]) / Math.abs(vals[i]);
      expect(relErr).toBeLessThan(1e-14);
    }
    const [hi, lo] = f64ToDf64(1.0 + 1e-12);
    expect(Math.abs((hi + lo) - (1.0 + 1e-12))).toBeLessThan(1e-14);
  });

  test("csrToSell32 reproduces exact CSR matrix-vector product", () => {
    // 40-row tridiagonal matrix (2 slices: 32 + 8 padded rows)
    const N = 40;
    const rp = new Uint32Array(N + 1);
    const ci = [], vl = [];
    for (let r = 0; r < N; r++) {
      rp[r] = ci.length;
      if (r > 0)     { ci.push(r - 1); vl.push(-1.0); }
      ci.push(r); vl.push(4.0);
      if (r + 1 < N) { ci.push(r + 1); vl.push(-1.0); }
    }
    rp[N] = ci.length;
    const sell = csrToSell32(N, rp, new Uint32Array(ci), new Float32Array(vl));
    expect(sell.numSlices).toBe(2);

    const x = new Float32Array(N);
    for (let i = 0; i < N; i++) x[i] = Math.sin(i + 1);

    for (let r = 0; r < N; r++) {
      let csrY = 0;
      for (let p = rp[r]; p < rp[r + 1]; p++) csrY += vl[p] * x[ci[p]];
      const sl = r >>> 5, lane = r & 31;
      let sellY = 0;
      for (let k = sell.sliceOff[sl]; k < sell.sliceOff[sl + 1]; k++) {
        const idx = (k << 5) + lane;
        sellY += sell.sellVal[idx] * x[sell.sellCol[idx]];
      }
      expect(Math.abs(sellY - csrY)).toBeLessThan(1e-6);
    }
  });

  test("analyzeLevelSets produces valid deadlock-free topological waves on 2D grid DAG", () => {
    // 4x4 grid lower triangle -> exactly 7 diagonal waves (x + y = 0..6)
    const g = 4, N = 16;
    const rp = new Uint32Array(N + 1);
    const ci = [];
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        const r = y * g + x;
        rp[r] = ci.length;
        if (y > 0) ci.push(r - g);
        if (x > 0) ci.push(r - 1);
        ci.push(r);
      }
    }
    rp[N] = ci.length;
    const ls = analyzeLevelSets(N, rp, new Uint32Array(ci));
    expect(ls.numLevels).toBe(7);
    expect(ls.levelRows.length).toBe(N);
    // Every off-diagonal dependency MUST live in a strictly earlier level!
    for (let r = 0; r < N; r++) {
      for (let p = rp[r]; p < rp[r + 1] - 1; p++) {
        expect(ls.rowLevel[ci[p]]).toBeLessThan(ls.rowLevel[r]);
      }
    }
  });

  test("buildDf64FftTwiddles delivers ~1e-14 accuracy for cos/sin", () => {
    const N = 1024;
    const tw = buildDf64FftTwiddles(N);
    expect(tw.length).toBe((N / 2) * 4);
    for (const k of [0, 1, 17, 128, 333, 511]) {
      const ang = (-2.0 * Math.PI * k) / N;
      const c = tw[k * 4 + 0] + tw[k * 4 + 1];
      const s = tw[k * 4 + 2] + tw[k * 4 + 3];
      expect(Math.abs(c - Math.cos(ang))).toBeLessThan(1e-14);
      expect(Math.abs(s - Math.sin(ang))).toBeLessThan(1e-14);
    }
  });

  test("SDK auto-detects unfused FMA (e.g. SwiftShader) via df64_canary and selects Dekker fallback", async () => {
    // Provide mock WebGPU enums if running headless under Bun
    globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };

    function makeMockDevice(simulateFusedFma) {
      const writtenUniforms = [];
      const mockCanaryOut = new Float32Array(52);
      mockCanaryOut[3] = Math.fround(1e-7 - (Math.fround(1.0 + 1e-7) - 1.0));
      mockCanaryOut[5] = 2 ** -24; // Dekker always passes
      mockCanaryOut[7] = simulateFusedFma ? 2 ** -24 : 0.0; // SwiftShader lowers fma() to unfused mul+add -> 0!
      const device = {
        createShaderModule: ({ label }) => ({ label }),
        createComputePipeline: ({ label }) => ({ label, getBindGroupLayout: () => ({}) }),
        createBuffer: ({ size }) => ({
          size,
          _ab: mockCanaryOut.buffer.slice(0),
          mapAsync: async () => {},
          getMappedRange: function () { return this._ab; },
          unmap: () => {},
          destroy: () => {},
        }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
          copyBufferToBuffer() {},
          finish: () => ({}),
        }),
        queue: {
          writeBuffer: (_buf, _off, data) => {
            writtenUniforms.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
          },
          submit: () => {},
        },
      };
      return { device, writtenUniforms };
    }

    const loadShaderText = async (p) => readFileSync(resolve(SHADERS_ROOT, p), "utf8");

    // Case 1: Unfused FMA backend (SwiftShader) -> SDK MUST auto-select use_fma = 0 (Dekker!)
    const sw = makeMockDevice(false);
    const wgSw = createWgNum(sw.device, { loadShaderText });
    const capsSw = await wgSw.detectDf64Capabilities();
    expect(capsSw.hasFusedFma).toBe(false);
    expect(capsSw.dekkerFallbackSafe).toBe(true);
    await wgSw.blas.encodeDf64Gemm(sw.device.createCommandEncoder(), { M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    const gemmUniSw = new DataView(sw.writtenUniforms.at(-1).buffer);
    expect(gemmUniSw.getUint32(12, true)).toBe(0); // use_fma == 0 automatically!

    // Case 2: Hardware FMA backend (RTX/RDNA/Metal) -> SDK auto-selects use_fma = 1!
    const hw = makeMockDevice(true);
    const wgHw = createWgNum(hw.device, { loadShaderText });
    await wgHw.blas.encodeDf64Gemm(hw.device.createCommandEncoder(), { M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    const gemmUniHw = new DataView(hw.writtenUniforms.at(-1).buffer);
    expect(gemmUniHw.getUint32(12, true)).toBe(1); // use_fma == 1 automatically!

    // Also verify new Tier-2 solver & 2D FFT transpose encoders dispatch cleanly
    await wgHw.solver.encodeSyevj32(hw.device.createCommandEncoder(), { A: {}, V: {}, W: {} });
    await wgHw.fft.encodeTranspose2d(hw.device.createCommandEncoder(), { H: 512, W: 512, input: {}, output: {} });

    // Verify Milestones 7-10 new pillar encoders dispatch cleanly
    await wgHw.rand.encodePhiloxUniform(hw.device.createCommandEncoder(), { nVec4: 1024, output: {} });
    await wgHw.rand.encodeSobol32(hw.device.createCommandEncoder(), { nPoints: 1024, dims: 8, dirTable: {}, output: {} });
    await wgHw.tensor.encodePermute2D(hw.device.createCommandEncoder(), { outer: 4, rows: 64, cols: 64, src: {}, dst: {} });
    await wgHw.tensor.encodeBatchedSgemm(hw.device.createCommandEncoder(), { batch: 8, M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    await wgHw.dnn.encodeFlashAttention(hw.device.createCommandEncoder(), { batchHeads: 8, seqQ: 256, Q: {}, K: {}, V: {}, O: {} });
    await wgHw.graph.encodeBfsStep(hw.device.createCommandEncoder(), { nVerts: 1024, level: 0, rowPtr: {}, colInd: {}, dist: {}, parent: {}, changed: {} });
    const uRefit = await wgHw.spatial.encodeLbvhRefitWaves(hw.device.createCommandEncoder(), { nPts: 1024, nodes: {}, waves: 6 });
    uRefit.destroy();
    await wgHw.spatial.encodeLbvhKnn8(hw.device.createCommandEncoder(), { nPts: 1024, nQueries: 1024, nodes: {}, queries: {}, knnIdx: {}, knnD2: {} });
  });

  test("buildSobol32DirectionTable generates exact low-discrepancy 8D QMC sequence (>10x tighter than PRNG)", () => {
    const dims = 8;
    const tbl = buildSobol32DirectionTable(dims);
    expect(tbl.length).toBe(dims * 32);
    // Integrate f(x) = prod_{d=0..7} (|4*x_d - 2| + a_d)/(1 + a_d) (exact integral = 1.0!)
    const a = [0, 1, 2, 3, 4, 5, 6, 7];
    const N = 4096;
    let sumQmc = 0;
    for (let pt = 1; pt <= N; pt++) {
      let g = pt ^ (pt >>> 1);
      let prod = 1.0;
      for (let d = 0; d < dims; d++) {
        let v = 0, bit = 0, gg = g;
        while (gg !== 0) {
          if (gg & 1) v = (v ^ tbl[d * 32 + bit]) >>> 0;
          gg >>>= 1; bit++;
        }
        const x = (v + 0.5) / 4294967296;
        prod *= (Math.abs(4 * x - 2) + a[d]) / (1 + a[d]);
      }
      sumQmc += prod;
    }
    const errQmc = Math.abs(sumQmc / N - 1.0);
    expect(errQmc).toBeLessThan(0.005);
  });

  test("parseEinsumPlan classifies batch/free/contracted modes and TTGT permutations accurately", () => {
    const p1 = parseEinsumPlan("bhqd,bhkd->bhqk", [8, 12, 256, 64], [8, 12, 256, 64]);
    expect(p1.batch).toBe(96);
    expect(p1.M).toBe(256);
    expect(p1.N).toBe(256);
    expect(p1.K).toBe(64);
    expect(p1.outShape).toEqual([8, 12, 256, 256]);
    expect(p1.needsPermA).toBe(false);
    expect(p1.needsPermB).toBe(true); // k,d -> d,k!

    const p2 = parseEinsumPlan("ijkl,klmn->ijmn", [16, 16, 32, 32], [32, 32, 16, 16]);
    expect(p2.batch).toBe(1);
    expect(p2.M).toBe(256);
    expect(p2.N).toBe(256);
    expect(p2.K).toBe(1024);
    expect(p2.needsPermA).toBe(false);
    expect(p2.needsPermB).toBe(false);
    expect(p2.needsPermC).toBe(false);
    // Both .permC (TS declaration) and .permCOut (legacy alias) must match
    expect(p2.permC).toEqual(p2.permCOut);
    expect(p1.permC).toEqual(p1.permCOut);

    // Must reject invalid einsum equations loudly
    expect(() => parseEinsumPlan("ij,jk->iz", [4, 4], [4, 4])).toThrow(); // undeclared output index
    expect(() => parseEinsumPlan("ii,ij->j", [4, 4], [4, 4])).toThrow();  // repeated/diagonal index
    expect(() => parseEinsumPlan("ij,jk->kk", [4, 4], [4, 4])).toThrow(); // repeated output index
    expect(() => parseEinsumPlan("ij,jk->k", [4, 4], [4, 4])).toThrow();  // unilateral single-operand reduction
    expect(() => parseEinsumPlan("ij->ji", [4, 4], [4, 4])).toThrow();    // non-binary
  });

  test("rust/shaders stays byte-for-byte identical to canonical shaders/", () => {
    const RUST_SHADERS = resolve(import.meta.dir, "../rust/shaders");
    const all = listAllShaders();
    for (const s of all) {
      const a = readFileSync(resolve(SHADERS_ROOT, s.path), "utf8");
      const b = readFileSync(resolve(RUST_SHADERS, s.path), "utf8");
      expect(b).toBe(a);
    }
  });

  test("audit fixes: TS/JS API contracts, parameter aliases, validation guards, and expanded encoders", async () => {
    globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };

    const writtenUniforms = [];
    const dispatchedPipes = [];
    const dispatchedGrids = [];
    const device = {
      createShaderModule: ({ label }) => ({ label }),
      createComputePipeline: ({ label, compute }) => ({ label, entryPoint: compute.entryPoint, getBindGroupLayout: () => ({}) }),
      createBuffer: ({ size }) => ({ size, destroy: () => {} }),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        clearBuffer() {},
        beginComputePass: () => ({
          _pipe: null,
          setPipeline(p) { this._pipe = p; dispatchedPipes.push(p.label); },
          setBindGroup() {},
          dispatchWorkgroups(x, y = 1, z = 1) { dispatchedGrids.push([x, y, z]); },
          end() {},
        }),
        copyBufferToBuffer() {},
        finish: () => ({}),
      }),
      queue: {
        writeBuffer: (_buf, _off, data) => {
          writtenUniforms.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
        },
        submit: () => {},
      },
    };

    const loadShaderText = async (p) => readFileSync(resolve(SHADERS_ROOT, p), "utf8");
    const wg = createWgNum(device, { loadShaderText, useFma: true });
    const enc = device.createCommandEncoder();
    const mk = (size = 1024 * 1024) => ({ size, destroy() {} });

    // 1. FlashAttention headDim validation, GQA, causalAlign, and optional LSE
    await expect(wg.dnn.encodeFlashAttention(enc, { batchHeads: 2, seqQ: 8, seqK: 8, headDim: 96, Q: mk(), K: mk(), V: mk(), O: mk() })).rejects.toThrow();
    await expect(wg.dnn.encodeFlashAttention(enc, { batchHeads: 2, seqQ: 8, seqK: 8, headDim: 64, causalAlign: "bad", Q: mk(), K: mk(), V: mk(), O: mk() })).rejects.toThrow();
    await wg.dnn.encodeFlashAttention(enc, { batchHeads: 4, seqQ: 1, seqK: 5, headDim: 128, causal: true, causalAlign: "lower-right", numQHeads: 4, numKvHeads: 2, Q: mk(), K: mk(), V: mk(), O: mk(), lse: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention:fa2_d128_lse");
    const faUni = new DataView(writtenUniforms.at(-1).buffer);
    expect(faUni.getUint32(12, true)).toBe(2); // lower-right causal
    expect(faUni.getFloat32(16, true)).toBeCloseTo(1 / Math.sqrt(128), 6);
    expect(faUni.getUint32(20, true)).toBe(2); // gqa_ratio = 4 / 2

    // 2. Random Exp (lambda/rate) & Gamma (shape/scale and alpha/rate)
    await wg.rand.encodePhiloxExp(enc, { nVec4: 16, output: mk(), lambda: 4.0 });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(16, true)).toBeCloseTo(4.0, 6);
    await wg.rand.encodePhiloxGamma(enc, { nVec4: 16, output: mk(), shape: 3.0, scale: 2.0 });
    const gamUni = new DataView(writtenUniforms.at(-1).buffer);
    expect(gamUni.getFloat32(16, true)).toBeCloseTo(3.0, 6);
    expect(gamUni.getFloat32(20, true)).toBeCloseTo(0.5, 6); // rate = 1 / scale
    expect(() => wg.rand.encodePhiloxGamma(enc, { nVec4: 16, output: mk(), shape: 3, scale: 2, rate: 0.5 })).toThrow();

    // 3. SwiGLU backward throws explicitly; TS aliases (total/input/alpha) work
    await expect(wg.dnn.encodeActivation(enc, { total: 64, act: 6, isBackward: true, input: mk(), aux: mk(), output: mk() })).rejects.toThrow();
    await wg.dnn.encodeActivation(enc, { total: 64, act: 1, alpha: 0.2, input: mk(), output: mk() });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(12, true)).toBeCloseTo(0.2, 6);

    // 4. All 4 previously missing declared DNN methods exist and dispatch cleanly
    await wg.dnn.encodeRmsNorm(enc, { rows: 8, cols: 32, input: mk(), gamma: mk(), output: mk() });
    await wg.dnn.encodeSwiGLU(enc, { total: 128, gate: mk(), up: mk(), output: mk() });
    await wg.dnn.encodeSoftmaxBackward(enc, { rows: 8, cols: 32, y: mk(), dy: mk(), dx: mk() });
    await wg.dnn.encodeBatchNorm2d(enc, { N: 2, C: 4, HW: 16, input: mk(), gamma: mk(), beta: mk(), mean: mk(), variance: mk(), output: mk() });

    // 5. encodePermute supports both { dstShape, srcPermStrides } and { srcShape, perm }
    await wg.tensor.encodePermute(enc, { dstShape: [3, 4], srcPermStrides: [1, 3], src: mk(), dst: mk() });
    await wg.tensor.encodePermute(enc, { srcShape: [4, 3], perm: [1, 0], src: mk(), dst: mk() });

    // 6. Unaligned packed SGEMM routes to scalar-safe batched_sgemm; unaligned strided throws
    await wg.blas.encodeSgemm(enc, { M: 5, N: 5, K: 5, A: mk(), B: mk(), C: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:tensor/batched_sgemm:main");
    await expect(wg.blas.encodeSgemm(enc, { M: 5, N: 5, K: 5, ldA: 7, A: mk(), B: mk(), C: mk() })).rejects.toThrow();

    // 7. Spatial omitted nQueries resolves to nPts (not NaN!) & default refit waves >= 30 for 31 pts
    dispatchedGrids.length = 0;
    const uRef = await wg.spatial.encodeLbvhRefitWaves(enc, { nPts: 31, nodes: mk() });
    expect(dispatchedGrids.length).toBe(30);
    uRef.destroy();
    await wg.spatial.encodeLbvhKnn8(enc, { nPts: 64, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() });
    expect(dispatchedGrids.at(-1)[0]).toBe(1);
    await expect(wg.spatial.encodeLbvhKnn8(enc, { nPts: 64, kNn: 12, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() })).rejects.toThrow();

    // 8. Newly exposed Core/Thrust, BLAS, Solver, Sparse, FFT, and Tensor encoders
    (await wg.core.encodeExclusiveScan(enc, { n: 2048, input: mk(), output: mk() })).destroy();
    (await wg.core.encodeRadixSortKV(enc, { n: 256, keysIn: mk(), valsIn: mk(), keysTmp: mk(), valsTmp: mk(), bits: 16 })).destroy();
    await wg.blas.encodeSgemmNT(enc, { M: 8, N: 8, K: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeAxpy(enc, { n: 64, alpha: 2, X: mk(), Y: mk() });
    await wg.blas.encodeDotDf64Pass1(enc, { n: 64, X: mk(), Y: mk(), partials: mk() });
    await wg.blas.encodeSyrkLower(enc, { N: 16, K: 16, A: mk(), C: mk() });
    await wg.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 8, L: mk(), B: mk(), XPanel: mk(), ldL: 8, ldB: 8 });
    await wg.solver.encodePotrfDiag64(enc, { nb: 16, ldA: 16, A: mk(), LDiag: mk(), info: mk() });
    await wg.solver.encodeGetrfPanel64(enc, { N: 32, nb: 16, A: mk(), ipiv: mk(), LDiag: mk(), LPanel: mk(), info: mk() });
    await wg.solver.encodeLaswpRows(enc, { N: 32, nb: 16, ipiv: mk(), A: mk() });
    await wg.solver.encodeStrsmLlnUnit64(enc, { nb: 16, rem: 16, ldA: 32, LDiag: mk(), A: mk(), UPanel: mk() });
    await wg.solver.encodeGeqrfPanel32(enc, { M: 64, ldA: 32, A: mk(), VPanel: mk(), TMat: mk(), tauOut: mk() });
    await wg.solver.encodeQrApplyTw(enc, { rows: 64, rem: 32, ldA: 64, VPanel: mk(), TMat: mk(), A: mk(), WPanel: mk() });
    await wg.solver.encodeTsOrthQr32(enc, { M: 64, Q: mk(), R: mk() });
    await wg.solver.encodeTsGemmNN32(enc, { M: 64, K: 64, A: mk(), Q: mk(), Y: mk() });
    await wg.solver.encodeTsGemmTN32(enc, { M: 64, N: 64, A: mk(), Q: mk(), Z: mk() });
    await wg.solver.encodeTsGram32(enc, { M: 64, Q: mk(), Y: mk(), B: mk() });
    await wg.solver.encodeTsLift32(enc, { M: 64, Q: mk(), W: mk(), out: mk() });
    await wg.solver.encodeTsTranspose32(enc, { input: mk(), output: mk() });
    await wg.sparse.encodeSpmvCsr(enc, { rows: 64, rowPtr: mk(), colIdx: mk(), vals: mk(), x: mk(), y: mk(), mode: "vec8" });
    await wg.sparse.encodeSpmvBsr3x3(enc, { blockRows: 16, rowPtr: mk(), colIdx: mk(), vals: mk(), x: mk(), y: mk() });
    await wg.sparse.encodeSpmmCsr(enc, { rows: 32, N: 32, rowPtr: mk(), colIdx: mk(), vals: mk(), B: mk(), C: mk() });
    await wg.sparse.encodeSddmmCsr(enc, { rows: 32, K: 32, rowPtr: mk(), colIdx: mk(), A: mk(), B: mk(), CVals: mk() });
    await wg.sparse.encodeCsrColorStep(enc, { rows: 32, roundColor: 1, rowPtr: mk(), colIdx: mk(), colorIn: mk(), colorOut: mk() });
    await wg.sparse.encodeSpsvLevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), vals: mk(), rhs: mk(), x: mk() });
    await wg.sparse.encodeIc0LevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), AVals: mk(), LVals: mk() });
    await wg.sparse.encodeTransposeLToU(enc, { nnz: 64, l2uMap: mk(), LIn: mk(), UOut: mk() });
    await wg.fft.encodeFft1d64Multi(enc, { batch: 16, input: mk(), output: mk() });
    (await wg.fft.encodeFft2dC2C(enc, { H: 64, W: 64, input: mk(), scratch: mk(), output: mk() })).destroy();
    await wg.tensor.encodeReduceStrided(enc, { outShape: [4], outInStride: [8], redShape: [8], redInStride: [1], src: mk(), dst: mk(), dstDf64: mk() });

    // 9. New Level-1/2 BLAS encoders (GEMV N/T, GER, SCAL, NRM2, ASUM, IAMAX) + PageRank danglingMass + 16 KiB limit guard
    await wg.blas.encodeGemv(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), trans: false, alpha: 1.5, beta: 0.5 });
    await wg.blas.encodeGemv(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), trans: true, alpha: 1.5, beta: 0.5 });
    await wg.blas.encodeGer(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), alpha: 2.0 });
    await wg.blas.encodeScal(enc, { n: 37, alpha: 3.0, x: mk() });
    await wg.blas.encodeNrm2Pass1(enc, { n: 37, x: mk(), partials: mk() });
    await wg.blas.encodeAsumPass1(enc, { n: 37, x: mk(), partials: mk() });
    await wg.blas.encodeIamaxPass1(enc, { n: 37, x: mk(), maxVals: mk(), maxIdx: mk() });
    await wg.graph.encodePageRankStep(enc, { nVerts: 2, alpha: 0.85, danglingMass: 0.5, rowPtr: mk(), colInd: mk(), edgeW: mk(), rankIn: mk(), rankOut: mk() });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(20, true)).toBeCloseTo(0.2875, 6);

    // 16 KiB baseline workgroup storage auto-fallbacks (100% portable even on default 16 KiB WebGPU devices!)
    const smallDev = { ...device, limits: { maxComputeWorkgroupStorageSize: 16384 } };
    const wgSmall = createWgNum(smallDev, { loadShaderText, useFma: false });
    await wgSmall.solver.encodeGesvdjBatched16(enc, { batch: 5, A: mk(), U: mk(), S: mk(), V: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:gesvdj_batched_16_16k");
    await wgSmall.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 16, L: mk(), B: mk(), XPanel: mk(), ldL: 16, ldB: 16 });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:strsm_rlt_diag_32");
    await wgSmall.solver.encodePotrfDiag64(enc, { nb: 16, ldA: 16, A: mk(), LDiag: mk(), info: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:potrf_diag_32");
    await wgSmall.solver.encodeStrsmLlnUnit64(enc, { nb: 16, rem: 16, ldA: 32, LDiag: mk(), A: mk(), UPanel: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:strsm_lln_unit_32");
    await expect(wgSmall.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 64, L: mk(), B: mk(), XPanel: mk(), ldL: 64, ldB: 64 })).rejects.toThrow(/16384/);

    // 10. Complete parity blitz: verify every single new extended encoder & turnkey orchestrator dispatches cleanly
    (await wg.core.encodeExclusiveScan(enc, { n: 13, input: mk(), output: mk() })).destroy(); // arbitrary non-mult-4 n!
    (await wg.core.encodeInclusiveScan(enc, { n: 13, input: mk(), output: mk() })).destroy();
    await wg.core.encodeReducePass1(enc, { n: 64, input: mk(), partials: mk(), op: "sumSq" });
    (await wg.core.encodeRadixSortF32KV(enc, { n: 64, keysIn: mk(), valsIn: mk() })).destroy();
    (await wg.core.encodeRadixSortI32KV(enc, { n: 64, keysIn: mk(), valsIn: mk() })).destroy();
    (await wg.core.encodeCompactF32(enc, { n: 64, input: mk(), flags: mk(), output: mk() })).destroy();
    (await wg.core.encodeCompactIndices(enc, { n: 64, flags: mk(), output: mk() })).destroy();
    (await wg.core.encodeUniqueU32(enc, { n: 64, sortedKeys: mk(), uniqueOut: mk() })).destroy();
    (await wg.core.encodeReduceByKey(enc, { n: 64, sortedKeys: mk(), values: mk(), uniqueKeysOut: mk(), sumsOut: mk() })).destroy();
    await wg.core.encodeGatherF32(enc, { n: 64, src: mk(), indices: mk(), dst: mk() });
    await wg.core.encodeScatterF32(enc, { n: 64, src: mk(), indices: mk(), dst: mk() });

    await wg.blas.encodeSwap(enc, { n: 64, X: mk(), Y: mk() });
    await wg.blas.encodeRot(enc, { n: 64, X: mk(), Y: mk(), c: 0.6, s: 0.8 });
    await wg.blas.encodeIaminPass1(enc, { n: 64, x: mk(), minVals: mk(), minIdx: mk() });
    await wg.blas.encodeSymv(enc, { N: 16, A: mk(), x: mk(), y: mk() });
    await wg.blas.encodeTrmv(enc, { N: 16, A: mk(), x: mk(), y: mk() });
    (await wg.blas.encodeTrsv(enc, { N: 16, A: mk(), b: mk(), x: mk() })).destroy();
    (await wg.blas.encodeTrsm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk(), side: "left", upper: true, trans: true })).destroy();
    await wg.blas.encodeSymm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeTrmm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeCgemm(enc, { M: 16, N: 16, K: 16, A: mk(), B: mk(), C: mk(), conjA: true });
    await wg.blas.encodeQ4Linear(enc, { M: 1, N: 64, K: 128, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_gemv");
    await wg.blas.encodeQ4Linear(enc, { M: 16, N: 64, K: 128, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_gemm");
    await wg.blas.encodeQ4Embed(enc, { M: 4, N: 128, K: 128, tokenIds: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_embed");

    await wg.solver.encodeLdlt32(enc, { n: 16, A: mk(), L: mk(), D: mk(), piv: mk() });
    await wg.solver.encodeLdltSolve32(enc, { n: 16, nrhs: 4, L: mk(), D: mk(), piv: mk(), B: mk(), X: mk() });
    await wg.solver.encodeRefineResidualDf64(enc, { M: 16, N: 16, nrhs: 2, A: mk(), X: mk(), B: mk(), R: mk() });
    (await wg.solver.encodeBlockedPotrf(enc, { N: 64, A: mk(), info: mk() })).destroy();
    (await wg.solver.encodeBlockedGetrf(enc, { N: 64, A: mk(), ipiv: mk(), info: mk() })).destroy();
    (await wg.solver.encodeBlockedGeqrf(enc, { M: 64, N: 64, A: mk(), tauOut: mk() })).destroy();
    (await wg.solver.encodeSvdRectThin(enc, { M: 64, N: 16, A: mk(), U: mk(), S: mk(), V: mk() })).destroy();

    await wg.sparse.encodeGtsvBatched64(enc, { m: 16, batch: 32, dl: mk(), d: mk(), du: mk(), rhs: mk(), x: mk(), info: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:sparse/gtsv_batched_64:gtsv_batched_64_checked");
    await wg.sparse.encodeIlu0LevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), diagPos: mk(), AVals: mk(), LUVals: mk() });
    await wg.sparse.encodeSpsmLevelStep(enc, { levelStart: 0, levelCount: 8, nrhs: 4, levelRows: mk(), rowPtr: mk(), colIdx: mk(), vals: mk(), B: mk(), X: mk() });
    await wg.sparse.encodeCooToCsrPtr(enc, { rows: 16, nnz: 64, sortedCooRows: mk(), rowPtrOut: mk() });

    (await wg.fft.encodeFft1dFourStep(enc, { n: 4096, batch: 1, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft1dArbitrary(enc, { n: 100, batch: 2, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft2dR2C(enc, { H: 64, W: 128, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft2dC2R(enc, { H: 64, W: 128, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft3dC2C(enc, { D: 64, H: 64, W: 64, input: mk(), output: mk() })).destroy();
    const plan = await wg.fft.createPlan({ type: "2d", H: 64, W: 64 });
    (await plan.encode(enc, { input: mk(), output: mk() })).destroy();
    plan.destroy();

    await wg.rand.encodePhiloxBernoulli(enc, { n: 256, p: 0.3, output: mk() });
    await wg.rand.encodePhiloxBinomial(enc, { n: 256, trials: 10, p: 0.4, output: mk() });
    await wg.rand.encodePhiloxCategorical(enc, { n: 256, numClasses: 5, cdf: mk(), output: mk() });

    (await wg.tensor.encodeEinsum(enc, { expr: "bhqd,bhkd->bhqk", shapeA: [2, 2, 8, 4], shapeB: [2, 2, 8, 4], A: mk(), B: mk(), C: mk() })).destroy();

    (await wg.dnn.encodeConv2d(enc, { N: 1, Cin: 4, Hin: 8, Win: 8, Cout: 8, input: mk(), weight: mk(), bias: mk(), output: mk() })).destroy();
    (await wg.dnn.encodeLayerNormBackward(enc, { rows: 4, cols: 16, input: mk(), gamma: mk(), dY: mk(), dX: mk(), dGamma: mk(), dBeta: mk() })).destroy();
    (await wg.dnn.encodeRmsNormBackward(enc, { rows: 4, cols: 16, input: mk(), gamma: mk(), dY: mk(), dX: mk(), dGamma: mk() })).destroy();
    await wg.dnn.encodeSwiGLUBackward(enc, { n: 64, gate: mk(), up: mk(), dY: mk(), dGate: mk(), dUp: mk() });
    (await wg.dnn.encodePool2dBackward(enc, { N: 1, C: 4, Hin: 8, Win: 8, dY: mk(), argmax: mk(), dX: mk() })).destroy();
    await wg.dnn.encodeBatchNorm2dBackward(enc, { N: 2, C: 4, HW: 16, input: mk(), dY: mk(), gamma: mk(), mean: mk(), variance: mk(), dX: mk(), dGamma: mk(), dBeta: mk() });
    await wg.dnn.encodeDropout(enc, { n: 128, pDrop: 0.2, input: mk(), output: mk() });
    await wg.dnn.encodeFlashAttentionBackward(enc, { batchHeads: 4, seqQ: 16, seqK: 16, headDim: 64, Q: mk(), K: mk(), V: mk(), O: mk(), dO: mk(), lse: mk(), dQ: mk(), dK: mk(), dV: mk() });
    await wg.dnn.encodeFlashAttention(enc, { batchHeads: 16, numKvHeads: 8, seqQ: 1, seqK: 32, kvStride: 64, headDim: 128, causal: true, causalAlign: "lower-right", Q: mk(16 * 128 * 4), K: mk(8 * 64 * 128 * 4), V: mk(8 * 64 * 128 * 4), O: mk(16 * 128 * 4) });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention:fa2_d128_decode");
    await wg.dnn.encodeRopeKv(enc, { seqLen: 4, posOffset: 0, maxSeq: 64, numQHeads: 16, numKvHeads: 8, headDim: 128, qIn: mk(), kIn: mk(), vIn: mk(), qOut: mk(), kCache: mk(), vCache: mk() });
    await wg.dnn.encodeHeadMerge(enc, { seqLen: 4, numQHeads: 16, headDim: 128, input: mk(), output: mk() });
    await wg.dnn.encodeApplyRepPenalty(enc, { nSeen: 8, vocabSize: 1024, penalty: 1.1, seenIds: mk(), logits: mk() });
    await wg.dnn.encodeLogitArgmax(enc, { vocabSize: 1024, numBuckets: 256, logits: mk(), outPairs: mk() });

    (await wg.graph.encodeCsrTranspose(enc, { nRows: 16, nnz: 32, rowPtr: mk(), colInd: mk(), tRowPtr: mk(), tColInd: mk(), tVals: mk(), normalizeByOutDeg: true })).destroy();
    await wg.graph.encodeLpaStep(enc, { nVerts: 16, rowPtr: mk(), colInd: mk(), labelsIn: mk(), labelsOut: mk(), changed: mk() });
    await wg.graph.encodeKcoreStep(enc, { nVerts: 16, k: 3, rowPtr: mk(), colInd: mk(), activeIn: mk(), activeOut: mk(), changed: mk() });
    await wg.graph.encodeKatzStep(enc, { nVerts: 16, rowPtr: mk(), colInd: mk(), cIn: mk(), cOut: mk() });

    (await wg.spatial.buildLbvh(enc, { nPts: 32, ptsIn: mk(), nodes: mk() })).destroy();
    await wg.spatial.encodeLbvhRadiusFill(enc, { nPts: 32, radius: 0.2, nodes: mk(), queries: mk(), offsets: mk(), maxOut: 128, nbrIdx: mk(), nbrD2: mk() });
    await wg.spatial.encodeLbvhKnn32(enc, { nPts: 32, kNn: 16, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() });
    await wg.spatial.encodeKnnNd(enc, { nPts: 32, nQueries: 8, dim: 6, kNn: 4, refPts: mk(), queryPts: mk(), knnIdx: mk(), knnD2: mk() });
    await wg.spatial.encodePointInMultiPolygon(enc, { nPts: 16, nPolys: 2, pts: mk(), verts: mk(), polyRingOff: mk(), ringVertOff: mk(), outU32: mk() });
    await wg.spatial.encodeWgs84VincentyKm(enc, { nPts: 16, ptsA: mk(), ptsB: mk(), outF32: mk() });

    // 11. Enforce 100% JS runtime parity against EVERY declared namespace method in index.d.ts!
    const dts = readFileSync(resolve(import.meta.dir, "index.d.ts"), "utf8");
    const nsNames = ["core", "blas", "solver", "sparse", "fft", "rand", "tensor", "dnn", "graph", "spatial"];
    let totalChecked = 0;
    for (const ns of nsNames) {
      const m = dts.match(new RegExp(`  ${ns}: \\{([\\s\\S]*?)\\n  \\};`));
      expect(m).toBeTruthy();
      const methodNames = [...m[1].matchAll(/^\s{4}([a-zA-Z0-9_]+)\s*[:(]/gm)].map((x) => x[1]);
      expect(methodNames.length).toBeGreaterThan(0);
      for (const fn of methodNames) {
        expect(typeof wg[ns][fn]).toBe("function");
        totalChecked++;
      }
    }
    expect(totalChecked).toBeGreaterThanOrEqual(145);
  });
});
