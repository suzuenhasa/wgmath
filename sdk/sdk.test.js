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
  });
});
