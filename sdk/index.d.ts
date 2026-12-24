export interface ShaderSpec {
  path: string;
  entryPoints: string[];
  library?: boolean;
  prepend?: string[];
  render?: boolean;
}

export declare const SHADER_MANIFEST: Record<string, Record<string, ShaderSpec>>;
export declare function listAllShaders(): Array<ShaderSpec & { group: string; name: string }>;

export declare function f64ToDf64(x: number): [number, number];
export declare function packDf64Array(srcF64: Float64Array): Float32Array;
export declare function unpackDf64Array(srcDf64: Float32Array): Float64Array;
export declare function buildDf64FftTwiddles(n: number): Float32Array;

export interface Sell32Matrix {
  rows: number;
  numSlices: number;
  sliceOff: Uint32Array;
  sellCol: Uint32Array;
  sellVal: Float32Array;
  sellLen: number;
}

export declare function csrToSell32(
  rows: number,
  rowPtr: Uint32Array,
  colIdx: Uint32Array,
  vals: Float32Array,
): Sell32Matrix;

export interface LevelSetAnalysis {
  rows: number;
  numLevels: number;
  levelPtr: Uint32Array;
  levelCounts: Uint32Array;
  levelRows: Uint32Array;
  rowLevel: Uint32Array;
}

export declare function analyzeLevelSets(
  rows: number,
  lowerRowPtr: Uint32Array,
  lowerColIdx: Uint32Array,
): LevelSetAnalysis;

export declare function requestOptimalDevice(options?: {
  powerPreference?: GPUPowerPreference;
}): Promise<{ adapter: GPUAdapter; device: GPUDevice; features: string[] }>;

export interface WgNumOptions {
  shaderBaseUrl?: string;
  loadShaderText?: (relPath: string) => Promise<string>;
  useFma?: boolean;
}

export interface Df64Capabilities {
  hasFusedFma: boolean;
  hasGuardedTwoSum: boolean;
  dekkerFallbackSafe: boolean;
  fmaProdLo?: number;
  dekkerProdLo?: number;
  source: "gpu-canary" | "option-override" | "safe-fallback";
}

export declare function createWgNum(device: GPUDevice, options?: WgNumOptions): {
  device: GPUDevice;
  getSource(relPath: string): Promise<string>;
  getModule(group: string, name: string): Promise<GPUShaderModule>;
  getPipeline(group: string, name: string, entryPoint?: string): Promise<GPUComputePipeline>;
  detectDf64Capabilities(): Promise<Df64Capabilities>;
  blas: {
    encodeSgemm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      alpha?: number; beta?: number; ldA?: number; ldB?: number; ldC?: number;
      offA?: number; offB?: number; offC?: number;
    }): Promise<GPUBuffer>;
    encodeDf64Gemm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer; useFma?: boolean;
    }): Promise<GPUBuffer>;
  };
  solver: {
    encodePolar3x3Batched(encoder: GPUCommandEncoder, args: {
      count: number; F: GPUBuffer; R: GPUBuffer; S: GPUBuffer; iters?: number;
    }): Promise<GPUBuffer>;
    encodePotrfBatched16(encoder: GPUCommandEncoder, args: {
      batch: number; A: GPUBuffer; L: GPUBuffer; info: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeSyevjBatched16(encoder: GPUCommandEncoder, args: {
      batch: number; A: GPUBuffer; V: GPUBuffer; W: GPUBuffer; sweeps?: number;
    }): Promise<GPUBuffer>;
    encodeGesvdjBatched16(encoder: GPUCommandEncoder, args: {
      batch: number; A: GPUBuffer; U: GPUBuffer; S: GPUBuffer; V: GPUBuffer; sweeps?: number;
    }): Promise<GPUBuffer>;
    encodeSyevj32(encoder: GPUCommandEncoder, args: {
      A: GPUBuffer; V: GPUBuffer; W: GPUBuffer; sweeps?: number; descending?: boolean;
    }): Promise<GPUBuffer>;
    encodeGesvdj32(encoder: GPUCommandEncoder, args: {
      A: GPUBuffer; U: GPUBuffer; S: GPUBuffer; V: GPUBuffer; sweeps?: number;
    }): Promise<GPUBuffer>;
  };
  sparse: {
    csrToSell32: typeof csrToSell32;
    analyzeLevelSets: typeof analyzeLevelSets;
    encodeSpmvSell(encoder: GPUCommandEncoder, args: {
      rows: number; numSlices: number; sliceOff: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      x: GPUBuffer; y: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeGtsvBatched64(encoder: GPUCommandEncoder, args: {
      m: number; batch: number; dl: GPUBuffer; d: GPUBuffer; du: GPUBuffer; rhs: GPUBuffer; x: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
  fft: {
    buildDf64FftTwiddles: typeof buildDf64FftTwiddles;
    encodeFft1dC2C(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; output: GPUBuffer; inverse?: boolean; scale?: number;
    }): Promise<GPUBuffer>;
    encodeFft1dR2C(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; output: GPUBuffer; scale?: number;
    }): Promise<GPUBuffer>;
    encodeFft1dC2R(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; output: GPUBuffer; scale?: number;
    }): Promise<GPUBuffer>;
    encodeTranspose2d(encoder: GPUCommandEncoder, args: {
      H: number; W: number; batch?: number; input: GPUBuffer; output: GPUBuffer; twiddleDir?: number;
    }): Promise<GPUBuffer>;
    encodeFft1dDf64(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; twiddles: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number; useFma?: boolean;
    }): Promise<GPUBuffer>;
  };
};
