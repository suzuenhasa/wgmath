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
export declare function buildSobol32DirectionTable(dims?: number): Uint32Array;

export interface EinsumPlan {
  batch: number;
  M: number;
  N: number;
  K: number;
  permA: number[];
  permB: number[];
  permC: number[];
  outShape: number[];
  needsPermA: boolean;
  needsPermB: boolean;
  needsPermC: boolean;
}

export declare function parseEinsumPlan(expr: string, shapeA: number[], shapeB: number[]): EinsumPlan;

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
  rand: {
    buildSobol32DirectionTable: typeof buildSobol32DirectionTable;
    encodePhiloxU32(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mode?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxUniform(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxUniformDf64(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxNormal(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mean?: number; stddev?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxLogNormal(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mean?: number; stddev?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxPoisson(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; lambda: number;
    }): Promise<GPUBuffer>;
    encodePhiloxExp(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; lambda?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxGamma(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; shape: number; scale?: number;
    }): Promise<GPUBuffer>;
    encodeSobol32(encoder: GPUCommandEncoder, args: {
      nPoints: number; dims: number; dirTable: GPUBuffer; output: GPUBuffer;
      offset?: number; scramble?: boolean; scrambleSeed?: number;
    }): Promise<GPUBuffer>;
  };
  tensor: {
    parseEinsumPlan: typeof parseEinsumPlan;
    encodePermute(encoder: GPUCommandEncoder, args: {
      dstShape: number[]; srcPermStrides: number[]; src: GPUBuffer; dst: GPUBuffer; alpha?: number;
    }): Promise<GPUBuffer>;
    encodePermute2D(encoder: GPUCommandEncoder, args: {
      outer?: number; rows: number; cols: number; src: GPUBuffer; dst: GPUBuffer; alpha?: number;
    }): Promise<GPUBuffer>;
    encodeElementwise(encoder: GPUCommandEncoder, args: {
      shape: number[]; strA: number[]; strB: number[]; strC?: number[];
      A: GPUBuffer; B: GPUBuffer; C?: GPUBuffer; D: GPUBuffer;
      op?: number; act?: number; alpha?: number; beta?: number; gamma?: number;
    }): Promise<GPUBuffer>;
    encodeReduceContig(encoder: GPUCommandEncoder, args: {
      mOut: number; kRed: number; src: GPUBuffer; dst: GPUBuffer; dstDf64: GPUBuffer;
      op?: number; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeBatchedSgemm(encoder: GPUCommandEncoder, args: {
      batch: number; M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      strideA?: number; strideB?: number; strideC?: number;
      transA?: boolean; transB?: boolean; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
  };
  dnn: {
    encodeIm2Col(encoder: GPUCommandEncoder, args: {
      N: number; Cin: number; Hin: number; Win: number; Kh?: number; Kw?: number;
      strideH?: number; strideW?: number; padH?: number; padW?: number; dilH?: number; dilW?: number;
      input: GPUBuffer; colOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeCol2Im(encoder: GPUCommandEncoder, args: {
      N: number; Cin: number; Hin: number; Win: number; Kh?: number; Kw?: number;
      strideH?: number; strideW?: number; padH?: number; padW?: number; dilH?: number; dilW?: number;
      dCol: GPUBuffer; dXOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeConvBiasAct(encoder: GPUCommandEncoder, args: {
      N: number; Cin: number; Hin: number; Win: number; Cout: number; Hout: number; Wout: number;
      act?: number; gemmOut: GPUBuffer; bias: GPUBuffer; output: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeDepthwiseConv2d3x3(encoder: GPUCommandEncoder, args: {
      N: number; Cin: number; Hin: number; Win: number; input: GPUBuffer; weight: GPUBuffer; output: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeSoftmax(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; output: GPUBuffer; logSoftmax?: boolean;
    }): Promise<GPUBuffer>;
    encodeSoftmaxBackward(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; y: GPUBuffer; dy: GPUBuffer; dx: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLayerNorm(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; beta: GPUBuffer; output: GPUBuffer; eps?: number;
    }): Promise<GPUBuffer>;
    encodeRmsNorm(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; output: GPUBuffer; eps?: number;
    }): Promise<GPUBuffer>;
    encodeBatchNorm2d(encoder: GPUCommandEncoder, args: {
      N: number; C: number; HW: number; input: GPUBuffer; gamma: GPUBuffer; beta: GPUBuffer;
      mean: GPUBuffer; invVar: GPUBuffer; output: GPUBuffer; eps?: number;
    }): Promise<GPUBuffer>;
    encodePool2d(encoder: GPUCommandEncoder, args: {
      N: number; C: number; Hin: number; Win: number;
      Kh?: number; Kw?: number; strideH?: number; strideW?: number; padH?: number; padW?: number;
      mode?: number; input: GPUBuffer; output: GPUBuffer; argmax: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeActivation(encoder: GPUCommandEncoder, args: {
      total: number; act: number; input: GPUBuffer; output: GPUBuffer; alpha?: number;
    }): Promise<GPUBuffer>;
    encodeSwiGLU(encoder: GPUCommandEncoder, args: {
      total: number; gate: GPUBuffer; up: GPUBuffer; output: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeFlashAttention(encoder: GPUCommandEncoder, args: {
      batchHeads: number; seqQ: number; seqK: number; headDim?: number; causal?: boolean; scale?: number;
      Q: GPUBuffer; K: GPUBuffer; V: GPUBuffer; O: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
  graph: {
    encodeBfsStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; level: number; rowPtr: GPUBuffer; colInd: GPUBuffer;
      dist: GPUBuffer; parent: GPUBuffer; changed: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeSsspStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; rowPtr: GPUBuffer; colInd: GPUBuffer; edgeW: GPUBuffer;
      distU32: GPUBuffer; changed: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePageRankStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; alpha?: number; rowPtr: GPUBuffer; colInd: GPUBuffer; edgeW: GPUBuffer;
      rankIn: GPUBuffer; rankOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePageRankSell32Step(encoder: GPUCommandEncoder, args: {
      nVerts: number; alpha?: number; sliceOff: GPUBuffer; sellCol: GPUBuffer; sellVal: GPUBuffer;
      rankIn: GPUBuffer; rankOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeCcHook(encoder: GPUCommandEncoder, args: {
      nVerts: number; rowPtr: GPUBuffer; colInd: GPUBuffer; parent: GPUBuffer; changed: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeCcCompress(encoder: GPUCommandEncoder, args: {
      nVerts: number; parent: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTriangleJaccard(encoder: GPUCommandEncoder, args: {
      nVerts: number; rowPtr: GPUBuffer; colInd: GPUBuffer; triCountBuf: GPUBuffer; jaccardOut: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
  spatial: {
    encodeMorton3D(encoder: GPUCommandEncoder, args: {
      nPts: number; bboxMin?: [number, number, number]; bboxMax?: [number, number, number];
      ptsIn: GPUBuffer; keysOut: GPUBuffer; valsOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeReorderInitLeaves(encoder: GPUCommandEncoder, args: {
      nPts: number; ptsIn: GPUBuffer; sortedIdx: GPUBuffer; ptsSorted: GPUBuffer; nodes: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLbvhBuild(encoder: GPUCommandEncoder, args: {
      nPts: number; sortedKeys: GPUBuffer; nodes: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLbvhRefitWaves(encoder: GPUCommandEncoder, args: {
      nPts: number; nodes: GPUBuffer; waves?: number; readyA?: GPUBuffer; readyB?: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLbvhKnn8(encoder: GPUCommandEncoder, args: {
      nPts: number; nQueries?: number; kNn?: number; nodes: GPUBuffer; queries: GPUBuffer;
      knnIdx: GPUBuffer; knnD2: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLbvhRadiusCount(encoder: GPUCommandEncoder, args: {
      nPts: number; nQueries?: number; radius: number; nodes: GPUBuffer; queries: GPUBuffer; countsOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePointInPolygon(encoder: GPUCommandEncoder, args: {
      nPts: number; nVerts: number; pts: GPUBuffer; poly: GPUBuffer; outU32: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeHaversineKm(encoder: GPUCommandEncoder, args: {
      nPts: number; ptsA: GPUBuffer; ptsB: GPUBuffer; outF32: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
};
