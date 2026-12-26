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
  expr: string;
  batchModes: string[];
  freeAModes: string[];
  freeBModes: string[];
  contractModes: string[];
  batch: number;
  M: number;
  N: number;
  K: number;
  permA: number[];
  permB: number[];
  permC: number[];
  permCOut: number[];
  outShape: number[];
  targetAShape: number[];
  targetBShape: number[];
  targetCShape: number[];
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

export interface DestroyableHandle {
  destroy(): void;
}

export type PermuteArgs =
  | { srcShape: number[]; perm: number[]; src: GPUBuffer; dst: GPUBuffer; alpha?: number }
  | { dstShape: number[]; srcPermStrides: number[]; src: GPUBuffer; dst: GPUBuffer; alpha?: number };

export type ActivationArgs = {
  n?: number;
  total?: number;
  act?: number;
  isBackward?: boolean;
  slope?: number;
  alpha?: number;
  x?: GPUBuffer;
  input?: GPUBuffer;
  aux?: GPUBuffer;
  output: GPUBuffer;
};

export type BatchNorm2dArgs =
  | { N: number; C: number; HW: number; input: GPUBuffer; params: GPUBuffer; output: GPUBuffer; eps?: number }
  | {
      N: number; C: number; HW: number; input: GPUBuffer;
      gamma: GPUBuffer; beta: GPUBuffer; mean: GPUBuffer;
      variance?: GPUBuffer; invStd?: GPUBuffer; invVar?: GPUBuffer;
      output: GPUBuffer; eps?: number;
    };

export declare function createWgNum(device: GPUDevice, options?: WgNumOptions): {
  device: GPUDevice;
  getSource(relPath: string): Promise<string>;
  getModule(group: string, name: string): Promise<GPUShaderModule>;
  getPipeline(group: string, name: string, entryPoint?: string): Promise<GPUComputePipeline>;
  detectDf64Capabilities(): Promise<Df64Capabilities>;
  core: {
    encodeStreamCopy(encoder: GPUCommandEncoder, args: {
      countVec4: number; src: GPUBuffer; dst: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeScanLocal(encoder: GPUCommandEncoder, args: {
      nVec4: number; input: GPUBuffer; output: GPUBuffer; blockSums: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeScanAddOffsets(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; blockOffsets: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeExclusiveScan(encoder: GPUCommandEncoder, args: {
      n: number; input: GPUBuffer; output: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeInclusiveScan(encoder: GPUCommandEncoder, args: {
      n: number; input: GPUBuffer; output: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeReducePass1(encoder: GPUCommandEncoder, args: {
      n: number; input: GPUBuffer; partials: GPUBuffer;
      op?: "sum" | "min" | "max" | "prod" | "sumSq" | number;
      numWorkgroups?: number; useFma?: boolean;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeRadixHist(encoder: GPUCommandEncoder, args: {
      n: number; shift: number; numWgs?: number; keysIn: GPUBuffer; hist: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeRadixScatter(encoder: GPUCommandEncoder, args: {
      n: number; shift: number; numWgs?: number;
      keysIn: GPUBuffer; valsIn: GPUBuffer; keysOut: GPUBuffer; valsOut: GPUBuffer; hist: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeRadixSortKV(encoder: GPUCommandEncoder, args: {
      n: number; keysIn: GPUBuffer; valsIn: GPUBuffer; keysTmp: GPUBuffer; valsTmp: GPUBuffer; bits?: number;
    }): Promise<DestroyableHandle>;
    encodeRadixSortF32KV(encoder: GPUCommandEncoder, args: {
      n: number; keysIn: GPUBuffer; valsIn: GPUBuffer; keysTmp?: GPUBuffer; valsTmp?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeRadixSortI32KV(encoder: GPUCommandEncoder, args: {
      n: number; keysIn: GPUBuffer; valsIn: GPUBuffer; keysTmp?: GPUBuffer; valsTmp?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeCompactF32(encoder: GPUCommandEncoder, args: {
      n: number; input: GPUBuffer; flags: GPUBuffer; output: GPUBuffer; scannedOut?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeCompactIndices(encoder: GPUCommandEncoder, args: {
      n: number; flags: GPUBuffer; output: GPUBuffer; scannedOut?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeUniqueU32(encoder: GPUCommandEncoder, args: {
      n: number; sortedKeys: GPUBuffer; uniqueOut: GPUBuffer; flagsOut?: GPUBuffer; scannedOut?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeReduceByKey(encoder: GPUCommandEncoder, args: {
      n: number; sortedKeys: GPUBuffer; values: GPUBuffer; uniqueKeysOut: GPUBuffer; sumsOut: GPUBuffer;
      flagsOut?: GPUBuffer; scannedOut?: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeGatherF32(encoder: GPUCommandEncoder, args: {
      n: number; src: GPUBuffer; indices: GPUBuffer; dst: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeScatterF32(encoder: GPUCommandEncoder, args: {
      n: number; src: GPUBuffer; indices: GPUBuffer; dst: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
  blas: {
    encodeSgemm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      alpha?: number; beta?: number; ldA?: number; ldB?: number; ldC?: number;
      offA?: number; offB?: number; offC?: number;
    }): Promise<GPUBuffer>;
    encodeSgemmNT(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      alpha?: number; beta?: number; ldA?: number; ldB?: number; ldC?: number;
      offA?: number; offB?: number; offC?: number;
    }): Promise<GPUBuffer>;
    encodeDf64Gemm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer; useFma?: boolean;
    }): Promise<GPUBuffer>;
    encodeAxpy(encoder: GPUCommandEncoder, args: {
      n: number; alpha?: number; X: GPUBuffer; Y: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeDotDf64Pass1(encoder: GPUCommandEncoder, args: {
      n: number; X: GPUBuffer; Y: GPUBuffer; partials: GPUBuffer; numWorkgroups?: number; useFma?: boolean;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeGemv(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; x: GPUBuffer; y: GPUBuffer;
      trans?: boolean; alpha?: number; beta?: number; ldA?: number;
    }): Promise<GPUBuffer>;
    encodeGer(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; x: GPUBuffer; y: GPUBuffer; alpha?: number; ldA?: number;
    }): Promise<GPUBuffer>;
    encodeScal(encoder: GPUCommandEncoder, args: {
      n: number; alpha: number; x: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeNrm2Pass1(encoder: GPUCommandEncoder, args: {
      n: number; x: GPUBuffer; partials: GPUBuffer; numWorkgroups?: number; useFma?: boolean;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeAsumPass1(encoder: GPUCommandEncoder, args: {
      n: number; x: GPUBuffer; partials: GPUBuffer; numWorkgroups?: number;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeIamaxPass1(encoder: GPUCommandEncoder, args: {
      n: number; x: GPUBuffer; maxVals: GPUBuffer; maxIdx: GPUBuffer; numWorkgroups?: number;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeSyrkLower(encoder: GPUCommandEncoder, args: {
      N: number; K: number; A: GPUBuffer; C: GPUBuffer;
      alpha?: number; beta?: number; ldA?: number; ldC?: number; offA?: number; offC?: number;
    }): Promise<GPUBuffer>;
    encodeTrsmRltDiag(encoder: GPUCommandEncoder, args: {
      M: number; nb: number; L: GPUBuffer; B: GPUBuffer; XPanel: GPUBuffer;
      ldL: number; ldB: number; offL?: number; offB?: number; alpha?: number;
    }): Promise<GPUBuffer>;
    encodeSwap(encoder: GPUCommandEncoder, args: { n: number; X: GPUBuffer; Y: GPUBuffer }): Promise<GPUBuffer>;
    encodeRot(encoder: GPUCommandEncoder, args: { n: number; X: GPUBuffer; Y: GPUBuffer; c: number; s: number }): Promise<GPUBuffer>;
    encodeIaminPass1(encoder: GPUCommandEncoder, args: {
      n: number; x: GPUBuffer; minVals: GPUBuffer; minIdx: GPUBuffer; numWorkgroups?: number;
    }): Promise<GPUBuffer & { numWorkgroups: number }>;
    encodeSymv(encoder: GPUCommandEncoder, args: {
      N: number; A: GPUBuffer; x: GPUBuffer; y: GPUBuffer; upper?: boolean; alpha?: number; beta?: number; ldA?: number;
    }): Promise<GPUBuffer>;
    encodeTrmv(encoder: GPUCommandEncoder, args: {
      N: number; A: GPUBuffer; x: GPUBuffer; y: GPUBuffer; upper?: boolean; trans?: boolean; unitDiag?: boolean; ldA?: number;
    }): Promise<GPUBuffer>;
    encodeTrsv(encoder: GPUCommandEncoder, args: {
      N: number; A: GPUBuffer; b: GPUBuffer; x: GPUBuffer; upper?: boolean; trans?: boolean; unitDiag?: boolean; ldA?: number;
    }): Promise<DestroyableHandle>;
    encodeTrsm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; B: GPUBuffer; C?: GPUBuffer;
      side?: "left" | "right" | "L" | "R"; upper?: boolean; trans?: boolean; unitDiag?: boolean;
      alpha?: number; ldA?: number; ldB?: number; ldC?: number;
    }): Promise<DestroyableHandle>;
    encodeSymm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      side?: "left" | "right" | "L" | "R"; upper?: boolean; alpha?: number; beta?: number;
      ldA?: number; ldB?: number; ldC?: number;
    }): Promise<GPUBuffer>;
    encodeTrmm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      side?: "left" | "right" | "L" | "R"; upper?: boolean; trans?: boolean; unitDiag?: boolean;
      alpha?: number; ldA?: number; ldB?: number; ldC?: number;
    }): Promise<GPUBuffer>;
    encodeCgemm(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      transA?: boolean; transB?: boolean; conjA?: boolean; conjB?: boolean;
      alphaRe?: number; alphaIm?: number; betaRe?: number; betaIm?: number;
      ldA?: number; ldB?: number; ldC?: number;
    }): Promise<GPUBuffer>;
    encodeQ4Linear(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; X: GPUBuffer; qweight: GPUBuffer; scales: GPUBuffer; Y: GPUBuffer;
      addResidual?: boolean; outStride?: number; outColOff?: number; xRowOff?: number;
    }): Promise<GPUBuffer>;
    encodeQ4Embed(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; tokenIds: GPUBuffer; qweight: GPUBuffer; scales: GPUBuffer; Y: GPUBuffer;
      rowOffset?: number;
    }): Promise<GPUBuffer>;
    encodeQ4GateUpSwiGLU(encoder: GPUCommandEncoder, args: {
      M: number; N: number; K: number; X: GPUBuffer;
      gateQweight: GPUBuffer; gateScales: GPUBuffer; upQweight: GPUBuffer; upScales: GPUBuffer; Y: GPUBuffer;
      outStride?: number; outColOff?: number; xRowOff?: number;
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
      A: GPUBuffer; U: GPUBuffer; S: GPUBuffer; V: GPUBuffer; sweeps?: number; nActive?: number;
    }): Promise<GPUBuffer>;
    encodePotrfDiag64(encoder: GPUCommandEncoder, args: {
      nb: number; ldA: number; offA?: number; stepJ?: number; A: GPUBuffer; LDiag: GPUBuffer; info: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeGetrfPanel64(encoder: GPUCommandEncoder, args: {
      N: number; j?: number; nb: number; ldA?: number;
      A: GPUBuffer; ipiv: GPUBuffer; LDiag: GPUBuffer; LPanel: GPUBuffer; info: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeLaswpRows(encoder: GPUCommandEncoder, args: {
      N: number; ldA?: number; j?: number; nb: number; ipiv: GPUBuffer; A: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeStrsmLlnUnit64(encoder: GPUCommandEncoder, args: {
      nb: number; rem: number; ldA: number; offA?: number; LDiag: GPUBuffer; A: GPUBuffer; UPanel: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeGeqrfPanel32(encoder: GPUCommandEncoder, args: {
      M: number; j?: number; nb?: number; ldA: number;
      A: GPUBuffer; VPanel: GPUBuffer; TMat: GPUBuffer; tauOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeQrApplyTw(encoder: GPUCommandEncoder, args: {
      rows: number; rem: number; ldA: number; offA?: number;
      VPanel: GPUBuffer; TMat: GPUBuffer; A: GPUBuffer; WPanel: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTsOrthQr32(encoder: GPUCommandEncoder, args: {
      M: number; P?: number; Q: GPUBuffer; R: GPUBuffer; completeBasis?: boolean;
    }): Promise<GPUBuffer>;
    encodeTsGemmNN32(encoder: GPUCommandEncoder, args: {
      M: number; K: number; A: GPUBuffer; Q: GPUBuffer; Y: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTsGemmTN32(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; Q: GPUBuffer; Z: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTsGram32(encoder: GPUCommandEncoder, args: {
      M: number; Q: GPUBuffer; Y: GPUBuffer; B: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTsLift32(encoder: GPUCommandEncoder, args: {
      M: number; Q: GPUBuffer; W: GPUBuffer; out: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTsTranspose32(encoder: GPUCommandEncoder, args: {
      input: GPUBuffer; output: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeLdlt32(encoder: GPUCommandEncoder, args: {
      n: number; A: GPUBuffer; L: GPUBuffer; D: GPUBuffer; piv: GPUBuffer; ldA?: number;
    }): Promise<GPUBuffer>;
    encodeLdltSolve32(encoder: GPUCommandEncoder, args: {
      n: number; nrhs?: number; L: GPUBuffer; D: GPUBuffer; piv: GPUBuffer;
      B: GPUBuffer; X: GPUBuffer; ldB?: number; ldX?: number;
    }): Promise<GPUBuffer>;
    encodeRefineResidualDf64(encoder: GPUCommandEncoder, args: {
      M: number; N: number; nrhs?: number; A: GPUBuffer; X: GPUBuffer; B: GPUBuffer; R: GPUBuffer;
      ldA?: number; ldX?: number; ldB?: number; useFma?: boolean;
    }): Promise<GPUBuffer>;
    encodeBlockedPotrf(encoder: GPUCommandEncoder, args: {
      N: number; A: GPUBuffer; info: GPUBuffer; ldA?: number;
    }): Promise<DestroyableHandle>;
    encodeBlockedGetrf(encoder: GPUCommandEncoder, args: {
      N: number; A: GPUBuffer; ipiv: GPUBuffer; info: GPUBuffer; ldA?: number;
    }): Promise<DestroyableHandle>;
    encodeBlockedGeqrf(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; tauOut: GPUBuffer; ldA?: number;
    }): Promise<DestroyableHandle>;
    solveCholesky(args: {
      N: number; A: GPUBuffer; B: GPUBuffer; X: GPUBuffer; nrhs?: number; refineIters?: number; useFma?: boolean;
    }): Promise<{ info: number }>;
    solveLu(args: {
      N: number; A: GPUBuffer; B: GPUBuffer; X: GPUBuffer; nrhs?: number; refineIters?: number; useFma?: boolean;
    }): Promise<{ info: number }>;
    encodeSvdRectThin(encoder: GPUCommandEncoder, args: {
      M: number; N: number; A: GPUBuffer; U: GPUBuffer; S: GPUBuffer; V: GPUBuffer; sweeps?: number;
    }): Promise<DestroyableHandle>;
    solveSyevTopK(args: {
      N: number; A: GPUBuffer; V: GPUBuffer; W: GPUBuffer; k?: number; powerIters?: number; sweeps?: number; seed?: number | bigint;
    }): Promise<void>;
    solveSvdLowRank(args: {
      M: number; N: number; A: GPUBuffer; U: GPUBuffer; S: GPUBuffer; V: GPUBuffer;
      rank?: number; powerIters?: number; sweeps?: number; seed?: number | bigint;
    }): Promise<void>;
  };
  sparse: {
    csrToSell32: typeof csrToSell32;
    analyzeLevelSets: typeof analyzeLevelSets;
    encodeSpmvCsr(encoder: GPUCommandEncoder, args: {
      rows: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      x: GPUBuffer; y: GPUBuffer; alpha?: number; beta?: number; mode?: "scalar" | "vec8";
    }): Promise<GPUBuffer>;
    encodeSpmvSell(encoder: GPUCommandEncoder, args: {
      rows: number; numSlices: number; sliceOff: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      x: GPUBuffer; y: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeSpmvBsr3x3(encoder: GPUCommandEncoder, args: {
      blockRows: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      x: GPUBuffer; y: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeSpmmCsr(encoder: GPUCommandEncoder, args: {
      rows: number; N: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      B: GPUBuffer; C: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeSddmmCsr(encoder: GPUCommandEncoder, args: {
      rows: number; K: number; rowPtr: GPUBuffer; colIdx: GPUBuffer;
      A: GPUBuffer; B: GPUBuffer; CVals: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeGtsvBatched64(encoder: GPUCommandEncoder, args: {
      m: number; batch: number; dl: GPUBuffer; d: GPUBuffer; du: GPUBuffer; rhs: GPUBuffer; x: GPUBuffer; info?: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeCsrColorStep(encoder: GPUCommandEncoder, args: {
      rows: number; roundColor: number; seed?: number;
      rowPtr: GPUBuffer; colIdx: GPUBuffer; colorIn: GPUBuffer; colorOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeSpsvLevelStep(encoder: GPUCommandEncoder, args: {
      levelStart: number; levelCount: number; levelRows: GPUBuffer;
      rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer; rhs: GPUBuffer; x: GPUBuffer; upper?: boolean;
    }): Promise<GPUBuffer>;
    encodeIc0LevelStep(encoder: GPUCommandEncoder, args: {
      levelStart: number; levelCount: number; levelRows: GPUBuffer;
      rowPtr: GPUBuffer; colIdx: GPUBuffer; AVals: GPUBuffer; LVals: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeTransposeLToU(encoder: GPUCommandEncoder, args: {
      nnz: number; l2uMap: GPUBuffer; LIn: GPUBuffer; UOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    solvePcgJacobi(args: {
      rows: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      b: GPUBuffer; invDiag: GPUBuffer; x: GPUBuffer;
      maxIters?: number; refreshEvery?: number; useFma?: boolean;
    }): Promise<{ iterations: number; trueRelRes: number; recursiveRelRes: number; bNorm: number }>;
    encodeIlu0LevelStep(encoder: GPUCommandEncoder, args: {
      levelStart: number; levelCount: number; levelRows: GPUBuffer;
      rowPtr: GPUBuffer; colIdx: GPUBuffer; diagPos: GPUBuffer; AVals: GPUBuffer; LUVals: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeSpsmLevelStep(encoder: GPUCommandEncoder, args: {
      levelStart: number; levelCount: number; nrhs: number; levelRows: GPUBuffer;
      rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer; B: GPUBuffer; X: GPUBuffer;
      upper?: boolean; unitDiag?: boolean;
    }): Promise<GPUBuffer>;
    encodeCooToCsrPtr(encoder: GPUCommandEncoder, args: {
      rows: number; nnz: number; sortedCooRows: GPUBuffer; rowPtrOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    /** CSR x CSR SpGEMM: fast register path for <= 64 cols/row with automatic unlimited GPU ESC fallback for wider rows. */
    spgemmCsr(args: {
      rowsA: number; rowPtrA: GPUBuffer; colIdxA: GPUBuffer; valsA: GPUBuffer;
      rowPtrB: GPUBuffer; colIdxB: GPUBuffer; valsB: GPUBuffer;
    }): Promise<{ rowPtrC: GPUBuffer; colIdxC: GPUBuffer; valsC: GPUBuffer; nnzC: number }>;
    solveBiCGSTAB(args: {
      rows: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      b: GPUBuffer; x: GPUBuffer; maxIters?: number; useFma?: boolean;
    }): Promise<{ iterations: number; trueRelRes: number; recursiveRelRes: number; bNorm: number }>;
    solvePcgIc0(args: {
      rows: number; rowPtr: GPUBuffer; colIdx: GPUBuffer; vals: GPUBuffer;
      lowerRowPtr: GPUBuffer; lowerColIdx: GPUBuffer; lowerVals: GPUBuffer;
      upperRowPtr: GPUBuffer; upperColIdx: GPUBuffer; l2uMap: GPUBuffer;
      lowerSchedule: LevelSetAnalysis; upperSchedule: LevelSetAnalysis;
      b: GPUBuffer; x: GPUBuffer; maxIters?: number; refreshEvery?: number; useFma?: boolean;
    }): Promise<{ iterations: number; trueRelRes: number; recursiveRelRes: number; bNorm: number }>;
  };
  fft: {
    buildDf64FftTwiddles: typeof buildDf64FftTwiddles;
    encodeFft1dC2C(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; output: GPUBuffer; inverse?: boolean; scale?: number;
    }): Promise<GPUBuffer>;
    encodeFft1d64Multi(encoder: GPUCommandEncoder, args: {
      batch: number; input: GPUBuffer; output: GPUBuffer; inverse?: boolean; scale?: number;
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
    encodeFft2dC2C(encoder: GPUCommandEncoder, args: {
      H: number; W: number; batch?: number; input: GPUBuffer; scratch: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number;
    }): Promise<DestroyableHandle>;
    encodeFft1dDf64(encoder: GPUCommandEncoder, args: {
      n: number; batch: number; input: GPUBuffer; twiddles: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number; useFma?: boolean;
    }): Promise<GPUBuffer>;
    encodeFft1dFourStep(encoder: GPUCommandEncoder, args: {
      n: number; batch?: number; input: GPUBuffer; scratch?: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number;
    }): Promise<DestroyableHandle>;
    encodeFft1dArbitrary(encoder: GPUCommandEncoder, args: {
      n: number; batch?: number; input: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number;
    }): Promise<DestroyableHandle>;
    encodeFft2dR2C(encoder: GPUCommandEncoder, args: {
      H: number; W: number; batch?: number; input: GPUBuffer; scratch?: GPUBuffer; output: GPUBuffer; scale?: number;
    }): Promise<DestroyableHandle>;
    encodeFft2dC2R(encoder: GPUCommandEncoder, args: {
      H: number; W: number; batch?: number; input: GPUBuffer; scratch?: GPUBuffer; output: GPUBuffer; scale?: number;
    }): Promise<DestroyableHandle>;
    encodeFft3dC2C(encoder: GPUCommandEncoder, args: {
      D: number; H: number; W: number; batch?: number; input: GPUBuffer; scratch?: GPUBuffer; output: GPUBuffer;
      inverse?: boolean; scale?: number;
    }): Promise<DestroyableHandle>;
    createPlan(config: {
      type: "1d" | "r2c" | "c2r" | "2d" | "2d_r2c" | "2d_c2r" | "3d";
      n?: number; H?: number; W?: number; D?: number; batch?: number; inverse?: boolean; scale?: number;
    }): Promise<{
      config: Record<string, unknown>;
      scratch: GPUBuffer | null;
      encode(encoder: GPUCommandEncoder, args: { input: GPUBuffer; output: GPUBuffer }): Promise<DestroyableHandle>;
      destroy(): void;
    }>;
  };
  rand: {
    buildSobol32DirectionTable: typeof buildSobol32DirectionTable;
    encodePhiloxU32(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mode?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxUniform(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxUniformDf64(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxNormal(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mean?: number; stddev?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxLogNormal(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; mean?: number; stddev?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxPoisson(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; lambda: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxExp(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number; lambda?: number; rate?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxGamma(encoder: GPUCommandEncoder, args: {
      nVec4: number; output: GPUBuffer; seed?: number | bigint; offset?: number;
      shape?: number; alpha?: number; scale?: number; rate?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodeSobol32(encoder: GPUCommandEncoder, args: {
      nPoints: number; dims: number; dirTable: GPUBuffer; output: GPUBuffer;
      offset?: number; scramble?: boolean; scrambleSeed?: number; normal?: boolean;
    }): Promise<GPUBuffer>;
    encodePhiloxBernoulli(encoder: GPUCommandEncoder, args: {
      n: number; p?: number; output: GPUBuffer; seed?: number | bigint; offset?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxBinomial(encoder: GPUCommandEncoder, args: {
      n: number; trials: number; p?: number; output: GPUBuffer; seed?: number | bigint; offset?: number; subseq?: number;
    }): Promise<GPUBuffer>;
    encodePhiloxCategorical(encoder: GPUCommandEncoder, args: {
      n: number; numClasses: number; cdf: GPUBuffer; output: GPUBuffer; seed?: number | bigint; offset?: number; subseq?: number;
    }): Promise<GPUBuffer>;
  };
  tensor: {
    parseEinsumPlan: typeof parseEinsumPlan;
    encodePermute(encoder: GPUCommandEncoder, args: PermuteArgs): Promise<GPUBuffer>;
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
    encodeReduceStrided(encoder: GPUCommandEncoder, args: {
      outShape: number[]; outInStride: number[]; redShape: number[]; redInStride: number[];
      src: GPUBuffer; dst: GPUBuffer; dstDf64: GPUBuffer;
      op?: number; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeBatchedSgemm(encoder: GPUCommandEncoder, args: {
      batch: number; M: number; N: number; K: number; A: GPUBuffer; B: GPUBuffer; C: GPUBuffer;
      strideA?: number; strideB?: number; strideC?: number;
      transA?: boolean; transB?: boolean; alpha?: number; beta?: number;
    }): Promise<GPUBuffer>;
    encodeEinsum(encoder: GPUCommandEncoder, args: {
      expr: string; shapeA: number[]; shapeB: number[];
      A: GPUBuffer; B: GPUBuffer; C: GPUBuffer; alpha?: number; beta?: number;
    }): Promise<DestroyableHandle & { plan: EinsumPlan }>;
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
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; beta?: GPUBuffer; output: GPUBuffer;
      eps?: number; rmsOnly?: boolean;
    }): Promise<GPUBuffer>;
    encodeRmsNorm(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; output: GPUBuffer; eps?: number;
    }): Promise<GPUBuffer>;
    encodeBatchNorm2d(encoder: GPUCommandEncoder, args: BatchNorm2dArgs): Promise<GPUBuffer>;
    encodePool2d(encoder: GPUCommandEncoder, args: {
      N: number; C: number; Hin: number; Win: number;
      Kh?: number; Kw?: number; strideH?: number; strideW?: number; padH?: number; padW?: number;
      mode?: number; input: GPUBuffer; output: GPUBuffer; argmax: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeActivation(encoder: GPUCommandEncoder, args: ActivationArgs): Promise<GPUBuffer>;
    encodeSwiGLU(encoder: GPUCommandEncoder, args: {
      total?: number; n?: number; gate: GPUBuffer; up: GPUBuffer; output: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeFlashAttention(encoder: GPUCommandEncoder, args: {
      batchHeads: number;
      seqQ: number;
      seqK?: number;
      kvStride?: number;
      headDim?: 32 | 64 | 128;
      causal?: boolean;
      causalAlign?: "upper-left" | "lower-right";
      scale?: number;
      numQHeads?: number;
      numKvHeads?: number;
      gqaRatio?: number;
      Q: GPUBuffer;
      K: GPUBuffer;
      V: GPUBuffer;
      O: GPUBuffer;
      lse?: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeConv2d(encoder: GPUCommandEncoder, args: {
      N: number; Cin: number; Hin: number; Win: number; Cout: number;
      Kh?: number; Kw?: number; strideH?: number; strideW?: number;
      padH?: number; padW?: number; dilH?: number; dilW?: number; act?: number;
      input: GPUBuffer; weight: GPUBuffer; bias?: GPUBuffer; output: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeLayerNormBackward(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; dY: GPUBuffer;
      dX: GPUBuffer; dGamma: GPUBuffer; dBeta?: GPUBuffer; eps?: number; rmsOnly?: boolean;
    }): Promise<DestroyableHandle>;
    encodeRmsNormBackward(encoder: GPUCommandEncoder, args: {
      rows: number; cols: number; input: GPUBuffer; gamma: GPUBuffer; dY: GPUBuffer;
      dX: GPUBuffer; dGamma: GPUBuffer; eps?: number;
    }): Promise<DestroyableHandle>;
    encodeSwiGLUBackward(encoder: GPUCommandEncoder, args: {
      n: number; gate: GPUBuffer; up: GPUBuffer; dY: GPUBuffer; dGate: GPUBuffer; dUp: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePool2dBackward(encoder: GPUCommandEncoder, args: {
      N: number; C: number; Hin: number; Win: number;
      Kh?: number; Kw?: number; strideH?: number; strideW?: number; padH?: number; padW?: number;
      mode?: number; dY: GPUBuffer; argmax?: GPUBuffer; dX: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeBatchNorm2dBackward(encoder: GPUCommandEncoder, args: {
      N: number; C: number; HW: number; input: GPUBuffer; dY: GPUBuffer;
      gamma: GPUBuffer; mean: GPUBuffer; variance: GPUBuffer;
      dX: GPUBuffer; dGamma: GPUBuffer; dBeta: GPUBuffer; eps?: number;
    }): Promise<GPUBuffer>;
    encodeDropout(encoder: GPUCommandEncoder, args: {
      n: number; pDrop?: number; input: GPUBuffer; output: GPUBuffer; seed?: number | bigint; offset?: number;
    }): Promise<GPUBuffer>;
    encodeFlashAttentionBackward(encoder: GPUCommandEncoder, args: {
      batchHeads: number; seqQ: number; seqK?: number; headDim?: 32 | 64 | 128;
      causal?: boolean; causalAlign?: "upper-left" | "lower-right"; scale?: number;
      numQHeads?: number; numKvHeads?: number; gqaRatio?: number;
      Q: GPUBuffer; K: GPUBuffer; V: GPUBuffer; O: GPUBuffer; dO: GPUBuffer; lse: GPUBuffer;
      dQ: GPUBuffer; dK: GPUBuffer; dV: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeRopeKv(encoder: GPUCommandEncoder, args: {
      seqLen: number; posOffset?: number; maxSeq: number;
      numQHeads: number; numKvHeads: number; headDim: number; ropeTheta?: number;
      qIn: GPUBuffer; kIn: GPUBuffer; vIn: GPUBuffer;
      qOut: GPUBuffer; kCache: GPUBuffer; vCache: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeHeadMerge(encoder: GPUCommandEncoder, args: {
      seqLen: number; numQHeads: number; headDim: number; input: GPUBuffer; output: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeApplyRepPenalty(encoder: GPUCommandEncoder, args: {
      nSeen: number; vocabSize: number; penalty?: number; seenIds: GPUBuffer; logits: GPUBuffer;
    }): Promise<DestroyableHandle>;
    encodeLogitArgmax(encoder: GPUCommandEncoder, args: {
      vocabSize: number; numBuckets?: number; logits: GPUBuffer; outPairs: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeQkNormRopeKv(encoder: GPUCommandEncoder, args: {
      seqLen: number; posOffset?: number; maxSeq: number;
      numQHeads: number; numKvHeads: number; headDim: number; ropeTheta?: number; rmsEps?: number;
      qIn: GPUBuffer; kIn: GPUBuffer; vIn: GPUBuffer; qGamma: GPUBuffer; kGamma: GPUBuffer;
      qOut: GPUBuffer; kCache: GPUBuffer; vCache: GPUBuffer;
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
      nVerts: number; alpha?: number; danglingMass?: number; rowPtr: GPUBuffer; colInd: GPUBuffer; edgeW: GPUBuffer;
      rankIn: GPUBuffer; rankOut: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePageRankSell32Step(encoder: GPUCommandEncoder, args: {
      nVerts: number; alpha?: number; danglingMass?: number; sliceOff: GPUBuffer; sellCol: GPUBuffer; sellVal: GPUBuffer;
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
    encodeCsrTranspose(encoder: GPUCommandEncoder, args: {
      nRows: number; nCols?: number; nnz: number; rowPtr: GPUBuffer; colInd: GPUBuffer; vals?: GPUBuffer;
      tRowPtr: GPUBuffer; tColInd: GPUBuffer; tVals: GPUBuffer; normalizeByOutDeg?: boolean;
    }): Promise<DestroyableHandle>;
    encodeLpaStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; rowPtr: GPUBuffer; colInd: GPUBuffer; labelsIn: GPUBuffer; labelsOut: GPUBuffer; changed: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeKcoreStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; k: number; rowPtr: GPUBuffer; colInd: GPUBuffer; activeIn: GPUBuffer; activeOut: GPUBuffer; changed: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeKatzStep(encoder: GPUCommandEncoder, args: {
      nVerts: number; alpha?: number; beta?: number; rowPtr: GPUBuffer; colInd: GPUBuffer;
      edgeW?: GPUBuffer; cIn: GPUBuffer; cOut: GPUBuffer; weighted?: boolean;
    }): Promise<GPUBuffer>;
    runBfs(args: {
      nVerts: number; source?: number; rowPtr: GPUBuffer; colInd: GPUBuffer;
      dist: GPUBuffer; parent: GPUBuffer; maxLevels?: number;
    }): Promise<{ levels: number }>;
    runSssp(args: {
      nVerts: number; source?: number; rowPtr: GPUBuffer; colInd: GPUBuffer; edgeW: GPUBuffer;
      dist: GPUBuffer; maxIters?: number;
    }): Promise<{ iterations: number }>;
    runPageRank(args: {
      nVerts: number; inRowPtr: GPUBuffer; inColInd: GPUBuffer; inWeights: GPUBuffer;
      outRowPtr?: GPUBuffer; rankOut: GPUBuffer; alpha?: number; maxIters?: number;
    }): Promise<{ iterations: number }>;
    runConnectedComponents(args: {
      nVerts: number; rowPtr: GPUBuffer; colInd: GPUBuffer; parent: GPUBuffer; maxIters?: number;
    }): Promise<{ iterations: number }>;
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
    }): Promise<DestroyableHandle>;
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
    buildLbvh(encoder: GPUCommandEncoder, args: {
      nPts: number; ptsIn: GPUBuffer; bboxMin?: [number, number, number]; bboxMax?: [number, number, number];
      keysOut?: GPUBuffer; valsOut?: GPUBuffer; ptsSorted?: GPUBuffer; nodes: GPUBuffer; waves?: number;
    }): Promise<DestroyableHandle>;
    encodeLbvhRadiusFill(encoder: GPUCommandEncoder, args: {
      nPts: number; nQueries?: number; radius: number; nodes: GPUBuffer; queries: GPUBuffer;
      offsets: GPUBuffer; maxOut: number; nbrIdx: GPUBuffer; nbrD2: GPUBuffer;
    }): Promise<GPUBuffer>;
    queryRadiusLists(args: {
      nPts: number; nQueries?: number; radius: number; nodes: GPUBuffer; queries: GPUBuffer;
    }): Promise<{ offsets: GPUBuffer; nbrIdx: GPUBuffer; nbrD2: GPUBuffer; totalEdges: number }>;
    encodeLbvhKnn32(encoder: GPUCommandEncoder, args: {
      nPts: number; nQueries?: number; kNn?: number; nodes: GPUBuffer; queries: GPUBuffer;
      knnIdx: GPUBuffer; knnD2: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeKnnNd(encoder: GPUCommandEncoder, args: {
      nPts: number; nQueries?: number; dim: number; kNn?: number;
      refPts: GPUBuffer; queryPts: GPUBuffer; knnIdx: GPUBuffer; knnD2: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodePointInMultiPolygon(encoder: GPUCommandEncoder, args: {
      nPts: number; nPolys: number; pts: GPUBuffer; verts: GPUBuffer;
      polyRingOff: GPUBuffer; ringVertOff: GPUBuffer; outU32: GPUBuffer;
    }): Promise<GPUBuffer>;
    encodeWgs84VincentyKm(encoder: GPUCommandEncoder, args: {
      nPts: number; ptsA: GPUBuffer; ptsB: GPUBuffer; outF32: GPUBuffer;
    }): Promise<GPUBuffer>;
  };
};
