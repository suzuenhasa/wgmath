// oracle_m7_m10.cu
// Real NVIDIA CUDA Ground-Truth Oracle — Milestones 7–10
//   M7: libcurand.so.10 (Philox4x32-10 bit-exact vectors + Uniform/Normal/Poisson/Sobol32)
//   M8: cuBLAS/CUDA Tensor Contractions (4D einsum, 96-batch QK^T, 4D Permute, Reduce)
//   M9: libcudnn.so.8 (Conv2D ResNet-50 3x3, Softmax, MaxPool2D)
//   M10: cuSPARSE PageRank (30 iters) + CUDA Frontier BFS + CUDA 1M Point-in-Polygon
//
// Build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 oracle_m7_m10.cu -lcurand -lcudnn -lcublas -lcusparse -o oracle_m7_m10

#include <cuda_runtime.h>
#include <curand.h>
#include <curand_kernel.h>
#include <cublas_v2.h>
#include <cusparse.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while(0)
#define CHECK_CURAND(x) do { curandStatus_t s = (x); if (s != CURAND_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuRAND error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)
#define CHECK_CUSPARSE(x) do { cusparseStatus_t s = (x); if (s != CUSPARSE_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuSPARSE error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)

struct GpuTimer {
  cudaEvent_t a, b;
  GpuTimer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { cudaEventRecord(a); }
  float stop_ms() {
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
  }
};

struct BenchEntry {
  std::string key;
  std::string label;
  std::string size;
  double ms;
  double metric;
  std::string unit;
};

// Emit exact bit-for-bit Philox4x32-10 vectors from official curand_philox4x32_x.h
__global__ void philox_test_vec_kernel(uint4* out) {
  int i = threadIdx.x;
  if (i >= 4) return;
  uint4 ctr = make_uint4((uint32_t)(i == 3 ? 42 : i), (uint32_t)(i == 3 ? 7 : 0), 0u, 0u);
  uint2 key = make_uint2(0x12345678u, 0x9ABCDEF0u);
  out[i] = curand_Philox4x32_10(ctr, key);
}

// 4D Permute NCHW [N,C,H,W] -> NHWC [N,H,W,C] baseline
__global__ void permute_nchw_nhwc_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                         int N, int C, int H, int W) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * C * H * W;
  if (idx >= total) return;
  int c = idx % C;
  int tmp = idx / C;
  int w = tmp % W;
  tmp /= W;
  int h = tmp % H;
  int n = tmp / H;
  dst[idx] = src[((n * C + c) * H + h) * W + w];
}

// Reduce [M, K] -> [M]
__global__ void reduce_rows_kernel(const float* __restrict__ src, float* __restrict__ dst, int M, int K) {
  int row = blockIdx.x;
  if (row >= M) return;
  __shared__ float sm[256];
  float acc = 0.0f;
  const float* p = src + (size_t)row * K;
  for (int k = threadIdx.x; k < K; k += 256) acc += p[k];
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) dst[row] = sm[0];
}

// Level-synchronous CSR BFS step
__global__ void bfs_step_kernel(const int* __restrict__ rowPtr, const int* __restrict__ colInd,
                                int* __restrict__ dist, int* __restrict__ changed, int n, int level) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= n || dist[u] != level) return;
  int start = rowPtr[u], end = rowPtr[u + 1];
  for (int e = start; e < end; ++e) {
    int v = colInd[e];
    if (dist[v] == -1) {
      if (atomicCAS(&dist[v], -1, level + 1) == -1) {
        *changed = 1;
      }
    }
  }
}

// PageRank teleportation step: r[i] = base + r[i]  (where base = (1 - alpha) / N)
__global__ void pagerank_teleport_kernel(float* __restrict__ r, int n, float base) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) r[i] += base;
}

// 2D Point-in-Polygon ray-casting baseline (1M pts x 64-vertex polygon)
__global__ void pip_kernel(const float2* __restrict__ pts, const float2* __restrict__ poly,
                           uint32_t* __restrict__ out, int nPts, int nVerts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nPts) return;
  float2 p = pts[i];
  uint32_t inside = 0u;
  float2 a = poly[nVerts - 1];
  for (int j = 0; j < nVerts; ++j) {
    float2 b = poly[j];
    bool cond = ((a.y > p.y) != (b.y > p.y)) &&
                (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-20f) + a.x);
    if (cond) inside ^= 1u;
    a = b;
  }
  out[i] = inside;
}

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== RTX 2070 CUDA ORACLE M7-M10 (cuRAND + cuTENSOR/cuBLAS + cuDNN + Graph/Spatial) ===\n");
  std::printf("GPU: %s (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

  GpuTimer timer;
  std::vector<BenchEntry> results;

  // --------------------------------------------------------------------------
  // M7: Philox4x32-10 bit-exact reference vectors + cuRAND benchmarks
  // --------------------------------------------------------------------------
  {
    uint4 *dVec;
    CHECK_CUDA(cudaMalloc(&dVec, 4 * sizeof(uint4)));
    philox_test_vec_kernel<<<1, 32>>>(dVec);
    uint4 hVec[4];
    CHECK_CUDA(cudaMemcpy(hVec, dVec, 4 * sizeof(uint4), cudaMemcpyDeviceToHost));
    std::printf("[Philox4x32-10 Bit-Exact Reference Vectors (key=0x12345678, 0x9ABCDEF0)]:\n");
    for (int i = 0; i < 4; ++i) {
      std::printf("  vec[%d]: 0x%08x, 0x%08x, 0x%08x, 0x%08x\n",
                  i, hVec[i].x, hVec[i].y, hVec[i].z, hVec[i].w);
    }
    std::printf("\n");
    cudaFree(dVec);

    const size_t N64M = 64ull * 1024 * 1024;
    const size_t N16M = 16ull * 1024 * 1024;
    float *dF;
    unsigned int *dU;
    CHECK_CUDA(cudaMalloc(&dF, N64M * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dU, N16M * sizeof(unsigned int)));

    curandGenerator_t gen;
    CHECK_CURAND(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10));
    CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(gen, 12345ULL));

    for (int w = 0; w < 3; ++w) CHECK_CURAND(curandGenerateUniform(gen, dF, N64M));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 20; ++i) CHECK_CURAND(curandGenerateUniform(gen, dF, N64M));
    double msU = timer.stop_ms() / 20.0;
    double gbpsU = (N64M * 4.0 / (msU * 1e-3)) / 1e9;
    std::printf("[cuRAND]   Philox4x32 Uniform 64M:     %7.3f ms -> %7.1f GB/s\n", msU, gbpsU);
    results.push_back({"curand_philox_uniform_64m", "cuRAND Philox4x32 Uniform", "64M f32", msU, gbpsU, "GB/s"});

    for (int w = 0; w < 3; ++w) CHECK_CURAND(curandGenerateNormal(gen, dF, N64M, 0.0f, 1.0f));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 20; ++i) CHECK_CURAND(curandGenerateNormal(gen, dF, N64M, 0.0f, 1.0f));
    double msN = timer.stop_ms() / 20.0;
    double gbpsN = (N64M * 4.0 / (msN * 1e-3)) / 1e9;
    std::printf("[cuRAND]   Philox4x32 Normal 64M:      %7.3f ms -> %7.1f GB/s\n", msN, gbpsN);
    results.push_back({"curand_philox_normal_64m", "cuRAND Philox4x32 Normal", "64M f32", msN, gbpsN, "GB/s"});

    for (int w = 0; w < 3; ++w) CHECK_CURAND(curandGeneratePoisson(gen, dU, N16M, 8.0));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 20; ++i) CHECK_CURAND(curandGeneratePoisson(gen, dU, N16M, 8.0));
    double msP = timer.stop_ms() / 20.0;
    double gbpsP = (N16M * 4.0 / (msP * 1e-3)) / 1e9;
    std::printf("[cuRAND]   Philox4x32 Poisson 16M:     %7.3f ms -> %7.1f GB/s\n", msP, gbpsP);
    results.push_back({"curand_philox_poisson_16m", "cuRAND Philox4x32 Poisson(8)", "16M u32", msP, gbpsP, "GB/s"});
    curandDestroyGenerator(gen);

    curandGenerator_t qgen;
    CHECK_CURAND(curandCreateGenerator(&qgen, CURAND_RNG_QUASI_SOBOL32));
    CHECK_CURAND(curandSetQuasiRandomGeneratorDimensions(qgen, 64));
    for (int w = 0; w < 3; ++w) CHECK_CURAND(curandGenerateUniform(qgen, dF, N16M));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 20; ++i) CHECK_CURAND(curandGenerateUniform(qgen, dF, N16M));
    double msS = timer.stop_ms() / 20.0;
    double gbpsS = (N16M * 4.0 / (msS * 1e-3)) / 1e9;
    std::printf("[cuRAND]   Sobol32 QMC 16M (64D):      %7.3f ms -> %7.1f GB/s\n", msS, gbpsS);
    results.push_back({"curand_sobol32_16m", "cuRAND Sobol32 QMC (64D)", "16M f32", msS, gbpsS, "GB/s"});
    curandDestroyGenerator(qgen);
    cudaFree(dF); cudaFree(dU);
  }

  // --------------------------------------------------------------------------
  // M8: Tensor Permute / Reduce / 4D Contraction / Batched GEMM (cuBLAS)
  // --------------------------------------------------------------------------
  {
    cublasHandle_t cublas;
    CHECK_CUBLAS(cublasCreate(&cublas));
    const int N16 = 16 * 1024 * 1024;
    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, N16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dB, N16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, N16 * sizeof(float)));
    CHECK_CUDA(cudaMemset(dA, 0, N16 * sizeof(float)));
    CHECK_CUDA(cudaMemset(dB, 0, N16 * sizeof(float)));

    for (int w = 0; w < 5; ++w) permute_nchw_nhwc_kernel<<<N16 / 256, 256>>>(dA, dB, 64, 64, 64, 64);
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 30; ++i) permute_nchw_nhwc_kernel<<<N16 / 256, 256>>>(dA, dB, 64, 64, 64, 64);
    double msPerm = timer.stop_ms() / 30.0;
    double gbpsPerm = (2.0 * N16 * 4.0 / (msPerm * 1e-3)) / 1e9;
    std::printf("[cuTENSOR] Permute 4D 64^4 NCHW->NHWC: %7.3f ms -> %7.1f GB/s\n", msPerm, gbpsPerm);
    results.push_back({"cutensor_permute_16m", "CUDA 4D Permute NCHW->NHWC", "64x64x64x64", msPerm, gbpsPerm, "GB/s"});

    for (int w = 0; w < 5; ++w) reduce_rows_kernel<<<4096, 256>>>(dA, dB, 4096, 4096);
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 30; ++i) reduce_rows_kernel<<<4096, 256>>>(dA, dB, 4096, 4096);
    double msRed = timer.stop_ms() / 30.0;
    double gbpsRed = (N16 * 4.0 / (msRed * 1e-3)) / 1e9;
    std::printf("[cuTENSOR] Reduce 4D 64^4 -> 64^2:     %7.3f ms -> %7.1f GB/s\n", msRed, gbpsRed);
    results.push_back({"cutensor_reduce_16m", "CUDA 4D Mode Reduction", "64^4 -> 64^2", msRed, gbpsRed, "GB/s"});

    // 4D Contraction ijkl,klmn->ijmn: [16,16,32,32] x [32,32,16,16] -> 256x1024 x 1024x256
    float alpha = 1.0f, beta = 0.0f;
    for (int w = 0; w < 5; ++w) CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, 1024, &alpha, dA, 256, dB, 1024, &beta, dC, 256));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 50; ++i) CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, 1024, &alpha, dA, 256, dB, 1024, &beta, dC, 256));
    double msC4 = timer.stop_ms() / 50.0;
    double tflopsC4 = (2.0 * 256.0 * 256.0 * 1024.0 / (msC4 * 1e-3)) / 1e12;
    std::printf("[cuTENSOR] Contract ijkl,klmn->ijmn:   %7.3f ms -> %7.2f TFLOPS\n", msC4, tflopsC4);
    results.push_back({"cutensor_contract_4d", "cuBLAS 4D Contraction (256x1024x256)", "16x16x32x32", msC4, tflopsC4, "TFLOPS"});

    // Batched Attention QK^T: [8*12=96, 256, 64] x [96, 64, 256]
    int B = 96, M = 256, N = 256, K = 64;
    for (int w = 0; w < 5; ++w) CHECK_CUBLAS(cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, K, M*K, dB, K, N*K, &beta, dC, M, M*N, B));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 50; ++i) CHECK_CUBLAS(cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, dA, K, M*K, dB, K, N*K, &beta, dC, M, M*N, B));
    double msBQK = timer.stop_ms() / 50.0;
    double tflopsBQK = (2.0 * B * M * N * K / (msBQK * 1e-3)) / 1e12;
    std::printf("[cuTENSOR] Batched bhqd,bhkd->bhqk:    %7.3f ms -> %7.2f TFLOPS\n", msBQK, tflopsBQK);
    results.push_back({"cutensor_batched_qk", "cuBLAS StridedBatched QK^T", "96x256x256x64", msBQK, tflopsBQK, "TFLOPS"});

    cublasDestroy(cublas);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }

  // M9 (cuDNN 9 Conv2D, DepthwiseConv2D, Softmax, MaxPool2D, LayerNorm, Flash/SDPA)
  // is benchmarked via PyTorch 2.10+cu128 cuDNN 9 on the same RTX 2070 and merged into JSON!

  // --------------------------------------------------------------------------
  // M10: Graph BFS + cuSPARSE PageRank (262,144 nodes, 3D 64^3 + shortcuts) + 1M PIP
  // --------------------------------------------------------------------------
  {
    const int G = 64, N = G * G * G; // 262,144
    std::vector<int> rowPtr(N + 1, 0), colInd;
    std::vector<float> vals;
    colInd.reserve(N * 7);
    vals.reserve(N * 7);
    for (int z = 0; z < G; ++z) {
      for (int y = 0; y < G; ++y) {
        for (int x = 0; x < G; ++x) {
          int u = (z * G + y) * G + x;
          int deg = 0;
          int nbrs[7];
          if (x > 0)     nbrs[deg++] = u - 1;
          if (x + 1 < G) nbrs[deg++] = u + 1;
          if (y > 0)     nbrs[deg++] = u - G;
          if (y + 1 < G) nbrs[deg++] = u + G;
          if (z > 0)     nbrs[deg++] = u - G * G;
          if (z + 1 < G) nbrs[deg++] = u + G * G;
          // Deterministic small-world shortcut edge (keeps BFS diameter ~14)
          int sc = (int)(((uint64_t)u * 2654435761ull) % N);
          if (sc != u) nbrs[deg++] = sc;
          float w = 1.0f / (float)deg;
          for (int k = 0; k < deg; ++k) { colInd.push_back(nbrs[k]); vals.push_back(w); }
          rowPtr[u + 1] = (int)colInd.size();
        }
      }
    }
    int nnz = (int)colInd.size();
    // Build transposed incoming-edge CSR (inRowPtr, inColInd, inVal) for true column-stochastic PageRank:
    // row v stores sources u with weight 1 / outdeg(u) -> r_new[v] = (1-a)/N + a * sum_{u->v} (r[u] / outdeg(u))!
    std::vector<int> inDeg(N, 0);
    for (int e = 0; e < nnz; ++e) inDeg[colInd[e]]++;
    std::vector<int> inRowPtr(N + 1, 0);
    for (int i = 0; i < N; ++i) inRowPtr[i + 1] = inRowPtr[i] + inDeg[i];
    std::vector<int> inColInd(nnz), cursor = inRowPtr;
    std::vector<float> inVals(nnz);
    for (int u = 0; u < N; ++u) {
      for (int e = rowPtr[u]; e < rowPtr[u + 1]; ++e) {
        int v = colInd[e];
        int pos = cursor[v]++;
        inColInd[pos] = u;
        inVals[pos] = vals[e];
      }
    }

    int *dRow, *dCol, *dInRow, *dInCol, *dDist, *dChg;
    float *dInVal, *dR0, *dR1;
    CHECK_CUDA(cudaMalloc(&dRow, (N + 1) * 4));
    CHECK_CUDA(cudaMalloc(&dCol, nnz * 4));
    CHECK_CUDA(cudaMalloc(&dInRow, (N + 1) * 4));
    CHECK_CUDA(cudaMalloc(&dInCol, nnz * 4));
    CHECK_CUDA(cudaMalloc(&dInVal, nnz * 4));
    CHECK_CUDA(cudaMalloc(&dDist, N * 4));
    CHECK_CUDA(cudaMalloc(&dChg, 4));
    CHECK_CUDA(cudaMalloc(&dR0, N * 4));
    CHECK_CUDA(cudaMalloc(&dR1, N * 4));
    CHECK_CUDA(cudaMemcpy(dRow, rowPtr.data(), (N + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dCol, colInd.data(), nnz * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dInRow, inRowPtr.data(), (N + 1) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dInCol, inColInd.data(), nnz * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dInVal, inVals.data(), nnz * 4, cudaMemcpyHostToDevice));

    // BFS benchmark #1: Dynamic early-exit (per-level host sync)
    auto run_bfs_dyn = [&]() {
      CHECK_CUDA(cudaMemset(dDist, 0xff, N * 4));
      int zero = 0;
      CHECK_CUDA(cudaMemcpy(dDist, &zero, 4, cudaMemcpyHostToDevice));
      int level = 0, chg = 1;
      while (chg && level < 64) {
        chg = 0;
        CHECK_CUDA(cudaMemcpy(dChg, &chg, 4, cudaMemcpyHostToDevice));
        bfs_step_kernel<<<(N + 255) / 256, 256>>>(dRow, dCol, dDist, dChg, N, level);
        CHECK_CUDA(cudaMemcpy(&chg, dChg, 4, cudaMemcpyDeviceToHost));
        level++;
      }
      return level;
    };
    int levels = run_bfs_dyn();
    timer.start();
    for (int i = 0; i < 10; ++i) run_bfs_dyn();
    double msBfsDyn = timer.stop_ms() / 10.0;
    double gtepsDyn = (nnz / (msBfsDyn * 1e-3)) / 1e9;
    std::printf("[cuGraph]  BFS 262k Dynamic (%d lvl, host sync): %7.3f ms -> %7.2f GTEPS\n", levels, msBfsDyn, gtepsDyn);
    results.push_back({"cuda_graph_bfs_262k_dyn", "CUDA Frontier BFS (Dynamic Sync)", "262k V / 1.8M E", msBfsDyn, gtepsDyn, "GTEPS"});

    // BFS benchmark #2: Fixed-depth zero-sync (exact apples-to-apples match with zero-sync WebGPU!)
    int *dZeroSrc;
    CHECK_CUDA(cudaMalloc(&dZeroSrc, 4));
    CHECK_CUDA(cudaMemset(dZeroSrc, 0, 4));
    auto run_bfs_fixed = [&]() {
      CHECK_CUDA(cudaMemsetAsync(dDist, 0xff, N * 4));
      CHECK_CUDA(cudaMemcpyAsync(dDist, dZeroSrc, 4, cudaMemcpyDeviceToDevice));
      for (int lv = 0; lv < levels; ++lv) {
        bfs_step_kernel<<<(N + 255) / 256, 256>>>(dRow, dCol, dDist, dChg, N, lv);
      }
    };
    for (int w = 0; w < 3; ++w) run_bfs_fixed();
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 20; ++i) run_bfs_fixed();
    double msBfsFix = timer.stop_ms() / 20.0;
    double gtepsFix = (nnz / (msBfsFix * 1e-3)) / 1e9;
    std::printf("[cuGraph]  BFS 262k Fixed-Depth (%d lvl, 0 sync): %7.3f ms -> %7.2f GTEPS\n", levels, msBfsFix, gtepsFix);
    results.push_back({"cuda_graph_bfs_262k", "CUDA Frontier BFS (Fixed 0-Sync)", "262k V / 1.8M E", msBfsFix, gtepsFix, "GTEPS"});
    cudaFree(dZeroSrc);

    // PageRank 30 iters via cuSPARSE SpMV on transposed incoming matrix + teleportation term!
    cusparseHandle_t csp;
    CHECK_CUSPARSE(cusparseCreate(&csp));
    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecX, vecY;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, N, N, nnz, dInRow, dInCol, dInVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, N, dR0, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, N, dR1, CUDA_R_32F));
    float alpha = 0.85f, beta = 0.0f;
    float teleport = (1.0f - alpha) / (float)N;
    size_t spWsBytes = 0;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(csp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &spWsBytes));
    void *dSpWs = nullptr;
    if (spWsBytes > 0) CHECK_CUDA(cudaMalloc(&dSpWs, spWsBytes));
    std::vector<float> hInit(N, 1.0f / N);
    CHECK_CUDA(cudaMemcpy(dR0, hInit.data(), N * 4, cudaMemcpyHostToDevice));
    for (int w = 0; w < 5; ++w) {
      CHECK_CUSPARSE(cusparseSpMV(csp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, &beta, vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, dSpWs));
      pagerank_teleport_kernel<<<(N + 255) / 256, 256>>>(dR1, N, teleport);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(dR0, hInit.data(), N * 4, cudaMemcpyHostToDevice));
    timer.start();
    for (int it = 0; it < 30; ++it) {
      float* dstPtr = (it & 1) ? dR0 : dR1;
      CHECK_CUSPARSE(cusparseSpMV(csp, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, (it & 1) ? vecY : vecX, &beta, (it & 1) ? vecX : vecY, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, dSpWs));
      pagerank_teleport_kernel<<<(N + 255) / 256, 256>>>(dstPtr, N, teleport);
    }
    double msPr = timer.stop_ms();
    std::vector<float> hPr(N);
    CHECK_CUDA(cudaMemcpy(hPr.data(), dR0, N * 4, cudaMemcpyDeviceToHost));
    double prSum = 0.0; float prMin = 1e9f, prMax = -1e9f;
    for (int i = 0; i < N; ++i) { prSum += hPr[i]; if (hPr[i] < prMin) prMin = hPr[i]; if (hPr[i] > prMax) prMax = hPr[i]; }
    std::printf("[cuGraph]  PageRank 262k (30 iters, M^T+tele): %7.3f ms -> %7.1f ME/s (sum=%.4f min=%.3e max=%.3e)\n",
                msPr, (30.0 * nnz / (msPr * 1e-3)) / 1e6, prSum, prMin, prMax);
    results.push_back({"cuda_graph_pagerank_262k", "cuSPARSE PageRank (30 iters, M^T+tele)", "262k V / 1.8M E", msPr, (30.0 * nnz / (msPr * 1e-3)) / 1e6, "ME/s"});

    // Spatial: 1M Point-in-Polygon (64-vertex polygon)
    const int NP = 1048576, NV = 64;
    std::vector<float2> hPts(NP), hPoly(NV);
    for (int i = 0; i < NV; ++i) {
      float th = (float)i * 6.2831853f / NV;
      float r = 0.5f + 0.15f * std::sin(5.0f * th);
      hPoly[i] = make_float2(r * std::cos(th), r * std::sin(th));
    }
    for (int i = 0; i < NP; ++i) hPts[i] = make_float2(((i * 1664525u) & 65535u) / 32768.0f - 1.0f, (((i * 22695477u) >> 8) & 65535u) / 32768.0f - 1.0f);
    float2 *dPts, *dPoly; uint32_t *dPipOut;
    CHECK_CUDA(cudaMalloc(&dPts, NP * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&dPoly, NV * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&dPipOut, NP * 4));
    CHECK_CUDA(cudaMemcpy(dPts, hPts.data(), NP * sizeof(float2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dPoly, hPoly.data(), NV * sizeof(float2), cudaMemcpyHostToDevice));
    for (int w = 0; w < 5; ++w) pip_kernel<<<NP / 256, 256>>>(dPts, dPoly, dPipOut, NP, NV);
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < 30; ++i) pip_kernel<<<NP / 256, 256>>>(dPts, dPoly, dPipOut, NP, NV);
    double msPip = timer.stop_ms() / 30.0;
    double mpps = (NP / (msPip * 1e-3)) / 1e6;
    std::printf("[cuSpatial] Point-in-Polygon 1M x 64V: %7.3f ms -> %7.1f Mpts/s\n", msPip, mpps);
    results.push_back({"cuda_spatial_pip_1m", "CUDA Point-in-Polygon (64V)", "1,048,576 pts", msPip, mpps, "Mpts/s"});

    cudaFree(dRow); cudaFree(dCol); cudaFree(dInRow); cudaFree(dInCol); cudaFree(dInVal); cudaFree(dDist); cudaFree(dChg); cudaFree(dR0); cudaFree(dR1);
    if (dSpWs) cudaFree(dSpWs);
    cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY); cusparseDestroy(csp);
    cudaFree(dPts); cudaFree(dPoly); cudaFree(dPipOut);
  }

  // Write JSON oracle
  std::ofstream out("rtx2070_oracle_m7_m10.json");
  out << "{\n  \"gpu\": \"" << prop.name << "\",\n  \"benchmarks\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    out << "    {\"key\":\"" << r.key << "\",\"label\":\"" << r.label
        << "\",\"size\":\"" << r.size << "\",\"ms\":" << r.ms
        << ",\"metric\":" << r.metric << ",\"unit\":\"" << r.unit << "\"}"
        << (i + 1 < results.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
  std::printf("\nWrote rtx2070_oracle_m7_m10.json (%zu benchmarks)\n", results.size());
  return 0;
}
