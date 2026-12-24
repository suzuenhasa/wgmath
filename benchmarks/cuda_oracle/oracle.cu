// oracle.cu
// Real NVIDIA CUDA Ground-Truth Oracle on local RTX 2070 (sm_75)
// Benchmarks: STREAM Copy, cuBLAS (SGEMM/DGEMM/STRSM/SSYRK),
//             cuSOLVER (potrf, potrfBatched, getrf, geqrf, syevjBatched, gesvdjBatched),
//             cuSPARSE (SpMV CSR 262k & 1M Poisson, SpMM, gtsv2StridedBatch, SpSV)
// Outputs exact JSON to benchmarks/cuda_oracle/rtx2070_oracle.json
//
// Build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 oracle.cu -lcublas -lcusolver -lcusparse -o oracle

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cusparse.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)
#define CHECK_CUSOLVER(x) do { cusolverStatus_t s = (x); if (s != CUSOLVER_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)
#define CHECK_CUSPARSE(x) do { cusparseStatus_t s = (x); if (s != CUSPARSE_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuSPARSE error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)

__global__ void stream_copy_vec4(const float4* __restrict__ src, float4* __restrict__ dst, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) dst[i] = src[i];
}

__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float f3_dot(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__global__ void polar3x3_batched_kernel(
    const float* __restrict__ F_in,
    float* __restrict__ R_out,
    float* __restrict__ S_out,
    int n, int iters) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  size_t i = (size_t)idx, N = (size_t)n;
  float3 f0 = make_float3(F_in[i],          F_in[i + N],      F_in[i + 2 * N]);
  float3 f1 = make_float3(F_in[i + 3 * N],  F_in[i + 4 * N],  F_in[i + 5 * N]);
  float3 f2 = make_float3(F_in[i + 6 * N],  F_in[i + 7 * N],  F_in[i + 8 * N]);
  float3 r0 = f0, r1 = f1, r2 = f2;
  for (int k = 0; k < iters; ++k) {
    float3 c0 = f3_cross(r1, r2);
    float3 c1 = f3_cross(r2, r0);
    float3 c2 = f3_cross(r0, r1);
    float inv_det = 1.0f / f3_dot(r0, c0);
    float3 i0 = make_float3(c0.x * inv_det, c0.y * inv_det, c0.z * inv_det);
    float3 i1 = make_float3(c1.x * inv_det, c1.y * inv_det, c1.z * inv_det);
    float3 i2 = make_float3(c2.x * inv_det, c2.y * inv_det, c2.z * inv_det);
    float n2r = f3_dot(r0, r0) + f3_dot(r1, r1) + f3_dot(r2, r2);
    float n2i = f3_dot(i0, i0) + f3_dot(i1, i1) + f3_dot(i2, i2);
    float gamma = sqrtf(sqrtf(n2i / n2r));
    float gh = 0.5f * gamma, igh = 0.5f / gamma;
    r0 = make_float3(gh * r0.x + igh * i0.x, gh * r0.y + igh * i0.y, gh * r0.z + igh * i0.z);
    r1 = make_float3(gh * r1.x + igh * i1.x, gh * r1.y + igh * i1.y, gh * r1.z + igh * i1.z);
    r2 = make_float3(gh * r2.x + igh * i2.x, gh * r2.y + igh * i2.y, gh * r2.z + igh * i2.z);
  }
  R_out[i]         = r0.x; R_out[i + N]     = r0.y; R_out[i + 2 * N] = r0.z;
  R_out[i + 3 * N] = r1.x; R_out[i + 4 * N] = r1.y; R_out[i + 5 * N] = r1.z;
  R_out[i + 6 * N] = r2.x; R_out[i + 7 * N] = r2.y; R_out[i + 8 * N] = r2.z;
  S_out[i]         = f3_dot(r0, f0);
  S_out[i + N]     = f3_dot(r1, f1);
  S_out[i + 2 * N] = f3_dot(r2, f2);
  S_out[i + 3 * N] = 0.5f * (f3_dot(r0, f1) + f3_dot(r1, f0));
  S_out[i + 4 * N] = 0.5f * (f3_dot(r0, f2) + f3_dot(r2, f0));
  S_out[i + 5 * N] = 0.5f * (f3_dot(r1, f2) + f3_dot(r2, f1));
}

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

// Build SPD matrix A = M^T M + n*I (column-major)
static std::vector<float> make_spd(int n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::vector<float> A((size_t)n * n, 0.0f);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < j; ++i) {
      float v = dist(rng) / std::sqrt((float)n);
      A[(size_t)j * n + i] = v;
      A[(size_t)i * n + j] = v;
    }
    A[(size_t)j * n + j] = (float)n * 0.5f + 2.0f;
  }
  return A;
}

// Build 3D 7-point Laplacian CSR matrix (SPD, strictly diagonally dominant)
static void make_3d_poisson_csr(int nx, int ny, int nz,
                                std::vector<int>& row_ptr,
                                std::vector<int>& col_ind,
                                std::vector<float>& vals) {
  int N = nx * ny * nz;
  row_ptr.assign(N + 1, 0);
  col_ind.clear();
  vals.clear();
  col_ind.reserve((size_t)N * 7);
  vals.reserve((size_t)N * 7);
  auto idx = [&](int x, int y, int z) { return (z * ny + y) * nx + x; };
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        int r = idx(x, y, z);
        row_ptr[r] = (int)col_ind.size();
        // Keep sorted column indices per row
        if (z > 0)      { col_ind.push_back(idx(x, y, z - 1)); vals.push_back(-1.0f); }
        if (y > 0)      { col_ind.push_back(idx(x, y - 1, z)); vals.push_back(-1.0f); }
        if (x > 0)      { col_ind.push_back(idx(x - 1, y, z)); vals.push_back(-1.0f); }
        col_ind.push_back(r); vals.push_back(6.05f);
        if (x + 1 < nx) { col_ind.push_back(idx(x + 1, y, z)); vals.push_back(-1.0f); }
        if (y + 1 < ny) { col_ind.push_back(idx(x, y + 1, z)); vals.push_back(-1.0f); }
        if (z + 1 < nz) { col_ind.push_back(idx(x, y, z + 1)); vals.push_back(-1.0f); }
      }
    }
  }
  row_ptr[N] = (int)col_ind.size();
}

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== RTX 2070 CUDA GROUND-TRUTH ORACLE ===\n");
  std::printf("GPU: %s (sm_%d%d, VRAM %.0f MB, %d SMs)\n\n",
              prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0),
              prop.multiProcessorCount);

  cublasHandle_t cublas;
  cusolverDnHandle_t cusolver;
  cusparseHandle_t cusparse;
  CHECK_CUBLAS(cublasCreate(&cublas));
  CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
  CHECK_CUSPARSE(cusparseCreate(&cusparse));

  std::vector<BenchEntry> results;
  GpuTimer timer;

  // -------------------------------------------------------------------------
  // 1. STREAM Copy Bandwidth (64 MB src -> 64 MB dst = 128 MB traffic)
  // -------------------------------------------------------------------------
  {
    const size_t bytes = 64ULL * 1024 * 1024;
    const int n4 = (int)(bytes / sizeof(float4));
    float4 *d_src, *d_dst;
    CHECK_CUDA(cudaMalloc(&d_src, bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, bytes));
    CHECK_CUDA(cudaMemset(d_src, 1, bytes));
    int blk = 256, grd = (n4 + blk - 1) / blk;
    stream_copy_vec4<<<grd, blk>>>(d_src, d_dst, n4);
    CHECK_CUDA(cudaDeviceSynchronize());
    const int iters = 50;
    timer.start();
    for (int i = 0; i < iters; ++i) stream_copy_vec4<<<grd, blk>>>(d_src, d_dst, n4);
    double ms = timer.stop_ms() / iters;
    double gbs = (2.0 * bytes / (ms * 1e-3)) / 1e9;
    std::printf("[STREAM]   Copy 64 MB (128 MB RW):     %7.3f ms -> %7.1f GB/s\n", ms, gbs);
    results.push_back({"stream_copy_64mb", "STREAM Copy (vec4)", "64 MB", ms, gbs, "GB/s"});
    cudaFree(d_src); cudaFree(d_dst);
  }

  // -------------------------------------------------------------------------
  // 2. cuBLAS: SGEMM (1024, 2048, 4096), DGEMM (1024), STRSM (1024, 2048), SSYRK (2048)
  // -------------------------------------------------------------------------
  for (int N : {1024, 2048, 4096}) {
    size_t sz = (size_t)N * N * sizeof(float);
    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, sz));
    CHECK_CUDA(cudaMalloc(&dB, sz));
    CHECK_CUDA(cudaMalloc(&dC, sz));
    CHECK_CUDA(cudaMemset(dA, 0, sz));
    CHECK_CUDA(cudaMemset(dB, 0, sz));
    CHECK_CUDA(cudaMemset(dC, 0, sz));
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = (N == 4096) ? 10 : 30;
    timer.start();
    for (int i = 0; i < iters; ++i)
      CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N));
    double ms = timer.stop_ms() / iters;
    double tflops = (2.0 * N * N * N / (ms * 1e-3)) / 1e12;
    std::printf("[cuBLAS]   SGEMM %4dx%4d:            %7.3f ms -> %7.3f TFLOPS\n", N, N, ms, tflops);
    results.push_back({"cublas_sgemm_" + std::to_string(N), "cuBLAS SGEMM", std::to_string(N)+"x"+std::to_string(N), ms, tflops, "TFLOPS"});
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  {
    int N = 1024;
    size_t sz = (size_t)N * N * sizeof(double);
    double *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, sz)); CHECK_CUDA(cudaMalloc(&dB, sz)); CHECK_CUDA(cudaMalloc(&dC, sz));
    double alpha = 1.0, beta = 0.0;
    CHECK_CUBLAS(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 10;
    timer.start();
    for (int i = 0; i < iters; ++i)
      CHECK_CUBLAS(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N));
    double ms = timer.stop_ms() / iters;
    double gflops = (2.0 * N * N * N / (ms * 1e-3)) / 1e9;
    std::printf("[cuBLAS]   DGEMM 1024x1024 (FP64):     %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
    results.push_back({"cublas_dgemm_1024", "cuBLAS DGEMM (FP64)", "1024x1024", ms, gflops, "GFLOPS"});
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  {
    int N = 2048;
    auto hA = make_spd(N, 7);
    size_t sz = (size_t)N * N * sizeof(float);
    float *dA, *dB;
    CHECK_CUDA(cudaMalloc(&dA, sz)); CHECK_CUDA(cudaMalloc(&dB, sz));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), sz, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hA.data(), sz, cudaMemcpyHostToDevice));
    float alpha = 1.0f, beta = 1.0f;
    // STRSM
    CHECK_CUBLAS(cublasStrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, N, N, &alpha, dA, N, dB, N));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 15;
    timer.start();
    for (int i = 0; i < iters; ++i)
      CHECK_CUBLAS(cublasStrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, N, N, &alpha, dA, N, dB, N));
    double ms = timer.stop_ms() / iters;
    double tflops = (1.0 * N * N * N / (ms * 1e-3)) / 1e12;
    std::printf("[cuBLAS]   STRSM 2048x2048:            %7.3f ms -> %7.3f TFLOPS\n", ms, tflops);
    results.push_back({"cublas_strsm_2048", "cuBLAS STRSM", "2048x2048", ms, tflops, "TFLOPS"});

    // SSYRK
    CHECK_CUBLAS(cublasSsyrk(cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &alpha, dA, N, &beta, dB, N));
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int i = 0; i < iters; ++i)
      CHECK_CUBLAS(cublasSsyrk(cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &alpha, dA, N, &beta, dB, N));
    ms = timer.stop_ms() / iters;
    tflops = (1.0 * N * N * N / (ms * 1e-3)) / 1e12;
    std::printf("[cuBLAS]   SSYRK 2048x2048:            %7.3f ms -> %7.3f TFLOPS\n", ms, tflops);
    results.push_back({"cublas_ssyrk_2048", "cuBLAS SSYRK", "2048x2048", ms, tflops, "TFLOPS"});
    cudaFree(dA); cudaFree(dB);
  }

  // -------------------------------------------------------------------------
  // 3. cuSOLVER Dense: potrf (1024, 2048), getrf (2048), geqrf (2048)
  // -------------------------------------------------------------------------
  for (int N : {1024, 2048}) {
    auto hA = make_spd(N, 42 + N);
    size_t sz = (size_t)N * N * sizeof(float);
    float *dOrig, *dA, *dWork;
    int *dInfo;
    CHECK_CUDA(cudaMalloc(&dOrig, sz)); CHECK_CUDA(cudaMalloc(&dA, sz)); CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dOrig, hA.data(), sz, cudaMemcpyHostToDevice));
    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnSpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, N, dA, N, &lwork));
    CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
    // Warmup
    CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, N, dA, N, dWork, lwork, dInfo));
    CHECK_CUDA(cudaDeviceSynchronize());
    int info = -1; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
    int iters = (N == 2048) ? 10 : 20;
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, N, dA, N, dWork, lwork, dInfo));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    double gflops = ((1.0 / 3.0) * N * N * N / (ms * 1e-3)) / 1e9;
    std::printf("[cuSOLVER] Spotrf (Cholesky) %4dx%4d: %7.3f ms -> %7.1f GFLOPS (info=%d)\n", N, N, ms, gflops, info);
    results.push_back({"cusolver_spotrf_" + std::to_string(N), "cuSOLVER Cholesky (potrf)", std::to_string(N)+"x"+std::to_string(N), ms, gflops, "GFLOPS"});
    cudaFree(dWork);

    if (N == 2048) {
      // LU (getrf)
      int* dIpiv; CHECK_CUDA(cudaMalloc(&dIpiv, N * sizeof(int)));
      CHECK_CUSOLVER(cusolverDnSgetrf_bufferSize(cusolver, N, N, dA, N, &lwork));
      CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
      CHECK_CUSOLVER(cusolverDnSgetrf(cusolver, N, N, dA, N, dWork, dIpiv, dInfo));
      CHECK_CUDA(cudaDeviceSynchronize());
      total_ms = 0.0;
      for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        timer.start();
        CHECK_CUSOLVER(cusolverDnSgetrf(cusolver, N, N, dA, N, dWork, dIpiv, dInfo));
        total_ms += timer.stop_ms();
      }
      ms = total_ms / iters;
      gflops = ((2.0 / 3.0) * N * N * N / (ms * 1e-3)) / 1e9;
      std::printf("[cuSOLVER] Sgetrf (LU)       2048x2048: %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
      results.push_back({"cusolver_sgetrf_2048", "cuSOLVER LU (getrf)", "2048x2048", ms, gflops, "GFLOPS"});
      cudaFree(dWork); cudaFree(dIpiv);

      // QR (geqrf)
      float* dTau; CHECK_CUDA(cudaMalloc(&dTau, N * sizeof(float)));
      CHECK_CUSOLVER(cusolverDnSgeqrf_bufferSize(cusolver, N, N, dA, N, &lwork));
      CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
      CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
      CHECK_CUSOLVER(cusolverDnSgeqrf(cusolver, N, N, dA, N, dTau, dWork, lwork, dInfo));
      CHECK_CUDA(cudaDeviceSynchronize());
      total_ms = 0.0;
      for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        timer.start();
        CHECK_CUSOLVER(cusolverDnSgeqrf(cusolver, N, N, dA, N, dTau, dWork, lwork, dInfo));
        total_ms += timer.stop_ms();
      }
      ms = total_ms / iters;
      gflops = ((4.0 / 3.0) * N * N * N / (ms * 1e-3)) / 1e9;
      std::printf("[cuSOLVER] Sgeqrf (QR)       2048x2048: %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
      results.push_back({"cusolver_sgeqrf_2048", "cuSOLVER QR (geqrf)", "2048x2048", ms, gflops, "GFLOPS"});
      cudaFree(dWork); cudaFree(dTau);
    }
    cudaFree(dOrig); cudaFree(dA); cudaFree(dInfo);
  }

  // -------------------------------------------------------------------------
  // 4. cuSOLVER Batched: potrfBatched (100k x 16x16), syevjBatched (10k x 16x16), gesvdjBatched (10k x 16x16)
  // -------------------------------------------------------------------------
  {
    const int B = 100000, n = 16;
    auto base = make_spd(n, 99);
    std::vector<float> hAll((size_t)B * n * n);
    for (int b = 0; b < B; ++b)
      std::copy(base.begin(), base.end(), hAll.begin() + (size_t)b * n * n);
    float *dOrig, *dAll;
    CHECK_CUDA(cudaMalloc(&dOrig, hAll.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dAll, hAll.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dOrig, hAll.data(), hAll.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float*> hPtrs(B);
    for (int b = 0; b < B; ++b) hPtrs[b] = dAll + (size_t)b * n * n;
    float** dPtrs; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dPtrs, B * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&dInfo, B * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dPtrs, hPtrs.data(), B * sizeof(float*), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemcpy(dAll, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSpotrfBatched(cusolver, CUBLAS_FILL_MODE_LOWER, n, dPtrs, n, dInfo, B));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 10; double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dAll, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSpotrfBatched(cusolver, CUBLAS_FILL_MODE_LOWER, n, dPtrs, n, dInfo, B));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    double kmat_s = (B / (ms * 1e-3)) / 1e3;
    std::printf("[cuSOLVER] SpotrfBatched 100k x 16x16: %7.3f ms -> %7.1f kMat/s\n", ms, kmat_s);
    results.push_back({"cusolver_spotrf_batched_100k_16", "cuSOLVER Batched Cholesky", "100k x 16x16", ms, kmat_s, "kMat/s"});
    cudaFree(dOrig); cudaFree(dAll); cudaFree(dPtrs); cudaFree(dInfo);
  }
  {
    const int B = 10000, n = 16;
    auto base = make_spd(n, 123);
    std::vector<float> hAll((size_t)B * n * n);
    for (int b = 0; b < B; ++b)
      std::copy(base.begin(), base.end(), hAll.begin() + (size_t)b * n * n);
    float *dOrig, *dA, *dW, *dWork; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dOrig, hAll.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dA, hAll.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dW, (size_t)B * n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dInfo, B * sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dOrig, hAll.data(), hAll.size() * sizeof(float), cudaMemcpyHostToDevice));
    syevjInfo_t params; CHECK_CUSOLVER(cusolverDnCreateSyevjInfo(&params));
    CHECK_CUSOLVER(cusolverDnXsyevjSetTolerance(params, 1e-6));
    CHECK_CUSOLVER(cusolverDnXsyevjSetMaxSweeps(params, 15));
    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnSsyevjBatched_bufferSize(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lwork, params, B));
    CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSsyevjBatched(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, dWork, lwork, dInfo, params, B));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 5; double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dA, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSsyevjBatched(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, dWork, lwork, dInfo, params, B));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    double kmat_s = (B / (ms * 1e-3)) / 1e3;
    std::printf("[cuSOLVER] SsyevjBatched  10k x 16x16: %7.3f ms -> %7.1f kMat/s\n", ms, kmat_s);
    results.push_back({"cusolver_ssyevj_batched_10k_16", "cuSOLVER Batched SymEigen", "10k x 16x16", ms, kmat_s, "kMat/s"});
    cusolverDnDestroySyevjInfo(params);
    cudaFree(dWork); cudaFree(dW);

    // gesvdjBatched (10k x 16x16)
    float *dS, *dU, *dV;
    CHECK_CUDA(cudaMalloc(&dS, (size_t)B * n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dU, hAll.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dV, hAll.size() * sizeof(float)));
    gesvdjInfo_t sparams; CHECK_CUSOLVER(cusolverDnCreateGesvdjInfo(&sparams));
    CHECK_CUSOLVER(cusolverDnXgesvdjSetTolerance(sparams, 1e-6));
    CHECK_CUSOLVER(cusolverDnXgesvdjSetMaxSweeps(sparams, 15));
    CHECK_CUSOLVER(cusolverDnSgesvdjBatched_bufferSize(cusolver, CUSOLVER_EIG_MODE_VECTOR, n, n, dA, n, dS, dU, n, dV, n, &lwork, sparams, B));
    CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSgesvdjBatched(cusolver, CUSOLVER_EIG_MODE_VECTOR, n, n, dA, n, dS, dU, n, dV, n, dWork, lwork, dInfo, sparams, B));
    CHECK_CUDA(cudaDeviceSynchronize());
    total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dA, dOrig, hAll.size() * sizeof(float), cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSgesvdjBatched(cusolver, CUSOLVER_EIG_MODE_VECTOR, n, n, dA, n, dS, dU, n, dV, n, dWork, lwork, dInfo, sparams, B));
      total_ms += timer.stop_ms();
    }
    ms = total_ms / iters;
    kmat_s = (B / (ms * 1e-3)) / 1e3;
    std::printf("[cuSOLVER] SgesvdjBatched 10k x 16x16: %7.3f ms -> %7.1f kMat/s\n", ms, kmat_s);
    results.push_back({"cusolver_sgesvdj_batched_10k_16", "cuSOLVER Batched SVD", "10k x 16x16", ms, kmat_s, "kMat/s"});
    cusolverDnDestroyGesvdjInfo(sparams);
    cudaFree(dOrig); cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dV); cudaFree(dWork); cudaFree(dInfo);
  }

  // -------------------------------------------------------------------------
  // 5. cuSPARSE: SpMV (262k & 1M 3D Poisson), SpMM (262k x 32), SpSV (262k L-solve), gtsv2StridedBatch (100k x 64)
  // -------------------------------------------------------------------------
  for (int side : {64, 100}) {
    std::vector<int> row_ptr, col_ind;
    std::vector<float> vals;
    make_3d_poisson_csr(side, side, side, row_ptr, col_ind, vals);
    int N = side * side * side;
    int nnz = (int)vals.size();
    int *dRow, *dCol; float *dVal, *dX, *dY;
    CHECK_CUDA(cudaMalloc(&dRow, (N + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dCol, nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&dVal, nnz * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dX, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dY, N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dRow, row_ptr.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dCol, col_ind.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVal, vals.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> hX(N, 1.0f);
    CHECK_CUDA(cudaMemcpy(dX, hX.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    cusparseSpMatDescr_t matA;
    cusparseDnVecDescr_t vecX, vecY;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, N, N, nnz, dRow, dCol, dVal,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, N, dX, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, N, dY, CUDA_R_32F));
    float alpha = 1.0f, beta = 0.0f;
    size_t bufSz = 0; void* dBuf = nullptr;
    CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                                           CUSPARSE_SPMV_ALG_DEFAULT, &bufSz));
    if (bufSz > 0) CHECK_CUDA(cudaMalloc(&dBuf, bufSz));
    CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                                CUSPARSE_SPMV_ALG_DEFAULT, dBuf));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 50;
    timer.start();
    for (int i = 0; i < iters; ++i)
      CHECK_CUSPARSE(cusparseSpMV(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                  &alpha, matA, vecX, &beta, vecY, CUDA_R_32F,
                                  CUSPARSE_SPMV_ALG_DEFAULT, dBuf));
    double ms = timer.stop_ms() / iters;
    // Effective CSR bytes: nnz*(4 val + 4 col) + (N+1)*4 rowPtr + 2*N*4 x/y
    double bytes = (double)nnz * 8.0 + (double)N * 12.0;
    double gbs = (bytes / (ms * 1e-3)) / 1e9;
    std::printf("[cuSPARSE] SpMV CSR 3D-%d^3 (%dM nnz): %7.3f ms -> %7.1f GB/s\n",
                side, nnz / 1000000, ms, gbs);
    results.push_back({"cusparse_spmv_csr_" + std::to_string(N), "cuSPARSE SpMV CSR",
                       std::to_string(N) + " rows (" + std::to_string(nnz) + " nnz)", ms, gbs, "GB/s"});
    if (dBuf) cudaFree(dBuf);

    if (side == 64) {
      // SpMM (262k x 32 dense)
      int Kcol = 32;
      float *dB, *dC;
      CHECK_CUDA(cudaMalloc(&dB, (size_t)N * Kcol * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&dC, (size_t)N * Kcol * sizeof(float)));
      CHECK_CUDA(cudaMemset(dB, 0, (size_t)N * Kcol * sizeof(float)));
      cusparseDnMatDescr_t matB, matC;
      CHECK_CUSPARSE(cusparseCreateDnMat(&matB, N, Kcol, Kcol, dB, CUDA_R_32F, CUSPARSE_ORDER_ROW));
      CHECK_CUSPARSE(cusparseCreateDnMat(&matC, N, Kcol, Kcol, dC, CUDA_R_32F, CUSPARSE_ORDER_ROW));
      size_t spmmBufSz = 0; void* dSpmmBuf = nullptr;
      CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                             &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &spmmBufSz));
      if (spmmBufSz > 0) CHECK_CUDA(cudaMalloc(&dSpmmBuf, spmmBufSz));
      CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                  &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dSpmmBuf));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      for (int i = 0; i < 30; ++i)
        CHECK_CUSPARSE(cusparseSpMM(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dSpmmBuf));
      ms = timer.stop_ms() / 30.0;
      double gflops = (2.0 * nnz * Kcol / (ms * 1e-3)) / 1e9;
      std::printf("[cuSPARSE] SpMM CSR 262k x 32 cols:    %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
      results.push_back({"cusparse_spmm_262k_32", "cuSPARSE SpMM CSR", "262k rows x 32 cols", ms, gflops, "GFLOPS"});
      if (dSpmmBuf) cudaFree(dSpmmBuf);
      cusparseDestroyDnMat(matB); cusparseDestroyDnMat(matC);
      cudaFree(dB); cudaFree(dC);

      // SpSV (Lower triangular solve on 262k 3D Poisson)
      cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
      cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
      CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)));
      CHECK_CUSPARSE(cusparseSpMatSetAttribute(matA, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)));
      cusparseSpSVDescr_t spsvDescr; CHECK_CUSPARSE(cusparseSpSV_createDescr(&spsvDescr));
      size_t spsvBufSz = 0; void* dSpsvBuf = nullptr;
      CHECK_CUSPARSE(cusparseSpSV_bufferSize(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, vecY,
                                             CUDA_R_32F, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr, &spsvBufSz));
      if (spsvBufSz > 0) CHECK_CUDA(cudaMalloc(&dSpsvBuf, spsvBufSz));
      CHECK_CUSPARSE(cusparseSpSV_analysis(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, vecY,
                                           CUDA_R_32F, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr, dSpsvBuf));
      CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, vecY,
                                        CUDA_R_32F, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      for (int i = 0; i < 30; ++i)
        CHECK_CUSPARSE(cusparseSpSV_solve(cusparse, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, vecX, vecY,
                                          CUDA_R_32F, CUSPARSE_SPSV_ALG_DEFAULT, spsvDescr));
      ms = timer.stop_ms() / 30.0;
      double bytes_l = (double)(nnz / 2 + N / 2) * 8.0 + (double)N * 12.0;
      double gbs_l = (bytes_l / (ms * 1e-3)) / 1e9;
      std::printf("[cuSPARSE] SpSV Lower 3D-64^3 (262k):  %7.3f ms -> %7.1f GB/s\n", ms, gbs_l);
      results.push_back({"cusparse_spsv_262k", "cuSPARSE SpSV (Lower)", "262k rows", ms, gbs_l, "GB/s"});
      cusparseSpSV_destroyDescr(spsvDescr);
      if (dSpsvBuf) cudaFree(dSpsvBuf);
    }

    cusparseDestroySpMat(matA); cusparseDestroyDnVec(vecX); cusparseDestroyDnVec(vecY);
    cudaFree(dRow); cudaFree(dCol); cudaFree(dVal); cudaFree(dX); cudaFree(dY);
  }

  // gtsv2StridedBatch (100k x 64 tridiagonal — hair/rope/spline physics!)
  {
    const int m = 64, batch = 100000;
    size_t n = (size_t)m * batch;
    std::vector<float> hdl(n, -1.0f), hd(n, 4.0f), hdu(n, -1.0f), hx(n, 1.0f);
    float *ddl, *dd, *ddu, *dx, *dxOrig;
    CHECK_CUDA(cudaMalloc(&ddl, n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dd,  n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&ddu, n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dx,  n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dxOrig, n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(ddl, hdl.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dd,  hd.data(),  n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ddu, hdu.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dxOrig, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    size_t bufSz = 0; void* dBuf = nullptr;
    CHECK_CUSPARSE(cusparseSgtsv2StridedBatch_bufferSizeExt(cusparse, m, ddl, dd, ddu, dx, batch, m, &bufSz));
    if (bufSz > 0) CHECK_CUDA(cudaMalloc(&dBuf, bufSz));
    CHECK_CUDA(cudaMemcpy(dx, dxOrig, n * sizeof(float), cudaMemcpyDeviceToDevice));
    CHECK_CUSPARSE(cusparseSgtsv2StridedBatch(cusparse, m, ddl, dd, ddu, dx, batch, m, dBuf));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 15; double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dx, dxOrig, n * sizeof(float), cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSPARSE(cusparseSgtsv2StridedBatch(cusparse, m, ddl, dd, ddu, dx, batch, m, dBuf));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    double ksys_s = (batch / (ms * 1e-3)) / 1e3;
    std::printf("[cuSPARSE] gtsv2StridedBatch 100k x 64:%7.3f ms -> %7.1f kSys/s\n", ms, ksys_s);
    results.push_back({"cusparse_gtsv_100k_64", "cuSPARSE Batched Tridiagonal", "100k x 64", ms, ksys_s, "kSys/s"});
    if (dBuf) cudaFree(dBuf);
    cudaFree(ddl); cudaFree(dd); cudaFree(ddu); cudaFree(dx); cudaFree(dxOrig);
  }

  // Batched 3x3 Polar Decomposition (1,000,000 matrices, SoA Higham Newton — Day-0 gaming baseline!)
  {
    const int N = 1000000;
    const int iters = 7;
    std::vector<float> hF((size_t)9 * N);
    std::mt19937 rng(133742);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < N; ++i) {
      float qx = dist(rng), qy = dist(rng), qz = dist(rng), qw = dist(rng);
      float inv = 1.0f / std::sqrt(qx*qx + qy*qy + qz*qz + qw*qw + 1e-12f);
      qx *= inv; qy *= inv; qz *= inv; qw *= inv;
      float r00 = 1 - 2*(qy*qy+qz*qz), r01 = 2*(qx*qy-qw*qz), r02 = 2*(qx*qz+qw*qy);
      float r10 = 2*(qx*qy+qw*qz),     r11 = 1 - 2*(qx*qx+qz*qz), r12 = 2*(qy*qz-qw*qx);
      float r20 = 2*(qx*qz-qw*qy),     r21 = 2*(qy*qz+qw*qx),     r22 = 1 - 2*(qx*qx+qy*qy);
      float s0 = 1.5f + 0.5f * dist(rng), s1 = 1.1f + 0.4f * dist(rng), s2 = 0.8f + 0.3f * dist(rng);
      hF[i]          = r00*s0; hF[i + N]      = r10*s0; hF[i + 2*N] = r20*s0;
      hF[i + 3*N]    = r01*s1; hF[i + 4*N]    = r11*s1; hF[i + 5*N] = r21*s1;
      hF[i + 6*N]    = r02*s2; hF[i + 7*N]    = r12*s2; hF[i + 8*N] = r22*s2;
    }
    float *dF, *dR, *dS;
    CHECK_CUDA(cudaMalloc(&dF, (size_t)9 * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dR, (size_t)9 * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dS, (size_t)6 * N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dF, hF.data(), (size_t)9 * N * sizeof(float), cudaMemcpyHostToDevice));
    int blocks = (N + 255) / 256;
    for (int w = 0; w < 5; ++w) polar3x3_batched_kernel<<<blocks, 256>>>(dF, dR, dS, N, iters);
    CHECK_CUDA(cudaDeviceSynchronize());
    timer.start();
    for (int r = 0; r < 25; ++r) polar3x3_batched_kernel<<<blocks, 256>>>(dF, dR, dS, N, iters);
    double ms = timer.stop_ms() / 25.0;
    double mmat_s = (N / (ms * 1e-3)) / 1e6;
    double eff_gb = (96.0 * N) / (ms * 1e6);
    std::printf("[CUDA]     Polar 3x3 Batched (1M):    %7.3f ms -> %7.1f MMat/s (%.1f GB/s)\n", ms, mmat_s, eff_gb);
    results.push_back({"cuda_polar3x3_1m", "CUDA Batched 3x3 Polar (F=RS)", "1M x 3x3 (SoA)", ms, mmat_s, "MMat/s"});
    cudaFree(dF); cudaFree(dR); cudaFree(dS);
  }

  // Write JSON
  std::ofstream out("rtx2070_oracle.json");
  out << "{\n";
  out << "  \"gpu\": \"" << prop.name << "\",\n";
  out << "  \"compute_cap\": \"" << prop.major << "." << prop.minor << "\",\n";
  out << "  \"vram_mb\": " << (int)(prop.totalGlobalMem / (1024 * 1024)) << ",\n";
  out << "  \"benchmarks\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    out << "    {\"key\":\"" << r.key << "\",\"label\":\"" << r.label
        << "\",\"size\":\"" << r.size << "\",\"ms\":" << r.ms
        << ",\"metric\":" << r.metric << ",\"unit\":\"" << r.unit << "\"}"
        << (i + 1 < results.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
  out.close();
  std::printf("\nSaved ground-truth JSON to rtx2070_oracle.json!\n");

  cusparseDestroy(cusparse);
  cusolverDnDestroy(cusolver);
  cublasDestroy(cublas);
  return 0;
}
