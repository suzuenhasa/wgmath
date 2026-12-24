// oracle_m6.cu
// Real NVIDIA CUDA Ground-Truth Oracle — Milestone 6 Addendum (cuFFT + cuSOLVER syevd / gesvd)
// Measures on local RTX 2070 (sm_75):
//   - cuFFT 1D C2C Batched: 4096 x 1024, 1024 x 4096, 256 x 16384
//   - cuFFT 1D R2C Batched: 4096 x 1024 (exact Steppe DATES / audio spectrogram shape!)
//   - cuFFT 2D C2C:         1024 x 1024, 2048 x 2048
//   - cuFFT 1D Z2Z (FP64):  1024 x 1024 (reference for df64 1D FFT!)
//   - cuSOLVER Ssyevd:      1024 x 1024, 2048 x 2048 (SmartPCA / large symmetric eigen!)
//   - cuSOLVER Sgesvd:      1024 x 1024 (large SVD baseline for randomized gesvdr!)
//
// Build: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 oracle_m6.cu -lcufft -lcusolver -lcublas -o oracle_m6

#include <cuda_runtime.h>
#include <cufft.h>
#include <cusolverDn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while(0)
#define CHECK_CUFFT(x) do { cufftResult r = (x); if (r != CUFFT_SUCCESS) { \
  std::fprintf(stderr, "cuFFT error %s:%d: %d\n", __FILE__, __LINE__, (int)r); std::exit(1); } } while(0)
#define CHECK_CUSOLVER(x) do { cusolverStatus_t s = (x); if (s != CUSOLVER_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)s); std::exit(1); } } while(0)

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

static std::vector<float> make_sym(int n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> A((size_t)n * n, 0.0f);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i <= j; ++i) {
      float v = dist(rng) / std::sqrt((float)n);
      A[(size_t)j * n + i] = v;
      A[(size_t)i * n + j] = v;
    }
    A[(size_t)j * n + j] += 2.0f;
  }
  return A;
}

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== RTX 2070 CUDA M6 ORACLE (cuFFT + cuSOLVER syevd/gesvd) ===\n");
  std::printf("GPU: %s (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

  cusolverDnHandle_t cusolver;
  CHECK_CUSOLVER(cusolverDnCreate(&cusolver));
  GpuTimer timer;
  std::vector<BenchEntry> results;

  // 1. cuFFT 1D C2C Batched: 4096 x 1024 (4.19M complex), 1024 x 4096 (4.19M complex)
  for (auto cfg : std::vector<std::pair<int,int>>{{1024, 4096}, {4096, 1024}}) {
    int N = cfg.first, B = cfg.second;
    size_t elems = (size_t)N * B;
    cufftComplex *dIn, *dOut;
    CHECK_CUDA(cudaMalloc(&dIn, elems * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMalloc(&dOut, elems * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMemset(dIn, 0, elems * sizeof(cufftComplex)));
    cufftHandle plan;
    CHECK_CUFFT(cufftPlan1d(&plan, N, CUFFT_C2C, B));
    for (int w = 0; w < 5; ++w) CHECK_CUFFT(cufftExecC2C(plan, dIn, dOut, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 40;
    timer.start();
    for (int i = 0; i < iters; ++i) CHECK_CUFFT(cufftExecC2C(plan, dIn, dOut, CUFFT_FORWARD));
    double ms = timer.stop_ms() / iters;
    double gflops = (5.0 * N * std::log2((double)N) * B / (ms * 1e-3)) / 1e9;
    std::string key = "cufft_c2c_" + std::to_string(N) + "x" + std::to_string(B);
    std::string sz  = std::to_string(N) + " x " + std::to_string(B);
    std::printf("[cuFFT]    1D C2C %4d x %4d:         %7.3f ms -> %7.1f GFLOPS\n", N, B, ms, gflops);
    results.push_back({key, "cuFFT 1D C2C Batched", sz, ms, gflops, "GFLOPS"});
    cufftDestroy(plan); cudaFree(dIn); cudaFree(dOut);
  }

  // 2. cuFFT 1D R2C Batched: 4096 x 1024 (DATES / Spectrogram!)
  {
    int N = 4096, B = 1024;
    cufftReal *dIn;
    cufftComplex *dOut;
    CHECK_CUDA(cudaMalloc(&dIn, (size_t)N * B * sizeof(cufftReal)));
    CHECK_CUDA(cudaMalloc(&dOut, (size_t)(N / 2 + 1) * B * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMemset(dIn, 0, (size_t)N * B * sizeof(cufftReal)));
    cufftHandle plan;
    CHECK_CUFFT(cufftPlan1d(&plan, N, CUFFT_R2C, B));
    for (int w = 0; w < 5; ++w) CHECK_CUFFT(cufftExecR2C(plan, dIn, dOut));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 40;
    timer.start();
    for (int i = 0; i < iters; ++i) CHECK_CUFFT(cufftExecR2C(plan, dIn, dOut));
    double ms = timer.stop_ms() / iters;
    double gflops = (2.5 * N * std::log2((double)N) * B / (ms * 1e-3)) / 1e9;
    std::printf("[cuFFT]    1D R2C 4096 x 1024:         %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
    results.push_back({"cufft_r2c_4096x1024", "cuFFT 1D R2C Batched", "4096 x 1024", ms, gflops, "GFLOPS"});
    cufftDestroy(plan); cudaFree(dIn); cudaFree(dOut);
  }

  // 3. cuFFT 2D C2C: 1024x1024
  {
    int N = 1024;
    size_t elems = (size_t)N * N;
    cufftComplex *dIn, *dOut;
    CHECK_CUDA(cudaMalloc(&dIn, elems * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMalloc(&dOut, elems * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMemset(dIn, 0, elems * sizeof(cufftComplex)));
    cufftHandle plan;
    CHECK_CUFFT(cufftPlan2d(&plan, N, N, CUFFT_C2C));
    for (int w = 0; w < 5; ++w) CHECK_CUFFT(cufftExecC2C(plan, dIn, dOut, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 40;
    timer.start();
    for (int i = 0; i < iters; ++i) CHECK_CUFFT(cufftExecC2C(plan, dIn, dOut, CUFFT_FORWARD));
    double ms = timer.stop_ms() / iters;
    double gflops = (5.0 * N * N * std::log2((double)N * N) / (ms * 1e-3)) / 1e9;
    std::printf("[cuFFT]    2D C2C 1024 x 1024:         %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
    results.push_back({"cufft_2d_1024", "cuFFT 2D C2C", "1024x1024", ms, gflops, "GFLOPS"});
    cufftDestroy(plan); cudaFree(dIn); cudaFree(dOut);
  }

  // 4. cuFFT 1D Z2Z (FP64): 1024 x 1024 (oracle for df64 1D FFT!)
  {
    int N = 1024, B = 1024;
    size_t elems = (size_t)N * B;
    cufftDoubleComplex *dIn, *dOut;
    CHECK_CUDA(cudaMalloc(&dIn, elems * sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dOut, elems * sizeof(cufftDoubleComplex)));
    CHECK_CUDA(cudaMemset(dIn, 0, elems * sizeof(cufftDoubleComplex)));
    cufftHandle plan;
    CHECK_CUFFT(cufftPlan1d(&plan, N, CUFFT_Z2Z, B));
    for (int w = 0; w < 5; ++w) CHECK_CUFFT(cufftExecZ2Z(plan, dIn, dOut, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 30;
    timer.start();
    for (int i = 0; i < iters; ++i) CHECK_CUFFT(cufftExecZ2Z(plan, dIn, dOut, CUFFT_FORWARD));
    double ms = timer.stop_ms() / iters;
    double gflops = (5.0 * N * std::log2((double)N) * B / (ms * 1e-3)) / 1e9;
    std::printf("[cuFFT]    1D Z2Z (FP64) 1024 x 1024:  %7.3f ms -> %7.1f GFLOPS\n", ms, gflops);
    results.push_back({"cufft_z2z_1024x1024", "cuFFT 1D Z2Z (FP64)", "1024 x 1024", ms, gflops, "GFLOPS"});
    cufftDestroy(plan); cudaFree(dIn); cudaFree(dOut);
  }

  // 5. cuSOLVER Ssyevd: 1024x1024 & 2048x2048 (Full Symmetric Eigen — SmartPCA baseline!)
  for (int N : {1024, 2048}) {
    auto hA = make_sym(N, 1234 + N);
    size_t sz = (size_t)N * N * sizeof(float);
    float *dOrig, *dA, *dW, *dWork;
    int *dInfo;
    CHECK_CUDA(cudaMalloc(&dOrig, sz));
    CHECK_CUDA(cudaMalloc(&dA, sz));
    CHECK_CUDA(cudaMalloc(&dW, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dOrig, hA.data(), sz, cudaMemcpyHostToDevice));
    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnSsyevd_bufferSize(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, N, dA, N, dW, &lwork));
    CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSsyevd(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, N, dA, N, dW, dWork, lwork, dInfo));
    CHECK_CUDA(cudaDeviceSynchronize());
    int info = -1; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
    int iters = (N == 2048) ? 4 : 8;
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSsyevd(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, N, dA, N, dW, dWork, lwork, dInfo));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    std::printf("[cuSOLVER] Ssyevd (SymEigen) %4dx%4d: %7.3f ms (info=%d)\n", N, N, ms, info);
    results.push_back({"cusolver_syevd_" + std::to_string(N), "cuSOLVER Ssyevd (Full SymEigen)", std::to_string(N)+"x"+std::to_string(N), ms, ms, "ms"});
    cudaFree(dOrig); cudaFree(dA); cudaFree(dW); cudaFree(dWork); cudaFree(dInfo);
  }

  // 6. cuSOLVER Sgesvd: 1024x1024 (Dense SVD baseline for Randomized SVD gesvdr!)
  {
    int N = 1024;
    auto hA = make_sym(N, 9999);
    size_t sz = (size_t)N * N * sizeof(float);
    float *dOrig, *dA, *dS, *dU, *dVT, *dWork, *dRwork;
    int *dInfo;
    CHECK_CUDA(cudaMalloc(&dOrig, sz));
    CHECK_CUDA(cudaMalloc(&dA, sz));
    CHECK_CUDA(cudaMalloc(&dS, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dU, sz));
    CHECK_CUDA(cudaMalloc(&dVT, sz));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(dOrig, hA.data(), sz, cudaMemcpyHostToDevice));
    int lwork = 0;
    CHECK_CUSOLVER(cusolverDnSgesvd_bufferSize(cusolver, N, N, &lwork));
    CHECK_CUDA(cudaMalloc(&dWork, (size_t)lwork * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dRwork, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
    CHECK_CUSOLVER(cusolverDnSgesvd(cusolver, 'A', 'A', N, N, dA, N, dS, dU, N, dVT, N, dWork, lwork, dRwork, dInfo));
    CHECK_CUDA(cudaDeviceSynchronize());
    int iters = 3;
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      CHECK_CUDA(cudaMemcpy(dA, dOrig, sz, cudaMemcpyDeviceToDevice));
      CHECK_CUDA(cudaDeviceSynchronize());
      timer.start();
      CHECK_CUSOLVER(cusolverDnSgesvd(cusolver, 'A', 'A', N, N, dA, N, dS, dU, N, dVT, N, dWork, lwork, dRwork, dInfo));
      total_ms += timer.stop_ms();
    }
    double ms = total_ms / iters;
    std::printf("[cuSOLVER] Sgesvd (Dense SVD) 1024x1024:%7.3f ms\n", ms);
    results.push_back({"cusolver_gesvd_1024", "cuSOLVER Sgesvd (Dense SVD)", "1024x1024", ms, ms, "ms"});
    cudaFree(dOrig); cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(dWork); cudaFree(dRwork); cudaFree(dInfo);
  }

  std::ofstream out("rtx2070_oracle_m6.json");
  out << "{\n  \"gpu\": \"" << prop.name << "\",\n  \"benchmarks\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    out << "    {\"key\":\"" << r.key << "\",\"label\":\"" << r.label
        << "\",\"size\":\"" << r.size << "\",\"ms\":" << r.ms
        << ",\"metric\":" << r.metric << ",\"unit\":\"" << r.unit << "\"}"
        << (i + 1 < results.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
  out.close();
  cusolverDnDestroy(cusolver);
  return 0;
}
