// ============================================================================
// RTX 2070 Native CUDA Oracle for M10 Extra Kernels:
//   1. CUDA Shiloach-Vishkin CC + Sorted-CSR Exact Triangle Count & Jaccard (4K V)
//   2. CUDA Morton 3D + Thrust Radix Sort + Karras (2012) LBVH Build (65,536 3D pts)
//   3. CUDA Exact Priority-Order LBVH k-NN (k=8, 65,536 x 65,536 3D)
// ============================================================================
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <set>

#define CHECK_CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

struct GpuTimer {
  cudaEvent_t a, b;
  GpuTimer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  void start() { cudaEventRecord(a); }
  double stop_ms() { cudaEventRecord(b); cudaEventSynchronize(b); float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms; }
};

// ---------------- 1. Shiloach-Vishkin CC + Triangles/Jaccard ----------------
__global__ void cc_hook_k(const uint32_t* rp, const uint32_t* ci, uint32_t* parent, int V) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= V) return;
  uint32_t pu = parent[u];
  for (uint32_t e = rp[u]; e < rp[u + 1]; ++e) {
    uint32_t pv = parent[ci[e]];
    if (pu != pv) {
      uint32_t hi = pu > pv ? pu : pv;
      uint32_t lo = pu < pv ? pu : pv;
      atomicMin(&parent[hi], lo);
    }
  }
}

__global__ void cc_compress_k(uint32_t* parent, int V) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= V) return;
  uint32_t p = parent[u];
  uint32_t pp = parent[p];
  for (int s = 0; s < 8 && p != pp; ++s) { p = pp; pp = parent[p]; }
  parent[u] = p;
}

__global__ void tri_jac_k(const uint32_t* rp, const uint32_t* ci, uint32_t* tri_acc, float* jac, int V) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= V) return;
  uint32_t us = rp[u], ue = rp[u + 1], du = ue - us;
  uint32_t local_tri = 0;
  for (uint32_t e = us; e < ue; ++e) {
    uint32_t v = ci[e], vs = rp[v], ve = rp[v + 1], dv = ve - vs;
    uint32_t i = us, j = vs, shared = 0;
    while (i < ue && j < ve) {
      uint32_t a = ci[i], b = ci[j];
      if (a == b) { shared++; if ((uint32_t)u < v && v < a) local_tri++; i++; j++; }
      else if (a < b) i++; else j++;
    }
    uint32_t uni = du + dv - shared;
    jac[e] = uni > 0 ? (float)shared / (float)uni : 0.0f;
  }
  if (local_tri) atomicAdd(tri_acc, local_tri);
}

// ---------------- 2 & 3. Karras (2012) LBVH + Exact k=8 k-NN ----------------
struct __align__(16) BvhNode {
  uint32_t left, right, parent, ready;
  float4 bmin, bmax;
};

__device__ __forceinline__ uint32_t expand10(uint32_t v) {
  v &= 0x3FFu;
  v = (v * 0x00010001u) & 0xFF0000FFu;
  v = (v * 0x00000101u) & 0x0F00F00Fu;
  v = (v * 0x00000011u) & 0xC30C30C3u;
  v = (v * 0x00000005u) & 0x49249249u;
  return v;
}

__global__ void morton_k(const float4* pts, uint32_t* keys, uint32_t* vals, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float4 p = pts[i];
  uint32_t ix = (uint32_t)(fminf(fmaxf(p.x, 0.0f), 0.999999f) * 1023.0f);
  uint32_t iy = (uint32_t)(fminf(fmaxf(p.y, 0.0f), 0.999999f) * 1023.0f);
  uint32_t iz = (uint32_t)(fminf(fmaxf(p.z, 0.0f), 0.999999f) * 1023.0f);
  keys[i] = (expand10(ix) << 2) | (expand10(iy) << 1) | expand10(iz);
  vals[i] = (uint32_t)i;
}

__global__ void init_leaves_k(const float4* pts, const uint32_t* vals, BvhNode* nodes, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  uint32_t orig = vals[i];
  float4 p = pts[orig];
  int leaf = (N - 1) + i;
  nodes[leaf].left = orig; nodes[leaf].right = (uint32_t)i;
  nodes[leaf].parent = 0xFFFFFFFFu; nodes[leaf].ready = 1u;
  nodes[leaf].bmin = make_float4(p.x, p.y, p.z, 0.0f);
  nodes[leaf].bmax = make_float4(p.x, p.y, p.z, 0.0f);
  if (i < N - 1) { nodes[i].parent = 0xFFFFFFFFu; nodes[i].ready = 0u; }
}

__device__ __forceinline__ int lcp_d(const uint32_t* keys, int i, int j, int N) {
  if (j < 0 || j >= N) return -1;
  uint32_t ki = keys[i], kj = keys[j];
  if (ki == kj) return 32 + __clz((uint32_t)i ^ (uint32_t)j);
  return __clz(ki ^ kj);
}

__global__ void karras_k(const uint32_t* keys, BvhNode* nodes, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N - 1) return;
  int d = (lcp_d(keys, i, i + 1, N) - lcp_d(keys, i, i - 1, N)) >= 0 ? 1 : -1;
  int dmin = lcp_d(keys, i, i - d, N);
  int lmax = 2;
  while (lcp_d(keys, i, i + lmax * d, N) > dmin) lmax <<= 1;
  int l = 0;
  for (int t = lmax >> 1; t > 0; t >>= 1) if (lcp_d(keys, i, i + (l + t) * d, N) > dmin) l += t;
  int j = i + l * d;
  int dnode = lcp_d(keys, i, j, N);
  int s = 0, step = (l + 1) >> 1;
  while (true) {
    if (lcp_d(keys, i, i + (s + step) * d, N) > dnode) s += step;
    if (step <= 1) break;
    step = (step + 1) >> 1;
  }
  int gamma = i + s * d + (d < 0 ? d : 0);
  int first = i < j ? i : j, last = i > j ? i : j;
  uint32_t lc = (first == gamma) ? (uint32_t)(N - 1 + gamma) : (uint32_t)gamma;
  uint32_t rc = (last == gamma + 1) ? (uint32_t)(N - 1 + gamma + 1) : (uint32_t)(gamma + 1);
  nodes[i].left = lc; nodes[i].right = rc;
  nodes[lc].parent = (uint32_t)i; nodes[rc].parent = (uint32_t)i;
}

__global__ void refit_atomic_k(BvhNode* nodes, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  uint32_t idx = nodes[(N - 1) + i].parent;
  while (idx != 0xFFFFFFFFu) {
    uint32_t old = atomicAdd(&nodes[idx].ready, 1u);
    if (old == 0u) return; // first child terminates; second child merges both!
    __threadfence();
    uint32_t lc = nodes[idx].left, rc = nodes[idx].right;
    float4 lbmin = nodes[lc].bmin, rbmin = nodes[rc].bmin;
    float4 lbmax = nodes[lc].bmax, rbmax = nodes[rc].bmax;
    nodes[idx].bmin = make_float4(fminf(lbmin.x, rbmin.x), fminf(lbmin.y, rbmin.y), fminf(lbmin.z, rbmin.z), 0.0f);
    nodes[idx].bmax = make_float4(fmaxf(lbmax.x, rbmax.x), fmaxf(lbmax.y, rbmax.y), fmaxf(lbmax.z, rbmax.z), 0.0f);
    __threadfence();
    idx = nodes[idx].parent;
  }
}

__device__ __forceinline__ float box_d2(float3 q, float4 bmin, float4 bmax) {
  float dx = fmaxf(fmaxf(bmin.x - q.x, 0.0f), q.x - bmax.x);
  float dy = fmaxf(fmaxf(bmin.y - q.y, 0.0f), q.y - bmax.y);
  float dz = fmaxf(fmaxf(bmin.z - q.z, 0.0f), q.z - bmax.z);
  return dx*dx + dy*dy + dz*dz;
}

__global__ void knn8_k(const BvhNode* __restrict__ nodes, const float4* __restrict__ queries, uint32_t* out_idx, float* out_d2, int N) {
  int qid = blockIdx.x * blockDim.x + threadIdx.x;
  if (qid >= N) return;
  float4 q4 = __ldg(&queries[qid]);
  float3 q = make_float3(q4.x, q4.y, q4.z);
  const uint32_t leaf_start = (uint32_t)(N - 1);
  float bd2[8]; uint32_t bid[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { bd2[i] = 1e30f; bid[i] = 0; }
  float wd2 = 1e30f; int ws = 0;

  uint32_t stk[64]; int top = 0; stk[top++] = 0u;
  while (top > 0) {
    uint32_t ni = stk[--top];
    const BvhNode nd = nodes[ni];
    if (box_d2(q, nd.bmin, nd.bmax) >= wd2) continue;
    if (ni >= leaf_start) {
      float dx = q.x - nd.bmin.x, dy = q.y - nd.bmin.y, dz = q.z - nd.bmin.z;
      float d2 = dx*dx + dy*dy + dz*dz;
      if (d2 < wd2) {
        bd2[ws] = d2; bid[ws] = nd.left;
        wd2 = bd2[0]; ws = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) if (bd2[j] > wd2) { wd2 = bd2[j]; ws = j; }
      }
    } else {
      uint32_t lc = nd.left, rc = nd.right;
      float dl = box_d2(q, nodes[lc].bmin, nodes[lc].bmax);
      float dr = box_d2(q, nodes[rc].bmin, nodes[rc].bmax);
      if (dl < dr) {
        if (dr < wd2 && top < 63) stk[top++] = rc;
        if (dl < wd2 && top < 63) stk[top++] = lc;
      } else {
        if (dl < wd2 && top < 63) stk[top++] = lc;
        if (dr < wd2 && top < 63) stk[top++] = rc;
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) { out_idx[qid * 8 + i] = bid[i]; out_d2[qid * 8 + i] = bd2[i]; }
}

int main() {
  GpuTimer timer;

  // 1. CC + Triangles on exact 4096-node 4-component K4-chain graph
  const int Vc = 4096;
  std::vector<uint32_t> rpC(Vc + 1, 0), ciC;
  for (int u = 0; u < Vc; ++u) {
    int grp = u & ~3;
    std::vector<uint32_t> nb;
    for (int v = grp; v < grp + 4; ++v) if (v != u) nb.push_back((uint32_t)v);
    int cs = u & ~1023;
    if ((u & 3) == 3 && u + 1 < cs + 1024) nb.push_back((uint32_t)(u + 1));
    if ((u & 3) == 0 && u > cs) nb.push_back((uint32_t)(u - 1));
    std::sort(nb.begin(), nb.end());
    for (auto v : nb) ciC.push_back(v);
    rpC[u + 1] = (uint32_t)ciC.size();
  }
  std::vector<uint32_t> hPar(Vc); for (int i = 0; i < Vc; ++i) hPar[i] = i;
  uint32_t *dRp, *dCi, *dPar, *dParInit, *dTri; float *dJac;
  CHECK_CUDA(cudaMalloc(&dRp, rpC.size() * 4));
  CHECK_CUDA(cudaMalloc(&dCi, ciC.size() * 4));
  CHECK_CUDA(cudaMalloc(&dPar, Vc * 4));
  CHECK_CUDA(cudaMalloc(&dParInit, Vc * 4));
  CHECK_CUDA(cudaMalloc(&dTri, 4));
  CHECK_CUDA(cudaMalloc(&dJac, ciC.size() * 4));
  CHECK_CUDA(cudaMemcpy(dRp, rpC.data(), rpC.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dCi, ciC.data(), ciC.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dParInit, hPar.data(), Vc * 4, cudaMemcpyHostToDevice));

  auto run_cc_tri = [&]() {
    cudaMemcpy(dPar, dParInit, Vc * 4, cudaMemcpyDeviceToDevice);
    cudaMemset(dTri, 0, 4);
    for (int s = 0; s < 10; ++s) {
      cc_hook_k<<<(Vc + 255) / 256, 256>>>(dRp, dCi, dPar, Vc);
      cc_compress_k<<<(Vc + 255) / 256, 256>>>(dPar, Vc);
    }
    tri_jac_k<<<(Vc + 255) / 256, 256>>>(dRp, dCi, dTri, dJac, Vc);
  };
  for (int w = 0; w < 5; ++w) run_cc_tri();
  CHECK_CUDA(cudaDeviceSynchronize());
  timer.start();
  for (int r = 0; r < 50; ++r) run_cc_tri();
  double msCcTri = timer.stop_ms() / 50.0;
  uint32_t hTri = 0; CHECK_CUDA(cudaMemcpy(&hTri, dTri, 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(hPar.data(), dPar, Vc * 4, cudaMemcpyDeviceToHost));
  std::set<uint32_t> comps(hPar.begin(), hPar.end());
  printf("CC_TRI ms=%.6f comps=%zu tri=%u\n", msCcTri, comps.size(), hTri);

  // 2 & 3. LBVH Build + Exact k=8 k-NN on 65,536 3D points
  const int N = 65536;
  std::vector<float4> hPts(N);
  uint32_t seed = 1337;
  auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (float)seed / 4294967296.0f; };
  for (int i = 0; i < N; ++i) hPts[i] = make_float4(rnd(), rnd(), rnd(), (float)i);
  float4 *dPts; uint32_t *dKeys, *dVals, *dKnnIdx; float *dKnnD2; BvhNode *dNodes;
  CHECK_CUDA(cudaMalloc(&dPts, N * sizeof(float4)));
  CHECK_CUDA(cudaMalloc(&dKeys, N * 4));
  CHECK_CUDA(cudaMalloc(&dVals, N * 4));
  CHECK_CUDA(cudaMalloc(&dNodes, (2 * N - 1) * sizeof(BvhNode)));
  CHECK_CUDA(cudaMalloc(&dKnnIdx, N * 8 * 4));
  CHECK_CUDA(cudaMalloc(&dKnnD2, N * 8 * 4));
  CHECK_CUDA(cudaMemcpy(dPts, hPts.data(), N * sizeof(float4), cudaMemcpyHostToDevice));

  auto run_lbvh = [&]() {
    morton_k<<<(N + 255) / 256, 256>>>(dPts, dKeys, dVals, N);
    thrust::sort_by_key(thrust::device_ptr<uint32_t>(dKeys), thrust::device_ptr<uint32_t>(dKeys + N), thrust::device_ptr<uint32_t>(dVals));
    init_leaves_k<<<(N + 255) / 256, 256>>>(dPts, dVals, dNodes, N);
    karras_k<<<(N + 254) / 256, 256>>>(dKeys, dNodes, N);
    refit_atomic_k<<<(N + 255) / 256, 256>>>(dNodes, N);
  };
  for (int w = 0; w < 5; ++w) run_lbvh();
  CHECK_CUDA(cudaDeviceSynchronize());
  timer.start();
  for (int r = 0; r < 20; ++r) run_lbvh();
  double msBuild = timer.stop_ms() / 20.0;
  printf("LBVH_BUILD ms=%.6f mpts=%.3f\n", msBuild, (N / (msBuild * 1e-3)) / 1e6);

  for (int w = 0; w < 5; ++w) knn8_k<<<(N + 255) / 256, 256>>>(dNodes, dPts, dKnnIdx, dKnnD2, N);
  CHECK_CUDA(cudaDeviceSynchronize());
  timer.start();
  for (int r = 0; r < 20; ++r) knn8_k<<<(N + 255) / 256, 256>>>(dNodes, dPts, dKnnIdx, dKnnD2, N);
  double msKnn = timer.stop_ms() / 20.0;
  printf("LBVH_KNN8 ms=%.6f mqs=%.3f\n", msKnn, (N / (msKnn * 1e-3)) / 1e6);
  return 0;
}
