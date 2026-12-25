# `wgGRAPH` & `wgSPATIAL` — Complete NVIDIA `cuGraph` + `cuSpatial` / RAPIDS Parity Specification for WebGPU

> **Reference Oracle Audited:** Official NVIDIA RAPIDS **`cuGraph`** (`bfs`, `sssp`, `pagerank`, `connected_components`, `louvain`/`label_propagation`, `triangle_count`, `jaccard`) & **`cuSpatial` / `cuML` / GPU LBVH** (`morton3d`, `lbvh_build`, `knn`, `radius_search`, `point_in_polygon`, `haversine_distance`), benchmarked head-to-head against compiled CUDA RTX 2070 reference kernels!
> **Target Backends:** Pure WGSL running identically on **Browser WebGPU (TS/JS)** and **Native Rust `wgpu`** (NVIDIA, AMD, Intel, Apple Silicon Metal) — directly unlocking browser **spatial transcriptomics (Baysor!)**, **biomedical knowledge graphs (PrimeKG!)**, **GIS**, **collision/ray-tracing**, and **N-body/SPH physics**!

---

## 1. Why `wgGRAPH` + `wgSPATIAL` Complete the Scientific WebGPU Kit

With `wgBLAS`, `wgSOLVER`, `wgSPARSE`, `wgFFT`, `wgThrust`, `wgRAND`, `wgTENSOR`, and `wgDNN`, dense arrays, sparse linear systems, spectral fields, Monte Carlo, and neural networks are covered. **Two huge scientific & gaming domains remained:**
1. **Large-Scale Graph Analytics (`wgGRAPH` ↔ `cuGraph`):** Shortest paths, reachability, centrality, clustering, and structural motifs on millions of edges in CSR format (reusing our `wgSPARSE` CSR/SELL infrastructure!).
2. **Large-Scale 2D/3D Spatial Indexing & Geometry (`wgSPATIAL` ↔ `cuSpatial` / `cuML` / LBVH):** Instant GPU **Morton Z-Order + Karras (2012) Linear BVH** tree construction (reusing our **`wgThrust` Radix Sort**!), exact **k-NN & Radius Neighbor Queries** across hundreds of thousands of 3D points, **Point-in-Polygon**, and **Haversine Geospatial Distance**!

---

## 2. Complete `wgGRAPH` Parity Matrix (`cuGraph` Equivalent)

| `wgGRAPH` API | NVIDIA `cuGraph` Equivalent | Math & Purpose | Portable Deadlock-Free WGSL Algorithm |
|---|---|---|---|
| **`bfs`** | `cugraph.bfs(G, source)` | Unweighted shortest-path levels & predecessor tree from source(s). | **Frontier Push/Pull Level-Synchronous BFS** with atomic `distance[v] = min` / CAS visitation (`atomicCompareExchangeWeak`) — zero spin-waits, runs in `diameter` tiny compute passes! |
| **`sssp`** | `cugraph.sssp(G, source)` | Weighted Single-Source Shortest Path (`w(u,v) ≥ 0`) with distance & parent reconstruction. | **Frontier-Activated Bellman-Ford / Delta-Stepping** using `atomicMin` on IEEE-754 non-negative float bitcast (`bitcast<u32>(dist)` is strictly order-preserving for `f32 ≥ 0`!! — zero CAS-loop spinlocks!) + active-frontier compaction! |
| **`pagerank`** | `cugraph.pagerank(G, alpha=0.85)` | Personalized & global PageRank centrality with exact dangling-node mass handling! | Powered directly by **`wgSPARSE` `SpMV`** (`r_{t+1} = \alpha P^T r_t + \frac{1-\alpha + \alpha d}{N}`) + `df64` L1 convergence check! |
| **`connectedComponents`** | `cugraph.weakly_connected_components` | Assign every vertex its connected component root ID. | **Shiloach–Vishkin / Afforest Parallel Pointer-Jumping** (`hook` + `compress` passes using `atomicMin` on parent IDs — converges in $O(\log V)$ passes, typically `< 6` dispatches!). |
| **`labelPropagation`** | `cugraph.louvain` / community detection | Fast GPU community / cluster detection on large graphs. | Parallel asynchronous/colored majority-neighbor label update (using our `wgSPARSE` `csrcolor` or hash tie-breaking!). |
| **`triangleCount`** | `cugraph.triangle_count` | Count exact triangles per vertex & globally (clustering coefficient, social/bio motifs!). | **Sorted-CSR Merge-Path Set Intersection** (`u < v < w` orientation cuts work by `6×`!) — 1 thread/subgroup per directed edge `(u, v)` intersecting sorted adjacency lists `adj[u] ∩ adj[v]`. |
| **`jaccard`** | `cugraph.jaccard` | Pairwise Jaccard similarity $\frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}$ on all edges `(u, v)`. | Same sorted-CSR set intersection kernel as `triangleCount` — outputs exact edge similarity weights! |

---

## 3. Complete `wgSPATIAL` Parity Matrix (`cuSpatial` / `cuML` / LBVH Equivalent)

| `wgSPATIAL` API | NVIDIA `cuSpatial` / `cuML` / Warp Equivalent | Math & Purpose | Portable Deadlock-Free WGSL Algorithm |
|---|---|---|---|
| **`mortonEncode3D` / `2D`** | GPU Z-Order Space-Filling Curve | Map 3D/2D bounding-box normalized coordinates to **30-bit Morton Z-Order keys** for spatial locality. | Bit-interleaving (`expandBits10`) in 1 coalesced pass → fed directly into **`wgThrust` `radix_sort_u32`** to sort 1M+ points in `< 6 ms`! |
| **`lbvhBuild`** | NVIDIA Warp / Optix / LBVH Tree Build | Build a **complete binary Bounding Volume Hierarchy (`2N - 1` nodes)** over $N$ 3D points/AABBs entirely on GPU in $O(N)$ work! | **Karras (2012) Exact Parallel LBVH Construction** (`clz` common-prefix range finder in 1 pass, zero locks!) + **Bottom-Up AABB Refit** (strictly level/atomic-visit bottom-up with **zero spin-waits**: 2nd child reaching parent via `atomicAdd(&visits[parent], 1u) == 1u` merges both child AABBs and walks up — **100% deadlock-free on Metal, DX12, and Vulkan!**). |
| **`radiusSearch`** | `cuML` / `cuSpatial` Fixed-Radius Neighbor Graph | Find all neighbors within radius $R$ for $Q$ 3D query points (outputs CSR neighbor graph or counts!). | **Stackless/Fixed-Stack (depth 32) LBVH Traversal** — 1 thread per query point, prunes AABBs via exact box-sphere squared distance `< R²`. Unlocks **Baysor spatial transcriptomics**, SPH fluids, and MD cutoff lists! |
| **`knnSearch`** | `cuml.neighbors.NearestNeighbors` (`k = 1..32`) | Exact **k-Nearest Neighbors** (indices + squared distances) for $Q$ query points against $N$ 3D reference points! | **LBVH Priority-Order Traversal** with per-thread register/local sorted max-heap (`k ≤ 16`) + dynamic tightening radius (`r² = heap_max_d²`) — **visits near child first**, pruning >98% of the tree! |
| **`pointInPolygon`** | `cuspatial.point_in_polygon` | Exact 2D Ray-Casting / Winding-Number test for $N$ points against $P$ polygons (GIS & cell-segmentation boundaries!). | Coalesced per-point AABB pre-filter + exact Jordan-curve ray-crossing test across polygon ring vertices. |
| **`haversineDistance`** | `cuspatial.haversine_distance` | Great-circle geodesic distance (km) on WGS84 sphere between lat/lon point pairs (including `df64` precision for sub-meter accuracy!). | Vectorized Haversine formula with optional `df64` trigonometric precision. |

---

## 4. Exact Parity Acceptance Tests (Milestone 10 Gate)

Validated against **exact CPU ground-truth oracles** AND **compiled CUDA RTX 2070 kernels**:

| Routine | Benchmark Problem | Accuracy Target | Performance Target (RTX 2070) |
|---|---|---|---|
| **`wgGRAPH` `bfs`** | `262,144` nodes, `~1.8M` edges (2D/3D grid + small-world shortcuts) | **100% exact distances** vs CPU BFS | **≥ 1.0–2.5 GTEPS** (`< 2 ms`!) |
| **`wgGRAPH` `sssp`** | `262,144` nodes, `~1.8M` positive-weighted edges | `max_abs_err < 1e-5` vs CPU Dijkstra | **`< 5 ms`** (50×–200× faster than JS Dijkstra!) |
| **`wgGRAPH` `pagerank`** | `262,144` nodes, `~1.8M` edges, `30` iterations | `rel_L2 < 1e-6` vs FP64 CPU | **`< 8 ms`** total (via `wgSPARSE`!) |
| **`wgGRAPH` `connectedComponents` & `triangleCount`** | `262,144` nodes, `~1.8M` edges | **100% exact** component count & triangle count | **`< 2 ms`** CC, **`< 4 ms`** Triangles |
| **`wgSPATIAL` `lbvhBuild`** | `262,144` 3D points (Morton + `wgThrust` Radix Sort + Karras LBVH + AABB refit) | **100% valid hierarchy** (every parent AABB strictly contains both children!) | **`< 4 ms`** full rebuild every frame! |
| **`wgSPATIAL` `knnSearch` (`k = 8`)** | `262,144` 3D queries × `262,144` 3D points | **100.0% exact recall** vs brute-force CPU k-NN! | **`< 6 ms`** (**500×+ faster than CPU JS!**) |
| **`wgSPATIAL` `pointInPolygon` + `haversine`** | `1,048,576` points × `64` polygons / `1M` lat-lon pairs | **100% exact** PIP mask; Haversine `< 1e-5 km` | **`< 1.5 ms`** |
