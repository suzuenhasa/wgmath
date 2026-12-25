// ============================================================================
// wgGRAPH — Portable Deadlock-Free GPU Graph Analytics (NVIDIA cuGraph Parity!)
//
// All kernels operate on standard CSR graphs (`rowPtr[N+1]`, `colInd[nnz]`, `weights[nnz]`):
//   - bfs_level_step:       Level-synchronous push BFS (atomicCAS, zero spinlocks!)
//   - sssp_relax_step:      Weighted SSSP (order-preserving IEEE-754 atomicMin on f32 >= 0!)
//   - pagerank_pull_step:   Pull-based PageRank step (race-free, dangling-safe!)
//   - cc_hook / cc_compress: Shiloach-Vishkin O(log V) Connected Components!
//   - triangle_jaccard_csr: Sorted-CSR set intersection (exact Triangle Count + Jaccard!)
// ============================================================================

struct GraphParams {
  n_verts: u32,
  nnz: u32,
  level: u32,
  _p0: u32,
  alpha: f32,       // PageRank damping factor (0.85)
  base_rank: f32,   // (1 - alpha) / n_verts
  _p1: f32,
  _p2: f32,
}

@group(0) @binding(0) var<uniform> gp: GraphParams;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_ind: array<u32>;
@group(0) @binding(3) var<storage, read> edge_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> state_a: array<atomic<u32>>; // dist / parent / tri_acc
@group(0) @binding(5) var<storage, read_write> state_b: array<u32>;         // parent_bfs / changed / out_u32
@group(0) @binding(6) var<storage, read_write> changed_flag: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> rank_in: array<f32>;
@group(0) @binding(8) var<storage, read_write> rank_out: array<f32>;

const INF_U32: u32 = 0xFFFFFFFFu;

// 1. Level-Synchronous BFS step: expands all vertices at `dist[u] == gp.level`
@compute @workgroup_size(256)
fn bfs_level_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  if (atomicLoad(&state_a[u]) != gp.level) { return; }

  let start = row_ptr[u];
  let end = row_ptr[u + 1u];
  let next_lvl = gp.level + 1u;
  var did_update = false;
  for (var e = start; e < end; e = e + 1u) {
    let v = col_ind[e];
    loop {
      let cur = atomicLoad(&state_a[v]);
      if (cur != INF_U32) { break; }
      let res = atomicCompareExchangeWeak(&state_a[v], INF_U32, next_lvl);
      if (res.exchanged) {
        state_b[v] = u; // predecessor
        did_update = true;
        break;
      }
      if (res.old_value != INF_U32) { break; }
    }
  }
  if (did_update) {
    atomicStore(&changed_flag[0], 1u);
  }
}

// 2. Weighted SSSP Relaxation step (non-negative weights w >= 0!)
//    IEEE-754 bitcast<u32>(f32) is strictly monotonic for all f32 >= 0 -> lock-free atomicMin!
@compute @workgroup_size(256)
fn sssp_relax_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  let du_bits = atomicLoad(&state_a[u]);
  if (du_bits == 0x7F800000u || du_bits == INF_U32) { return; } // +Inf
  let du = bitcast<f32>(du_bits);

  let start = row_ptr[u];
  let end = row_ptr[u + 1u];
  var did_update = false;
  for (var e = start; e < end; e = e + 1u) {
    let v = col_ind[e];
    let cand = du + edge_w[e];
    let cand_bits = bitcast<u32>(cand);
    let old_bits = atomicMin(&state_a[v], cand_bits);
    if (cand_bits < old_bits) {
      did_update = true;
    }
  }
  if (did_update) {
    atomicStore(&changed_flag[0], 1u);
  }
}

// 3A. Pull-based PageRank iteration (CSR holds incoming edges weighted by 1/out_deg[u])
@compute @workgroup_size(256)
fn pagerank_pull_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= gp.n_verts) { return; }
  let start = row_ptr[v];
  let end = row_ptr[v + 1u];
  var acc = 0.0;
  for (var e = start; e < end; e = e + 1u) {
    acc = fma(edge_w[e], rank_in[col_ind[e]], acc);
  }
  rank_out[v] = gp.base_rank + gp.alpha * acc;
}

// 3B. Warp-Coalesced SELL-32 PageRank iteration (row_ptr = slice_off, col_ind = sell_col, edge_w = sell_val!)
@compute @workgroup_size(256)
fn pagerank_sell32_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= gp.n_verts) { return; }
  let slice = v >> 5u;
  let lane = v & 31u;
  let k0 = row_ptr[slice];
  let k1 = row_ptr[slice + 1u];
  var acc = 0.0;
  for (var k = k0; k < k1; k = k + 1u) {
    let idx = (k << 5u) + lane;
    acc = fma(edge_w[idx], rank_in[col_ind[idx]], acc);
  }
  rank_out[v] = gp.base_rank + gp.alpha * acc;
}

// 4A. Shiloach-Vishkin Connected Components — Hook step
@compute @workgroup_size(256)
fn cc_hook(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  let pu = atomicLoad(&state_a[u]);
  let start = row_ptr[u];
  let end = row_ptr[u + 1u];
  var did_hook = false;
  for (var e = start; e < end; e = e + 1u) {
    let v = col_ind[e];
    let pv = atomicLoad(&state_a[v]);
    if (pu != pv) {
      let hi = max(pu, pv);
      let lo = min(pu, pv);
      let prev = atomicMin(&state_a[hi], lo);
      if (lo < prev) {
        did_hook = true;
      }
    }
  }
  if (did_hook) {
    atomicStore(&changed_flag[0], 1u);
  }
}

// 4B. Shiloach-Vishkin Connected Components — Pointer-Jumping Compress step
@compute @workgroup_size(256)
fn cc_compress(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  var p = atomicLoad(&state_a[u]);
  var pp = atomicLoad(&state_a[p]);
  if (p != pp) {
    // Bound pointer-jumping steps per dispatch for guaranteed termination
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
      p = pp;
      pp = atomicLoad(&state_a[p]);
      if (p == pp) { break; }
    }
    atomicStore(&state_a[u], p);
  }
}

// 5. Exact Triangle Counting & Edge Jaccard Similarity via Sorted-CSR Intersection!
//    Requires each vertex's neighbor list `col_ind[row_ptr[u]..row_ptr[u+1]]` to be sorted ascending.
//    Counts each triangle (u < v < w) ONCE -> exact global total in state_a[0], Jaccard per edge in rank_out[e]!
@compute @workgroup_size(256)
fn triangle_jaccard_csr(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  let u_start = row_ptr[u];
  let u_end = row_ptr[u + 1u];
  let deg_u = u_end - u_start;

  var local_tri: u32 = 0u;
  for (var e = u_start; e < u_end; e = e + 1u) {
    let v = col_ind[e];
    let v_start = row_ptr[v];
    let v_end = row_ptr[v + 1u];
    let deg_v = v_end - v_start;

    // Two-pointer sorted merge intersection of adj[u] and adj[v]
    var i = u_start;
    var j = v_start;
    var shared_cnt: u32 = 0u;
    var tri_gt_v: u32 = 0u;
    loop {
      if (i >= u_end || j >= v_end) { break; }
      let a = col_ind[i];
      let b = col_ind[j];
      if (a == b) {
        shared_cnt = shared_cnt + 1u;
        if (u < v && v < a) {
          tri_gt_v = tri_gt_v + 1u;
        }
        i = i + 1u;
        j = j + 1u;
      } else if (a < b) {
        i = i + 1u;
      } else {
        j = j + 1u;
      }
    }
    let uni = deg_u + deg_v - shared_cnt;
    rank_out[e] = select(0.0, f32(shared_cnt) / f32(uni), uni > 0u);
    local_tri = local_tri + tri_gt_v;
  }

  if (local_tri > 0u) {
    atomicAdd(&state_a[0], local_tri);
  }
}
