// ============================================================================
// wgGRAPH Extended — Dangling-Sink GPU PageRank, Label Propagation (LPA),
// Parallel k-Core Decomposition, Katz Centrality & GPU CSR Transpose!
//
// Strictly <= 16 KiB SMEM (2 KB total) and <= 8 storage buffers per entry point!
//   - pagerank_dangling_sum:       Per-WG df64 sum of rank[v] for sink nodes (out_deg==0)
//   - pagerank_dangling_finalize:  Finalizes dangling mass + effective teleportation on GPU!
//   - pagerank_pull_dangling:      Zero-sync GPU PageRank pull step reading GPU teleportation!
//   - lpa_step:                    Parallel Label Propagation community detection
//   - kcore_peel_step:             Double-buffered parallel k-core peeling step
//   - katz_step:                   Katz centrality iteration c_out = alpha * A*c_in + beta
//   - csr_transpose_count:         Pass 1: atomic target degree counts
//   - csr_transpose_fill:          Pass 2: atomic scatter into transposed CSR (+ optional 1/deg norm)
// ============================================================================

struct GraphExtParams {
  n_verts: u32,
  nnz: u32,
  param_u0: u32,  // k (k-core) | n_partials (finalize) | norm_mode (transpose: 0=copy, 1=1/out_deg)
  param_u1: u32,  // use_fma (0/1)
  alpha: f32,
  beta: f32,
  zero_guard: f32,
  _pad: f32,
}

@group(0) @binding(0) var<uniform> gp: GraphExtParams;
@group(0) @binding(1) var<storage, read> u_in0: array<u32>;         // row_ptr / out_row_ptr
@group(0) @binding(2) var<storage, read> u_in1: array<u32>;         // col_ind / labels_in / active_in
@group(0) @binding(3) var<storage, read> f_in0: array<f32>;         // edge_w / rank_in / c_in
@group(0) @binding(4) var<storage, read> f_in1: array<f32>;         // rank_in / dangling_info
@group(0) @binding(5) var<storage, read_write> f_out0: array<f32>;  // rank_out / c_out / partials / t_val
@group(0) @binding(6) var<storage, read_write> u_out0: array<u32>;  // labels_out / active_out / t_col_ind
@group(0) @binding(7) var<storage, read_write> a_out0: array<atomic<u32>>; // changed / counts / cursors
@group(0) @binding(8) var<storage, read> u_in2: array<u32>;         // t_row_ptr (transpose_fill)

var<workgroup> sm_hi: array<f32, 256>;
var<workgroup> sm_lo: array<f32, 256>;

fn two_sum_g(a: f32, b: f32, z0: f32) -> vec2<f32> {
  let s = (a + b) + z0;
  let bb = s - a;
  return vec2<f32>(s, (a - (s - bb)) + (b - bb));
}

fn df_add_g(a: vec2<f32>, b: vec2<f32>, z0: f32) -> vec2<f32> {
  let s = two_sum_g(a.x, b.x, z0);
  let t = two_sum_g(a.y, b.y, z0);
  let c = two_sum_g(s.x, s.y + t.x, z0);
  return two_sum_g(c.x, c.y + t.y, z0);
}

// 1A. Per-WG df64 sum of rank[v] for dangling sink vertices (out_row_ptr[v+1] == out_row_ptr[v])
//     u_in0 = out_row_ptr [N+1], f_in0 = rank_in [N], f_out0 = partials [2 * n_wg]
@compute @workgroup_size(256)
fn pagerank_dangling_sum(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let tid = lid.x;
  let stride = nwg.x * 256u;
  let n = gp.n_verts;
  let z0 = gp.zero_guard;

  var acc = vec2<f32>(0.0, 0.0);
  for (var v = wgid.x * 256u + tid; v < n; v = v + stride) {
    if (u_in0[v + 1u] == u_in0[v]) {
      acc = df_add_g(acc, vec2<f32>(f_in0[v], 0.0), z0);
    }
  }
  sm_hi[tid] = acc.x;
  sm_lo[tid] = acc.y;
  workgroupBarrier();

  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (tid < st) {
      let s = df_add_g(vec2<f32>(sm_hi[tid], sm_lo[tid]), vec2<f32>(sm_hi[tid + st], sm_lo[tid + st]), z0);
      sm_hi[tid] = s.x;
      sm_lo[tid] = s.y;
    }
    workgroupBarrier();
    st = st >> 1u;
  }
  if (tid == 0u) {
    f_out0[wgid.x * 2u] = sm_hi[0];
    f_out0[wgid.x * 2u + 1u] = sm_lo[0];
  }
}

// 1B. Finalize dangling mass & compute effective base teleportation on GPU (1 WG of 256)
//     param_u0 = n_partials, f_in0 = partials [2 * n_partials], f_out0 = info [2]:
//       info[0] = dangling_mass, info[1] = (1 - alpha + alpha * dangling_mass) / n_verts
@compute @workgroup_size(256)
fn pagerank_dangling_finalize(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let np = gp.param_u0;
  let z0 = gp.zero_guard;
  var acc = vec2<f32>(0.0, 0.0);
  for (var i = tid; i < np; i = i + 256u) {
    acc = df_add_g(acc, vec2<f32>(f_in0[i * 2u], f_in0[i * 2u + 1u]), z0);
  }
  sm_hi[tid] = acc.x;
  sm_lo[tid] = acc.y;
  workgroupBarrier();

  var st = 128u;
  loop {
    if (st == 0u) { break; }
    if (tid < st) {
      let s = df_add_g(vec2<f32>(sm_hi[tid], sm_lo[tid]), vec2<f32>(sm_hi[tid + st], sm_lo[tid + st]), z0);
      sm_hi[tid] = s.x;
      sm_lo[tid] = s.y;
    }
    workgroupBarrier();
    st = st >> 1u;
  }
  if (tid == 0u) {
    let dm = sm_hi[0] + sm_lo[0];
    f_out0[0] = dm;
    f_out0[1] = (1.0 - gp.alpha + gp.alpha * dm) / f32(max(gp.n_verts, 1u));
  }
}

// 1C. Zero-Sync GPU PageRank Pull Step with GPU-Computed Dangling Teleportation!
//     u_in0 = in_row_ptr, u_in1 = in_col_ind, f_in0 = in_weights, f_in1 = rank_in,
//     f_out0 = rank_out, u_in2 = bitcast dangling_info (or read from f_in1? No, pass dangling_info in f_in0? Wait: we only used 5 storage buffers!)
//     Wait: u_in0 (in_row_ptr), u_in1 (in_col_ind), f_in0 (in_weights), f_in1 (rank_in), f_out0 (rank_out), u_in2 (bitcast<u32>(dangling_info))!
@compute @workgroup_size(256)
fn pagerank_pull_dangling(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= gp.n_verts) { return; }
  let start = u_in0[v];
  let end = u_in0[v + 1u];
  var acc = 0.0;
  for (var e = start; e < end; e = e + 1u) {
    acc = fma(f_in0[e], f_in1[u_in1[e]], acc);
  }
  let base_eff = bitcast<f32>(u_in2[1]);
  f_out0[v] = base_eff + gp.alpha * acc;
}

// 2. Parallel Label Propagation Community Detection (LPA)
//    Each vertex adopts the most frequent neighbor label (tie-break: smallest label ID).
//    u_in0 = row_ptr, u_in1 = col_ind, u_in2 = labels_in, u_out0 = labels_out, a_out0 = changed[1]
@compute @workgroup_size(256)
fn lpa_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  let start = u_in0[u];
  let end = u_in0[u + 1u];
  let cur_lbl = u_in2[u];
  if (start == end) {
    u_out0[u] = cur_lbl;
    return;
  }

  var best_lbl = cur_lbl;
  var best_cnt: u32 = 0u;
  // Cap quadratic vote check for very high-degree hubs while staying exact on typical neighborhoods
  let scan_end = min(end, start + 256u);
  for (var e = start; e < scan_end; e = e + 1u) {
    let cand = u_in2[u_in1[e]];
    var cnt: u32 = 0u;
    for (var f = start; f < scan_end; f = f + 1u) {
      if (u_in2[u_in1[f]] == cand) { cnt = cnt + 1u; }
    }
    if (cnt > best_cnt || (cnt == best_cnt && cand < best_lbl)) {
      best_cnt = cnt;
      best_lbl = cand;
    }
  }
  u_out0[u] = best_lbl;
  if (best_lbl != cur_lbl) {
    atomicStore(&a_out0[0], 1u);
  }
}

// 3. Parallel k-Core Peeling Step (double-buffered, 100% race-free!)
//    param_u0 = target k; u_in0 = row_ptr, u_in1 = col_ind, u_in2 = active_in (0/1),
//    u_out0 = active_out (0/1), a_out0 = changed[1]
@compute @workgroup_size(256)
fn kcore_peel_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  if (u_in2[u] == 0u) {
    u_out0[u] = 0u;
    return;
  }
  let start = u_in0[u];
  let end = u_in0[u + 1u];
  var deg: u32 = 0u;
  for (var e = start; e < end; e = e + 1u) {
    deg = deg + select(0u, 1u, u_in2[u_in1[e]] != 0u);
  }
  if (deg < gp.param_u0) {
    u_out0[u] = 0u;
    atomicStore(&a_out0[0], 1u);
  } else {
    u_out0[u] = 1u;
  }
}

// 4. Katz Centrality Iteration: c_out[v] = alpha * sum_{e in row[v]} w[e]*c_in[col[e]] + beta
//    param_u0 = use_weights (0 = unweighted 1.0, 1 = f_in0 weights)
//    u_in0 = row_ptr, u_in1 = col_ind, f_in0 = edge_w, f_in1 = c_in, f_out0 = c_out
@compute @workgroup_size(256)
fn katz_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= gp.n_verts) { return; }
  let start = u_in0[v];
  let end = u_in0[v + 1u];
  var acc = 0.0;
  if (gp.param_u0 != 0u) {
    for (var e = start; e < end; e = e + 1u) {
      acc = fma(f_in0[e], f_in1[u_in1[e]], acc);
    }
  } else {
    for (var e = start; e < end; e = e + 1u) {
      acc = acc + f_in1[u_in1[e]];
    }
  }
  f_out0[v] = fma(gp.alpha, acc, gp.beta);
}

// 5A. GPU CSR Transpose Pass 1: count incoming edges per target column
//     nnz = gp.nnz; u_in1 = col_ind [nnz], a_out0 = col_counts [n_cols] (zero-initialized!)
@compute @workgroup_size(256)
fn csr_transpose_count(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e = gid.x;
  if (e >= gp.nnz) { return; }
  atomicAdd(&a_out0[u_in1[e]], 1u);
}

// 5B. GPU CSR Transpose Pass 2: scatter edges into transposed CSR
//     param_u0 = 0 (copy f_in0 values) | 1 (write 1 / out_deg[u] for PageRank!)
//     u_in0 = row_ptr [n_rows+1], u_in1 = col_ind [nnz], f_in0 = val_in [nnz],
//     u_in2 = t_row_ptr [n_cols+1], a_out0 = cursors [n_cols] (zero-initialized!),
//     u_out0 = t_col_ind [nnz], f_out0 = t_val [nnz]
@compute @workgroup_size(256)
fn csr_transpose_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  let u = gid.x;
  if (u >= gp.n_verts) { return; }
  let start = u_in0[u];
  let end = u_in0[u + 1u];
  let inv_deg = select(0.0, 1.0 / f32(end - start), end > start);
  for (var e = start; e < end; e = e + 1u) {
    let dst = u_in1[e];
    let pos = u_in2[dst] + atomicAdd(&a_out0[dst], 1u);
    u_out0[pos] = u;
    f_out0[pos] = select(f_in0[e], inv_deg, gp.param_u0 == 1u);
  }
}
