// ============================================================================
// wgSPATIAL Extended — Radius CSR Neighbor Lists, k=32 LBVH k-NN,
// Arbitrary-Dimension (D=1..128) Exact k-NN, Multi-Polygon with Holes,
// & True Ellipsoidal WGS-84 Vincenty Geodesic Distance!
//
// Strictly 0 B SMEM and <= 8 storage buffers per entry point!
//   - lbvh_radius_fill:       Pass 2 CSR neighbor-list emission after lbvh_radius_count + scan
//   - lbvh_knn32_query:       Exact priority-order LBVH k-NN for k = 1..32
//   - knn_nd_exact:           Exact Euclidean k-NN (D = 1..128, k = 1..32) for Gaia/embeddings!
//   - point_in_multipolygon:  Multi-polygon with holes via CSR ring & polygon offsets!
//   - wgs84_vincenty_km:      True WGS-84 ellipsoidal Vincenty inverse geodesic!
// ============================================================================

struct SpatialExtParams {
  p0: u32, // n_pts / n_polys
  p1: u32, // n_queries / n_rings
  p2: u32, // k_nn (1..32) / n_verts
  p3: u32, // dim (1..128) / max_out
  f0: f32, // radius_sq
  f1: f32,
  f2: f32,
  f3: f32,
}

struct BvhNodeExt {
  left: u32,
  right: u32,
  parent: u32,
  ready: u32,
  bmin: vec4<f32>,
  bmax: vec4<f32>,
}

@group(0) @binding(0) var<uniform> sp: SpatialExtParams;
@group(0) @binding(1) var<storage, read> nodes: array<BvhNodeExt>;
@group(0) @binding(2) var<storage, read> queries_v4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> u_in0: array<u32>;
@group(0) @binding(4) var<storage, read> u_in1: array<u32>;
@group(0) @binding(5) var<storage, read> f_in0: array<f32>;
@group(0) @binding(6) var<storage, read> f_in1: array<f32>;
@group(0) @binding(7) var<storage, read_write> u_out0: array<u32>;
@group(0) @binding(8) var<storage, read_write> f_out0: array<f32>;

fn box_pt_d2(p: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> f32 {
  let d = max(max(bmin - p, vec3<f32>(0.0)), p - bmax);
  return dot(d, d);
}

// 1. LBVH Fixed-Radius CSR Neighbor List Fill (Pass 2 after lbvh_radius_count + exclusive scan)
//    p0 = n_pts, p1 = n_queries, p3 = max_out_len, f0 = radius_sq
//    nodes, queries_v4, u_in0 = offsets [n_queries + 1], u_out0 = nbr_idx, f_out0 = nbr_d2
@compute @workgroup_size(256)
fn lbvh_radius_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qid = gid.x;
  if (qid >= sp.p1) { return; }
  let q = queries_v4[qid].xyz;
  let r2 = sp.f0;
  let leaf_start = sp.p0 - 1u;
  let out_base = u_in0[qid];
  let out_lim = min(u_in0[qid + 1u], sp.p3);
  var write_pos = out_base;

  var stack: array<u32, 64>;
  var top: i32 = 0;
  stack[0] = 0u;
  top = 1;

  loop {
    if (top <= 0) { break; }
    top = top - 1;
    let node_idx = stack[u32(top)];
    let nd = nodes[node_idx];
    if (box_pt_d2(q, nd.bmin.xyz, nd.bmax.xyz) > r2) { continue; }
    if (node_idx >= leaf_start) {
      let diff = q - nd.bmin.xyz;
      let d2 = dot(diff, diff);
      if (d2 <= r2 && write_pos < out_lim) {
        u_out0[write_pos] = nd.left;
        f_out0[write_pos] = d2;
        write_pos = write_pos + 1u;
      }
    } else {
      if (top < 62) {
        stack[u32(top)] = nd.right; top = top + 1;
        stack[u32(top)] = nd.left;  top = top + 1;
      }
    }
  }
}

// 2. Exact Priority-Order LBVH k-NN for k = 1..32!
//    p0 = n_pts, p1 = n_queries, p2 = k_nn (1..32)
//    nodes, queries_v4, u_out0 = knn_idx [n_queries * k], f_out0 = knn_d2 [n_queries * k]
@compute @workgroup_size(256)
fn lbvh_knn32_query(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qid = gid.x;
  if (qid >= sp.p1) { return; }
  let q = queries_v4[qid].xyz;
  let k = clamp(sp.p2, 1u, 32u);
  let leaf_start = sp.p0 - 1u;

  var best_d2: array<f32, 32>;
  var best_id: array<u32, 32>;
  for (var i = 0u; i < 32u; i = i + 1u) {
    best_d2[i] = 1e30;
    best_id[i] = 0u;
  }
  var worst_d2 = 1e30;
  var worst_slot: u32 = 0u;

  var stack: array<u32, 64>;
  var top: i32 = 0;
  stack[0] = 0u;
  top = 1;

  loop {
    if (top <= 0) { break; }
    top = top - 1;
    let node_idx = stack[u32(top)];
    let nd = nodes[node_idx];
    if (box_pt_d2(q, nd.bmin.xyz, nd.bmax.xyz) >= worst_d2) { continue; }

    if (node_idx >= leaf_start) {
      let diff = q - nd.bmin.xyz;
      let d2 = dot(diff, diff);
      if (d2 < worst_d2) {
        best_d2[worst_slot] = d2;
        best_id[worst_slot] = nd.left;
        var wd = best_d2[0];
        var ws: u32 = 0u;
        for (var j = 1u; j < k; j = j + 1u) {
          if (best_d2[j] > wd) { wd = best_d2[j]; ws = j; }
        }
        worst_d2 = wd;
        worst_slot = ws;
      }
    } else {
      let lc = nd.left;
      let rc = nd.right;
      let dl = box_pt_d2(q, nodes[lc].bmin.xyz, nodes[lc].bmax.xyz);
      let dr = box_pt_d2(q, nodes[rc].bmin.xyz, nodes[rc].bmax.xyz);
      if (dl < dr) {
        if (dr < worst_d2 && top < 63) { stack[u32(top)] = rc; top = top + 1; }
        if (dl < worst_d2 && top < 63) { stack[u32(top)] = lc; top = top + 1; }
      } else {
        if (dl < worst_d2 && top < 63) { stack[u32(top)] = lc; top = top + 1; }
        if (dr < worst_d2 && top < 63) { stack[u32(top)] = rc; top = top + 1; }
      }
    }
  }

  for (var i = 1u; i < k; i = i + 1u) {
    let kd = best_d2[i];
    let ki = best_id[i];
    var j = i32(i) - 1;
    loop {
      if (j < 0 || best_d2[u32(j)] <= kd) { break; }
      best_d2[u32(j + 1)] = best_d2[u32(j)];
      best_id[u32(j + 1)] = best_id[u32(j)];
      j = j - 1;
    }
    best_d2[u32(j + 1)] = kd;
    best_id[u32(j + 1)] = ki;
  }

  let out_base = qid * k;
  for (var i = 0u; i < k; i = i + 1u) {
    u_out0[out_base + i] = best_id[i];
    f_out0[out_base + i] = best_d2[i];
  }
}

// 3. Exact High-Dimensional Euclidean k-NN (D = 1..128, k = 1..32)
//    p0 = n_pts, p1 = n_queries, p2 = k_nn (1..32), p3 = dim (1..128)
//    f_in0 = ref_pts [n_pts * dim], f_in1 = query_pts [n_queries * dim],
//    u_out0 = knn_idx [n_queries * k], f_out0 = knn_d2 [n_queries * k]
@compute @workgroup_size(256)
fn knn_nd_exact(@builtin(global_invocation_id) gid: vec3<u32>) {
  let qid = gid.x;
  if (qid >= sp.p1) { return; }
  let n_pts = sp.p0;
  let k = clamp(sp.p2, 1u, 32u);
  let dim = clamp(sp.p3, 1u, 128u);

  var q_vec: array<f32, 128>;
  let q_off = qid * dim;
  for (var d = 0u; d < dim; d = d + 1u) { q_vec[d] = f_in1[q_off + d]; }

  var best_d2: array<f32, 32>;
  var best_id: array<u32, 32>;
  for (var i = 0u; i < 32u; i = i + 1u) { best_d2[i] = 1e30; best_id[i] = 0u; }
  var worst_d2 = 1e30;
  var worst_slot: u32 = 0u;

  for (var p = 0u; p < n_pts; p = p + 1u) {
    let p_off = p * dim;
    var d2 = 0.0;
    for (var d = 0u; d < dim; d = d + 1u) {
      let diff = q_vec[d] - f_in0[p_off + d];
      d2 = fma(diff, diff, d2);
    }
    if (d2 < worst_d2) {
      best_d2[worst_slot] = d2;
      best_id[worst_slot] = p;
      var wd = best_d2[0];
      var ws: u32 = 0u;
      for (var j = 1u; j < k; j = j + 1u) {
        if (best_d2[j] > wd) { wd = best_d2[j]; ws = j; }
      }
      worst_d2 = wd;
      worst_slot = ws;
    }
  }

  for (var i = 1u; i < k; i = i + 1u) {
    let kd = best_d2[i];
    let ki = best_id[i];
    var j = i32(i) - 1;
    loop {
      if (j < 0 || best_d2[u32(j)] <= kd) { break; }
      best_d2[u32(j + 1)] = best_d2[u32(j)];
      best_id[u32(j + 1)] = best_id[u32(j)];
      j = j - 1;
    }
    best_d2[u32(j + 1)] = kd;
    best_id[u32(j + 1)] = ki;
  }

  let out_base = qid * k;
  for (var i = 0u; i < k; i = i + 1u) {
    u_out0[out_base + i] = best_id[i];
    f_out0[out_base + i] = best_d2[i];
  }
}

// 4. Multi-Polygon with Holes Point-in-Polygon (even-odd across all rings per polygon!)
//    p0 = n_pts, p1 = n_polys
//    f_in0 = pts [2 * n_pts] (x, y), f_in1 = verts [2 * total_verts] (x, y),
//    u_in0 = poly_ring_off [n_polys + 1], u_in1 = ring_vert_off [n_rings + 1],
//    u_out0 = inside [n_pts * n_polys] (0 or 1)
@compute @workgroup_size(256)
fn point_in_multipolygon(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n_pts = sp.p0;
  let n_polys = sp.p1;
  if (i >= n_pts) { return; }

  let px = f_in0[i * 2u];
  let py = f_in0[i * 2u + 1u];

  for (var poly = 0u; poly < n_polys; poly = poly + 1u) {
    let r0 = u_in0[poly];
    let r1 = u_in0[poly + 1u];
    var inside: u32 = 0u;

    for (var ring = r0; ring < r1; ring = ring + 1u) {
      let v0 = u_in1[ring];
      let v1 = u_in1[ring + 1u];
      if (v1 <= v0 + 2u) { continue; }
      var ax = f_in1[(v1 - 1u) * 2u];
      var ay = f_in1[(v1 - 1u) * 2u + 1u];
      for (var v = v0; v < v1; v = v + 1u) {
        let bx = f_in1[v * 2u];
        let by = f_in1[v * 2u + 1u];
        if (((ay > py) != (by > py)) && (px < (bx - ax) * (py - ay) / (by - ay + 1e-20) + ax)) {
          inside = inside ^ 1u;
        }
        ax = bx;
        ay = by;
      }
    }
    u_out0[i * n_polys + poly] = inside;
  }
}

// 5. True Ellipsoidal WGS-84 Vincenty Geodesic Distance (km)
//    a = 6378.137 km, f = 1/298.257223563, b = a*(1-f) = 6356.752314245 km
//    p0 = n_pts; f_in0 = ptsA [2*n: lat1_deg, lon1_deg], f_in1 = ptsB [2*n: lat2_deg, lon2_deg],
//    f_out0 = dist_km [n]
const INV_HALF_PI_S: f32 = 0.63661977236758134308;
const HALF_PI_HI_S: f32 = 1.5703125;
const HALF_PI_LO_S: f32 = 0.000483826794896619;

fn exact_cossin_s(ang: f32) -> vec2<f32> {
  let kf = round(ang * INV_HALF_PI_S);
  let t = (ang - kf * HALF_PI_HI_S) - kf * HALF_PI_LO_S;
  let t2 = t * t;
  let c = fma(t2, fma(t2, fma(t2, fma(t2, 2.4801587e-5, -1.3888889e-3), 4.1666668e-2), -0.5), 1.0);
  let s = t * fma(t2, fma(t2, fma(t2, fma(t2, 2.7557319e-6, -1.9841270e-4), 8.3333338e-3), -0.16666667), 1.0);
  let q = u32(i32(kf) & 3);
  switch (q) {
    case 0u: { return vec2<f32>(c, s); }
    case 1u: { return vec2<f32>(-s, c); }
    case 2u: { return vec2<f32>(-c, -s); }
    default: { return vec2<f32>(s, -c); }
  }
}

@compute @workgroup_size(256)
fn wgs84_vincenty_km(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= sp.p0) { return; }
  const DEG2RAD: f32 = 0.017453292519943295;
  const WGS_A: f32 = 6378.137;
  const WGS_F: f32 = 0.0033528106647474805; // 1 / 298.257223563
  const WGS_B: f32 = 6356.752314245;

  let phi1 = f_in0[i * 2u] * DEG2RAD;
  let lon1 = f_in0[i * 2u + 1u] * DEG2RAD;
  let phi2 = f_in1[i * 2u] * DEG2RAD;
  let lon2 = f_in1[i * 2u + 1u] * DEG2RAD;

  let cs_p1 = exact_cossin_s(phi1);
  let cs_p2 = exact_cossin_s(phi2);
  let tanU1 = (1.0 - WGS_F) * (cs_p1.y / max(abs(cs_p1.x), 1e-12)) * select(1.0, -1.0, cs_p1.x < 0.0);
  let tanU2 = (1.0 - WGS_F) * (cs_p2.y / max(abs(cs_p2.x), 1e-12)) * select(1.0, -1.0, cs_p2.x < 0.0);
  let cosU1 = inverseSqrt(1.0 + tanU1 * tanU1);
  let sinU1 = tanU1 * cosU1;
  let cosU2 = inverseSqrt(1.0 + tanU2 * tanU2);
  let sinU2 = tanU2 * cosU2;

  let L = lon2 - lon1;
  var lam = L;
  var sin_sigma = 0.0;
  var cos_sigma = 0.0;
  var sigma = 0.0;
  var cos2_alpha = 0.0;
  var cos_2sm = 0.0;
  var converged = false;

  for (var it = 0u; it < 40u; it = it + 1u) {
    let cs_lam = exact_cossin_s(lam);
    let t1 = cosU2 * cs_lam.y;
    let t2 = fma(cosU1, sinU2, -sinU1 * cosU2 * cs_lam.x);
    sin_sigma = sqrt(fma(t1, t1, t2 * t2));
    if (sin_sigma < 1e-10) {
      f_out0[i] = 0.0;
      return;
    }
    cos_sigma = fma(sinU1, sinU2, cosU1 * cosU2 * cs_lam.x);
    sigma = atan2(sin_sigma, cos_sigma);
    let sin_alpha = (cosU1 * cosU2 * cs_lam.y) / sin_sigma;
    cos2_alpha = max(1.0 - sin_alpha * sin_alpha, 0.0);
    cos_2sm = select(0.0, cos_sigma - (2.0 * sinU1 * sinU2) / cos2_alpha, cos2_alpha > 1e-12);
    let C = (WGS_F / 16.0) * cos2_alpha * (4.0 + WGS_F * (4.0 - 3.0 * cos2_alpha));
    let lam_next = L + (1.0 - C) * WGS_F * sin_alpha *
      (sigma + C * sin_sigma * (cos_2sm + C * cos_sigma * (-1.0 + 2.0 * cos_2sm * cos_2sm)));
    if (abs(lam_next - lam) < 1e-6) {
      lam = lam_next;
      converged = true;
      break;
    }
    lam = lam_next;
  }

  if (!converged) {
    // Graceful spherical Vincenty fallback for nearly exact antipodal pairs
    let cs_dl = exact_cossin_s(L);
    let t1 = cs_p2.x * cs_dl.y;
    let t2 = fma(cs_p1.x, cs_p2.y, -cs_p1.y * cs_p2.x * cs_dl.x);
    let num = sqrt(fma(t1, t1, t2 * t2));
    let den = fma(cs_p1.y, cs_p2.y, cs_p1.x * cs_p2.x * cs_dl.x);
    f_out0[i] = 6371.0088 * atan2(num, den);
    return;
  }

  let u2 = cos2_alpha * (WGS_A * WGS_A - WGS_B * WGS_B) / (WGS_B * WGS_B);
  let A = 1.0 + (u2 / 16384.0) * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)));
  let B = (u2 / 1024.0) * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)));
  let d_sigma = B * sin_sigma * (cos_2sm + (B / 4.0) *
    (cos_sigma * (-1.0 + 2.0 * cos_2sm * cos_2sm) -
     (B / 6.0) * cos_2sm * (-3.0 + 4.0 * sin_sigma * sin_sigma) * (-3.0 + 4.0 * cos_2sm * cos_2sm)));
  f_out0[i] = WGS_B * A * (sigma - d_sigma);
}
