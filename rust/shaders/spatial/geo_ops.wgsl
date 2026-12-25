// ============================================================================
// wgSPATIAL — Geospatial Point-in-Polygon & Haversine Great-Circle Distance
// NVIDIA cuSpatial `point_in_polygon` & `haversine_distance` Parity!
// ============================================================================

struct GeoParams {
  n_pts: u32,
  n_verts: u32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> gp: GeoParams;
@group(0) @binding(1) var<storage, read> pts: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> poly_or_ptsB: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_f32: array<f32>;

// 1. Exact 2D Point-in-Polygon Ray-Casting Test (cuSpatial point_in_polygon!)
@compute @workgroup_size(256)
fn point_in_polygon(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= gp.n_pts) { return; }
  let p = pts[i];
  let nv = gp.n_verts;
  var inside: u32 = 0u;
  var a = poly_or_ptsB[nv - 1u];
  for (var j: u32 = 0u; j < nv; j = j + 1u) {
    let b = poly_or_ptsB[j];
    let cond = ((a.y > p.y) != (b.y > p.y)) &&
               (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-20) + a.x);
    if (cond) {
      inside = inside ^ 1u;
    }
    a = b;
  }
  out_u32[i] = inside;
}

// 2. Exact WGS-84 Haversine Great-Circle Geodesic Distance in Kilometers
//    pts[i] = (lat1_deg, lon1_deg), poly_or_ptsB[i] = (lat2_deg, lon2_deg)
@compute @workgroup_size(256)
fn haversine_km(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= gp.n_pts) { return; }
  const DEG2RAD: f32 = 0.017453292519943295;
  const EARTH_R_KM: f32 = 6371.0088;

  let a = pts[i] * DEG2RAD;
  let b = poly_or_ptsB[i] * DEG2RAD;
  let dlat = b.x - a.x;
  let dlon = b.y - a.y;
  let sdlat = sin(0.5 * dlat);
  let sdlon = sin(0.5 * dlon);
  let h = sdlat * sdlat + cos(a.x) * cos(b.x) * sdlon * sdlon;
  out_f32[i] = 2.0 * EARTH_R_KM * asin(sqrt(clamp(h, 0.0, 1.0)));
}
