// ============================================================================
// wgSPATIAL — Geospatial Point-in-Polygon & Spherical Great-Circle Distance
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

const INV_HALF_PI: f32 = 0.63661977236758134308;
const HALF_PI_HI: f32 = 1.5703125;
const HALF_PI_LO: f32 = 0.000483826794896619;

// Full-24-bit (< 1 ULP) FP32 (cos, sin) via Cody-Waite octant reduction.
fn exact_cossin(ang: f32) -> vec2<f32> {
  let kf = round(ang * INV_HALF_PI);
  let t = (ang - kf * HALF_PI_HI) - kf * HALF_PI_LO;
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

// 2. Spherical Great-Circle Distance in Kilometers (mean Earth radius R = 6,371.0088 km)
//    Uses the Vincenty spherical atan2 formula + 24-bit exact_cossin() so antipodal
//    separations near 180 deg remain accurate across all GPU trig implementations!
//    pts[i] = (lat1_deg, lon1_deg), poly_or_ptsB[i] = (lat2_deg, lon2_deg)
@compute @workgroup_size(256)
fn haversine_km(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= gp.n_pts) { return; }
  const DEG2RAD: f32 = 0.017453292519943295;
  const EARTH_R_KM: f32 = 6371.0088;

  let a = pts[i] * DEG2RAD;
  let b = poly_or_ptsB[i] * DEG2RAD;
  let cs1 = exact_cossin(a.x); // (cos lat1, sin lat1)
  let cs2 = exact_cossin(b.x); // (cos lat2, sin lat2)
  let cdl = exact_cossin(b.y - a.y); // (cos dlon, sin dlon)

  let t1 = cs2.x * cdl.y;
  let t2 = fma(cs1.x, cs2.y, -cs1.y * cs2.x * cdl.x);
  let num = sqrt(fma(t1, t1, t2 * t2));
  let den = fma(cs1.y, cs2.y, cs1.x * cs2.x * cdl.x);
  out_f32[i] = EARTH_R_KM * atan2(num, den);
}
