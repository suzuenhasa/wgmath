// ============================================================================
// wgTENSOR — Bank-Conflict-Free 32x32 SMEM Tiled Batched 2D Transpose
// [Outer, R, C] -> [Outer, C, R] (e.g. NCHW [N, C, HW] <-> NHWC [N, HW, C]!)
// ============================================================================

struct Tile2dParams {
  outer: u32,
  rows: u32,
  cols: u32,
  alpha: f32,
}

@group(0) @binding(0) var<uniform> tp: Tile2dParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

var<workgroup> smem_tile: array<f32, 1056>; // 32 * 33 padded -> zero bank conflicts!

@compute @workgroup_size(32, 8, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let b = wgid.z;
  if (b >= tp.outer) { return; }
  let base_off = b * tp.rows * tp.cols;

  let tile_c = wgid.x * 32u;
  let tile_r = wgid.y * 32u;
  let x_in = tile_c + lid.x;

  for (var j: u32 = 0u; j < 32u; j = j + 8u) {
    let y_in = tile_r + lid.y + j;
    if (x_in < tp.cols && y_in < tp.rows) {
      smem_tile[(lid.y + j) * 33u + lid.x] = src[base_off + y_in * tp.cols + x_in];
    }
  }
  workgroupBarrier();

  let x_out = tile_r + lid.x;
  for (var j: u32 = 0u; j < 32u; j = j + 8u) {
    let y_out = tile_c + lid.y + j;
    if (x_out < tp.rows && y_out < tp.cols) {
      dst[base_off + y_out * tp.rows + x_out] = tp.alpha * smem_tile[lid.x * 33u + (lid.y + j)];
    }
  }
}
