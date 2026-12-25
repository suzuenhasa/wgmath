// ============================================================================
// wgTENSOR / wgBLAS — Strided Batched Register-Tiled SGEMM (64x64 Tile, 4x4/thread)
// Powers batched Einstein contractions ("bhqd,bhkd->bhqk", "bij,bjk->bik"),
// cuBLAS `SgemmStridedBatched`, and multi-head attention!
//
// C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b]   (row-major matrices!)
// Supports transA in {0, 1}, transB in {0, 1}, and zero-stride broadcast!
// ============================================================================

struct BatchedGemmParams {
  batch: u32,
  M: u32,
  N: u32,
  K: u32,
  strideA: u32,   // elements between batches of A (0 = broadcast!)
  strideB: u32,   // elements between batches of B (0 = broadcast!)
  strideC: u32,   // elements between batches of C
  flags: u32,     // bit0 = transA, bit1 = transB
  alpha: f32,
  beta: f32,
  _p0: f32,
  _p1: f32,
}

@group(0) @binding(0) var<uniform> gp: BatchedGemmParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Tile: BM=64, BN=64, BK=16; workgroup = 16x16 = 256 threads (each computes 4x4!)
var<workgroup> As: array<f32, 1024>; // 64 * 16 (row-major [m][k])
var<workgroup> Bs: array<f32, 1024>; // 16 * 64 (row-major [k][n])

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let b = wgid.z;
  if (b >= gp.batch) { return; }

  let baseA = b * gp.strideA;
  let baseB = b * gp.strideB;
  let baseC = b * gp.strideC;
  let transA = (gp.flags & 1u) != 0u;
  let transB = (gp.flags & 2u) != 0u;

  let tileM = wgid.y * 64u;
  let tileN = wgid.x * 64u;
  let tx = lid.x; // 0..15 -> 4 columns
  let ty = lid.y; // 0..15 -> 4 rows
  let tid = ty * 16u + tx; // 0..255

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);

  let numTiles = (gp.K + 15u) >> 4u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let k0 = t * 16u;

    // Load 4 elements of As (64x16 = 1024 / 256 threads)
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let elem = tid + i * 256u;
      let sm_m = elem >> 4u;    // 0..63
      let sm_k = elem & 15u;    // 0..15
      let gm = tileM + sm_m;
      let gk = k0 + sm_k;
      var val = 0.0;
      if (gm < gp.M && gk < gp.K) {
        let a_idx = select(gm * gp.K + gk, gk * gp.M + gm, transA);
        val = A[baseA + a_idx];
      }
      As[sm_m * 16u + sm_k] = val;
    }

    // Load 4 elements of Bs (16x64 = 1024 / 256 threads)
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      let elem = tid + i * 256u;
      let sm_k = elem >> 6u;    // 0..15
      let sm_n = elem & 63u;    // 0..63
      let gk = k0 + sm_k;
      let gn = tileN + sm_n;
      var val = 0.0;
      if (gk < gp.K && gn < gp.N) {
        let b_idx = select(gk * gp.N + gn, gn * gp.K + gk, transB);
        val = B[baseB + b_idx];
      }
      Bs[sm_k * 64u + sm_n] = val;
    }

    workgroupBarrier();

    let r0 = ty * 4u;
    let c0 = tx * 4u;
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let bv = vec4<f32>(
        Bs[kk * 64u + c0],
        Bs[kk * 64u + c0 + 1u],
        Bs[kk * 64u + c0 + 2u],
        Bs[kk * 64u + c0 + 3u]
      );
      acc0 = fma(vec4<f32>(As[(r0 + 0u) * 16u + kk]), bv, acc0);
      acc1 = fma(vec4<f32>(As[(r0 + 1u) * 16u + kk]), bv, acc1);
      acc2 = fma(vec4<f32>(As[(r0 + 2u) * 16u + kk]), bv, acc2);
      acc3 = fma(vec4<f32>(As[(r0 + 3u) * 16u + kk]), bv, acc3);
    }

    workgroupBarrier();
  }

  let r0 = tileM + ty * 4u;
  let c0 = tileN + tx * 4u;
  let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
  for (var dr: u32 = 0u; dr < 4u; dr = dr + 1u) {
    let gr = r0 + dr;
    if (gr >= gp.M) { continue; }
    let v = accs[dr];
    let vals = array<f32, 4>(v.x, v.y, v.z, v.w);
    for (var dc: u32 = 0u; dc < 4u; dc = dc + 1u) {
      let gc = c0 + dc;
      if (gc >= gp.N) { continue; }
      let idx = baseC + gr * gp.N + gc;
      let prev = select(0.0, gp.beta * C[idx], gp.beta != 0.0);
      C[idx] = gp.alpha * vals[dc] + prev;
    }
  }
}
