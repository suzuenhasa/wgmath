// ============================================================================
// wgTENSOR / wgBLAS — Strided Batched Register-Tiled SGEMM (64x64 Tile, 4x4/thread)
// Powers batched Einstein contractions ("bhqd,bhkd->bhqk", "bij,bjk->bik"),
// cuBLAS `SgemmStridedBatched`, and multi-head attention!
//
// Optimized for 100% coalesced VRAM loads (both normal AND transposed A/B!),
// bank-conflict-free padded SMEM tiles (As transposed [16][65], Bs [16][65]),
// and 100% warp-coalesced C stores (strided 4x4 register layout)!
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

// Bank-conflict-free padded SMEM: As[kk * 65 + m], Bs[kk * 65 + n] (~8.3 KB total!)
var<workgroup> As: array<f32, 1040>; // 16 * 65
var<workgroup> Bs: array<f32, 1040>; // 16 * 65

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
  let tx = lid.x;          // 0..15 -> coalesced across warp!
  let ty = lid.y;          // 0..15
  let tid = ty * 16u + tx; // 0..255

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);

  let numTiles = (gp.K + 15u) >> 4u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let k0 = t * 16u;

    // 100% coalesced load of A into transposed As[sm_k * 65 + sm_m]
    if (!transA) {
      for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let elem = tid + i * 256u;
        let sm_m = elem >> 4u;    // 0..63
        let sm_k = elem & 15u;    // 0..15 (contiguous along K!)
        let gm = tileM + sm_m;
        let gk = k0 + sm_k;
        var val = 0.0;
        if (gm < gp.M && gk < gp.K) {
          val = A[baseA + gm * gp.K + gk];
        }
        As[sm_k * 65u + sm_m] = val;
      }
    } else {
      for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let elem = tid + i * 256u;
        let sm_k = elem >> 6u;    // 0..15
        let sm_m = elem & 63u;    // 0..63 (contiguous along M!)
        let gk = k0 + sm_k;
        let gm = tileM + sm_m;
        var val = 0.0;
        if (gm < gp.M && gk < gp.K) {
          val = A[baseA + gk * gp.M + gm];
        }
        As[sm_k * 65u + sm_m] = val;
      }
    }

    // 100% coalesced load of B into Bs[sm_k * 65 + sm_n]
    if (!transB) {
      for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let elem = tid + i * 256u;
        let sm_k = elem >> 6u;    // 0..15
        let sm_n = elem & 63u;    // 0..63 (contiguous along N!)
        let gk = k0 + sm_k;
        let gn = tileN + sm_n;
        var val = 0.0;
        if (gk < gp.K && gn < gp.N) {
          val = B[baseB + gk * gp.N + gn];
        }
        Bs[sm_k * 65u + sm_n] = val;
      }
    } else {
      // transB (B is [N, K]): vary sm_k fastest so B[gn * K + gk] is 100% contiguous!
      for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let elem = tid + i * 256u;
        let sm_n = elem >> 4u;    // 0..63
        let sm_k = elem & 15u;    // 0..15 (contiguous along K!)
        let gn = tileN + sm_n;
        let gk = k0 + sm_k;
        var val = 0.0;
        if (gk < gp.K && gn < gp.N) {
          val = B[baseB + gn * gp.K + gk];
        }
        Bs[sm_k * 65u + sm_n] = val;
      }
    }

    workgroupBarrier();

    // Warp-strided 4x4 outer-product register tile: ZERO bank conflicts, coalesced C stores!
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let off = kk * 65u;
      let av = vec4<f32>(
        As[off + ty],
        As[off + ty + 16u],
        As[off + ty + 32u],
        As[off + ty + 48u]
      );
      let bv = vec4<f32>(
        Bs[off + tx],
        Bs[off + tx + 16u],
        Bs[off + tx + 32u],
        Bs[off + tx + 48u]
      );
      acc0 = fma(vec4<f32>(av.x), bv, acc0);
      acc1 = fma(vec4<f32>(av.y), bv, acc1);
      acc2 = fma(vec4<f32>(av.z), bv, acc2);
      acc3 = fma(vec4<f32>(av.w), bv, acc3);
    }

    workgroupBarrier();
  }

  let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
  for (var dr: u32 = 0u; dr < 4u; dr = dr + 1u) {
    let gr = tileM + ty + dr * 16u;
    if (gr >= gp.M) { continue; }
    let v = accs[dr];
    let c0 = tileN + tx;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    let rowBase = baseC + gr * gp.N;
    if (c0 < gp.N) { C[rowBase + c0] = select(gp.alpha * v.x, fma(gp.alpha, v.x, gp.beta * C[rowBase + c0]), gp.beta != 0.0); }
    if (c1 < gp.N) { C[rowBase + c1] = select(gp.alpha * v.y, fma(gp.alpha, v.y, gp.beta * C[rowBase + c1]), gp.beta != 0.0); }
    if (c2 < gp.N) { C[rowBase + c2] = select(gp.alpha * v.z, fma(gp.alpha, v.z, gp.beta * C[rowBase + c2]), gp.beta != 0.0); }
    if (c3 < gp.N) { C[rowBase + c3] = select(gp.alpha * v.w, fma(gp.alpha, v.w, gp.beta * C[rowBase + c3]), gp.beta != 0.0); }
  }
}
