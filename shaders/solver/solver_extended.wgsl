// ============================================================================
// wgSOLVER Extended — Symmetric Indefinite LDL^T (Bunch-Kaufman), df64
// Iterative Refinement Residual, & Baseline 16 KiB Portable Solver Panels!
//
// All entry points fit strictly inside WebGPU's baseline 16,384-byte workgroup
// storage limit AND <= 8 storage buffers:
//   - sytrf_ldlt_32:         32x32 symmetric indefinite P A P^T = L D L^T (1x1 + 2x2 pivots)
//   - ldlt_solve_32:         Solves A * X = B using factored (L, D, perm, bsize)
//   - refine_residual_df64:  Computes R = B - A * X in extended df64 (with Dekker fallback)
//   - gesvdj_batched_16_16k: 16 KiB-safe batched 16x16 SVD (4 mats/WG, 9.1 KB SMEM)
//   - potrf_diag_32:         16 KiB-safe 32x32 Cholesky diagonal panel (4.2 KB SMEM)
//   - strsm_rlt_diag_32:     16 KiB-safe X * L_jj^T = alpha * B_j (nb <= 32, 8.3 KB SMEM)
//   - strsm_lln_unit_32:     16 KiB-safe L_11 * U_12 = A_12 (nb <= 32, 8.3 KB SMEM)
// ============================================================================

struct SolverExtParams {
  p0: u32,
  p1: u32,
  p2: u32,
  p3: u32,
  p4: u32,
  p5: u32,
  f0: f32,
  p6: u32,
}

@group(0) @binding(0) var<uniform> sp: SolverExtParams;
@group(0) @binding(1) var<storage, read> in0: array<f32>;
@group(0) @binding(2) var<storage, read> in1: array<f32>;
@group(0) @binding(3) var<storage, read> in2: array<f32>;
@group(0) @binding(4) var<storage, read_write> out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> out1: array<f32>;
@group(0) @binding(6) var<storage, read_write> out2: array<f32>;
@group(0) @binding(7) var<storage, read_write> uout0: array<u32>;
@group(0) @binding(8) var<storage, read> uin0: array<u32>;

// Shared scratch pool (< 11 KiB TOTAL across entire module!)
var<workgroup> sm_a: array<f32, 1088>; // 4 * 272 or 32 * 33
var<workgroup> sm_b: array<f32, 1088>; // 4 * 272 or 32 * 33
var<workgroup> sm_f0: array<f32, 64>;
var<workgroup> sm_f1: array<f32, 64>;
var<workgroup> sm_u0: array<u32, 64>;
var<workgroup> sm_u1: array<u32, 64>;
var<workgroup> sm_scalar_f: f32;

// ---------------- df64 helpers (with runtime FMA / Veltkamp-Dekker fallback) ----------------
fn two_sum_s(a: f32, b: f32, z0: f32) -> vec2<f32> {
  let s = (a + b) + z0;
  let bb = s - a;
  let e = (a - (s - bb)) + (b - bb);
  return vec2<f32>(s, e);
}

fn two_prod_s(a: f32, b: f32, z0: f32, use_fma: u32) -> vec2<f32> {
  let p = a * b;
  if (use_fma != 0u) {
    return vec2<f32>(p, fma(a, b, -p));
  }
  const SPLIT: f32 = 4097.0;
  let ca = SPLIT * a + z0;
  let ahi = ca - (ca - a);
  let alo = a - ahi;
  let cb = SPLIT * b + z0;
  let bhi = cb - (cb - b);
  let blo = b - bhi;
  let e = ((ahi * bhi - p) + ahi * blo + alo * bhi) + alo * blo;
  return vec2<f32>(p, e);
}

fn df_add_s(a: vec2<f32>, b: vec2<f32>, z0: f32) -> vec2<f32> {
  let s = two_sum_s(a.x, b.x, z0);
  let t = two_sum_s(a.y, b.y, z0);
  let c = two_sum_s(s.x, s.y + t.x, z0);
  return two_sum_s(c.x, c.y + t.y, z0);
}

// ============================================================================
// 1. Symmetric Indefinite Bunch-Kaufman LDL^T Factorization (n <= 32)
//    Factors symmetric A (n x n, row-major) into P A P^T = L * D * L^T
//    p0 = n (1..32), p1 = ldA (>= n)
//    in0 = A (read), out0 = L (n x n unit lower), out1 = D_packed (2*n: diag[0..n-1], sub[0..n-1]),
//    uout0 = piv_packed (2*n + 1: perm[0..n-1], bsize[0..n-1], info[0] at uout0[2*n])
// ============================================================================
@compute @workgroup_size(32)
fn sytrf_ldlt_32(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = sp.p0;
  let ldA = sp.p1;

  // Load full symmetric A into sm_a[r * 33 + c], init L = I in sm_b
  if (tid < n) {
    for (var r = 0u; r < n; r = r + 1u) {
      sm_a[r * 33u + tid] = in0[r * ldA + tid];
      sm_b[r * 33u + tid] = select(0.0, 1.0, r == tid);
    }
    sm_u0[tid] = tid; // perm
    sm_u1[tid] = 1u;  // bsize
    sm_f0[tid] = 0.0; // D diag
    sm_f1[tid] = 0.0; // D sub
  }
  workgroupBarrier();

  // Thread 0 executes exact Bunch-Kaufman 1x1 / 2x2 partial pivoting in SMEM
  // (32x32 symmetric factorization is <= 11K ops, completes in microseconds in SMEM!)
  if (tid == 0u) {
    const BK_ALPHA: f32 = 0.6403882032; // (1 + sqrt(17)) / 8
    var fail_info: u32 = 0u;
    var k: u32 = 0u;

    loop {
      if (k >= n) { break; }
      let akk = abs(sm_a[k * 33u + k]);

      var omega1 = 0.0;
      var r_idx = k;
      for (var i = k + 1u; i < n; i = i + 1u) {
        let v = abs(sm_a[i * 33u + k]);
        if (v > omega1) {
          omega1 = v;
          r_idx = i;
        }
      }

      if (max(akk, omega1) < 1e-30) {
        sm_f0[k] = 0.0;
        sm_f1[k] = 0.0;
        sm_u1[k] = 1u;
        if (fail_info == 0u) { fail_info = k + 1u; }
        k = k + 1u;
        continue;
      }

      var kstep: u32 = 1u;
      var kp: u32 = k;

      if (akk >= BK_ALPHA * omega1) {
        kstep = 1u;
        kp = k;
      } else {
        var sigma = 0.0;
        for (var j = k; j < n; j = j + 1u) {
          if (j != r_idx) {
            sigma = max(sigma, abs(sm_a[r_idx * 33u + j]));
          }
        }
        if (akk * sigma >= BK_ALPHA * omega1 * omega1) {
          kstep = 1u;
          kp = k;
        } else if (abs(sm_a[r_idx * 33u + r_idx]) >= BK_ALPHA * sigma) {
          kstep = 1u;
          kp = r_idx;
        } else {
          kstep = 2u;
          kp = r_idx;
        }
      }

      let swap_a = select(k + 1u, k, kstep == 1u);
      if (kp != swap_a) {
        // Symmetric swap of rows and columns (swap_a <-> kp) in active submatrix A[k..n-1, k..n-1]
        for (var j = k; j < n; j = j + 1u) {
          let t = sm_a[swap_a * 33u + j];
          sm_a[swap_a * 33u + j] = sm_a[kp * 33u + j];
          sm_a[kp * 33u + j] = t;
        }
        for (var i = k; i < n; i = i + 1u) {
          let t = sm_a[i * 33u + swap_a];
          sm_a[i * 33u + swap_a] = sm_a[i * 33u + kp];
          sm_a[i * 33u + kp] = t;
        }
        // Swap already-computed columns 0..k-1 of L
        for (var c = 0u; c < k; c = c + 1u) {
          let t = sm_b[swap_a * 33u + c];
          sm_b[swap_a * 33u + c] = sm_b[kp * 33u + c];
          sm_b[kp * 33u + c] = t;
        }
        // Swap permutation record
        let tp = sm_u0[swap_a];
        sm_u0[swap_a] = sm_u0[kp];
        sm_u0[kp] = tp;
      }

      if (kstep == 1u) {
        let dkk = sm_a[k * 33u + k];
        let inv_d = 1.0 / dkk;
        sm_f0[k] = dkk;
        sm_f1[k] = 0.0;
        sm_u1[k] = 1u;

        for (var i = k + 1u; i < n; i = i + 1u) {
          sm_b[i * 33u + k] = sm_a[i * 33u + k] * inv_d;
        }
        for (var i = k + 1u; i < n; i = i + 1u) {
          let lik = sm_b[i * 33u + k];
          for (var j = k + 1u; j < n; j = j + 1u) {
            sm_a[i * 33u + j] = fma(-lik, sm_a[j * 33u + k], sm_a[i * 33u + j]);
          }
        }
        k = k + 1u;
      } else {
        let e11 = sm_a[k * 33u + k];
        let e21 = sm_a[(k + 1u) * 33u + k];
        let e22 = sm_a[(k + 1u) * 33u + (k + 1u)];
        let det = fma(e11, e22, -e21 * e21);
        let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-30);
        if (abs(det) <= 1e-30 && fail_info == 0u) {
          fail_info = k + 1u;
        }
        sm_f0[k] = e11;
        sm_f1[k] = e21;
        sm_f0[k + 1u] = e22;
        sm_f1[k + 1u] = 0.0;
        sm_u1[k] = 2u;
        sm_u1[k + 1u] = 0u;

        // L[i, k..k+1] = A[i, k..k+1] * E^{-1}
        for (var i = k + 2u; i < n; i = i + 1u) {
          let a1 = sm_a[i * 33u + k];
          let a2 = sm_a[i * 33u + (k + 1u)];
          sm_b[i * 33u + k] = (a1 * e22 - a2 * e21) * inv_det;
          sm_b[i * 33u + (k + 1u)] = (-a1 * e21 + a2 * e11) * inv_det;
        }
        // Trailing rank-2 update: A[i, j] -= L[i, k]*A[j, k] + L[i, k+1]*A[j, k+1]
        for (var i = k + 2u; i < n; i = i + 1u) {
          let l1 = sm_b[i * 33u + k];
          let l2 = sm_b[i * 33u + (k + 1u)];
          for (var j = k + 2u; j < n; j = j + 1u) {
            let aj1 = sm_a[j * 33u + k];
            let aj2 = sm_a[j * 33u + (k + 1u)];
            sm_a[i * 33u + j] = fma(-l2, aj2, fma(-l1, aj1, sm_a[i * 33u + j]));
          }
        }
        k = k + 2u;
      }
    }
    uout0[2u * n] = fail_info;
  }
  workgroupBarrier();

  // Write L, D_packed, and piv_packed back to global memory
  if (tid < n) {
    for (var r = 0u; r < n; r = r + 1u) {
      out0[r * n + tid] = sm_b[r * 33u + tid];
    }
    out1[tid] = sm_f0[tid];
    out1[n + tid] = sm_f1[tid];
    uout0[tid] = sm_u0[tid];
    uout0[n + tid] = sm_u1[tid];
  }
}

// ============================================================================
// 2. Symmetric Indefinite LDL^T Solve (n <= 32, arbitrary nrhs)
//    Solves A * X = B using (L, D_packed, piv_packed) from sytrf_ldlt_32
//    p0 = n (<= 32), p1 = nrhs, p2 = ldB (>= nrhs), p3 = ldX (>= nrhs)
//    in0 = L (n x n), in1 = D_packed (2*n), in2 = B (n x ldB), uin0 = piv_packed (2*n+1),
//    out0 = X (n x ldX). Dispatch: ceil(nrhs / 32) workgroups of 32 threads!
// ============================================================================
@compute @workgroup_size(32)
fn ldlt_solve_32(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>,
) {
  let tid = lid.x;
  let n = sp.p0;
  let nrhs = sp.p1;
  let ldB = sp.p2;
  let ldX = sp.p3;

  // Cooperatively load L, D, perm, bsize into SMEM
  if (tid < n) {
    for (var r = 0u; r < n; r = r + 1u) {
      sm_a[r * 33u + tid] = in0[r * n + tid];
    }
    sm_f0[tid] = in1[tid];
    sm_f1[tid] = in1[n + tid];
    sm_u0[tid] = uin0[tid];
    sm_u1[tid] = uin0[n + tid];
  }
  workgroupBarrier();

  let col = wgid.x * 32u + tid;
  if (col < nrhs) {
    var y: array<f32, 32>;
    // 1. Apply row permutation P * b
    for (var i = 0u; i < n; i = i + 1u) {
      y[i] = in2[sm_u0[i] * ldB + col];
    }
    // 2. Forward unit lower solve L * z = y
    for (var i = 0u; i < n; i = i + 1u) {
      var s = y[i];
      for (var j = 0u; j < i; j = j + 1u) {
        s = fma(-sm_a[i * 33u + j], y[j], s);
      }
      y[i] = s;
    }
    // 3. Block-diagonal solve D * w = z (1x1 and 2x2 blocks)
    var k: u32 = 0u;
    loop {
      if (k >= n) { break; }
      if (sm_u1[k] == 2u && k + 1u < n) {
        let e11 = sm_f0[k];
        let e21 = sm_f1[k];
        let e22 = sm_f0[k + 1u];
        let det = fma(e11, e22, -e21 * e21);
        let inv_det = select(0.0, 1.0 / det, abs(det) > 1e-30);
        let z1 = y[k];
        let z2 = y[k + 1u];
        y[k] = (z1 * e22 - z2 * e21) * inv_det;
        y[k + 1u] = (-z1 * e21 + z2 * e11) * inv_det;
        k = k + 2u;
      } else {
        let d = sm_f0[k];
        y[k] = select(0.0, y[k] / d, abs(d) > 1e-30);
        k = k + 1u;
      }
    }
    // 4. Backward unit upper solve L^T * u = w
    var ii: i32 = i32(n) - 1;
    loop {
      if (ii < 0) { break; }
      let i = u32(ii);
      var s = y[i];
      for (var j = i + 1u; j < n; j = j + 1u) {
        s = fma(-sm_a[j * 33u + i], y[j], s);
      }
      y[i] = s;
      ii = ii - 1;
    }
    // 5. Inverse permutation X[perm[i], col] = u[i]
    for (var i = 0u; i < n; i = i + 1u) {
      out0[sm_u0[i] * ldX + col] = y[i];
    }
  }
}

// ============================================================================
// 3. Extended-Precision (df64) Linear Residual: R = B - A * X
//    Used for iterative refinement: A*x0 = b -> r = b - A*x0 (df64) -> A*dx = r -> x1 = x0 + dx
//    p0 = M, p1 = N, p2 = nrhs, p3 = ldA, p4 = ldX, p5 = ldB, p6 = use_fma (0/1), f0 = zero_guard (0.0)
//    in0 = A (M x ldA), in1 = X (N x ldX), in2 = B (M x ldB), out0 = R (M x nrhs)
// ============================================================================
@compute @workgroup_size(256)
fn refine_residual_df64(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let M = sp.p0;
  let N = sp.p1;
  let nrhs = sp.p2;
  let total = M * nrhs;
  if (idx >= total) { return; }

  let r = idx / nrhs;
  let c = idx % nrhs;
  let ldA = sp.p3;
  let ldX = sp.p4;
  let ldB = sp.p5;
  let use_fma = sp.p6;
  let z0 = sp.f0;

  var acc = vec2<f32>(in2[r * ldB + c], 0.0);
  let a_off = r * ldA;
  for (var k = 0u; k < N; k = k + 1u) {
    let prod = two_prod_s(-in0[a_off + k], in1[k * ldX + c], z0, use_fma);
    acc = df_add_s(acc, prod, z0);
  }
  out0[r * nrhs + c] = acc.x + acc.y;
}

// ============================================================================
// 4. 16 KiB-Safe Batched 16x16 SVD (`gesvdj_batched_16_16k`, 4 mats/WG, ~9.1 KB SMEM)
//    Exact same algorithm & bindings as gesvdj_batched_16.wgsl:
//    p0 = batch, p1 = sweeps; in0 = A_in, out0 = U_out, out1 = S_out, out2 = V_out
//    Dispatch: ceil(batch / 4) workgroups of 32 threads!
// ============================================================================
@compute @workgroup_size(32)
fn gesvdj_batched_16_16k(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
) {
  let tid = lid.x;
  let m_loc = tid >> 3u;      // 0..3 matrix within workgroup
  let pair = tid & 7u;        // 0..7 pair thread within matrix
  let mat_idx = wg_id.x * 4u + m_loc;
  let valid = mat_idx < sp.p0;
  let s_base = m_loc * 272u;  // 16 * 17
  let e_base = m_loc * 16u;
  let g_base = mat_idx * 256u;

  if (tid < 16u) {
    sm_u1[tid] = tid; // round-robin table (16 entries)
  }

  var local_max = 0.0;
  if (valid) {
    let c0 = pair;
    let c1 = pair + 8u;
    for (var r = 0u; r < 16u; r = r + 1u) {
      let a0 = in0[g_base + r * 16u + c0];
      let a1 = in0[g_base + r * 16u + c1];
      sm_a[s_base + c0 * 17u + r] = a0;
      sm_a[s_base + c1 * 17u + r] = a1;
      local_max = max(local_max, max(abs(a0), abs(a1)));
      sm_b[s_base + c0 * 17u + r] = select(0.0, 1.0, r == c0);
      sm_b[s_base + c1 * 17u + r] = select(0.0, 1.0, r == c1);
    }
    sm_f0[e_base + pair] = local_max;
  }
  workgroupBarrier();

  if (valid && pair == 0u) {
    var mx = sm_f0[e_base];
    for (var k = 1u; k < 8u; k = k + 1u) { mx = max(mx, sm_f0[e_base + k]); }
    sm_f0[e_base] = mx;
  }
  workgroupBarrier();

  let mat_scale = select(0.0, sm_f0[e_base], valid);
  if (valid) {
    let c0 = pair;
    let c1 = pair + 8u;
    if (mat_scale > 0.0) {
      let inv_scale = 1.0 / mat_scale;
      for (var r = 0u; r < 16u; r = r + 1u) {
        sm_a[s_base + c0 * 17u + r] = sm_a[s_base + c0 * 17u + r] * inv_scale;
        sm_a[s_base + c1 * 17u + r] = sm_a[s_base + c1 * 17u + r] * inv_scale;
      }
    } else {
      for (var r = 0u; r < 16u; r = r + 1u) {
        sm_a[s_base + c0 * 17u + r] = select(0.0, 1.0, r == c0);
        sm_a[s_base + c1 * 17u + r] = select(0.0, 1.0, r == c1);
      }
    }
  }
  workgroupBarrier();

  let sweeps = max(sp.p1, 1u);
  for (var sw = 0u; sw < sweeps; sw = sw + 1u) {
    for (var round = 0u; round < 15u; round = round + 1u) {
      if (valid && mat_scale > 0.0) {
        let ia = sm_u1[pair];
        let ib = sm_u1[15u - pair];
        let p = min(ia, ib);
        let q = max(ia, ib);
        let p_off = s_base + p * 17u;
        let q_off = s_base + q * 17u;

        var alpha = 0.0;
        var beta = 0.0;
        var gamma = 0.0;
        for (var r = 0u; r < 16u; r = r + 1u) {
          let up = sm_a[p_off + r];
          let uq = sm_a[q_off + r];
          alpha = fma(up, up, alpha);
          beta  = fma(uq, uq, beta);
          gamma = fma(up, uq, gamma);
        }

        if (gamma * gamma > 1e-16 * alpha * beta) {
          let zeta = (beta - alpha) / (2.0 * gamma);
          let root = sqrt(1.0 + zeta * zeta);
          let t = select(1.0 / (zeta + root), -1.0 / (-zeta + root), zeta < 0.0);
          let c = inverseSqrt(1.0 + t * t);
          let s = t * c;

          for (var r = 0u; r < 16u; r = r + 1u) {
            let up = sm_a[p_off + r];
            let uq = sm_a[q_off + r];
            sm_a[p_off + r] = fma(c, up, -s * uq);
            sm_a[q_off + r] = fma(s, up,  c * uq);

            let vp = sm_b[p_off + r];
            let vq = sm_b[q_off + r];
            sm_b[p_off + r] = fma(c, vp, -s * vq);
            sm_b[q_off + r] = fma(s, vp,  c * vq);
          }
        }
      }
      if (tid == 0u) {
        let last = sm_u1[15];
        for (var i = 15u; i > 1u; i = i - 1u) { sm_u1[i] = sm_u1[i - 1u]; }
        sm_u1[1] = last;
      }
      workgroupBarrier();
    }
  }

  if (valid) {
    for (var half = 0u; half < 2u; half = half + 1u) {
      let col = pair + half * 8u;
      let c_off = s_base + col * 17u;
      var n2 = 0.0;
      if (mat_scale > 0.0) {
        for (var r = 0u; r < 16u; r = r + 1u) {
          let v = sm_a[c_off + r];
          n2 = fma(v, v, n2);
        }
      }
      sm_f0[e_base + col] = sqrt(n2);
      sm_u0[e_base + col] = col;
    }
  }
  workgroupBarrier();

  if (valid && pair == 0u) {
    for (var i = 1u; i < 16u; i = i + 1u) {
      let key_s = sm_f0[e_base + i];
      let key_p = sm_u0[e_base + i];
      var j = i;
      while (j > 0u && sm_f0[e_base + j - 1u] < key_s) {
        sm_f0[e_base + j] = sm_f0[e_base + j - 1u];
        sm_u0[e_base + j] = sm_u0[e_base + j - 1u];
        j = j - 1u;
      }
      sm_f0[e_base + j] = key_s;
      sm_u0[e_base + j] = key_p;
    }
  }
  workgroupBarrier();

  let s_max = select(0.0, sm_f0[e_base], valid);
  let rank_tol = max(s_max * 1e-7, 1e-30);
  if (valid && mat_scale > 0.0) {
    for (var half = 0u; half < 2u; half = half + 1u) {
      let k = pair + half * 8u;
      let sig = sm_f0[e_base + k];
      if (sig > rank_tol) {
        let c_off = s_base + sm_u0[e_base + k] * 17u;
        let inv_s = 1.0 / sig;
        for (var r = 0u; r < 16u; r = r + 1u) {
          sm_a[c_off + r] = sm_a[c_off + r] * inv_s;
        }
      }
    }
  }
  workgroupBarrier();

  if (valid && pair == 0u && mat_scale > 0.0 && sm_f0[e_base + 15u] <= rank_tol) {
    var rank: u32 = 0u;
    for (var k = 0u; k < 16u; k = k + 1u) {
      if (sm_f0[e_base + k] > rank_tol) { rank = k + 1u; }
    }
    for (var k = rank; k < 16u; k = k + 1u) {
      let dst_off = s_base + sm_u0[e_base + k] * 17u;
      var best_w: array<f32, 16>;
      var best_nrm = -1.0;
      for (var b = 0u; b < 16u; b = b + 1u) {
        var w: array<f32, 16>;
        for (var r = 0u; r < 16u; r = r + 1u) { w[r] = select(0.0, 1.0, r == b); }
        for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
          for (var j = 0u; j < k; j = j + 1u) {
            let q_off = s_base + sm_u0[e_base + j] * 17u;
            var dot_qw = 0.0;
            for (var r = 0u; r < 16u; r = r + 1u) { dot_qw = fma(sm_a[q_off + r], w[r], dot_qw); }
            for (var r = 0u; r < 16u; r = r + 1u) { w[r] = fma(-dot_qw, sm_a[q_off + r], w[r]); }
          }
        }
        var n2 = 0.0;
        for (var r = 0u; r < 16u; r = r + 1u) { n2 = fma(w[r], w[r], n2); }
        let nrm = sqrt(n2);
        if (nrm > best_nrm) {
          best_nrm = nrm;
          best_w = w;
          if (nrm > 0.5) { break; }
        }
      }
      let inv_n = select(0.0, 1.0 / best_nrm, best_nrm > 1e-12);
      for (var r = 0u; r < 16u; r = r + 1u) {
        sm_a[dst_off + r] = best_w[r] * inv_n;
      }
    }
  }
  workgroupBarrier();

  if (valid) {
    let c0 = pair;
    let c1 = pair + 8u;
    out1[mat_idx * 16u + c0] = sm_f0[e_base + c0] * mat_scale;
    out1[mat_idx * 16u + c1] = sm_f0[e_base + c1] * mat_scale;
    let p0 = sm_u0[e_base + c0];
    let p1 = sm_u0[e_base + c1];
    var vn0 = 0.0;
    var vn1 = 0.0;
    for (var r = 0u; r < 16u; r = r + 1u) {
      let v0 = sm_b[s_base + p0 * 17u + r];
      let v1 = sm_b[s_base + p1 * 17u + r];
      vn0 = fma(v0, v0, vn0);
      vn1 = fma(v1, v1, vn1);
    }
    let iv0 = select(1.0, inverseSqrt(vn0), vn0 > 0.0);
    let iv1 = select(1.0, inverseSqrt(vn1), vn1 > 0.0);
    for (var r = 0u; r < 16u; r = r + 1u) {
      out0[g_base + r * 16u + c0] = sm_a[s_base + p0 * 17u + r];
      out0[g_base + r * 16u + c1] = sm_a[s_base + p1 * 17u + r];
      out2[g_base + r * 16u + c0] = sm_b[s_base + p0 * 17u + r] * iv0;
      out2[g_base + r * 16u + c1] = sm_b[s_base + p1 * 17u + r] * iv1;
    }
  }
}

// ============================================================================
// 5. 16 KiB-Safe 32x32 Cholesky Diagonal Panel (`potrf_diag_32`, 4.2 KB SMEM)
//    p0 = nb (<= 32), p1 = ldA, p2 = offA, p3 = step_j
//    out0 = A (read_write), out1 = L_diag (nb x nb), uout0 = info[1]
// ============================================================================
@compute @workgroup_size(32)
fn potrf_diag_32(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let nb = sp.p0;
  let ldA = sp.p1;
  let offA = sp.p2;

  if (tid < nb) {
    for (var r = 0u; r < nb; r = r + 1u) {
      sm_a[r * 33u + tid] = out0[offA + r * ldA + tid];
    }
  }
  workgroupBarrier();

  for (var k = 0u; k < nb; k = k + 1u) {
    if (tid == k) {
      let d = sm_a[k * 33u + k];
      if (d > 0.0) {
        let s = sqrt(d);
        sm_a[k * 33u + k] = s;
        sm_scalar_f = 1.0 / s;
      } else {
        if (uout0[0] == 0u) { uout0[0] = sp.p3 + k + 1u; }
        sm_a[k * 33u + k] = 0.0;
        sm_scalar_f = 0.0;
      }
    }
    workgroupBarrier();

    let inv_d = sm_scalar_f;
    var l_rk = 0.0;
    if (tid > k && tid < nb) {
      l_rk = sm_a[tid * 33u + k] * inv_d;
      sm_a[tid * 33u + k] = l_rk;
    }
    workgroupBarrier();

    if (tid > k && tid < nb) {
      let row_off = tid * 33u;
      for (var c = k + 1u; c <= tid; c = c + 1u) {
        sm_a[row_off + c] = fma(-l_rk, sm_a[c * 33u + k], sm_a[row_off + c]);
      }
    }
    workgroupBarrier();
  }

  if (tid < nb) {
    for (var r = 0u; r < nb; r = r + 1u) {
      let val = select(0.0, sm_a[r * 33u + tid], tid <= r);
      if (tid <= r) { out0[offA + r * ldA + tid] = val; }
      out1[r * nb + tid] = val;
    }
  }
}

// ============================================================================
// 6. 16 KiB-Safe Right Lower-Transposed TRSM Panel (`strsm_rlt_diag_32`, nb <= 32)
//    p0 = M, p1 = nb (<= 32), p2 = ldL, p3 = ldB, p4 = offL, p5 = offB, f0 = alpha
//    in0 = L, out0 = B (in-place), out1 = X_panel (M x nb)
// ============================================================================
@compute @workgroup_size(32)
fn strsm_rlt_diag_32(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
) {
  let tid = lid.x;
  let M = sp.p0;
  let nb = sp.p1;
  let ldL = sp.p2;
  let ldB = sp.p3;
  let offL = sp.p4;
  let offB = sp.p5;
  let alpha = sp.f0;

  for (var r = 0u; r < nb; r = r + 1u) {
    if (tid <= r) {
      let val = in0[offL + r * ldL + tid];
      sm_a[r * 32u + tid] = select(val, 1.0 / val, tid == r);
    }
  }

  let row0 = wg_id.x * 32u;
  if (tid < nb) {
    for (var r = 0u; r < 32u; r = r + 1u) {
      let gr = row0 + r;
      if (gr < M) {
        sm_b[r * 33u + tid] = alpha * out0[offB + gr * ldB + tid];
      }
    }
  }
  workgroupBarrier();

  if (row0 + tid < M) {
    let b_row = tid * 33u;
    for (var c = 0u; c < nb; c = c + 1u) {
      var rhs = sm_b[b_row + c];
      let l_row = c * 32u;
      for (var k = 0u; k < c; k = k + 1u) {
        rhs = fma(-sm_a[l_row + k], sm_b[b_row + k], rhs);
      }
      sm_b[b_row + c] = rhs * sm_a[l_row + c];
    }
  }
  workgroupBarrier();

  if (tid < nb) {
    for (var r = 0u; r < 32u; r = r + 1u) {
      let gr = row0 + r;
      if (gr < M) {
        let val = sm_b[r * 33u + tid];
        out0[offB + gr * ldB + tid] = val;
        out1[gr * nb + tid] = val;
      }
    }
  }
}

// ============================================================================
// 7. 16 KiB-Safe Left Lower Unit TRSM Panel (`strsm_lln_unit_32`, nb <= 32)
//    p0 = nb (<= 32), p1 = rem, p2 = ldA, p3 = offA
//    in0 = L_diag (nb x nb), out0 = A (in-place), out1 = U_panel (nb x rem)
// ============================================================================
@compute @workgroup_size(32)
fn strsm_lln_unit_32(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
) {
  let tid = lid.x;
  let nb = sp.p0;
  let rem = sp.p1;
  let ldA = sp.p2;
  let offA = sp.p3;

  if (tid < nb) {
    for (var r = 0u; r < nb; r = r + 1u) {
      sm_a[r * 32u + tid] = in0[r * nb + tid];
    }
  }
  let gcol = wg_id.x * 32u + tid;
  if (gcol < rem) {
    for (var r = 0u; r < nb; r = r + 1u) {
      sm_b[r * 33u + tid] = out0[offA + r * ldA + gcol];
    }
  }
  workgroupBarrier();

  if (gcol < rem) {
    for (var r = 0u; r < nb; r = r + 1u) {
      var rhs = sm_b[r * 33u + tid];
      let l_row = r * 32u;
      for (var k = 0u; k < r; k = k + 1u) {
        rhs = fma(-sm_a[l_row + k], sm_b[k * 33u + tid], rhs);
      }
      sm_b[r * 33u + tid] = rhs;
    }
  }
  workgroupBarrier();

  if (gcol < rem) {
    for (var r = 0u; r < nb; r = r + 1u) {
      let val = sm_b[r * 33u + tid];
      out0[offA + r * ldA + gcol] = val;
      out1[r * rem + gcol] = val;
    }
  }
}
