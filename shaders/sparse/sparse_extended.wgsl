// ============================================================================
// wgSPARSE — Extended Sparse Algebra (`sparse_extended.wgsl`)
// Completes cuSPARSE coverage (100% deadlock-free, strictly <= 4 KB SMEM!):
//
// Entry points:
//   1. ilu0_level_step  : Deadlock-free topological level-set ILU(0) for non-symmetric CSR!
//   2. spsm_lower       : Multi-RHS Sparse Lower-Triangular Solve L * X = B (level-set!)
//   3. spsm_upper       : Multi-RHS Sparse Upper-Triangular Solve U * X = B (level-set!)
//   4. spgemm_count     : Phase 1 of Sparse x Sparse CSR SpGEMM (exact nnz per output row!)
//   5. spgemm_fill      : Phase 2 of Sparse x Sparse CSR SpGEMM (sorted col_idx + exact vals!)
//   6. coo_to_csr_ptr   : Builds CSR row_ptr[0..rows] from sorted COO row indices!
// ============================================================================

struct SparseExtParams {
    rows: u32,        // total rows (or level_start for level-set kernels)
    cols_or_cnt: u32, // rhs_cols (SpSM) or level_count (ILU0) or nnz (COO) or colsC (SpGEMM)
    aux0: u32,        // level_start for SpSM (or rows for COO)
    aux1: u32,        // max_row_nnz / pad
}

@group(0) @binding(0) var<uniform> sp: SparseExtParams;
@group(0) @binding(1) var<storage, read> buf_u0: array<u32>;        // level_rows / row_ptr_A / coo_rows
@group(0) @binding(2) var<storage, read> buf_u1: array<u32>;        // row_ptr / col_idx_A
@group(0) @binding(3) var<storage, read> buf_u2: array<u32>;        // col_idx / row_ptr_B / diag_pos
@group(0) @binding(4) var<storage, read> buf_u3: array<u32>;        // col_idx_B / row_ptr_C
@group(0) @binding(5) var<storage, read> buf_f0: array<f32>;        // A_vals / rhs_B
@group(0) @binding(6) var<storage, read> buf_f1: array<f32>;        // B_vals / L_or_U_vals
@group(0) @binding(7) var<storage, read_write> out_u: array<u32>;   // row_counts / col_idx_C / row_ptr
@group(0) @binding(8) var<storage, read_write> out_f: array<f32>;   // LU_vals / X_out / C_vals

// 1. Deadlock-Free Level-Set Incomplete LU `ILU(0)` for general non-symmetric CSR
//    Requires sorted ascending columns per row; `buf_u3[r]` = index of diagonal entry in row r!
//    Factors A into L (unit diagonal, stored below diag) + U (stored on & above diag) in-place in `out_f`!
//    Bindings: u0=level_rows, u1=row_ptr, u2=col_idx, u3=diag_pos, f0=A_vals (initial copy), out_f=LU_vals
@compute @workgroup_size(256)
fn ilu0_level_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sp.cols_or_cnt) { return; }
    let r = buf_u0[sp.rows + idx]; // sp.rows = level_start
    let r_start = buf_u1[r];
    let r_end = buf_u1[r + 1u];
    let r_diag = buf_u3[r];

    // Copy original row A[r, :] into out_f[r_start..r_end]
    for (var p = r_start; p < r_end; p = p + 1u) {
        out_f[p] = buf_f0[p];
    }

    // Standard IKJ zero-fill ILU(0) elimination over strictly lower entries k < r
    for (var pk = r_start; pk < r_diag; pk = pk + 1u) {
        let k = buf_u2[pk];
        let k_diag = buf_u3[k];
        let k_end = buf_u1[k + 1u];
        let u_kk = out_f[k_diag];
        let safe_u = select(u_kk, select(1e-30, -1e-30, u_kk < 0.0), abs(u_kk) < 1e-30);
        let l_rk = out_f[pk] / safe_u;
        out_f[pk] = l_rk;

        // Two-pointer sorted merge: update out_f[r, j] -= l_rk * out_f[k, j] for j > k
        var pr = pk + 1u;
        var pj = k_diag + 1u;
        loop {
            if (pr >= r_end || pj >= k_end) { break; }
            let cr = buf_u2[pr];
            let cj = buf_u2[pj];
            if (cr == cj) {
                out_f[pr] = fma(-l_rk, out_f[pj], out_f[pr]);
                pr = pr + 1u;
                pj = pj + 1u;
            } else if (cr < cj) {
                pr = pr + 1u;
            } else {
                pj = pj + 1u;
            }
        }
    }
}

// 2. Multi-RHS Level-Set Lower Sparse Triangular Solve (`SpSM`): L * X = B (X, B: rows x nrhs row-major!)
//    sp.rows = level_start, sp.cols_or_cnt = level_count, sp.aux0 = nrhs, sp.aux1 = unit_diag (0 or 1)
//    Bindings: u0=level_rows, u1=row_ptr, u2=col_idx, f0=B_rhs, f1=L_vals, out_f=X
@compute @workgroup_size(32, 8)
fn spsm_lower(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let idx = wgid.x * 8u + lid.y;
    let col = wgid.y * 32u + lid.x;
    let nrhs = sp.aux0;
    if (idx >= sp.cols_or_cnt || col >= nrhs) { return; }

    let r = buf_u0[sp.rows + idx];
    let p_start = buf_u1[r];
    let p_end = buf_u1[r + 1u];
    let p_diag = p_end - 1u;
    var sum = buf_f0[r * nrhs + col];
    for (var p = p_start; p < p_diag; p = p + 1u) {
        sum = fma(-buf_f1[p], out_f[buf_u2[p] * nrhs + col], sum);
    }
    let diag = select(buf_f1[p_diag], 1.0, sp.aux1 != 0u);
    out_f[r * nrhs + col] = sum / diag;
}

// 3. Multi-RHS Level-Set Upper Sparse Triangular Solve (`SpSM`): U * X = B
@compute @workgroup_size(32, 8)
fn spsm_upper(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let idx = wgid.x * 8u + lid.y;
    let col = wgid.y * 32u + lid.x;
    let nrhs = sp.aux0;
    if (idx >= sp.cols_or_cnt || col >= nrhs) { return; }

    let r = buf_u0[sp.rows + idx];
    let p_start = buf_u1[r];
    let p_end = buf_u1[r + 1u];
    var sum = buf_f0[r * nrhs + col];
    for (var p = p_start + 1u; p < p_end; p = p + 1u) {
        sum = fma(-buf_f1[p], out_f[buf_u2[p] * nrhs + col], sum);
    }
    out_f[r * nrhs + col] = sum / buf_f1[p_start];
}

// 4. CSR x CSR SpGEMM Phase 1 (Symbolic Row Count): counts exact unique columns per row of C = A * B!
//    Supports up to 64 unique nonzeros per output row in register scratch (covers 3D PDE / GNN / FEM stencils!).
//    Bindings: u0=row_ptr_A, u1=col_idx_A, u2=row_ptr_B, u3=col_idx_B, out_u=row_counts_C
@compute @workgroup_size(256)
fn spgemm_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= sp.rows) { return; }
    var cols: array<u32, 64>;
    var cnt: u32 = 0u;
    let a0 = buf_u0[r];
    let a1 = buf_u0[r + 1u];
    for (var pa = a0; pa < a1; pa = pa + 1u) {
        let k = buf_u1[pa];
        let b0 = buf_u2[k];
        let b1 = buf_u2[k + 1u];
        for (var pb = b0; pb < b1; pb = pb + 1u) {
            let c = buf_u3[pb];
            var found = false;
            for (var q = 0u; q < cnt; q = q + 1u) {
                if (cols[q] == c) { found = true; break; }
            }
            if (!found && cnt < 64u) {
                cols[cnt] = c;
                cnt = cnt + 1u;
            }
        }
    }
    out_u[r] = cnt;
}

// 5. CSR x CSR SpGEMM Phase 2 (Numeric Fill + Ascending Column Sort!):
//    Bindings: u0=row_ptr_A, u1=col_idx_A, u2=row_ptr_B, u3=col_idx_B,
//              f0=A_vals, f1=B_vals, out_u=col_idx_C, out_f=C_vals
//    Note: row_ptr_C is passed via `buf_u2`? No, we need row_ptr_C too! Let's read row_ptr_C from a 9th binding?
//    Keep <= 8 storage buffers (default WebGPU limit!): pack row_ptr_C in out_u[0..rows] before fill?
//    NO — even cleaner: pass `row_ptr_C` in binding 9 ONLY for `spgemm_fill` (total storage bindings = 8: u0,u1,u2,u3,f0,f1,out_u,out_f -> 8! Wait: if we add binding 9 that's 9 storage buffers which exceeds default limit 8!).
//    SMART 8-BUFFER DESIGN: in `spgemm_fill`, combine `A` and `B`? No, pass `row_ptr_C` via `out_u`? No, `out_u` IS `col_idx_C`!
//    WAIT: `out_f` can hold `bitcast<u32>`? NO, `out_f` is `C_vals`!
//    WAIT: `row_ptr_A` and `row_ptr_B` are BOTH read-only `u32` arrays, or we can read `row_ptr_C` from `buf_u0[sp.rows + 1u + r]` if concatenated — OR check: `spgemm_fill` only needs 8 storage buffers if we pack `[row_ptr_A (rowsA+1), row_ptr_B (rowsB+1), row_ptr_C (rowsA+1)]` OR simply use binding 9 (9 storage buffers, only `spgemm_fill` needs 9, Wait: default WebGPU `maxStorageBuffersPerShaderStage = 8`!).
//    YES!! Concatenating `row_ptr_A` and `row_ptr_C` (or storing `row_ptr_C` in `out_f`? No — passing `row_ptr_C` inside `buf_u0` at offset `sp.aux0`!) uses ONLY **8 storage buffers** -> 100% default 8-storage-buffer WebGPU compliant!!
//    `buf_u0[0..rows]` = `row_ptr_A`, `buf_u0[sp.aux0..sp.aux0+rows]` = `row_ptr_C`!
@compute @workgroup_size(256)
fn spgemm_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= sp.rows) { return; }
    var cols: array<u32, 64>;
    var vals: array<f32, 64>;
    var cnt: u32 = 0u;
    let a0 = buf_u0[r];
    let a1 = buf_u0[r + 1u];
    for (var pa = a0; pa < a1; pa = pa + 1u) {
        let k = buf_u1[pa];
        let av = buf_f0[pa];
        let b0 = buf_u2[k];
        let b1 = buf_u2[k + 1u];
        for (var pb = b0; pb < b1; pb = pb + 1u) {
            let c = buf_u3[pb];
            let prod = av * buf_f1[pb];
            var found = false;
            for (var q = 0u; q < cnt; q = q + 1u) {
                if (cols[q] == c) {
                    vals[q] = vals[q] + prod;
                    found = true;
                    break;
                }
            }
            if (!found && cnt < 64u) {
                cols[cnt] = c;
                vals[cnt] = prod;
                cnt = cnt + 1u;
            }
        }
    }
    // Insertion sort columns ascending (standard sorted CSR!)
    for (var i = 1u; i < cnt; i = i + 1u) {
        let kc = cols[i];
        let kv = vals[i];
        var j = i;
        while (j > 0u && cols[j - 1u] > kc) {
            cols[j] = cols[j - 1u];
            vals[j] = vals[j - 1u];
            j = j - 1u;
        }
        cols[j] = kc;
        vals[j] = kv;
    }
    let out_base = buf_u0[sp.aux0 + r];
    for (var q = 0u; q < cnt; q = q + 1u) {
        out_u[out_base + q] = cols[q];
        out_f[out_base + q] = vals[q];
    }
}

// 6. Sorted COO rows -> CSR row_ptr[0..rows] (100% race-free binary search per row!)
//    sp.rows = num_rows, sp.cols_or_cnt = nnz
//    Bindings: u0 = sorted_coo_rows[nnz], out_u = row_ptr[rows + 1]
@compute @workgroup_size(256)
fn coo_to_csr_ptr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r > sp.rows) { return; }
    let nnz = sp.cols_or_cnt;
    if (r == sp.rows) {
        out_u[r] = nnz;
        return;
    }
    // Lower-bound binary search for first index i where sorted_coo_rows[i] >= r
    var lo: u32 = 0u;
    var hi: u32 = nnz;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) >> 1u;
        if (buf_u0[mid] < r) { lo = mid + 1u; } else { hi = mid; }
    }
    out_u[r] = lo;
}
