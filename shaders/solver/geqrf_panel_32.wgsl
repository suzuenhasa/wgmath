// ============================================================================
// wgSOLVER Tier 1 — Blocked Householder QR Panel + Compact WY T (`geqrf_panel_32`)
// ============================================================================
// Factors tall (M - j) x nb panel A[j:M, j:j+nb] (nb = 32) completely on GPU:
//   1. Packs panel into contiguous L2-resident V_panel (rows x 32, coalesced!)
//   2. Computes nb Householder reflections (v_k, tau_k) & applies to panel R
//   3. Builds exact 32x32 upper-triangular Compact WY factor T (I - V T V^T)
//   4. Writes upper-triangular R back to A[j:j+nb, j:j+nb], unit lower-trapezoidal
//      V into V_panel (zero above diag, 1 on diag!), and T into T_mat (32x32)!
// ============================================================================

struct QrPanelParams {
    M: u32,
    j: u32,
    nb: u32,    // 32
    ldA: u32,
}

@group(0) @binding(0) var<uniform> params: QrPanelParams;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> V_panel: array<f32>; // (M-j) x nb contiguous
@group(0) @binding(3) var<storage, read_write> T_mat: array<f32>;   // nb x nb (32x32 upper tri)
@group(0) @binding(4) var<storage, read_write> tau_out: array<f32>; // M

var<workgroup> red: array<f32, 256>;
var<workgroup> dot_cols: array<f32, 32>;
var<workgroup> tau_s: array<f32, 32>;
var<workgroup> Ts: array<f32, 1024>; // 32 x 32 Compact WY T in SMEM (4 KB)
var<workgroup> scalar_tmp: f32;
var<workgroup> inv_v0_wg: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let M = params.M;
    let j = params.j;
    let nb = params.nb; // 32
    let ldA = params.ldA;
    let rows = M - j;

    let col_t = tid & 31u;   // 0..31 coalesced column lane!
    let row_g = tid >> 5u;   // 0..7 (8 rows simultaneously per step!)

    // 1. Coalesced pack A[j:M, j:j+32] -> contiguous V_panel[0:rows, 0:32]
    if (col_t < nb) {
        var r = row_g;
        loop {
            if (r >= rows) { break; }
            V_panel[r * nb + col_t] = A[(j + r) * ldA + (j + col_t)];
            r = r + 8u;
        }
    }
    if (tid < 1024u) {
        for (var i = tid; i < 1024u; i = i + 256u) { Ts[i] = 0.0; }
    }
    storageBarrier();
    workgroupBarrier();

    // 2. Householder QR factorization of contiguous (rows x 32) panel
    for (var k = 0u; k < nb; k = k + 1u) {
        // 2a. Parallel norm2 of column k below & including diagonal [k .. rows-1]
        var s2 = 0.0;
        var r = k + tid;
        loop {
            if (r >= rows) { break; }
            let val = V_panel[r * nb + k];
            s2 = fma(val, val, s2);
            r = r + 256u;
        }
        red[tid] = s2;
        workgroupBarrier();

        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
            workgroupBarrier();
        }

        if (tid == 0u) {
            let nrm = sqrt(red[0]);
            let x0 = V_panel[k * nb + k];
            if (nrm < 1e-30) {
                tau_s[k] = 0.0;
                scalar_tmp = 0.0;
                inv_v0_wg = 0.0;
                tau_out[j + k] = 0.0;
            } else {
                let alpha = select(-nrm, nrm, x0 < 0.0);
                let v0 = x0 - alpha;
                let tk = -v0 / alpha;
                tau_s[k] = tk;
                tau_out[j + k] = tk;
                scalar_tmp = alpha;
                inv_v0_wg = 1.0 / v0;
                V_panel[k * nb + k] = alpha; // store R[k, k] here temporarily
            }
        }
        storageBarrier();
        workgroupBarrier();

        // 2b. Scale Householder vector entries below diagonal: v[r] /= v0
        let inv_v0 = inv_v0_wg;
        let tk = tau_s[k];
        if (tk != 0.0) {
            var rs = k + 1u + tid;
            loop {
                if (rs >= rows) { break; }
                V_panel[rs * nb + k] = V_panel[rs * nb + k] * inv_v0;
                rs = rs + 256u;
            }
        }
        storageBarrier();
        workgroupBarrier();

        // 2c. Apply (I - tau_k * v * v^T) to trailing panel columns c in [k+1 .. nb-1]
        //     Keep all workgroupBarriers in 100% uniform control flow (Tint uniformity rule)!
        var part = 0.0;
        if (tk != 0.0 && col_t > k && col_t < nb) {
            if (row_g == 0u) {
                part = V_panel[k * nb + col_t]; // v[k] == 1.0!
            }
            var rr = k + 1u + row_g;
            loop {
                if (rr >= rows) { break; }
                part = fma(V_panel[rr * nb + k], V_panel[rr * nb + col_t], part);
                rr = rr + 8u;
            }
        }
        red[row_g * 32u + col_t] = part;
        workgroupBarrier();

        if (row_g == 0u && col_t > k && col_t < nb) {
            var tot = 0.0;
            for (var g = 0u; g < 8u; g = g + 1u) { tot = tot + red[g * 32u + col_t]; }
            dot_cols[col_t] = tk * tot;
        }
        workgroupBarrier();

        if (tk != 0.0 && col_t > k && col_t < nb) {
            let w = dot_cols[col_t];
            if (row_g == 0u) {
                V_panel[k * nb + col_t] = V_panel[k * nb + col_t] - w;
            }
            var rr = k + 1u + row_g;
            loop {
                if (rr >= rows) { break; }
                V_panel[rr * nb + col_t] = fma(-w, V_panel[rr * nb + k], V_panel[rr * nb + col_t]);
                rr = rr + 8u;
            }
        }
        storageBarrier();
        workgroupBarrier();
    }

    // 3. Write factored R (upper triangle) + Householder vectors back to global A,
    //    and convert V_panel in-place into clean unit lower-trapezoidal V (0 above diag, 1 on diag)!
    if (col_t < nb) {
        var r = row_g;
        loop {
            if (r >= rows) { break; }
            let val = V_panel[r * nb + col_t];
            A[(j + r) * ldA + (j + col_t)] = val;
            if (r < nb) {
                V_panel[r * nb + col_t] = select(select(0.0, 1.0, r == col_t), val, col_t < r);
            }
            r = r + 8u;
        }
    }
    storageBarrier();
    workgroupBarrier();

    // 4. Build exact 32x32 Upper-Triangular Compact WY T factor in SMEM!
    //    T[0:k, k] = -tau[k] * T[0:k, 0:k] * (V[:, 0:k]^T * V[:, k]),  T[k, k] = tau[k]
    for (var k = 0u; k < nb; k = k + 1u) {
        let tk = tau_s[k];
        // Compute z[c] = -tau[k] * dot(V[k:rows, c], V[k:rows, k]) for all c < k in parallel!
        var part = 0.0;
        if (col_t < k) {
            var rr = k + row_g;
            loop {
                if (rr >= rows) { break; }
                part = fma(V_panel[rr * nb + col_t], V_panel[rr * nb + k], part);
                rr = rr + 8u;
            }
        }
        red[row_g * 32u + col_t] = part;
        workgroupBarrier();

        if (row_g == 0u && col_t < k) {
            var tot = 0.0;
            for (var g = 0u; g < 8u; g = g + 1u) { tot = tot + red[g * 32u + col_t]; }
            dot_cols[col_t] = -tk * tot;
        }
        workgroupBarrier();

        // T[r, k] = sum_{c=r}^{k-1} T[r, c] * dot_cols[c] (32 threads in parallel!)
        if (tid < k) {
            var acc = 0.0;
            for (var c = tid; c < k; c = c + 1u) {
                acc = fma(Ts[tid * 32u + c], dot_cols[c], acc);
            }
            Ts[tid * 32u + k] = acc;
        } else if (tid == k) {
            Ts[k * 32u + k] = tk;
        }
        workgroupBarrier();
    }

    // Write 32x32 T_mat to global buffer
    for (var i = tid; i < 1024u; i = i + 256u) {
        T_mat[i] = Ts[i];
    }
}
