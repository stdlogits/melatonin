//! Phase C2 WGSL kernels: sharded vocab logsumexp + top-k (R-lens, S-lens, GPU sampling),
//! SAE encode/decode (ReLU & JumpReLU), unit activity pole top-k reducers, attention row gather,
//! and static weight matrix row/col dequantizing gathers (both f32 and packed f16).

/// Per-row block reduction over a `[N, cols]` slice computing `(max_val, sum_exp, entropy_num)`
/// and exact local top-k (`k <= 256`) per `(row, block)` tile (`block_cols <= 2048`).
///
/// Each thread caches its `<= 8` columns in registers (single global VRAM read) and extracts
/// exact top-k in `O(k)` register passes using an 8-bit `alive_mask` (value descending, global
/// token ID ascending on ties). Writes into global block slot `row * total_blocks + blk_offset + blk`.
pub const VOCAB_BLOCK_STATS_TOPK_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    k: u32,            // <= 256
    n_blocks: u32,
    block_cols: u32,   // <= 2048 (8 elements per thread)
    col_offset: u32,   // global vocab offset of this shard
    inv_temp: f32,     // 1.0 for lens read; 1.0 / T for temperature sampling
    grid_x: u32,
    blk_offset: u32,   // starting block index in output buffers
    total_blocks: u32, // total block stride per row in output buffers
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> block_stats: array<f32>; // [n_rows * total_blocks * 4]: max, sum_exp, sum_x_exp, 0
@group(0) @binding(3) var<storage, read_write> top_vals: array<f32>;    // [n_rows * total_blocks * k]
@group(0) @binding(4) var<storage, read_write> top_ids: array<u32>;     // [n_rows * total_blocks * k]

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;
var<workgroup> smem_sum: array<f32, 256>;
var<workgroup> smem_xsum: array<f32, 256>;

fn sanitize(v: f32) -> f32 {
    if (v != v || v < -3.402823466e+38) { return -3.402823466e+38; }
    return v;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.n_rows * u.n_blocks;
    if (job >= total_jobs) { return; }

    let row = job / u.n_blocks;
    let blk = job - row * u.n_blocks;
    let tid = lid.x;

    let c_start = blk * u.block_cols;
    let c_end = min(c_start + u.block_cols, u.cols);
    let row_base = row * u.cols;
    let out_slot = row * u.total_blocks + u.blk_offset + blk;

    // 1. Load up to 8 elements per thread into registers once and compute block max.
    var reg_v: array<f32, 8>;
    var reg_id: array<u32, 8>;
    var reg_n: u32 = 0u;
    var alive_mask: u32 = 0u;
    var local_max: f32 = -3.402823466e+38;

    var c = c_start + tid;
    while (c < c_end && reg_n < 8u) {
        let v = sanitize(logits[row_base + c]) * u.inv_temp;
        reg_v[reg_n] = v;
        reg_id[reg_n] = u.col_offset + c;
        alive_mask = alive_mask | (1u << reg_n);
        local_max = max(local_max, v);
        reg_n += 1u;
        c += 256u;
    }

    smem_val[tid] = local_max;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) { smem_val[tid] = max(smem_val[tid], smem_val[tid + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let blk_max = smem_val[0];

    // 2. Block sum(exp(v - blk_max)) and sum(v * exp(v - blk_max)) from registers.
    var s_exp: f32 = 0.0;
    var s_xexp: f32 = 0.0;
    for (var i = 0u; i < reg_n; i++) {
        let v = reg_v[i];
        if (v > -1.0e30) {
            let e = exp(v - blk_max);
            s_exp += e;
            s_xexp += v * e;
        }
    }
    smem_sum[tid] = s_exp;
    smem_xsum[tid] = s_xexp;
    workgroupBarrier();
    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem_sum[tid] += smem_sum[tid + stride];
            smem_xsum[tid] += smem_xsum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        let st_base = out_slot * 4u;
        block_stats[st_base + 0u] = blk_max;
        block_stats[st_base + 1u] = smem_sum[0];
        block_stats[st_base + 2u] = smem_xsum[0];
        block_stats[st_base + 3u] = 0.0;
    }

    // 3. Exact top-k within this block from registers (value desc, id asc on ties).
    let out_base = out_slot * u.k;
    for (var rank = 0u; rank < u.k; rank++) {
        var b_val: f32 = -3.402823466e+38;
        var b_idx: u32 = 0xffffffffu;
        for (var i = 0u; i < reg_n; i++) {
            if (((alive_mask >> i) & 1u) != 0u) {
                let v = reg_v[i];
                let g_id = reg_id[i];
                if (v > b_val || (v == b_val && g_id < b_idx)) {
                    b_val = v;
                    b_idx = g_id;
                }
            }
        }
        smem_val[tid] = b_val;
        smem_idx[tid] = b_idx;
        workgroupBarrier();

        stride = 128u;
        while (stride > 0u) {
            if (tid < stride) {
                let ov = smem_val[tid + stride];
                let oi = smem_idx[tid + stride];
                let cv = smem_val[tid];
                let ci = smem_idx[tid];
                if (ov > cv || (ov == cv && oi < ci)) {
                    smem_val[tid] = ov;
                    smem_idx[tid] = oi;
                }
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let win_id = smem_idx[0];
        if (tid == 0u) {
            top_vals[out_base + rank] = smem_val[0];
            top_ids[out_base + rank] = win_id;
        }
        for (var i = 0u; i < reg_n; i++) {
            if (reg_id[i] == win_id) {
                alive_mask = alive_mask & ~(1u << i);
            }
        }
        workgroupBarrier();
    }
}
"#;

/// Gather exact column values `logits[row, probe_ids[p] - col_offset]` for requested token IDs.
pub const VOCAB_GATHER_COLS_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    n_probes: u32,
    col_offset: u32,
    inv_temp: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> probe_ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.n_probes;
    if (idx >= total) { return; }
    let p = idx % u.n_probes;
    let row = idx / u.n_probes;
    let tok = probe_ids[p];
    if (tok >= u.col_offset && tok < u.col_offset + u.cols) {
        let v = logits[row * u.cols + (tok - u.col_offset)];
        out[idx] = select(-3.402823466e+38, v * u.inv_temp, v == v);
    }
}
"#;

/// Each row's own tokens: `out[row, j] = scores[row, ids[row, j] - col_offset]` where this shard
/// holds that token. NaN reads as the top-k reads it.
pub const ROW_ID_GATHER_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    m: u32,
    col_offset: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 64u;
    if (idx >= u.n_rows * u.m) { return; }
    let tok = ids[idx];
    if (tok >= u.col_offset && tok < u.col_offset + u.cols) {
        let v = scores[(idx / u.m) * u.cols + (tok - u.col_offset)];
        out[idx] = select(v, -3.402823466e+38, v != v || v < -3.402823466e+38);
    }
}
"#;

/// Adds to `counts[row, j]` the shard's scores strictly greater than `targets[row, j]` (`m <= 9`),
/// one workgroup per `(row, block of 2048 columns)`.
pub const ROW_ID_RANK_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    m: u32,
    n_blocks: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<f32>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    if (job >= u.n_rows * u.n_blocks) { return; }
    let row = job / u.n_blocks;
    let blk = job - row * u.n_blocks;
    var mine: array<f32, 9>;
    var n: array<u32, 9>;
    for (var j = 0u; j < u.m; j++) { mine[j] = targets[row * u.m + j]; }
    let end = min((blk + 1u) * 2048u, u.cols);
    for (var c = blk * 2048u + lid.x; c < end; c += 256u) {
        var v = scores[row * u.cols + c];
        if (v != v) { v = -3.402823466e+38; }
        for (var j = 0u; j < u.m; j++) {
            if (v > mine[j]) { n[j] += 1u; }
        }
    }
    for (var j = 0u; j < u.m; j++) {
        if (n[j] != 0u) { atomicAdd(&counts[row * u.m + j], n[j]); }
    }
}
"#;

/// Sets the dropped ids of an S-lens shard to -inf, after their footprints have been read
/// (`FOOTPRINT_AFFINE_WGSL` does both at once when no row asks for a token).
pub const FOOTPRINT_MASK_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    col_offset: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;
@group(0) @binding(2) var<storage, read> dropped: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.n_rows * u.cols) { return; }
    let tok = u.col_offset + idx % u.cols;
    if (((dropped[tok >> 5u] >> (tok & 31u)) & 1u) != 0u) {
        scores[idx] = -3.402823466e+38;
    }
}
"#;

/// S-lens footprint affine post-processing per vocab shard:
/// `z[row, c] = (scale_e * dot[row, c] - u_dot_mean[row]) * inv_denom[row]`, with masked IDs -> -inf.
/// The mask is one bit per vocabulary id (`dropped[t >> 5]` bit `t & 31`).
pub const FOOTPRINT_AFFINE_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    col_offset: u32,
    has_mask: u32,
    scale_e: f32,
    has_row_scale: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;
@group(0) @binding(2) var<storage, read> u_dot_mean: array<f32>;
@group(0) @binding(3) var<storage, read> inv_denom: array<f32>;
@group(0) @binding(4) var<storage, read> dropped: array<u32>;
@group(0) @binding(5) var<storage, read> row_scale: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.cols;
    if (idx >= total) { return; }
    let c = idx % u.cols;
    let row = idx / u.cols;
    let tok = u.col_offset + c;
    if (u.has_mask != 0u && ((dropped[tok >> 5u] >> (tok & 31u)) & 1u) != 0u) {
        scores[idx] = -3.402823466e+38;
        return;
    }
    var scale = u.scale_e;
    if (u.has_row_scale != 0u) { scale = row_scale[c]; }
    scores[idx] = (scale * scores[idx] - u_dot_mean[row]) * inv_denom[row];
}
"#;

/// What RMSNorm multiplies each scaled row of one embedding shard by, its gain aside:
/// `out[r] = scale / sqrt(mean((scale · E[r])²) + eps)`. One workgroup a row.
pub const EMBED_ROW_SCALE_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    cols: u32,
    dtype: u32,
    grid_x: u32,
    scale: f32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

const SLICES: u32 = 128u;
var<workgroup> partial: array<f32, 128>;

fn weight_at(r: u32, c: u32) -> f32 {
    if (u.dtype == 1u) {
        let pair = unpack2x16float(weight_u32[r * ((u.cols + 1u) / 2u) + (c >> 1u)]);
        return select(pair.x, pair.y, (c & 1u) != 0u);
    }
    if (u.dtype == 2u) {
        let word = weight_u32[r * (u.cols >> 3u) + (c >> 3u)];
        let nib = (word >> ((c & 7u) * 4u)) & 15u;
        return (f32(nib) - 7.0) * scales[r * (u.cols >> 5u) + (c >> 5u)];
    }
    return bitcast<f32>(weight_u32[r * u.cols + c]);
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg.y * u.grid_x + wg.x;
    if (r >= u.rows) { return; }
    var square = 0.0;
    for (var c = lid.x; c < u.cols; c = c + SLICES) {
        let w = u.scale * weight_at(r, c);
        square = square + w * w;
    }
    partial[lid.x] = square;
    workgroupBarrier();
    if (lid.x == 0u) {
        var s = 0.0;
        for (var i = 0u; i < SLICES; i = i + 1u) { s = s + partial[i]; }
        out[r] = u.scale * inverseSqrt(s / f32(u.cols) + u.eps);
    }
}
"#;

/// SAE activation nonlinearity: ReLU (`mode == 0`) or JumpReLU (`mode == 1`, `a > thresh[f] ? a : 0`),
/// with optional division by `max_act[f]`.
pub const SAE_ACT_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    n_features: u32,
    mode: u32,        // 0 = relu, 1 = jumprelu
    has_max_act: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<storage, read> thresh: array<f32>;
@group(0) @binding(3) var<storage, read> max_act: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.n_features;
    if (idx >= total) { return; }
    let f = idx % u.n_features;
    var a = acts[idx];
    if (u.mode == 0u) {
        a = max(a, 0.0);
    } else {
        a = select(0.0, a, a > thresh[f]);
    }
    if (u.has_max_act != 0u) {
        a = a / max(max_act[f], 1e-30);
    }
    acts[idx] = a;
}
"#;

/// Subtract a 1D bias vector `out[row, d] = x[row, d] - bias[d]` (or add when `sign == 1.0`).
pub const BIAS_SHIFT_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    dim: u32,
    sign: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.dim;
    if (idx >= total) { return; }
    let d = idx % u.dim;
    out[idx] = x[idx] + u.sign * bias[d];
}
"#;

/// Per-position unit activity reducer (neuron-lens `act_top` per pole):
/// Finds exact top-k units for `+` pole (`x[row, u] / scale_pos[u]`) and `-` pole (`-x[row, u] / scale_neg[u]`).
/// One workgroup per row via `dispatch_rows(n_rows)`.
pub const TOP_UNITS_POLE_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    n_units: u32,
    k: u32,          // <= 64
    has_neg_scale: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> acts: array<f32>;
@group(0) @binding(2) var<storage, read> scale_pos: array<f32>;
@group(0) @binding(3) var<storage, read> scale_neg: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_ids: array<u32>;    // [n_rows * 2 * k]: pos then neg
@group(0) @binding(5) var<storage, read_write> out_scores: array<f32>; // [n_rows * 2 * k]: normalized
@group(0) @binding(6) var<storage, read_write> out_raw: array<f32>;    // [n_rows * 2 * k]: raw activation

var<workgroup> smem_sc: array<f32, 256>;
var<workgroup> smem_raw: array<f32, 256>;
var<workgroup> smem_id: array<u32, 256>;
var<workgroup> picked: array<u32, 64>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.n_rows) { return; }
    let tid = lid.x;
    let row_base = row * u.n_units;

    for (var pole = 0u; pole < 2u; pole++) {
        let out_base = (row * 2u + pole) * u.k;
        for (var rank = 0u; rank < u.k; rank++) {
            var b_sc: f32 = -3.402823466e+38;
            var b_raw: f32 = 0.0;
            var b_id: u32 = 0xffffffffu;

            var c = tid;
            while (c < u.n_units) {
                var skip = false;
                for (var p = 0u; p < rank; p++) {
                    if (picked[p] == c) { skip = true; break; }
                }
                if (!skip) {
                    let raw = acts[row_base + c];
                    var sc: f32;
                    if (pole == 0u) {
                        sc = raw / max(scale_pos[c], 1e-30);
                    } else {
                        let sn = select(scale_pos[c], scale_neg[c], u.has_neg_scale != 0u);
                        sc = (-raw) / max(sn, 1e-30);
                    }
                    if (sc > b_sc || (sc == b_sc && c < b_id)) {
                        b_sc = sc;
                        b_raw = raw;
                        b_id = c;
                    }
                }
                c += 256u;
            }
            smem_sc[tid] = b_sc;
            smem_raw[tid] = b_raw;
            smem_id[tid] = b_id;
            workgroupBarrier();

            var stride = 128u;
            while (stride > 0u) {
                if (tid < stride) {
                    let os = smem_sc[tid + stride];
                    let oi = smem_id[tid + stride];
                    let cs = smem_sc[tid];
                    let ci = smem_id[tid];
                    if (os > cs || (os == cs && oi < ci)) {
                        smem_sc[tid] = os;
                        smem_raw[tid] = smem_raw[tid + stride];
                        smem_id[tid] = oi;
                    }
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (tid == 0u) {
                picked[rank] = smem_id[0];
                out_ids[out_base + rank] = smem_id[0];
                out_scores[out_base + rank] = smem_sc[0];
                out_raw[out_base + rank] = smem_raw[0];
            }
            workgroupBarrier();
        }
    }
}
"#;

/// Gather rows from a (possibly row-sharded, f32 or packed-f16) GPU weight `Matrix` into f32.
/// Sees the exact same dequantized values the forward pass multiplies!
pub const MATRIX_GATHER_ROWS_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> row_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_ids * u.cols;
    if (idx >= total) { return; }
    let c = idx % u.cols;
    let i = idx / u.cols;
    let r = row_ids[i];
    if (r >= u.row_start && r < u.row_start + u.chunk_rows) {
        let local_r = r - u.row_start;
        if (u.is_f16 != 0u) {
            let k_packed = (u.cols + 1u) / 2u;
            let word = weight_u32[local_r * k_packed + (c >> 1u)];
            let pair = unpack2x16float(word);
            out[idx] = select(pair.x, pair.y, (c & 1u) != 0u);
        } else {
            out[idx] = bitcast<f32>(weight_u32[local_r * u.cols + c]);
        }
    }
}
"#;

/// Gather columns from a (possibly row-sharded, f32 or packed-f16) GPU weight `Matrix` into
/// `[n_ids, total_rows]` f32 (each column `col_ids[i]` becomes output row `i`).
pub const MATRIX_GATHER_COLS_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    total_rows: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> col_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_ids * u.chunk_rows;
    if (idx >= total) { return; }
    let local_r = idx % u.chunk_rows;
    let i = idx / u.chunk_rows;
    let c = col_ids[i];
    if (c >= u.cols) { return; }
    var val: f32;
    if (u.is_f16 != 0u) {
        let k_packed = (u.cols + 1u) / 2u;
        let word = weight_u32[local_r * k_packed + (c >> 1u)];
        let pair = unpack2x16float(word);
        val = select(pair.x, pair.y, (c & 1u) != 0u);
    } else {
        val = bitcast<f32>(weight_u32[local_r * u.cols + c]);
    }
    out[i * u.total_rows + u.row_start + local_r] = val;
}
"#;

/// Gather rows from a (possibly row-sharded) MLC `q4f32_1` GPU weight `Matrix`, dequantizing to f32.
pub const MATRIX_GATHER_ROWS_Q4F32_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> row_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_ids * u.cols;
    if (idx >= total) { return; }
    let c = idx % u.cols;
    let i = idx / u.cols;
    let r = row_ids[i];
    if (r >= u.row_start && r < u.row_start + u.chunk_rows) {
        let local_r = r - u.row_start;
        let k_words = u.cols >> 3u;
        let k_groups = u.cols >> 5u;
        let word = weight_u32[local_r * k_words + (c >> 3u)];
        let nib = (word >> ((c & 7u) * 4u)) & 15u;
        let s = scales[local_r * k_groups + (c >> 5u)];
        out[idx] = (f32(nib) - 7.0) * s;
    }
}
"#;

/// Gather columns from a (possibly row-sharded) MLC `q4f32_1` GPU weight `Matrix` into
/// `[n_ids, total_rows]` f32 (each column `col_ids[i]` becomes output row `i`).
pub const MATRIX_GATHER_COLS_Q4F32_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    total_rows: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> col_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_ids * u.chunk_rows;
    if (idx >= total) { return; }
    let local_r = idx % u.chunk_rows;
    let i = idx / u.chunk_rows;
    let c = col_ids[i];
    if (c >= u.cols) { return; }
    let k_words = u.cols >> 3u;
    let k_groups = u.cols >> 5u;
    let word = weight_u32[local_r * k_words + (c >> 3u)];
    let nib = (word >> ((c & 7u) * 4u)) & 15u;
    let s = scales[local_r * k_groups + (c >> 5u)];
    out[i * u.total_rows + u.row_start + local_r] = (f32(nib) - 7.0) * s;
}
"#;

/// Dots of `m` vectors with selected column segments of one row shard of a weight (f32, packed
/// f16 or MLC `q4f32_1`), accumulated into `out [m, n_ids]`: for id `j` with column `c` and row
/// base `b`, `out[r, j] += Σ_k vecs[r, k] · W[b + k, c]` over the `k < span` whose row `b + k`
/// lies in this shard. A row base of `0xFFFFFFFF` skips the id (it belongs to another weight).
/// `vec_base` and `out_base` offset the vectors and the output (elements), so one dispatch per
/// block can fill its part of a shared output. Each workgroup covers 32 ids for one vector: 8 row slices per id, summed in workgroup memory,
/// so a warp reads 32 neighbouring columns of one row at a time.
pub const MATRIX_COL_DOTS_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    span: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,
    vec_base: u32,
    out_base: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> vecs: array<f32>;
@group(0) @binding(3) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

const SLICES: u32 = 8u;
var<workgroup> partial: array<f32, 256>;

fn weight_at(lr: u32, c: u32) -> f32 {
    if (u.dtype == 1u) {
        let pair = unpack2x16float(weight_u32[lr * ((u.cols + 1u) / 2u) + (c >> 1u)]);
        return select(pair.x, pair.y, (c & 1u) != 0u);
    }
    if (u.dtype == 2u) {
        let word = weight_u32[lr * (u.cols >> 3u) + (c >> 3u)];
        let nib = (word >> ((c & 7u) * 4u)) & 15u;
        return (f32(nib) - 7.0) * scales[lr * (u.cols >> 5u) + (c >> 5u)];
    }
    return bitcast<f32>(weight_u32[lr * u.cols + c]);
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = wg.x * 32u + lid.x;
    let r = wg.y;
    var acc = 0.0;
    var live = false;
    if (j < u.n_ids) {
        let c = ids[2u * j];
        let base = ids[2u * j + 1u];
        if (base != 0xffffffffu && c < u.cols) {
            live = true;
            let lo = max(base, u.row_start);
            let hi = min(base + u.span, u.row_start + u.chunk_rows);
            let v0 = u.vec_base + r * u.span;
            for (var g = lo + lid.y; g < hi; g = g + SLICES) {
                acc = acc + vecs[v0 + (g - base)] * weight_at(g - u.row_start, c);
            }
        }
    }
    partial[lid.y * 32u + lid.x] = acc;
    workgroupBarrier();
    if (lid.y == 0u && live) {
        var s = 0.0;
        for (var y = 0u; y < SLICES; y = y + 1u) {
            s = s + partial[y * 32u + lid.x];
        }
        let o = u.out_base + r * u.n_ids + j;
        out[o] = out[o] + s;
    }
}
"#;

/// Dots of `m` vectors with selected rows of one row shard of a weight (f32, packed f16 or MLC
/// `q4f32_1`), each row first taken as a norm's input reads it: times `gain` (`has_gain != 0`),
/// less its mean (`centred != 0`) and at unit length (`unit != 0`). `out [m, n_ids]`:
/// `out[r, j] = vecs[r] · row(ids[j])`; an id outside this shard is left to its own. Each workgroup
/// covers 32 ids for one vector: 8 column slices per id, summed in workgroup memory.
pub const MATRIX_ROW_DOTS_WGSL: &str = r#"
struct Uniforms {
    n_ids: u32,
    cols: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,
    has_gain: u32,
    centred: u32,
    unit: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> vecs: array<f32>;
@group(0) @binding(3) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<f32>;
@group(0) @binding(5) var<storage, read> gain: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

const SLICES: u32 = 8u;
// Per id and slice: Σ w·v, Σ w², Σ w, Σ v.
var<workgroup> partial: array<vec4<f32>, 256>;

fn weight_at(lr: u32, c: u32) -> f32 {
    if (u.dtype == 1u) {
        let pair = unpack2x16float(weight_u32[lr * ((u.cols + 1u) / 2u) + (c >> 1u)]);
        return select(pair.x, pair.y, (c & 1u) != 0u);
    }
    if (u.dtype == 2u) {
        let word = weight_u32[lr * (u.cols >> 3u) + (c >> 3u)];
        let nib = (word >> ((c & 7u) * 4u)) & 15u;
        return (f32(nib) - 7.0) * scales[lr * (u.cols >> 5u) + (c >> 5u)];
    }
    return bitcast<f32>(weight_u32[lr * u.cols + c]);
}

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = wg.x * 32u + lid.x;
    let r = wg.y;
    var acc = vec4<f32>(0.0);
    var live = false;
    if (j < u.n_ids) {
        let row = ids[j];
        if (row >= u.row_start && row < u.row_start + u.chunk_rows) {
            live = true;
            let lr = row - u.row_start;
            let v0 = r * u.cols;
            for (var c = lid.y; c < u.cols; c = c + SLICES) {
                var w = weight_at(lr, c);
                if (u.has_gain != 0u) { w = w * gain[c]; }
                let v = vecs[v0 + c];
                acc = acc + vec4<f32>(w * v, w * w, w, v);
            }
        }
    }
    partial[lid.y * 32u + lid.x] = acc;
    workgroupBarrier();
    if (lid.y == 0u && live) {
        var s = vec4<f32>(0.0);
        for (var y = 0u; y < SLICES; y = y + 1u) {
            s = s + partial[y * 32u + lid.x];
        }
        var dot = s.x;
        var square = s.y;
        if (u.centred != 0u) {
            let mean = s.z / f32(u.cols);
            dot = dot - mean * s.w;
            square = square - mean * s.z;
        }
        if (u.unit != 0u) { dot = dot / max(sqrt(max(square, 0.0)), 1e-12); }
        out[r * u.n_ids + j] = dot;
    }
}
"#;

/// In-place row preparation on gathered `o_proj` columns `[n_rows, d]`:
/// optionally subtracts each row's mean (`centred != 0`) and multiplies by `gamma[k]` (`has_gamma != 0`).
pub const PREPARE_HEAD_WRITES_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    d: u32,
    centred: u32,
    has_gamma: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;

var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.n_rows) { return; }
    let tid = lid.x;
    let base = row * u.d;
    var mean = 0.0;
    if (u.centred != 0u) {
        var acc = 0.0;
        var k = tid;
        while (k < u.d) {
            acc += w[base + k];
            k += 256u;
        }
        partials[tid] = acc;
        workgroupBarrier();
        if (tid < 128u) { partials[tid] += partials[tid + 128u]; }
        workgroupBarrier();
        if (tid < 64u) { partials[tid] += partials[tid + 64u]; }
        workgroupBarrier();
        if (tid < 32u) { partials[tid] += partials[tid + 32u]; }
        workgroupBarrier();
        if (tid < 16u) { partials[tid] += partials[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { partials[tid] += partials[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { partials[tid] += partials[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { partials[tid] += partials[tid + 2u]; }
        workgroupBarrier();
        mean = (partials[0] + partials[1]) / f32(u.d);
        workgroupBarrier();
    }
    var k = tid;
    while (k < u.d) {
        var val = w[base + k] - mean;
        if (u.has_gamma != 0u) {
            val *= gamma[k];
        }
        w[base + k] = val;
        k += 256u;
    }
}
"#;

/// Batched 16x16 bank-conflict-free Gram matrix kernel on GPU:
/// Given `w [n_heads * hd, d]`, computes `out[h, i, j] = sum_{k=0..d} w[h*hd + i, k] * w[h*hd + j, k]`.
pub const HEAD_WRITE_GRAMS_WGSL: &str = r#"
struct Uniforms {
    n_heads: u32,
    hd: u32,
    d: u32,
    tiles_per_dim: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> tile_a: array<array<f32, 17>, 16>;
var<workgroup> tile_b: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tpd = u.tiles_per_dim;
    let tiles_per_head = tpd * tpd;
    let job = wg.y * u.grid_x + wg.x;
    let h = job / tiles_per_head;
    if (h >= u.n_heads) { return; }
    let rem = job - h * tiles_per_head;
    let ti = rem / tpd;
    let tj = rem - ti * tpd;

    let row_i = ti * 16u + ly;
    let col_j = tj * 16u + lx;
    let b_row = tj * 16u + ly;
    let head_base = h * u.hd;

    var acc = 0.0;
    let k_tiles = (u.d + 15u) / 16u;
    for (var kt = 0u; kt < k_tiles; kt++) {
        let k = kt * 16u + lx;
        if (row_i < u.hd && k < u.d) {
            tile_a[ly][lx] = w[(head_base + row_i) * u.d + k];
        } else {
            tile_a[ly][lx] = 0.0;
        }
        if (b_row < u.hd && k < u.d) {
            tile_b[ly][lx] = w[(head_base + b_row) * u.d + k];
        } else {
            tile_b[ly][lx] = 0.0;
        }
        workgroupBarrier();
        for (var t = 0u; t < 16u; t++) {
            acc += tile_a[ly][t] * tile_b[lx][t];
        }
        workgroupBarrier();
    }
    if (row_i < u.hd && col_j < u.hd) {
        out[(h * u.hd + row_i) * u.hd + col_j] = acc;
    }
}
"#;

/// Sparse in-place logit adjustment for exact device-side top-K sampling:
/// - `mode == 0`: presence/frequency penalties (`logits[id] -= frequency * f32(count) + presence`
///   for entries with `count > 0`, where `aux[i]` holds the `u32` count).
/// - `mode == 1`: additive logit bias (`logits[id] += bitcast<f32>(aux[i])`).
pub const LOGITS_SPARSE_ADJUST_WGSL: &str = r#"
struct Uniforms {
    n: u32,
    vocab: u32,
    presence: f32,
    frequency: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> aux: array<u32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let idx = (wg_id.y * u.grid_x + wg_id.x) * 256u + local_id.x;
    if (idx >= u.n) { return; }
    let tid = ids[idx];
    if (tid >= u.vocab) { return; }
    if (u.mode == 0u) {
        let cnt = aux[idx];
        if (cnt > 0u) {
            logits[tid] = logits[tid] - (u.frequency * f32(cnt) + u.presence);
        }
    } else {
        logits[tid] = logits[tid] + bitcast<f32>(aux[idx]);
    }
}
"#;

/// 256-bin workgroup-reduced radix histogram over order-preserving `f32 -> u32` keys.
/// Only counts elements matching `(key & prefix_mask) == prefix_val`.
pub const LOGITS_RADIX_HIST_WGSL: &str = r#"
struct Uniforms {
    vocab: u32,
    prefix_val: u32,
    prefix_mask: u32,
    shift: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

fn f32_to_ordered_u32(v: f32) -> u32 {
    let b_raw = bitcast<u32>(v);
    if ((b_raw & 0x7F800000u) == 0x7F800000u && (b_raw & 0x007FFFFFu) != 0u) {
        return 0u;
    }
    let b = select(b_raw, 0u, (b_raw & 0x7FFFFFFFu) == 0u);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    atomicStore(&local_hist[lid], 0u);
    workgroupBarrier();

    let idx = (wg_id.y * u.grid_x + wg_id.x) * 256u + lid;
    if (idx < u.vocab) {
        let key = f32_to_ordered_u32(logits[idx]);
        if ((key & u.prefix_mask) == u.prefix_val) {
            let bin = (key >> u.shift) & 0xFFu;
            atomicAdd(&local_hist[bin], 1u);
        }
    }
    workgroupBarrier();

    let c = atomicLoad(&local_hist[lid]);
    if (c > 0u) {
        atomicAdd(&hist[lid], c);
    }
}
"#;

/// Count elements equal to exact 32-bit ordered key `thresh` in each contiguous 256-id block.
/// Used only when massive exact ties prevent early exit after the 4 radix passes.
pub const LOGITS_TIE_BLOCK_COUNT_WGSL: &str = r#"
struct Uniforms {
    vocab: u32,
    thresh: u32,
    grid_x: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> block_counts: array<u32>;

var<workgroup> shared_cnt: array<u32, 256>;

fn f32_to_ordered_u32(v: f32) -> u32 {
    let b_raw = bitcast<u32>(v);
    if ((b_raw & 0x7F800000u) == 0x7F800000u && (b_raw & 0x007FFFFFu) != 0u) {
        return 0u;
    }
    let b = select(b_raw, 0u, (b_raw & 0x7FFFFFFFu) == 0u);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let block_idx = wg_id.y * u.grid_x + wg_id.x;
    let lid = local_id.x;
    let idx = block_idx * 256u + lid;
    var match_flag: u32 = 0u;
    if (idx < u.vocab) {
        let key = f32_to_ordered_u32(logits[idx]);
        if (key == u.thresh) {
            match_flag = 1u;
        }
    }
    shared_cnt[lid] = match_flag;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid < stride) {
            shared_cnt[lid] = shared_cnt[lid] + shared_cnt[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid == 0u) {
        block_counts[block_idx] = shared_cnt[0];
    }
}
"#;

/// Gather all `(id, logit)` pairs where `key > thresh || (key == thresh && id < tie_id_limit)`.
pub const LOGITS_THRESHOLD_GATHER_WGSL: &str = r#"
struct Uniforms {
    vocab: u32,
    thresh: u32,
    tie_id_limit: u32,
    capacity: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> out_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_vals: array<f32>;

fn f32_to_ordered_u32(v: f32) -> u32 {
    let b_raw = bitcast<u32>(v);
    if ((b_raw & 0x7F800000u) == 0x7F800000u && (b_raw & 0x007FFFFFu) != 0u) {
        return 0u;
    }
    let b = select(b_raw, 0u, (b_raw & 0x7FFFFFFFu) == 0u);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let idx = (wg_id.y * u.grid_x + wg_id.x) * 256u + local_id.x;
    if (idx >= u.vocab) { return; }
    let v = logits[idx];
    let key = f32_to_ordered_u32(v);
    if (key > u.thresh || (key == u.thresh && idx < u.tie_id_limit)) {
        let pos = atomicAdd(&out_count[0], 1u);
        if (pos < u.capacity) {
            out_ids[pos] = idx;
            out_vals[pos] = v;
        }
    }
}
"#;

/// Coalesced single-row lens projection:
/// `out[row_idx, col_offset + n] = dot(vectors[row_idx, :], w[n, :])`
/// Workgroup computes 4 output coordinates (`lid.y in 0..4`) with 64 threads reducing along `d`.
pub const LENS_MATVEC_ROW_WGSL: &str = r#"
struct Uniforms {
    row_idx: u32,
    n_chunk: u32,
    dim: u32,
    col_offset: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> vectors: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partials: array<array<f32, 64>, 4>;

@compute @workgroup_size(64, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let row = job * 4u + lid.y;
    let tid = lid.x;

    var acc: f32 = 0.0;
    if (row < u.n_chunk) {
        let x_base = u.row_idx * u.dim;
        let w_base = row * u.dim;
        var k = tid;
        while (k < u.dim) {
            acc += vectors[x_base + k] * w[w_base + k];
            k += 64u;
        }
    }
    partials[lid.y][tid] = acc;
    workgroupBarrier();

    if (tid < 32u) { partials[lid.y][tid] += partials[lid.y][tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { partials[lid.y][tid] += partials[lid.y][tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { partials[lid.y][tid] += partials[lid.y][tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { partials[lid.y][tid] += partials[lid.y][tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { partials[lid.y][tid] += partials[lid.y][tid + 2u]; }
    workgroupBarrier();

    if (tid == 0u && row < u.n_chunk) {
        out[u.row_idx * u.dim + u.col_offset + row] = partials[lid.y][0] + partials[lid.y][1];
    }
}
"#;

/// Reduce per-block `(max, sum_exp, ...)` stats across `total_blocks` into exact per-row
/// `row_lse[row] = g_max + log(sum_b sum_exp_b * exp(max_b - g_max))`.
/// One workgroup per row via `dispatch_rows(n_rows)`.
pub const LENS_ROW_LSE_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    total_blocks: u32,
    grid_x: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> block_stats: array<f32>;
@group(0) @binding(2) var<storage, read_write> row_lse: array<f32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_sum: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.n_rows) { return; }
    let tid = lid.x;
    let row_blk_base = row * u.total_blocks;

    var local_max: f32 = -3.402823466e+38;
    var b = tid;
    while (b < u.total_blocks) {
        let bm = block_stats[(row_blk_base + b) * 4u];
        local_max = max(local_max, bm);
        b += 256u;
    }
    smem_val[tid] = local_max;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) { smem_val[tid] = max(smem_val[tid], smem_val[tid + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let g_max = smem_val[0];

    var local_sum: f32 = 0.0;
    b = tid;
    while (b < u.total_blocks) {
        let base = (row_blk_base + b) * 4u;
        let bm = block_stats[base + 0u];
        let se = block_stats[base + 1u];
        if (se > 0.0 && bm > -1.0e30) {
            local_sum += se * exp(bm - g_max);
        }
        b += 256u;
    }
    smem_sum[tid] = local_sum;
    workgroupBarrier();
    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) { smem_sum[tid] += smem_sum[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        let s = smem_sum[0];
        row_lse[row] = select(0.0, g_max + log(s), s > 0.0);
    }
}
"#;

/// Merge blockwise top-k candidates across all blocks for each row into exact global top-`k_out`
/// (`value desc, id asc`). Because blockwise candidate IDs are strictly unique per row across all
/// disjoint vocab blocks, tracking `(prev_val, prev_id)` filters already-picked ranks in O(1).
/// When `apply_softmax != 0u`, outputs `exp(val - row_lse[row])` instead of raw `val`.
pub const LENS_MERGE_TOPK_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    n_candidates: u32, // total_blocks * k_cand
    k_out: u32,
    apply_softmax: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> cand_vals: array<f32>;
@group(0) @binding(2) var<storage, read> cand_ids: array<u32>;
@group(0) @binding(3) var<storage, read> row_lse: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vals: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_ids: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.n_rows) { return; }
    let tid = lid.x;
    let in_base = row * u.n_candidates;
    let out_base = row * u.k_out;
    let lse = select(0.0, row_lse[row], u.apply_softmax != 0u);

    var prev_val: f32 = 3.402823466e+38;
    var prev_id: u32 = 0u;

    for (var rank = 0u; rank < u.k_out; rank++) {
        var b_val: f32 = -3.402823466e+38;
        var b_idx: u32 = 0xffffffffu;
        var c = tid;
        while (c < u.n_candidates) {
            let id = cand_ids[in_base + c];
            if (id != 0xffffffffu) {
                let v = cand_vals[in_base + c];
                let already = (rank > 0u) && (v > prev_val || (v == prev_val && id <= prev_id));
                if (!already && (v > b_val || (v == b_val && id < b_idx))) {
                    b_val = v;
                    b_idx = id;
                }
            }
            c += 256u;
        }
        smem_val[tid] = b_val;
        smem_idx[tid] = b_idx;
        workgroupBarrier();

        var stride = 128u;
        while (stride > 0u) {
            if (tid < stride) {
                let ov = smem_val[tid + stride];
                let oi = smem_idx[tid + stride];
                let cv = smem_val[tid];
                let ci = smem_idx[tid];
                if (ov > cv || (ov == cv && oi < ci)) {
                    smem_val[tid] = ov;
                    smem_idx[tid] = oi;
                }
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let win_val = smem_val[0];
        let win_id = smem_idx[0];
        prev_val = win_val;
        prev_id = win_id;
        if (tid == 0u) {
            if (win_id == 0xffffffffu) {
                out_ids[out_base + rank] = 0u;
                out_vals[out_base + rank] = 0.0;
            } else {
                out_ids[out_base + rank] = win_id;
                out_vals[out_base + rank] = select(win_val, exp(win_val - lse), u.apply_softmax != 0u);
            }
        }
        workgroupBarrier();
    }
}
"#;

/// Fused full-vocabulary aggregate block top-`w`:
/// For each token column `c` in a 2048-col vocab block, computes
/// `strength(c) = (1 / n_layers) * sum_{l=0..n_layers-1} exp(logits[l, c] - row_lse[l])`
/// into thread-local registers (single VRAM pass over `chunk_logits`), then selects exact
/// block top-`w` (`strength desc, global_id asc`).
pub const LENS_AGG_BLOCK_TOPK_WGSL: &str = r#"
struct Uniforms {
    n_layers: u32,
    cols: u32,
    w: u32,            // <= 256
    n_blocks: u32,
    block_cols: u32,   // <= 2048
    col_offset: u32,
    blk_offset: u32,
    inv_n_layers: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> row_lse: array<f32>;
@group(0) @binding(3) var<storage, read_write> agg_vals: array<f32>; // [total_blocks * w]
@group(0) @binding(4) var<storage, read_write> agg_ids: array<u32>;  // [total_blocks * w]

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

fn sanitize(v: f32) -> f32 {
    if (v != v || v < -3.402823466e+38) { return -3.402823466e+38; }
    return v;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let blk = wg.y * u.grid_x + wg.x;
    if (blk >= u.n_blocks) { return; }
    let tid = lid.x;

    let c_start = blk * u.block_cols;
    let c_end = min(c_start + u.block_cols, u.cols);

    var reg_v: array<f32, 8>;
    var reg_id: array<u32, 8>;
    var reg_n: u32 = 0u;
    var alive_mask: u32 = 0u;

    var c = c_start + tid;
    while (c < c_end && reg_n < 8u) {
        var sum_p: f32 = 0.0;
        for (var l = 0u; l < u.n_layers; l++) {
            let z = sanitize(logits[l * u.cols + c]);
            sum_p += exp(z - row_lse[l]);
        }
        reg_v[reg_n] = sum_p * u.inv_n_layers;
        reg_id[reg_n] = u.col_offset + c;
        alive_mask = alive_mask | (1u << reg_n);
        reg_n += 1u;
        c += 256u;
    }

    let out_base = (u.blk_offset + blk) * u.w;
    for (var rank = 0u; rank < u.w; rank++) {
        var b_val: f32 = -3.402823466e+38;
        var b_idx: u32 = 0xffffffffu;
        for (var i = 0u; i < reg_n; i++) {
            if (((alive_mask >> i) & 1u) != 0u) {
                let v = reg_v[i];
                let g_id = reg_id[i];
                if (v > b_val || (v == b_val && g_id < b_idx)) {
                    b_val = v;
                    b_idx = g_id;
                }
            }
        }
        smem_val[tid] = b_val;
        smem_idx[tid] = b_idx;
        workgroupBarrier();

        var stride = 128u;
        while (stride > 0u) {
            if (tid < stride) {
                let ov = smem_val[tid + stride];
                let oi = smem_idx[tid + stride];
                let cv = smem_val[tid];
                let ci = smem_idx[tid];
                if (ov > cv || (ov == cv && oi < ci)) {
                    smem_val[tid] = ov;
                    smem_idx[tid] = oi;
                }
            }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let win_id = smem_idx[0];
        if (tid == 0u) {
            agg_vals[out_base + rank] = smem_val[0];
            agg_ids[out_base + rank] = win_id;
        }
        for (var i = 0u; i < reg_n; i++) {
            if (reg_id[i] == win_id) {
                alive_mask = alive_mask & ~(1u << i);
            }
        }
        workgroupBarrier();
    }
}
"#;

/// Gather exact per-layer probabilities `p_l(agg_ids[r]) = exp(logits[l, tok - col_offset] - row_lse[l])`
/// into flattened `[w, n_layers]` across vocab chunks.
pub const LENS_AGG_GATHER_PROBS_WGSL: &str = r#"
struct Uniforms {
    n_layers: u32,
    cols: u32,
    w: u32,
    col_offset: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> row_lse: array<f32>;
@group(0) @binding(3) var<storage, read> agg_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_probs: array<f32>; // [w * n_layers]

fn sanitize(v: f32) -> f32 {
    if (v != v || v < -3.402823466e+38) { return -3.402823466e+38; }
    return v;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.w * u.n_layers;
    if (idx >= total) { return; }
    let rank = idx / u.n_layers;
    let layer = idx - rank * u.n_layers;
    let tok = agg_ids[rank];
    if (tok >= u.col_offset && tok < u.col_offset + u.cols) {
        let z = sanitize(logits[layer * u.cols + (tok - u.col_offset)]);
        out_probs[idx] = exp(z - row_lse[layer]);
    }
}
"#;
