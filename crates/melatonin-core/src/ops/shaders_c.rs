//! Phase C2 WGSL kernels: sharded vocab logsumexp + top-k (R-lens, S-lens, GPU sampling),
//! SAE encode/decode (ReLU & JumpReLU), unit activity pole top-k reducers, attention row gather,
//! and static weight matrix row/col dequantizing gathers (both f32 and packed f16).

/// Per-row block reduction over a `[N, cols]` slice computing `(max_val, sum_exp, entropy_num)`
/// and local top-k (`k <= 32`) per `(row, block)` tile.
/// Every workgroup handles 1 `(row, block)` of `block_size` columns (e.g. 2048 cols/block),
/// using `dispatch_rows(N * n_blocks)` so no dispatch dimension ever exceeds 65535.
pub const VOCAB_BLOCK_STATS_TOPK_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    k: u32,            // <= 256
    n_blocks: u32,
    block_cols: u32,
    col_offset: u32,   // global vocab offset of this shard
    inv_temp: f32,     // 1.0 for lens read; 1.0 / T for temperature sampling
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> block_stats: array<f32>; // [n_rows * n_blocks * 4]: max, sum_exp, sum_x_exp, 0
@group(0) @binding(3) var<storage, read_write> top_vals: array<f32>;    // [n_rows * n_blocks * k]
@group(0) @binding(4) var<storage, read_write> top_ids: array<u32>;     // [n_rows * n_blocks * k]

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;
var<workgroup> smem_sum: array<f32, 256>;
var<workgroup> smem_xsum: array<f32, 256>;
var<workgroup> picked_ids: array<u32, 256>;

fn sanitize(v: f32) -> f32 {
    // NaN check: v != v
    if (v != v) { return -3.402823466e+38; }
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

    // 1. Block max
    var local_max: f32 = -3.402823466e+38;
    var c = c_start + tid;
    while (c < c_end) {
        let v = sanitize(logits[row_base + c]) * u.inv_temp;
        local_max = max(local_max, v);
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

    // 2. Block sum(exp(v - blk_max)) and sum(v * exp(v - blk_max)) for exact entropy
    var s_exp: f32 = 0.0;
    var s_xexp: f32 = 0.0;
    c = c_start + tid;
    while (c < c_end) {
        let v = sanitize(logits[row_base + c]) * u.inv_temp;
        if (v > -1.0e30) {
            let e = exp(v - blk_max);
            s_exp += e;
            s_xexp += v * e;
        }
        c += 256u;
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
        let st_base = job * 4u;
        block_stats[st_base + 0u] = blk_max;
        block_stats[st_base + 1u] = smem_sum[0];
        block_stats[st_base + 2u] = smem_xsum[0];
        block_stats[st_base + 3u] = 0.0;
    }

    // 3. Exact top-k within this block (value descending, index ascending on tie)
    let out_base = job * u.k;
    for (var rank = 0u; rank < u.k; rank++) {
        var b_val: f32 = -3.402823466e+38;
        var b_idx: u32 = 0xffffffffu;
        c = c_start + tid;
        while (c < c_end) {
            let g_id = u.col_offset + c;
            var skip = false;
            for (var p = 0u; p < rank; p++) {
                if (picked_ids[p] == g_id) { skip = true; break; }
            }
            if (!skip) {
                let v = sanitize(logits[row_base + c]) * u.inv_temp;
                if (v > b_val || (v == b_val && g_id < b_idx)) {
                    b_val = v;
                    b_idx = g_id;
                }
            }
            c += 256u;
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
        if (tid == 0u) {
            picked_ids[rank] = smem_idx[0];
            top_vals[out_base + rank] = smem_val[0];
            top_ids[out_base + rank] = smem_idx[0];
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

/// S-lens footprint affine post-processing per vocab shard:
/// `z[row, c] = (scale_e * dot[row, c] - u_dot_mean[row]) * inv_denom[row]`, with masked IDs -> -inf.
pub const FOOTPRINT_AFFINE_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    col_offset: u32,
    n_masked: u32,
    scale_e: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;
@group(0) @binding(2) var<storage, read> u_dot_mean: array<f32>;
@group(0) @binding(3) var<storage, read> inv_denom: array<f32>;
@group(0) @binding(4) var<storage, read> mask_ids: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.cols;
    if (idx >= total) { return; }
    let c = idx % u.cols;
    let row = idx / u.cols;
    let tok = u.col_offset + c;
    for (var m = 0u; m < u.n_masked; m++) {
        if (mask_ids[m] == tok) {
            scores[idx] = -3.402823466e+38;
            return;
        }
    }
    scores[idx] = (u.scale_e * scores[idx] - u_dot_mean[row]) * inv_denom[row];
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
