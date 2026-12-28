//! Pure WGSL compute kernels for `melatonin`.
//!
//! All activations and accumulations are `f32`. Shaders are intentionally self-contained and
//! decoupled from model graphs so a later optimization pass can swap kernels one at a time.

/// Embedding lookup over one row-sharded chunk `[chunk_rows, dim]` starting at `row_start`.
pub const EMBED_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> token_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.dim;
    if (idx >= total) {
        return;
    }
    let tok_idx = idx / u.dim;
    let d = idx - tok_idx * u.dim;
    let id = token_ids[tok_idx];
    if (id >= u.row_start && id < u.row_start + u.chunk_rows) {
        out[idx] = weight[(id - u.row_start) * u.dim + d];
    }
}
"#;

/// Packed-f16 embedding lookup (`weight` holds `ceil(dim / 2)` packed `u32` pairs per row).
/// Output activations are f32.
pub const EMBED_F16_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> token_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.dim;
    if (idx >= total) {
        return;
    }
    let tok_idx = idx / u.dim;
    let d = idx - tok_idx * u.dim;
    let id = token_ids[tok_idx];
    if (id >= u.row_start && id < u.row_start + u.chunk_rows) {
        let k_packed = (u.dim + 1u) / 2u;
        let word = weight[(id - u.row_start) * k_packed + (d >> 1u)];
        let pair = unpack2x16float(word);
        out[idx] = select(pair.x, pair.y, (d & 1u) != 0u);
    }
}
"#;

/// MLC `q4f32_1` embedding lookup (`weight` holds `dim / 8` packed `u32`s per row, `scales` holds
/// `dim / 32` `f32` group scales per row; zero-point `7`). Output activations are f32.
pub const EMBED_Q4F32_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> token_ids: array<u32>;
@group(0) @binding(2) var<storage, read> weight: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.dim;
    if (idx >= total) {
        return;
    }
    let tok_idx = idx / u.dim;
    let d = idx - tok_idx * u.dim;
    let id = token_ids[tok_idx];
    if (id >= u.row_start && id < u.row_start + u.chunk_rows) {
        let local_r = id - u.row_start;
        let k_words = u.dim >> 3u;
        let k_groups = u.dim >> 5u;
        let word = weight[local_r * k_words + (d >> 3u)];
        let nib = (word >> ((d & 7u) * 4u)) & 15u;
        let s = scales[local_r * k_groups + (d >> 5u)];
        out[idx] = (f32(nib) - 7.0) * s;
    }
}
"#;

/// Coalesced GEMV for decode / small batch (`M <= 4`): `Y[m, col_offset + n] = dot(X[m, :], W[n, :]) (+ bias)`.
/// Workgroup computes 4 output rows (`lid.y in 0..4`), with 64 threads per row reducing along `K`.
pub const MATMUL_GEMV_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> partials: array<array<f32, 64>, 4>;

@compute @workgroup_size(64, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row = (job - m_idx * n_groups) * 4u + lid.y;
    let tid = lid.x;

    var acc: f32 = 0.0;
    if (row < u.n_chunk && m_idx < u.m) {
        let x_base = m_idx * u.k;
        let w_base = row * u.k;
        var k_idx = tid;
        while (k_idx < u.k) {
            acc += x[x_base + k_idx] * w[w_base + k_idx];
            k_idx += 64u;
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

    if (tid == 0u && row < u.n_chunk && m_idx < u.m) {
        var val = partials[lid.y][0] + partials[lid.y][1];
        if (u.has_bias != 0u) {
            val += bias[u.col_offset + row];
        }
        y[m_idx * u.n_total + u.col_offset + row] = val;
    }
}
"#;

/// 16x16 shared-memory tiled GEMM for prefill (`M > 4`): `Y[m, col_offset + n] = X[m, :] @ W[n, :]^T (+ bias)`.
pub const MATMUL_TILED_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<f32, 16>, 16>;
var<workgroup> tile_w: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let n_tiles = (u.n_chunk + 15u) / 16u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;
    let m_row = tm * 16u + ly;
    let n_col = tn * 16u + lx;
    let w_load_row = tn * 16u + ly;

    var acc: f32 = 0.0;
    let num_tiles = (u.k + 15u) / 16u;

    for (var tile = 0u; tile < num_tiles; tile++) {
        let k_col = tile * 16u + lx;
        if (m_row < u.m && k_col < u.k) {
            tile_x[ly][lx] = x[m_row * u.k + k_col];
        } else {
            tile_x[ly][lx] = 0.0;
        }
        if (w_load_row < u.n_chunk && k_col < u.k) {
            tile_w[ly][lx] = w[w_load_row * u.k + k_col];
        } else {
            tile_w[ly][lx] = 0.0;
        }
        workgroupBarrier();

        for (var t = 0u; t < 16u; t++) {
            acc += tile_x[ly][t] * tile_w[lx][t];
        }
        workgroupBarrier();
    }

    if (m_row < u.m && n_col < u.n_chunk) {
        if (u.has_bias != 0u) {
            acc += bias[u.col_offset + n_col];
        }
        y[m_row * u.n_total + u.col_offset + n_col] = acc;
    }
}
"#;

/// Coalesced GEMV for packed-f16 weights (`w` holds `[n_chunk, ceil(k / 2)]` `u32` words).
/// Unpacks via core WGSL `unpack2x16float` (no `shader-f16` required); activations & accumulation are f32.
/// Vectorized warp-per-row GEMV (`32 x 4`, 8 f16 weights per iteration on 8-aligned `k`).
pub const MATMUL_GEMV_F16_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> partials: array<array<f32, 32>, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row = (job - m_idx * n_groups) * 4u + lid.y;
    let tid = lid.x;

    var acc: f32 = 0.0;
    if (row < u.n_chunk && m_idx < u.m) {
        let k_packed = (u.k + 1u) / 2u;
        let x_base = m_idx * u.k;
        let w_base = row * k_packed;
        let fast_quads = u.k >> 3u;
        var q = tid;
        while (q < fast_quads) {
            let p0 = w_base + q * 4u;
            let k0 = x_base + q * 8u;
            let a = unpack2x16float(w[p0]);
            let b = unpack2x16float(w[p0 + 1u]);
            let c = unpack2x16float(w[p0 + 2u]);
            let d = unpack2x16float(w[p0 + 3u]);
            let x0 = vec4<f32>(x[k0], x[k0 + 1u], x[k0 + 2u], x[k0 + 3u]);
            let x1 = vec4<f32>(x[k0 + 4u], x[k0 + 5u], x[k0 + 6u], x[k0 + 7u]);
            acc += dot(x0, vec4<f32>(a.x, a.y, b.x, b.y)) + dot(x1, vec4<f32>(c.x, c.y, d.x, d.y));
            q += 32u;
        }
        let tail_start = fast_quads * 4u;
        var p = tail_start + tid;
        while (p < k_packed) {
            let pair = unpack2x16float(w[w_base + p]);
            let k0 = p * 2u;
            acc += x[x_base + k0] * pair.x;
            if (k0 + 1u < u.k) {
                acc += x[x_base + k0 + 1u] * pair.y;
            }
            p += 32u;
        }
    }
    partials[lid.y][tid] = acc;
    workgroupBarrier();

    if (tid < 16u) { partials[lid.y][tid] += partials[lid.y][tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { partials[lid.y][tid] += partials[lid.y][tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { partials[lid.y][tid] += partials[lid.y][tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { partials[lid.y][tid] += partials[lid.y][tid + 2u]; }
    workgroupBarrier();

    if (tid == 0u && row < u.n_chunk && m_idx < u.m) {
        var val = partials[lid.y][0] + partials[lid.y][1];
        if (u.has_bias != 0u) {
            val += bias[u.col_offset + row];
        }
        y[m_idx * u.n_total + u.col_offset + row] = val;
    }
}
"#;

/// 16x16 bank-conflict-free shared-memory tiled GEMM for packed-f16 weights with f32 activations.
/// Each packed u32 weight word is read and unpacked once per pair (halving global weight reads).
pub const MATMUL_TILED_F16_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<f32, 17>, 16>;
var<workgroup> tile_w: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let n_tiles = (u.n_chunk + 15u) / 16u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;
    let m_row = tm * 16u + ly;
    let n_col = tn * 16u + lx;
    let w_load_row = tn * 16u + ly;

    let k_packed = (u.k + 1u) / 2u;
    var acc: f32 = 0.0;
    let num_tiles = (u.k + 15u) / 16u;

    for (var tile = 0u; tile < num_tiles; tile++) {
        let k_col = tile * 16u + lx;
        if (m_row < u.m && k_col < u.k) {
            tile_x[ly][lx] = x[m_row * u.k + k_col];
        } else {
            tile_x[ly][lx] = 0.0;
        }
        if ((lx & 1u) == 0u) {
            if (w_load_row < u.n_chunk && k_col < u.k) {
                let pair = unpack2x16float(w[w_load_row * k_packed + (k_col >> 1u)]);
                tile_w[ly][lx] = pair.x;
                tile_w[ly][lx + 1u] = select(0.0, pair.y, k_col + 1u < u.k);
            } else {
                tile_w[ly][lx] = 0.0;
                tile_w[ly][lx + 1u] = 0.0;
            }
        }
        workgroupBarrier();

        for (var t = 0u; t < 16u; t++) {
            acc += tile_x[ly][t] * tile_w[lx][t];
        }
        workgroupBarrier();
    }

    if (m_row < u.m && n_col < u.n_chunk) {
        if (u.has_bias != 0u) {
            acc += bias[u.col_offset + n_col];
        }
        y[m_row * u.n_total + u.col_offset + n_col] = acc;
    }
}
"#;

/// Vectorized warp-per-row GEMV for MLC `q4f32_1` weights (`M <= 4`).
/// Each workgroup (`32 x 4`) computes 4 output rows with 32 threads per row; each thread loads one
/// `vec4<u32>` (32 4-bit weights = 1 quantization group) and one `f32` scale per iteration, factoring
/// the group scale out of the 32-element inner dot product (`fma(group_dot, s, acc)`).
pub const MATMUL_GEMV_Q4F32_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> scales: array<f32>;

var<workgroup> partials: array<array<f32, 32>, 4>;

fn unpack_dot8(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let q0 = vec4<f32>(
        f32(word & 15u),
        f32((word >> 4u) & 15u),
        f32((word >> 8u) & 15u),
        f32((word >> 12u) & 15u),
    ) - vec4<f32>(7.0);
    let q1 = vec4<f32>(
        f32((word >> 16u) & 15u),
        f32((word >> 20u) & 15u),
        f32((word >> 24u) & 15u),
        f32((word >> 28u) & 15u),
    ) - vec4<f32>(7.0);
    return dot(x0, q0) + dot(x1, q1);
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_row_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_row_groups;
    let row = (job - m_idx * n_row_groups) * 4u + lid.y;
    let tid = lid.x;

    var acc: f32 = 0.0;
    if (row < u.n_chunk && m_idx < u.m) {
        let n_qgroups = u.k >> 5u;
        let x_vec_base = m_idx * (u.k >> 2u);
        let w_grp_base = row * n_qgroups;
        var g = tid;
        while (g < n_qgroups) {
            let w4 = w[w_grp_base + g];
            let s = scales[w_grp_base + g];
            let xb = x_vec_base + (g << 3u);
            var gdot = unpack_dot8(w4.x, x[xb], x[xb + 1u]);
            gdot += unpack_dot8(w4.y, x[xb + 2u], x[xb + 3u]);
            gdot += unpack_dot8(w4.z, x[xb + 4u], x[xb + 5u]);
            gdot += unpack_dot8(w4.w, x[xb + 6u], x[xb + 7u]);
            acc = fma(gdot, s, acc);
            g += 32u;
        }
    }
    partials[lid.y][tid] = acc;
    workgroupBarrier();

    if (tid < 16u) { partials[lid.y][tid] += partials[lid.y][tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { partials[lid.y][tid] += partials[lid.y][tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { partials[lid.y][tid] += partials[lid.y][tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { partials[lid.y][tid] += partials[lid.y][tid + 2u]; }
    workgroupBarrier();

    if (tid == 0u && row < u.n_chunk && m_idx < u.m) {
        var val = partials[lid.y][0] + partials[lid.y][1];
        if (u.has_bias != 0u) {
            val += bias[u.col_offset + row];
        }
        y[m_idx * u.n_total + u.col_offset + row] = val;
    }
}
"#;

/// 32x32 register-blocked (2x2 per thread on 16x16 workgroup) tiled GEMM for MLC `q4f32_1` prefill (`M > 4`).
/// Tiles `K` by `32` (exact Q4 group size), dequantizing each 32x32 weight tile once into padded shared memory
/// (8.25 KiB total workgroup storage) and reusing it across all 32 rows of `X`.
pub const MATMUL_TILED_Q4F32_WGSL: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> scales: array<f32>;

var<workgroup> tile_x: array<array<f32, 33>, 32>;
var<workgroup> tile_w: array<array<f32, 33>, 32>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_chunk + 31u) / 32u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_vec = u.k >> 2u;
    let k_words = u.k >> 3u;
    let num_groups = u.k >> 5u;

    let xr = tid >> 3u;
    let xc4 = tid & 7u;
    let xc = xc4 << 2u;
    let gm_load = tm * 32u + xr;

    let wr = tid >> 2u;
    let wi = tid & 3u;
    let wc = wi << 3u;
    let gn_load = tn * 32u + wr;

    var acc00: f32 = 0.0;
    var acc01: f32 = 0.0;
    var acc10: f32 = 0.0;
    var acc11: f32 = 0.0;

    for (var g = 0u; g < num_groups; g++) {
        // Load 32x32 tile of X: 256 threads each load one vec4<f32>
        if (gm_load < u.m) {
            let xv = x[gm_load * k_vec + (g << 3u) + xc4];
            tile_x[xr][xc] = xv.x;
            tile_x[xr][xc + 1u] = xv.y;
            tile_x[xr][xc + 2u] = xv.z;
            tile_x[xr][xc + 3u] = xv.w;
        } else {
            tile_x[xr][xc] = 0.0;
            tile_x[xr][xc + 1u] = 0.0;
            tile_x[xr][xc + 2u] = 0.0;
            tile_x[xr][xc + 3u] = 0.0;
        }

        // Load & dequantize 32x32 tile of W: first 128 threads each unpack one u32 (8 nibbles)
        if (tid < 128u) {
            if (gn_load < u.n_chunk) {
                let word = w[gn_load * k_words + (g << 2u) + wi];
                let s = scales[gn_load * num_groups + g];
                tile_w[wr][wc] = (f32(word & 15u) - 7.0) * s;
                tile_w[wr][wc + 1u] = (f32((word >> 4u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 2u] = (f32((word >> 8u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 3u] = (f32((word >> 12u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 4u] = (f32((word >> 16u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 5u] = (f32((word >> 20u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 6u] = (f32((word >> 24u) & 15u) - 7.0) * s;
                tile_w[wr][wc + 7u] = (f32((word >> 28u) & 15u) - 7.0) * s;
            } else {
                tile_w[wr][wc] = 0.0;
                tile_w[wr][wc + 1u] = 0.0;
                tile_w[wr][wc + 2u] = 0.0;
                tile_w[wr][wc + 3u] = 0.0;
                tile_w[wr][wc + 4u] = 0.0;
                tile_w[wr][wc + 5u] = 0.0;
                tile_w[wr][wc + 6u] = 0.0;
                tile_w[wr][wc + 7u] = 0.0;
            }
        }
        workgroupBarrier();

        for (var t = 0u; t < 32u; t++) {
            let x0 = tile_x[ly][t];
            let x1 = tile_x[ly + 16u][t];
            let w0 = tile_w[lx][t];
            let w1 = tile_w[lx + 16u][t];
            acc00 = fma(x0, w0, acc00);
            acc01 = fma(x0, w1, acc01);
            acc10 = fma(x1, w0, acc10);
            acc11 = fma(x1, w1, acc11);
        }
        workgroupBarrier();
    }

    let m0 = tm * 32u + ly;
    let m1 = m0 + 16u;
    let n0 = tn * 32u + lx;
    let n1 = n0 + 16u;

    if (m0 < u.m && n0 < u.n_chunk) {
        if (u.has_bias != 0u) { acc00 += bias[u.col_offset + n0]; }
        y[m0 * u.n_total + u.col_offset + n0] = acc00;
    }
    if (m0 < u.m && n1 < u.n_chunk) {
        if (u.has_bias != 0u) { acc01 += bias[u.col_offset + n1]; }
        y[m0 * u.n_total + u.col_offset + n1] = acc01;
    }
    if (m1 < u.m && n0 < u.n_chunk) {
        if (u.has_bias != 0u) { acc10 += bias[u.col_offset + n0]; }
        y[m1 * u.n_total + u.col_offset + n0] = acc10;
    }
    if (m1 < u.m && n1 < u.n_chunk) {
        if (u.has_bias != 0u) { acc11 += bias[u.col_offset + n1]; }
        y[m1 * u.n_total + u.col_offset + n1] = acc11;
    }
}
"#;

/// Exact f32 RMSNorm over the trailing dimension: supports standard `w`, zero-centered `1 + w`,
/// and weightless modes.
pub const RMS_NORM_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,     // 0 = standard (w), 1 = zero-centered (1 + w), 2 = weightless (1.0)
    grid_x: u32,
    w_rows: u32,   // weight rows the rows take in turn (0 or 1 = one shared weight)
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) {
        return;
    }
    let tid = lid.x;
    let base = row * u.dim;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < u.dim) {
        let v = x[base + i];
        sum_sq += v * v;
        i += 256u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(smem[0] / f32(u.dim) + u.eps);
    let w_base = (row % max(u.w_rows, 1u)) * u.dim;

    i = tid;
    while (i < u.dim) {
        var scale: f32 = 1.0;
        if (u.mode == 0u) {
            scale = weight[w_base + i];
        } else if (u.mode == 1u) {
            scale = 1.0 + weight[w_base + i];
        }
        out[base + i] = x[base + i] * inv_rms * scale;
        i += 256u;
    }
}
"#;

/// Half-rotation RoPE supporting partial `rotary_dim <= head_dim` and precomputed `inv_freq`.
/// Operates directly on `[batch, seq_len, n_heads, head_dim]`.
pub const ROPE_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    attn_scaling: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_rot = u.rotary_dim / 2u;
    let pass_dim = u.head_dim - u.rotary_dim;
    let work_per_head = half_rot + pass_dim;
    let total_heads = u.batch * u.seq_len * u.n_heads;
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= total_heads * work_per_head) {
        return;
    }
    let head_linear = idx / work_per_head;
    let j = idx - head_linear * work_per_head;

    let h = head_linear % u.n_heads;
    let bt = head_linear / u.n_heads;
    let t = bt % u.seq_len;
    let base = head_linear * u.head_dim;

    if (j < half_rot) {
        let pos = f32(u.pos_offset + t);
        let angle = pos * inv_freq[j];
        let c = cos(angle) * u.attn_scaling;
        let s = sin(angle) * u.attn_scaling;
        let x0 = x[base + j];
        let x1 = x[base + j + half_rot];
        out[base + j] = x0 * c - x1 * s;
        out[base + j + half_rot] = x1 * c + x0 * s;
    } else {
        let d = u.rotary_dim + (j - half_rot);
        out[base + d] = x[base + d];
    }
}
"#;

/// Scatter `[batch, seq_len, n_kv_heads, head_dim]` into KV cache `[batch, n_kv_heads, max_seq, head_dim]`.
pub const KV_UPDATE_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.seq_len * u.n_kv_heads * u.head_dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.head_dim;
    let rem1 = idx / u.head_dim;
    let h = rem1 % u.n_kv_heads;
    let rem2 = rem1 / u.n_kv_heads;
    let t = rem2 % u.seq_len;
    let b = rem2 / u.seq_len;

    let dst = (((b * u.n_kv_heads + h) * u.max_seq + (u.pos_offset + t)) * u.head_dim) + d;
    k_cache[dst] = k_in[idx];
    v_cache[dst] = v_in[idx];
}
"#;

/// Stage 1 of GQA attention: compute causal (and optional sliding-window / softcapped) scores
/// and exact f32 softmax into `pattern[batch, n_heads, seq_q, total_kv]`.
pub const ATTN_SCORES_SOFTMAX_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_q: u32,
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    scale: f32,
    sliding_window: u32, // 0 = no sliding window
    softcap: f32,        // 0.0 = no softcap
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> pattern: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    let total_rows = u.batch * u.n_heads * u.seq_q;
    if (row >= total_rows) {
        return;
    }
    let tid = lid.x;

    let t_q = row % u.seq_q;
    let rem = row / u.seq_q;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_pos = u.pos_offset + t_q;
    let q_base = ((b * u.seq_q + t_q) * u.n_heads + h) * u.head_dim;
    let k_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * u.head_dim;
    let p_base = row * u.total_kv;

    // Pass 1: scores + max
    var local_max: f32 = -3.402823466e+38;
    var t_kv = tid;
    while (t_kv < u.total_kv) {
        let masked_causal = t_kv > q_pos;
        let masked_window = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (t_kv <= q_pos - u.sliding_window);
        if (masked_causal || masked_window) {
            pattern[p_base + t_kv] = -3.402823466e+38;
        } else {
            let k_base = k_head_base + t_kv * u.head_dim;
            var dot: f32 = 0.0;
            for (var d = 0u; d < u.head_dim; d++) {
                dot += q[q_base + d] * k_cache[k_base + d];
            }
            var s = dot * u.scale;
            if (u.softcap > 0.0) {
                s = tanh(s / u.softcap) * u.softcap;
            }
            pattern[p_base + t_kv] = s;
            if (s > local_max) {
                local_max = s;
            }
        }
        t_kv += 256u;
    }
    smem[tid] = local_max;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] = max(smem[tid], smem[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let row_max = smem[0];
    workgroupBarrier();

    // Pass 2: exp + sum
    var local_sum: f32 = 0.0;
    t_kv = tid;
    while (t_kv < u.total_kv) {
        let masked_causal = t_kv > q_pos;
        let masked_window = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (t_kv <= q_pos - u.sliding_window);
        if (masked_causal || masked_window) {
            pattern[p_base + t_kv] = 0.0;
        } else {
            let e = exp(pattern[p_base + t_kv] - row_max);
            pattern[p_base + t_kv] = e;
            local_sum += e;
        }
        t_kv += 256u;
    }
    smem[tid] = local_sum;
    workgroupBarrier();

    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_sum = 1.0 / smem[0];

    // Pass 3: normalize
    t_kv = tid;
    while (t_kv < u.total_kv) {
        pattern[p_base + t_kv] = pattern[p_base + t_kv] * inv_sum;
        t_kv += 256u;
    }
}
"#;

/// Stage 2 of GQA attention: `z[b, t_q, h, d] = sum_{t_kv} pattern[b, h, t_q, t_kv] * v_cache[b, kv_h, t_kv, d]`.
pub const ATTN_WEIGHTED_V_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_q: u32,
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> pattern: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> z: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 64u;
    let total = u.batch * u.seq_q * u.n_heads * u.head_dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.head_dim;
    let rem1 = idx / u.head_dim;
    let h = rem1 % u.n_heads;
    let rem2 = rem1 / u.n_heads;
    let t_q = rem2 % u.seq_q;
    let b = rem2 / u.seq_q;

    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let p_base = ((b * u.n_heads + h) * u.seq_q + t_q) * u.total_kv;
    let v_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * u.head_dim;

    var acc: f32 = 0.0;
    for (var t_kv = 0u; t_kv < u.total_kv; t_kv++) {
        let p = pattern[p_base + t_kv];
        if (p != 0.0) {
            acc += p * v_cache[v_head_base + t_kv * u.head_dim + d];
        }
    }
    z[idx] = acc;
}
"#;

/// Elementwise residual add: `out[i] = a[i] + b[i]`.
pub const ADD_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) {
        return;
    }
    out[idx] = a[idx] + b[idx];
}
"#;

/// SwiGLU elementwise activation: `out[i] = silu(gate[i]) * up[i]`.
pub const SILU_MUL_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) {
        return;
    }
    let g = gate[idx];
    let silu_g = g / (1.0 + exp(-g));
    out[idx] = silu_g * up[idx];
}
"#;

/// GPU argmax over the last position's logits for each batch element (`out_ids[b]`).
pub const ARGMAX_LAST_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    vocab_size: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_ids: array<u32>;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = wg.y * u.grid_x + wg.x;
    if (b >= u.batch) {
        return;
    }
    let tid = lid.x;
    let base = (b * u.seq_len + (u.seq_len - 1u)) * u.vocab_size;

    var v_max: f32 = -3.402823466e+38;
    var i_max: u32 = 0u;
    var i = tid;
    while (i < u.vocab_size) {
        let v = logits[base + i];
        if (v > v_max || (v == v_max && i < i_max)) {
            v_max = v;
            i_max = i;
        }
        i += 256u;
    }
    best_val[tid] = v_max;
    best_idx[tid] = i_max;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            let va = best_val[tid];
            let vb = best_val[tid + stride];
            let ia = best_idx[tid];
            let ib = best_idx[tid + stride];
            if (vb > va || (vb == va && ib < ia)) {
                best_val[tid] = vb;
                best_idx[tid] = ib;
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        out_ids[b] = best_idx[0];
    }
}
"#;

// -----------------------------------------------------------------------------
// Hook kernels
// -----------------------------------------------------------------------------

/// Gather full rows at selected positions: `[batch, seq_len, dim] -> [batch, n_pos, dim]`.
pub const HOOK_GATHER_ROWS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.dim;
    let rem = idx / u.dim;
    let p_idx = rem % u.n_pos;
    let b = rem / u.n_pos;
    let t = positions[p_idx];
    dst[idx] = src[(b * u.seq_len + t) * u.dim + d];
}
"#;

/// Gather chosen units (`unit_width` floats each) at chosen positions:
/// `[batch, seq_len, dim] -> [batch, n_pos, n_units, unit_width]`.
pub const HOOK_GATHER_UNITS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> units: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.n_units * u.unit_width;
    if (idx >= total) {
        return;
    }
    let w = idx % u.unit_width;
    let rem1 = idx / u.unit_width;
    let u_idx = rem1 % u.n_units;
    let rem2 = rem1 / u.n_units;
    let p_idx = rem2 % u.n_pos;
    let b = rem2 / u.n_pos;
    let t = positions[p_idx];
    let unit = units[u_idx];
    dst[idx] = src[(b * u.seq_len + t) * u.dim + unit * u.unit_width + w];
}
"#;

/// In-place add `scale * vec` to selected positions (`mode`: 0 = `[dim]`, 1 = `[n_pos, dim]`, 2 = `[batch, n_pos, dim]`).
pub const HOOK_ADD_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    scale: f32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> vec_data: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.dim;
    let rem = idx / u.dim;
    let p_idx = rem % u.n_pos;
    let b = rem / u.n_pos;
    let t = positions[p_idx];

    var v_idx = d;
    if (u.mode == 1u) {
        v_idx = p_idx * u.dim + d;
    } else if (u.mode == 2u) {
        v_idx = idx;
    }
    site[(b * u.seq_len + t) * u.dim + d] += u.scale * vec_data[v_idx];
}
"#;

/// Pass 1 of dual-frame subspace projection: `coeffs[row_idx, k] = dot(site[b, pos[p], :], read_rows[k, :])`.
pub const HOOK_PROJECT_DOTS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    rank: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> read_rows: array<f32>;
@group(0) @binding(4) var<storage, read_write> coeffs: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_pos * u.rank;
    if (job >= total_jobs) {
        return;
    }
    let tid = lid.x;
    let k = job % u.rank;
    let row_idx = job / u.rank;
    let p_idx = row_idx % u.n_pos;
    let b = row_idx / u.n_pos;
    let t = positions[p_idx];

    let x_base = (b * u.seq_len + t) * u.dim;
    let r_base = k * u.dim;

    var acc: f32 = 0.0;
    var d = tid;
    while (d < u.dim) {
        acc += site[x_base + d] * read_rows[r_base + d];
        d += 256u;
    }
    smem[tid] = acc;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        coeffs[job] = smem[0];
    }
}
"#;

/// Pass 2 of dual-frame subspace projection: `site[b, pos[p], d] -= scale * sum_k coeffs[row_idx, k] * write_rows[k, d]`.
pub const HOOK_PROJECT_APPLY_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    rank: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> coeffs: array<f32>;
@group(0) @binding(4) var<storage, read> write_rows: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.dim;
    let row_idx = idx / u.dim;
    let p_idx = row_idx % u.n_pos;
    let b = row_idx / u.n_pos;
    let t = positions[p_idx];

    var delta: f32 = 0.0;
    let c_base = row_idx * u.rank;
    for (var k = 0u; k < u.rank; k++) {
        delta += coeffs[c_base + k] * write_rows[k * u.dim + d];
    }
    site[(b * u.seq_len + t) * u.dim + d] -= u.scale * delta;
}
"#;

/// Set chosen units (`unit_width` floats each) at chosen positions.
/// `value_mode`: 0 = scalar `values[0]`, 1 = per-unit `values[u_idx]`, 2 = per-element `values[u_idx * unit_width + w]`.
pub const HOOK_SET_UNITS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    value_mode: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> units: array<u32>;
@group(0) @binding(4) var<storage, read> values: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.n_units * u.unit_width;
    if (idx >= total) {
        return;
    }
    let w = idx % u.unit_width;
    let rem1 = idx / u.unit_width;
    let u_idx = rem1 % u.n_units;
    let rem2 = rem1 / u.n_units;
    let p_idx = rem2 % u.n_pos;
    let b = rem2 / u.n_pos;
    let t = positions[p_idx];
    let unit = units[u_idx];

    var v: f32 = values[0];
    if (u.value_mode == 1u) {
        v = values[u_idx];
    } else if (u.value_mode == 2u) {
        v = values[u_idx * u.unit_width + w];
    }
    site[(b * u.seq_len + t) * u.dim + unit * u.unit_width + w] = v;
}
"#;

/// Sparse affine transform on chosen units (`unit_width` floats each) at chosen positions:
/// `x' = scale * x + shift`.
/// `scale_mode` / `shift_mode`: 0 = scalar `[1]`, 1 = per-unit `[n_units]`, 2 = per-element `[n_units * unit_width]`.
pub const HOOK_SCALE_SHIFT_UNITS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    scale_mode: u32,
    shift_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> units: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<f32>;
@group(0) @binding(5) var<storage, read> shifts: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.n_units * u.unit_width;
    if (idx >= total) {
        return;
    }
    let w = idx % u.unit_width;
    let rem1 = idx / u.unit_width;
    let u_idx = rem1 % u.n_units;
    let rem2 = rem1 / u.n_units;
    let p_idx = rem2 % u.n_pos;
    let b = rem2 / u.n_pos;
    let t = positions[p_idx];
    let unit = units[u_idx];

    var sc: f32 = scales[0];
    if (u.scale_mode == 1u) {
        sc = scales[u_idx];
    } else if (u.scale_mode == 2u) {
        sc = scales[u_idx * u.unit_width + w];
    }

    var sh: f32 = shifts[0];
    if (u.shift_mode == 1u) {
        sh = shifts[u_idx];
    } else if (u.shift_mode == 2u) {
        sh = shifts[u_idx * u.unit_width + w];
    }

    let off = (b * u.seq_len + t) * u.dim + unit * u.unit_width + w;
    site[off] = sc * site[off] + sh;
}
"#;

/// Compute the mean of each selected unit element across all `(batch, pos)` rows in the current pass.
pub const HOOK_UNIT_MEANS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_units: u32,
    unit_width: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> site: array<f32>;
@group(0) @binding(2) var<storage, read> units: array<u32>;
@group(0) @binding(3) var<storage, read_write> means: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_units * u.unit_width;
    if (idx >= total) {
        return;
    }
    let w = idx % u.unit_width;
    let u_idx = idx / u.unit_width;
    let col = units[u_idx] * u.unit_width + w;
    let n_rows = u.batch * u.seq_len;

    var acc: f32 = 0.0;
    for (var r = 0u; r < n_rows; r++) {
        acc += site[r * u.dim + col];
    }
    means[idx] = acc / f32(n_rows);
}
"#;

/// Patch (or blend with `alpha`) selected positions from a cached buffer.
/// `src_mode`: 0 = `[dim]`, 1 = `[batch, n_pos, dim]`, 2 = `[batch, seq_len, dim]` (indexed by `pos[p]`).
pub const HOOK_PATCH_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    alpha: f32,
    src_mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> site: array<f32>;
@group(0) @binding(2) var<storage, read> positions: array<u32>;
@group(0) @binding(3) var<storage, read> src: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.n_pos * u.dim;
    if (idx >= total) {
        return;
    }
    let d = idx % u.dim;
    let rem = idx / u.dim;
    let p_idx = rem % u.n_pos;
    let b = rem / u.n_pos;
    let t = positions[p_idx];
    let dst_idx = (b * u.seq_len + t) * u.dim + d;

    var src_idx = d;
    if (u.src_mode == 1u) {
        src_idx = idx;
    } else if (u.src_mode == 2u) {
        src_idx = dst_idx;
    }
    site[dst_idx] = (1.0 - u.alpha) * site[dst_idx] + u.alpha * src[src_idx];
}
"#;
