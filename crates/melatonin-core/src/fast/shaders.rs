//! Fused WGSL compute kernels exclusively for the fast path (`fast_path == true`).
//!
//! These kernels bypass all interpretability site boundaries (no `attn.pattern` materialization,
//! in-place residual+norm fusion, fused QKV/Gate+Up+Act GEMVs, fused QK-Norm+RoPE+KV scatter,
//! FlashAttention prefill, Split-K FlashDecoding, in-place DeltaNet conv1d+tail+SiLU+split,
//! and 2-stage parallel GPU argmax).
//!
//! Every shader strictly obeys mobile WebGPU minimum limits:
//! - `<= 256` invocations per workgroup
//! - `<= 16,384` bytes of `var<workgroup>` storage
//! - `<= 8` storage buffers per shader stage
//! - 1D workgroups whenever subgroup builtins are used (linear subgroup packing across all GPUs)
//! - Exact `f32` accumulation throughout.

use std::sync::OnceLock;

use crate::ops::shaders_fast::{wgsl_with_f16_subgroups, wgsl_with_subgroups};

// =============================================================================
// 1. Fused Single-Token Embed (+ optional scale + optional pos_embed)
//    Reads `token_id` from `token_slot[0]` so GPU-autonomous multi-step decode
//    needs ZERO CPU roundtrips or buffer allocations!
// =============================================================================

/// Single-token embedding lookup from `token_slot[0]` with fused optional scale and learned
/// positional embedding (`wpe[pos_offset, d]`). Supports `dtype`: 0 = F32, 1 = packed F16.
pub const FAST_EMBED_SINGLE_WGSL: &str = r#"
struct Uniforms {
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,       // 0 = f32, 1 = packed f16
    pos_offset: u32,
    has_pos: u32,
    scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> token_slot: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read> wpe: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= u.dim) { return; }
    let id = token_slot[0];
    if (id >= u.row_start && id < u.row_start + u.chunk_rows) {
        let local_r = id - u.row_start;
        var val: f32;
        if (u.dtype == 1u) {
            let k_packed = (u.dim + 1u) / 2u;
            let word = weight_u32[local_r * k_packed + (d >> 1u)];
            let pair = unpack2x16float(word);
            val = select(pair.x, pair.y, (d & 1u) != 0u);
        } else {
            val = bitcast<f32>(weight_u32[local_r * u.dim + d]);
        }
        val *= u.scale;
        if (u.has_pos != 0u) {
            val += wpe[u.pos_offset * u.dim + d];
        }
        out[d] = val;
    }
}
"#;

/// Single-token MLC `q4f32_1` embedding lookup from `token_slot[0]` + scale + optional pos_embed.
pub const FAST_EMBED_SINGLE_Q4F32_WGSL: &str = r#"
struct Uniforms {
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
    _pad0: u32,
    pos_offset: u32,
    has_pos: u32,
    scale: f32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> token_slot: array<u32>;
@group(0) @binding(2) var<storage, read> weight_u32: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> wpe: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= u.dim) { return; }
    let id = token_slot[0];
    if (id >= u.row_start && id < u.row_start + u.chunk_rows) {
        let local_r = id - u.row_start;
        let k_words = u.dim >> 3u;
        let k_groups = u.dim >> 5u;
        let word = weight_u32[local_r * k_words + (d >> 3u)];
        let nib = (word >> ((d & 7u) * 4u)) & 15u;
        let s = scales[local_r * k_groups + (d >> 5u)];
        var val = (f32(nib) - 7.0) * s * u.scale;
        if (u.has_pos != 0u) {
            val += wpe[u.pos_offset * u.dim + d];
        }
        out[d] = val;
    }
}
"#;

// =============================================================================
// 2. Fused Residual Add + RMSNorm / LayerNorm (in-place residual update + norm)
// =============================================================================

/// In-place `a += b`.
pub const FAST_ADD_INTO_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    a[idx] += b[idx];
}
"#;

/// Fused in-place `resid[i] += delta[i]; out[i] = rms_norm(resid[i])` (`dim % 4 == 0`, portable).
/// Eliminates standalone residual `add` dispatches and one full VRAM roundtrip per sublayer.
pub const FAST_ADD_RMS_NORM_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,     // 0 = standard (w), 1 = zero-centered (1 + w), 2 = weightless (1.0)
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < dim4) {
        let s = resid[base + i] + delta[base + i];
        resid[base + i] = s;
        sum_sq += dot(s, s);
        i += 64u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();

    if (tid < 32u) { smem[tid] += smem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem[tid] += smem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem[tid] += smem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem[tid] += smem[tid + 2u]; }
    workgroupBarrier();

    let inv_rms = inverseSqrt((smem[0] + smem[1]) / f32(u.dim) + u.eps);

    i = tid;
    while (i < dim4) {
        var sc = vec4<f32>(1.0);
        if (u.mode == 0u) {
            sc = weight[i];
        } else if (u.mode == 1u) {
            sc = vec4<f32>(1.0) + weight[i];
        }
        out[base + i] = resid[base + i] * inv_rms * sc;
        i += 64u;
    }
}
"#;

/// Subgroup-accelerated fused `resid += delta; out = rms_norm(resid)` (`dim % 4 == 0`, sg <= 64).
pub const FAST_ADD_RMS_NORM_SG64_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

var<workgroup> smem: array<f32, 16>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < dim4) {
        let s = resid[base + i] + delta[base + i];
        resid[base + i] = s;
        sum_sq += dot(s, s);
        i += 64u;
    }
    let sg_sum = subgroupAdd(sum_sq);
    if (sg_id == 0u) {
        smem[tid / sg_size] = sg_sum;
    }
    workgroupBarrier();

    var total: f32 = 0.0;
    let n_sg = 64u / sg_size;
    for (var s = 0u; s < n_sg; s++) {
        total += smem[s];
    }
    let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);

    i = tid;
    while (i < dim4) {
        var sc = vec4<f32>(1.0);
        if (u.mode == 0u) {
            sc = weight[i];
        } else if (u.mode == 1u) {
            sc = vec4<f32>(1.0) + weight[i];
        }
        out[base + i] = resid[base + i] * inv_rms * sc;
        i += 64u;
    }
}
"#;

/// Fused in-place `resid[i] += delta[i]; out[i] = layer_norm(resid[i])` (`dim % 4 == 0`, GPT-2 / GPT-NeoX).
pub const FAST_ADD_LAYER_NORM_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    has_bias: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    var sum_x: f32 = 0.0;
    var i = tid;
    while (i < dim4) {
        let s = resid[base + i] + delta[base + i];
        resid[base + i] = s;
        sum_x += s.x + s.y + s.z + s.w;
        i += 64u;
    }
    smem[tid] = sum_x;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();
    let mean = (smem[0] + smem[1]) / f32(u.dim);
    workgroupBarrier();

    var sum_sq: f32 = 0.0;
    let mean_v = vec4<f32>(mean);
    i = tid;
    while (i < dim4) {
        let d = resid[base + i] - mean_v;
        sum_sq += dot(d, d);
        i += 64u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();
    let inv_std = inverseSqrt((smem[0] + smem[1]) / f32(u.dim) + u.eps);

    i = tid;
    while (i < dim4) {
        var v = (resid[base + i] - mean_v) * inv_std * weight[i];
        if (u.has_bias != 0u) {
            v += bias[i];
        }
        out[base + i] = v;
        i += 64u;
    }
}
"#;

// =============================================================================
// 3. Fused QKV GEMV (decode M == 1, 7 storage buffers, zero extra weight VRAM)
// =============================================================================

/// Fused Q+K+V GEMV for packed-f16 weights (`k % 8 == 0`, `M == 1`, hardware f16 + subgroups <= 64).
/// Dispatches `ceil(n_q / 4) + ceil(n_k / 4) + ceil(n_v / 4)` workgroups in ONE single dispatch,
/// eliminating 2 dispatch boundaries and reading `x` straight from L1 cache across Q, K, and V.
pub const FAST_QKV_GEMV_F16_HW_SG64_BODY: &str = r#"
struct Uniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_q: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_k: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_v: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> y_q: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_k: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_v: array<f32>;

var<workgroup> partials0: array<array<f32, 16>, 2>;
var<workgroup> partials1: array<array<f32, 16>, 2>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let rp = lid.x >> 6u;
    let tid = lid.x & 63u;
    let job = wg.y * u.grid_x + wg.x;

    let k_v4 = u.k >> 2u;
    let k_q = u.k >> 3u;

    var which: u32 = 0u;
    var local_wg: u32 = job;
    var n_lim: u32 = u.n_q;
    if (job >= u.wg_q + u.wg_k) {
        which = 2u;
        local_wg = job - (u.wg_q + u.wg_k);
        n_lim = u.n_v;
    } else if (job >= u.wg_q) {
        which = 1u;
        local_wg = job - u.wg_q;
        n_lim = u.n_k;
    }

    let row0 = local_wg * 4u + rp * 2u;
    let row1 = row0 + 1u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    if (row0 < n_lim) {
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < n_lim);

        var q = tid;
        if (which == 0u) {
            while (q + 64u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 64u];
                acc0 += dot(x0, vec4<f32>(w_q[w_base0 + q])) + dot(x1, vec4<f32>(w_q[w_base0 + q + 64u]));
                acc1 += dot(x0, vec4<f32>(w_q[w_base1 + q])) + dot(x1, vec4<f32>(w_q[w_base1 + q + 64u]));
                q += 128u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_q[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_q[w_base1 + q]));
            }
        } else if (which == 1u) {
            while (q + 64u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 64u];
                acc0 += dot(x0, vec4<f32>(w_k[w_base0 + q])) + dot(x1, vec4<f32>(w_k[w_base0 + q + 64u]));
                acc1 += dot(x0, vec4<f32>(w_k[w_base1 + q])) + dot(x1, vec4<f32>(w_k[w_base1 + q + 64u]));
                q += 128u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_k[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_k[w_base1 + q]));
            }
        } else {
            while (q + 64u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 64u];
                acc0 += dot(x0, vec4<f32>(w_v[w_base0 + q])) + dot(x1, vec4<f32>(w_v[w_base0 + q + 64u]));
                acc1 += dot(x0, vec4<f32>(w_v[w_base1 + q])) + dot(x1, vec4<f32>(w_v[w_base1 + q + 64u]));
                q += 128u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_v[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_v[w_base1 + q]));
            }
        }
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    if (sg_id == 0u) {
        let slot = tid / sg_size;
        partials0[rp][slot] = s0;
        partials1[rp][slot] = s1;
    }
    workgroupBarrier();

    if (tid == 0u) {
        let n_sg = 64u / sg_size;
        if (row0 < n_lim) {
            var v0: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v0 += partials0[rp][s]; }
            if (which == 0u) { y_q[row0] = v0; }
            else if (which == 1u) { y_k[row0] = v0; }
            else { y_v[row0] = v0; }
        }
        if (row1 < n_lim) {
            var v1: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v1 += partials1[rp][s]; }
            if (which == 0u) { y_q[row1] = v1; }
            else if (which == 1u) { y_k[row1] = v1; }
            else { y_v[row1] = v1; }
        }
    }
}
"#;

/// Zero-barrier hardware `shader-f16` + exact 32-lane `subgroups` 4-row-per-warp fused Q+K+V GEMV
/// (`k % 4 == 0`, `M == 1`). 1D `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG:
/// 100% coalesced contiguous 256-byte warp loads (`q`, `q+32`), 4x `x` reuse, ZERO barriers!
pub const FAST_QKV_GEMV_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_q: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_k: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_v: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> y_q: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_k: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_v: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let job = wg.y * u.grid_x + wg.x;

    let k_v4 = u.k >> 2u;

    var which: u32 = 0u;
    var local_wg: u32 = job;
    var n_lim: u32 = u.n_q;
    if (job >= u.wg_q + u.wg_k) {
        which = 2u;
        local_wg = job - (u.wg_q + u.wg_k);
        n_lim = u.n_v;
    } else if (job >= u.wg_q) {
        which = 1u;
        local_wg = job - u.wg_q;
        n_lim = u.n_k;
    }

    let row0 = local_wg * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (row0 < n_lim) {
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < n_lim);
        let w_base2 = select(w_base0, row2 * k_v4, row2 < n_lim);
        let w_base3 = select(w_base0, row3 * k_v4, row3 < n_lim);

        var q = tid;
        if (which == 0u) {
            while (q + 32u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 32u];
                acc0 += dot(x0, vec4<f32>(w_q[w_base0 + q])) + dot(x1, vec4<f32>(w_q[w_base0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_q[w_base1 + q])) + dot(x1, vec4<f32>(w_q[w_base1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_q[w_base2 + q])) + dot(x1, vec4<f32>(w_q[w_base2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_q[w_base3 + q])) + dot(x1, vec4<f32>(w_q[w_base3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_q[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_q[w_base1 + q]));
                acc2 += dot(x0, vec4<f32>(w_q[w_base2 + q]));
                acc3 += dot(x0, vec4<f32>(w_q[w_base3 + q]));
            }
        } else if (which == 1u) {
            while (q + 32u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 32u];
                acc0 += dot(x0, vec4<f32>(w_k[w_base0 + q])) + dot(x1, vec4<f32>(w_k[w_base0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_k[w_base1 + q])) + dot(x1, vec4<f32>(w_k[w_base1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_k[w_base2 + q])) + dot(x1, vec4<f32>(w_k[w_base2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_k[w_base3 + q])) + dot(x1, vec4<f32>(w_k[w_base3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_k[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_k[w_base1 + q]));
                acc2 += dot(x0, vec4<f32>(w_k[w_base2 + q]));
                acc3 += dot(x0, vec4<f32>(w_k[w_base3 + q]));
            }
        } else {
            while (q + 32u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 32u];
                acc0 += dot(x0, vec4<f32>(w_v[w_base0 + q])) + dot(x1, vec4<f32>(w_v[w_base0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_v[w_base1 + q])) + dot(x1, vec4<f32>(w_v[w_base1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_v[w_base2 + q])) + dot(x1, vec4<f32>(w_v[w_base2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_v[w_base3 + q])) + dot(x1, vec4<f32>(w_v[w_base3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_v[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_v[w_base1 + q]));
                acc2 += dot(x0, vec4<f32>(w_v[w_base2 + q]));
                acc3 += dot(x0, vec4<f32>(w_v[w_base3 + q]));
            }
        }
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (which == 0u) {
            if (row0 < n_lim) { y_q[row0] = s0; }
            if (row1 < n_lim) { y_q[row1] = s1; }
            if (row2 < n_lim) { y_q[row2] = s2; }
            if (row3 < n_lim) { y_q[row3] = s3; }
        } else if (which == 1u) {
            if (row0 < n_lim) { y_k[row0] = s0; }
            if (row1 < n_lim) { y_k[row1] = s1; }
            if (row2 < n_lim) { y_k[row2] = s2; }
            if (row3 < n_lim) { y_k[row3] = s3; }
        } else {
            if (row0 < n_lim) { y_v[row0] = s0; }
            if (row1 < n_lim) { y_v[row1] = s1; }
            if (row2 < n_lim) { y_v[row2] = s2; }
            if (row3 < n_lim) { y_v[row3] = s3; }
        }
    }
}
"#;

/// Portable core-WGSL fused Q+K+V GEMV for packed-f16 weights (`k % 8 == 0`, `M == 1`).
pub const FAST_QKV_GEMV_F16_PORTABLE_WGSL: &str = r#"
struct Uniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_q: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_k: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> w_v: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> y_q: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_k: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_v: array<f32>;

var<workgroup> partials0: array<array<f32, 32>, 4>;
var<workgroup> partials1: array<array<f32, 32>, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let tid = lid.x;
    let k_q = u.k >> 3u;

    var which: u32 = 0u;
    var local_wg: u32 = job;
    var n_lim: u32 = u.n_q;
    if (job >= u.wg_q + u.wg_k) {
        which = 2u;
        local_wg = job - (u.wg_q + u.wg_k);
        n_lim = u.n_v;
    } else if (job >= u.wg_q) {
        which = 1u;
        local_wg = job - u.wg_q;
        n_lim = u.n_k;
    }

    let row0 = local_wg * 8u + lid.y * 2u;
    let row1 = row0 + 1u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;

    if (row0 < n_lim) {
        let w_base0 = row0 * k_q;
        let has_r1 = row1 < n_lim;
        let w_base1 = select(w_base0, row1 * k_q, has_r1);

        var q = tid;
        while (q < k_q) {
            let x0 = x[q << 1u];
            let x1 = x[(q << 1u) + 1u];
            var wv0: vec4<u32>;
            var wv1: vec4<u32> = vec4<u32>(0u);
            if (which == 0u) {
                wv0 = w_q[w_base0 + q];
                if (has_r1) { wv1 = w_q[w_base1 + q]; }
            } else if (which == 1u) {
                wv0 = w_k[w_base0 + q];
                if (has_r1) { wv1 = w_k[w_base1 + q]; }
            } else {
                wv0 = w_v[w_base0 + q];
                if (has_r1) { wv1 = w_v[w_base1 + q]; }
            }
            let a0 = unpack2x16float(wv0.x); let b0 = unpack2x16float(wv0.y);
            let c0 = unpack2x16float(wv0.z); let d0 = unpack2x16float(wv0.w);
            acc0 += dot(x0, vec4<f32>(a0.x, a0.y, b0.x, b0.y))
                  + dot(x1, vec4<f32>(c0.x, c0.y, d0.x, d0.y));
            if (has_r1) {
                let a1 = unpack2x16float(wv1.x); let b1 = unpack2x16float(wv1.y);
                let c1 = unpack2x16float(wv1.z); let d1 = unpack2x16float(wv1.w);
                acc1 += dot(x0, vec4<f32>(a1.x, a1.y, b1.x, b1.y))
                      + dot(x1, vec4<f32>(c1.x, c1.y, d1.x, d1.y));
            }
            q += 32u;
        }
    }
    partials0[lid.y][tid] = acc0;
    partials1[lid.y][tid] = acc1;
    workgroupBarrier();
    if (tid < 16u) { partials0[lid.y][tid] += partials0[lid.y][tid + 16u]; partials1[lid.y][tid] += partials1[lid.y][tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { partials0[lid.y][tid] += partials0[lid.y][tid + 8u];  partials1[lid.y][tid] += partials1[lid.y][tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { partials0[lid.y][tid] += partials0[lid.y][tid + 4u];  partials1[lid.y][tid] += partials1[lid.y][tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { partials0[lid.y][tid] += partials0[lid.y][tid + 2u];  partials1[lid.y][tid] += partials1[lid.y][tid + 2u]; }  workgroupBarrier();

    if (tid == 0u) {
        if (row0 < n_lim) {
            let v0 = partials0[lid.y][0] + partials0[lid.y][1];
            if (which == 0u) { y_q[row0] = v0; }
            else if (which == 1u) { y_k[row0] = v0; }
            else { y_v[row0] = v0; }
        }
        if (row1 < n_lim) {
            let v1 = partials1[lid.y][0] + partials1[lid.y][1];
            if (which == 0u) { y_q[row1] = v1; }
            else if (which == 1u) { y_k[row1] = v1; }
            else { y_v[row1] = v1; }
        }
    }
}
"#;

// =============================================================================
// 4. Fused Gate+Up+Act GEMV (decode M == 1 -> collapses 3 dispatches into 1!)
// =============================================================================

/// Fused `out[n] = act(dot(x, w_gate[n])) * dot(x, w_up[n])` for packed-f16 weights (`k % 8 == 0`,
/// `M == 1`, hardware f16 + subgroups <= 64). `act_mode`: 0 = SiLU, 1 = gelu_pytorch_tanh.
/// Reads `x` ONCE per K iteration across both `w_gate` and `w_up`, zero intermediate buffers!
pub const FAST_GATE_UP_ACT_F16_HW_SG64_BODY: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32, // 0 = silu, 1 = gelu_pytorch_tanh
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_up: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem_g: array<array<f32, 16>, 2>;
var<workgroup> smem_u: array<array<f32, 16>, 2>;

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) {
        return g / (1.0 + exp(-g));
    }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let rp = lid.x >> 6u;
    let tid = lid.x & 63u;
    let job = wg.y * u.grid_x + wg.x;
    let row = job * 2u + rp;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    if (row < u.n) {
        let k_v4 = u.k >> 2u;
        let w_base = row * k_v4;
        var q = tid;
        while (q + 64u < k_v4) {
            let x0 = x[q];
            let x1 = x[q + 64u];
            acc_g += dot(x0, vec4<f32>(w_gate[w_base + q])) + dot(x1, vec4<f32>(w_gate[w_base + q + 64u]));
            acc_u += dot(x0, vec4<f32>(w_up[w_base + q])) + dot(x1, vec4<f32>(w_up[w_base + q + 64u]));
            q += 128u;
        }
        if (q < k_v4) {
            let x0 = x[q];
            acc_g += dot(x0, vec4<f32>(w_gate[w_base + q]));
            acc_u += dot(x0, vec4<f32>(w_up[w_base + q]));
        }
    }
    let sg_g = subgroupAdd(acc_g);
    let sg_u = subgroupAdd(acc_u);
    if (sg_id == 0u) {
        let slot = tid / sg_size;
        smem_g[rp][slot] = sg_g;
        smem_u[rp][slot] = sg_u;
    }
    workgroupBarrier();

    if (tid == 0u && row < u.n) {
        let n_sg = 64u / sg_size;
        var gv: f32 = 0.0;
        var uv: f32 = 0.0;
        for (var s = 0u; s < n_sg; s++) {
            gv += smem_g[rp][s];
            uv += smem_u[rp][s];
        }
        out[row] = apply_act(gv) * uv;
    }
}
"#;

/// Zero-barrier hardware `shader-f16` + exact 32-lane `subgroups` 2-row-per-warp fused Gate+Up+Act
/// GEMV (`k % 4 == 0`, `M == 1`). 1D `@workgroup_size(64, 1, 1)` = 2 warps × 2 rows = 4 rows/WG:
/// 4 independent FMA chains per warp sharing `x`, 100% coalesced contiguous loads, ZERO barriers!
pub const FAST_GATE_UP_ACT_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_up: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) {
        return g / (1.0 + exp(-g));
    }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let job = wg.y * u.grid_x + wg.x;
    let row0 = job * 4u + warp * 2u;
    let row1 = row0 + 1u;

    var acc_g0: f32 = 0.0;
    var acc_u0: f32 = 0.0;
    var acc_g1: f32 = 0.0;
    var acc_u1: f32 = 0.0;
    if (row0 < u.n) {
        let k_v4 = u.k >> 2u;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < u.n);
        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = x[q];
            let x1 = x[q + 32u];
            acc_g0 += dot(x0, vec4<f32>(w_gate[w_base0 + q])) + dot(x1, vec4<f32>(w_gate[w_base0 + q + 32u]));
            acc_u0 += dot(x0, vec4<f32>(w_up[w_base0 + q]))   + dot(x1, vec4<f32>(w_up[w_base0 + q + 32u]));
            acc_g1 += dot(x0, vec4<f32>(w_gate[w_base1 + q])) + dot(x1, vec4<f32>(w_gate[w_base1 + q + 32u]));
            acc_u1 += dot(x0, vec4<f32>(w_up[w_base1 + q]))   + dot(x1, vec4<f32>(w_up[w_base1 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = x[q];
            acc_g0 += dot(x0, vec4<f32>(w_gate[w_base0 + q]));
            acc_u0 += dot(x0, vec4<f32>(w_up[w_base0 + q]));
            acc_g1 += dot(x0, vec4<f32>(w_gate[w_base1 + q]));
            acc_u1 += dot(x0, vec4<f32>(w_up[w_base1 + q]));
        }
    }
    let gv0 = subgroupAdd(acc_g0);
    let uv0 = subgroupAdd(acc_u0);
    let gv1 = subgroupAdd(acc_g1);
    let uv1 = subgroupAdd(acc_u1);
    if (tid == 0u) {
        if (row0 < u.n) { out[row0] = apply_act(gv0) * uv0; }
        if (row1 < u.n) { out[row1] = apply_act(gv1) * uv1; }
    }
}
"#;

/// Portable core-WGSL fused Gate+Up+Act GEMV for packed-f16 weights (`k % 8 == 0`, `M == 1`).
pub const FAST_GATE_UP_ACT_F16_PORTABLE_WGSL: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_up: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem_g: array<array<f32, 32>, 4>;
var<workgroup> smem_u: array<array<f32, 32>, 4>;

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) {
        return g / (1.0 + exp(-g));
    }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let row = job * 4u + lid.y;
    let tid = lid.x;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    if (row < u.n) {
        let k_q = u.k >> 3u;
        let w_base = row * k_q;
        var q = tid;
        while (q < k_q) {
            let x0 = x[q << 1u];
            let x1 = x[(q << 1u) + 1u];
            let wg4 = w_gate[w_base + q];
            let ag = unpack2x16float(wg4.x); let bg = unpack2x16float(wg4.y);
            let cg = unpack2x16float(wg4.z); let dg = unpack2x16float(wg4.w);
            acc_g += dot(x0, vec4<f32>(ag.x, ag.y, bg.x, bg.y))
                   + dot(x1, vec4<f32>(cg.x, cg.y, dg.x, dg.y));

            let wu4 = w_up[w_base + q];
            let au = unpack2x16float(wu4.x); let bu = unpack2x16float(wu4.y);
            let cu = unpack2x16float(wu4.z); let du = unpack2x16float(wu4.w);
            acc_u += dot(x0, vec4<f32>(au.x, au.y, bu.x, bu.y))
                   + dot(x1, vec4<f32>(cu.x, cu.y, du.x, du.y));
            q += 32u;
        }
    }
    smem_g[lid.y][tid] = acc_g;
    smem_u[lid.y][tid] = acc_u;
    workgroupBarrier();
    if (tid < 16u) { smem_g[lid.y][tid] += smem_g[lid.y][tid + 16u]; smem_u[lid.y][tid] += smem_u[lid.y][tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem_g[lid.y][tid] += smem_g[lid.y][tid + 8u];  smem_u[lid.y][tid] += smem_u[lid.y][tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem_g[lid.y][tid] += smem_g[lid.y][tid + 4u];  smem_u[lid.y][tid] += smem_u[lid.y][tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem_g[lid.y][tid] += smem_g[lid.y][tid + 2u];  smem_u[lid.y][tid] += smem_u[lid.y][tid + 2u]; }  workgroupBarrier();

    if (tid == 0u && row < u.n) {
        let gv = smem_g[lid.y][0] + smem_g[lid.y][1];
        let uv = smem_u[lid.y][0] + smem_u[lid.y][1];
        out[row] = apply_act(gv) * uv;
    }
}
"#;

/// Fused Gate+Up+Act GEMV for MLC `q4f32_1` weights (`k % 32 == 0`, `M == 1`, subgroups <= 64).
/// Uses 6 storage buffers (`x`, `w_gate`, `s_gate`, `w_up`, `s_up`, `out`).
pub const FAST_GATE_UP_ACT_Q4F32_SG64_BODY: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> s_gate: array<f32>;
@group(0) @binding(4) var<storage, read> w_up: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> s_up: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

var<workgroup> smem_g: array<array<f32, 16>, 2>;
var<workgroup> smem_u: array<array<f32, 16>, 2>;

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

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) {
        return g / (1.0 + exp(-g));
    }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let rp = lid.x >> 6u;
    let tid = lid.x & 63u;
    let job = wg.y * u.grid_x + wg.x;
    let row = job * 2u + rp;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    if (row < u.n) {
        let n_qgroups = u.k >> 5u;
        let w_base = row * n_qgroups;
        var g = tid;
        while (g < n_qgroups) {
            let xb = g << 3u;
            let x0 = x[xb];      let x1 = x[xb + 1u];
            let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u];
            let x6 = x[xb + 6u]; let x7 = x[xb + 7u];

            let wg4 = w_gate[w_base + g];
            let sg = s_gate[w_base + g];
            var gd = unpack_dot8(wg4.x, x0, x1);
            gd += unpack_dot8(wg4.y, x2, x3);
            gd += unpack_dot8(wg4.z, x4, x5);
            gd += unpack_dot8(wg4.w, x6, x7);
            acc_g = fma(gd, sg, acc_g);

            let wu4 = w_up[w_base + g];
            let su = s_up[w_base + g];
            var ud = unpack_dot8(wu4.x, x0, x1);
            ud += unpack_dot8(wu4.y, x2, x3);
            ud += unpack_dot8(wu4.z, x4, x5);
            ud += unpack_dot8(wu4.w, x6, x7);
            acc_u = fma(ud, su, acc_u);

            g += 64u;
        }
    }
    let sg_g = subgroupAdd(acc_g);
    let sg_u = subgroupAdd(acc_u);
    if (sg_id == 0u) {
        let slot = tid / sg_size;
        smem_g[rp][slot] = sg_g;
        smem_u[rp][slot] = sg_u;
    }
    workgroupBarrier();

    if (tid == 0u && row < u.n) {
        let n_sg = 64u / sg_size;
        var gv: f32 = 0.0;
        var uv: f32 = 0.0;
        for (var s = 0u; s < n_sg; s++) {
            gv += smem_g[rp][s];
            uv += smem_u[rp][s];
        }
        out[row] = apply_act(gv) * uv;
    }
}
"#;

// =============================================================================
// 5. Fused QK-Norm + RoPE + KV-Cache Scatter (5 passes -> 1 dispatch!)
// =============================================================================

/// Fused Q-norm (optional) + K-norm (optional) + V-norm (optional weightless) + RoPE (optional,
/// supports partial `rotary_dim <= head_dim`) + KV cache scatter (8 storage buffers, `head_dim <= 256`).
///
/// Works for BOTH prefill (`seq_len >= 1`) and decode (`seq_len == 1`).
/// Dispatches `batch * seq_len * (n_heads + n_kv_heads)` workgroups (`1` WG per head).
/// `flags` bitmask:
/// - bit 0 (1): apply `q_norm`
/// - bit 1 (2): apply `k_norm`
/// - bit 2 (4): apply `rope`
/// - bit 3 (8): apply weightless `v_norm`
/// - bit 4 (16): `kv_shared` (skip KV scatter; only transform Q)
/// - bit 5 (32): `k_eq_v` (read `k` as `v` source)
/// - bit 6 (64): leave `q` alone (only scatter K/V)
/// - bit 7 (128): SiLU on `k` before its norm
pub const FAST_QK_NORM_ROPE_KV_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    eps: f32,
    attn_scaling: f32,
    norm_mode: u32, // 0 = standard (w), 1 = zero-centered (1 + w)
    flags: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(5) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(6) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(7) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(8) var<storage, read_write> v_cache: array<f32>;

var<workgroup> smem: array<f32, 256>;
var<workgroup> smem_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let q_jobs = select(u.batch * u.seq_len * u.n_heads, 0u, (u.flags & 64u) != 0u);
    let kv_jobs = select(u.batch * u.seq_len * u.n_kv_heads, 0u, (u.flags & 16u) != 0u);
    let silu_k = (u.flags & 128u) != 0u;
    if (job >= q_jobs + kv_jobs) { return; }

    let tid = lid.x;
    let hd = u.head_dim;
    let half_rot = u.rotary_dim >> 1u;
    let has_rope = (u.flags & 4u) != 0u;

    if (job < q_jobs) {
        let h = job % u.n_heads;
        let bt = job / u.n_heads;
        let t = bt % u.seq_len;
        let base = job * hd;

        // Load Q head into smem and optionally RMSNorm
        var sum_sq: f32 = 0.0;
        var d = tid;
        while (d < hd) {
            let val = q[base + d];
            smem[d] = val;
            sum_sq += val * val;
            d += 64u;
        }
        smem_red[tid] = sum_sq;
        workgroupBarrier();

        if ((u.flags & 1u) != 0u) {
            if (tid < 32u) { smem_red[tid] += smem_red[tid + 32u]; } workgroupBarrier();
            if (tid < 16u) { smem_red[tid] += smem_red[tid + 16u]; } workgroupBarrier();
            if (tid < 8u)  { smem_red[tid] += smem_red[tid + 8u]; }  workgroupBarrier();
            if (tid < 4u)  { smem_red[tid] += smem_red[tid + 4u]; }  workgroupBarrier();
            if (tid < 2u)  { smem_red[tid] += smem_red[tid + 2u]; }  workgroupBarrier();
            let inv_rms = inverseSqrt((smem_red[0] + smem_red[1]) / f32(hd) + u.eps);
            d = tid;
            while (d < hd) {
                var w = 1.0;
                if (u.norm_mode == 0u) { w = q_norm_w[d]; }
                else if (u.norm_mode == 1u) { w = 1.0 + q_norm_w[d]; }
                smem[d] = smem[d] * inv_rms * w;
                d += 64u;
            }
            workgroupBarrier();
        }

        if (has_rope) {
            let pos = f32(u.pos_offset + t);
            var j = tid;
            while (j < half_rot) {
                let angle = pos * inv_freq[j];
                let c = cos(angle) * u.attn_scaling;
                let s = sin(angle) * u.attn_scaling;
                let x0 = smem[j];
                let x1 = smem[j + half_rot];
                q[base + j] = x0 * c - x1 * s;
                q[base + j + half_rot] = x1 * c + x0 * s;
                j += 64u;
            }
            var p = u.rotary_dim + tid;
            while (p < hd) {
                q[base + p] = smem[p];
                p += 64u;
            }
        } else {
            d = tid;
            while (d < hd) {
                q[base + d] = smem[d];
                d += 64u;
            }
        }
    } else {
        let kv_job = job - q_jobs;
        let kv_h = kv_job % u.n_kv_heads;
        let bt = kv_job / u.n_kv_heads;
        let t = bt % u.seq_len;
        let b = bt / u.seq_len;
        let src_base = kv_job * hd;
        let dst_base = ((b * u.n_kv_heads + kv_h) * u.max_seq + (u.pos_offset + t)) * hd;

        // K: load, optional k_norm, optional RoPE -> scatter into k_cache
        var sum_sq: f32 = 0.0;
        var d = tid;
        while (d < hd) {
            var val = k_in[src_base + d];
            if (silu_k) { val = val / (1.0 + exp(-val)); }
            smem[d] = val;
            sum_sq += val * val;
            d += 64u;
        }
        smem_red[tid] = sum_sq;
        workgroupBarrier();

        if ((u.flags & 2u) != 0u) {
            if (tid < 32u) { smem_red[tid] += smem_red[tid + 32u]; } workgroupBarrier();
            if (tid < 16u) { smem_red[tid] += smem_red[tid + 16u]; } workgroupBarrier();
            if (tid < 8u)  { smem_red[tid] += smem_red[tid + 8u]; }  workgroupBarrier();
            if (tid < 4u)  { smem_red[tid] += smem_red[tid + 4u]; }  workgroupBarrier();
            if (tid < 2u)  { smem_red[tid] += smem_red[tid + 2u]; }  workgroupBarrier();
            let inv_rms = inverseSqrt((smem_red[0] + smem_red[1]) / f32(hd) + u.eps);
            d = tid;
            while (d < hd) {
                var w = 1.0;
                if (u.norm_mode == 0u) { w = k_norm_w[d]; }
                else if (u.norm_mode == 1u) { w = 1.0 + k_norm_w[d]; }
                smem[d] = smem[d] * inv_rms * w;
                d += 64u;
            }
            workgroupBarrier();
        }

        if (has_rope) {
            let pos = f32(u.pos_offset + t);
            var j = tid;
            while (j < half_rot) {
                let angle = pos * inv_freq[j];
                let c = cos(angle) * u.attn_scaling;
                let s = sin(angle) * u.attn_scaling;
                let x0 = smem[j];
                let x1 = smem[j + half_rot];
                k_cache[dst_base + j] = x0 * c - x1 * s;
                k_cache[dst_base + j + half_rot] = x1 * c + x0 * s;
                j += 64u;
            }
            var p = u.rotary_dim + tid;
            while (p < hd) {
                k_cache[dst_base + p] = smem[p];
                p += 64u;
            }
        } else {
            d = tid;
            while (d < hd) {
                k_cache[dst_base + d] = smem[d];
                d += 64u;
            }
        }
        workgroupBarrier();

        // V: scatter into v_cache (with optional weightless v_norm for Gemma 4)
        let k_eq_v = (u.flags & 32u) != 0u;
        if ((u.flags & 8u) != 0u) {
            var v_sq: f32 = 0.0;
            d = tid;
            while (d < hd) {
                let vv = select(v_in[src_base + d], k_in[src_base + d], k_eq_v);
                smem[d] = vv;
                v_sq += vv * vv;
                d += 64u;
            }
            smem_red[tid] = v_sq;
            workgroupBarrier();
            if (tid < 32u) { smem_red[tid] += smem_red[tid + 32u]; } workgroupBarrier();
            if (tid < 16u) { smem_red[tid] += smem_red[tid + 16u]; } workgroupBarrier();
            if (tid < 8u)  { smem_red[tid] += smem_red[tid + 8u]; }  workgroupBarrier();
            if (tid < 4u)  { smem_red[tid] += smem_red[tid + 4u]; }  workgroupBarrier();
            if (tid < 2u)  { smem_red[tid] += smem_red[tid + 2u]; }  workgroupBarrier();
            let inv_v = inverseSqrt((smem_red[0] + smem_red[1]) / f32(hd) + u.eps);
            d = tid;
            while (d < hd) {
                v_cache[dst_base + d] = smem[d] * inv_v;
                d += 64u;
            }
        } else {
            d = tid;
            while (d < hd) {
                let vv = select(v_in[src_base + d], k_in[src_base + d], k_eq_v);
                v_cache[dst_base + d] = vv;
                d += 64u;
            }
        }
    }
}
"#;

/// Fused split-QKV + direct KV-cache scatter for GPT-2 (chunked `[Q, K, V]`, no RoPE).
/// Replaces `split_qkv` + `kv_cache_update` (2 passes -> 1 dispatch).
pub const FAST_SPLIT_QKV_KV_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    mode: u32, // 0 = interleaved per head, 1 = chunked [Q, K, V]
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let hidden = u.n_heads * u.head_dim;
    let total = u.batch * u.seq_len * hidden;
    if (idx >= total) { return; }

    let hd_off = idx % hidden;
    let bt = idx / hidden;
    let t = bt % u.seq_len;
    let b = bt / u.seq_len;
    let d = hd_off % u.head_dim;
    let h = hd_off / u.head_dim;
    let kv_dst = (((b * u.n_heads + h) * u.max_seq + (u.pos_offset + t)) * u.head_dim) + d;

    if (u.mode == 0u) {
        let base = (bt * u.n_heads + h) * (3u * u.head_dim);
        q_out[idx] = qkv[base + d];
        k_cache[kv_dst] = qkv[base + u.head_dim + d];
        v_cache[kv_dst] = qkv[base + 2u * u.head_dim + d];
    } else {
        let base = bt * (3u * hidden);
        q_out[idx] = qkv[base + hd_off];
        k_cache[kv_dst] = qkv[base + hidden + hd_off];
        v_cache[kv_dst] = qkv[base + 2u * hidden + hd_off];
    }
}
"#;

// =============================================================================
// 6. Split-K FlashDecoding (decode seq_q == 1, B == 1)
//    Zero `attn.pattern` buffer, 100% coalesced `vec4` K & V loads, supports
//    GQA, sliding window, logit softcap, and fused optional `sigmoid(gate)`!
// =============================================================================

/// Stage 1 of Split-K FlashDecoding: dispatches `n_heads * n_splits` workgroups (`@workgroup_size(32, 4, 1)` = 128 threads).
/// Each of the 4 rows (`lid.y in 0..4`) processes one KV token at a time with 32 lanes across `head_dim`
/// (`vec4<f32>` coalesced loads for `head_dim <= 256`, `head_dim % 4 == 0`).
/// Writes `(m_split, l_split, o_split[0..head_dim])` per `(head, split)`.
pub const FAST_FLASH_DECODE_SPLIT_WGSL: &str = r#"
struct Uniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_splits: u32,
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> split_o: array<f32>;   // [n_heads, n_splits, head_dim]
@group(0) @binding(5) var<storage, read_write> split_ml: array<vec2<f32>>; // [n_heads, n_splits]: (m, l)

var<workgroup> smem_dot: array<array<f32, 32>, 4>;
var<workgroup> smem_m: array<f32, 4>;
var<workgroup> smem_l: array<f32, 4>;
var<workgroup> smem_o: array<array<vec4<f32>, 64>, 4>; // 4 * 64 * 16 = 4096 bytes (supports head_dim <= 256!)

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let sp = wg.y;
    if (h >= u.n_heads || sp >= u.n_splits) { return; }

    let lane = lid.x;
    let w = lid.y;
    let hd4 = u.head_dim >> 2u; // 16 for hd=64, 32 for hd=128, 64 for hd=256
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    // Effective KV window [kv_lo, kv_hi)
    let kv_hi = min(u.total_kv, u.pos_offset + 1u);
    var kv_lo: u32 = 0u;
    if (u.sliding_window > 0u && u.pos_offset >= u.sliding_window) {
        kv_lo = u.pos_offset - u.sliding_window + 1u;
    }
    let active_len = select(0u, kv_hi - kv_lo, kv_hi > kv_lo);
    let chunk = (active_len + u.n_splits - 1u) / u.n_splits;
    let sp_lo = kv_lo + min(sp * chunk, active_len);
    let sp_hi = kv_lo + min((sp + 1u) * chunk, active_len);

    let q_base = h * hd4;
    let kv_head_base = kv_h * u.max_seq * hd4;

    // Cache Q slice in registers (at most 2 vec4s per lane for head_dim <= 256!)
    let has_c0 = lane < hd4;
    let has_c1 = (lane + 32u) < hd4;
    let q0 = select(vec4<f32>(0.0), q[q_base + lane], has_c0);
    let q1 = select(vec4<f32>(0.0), q[q_base + lane + 32u], has_c1);

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var m_w: f32 = -3.402823466e+38;
    var l_w: f32 = 0.0;

    // Uniform step count across all 4 warps in this workgroup
    let sp_len = select(0u, sp_hi - sp_lo, sp_hi > sp_lo);
    let n_iters = (sp_len + 3u) >> 2u;

    for (var it = 0u; it < n_iters; it++) {
        let t = sp_lo + it * 4u + w;
        let valid = t < sp_hi;

        var p_dot: f32 = 0.0;
        if (valid) {
            let kb = kv_head_base + t * hd4;
            if (has_c0) { p_dot += dot(q0, k_cache[kb + lane]); }
            if (has_c1) { p_dot += dot(q1, k_cache[kb + lane + 32u]); }
        }
        smem_dot[w][lane] = p_dot;
        workgroupBarrier();

        if (lane < 16u) { smem_dot[w][lane] += smem_dot[w][lane + 16u]; } workgroupBarrier();
        if (lane < 8u)  { smem_dot[w][lane] += smem_dot[w][lane + 8u]; }  workgroupBarrier();
        if (lane < 4u)  { smem_dot[w][lane] += smem_dot[w][lane + 4u]; }  workgroupBarrier();
        if (lane < 2u)  { smem_dot[w][lane] += smem_dot[w][lane + 2u]; }  workgroupBarrier();

        if (valid) {
            var score = (smem_dot[w][0] + smem_dot[w][1]) * u.scale;
            if (u.softcap > 0.0) {
                score = tanh(score / u.softcap) * u.softcap;
            }
            let m_new = max(m_w, score);
            let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
            let p_val = exp(score - m_new);
            o0 = o0 * alpha;
            o1 = o1 * alpha;
            let vb = kv_head_base + t * hd4;
            if (has_c0) { o0 = fma(vec4<f32>(p_val), v_cache[vb + lane], o0); }
            if (has_c1) { o1 = fma(vec4<f32>(p_val), v_cache[vb + lane + 32u], o1); }
            l_w = l_w * alpha + p_val;
            m_w = m_new;
        }
        workgroupBarrier();
    }

    // Merge 4 warps within this workgroup
    if (lane == 0u) {
        smem_m[w] = m_w;
        smem_l[w] = l_w;
    }
    if (has_c0) { smem_o[w][lane] = o0; }
    if (has_c1) { smem_o[w][lane + 32u] = o1; }
    workgroupBarrier();

    if (w == 0u) {
        var m_all: f32 = -3.402823466e+38;
        for (var j = 0u; j < 4u; j++) {
            if (smem_l[j] > 0.0) {
                m_all = max(m_all, smem_m[j]);
            }
        }
        var l_all: f32 = 0.0;
        var out0 = vec4<f32>(0.0);
        var out1 = vec4<f32>(0.0);
        for (var j = 0u; j < 4u; j++) {
            let lj = smem_l[j];
            if (lj > 0.0) {
                let sc = exp(smem_m[j] - m_all);
                l_all += lj * sc;
                if (has_c0) { out0 = fma(vec4<f32>(sc), smem_o[j][lane], out0); }
                if (has_c1) { out1 = fma(vec4<f32>(sc), smem_o[j][lane + 32u], out1); }
            }
        }
        let slot = h * u.n_splits + sp;
        if (lane == 0u) {
            split_ml[slot] = vec2<f32>(m_all, l_all);
        }
        let o_base = slot * u.head_dim;
        if (has_c0) {
            let d = lane << 2u;
            split_o[o_base + d] = out0.x;
            split_o[o_base + d + 1u] = out0.y;
            split_o[o_base + d + 2u] = out0.z;
            split_o[o_base + d + 3u] = out0.w;
        }
        if (has_c1) {
            let d = (lane + 32u) << 2u;
            split_o[o_base + d] = out1.x;
            split_o[o_base + d + 1u] = out1.y;
            split_o[o_base + d + 2u] = out1.z;
            split_o[o_base + d + 3u] = out1.w;
        }
    }
}
"#;

/// Zero-barrier, zero-shared-memory 1-warp Subgroup-32 Split-K FlashDecoding Stage 1
/// (`@workgroup_size(32, 1, 1)`). Launches `n_heads * n_splits` warps (e.g. 256 warps on Qwen3,
/// 128 warps on Qwen3.5) for 100% GPU core saturation at medium/long context, with 2-token
/// Zero-barrier exact-32-lane `subgroups` Split-K FlashDecoding (`head_dim <= 256`, `head_dim % 4 == 0`).
/// - `head_dim <= 64` (GPT-2): 2×16-lane sub-warps process 4 KV tokens/iter (100% lane utilization!),
///   merged via `subgroupShuffleXor(..., 16u)` with ZERO barriers and ZERO shared memory!
/// - `64 < head_dim <= 256` (Qwen3 / Qwen3.5 / Gemma): 1×32-lane warp with 2-token unroll.
pub const FAST_FLASH_DECODE_SPLIT_SG32_BODY: &str = r#"
struct Uniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_splits: u32,
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> split_o: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> split_ml: array<vec2<f32>>;

fn sub16_add(v: f32) -> f32 {
    var x = v + subgroupShuffleXor(v, 1u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 4u);
    x += subgroupShuffleXor(x, 8u);
    return x;
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    let sp = wg.y;
    if (h >= u.n_heads || sp >= u.n_splits) { return; }

    let lane = lid.x;
    let hd4 = u.head_dim >> 2u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let kv_hi = min(u.total_kv, u.pos_offset + 1u);
    var kv_lo: u32 = 0u;
    if (u.sliding_window > 0u && u.pos_offset >= u.sliding_window) {
        kv_lo = u.pos_offset - u.sliding_window + 1u;
    }
    let active_len = select(0u, kv_hi - kv_lo, kv_hi > kv_lo);
    let chunk = (active_len + u.n_splits - 1u) / u.n_splits;
    let sp_lo = kv_lo + min(sp * chunk, active_len);
    let sp_hi = kv_lo + min((sp + 1u) * chunk, active_len);

    let q_base = h * hd4;
    let kv_head_base = kv_h * u.max_seq * hd4;
    let slot = h * u.n_splits + sp;
    let o_base = slot * hd4;

    if (hd4 <= 16u) {
        // 2×16-lane sub-warps: 100% SIMD lane utilization on head_dim <= 64 (GPT-2)!
        let sw = lane >> 4u; // 0 or 1
        let sl = lane & 15u;
        let has_c = sl < hd4;
        let q0 = select(vec4<f32>(0.0), q[q_base + sl], has_c);
        var o0 = vec4<f32>(0.0);
        var m_w: f32 = -3.402823466e+38;
        var l_w: f32 = 0.0;

        let sp_len = select(0u, sp_hi - sp_lo, sp_hi > sp_lo);
        let n_iters = (sp_len + 1u) >> 1u;
        var it = 0u;
        while (it + 1u < n_iters) {
            let t0 = sp_lo + it * 2u + sw;
            let t1 = t0 + 2u;
            let v0_ok = t0 < sp_hi;
            let v1_ok = t1 < sp_hi;
            var p0: f32 = 0.0;
            var p1: f32 = 0.0;
            if (v0_ok && has_c) { p0 = dot(q0, k_cache[kv_head_base + t0 * hd4 + sl]); }
            if (v1_ok && has_c) { p1 = dot(q0, k_cache[kv_head_base + t1 * hd4 + sl]); }
            let d0 = sub16_add(p0);
            let d1 = sub16_add(p1);
            var s0: f32 = -3.402823466e+38;
            if (v0_ok) {
                s0 = d0 * u.scale;
                if (u.softcap > 0.0) { s0 = tanh(s0 / u.softcap) * u.softcap; }
            }
            var s1: f32 = -3.402823466e+38;
            if (v1_ok) {
                s1 = d1 * u.scale;
                if (u.softcap > 0.0) { s1 = tanh(s1 / u.softcap) * u.softcap; }
            }
            if (v0_ok || v1_ok) {
                let m_new = max(m_w, max(s0, s1));
                let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
                let e0 = select(0.0, exp(s0 - m_new), v0_ok);
                let e1 = select(0.0, exp(s1 - m_new), v1_ok);
                o0 *= alpha;
                if (v0_ok && has_c) { o0 = fma(vec4<f32>(e0), v_cache[kv_head_base + t0 * hd4 + sl], o0); }
                if (v1_ok && has_c) { o0 = fma(vec4<f32>(e1), v_cache[kv_head_base + t1 * hd4 + sl], o0); }
                l_w = l_w * alpha + e0 + e1;
                m_w = m_new;
            }
            it += 2u;
        }
        if (it < n_iters) {
            let t = sp_lo + it * 2u + sw;
            let valid = t < sp_hi;
            var p_dot: f32 = 0.0;
            if (valid && has_c) { p_dot = dot(q0, k_cache[kv_head_base + t * hd4 + sl]); }
            let d = sub16_add(p_dot);
            if (valid) {
                var sc = d * u.scale;
                if (u.softcap > 0.0) { sc = tanh(sc / u.softcap) * u.softcap; }
                let m_new = max(m_w, sc);
                let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
                let e = exp(sc - m_new);
                o0 *= alpha;
                if (has_c) { o0 = fma(vec4<f32>(e), v_cache[kv_head_base + t * hd4 + sl], o0); }
                l_w = l_w * alpha + e;
                m_w = m_new;
            }
        }
        // Merge sub-warp 0 and sub-warp 1 via subgroupShuffleXor(16u) — ZERO barriers!
        let om = subgroupShuffleXor(m_w, 16u);
        let ol = subgroupShuffleXor(l_w, 16u);
        let oo = subgroupShuffleXor(o0, 16u);
        if (sw == 0u) {
            var mf = m_w;
            var lf = l_w;
            var o_final = o0;
            if (ol > 0.0) {
                if (lf > 0.0) {
                    mf = max(m_w, om);
                    let a0 = exp(m_w - mf);
                    let a1 = exp(om - mf);
                    lf = l_w * a0 + ol * a1;
                    o_final = o0 * a0 + oo * a1;
                } else {
                    mf = om; lf = ol; o_final = oo;
                }
            }
            if (sl == 0u) { split_ml[slot] = vec2<f32>(mf, lf); }
            if (has_c) { split_o[o_base + sl] = o_final; }
        }
        return;
    }

    let has_c0 = lane < hd4;
    let has_c1 = (lane + 32u) < hd4;
    let q0 = select(vec4<f32>(0.0), q[q_base + lane], has_c0);
    let q1 = select(vec4<f32>(0.0), q[q_base + lane + 32u], has_c1);

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var m_w: f32 = -3.402823466e+38;
    var l_w: f32 = 0.0;

    var t = sp_lo;
    while (t + 1u < sp_hi) {
        let kb0 = kv_head_base + t * hd4;
        let kb1 = kb0 + hd4;
        var p0: f32 = 0.0;
        var p1: f32 = 0.0;
        if (has_c0) {
            p0 += dot(q0, k_cache[kb0 + lane]);
            p1 += dot(q0, k_cache[kb1 + lane]);
        }
        if (has_c1) {
            p0 += dot(q1, k_cache[kb0 + lane + 32u]);
            p1 += dot(q1, k_cache[kb1 + lane + 32u]);
        }
        let d0 = subgroupAdd(p0);
        let d1 = subgroupAdd(p1);

        var s0 = d0 * u.scale;
        var s1 = d1 * u.scale;
        if (u.softcap > 0.0) {
            s0 = tanh(s0 / u.softcap) * u.softcap;
            s1 = tanh(s1 / u.softcap) * u.softcap;
        }
        let m_new = max(m_w, max(s0, s1));
        let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
        let e0 = exp(s0 - m_new);
        let e1 = exp(s1 - m_new);
        o0 *= alpha;
        o1 *= alpha;
        if (has_c0) {
            o0 = fma(vec4<f32>(e0), v_cache[kb0 + lane], o0);
            o0 = fma(vec4<f32>(e1), v_cache[kb1 + lane], o0);
        }
        if (has_c1) {
            o1 = fma(vec4<f32>(e0), v_cache[kb0 + lane + 32u], o1);
            o1 = fma(vec4<f32>(e1), v_cache[kb1 + lane + 32u], o1);
        }
        l_w = l_w * alpha + e0 + e1;
        m_w = m_new;
        t += 2u;
    }
    if (t < sp_hi) {
        let kb = kv_head_base + t * hd4;
        var p_dot: f32 = 0.0;
        if (has_c0) { p_dot += dot(q0, k_cache[kb + lane]); }
        if (has_c1) { p_dot += dot(q1, k_cache[kb + lane + 32u]); }
        let dot_sum = subgroupAdd(p_dot);
        var score = dot_sum * u.scale;
        if (u.softcap > 0.0) {
            score = tanh(score / u.softcap) * u.softcap;
        }
        let m_new = max(m_w, score);
        let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
        let p_val = exp(score - m_new);
        o0 *= alpha;
        o1 *= alpha;
        if (has_c0) { o0 = fma(vec4<f32>(p_val), v_cache[kb + lane], o0); }
        if (has_c1) { o1 = fma(vec4<f32>(p_val), v_cache[kb + lane + 32u], o1); }
        l_w = l_w * alpha + p_val;
        m_w = m_new;
    }

    if (lane == 0u) {
        split_ml[slot] = vec2<f32>(m_w, l_w);
    }
    if (has_c0) { split_o[o_base + lane] = o0; }
    if (has_c1) { split_o[o_base + lane + 32u] = o1; }
}
"#;

/// Zero-barrier GQA-2-grouped Split-K FlashDecoding (`n_rep % 2 == 0`, `64 < head_dim <= 256`).
/// Dispatches `(n_heads / 2, n_splits)` WGs: each warp loads `k_cache` and `v_cache` ONCE and
/// computes TWO query heads sharing the same KV head simultaneously — 2x less KV DRAM traffic!
pub const FAST_FLASH_DECODE_SPLIT_GQA2_SG32_BODY: &str = r#"
struct Uniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_splits: u32,
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> split_o: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> split_ml: array<vec2<f32>>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h0 = wg.x * 2u;
    let h1 = h0 + 1u;
    let sp = wg.y;
    if (h1 >= u.n_heads || sp >= u.n_splits) { return; }

    let lane = lid.x;
    let hd4 = u.head_dim >> 2u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h0 / n_rep;

    let kv_hi = min(u.total_kv, u.pos_offset + 1u);
    var kv_lo: u32 = 0u;
    if (u.sliding_window > 0u && u.pos_offset >= u.sliding_window) {
        kv_lo = u.pos_offset - u.sliding_window + 1u;
    }
    let active_len = select(0u, kv_hi - kv_lo, kv_hi > kv_lo);
    let chunk = (active_len + u.n_splits - 1u) / u.n_splits;
    let sp_lo = kv_lo + min(sp * chunk, active_len);
    let sp_hi = kv_lo + min((sp + 1u) * chunk, active_len);

    let qb0 = h0 * hd4;
    let qb1 = h1 * hd4;
    let kv_head_base = kv_h * u.max_seq * hd4;
    let slot0 = h0 * u.n_splits + sp;
    let slot1 = h1 * u.n_splits + sp;

    if (hd4 <= 32u) {
        let has_c = lane < hd4;
        var qa = vec4<f32>(0.0);
        var qb = vec4<f32>(0.0);
        if (has_c) {
            qa = q[qb0 + lane];
            qb = q[qb1 + lane];
        }
        var oa = vec4<f32>(0.0); var ma: f32 = -3.402823466e+38; var la: f32 = 0.0;
        var ob = vec4<f32>(0.0); var mb: f32 = -3.402823466e+38; var lb: f32 = 0.0;

        var t = sp_lo;
        while (t + 1u < sp_hi) {
            let kb0 = kv_head_base + t * hd4;
            let kb1 = kb0 + hd4;
            var k0 = vec4<f32>(0.0);
            var k1 = vec4<f32>(0.0);
            if (has_c) {
                k0 = k_cache[kb0 + lane];
                k1 = k_cache[kb1 + lane];
            }
            var sa0 = subgroupAdd(dot(qa, k0)) * u.scale;
            var sa1 = subgroupAdd(dot(qa, k1)) * u.scale;
            var sb0 = subgroupAdd(dot(qb, k0)) * u.scale;
            var sb1 = subgroupAdd(dot(qb, k1)) * u.scale;
            if (u.softcap > 0.0) {
                sa0 = tanh(sa0 / u.softcap) * u.softcap;
                sa1 = tanh(sa1 / u.softcap) * u.softcap;
                sb0 = tanh(sb0 / u.softcap) * u.softcap;
                sb1 = tanh(sb1 / u.softcap) * u.softcap;
            }
            var v0 = vec4<f32>(0.0);
            var v1 = vec4<f32>(0.0);
            if (has_c) {
                v0 = v_cache[kb0 + lane];
                v1 = v_cache[kb1 + lane];
            }

            let ma_new = max(ma, max(sa0, sa1));
            let aa = select(0.0, exp(ma - ma_new), la > 0.0);
            let ea0 = exp(sa0 - ma_new); let ea1 = exp(sa1 - ma_new);
            oa = fma(vec4<f32>(ea1), v1, fma(vec4<f32>(ea0), v0, oa * aa));
            la = la * aa + ea0 + ea1; ma = ma_new;

            let mb_new = max(mb, max(sb0, sb1));
            let ab = select(0.0, exp(mb - mb_new), lb > 0.0);
            let eb0 = exp(sb0 - mb_new); let eb1 = exp(sb1 - mb_new);
            ob = fma(vec4<f32>(eb1), v1, fma(vec4<f32>(eb0), v0, ob * ab));
            lb = lb * ab + eb0 + eb1; mb = mb_new;
            t += 2u;
        }
        if (t < sp_hi) {
            let kb = kv_head_base + t * hd4;
            var k0 = vec4<f32>(0.0);
            if (has_c) { k0 = k_cache[kb + lane]; }
            var sa = subgroupAdd(dot(qa, k0)) * u.scale;
            var sb = subgroupAdd(dot(qb, k0)) * u.scale;
            if (u.softcap > 0.0) {
                sa = tanh(sa / u.softcap) * u.softcap;
                sb = tanh(sb / u.softcap) * u.softcap;
            }
            var v0 = vec4<f32>(0.0);
            if (has_c) { v0 = v_cache[kb + lane]; }
            let ma_new = max(ma, sa);
            let aa = select(0.0, exp(ma - ma_new), la > 0.0);
            let ea = exp(sa - ma_new);
            oa = fma(vec4<f32>(ea), v0, oa * aa); la = la * aa + ea; ma = ma_new;

            let mb_new = max(mb, sb);
            let ab = select(0.0, exp(mb - mb_new), lb > 0.0);
            let eb = exp(sb - mb_new);
            ob = fma(vec4<f32>(eb), v0, ob * ab); lb = lb * ab + eb; mb = mb_new;
        }
        if (lane == 0u) {
            split_ml[slot0] = vec2<f32>(ma, la);
            split_ml[slot1] = vec2<f32>(mb, lb);
        }
        if (has_c) {
            split_o[slot0 * hd4 + lane] = oa;
            split_o[slot1 * hd4 + lane] = ob;
        }
        return;
    }

    // 128 < head_dim <= 256 (Qwen3.5 hd=256)
    let has_c0 = lane < hd4;
    let has_c1 = (lane + 32u) < hd4;
    var qa0 = vec4<f32>(0.0); var qa1 = vec4<f32>(0.0);
    var qb0v = vec4<f32>(0.0); var qb1v = vec4<f32>(0.0);
    if (has_c0) {
        qa0 = q[qb0 + lane];
        qb0v = q[qb1 + lane];
    }
    if (has_c1) {
        qa1 = q[qb0 + lane + 32u];
        qb1v = q[qb1 + lane + 32u];
    }
    var oa0 = vec4<f32>(0.0); var oa1 = vec4<f32>(0.0); var ma: f32 = -3.402823466e+38; var la: f32 = 0.0;
    var ob0 = vec4<f32>(0.0); var ob1 = vec4<f32>(0.0); var mb: f32 = -3.402823466e+38; var lb: f32 = 0.0;

    var t = sp_lo;
    while (t < sp_hi) {
        let kb = kv_head_base + t * hd4;
        var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0);
        if (has_c0) { k0 = k_cache[kb + lane]; }
        if (has_c1) { k1 = k_cache[kb + lane + 32u]; }
        var sa = subgroupAdd(dot(qa0, k0) + dot(qa1, k1)) * u.scale;
        var sb = subgroupAdd(dot(qb0v, k0) + dot(qb1v, k1)) * u.scale;
        if (u.softcap > 0.0) {
            sa = tanh(sa / u.softcap) * u.softcap;
            sb = tanh(sb / u.softcap) * u.softcap;
        }
        var v0 = vec4<f32>(0.0); var v1 = vec4<f32>(0.0);
        if (has_c0) { v0 = v_cache[kb + lane]; }
        if (has_c1) { v1 = v_cache[kb + lane + 32u]; }

        let ma_new = max(ma, sa);
        let aa = select(0.0, exp(ma - ma_new), la > 0.0);
        let ea = exp(sa - ma_new);
        oa0 = fma(vec4<f32>(ea), v0, oa0 * aa);
        oa1 = fma(vec4<f32>(ea), v1, oa1 * aa);
        la = la * aa + ea; ma = ma_new;

        let mb_new = max(mb, sb);
        let ab = select(0.0, exp(mb - mb_new), lb > 0.0);
        let eb = exp(sb - mb_new);
        ob0 = fma(vec4<f32>(eb), v0, ob0 * ab);
        ob1 = fma(vec4<f32>(eb), v1, ob1 * ab);
        lb = lb * ab + eb; mb = mb_new;
        t += 1u;
    }
    if (lane == 0u) {
        split_ml[slot0] = vec2<f32>(ma, la);
        split_ml[slot1] = vec2<f32>(mb, lb);
    }
    if (has_c0) {
        split_o[slot0 * hd4 + lane] = oa0;
        split_o[slot1 * hd4 + lane] = ob0;
    }
    if (has_c1) {
        split_o[slot0 * hd4 + lane + 32u] = oa1;
        split_o[slot1 * hd4 + lane + 32u] = ob1;
    }
}
"#;

/// Vectorized `vec4<f32>` Stage 2 of Split-K FlashDecoding: merges up to 16 splits per head with
/// cached `exp()` weights and optional fused `sigmoid(gate)` (`head_dim % 4 == 0`).
pub const FAST_FLASH_DECODE_COMBINE_WGSL: &str = r#"
struct Uniforms {
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
    gate_mode: u32, // 0 = none, 1 = elemwise gate, 2 = per-head scalar gate
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> split_o: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> split_ml: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> z_out: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    if (h >= u.n_heads) { return; }
    let tid = lid.x;
    let hd4 = u.head_dim >> 2u;
    if (tid >= hd4) { return; }

    let slot_base = h * u.n_splits;
    var m_all: f32 = -3.402823466e+38;
    for (var sp = 0u; sp < u.n_splits; sp++) {
        let ml = split_ml[slot_base + sp];
        if (ml.y > 0.0) { m_all = max(m_all, ml.x); }
    }
    var l_all: f32 = 0.0;
    var acc = vec4<f32>(0.0);
    for (var sp = 0u; sp < u.n_splits; sp++) {
        let ml = split_ml[slot_base + sp];
        if (ml.y > 0.0) {
            let sc = exp(ml.x - m_all);
            l_all += ml.y * sc;
            acc = fma(vec4<f32>(sc), split_o[(slot_base + sp) * hd4 + tid], acc);
        }
    }
    var val = acc * select(0.0, 1.0 / l_all, l_all > 0.0);
    let out_v4 = h * hd4 + tid;
    if (u.gate_mode == 1u) {
        let gb = out_v4 << 2u;
        let gv = vec4<f32>(gate[gb], gate[gb + 1u], gate[gb + 2u], gate[gb + 3u]);
        val *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gv));
    } else if (u.gate_mode == 2u) {
        val *= 1.0 / (1.0 + exp(-gate[h]));
    }
    z_out[out_v4] = val;
}
"#;

// =============================================================================
// 7. Tiled FlashAttention Prefill (seq_q > 1, ZERO `attn.pattern` allocation!)
//    Two variants: `hd <= 128` (BQ=8, BKV=16, 12.6 KiB) and `128 < hd <= 256`
//    (BQ=4, BKV=8, 12.1 KiB) — both strictly <= 16 KiB & <= 128 threads!
// =============================================================================

/// Tiled FlashAttention prefill kernel for `head_dim <= 128` (`head_dim % 4 == 0`).
/// `BQ = 8`, `BKV = 16`, `@workgroup_size(16, 8, 1)` = 128 threads, 12.6 KiB `vec4<f32>` shared memory.
/// Fully vectorized `vec4<f32>` global + shared loads and 1 `exp()` per score (zero redundant exp loops).
pub const FAST_FLASH_PREFILL_HD128_WGSL: &str = r#"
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
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32, // 0 = none, 1 = elemwise [B, T, H*Dh], 2 = per-head [B, T, H]
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_q: array<vec4<f32>, 256>;  // 8 * 32 * 16 = 4096 B
var<workgroup> smem_kv: array<vec4<f32>, 512>; // 16 * 32 * 16 = 8192 B
var<workgroup> smem_s: array<array<f32, 17>, 8>; // 544 B

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_heads * u.q_blocks;
    if (job >= total_jobs) { return; }

    let qb = job % u.q_blocks;
    let rem = job / u.q_blocks;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let lx = lid.x; // 0..16
    let ly = lid.y; // 0..8
    let tid = ly * 16u + lx;
    let hd4 = u.head_dim >> 2u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_row_base = qb * 8u;
    let q_row = q_row_base + ly;
    let q_valid = q_row < u.seq_q;
    let q_pos = u.pos_offset + q_row;

    // Coalesced vec4 load of 8 x hd4 Q tile into smem_q (at most 2 loads per thread!)
    let q_tile_v4 = 8u * hd4;
    var idx = tid;
    while (idx < q_tile_v4) {
        let r = idx / hd4;
        let d4 = idx - r * hd4;
        let gr = q_row_base + r;
        if (gr < u.seq_q) {
            smem_q[idx] = q[((b * u.seq_q + gr) * u.n_heads + h) * hd4 + d4];
        } else {
            smem_q[idx] = vec4<f32>(0.0);
        }
        idx += 128u;
    }
    workgroupBarrier();

    let max_q_row = min(q_row_base + 7u, u.seq_q - 1u);
    let max_kv_end = min(u.total_kv, u.pos_offset + max_q_row + 1u);
    var min_kv_start: u32 = 0u;
    if (u.sliding_window > 0u) {
        let min_q_pos = u.pos_offset + q_row_base;
        if (min_q_pos >= u.sliding_window) {
            min_kv_start = min_q_pos - u.sliding_window + 1u;
        }
    }

    let kv_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * hd4;

    let d0 = lx;
    let d1 = 16u + lx;
    let has_d0 = d0 < hd4;
    let has_d1 = d1 < hd4;
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var m_i: f32 = -3.402823466e+38;
    var l_i: f32 = 0.0;

    let kv_tile_v4 = 16u * hd4;
    var kv_start = min_kv_start;
    while (kv_start < max_kv_end) {
        // 1. Coalesced vec4 load of 16 x hd4 K tile into smem_kv
        idx = tid;
        while (idx < kv_tile_v4) {
            let r = idx / hd4;
            let d4 = idx - r * hd4;
            let tk = kv_start + r;
            if (tk < max_kv_end) {
                smem_kv[idx] = k_cache[kv_head_base + tk * hd4 + d4];
            } else {
                smem_kv[idx] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        // 2. Score S[ly, lx] = dot(Q[ly], K[lx]) * scale using direct vec4 smem loads
        let tk = kv_start + lx;
        let masked_causal = tk > q_pos;
        let masked_window = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk <= q_pos - u.sliding_window);
        if (!q_valid || tk >= max_kv_end || masked_causal || masked_window) {
            smem_s[ly][lx] = -3.402823466e+38;
        } else {
            let qb_off = ly * hd4;
            let kb_off = lx * hd4;
            var acc: f32 = 0.0;
            for (var d4 = 0u; d4 < hd4; d4++) {
                acc += dot(smem_q[qb_off + d4], smem_kv[kb_off + d4]);
            }
            var s = acc * u.scale;
            if (u.softcap > 0.0) {
                s = tanh(s / u.softcap) * u.softcap;
            }
            smem_s[ly][lx] = s;
        }
        workgroupBarrier();

        // 3. Online softmax: each thread computes ONLY ONE exp() for its own column lx!
        var row_max: f32 = -3.402823466e+38;
        for (var j = 0u; j < 16u; j++) {
            row_max = max(row_max, smem_s[ly][j]);
        }
        let m_new = max(m_i, row_max);
        let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
        o0 *= alpha;
        o1 *= alpha;
        l_i *= alpha;
        let my_s = smem_s[ly][lx];
        let my_p = select(0.0, exp(my_s - m_new), my_s > -1.0e30);
        workgroupBarrier();
        smem_s[ly][lx] = my_p;

        // 4. Coalesced vec4 load of 16 x hd4 V tile into smem_kv (reuses same barrier!)
        idx = tid;
        while (idx < kv_tile_v4) {
            let r = idx / hd4;
            let d4 = idx - r * hd4;
            let tk2 = kv_start + r;
            if (tk2 < max_kv_end) {
                smem_kv[idx] = v_cache[kv_head_base + tk2 * hd4 + d4];
            } else {
                smem_kv[idx] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        // 5. Sum probabilities & accumulate O += P @ V in one single pass over j = 0..16!
        var p_sum: f32 = 0.0;
        for (var j = 0u; j < 16u; j++) {
            let pj = smem_s[ly][j];
            p_sum += pj;
            if (pj != 0.0) {
                let pv = vec4<f32>(pj);
                let vb = j * hd4;
                if (has_d0) { o0 = fma(pv, smem_kv[vb + d0], o0); }
                if (has_d1) { o1 = fma(pv, smem_kv[vb + d1], o1); }
            }
        }
        l_i += p_sum;
        m_i = m_new;
        workgroupBarrier();
        kv_start += 16u;
    }

    if (q_valid) {
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        o0 *= inv_l;
        o1 *= inv_l;
        let z_v4_base = ((b * u.seq_q + q_row) * u.n_heads + h) * hd4;
        if (u.gate_mode == 1u) {
            let g_base = z_v4_base << 2u;
            if (has_d0) {
                let gd = g_base + (d0 << 2u);
                let g0 = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
                o0 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g0));
            }
            if (has_d1) {
                let gd = g_base + (d1 << 2u);
                let g1 = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
                o1 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g1));
            }
        } else if (u.gate_mode == 2u) {
            let g_sc = 1.0 / (1.0 + exp(-gate[(b * u.seq_q + q_row) * u.n_heads + h]));
            o0 *= g_sc;
            o1 *= g_sc;
        }
        if (has_d0) { z_out[z_v4_base + d0] = o0; }
        if (has_d1) { z_out[z_v4_base + d1] = o1; }
    }
}
"#;

/// Tiled FlashAttention prefill kernel for `128 < head_dim <= 256` (e.g. Qwen3.5 / Gemma 3/4, `hd = 256`).
/// `BQ = 4`, `BKV = 8`, `@workgroup_size(16, 4, 1)` = 64 threads, 12.1 KiB `vec4<f32>` shared memory.
pub const FAST_FLASH_PREFILL_HD256_WGSL: &str = r#"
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
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32,
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_q: array<vec4<f32>, 256>;  // 4 * 64 * 16 = 4096 B
var<workgroup> smem_kv: array<vec4<f32>, 512>; // 8 * 64 * 16 = 8192 B
var<workgroup> smem_s: array<array<f32, 9>, 4>; // 144 B

@compute @workgroup_size(16, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_heads * u.q_blocks;
    if (job >= total_jobs) { return; }

    let qb = job % u.q_blocks;
    let rem = job / u.q_blocks;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let lx = lid.x; // 0..16
    let ly = lid.y; // 0..4
    let tid = ly * 16u + lx;
    let hd4 = u.head_dim >> 2u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_row_base = qb * 4u;
    let q_row = q_row_base + ly;
    let q_valid = q_row < u.seq_q;
    let q_pos = u.pos_offset + q_row;

    let q_tile_v4 = 4u * hd4;
    var idx = tid;
    while (idx < q_tile_v4) {
        let r = idx / hd4;
        let d4 = idx - r * hd4;
        let gr = q_row_base + r;
        if (gr < u.seq_q) {
            smem_q[idx] = q[((b * u.seq_q + gr) * u.n_heads + h) * hd4 + d4];
        } else {
            smem_q[idx] = vec4<f32>(0.0);
        }
        idx += 64u;
    }
    workgroupBarrier();

    let max_q_row = min(q_row_base + 3u, u.seq_q - 1u);
    let max_kv_end = min(u.total_kv, u.pos_offset + max_q_row + 1u);
    var min_kv_start: u32 = 0u;
    if (u.sliding_window > 0u) {
        let min_q_pos = u.pos_offset + q_row_base;
        if (min_q_pos >= u.sliding_window) {
            min_kv_start = min_q_pos - u.sliding_window + 1u;
        }
    }

    let kv_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * hd4;

    let d0 = lx;
    let d1 = 16u + lx;
    let d2 = 32u + lx;
    let d3 = 48u + lx;
    let has_d0 = d0 < hd4;
    let has_d1 = d1 < hd4;
    let has_d2 = d2 < hd4;
    let has_d3 = d3 < hd4;
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var m_i: f32 = -3.402823466e+38;
    var l_i: f32 = 0.0;

    let kv_tile_v4 = 8u * hd4;
    var kv_start = min_kv_start;
    while (kv_start < max_kv_end) {
        idx = tid;
        while (idx < kv_tile_v4) {
            let r = idx / hd4;
            let d4 = idx - r * hd4;
            let tk = kv_start + r;
            if (tk < max_kv_end) {
                smem_kv[idx] = k_cache[kv_head_base + tk * hd4 + d4];
            } else {
                smem_kv[idx] = vec4<f32>(0.0);
            }
            idx += 64u;
        }
        workgroupBarrier();

        if (lx < 8u) {
            let tk = kv_start + lx;
            let masked_causal = tk > q_pos;
            let masked_window = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk <= q_pos - u.sliding_window);
            if (!q_valid || tk >= max_kv_end || masked_causal || masked_window) {
                smem_s[ly][lx] = -3.402823466e+38;
            } else {
                let qb_off = ly * hd4;
                let kb_off = lx * hd4;
                var acc: f32 = 0.0;
                for (var d4 = 0u; d4 < hd4; d4++) {
                    acc += dot(smem_q[qb_off + d4], smem_kv[kb_off + d4]);
                }
                var s = acc * u.scale;
                if (u.softcap > 0.0) {
                    s = tanh(s / u.softcap) * u.softcap;
                }
                smem_s[ly][lx] = s;
            }
        }
        workgroupBarrier();

        var row_max: f32 = -3.402823466e+38;
        for (var j = 0u; j < 8u; j++) {
            row_max = max(row_max, smem_s[ly][j]);
        }
        let m_new = max(m_i, row_max);
        let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        l_i *= alpha;
        let my_s = select(-3.402823466e+38, smem_s[ly][lx], lx < 8u);
        let my_p = select(0.0, exp(my_s - m_new), my_s > -1.0e30);
        workgroupBarrier();
        if (lx < 8u) { smem_s[ly][lx] = my_p; }

        idx = tid;
        while (idx < kv_tile_v4) {
            let r = idx / hd4;
            let d4 = idx - r * hd4;
            let tk2 = kv_start + r;
            if (tk2 < max_kv_end) {
                smem_kv[idx] = v_cache[kv_head_base + tk2 * hd4 + d4];
            } else {
                smem_kv[idx] = vec4<f32>(0.0);
            }
            idx += 64u;
        }
        workgroupBarrier();

        var p_sum: f32 = 0.0;
        for (var j = 0u; j < 8u; j++) {
            let pj = smem_s[ly][j];
            p_sum += pj;
            if (pj != 0.0) {
                let pv = vec4<f32>(pj);
                let vb = j * hd4;
                if (has_d0) { o0 = fma(pv, smem_kv[vb + d0], o0); }
                if (has_d1) { o1 = fma(pv, smem_kv[vb + d1], o1); }
                if (has_d2) { o2 = fma(pv, smem_kv[vb + d2], o2); }
                if (has_d3) { o3 = fma(pv, smem_kv[vb + d3], o3); }
            }
        }
        l_i += p_sum;
        m_i = m_new;
        workgroupBarrier();
        kv_start += 8u;
    }

    if (q_valid) {
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
        let z_v4_base = ((b * u.seq_q + q_row) * u.n_heads + h) * hd4;
        if (u.gate_mode == 1u) {
            let g_base = z_v4_base << 2u;
            if (has_d0) { let gd = g_base + (d0 << 2u); let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]); o0 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g)); }
            if (has_d1) { let gd = g_base + (d1 << 2u); let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]); o1 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g)); }
            if (has_d2) { let gd = g_base + (d2 << 2u); let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]); o2 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g)); }
            if (has_d3) { let gd = g_base + (d3 << 2u); let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]); o3 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g)); }
        } else if (u.gate_mode == 2u) {
            let g_sc = 1.0 / (1.0 + exp(-gate[(b * u.seq_q + q_row) * u.n_heads + h]));
            o0 *= g_sc; o1 *= g_sc; o2 *= g_sc; o3 *= g_sc;
        }
        if (has_d0) { z_out[z_v4_base + d0] = o0; }
        if (has_d1) { z_out[z_v4_base + d1] = o1; }
        if (has_d2) { z_out[z_v4_base + d2] = o2; }
        if (has_d3) { z_out[z_v4_base + d3] = o3; }
    }
}
"#;

// =============================================================================
// 8. Fused DeltaNet Kernels (Zero `copy_buffer_to_buffer` -> stays in 1 pass!)
// =============================================================================

/// Fused in-place Causal Conv1D + tail update + SiLU + Split3 into `(q, k, v)` for DeltaNet.
/// Works for BOTH decode (`seq_len == 1`) AND prefill (`seq_len >= 1`) with 1 thread per `(b, c)`
/// updating `conv_tail` completely in-place (ZERO `copy_buffer_to_buffer` pass break!).
/// 6 storage buffers (`x`, `conv_tail`, `weight`, `q_out`, `k_out`, `v_out`).
pub const FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    key_dim: u32,
    val_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_tail: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channels = 2u * u.key_dim + u.val_dim;
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.batch * channels) { return; }

    let c = idx % channels;
    let b = idx / channels;
    let ks = u.kernel_size;
    let tail_len = ks - 1u;
    let tail_base = (b * channels + c) * tail_len;
    let w_base = c * ks;

    // Zero-array register-only fast path for Qwen3.5 decode (`kernel_size == 4 && seq_len == 1`).
    if (ks == 4u && u.seq_len == 1u) {
        let t0 = conv_tail[tail_base];
        let t1 = conv_tail[tail_base + 1u];
        let t2 = conv_tail[tail_base + 2u];
        let x0 = x[b * channels + c];
        let acc = fma(t0, weight[w_base],
                  fma(t1, weight[w_base + 1u],
                  fma(t2, weight[w_base + 2u],
                      x0 * weight[w_base + 3u])));
        conv_tail[tail_base]      = t1;
        conv_tail[tail_base + 1u] = t2;
        conv_tail[tail_base + 2u] = x0;
        let act = acc / (1.0 + exp(-acc));
        if (c < u.key_dim) {
            q_out[b * u.key_dim + c] = act;
        } else if (c < 2u * u.key_dim) {
            k_out[b * u.key_dim + (c - u.key_dim)] = act;
        } else {
            v_out[b * u.val_dim + (c - 2u * u.key_dim)] = act;
        }
        return;
    }

    // Cache rolling window of length `tail_len` (<= 7; Qwen3.5 uses K=4 -> tail_len=3) in registers
    var win: array<f32, 8>;
    for (var j = 0u; j < tail_len; j++) {
        win[j] = conv_tail[tail_base + j];
    }
    var w_reg: array<f32, 8>;
    for (var tap = 0u; tap < ks; tap++) {
        w_reg[tap] = weight[w_base + tap];
    }

    for (var t = 0u; t < u.seq_len; t++) {
        let bt = b * u.seq_len + t;
        let x_val = x[bt * channels + c];
        var acc: f32 = 0.0;
        for (var j = 0u; j < tail_len; j++) {
            acc = fma(win[j], w_reg[j], acc);
        }
        acc = fma(x_val, w_reg[tail_len], acc);

        // Shift window in registers
        for (var j = 0u; j + 1u < tail_len; j++) {
            win[j] = win[j + 1u];
        }
        if (tail_len > 0u) {
            win[tail_len - 1u] = x_val;
        }

        // SiLU + Split3
        let act = acc / (1.0 + exp(-acc));
        if (c < u.key_dim) {
            q_out[bt * u.key_dim + c] = act;
        } else if (c < 2u * u.key_dim) {
            k_out[bt * u.key_dim + (c - u.key_dim)] = act;
        } else {
            v_out[bt * u.val_dim + (c - 2u * u.key_dim)] = act;
        }
    }

    // Write final updated tail back in-place
    for (var j = 0u; j < tail_len; j++) {
        conv_tail[tail_base + j] = win[j];
    }
}
"#;

/// Fused in-place L2 normalization of BOTH `q` (with `q_scale = d_k^-0.5`) and `k` (`scale = 1.0`).
/// Replaces 2 separate `l2_norm` passes and 2 output buffers with 1 in-place dispatch!
pub const FAST_L2_NORM_QK_INPLACE_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32, // B * T * n_k_heads
    dim: u32,      // d_k
    eps: f32,
    q_scale: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read_write> k: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    if (job >= 2u * u.num_rows) { return; }
    let is_k = job >= u.num_rows;
    let row = select(job, job - u.num_rows, is_k);
    let tid = lid.x;
    let base = row * u.dim;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < u.dim) {
        let v = select(q[base + i], k[base + i], is_k);
        sum_sq += v * v;
        i += 64u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();

    let sc = select(u.q_scale, 1.0, is_k);
    let factor = inverseSqrt(smem[0] + smem[1] + u.eps) * sc;

    i = tid;
    while (i < u.dim) {
        if (is_k) {
            k[base + i] = k[base + i] * factor;
        } else {
            q[base + i] = q[base + i] * factor;
        }
        i += 64u;
    }
}
"#;

/// Fused DeltaNet `in_proj_a` + `in_proj_b` + `beta_decay` for `M == 1` (packed f16, `k % 8 == 0`).
/// Replaces 3 dispatches (`linear(a)`, `linear(b)`, `deltanet_beta_decay`) with ONE single dispatch
/// (7 storage buffers: `x`, `w_a`, `w_b`, `a_log`, `dt_bias`, `beta_out`, `decay_out`).
pub const FAST_DELTANET_AB_F16_WGSL: &str = r#"
struct Uniforms {
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_a: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> w_b: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> a_log: array<f32>;
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> beta_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> decay_out: array<f32>;

var<workgroup> smem_a: array<f32, 64>;
var<workgroup> smem_b: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let hv = wg.x;
    if (hv >= u.n_v_heads) { return; }
    let tid = lid.x;
    let k_q = u.k >> 3u;
    let w_base = hv * k_q;

    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    var q = tid;
    while (q < k_q) {
        let x0 = x[q << 1u];
        let x1 = x[(q << 1u) + 1u];

        let wa = w_a[w_base + q];
        let aa = unpack2x16float(wa.x); let ba = unpack2x16float(wa.y);
        let ca = unpack2x16float(wa.z); let da = unpack2x16float(wa.w);
        acc_a += dot(x0, vec4<f32>(aa.x, aa.y, ba.x, ba.y))
               + dot(x1, vec4<f32>(ca.x, ca.y, da.x, da.y));

        let wb = w_b[w_base + q];
        let ab = unpack2x16float(wb.x); let bb = unpack2x16float(wb.y);
        let cb = unpack2x16float(wb.z); let db = unpack2x16float(wb.w);
        acc_b += dot(x0, vec4<f32>(ab.x, ab.y, bb.x, bb.y))
               + dot(x1, vec4<f32>(cb.x, cb.y, db.x, db.y));
        q += 64u;
    }
    smem_a[tid] = acc_a;
    smem_b[tid] = acc_b;
    workgroupBarrier();

    if (tid < 32u) { smem_a[tid] += smem_a[tid + 32u]; smem_b[tid] += smem_b[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem_a[tid] += smem_a[tid + 16u]; smem_b[tid] += smem_b[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem_a[tid] += smem_a[tid + 8u];  smem_b[tid] += smem_b[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem_a[tid] += smem_a[tid + 4u];  smem_b[tid] += smem_b[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem_a[tid] += smem_a[tid + 2u];  smem_b[tid] += smem_b[tid + 2u]; }  workgroupBarrier();

    if (tid == 0u) {
        let a_raw = smem_a[0] + smem_a[1];
        let b_raw = smem_b[0] + smem_b[1];
        beta_out[hv] = u.beta_scale / (1.0 + exp(-b_raw));
        let x_sp = a_raw + dt_bias[hv];
        let sp = select(log(1.0 + exp(x_sp)), x_sp, x_sp > 20.0);
        decay_out[hv] = -exp(a_log[hv]) * sp;
    }
}
"#;

// =============================================================================
// 9. Two-Stage Parallel GPU Argmax (64x faster than 1-WG argmax + writes both
//    `token_slot[0]` and `gen_out[step_idx]` for GPU-autonomous multi-step!)
// =============================================================================

/// Stage 1 of parallel argmax over `[vocab_size]` logits (with optional final softcap!).
/// Dispatches 64 workgroups of 256 threads in parallel, emitting 64 `(best_val, best_idx)` pairs.
pub const FAST_ARGMAX_STAGE1_WGSL: &str = r#"
struct Uniforms {
    vocab_size: u32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> blk_val: array<f32>;
@group(0) @binding(3) var<storage, read_write> blk_idx: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let blk = wg.x;
    let tid = lid.x;
    let stride = 64u * 256u;

    var v_max: f32 = -3.402823466e+38;
    var i_max: u32 = 0xffffffffu;
    var i = blk * 256u + tid;
    while (i < u.vocab_size) {
        var v = logits[i];
        if (v == v) {
            if (u.softcap > 0.0) {
                v = tanh(clamp(v / u.softcap, -20.0, 20.0)) * u.softcap;
            }
            if (v > v_max || (v == v_max && i < i_max)) {
                v_max = v;
                i_max = i;
            }
        }
        i += stride;
    }
    smem_val[tid] = v_max;
    smem_idx[tid] = i_max;
    workgroupBarrier();

    var s = 128u;
    while (s > 0u) {
        if (tid < s) {
            let va = smem_val[tid];
            let vb = smem_val[tid + s];
            let ia = smem_idx[tid];
            let ib = smem_idx[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                smem_val[tid] = vb;
                smem_idx[tid] = ib;
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        blk_val[blk] = smem_val[0];
        blk_idx[blk] = smem_idx[0];
    }
}
"#;

/// Stage 2 of parallel argmax: reduces 64 block winners into 1 token ID, writing into BOTH
/// `token_slot[0]` (feeding the next decode step immediately in the same ComputePass!) AND
/// `gen_out[step_idx]` (so a batch of K decode steps reads back all K token IDs in ONE map!).
pub const FAST_ARGMAX_STAGE2_WGSL: &str = r#"
struct Uniforms {
    step_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> blk_val: array<f32>;
@group(0) @binding(2) var<storage, read> blk_idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> token_slot: array<u32>;
@group(0) @binding(4) var<storage, read_write> gen_out: array<u32>;

var<workgroup> smem_val: array<f32, 64>;
var<workgroup> smem_idx: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    smem_val[tid] = blk_val[tid];
    smem_idx[tid] = blk_idx[tid];
    workgroupBarrier();

    var s = 32u;
    while (s > 0u) {
        if (tid < s) {
            let va = smem_val[tid];
            let vb = smem_val[tid + s];
            let ia = smem_idx[tid];
            let ib = smem_idx[tid + s];
            if (vb > va || (vb == va && ib < ia)) {
                smem_val[tid] = vb;
                smem_idx[tid] = ib;
            }
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (tid == 0u) {
        let win = select(0u, smem_idx[0], smem_idx[0] != 0xffffffffu);
        token_slot[0] = win;
        gen_out[u.step_idx] = win;
    }
}
"#;

// =============================================================================
// Cached WGSL getters with platform-appropriate `enable` directives
// =============================================================================

pub fn fast_add_rms_norm_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ADD_RMS_NORM_SG64_BODY))
}

pub fn fast_qkv_gemv_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_QKV_GEMV_F16_HW_SG32_BODY))
}

pub fn fast_qkv_gemv_f16_hw_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_QKV_GEMV_F16_HW_SG64_BODY))
}

pub fn fast_gate_up_act_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_GATE_UP_ACT_F16_HW_SG32_BODY))
}

pub fn fast_gate_up_act_f16_hw_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_GATE_UP_ACT_F16_HW_SG64_BODY))
}

pub fn fast_flash_decode_split_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_DECODE_SPLIT_SG32_BODY))
}

pub fn fast_flash_decode_split_gqa2_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_DECODE_SPLIT_GQA2_SG32_BODY))
}

pub fn fast_norm_qkv_gemv_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_NORM_QKV_GEMV_F16_HW_SG32_BODY))
}

pub fn fast_norm_gate_up_act_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_NORM_GATE_UP_ACT_F16_HW_SG32_BODY))
}

pub fn fast_norm_dn_qkvz_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_NORM_DN_QKVZ_F16_HW_SG32_BODY))
}

pub fn fast_norm_deltanet_ab_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_NORM_DELTANET_AB_F16_HW_SG32_BODY))
}

pub fn fast_ln_split_qkv_gemv_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_LN_SPLIT_QKV_GEMV_F16_HW_SG32_BODY))
}

pub fn fast_ln_matmul_gemv_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_LN_MATMUL_GEMV_F16_HW_SG32_BODY))
}

pub fn fast_flash_decode_single_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_DECODE_SINGLE_SG32_BODY))
}

pub fn fast_qk_norm_rope_kv_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_QK_NORM_ROPE_KV_SG32_BODY))
}

pub fn fast_add_rms_norm_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ADD_RMS_NORM_SG32_BODY))
}

pub fn fast_add_layer_norm_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ADD_LAYER_NORM_SG32_BODY))
}

pub fn fast_add_rms_norm_oop_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ADD_RMS_NORM_OOP_SG32_BODY))
}

pub fn fast_add_layer_norm_oop_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ADD_LAYER_NORM_OOP_SG32_BODY))
}

/// Out-of-place portable fused `resid_out = resid_in + delta; norm_out = rms_norm(resid_out)`
/// (`dim % 4 == 0`). Never mutates `resid_in`, so it is safe when `resid_in` is pinned by
/// deferred interpretability readbacks.
pub const FAST_ADD_RMS_NORM_OOP_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> resid_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> norm_out: array<vec4<f32>>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    var sum_sq: f32 = 0.0;
    var i = tid;
    while (i < dim4) {
        let s = resid_in[base + i] + delta[base + i];
        resid_out[base + i] = s;
        sum_sq += dot(s, s);
        i += 64u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();

    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();

    let inv_rms = inverseSqrt((smem[0] + smem[1]) / f32(u.dim) + u.eps);

    i = tid;
    while (i < dim4) {
        var sc = vec4<f32>(1.0);
        if (u.mode == 0u) {
            sc = weight[i];
        } else if (u.mode == 1u) {
            sc = vec4<f32>(1.0) + weight[i];
        }
        norm_out[base + i] = resid_out[base + i] * inv_rms * sc;
        i += 64u;
    }
}
"#;

/// Out-of-place zero-barrier SG32 fused `resid_out = resid_in + delta; norm_out = rms_norm(resid_out)`.
pub const FAST_ADD_RMS_NORM_OOP_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> resid_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> norm_out: array<vec4<f32>>;

fn load_w(i: u32) -> vec4<f32> {
    if (u.mode == 0u) { return weight[i]; }
    if (u.mode == 1u) { return vec4<f32>(1.0) + weight[i]; }
    return vec4<f32>(1.0);
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    if (dim4 <= 256u) {
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum_sq: f32 = 0.0;
        if (tid < dim4)        { r0 = resid_in[base + tid]        + delta[base + tid];        resid_out[base + tid]        = r0; sum_sq += dot(r0, r0); }
        if (tid + 32u < dim4)  { r1 = resid_in[base + tid + 32u]  + delta[base + tid + 32u];  resid_out[base + tid + 32u]  = r1; sum_sq += dot(r1, r1); }
        if (tid + 64u < dim4)  { r2 = resid_in[base + tid + 64u]  + delta[base + tid + 64u];  resid_out[base + tid + 64u]  = r2; sum_sq += dot(r2, r2); }
        if (tid + 96u < dim4)  { r3 = resid_in[base + tid + 96u]  + delta[base + tid + 96u];  resid_out[base + tid + 96u]  = r3; sum_sq += dot(r3, r3); }
        if (tid + 128u < dim4) { r4 = resid_in[base + tid + 128u] + delta[base + tid + 128u]; resid_out[base + tid + 128u] = r4; sum_sq += dot(r4, r4); }
        if (tid + 160u < dim4) { r5 = resid_in[base + tid + 160u] + delta[base + tid + 160u]; resid_out[base + tid + 160u] = r5; sum_sq += dot(r5, r5); }
        if (tid + 192u < dim4) { r6 = resid_in[base + tid + 192u] + delta[base + tid + 192u]; resid_out[base + tid + 192u] = r6; sum_sq += dot(r6, r6); }
        if (tid + 224u < dim4) { r7 = resid_in[base + tid + 224u] + delta[base + tid + 224u]; resid_out[base + tid + 224u] = r7; sum_sq += dot(r7, r7); }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        if (tid < dim4)        { norm_out[base + tid]        = r0 * inv_rms * load_w(tid); }
        if (tid + 32u < dim4)  { norm_out[base + tid + 32u]  = r1 * inv_rms * load_w(tid + 32u); }
        if (tid + 64u < dim4)  { norm_out[base + tid + 64u]  = r2 * inv_rms * load_w(tid + 64u); }
        if (tid + 96u < dim4)  { norm_out[base + tid + 96u]  = r3 * inv_rms * load_w(tid + 96u); }
        if (tid + 128u < dim4) { norm_out[base + tid + 128u] = r4 * inv_rms * load_w(tid + 128u); }
        if (tid + 160u < dim4) { norm_out[base + tid + 160u] = r5 * inv_rms * load_w(tid + 160u); }
        if (tid + 192u < dim4) { norm_out[base + tid + 192u] = r6 * inv_rms * load_w(tid + 192u); }
        if (tid + 224u < dim4) { norm_out[base + tid + 224u] = r7 * inv_rms * load_w(tid + 224u); }
    } else {
        var sum_sq: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            let s = resid_in[base + i] + delta[base + i];
            resid_out[base + i] = s;
            sum_sq += dot(s, s);
            i += 32u;
        }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        i = tid;
        while (i < dim4) {
            norm_out[base + i] = resid_out[base + i] * inv_rms * load_w(i);
            i += 32u;
        }
    }
}
"#;

/// Out-of-place portable fused `resid_out = resid_in + delta; norm_out = layer_norm(resid_out)`.
pub const FAST_ADD_LAYER_NORM_OOP_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    has_bias: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> resid_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> norm_out: array<vec4<f32>>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    var sum_x: f32 = 0.0;
    var i = tid;
    while (i < dim4) {
        let s = resid_in[base + i] + delta[base + i];
        resid_out[base + i] = s;
        sum_x += s.x + s.y + s.z + s.w;
        i += 64u;
    }
    smem[tid] = sum_x;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();
    let mean = (smem[0] + smem[1]) / f32(u.dim);
    workgroupBarrier();

    var sum_sq: f32 = 0.0;
    let mean_v = vec4<f32>(mean);
    i = tid;
    while (i < dim4) {
        let d = resid_out[base + i] - mean_v;
        sum_sq += dot(d, d);
        i += 64u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] += smem[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { smem[tid] += smem[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { smem[tid] += smem[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { smem[tid] += smem[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { smem[tid] += smem[tid + 2u]; }  workgroupBarrier();
    let inv_std = inverseSqrt((smem[0] + smem[1]) / f32(u.dim) + u.eps);

    i = tid;
    while (i < dim4) {
        var v = (resid_out[base + i] - mean_v) * inv_std * weight[i];
        if (u.has_bias != 0u) {
            v += bias[i];
        }
        norm_out[base + i] = v;
        i += 64u;
    }
}
"#;

/// Out-of-place zero-barrier SG32 fused `resid_out = resid_in + delta; norm_out = layer_norm(resid_out)`.
pub const FAST_ADD_LAYER_NORM_OOP_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    has_bias: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> resid_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> norm_out: array<vec4<f32>>;

fn write_ln(base: u32, idx: u32, v: vec4<f32>, mean: f32, inv_std: f32) {
    var y = (v - vec4<f32>(mean)) * inv_std * weight[idx];
    if (u.has_bias != 0u) { y += bias[idx]; }
    norm_out[base + idx] = y;
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;
    let inv_dim = 1.0 / f32(u.dim);
    let ones = vec4<f32>(1.0);

    if (dim4 <= 256u) {
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum: f32 = 0.0;
        if (tid < dim4)        { r0 = resid_in[base + tid]        + delta[base + tid];        resid_out[base + tid]        = r0; sum += dot(r0, ones); }
        if (tid + 32u < dim4)  { r1 = resid_in[base + tid + 32u]  + delta[base + tid + 32u];  resid_out[base + tid + 32u]  = r1; sum += dot(r1, ones); }
        if (tid + 64u < dim4)  { r2 = resid_in[base + tid + 64u]  + delta[base + tid + 64u];  resid_out[base + tid + 64u]  = r2; sum += dot(r2, ones); }
        if (tid + 96u < dim4)  { r3 = resid_in[base + tid + 96u]  + delta[base + tid + 96u];  resid_out[base + tid + 96u]  = r3; sum += dot(r3, ones); }
        if (tid + 128u < dim4) { r4 = resid_in[base + tid + 128u] + delta[base + tid + 128u]; resid_out[base + tid + 128u] = r4; sum += dot(r4, ones); }
        if (tid + 160u < dim4) { r5 = resid_in[base + tid + 160u] + delta[base + tid + 160u]; resid_out[base + tid + 160u] = r5; sum += dot(r5, ones); }
        if (tid + 192u < dim4) { r6 = resid_in[base + tid + 192u] + delta[base + tid + 192u]; resid_out[base + tid + 192u] = r6; sum += dot(r6, ones); }
        if (tid + 224u < dim4) { r7 = resid_in[base + tid + 224u] + delta[base + tid + 224u]; resid_out[base + tid + 224u] = r7; sum += dot(r7, ones); }
        let mean = subgroupAdd(sum) * inv_dim;
        let mv = vec4<f32>(mean);
        var var_acc: f32 = 0.0;
        if (tid < dim4)        { let d = r0 - mv; var_acc += dot(d, d); }
        if (tid + 32u < dim4)  { let d = r1 - mv; var_acc += dot(d, d); }
        if (tid + 64u < dim4)  { let d = r2 - mv; var_acc += dot(d, d); }
        if (tid + 96u < dim4)  { let d = r3 - mv; var_acc += dot(d, d); }
        if (tid + 128u < dim4) { let d = r4 - mv; var_acc += dot(d, d); }
        if (tid + 160u < dim4) { let d = r5 - mv; var_acc += dot(d, d); }
        if (tid + 192u < dim4) { let d = r6 - mv; var_acc += dot(d, d); }
        if (tid + 224u < dim4) { let d = r7 - mv; var_acc += dot(d, d); }
        let inv_std = inverseSqrt(subgroupAdd(var_acc) * inv_dim + u.eps);
        if (tid < dim4)        { write_ln(base, tid,        r0, mean, inv_std); }
        if (tid + 32u < dim4)  { write_ln(base, tid + 32u,  r1, mean, inv_std); }
        if (tid + 64u < dim4)  { write_ln(base, tid + 64u,  r2, mean, inv_std); }
        if (tid + 96u < dim4)  { write_ln(base, tid + 96u,  r3, mean, inv_std); }
        if (tid + 128u < dim4) { write_ln(base, tid + 128u, r4, mean, inv_std); }
        if (tid + 160u < dim4) { write_ln(base, tid + 160u, r5, mean, inv_std); }
        if (tid + 192u < dim4) { write_ln(base, tid + 192u, r6, mean, inv_std); }
        if (tid + 224u < dim4) { write_ln(base, tid + 224u, r7, mean, inv_std); }
    } else {
        var sum: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            let s = resid_in[base + i] + delta[base + i];
            resid_out[base + i] = s;
            sum += dot(s, ones);
            i += 32u;
        }
        let mean = subgroupAdd(sum) * inv_dim;
        let mv = vec4<f32>(mean);
        var var_acc: f32 = 0.0;
        i = tid;
        while (i < dim4) {
            let d = resid_out[base + i] - mv;
            var_acc += dot(d, d);
            i += 32u;
        }
        let inv_std = inverseSqrt(subgroupAdd(var_acc) * inv_dim + u.eps);
        i = tid;
        while (i < dim4) {
            write_ln(base, i, resid_out[base + i], mean, inv_std);
            i += 32u;
        }
    }
}
"#;

pub fn fast_deltanet_ab_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_DELTANET_AB_F16_HW_SG32_BODY))
}

pub fn fast_gate_up_act_q4f32_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_GATE_UP_ACT_Q4F32_SG32_BODY))
}

pub fn fast_argmax_stage1_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_ARGMAX_STAGE1_SG32_BODY))
}

pub fn fast_deltanet_qkvz_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(FAST_DELTANET_QKVZ_F16_HW_SG32_BODY))
}

/// Zero-barrier hardware `shader-f16` + exact 32-lane `subgroups` fused DeltaNet `in_proj_qkv` +
/// `in_proj_z` GEMV (`M == 1`, `k % 4 == 0`). 1D `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows =
/// 8 rows/WG, 100% coalesced contiguous loads, ZERO barriers — eliminates 18 `in_proj_z` dispatches!
pub const FAST_DELTANET_QKVZ_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_qkv: u32,
    n_z: u32,
    k: u32,
    wg_qkv: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_qkv: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_z: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> y_qkv: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_z: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let job = wg.y * u.grid_x + wg.x;
    let is_z = job >= u.wg_qkv;
    let local_wg = select(job, job - u.wg_qkv, is_z);
    let n_lim = select(u.n_qkv, u.n_z, is_z);

    let row0 = local_wg * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (row0 < n_lim) {
        let k_v4 = u.k >> 2u;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < n_lim);
        let w_base2 = select(w_base0, row2 * k_v4, row2 < n_lim);
        let w_base3 = select(w_base0, row3 * k_v4, row3 < n_lim);
        var q = tid;
        if (!is_z) {
            while (q + 32u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 32u];
                acc0 += dot(x0, vec4<f32>(w_qkv[w_base0 + q])) + dot(x1, vec4<f32>(w_qkv[w_base0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_qkv[w_base1 + q])) + dot(x1, vec4<f32>(w_qkv[w_base1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_qkv[w_base2 + q])) + dot(x1, vec4<f32>(w_qkv[w_base2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_qkv[w_base3 + q])) + dot(x1, vec4<f32>(w_qkv[w_base3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_qkv[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_qkv[w_base1 + q]));
                acc2 += dot(x0, vec4<f32>(w_qkv[w_base2 + q]));
                acc3 += dot(x0, vec4<f32>(w_qkv[w_base3 + q]));
            }
        } else {
            while (q + 32u < k_v4) {
                let x0 = x[q];
                let x1 = x[q + 32u];
                acc0 += dot(x0, vec4<f32>(w_z[w_base0 + q])) + dot(x1, vec4<f32>(w_z[w_base0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_z[w_base1 + q])) + dot(x1, vec4<f32>(w_z[w_base1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_z[w_base2 + q])) + dot(x1, vec4<f32>(w_z[w_base2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_z[w_base3 + q])) + dot(x1, vec4<f32>(w_z[w_base3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = x[q];
                acc0 += dot(x0, vec4<f32>(w_z[w_base0 + q]));
                acc1 += dot(x0, vec4<f32>(w_z[w_base1 + q]));
                acc2 += dot(x0, vec4<f32>(w_z[w_base2 + q]));
                acc3 += dot(x0, vec4<f32>(w_z[w_base3 + q]));
            }
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (!is_z) {
            if (row0 < n_lim) { y_qkv[row0] = s0; }
            if (row1 < n_lim) { y_qkv[row1] = s1; }
            if (row2 < n_lim) { y_qkv[row2] = s2; }
            if (row3 < n_lim) { y_qkv[row3] = s3; }
        } else {
            if (row0 < n_lim) { y_z[row0] = s0; }
            if (row1 < n_lim) { y_z[row1] = s1; }
            if (row2 < n_lim) { y_z[row2] = s2; }
            if (row3 < n_lim) { y_z[row3] = s3; }
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` fused `resid += delta; out = rms_norm(resid)`
/// (`dim % 4 == 0`). 1 warp = 1 row, register-caches `s = resid + delta` for `dim <= 1024`.
pub const FAST_ADD_RMS_NORM_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

fn load_w(i: u32) -> vec4<f32> {
    if (u.mode == 0u) { return weight[i]; }
    if (u.mode == 1u) { return vec4<f32>(1.0) + weight[i]; }
    return vec4<f32>(1.0);
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    if (dim4 <= 256u) {
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum_sq: f32 = 0.0;
        if (tid < dim4)        { r0 = resid[base + tid]        + delta[base + tid];        resid[base + tid]        = r0; sum_sq += dot(r0, r0); }
        if (tid + 32u < dim4)  { r1 = resid[base + tid + 32u]  + delta[base + tid + 32u];  resid[base + tid + 32u]  = r1; sum_sq += dot(r1, r1); }
        if (tid + 64u < dim4)  { r2 = resid[base + tid + 64u]  + delta[base + tid + 64u];  resid[base + tid + 64u]  = r2; sum_sq += dot(r2, r2); }
        if (tid + 96u < dim4)  { r3 = resid[base + tid + 96u]  + delta[base + tid + 96u];  resid[base + tid + 96u]  = r3; sum_sq += dot(r3, r3); }
        if (tid + 128u < dim4) { r4 = resid[base + tid + 128u] + delta[base + tid + 128u]; resid[base + tid + 128u] = r4; sum_sq += dot(r4, r4); }
        if (tid + 160u < dim4) { r5 = resid[base + tid + 160u] + delta[base + tid + 160u]; resid[base + tid + 160u] = r5; sum_sq += dot(r5, r5); }
        if (tid + 192u < dim4) { r6 = resid[base + tid + 192u] + delta[base + tid + 192u]; resid[base + tid + 192u] = r6; sum_sq += dot(r6, r6); }
        if (tid + 224u < dim4) { r7 = resid[base + tid + 224u] + delta[base + tid + 224u]; resid[base + tid + 224u] = r7; sum_sq += dot(r7, r7); }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        if (tid < dim4)        { out[base + tid]        = r0 * inv_rms * load_w(tid); }
        if (tid + 32u < dim4)  { out[base + tid + 32u]  = r1 * inv_rms * load_w(tid + 32u); }
        if (tid + 64u < dim4)  { out[base + tid + 64u]  = r2 * inv_rms * load_w(tid + 64u); }
        if (tid + 96u < dim4)  { out[base + tid + 96u]  = r3 * inv_rms * load_w(tid + 96u); }
        if (tid + 128u < dim4) { out[base + tid + 128u] = r4 * inv_rms * load_w(tid + 128u); }
        if (tid + 160u < dim4) { out[base + tid + 160u] = r5 * inv_rms * load_w(tid + 160u); }
        if (tid + 192u < dim4) { out[base + tid + 192u] = r6 * inv_rms * load_w(tid + 192u); }
        if (tid + 224u < dim4) { out[base + tid + 224u] = r7 * inv_rms * load_w(tid + 224u); }
    } else {
        var sum_sq: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            let s = resid[base + i] + delta[base + i];
            resid[base + i] = s;
            sum_sq += dot(s, s);
            i += 32u;
        }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        i = tid;
        while (i < dim4) {
            out[base + i] = resid[base + i] * inv_rms * load_w(i);
            i += 32u;
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` fused `resid += delta; out = layer_norm(resid)`
/// (`dim % 4 == 0`, GPT-2 / GPT-NeoX). Register-caches `s = resid + delta` for `dim <= 1024`.
pub const FAST_ADD_LAYER_NORM_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    has_bias: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> delta: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out: array<vec4<f32>>;

fn write_ln(base: u32, idx: u32, v: vec4<f32>, mean: f32, inv_std: f32) {
    var y = (v - vec4<f32>(mean)) * inv_std * weight[idx];
    if (u.has_bias != 0u) { y += bias[idx]; }
    out[base + idx] = y;
}

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * u.grid_x + wg.x;
    if (row >= u.num_rows) { return; }
    let tid = lid.x;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;
    let inv_dim = 1.0 / f32(u.dim);
    let ones = vec4<f32>(1.0);

    if (dim4 <= 256u) {
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum: f32 = 0.0;
        if (tid < dim4)        { r0 = resid[base + tid]        + delta[base + tid];        resid[base + tid]        = r0; sum += dot(r0, ones); }
        if (tid + 32u < dim4)  { r1 = resid[base + tid + 32u]  + delta[base + tid + 32u];  resid[base + tid + 32u]  = r1; sum += dot(r1, ones); }
        if (tid + 64u < dim4)  { r2 = resid[base + tid + 64u]  + delta[base + tid + 64u];  resid[base + tid + 64u]  = r2; sum += dot(r2, ones); }
        if (tid + 96u < dim4)  { r3 = resid[base + tid + 96u]  + delta[base + tid + 96u];  resid[base + tid + 96u]  = r3; sum += dot(r3, ones); }
        if (tid + 128u < dim4) { r4 = resid[base + tid + 128u] + delta[base + tid + 128u]; resid[base + tid + 128u] = r4; sum += dot(r4, ones); }
        if (tid + 160u < dim4) { r5 = resid[base + tid + 160u] + delta[base + tid + 160u]; resid[base + tid + 160u] = r5; sum += dot(r5, ones); }
        if (tid + 192u < dim4) { r6 = resid[base + tid + 192u] + delta[base + tid + 192u]; resid[base + tid + 192u] = r6; sum += dot(r6, ones); }
        if (tid + 224u < dim4) { r7 = resid[base + tid + 224u] + delta[base + tid + 224u]; resid[base + tid + 224u] = r7; sum += dot(r7, ones); }
        let mean = subgroupAdd(sum) * inv_dim;
        let mv = vec4<f32>(mean);
        var var_acc: f32 = 0.0;
        if (tid < dim4)        { let d = r0 - mv; var_acc += dot(d, d); }
        if (tid + 32u < dim4)  { let d = r1 - mv; var_acc += dot(d, d); }
        if (tid + 64u < dim4)  { let d = r2 - mv; var_acc += dot(d, d); }
        if (tid + 96u < dim4)  { let d = r3 - mv; var_acc += dot(d, d); }
        if (tid + 128u < dim4) { let d = r4 - mv; var_acc += dot(d, d); }
        if (tid + 160u < dim4) { let d = r5 - mv; var_acc += dot(d, d); }
        if (tid + 192u < dim4) { let d = r6 - mv; var_acc += dot(d, d); }
        if (tid + 224u < dim4) { let d = r7 - mv; var_acc += dot(d, d); }
        let inv_std = inverseSqrt(subgroupAdd(var_acc) * inv_dim + u.eps);
        if (tid < dim4)        { write_ln(base, tid,        r0, mean, inv_std); }
        if (tid + 32u < dim4)  { write_ln(base, tid + 32u,  r1, mean, inv_std); }
        if (tid + 64u < dim4)  { write_ln(base, tid + 64u,  r2, mean, inv_std); }
        if (tid + 96u < dim4)  { write_ln(base, tid + 96u,  r3, mean, inv_std); }
        if (tid + 128u < dim4) { write_ln(base, tid + 128u, r4, mean, inv_std); }
        if (tid + 160u < dim4) { write_ln(base, tid + 160u, r5, mean, inv_std); }
        if (tid + 192u < dim4) { write_ln(base, tid + 192u, r6, mean, inv_std); }
        if (tid + 224u < dim4) { write_ln(base, tid + 224u, r7, mean, inv_std); }
    } else {
        var sum: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            let s = resid[base + i] + delta[base + i];
            resid[base + i] = s;
            sum += dot(s, ones);
            i += 32u;
        }
        let mean = subgroupAdd(sum) * inv_dim;
        let mv = vec4<f32>(mean);
        var var_acc: f32 = 0.0;
        i = tid;
        while (i < dim4) {
            let d = resid[base + i] - mv;
            var_acc += dot(d, d);
            i += 32u;
        }
        let inv_std = inverseSqrt(subgroupAdd(var_acc) * inv_dim + u.eps);
        i = tid;
        while (i < dim4) {
            write_ln(base, i, resid[base + i], mean, inv_std);
            i += 32u;
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` fused Gate+Up+Act GEMV for MLC `q4f32_1` (`k % 32 == 0`).
pub const FAST_GATE_UP_ACT_Q4F32_SG32_BODY: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> s_gate: array<f32>;
@group(0) @binding(4) var<storage, read> w_up: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> s_up: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

fn unpack_dot8(word: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let q0 = vec4<f32>(
        f32(word & 15u), f32((word >> 4u) & 15u), f32((word >> 8u) & 15u), f32((word >> 12u) & 15u),
    ) - vec4<f32>(7.0);
    let q1 = vec4<f32>(
        f32((word >> 16u) & 15u), f32((word >> 20u) & 15u), f32((word >> 24u) & 15u), f32((word >> 28u) & 15u),
    ) - vec4<f32>(7.0);
    return dot(x0, q0) + dot(x1, q1);
}

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) { return g / (1.0 + exp(-g)); }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let job = wg.y * u.grid_x + wg.x;
    let row = job * 4u + warp;

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    if (row < u.n) {
        let n_qgroups = u.k >> 5u;
        let w_base = row * n_qgroups;
        var g = tid;
        while (g < n_qgroups) {
            let xb = g << 3u;
            let x0 = x[xb];      let x1 = x[xb + 1u];
            let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u];
            let x6 = x[xb + 6u]; let x7 = x[xb + 7u];

            let wg4 = w_gate[w_base + g];
            let sg = s_gate[w_base + g];
            var gd = unpack_dot8(wg4.x, x0, x1) + unpack_dot8(wg4.y, x2, x3)
                   + unpack_dot8(wg4.z, x4, x5) + unpack_dot8(wg4.w, x6, x7);
            acc_g = fma(gd, sg, acc_g);

            let wu4 = w_up[w_base + g];
            let su = s_up[w_base + g];
            var ud = unpack_dot8(wu4.x, x0, x1) + unpack_dot8(wu4.y, x2, x3)
                   + unpack_dot8(wu4.z, x4, x5) + unpack_dot8(wu4.w, x6, x7);
            acc_u = fma(ud, su, acc_u);
            g += 32u;
        }
    }
    let gv = subgroupAdd(acc_g);
    let uv = subgroupAdd(acc_u);
    if (tid == 0u && row < u.n) {
        out[row] = apply_act(gv) * uv;
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` `vec4<f32>` fused QK-Norm + RoPE + KV-cache scatter!
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps = 4 heads/WG, ZERO barriers, ZERO shared memory!
/// Supports `head_dim <= 256` (`head_dim % 4 == 0`), `rotary_dim == 0` or `rotary_dim in {8, 16, 32, 64, 128, 256}`.
/// Replaces 12 workgroup barriers with 1 `subgroupAdd` + 1 `subgroupShuffleXor`!
pub const FAST_QK_NORM_ROPE_KV_SG32_BODY: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    eps: f32,
    attn_scaling: f32,
    norm_mode: u32, // 0 = standard (w), 1 = zero-centered (1 + w), 2 = weightless (1.0)
    flags: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_in: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> q_norm_w: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> k_norm_w: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> inv_freq: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> k_cache: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> v_cache: array<vec4<f32>>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let wg_id = wg.y * u.grid_x + wg.x;
    let job = wg_id * 4u + warp;

    let q_jobs = select(u.batch * u.seq_len * u.n_heads, 0u, (u.flags & 64u) != 0u);
    let kv_jobs = select(u.batch * u.seq_len * u.n_kv_heads, 0u, (u.flags & 16u) != 0u);
    let is_active = job < q_jobs + kv_jobs;
    let is_q = job < q_jobs;

    let hd4 = u.head_dim >> 2u;
    let half_rot4 = u.rotary_dim >> 3u;
    let has_c0 = lane < hd4;
    let has_c1 = (lane + 32u) < hd4;
    let has_rope = (u.flags & 4u) != 0u;
    let do_q_norm = (u.flags & 1u) != 0u;
    let do_k_norm = (u.flags & 2u) != 0u;
    let do_v_norm = (u.flags & 8u) != 0u;
    let k_eq_v = (u.flags & 32u) != 0u;

    // 1. Load Q or K head into registers (v0 = dims 0..127, v1 = dims 128..255)
    var v0 = vec4<f32>(0.0);
    var v1 = vec4<f32>(0.0);
    var pos_f: f32 = 0.0;
    var dst_base: u32 = 0u;
    var src_base: u32 = 0u;

    if (is_active) {
        if (is_q) {
            let bt = job / u.n_heads;
            let t = bt % u.seq_len;
            pos_f = f32(u.pos_offset + t);
            dst_base = job * hd4;
            if (has_c0) { v0 = q[dst_base + lane]; }
            if (has_c1) { v1 = q[dst_base + lane + 32u]; }
        } else {
            let kv_job = job - q_jobs;
            let kv_h = kv_job % u.n_kv_heads;
            let bt = kv_job / u.n_kv_heads;
            let t = bt % u.seq_len;
            let b = bt / u.seq_len;
            pos_f = f32(u.pos_offset + t);
            src_base = kv_job * hd4;
            dst_base = ((b * u.n_kv_heads + kv_h) * u.max_seq + (u.pos_offset + t)) * hd4;
            if (has_c0) { v0 = k_in[src_base + lane]; }
            if (has_c1) { v1 = k_in[src_base + lane + 32u]; }
            if ((u.flags & 128u) != 0u) {
                v0 = v0 / (vec4<f32>(1.0) + exp(-v0));
                v1 = v1 / (vec4<f32>(1.0) + exp(-v1));
            }
        }
    }

    // 2. Optional Q-norm / K-norm via 1 workgroup-uniform subgroupAdd (ZERO barriers!)
    let sq_sum = subgroupAdd(dot(v0, v0) + dot(v1, v1));
    if (is_active) {
        if (is_q && do_q_norm) {
            let inv_rms = inverseSqrt(sq_sum / f32(u.head_dim) + u.eps);
            if (has_c0) {
                var w0 = vec4<f32>(1.0);
                if (u.norm_mode == 0u) { w0 = q_norm_w[lane]; }
                else if (u.norm_mode == 1u) { w0 = vec4<f32>(1.0) + q_norm_w[lane]; }
                v0 = v0 * inv_rms * w0;
            }
            if (has_c1) {
                var w1 = vec4<f32>(1.0);
                if (u.norm_mode == 0u) { w1 = q_norm_w[lane + 32u]; }
                else if (u.norm_mode == 1u) { w1 = vec4<f32>(1.0) + q_norm_w[lane + 32u]; }
                v1 = v1 * inv_rms * w1;
            }
        } else if (!is_q && do_k_norm) {
            let inv_rms = inverseSqrt(sq_sum / f32(u.head_dim) + u.eps);
            if (has_c0) {
                var w0 = vec4<f32>(1.0);
                if (u.norm_mode == 0u) { w0 = k_norm_w[lane]; }
                else if (u.norm_mode == 1u) { w0 = vec4<f32>(1.0) + k_norm_w[lane]; }
                v0 = v0 * inv_rms * w0;
            }
            if (has_c1) {
                var w1 = vec4<f32>(1.0);
                if (u.norm_mode == 0u) { w1 = k_norm_w[lane + 32u]; }
                else if (u.norm_mode == 1u) { w1 = vec4<f32>(1.0) + k_norm_w[lane + 32u]; }
                v1 = v1 * inv_rms * w1;
            }
        }
    }

    // 3. Optional RoPE via 1 workgroup-uniform subgroupShuffleXor (or direct lane pairing for rot=256)
    if (has_rope) {
        if (half_rot4 == 32u) {
            // rotary_dim == 256: x0 = v0, x1 = v1 already live in the same lane!
            if (is_active) {
                let angle = pos_f * inv_freq[lane];
                let c = cos(angle) * u.attn_scaling;
                let s = sin(angle) * u.attn_scaling;
                let n0 = v0 * c - v1 * s;
                let n1 = v1 * c + v0 * s;
                v0 = n0;
                v1 = n1;
            }
        } else if (half_rot4 > 0u) {
            // half_rot4 in {1, 2, 4, 8, 16}: swap partner lanes inside the same 32-lane warp!
            let partner = subgroupShuffleXor(v0, half_rot4);
            if (is_active && lane < (half_rot4 << 1u)) {
                let is_hi = lane >= half_rot4;
                let f_idx = select(lane, lane - half_rot4, is_hi);
                let angle = pos_f * inv_freq[f_idx];
                let c = cos(angle) * u.attn_scaling;
                let s = sin(angle) * u.attn_scaling;
                if (is_hi) {
                    v0 = v0 * c + partner * s;
                } else {
                    v0 = v0 * c - partner * s;
                }
            }
        }
    }

    // 4. Coalesced vec4 store of Q or K
    if (is_active) {
        if (is_q) {
            if (has_c0) { q[dst_base + lane] = v0; }
            if (has_c1) { q[dst_base + lane + 32u] = v1; }
        } else {
            if (has_c0) { k_cache[dst_base + lane] = v0; }
            if (has_c1) { k_cache[dst_base + lane + 32u] = v1; }
        }
    }

    // 5. V scatter (with optional weightless v_norm via 1 workgroup-uniform subgroupAdd)
    var vv0 = vec4<f32>(0.0);
    var vv1 = vec4<f32>(0.0);
    if (is_active && !is_q) {
        if (k_eq_v) {
            if (has_c0) { vv0 = k_in[src_base + lane]; }
            if (has_c1) { vv1 = k_in[src_base + lane + 32u]; }
        } else {
            if (has_c0) { vv0 = v_in[src_base + lane]; }
            if (has_c1) { vv1 = v_in[src_base + lane + 32u]; }
        }
    }
    if (do_v_norm) {
        let v_sq = subgroupAdd(dot(vv0, vv0) + dot(vv1, vv1));
        if (is_active && !is_q) {
            let inv_v = inverseSqrt(v_sq / f32(u.head_dim) + u.eps);
            vv0 *= inv_v;
            vv1 *= inv_v;
        }
    }
    if (is_active && !is_q) {
        if (has_c0) { v_cache[dst_base + lane] = vv0; }
        if (has_c1) { v_cache[dst_base + lane + 32u] = vv1; }
    }
}
"#;

/// Single-Pass Subgroup-32 FlashDecoding (`@workgroup_size(256, 1, 1)` = 8 warps of 32 lanes).
/// Eliminates ALL `split_o` / `split_ml` global writes and the entire `fast-flash-decode-combine`
/// dispatch (1 dispatch per layer instead of 2!), with fused `sigmoid(gate)`, 2-token unrolled
/// K/V prefetch, AND 16-lane sub-warp packing for `head_dim <= 64` (100% lane utilization on GPT-2)!
pub const FAST_FLASH_DECODE_SINGLE_SG32_BODY: &str = r#"
struct Uniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    gate_mode: u32, // 0 = none, 1 = elemwise [n_heads * head_dim], 2 = per-head scalar [n_heads]
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_m: array<f32, 16>;
var<workgroup> smem_l: array<f32, 16>;
var<workgroup> smem_o: array<vec4<f32>, 512>; // 8 KiB: 16x16 (hd<=64) OR 8x64 (hd<=256)

fn sub16_add(v: f32) -> f32 {
    var x = v;
    x += subgroupShuffleXor(x, 8u);
    x += subgroupShuffleXor(x, 4u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 1u);
    return x;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    if (h >= u.n_heads) { return; }

    let hd4 = u.head_dim >> 2u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let kv_hi = min(u.total_kv, u.pos_offset + 1u);
    var kv_lo: u32 = 0u;
    if (u.sliding_window > 0u && u.pos_offset >= u.sliding_window) {
        kv_lo = u.pos_offset - u.sliding_window + 1u;
    }
    let active_len = select(0u, kv_hi - kv_lo, kv_hi > kv_lo);
    let q_base = h * hd4;
    let kv_head_base = kv_h * u.max_seq * hd4;

    if (hd4 <= 16u) {
        // 16 sub-warps of 16 lanes: 100% lane utilization on head_dim <= 64 (GPT-2)!
        let sw = lid.x >> 4u;
        let sl = lid.x & 15u;
        let has_c = sl < hd4;
        let q0 = select(vec4<f32>(0.0), q[q_base + sl], has_c);
        var o0 = vec4<f32>(0.0);
        var m_w: f32 = -3.402823466e+38;
        var l_w: f32 = 0.0;

        let n_iters = (active_len + 15u) >> 4u;
        var it = 0u;
        while (it + 1u < n_iters) {
            let t0 = kv_lo + it * 16u + sw;
            let t1 = t0 + 16u;
            let v0_ok = t0 < kv_hi;
            let v1_ok = t1 < kv_hi;
            var p0: f32 = 0.0;
            var p1: f32 = 0.0;
            if (v0_ok && has_c) { p0 = dot(q0, k_cache[kv_head_base + t0 * hd4 + sl]); }
            if (v1_ok && has_c) { p1 = dot(q0, k_cache[kv_head_base + t1 * hd4 + sl]); }
            let d0 = sub16_add(p0);
            let d1 = sub16_add(p1);
            var s0: f32 = -3.402823466e+38;
            if (v0_ok) {
                s0 = d0 * u.scale;
                if (u.softcap > 0.0) { s0 = tanh(s0 / u.softcap) * u.softcap; }
            }
            var s1: f32 = -3.402823466e+38;
            if (v1_ok) {
                s1 = d1 * u.scale;
                if (u.softcap > 0.0) { s1 = tanh(s1 / u.softcap) * u.softcap; }
            }
            if (v0_ok || v1_ok) {
                let m_new = max(m_w, max(s0, s1));
                let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
                let e0 = select(0.0, exp(s0 - m_new), v0_ok);
                let e1 = select(0.0, exp(s1 - m_new), v1_ok);
                o0 *= alpha;
                if (v0_ok && has_c) { o0 = fma(vec4<f32>(e0), v_cache[kv_head_base + t0 * hd4 + sl], o0); }
                if (v1_ok && has_c) { o0 = fma(vec4<f32>(e1), v_cache[kv_head_base + t1 * hd4 + sl], o0); }
                l_w = l_w * alpha + e0 + e1;
                m_w = m_new;
            }
            it += 2u;
        }
        if (it < n_iters) {
            let t = kv_lo + it * 16u + sw;
            let valid = t < kv_hi;
            var p_dot: f32 = 0.0;
            if (valid && has_c) { p_dot = dot(q0, k_cache[kv_head_base + t * hd4 + sl]); }
            let d = sub16_add(p_dot);
            if (valid) {
                var sc = d * u.scale;
                if (u.softcap > 0.0) { sc = tanh(sc / u.softcap) * u.softcap; }
                let m_new = max(m_w, sc);
                let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
                let e = exp(sc - m_new);
                o0 *= alpha;
                if (has_c) { o0 = fma(vec4<f32>(e), v_cache[kv_head_base + t * hd4 + sl], o0); }
                l_w = l_w * alpha + e;
                m_w = m_new;
            }
        }

        if (sl == 0u) {
            smem_m[sw] = m_w;
            smem_l[sw] = l_w;
        }
        if (has_c) { smem_o[sw * 16u + sl] = o0; }
        workgroupBarrier();

        if (sw == 0u && has_c) {
            var m_all: f32 = -3.402823466e+38;
            for (var j = 0u; j < 16u; j++) {
                if (smem_l[j] > 0.0) { m_all = max(m_all, smem_m[j]); }
            }
            var l_all: f32 = 0.0;
            var out0 = vec4<f32>(0.0);
            for (var j = 0u; j < 16u; j++) {
                let lj = smem_l[j];
                if (lj > 0.0) {
                    let sc = exp(smem_m[j] - m_all);
                    l_all += lj * sc;
                    out0 = fma(vec4<f32>(sc), smem_o[j * 16u + sl], out0);
                }
            }
            out0 *= select(0.0, 1.0 / l_all, l_all > 0.0);
            if (u.gate_mode == 1u) {
                let gb = (q_base + sl) << 2u;
                let gv = vec4<f32>(gate[gb], gate[gb + 1u], gate[gb + 2u], gate[gb + 3u]);
                out0 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gv));
            } else if (u.gate_mode == 2u) {
                out0 *= 1.0 / (1.0 + exp(-gate[h]));
            }
            z_out[q_base + sl] = out0;
        }
        return;
    }

    // 8 warps of 32 lanes for 64 < head_dim <= 256 (Qwen3 hd=128, Qwen3.5/Gemma3 hd=256)
    let w = lid.x >> 5u;
    let lane = lid.x & 31u;
    let has_c0 = lane < hd4;
    let has_c1 = (lane + 32u) < hd4;
    let q0 = select(vec4<f32>(0.0), q[q_base + lane], has_c0);
    let q1 = select(vec4<f32>(0.0), q[q_base + lane + 32u], has_c1);

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var m_w: f32 = -3.402823466e+38;
    var l_w: f32 = 0.0;

    let n_iters = (active_len + 7u) >> 3u;
    var it = 0u;
    while (it + 1u < n_iters) {
        let t0 = kv_lo + it * 8u + w;
        let t1 = t0 + 8u;
        let v0_ok = t0 < kv_hi;
        let v1_ok = t1 < kv_hi;

        var p0: f32 = 0.0;
        var p1: f32 = 0.0;
        if (v0_ok) {
            let kb0 = kv_head_base + t0 * hd4;
            if (has_c0) { p0 += dot(q0, k_cache[kb0 + lane]); }
            if (has_c1) { p0 += dot(q1, k_cache[kb0 + lane + 32u]); }
        }
        if (v1_ok) {
            let kb1 = kv_head_base + t1 * hd4;
            if (has_c0) { p1 += dot(q0, k_cache[kb1 + lane]); }
            if (has_c1) { p1 += dot(q1, k_cache[kb1 + lane + 32u]); }
        }
        let d0 = subgroupAdd(p0);
        let d1 = subgroupAdd(p1);

        var s0: f32 = -3.402823466e+38;
        if (v0_ok) {
            s0 = d0 * u.scale;
            if (u.softcap > 0.0) { s0 = tanh(s0 / u.softcap) * u.softcap; }
        }
        var s1: f32 = -3.402823466e+38;
        if (v1_ok) {
            s1 = d1 * u.scale;
            if (u.softcap > 0.0) { s1 = tanh(s1 / u.softcap) * u.softcap; }
        }
        if (v0_ok || v1_ok) {
            let m_new = max(m_w, max(s0, s1));
            let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
            let e0 = select(0.0, exp(s0 - m_new), v0_ok);
            let e1 = select(0.0, exp(s1 - m_new), v1_ok);
            o0 *= alpha;
            o1 *= alpha;
            let vb0 = kv_head_base + t0 * hd4;
            let vb1 = kv_head_base + t1 * hd4;
            if (v0_ok) {
                if (has_c0) { o0 = fma(vec4<f32>(e0), v_cache[vb0 + lane], o0); }
                if (has_c1) { o1 = fma(vec4<f32>(e0), v_cache[vb0 + lane + 32u], o1); }
            }
            if (v1_ok) {
                if (has_c0) { o0 = fma(vec4<f32>(e1), v_cache[vb1 + lane], o0); }
                if (has_c1) { o1 = fma(vec4<f32>(e1), v_cache[vb1 + lane + 32u], o1); }
            }
            l_w = l_w * alpha + e0 + e1;
            m_w = m_new;
        }
        it += 2u;
    }
    if (it < n_iters) {
        let t = kv_lo + it * 8u + w;
        let valid = t < kv_hi;
        var p_dot: f32 = 0.0;
        if (valid) {
            let kb = kv_head_base + t * hd4;
            if (has_c0) { p_dot += dot(q0, k_cache[kb + lane]); }
            if (has_c1) { p_dot += dot(q1, k_cache[kb + lane + 32u]); }
        }
        let dot_sum = subgroupAdd(p_dot);
        if (valid) {
            var score = dot_sum * u.scale;
            if (u.softcap > 0.0) { score = tanh(score / u.softcap) * u.softcap; }
            let m_new = max(m_w, score);
            let alpha = select(0.0, exp(m_w - m_new), l_w > 0.0);
            let p_val = exp(score - m_new);
            o0 *= alpha;
            o1 *= alpha;
            let vb = kv_head_base + t * hd4;
            if (has_c0) { o0 = fma(vec4<f32>(p_val), v_cache[vb + lane], o0); }
            if (has_c1) { o1 = fma(vec4<f32>(p_val), v_cache[vb + lane + 32u], o1); }
            l_w = l_w * alpha + p_val;
            m_w = m_new;
        }
    }

    if (lane == 0u) {
        smem_m[w] = m_w;
        smem_l[w] = l_w;
    }
    if (has_c0) { smem_o[w * 64u + lane] = o0; }
    if (has_c1) { smem_o[w * 64u + lane + 32u] = o1; }
    workgroupBarrier();

    if (w == 0u) {
        var m_all: f32 = -3.402823466e+38;
        for (var j = 0u; j < 8u; j++) {
            if (smem_l[j] > 0.0) { m_all = max(m_all, smem_m[j]); }
        }
        var l_all: f32 = 0.0;
        var out0 = vec4<f32>(0.0);
        var out1 = vec4<f32>(0.0);
        for (var j = 0u; j < 8u; j++) {
            let lj = smem_l[j];
            if (lj > 0.0) {
                let sc = exp(smem_m[j] - m_all);
                l_all += lj * sc;
                if (has_c0) { out0 = fma(vec4<f32>(sc), smem_o[j * 64u + lane], out0); }
                if (has_c1) { out1 = fma(vec4<f32>(sc), smem_o[j * 64u + lane + 32u], out1); }
            }
        }
        let inv_l = select(0.0, 1.0 / l_all, l_all > 0.0);
        out0 *= inv_l;
        out1 *= inv_l;
        if (u.gate_mode == 1u) {
            if (has_c0) {
                let gb = (q_base + lane) << 2u;
                let gv = vec4<f32>(gate[gb], gate[gb + 1u], gate[gb + 2u], gate[gb + 3u]);
                out0 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gv));
            }
            if (has_c1) {
                let gb = (q_base + lane + 32u) << 2u;
                let gv = vec4<f32>(gate[gb], gate[gb + 1u], gate[gb + 2u], gate[gb + 3u]);
                out1 *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gv));
            }
        } else if (u.gate_mode == 2u) {
            let g_sc = 1.0 / (1.0 + exp(-gate[h]));
            out0 *= g_sc;
            out1 *= g_sc;
        }
        if (has_c0) { z_out[q_base + lane] = out0; }
        if (has_c1) { z_out[q_base + lane + 32u] = out1; }
    }
}
"#;

/// Zero-barrier hardware `shader-f16` + exact 32-lane `subgroups` fused DeltaNet `in_proj_a` +
/// `in_proj_b` + `beta_decay` (`M == 1`, `k % 4 == 0`). 4 warps = 4 `hv` heads/WG, ZERO barriers!
pub const FAST_DELTANET_AB_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_a: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_b: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> a_log: array<f32>;
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> beta_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> decay_out: array<f32>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let hv = wg.x * 4u + warp;

    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    if (hv < u.n_v_heads) {
        let k_v4 = u.k >> 2u;
        let w_base = hv * k_v4;
        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = x[q];
            let x1 = x[q + 32u];
            acc_a += dot(x0, vec4<f32>(w_a[w_base + q])) + dot(x1, vec4<f32>(w_a[w_base + q + 32u]));
            acc_b += dot(x0, vec4<f32>(w_b[w_base + q])) + dot(x1, vec4<f32>(w_b[w_base + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = x[q];
            acc_a += dot(x0, vec4<f32>(w_a[w_base + q]));
            acc_b += dot(x0, vec4<f32>(w_b[w_base + q]));
        }
    }
    let a_raw = subgroupAdd(acc_a);
    let b_raw = subgroupAdd(acc_b);
    if (tid == 0u && hv < u.n_v_heads) {
        beta_out[hv] = u.beta_scale / (1.0 + exp(-b_raw));
        let x_sp = a_raw + dt_bias[hv];
        let sp = select(log(1.0 + exp(x_sp)), x_sp, x_sp > 20.0);
        decay_out[hv] = -exp(a_log[hv]) * sp;
    }
}
"#;

/// Subgroup-32 Stage 1 parallel argmax (1 barrier instead of 8!).
pub const FAST_ARGMAX_STAGE1_SG32_BODY: &str = r#"
struct Uniforms {
    vocab_size: u32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> blk_val: array<f32>;
@group(0) @binding(3) var<storage, read_write> blk_idx: array<u32>;

var<workgroup> smem_val: array<f32, 8>;
var<workgroup> smem_idx: array<u32, 8>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let blk = wg.x;
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let stride = 64u * 256u;

    var v_max: f32 = -3.402823466e+38;
    var i_max: u32 = 0xffffffffu;
    var i = blk * 256u + tid;
    while (i < u.vocab_size) {
        var v = logits[i];
        if (v == v) {
            if (u.softcap > 0.0) {
                v = tanh(clamp(v / u.softcap, -20.0, 20.0)) * u.softcap;
            }
            if (v > v_max || (v == v_max && i < i_max)) {
                v_max = v;
                i_max = i;
            }
        }
        i += stride;
    }

    let sg_max = subgroupMax(v_max);
    let cand_idx = select(0xffffffffu, i_max, v_max == sg_max);
    let sg_idx = subgroupMin(cand_idx);
    if (lane == 0u) {
        smem_val[warp] = sg_max;
        smem_idx[warp] = sg_idx;
    }
    workgroupBarrier();

    if (tid == 0u) {
        var best_v: f32 = -3.402823466e+38;
        var best_i: u32 = 0xffffffffu;
        for (var w = 0u; w < 8u; w++) {
            let vw = smem_val[w];
            let iw = smem_idx[w];
            if (vw > best_v || (vw == best_v && iw < best_i)) {
                best_v = vw;
                best_i = iw;
            }
        }
        blk_val[blk] = best_v;
        blk_idx[blk] = best_i;
    }
}
"#;

pub fn fast_gate_up_act_q4f32_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_GATE_UP_ACT_Q4F32_SG64_BODY))
}

pub fn fast_flash_prefill_hd64_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_PREFILL_HD64_SG32_BODY))
}

pub fn fast_flash_prefill_hd128_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_PREFILL_HD128_SG32_BODY))
}

pub fn fast_flash_prefill_hd256_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(FAST_FLASH_PREFILL_HD256_SG32_BODY))
}

/// Register-Blocked Zero-`subgroupAdd` FlashAttention-2 prefill for `head_dim <= 64` (`head_dim % 4 == 0`).
///
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps × 4 Q rows = `BQ = 16`, `BKV = 16`,
/// `12.0 KiB` XOR-swizzled shared memory (`smem_q`, `smem_k`, `smem_v`, ZERO `smem_s`, 2 barriers/tile).
/// 4 warps/WG + only 2 `vec4<f32>` output accumulators/thread yields full SIMD occupancy on Apple & mobile GPUs.
pub const FAST_FLASH_PREFILL_HD64_SG32_BODY: &str = r#"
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
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32,
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_q: array<vec4<f32>, 256>; // 4.0 KiB
var<workgroup> smem_k: array<vec4<f32>, 256>; // 4.0 KiB
var<workgroup> smem_v: array<vec4<f32>, 256>; // 4.0 KiB (total 12.0 KiB)

fn sub8_max(v: f32) -> f32 {
    var x = max(v, subgroupShuffleXor(v, 4u));
    x = max(x, subgroupShuffleXor(x, 2u));
    x = max(x, subgroupShuffleXor(x, 1u));
    return x;
}

fn sub8_add(v: f32) -> f32 {
    var x = v + subgroupShuffleXor(v, 4u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 1u);
    return x;
}

fn write_col_gated(
    b: u32,
    h: u32,
    q_row: u32,
    hd4: u32,
    d4: u32,
    o_in: vec4<f32>,
    inv_l: f32,
) {
    if (d4 >= hd4) { return; }
    var o = o_in * inv_l;
    let z_v4_base = ((b * u.seq_q + q_row) * u.n_heads + h) * hd4;
    if (u.gate_mode == 1u) {
        let gd = (z_v4_base + d4) << 2u;
        let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
        o *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g));
    } else if (u.gate_mode == 2u) {
        o *= 1.0 / (1.0 + exp(-gate[(b * u.seq_q + q_row) * u.n_heads + h]));
    }
    z_out[z_v4_base + d4] = o;
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_heads * u.q_blocks;
    if (job >= total_jobs) { return; }

    let qb = job % u.q_blocks;
    let rem = job / u.q_blocks;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let qr = lane >> 3u;
    let kc = lane & 7u;
    let r_loc = warp * 4u + qr;
    let hd4 = u.head_dim >> 2u;
    let use_swz = hd4 == 16u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_row_base = qb * 16u;
    let q_row = q_row_base + r_loc;
    let q_valid = q_row < u.seq_q;
    let q_pos = u.pos_offset + q_row;

    let tile_v4 = 16u * hd4;
    var idx = tid;
    while (idx < tile_v4) {
        let r = idx / hd4;
        let c = idx - r * hd4;
        let gr = q_row_base + r;
        let dst = r * hd4 + select(c, c ^ (r & 7u), use_swz);
        if (gr < u.seq_q) {
            smem_q[dst] = q[((b * u.seq_q + gr) * u.n_heads + h) * hd4 + c];
        } else {
            smem_q[dst] = vec4<f32>(0.0);
        }
        idx += 128u;
    }
    workgroupBarrier();

    let max_q_row = min(q_row_base + 15u, u.seq_q - 1u);
    let max_kv_end = min(u.total_kv, u.pos_offset + max_q_row + 1u);
    var min_kv_start: u32 = 0u;
    if (u.sliding_window > 0u) {
        let min_q_pos = u.pos_offset + q_row_base;
        if (min_q_pos >= u.sliding_window) {
            min_kv_start = min_q_pos - u.sliding_window + 1u;
        }
    }
    let kv_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * hd4;

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var m_cur: f32 = -3.402823466e+38;
    var l_cur: f32 = 0.0;

    let q_off = r_loc * hd4;
    let q_xor = select(0u, r_loc & 7u, use_swz);
    let k0_off = kc * hd4;
    let k1_off = (kc + 8u) * hd4;
    let k_xor = select(0u, kc, use_swz);
    let d0 = kc;
    let d1 = kc + 8u;
    let has_d0 = d0 < hd4;
    let has_d1 = d1 < hd4;
    let row_base = qr << 3u;

    var kv_start = min_kv_start;
    while (kv_start < max_kv_end) {
        idx = tid;
        while (idx < tile_v4) {
            let r = idx / hd4;
            let c = idx - r * hd4;
            let tk = kv_start + r;
            let dst = r * hd4 + select(c, c ^ (r & 7u), use_swz);
            if (tk < max_kv_end) {
                let off = kv_head_base + tk * hd4 + c;
                smem_k[dst] = k_cache[off];
                smem_v[dst] = v_cache[off];
            } else {
                smem_k[dst] = vec4<f32>(0.0);
                smem_v[dst] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        var dot0: f32 = 0.0;
        var dot1: f32 = 0.0;
        if (use_swz) {
            for (var d4 = 0u; d4 < 16u; d4 += 2u) {
                let qva = smem_q[q_off + (d4 ^ q_xor)];
                let kca = d4 ^ k_xor;
                dot0 += dot(qva, smem_k[k0_off + kca]);
                dot1 += dot(qva, smem_k[k1_off + kca]);
                let d4b = d4 + 1u;
                let qvb = smem_q[q_off + (d4b ^ q_xor)];
                let kcb = d4b ^ k_xor;
                dot0 += dot(qvb, smem_k[k0_off + kcb]);
                dot1 += dot(qvb, smem_k[k1_off + kcb]);
            }
        } else {
            for (var d4 = 0u; d4 < hd4; d4++) {
                let qv = smem_q[q_off + d4];
                dot0 += dot(qv, smem_k[k0_off + d4]);
                dot1 += dot(qv, smem_k[k1_off + d4]);
            }
        }

        let tk0 = kv_start + kc;
        let tk1 = tk0 + 8u;
        let mw0 = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk0 <= q_pos - u.sliding_window);
        let mw1 = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk1 <= q_pos - u.sliding_window);

        var s0: f32 = -3.402823466e+38;
        if (q_valid && tk0 < max_kv_end && tk0 <= q_pos && !mw0) {
            s0 = dot0 * u.scale;
            if (u.softcap > 0.0) { s0 = tanh(s0 / u.softcap) * u.softcap; }
        }
        var s1: f32 = -3.402823466e+38;
        if (q_valid && tk1 < max_kv_end && tk1 <= q_pos && !mw1) {
            s1 = dot1 * u.scale;
            if (u.softcap > 0.0) { s1 = tanh(s1 / u.softcap) * u.softcap; }
        }

        let row_max = sub8_max(max(s0, s1));
        var p0: f32 = 0.0;
        var p1: f32 = 0.0;
        if (row_max > -1.0e30) {
            let m_new = max(m_cur, row_max);
            let alpha = select(0.0, exp(m_cur - m_new), l_cur > 0.0);
            o0 *= alpha;
            o1 *= alpha;
            l_cur *= alpha;
            if (s0 > -1.0e30) { p0 = exp(s0 - m_new); }
            if (s1 > -1.0e30) { p1 = exp(s1 - m_new); }
            m_cur = m_new;
        }
        l_cur += sub8_add(p0 + p1);

        if (use_swz) {
            for (var j = 0u; j < 8u; j++) {
                let lj = row_base + j;
                let pa = subgroupShuffle(p0, lj);
                let pb = subgroupShuffle(p1, lj);
                let va_off = j * 16u;
                let vb_off = (j + 8u) * 16u;
                let c0 = d0 ^ j;
                let c1 = d1 ^ j;
                o0 = fma(vec4<f32>(pb), smem_v[vb_off + c0], fma(vec4<f32>(pa), smem_v[va_off + c0], o0));
                o1 = fma(vec4<f32>(pb), smem_v[vb_off + c1], fma(vec4<f32>(pa), smem_v[va_off + c1], o1));
            }
        } else {
            for (var j = 0u; j < 8u; j++) {
                let lj = row_base + j;
                let pa = subgroupShuffle(p0, lj);
                let pb = subgroupShuffle(p1, lj);
                let va_off = j * hd4;
                let vb_off = (j + 8u) * hd4;
                if (has_d0) { o0 = fma(vec4<f32>(pb), smem_v[vb_off + d0], fma(vec4<f32>(pa), smem_v[va_off + d0], o0)); }
                if (has_d1) { o1 = fma(vec4<f32>(pb), smem_v[vb_off + d1], fma(vec4<f32>(pa), smem_v[va_off + d1], o1)); }
            }
        }
        workgroupBarrier();
        kv_start += 16u;
    }

    if (q_valid) {
        let inv_l = select(0.0, 1.0 / l_cur, l_cur > 0.0);
        write_col_gated(b, h, q_row, hd4, d0, o0, inv_l);
        write_col_gated(b, h, q_row, hd4, d1, o1, inv_l);
    }
}
"#;

/// Register-Blocked Zero-`subgroupAdd` FlashAttention-2 prefill for `64 < head_dim <= 128` (`head_dim % 4 == 0`).
///
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps × 4 Q rows = `BQ = 16`, `BKV = 16`,
/// `16.0 KiB` XOR-swizzled shared memory (`smem_q` 8 KiB + reused `smem_kv` 8 KiB, ZERO `smem_s`).
/// 4 warps/WG + only 4 `vec4<f32>` accumulators/thread yields high SIMD occupancy without register spills.
pub const FAST_FLASH_PREFILL_HD128_SG32_BODY: &str = r#"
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
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32,
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_q: array<vec4<f32>, 512>;  // 8.0 KiB
var<workgroup> smem_kv: array<vec4<f32>, 512>; // 8.0 KiB (total 16.0 KiB)

fn sub8_max(v: f32) -> f32 {
    var x = max(v, subgroupShuffleXor(v, 4u));
    x = max(x, subgroupShuffleXor(x, 2u));
    x = max(x, subgroupShuffleXor(x, 1u));
    return x;
}

fn sub8_add(v: f32) -> f32 {
    var x = v + subgroupShuffleXor(v, 4u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 1u);
    return x;
}

fn write_col_gated(
    b: u32,
    h: u32,
    q_row: u32,
    hd4: u32,
    d4: u32,
    o_in: vec4<f32>,
    inv_l: f32,
) {
    if (d4 >= hd4) { return; }
    var o = o_in * inv_l;
    let z_v4_base = ((b * u.seq_q + q_row) * u.n_heads + h) * hd4;
    if (u.gate_mode == 1u) {
        let gd = (z_v4_base + d4) << 2u;
        let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
        o *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g));
    } else if (u.gate_mode == 2u) {
        o *= 1.0 / (1.0 + exp(-gate[(b * u.seq_q + q_row) * u.n_heads + h]));
    }
    z_out[z_v4_base + d4] = o;
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_heads * u.q_blocks;
    if (job >= total_jobs) { return; }

    let qb = job % u.q_blocks;
    let rem = job / u.q_blocks;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let qr = lane >> 3u;
    let kc = lane & 7u;
    let r_loc = warp * 4u + qr;
    let hd4 = u.head_dim >> 2u;
    let use_swz = hd4 == 32u;
    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_row_base = qb * 16u;
    let q_row = q_row_base + r_loc;
    let q_valid = q_row < u.seq_q;
    let q_pos = u.pos_offset + q_row;

    let tile_v4 = 16u * hd4;
    var idx = tid;
    while (idx < tile_v4) {
        let r = idx / hd4;
        let c = idx - r * hd4;
        let gr = q_row_base + r;
        let dst = r * hd4 + select(c, c ^ (r & 7u), use_swz);
        if (gr < u.seq_q) {
            smem_q[dst] = q[((b * u.seq_q + gr) * u.n_heads + h) * hd4 + c];
        } else {
            smem_q[dst] = vec4<f32>(0.0);
        }
        idx += 128u;
    }
    workgroupBarrier();

    let max_q_row = min(q_row_base + 15u, u.seq_q - 1u);
    let max_kv_end = min(u.total_kv, u.pos_offset + max_q_row + 1u);
    var min_kv_start: u32 = 0u;
    if (u.sliding_window > 0u) {
        let min_q_pos = u.pos_offset + q_row_base;
        if (min_q_pos >= u.sliding_window) {
            min_kv_start = min_q_pos - u.sliding_window + 1u;
        }
    }
    let kv_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * hd4;

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var m_cur: f32 = -3.402823466e+38;
    var l_cur: f32 = 0.0;

    let q_off = r_loc * hd4;
    let q_xor = select(0u, r_loc & 7u, use_swz);
    let k0_off = kc * hd4;
    let k1_off = (kc + 8u) * hd4;
    let k_xor = select(0u, kc, use_swz);
    let d0 = kc;
    let d1 = kc + 8u;
    let d2 = kc + 16u;
    let d3 = kc + 24u;
    let has_d0 = d0 < hd4;
    let has_d1 = d1 < hd4;
    let has_d2 = d2 < hd4;
    let has_d3 = d3 < hd4;
    let row_base = qr << 3u;

    var kv_start = min_kv_start;
    while (kv_start < max_kv_end) {
        idx = tid;
        while (idx < tile_v4) {
            let r = idx / hd4;
            let c = idx - r * hd4;
            let tk = kv_start + r;
            let dst = r * hd4 + select(c, c ^ (r & 7u), use_swz);
            if (tk < max_kv_end) {
                smem_kv[dst] = k_cache[kv_head_base + tk * hd4 + c];
            } else {
                smem_kv[dst] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        var dot0: f32 = 0.0;
        var dot1: f32 = 0.0;
        if (use_swz) {
            for (var d4 = 0u; d4 < 32u; d4 += 2u) {
                let qva = smem_q[q_off + (d4 ^ q_xor)];
                let kca = d4 ^ k_xor;
                dot0 += dot(qva, smem_kv[k0_off + kca]);
                dot1 += dot(qva, smem_kv[k1_off + kca]);
                let d4b = d4 + 1u;
                let qvb = smem_q[q_off + (d4b ^ q_xor)];
                let kcb = d4b ^ k_xor;
                dot0 += dot(qvb, smem_kv[k0_off + kcb]);
                dot1 += dot(qvb, smem_kv[k1_off + kcb]);
            }
        } else {
            for (var d4 = 0u; d4 < hd4; d4++) {
                let qv = smem_q[q_off + d4];
                dot0 += dot(qv, smem_kv[k0_off + d4]);
                dot1 += dot(qv, smem_kv[k1_off + d4]);
            }
        }

        let tk0 = kv_start + kc;
        let tk1 = tk0 + 8u;
        let mw0 = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk0 <= q_pos - u.sliding_window);
        let mw1 = (u.sliding_window > 0u) && (q_pos >= u.sliding_window) && (tk1 <= q_pos - u.sliding_window);

        var s0: f32 = -3.402823466e+38;
        if (q_valid && tk0 < max_kv_end && tk0 <= q_pos && !mw0) {
            s0 = dot0 * u.scale;
            if (u.softcap > 0.0) { s0 = tanh(s0 / u.softcap) * u.softcap; }
        }
        var s1: f32 = -3.402823466e+38;
        if (q_valid && tk1 < max_kv_end && tk1 <= q_pos && !mw1) {
            s1 = dot1 * u.scale;
            if (u.softcap > 0.0) { s1 = tanh(s1 / u.softcap) * u.softcap; }
        }

        let row_max = sub8_max(max(s0, s1));
        var p0: f32 = 0.0;
        var p1: f32 = 0.0;
        if (row_max > -1.0e30) {
            let m_new = max(m_cur, row_max);
            let alpha = select(0.0, exp(m_cur - m_new), l_cur > 0.0);
            o0 *= alpha;
            o1 *= alpha;
            o2 *= alpha;
            o3 *= alpha;
            l_cur *= alpha;
            if (s0 > -1.0e30) { p0 = exp(s0 - m_new); }
            if (s1 > -1.0e30) { p1 = exp(s1 - m_new); }
            m_cur = m_new;
        }
        l_cur += sub8_add(p0 + p1);
        workgroupBarrier();

        idx = tid;
        while (idx < tile_v4) {
            let r = idx / hd4;
            let c = idx - r * hd4;
            let tk = kv_start + r;
            let dst = r * hd4 + select(c, c ^ (r & 7u), use_swz);
            if (tk < max_kv_end) {
                smem_kv[dst] = v_cache[kv_head_base + tk * hd4 + c];
            } else {
                smem_kv[dst] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        if (use_swz) {
            for (var j = 0u; j < 8u; j++) {
                let lj = row_base + j;
                let pa = subgroupShuffle(p0, lj);
                let pb = subgroupShuffle(p1, lj);
                let va_off = j * 32u;
                let vb_off = (j + 8u) * 32u;
                let c0 = d0 ^ j;
                let c1 = d1 ^ j;
                let c2 = d2 ^ j;
                let c3 = d3 ^ j;
                o0 = fma(vec4<f32>(pb), smem_kv[vb_off + c0], fma(vec4<f32>(pa), smem_kv[va_off + c0], o0));
                o1 = fma(vec4<f32>(pb), smem_kv[vb_off + c1], fma(vec4<f32>(pa), smem_kv[va_off + c1], o1));
                o2 = fma(vec4<f32>(pb), smem_kv[vb_off + c2], fma(vec4<f32>(pa), smem_kv[va_off + c2], o2));
                o3 = fma(vec4<f32>(pb), smem_kv[vb_off + c3], fma(vec4<f32>(pa), smem_kv[va_off + c3], o3));
            }
        } else {
            for (var j = 0u; j < 8u; j++) {
                let lj = row_base + j;
                let pa = subgroupShuffle(p0, lj);
                let pb = subgroupShuffle(p1, lj);
                let va_off = j * hd4;
                let vb_off = (j + 8u) * hd4;
                if (has_d0) { o0 = fma(vec4<f32>(pb), smem_kv[vb_off + d0], fma(vec4<f32>(pa), smem_kv[va_off + d0], o0)); }
                if (has_d1) { o1 = fma(vec4<f32>(pb), smem_kv[vb_off + d1], fma(vec4<f32>(pa), smem_kv[va_off + d1], o1)); }
                if (has_d2) { o2 = fma(vec4<f32>(pb), smem_kv[vb_off + d2], fma(vec4<f32>(pa), smem_kv[va_off + d2], o2)); }
                if (has_d3) { o3 = fma(vec4<f32>(pb), smem_kv[vb_off + d3], fma(vec4<f32>(pa), smem_kv[va_off + d3], o3)); }
            }
        }
        workgroupBarrier();
        kv_start += 16u;
    }

    if (q_valid) {
        let inv_l = select(0.0, 1.0 / l_cur, l_cur > 0.0);
        write_col_gated(b, h, q_row, hd4, d0, o0, inv_l);
        write_col_gated(b, h, q_row, hd4, d1, o1, inv_l);
        write_col_gated(b, h, q_row, hd4, d2, o2, inv_l);
        write_col_gated(b, h, q_row, hd4, d3, o3, inv_l);
    }
}
"#;

/// Register-resident Subgroup-32 FlashAttention-2 prefill for `128 < head_dim <= 256` (`head_dim % 4 == 0`).
///
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps × 2 Q rows = `BQ = 8` query rows/WG (2x less global
/// K/V traffic than `BQ = 4`!), `BKV = 6` in `12.0 KiB` shared memory (`<= 16 KiB`), 2 barriers/tile
/// instead of 5, and warp-uniform online softmax (3.60x faster on Qwen3.5!).
pub const FAST_FLASH_PREFILL_HD256_SG32_BODY: &str = r#"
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
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32,
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> gate: array<f32>;
@group(0) @binding(5) var<storage, read_write> z_out: array<vec4<f32>>;

var<workgroup> smem_k: array<vec4<f32>, 384>; // 6 * 64 * 16 = 6.0 KiB
var<workgroup> smem_v: array<vec4<f32>, 384>; // 6 * 64 * 16 = 6.0 KiB (total 12.0 KiB)

fn write_row256_gated(
    b: u32,
    h: u32,
    q_row: u32,
    hd4: u32,
    d0: u32,
    d1: u32,
    has_d0: bool,
    has_d1: bool,
    oa_in: vec4<f32>,
    ob_in: vec4<f32>,
    l_in: f32,
) {
    if (q_row >= u.seq_q) { return; }
    let inv_l = select(0.0, 1.0 / l_in, l_in > 0.0);
    var oa = oa_in * inv_l;
    var ob = ob_in * inv_l;
    let z_v4_base = ((b * u.seq_q + q_row) * u.n_heads + h) * hd4;
    if (u.gate_mode == 1u) {
        if (has_d0) {
            let gd = (z_v4_base + d0) << 2u;
            let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
            oa *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g));
        }
        if (has_d1) {
            let gd = (z_v4_base + d1) << 2u;
            let g = vec4<f32>(gate[gd], gate[gd + 1u], gate[gd + 2u], gate[gd + 3u]);
            ob *= vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g));
        }
    } else if (u.gate_mode == 2u) {
        let g_sc = 1.0 / (1.0 + exp(-gate[(b * u.seq_q + q_row) * u.n_heads + h]));
        oa *= g_sc;
        ob *= g_sc;
    }
    if (has_d0) { z_out[z_v4_base + d0] = oa; }
    if (has_d1) { z_out[z_v4_base + d1] = ob; }
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_heads * u.q_blocks;
    if (job >= total_jobs) { return; }

    let qb = job % u.q_blocks;
    let rem = job / u.q_blocks;
    let h = rem % u.n_heads;
    let b = rem / u.n_heads;

    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let hd4 = u.head_dim >> 2u;
    let d0 = lane;
    let d1 = lane + 32u;
    let has_d0 = d0 < hd4;
    let has_d1 = d1 < hd4;

    let n_rep = u.n_heads / u.n_kv_heads;
    let kv_h = h / n_rep;

    let q_row_base = qb * 8u;
    let r0 = q_row_base + (warp << 1u);
    let r1 = r0 + 1u;
    let v0 = r0 < u.seq_q;
    let v1 = r1 < u.seq_q;
    let qp0 = u.pos_offset + r0;
    let qp1 = u.pos_offset + r1;

    var q0a = vec4<f32>(0.0); var q0b = vec4<f32>(0.0);
    var q1a = vec4<f32>(0.0); var q1b = vec4<f32>(0.0);
    if (v0) {
        let qb0 = ((b * u.seq_q + r0) * u.n_heads + h) * hd4;
        if (has_d0) { q0a = q[qb0 + d0]; }
        if (has_d1) { q0b = q[qb0 + d1]; }
    }
    if (v1) {
        let qb1 = ((b * u.seq_q + r1) * u.n_heads + h) * hd4;
        if (has_d0) { q1a = q[qb1 + d0]; }
        if (has_d1) { q1b = q[qb1 + d1]; }
    }

    let max_q_row = min(q_row_base + 7u, u.seq_q - 1u);
    let max_kv_end = min(u.total_kv, u.pos_offset + max_q_row + 1u);
    var min_kv_start: u32 = 0u;
    if (u.sliding_window > 0u) {
        let min_q_pos = u.pos_offset + q_row_base;
        if (min_q_pos >= u.sliding_window) {
            min_kv_start = min_q_pos - u.sliding_window + 1u;
        }
    }
    let kv_head_base = (b * u.n_kv_heads + kv_h) * u.max_seq * hd4;

    var o0a = vec4<f32>(0.0); var o0b = vec4<f32>(0.0); var m0: f32 = -3.402823466e+38; var l0: f32 = 0.0;
    var o1a = vec4<f32>(0.0); var o1b = vec4<f32>(0.0); var m1: f32 = -3.402823466e+38; var l1: f32 = 0.0;

    let kv_tile_v4 = 6u * hd4;
    var kv_start = min_kv_start;
    while (kv_start < max_kv_end) {
        var idx = tid;
        while (idx < kv_tile_v4) {
            let r = idx / hd4;
            let c = idx - r * hd4;
            let tk = kv_start + r;
            if (tk < max_kv_end) {
                let off = kv_head_base + tk * hd4 + c;
                smem_k[idx] = k_cache[off];
                smem_v[idx] = v_cache[off];
            } else {
                smem_k[idx] = vec4<f32>(0.0);
                smem_v[idx] = vec4<f32>(0.0);
            }
            idx += 128u;
        }
        workgroupBarrier();

        for (var j = 0u; j < 6u; j++) {
            let tk = kv_start + j;
            let kb = j * hd4;
            var k0 = vec4<f32>(0.0); var k1 = vec4<f32>(0.0);
            var vv0 = vec4<f32>(0.0); var vv1 = vec4<f32>(0.0);
            if (has_d0) { k0 = smem_k[kb + d0]; vv0 = smem_v[kb + d0]; }
            if (has_d1) { k1 = smem_k[kb + d1]; vv1 = smem_v[kb + d1]; }

            var s0 = subgroupAdd(dot(q0a, k0) + dot(q0b, k1)) * u.scale;
            var s1 = subgroupAdd(dot(q1a, k0) + dot(q1b, k1)) * u.scale;
            if (u.softcap > 0.0) {
                s0 = tanh(s0 / u.softcap) * u.softcap;
                s1 = tanh(s1 / u.softcap) * u.softcap;
            }
            let mw0 = (u.sliding_window > 0u) && (qp0 >= u.sliding_window) && (tk <= qp0 - u.sliding_window);
            if (v0 && tk < max_kv_end && tk <= qp0 && !mw0) {
                if (s0 > m0) {
                    let a = select(0.0, exp(m0 - s0), l0 > 0.0);
                    m0 = s0; l0 = l0 * a + 1.0;
                    o0a = fma(o0a, vec4<f32>(a), vv0);
                    o0b = fma(o0b, vec4<f32>(a), vv1);
                } else {
                    let p = exp(s0 - m0);
                    l0 += p;
                    o0a = fma(vec4<f32>(p), vv0, o0a);
                    o0b = fma(vec4<f32>(p), vv1, o0b);
                }
            }
            let mw1 = (u.sliding_window > 0u) && (qp1 >= u.sliding_window) && (tk <= qp1 - u.sliding_window);
            if (v1 && tk < max_kv_end && tk <= qp1 && !mw1) {
                if (s1 > m1) {
                    let a = select(0.0, exp(m1 - s1), l1 > 0.0);
                    m1 = s1; l1 = l1 * a + 1.0;
                    o1a = fma(o1a, vec4<f32>(a), vv0);
                    o1b = fma(o1b, vec4<f32>(a), vv1);
                } else {
                    let p = exp(s1 - m1);
                    l1 += p;
                    o1a = fma(vec4<f32>(p), vv0, o1a);
                    o1b = fma(vec4<f32>(p), vv1, o1b);
                }
            }
        }
        workgroupBarrier();
        kv_start += 6u;
    }

    write_row256_gated(b, h, r0, hd4, d0, d1, has_d0, has_d1, o0a, o0b, l0);
    write_row256_gated(b, h, r1, hd4, d0, d1, has_d0, has_d1, o1a, o1b, l1);
}
"#;

/// Parallel `(b, t, c)` causal depthwise Conv1D + SiLU + Split3 for prefill (`seq_len > 1`).
/// Zero thread-local arrays (zero register spills!), unrolled fast path for `kernel_size == 4`
/// (Qwen3.5). Reads `conv_tail` read-only; pair with `FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL`.
pub const FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    key_dim: u32,
    val_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> conv_tail: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channels = 2u * u.key_dim + u.val_dim;
    let total = u.batch * u.seq_len * channels;
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= total) { return; }

    let c = idx % channels;
    let bt = idx / channels;
    let t = bt % u.seq_len;
    let b = bt / u.seq_len;

    let ks = u.kernel_size;
    let tail_len = ks - 1u;
    let tail_base = (b * channels + c) * tail_len;
    let w_base = c * ks;

    var acc: f32 = 0.0;
    if (ks == 4u && t >= 3u) {
        let base_x = (b * u.seq_len + t) * channels + c;
        acc = fma(x[base_x - 3u * channels], weight[w_base],
              fma(x[base_x - 2u * channels], weight[w_base + 1u],
              fma(x[base_x - channels],      weight[w_base + 2u],
                  x[base_x]                * weight[w_base + 3u])));
    } else {
        for (var tap = 0u; tap < ks; tap++) {
            let src_t = i32(t) - i32(tail_len - tap);
            var val: f32;
            if (src_t >= 0) {
                val = x[(b * u.seq_len + u32(src_t)) * channels + c];
            } else {
                val = conv_tail[tail_base + u32(i32(tail_len) + src_t)];
            }
            acc = fma(val, weight[w_base + tap], acc);
        }
    }

    let act = acc / (1.0 + exp(-acc));
    if (c < u.key_dim) {
        q_out[bt * u.key_dim + c] = act;
    } else if (c < 2u * u.key_dim) {
        k_out[bt * u.key_dim + (c - u.key_dim)] = act;
    } else {
        v_out[bt * u.val_dim + (c - 2u * u.key_dim)] = act;
    }
}
"#;

/// In-place causal Conv1D tail update `[B, C, K-1]` after `FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL`.
/// Caches each channel's old tail (`<= 7` floats) in registers so `seq_len < tail_len` is race-free.
pub const FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    key_dim: u32,
    val_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> conv_tail: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channels = 2u * u.key_dim + u.val_dim;
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.batch * channels) { return; }

    let c = idx % channels;
    let b = idx / channels;
    let tail_len = u.kernel_size - 1u;
    if (tail_len == 0u) { return; }
    let tail_base = (b * channels + c) * tail_len;

    var old_tail: array<f32, 8>;
    for (var j = 0u; j < tail_len; j++) {
        old_tail[j] = conv_tail[tail_base + j];
    }
    for (var j = 0u; j < tail_len; j++) {
        let pos = u.seq_len + j;
        if (pos < tail_len) {
            conv_tail[tail_base + j] = old_tail[pos];
        } else {
            let src_t = pos - tail_len;
            conv_tail[tail_base + j] = x[(b * u.seq_len + src_t) * channels + c];
        }
    }
}
"#;

/// Fused hardware-`f16` DeltaNet `in_proj_a` + `in_proj_b` + `beta_decay` for arbitrary `M >= 1`
/// (`k % 4 == 0`, 7 storage buffers `<= 8`, `4.5 KiB` shared memory).
/// Eliminates both skinny-N `matmul-tiled-f16` fallbacks and `deltanet-beta-decay` (~40x faster!).
pub const FAST_DELTANET_AB_BATCH_F16_HW_WGSL: &str = r#"enable f16;
struct Uniforms {
    n_tokens: u32,
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_a: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_b: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> a_log: array<f32>;
@group(0) @binding(5) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> beta_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> decay_out: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 9>, 16>;
var<workgroup> tile_wa: array<array<vec4<f16>, 9>, 16>;
var<workgroup> tile_wb: array<array<vec4<f16>, 9>, 16>;

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x; // 0..15 -> head within tile
    let ly = lid.y; // 0..7  -> 2 tokens (ly, ly+8)
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_v_heads + 15u) >> 4u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 7u) >> 3u;

    let lc4 = tid & 7u;
    let lr = tid >> 3u; // 0..15
    let gm = tm * 16u + lr;
    let gn = tn * 16u + lr;
    let xm = gm * k_v4;
    let wn = gn * k_v4;
    let vm = gm < u.n_tokens;
    let vn = gn < u.n_v_heads;

    var a0: f32 = 0.0; var a1: f32 = 0.0;
    var b0: f32 = 0.0; var b1: f32 = 0.0;

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 3u) + lc4;
        let k_ok = k_col < k_v4;
        if (k_ok && vm) { tile_x[lr][lc4] = x[xm + k_col]; } else { tile_x[lr][lc4] = vec4<f32>(0.0); }
        if (k_ok && vn) {
            tile_wa[lr][lc4] = w_a[wn + k_col];
            tile_wb[lr][lc4] = w_b[wn + k_col];
        } else {
            tile_wa[lr][lc4] = vec4<f16>(0.0h);
            tile_wb[lr][lc4] = vec4<f16>(0.0h);
        }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 8u; t4++) {
            let x0 = tile_x[ly][t4];
            let x1 = tile_x[ly + 8u][t4];
            let wa = vec4<f32>(tile_wa[lx][t4]);
            let wb = vec4<f32>(tile_wb[lx][t4]);
            a0 += dot(x0, wa);
            a1 += dot(x1, wa);
            b0 += dot(x0, wb);
            b1 += dot(x1, wb);
        }
        workgroupBarrier();
    }

    let hv = tn * 16u + lx;
    if (hv < u.n_v_heads) {
        let al = exp(a_log[hv]);
        let dtb = dt_bias[hv];
        let t0 = tm * 16u + ly;
        if (t0 < u.n_tokens) {
            let out_idx = t0 * u.n_v_heads + hv;
            beta_out[out_idx] = u.beta_scale / (1.0 + exp(-b0));
            let x_sp = a0 + dtb;
            let sp = select(log(1.0 + exp(x_sp)), x_sp, x_sp > 20.0);
            decay_out[out_idx] = -al * sp;
        }
        let t1 = t0 + 8u;
        if (t1 < u.n_tokens) {
            let out_idx = t1 * u.n_v_heads + hv;
            beta_out[out_idx] = u.beta_scale / (1.0 + exp(-b1));
            let x_sp = a1 + dtb;
            let sp = select(log(1.0 + exp(x_sp)), x_sp, x_sp > 20.0);
            decay_out[out_idx] = -al * sp;
        }
    }
}
"#;

// =============================================================================
// 11. Zero-Barrier, Zero-Shared-Memory Fused Norm-Prologue GEMVs (`M == 1`, `D % 4 == 0`,
//     0 bytes `var<workgroup>`, 0 `workgroupBarrier()`, <= 8 storage buffers, works for ANY `D`!).
//     Paired with GEMV `epilogue_mode == 1` (`resid += delta`), these eliminate ALL inner
//     `add_rms_norm`/`add_layer_norm` dispatches AND all `split_qkv_kv` dispatches on GPT-2
//     while keeping 100% MAX GPU OCCUPANCY (identical WG geometry to non-norm GEMVs)!
// =============================================================================

/// Zero-barrier, zero-smem fused `RMSNorm(resid) -> Q+K+V GEMV` (`k % 4 == 0`, 8 storage buffers).
/// `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, 0 B smem, 0 barriers!
pub const FAST_NORM_QKV_GEMV_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_q: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_k: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> w_v: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> y_q: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_k: array<f32>;
@group(0) @binding(8) var<storage, read_write> y_v: array<f32>;

fn load_nw(i: u32) -> vec4<f32> {
    if (u.norm_mode == 0u) { return norm_w[i]; }
    if (u.norm_mode == 1u) { return vec4<f32>(1.0) + norm_w[i]; }
    return vec4<f32>(1.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let k_v4 = u.k >> 2u;

    // Zero-barrier, zero-smem per-warp RMSNorm scale (100% L1-cached resid)
    var sum_sq: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        let rv = resid[p];
        sum_sq += dot(rv, rv);
        p += 32u;
    }
    let inv_rms = inverseSqrt(subgroupAdd(sum_sq) / f32(u.k) + u.eps);

    let job = wg.y * u.grid_x + wg.x;
    var which: u32 = 0u;
    var local_wg: u32 = job;
    var n_lim: u32 = u.n_q;
    if (job >= u.wg_q + u.wg_k) {
        which = 2u;
        local_wg = job - (u.wg_q + u.wg_k);
        n_lim = u.n_v;
    } else if (job >= u.wg_q) {
        which = 1u;
        local_wg = job - u.wg_q;
        n_lim = u.n_k;
    }

    let row0 = local_wg * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (row0 < n_lim) {
        let wb0 = row0 * k_v4;
        let wb1 = select(wb0, row1 * k_v4, row1 < n_lim);
        let wb2 = select(wb0, row2 * k_v4, row2 < n_lim);
        let wb3 = select(wb0, row3 * k_v4, row3 < n_lim);
        var q = tid;
        if (which == 0u) {
            while (q + 32u < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
                acc0 += dot(x0, vec4<f32>(w_q[wb0 + q])) + dot(x1, vec4<f32>(w_q[wb0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_q[wb1 + q])) + dot(x1, vec4<f32>(w_q[wb1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_q[wb2 + q])) + dot(x1, vec4<f32>(w_q[wb2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_q[wb3 + q])) + dot(x1, vec4<f32>(w_q[wb3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                acc0 += dot(x0, vec4<f32>(w_q[wb0 + q]));
                acc1 += dot(x0, vec4<f32>(w_q[wb1 + q]));
                acc2 += dot(x0, vec4<f32>(w_q[wb2 + q]));
                acc3 += dot(x0, vec4<f32>(w_q[wb3 + q]));
            }
        } else if (which == 1u) {
            while (q + 32u < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
                acc0 += dot(x0, vec4<f32>(w_k[wb0 + q])) + dot(x1, vec4<f32>(w_k[wb0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_k[wb1 + q])) + dot(x1, vec4<f32>(w_k[wb1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_k[wb2 + q])) + dot(x1, vec4<f32>(w_k[wb2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_k[wb3 + q])) + dot(x1, vec4<f32>(w_k[wb3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                acc0 += dot(x0, vec4<f32>(w_k[wb0 + q]));
                acc1 += dot(x0, vec4<f32>(w_k[wb1 + q]));
                acc2 += dot(x0, vec4<f32>(w_k[wb2 + q]));
                acc3 += dot(x0, vec4<f32>(w_k[wb3 + q]));
            }
        } else {
            while (q + 32u < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
                acc0 += dot(x0, vec4<f32>(w_v[wb0 + q])) + dot(x1, vec4<f32>(w_v[wb0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_v[wb1 + q])) + dot(x1, vec4<f32>(w_v[wb1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_v[wb2 + q])) + dot(x1, vec4<f32>(w_v[wb2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_v[wb3 + q])) + dot(x1, vec4<f32>(w_v[wb3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                acc0 += dot(x0, vec4<f32>(w_v[wb0 + q]));
                acc1 += dot(x0, vec4<f32>(w_v[wb1 + q]));
                acc2 += dot(x0, vec4<f32>(w_v[wb2 + q]));
                acc3 += dot(x0, vec4<f32>(w_v[wb3 + q]));
            }
        }
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (which == 0u) {
            if (row0 < n_lim) { y_q[row0] = s0; }
            if (row1 < n_lim) { y_q[row1] = s1; }
            if (row2 < n_lim) { y_q[row2] = s2; }
            if (row3 < n_lim) { y_q[row3] = s3; }
        } else if (which == 1u) {
            if (row0 < n_lim) { y_k[row0] = s0; }
            if (row1 < n_lim) { y_k[row1] = s1; }
            if (row2 < n_lim) { y_k[row2] = s2; }
            if (row3 < n_lim) { y_k[row3] = s3; }
        } else {
            if (row0 < n_lim) { y_v[row0] = s0; }
            if (row1 < n_lim) { y_v[row1] = s1; }
            if (row2 < n_lim) { y_v[row2] = s2; }
            if (row3 < n_lim) { y_v[row3] = s3; }
        }
    }
}
"#;

/// Zero-barrier, zero-smem fused `RMSNorm(resid) -> Gate+Up+Act GEMV` (`k % 4 == 0`, 5 buffers).
/// `@workgroup_size(64, 1, 1)` = 2 warps × 2 rows = 4 rows/WG, 0 B smem, 0 barriers!
pub const FAST_NORM_GATE_UP_ACT_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_gate: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_up: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

fn load_nw(i: u32) -> vec4<f32> {
    if (u.norm_mode == 0u) { return norm_w[i]; }
    if (u.norm_mode == 1u) { return vec4<f32>(1.0) + norm_w[i]; }
    return vec4<f32>(1.0);
}

fn apply_act(g: f32) -> f32 {
    if (u.act_mode == 0u) { return g / (1.0 + exp(-g)); }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
    return 0.5 * g * (1.0 + tanh(inner));
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let k_v4 = u.k >> 2u;

    var sum_sq: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        let rv = resid[p];
        sum_sq += dot(rv, rv);
        p += 32u;
    }
    let inv_rms = inverseSqrt(subgroupAdd(sum_sq) / f32(u.k) + u.eps);

    let job = wg.y * u.grid_x + wg.x;
    let row0 = job * 4u + warp * 2u;
    let row1 = row0 + 1u;

    var acc_g0: f32 = 0.0; var acc_u0: f32 = 0.0;
    var acc_g1: f32 = 0.0; var acc_u1: f32 = 0.0;
    if (row0 < u.n) {
        let wb0 = row0 * k_v4;
        let wb1 = select(wb0, row1 * k_v4, row1 < u.n);
        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = resid[q] * (inv_rms * load_nw(q));
            let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
            acc_g0 += dot(x0, vec4<f32>(w_gate[wb0 + q])) + dot(x1, vec4<f32>(w_gate[wb0 + q + 32u]));
            acc_u0 += dot(x0, vec4<f32>(w_up[wb0 + q]))   + dot(x1, vec4<f32>(w_up[wb0 + q + 32u]));
            acc_g1 += dot(x0, vec4<f32>(w_gate[wb1 + q])) + dot(x1, vec4<f32>(w_gate[wb1 + q + 32u]));
            acc_u1 += dot(x0, vec4<f32>(w_up[wb1 + q]))   + dot(x1, vec4<f32>(w_up[wb1 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = resid[q] * (inv_rms * load_nw(q));
            acc_g0 += dot(x0, vec4<f32>(w_gate[wb0 + q]));
            acc_u0 += dot(x0, vec4<f32>(w_up[wb0 + q]));
            acc_g1 += dot(x0, vec4<f32>(w_gate[wb1 + q]));
            acc_u1 += dot(x0, vec4<f32>(w_up[wb1 + q]));
        }
    }
    let gv0 = subgroupAdd(acc_g0);
    let uv0 = subgroupAdd(acc_u0);
    let gv1 = subgroupAdd(acc_g1);
    let uv1 = subgroupAdd(acc_u1);
    if (tid == 0u) {
        if (row0 < u.n) { out[row0] = apply_act(gv0) * uv0; }
        if (row1 < u.n) { out[row1] = apply_act(gv1) * uv1; }
    }
}
"#;

/// Zero-barrier, zero-smem fused `RMSNorm(resid) -> DeltaNet in_proj_qkv + in_proj_z` (`k % 4 == 0`).
/// `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, 0 B smem, 0 barriers!
pub const FAST_NORM_DN_QKVZ_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_qkv: u32,
    n_z: u32,
    k: u32,
    wg_qkv: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_qkv: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_z: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> y_qkv: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_z: array<f32>;

fn load_nw(i: u32) -> vec4<f32> {
    if (u.norm_mode == 0u) { return norm_w[i]; }
    if (u.norm_mode == 1u) { return vec4<f32>(1.0) + norm_w[i]; }
    return vec4<f32>(1.0);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let k_v4 = u.k >> 2u;

    var sum_sq: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        let rv = resid[p];
        sum_sq += dot(rv, rv);
        p += 32u;
    }
    let inv_rms = inverseSqrt(subgroupAdd(sum_sq) / f32(u.k) + u.eps);

    let job = wg.y * u.grid_x + wg.x;
    let is_z = job >= u.wg_qkv;
    let local_wg = select(job, job - u.wg_qkv, is_z);
    let n_lim = select(u.n_qkv, u.n_z, is_z);

    let row0 = local_wg * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    var acc0: f32 = 0.0; var acc1: f32 = 0.0;
    var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (row0 < n_lim) {
        let wb0 = row0 * k_v4;
        let wb1 = select(wb0, row1 * k_v4, row1 < n_lim);
        let wb2 = select(wb0, row2 * k_v4, row2 < n_lim);
        let wb3 = select(wb0, row3 * k_v4, row3 < n_lim);
        var q = tid;
        if (!is_z) {
            while (q + 32u < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
                acc0 += dot(x0, vec4<f32>(w_qkv[wb0 + q])) + dot(x1, vec4<f32>(w_qkv[wb0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_qkv[wb1 + q])) + dot(x1, vec4<f32>(w_qkv[wb1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_qkv[wb2 + q])) + dot(x1, vec4<f32>(w_qkv[wb2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_qkv[wb3 + q])) + dot(x1, vec4<f32>(w_qkv[wb3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                acc0 += dot(x0, vec4<f32>(w_qkv[wb0 + q]));
                acc1 += dot(x0, vec4<f32>(w_qkv[wb1 + q]));
                acc2 += dot(x0, vec4<f32>(w_qkv[wb2 + q]));
                acc3 += dot(x0, vec4<f32>(w_qkv[wb3 + q]));
            }
        } else {
            while (q + 32u < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
                acc0 += dot(x0, vec4<f32>(w_z[wb0 + q])) + dot(x1, vec4<f32>(w_z[wb0 + q + 32u]));
                acc1 += dot(x0, vec4<f32>(w_z[wb1 + q])) + dot(x1, vec4<f32>(w_z[wb1 + q + 32u]));
                acc2 += dot(x0, vec4<f32>(w_z[wb2 + q])) + dot(x1, vec4<f32>(w_z[wb2 + q + 32u]));
                acc3 += dot(x0, vec4<f32>(w_z[wb3 + q])) + dot(x1, vec4<f32>(w_z[wb3 + q + 32u]));
                q += 64u;
            }
            if (q < k_v4) {
                let x0 = resid[q] * (inv_rms * load_nw(q));
                acc0 += dot(x0, vec4<f32>(w_z[wb0 + q]));
                acc1 += dot(x0, vec4<f32>(w_z[wb1 + q]));
                acc2 += dot(x0, vec4<f32>(w_z[wb2 + q]));
                acc3 += dot(x0, vec4<f32>(w_z[wb3 + q]));
            }
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (!is_z) {
            if (row0 < n_lim) { y_qkv[row0] = s0; }
            if (row1 < n_lim) { y_qkv[row1] = s1; }
            if (row2 < n_lim) { y_qkv[row2] = s2; }
            if (row3 < n_lim) { y_qkv[row3] = s3; }
        } else {
            if (row0 < n_lim) { y_z[row0] = s0; }
            if (row1 < n_lim) { y_z[row1] = s1; }
            if (row2 < n_lim) { y_z[row2] = s2; }
            if (row3 < n_lim) { y_z[row3] = s3; }
        }
    }
}
"#;

/// Zero-barrier, zero-smem fused `RMSNorm(resid) -> DeltaNet in_proj_a + in_proj_b + beta_decay`.
/// `@workgroup_size(128, 1, 1)` = 4 warps = 4 heads/WG (shared L1 `resid` + `norm_w`), 0 B smem!
pub const FAST_NORM_DELTANET_AB_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> w_a: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> w_b: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> a_log: array<f32>;
@group(0) @binding(6) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(7) var<storage, read_write> beta_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> decay_out: array<f32>;

fn load_nw(i: u32) -> vec4<f32> {
    if (u.norm_mode == 0u) { return norm_w[i]; }
    if (u.norm_mode == 1u) { return vec4<f32>(1.0) + norm_w[i]; }
    return vec4<f32>(1.0);
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let hv = wg.x * 4u + warp;
    let k_v4 = u.k >> 2u;

    var sum_sq: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        let rv = resid[p];
        sum_sq += dot(rv, rv);
        p += 32u;
    }
    let inv_rms = inverseSqrt(subgroupAdd(sum_sq) / f32(u.k) + u.eps);

    var acc_a: f32 = 0.0;
    var acc_b: f32 = 0.0;
    if (hv < u.n_v_heads) {
        let w_base = hv * k_v4;
        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = resid[q] * (inv_rms * load_nw(q));
            let x1 = resid[q + 32u] * (inv_rms * load_nw(q + 32u));
            acc_a += dot(x0, vec4<f32>(w_a[w_base + q])) + dot(x1, vec4<f32>(w_a[w_base + q + 32u]));
            acc_b += dot(x0, vec4<f32>(w_b[w_base + q])) + dot(x1, vec4<f32>(w_b[w_base + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = resid[q] * (inv_rms * load_nw(q));
            acc_a += dot(x0, vec4<f32>(w_a[w_base + q]));
            acc_b += dot(x0, vec4<f32>(w_b[w_base + q]));
        }
    }
    let a_raw = subgroupAdd(acc_a);
    let b_raw = subgroupAdd(acc_b);
    if (tid == 0u && hv < u.n_v_heads) {
        beta_out[hv] = u.beta_scale / (1.0 + exp(-b_raw));
        let x_sp = a_raw + dt_bias[hv];
        let sp = select(log(1.0 + exp(x_sp)), x_sp, x_sp > 20.0);
        decay_out[hv] = -exp(a_log[hv]) * sp;
    }
}
"#;

/// Zero-barrier, zero-smem fused `LayerNorm(resid) -> c_attn GEMV -> Split QKV + KV-cache scatter`.
/// `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, 0 B smem, 0 barriers!
pub const FAST_LN_SPLIT_QKV_GEMV_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    k: u32,
    n_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    has_ln_bias: u32,
    has_qkv_bias: u32,
    interleaved: u32,
    eps: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ln_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ln_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> w_qkv: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> b_qkv: array<f32>;
@group(0) @binding(6) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(7) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(8) var<storage, read_write> v_cache: array<f32>;

fn scatter_row(row: u32, val: f32, q_dim: u32) {
    let v = select(val, val + b_qkv[row], u.has_qkv_bias != 0u);
    if (u.interleaved == 0u) {
        if (row < q_dim) {
            q_out[row] = v;
        } else if (row < 2u * q_dim) {
            let loc = row - q_dim;
            let h = loc / u.head_dim;
            let c = loc - h * u.head_dim;
            k_cache[(h * u.max_seq + u.pos_offset) * u.head_dim + c] = v;
        } else {
            let loc = row - 2u * q_dim;
            let h = loc / u.head_dim;
            let c = loc - h * u.head_dim;
            v_cache[(h * u.max_seq + u.pos_offset) * u.head_dim + c] = v;
        }
    } else {
        let stride = 3u * u.head_dim;
        let h = row / stride;
        let rem = row - h * stride;
        if (rem < u.head_dim) {
            q_out[h * u.head_dim + rem] = v;
        } else if (rem < 2u * u.head_dim) {
            k_cache[(h * u.max_seq + u.pos_offset) * u.head_dim + (rem - u.head_dim)] = v;
        } else {
            v_cache[(h * u.max_seq + u.pos_offset) * u.head_dim + (rem - 2u * u.head_dim)] = v;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let k_v4 = u.k >> 2u;
    let inv_k = 1.0 / f32(u.k);
    let ones = vec4<f32>(1.0);

    // Zero-barrier, zero-smem exact 2-pass LayerNorm stats per warp
    var s_x: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        s_x += dot(resid[p], ones);
        p += 32u;
    }
    let mv = vec4<f32>(subgroupAdd(s_x) * inv_k);
    var s_v: f32 = 0.0;
    p = tid;
    while (p < k_v4) {
        let d = resid[p] - mv;
        s_v += dot(d, d);
        p += 32u;
    }
    let inv_std = inverseSqrt(subgroupAdd(s_v) * inv_k + u.eps);

    let q_dim = u.n_heads * u.head_dim;
    let n_total = 3u * q_dim;
    let job = wg.y * u.grid_x + wg.x;
    let row0 = job * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    var acc0: f32 = 0.0; var acc1: f32 = 0.0;
    var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (row0 < n_total) {
        let wb0 = row0 * k_v4;
        let wb1 = select(wb0, row1 * k_v4, row1 < n_total);
        let wb2 = select(wb0, row2 * k_v4, row2 < n_total);
        let wb3 = select(wb0, row3 * k_v4, row3 < n_total);
        var q = tid;
        while (q + 32u < k_v4) {
            var x0 = (resid[q] - mv) * (inv_std * ln_w[q]);
            var x1 = (resid[q + 32u] - mv) * (inv_std * ln_w[q + 32u]);
            if (u.has_ln_bias != 0u) { x0 += ln_b[q]; x1 += ln_b[q + 32u]; }
            acc0 += dot(x0, vec4<f32>(w_qkv[wb0 + q])) + dot(x1, vec4<f32>(w_qkv[wb0 + q + 32u]));
            acc1 += dot(x0, vec4<f32>(w_qkv[wb1 + q])) + dot(x1, vec4<f32>(w_qkv[wb1 + q + 32u]));
            acc2 += dot(x0, vec4<f32>(w_qkv[wb2 + q])) + dot(x1, vec4<f32>(w_qkv[wb2 + q + 32u]));
            acc3 += dot(x0, vec4<f32>(w_qkv[wb3 + q])) + dot(x1, vec4<f32>(w_qkv[wb3 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            var x0 = (resid[q] - mv) * (inv_std * ln_w[q]);
            if (u.has_ln_bias != 0u) { x0 += ln_b[q]; }
            acc0 += dot(x0, vec4<f32>(w_qkv[wb0 + q]));
            acc1 += dot(x0, vec4<f32>(w_qkv[wb1 + q]));
            acc2 += dot(x0, vec4<f32>(w_qkv[wb2 + q]));
            acc3 += dot(x0, vec4<f32>(w_qkv[wb3 + q]));
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (row0 < n_total) { scatter_row(row0, s0, q_dim); }
        if (row1 < n_total) { scatter_row(row1, s1, q_dim); }
        if (row2 < n_total) { scatter_row(row2, s2, q_dim); }
        if (row3 < n_total) { scatter_row(row3, s3, q_dim); }
    }
}
"#;

/// Zero-barrier, zero-smem fused `LayerNorm(resid) -> Linear GEMV (+ bias + optional GeLU)`.
/// `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, 0 B smem, 0 barriers!
pub const FAST_LN_MATMUL_GEMV_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    n_chunk: u32,
    k: u32,
    col_offset: u32,
    has_ln_bias: u32,
    has_bias: u32,
    epilogue_mode: u32, // 0 = store, 2 = gelu_erf, 3 = gelu_tanh
    eps: f32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> resid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ln_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ln_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;

fn apply_epi(v: f32) -> f32 {
    if (u.epilogue_mode == 2u) {
        let xs = v * 0.7071067811865476;
        let sgn = select(-1.0, 1.0, xs >= 0.0);
        let a = abs(xs);
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return 0.5 * v * (1.0 + sgn * (1.0 - poly * exp(-a * a)));
    } else if (u.epilogue_mode == 3u) {
        let inner = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -20.0, 20.0);
        return 0.5 * v * (1.0 + tanh(inner));
    }
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let k_v4 = u.k >> 2u;
    let inv_k = 1.0 / f32(u.k);
    let ones = vec4<f32>(1.0);

    var s_x: f32 = 0.0;
    var p = tid;
    while (p < k_v4) {
        s_x += dot(resid[p], ones);
        p += 32u;
    }
    let mv = vec4<f32>(subgroupAdd(s_x) * inv_k);
    var s_v: f32 = 0.0;
    p = tid;
    while (p < k_v4) {
        let d = resid[p] - mv;
        s_v += dot(d, d);
        p += 32u;
    }
    let inv_std = inverseSqrt(subgroupAdd(s_v) * inv_k + u.eps);

    let job = wg.y * u.grid_x + wg.x;
    let row0 = job * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    var acc0: f32 = 0.0; var acc1: f32 = 0.0;
    var acc2: f32 = 0.0; var acc3: f32 = 0.0;

    if (row0 < u.n_chunk) {
        let wb0 = row0 * k_v4;
        let wb1 = select(wb0, row1 * k_v4, row1 < u.n_chunk);
        let wb2 = select(wb0, row2 * k_v4, row2 < u.n_chunk);
        let wb3 = select(wb0, row3 * k_v4, row3 < u.n_chunk);
        var q = tid;
        while (q + 32u < k_v4) {
            var x0 = (resid[q] - mv) * (inv_std * ln_w[q]);
            var x1 = (resid[q + 32u] - mv) * (inv_std * ln_w[q + 32u]);
            if (u.has_ln_bias != 0u) { x0 += ln_b[q]; x1 += ln_b[q + 32u]; }
            acc0 += dot(x0, vec4<f32>(w[wb0 + q])) + dot(x1, vec4<f32>(w[wb0 + q + 32u]));
            acc1 += dot(x0, vec4<f32>(w[wb1 + q])) + dot(x1, vec4<f32>(w[wb1 + q + 32u]));
            acc2 += dot(x0, vec4<f32>(w[wb2 + q])) + dot(x1, vec4<f32>(w[wb2 + q + 32u]));
            acc3 += dot(x0, vec4<f32>(w[wb3 + q])) + dot(x1, vec4<f32>(w[wb3 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            var x0 = (resid[q] - mv) * (inv_std * ln_w[q]);
            if (u.has_ln_bias != 0u) { x0 += ln_b[q]; }
            acc0 += dot(x0, vec4<f32>(w[wb0 + q]));
            acc1 += dot(x0, vec4<f32>(w[wb1 + q]));
            acc2 += dot(x0, vec4<f32>(w[wb2 + q]));
            acc3 += dot(x0, vec4<f32>(w[wb3 + q]));
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        if (row0 < u.n_chunk) { let g = u.col_offset + row0; y[g] = apply_epi(select(s0, s0 + bias[g], u.has_bias != 0u)); }
        if (row1 < u.n_chunk) { let g = u.col_offset + row1; y[g] = apply_epi(select(s1, s1 + bias[g], u.has_bias != 0u)); }
        if (row2 < u.n_chunk) { let g = u.col_offset + row2; y[g] = apply_epi(select(s2, s2 + bias[g], u.has_bias != 0u)); }
        if (row3 < u.n_chunk) { let g = u.col_offset + row3; y[g] = apply_epi(select(s3, s3 + bias[g], u.has_bias != 0u)); }
    }
}
"#;
