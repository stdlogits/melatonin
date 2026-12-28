//! High-performance shared WGSL compute kernels used by both the standard interpretability path
//! and the fast path.
//!
//! All kernels accumulate strictly in `f32`, stay strictly within mobile WebGPU minimum limits
//! (`<= 256` invocations per workgroup, `<= 16 KiB` workgroup storage, `<= 8` storage buffers per
//! stage), and provide portable core-WGSL fallbacks whenever optional hardware extensions
//! (`subgroups`, `shader-f16`) are unavailable.

use std::sync::OnceLock;

/// Prepend `enable subgroups;` on `wasm32` (required by browser WebGPU Tint/WebKit); omit on
/// native where `naga 31` accepts subgroup builtins directly under `wgpu::Features::SUBGROUP`.
#[inline]
pub fn wgsl_with_subgroups(body: &str) -> String {
    #[cfg(target_arch = "wasm32")]
    {
        format!("enable subgroups;\n{body}")
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        body.to_owned()
    }
}

/// Prepend `enable f16;` (supported by both `naga 31` and browser WebGPU) and `enable subgroups;`
/// on `wasm32`.
#[inline]
pub fn wgsl_with_f16_subgroups(body: &str) -> String {
    #[cfg(target_arch = "wasm32")]
    {
        format!("enable f16;\nenable subgroups;\n{body}")
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        format!("enable f16;\n{body}")
    }
}

pub fn matmul_gemv_f16_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(MATMUL_GEMV_F16_SG64_BODY))
}

pub fn matmul_gemv_f16_hw_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(MATMUL_GEMV_F16_HW_SG64_BODY))
}

pub fn matmul_gemv_f16_hw_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(MATMUL_GEMV_F16_HW_SG32_BODY))
}

pub fn matmul_gemv_f16_hw_sg32_n4_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_f16_subgroups(MATMUL_GEMV_F16_HW_SG32_N4_BODY))
}

pub fn matmul_gemv_f32_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(MATMUL_GEMV_F32_SG64_BODY))
}

pub fn matmul_gemv_f32_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(MATMUL_GEMV_F32_SG32_BODY))
}

pub fn matmul_gemv_q4f32_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(MATMUL_GEMV_Q4F32_SG64_BODY))
}

pub fn matmul_gemv_q4f32_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(MATMUL_GEMV_Q4F32_SG32_BODY))
}

pub fn rms_norm_vec4_sg64_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(RMS_NORM_VEC4_SG64_BODY))
}

pub fn rms_norm_vec4_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(RMS_NORM_VEC4_SG32_BODY))
}

pub fn layer_norm_vec4_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(LAYER_NORM_VEC4_SG32_BODY))
}

pub fn rms_norm_gated_vec4_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(RMS_NORM_GATED_VEC4_SG32_BODY))
}

pub fn deltanet_rule_dk128_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(DELTANET_RULE_DK128_SG32_BODY))
}

pub fn vocab_block_stats_topk_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(VOCAB_BLOCK_STATS_TOPK_SG32_BODY))
}

pub fn lens_matvec_row_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(LENS_MATVEC_ROW_SG32_BODY))
}

pub fn lens_agg_block_topk_sg32_wgsl() -> &'static str {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| wgsl_with_subgroups(LENS_AGG_BLOCK_TOPK_SG32_BODY))
}

/// Hardware `shader-f16` 64x128x32 XOR-swizzled register-lean `dot()` tiled GEMM (`k % 4 == 0`).
///
/// Workgroup `(16, 16, 1)` = 256 threads, each computing a 4x8 output sub-tile (32 `f32`
/// accumulators). Keeps 100% vectorized 128-bit `vec4<f32>` + 64-bit `vec4<f16>` XOR-swizzled
/// shared memory (`tile_x[64][8]` = 8 KiB + `tile_w[128][8]` = 8 KiB = 16.0 KiB `<= 16 KiB`
/// mobile limit, `BK = 32` for 2x fewer barriers), eliminates the 32-register 4x4 `W` transpose
/// via register-lean `dot(a_i, w_j)` (only 1 `vec4<f32>` weight live at a time -> higher
/// occupancy!), and fuses optional vectorized activation epilogue (`2` = GeLU-erf, `3` = GeLU-tanh).
pub const MATMUL_TILED_F16_HW_64X128_WGSL: &str = r#"enable f16;
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 8>, 64>;
var<workgroup> tile_w: array<array<vec4<f16>, 8>, 128>;

fn apply_epi4(v: vec4<f32>) -> vec4<f32> {
    if (u.epilogue_mode == 2u) {
        let xs = v * 0.7071067811865476;
        let sgn = select(vec4<f32>(-1.0), vec4<f32>(1.0), xs >= vec4<f32>(0.0));
        let a = abs(xs);
        let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + 0.3275911 * a);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return 0.5 * v * (vec4<f32>(1.0) + sgn * (vec4<f32>(1.0) - poly * exp(-a * a)));
    } else if (u.epilogue_mode == 3u) {
        let inner = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), vec4<f32>(-20.0), vec4<f32>(20.0));
        return 0.5 * v * (vec4<f32>(1.0) + tanh(inner));
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_chunk + 127u) >> 7u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 7u) >> 3u;

    let lc4 = tid & 7u;
    let lr0 = tid >> 3u;
    let sx = lc4 ^ (lr0 & 7u);
    let sw = lc4 ^ ((lr0 >> 1u) & 7u);
    let gm0 = tm * 64u + lr0;
    let gn0 = tn * 128u + lr0;
    let xm0 = gm0 * k_v4;
    let wn0 = gn0 * k_v4;
    let stride32 = k_v4 << 5u;

    let ly_xor = ly & 7u;
    let lx_xor = (lx >> 1u) & 7u;

    var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 3u) + lc4;
        let k_ok = k_col < k_v4;

        let xp = xm0 + k_col;
        if (k_ok && gm0 < u.m)       { tile_x[lr0][sx] = x[xp]; }                  else { tile_x[lr0][sx] = vec4<f32>(0.0); }
        if (k_ok && gm0 + 32u < u.m) { tile_x[lr0 + 32u][sx] = x[xp + stride32]; } else { tile_x[lr0 + 32u][sx] = vec4<f32>(0.0); }

        let wp = wn0 + k_col;
        if (k_ok && gn0 < u.n_chunk)       { tile_w[lr0][sw] = w[wp]; }                              else { tile_w[lr0][sw] = vec4<f16>(0.0h); }
        if (k_ok && gn0 + 32u < u.n_chunk) { tile_w[lr0 + 32u][sw] = w[wp + stride32]; }             else { tile_w[lr0 + 32u][sw] = vec4<f16>(0.0h); }
        if (k_ok && gn0 + 64u < u.n_chunk) { tile_w[lr0 + 64u][sw] = w[wp + (stride32 << 1u)]; }     else { tile_w[lr0 + 64u][sw] = vec4<f16>(0.0h); }
        if (k_ok && gn0 + 96u < u.n_chunk) { tile_w[lr0 + 96u][sw] = w[wp + stride32 * 3u]; }        else { tile_w[lr0 + 96u][sw] = vec4<f16>(0.0h); }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 8u; t4++) {
            let tx = t4 ^ ly_xor;
            let tw = t4 ^ lx_xor;
            let a0 = tile_x[ly][tx];
            let a1 = tile_x[ly + 16u][tx];
            let a2 = tile_x[ly + 32u][tx];
            let a3 = tile_x[ly + 48u][tx];

            let w0 = vec4<f32>(tile_w[lx][tw]);
            c00.x += dot(a0, w0); c10.x += dot(a1, w0); c20.x += dot(a2, w0); c30.x += dot(a3, w0);
            let w1 = vec4<f32>(tile_w[lx + 16u][tw]);
            c00.y += dot(a0, w1); c10.y += dot(a1, w1); c20.y += dot(a2, w1); c30.y += dot(a3, w1);
            let w2 = vec4<f32>(tile_w[lx + 32u][tw]);
            c00.z += dot(a0, w2); c10.z += dot(a1, w2); c20.z += dot(a2, w2); c30.z += dot(a3, w2);
            let w3 = vec4<f32>(tile_w[lx + 48u][tw]);
            c00.w += dot(a0, w3); c10.w += dot(a1, w3); c20.w += dot(a2, w3); c30.w += dot(a3, w3);

            let w4 = vec4<f32>(tile_w[lx + 64u][tw]);
            c01.x += dot(a0, w4); c11.x += dot(a1, w4); c21.x += dot(a2, w4); c31.x += dot(a3, w4);
            let w5 = vec4<f32>(tile_w[lx + 80u][tw]);
            c01.y += dot(a0, w5); c11.y += dot(a1, w5); c21.y += dot(a2, w5); c31.y += dot(a3, w5);
            let w6 = vec4<f32>(tile_w[lx + 96u][tw]);
            c01.z += dot(a0, w6); c11.z += dot(a1, w6); c21.z += dot(a2, w6); c31.z += dot(a3, w6);
            let w7 = vec4<f32>(tile_w[lx + 112u][tw]);
            c01.w += dot(a0, w7); c11.w += dot(a1, w7); c21.w += dot(a2, w7); c31.w += dot(a3, w7);
        }
        workgroupBarrier();
    }

    let n0 = tn * 128u + lx;
    let n1 = n0 + 16u; let n2 = n0 + 32u; let n3 = n0 + 48u;
    let n4 = n0 + 64u; let n5 = n0 + 80u; let n6 = n0 + 96u; let n7 = n0 + 112u;
    var bv0 = vec4<f32>(0.0);
    var bv1 = vec4<f32>(0.0);
    if (u.has_bias != 0u) {
        if (n0 < u.n_chunk) { bv0.x = bias[u.col_offset + n0]; }
        if (n1 < u.n_chunk) { bv0.y = bias[u.col_offset + n1]; }
        if (n2 < u.n_chunk) { bv0.z = bias[u.col_offset + n2]; }
        if (n3 < u.n_chunk) { bv0.w = bias[u.col_offset + n3]; }
        if (n4 < u.n_chunk) { bv1.x = bias[u.col_offset + n4]; }
        if (n5 < u.n_chunk) { bv1.y = bias[u.col_offset + n5]; }
        if (n6 < u.n_chunk) { bv1.z = bias[u.col_offset + n6]; }
        if (n7 < u.n_chunk) { bv1.w = bias[u.col_offset + n7]; }
    }

    let m0 = tm * 64u + ly;
    let epi = u.epilogue_mode != 0u;
    if (m0 < u.m) {
        let base = m0 * u.n_total + u.col_offset;
        var v0 = c00 + bv0; var v1 = c01 + bv1;
        if (epi) { v0 = apply_epi4(v0); v1 = apply_epi4(v1); }
        if (n0 < u.n_chunk) { y[base + n0] = v0.x; } if (n1 < u.n_chunk) { y[base + n1] = v0.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v0.z; } if (n3 < u.n_chunk) { y[base + n3] = v0.w; }
        if (n4 < u.n_chunk) { y[base + n4] = v1.x; } if (n5 < u.n_chunk) { y[base + n5] = v1.y; }
        if (n6 < u.n_chunk) { y[base + n6] = v1.z; } if (n7 < u.n_chunk) { y[base + n7] = v1.w; }
    }
    let m1 = m0 + 16u;
    if (m1 < u.m) {
        let base = m1 * u.n_total + u.col_offset;
        var v0 = c10 + bv0; var v1 = c11 + bv1;
        if (epi) { v0 = apply_epi4(v0); v1 = apply_epi4(v1); }
        if (n0 < u.n_chunk) { y[base + n0] = v0.x; } if (n1 < u.n_chunk) { y[base + n1] = v0.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v0.z; } if (n3 < u.n_chunk) { y[base + n3] = v0.w; }
        if (n4 < u.n_chunk) { y[base + n4] = v1.x; } if (n5 < u.n_chunk) { y[base + n5] = v1.y; }
        if (n6 < u.n_chunk) { y[base + n6] = v1.z; } if (n7 < u.n_chunk) { y[base + n7] = v1.w; }
    }
    let m2 = m0 + 32u;
    if (m2 < u.m) {
        let base = m2 * u.n_total + u.col_offset;
        var v0 = c20 + bv0; var v1 = c21 + bv1;
        if (epi) { v0 = apply_epi4(v0); v1 = apply_epi4(v1); }
        if (n0 < u.n_chunk) { y[base + n0] = v0.x; } if (n1 < u.n_chunk) { y[base + n1] = v0.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v0.z; } if (n3 < u.n_chunk) { y[base + n3] = v0.w; }
        if (n4 < u.n_chunk) { y[base + n4] = v1.x; } if (n5 < u.n_chunk) { y[base + n5] = v1.y; }
        if (n6 < u.n_chunk) { y[base + n6] = v1.z; } if (n7 < u.n_chunk) { y[base + n7] = v1.w; }
    }
    let m3 = m0 + 48u;
    if (m3 < u.m) {
        let base = m3 * u.n_total + u.col_offset;
        var v0 = c30 + bv0; var v1 = c31 + bv1;
        if (epi) { v0 = apply_epi4(v0); v1 = apply_epi4(v1); }
        if (n0 < u.n_chunk) { y[base + n0] = v0.x; } if (n1 < u.n_chunk) { y[base + n1] = v0.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v0.z; } if (n3 < u.n_chunk) { y[base + n3] = v0.w; }
        if (n4 < u.n_chunk) { y[base + n4] = v1.x; } if (n5 < u.n_chunk) { y[base + n5] = v1.y; }
        if (n6 < u.n_chunk) { y[base + n6] = v1.z; } if (n7 < u.n_chunk) { y[base + n7] = v1.w; }
    }
}
"#;

/// Register-blocked 64x64x16 tiled GEMM for packed-f16 weights (`k % 4 == 0`, portable core WGSL).
///
/// Workgroup `(16, 16, 1)` = 256 threads, each computing a 4x4 output sub-tile (16 `f32`
/// accumulators). Non-transposed `tile_x[64][5]` (`5.0 KiB`) + `tile_w[64][5]` packed `vec2<u32>`
/// (`2.5 KiB`) = `7.5 KiB` shared memory (`<= 16 KiB` mobile limit), 100% vectorized global & smem loads.
pub const MATMUL_TILED_F16_64X64_WGSL: &str = r#"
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
@group(0) @binding(2) var<storage, read> w: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 5>, 64>;
var<workgroup> tile_w: array<array<vec2<u32>, 5>, 64>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_chunk + 63u) >> 6u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 3u) >> 2u;

    let lr = tid >> 2u;
    let lc4 = tid & 3u;
    let gm = tm * 64u + lr;
    let gn = tn * 64u + lr;
    let xm = gm * k_v4;
    let wn = gn * k_v4;
    let vm = gm < u.m;
    let vn = gn < u.n_chunk;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 2u) + lc4;
        let k_ok = k_col < k_v4;
        if (k_ok && vm) { tile_x[lr][lc4] = x[xm + k_col]; } else { tile_x[lr][lc4] = vec4<f32>(0.0); }
        if (k_ok && vn) { tile_w[lr][lc4] = w[wn + k_col]; } else { tile_w[lr][lc4] = vec2<u32>(0u); }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 4u; t4++) {
            let a0 = tile_x[ly][t4];
            let a1 = tile_x[ly + 16u][t4];
            let a2 = tile_x[ly + 32u][t4];
            let a3 = tile_x[ly + 48u][t4];

            let p0 = tile_w[lx][t4];
            let q0a = unpack2x16float(p0.x); let q0b = unpack2x16float(p0.y);
            let p1 = tile_w[lx + 16u][t4];
            let q1a = unpack2x16float(p1.x); let q1b = unpack2x16float(p1.y);
            let p2 = tile_w[lx + 32u][t4];
            let q2a = unpack2x16float(p2.x); let q2b = unpack2x16float(p2.y);
            let p3 = tile_w[lx + 48u][t4];
            let q3a = unpack2x16float(p3.x); let q3b = unpack2x16float(p3.y);

            let bx = vec4<f32>(q0a.x, q1a.x, q2a.x, q3a.x);
            let by = vec4<f32>(q0a.y, q1a.y, q2a.y, q3a.y);
            let bz = vec4<f32>(q0b.x, q1b.x, q2b.x, q3b.x);
            let bw = vec4<f32>(q0b.y, q1b.y, q2b.y, q3b.y);

            c0 = fma(vec4<f32>(a0.x), bx, c0); c0 = fma(vec4<f32>(a0.y), by, c0);
            c0 = fma(vec4<f32>(a0.z), bz, c0); c0 = fma(vec4<f32>(a0.w), bw, c0);
            c1 = fma(vec4<f32>(a1.x), bx, c1); c1 = fma(vec4<f32>(a1.y), by, c1);
            c1 = fma(vec4<f32>(a1.z), bz, c1); c1 = fma(vec4<f32>(a1.w), bw, c1);
            c2 = fma(vec4<f32>(a2.x), bx, c2); c2 = fma(vec4<f32>(a2.y), by, c2);
            c2 = fma(vec4<f32>(a2.z), bz, c2); c2 = fma(vec4<f32>(a2.w), bw, c2);
            c3 = fma(vec4<f32>(a3.x), bx, c3); c3 = fma(vec4<f32>(a3.y), by, c3);
            c3 = fma(vec4<f32>(a3.z), bz, c3); c3 = fma(vec4<f32>(a3.w), bw, c3);
        }
        workgroupBarrier();
    }

    let n0 = tn * 64u + lx;
    let n1 = n0 + 16u;
    let n2 = n0 + 32u;
    let n3 = n0 + 48u;
    var bv = vec4<f32>(0.0);
    if (u.has_bias != 0u) {
        if (n0 < u.n_chunk) { bv.x = bias[u.col_offset + n0]; }
        if (n1 < u.n_chunk) { bv.y = bias[u.col_offset + n1]; }
        if (n2 < u.n_chunk) { bv.z = bias[u.col_offset + n2]; }
        if (n3 < u.n_chunk) { bv.w = bias[u.col_offset + n3]; }
    }
    let m0 = tm * 64u + ly;
    if (m0 < u.m) {
        let v = c0 + bv;
        let row_base = m0 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    let m1 = m0 + 16u;
    if (m1 < u.m) {
        let v = c1 + bv;
        let row_base = m1 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    let m2 = m0 + 32u;
    if (m2 < u.m) {
        let v = c2 + bv;
        let row_base = m2 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    let m3 = m0 + 48u;
    if (m3 < u.m) {
        let v = c3 + bv;
        let row_base = m3 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
}
"#;

/// Hardware `shader-f16` 64x64x32 XOR-swizzled 256-thread (4x4/thread) register-lean tiled GEMM.
///
/// Workgroup `(16, 16, 1)` = **256 threads (8 warps)**, each computing a 4x4 output sub-tile (16 `f32`
/// accumulators, 16 contiguous lanes/row coalesced), `12.0 KiB` XOR-swizzled shared memory (`BK=32`),
/// register-lean `dot(a_i, w_j)`, and optional vectorized GeLU epilogue (`2` = GeLU-erf, `3` = GeLU-tanh).
pub const MATMUL_TILED_F16_HW_64X64_WGSL: &str = r#"enable f16;
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 8>, 64>; // 8.0 KiB
var<workgroup> tile_w: array<array<vec4<f16>, 8>, 64>; // 4.0 KiB (total 12.0 KiB)

fn apply_epi4(v: vec4<f32>) -> vec4<f32> {
    if (u.epilogue_mode == 2u) {
        let xs = v * 0.7071067811865476;
        let sgn = select(vec4<f32>(-1.0), vec4<f32>(1.0), xs >= vec4<f32>(0.0));
        let a = abs(xs);
        let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + 0.3275911 * a);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return 0.5 * v * (vec4<f32>(1.0) + sgn * (vec4<f32>(1.0) - poly * exp(-a * a)));
    } else if (u.epilogue_mode == 3u) {
        let inner = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), vec4<f32>(-20.0), vec4<f32>(20.0));
        return 0.5 * v * (vec4<f32>(1.0) + tanh(inner));
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x; // 0..15
    let ly = lid.y; // 0..15
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_chunk + 63u) >> 6u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 7u) >> 3u;

    let lc4 = tid & 7u;      // 0..7
    let lr0 = tid >> 3u;     // 0..31
    let sx = lc4 ^ (lr0 & 7u);
    let sw = lc4 ^ ((lr0 >> 1u) & 7u);
    let gm0 = tm * 64u + lr0;
    let gn0 = tn * 64u + lr0;
    let xm0 = gm0 * k_v4;
    let wn0 = gn0 * k_v4;
    let stride32 = k_v4 << 5u;

    let ly_xor = ly & 7u;
    let lx_xor = (lx >> 1u) & 7u;

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 3u) + lc4;
        let k_ok = k_col < k_v4;

        let xp = xm0 + k_col;
        if (k_ok && gm0 < u.m)       { tile_x[lr0][sx] = x[xp]; }                  else { tile_x[lr0][sx] = vec4<f32>(0.0); }
        if (k_ok && gm0 + 32u < u.m) { tile_x[lr0 + 32u][sx] = x[xp + stride32]; } else { tile_x[lr0 + 32u][sx] = vec4<f32>(0.0); }

        let wp = wn0 + k_col;
        if (k_ok && gn0 < u.n_chunk)       { tile_w[lr0][sw] = w[wp]; }                  else { tile_w[lr0][sw] = vec4<f16>(0.0h); }
        if (k_ok && gn0 + 32u < u.n_chunk) { tile_w[lr0 + 32u][sw] = w[wp + stride32]; } else { tile_w[lr0 + 32u][sw] = vec4<f16>(0.0h); }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 8u; t4++) {
            let tx = t4 ^ ly_xor;
            let tw = t4 ^ lx_xor;
            let a0 = tile_x[ly][tx];
            let a1 = tile_x[ly + 16u][tx];
            let a2 = tile_x[ly + 32u][tx];
            let a3 = tile_x[ly + 48u][tx];

            let w0 = vec4<f32>(tile_w[lx][tw]);
            c0.x += dot(a0, w0); c1.x += dot(a1, w0); c2.x += dot(a2, w0); c3.x += dot(a3, w0);
            let w1 = vec4<f32>(tile_w[lx + 16u][tw]);
            c0.y += dot(a0, w1); c1.y += dot(a1, w1); c2.y += dot(a2, w1); c3.y += dot(a3, w1);
            let w2 = vec4<f32>(tile_w[lx + 32u][tw]);
            c0.z += dot(a0, w2); c1.z += dot(a1, w2); c2.z += dot(a2, w2); c3.z += dot(a3, w2);
            let w3 = vec4<f32>(tile_w[lx + 48u][tw]);
            c0.w += dot(a0, w3); c1.w += dot(a1, w3); c2.w += dot(a2, w3); c3.w += dot(a3, w3);
        }
        workgroupBarrier();
    }

    let n0 = tn * 64u + lx;
    let n1 = n0 + 16u; let n2 = n0 + 32u; let n3 = n0 + 48u;
    var bv = vec4<f32>(0.0);
    if (u.has_bias != 0u) {
        if (n0 < u.n_chunk) { bv.x = bias[u.col_offset + n0]; }
        if (n1 < u.n_chunk) { bv.y = bias[u.col_offset + n1]; }
        if (n2 < u.n_chunk) { bv.z = bias[u.col_offset + n2]; }
        if (n3 < u.n_chunk) { bv.w = bias[u.col_offset + n3]; }
    }

    let m0 = tm * 64u + ly;
    let epi = u.epilogue_mode != 0u;
    if (m0 < u.m) {
        let base = m0 * u.n_total + u.col_offset;
        var v = c0 + bv;
        if (epi) { v = apply_epi4(v); }
        if (n0 < u.n_chunk) { y[base + n0] = v.x; } if (n1 < u.n_chunk) { y[base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v.z; } if (n3 < u.n_chunk) { y[base + n3] = v.w; }
    }
    let m1 = m0 + 16u;
    if (m1 < u.m) {
        let base = m1 * u.n_total + u.col_offset;
        var v = c1 + bv;
        if (epi) { v = apply_epi4(v); }
        if (n0 < u.n_chunk) { y[base + n0] = v.x; } if (n1 < u.n_chunk) { y[base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v.z; } if (n3 < u.n_chunk) { y[base + n3] = v.w; }
    }
    let m2 = m0 + 32u;
    if (m2 < u.m) {
        let base = m2 * u.n_total + u.col_offset;
        var v = c2 + bv;
        if (epi) { v = apply_epi4(v); }
        if (n0 < u.n_chunk) { y[base + n0] = v.x; } if (n1 < u.n_chunk) { y[base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v.z; } if (n3 < u.n_chunk) { y[base + n3] = v.w; }
    }
    let m3 = m0 + 48u;
    if (m3 < u.m) {
        let base = m3 * u.n_total + u.col_offset;
        var v = c3 + bv;
        if (epi) { v = apply_epi4(v); }
        if (n0 < u.n_chunk) { y[base + n0] = v.x; } if (n1 < u.n_chunk) { y[base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[base + n2] = v.z; } if (n3 < u.n_chunk) { y[base + n3] = v.w; }
    }
}
"#;

/// Fused prefill `act(X @ W_gate^T) * (X @ W_up^T)` XOR-swizzled 64x64x32 `shader-f16` GEMM.
///
/// 100% vectorized `vec4<f32>` + `vec4<f16>` shared memory (`tile_x[64][8]` = 8 KiB +
/// `tile_wg[64][8]` = 4 KiB + `tile_wu[64][8]` = 4 KiB = exactly **16.0 KiB** `<= 16 KiB`),
/// `BK = 32` (2x fewer barriers!), register-lean `dot()`, reads `X` ONCE for BOTH `w_gate` and
/// `w_up`, applies `silu`/`gelu_tanh` in registers, and eliminates all `silu_mul` dispatches!
pub const MATMUL_TILED_GATE_UP_ACT_F16_HW_64X64_WGSL: &str = r#"enable f16;
struct Uniforms {
    m: u32,
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w_gate: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> w_up: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 8>, 64>;
var<workgroup> tile_wg: array<array<vec4<f16>, 8>, 64>;
var<workgroup> tile_wu: array<array<vec4<f16>, 8>, 64>;

fn apply_act4(g: vec4<f32>) -> vec4<f32> {
    if (u.act_mode == 0u) {
        return g / (vec4<f32>(1.0) + exp(-g));
    }
    let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), vec4<f32>(-20.0), vec4<f32>(20.0));
    return 0.5 * g * (vec4<f32>(1.0) + tanh(inner));
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let n_tiles = (u.n + 63u) >> 6u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 7u) >> 3u;

    let lc4 = tid & 7u;
    let lr0 = tid >> 3u;
    let sx = lc4 ^ (lr0 & 7u);
    let sw = lc4 ^ ((lr0 >> 1u) & 7u);
    let gm0 = tm * 64u + lr0;
    let gn0 = tn * 64u + lr0;
    let xm0 = gm0 * k_v4;
    let wn0 = gn0 * k_v4;
    let stride32 = k_v4 << 5u;

    let ly_xor = ly & 7u;
    let lx_xor = (lx >> 1u) & 7u;

    var g0 = vec4<f32>(0.0); var u0 = vec4<f32>(0.0);
    var g1 = vec4<f32>(0.0); var u1 = vec4<f32>(0.0);
    var g2 = vec4<f32>(0.0); var u2 = vec4<f32>(0.0);
    var g3 = vec4<f32>(0.0); var u3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 3u) + lc4;
        let k_ok = k_col < k_v4;

        let xp = xm0 + k_col;
        if (k_ok && gm0 < u.m)       { tile_x[lr0][sx] = x[xp]; }                  else { tile_x[lr0][sx] = vec4<f32>(0.0); }
        if (k_ok && gm0 + 32u < u.m) { tile_x[lr0 + 32u][sx] = x[xp + stride32]; } else { tile_x[lr0 + 32u][sx] = vec4<f32>(0.0); }

        let wp = wn0 + k_col;
        if (k_ok && gn0 < u.n) {
            tile_wg[lr0][sw] = w_gate[wp];
            tile_wu[lr0][sw] = w_up[wp];
        } else {
            tile_wg[lr0][sw] = vec4<f16>(0.0h);
            tile_wu[lr0][sw] = vec4<f16>(0.0h);
        }
        if (k_ok && gn0 + 32u < u.n) {
            tile_wg[lr0 + 32u][sw] = w_gate[wp + stride32];
            tile_wu[lr0 + 32u][sw] = w_up[wp + stride32];
        } else {
            tile_wg[lr0 + 32u][sw] = vec4<f16>(0.0h);
            tile_wu[lr0 + 32u][sw] = vec4<f16>(0.0h);
        }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 8u; t4++) {
            let tx = t4 ^ ly_xor;
            let tw = t4 ^ lx_xor;
            let a0 = tile_x[ly][tx];
            let a1 = tile_x[ly + 16u][tx];
            let a2 = tile_x[ly + 32u][tx];
            let a3 = tile_x[ly + 48u][tx];

            let wg0 = vec4<f32>(tile_wg[lx][tw]);
            g0.x += dot(a0, wg0); g1.x += dot(a1, wg0); g2.x += dot(a2, wg0); g3.x += dot(a3, wg0);
            let wu0 = vec4<f32>(tile_wu[lx][tw]);
            u0.x += dot(a0, wu0); u1.x += dot(a1, wu0); u2.x += dot(a2, wu0); u3.x += dot(a3, wu0);

            let wg1 = vec4<f32>(tile_wg[lx + 16u][tw]);
            g0.y += dot(a0, wg1); g1.y += dot(a1, wg1); g2.y += dot(a2, wg1); g3.y += dot(a3, wg1);
            let wu1 = vec4<f32>(tile_wu[lx + 16u][tw]);
            u0.y += dot(a0, wu1); u1.y += dot(a1, wu1); u2.y += dot(a2, wu1); u3.y += dot(a3, wu1);

            let wg2 = vec4<f32>(tile_wg[lx + 32u][tw]);
            g0.z += dot(a0, wg2); g1.z += dot(a1, wg2); g2.z += dot(a2, wg2); g3.z += dot(a3, wg2);
            let wu2 = vec4<f32>(tile_wu[lx + 32u][tw]);
            u0.z += dot(a0, wu2); u1.z += dot(a1, wu2); u2.z += dot(a2, wu2); u3.z += dot(a3, wu2);

            let wg3 = vec4<f32>(tile_wg[lx + 48u][tw]);
            g0.w += dot(a0, wg3); g1.w += dot(a1, wg3); g2.w += dot(a2, wg3); g3.w += dot(a3, wg3);
            let wu3 = vec4<f32>(tile_wu[lx + 48u][tw]);
            u0.w += dot(a0, wu3); u1.w += dot(a1, wu3); u2.w += dot(a2, wu3); u3.w += dot(a3, wu3);
        }
        workgroupBarrier();
    }

    let n0 = tn * 64u + lx;
    let n1 = n0 + 16u;
    let n2 = n0 + 32u;
    let n3 = n0 + 48u;
    let m0 = tm * 64u + ly;
    if (m0 < u.m) {
        let v = apply_act4(g0) * u0;
        let base = m0 * u.n;
        if (n0 < u.n) { out[base + n0] = v.x; }
        if (n1 < u.n) { out[base + n1] = v.y; }
        if (n2 < u.n) { out[base + n2] = v.z; }
        if (n3 < u.n) { out[base + n3] = v.w; }
    }
    let m1 = m0 + 16u;
    if (m1 < u.m) {
        let v = apply_act4(g1) * u1;
        let base = m1 * u.n;
        if (n0 < u.n) { out[base + n0] = v.x; }
        if (n1 < u.n) { out[base + n1] = v.y; }
        if (n2 < u.n) { out[base + n2] = v.z; }
        if (n3 < u.n) { out[base + n3] = v.w; }
    }
    let m2 = m0 + 32u;
    if (m2 < u.m) {
        let v = apply_act4(g2) * u2;
        let base = m2 * u.n;
        if (n0 < u.n) { out[base + n0] = v.x; }
        if (n1 < u.n) { out[base + n1] = v.y; }
        if (n2 < u.n) { out[base + n2] = v.z; }
        if (n3 < u.n) { out[base + n3] = v.w; }
    }
    let m3 = m0 + 48u;
    if (m3 < u.m) {
        let v = apply_act4(g3) * u3;
        let base = m3 * u.n;
        if (n0 < u.n) { out[base + n0] = v.x; }
        if (n1 < u.n) { out[base + n1] = v.y; }
        if (n2 < u.n) { out[base + n2] = v.z; }
        if (n3 < u.n) { out[base + n3] = v.w; }
    }
}
"#;

/// Fused Q + K + V 64x128x32 hardware `shader-f16` tiled GEMM for prefill (no bias, single-chunk).
///
/// Combines `q_proj`, `k_proj`, and `v_proj` into ONE dispatch (7 storage buffers <= 8 mobile limit,
/// `16.0 KiB` XOR-swizzled shared memory, 256 threads) so all Q/K/V tiles for the same 64-row block
/// of `X` execute back-to-back sharing `X` hot in L2/SLC and eliminating 2 inter-dispatch wave tails
/// per attention layer (56 fewer dispatches on Qwen3, 12 fewer on Qwen3.5!).
pub const MATMUL_TILED_QKV_F16_HW_64X128_WGSL: &str = r#"enable f16;
struct Uniforms {
    m: u32,
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    q_tiles: u32,
    qk_tiles: u32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wq: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> wk: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> wv: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> yq: array<f32>;
@group(0) @binding(6) var<storage, read_write> yk: array<f32>;
@group(0) @binding(7) var<storage, read_write> yv: array<f32>;

var<workgroup> tile_x: array<array<vec4<f32>, 8>, 64>;   // 8.0 KiB
var<workgroup> tile_w: array<array<vec4<f16>, 8>, 128>;  // 8.0 KiB (total 16.0 KiB)

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let total_nt = u.qk_tiles + ((u.n_v + 127u) >> 7u);
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / total_nt;
    if (tm * 64u >= u.m) { return; }
    let tn_all = tile_id - tm * total_nt;

    var which = 0u;
    var tn = tn_all;
    var n_cur = u.n_q;
    if (tn_all >= u.qk_tiles) {
        which = 2u;
        tn = tn_all - u.qk_tiles;
        n_cur = u.n_v;
    } else if (tn_all >= u.q_tiles) {
        which = 1u;
        tn = tn_all - u.q_tiles;
        n_cur = u.n_k;
    }

    let k_v4 = u.k >> 2u;
    let num_ktiles = (k_v4 + 7u) >> 3u;

    let lc4 = tid & 7u;
    let lr0 = tid >> 3u;
    let sx = lc4 ^ (lr0 & 7u);
    let sw = lc4 ^ ((lr0 >> 1u) & 7u);
    let gm0 = tm * 64u + lr0;
    let gn0 = tn * 128u + lr0;
    let xm0 = gm0 * k_v4;
    let wn0 = gn0 * k_v4;
    let stride32 = k_v4 << 5u;

    let ly_xor = ly & 7u;
    let lx_xor = (lx >> 1u) & 7u;

    var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_col = (kt << 3u) + lc4;
        let k_ok = k_col < k_v4;

        let xp = xm0 + k_col;
        if (k_ok && gm0 < u.m)       { tile_x[lr0][sx] = x[xp]; }                  else { tile_x[lr0][sx] = vec4<f32>(0.0); }
        if (k_ok && gm0 + 32u < u.m) { tile_x[lr0 + 32u][sx] = x[xp + stride32]; } else { tile_x[lr0 + 32u][sx] = vec4<f32>(0.0); }

        let wp = wn0 + k_col;
        if (which == 0u) {
            if (k_ok && gn0 < n_cur)       { tile_w[lr0][sw] = wq[wp]; }                          else { tile_w[lr0][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 32u < n_cur) { tile_w[lr0 + 32u][sw] = wq[wp + stride32]; }         else { tile_w[lr0 + 32u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 64u < n_cur) { tile_w[lr0 + 64u][sw] = wq[wp + (stride32 << 1u)]; } else { tile_w[lr0 + 64u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 96u < n_cur) { tile_w[lr0 + 96u][sw] = wq[wp + stride32 * 3u]; }    else { tile_w[lr0 + 96u][sw] = vec4<f16>(0.0h); }
        } else if (which == 1u) {
            if (k_ok && gn0 < n_cur)       { tile_w[lr0][sw] = wk[wp]; }                          else { tile_w[lr0][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 32u < n_cur) { tile_w[lr0 + 32u][sw] = wk[wp + stride32]; }         else { tile_w[lr0 + 32u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 64u < n_cur) { tile_w[lr0 + 64u][sw] = wk[wp + (stride32 << 1u)]; } else { tile_w[lr0 + 64u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 96u < n_cur) { tile_w[lr0 + 96u][sw] = wk[wp + stride32 * 3u]; }    else { tile_w[lr0 + 96u][sw] = vec4<f16>(0.0h); }
        } else {
            if (k_ok && gn0 < n_cur)       { tile_w[lr0][sw] = wv[wp]; }                          else { tile_w[lr0][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 32u < n_cur) { tile_w[lr0 + 32u][sw] = wv[wp + stride32]; }         else { tile_w[lr0 + 32u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 64u < n_cur) { tile_w[lr0 + 64u][sw] = wv[wp + (stride32 << 1u)]; } else { tile_w[lr0 + 64u][sw] = vec4<f16>(0.0h); }
            if (k_ok && gn0 + 96u < n_cur) { tile_w[lr0 + 96u][sw] = wv[wp + stride32 * 3u]; }    else { tile_w[lr0 + 96u][sw] = vec4<f16>(0.0h); }
        }
        workgroupBarrier();

        for (var t4 = 0u; t4 < 8u; t4++) {
            let tx = t4 ^ ly_xor;
            let tw = t4 ^ lx_xor;
            let a0 = tile_x[ly][tx];
            let a1 = tile_x[ly + 16u][tx];
            let a2 = tile_x[ly + 32u][tx];
            let a3 = tile_x[ly + 48u][tx];

            let w0 = vec4<f32>(tile_w[lx][tw]);
            c00.x += dot(a0, w0); c10.x += dot(a1, w0); c20.x += dot(a2, w0); c30.x += dot(a3, w0);
            let w1 = vec4<f32>(tile_w[lx + 16u][tw]);
            c00.y += dot(a0, w1); c10.y += dot(a1, w1); c20.y += dot(a2, w1); c30.y += dot(a3, w1);
            let w2 = vec4<f32>(tile_w[lx + 32u][tw]);
            c00.z += dot(a0, w2); c10.z += dot(a1, w2); c20.z += dot(a2, w2); c30.z += dot(a3, w2);
            let w3 = vec4<f32>(tile_w[lx + 48u][tw]);
            c00.w += dot(a0, w3); c10.w += dot(a1, w3); c20.w += dot(a2, w3); c30.w += dot(a3, w3);

            let w4 = vec4<f32>(tile_w[lx + 64u][tw]);
            c01.x += dot(a0, w4); c11.x += dot(a1, w4); c21.x += dot(a2, w4); c31.x += dot(a3, w4);
            let w5 = vec4<f32>(tile_w[lx + 80u][tw]);
            c01.y += dot(a0, w5); c11.y += dot(a1, w5); c21.y += dot(a2, w5); c31.y += dot(a3, w5);
            let w6 = vec4<f32>(tile_w[lx + 96u][tw]);
            c01.z += dot(a0, w6); c11.z += dot(a1, w6); c21.z += dot(a2, w6); c31.z += dot(a3, w6);
            let w7 = vec4<f32>(tile_w[lx + 112u][tw]);
            c01.w += dot(a0, w7); c11.w += dot(a1, w7); c21.w += dot(a2, w7); c31.w += dot(a3, w7);
        }
        workgroupBarrier();
    }

    let n0 = tn * 128u + lx;
    let n1 = n0 + 16u; let n2 = n0 + 32u; let n3 = n0 + 48u;
    let n4 = n0 + 64u; let n5 = n0 + 80u; let n6 = n0 + 96u; let n7 = n0 + 112u;
    let m0 = tm * 64u + ly;
    let m1 = m0 + 16u; let m2 = m0 + 32u; let m3 = m0 + 48u;

    if (which == 0u) {
        if (m0 < u.m) {
            let b = m0 * n_cur;
            if (n0 < n_cur) { yq[b + n0] = c00.x; } if (n1 < n_cur) { yq[b + n1] = c00.y; }
            if (n2 < n_cur) { yq[b + n2] = c00.z; } if (n3 < n_cur) { yq[b + n3] = c00.w; }
            if (n4 < n_cur) { yq[b + n4] = c01.x; } if (n5 < n_cur) { yq[b + n5] = c01.y; }
            if (n6 < n_cur) { yq[b + n6] = c01.z; } if (n7 < n_cur) { yq[b + n7] = c01.w; }
        }
        if (m1 < u.m) {
            let b = m1 * n_cur;
            if (n0 < n_cur) { yq[b + n0] = c10.x; } if (n1 < n_cur) { yq[b + n1] = c10.y; }
            if (n2 < n_cur) { yq[b + n2] = c10.z; } if (n3 < n_cur) { yq[b + n3] = c10.w; }
            if (n4 < n_cur) { yq[b + n4] = c11.x; } if (n5 < n_cur) { yq[b + n5] = c11.y; }
            if (n6 < n_cur) { yq[b + n6] = c11.z; } if (n7 < n_cur) { yq[b + n7] = c11.w; }
        }
        if (m2 < u.m) {
            let b = m2 * n_cur;
            if (n0 < n_cur) { yq[b + n0] = c20.x; } if (n1 < n_cur) { yq[b + n1] = c20.y; }
            if (n2 < n_cur) { yq[b + n2] = c20.z; } if (n3 < n_cur) { yq[b + n3] = c20.w; }
            if (n4 < n_cur) { yq[b + n4] = c21.x; } if (n5 < n_cur) { yq[b + n5] = c21.y; }
            if (n6 < n_cur) { yq[b + n6] = c21.z; } if (n7 < n_cur) { yq[b + n7] = c21.w; }
        }
        if (m3 < u.m) {
            let b = m3 * n_cur;
            if (n0 < n_cur) { yq[b + n0] = c30.x; } if (n1 < n_cur) { yq[b + n1] = c30.y; }
            if (n2 < n_cur) { yq[b + n2] = c30.z; } if (n3 < n_cur) { yq[b + n3] = c30.w; }
            if (n4 < n_cur) { yq[b + n4] = c31.x; } if (n5 < n_cur) { yq[b + n5] = c31.y; }
            if (n6 < n_cur) { yq[b + n6] = c31.z; } if (n7 < n_cur) { yq[b + n7] = c31.w; }
        }
    } else if (which == 1u) {
        if (m0 < u.m) {
            let b = m0 * n_cur;
            if (n0 < n_cur) { yk[b + n0] = c00.x; } if (n1 < n_cur) { yk[b + n1] = c00.y; }
            if (n2 < n_cur) { yk[b + n2] = c00.z; } if (n3 < n_cur) { yk[b + n3] = c00.w; }
            if (n4 < n_cur) { yk[b + n4] = c01.x; } if (n5 < n_cur) { yk[b + n5] = c01.y; }
            if (n6 < n_cur) { yk[b + n6] = c01.z; } if (n7 < n_cur) { yk[b + n7] = c01.w; }
        }
        if (m1 < u.m) {
            let b = m1 * n_cur;
            if (n0 < n_cur) { yk[b + n0] = c10.x; } if (n1 < n_cur) { yk[b + n1] = c10.y; }
            if (n2 < n_cur) { yk[b + n2] = c10.z; } if (n3 < n_cur) { yk[b + n3] = c10.w; }
            if (n4 < n_cur) { yk[b + n4] = c11.x; } if (n5 < n_cur) { yk[b + n5] = c11.y; }
            if (n6 < n_cur) { yk[b + n6] = c11.z; } if (n7 < n_cur) { yk[b + n7] = c11.w; }
        }
        if (m2 < u.m) {
            let b = m2 * n_cur;
            if (n0 < n_cur) { yk[b + n0] = c20.x; } if (n1 < n_cur) { yk[b + n1] = c20.y; }
            if (n2 < n_cur) { yk[b + n2] = c20.z; } if (n3 < n_cur) { yk[b + n3] = c20.w; }
            if (n4 < n_cur) { yk[b + n4] = c21.x; } if (n5 < n_cur) { yk[b + n5] = c21.y; }
            if (n6 < n_cur) { yk[b + n6] = c21.z; } if (n7 < n_cur) { yk[b + n7] = c21.w; }
        }
        if (m3 < u.m) {
            let b = m3 * n_cur;
            if (n0 < n_cur) { yk[b + n0] = c30.x; } if (n1 < n_cur) { yk[b + n1] = c30.y; }
            if (n2 < n_cur) { yk[b + n2] = c30.z; } if (n3 < n_cur) { yk[b + n3] = c30.w; }
            if (n4 < n_cur) { yk[b + n4] = c31.x; } if (n5 < n_cur) { yk[b + n5] = c31.y; }
            if (n6 < n_cur) { yk[b + n6] = c31.z; } if (n7 < n_cur) { yk[b + n7] = c31.w; }
        }
    } else {
        if (m0 < u.m) {
            let b = m0 * n_cur;
            if (n0 < n_cur) { yv[b + n0] = c00.x; } if (n1 < n_cur) { yv[b + n1] = c00.y; }
            if (n2 < n_cur) { yv[b + n2] = c00.z; } if (n3 < n_cur) { yv[b + n3] = c00.w; }
            if (n4 < n_cur) { yv[b + n4] = c01.x; } if (n5 < n_cur) { yv[b + n5] = c01.y; }
            if (n6 < n_cur) { yv[b + n6] = c01.z; } if (n7 < n_cur) { yv[b + n7] = c01.w; }
        }
        if (m1 < u.m) {
            let b = m1 * n_cur;
            if (n0 < n_cur) { yv[b + n0] = c10.x; } if (n1 < n_cur) { yv[b + n1] = c10.y; }
            if (n2 < n_cur) { yv[b + n2] = c10.z; } if (n3 < n_cur) { yv[b + n3] = c10.w; }
            if (n4 < n_cur) { yv[b + n4] = c11.x; } if (n5 < n_cur) { yv[b + n5] = c11.y; }
            if (n6 < n_cur) { yv[b + n6] = c11.z; } if (n7 < n_cur) { yv[b + n7] = c11.w; }
        }
        if (m2 < u.m) {
            let b = m2 * n_cur;
            if (n0 < n_cur) { yv[b + n0] = c20.x; } if (n1 < n_cur) { yv[b + n1] = c20.y; }
            if (n2 < n_cur) { yv[b + n2] = c20.z; } if (n3 < n_cur) { yv[b + n3] = c20.w; }
            if (n4 < n_cur) { yv[b + n4] = c21.x; } if (n5 < n_cur) { yv[b + n5] = c21.y; }
            if (n6 < n_cur) { yv[b + n6] = c21.z; } if (n7 < n_cur) { yv[b + n7] = c21.w; }
        }
        if (m3 < u.m) {
            let b = m3 * n_cur;
            if (n0 < n_cur) { yv[b + n0] = c30.x; } if (n1 < n_cur) { yv[b + n1] = c30.y; }
            if (n2 < n_cur) { yv[b + n2] = c30.z; } if (n3 < n_cur) { yv[b + n3] = c30.w; }
            if (n4 < n_cur) { yv[b + n4] = c31.x; } if (n5 < n_cur) { yv[b + n5] = c31.y; }
            if (n6 < n_cur) { yv[b + n6] = c31.z; } if (n7 < n_cur) { yv[b + n7] = c31.w; }
        }
    }
}
"#;

/// Register-blocked 64x64x16 tiled GEMM for f32 weights (`k % 4 == 0`, exact f32 accumulation).
pub const MATMUL_TILED_F32_64X64_WGSL: &str = r#"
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
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> tile_x: array<array<f32, 65>, 16>;
var<workgroup> tile_w: array<array<f32, 65>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let n_tiles = (u.n_chunk + 63u) / 64u;
    let tile_id = wg.y * u.grid_x + wg.x;
    let tm = tile_id / n_tiles;
    let tn = tile_id - tm * n_tiles;

    let k_v4 = u.k >> 2u;
    let num_ktiles = (u.k + 15u) >> 4u;

    let lr = tid >> 2u;
    let lc4 = tid & 3u;
    let lc = lc4 << 2u;
    let gm_load = tm * 64u + lr;
    let gn_load = tn * 64u + lr;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var kt = 0u; kt < num_ktiles; kt++) {
        let k_base4 = (kt << 2u) + lc4;
        if (k_base4 < k_v4 && gm_load < u.m) {
            let xv = x[gm_load * k_v4 + k_base4];
            tile_x[lc][lr] = xv.x;
            tile_x[lc + 1u][lr] = xv.y;
            tile_x[lc + 2u][lr] = xv.z;
            tile_x[lc + 3u][lr] = xv.w;
        } else {
            tile_x[lc][lr] = 0.0;
            tile_x[lc + 1u][lr] = 0.0;
            tile_x[lc + 2u][lr] = 0.0;
            tile_x[lc + 3u][lr] = 0.0;
        }
        if (k_base4 < k_v4 && gn_load < u.n_chunk) {
            let wv = w[gn_load * k_v4 + k_base4];
            tile_w[lc][lr] = wv.x;
            tile_w[lc + 1u][lr] = wv.y;
            tile_w[lc + 2u][lr] = wv.z;
            tile_w[lc + 3u][lr] = wv.w;
        } else {
            tile_w[lc][lr] = 0.0;
            tile_w[lc + 1u][lr] = 0.0;
            tile_w[lc + 2u][lr] = 0.0;
            tile_w[lc + 3u][lr] = 0.0;
        }
        workgroupBarrier();

        for (var t = 0u; t < 16u; t++) {
            let a = vec4<f32>(
                tile_x[t][ly],
                tile_x[t][ly + 16u],
                tile_x[t][ly + 32u],
                tile_x[t][ly + 48u],
            );
            let b = vec4<f32>(
                tile_w[t][lx],
                tile_w[t][lx + 16u],
                tile_w[t][lx + 32u],
                tile_w[t][lx + 48u],
            );
            acc0 = fma(vec4<f32>(a.x), b, acc0);
            acc1 = fma(vec4<f32>(a.y), b, acc1);
            acc2 = fma(vec4<f32>(a.z), b, acc2);
            acc3 = fma(vec4<f32>(a.w), b, acc3);
        }
        workgroupBarrier();
    }

    let n0 = tn * 64u + lx;
    let n1 = n0 + 16u;
    let n2 = n0 + 32u;
    let n3 = n0 + 48u;
    var b0: f32 = 0.0;
    var b1: f32 = 0.0;
    var b2: f32 = 0.0;
    var b3: f32 = 0.0;
    if (u.has_bias != 0u) {
        if (n0 < u.n_chunk) { b0 = bias[u.col_offset + n0]; }
        if (n1 < u.n_chunk) { b1 = bias[u.col_offset + n1]; }
        if (n2 < u.n_chunk) { b2 = bias[u.col_offset + n2]; }
        if (n3 < u.n_chunk) { b3 = bias[u.col_offset + n3]; }
    }
    let bv = vec4<f32>(b0, b1, b2, b3);
    let m0 = tm * 64u + ly;
    let m1 = m0 + 16u;
    let m2 = m0 + 32u;
    let m3 = m0 + 48u;

    if (m0 < u.m) {
        let v = acc0 + bv;
        let row_base = m0 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    if (m1 < u.m) {
        let v = acc1 + bv;
        let row_base = m1 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    if (m2 < u.m) {
        let v = acc2 + bv;
        let row_base = m2 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
    if (m3 < u.m) {
        let v = acc3 + bv;
        let row_base = m3 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[row_base + n0] = v.x; }
        if (n1 < u.n_chunk) { y[row_base + n1] = v.y; }
        if (n2 < u.n_chunk) { y[row_base + n2] = v.z; }
        if (n3 < u.n_chunk) { y[row_base + n3] = v.w; }
    }
}
"#;

/// Register-blocked 64x32x32 tiled GEMM for MLC `q4f32_1` weights (`k % 32 == 0`).
/// Uses 12.25 KiB shared memory (`tile_x[32][65]`, `tile_w[32][33]`) and reuses each dequantized
/// 32x32 weight group across 64 rows of `X` (2x arithmetic reuse vs 32x32).
pub const MATMUL_TILED_Q4F32_64X32_WGSL: &str = r#"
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

var<workgroup> tile_x: array<array<f32, 65>, 32>;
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

    let k_v4 = u.k >> 2u;
    let k_words = u.k >> 3u;
    let num_groups = u.k >> 5u;

    // 256 threads load 64x32 X = 512 vec4<f32>s -> 2 vec4s per thread (rows xr0, xr1)
    let xr0 = tid >> 3u;       // 0..32
    let xr1 = xr0 + 32u;       // 32..64
    let xc4 = tid & 7u;        // 0..8
    let xc = xc4 << 2u;        // 0..28
    let gm0 = tm * 64u + xr0;
    let gm1 = tm * 64u + xr1;

    // First 128 threads load & dequantize 32x32 W = 128 u32 words (8 nibbles each)
    let wr = tid >> 2u;        // 0..32
    let wi = tid & 3u;         // 0..4
    let wc = wi << 3u;         // 0, 8, 16, 24
    let gn = tn * 32u + wr;

    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);
    var acc2 = vec2<f32>(0.0);
    var acc3 = vec2<f32>(0.0);

    for (var g = 0u; g < num_groups; g++) {
        let x_col4 = (g << 3u) + xc4;
        if (gm0 < u.m) {
            let xv = x[gm0 * k_v4 + x_col4];
            tile_x[xc][xr0] = xv.x;
            tile_x[xc + 1u][xr0] = xv.y;
            tile_x[xc + 2u][xr0] = xv.z;
            tile_x[xc + 3u][xr0] = xv.w;
        } else {
            tile_x[xc][xr0] = 0.0;
            tile_x[xc + 1u][xr0] = 0.0;
            tile_x[xc + 2u][xr0] = 0.0;
            tile_x[xc + 3u][xr0] = 0.0;
        }
        if (gm1 < u.m) {
            let xv = x[gm1 * k_v4 + x_col4];
            tile_x[xc][xr1] = xv.x;
            tile_x[xc + 1u][xr1] = xv.y;
            tile_x[xc + 2u][xr1] = xv.z;
            tile_x[xc + 3u][xr1] = xv.w;
        } else {
            tile_x[xc][xr1] = 0.0;
            tile_x[xc + 1u][xr1] = 0.0;
            tile_x[xc + 2u][xr1] = 0.0;
            tile_x[xc + 3u][xr1] = 0.0;
        }

        if (tid < 128u) {
            if (gn < u.n_chunk) {
                let word = w[gn * k_words + (g << 2u) + wi];
                let s = scales[gn * num_groups + g];
                tile_w[wc][wr] = (f32(word & 15u) - 7.0) * s;
                tile_w[wc + 1u][wr] = (f32((word >> 4u) & 15u) - 7.0) * s;
                tile_w[wc + 2u][wr] = (f32((word >> 8u) & 15u) - 7.0) * s;
                tile_w[wc + 3u][wr] = (f32((word >> 12u) & 15u) - 7.0) * s;
                tile_w[wc + 4u][wr] = (f32((word >> 16u) & 15u) - 7.0) * s;
                tile_w[wc + 5u][wr] = (f32((word >> 20u) & 15u) - 7.0) * s;
                tile_w[wc + 6u][wr] = (f32((word >> 24u) & 15u) - 7.0) * s;
                tile_w[wc + 7u][wr] = (f32((word >> 28u) & 15u) - 7.0) * s;
            } else {
                tile_w[wc][wr] = 0.0;
                tile_w[wc + 1u][wr] = 0.0;
                tile_w[wc + 2u][wr] = 0.0;
                tile_w[wc + 3u][wr] = 0.0;
                tile_w[wc + 4u][wr] = 0.0;
                tile_w[wc + 5u][wr] = 0.0;
                tile_w[wc + 6u][wr] = 0.0;
                tile_w[wc + 7u][wr] = 0.0;
            }
        }
        workgroupBarrier();

        for (var t = 0u; t < 32u; t++) {
            let a = vec4<f32>(
                tile_x[t][ly],
                tile_x[t][ly + 16u],
                tile_x[t][ly + 32u],
                tile_x[t][ly + 48u],
            );
            let b = vec2<f32>(tile_w[t][lx], tile_w[t][lx + 16u]);
            acc0 = fma(vec2<f32>(a.x), b, acc0);
            acc1 = fma(vec2<f32>(a.y), b, acc1);
            acc2 = fma(vec2<f32>(a.z), b, acc2);
            acc3 = fma(vec2<f32>(a.w), b, acc3);
        }
        workgroupBarrier();
    }

    let n0 = tn * 32u + lx;
    let n1 = n0 + 16u;
    var b0: f32 = 0.0;
    var b1: f32 = 0.0;
    if (u.has_bias != 0u) {
        if (n0 < u.n_chunk) { b0 = bias[u.col_offset + n0]; }
        if (n1 < u.n_chunk) { b1 = bias[u.col_offset + n1]; }
    }
    let bv = vec2<f32>(b0, b1);
    let m0 = tm * 64u + ly;
    let m1 = m0 + 16u;
    let m2 = m0 + 32u;
    let m3 = m0 + 48u;

    if (m0 < u.m) {
        let v = acc0 + bv;
        let rb = m0 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[rb + n0] = v.x; }
        if (n1 < u.n_chunk) { y[rb + n1] = v.y; }
    }
    if (m1 < u.m) {
        let v = acc1 + bv;
        let rb = m1 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[rb + n0] = v.x; }
        if (n1 < u.n_chunk) { y[rb + n1] = v.y; }
    }
    if (m2 < u.m) {
        let v = acc2 + bv;
        let rb = m2 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[rb + n0] = v.x; }
        if (n1 < u.n_chunk) { y[rb + n1] = v.y; }
    }
    if (m3 < u.m) {
        let v = acc3 + bv;
        let rb = m3 * u.n_total + u.col_offset;
        if (n0 < u.n_chunk) { y[rb + n0] = v.x; }
        if (n1 < u.n_chunk) { y[rb + n1] = v.y; }
    }
}
"#;

/// Vectorized 2-row-per-warp packed-f16 GEMV (`k % 8 == 0`) using `vec4<u32>` / `vec4<f32>`
/// 128-bit coalesced loads and portable shared-memory reduction (works on every WebGPU device).
/// Workgroup `(32, 4, 1)` computes 8 output rows per workgroup (reusing `x` in registers across 2 rows).
pub const MATMUL_GEMV_F16_VEC4_WGSL: &str = r#"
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

var<workgroup> partials0: array<array<f32, 32>, 4>;
var<workgroup> partials1: array<array<f32, 32>, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_groups = (u.n_chunk + 7u) / 8u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 8u + lid.y * 2u;
    let row1 = row0 + 1u;
    let tid = lid.x;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_q = u.k >> 3u;
        let x_base = m_idx * (u.k >> 2u);
        let w_base0 = row0 * k_q;
        let has_r1 = row1 < u.n_chunk;
        let w_base1 = select(w_base0, row1 * k_q, has_r1);

        var q = tid;
        while (q < k_q) {
            let x0 = x[x_base + (q << 1u)];
            let x1 = x[x_base + (q << 1u) + 1u];

            let wv0 = w[w_base0 + q];
            let a0 = unpack2x16float(wv0.x);
            let b0 = unpack2x16float(wv0.y);
            let c0 = unpack2x16float(wv0.z);
            let d0 = unpack2x16float(wv0.w);
            acc0 += dot(x0, vec4<f32>(a0.x, a0.y, b0.x, b0.y))
                  + dot(x1, vec4<f32>(c0.x, c0.y, d0.x, d0.y));

            if (has_r1) {
                let wv1 = w[w_base1 + q];
                let a1 = unpack2x16float(wv1.x);
                let b1 = unpack2x16float(wv1.y);
                let c1 = unpack2x16float(wv1.z);
                let d1 = unpack2x16float(wv1.w);
                acc1 += dot(x0, vec4<f32>(a1.x, a1.y, b1.x, b1.y))
                      + dot(x1, vec4<f32>(c1.x, c1.y, d1.x, d1.y));
            }
            q += 32u;
        }
    }
    partials0[lid.y][tid] = acc0;
    partials1[lid.y][tid] = acc1;
    workgroupBarrier();

    if (tid < 16u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 16u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 16u];
    }
    workgroupBarrier();
    if (tid < 8u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 8u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 8u];
    }
    workgroupBarrier();
    if (tid < 4u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 4u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 4u];
    }
    workgroupBarrier();
    if (tid < 2u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 2u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 2u];
    }
    workgroupBarrier();

    if (tid == 0u && m_idx < u.m) {
        if (row0 < u.n_chunk) {
            var v0 = partials0[lid.y][0] + partials0[lid.y][1];
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            y[m_idx * u.n_total + u.col_offset + row0] = v0;
        }
        if (row1 < u.n_chunk) {
            var v1 = partials1[lid.y][0] + partials1[lid.y][1];
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            y[m_idx * u.n_total + u.col_offset + row1] = v1;
        }
    }
}
"#;

/// Subgroup-accelerated 2-row-per-warp packed-f16 GEMV (`k % 8 == 0`) safe for any subgroup size
/// `<= 64` (Apple=32, NVIDIA=32, AMD=32/64, Intel=8/16/32, Mali=16, Adreno=64).
/// Workgroup `(64, 2, 1)` computes 4 output rows per workgroup with a single barrier.
pub const MATMUL_GEMV_F16_SG64_BODY: &str = r#"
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
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 4u + rp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_q = u.k >> 3u;
        let x_base = m_idx * (u.k >> 2u);
        let w_base0 = row0 * k_q;
        let has_r1 = row1 < u.n_chunk;
        let w_base1 = select(w_base0, row1 * k_q, has_r1);

        var q = tid;
        while (q < k_q) {
            let x0 = x[x_base + (q << 1u)];
            let x1 = x[x_base + (q << 1u) + 1u];

            let wv0 = w[w_base0 + q];
            let a0 = unpack2x16float(wv0.x);
            let b0 = unpack2x16float(wv0.y);
            let c0 = unpack2x16float(wv0.z);
            let d0 = unpack2x16float(wv0.w);
            acc0 += dot(x0, vec4<f32>(a0.x, a0.y, b0.x, b0.y))
                  + dot(x1, vec4<f32>(c0.x, c0.y, d0.x, d0.y));

            if (has_r1) {
                let wv1 = w[w_base1 + q];
                let a1 = unpack2x16float(wv1.x);
                let b1 = unpack2x16float(wv1.y);
                let c1 = unpack2x16float(wv1.z);
                let d1 = unpack2x16float(wv1.w);
                acc1 += dot(x0, vec4<f32>(a1.x, a1.y, b1.x, b1.y))
                      + dot(x1, vec4<f32>(c1.x, c1.y, d1.x, d1.y));
            }
            q += 64u;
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

    if (tid == 0u && m_idx < u.m) {
        let n_sg = 64u / sg_size;
        if (row0 < u.n_chunk) {
            var v0: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v0 += partials0[rp][s]; }
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            y[m_idx * u.n_total + u.col_offset + row0] = v0;
        }
        if (row1 < u.n_chunk) {
            var v1: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v1 += partials1[rp][s]; }
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            y[m_idx * u.n_total + u.col_offset + row1] = v1;
        }
    }
}
"#;

/// Hardware `shader-f16` + `subgroups` 2-row-per-warp GEMV (`k % 4 == 0`, subgroup size `<= 64`).
/// 100% coalesced contiguous `vec4<f16>` loads with `f32` accumulation and optional fused epilogue
/// (`epilogue_mode`: 0 = store, 1 = residual `+=`, 2 = `gelu_erf`, 3 = `gelu_tanh`).
pub const MATMUL_GEMV_F16_HW_SG64_BODY: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> partials0: array<array<f32, 16>, 2>;
var<workgroup> partials1: array<array<f32, 16>, 2>;

fn gemv_epilogue(v: f32, idx: u32) -> f32 {
    if (u.epilogue_mode == 1u) {
        return y[idx] + v;
    } else if (u.epilogue_mode == 2u) {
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

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let rp = lid.x >> 6u;
    let tid = lid.x & 63u;
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 4u + rp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < u.n_chunk);

        var q = tid;
        while (q + 64u < k_v4) {
            let x0 = x[x_base + q];
            let x1 = x[x_base + q + 64u];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q])) + dot(x1, vec4<f32>(w[w_base0 + q + 64u]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q])) + dot(x1, vec4<f32>(w[w_base1 + q + 64u]));
            q += 128u;
        }
        if (q < k_v4) {
            let x0 = x[x_base + q];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q]));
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

    if (tid == 0u && m_idx < u.m) {
        let n_sg = 64u / sg_size;
        let y_base = m_idx * u.n_total + u.col_offset;
        if (row0 < u.n_chunk) {
            var v0: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v0 += partials0[rp][s]; }
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            let idx0 = y_base + row0;
            y[idx0] = gemv_epilogue(v0, idx0);
        }
        if (row1 < u.n_chunk) {
            var v1: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v1 += partials1[rp][s]; }
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            let idx1 = y_base + row1;
            y[idx1] = gemv_epilogue(v1, idx1);
        }
    }
}
"#;

/// Zero-barrier hardware `shader-f16` + `subgroups` 4-row-per-warp GEMV for exact 32-lane warps
/// (Apple Silicon, NVIDIA). 1D `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG:
/// 100% coalesced contiguous 256-byte warp loads (`q`, `q+32`), 4x `x` register reuse, ZERO branches
/// in the hot loop, ZERO barriers, and optional fused epilogue (`+= resid`, `gelu_erf`, `gelu_tanh`).
pub const MATMUL_GEMV_F16_HW_SG32_BODY: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn gemv_epilogue(v: f32, idx: u32) -> f32 {
    if (u.epilogue_mode == 1u) {
        return y[idx] + v;
    } else if (u.epilogue_mode == 2u) {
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
    let n_groups = (u.n_chunk + 7u) / 8u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < u.n_chunk);
        let w_base2 = select(w_base0, row2 * k_v4, row2 < u.n_chunk);
        let w_base3 = select(w_base0, row3 * k_v4, row3 < u.n_chunk);

        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = x[x_base + q];
            let x1 = x[x_base + q + 32u];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q])) + dot(x1, vec4<f32>(w[w_base0 + q + 32u]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q])) + dot(x1, vec4<f32>(w[w_base1 + q + 32u]));
            acc2 += dot(x0, vec4<f32>(w[w_base2 + q])) + dot(x1, vec4<f32>(w[w_base2 + q + 32u]));
            acc3 += dot(x0, vec4<f32>(w[w_base3 + q])) + dot(x1, vec4<f32>(w[w_base3 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = x[x_base + q];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q]));
            acc2 += dot(x0, vec4<f32>(w[w_base2 + q]));
            acc3 += dot(x0, vec4<f32>(w[w_base3 + q]));
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);

    if (tid == 0u && m_idx < u.m) {
        let y_base = m_idx * u.n_total + u.col_offset;
        if (row0 < u.n_chunk) {
            var v0 = s0;
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            let idx0 = y_base + row0;
            y[idx0] = gemv_epilogue(v0, idx0);
        }
        if (row1 < u.n_chunk) {
            var v1 = s1;
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            let idx1 = y_base + row1;
            y[idx1] = gemv_epilogue(v1, idx1);
        }
        if (row2 < u.n_chunk) {
            var v2 = s2;
            if (u.has_bias != 0u) { v2 += bias[u.col_offset + row2]; }
            let idx2 = y_base + row2;
            y[idx2] = gemv_epilogue(v2, idx2);
        }
        if (row3 < u.n_chunk) {
            var v3 = s3;
            if (u.has_bias != 0u) { v3 += bias[u.col_offset + row3]; }
            let idx3 = y_base + row3;
            y[idx3] = gemv_epilogue(v3, idx3);
        }
    }
}
"#;

/// High-occupancy small-N (`n <= 2048`, e.g. `o_proj`/`down_proj`/`out_proj`) zero-barrier
/// hardware `shader-f16` + `subgroups` 2-row-per-warp GEMV. 1D `@workgroup_size(64, 1, 1)` =
/// 2 warps × 2 rows = 4 rows/WG (2x more WGs across GPU cores + lower register pressure than 8 rows/WG).
pub const MATMUL_GEMV_F16_HW_SG32_N4_BODY: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn gemv_epilogue(v: f32, idx: u32) -> f32 {
    if (u.epilogue_mode == 1u) {
        return y[idx] + v;
    } else if (u.epilogue_mode == 2u) {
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
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 4u + warp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < u.n_chunk);

        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = x[x_base + q];
            let x1 = x[x_base + q + 32u];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q])) + dot(x1, vec4<f32>(w[w_base0 + q + 32u]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q])) + dot(x1, vec4<f32>(w[w_base1 + q + 32u]));
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = x[x_base + q];
            acc0 += dot(x0, vec4<f32>(w[w_base0 + q]));
            acc1 += dot(x0, vec4<f32>(w[w_base1 + q]));
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);

    if (tid == 0u && m_idx < u.m) {
        let y_base = m_idx * u.n_total + u.col_offset;
        if (row0 < u.n_chunk) {
            var v0 = s0;
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            let idx0 = y_base + row0;
            y[idx0] = gemv_epilogue(v0, idx0);
        }
        if (row1 < u.n_chunk) {
            var v1 = s1;
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            let idx1 = y_base + row1;
            y[idx1] = gemv_epilogue(v1, idx1);
        }
    }
}
"#;

/// Vectorized 2-row-per-warp f32 GEMV (`k % 4 == 0`, portable core WGSL).
pub const MATMUL_GEMV_F32_VEC4_WGSL: &str = r#"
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
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

var<workgroup> partials0: array<array<f32, 32>, 4>;
var<workgroup> partials1: array<array<f32, 32>, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_groups = (u.n_chunk + 7u) / 8u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 8u + lid.y * 2u;
    let row1 = row0 + 1u;
    let tid = lid.x;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let has_r1 = row1 < u.n_chunk;
        let w_base1 = select(w_base0, row1 * k_v4, has_r1);

        var q = tid;
        while (q < k_v4) {
            let xv = x[x_base + q];
            acc0 += dot(xv, w[w_base0 + q]);
            if (has_r1) {
                acc1 += dot(xv, w[w_base1 + q]);
            }
            q += 32u;
        }
    }
    partials0[lid.y][tid] = acc0;
    partials1[lid.y][tid] = acc1;
    workgroupBarrier();

    if (tid < 16u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 16u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 16u];
    }
    workgroupBarrier();
    if (tid < 8u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 8u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 8u];
    }
    workgroupBarrier();
    if (tid < 4u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 4u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 4u];
    }
    workgroupBarrier();
    if (tid < 2u) {
        partials0[lid.y][tid] += partials0[lid.y][tid + 2u];
        partials1[lid.y][tid] += partials1[lid.y][tid + 2u];
    }
    workgroupBarrier();

    if (tid == 0u && m_idx < u.m) {
        if (row0 < u.n_chunk) {
            var v0 = partials0[lid.y][0] + partials0[lid.y][1];
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            y[m_idx * u.n_total + u.col_offset + row0] = v0;
        }
        if (row1 < u.n_chunk) {
            var v1 = partials1[lid.y][0] + partials1[lid.y][1];
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            y[m_idx * u.n_total + u.col_offset + row1] = v1;
        }
    }
}
"#;

/// Subgroup-accelerated 2-row-per-warp f32 GEMV (`k % 4 == 0`, subgroup size `<= 64`).
pub const MATMUL_GEMV_F32_SG64_BODY: &str = r#"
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
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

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
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 4u + rp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let has_r1 = row1 < u.n_chunk;
        let w_base1 = select(w_base0, row1 * k_v4, has_r1);

        var q = tid;
        while (q < k_v4) {
            let xv = x[x_base + q];
            acc0 += dot(xv, w[w_base0 + q]);
            if (has_r1) {
                acc1 += dot(xv, w[w_base1 + q]);
            }
            q += 64u;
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

    if (tid == 0u && m_idx < u.m) {
        let n_sg = 64u / sg_size;
        if (row0 < u.n_chunk) {
            var v0: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v0 += partials0[rp][s]; }
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            y[m_idx * u.n_total + u.col_offset + row0] = v0;
        }
        if (row1 < u.n_chunk) {
            var v1: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v1 += partials1[rp][s]; }
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            y[m_idx * u.n_total + u.col_offset + row1] = v1;
        }
    }
}
"#;

/// Subgroup-accelerated 2-row-per-warp MLC `q4f32_1` GEMV (`k % 32 == 0`, subgroup size `<= 64`).
/// Loads each 32-element `X` slice once and multiplies two quantized rows with 1-barrier subgroup reduction.
pub const MATMUL_GEMV_Q4F32_SG64_BODY: &str = r#"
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

var<workgroup> partials0: array<array<f32, 16>, 2>;
var<workgroup> partials1: array<array<f32, 16>, 2>;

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

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let rp = lid.x >> 6u;
    let tid = lid.x & 63u;
    let n_groups = (u.n_chunk + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 4u + rp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let n_qgroups = u.k >> 5u;
        let x_vec_base = m_idx * (u.k >> 2u);
        let w_base0 = row0 * n_qgroups;
        let has_r1 = row1 < u.n_chunk;
        let w_base1 = select(w_base0, row1 * n_qgroups, has_r1);

        var g = tid;
        while (g < n_qgroups) {
            let xb = x_vec_base + (g << 3u);
            let x0 = x[xb];
            let x1 = x[xb + 1u];
            let x2 = x[xb + 2u];
            let x3 = x[xb + 3u];
            let x4 = x[xb + 4u];
            let x5 = x[xb + 5u];
            let x6 = x[xb + 6u];
            let x7 = x[xb + 7u];

            let w0 = w[w_base0 + g];
            let s0 = scales[w_base0 + g];
            var gd0 = unpack_dot8(w0.x, x0, x1);
            gd0 += unpack_dot8(w0.y, x2, x3);
            gd0 += unpack_dot8(w0.z, x4, x5);
            gd0 += unpack_dot8(w0.w, x6, x7);
            acc0 = fma(gd0, s0, acc0);

            if (has_r1) {
                let w1 = w[w_base1 + g];
                let s1 = scales[w_base1 + g];
                var gd1 = unpack_dot8(w1.x, x0, x1);
                gd1 += unpack_dot8(w1.y, x2, x3);
                gd1 += unpack_dot8(w1.z, x4, x5);
                gd1 += unpack_dot8(w1.w, x6, x7);
                acc1 = fma(gd1, s1, acc1);
            }
            g += 64u;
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

    if (tid == 0u && m_idx < u.m) {
        let n_sg = 64u / sg_size;
        if (row0 < u.n_chunk) {
            var v0: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v0 += partials0[rp][s]; }
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            y[m_idx * u.n_total + u.col_offset + row0] = v0;
        }
        if (row1 < u.n_chunk) {
            var v1: f32 = 0.0;
            for (var s = 0u; s < n_sg; s++) { v1 += partials1[rp][s]; }
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            y[m_idx * u.n_total + u.col_offset + row1] = v1;
        }
    }
}
"#;

/// Pure-register unrolled Recurrent Gated Delta Rule specialized for `d_k == 128` (Qwen3.5, Olmicro).
///
/// Uses 8 explicit `vec4<f32>` register variables (`r0..r7`, never dynamically indexed, so Metal /
/// Vulkan / Tint keep all 32 state floats per thread in hardware registers with zero stack spill),
/// 128 workgroups on Qwen3.5 (`16 heads * 8 v-blocks`), and only 3 barriers per token.
pub const DELTANET_RULE_DK128_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    n_v_blocks: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read> decay: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_o: array<f32>;

var<workgroup> smem_q: array<vec4<f32>, 32>;
var<workgroup> smem_k: array<vec4<f32>, 32>;
var<workgroup> smem_kv: array<array<f32, 16>, 4>;
var<workgroup> smem_o: array<array<f32, 16>, 4>;

@compute @workgroup_size(16, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_v_heads * u.n_v_blocks;
    if (job >= total_jobs) { return; }

    let v_blk = job % u.n_v_blocks;
    let head_job = job / u.n_v_blocks;
    let hv = head_job % u.n_v_heads;
    let b = head_job / u.n_v_heads;
    let rep = u.n_v_heads / u.n_k_heads;
    let hk = hv / rep;

    let j_local = lid.x;
    let k_slice = lid.y;
    let tid = k_slice * 16u + j_local;
    let j = v_blk * 16u + j_local;
    let j_valid = j < u.d_v;

    let c4_base = k_slice * 8u;   // 0, 8, 16, 24 (in vec4 units)
    let c_base = k_slice * 32u;   // 0, 32, 64, 96 (in scalar units)
    let dv = u.d_v;
    let s_base = head_job * 128u * dv + c_base * dv + j;

    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);
    var r3 = vec4<f32>(0.0);
    var r4 = vec4<f32>(0.0);
    var r5 = vec4<f32>(0.0);
    var r6 = vec4<f32>(0.0);
    var r7 = vec4<f32>(0.0);
    if (j_valid) {
        r0 = vec4<f32>(state[s_base], state[s_base + dv], state[s_base + 2u * dv], state[s_base + 3u * dv]);
        r1 = vec4<f32>(state[s_base + 4u * dv], state[s_base + 5u * dv], state[s_base + 6u * dv], state[s_base + 7u * dv]);
        r2 = vec4<f32>(state[s_base + 8u * dv], state[s_base + 9u * dv], state[s_base + 10u * dv], state[s_base + 11u * dv]);
        r3 = vec4<f32>(state[s_base + 12u * dv], state[s_base + 13u * dv], state[s_base + 14u * dv], state[s_base + 15u * dv]);
        r4 = vec4<f32>(state[s_base + 16u * dv], state[s_base + 17u * dv], state[s_base + 18u * dv], state[s_base + 19u * dv]);
        r5 = vec4<f32>(state[s_base + 20u * dv], state[s_base + 21u * dv], state[s_base + 22u * dv], state[s_base + 23u * dv]);
        r6 = vec4<f32>(state[s_base + 24u * dv], state[s_base + 25u * dv], state[s_base + 26u * dv], state[s_base + 27u * dv]);
        r7 = vec4<f32>(state[s_base + 28u * dv], state[s_base + 29u * dv], state[s_base + 30u * dv], state[s_base + 31u * dv]);
    }

    for (var t = 0u; t < u.seq_len; t++) {
        let qk4_base = ((b * u.seq_len + t) * u.n_k_heads + hk) * 32u;
        if (tid < 32u) {
            smem_q[tid] = q[qk4_base + tid];
            smem_k[tid] = k[qk4_base + tid];
        }
        workgroupBarrier();

        let bd_idx = (b * u.seq_len + t) * u.n_v_heads + hv;
        let dec = exp(decay[bd_idx]);
        let bt = beta[bd_idx];
        let v_base = bd_idx * dv;

        let k0 = smem_k[c4_base];
        let k1 = smem_k[c4_base + 1u];
        let k2 = smem_k[c4_base + 2u];
        let k3 = smem_k[c4_base + 3u];
        let k4 = smem_k[c4_base + 4u];
        let k5 = smem_k[c4_base + 5u];
        let k6 = smem_k[c4_base + 6u];
        let k7 = smem_k[c4_base + 7u];

        let q0 = smem_q[c4_base];
        let q1 = smem_q[c4_base + 1u];
        let q2 = smem_q[c4_base + 2u];
        let q3 = smem_q[c4_base + 3u];
        let q4 = smem_q[c4_base + 4u];
        let q5 = smem_q[c4_base + 5u];
        let q6 = smem_q[c4_base + 6u];
        let q7 = smem_q[c4_base + 7u];

        r0 *= dec; r1 *= dec; r2 *= dec; r3 *= dec;
        r4 *= dec; r5 *= dec; r6 *= dec; r7 *= dec;

        let kv_part = dot(k0, r0) + dot(k1, r1) + dot(k2, r2) + dot(k3, r3)
                    + dot(k4, r4) + dot(k5, r5) + dot(k6, r6) + dot(k7, r7);
        smem_kv[k_slice][j_local] = kv_part;
        workgroupBarrier();

        let kv_mem = smem_kv[0][j_local] + smem_kv[1][j_local]
                   + smem_kv[2][j_local] + smem_kv[3][j_local];
        let v_val = select(0.0, v[v_base + j], j_valid);
        let d_v4 = vec4<f32>((v_val - kv_mem) * bt);

        r0 = fma(k0, d_v4, r0);
        r1 = fma(k1, d_v4, r1);
        r2 = fma(k2, d_v4, r2);
        r3 = fma(k3, d_v4, r3);
        r4 = fma(k4, d_v4, r4);
        r5 = fma(k5, d_v4, r5);
        r6 = fma(k6, d_v4, r6);
        r7 = fma(k7, d_v4, r7);

        let o_part = dot(q0, r0) + dot(q1, r1) + dot(q2, r2) + dot(q3, r3)
                   + dot(q4, r4) + dot(q5, r5) + dot(q6, r6) + dot(q7, r7);
        smem_o[k_slice][j_local] = o_part;
        workgroupBarrier();

        if (k_slice == 0u && j_valid) {
            out_o[v_base + j] = smem_o[0][j_local] + smem_o[1][j_local]
                              + smem_o[2][j_local] + smem_o[3][j_local];
        }
    }

    if (j_valid) {
        state[s_base] = r0.x; state[s_base + dv] = r0.y; state[s_base + 2u * dv] = r0.z; state[s_base + 3u * dv] = r0.w;
        state[s_base + 4u * dv] = r1.x; state[s_base + 5u * dv] = r1.y; state[s_base + 6u * dv] = r1.z; state[s_base + 7u * dv] = r1.w;
        state[s_base + 8u * dv] = r2.x; state[s_base + 9u * dv] = r2.y; state[s_base + 10u * dv] = r2.z; state[s_base + 11u * dv] = r2.w;
        state[s_base + 12u * dv] = r3.x; state[s_base + 13u * dv] = r3.y; state[s_base + 14u * dv] = r3.z; state[s_base + 15u * dv] = r3.w;
        state[s_base + 16u * dv] = r4.x; state[s_base + 17u * dv] = r4.y; state[s_base + 18u * dv] = r4.z; state[s_base + 19u * dv] = r4.w;
        state[s_base + 20u * dv] = r5.x; state[s_base + 21u * dv] = r5.y; state[s_base + 22u * dv] = r5.z; state[s_base + 23u * dv] = r5.w;
        state[s_base + 24u * dv] = r6.x; state[s_base + 25u * dv] = r6.y; state[s_base + 26u * dv] = r6.z; state[s_base + 27u * dv] = r6.w;
        state[s_base + 28u * dv] = r7.x; state[s_base + 29u * dv] = r7.y; state[s_base + 30u * dv] = r7.z; state[s_base + 31u * dv] = r7.w;
    }
}
"#;

/// Register-cached, split-`d_v` Recurrent Gated Delta Rule (`d_k <= 128`, 7 storage buffers).
///
/// Splits `d_v` into blocks of 16 columns across workgroups (`batch * n_v_heads * ceil(d_v / 16)`
/// workgroups total for full GPU occupancy) and splits `d_k` across 4 vertical lanes (`16 x 4` =
/// 64 threads). Each thread caches its `<= 32` state elements in registers across the entire
/// sequence `t = 0..seq_len`, reading `state` ONCE before `t = 0` and writing ONCE after
/// `t = seq_len - 1` (eliminating `2 * seq_len` global state sweeps).
/// Uses only 1.25 KiB of workgroup storage and exact `f32` arithmetic.
pub const DELTANET_RULE_REG_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    n_v_blocks: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read> decay: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_o: array<f32>;

var<workgroup> smem_q: array<f32, 128>;
var<workgroup> smem_k: array<f32, 128>;
var<workgroup> smem_red: array<array<f32, 16>, 4>;

@compute @workgroup_size(16, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_v_heads * u.n_v_blocks;
    if (job >= total_jobs) { return; }

    let v_blk = job % u.n_v_blocks;
    let head_job = job / u.n_v_blocks;
    let hv = head_job % u.n_v_heads;
    let b = head_job / u.n_v_heads;
    let rep = u.n_v_heads / u.n_k_heads;
    let hk = hv / rep;

    let j_local = lid.x;
    let k_slice = lid.y;
    let tid = k_slice * 16u + j_local;
    let j = v_blk * 16u + j_local;
    let j_valid = j < u.d_v;

    let k_per_slice = (u.d_k + 3u) >> 2u;
    let c_start = k_slice * k_per_slice;
    let c_end = min(c_start + k_per_slice, u.d_k);
    let c_count = select(0u, c_end - c_start, c_end > c_start);

    let s_base = head_job * u.d_k * u.d_v;
    var s_reg: array<f32, 32>;
    if (j_valid) {
        for (var i = 0u; i < c_count; i++) {
            s_reg[i] = state[s_base + (c_start + i) * u.d_v + j];
        }
    }

    for (var t = 0u; t < u.seq_len; t++) {
        let qk_base = ((b * u.seq_len + t) * u.n_k_heads + hk) * u.d_k;
        var c_load = tid;
        while (c_load < u.d_k) {
            smem_q[c_load] = q[qk_base + c_load];
            smem_k[c_load] = k[qk_base + c_load];
            c_load += 64u;
        }
        workgroupBarrier();

        let bd_idx = (b * u.seq_len + t) * u.n_v_heads + hv;
        let dec = exp(decay[bd_idx]);
        let bt = beta[bd_idx];
        let v_base = bd_idx * u.d_v;

        var kv_part: f32 = 0.0;
        if (j_valid) {
            for (var i = 0u; i < c_count; i++) {
                let s_dec = s_reg[i] * dec;
                s_reg[i] = s_dec;
                kv_part = fma(smem_k[c_start + i], s_dec, kv_part);
            }
        }
        smem_red[k_slice][j_local] = kv_part;
        workgroupBarrier();

        let kv_mem = smem_red[0][j_local] + smem_red[1][j_local]
                   + smem_red[2][j_local] + smem_red[3][j_local];
        let v_val = select(0.0, v[v_base + j], j_valid);
        let delta = (v_val - kv_mem) * bt;
        workgroupBarrier();

        var o_part: f32 = 0.0;
        if (j_valid) {
            for (var i = 0u; i < c_count; i++) {
                let c = c_start + i;
                let s_new = fma(smem_k[c], delta, s_reg[i]);
                s_reg[i] = s_new;
                o_part = fma(smem_q[c], s_new, o_part);
            }
        }
        smem_red[k_slice][j_local] = o_part;
        workgroupBarrier();

        if (k_slice == 0u && j_valid) {
            out_o[v_base + j] = smem_red[0][j_local] + smem_red[1][j_local]
                              + smem_red[2][j_local] + smem_red[3][j_local];
        }
        workgroupBarrier();
    }

    if (j_valid) {
        for (var i = 0u; i < c_count; i++) {
            state[s_base + (c_start + i) * u.d_v + j] = s_reg[i];
        }
    }
}
"#;

/// Vectorized `vec4<f32>` RMSNorm (`dim % 4 == 0`, portable core WGSL) using 64 threads for
/// small rows (`dim <= 512`) or 256 threads for larger rows — faster memory coalescing and fewer
/// barriers than scalar RMSNorm.
pub const RMS_NORM_VEC4_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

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
        let v = x[base + i];
        sum_sq += dot(v, v);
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
    let w_base = (row % max(u.w_rows, 1u)) * dim4;

    i = tid;
    while (i < dim4) {
        var sc = vec4<f32>(1.0);
        if (u.mode == 0u) {
            sc = weight[w_base + i];
        } else if (u.mode == 1u) {
            sc = vec4<f32>(1.0) + weight[w_base + i];
        }
        out[base + i] = x[base + i] * inv_rms * sc;
        i += 64u;
    }
}
"#;

/// Subgroup-accelerated `vec4<f32>` RMSNorm (`dim % 4 == 0`, subgroup size `<= 64`, 1 barrier).
pub const RMS_NORM_VEC4_SG64_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    w_rows: u32,   // weight rows the rows take in turn (0 or 1 = one shared weight)
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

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
        let v = x[base + i];
        sum_sq += dot(v, v);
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
    let w_base = (row % max(u.w_rows, 1u)) * dim4;

    i = tid;
    while (i < dim4) {
        var sc = vec4<f32>(1.0);
        if (u.mode == 0u) {
            sc = weight[w_base + i];
        } else if (u.mode == 1u) {
            sc = vec4<f32>(1.0) + weight[w_base + i];
        }
        out[base + i] = x[base + i] * inv_rms * sc;
        i += 64u;
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` 4-row-per-warp F32 GEMV (`k % 4 == 0`).
/// 1D `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, ZERO barriers.
pub const MATMUL_GEMV_F32_SG32_BODY: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn gemv_epilogue(v: f32, idx: u32) -> f32 {
    if (u.epilogue_mode == 1u) {
        return y[idx] + v;
    } else if (u.epilogue_mode == 2u) {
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
    let n_groups = (u.n_chunk + 7u) / 8u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let k_v4 = u.k >> 2u;
        let x_base = m_idx * k_v4;
        let w_base0 = row0 * k_v4;
        let w_base1 = select(w_base0, row1 * k_v4, row1 < u.n_chunk);
        let w_base2 = select(w_base0, row2 * k_v4, row2 < u.n_chunk);
        let w_base3 = select(w_base0, row3 * k_v4, row3 < u.n_chunk);

        var q = tid;
        while (q + 32u < k_v4) {
            let x0 = x[x_base + q];
            let x1 = x[x_base + q + 32u];
            acc0 += dot(x0, w[w_base0 + q]) + dot(x1, w[w_base0 + q + 32u]);
            acc1 += dot(x0, w[w_base1 + q]) + dot(x1, w[w_base1 + q + 32u]);
            acc2 += dot(x0, w[w_base2 + q]) + dot(x1, w[w_base2 + q + 32u]);
            acc3 += dot(x0, w[w_base3 + q]) + dot(x1, w[w_base3 + q + 32u]);
            q += 64u;
        }
        if (q < k_v4) {
            let x0 = x[x_base + q];
            acc0 += dot(x0, w[w_base0 + q]);
            acc1 += dot(x0, w[w_base1 + q]);
            acc2 += dot(x0, w[w_base2 + q]);
            acc3 += dot(x0, w[w_base3 + q]);
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);

    if (tid == 0u && m_idx < u.m) {
        let y_base = m_idx * u.n_total + u.col_offset;
        if (row0 < u.n_chunk) {
            var v0 = s0;
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            let idx0 = y_base + row0;
            y[idx0] = gemv_epilogue(v0, idx0);
        }
        if (row1 < u.n_chunk) {
            var v1 = s1;
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            let idx1 = y_base + row1;
            y[idx1] = gemv_epilogue(v1, idx1);
        }
        if (row2 < u.n_chunk) {
            var v2 = s2;
            if (u.has_bias != 0u) { v2 += bias[u.col_offset + row2]; }
            let idx2 = y_base + row2;
            y[idx2] = gemv_epilogue(v2, idx2);
        }
        if (row3 < u.n_chunk) {
            var v3 = s3;
            if (u.has_bias != 0u) { v3 += bias[u.col_offset + row3]; }
            let idx3 = y_base + row3;
            y[idx3] = gemv_epilogue(v3, idx3);
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` 2-row-per-warp MLC `q4f32_1` GEMV (`k % 32 == 0`).
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps × 2 rows = 8 rows/WG, ZERO barriers.
pub const MATMUL_GEMV_Q4F32_SG32_BODY: &str = r#"
struct Uniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    epilogue_mode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> scales: array<f32>;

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

fn gemv_epilogue(v: f32, idx: u32) -> f32 {
    if (u.epilogue_mode == 1u) {
        return y[idx] + v;
    } else if (u.epilogue_mode == 2u) {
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

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let n_groups = (u.n_chunk + 7u) / 8u;
    let job = wg.y * u.grid_x + wg.x;
    let m_idx = job / n_groups;
    let row0 = (job - m_idx * n_groups) * 8u + warp * 2u;
    let row1 = row0 + 1u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (m_idx < u.m && row0 < u.n_chunk) {
        let n_qgroups = u.k >> 5u;
        let x_base = m_idx * (u.k >> 2u);
        let w_base0 = row0 * n_qgroups;
        let w_base1 = select(w_base0, row1 * n_qgroups, row1 < u.n_chunk);

        var g = tid;
        while (g < n_qgroups) {
            let xb = x_base + (g << 3u);
            let x0 = x[xb];      let x1 = x[xb + 1u];
            let x2 = x[xb + 2u]; let x3 = x[xb + 3u];
            let x4 = x[xb + 4u]; let x5 = x[xb + 5u];
            let x6 = x[xb + 6u]; let x7 = x[xb + 7u];

            let w0 = w[w_base0 + g];
            let s0 = scales[w_base0 + g];
            var gd0 = unpack_dot8(w0.x, x0, x1);
            gd0 += unpack_dot8(w0.y, x2, x3);
            gd0 += unpack_dot8(w0.z, x4, x5);
            gd0 += unpack_dot8(w0.w, x6, x7);
            acc0 = fma(gd0, s0, acc0);

            let w1 = w[w_base1 + g];
            let s1 = scales[w_base1 + g];
            var gd1 = unpack_dot8(w1.x, x0, x1);
            gd1 += unpack_dot8(w1.y, x2, x3);
            gd1 += unpack_dot8(w1.z, x4, x5);
            gd1 += unpack_dot8(w1.w, x6, x7);
            acc1 = fma(gd1, s1, acc1);

            g += 32u;
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);

    if (tid == 0u && m_idx < u.m) {
        let y_base = m_idx * u.n_total + u.col_offset;
        if (row0 < u.n_chunk) {
            var v0 = s0;
            if (u.has_bias != 0u) { v0 += bias[u.col_offset + row0]; }
            let idx0 = y_base + row0;
            y[idx0] = gemv_epilogue(v0, idx0);
        }
        if (row1 < u.n_chunk) {
            var v1 = s1;
            if (u.has_bias != 0u) { v1 += bias[u.col_offset + row1]; }
            let idx1 = y_base + row1;
            y[idx1] = gemv_epilogue(v1, idx1);
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` `vec4<f32>` RMSNorm (`dim % 4 == 0`).
/// 1 warp = 1 row, ZERO barriers, ZERO shared memory; keeps `x` in registers for `dim <= 1024`
/// (eliminating the second global read of `x`!).
pub const RMS_NORM_VEC4_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    w_rows: u32,   // weight rows the rows take in turn (0 or 1 = one shared weight)
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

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
    let w = (row % max(u.w_rows, 1u)) * dim4;

    if (dim4 <= 256u) {
        // Register-cached fast path (dim <= 1024): read x ONCE!
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum_sq: f32 = 0.0;
        if (tid < dim4)        { r0 = x[base + tid];        sum_sq += dot(r0, r0); }
        if (tid + 32u < dim4)  { r1 = x[base + tid + 32u];  sum_sq += dot(r1, r1); }
        if (tid + 64u < dim4)  { r2 = x[base + tid + 64u];  sum_sq += dot(r2, r2); }
        if (tid + 96u < dim4)  { r3 = x[base + tid + 96u];  sum_sq += dot(r3, r3); }
        if (tid + 128u < dim4) { r4 = x[base + tid + 128u]; sum_sq += dot(r4, r4); }
        if (tid + 160u < dim4) { r5 = x[base + tid + 160u]; sum_sq += dot(r5, r5); }
        if (tid + 192u < dim4) { r6 = x[base + tid + 192u]; sum_sq += dot(r6, r6); }
        if (tid + 224u < dim4) { r7 = x[base + tid + 224u]; sum_sq += dot(r7, r7); }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        if (tid < dim4)        { out[base + tid]        = r0 * inv_rms * load_w(w + tid); }
        if (tid + 32u < dim4)  { out[base + tid + 32u]  = r1 * inv_rms * load_w(w + tid + 32u); }
        if (tid + 64u < dim4)  { out[base + tid + 64u]  = r2 * inv_rms * load_w(w + tid + 64u); }
        if (tid + 96u < dim4)  { out[base + tid + 96u]  = r3 * inv_rms * load_w(w + tid + 96u); }
        if (tid + 128u < dim4) { out[base + tid + 128u] = r4 * inv_rms * load_w(w + tid + 128u); }
        if (tid + 160u < dim4) { out[base + tid + 160u] = r5 * inv_rms * load_w(w + tid + 160u); }
        if (tid + 192u < dim4) { out[base + tid + 192u] = r6 * inv_rms * load_w(w + tid + 192u); }
        if (tid + 224u < dim4) { out[base + tid + 224u] = r7 * inv_rms * load_w(w + tid + 224u); }
    } else {
        var sum_sq: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            let v = x[base + i];
            sum_sq += dot(v, v);
            i += 32u;
        }
        let total = subgroupAdd(sum_sq);
        let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
        i = tid;
        while (i < dim4) {
            out[base + i] = x[base + i] * inv_rms * load_w(w + i);
            i += 32u;
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` `vec4<f32>` LayerNorm (`dim % 4 == 0`).
/// 1 warp = 1 row, ZERO barriers, ZERO shared memory; keeps `x` in registers for `dim <= 1024`.
pub const LAYER_NORM_VEC4_SG32_BODY: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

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

    if (dim4 <= 256u) {
        var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
        var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
        var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
        var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
        var sum: f32 = 0.0;
        let ones = vec4<f32>(1.0);
        if (tid < dim4)        { r0 = x[base + tid];        sum += dot(r0, ones); }
        if (tid + 32u < dim4)  { r1 = x[base + tid + 32u];  sum += dot(r1, ones); }
        if (tid + 64u < dim4)  { r2 = x[base + tid + 64u];  sum += dot(r2, ones); }
        if (tid + 96u < dim4)  { r3 = x[base + tid + 96u];  sum += dot(r3, ones); }
        if (tid + 128u < dim4) { r4 = x[base + tid + 128u]; sum += dot(r4, ones); }
        if (tid + 160u < dim4) { r5 = x[base + tid + 160u]; sum += dot(r5, ones); }
        if (tid + 192u < dim4) { r6 = x[base + tid + 192u]; sum += dot(r6, ones); }
        if (tid + 224u < dim4) { r7 = x[base + tid + 224u]; sum += dot(r7, ones); }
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
        let ones = vec4<f32>(1.0);
        var sum: f32 = 0.0;
        var i = tid;
        while (i < dim4) {
            sum += dot(x[base + i], ones);
            i += 32u;
        }
        let mean = subgroupAdd(sum) * inv_dim;
        let mv = vec4<f32>(mean);
        var var_acc: f32 = 0.0;
        i = tid;
        while (i < dim4) {
            let d = x[base + i] - mv;
            var_acc += dot(d, d);
            i += 32u;
        }
        let inv_std = inverseSqrt(subgroupAdd(var_acc) * inv_dim + u.eps);
        i = tid;
        while (i < dim4) {
            write_ln(base, i, x[base + i], mean, inv_std);
            i += 32u;
        }
    }
}
"#;

/// Zero-barrier exact-32-lane `subgroups` `vec4<f32>` Gated RMSNorm (`dim % 4 == 0`).
/// 1D `@workgroup_size(128, 1, 1)` = 4 warps = 4 rows/WG, ZERO barriers, ZERO shared memory!
/// For `dim <= 128` (Qwen3.5 `d_v = 128`), keeps `x` in 1 `vec4` register per lane (reads `x` ONCE).
pub const RMS_NORM_GATED_VEC4_SG32_BODY: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let lane = lid.x & 31u;
    let wg_id = wg.y * u.grid_x + wg.x;
    let row = wg_id * 4u + warp;
    let is_active = row < u.num_rows;
    let dim4 = u.dim >> 2u;
    let base = row * dim4;

    if (dim4 <= 32u) {
        var xv = vec4<f32>(0.0);
        if (is_active && lane < dim4) {
            xv = x[base + lane];
        }
        let sum_sq = subgroupAdd(dot(xv, xv));
        if (is_active && lane < dim4) {
            let inv_rms = inverseSqrt(sum_sq / f32(u.dim) + u.eps);
            let gv = gate[base + lane];
            let silu_g = gv / (vec4<f32>(1.0) + exp(-gv));
            out[base + lane] = (xv * inv_rms * weight[lane]) * silu_g;
        }
    } else {
        var sum_sq: f32 = 0.0;
        if (is_active) {
            var i = lane;
            while (i < dim4) {
                let xv = x[base + i];
                sum_sq += dot(xv, xv);
                i += 32u;
            }
        }
        let total = subgroupAdd(sum_sq);
        if (is_active) {
            let inv_rms = inverseSqrt(total / f32(u.dim) + u.eps);
            var i = lane;
            while (i < dim4) {
                let gv = gate[base + i];
                let silu_g = gv / (vec4<f32>(1.0) + exp(-gv));
                out[base + i] = (x[base + i] * inv_rms * weight[i]) * silu_g;
                i += 32u;
            }
        }
    }
}
"#;

/// Subgroup-32 Pure-Register Recurrent Gated Delta Rule specialized for `d_k == 128`.
///
/// 1D `@workgroup_size(64, 1, 1)` (2 warps of 32 lanes) maps `j_local` contiguously across 8 lanes
/// and places all 4 `k_slice` lanes (`+0, +8, +16, +24`) inside the SAME warp, reducing `kv_mem`
/// and `out_o` via two `subgroupShuffleXor` ops with ZERO reduction barriers! Double-buffered
/// `smem_q`/`smem_k` (2 KiB) reduces barriers from 3 -> 1 per token!
///
/// Bit 16 of `u.n_v_blocks` (`65536u`) enables fused in-register L2 normalization of `q` (scaled by
/// `1/sqrt(128)`) and `k` during load, eliminating the separate `fast-l2-norm-qk-inplace` dispatch!
/// Bit 17 (`131072u`) does the same for `k` alone, where a bilinear map has made `q` ready.
pub const DELTANET_RULE_DK128_SG32_BODY: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    n_v_blocks_flags: u32, // low 16 bits = n_v_blocks, bit 16 = L2-normalize q and k, bit 17 = k only
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read> decay: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_o: array<f32>;

var<workgroup> smem_q: array<array<vec4<f32>, 32>, 2>;
var<workgroup> smem_k: array<array<vec4<f32>, 32>, 2>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let nvb = u.n_v_blocks_flags & 65535u;
    let l2_q = (u.n_v_blocks_flags & 65536u) != 0u;
    let l2_k = (u.n_v_blocks_flags & 196608u) != 0u;
    let job = wg.y * u.grid_x + wg.x;
    let total_jobs = u.batch * u.n_v_heads * nvb;
    if (job >= total_jobs) { return; }

    let v_blk = job % nvb;
    let head_job = job / nvb;
    let hv = head_job % u.n_v_heads;
    let b = head_job / u.n_v_heads;
    let rep = u.n_v_heads / u.n_k_heads;
    let hk = hv / rep;

    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let j_local = (warp << 3u) | (lane & 7u); // 0..15 (8 contiguous per warp!)
    let k_slice = lane >> 3u;                  // 0..3 (all 4 slices in same warp at stride 8!)
    let j = v_blk * 16u + j_local;
    let j_valid = j < u.d_v;

    let c4_base = k_slice * 8u;
    let c_base = k_slice * 32u;
    let dv = u.d_v;
    let s_base = head_job * 128u * dv + c_base * dv + j;

    var r0 = vec4<f32>(0.0); var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0); var r3 = vec4<f32>(0.0);
    var r4 = vec4<f32>(0.0); var r5 = vec4<f32>(0.0);
    var r6 = vec4<f32>(0.0); var r7 = vec4<f32>(0.0);
    if (j_valid) {
        r0 = vec4<f32>(state[s_base], state[s_base + dv], state[s_base + 2u * dv], state[s_base + 3u * dv]);
        r1 = vec4<f32>(state[s_base + 4u * dv], state[s_base + 5u * dv], state[s_base + 6u * dv], state[s_base + 7u * dv]);
        r2 = vec4<f32>(state[s_base + 8u * dv], state[s_base + 9u * dv], state[s_base + 10u * dv], state[s_base + 11u * dv]);
        r3 = vec4<f32>(state[s_base + 12u * dv], state[s_base + 13u * dv], state[s_base + 14u * dv], state[s_base + 15u * dv]);
        r4 = vec4<f32>(state[s_base + 16u * dv], state[s_base + 17u * dv], state[s_base + 18u * dv], state[s_base + 19u * dv]);
        r5 = vec4<f32>(state[s_base + 20u * dv], state[s_base + 21u * dv], state[s_base + 22u * dv], state[s_base + 23u * dv]);
        r6 = vec4<f32>(state[s_base + 24u * dv], state[s_base + 25u * dv], state[s_base + 26u * dv], state[s_base + 27u * dv]);
        r7 = vec4<f32>(state[s_base + 28u * dv], state[s_base + 29u * dv], state[s_base + 30u * dv], state[s_base + 31u * dv]);
    }

    for (var t = 0u; t < u.seq_len; t++) {
        let buf = t & 1u;
        let qk4_base = ((b * u.seq_len + t) * u.n_k_heads + hk) * 32u;
        var qv = vec4<f32>(0.0);
        var kv = vec4<f32>(0.0);
        if (tid < 32u) {
            qv = q[qk4_base + tid];
            kv = k[qk4_base + tid];
        }
        if (l2_q) {
            let q_sq = subgroupAdd(dot(qv, qv));
            if (tid < 32u) { qv = qv * (inverseSqrt(q_sq + 1e-6) * 0.08838834764831845); }
        }
        if (l2_k) {
            let k_sq = subgroupAdd(dot(kv, kv));
            if (tid < 32u) { kv = kv * inverseSqrt(k_sq + 1e-6); }
        }
        if (tid < 32u) {
            smem_q[buf][tid] = qv;
            smem_k[buf][tid] = kv;
        }
        workgroupBarrier();

        let bd_idx = (b * u.seq_len + t) * u.n_v_heads + hv;
        let dec = exp(decay[bd_idx]);
        let bt = beta[bd_idx];
        let v_base = bd_idx * dv;

        let k0 = smem_k[buf][c4_base];
        let k1 = smem_k[buf][c4_base + 1u];
        let k2 = smem_k[buf][c4_base + 2u];
        let k3 = smem_k[buf][c4_base + 3u];
        let k4 = smem_k[buf][c4_base + 4u];
        let k5 = smem_k[buf][c4_base + 5u];
        let k6 = smem_k[buf][c4_base + 6u];
        let k7 = smem_k[buf][c4_base + 7u];

        let q0 = smem_q[buf][c4_base];
        let q1 = smem_q[buf][c4_base + 1u];
        let q2 = smem_q[buf][c4_base + 2u];
        let q3 = smem_q[buf][c4_base + 3u];
        let q4 = smem_q[buf][c4_base + 4u];
        let q5 = smem_q[buf][c4_base + 5u];
        let q6 = smem_q[buf][c4_base + 6u];
        let q7 = smem_q[buf][c4_base + 7u];

        r0 *= dec; r1 *= dec; r2 *= dec; r3 *= dec;
        r4 *= dec; r5 *= dec; r6 *= dec; r7 *= dec;

        let kv_part = dot(k0, r0) + dot(k1, r1) + dot(k2, r2) + dot(k3, r3)
                    + dot(k4, r4) + dot(k5, r5) + dot(k6, r6) + dot(k7, r7);
        var kv_mem = kv_part + subgroupShuffleXor(kv_part, 8u);
        kv_mem = kv_mem + subgroupShuffleXor(kv_mem, 16u);

        let v_val = select(0.0, v[v_base + j], j_valid);
        let d_v4 = vec4<f32>((v_val - kv_mem) * bt);

        r0 = fma(k0, d_v4, r0);
        r1 = fma(k1, d_v4, r1);
        r2 = fma(k2, d_v4, r2);
        r3 = fma(k3, d_v4, r3);
        r4 = fma(k4, d_v4, r4);
        r5 = fma(k5, d_v4, r5);
        r6 = fma(k6, d_v4, r6);
        r7 = fma(k7, d_v4, r7);

        let o_part = dot(q0, r0) + dot(q1, r1) + dot(q2, r2) + dot(q3, r3)
                   + dot(q4, r4) + dot(q5, r5) + dot(q6, r6) + dot(q7, r7);
        var o_val = o_part + subgroupShuffleXor(o_part, 8u);
        o_val = o_val + subgroupShuffleXor(o_val, 16u);

        if (k_slice == 0u && j_valid) {
            out_o[v_base + j] = o_val;
        }
    }

    if (j_valid) {
        state[s_base] = r0.x; state[s_base + dv] = r0.y; state[s_base + 2u * dv] = r0.z; state[s_base + 3u * dv] = r0.w;
        state[s_base + 4u * dv] = r1.x; state[s_base + 5u * dv] = r1.y; state[s_base + 6u * dv] = r1.z; state[s_base + 7u * dv] = r1.w;
        state[s_base + 8u * dv] = r2.x; state[s_base + 9u * dv] = r2.y; state[s_base + 10u * dv] = r2.z; state[s_base + 11u * dv] = r2.w;
        state[s_base + 12u * dv] = r3.x; state[s_base + 13u * dv] = r3.y; state[s_base + 14u * dv] = r3.z; state[s_base + 15u * dv] = r3.w;
        state[s_base + 16u * dv] = r4.x; state[s_base + 17u * dv] = r4.y; state[s_base + 18u * dv] = r4.z; state[s_base + 19u * dv] = r4.w;
        state[s_base + 20u * dv] = r5.x; state[s_base + 21u * dv] = r5.y; state[s_base + 22u * dv] = r5.z; state[s_base + 23u * dv] = r5.w;
        state[s_base + 24u * dv] = r6.x; state[s_base + 25u * dv] = r6.y; state[s_base + 26u * dv] = r6.z; state[s_base + 27u * dv] = r6.w;
        state[s_base + 28u * dv] = r7.x; state[s_base + 29u * dv] = r7.y; state[s_base + 30u * dv] = r7.z; state[s_base + 31u * dv] = r7.w;
    }
}
"#;

/// Exact-32-lane subgroup-accelerated `VOCAB_BLOCK_STATS_TOPK` (`block_cols <= 2048`, `k <= 256`).
/// Replaces 8+8+9*k workgroup barriers with 1+1+2*k barriers using `subgroupMax`, `subgroupMin`,
/// and `subgroupAdd` — bit-identical tie-breaking (`value desc, global_id asc`).
pub const VOCAB_BLOCK_STATS_TOPK_SG32_BODY: &str = r#"
struct Uniforms {
    n_rows: u32,
    cols: u32,
    k: u32,
    n_blocks: u32,
    block_cols: u32,
    col_offset: u32,
    inv_temp: f32,
    grid_x: u32,
    blk_offset: u32,
    total_blocks: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> block_stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> top_vals: array<f32>;
@group(0) @binding(4) var<storage, read_write> top_ids: array<u32>;

var<workgroup> smem_val: array<f32, 8>;
var<workgroup> smem_idx: array<u32, 8>;
var<workgroup> smem_sum: array<f32, 8>;
var<workgroup> smem_xsum: array<f32, 8>;
var<workgroup> smem_win: u32;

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
    let warp = tid >> 5u;
    let lane = tid & 31u;

    let c_start = blk * u.block_cols;
    let c_end = min(c_start + u.block_cols, u.cols);
    let row_base = row * u.cols;
    let out_slot = row * u.total_blocks + u.blk_offset + blk;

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

    // 1. Block max via 1 subgroupMax + 1 barrier
    let w_max0 = subgroupMax(local_max);
    if (lane == 0u) { smem_val[warp] = w_max0; }
    workgroupBarrier();
    var blk_max: f32 = smem_val[0];
    for (var w = 1u; w < 8u; w++) { blk_max = max(blk_max, smem_val[w]); }

    // 2. Block sum(exp(v - blk_max)) and sum(v * exp(v - blk_max)) via 2 subgroupAdds + 1 barrier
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
    let w_se = subgroupAdd(s_exp);
    let w_sxe = subgroupAdd(s_xexp);
    if (lane == 0u) {
        smem_sum[warp] = w_se;
        smem_xsum[warp] = w_sxe;
    }
    workgroupBarrier();
    if (tid == 0u) {
        var t_se: f32 = 0.0;
        var t_sxe: f32 = 0.0;
        for (var w = 0u; w < 8u; w++) {
            t_se += smem_sum[w];
            t_sxe += smem_xsum[w];
        }
        let st_base = out_slot * 4u;
        block_stats[st_base + 0u] = blk_max;
        block_stats[st_base + 1u] = t_se;
        block_stats[st_base + 2u] = t_sxe;
        block_stats[st_base + 3u] = 0.0;
    }

    // 3. Exact top-k within this block: 2 barriers/rank instead of 9!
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
        let w_max = subgroupMax(b_val);
        let cand_idx = select(0xffffffffu, b_idx, b_val == w_max);
        let w_idx = subgroupMin(cand_idx);
        if (lane == 0u) {
            smem_val[warp] = w_max;
            smem_idx[warp] = w_idx;
        }
        workgroupBarrier();

        if (tid == 0u) {
            var best_v: f32 = smem_val[0];
            var best_i: u32 = smem_idx[0];
            for (var w = 1u; w < 8u; w++) {
                let ov = smem_val[w];
                let oi = smem_idx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            top_vals[out_base + rank] = best_v;
            top_ids[out_base + rank] = best_i;
            smem_win = best_i;
        }
        workgroupBarrier();

        let win_id = smem_win;
        for (var i = 0u; i < reg_n; i++) {
            if (reg_id[i] == win_id) {
                alive_mask = alive_mask & ~(1u << i);
            }
        }
    }
}
"#;

/// Zero-barrier `vec4<f32>` SG32 single-row lens projection (`dim % 4 == 0`).
/// 1D `@workgroup_size(64, 1, 1)` = 2 warps × 4 rows = 8 rows/WG, ZERO barriers!
pub const LENS_MATVEC_ROW_SG32_BODY: &str = r#"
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
@group(0) @binding(1) var<storage, read> vectors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let warp = lid.x >> 5u;
    let tid = lid.x & 31u;
    let job = wg.y * u.grid_x + wg.x;
    let row0 = job * 8u + warp * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (row0 < u.n_chunk) {
        let dim4 = u.dim >> 2u;
        let x_base = u.row_idx * dim4;
        let wb0 = row0 * dim4;
        let wb1 = select(wb0, row1 * dim4, row1 < u.n_chunk);
        let wb2 = select(wb0, row2 * dim4, row2 < u.n_chunk);
        let wb3 = select(wb0, row3 * dim4, row3 < u.n_chunk);
        var q = tid;
        while (q < dim4) {
            let xv = vectors[x_base + q];
            acc0 += dot(xv, w[wb0 + q]);
            acc1 += dot(xv, w[wb1 + q]);
            acc2 += dot(xv, w[wb2 + q]);
            acc3 += dot(xv, w[wb3 + q]);
            q += 32u;
        }
    }
    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (tid == 0u) {
        let out_base = u.row_idx * u.dim + u.col_offset;
        if (row0 < u.n_chunk) { out[out_base + row0] = s0; }
        if (row1 < u.n_chunk) { out[out_base + row1] = s1; }
        if (row2 < u.n_chunk) { out[out_base + row2] = s2; }
        if (row3 < u.n_chunk) { out[out_base + row3] = s3; }
    }
}
"#;

/// Cache-streaming SG32 fused full-vocabulary aggregate block top-`w`:
/// Loops `l` outside columns (100% row-major L2-streaming reads, identical summation order!) +
/// `smem_lse` broadcast + `subgroupMax`/`subgroupMin` (2 barriers/rank instead of 9!).
pub const LENS_AGG_BLOCK_TOPK_SG32_BODY: &str = r#"
struct Uniforms {
    n_layers: u32,
    cols: u32,
    w: u32,
    n_blocks: u32,
    block_cols: u32,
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
@group(0) @binding(3) var<storage, read_write> agg_vals: array<f32>;
@group(0) @binding(4) var<storage, read_write> agg_ids: array<u32>;

var<workgroup> smem_lse: array<f32, 256>;
var<workgroup> smem_val: array<f32, 8>;
var<workgroup> smem_idx: array<u32, 8>;
var<workgroup> smem_win: u32;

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
    let warp = tid >> 5u;
    let lane = tid & 31u;

    let cache_lse = u.n_layers <= 256u;
    if (cache_lse) {
        if (tid < u.n_layers) { smem_lse[tid] = row_lse[tid]; }
        workgroupBarrier();
    }

    let c_start = blk * u.block_cols;
    let c_end = min(c_start + u.block_cols, u.cols);

    var reg_v: array<f32, 8>;
    var reg_c: array<u32, 8>;
    var reg_id: array<u32, 8>;
    var reg_n: u32 = 0u;
    var alive_mask: u32 = 0u;

    var c = c_start + tid;
    while (c < c_end && reg_n < 8u) {
        reg_v[reg_n] = 0.0;
        reg_c[reg_n] = c;
        reg_id[reg_n] = u.col_offset + c;
        alive_mask = alive_mask | (1u << reg_n);
        reg_n += 1u;
        c += 256u;
    }

    // Stream row-by-row across `logits[l, c_start..c_end]` (100% coalesced!)
    for (var l = 0u; l < u.n_layers; l++) {
        let lse = select(row_lse[l], smem_lse[l], cache_lse);
        let row_off = l * u.cols;
        for (var i = 0u; i < reg_n; i++) {
            let z = sanitize(logits[row_off + reg_c[i]]);
            reg_v[i] += exp(z - lse);
        }
    }
    for (var i = 0u; i < reg_n; i++) {
        reg_v[i] *= u.inv_n_layers;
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
        let w_max = subgroupMax(b_val);
        let cand_idx = select(0xffffffffu, b_idx, b_val == w_max);
        let w_idx = subgroupMin(cand_idx);
        if (lane == 0u) {
            smem_val[warp] = w_max;
            smem_idx[warp] = w_idx;
        }
        workgroupBarrier();

        if (tid == 0u) {
            var best_v: f32 = smem_val[0];
            var best_i: u32 = smem_idx[0];
            for (var w = 1u; w < 8u; w++) {
                let ov = smem_val[w];
                let oi = smem_idx[w];
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            agg_vals[out_base + rank] = best_v;
            agg_ids[out_base + rank] = best_i;
            smem_win = best_i;
        }
        workgroupBarrier();

        let win_id = smem_win;
        for (var i = 0u; i < reg_n; i++) {
            if (reg_id[i] == win_id) {
                alive_mask = alive_mask & ~(1u << i);
            }
        }
    }
}
"#;
