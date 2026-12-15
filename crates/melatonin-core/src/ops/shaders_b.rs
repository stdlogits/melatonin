//! Phase B WGSL compute kernels: LayerNorm, RMSNormGated, L2Norm, GELU/Sigmoid/Scale/Softcap,
//! QKV/Gate splits, Gated DeltaNet (causal conv1d, beta/decay, recurrent rule + query_read),
//! and Sparse MoE (TopK router, active expert MLP, expert norm/rescale, scatter/gather).

/// Exact f32 LayerNorm over trailing dimension: `((x - mean) / sqrt(var + eps)) * weight + bias`.
pub const LAYER_NORM_WGSL: &str = r#"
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
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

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

    var sum_x: f32 = 0.0;
    var i = tid;
    while (i < u.dim) {
        sum_x += x[base + i];
        i += 256u;
    }
    smem[tid] = sum_x;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) { smem[tid] += smem[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = smem[0] / f32(u.dim);
    workgroupBarrier();

    var sum_sq: f32 = 0.0;
    i = tid;
    while (i < u.dim) {
        let d = x[base + i] - mean;
        sum_sq += d * d;
        i += 256u;
    }
    smem[tid] = sum_sq;
    workgroupBarrier();
    stride = 128u;
    while (stride > 0u) {
        if (tid < stride) { smem[tid] += smem[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_std = inverseSqrt(smem[0] / f32(u.dim) + u.eps);

    i = tid;
    while (i < u.dim) {
        var val = (x[base + i] - mean) * inv_std * weight[i];
        if (u.has_bias != 0u) {
            val += bias[i];
        }
        out[base + i] = val;
        i += 256u;
    }
}
"#;

/// Gated RMSNorm for Gated DeltaNet: `out = (x * rsqrt(mean(x^2) + eps) * weight) * silu(gate)`.
pub const RMS_NORM_GATED_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    grid_x: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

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
        if (tid < stride) { smem[tid] += smem[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_rms = inverseSqrt(smem[0] / f32(u.dim) + u.eps);

    i = tid;
    while (i < u.dim) {
        let g = gate[base + i];
        let silu_g = g / (1.0 + exp(-g));
        out[base + i] = (x[base + i] * inv_rms * weight[i]) * silu_g;
        i += 256u;
    }
}
"#;

/// Per-row L2 norm with scaling: `out[r, i] = x[r, i] * rsqrt(sum_j x[r, j]^2 + eps) * scale`.
pub const L2_NORM_WGSL: &str = r#"
struct Uniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    scale: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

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
        if (tid < stride) { smem[tid] += smem[tid + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let factor = inverseSqrt(smem[0] + u.eps) * u.scale;

    i = tid;
    while (i < u.dim) {
        out[base + i] = x[base + i] * factor;
        i += 256u;
    }
}
"#;

/// Elementwise scale: `out[i] = x[i] * factor`.
pub const SCALE_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    factor: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    out[idx] = x[idx] * u.factor;
}
"#;

/// Elementwise softcap: `out[i] = tanh(x[i] / cap) * cap`.
pub const SOFTCAP_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    cap: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    out[idx] = tanh(clamp(x[idx] / u.cap, -20.0, 20.0)) * u.cap;
}
"#;

/// Elementwise unary activation: `mode` 0 = SiLU, 1 = exact GELU (erf), 2 = tanh GELU (`gelu_pytorch_tanh` / `gelu_new`).
pub const UNARY_ACT_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

fn erf_approx(v: f32) -> f32 {
    let s = select(-1.0, 1.0, v >= 0.0);
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    let v = x[idx];
    if (u.mode == 0u) {
        out[idx] = v / (1.0 + exp(-v));
    } else if (u.mode == 1u) {
        out[idx] = 0.5 * v * (1.0 + erf_approx(v * 0.7071067811865475));
    } else {
        let inner = clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -20.0, 20.0);
        out[idx] = 0.5 * v * (1.0 + tanh(inner));
    }
}
"#;

/// Elementwise `gelu(gate) * up` (`mode`: 0 = exact erf GELU, 1 = gelu_pytorch_tanh).
pub const GELU_MUL_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn erf_approx(v: f32) -> f32 {
    let s = select(-1.0, 1.0, v >= 0.0);
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return s * y;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    let g = gate[idx];
    var ag: f32;
    if (u.mode == 0u) {
        ag = 0.5 * g * (1.0 + erf_approx(g * 0.7071067811865475));
    } else {
        let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
        ag = 0.5 * g * (1.0 + tanh(inner));
    }
    out[idx] = ag * up[idx];
}
"#;

/// Elementwise `x * sigmoid(gate)` with optional scalar broadcast over last dim (`dim` > 0 when broadcast).
pub const SIGMOID_MUL_WGSL: &str = r#"
struct Uniforms {
    len: u32,
    broadcast_dim: u32, // 0 = elementwise matching shapes; >0 = gate has 1 value per `broadcast_dim` elems
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    if (idx >= u.len) { return; }
    let g_idx = select(idx, idx / u.broadcast_dim, u.broadcast_dim > 0u);
    let s = 1.0 / (1.0 + exp(-gate[g_idx]));
    out[idx] = x[idx] * s;
}
"#;

/// Add learned positional embeddings: `out[b, t, d] = tok[b, t, d] + wpe[pos_offset + t, d]`.
pub const ADD_POS_EMBED_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    pos_offset: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> tok: array<f32>;
@group(0) @binding(2) var<storage, read> wpe: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.seq_len * u.dim;
    if (idx >= total) { return; }
    let d = idx % u.dim;
    let t = (idx / u.dim) % u.seq_len;
    let pos = u.pos_offset + t;
    out[idx] = tok[idx] + wpe[pos * u.dim + d];
}
"#;

/// Split interleaved `[B, T, H, 2*Dh]` into `q [B, T, H, Dh]` and `gate [B, T, H*Dh]`.
pub const SPLIT_Q_GATE_WGSL: &str = r#"
struct Uniforms {
    n_heads_total: u32, // B * T * H
    head_dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> qg: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> g_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_heads_total * u.head_dim;
    if (idx >= total) { return; }
    let d = idx % u.head_dim;
    let h_lin = idx / u.head_dim;
    let src_base = h_lin * (2u * u.head_dim);
    q_out[idx] = qg[src_base + d];
    g_out[idx] = qg[src_base + u.head_dim + d];
}
"#;

/// Split fused QKV into `q, k, v` (`mode` 0 = interleaved per head `[B*T, H, 3*Dh]` as in GPT-NeoX;
/// `mode` 1 = chunked `[B*T, 3, H*Dh]` as in GPT-2).
pub const SPLIT_QKV_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32, // B * T
    n_heads: u32,
    head_dim: u32,
    mode: u32, // 0 = interleaved per head, 1 = chunked [Q, K, V]
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let hidden = u.n_heads * u.head_dim;
    let total = u.n_tokens * hidden;
    if (idx >= total) { return; }
    let hd_off = idx % hidden;
    let tok = idx / hidden;
    if (u.mode == 0u) {
        let d = hd_off % u.head_dim;
        let h = hd_off / u.head_dim;
        let base = (tok * u.n_heads + h) * (3u * u.head_dim);
        q_out[idx] = qkv[base + d];
        k_out[idx] = qkv[base + u.head_dim + d];
        v_out[idx] = qkv[base + 2u * u.head_dim + d];
    } else {
        let base = tok * (3u * hidden);
        q_out[idx] = qkv[base + hd_off];
        k_out[idx] = qkv[base + hidden + hd_off];
        v_out[idx] = qkv[base + 2u * hidden + hd_off];
    }
}
"#;

/// Concatenate 3 tensors `[N, d0]`, `[N, d1]`, `[N, d2]` along the last dimension -> `[N, d0+d1+d2]`.
pub const CONCAT_3_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    d0: u32,
    d1: u32,
    d2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let d_tot = u.d0 + u.d1 + u.d2;
    let total = u.n_rows * d_tot;
    if (idx >= total) { return; }
    let col = idx % d_tot;
    let row = idx / d_tot;
    if (col < u.d0) {
        out[idx] = a[row * u.d0 + col];
    } else if (col < u.d0 + u.d1) {
        out[idx] = b[row * u.d1 + (col - u.d0)];
    } else {
        out[idx] = c[row * u.d2 + (col - u.d0 - u.d1)];
    }
}
"#;

/// Split `[N, d0+d1+d2]` along the last dimension into 3 tensors `[N, d0]`, `[N, d1]`, `[N, d2]`.
pub const SPLIT_3_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    d0: u32,
    d1: u32,
    d2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> a: array<f32>;
@group(0) @binding(3) var<storage, read_write> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> c: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let d_tot = u.d0 + u.d1 + u.d2;
    let total = u.n_rows * d_tot;
    if (idx >= total) { return; }
    let col = idx % d_tot;
    let row = idx / d_tot;
    let v = src[idx];
    if (col < u.d0) {
        a[row * u.d0 + col] = v;
    } else if (col < u.d0 + u.d1) {
        b[row * u.d1 + (col - u.d0)] = v;
    } else {
        c[row * u.d2 + (col - u.d0 - u.d1)] = v;
    }
}
"#;

/// Slice one `[B, T, slice_dim]` block out of `[B, T, total_dim]` starting at `offset` (used for Gemma 4 PLE).
pub const SLICE_LAST_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    total_dim: u32,
    offset: u32,
    slice_dim: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.slice_dim;
    if (idx >= total) { return; }
    let d = idx % u.slice_dim;
    let r = idx / u.slice_dim;
    out[idx] = src[r * u.total_dim + u.offset + d];
}
"#;

// -----------------------------------------------------------------------------
// Gated DeltaNet kernels
// -----------------------------------------------------------------------------

/// Causal depthwise 1D convolution over `[B, T, C]` with cached tail `[B, C, K-1]`.
pub const CAUSAL_CONV1D_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> tail_in: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.seq_len * u.channels;
    if (idx >= total) { return; }
    let c = idx % u.channels;
    let rem = idx / u.channels;
    let t = rem % u.seq_len;
    let b = rem / u.seq_len;

    let tail_len = u.kernel_size - 1u;
    let tail_base = (b * u.channels + c) * tail_len;
    let w_base = c * u.kernel_size;

    var acc: f32 = 0.0;
    for (var tap = 0u; tap < u.kernel_size; tap++) {
        let src_t = i32(t) - i32(u.kernel_size - 1u - tap);
        var val: f32;
        if (src_t >= 0) {
            val = x[(b * u.seq_len + u32(src_t)) * u.channels + c];
        } else {
            let tail_idx = i32(tail_len) + src_t;
            val = tail_in[tail_base + u32(tail_idx)];
        }
        acc += val * weight[w_base + tap];
    }
    out[idx] = acc;
}
"#;

/// Produce updated causal conv1d tail `[B, C, K-1]` from `[tail_in, x]`.
pub const CONV1D_TAIL_UPDATE_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    channels: u32,
    tail_len: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> tail_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> tail_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.batch * u.channels * u.tail_len;
    if (idx >= total) { return; }
    let j = idx % u.tail_len;
    let rem = idx / u.tail_len;
    let c = rem % u.channels;
    let b = rem / u.channels;

    let pos = u.seq_len + j;
    if (pos < u.tail_len) {
        tail_out[idx] = tail_in[(b * u.channels + c) * u.tail_len + pos];
    } else {
        let src_t = pos - u.tail_len;
        tail_out[idx] = x[(b * u.seq_len + src_t) * u.channels + c];
    }
}
"#;

/// Compute DeltaNet `beta = beta_scale * sigmoid(b)` and `decay = -exp(A_log) * softplus(a + dt_bias)`.
pub const DELTANET_BETA_DECAY_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    n_v_heads: u32,
    beta_scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a_raw: array<f32>;
@group(0) @binding(2) var<storage, read> b_raw: array<f32>;
@group(0) @binding(3) var<storage, read> a_log: array<f32>;
@group(0) @binding(4) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> beta_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> decay_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.n_v_heads;
    if (idx >= total) { return; }
    let hv = idx % u.n_v_heads;
    let b_val = b_raw[idx];
    beta_out[idx] = u.beta_scale / (1.0 + exp(-b_val));

    let x = a_raw[idx] + dt_bias[hv];
    let sp = select(log(1.0 + exp(x)), x, x > 20.0);
    decay_out[idx] = -exp(a_log[hv]) * sp;
}
"#;

/// Compute query neuron key side: `query_key[b, t, hk, c] = mean_r(beta[b, t, hk*rep + r]) * k[b, t, hk, c]`.
/// When `mode == 1`, propagates edited `query_key` back into `k`: `k = query_key / max(beta_bar, 1e-30)`.
pub const DELTANET_QUERY_KEY_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    mode: u32, // 0 = forward (k -> query_key), 1 = writeback (query_key -> k)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> beta: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> qk_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.n_k_heads * u.d_k;
    if (idx >= total) { return; }
    let rem = idx / u.d_k;
    let hk = rem % u.n_k_heads;
    let tok = rem / u.n_k_heads;

    let rep = u.n_v_heads / u.n_k_heads;
    var b_sum: f32 = 0.0;
    let b_base = tok * u.n_v_heads + hk * rep;
    for (var r = 0u; r < rep; r++) {
        b_sum += beta[b_base + r];
    }
    let b_bar = b_sum / f32(rep);
    if (u.mode == 0u) {
        qk_buf[idx] = b_bar * k_buf[idx];
    } else {
        k_buf[idx] = qk_buf[idx] / max(b_bar, 1e-30);
    }
}
"#;

/// Recurrent Gated Delta Rule (7 storage buffers — strictly within WebGPU's 8-buffer limit).
/// Processes `[B, T, ...]` sequentially per `(b, hv)` workgroup so prefill and step-by-step decode
/// execute identical arithmetic and match to machine precision.
pub const DELTANET_RULE_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read> decay: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_o: array<f32>;

var<workgroup> smem_q: array<f32, 256>;
var<workgroup> smem_k: array<f32, 256>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head_job = wg.y * u.grid_x + wg.x;
    if (head_job >= u.batch * u.n_v_heads) { return; }
    let hv = head_job % u.n_v_heads;
    let b = head_job / u.n_v_heads;
    let rep = u.n_v_heads / u.n_k_heads;
    let hk = hv / rep;
    let tid = lid.x;

    let s_base = head_job * u.d_k * u.d_v;

    for (var t = 0u; t < u.seq_len; t++) {
        let qk_base = ((b * u.seq_len + t) * u.n_k_heads + hk) * u.d_k;
        var c_load = tid;
        while (c_load < u.d_k) {
            smem_q[c_load] = q[qk_base + c_load];
            smem_k[c_load] = k[qk_base + c_load];
            c_load += 128u;
        }
        workgroupBarrier();

        let bd_idx = (b * u.seq_len + t) * u.n_v_heads + hv;
        let dec = exp(decay[bd_idx]);
        let bt = beta[bd_idx];
        let v_base = bd_idx * u.d_v;

        var j = tid;
        while (j < u.d_v) {
            var kv_mem: f32 = 0.0;
            for (var c = 0u; c < u.d_k; c++) {
                let s_idx = s_base + c * u.d_v + j;
                let s_dec = state[s_idx] * dec;
                state[s_idx] = s_dec;
                kv_mem += smem_k[c] * s_dec;
            }
            let delta = (v[v_base + j] - kv_mem) * bt;
            var o_val: f32 = 0.0;
            for (var c = 0u; c < u.d_k; c++) {
                let s_idx = s_base + c * u.d_v + j;
                let s_new = state[s_idx] + smem_k[c] * delta;
                state[s_idx] = s_new;
                o_val += smem_q[c] * s_new;
            }
            out_o[v_base + j] = o_val;
            j += 128u;
        }
        workgroupBarrier();
    }
}
"#;

/// Precompute `norm_w[j] * silu(gate[b, t, hv, j])` so `DELTANET_RULE_WITH_READ_WGSL` stays <= 8 storage buffers.
pub const DELTANET_GATE_WEIGHT_WGSL: &str = r#"
struct Uniforms {
    n_rows: u32,
    d_v: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> norm_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_rows * u.d_v;
    if (idx >= total) { return; }
    let j = idx % u.d_v;
    let g = gate[idx];
    out[idx] = norm_w[j] * (g / (1.0 + exp(-g)));
}
"#;

/// Recurrent Gated Delta Rule variant that also emits per-value-head squared readout size
/// `read_sq[b, t, hv, c] = sum_j (q_c * S_t[hv, c, j] * gate_w[j] * inv_rms)^2` (8 storage buffers).
pub const DELTANET_RULE_WITH_READ_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    norm_eps: f32,
    bd_stride: u32, // offset of decay inside packed `bd` buffer
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> bd: array<f32>;       // [beta..., decay...]
@group(0) @binding(5) var<storage, read> gate_w: array<f32>;   // norm_w * silu(gate)
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_o: array<f32>;
@group(0) @binding(8) var<storage, read_write> read_sq: array<f32>;

var<workgroup> smem_q: array<f32, 256>;
var<workgroup> smem_k: array<f32, 256>;
var<workgroup> smem_gr: array<f32, 256>;
var<workgroup> smem_red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head_job = wg.y * u.grid_x + wg.x;
    if (head_job >= u.batch * u.n_v_heads) { return; }
    let hv = head_job % u.n_v_heads;
    let b = head_job / u.n_v_heads;
    let rep = u.n_v_heads / u.n_k_heads;
    let hk = hv / rep;
    let tid = lid.x;

    let s_base = head_job * u.d_k * u.d_v;

    for (var t = 0u; t < u.seq_len; t++) {
        let qk_base = ((b * u.seq_len + t) * u.n_k_heads + hk) * u.d_k;
        var c_load = tid;
        while (c_load < u.d_k) {
            smem_q[c_load] = q[qk_base + c_load];
            smem_k[c_load] = k[qk_base + c_load];
            c_load += 128u;
        }
        workgroupBarrier();

        let bd_idx = (b * u.seq_len + t) * u.n_v_heads + hv;
        let bt = bd[bd_idx];
        let dec = exp(bd[u.bd_stride + bd_idx]);
        let v_base = bd_idx * u.d_v;

        var sum_o_sq: f32 = 0.0;
        var j = tid;
        while (j < u.d_v) {
            var kv_mem: f32 = 0.0;
            for (var c = 0u; c < u.d_k; c++) {
                let s_idx = s_base + c * u.d_v + j;
                let s_dec = state[s_idx] * dec;
                state[s_idx] = s_dec;
                kv_mem += smem_k[c] * s_dec;
            }
            let delta = (v[v_base + j] - kv_mem) * bt;
            var o_val: f32 = 0.0;
            for (var c = 0u; c < u.d_k; c++) {
                let s_idx = s_base + c * u.d_v + j;
                let s_new = state[s_idx] + smem_k[c] * delta;
                state[s_idx] = s_new;
                o_val += smem_q[c] * s_new;
            }
            out_o[v_base + j] = o_val;
            sum_o_sq += o_val * o_val;
            j += 128u;
        }
        smem_red[tid] = sum_o_sq;
        workgroupBarrier();

        var stride = 64u;
        while (stride > 0u) {
            if (tid < stride) { smem_red[tid] += smem_red[tid + stride]; }
            workgroupBarrier();
            stride = stride >> 1u;
        }
        let inv_rms = inverseSqrt(smem_red[0] / f32(u.d_v) + u.norm_eps);

        j = tid;
        while (j < u.d_v) {
            smem_gr[j] = gate_w[v_base + j] * inv_rms;
            j += 128u;
        }
        workgroupBarrier();

        let r_base = bd_idx * u.d_k;
        var c_out = tid;
        while (c_out < u.d_k) {
            let qc = smem_q[c_out];
            var sq_acc: f32 = 0.0;
            let row_base = s_base + c_out * u.d_v;
            for (var dj = 0u; dj < u.d_v; dj++) {
                let term = qc * state[row_base + dj] * smem_gr[dj];
                sq_acc += term * term;
            }
            read_sq[r_base + c_out] = sq_acc;
            c_out += 128u;
        }
        workgroupBarrier();
    }
}
"#;

/// Reduce `read_sq[b, t, hv, c]` over each key head's value heads, sqrt, and sign by `q_hat`.
pub const DELTANET_QUERY_READ_REDUCE_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> read_sq: array<f32>;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> query_read: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.n_k_heads * u.d_k;
    if (idx >= total) { return; }
    let c = idx % u.d_k;
    let rem = idx / u.d_k;
    let hk = rem % u.n_k_heads;
    let tok = rem / u.n_k_heads;

    let rep = u.n_v_heads / u.n_k_heads;
    var sum_sq: f32 = 0.0;
    for (var r = 0u; r < rep; r++) {
        let hv = hk * rep + r;
        sum_sq += read_sq[(tok * u.n_v_heads + hv) * u.d_k + c];
    }
    query_read[idx] = sqrt(sum_sq) * sign(q[idx]);
}
"#;

// -----------------------------------------------------------------------------
// Sparse MoE kernels
// -----------------------------------------------------------------------------

/// Exact f32 softmax + top-k selection per token row (tie-break: lowest index wins).
pub const MOE_ROUTER_TOPK_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk: u32,
    has_expert_scale: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> expert_scale: array<f32>;
@group(0) @binding(3) var<storage, read_write> top_weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> top_indices: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x + gid.y * 65535u * 64u;
    if (row >= u.n_tokens) { return; }
    let base = row * u.num_experts;

    var max_v: f32 = -3.402823466e+38;
    for (var e = 0u; e < u.num_experts; e++) {
        max_v = max(max_v, logits[base + e]);
    }
    var sum_exp: f32 = 0.0;
    for (var e = 0u; e < u.num_experts; e++) {
        sum_exp += exp(logits[base + e] - max_v);
    }
    let inv_sum = 1.0 / sum_exp;

    var picked: array<u32, 32>;
    var weights: array<f32, 32>;
    var w_sum: f32 = 0.0;

    for (var k = 0u; k < u.top_k; k++) {
        var best_e: u32 = 0u;
        var best_p: f32 = -1.0;
        for (var e = 0u; e < u.num_experts; e++) {
            var already = false;
            for (var p = 0u; p < k; p++) {
                if (picked[p] == e) { already = true; break; }
            }
            if (already) { continue; }
            let prob = exp(logits[base + e] - max_v) * inv_sum;
            if (prob > best_p) {
                best_p = prob;
                best_e = e;
            }
        }
        picked[k] = best_e;
        weights[k] = best_p;
        w_sum += best_p;
    }

    let out_base = row * u.top_k;
    for (var k = 0u; k < u.top_k; k++) {
        var w = weights[k];
        if (u.norm_topk != 0u && w_sum > 0.0) {
            w = w / w_sum;
        }
        if (u.has_expert_scale != 0u) {
            w = w * expert_scale[picked[k]];
        }
        top_weights[out_base + k] = w;
        top_indices[out_base + k] = picked[k];
    }
}
"#;

/// Compute routed expert neuron activations: `act[row, slot, i] = rho * act_fn(gate_i) * up_i`.
/// `gate_up` layout: `[E, 2 * I, D]` (first `I` rows = gate, next `I` rows = up).
pub const MOE_EXPERT_ACT_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    inter_dim: u32,
    act_mode: u32, // 0 = silu, 1 = gelu_pytorch_tanh
    grid_x: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gate_up: array<f32>;
@group(0) @binding(3) var<storage, read> top_indices: array<u32>;
@group(0) @binding(4) var<storage, read> top_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> active_act: array<f32>;

var<workgroup> p_gate: array<array<f32, 64>, 4>;
var<workgroup> p_up: array<array<f32, 64>, 4>;

@compute @workgroup_size(64, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i_groups = (u.inter_dim + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let pair = job / i_groups;
    let i_idx = (job - pair * i_groups) * 4u + lid.y;
    let tid = lid.x;

    var g_acc: f32 = 0.0;
    var u_acc: f32 = 0.0;
    if (i_idx < u.inter_dim && pair < u.n_tokens * u.top_k) {
        let row = pair / u.top_k;
        let e = top_indices[pair];
        let x_base = row * u.d_model;
        let g_base = (e * 2u * u.inter_dim + i_idx) * u.d_model;
        let u_base = (e * 2u * u.inter_dim + u.inter_dim + i_idx) * u.d_model;
        var k = tid;
        while (k < u.d_model) {
            let xv = x[x_base + k];
            g_acc += xv * gate_up[g_base + k];
            u_acc += xv * gate_up[u_base + k];
            k += 64u;
        }
    }
    p_gate[lid.y][tid] = g_acc;
    p_up[lid.y][tid] = u_acc;
    workgroupBarrier();

    var stride = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            p_gate[lid.y][tid] += p_gate[lid.y][tid + stride];
            p_up[lid.y][tid] += p_up[lid.y][tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u && i_idx < u.inter_dim && pair < u.n_tokens * u.top_k) {
        let g = p_gate[lid.y][0];
        let up = p_up[lid.y][0];
        var ag: f32;
        if (u.act_mode == 0u) {
            ag = g / (1.0 + exp(-g));
        } else {
            let inner = clamp(0.7978845608028654 * (g + 0.044715 * g * g * g), -20.0, 20.0);
            ag = 0.5 * g * (1.0 + tanh(inner));
        }
        let rho = top_weights[pair];
        active_act[pair * u.inter_dim + i_idx] = rho * ag * up;
    }
}
"#;

/// Compute routed expert outputs: `expert_out[row, slot, d] = dot(active_act[row, slot, :], down_proj[e, d, :])`.
pub const MOE_EXPERT_DOWN_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    inter_dim: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> active_act: array<f32>;
@group(0) @binding(2) var<storage, read> down_proj: array<f32>;
@group(0) @binding(3) var<storage, read> top_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> expert_out: array<f32>;

var<workgroup> partials: array<array<f32, 64>, 4>;

@compute @workgroup_size(64, 4, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let d_groups = (u.d_model + 3u) / 4u;
    let job = wg.y * u.grid_x + wg.x;
    let pair = job / d_groups;
    let d_idx = (job - pair * d_groups) * 4u + lid.y;
    let tid = lid.x;

    var acc: f32 = 0.0;
    if (d_idx < u.d_model && pair < u.n_tokens * u.top_k) {
        let e = top_indices[pair];
        let a_base = pair * u.inter_dim;
        let w_base = (e * u.d_model + d_idx) * u.inter_dim;
        var k = tid;
        while (k < u.inter_dim) {
            acc += active_act[a_base + k] * down_proj[w_base + k];
            k += 64u;
        }
    }
    partials[lid.y][tid] = acc;
    workgroupBarrier();

    var stride = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            partials[lid.y][tid] += partials[lid.y][tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u && d_idx < u.d_model && pair < u.n_tokens * u.top_k) {
        expert_out[pair * u.d_model + d_idx] = partials[lid.y][0];
    }
}
"#;

/// Compute per-expert output L2 norm into `expert_norm[row, E]` (0 for inactive experts).
pub const MOE_EXPERT_NORM_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    d_model: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> expert_out: array<f32>;
@group(0) @binding(2) var<storage, read> top_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> expert_norm: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 64u;
    let total = u.n_tokens * u.num_experts;
    if (idx >= total) { return; }
    let e = idx % u.num_experts;
    let row = idx / u.num_experts;

    var found: i32 = -1;
    let idx_base = row * u.top_k;
    for (var s = 0u; s < u.top_k; s++) {
        if (top_indices[idx_base + s] == e) {
            found = i32(s);
            break;
        }
    }
    if (found < 0) {
        expert_norm[idx] = 0.0;
        return;
    }
    let o_base = (row * u.top_k + u32(found)) * u.d_model;
    var sum_sq: f32 = 0.0;
    for (var d = 0u; d < u.d_model; d++) {
        let v = expert_out[o_base + d];
        sum_sq += v * v;
    }
    expert_norm[idx] = sqrt(sum_sq);
}
"#;

/// Rescale `expert_out[row, slot, :]` by `new_norm[row, e] / old_norm[row, e]` when `expert_norm` is written.
pub const MOE_EXPERT_RESCALE_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    d_model: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> expert_out: array<f32>;
@group(0) @binding(2) var<storage, read> top_indices: array<u32>;
@group(0) @binding(3) var<storage, read> old_norm: array<f32>;
@group(0) @binding(4) var<storage, read> new_norm: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.top_k * u.d_model;
    if (idx >= total) { return; }
    let pair = idx / u.d_model;
    let row = pair / u.top_k;
    let e = top_indices[pair];
    let n_idx = row * u.num_experts + e;
    let old_v = old_norm[n_idx];
    let new_v = new_norm[n_idx];
    let scale = select(0.0, new_v / old_v, old_v > 1e-30);
    expert_out[idx] *= scale;
}
"#;

/// Sum `expert_out[row, 0..top_k, d]` (+ optional `shared_out[row, d]`) into `mlp_out[row, d]`.
pub const MOE_COMBINE_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    has_shared: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> expert_out: array<f32>;
@group(0) @binding(2) var<storage, read> shared_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let total = u.n_tokens * u.d_model;
    if (idx >= total) { return; }
    let d = idx % u.d_model;
    let row = idx / u.d_model;

    var acc: f32 = 0.0;
    for (var s = 0u; s < u.top_k; s++) {
        acc += expert_out[(row * u.top_k + s) * u.d_model + d];
    }
    if (u.has_shared != 0u) {
        acc += shared_out[idx];
    }
    out[idx] = acc;
}
"#;

/// Scatter sparse `(active_act, shared_act)` into dense `[N, E*I + I_sh]` for full `mlp.act` hooks.
/// `mode == 0`: scatter sparse -> dense; `mode == 1`: gather dense -> sparse (active_act, shared_act).
pub const MOE_DENSE_ACT_SYNC_WGSL: &str = r#"
struct Uniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    inter_dim: u32,
    shared_dim: u32,
    mode: u32, // 0 = scatter sparse -> dense, 1 = gather dense -> sparse
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> dense_act: array<f32>;
@group(0) @binding(2) var<storage, read_write> active_act: array<f32>;
@group(0) @binding(3) var<storage, read_write> shared_act: array<f32>;
@group(0) @binding(4) var<storage, read> top_indices: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let width = u.num_experts * u.inter_dim + u.shared_dim;
    let total = u.n_tokens * width;
    if (idx >= total) { return; }
    let col = idx % width;
    let row = idx / width;

    let routed_width = u.num_experts * u.inter_dim;
    if (col >= routed_width) {
        let sh_i = col - routed_width;
        let sh_idx = row * u.shared_dim + sh_i;
        if (u.mode == 0u) {
            dense_act[idx] = shared_act[sh_idx];
        } else {
            shared_act[sh_idx] = dense_act[idx];
        }
        return;
    }

    let e = col / u.inter_dim;
    let i = col % u.inter_dim;
    let idx_base = row * u.top_k;
    var found: i32 = -1;
    for (var s = 0u; s < u.top_k; s++) {
        if (top_indices[idx_base + s] == e) {
            found = i32(s);
            break;
        }
    }
    if (u.mode == 0u) {
        if (found >= 0) {
            dense_act[idx] = active_act[(row * u.top_k + u32(found)) * u.inter_dim + i];
        } else {
            dense_act[idx] = 0.0;
        }
    } else if (found >= 0) {
        active_act[(row * u.top_k + u32(found)) * u.inter_dim + i] = dense_act[idx];
    }
}
"#;

/// Scatter sparse `(active_act, shared_act)` into compact dense `[B, n_pos, E*I + I_sh]`
/// for read-only hooks that select a strict subset of sequence positions (e.g. `Last` in prefill).
pub const MOE_DENSE_ACT_SCATTER_POS_WGSL: &str = r#"
struct Uniforms {
    batch: u32,
    seq_len: u32,
    n_pos: u32,
    single_pos: u32,
    num_experts: u32,
    top_k: u32,
    inter_dim: u32,
    shared_dim: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> dense_act: array<f32>;
@group(0) @binding(2) var<storage, read> active_act: array<f32>;
@group(0) @binding(3) var<storage, read> shared_act: array<f32>;
@group(0) @binding(4) var<storage, read> top_indices: array<u32>;
@group(0) @binding(5) var<storage, read> positions: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * 65535u * 256u;
    let width = u.num_experts * u.inter_dim + u.shared_dim;
    let total = u.batch * u.n_pos * width;
    if (idx >= total) { return; }

    let col = idx % width;
    let out_row = idx / width;
    let b = out_row / u.n_pos;
    let pi = out_row - b * u.n_pos;
    let t = select(positions[pi], u.single_pos, u.n_pos == 1u);
    let src_row = b * u.seq_len + t;

    let routed_width = u.num_experts * u.inter_dim;
    if (col >= routed_width) {
        let sh_i = col - routed_width;
        dense_act[idx] = shared_act[src_row * u.shared_dim + sh_i];
        return;
    }

    let e = col / u.inter_dim;
    let i = col % u.inter_dim;
    let idx_base = src_row * u.top_k;
    var found: i32 = -1;
    for (var s = 0u; s < u.top_k; s++) {
        if (top_indices[idx_base + s] == e) {
            found = i32(s);
            break;
        }
    }
    if (found >= 0) {
        dense_act[idx] = active_act[(src_row * u.top_k + u32(found)) * u.inter_dim + i];
    } else {
        dense_act[idx] = 0.0;
    }
}
"#;
