//! Bilinear attention: each head's map `B_h` from its normalized query to what meets the keys.

use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};

use crate::device::{GpuContext, UniformArena};
use crate::error::{MelatoninError, Result};
use crate::kernel::{CachedPipeline, bgl_storage, bgl_uniform_dynamic};
use crate::ops::{Ops, dispatch_rows};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};

/// Rows of queries one workgroup maps at once, so a long prefill reads each `B_h` once per tile.
pub(crate) const HEAD_MAP_ROWS: usize = 8;

/// Per-head maps `y = x @ B_h`, `x [.., n_heads, dim]`.
pub struct HeadMap {
    /// `[n_heads * dim, dim]`: row `h * dim + j` is column `j` of `B_h`.
    pub columns: Matrix,
    pub n_heads: usize,
    pub dim: usize,
}

impl HeadMap {
    /// From `[n_heads, dim, dim]` row-major maps, held as f16 unless the model runs in f32.
    pub fn new(
        ctx: &GpuContext,
        label: &str,
        n_heads: usize,
        dim: usize,
        maps: &[f32],
        dtype: WeightDtype,
    ) -> Result<Self> {
        if maps.len() != n_heads * dim * dim || !dim.is_multiple_of(4) || dim > 256 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "{label}: {} values for {n_heads} maps of {dim} x {dim} (a multiple of 4, up to 256)",
                maps.len()
            )));
        }
        let mut columns = vec![0.0f32; maps.len()];
        for (map, out) in maps
            .chunks_exact(dim * dim)
            .zip(columns.chunks_exact_mut(dim * dim))
        {
            for i in 0..dim {
                for j in 0..dim {
                    out[j * dim + i] = map[i * dim + j];
                }
            }
        }
        let rows = n_heads * dim;
        let columns = match dtype {
            WeightDtype::F32 => Matrix::from_f32(ctx, label, rows, dim, &columns)?,
            WeightDtype::F16 | WeightDtype::Q4F32 => {
                Matrix::from_f32_as_f16(ctx, label, rows, dim, &columns)?
            }
        };
        if columns.chunks.len() != 1 {
            return Err(MelatoninError::Unsupported(format!(
                "{label} does not fit one storage binding"
            )));
        }
        Ok(Self {
            columns,
            n_heads,
            dim,
        })
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.columns.chunks[0].buffer
    }
}

/// What happens to a query before its map, in the same dispatch.
#[derive(Clone, Copy)]
pub enum HeadMapInput<'a> {
    /// It is mapped as it is.
    Ready,
    /// `x / sqrt(sum(x^2) + eps) * scale` (Gated DeltaNet).
    L2 { eps: f32, scale: f32 },
    /// `silu(x)`, then `x / sqrt(mean(x^2) + eps)` times the head's weight `[n_heads, dim]`.
    SiluRms { eps: f32, weight: &'a Tensor },
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct HeadMapUniforms {
    pub rows: u32,
    pub n_heads: u32,
    pub dim: u32,
    /// 0 = ready, 1 = L2, 2 = SiLU and RMS with a weight per head.
    pub input: u32,
    pub eps: f32,
    pub scale: f32,
    pub grid_x: u32,
    pub _pad: u32,
}

impl HeadMap {
    pub(crate) fn pipeline(&self, ops: &Ops) -> Arc<CachedPipeline> {
        ops.kernels.get_or_compile_with_layout(
            "head-map",
            head_map_wgsl(self.columns.dtype),
            "main",
            &[
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ],
        )
    }
}

impl<'a> HeadMapInput<'a> {
    /// The buffer at the kernel's weight binding.
    pub(crate) fn weight(&self, ctx: &'a GpuContext) -> &'a wgpu::Buffer {
        match self {
            Self::SiluRms { weight, .. } => weight.buffer(),
            _ => &ctx.dummy_storage,
        }
    }

    pub(crate) fn uniforms(&self, rows: usize, map: &HeadMap, grid_x: u32) -> HeadMapUniforms {
        let (input, eps, scale) = match *self {
            HeadMapInput::Ready => (0, 0.0, 1.0),
            HeadMapInput::L2 { eps, scale } => (1, eps, scale),
            HeadMapInput::SiluRms { eps, .. } => (2, eps, 1.0),
        };
        HeadMapUniforms {
            rows: rows as u32,
            n_heads: map.n_heads as u32,
            dim: map.dim as u32,
            input,
            eps,
            scale,
            grid_x,
            _pad: 0,
        }
    }
}

const HEAD_MAP_WGSL: &str = r#"
struct Uniforms {
    rows: u32,
    n_heads: u32,
    dim: u32,
    input: u32,
    eps: f32,
    scale: f32,
    grid_x: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> columns: array<COLUMN>;
@group(0) @binding(3) var<storage, read> weight: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> tile: array<vec4<f32>, 512>; // 8 rows of up to 256
var<workgroup> gain: array<f32, 8>;

fn column(i: u32) -> vec4<f32> {
    let w = columns[i];
    return LOAD;
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job = wg.y * u.grid_x + wg.x;
    let h = job % u.n_heads;
    let first = (job / u.n_heads) * 8u;
    if (first >= u.rows) { return; }
    let n = min(8u, u.rows - first);
    let tid = lid.x;
    let d4 = u.dim >> 2u;

    var i = tid;
    while (i < n * d4) {
        let r = i / d4;
        var v = x[((first + r) * u.n_heads + h) * d4 + (i - r * d4)];
        if (u.input == 2u) { v = v / (vec4<f32>(1.0) + exp(-v)); }
        tile[i] = v;
        i += 128u;
    }
    workgroupBarrier();

    if (u.input != 0u) {
        if (tid < n) {
            var s = 0.0;
            for (var c = 0u; c < d4; c++) {
                let v = tile[tid * d4 + c];
                s += dot(v, v);
            }
            if (u.input == 2u) { s = s / f32(u.dim); }
            gain[tid] = inverseSqrt(s + u.eps) * u.scale;
        }
        workgroupBarrier();
        i = tid;
        while (i < n * d4) {
            let r = i / d4;
            var v = tile[i] * gain[r];
            if (u.input == 2u) { v *= weight[h * d4 + (i - r * d4)]; }
            tile[i] = v;
            i += 128u;
        }
        workgroupBarrier();
    }

    var j = tid;
    while (j < u.dim) {
        let at = (h * u.dim + j) * d4;
        let to = h * u.dim + j;
        let stride = u.n_heads * u.dim;
        if (n == 1u) {
            var y = 0.0;
            for (var c = 0u; c < d4; c++) { y += dot(tile[c], column(at + c)); }
            out[first * stride + to] = y;
        } else {
            var lo = vec4<f32>(0.0);
            var hi = vec4<f32>(0.0);
            for (var c = 0u; c < d4; c++) {
                let b = column(at + c);
                lo += vec4<f32>(dot(tile[c], b), dot(tile[d4 + c], b), dot(tile[2u * d4 + c], b), dot(tile[3u * d4 + c], b));
                hi += vec4<f32>(dot(tile[4u * d4 + c], b), dot(tile[5u * d4 + c], b), dot(tile[6u * d4 + c], b), dot(tile[7u * d4 + c], b));
            }
            for (var r = 0u; r < n; r++) {
                out[(first + r) * stride + to] = select(hi[r & 3u], lo[r & 3u], r < 4u);
            }
        }
        j += 128u;
    }
}
"#;

fn head_map_wgsl(dtype: WeightDtype) -> &'static str {
    static F32: OnceLock<String> = OnceLock::new();
    static F16: OnceLock<String> = OnceLock::new();
    match dtype {
        WeightDtype::F32 => F32.get_or_init(|| {
            HEAD_MAP_WGSL
                .replace("COLUMN", "vec4<f32>")
                .replace("LOAD", "w")
        }),
        _ => F16.get_or_init(|| {
            HEAD_MAP_WGSL.replace("COLUMN", "vec2<u32>").replace(
                "LOAD",
                "vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y))",
            )
        }),
    }
}

impl Ops {
    /// `x [B, T, n_heads, dim]`, normalized as `input` says, through each head's map.
    pub fn head_map(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        map: &HeadMap,
        input: HeadMapInput<'_>,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.len() != 4 || shape[2] != map.n_heads || shape[3] != map.dim {
            return Err(MelatoninError::ShapeMismatch(format!(
                "head_map: {shape:?} through {} maps of {}",
                map.n_heads, map.dim
            )));
        }
        let rows = shape[0] * shape[1];
        let out = self.alloc_tensor("head-map-out", shape.to_vec(), DType::F32);
        let (wx, wy, grid_x) = dispatch_rows(rows.div_ceil(HEAD_MAP_ROWS) * map.n_heads);
        if wx == 0 {
            return Ok(out);
        }
        let cached = map.pipeline(self);
        let (uc, uo) = uniforms.push(&input.uniforms(rows, map, grid_x));
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("head-map"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: map.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: input.weight(&self.ctx).as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, "head-map", &cached, bg, uo, wx, wy);
        Ok(out)
    }
}
