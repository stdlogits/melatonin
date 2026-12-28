//! Block attention residuals: a router scores each source of a sublayer (the embedding, the sum
//! each closed cell of layers left, the running cell) and mixes them into what the sublayer reads.

use std::fmt::Write;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};

use crate::device::{GpuContext, UniformArena};
use crate::error::{MelatoninError, Result};
use crate::kernel::{CachedPipeline, bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders_fast::wgsl_with_subgroups;
use crate::ops::{Ops, dispatch_rows};
use crate::tensor::{DType, Tensor};

/// The most sources one router mixes: with its weights and two outputs they fill the eight storage
/// buffers WebGPU guarantees a stage.
pub const MAX_ROUTE_SOURCES: usize = 5;

/// Slots kept for the biases between the query and the norm weight (a multiple of `vec4`).
const BIAS_SLOTS: usize = 8;

/// One router's weights, with those of the RMSNorm that reads its mixture, in one buffer:
/// `[query (dim) | bias (8) | norm weight (dim)]`.
pub struct Router {
    pub packed: Tensor,
    pub n_sources: usize,
    pub dim: usize,
    /// Epsilon of the RMS each source is scored at.
    pub eps: f32,
    pub norm_eps: f32,
}

impl Router {
    pub fn new(
        ctx: &GpuContext,
        label: &str,
        query: &Tensor,
        bias: &Tensor,
        eps: f32,
        norm_weight: &Tensor,
        norm_eps: f32,
    ) -> Result<Self> {
        let (dim, n_sources) = (query.numel(), bias.numel());
        if !(2..=MAX_ROUTE_SOURCES).contains(&n_sources) {
            return Err(MelatoninError::Unsupported(format!(
                "{label} mixes {n_sources} sources (2 to {MAX_ROUTE_SOURCES} are supported)"
            )));
        }
        if !dim.is_multiple_of(4) || norm_weight.numel() != dim {
            return Err(MelatoninError::ShapeMismatch(format!(
                "{label}: query of {dim} (a multiple of 4) against a norm of {}",
                norm_weight.numel()
            )));
        }
        let packed = Tensor::from_f32_slice(
            ctx,
            label,
            vec![2 * dim + BIAS_SLOTS],
            &vec![0.0; 2 * dim + BIAS_SLOTS],
        )?;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        for (part, at) in [(query, 0), (bias, dim), (norm_weight, dim + BIAS_SLOTS)] {
            encoder.copy_buffer_to_buffer(
                part.buffer(),
                0,
                packed.buffer(),
                (at * 4) as u64,
                part.byte_size(),
            );
        }
        ctx.queue.submit([encoder.finish()]);
        Ok(Self {
            packed,
            n_sources,
            dim,
            eps,
            norm_eps,
        })
    }
}

/// What a route pass puts beside the mixture.
#[derive(Clone, Copy)]
pub(crate) enum RouteAux {
    /// The mixture after its RMSNorm.
    Normed = 0,
    /// The softmax weights over the sources, `[rows, n_sources]`.
    Weights = 1,
    /// Nothing: the weights are read, not computed.
    Given = 2,
    /// Nothing, and the mixture itself comes out after its RMSNorm.
    Only = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct RouteUniforms {
    pub num_rows: u32,
    pub dim: u32,
    pub eps: f32,
    pub norm_eps: f32,
    pub grid_x: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl Router {
    pub(crate) fn uniforms(&self, rows: usize, grid_x: u32) -> RouteUniforms {
        RouteUniforms {
            num_rows: rows as u32,
            dim: self.dim as u32,
            eps: self.eps,
            norm_eps: self.norm_eps,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }

    /// The kernel for this router: one workgroup per row. Bindings after the uniforms: the sources,
    /// the router's weights, the mixture and, unless `aux` is `Only`, the aux buffer.
    pub(crate) fn pipeline(&self, ops: &Ops, aux: RouteAux) -> Arc<CachedPipeline> {
        let n = self.n_sources as u32;
        let mut entries = vec![bgl_uniform_dynamic(0)];
        entries.extend((1..=n + 1).map(|b| bgl_storage(b, true)));
        entries.push(bgl_storage(n + 2, false));
        if !matches!(aux, RouteAux::Only) {
            entries.push(bgl_storage(n + 3, matches!(aux, RouteAux::Given)));
        }
        ops.kernels.get_or_compile_with_layout(
            aux.label(),
            route_wgsl(self.n_sources, aux, ops.ctx.can_use_subgroup_32_exact()),
            "main",
            &entries,
        )
    }
}

impl RouteAux {
    fn label(self) -> &'static str {
        match self {
            Self::Normed => "route-norm",
            Self::Weights => "route-weights",
            Self::Given => "route-given",
            Self::Only => "route-norm-only",
        }
    }
}

fn route_wgsl(n: usize, aux: RouteAux, sg32: bool) -> &'static str {
    const KINDS: usize = (MAX_ROUTE_SOURCES + 1) * 4 * 2;
    static SOURCES: [OnceLock<String>; KINDS] = [const { OnceLock::new() }; KINDS];
    SOURCES[(n * 4 + aux as usize) * 2 + usize::from(sg32)].get_or_init(|| {
        let body = write_route(n, aux, sg32).expect("writing to a String");
        if sg32 {
            wgsl_with_subgroups(&body)
        } else {
            body
        }
    })
}

fn write_route(
    n: usize,
    aux: RouteAux,
    sg32: bool,
) -> std::result::Result<String, std::fmt::Error> {
    let lanes = if sg32 { 32 } else { 64 };
    let given = matches!(aux, RouteAux::Given);
    let only = matches!(aux, RouteAux::Only);
    let mut s = String::from(
        "struct Uniforms { num_rows: u32, dim: u32, eps: f32, norm_eps: f32, grid_x: u32, _pad0: u32, _pad1: u32, _pad2: u32, };\n\
         @group(0) @binding(0) var<uniform> u: Uniforms;\n",
    );
    for i in 0..n {
        writeln!(
            s,
            "@group(0) @binding({}) var<storage, read> s{i}: array<vec4<f32>>;",
            i + 1
        )?;
    }
    writeln!(
        s,
        "@group(0) @binding({}) var<storage, read> router: array<vec4<f32>>;\n\
         @group(0) @binding({}) var<storage, read_write> mix_out: array<vec4<f32>>;",
        n + 1,
        n + 2,
    )?;
    if !only {
        writeln!(
            s,
            "@group(0) @binding({}) var<storage, {}> aux: array<{}>;",
            n + 3,
            if given { "read" } else { "read_write" },
            if matches!(aux, RouteAux::Normed) {
                "vec4<f32>"
            } else {
                "f32"
            },
        )?;
    }
    if !sg32 {
        // Radix-4 sums over the 64 threads.
        s.push_str("var<workgroup> shared_sum: array<array<vec4<f32>, 3>, 64>;\n");
    }
    writeln!(
        s,
        "@compute @workgroup_size({lanes}, 1, 1)\n\
         fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         let row = wg.y * u.grid_x + wg.x;\n\
         if (row >= u.num_rows) {{ return; }}\n\
         let tid = lid.x;\n\
         let d4 = u.dim >> 2u;\n\
         let base = row * d4;\n\
         let width = f32(u.dim);\n\
         var i = tid;"
    )?;
    // Sums in `sums[0..3]`: dots with the query, then squares, by source.
    let reduce = |s: &mut String, vecs: usize| -> std::fmt::Result {
        if sg32 {
            for v in 0..vecs {
                writeln!(s, "sums[{v}] = subgroupAdd(sums[{v}]);")?;
            }
            return Ok(());
        }
        s.push_str("shared_sum[tid] = sums;\nworkgroupBarrier();\n");
        for step in [16, 4, 1] {
            writeln!(s, "if (tid < {step}u) {{")?;
            for v in 0..vecs {
                writeln!(
                    s,
                    "shared_sum[tid][{v}] += shared_sum[tid + {step}u][{v}] + shared_sum[tid + {}u][{v}] + shared_sum[tid + {}u][{v}];",
                    2 * step,
                    3 * step
                )?;
            }
            s.push_str("}\nworkgroupBarrier();\n");
        }
        for v in 0..vecs {
            writeln!(s, "sums[{v}] = shared_sum[0][{v}];")?;
        }
        if vecs == 3 {
            // The next sum writes the same memory.
            s.push_str("workgroupBarrier();\n");
        }
        Ok(())
    };
    if given {
        for i in 0..n {
            writeln!(s, "let w{i} = aux[row * {n}u + {i}u];")?;
        }
    } else {
        s.push_str("var sums = array<vec4<f32>, 3>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));\nwhile (i < d4) {\nlet q = router[i];\n");
        for i in 0..n {
            let (dot, square) = (i, i + n);
            writeln!(
                s,
                "let v{i} = s{i}[base + i];\nsums[{}][{}] += dot(v{i}, q);\nsums[{}][{}] += dot(v{i}, v{i});",
                dot / 4,
                dot % 4,
                square / 4,
                square % 4
            )?;
        }
        writeln!(s, "i += {lanes}u;\n}}")?;
        reduce(&mut s, 3)?;
        for i in 0..n {
            let (dot, square) = (i, i + n);
            writeln!(
                s,
                "let l{i} = sums[{}][{}] * inverseSqrt(sums[{}][{}] / width + u.eps) + router[d4 + {}u][{}];",
                dot / 4,
                dot % 4,
                square / 4,
                square % 4,
                i / 4,
                i % 4
            )?;
        }
        let top = (1..n).fold("l0".to_owned(), |m, i| format!("max({m}, l{i})"));
        writeln!(s, "let top = {top};")?;
        for i in 0..n {
            writeln!(s, "let e{i} = exp(l{i} - top);")?;
        }
        let total = (0..n)
            .map(|i| format!("e{i}"))
            .collect::<Vec<_>>()
            .join(" + ");
        writeln!(s, "let total = {total};")?;
        for i in 0..n {
            writeln!(s, "let w{i} = e{i} / total;")?;
        }
        if matches!(aux, RouteAux::Weights) {
            s.push_str("if (tid == 0u) {\n");
            for i in 0..n {
                writeln!(s, "aux[row * {n}u + {i}u] = w{i};")?;
            }
            s.push_str("}\n");
        }
    }
    let mixture = (0..n)
        .map(|i| format!("w{i} * s{i}[base + i]"))
        .collect::<Vec<_>>()
        .join(" + ");
    writeln!(
        s,
        "i = tid;\nvar square = 0.0;\nwhile (i < d4) {{\nlet m = {mixture};\nmix_out[base + i] = m;\nsquare += dot(m, m);\ni += {lanes}u;\n}}"
    )?;
    if only || matches!(aux, RouteAux::Normed) {
        s.push_str("sums[0] = vec4<f32>(square, 0.0, 0.0, 0.0);\n");
        reduce(&mut s, 1)?;
        writeln!(
            s,
            "let gain = inverseSqrt(sums[0].x / width + u.norm_eps);\ni = tid;\nwhile (i < d4) {{\n{}[base + i] = mix_out[base + i] * gain * router[d4 + 2u + i];\ni += {lanes}u;\n}}",
            if only { "mix_out" } else { "aux" }
        )?;
    }
    s.push_str("}\n");
    Ok(s)
}

impl Ops {
    /// The mixture of `sources` a sublayer reads and that mixture after the sublayer's RMSNorm, in
    /// one dispatch: `(mixture, normed)`, each `[B, T, dim]`.
    pub fn route_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        sources: &[&Tensor],
        router: &Router,
    ) -> Result<(Tensor, Tensor)> {
        let normed = self.alloc_tensor("route-normed", sources[0].shape().to_vec(), DType::F32);
        let mixture = self.route_pass(
            encoder,
            uniforms,
            sources,
            router,
            RouteAux::Normed,
            &normed,
        )?;
        Ok((mixture, normed))
    }

    /// The mixture of `sources` and the weight each source got: `([B, T, dim], [B, T, n_sources])`.
    pub fn route_weights(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        sources: &[&Tensor],
        router: &Router,
    ) -> Result<(Tensor, Tensor)> {
        let mut shape = sources[0].shape().to_vec();
        *shape.last_mut().expect("rank >= 1") = router.n_sources;
        let weights = self.alloc_tensor("route-weights", shape, DType::F32);
        let mixture = self.route_pass(
            encoder,
            uniforms,
            sources,
            router,
            RouteAux::Weights,
            &weights,
        )?;
        Ok((mixture, weights))
    }

    /// The mixture of `sources` at `weights` (`[B, T, n_sources]`), for weights a hook rewrote.
    pub fn route_given(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        sources: &[&Tensor],
        router: &Router,
        weights: &Tensor,
    ) -> Result<Tensor> {
        self.route_pass(encoder, uniforms, sources, router, RouteAux::Given, weights)
    }

    fn route_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        sources: &[&Tensor],
        router: &Router,
        aux: RouteAux,
        aux_tensor: &Tensor,
    ) -> Result<Tensor> {
        let n = router.n_sources;
        let shape = sources[0].shape();
        if sources.len() != n || sources.iter().any(|s| s.shape() != shape) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "a router of {n} sources got {:?}",
                sources.iter().map(|s| s.shape()).collect::<Vec<_>>()
            )));
        }
        let mixture = self.alloc_tensor("route-mixture", shape.to_vec(), DType::F32);
        let (wx, wy, grid_x) = dispatch_rows(mixture.numel() / router.dim);
        if wx == 0 {
            return Ok(mixture);
        }
        let label = aux.label();
        let cached = router.pipeline(self, aux);
        let (uc, uo) = uniforms.push(&router.uniforms(mixture.numel() / router.dim, grid_x));
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.binding(uc),
        }];
        let buffers = sources
            .iter()
            .copied()
            .chain([&router.packed, &mixture, aux_tensor]);
        entries.extend(buffers.enumerate().map(|(i, t)| wgpu::BindGroupEntry {
            binding: i as u32 + 1,
            resource: t.buffer().as_entire_binding(),
        }));
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cached.bind_group_layout,
                entries: &entries,
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        Ok(mixture)
    }
}
