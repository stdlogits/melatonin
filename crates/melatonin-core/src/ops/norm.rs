use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::fast::shaders::{
    FAST_ADD_LAYER_NORM_OOP_WGSL, FAST_ADD_RMS_NORM_OOP_WGSL, fast_add_layer_norm_oop_sg32_wgsl,
    fast_add_rms_norm_oop_sg32_wgsl,
};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::RMS_NORM_WGSL;
use crate::ops::shaders_b::{L2_NORM_WGSL, LAYER_NORM_WGSL, RMS_NORM_GATED_WGSL};
use crate::ops::shaders_fast::{
    RMS_NORM_VEC4_WGSL, layer_norm_vec4_sg32_wgsl, rms_norm_gated_vec4_sg32_wgsl,
    rms_norm_vec4_sg32_wgsl, rms_norm_vec4_sg64_wgsl,
};
use crate::ops::{Ops, dispatch_rows};
use crate::tensor::{DType, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormMode {
    Standard = 0,
    ZeroCentered = 1,
    Weightless = 2,
}

/// What a DeltaNet layer's gate goes through before it multiplies the normed output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GateAct {
    #[default]
    Silu,
    Sigmoid,
}

/// Label and source of the kernel for `RMSNorm(x, weight) * act(gate)`.
pub(crate) fn rms_norm_gated_kernel(act: GateAct, sg32: bool) -> (&'static str, &'static str) {
    static SIGMOID: OnceLock<String> = OnceLock::new();
    static SIGMOID_SG32: OnceLock<String> = OnceLock::new();
    match (act, sg32) {
        (GateAct::Silu, true) => ("rms-norm-gated-sg32", rms_norm_gated_vec4_sg32_wgsl()),
        (GateAct::Silu, false) => ("rms-norm-gated", RMS_NORM_GATED_WGSL),
        (GateAct::Sigmoid, true) => (
            "rms-norm-sigmoid-gated-sg32",
            SIGMOID_SG32.get_or_init(|| {
                rms_norm_gated_vec4_sg32_wgsl()
                    .replace("let silu_g = gv /", "let silu_g = vec4<f32>(1.0) /")
            }),
        ),
        (GateAct::Sigmoid, false) => (
            "rms-norm-sigmoid-gated",
            SIGMOID.get_or_init(|| {
                RMS_NORM_GATED_WGSL.replace("let silu_g = g /", "let silu_g = 1.0 /")
            }),
        ),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    w_rows: u32,
    _pad1: u32,
    _pad2: u32,
}

impl Ops {
    /// Exact `f32` RMSNorm over the last dimension of `x`. A weight of `n * dim` values is `n`
    /// weights the rows take in turn, as with one per head of `[B, T, n_heads, head_dim]`.
    pub fn rms_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        weight: Option<&Tensor>,
        eps: f32,
        mode: RmsNormMode,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.is_empty() {
            return Err(MelatoninError::ShapeMismatch(
                "rms_norm input has rank 0".into(),
            ));
        }
        let dim = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let w_rows = weight.map_or(0, |w| w.numel() / dim);
        if let Some(w) = weight
            && (w_rows == 0
                || w.numel() != w_rows * dim
                || (w_rows > 1 && shape.iter().nth_back(1) != Some(&w_rows)))
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "rms_norm weight len {} does not fit rows of {dim} in {shape:?}",
                w.numel()
            )));
        }

        let out = self.alloc_tensor("rms-norm-out", shape.to_vec(), DType::F32);
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(out);
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let (label, wgsl) = if dim.is_multiple_of(4) && self.ctx.can_use_subgroup_32_exact() {
            ("rms-norm-vec4-sg32", rms_norm_vec4_sg32_wgsl())
        } else if dim.is_multiple_of(4) && self.ctx.can_use_subgroup_64() {
            ("rms-norm-vec4-sg64", rms_norm_vec4_sg64_wgsl())
        } else if dim.is_multiple_of(4) {
            ("rms-norm-vec4", RMS_NORM_VEC4_WGSL)
        } else {
            ("rms-norm", RMS_NORM_WGSL)
        };
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);

        let u = RmsNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            mode: mode as u32,
            grid_x,
            w_rows: w_rows as u32,
            _pad1: 0,
            _pad2: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let w_buf = weight
            .map(|w| w.buffer())
            .unwrap_or(&self.ctx.dummy_storage);

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rms-norm"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });

        self.dispatch_1(
            encoder, uniforms, "rms-norm", &cached, bg, u_off, wg_x, wg_y,
        );

        Ok(out)
    }

    /// Exact `f32` LayerNorm over the last dimension of `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.is_empty() {
            return Err(MelatoninError::ShapeMismatch(
                "layer_norm input has rank 0".into(),
            ));
        }
        let dim = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let out = self.alloc_tensor("layer-norm-out", shape.to_vec(), DType::F32);
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(out);
        }

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct LayerNormUniforms {
            num_rows: u32,
            dim: u32,
            eps: f32,
            has_bias: u32,
            grid_x: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let (ln_label, ln_wgsl) = if dim.is_multiple_of(4) && self.ctx.can_use_subgroup_32_exact() {
            ("layer-norm-vec4-sg32", layer_norm_vec4_sg32_wgsl())
        } else {
            ("layer-norm", LAYER_NORM_WGSL)
        };
        let cached = self
            .kernels
            .get_or_compile_with_layout(ln_label, ln_wgsl, "main", &entries);
        let u = LayerNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            has_bias: u32::from(bias.is_some()),
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let b_buf = bias.map(|b| b.buffer()).unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("layer-norm"),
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
                        resource: weight.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, "layer-norm", &cached, bg, uo, wg_x, wg_y);
        Ok(out)
    }

    /// Gated RMSNorm: `RMSNorm(x, weight, eps) * act(gate)` over last dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_gated(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        gate: &Tensor,
        act: GateAct,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.is_empty() || x.numel() != gate.numel() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "rms_norm_gated mismatch: x={:?}, gate={:?}",
                x.shape(),
                gate.shape()
            )));
        }
        let dim = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let out = self.alloc_tensor("rms-norm-gated-out", shape.to_vec(), DType::F32);
        let use_sg32 = dim.is_multiple_of(4) && self.ctx.can_use_subgroup_32_exact();
        let (wg_x, wg_y, grid_x) = if use_sg32 {
            dispatch_rows(num_rows.div_ceil(4))
        } else {
            dispatch_rows(num_rows)
        };
        if wg_x == 0 {
            return Ok(out);
        }

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct RmsNormGatedUniforms {
            num_rows: u32,
            dim: u32,
            eps: f32,
            grid_x: u32,
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let (g_label, g_wgsl) = rms_norm_gated_kernel(act, use_sg32);
        let cached = self
            .kernels
            .get_or_compile_with_layout(g_label, g_wgsl, "main", &entries);
        let u = RmsNormGatedUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            grid_x,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rms-norm-gated"),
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
                        resource: gate.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: weight.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(
            encoder,
            uniforms,
            "rms-norm-gated",
            &cached,
            bg,
            uo,
            wg_x,
            wg_y,
        );
        Ok(out)
    }

    /// L2 normalization along the trailing dimension with optional scaling factor.
    pub fn l2_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        eps: f32,
        scale: f32,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.is_empty() {
            return Err(MelatoninError::ShapeMismatch(
                "l2_norm input has rank 0".into(),
            ));
        }
        let dim = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let out = self.alloc_tensor("l2-norm-out", shape.to_vec(), DType::F32);
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(out);
        }

        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct L2NormUniforms {
            num_rows: u32,
            dim: u32,
            eps: f32,
            scale: f32,
            grid_x: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("l2-norm", L2_NORM_WGSL, "main", &entries);
        let u = L2NormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            scale,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("l2-norm"),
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
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, "l2-norm", &cached, bg, uo, wg_x, wg_y);
        Ok(out)
    }

    /// Out-of-place fused `resid_out = resid + delta; norm_out = rms_norm(resid_out)` (`dim % 4 == 0`).
    /// Never mutates `resid` in-place, so it is safe even when `resid` is pinned by deferred hook reads.
    /// Returns `Ok(None)` when `dim % 4 != 0` so caller falls back to separate `add` + `rms_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_add_rms_norm_oop(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        resid: &Tensor,
        delta: &Tensor,
        weight: Option<&Tensor>,
        eps: f32,
        mode: RmsNormMode,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let shape = resid.shape();
        if shape.is_empty() || shape != delta.shape() {
            return Ok(None);
        }
        let dim = *shape.last().unwrap();
        if !dim.is_multiple_of(4) {
            return Ok(None);
        }
        if let Some(w) = weight
            && w.numel() != dim
        {
            return Ok(None);
        }
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let resid_out = self.alloc_tensor("add-rms-resid", shape.to_vec(), DType::F32);
        let norm_out = self.alloc_tensor("add-rms-norm", shape.to_vec(), DType::F32);
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(Some((resid_out, norm_out)));
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ];
        let (label, wgsl) = if self.ctx.can_use_subgroup_32_exact() {
            (
                "fast-add-rms-norm-oop-sg32",
                fast_add_rms_norm_oop_sg32_wgsl(),
            )
        } else {
            ("fast-add-rms-norm-oop", FAST_ADD_RMS_NORM_OOP_WGSL)
        };
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let (uc, uo) = uniforms.push(&RmsNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            mode: mode as u32,
            grid_x,
            w_rows: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let w_buf = weight
            .map(|w| w.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resid.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: delta.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: resid_out.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: norm_out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wg_x, wg_y);
        Ok(Some((resid_out, norm_out)))
    }

    /// Out-of-place fused `resid_out = resid + delta; norm_out = layer_norm(resid_out)` (`dim % 4 == 0`).
    /// Never mutates `resid` in-place, so it is safe even when `resid` is pinned by deferred hook reads.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_add_layer_norm_oop(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        resid: &Tensor,
        delta: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let shape = resid.shape();
        if shape.is_empty() || shape != delta.shape() {
            return Ok(None);
        }
        let dim = *shape.last().unwrap();
        if !dim.is_multiple_of(4) || weight.numel() != dim {
            return Ok(None);
        }
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        let resid_out = self.alloc_tensor("add-ln-resid", shape.to_vec(), DType::F32);
        let norm_out = self.alloc_tensor("add-ln-norm", shape.to_vec(), DType::F32);
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(Some((resid_out, norm_out)));
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            num_rows: u32,
            dim: u32,
            eps: f32,
            has_bias: u32,
            grid_x: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
            bgl_storage(6, false),
        ];
        let (label, wgsl) = if self.ctx.can_use_subgroup_32_exact() {
            ("fast-add-ln-oop-sg32", fast_add_layer_norm_oop_sg32_wgsl())
        } else {
            ("fast-add-ln-oop", FAST_ADD_LAYER_NORM_OOP_WGSL)
        };
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            has_bias: u32::from(bias.is_some()),
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let b_buf = bias.map(|b| b.buffer()).unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resid.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: delta.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: weight.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: resid_out.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: norm_out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wg_x, wg_y);
        Ok(Some((resid_out, norm_out)))
    }
}
