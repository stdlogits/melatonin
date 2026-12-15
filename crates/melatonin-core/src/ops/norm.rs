use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::RMS_NORM_WGSL;
use crate::ops::shaders_b::{L2_NORM_WGSL, LAYER_NORM_WGSL, RMS_NORM_GATED_WGSL};
use crate::ops::{Ops, dispatch_rows};
use crate::tensor::{DType, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RmsNormMode {
    Standard = 0,
    ZeroCentered = 1,
    Weightless = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

impl Ops {
    /// Exact `f32` RMSNorm over the last dimension of `x`.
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
        if let Some(w) = weight
            && w.numel() != dim
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "rms_norm weight len {} != dim {dim}",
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
        let cached =
            self.kernels
                .get_or_compile_with_layout("rms-norm", RMS_NORM_WGSL, "main", &entries);

        let u = RmsNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            mode: mode as u32,
            grid_x,
            _pad0: 0,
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

        let mut pass = self.begin_pass(encoder, "rms-norm");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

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
        let cached = self.kernels.get_or_compile_with_layout(
            "layer-norm",
            LAYER_NORM_WGSL,
            "main",
            &entries,
        );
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
        let mut pass = self.begin_pass(encoder, "layer-norm");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(out)
    }

    /// Gated RMSNorm: `RMSNorm(x, weight, eps) * silu(gate)` over last dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_gated(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        gate: &Tensor,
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
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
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
        let cached = self.kernels.get_or_compile_with_layout(
            "rms-norm-gated",
            RMS_NORM_GATED_WGSL,
            "main",
            &entries,
        );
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
        let mut pass = self.begin_pass(encoder, "rms-norm-gated");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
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
        let mut pass = self.begin_pass(encoder, "l2-norm");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(out)
    }
}
