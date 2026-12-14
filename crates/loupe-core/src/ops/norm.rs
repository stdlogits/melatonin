use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{LoupeError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::RMS_NORM_WGSL;
use crate::ops::{dispatch_rows, Ops};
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
            return Err(LoupeError::ShapeMismatch("rms_norm input has rank 0".into()));
        }
        let dim = *shape.last().unwrap();
        let num_rows: usize = shape[..shape.len() - 1].iter().product();
        if let Some(w) = weight {
            if w.numel() != dim {
                return Err(LoupeError::ShapeMismatch(format!(
                    "rms_norm weight len {} != dim {dim}",
                    w.numel()
                )));
            }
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
        let cached = self
            .kernels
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
        let w_buf = weight.map(|w| w.buffer()).unwrap_or(&self.ctx.dummy_storage);

        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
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

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rms-norm"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(out)
    }
}
