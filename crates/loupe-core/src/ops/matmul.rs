use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{LoupeError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{MATMUL_GEMV_WGSL, MATMUL_TILED_WGSL};
use crate::ops::Ops;
use crate::tensor::{DType, Matrix, Tensor};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulUniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    _pad0: u32,
    _pad1: u32,
}

impl Ops {
    /// Linear projection `Y = X @ W^T (+ bias)` over all leading dimensions of `X` (`[..., K] -> [..., N]`).
    ///
    /// Automatically dispatches coalesced GEMV for `M <= 4` (decode) and 16x16 tiled GEMM for `M > 4`
    /// (prefill), iterating over row-sharded `Matrix` chunks when `W` exceeds `max_storage_buffer_binding_size`.
    pub fn linear(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w: &Matrix,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let shape = x.shape();
        if shape.is_empty() {
            return Err(LoupeError::ShapeMismatch("linear input has rank 0".into()));
        }
        let k = *shape.last().unwrap();
        if k != w.cols {
            return Err(LoupeError::ShapeMismatch(format!(
                "linear k mismatch: input last dim {k}, weight cols {}",
                w.cols
            )));
        }
        let m: usize = shape[..shape.len() - 1].iter().product();
        let n_total = w.rows;

        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = n_total;
        let out = self.alloc_tensor("linear-out", out_shape, DType::F32);

        let use_gemv = m <= 4;
        let (label, wgsl) = if use_gemv {
            ("matmul-gemv", MATMUL_GEMV_WGSL)
        } else {
            ("matmul-tiled", MATMUL_TILED_WGSL)
        };

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);

        let bias_buf = bias.map(|b| b.buffer()).unwrap_or(&self.ctx.dummy_storage);
        let has_bias = u32::from(bias.is_some());

        for chunk in &w.chunks {
            let u = MatmulUniforms {
                m: m as u32,
                n_chunk: chunk.rows as u32,
                n_total: n_total as u32,
                k: k as u32,
                col_offset: chunk.row_start as u32,
                has_bias,
                _pad0: 0,
                _pad1: 0,
            };
            let (u_chunk, u_off) = uniforms.push(&u);
            let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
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
                        resource: chunk.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: bias_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            if use_gemv {
                let wg_x = (chunk.rows as u32).div_ceil(4);
                let wg_y = m as u32;
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            } else {
                let wg_x = (chunk.rows as u32).div_ceil(16);
                let wg_y = (m as u32).div_ceil(16);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        Ok(out)
    }
}
