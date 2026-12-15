use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{
    MATMUL_GEMV_F16_WGSL, MATMUL_GEMV_Q4F32_WGSL, MATMUL_GEMV_WGSL, MATMUL_TILED_F16_WGSL,
    MATMUL_TILED_Q4F32_WGSL, MATMUL_TILED_WGSL,
};
use crate::ops::{Ops, dispatch_rows};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulUniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
}

impl Ops {
    /// Linear projection `Y = X @ W^T (+ bias)` over all leading dimensions of `X` (`[..., K] -> [..., N]`).
    ///
    /// Automatically dispatches coalesced GEMV for `M <= 4` (decode) and tiled GEMM for `M > 4`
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
            return Err(MelatoninError::ShapeMismatch(
                "linear input has rank 0".into(),
            ));
        }
        let k = *shape.last().unwrap();
        if k != w.cols {
            return Err(MelatoninError::ShapeMismatch(format!(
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
        let is_q4 = w.dtype == WeightDtype::Q4F32;
        let (label, wgsl) = match (use_gemv, w.dtype) {
            (true, WeightDtype::F32) => ("matmul-gemv", MATMUL_GEMV_WGSL),
            (true, WeightDtype::F16) => ("matmul-gemv-f16", MATMUL_GEMV_F16_WGSL),
            (true, WeightDtype::Q4F32) => ("matmul-gemv-q4f32", MATMUL_GEMV_Q4F32_WGSL),
            (false, WeightDtype::F32) => ("matmul-tiled", MATMUL_TILED_WGSL),
            (false, WeightDtype::F16) => ("matmul-tiled-f16", MATMUL_TILED_F16_WGSL),
            (false, WeightDtype::Q4F32) => ("matmul-tiled-q4f32", MATMUL_TILED_Q4F32_WGSL),
        };

        let cached = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, true),
            ];
            self.kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        };

        let bias_buf = bias.map(|b| b.buffer()).unwrap_or(&self.ctx.dummy_storage);
        let has_bias = u32::from(bias.is_some());

        for chunk in &w.chunks {
            let total_wg = if use_gemv {
                chunk.rows.div_ceil(4) * m
            } else if is_q4 {
                chunk.rows.div_ceil(32) * m.div_ceil(32)
            } else {
                chunk.rows.div_ceil(16) * m.div_ceil(16)
            };
            let (wg_x, wg_y, grid_x) = dispatch_rows(total_wg);
            if wg_x == 0 {
                continue;
            }
            let u = MatmulUniforms {
                m: m as u32,
                n_chunk: chunk.rows as u32,
                n_total: n_total as u32,
                k: k as u32,
                col_offset: chunk.row_start as u32,
                has_bias,
                grid_x,
                _pad1: 0,
            };
            let (u_chunk, u_off) = uniforms.push(&u);
            let bg = if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 matrix chunk missing scales buffer".into())
                })?;
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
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
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: scale_buf.as_entire_binding(),
                            },
                        ],
                    })
            } else {
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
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
                    })
            };

            let pass_label = if self.profiler.is_active() {
                if n_total >= 32_768 {
                    format!("{label}(lm_head)")
                } else {
                    format!("{label}({n_total}x{k})")
                }
            } else {
                String::new()
            };
            let mut pass = self.begin_pass(
                encoder,
                if pass_label.is_empty() {
                    label
                } else {
                    &pass_label
                },
            );
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        Ok(out)
    }
}
