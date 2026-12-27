use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::fast::shaders::{
    FAST_GATE_UP_ACT_F16_PORTABLE_WGSL, FAST_QKV_GEMV_F16_PORTABLE_WGSL,
    fast_gate_up_act_f16_hw_sg32_wgsl, fast_gate_up_act_f16_hw_sg64_wgsl,
    fast_gate_up_act_q4f32_sg32_wgsl, fast_gate_up_act_q4f32_sg64_wgsl,
    fast_qkv_gemv_f16_hw_sg32_wgsl, fast_qkv_gemv_f16_hw_sg64_wgsl,
};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{
    MATMUL_GEMV_F16_WGSL, MATMUL_GEMV_Q4F32_WGSL, MATMUL_GEMV_WGSL, MATMUL_TILED_F16_WGSL,
    MATMUL_TILED_Q4F32_WGSL, MATMUL_TILED_WGSL,
};
use crate::ops::shaders_fast::{
    MATMUL_GEMV_F16_VEC4_WGSL, MATMUL_GEMV_F32_VEC4_WGSL, MATMUL_TILED_F16_64X64_WGSL,
    MATMUL_TILED_F16_HW_64X64_WGSL, MATMUL_TILED_F16_HW_64X128_WGSL, MATMUL_TILED_F32_64X64_WGSL,
    MATMUL_TILED_GATE_UP_ACT_F16_HW_64X64_WGSL, MATMUL_TILED_Q4F32_64X32_WGSL,
    MATMUL_TILED_QKV_F16_HW_64X128_WGSL, matmul_gemv_f16_hw_sg32_n4_wgsl,
    matmul_gemv_f16_hw_sg32_wgsl, matmul_gemv_f16_hw_sg64_wgsl, matmul_gemv_f16_sg64_wgsl,
    matmul_gemv_f32_sg32_wgsl, matmul_gemv_f32_sg64_wgsl, matmul_gemv_q4f32_sg32_wgsl,
    matmul_gemv_q4f32_sg64_wgsl,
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
        let k_mod8 = k.is_multiple_of(8);
        let k_mod4 = k.is_multiple_of(4);
        let has_sg64 = self.ctx.can_use_subgroup_64();
        let has_sg32 = self.ctx.can_use_subgroup_32_exact();
        let has_f16 = self.ctx.has_shader_f16;

        #[derive(Clone, Copy)]
        enum MatmulPlan {
            GemvRows4,
            GemvRows8,
            Tiled16x16,
            Tiled32x32,
            Tiled64x32,
            Tiled64x64,
            Tiled64x128,
        }

        let (label, wgsl, plan): (&'static str, &'static str, MatmulPlan) =
            match (use_gemv, w.dtype) {
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg32 && n_total <= 2048 => (
                    "matmul-gemv-f16-hw-sg32-n4",
                    matmul_gemv_f16_hw_sg32_n4_wgsl(),
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg32 => (
                    "matmul-gemv-f16-hw-sg32",
                    matmul_gemv_f16_hw_sg32_wgsl(),
                    MatmulPlan::GemvRows8,
                ),
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg64 => (
                    "matmul-gemv-f16-hw-sg64",
                    matmul_gemv_f16_hw_sg64_wgsl(),
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::F16) if k_mod8 && has_sg64 => (
                    "matmul-gemv-f16-sg64",
                    matmul_gemv_f16_sg64_wgsl(),
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::F16) if k_mod8 => (
                    "matmul-gemv-f16-vec4",
                    MATMUL_GEMV_F16_VEC4_WGSL,
                    MatmulPlan::GemvRows8,
                ),
                (true, WeightDtype::F16) => (
                    "matmul-gemv-f16",
                    MATMUL_GEMV_F16_WGSL,
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::F32) if k_mod4 && has_sg32 => (
                    "matmul-gemv-f32-sg32",
                    matmul_gemv_f32_sg32_wgsl(),
                    MatmulPlan::GemvRows8,
                ),
                (true, WeightDtype::F32) if k_mod4 && has_sg64 => (
                    "matmul-gemv-f32-sg64",
                    matmul_gemv_f32_sg64_wgsl(),
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::F32) if k_mod4 => (
                    "matmul-gemv-f32-vec4",
                    MATMUL_GEMV_F32_VEC4_WGSL,
                    MatmulPlan::GemvRows8,
                ),
                (true, WeightDtype::F32) => {
                    ("matmul-gemv", MATMUL_GEMV_WGSL, MatmulPlan::GemvRows4)
                }
                (true, WeightDtype::Q4F32) if has_sg32 => (
                    "matmul-gemv-q4f32-sg32",
                    matmul_gemv_q4f32_sg32_wgsl(),
                    MatmulPlan::GemvRows8,
                ),
                (true, WeightDtype::Q4F32) if has_sg64 => (
                    "matmul-gemv-q4f32-sg64",
                    matmul_gemv_q4f32_sg64_wgsl(),
                    MatmulPlan::GemvRows4,
                ),
                (true, WeightDtype::Q4F32) => (
                    "matmul-gemv-q4f32",
                    MATMUL_GEMV_Q4F32_WGSL,
                    MatmulPlan::GemvRows4,
                ),
                (false, WeightDtype::F16)
                    if k_mod4
                        && has_f16
                        && m >= 128
                        && n_total >= 512
                        && m * n_total >= 262_144 =>
                {
                    (
                        "matmul-tiled-f16-hw-64x128",
                        MATMUL_TILED_F16_HW_64X128_WGSL,
                        MatmulPlan::Tiled64x128,
                    )
                }
                (false, WeightDtype::F16) if k_mod4 && has_f16 && n_total > 32 => (
                    "matmul-tiled-f16-hw-64x64",
                    MATMUL_TILED_F16_HW_64X64_WGSL,
                    MatmulPlan::Tiled64x64,
                ),
                (false, WeightDtype::F16) if k_mod4 && n_total > 32 => (
                    "matmul-tiled-f16-64x64",
                    MATMUL_TILED_F16_64X64_WGSL,
                    MatmulPlan::Tiled64x64,
                ),
                (false, WeightDtype::F16) => (
                    "matmul-tiled-f16",
                    MATMUL_TILED_F16_WGSL,
                    MatmulPlan::Tiled16x16,
                ),
                (false, WeightDtype::F32) if k_mod4 && n_total > 32 => (
                    "matmul-tiled-f32-64x64",
                    MATMUL_TILED_F32_64X64_WGSL,
                    MatmulPlan::Tiled64x64,
                ),
                (false, WeightDtype::F32) => {
                    ("matmul-tiled", MATMUL_TILED_WGSL, MatmulPlan::Tiled16x16)
                }
                (false, WeightDtype::Q4F32) if m >= 32 => (
                    "matmul-tiled-q4f32-64x32",
                    MATMUL_TILED_Q4F32_64X32_WGSL,
                    MatmulPlan::Tiled64x32,
                ),
                (false, WeightDtype::Q4F32) => (
                    "matmul-tiled-q4f32",
                    MATMUL_TILED_Q4F32_WGSL,
                    MatmulPlan::Tiled32x32,
                ),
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
            let total_wg = match plan {
                MatmulPlan::GemvRows4 => chunk.rows.div_ceil(4) * m,
                MatmulPlan::GemvRows8 => chunk.rows.div_ceil(8) * m,
                MatmulPlan::Tiled16x16 => chunk.rows.div_ceil(16) * m.div_ceil(16),
                MatmulPlan::Tiled32x32 => chunk.rows.div_ceil(32) * m.div_ceil(32),
                MatmulPlan::Tiled64x32 => chunk.rows.div_ceil(32) * m.div_ceil(64),
                MatmulPlan::Tiled64x64 => chunk.rows.div_ceil(64) * m.div_ceil(64),
                MatmulPlan::Tiled64x128 => chunk.rows.div_ceil(128) * m.div_ceil(64),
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
            self.dispatch_1(
                encoder,
                uniforms,
                if pass_label.is_empty() {
                    label
                } else {
                    &pass_label
                },
                &cached,
                bg,
                u_off,
                wg_x,
                wg_y,
            );
        }

        Ok(out)
    }

    /// Fused `Q + K + V` projection (`F16`, single-chunk, no bias) returning `(q, k, v)`.
    /// Uses fused GEMV for decode (`m == 1`) and fused 64x128x32 tiled GEMM for prefill (`m >= 64`).
    /// Returns `Ok(None)` when ineligible so caller falls back to 3 separate `linear` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_qkv_m1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w_q: &Matrix,
        w_k: &Matrix,
        w_v: &Matrix,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        let shape = x.shape();
        let k = *shape.last().unwrap_or(&0);
        let m: usize = shape[..shape.len().saturating_sub(1)].iter().product();
        if m >= 64
            && self.ctx.has_shader_f16
            && w_q.dtype == WeightDtype::F16
            && w_k.dtype == WeightDtype::F16
            && w_v.dtype == WeightDtype::F16
            && w_q.chunks.len() == 1
            && w_k.chunks.len() == 1
            && w_v.chunks.len() == 1
            && w_q.cols == k
            && w_k.cols == k
            && w_v.cols == k
            && k.is_multiple_of(4)
            && w_q.rows >= 128
            && w_k.rows >= 128
            && w_v.rows >= 128
        {
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct TiledQkvU {
                m: u32,
                n_q: u32,
                n_k: u32,
                n_v: u32,
                k: u32,
                q_tiles: u32,
                qk_tiles: u32,
                grid_x: u32,
            }
            let mut q_shape = shape.to_vec();
            *q_shape.last_mut().unwrap() = w_q.rows;
            let mut k_shape = shape.to_vec();
            *k_shape.last_mut().unwrap() = w_k.rows;
            let mut v_shape = shape.to_vec();
            *v_shape.last_mut().unwrap() = w_v.rows;
            let y_q = self.alloc_tensor("fast-qkv-tiled-q", q_shape, DType::F32);
            let y_k = self.alloc_tensor("fast-qkv-tiled-k", k_shape, DType::F32);
            let y_v = self.alloc_tensor("fast-qkv-tiled-v", v_shape, DType::F32);
            let label = "matmul-tiled-qkv-f16-hw-64x128";
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                label,
                MATMUL_TILED_QKV_F16_HW_64X128_WGSL,
                "main",
                &entries,
            );
            let q_tiles = w_q.rows.div_ceil(128);
            let k_tiles = w_k.rows.div_ceil(128);
            let v_tiles = w_v.rows.div_ceil(128);
            let total_nt = q_tiles + k_tiles + v_tiles;
            let total_wg = total_nt * m.div_ceil(64);
            let (wx, wy, grid_x) = dispatch_rows(total_wg);
            let (uc, uo) = uniforms.push(&TiledQkvU {
                m: m as u32,
                n_q: w_q.rows as u32,
                n_k: w_k.rows as u32,
                n_v: w_v.rows as u32,
                k: k as u32,
                q_tiles: q_tiles as u32,
                qk_tiles: (q_tiles + k_tiles) as u32,
                grid_x,
            });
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
                            resource: x.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_q.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_k.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: w_v.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: y_q.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: y_k.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: y_v.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            return Ok(Some((y_q, y_k, y_v)));
        }
        if m != 1 {
            return Ok(None);
        }
        let has_hw_sg = self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_64();
        let can_fuse = w_q.dtype == WeightDtype::F16
            && w_k.dtype == WeightDtype::F16
            && w_v.dtype == WeightDtype::F16
            && w_q.chunks.len() == 1
            && w_k.chunks.len() == 1
            && w_v.chunks.len() == 1
            && w_q.cols == k
            && w_k.cols == k
            && w_v.cols == k
            && (if has_hw_sg {
                k.is_multiple_of(4)
            } else {
                k.is_multiple_of(8)
            });
        if !can_fuse {
            return Ok(None);
        }
        let mut q_shape = shape.to_vec();
        *q_shape.last_mut().unwrap() = w_q.rows;
        let mut k_shape = shape.to_vec();
        *k_shape.last_mut().unwrap() = w_k.rows;
        let mut v_shape = shape.to_vec();
        *v_shape.last_mut().unwrap() = w_v.rows;
        let y_q = self.alloc_tensor("fast-qkv-q", q_shape, DType::F32);
        let y_k = self.alloc_tensor("fast-qkv-k", k_shape, DType::F32);
        let y_v = self.alloc_tensor("fast-qkv-v", v_shape, DType::F32);

        let (label, wgsl, rows_per_wg) =
            if self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_32_exact() {
                ("fast-qkv-f16-hw-sg32", fast_qkv_gemv_f16_hw_sg32_wgsl(), 8)
            } else if has_hw_sg {
                ("fast-qkv-f16-hw-sg64", fast_qkv_gemv_f16_hw_sg64_wgsl(), 4)
            } else {
                ("fast-qkv-f16-portable", FAST_QKV_GEMV_F16_PORTABLE_WGSL, 8)
            };
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_q: u32,
            n_k: u32,
            n_v: u32,
            k: u32,
            wg_q: u32,
            wg_k: u32,
            grid_x: u32,
            _pad: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let wg_q = w_q.rows.div_ceil(rows_per_wg);
        let wg_k = w_k.rows.div_ceil(rows_per_wg);
        let wg_v = w_v.rows.div_ceil(rows_per_wg);
        let (wx, wy, grid_x) = dispatch_rows(wg_q + wg_k + wg_v);
        let (uc, uo) = uniforms.push(&U {
            n_q: w_q.rows as u32,
            n_k: w_k.rows as u32,
            n_v: w_v.rows as u32,
            k: k as u32,
            wg_q: wg_q as u32,
            wg_k: wg_k as u32,
            grid_x,
            _pad: 0,
        });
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
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_q.chunks[0].buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w_k.chunks[0].buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: w_v.chunks[0].buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: y_q.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: y_k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: y_v.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        Ok(Some((y_q, y_k, y_v)))
    }

    /// Fused `act(x @ W_gate^T) * (x @ W_up^T)` for BOTH decode (`m == 1`) AND prefill (`m > 4`, F16 HW)
    /// (`act_mode`: `0` = SiLU, `1` = GeLU-tanh). Returns `Ok(None)` when ineligible.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_gate_up_act_m1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w_gate: &Matrix,
        w_up: &Matrix,
        act_mode: u32,
    ) -> Result<Option<Tensor>> {
        let shape = x.shape();
        let k = *shape.last().unwrap_or(&0);
        let m: usize = shape[..shape.len().saturating_sub(1)].iter().product();
        if w_gate.chunks.len() != 1
            || w_up.chunks.len() != 1
            || w_gate.rows != w_up.rows
            || w_gate.cols != k
            || w_up.cols != k
            || w_gate.dtype != w_up.dtype
        {
            return Ok(None);
        }
        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = w_gate.rows;
        if m > 4
            && w_gate.dtype == WeightDtype::F16
            && self.ctx.has_shader_f16
            && k.is_multiple_of(4)
            && w_gate.rows > 32
        {
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct TiledGuU {
                m: u32,
                n: u32,
                k: u32,
                act_mode: u32,
                grid_x: u32,
                _pad0: u32,
                _pad1: u32,
                _pad2: u32,
            }
            let out = self.alloc_tensor("fast-gate-up-tiled", out_shape, DType::F32);
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            let label = "matmul-tiled-gate-up-f16-hw-64x64";
            let cached = self.kernels.get_or_compile_with_layout(
                label,
                MATMUL_TILED_GATE_UP_ACT_F16_HW_64X64_WGSL,
                "main",
                &entries,
            );
            let total_wg = w_gate.rows.div_ceil(64) * m.div_ceil(64);
            let (wx, wy, grid_x) = dispatch_rows(total_wg);
            let (uc, uo) = uniforms.push(&TiledGuU {
                m: m as u32,
                n: w_gate.rows as u32,
                k: k as u32,
                act_mode,
                grid_x,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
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
                            resource: x.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_gate.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_up.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            return Ok(Some(out));
        }
        if m != 1 {
            return Ok(None);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n: u32,
            k: u32,
            act_mode: u32,
            grid_x: u32,
        }
        let has_hw_sg = self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_64();
        if w_gate.dtype == WeightDtype::F16
            && (if has_hw_sg {
                k.is_multiple_of(4)
            } else {
                k.is_multiple_of(8)
            })
        {
            let out = self.alloc_tensor("fast-gate-up-out", out_shape, DType::F32);
            let (label, wgsl, rows_per_wg) =
                if self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_32_exact() {
                    (
                        "fast-gate-up-f16-hw-sg32",
                        fast_gate_up_act_f16_hw_sg32_wgsl(),
                        4,
                    )
                } else if has_hw_sg {
                    (
                        "fast-gate-up-f16-hw-sg64",
                        fast_gate_up_act_f16_hw_sg64_wgsl(),
                        2,
                    )
                } else {
                    (
                        "fast-gate-up-f16-portable",
                        FAST_GATE_UP_ACT_F16_PORTABLE_WGSL,
                        4,
                    )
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
            let (wx, wy, grid_x) = dispatch_rows(w_gate.rows.div_ceil(rows_per_wg));
            let (uc, uo) = uniforms.push(&U {
                n: w_gate.rows as u32,
                k: k as u32,
                act_mode,
                grid_x,
            });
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
                            resource: x.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_gate.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_up.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            return Ok(Some(out));
        }
        if w_gate.dtype == WeightDtype::Q4F32 && self.ctx.can_use_subgroup_64() {
            let (Some(sg), Some(su)) = (&w_gate.chunks[0].scales, &w_up.chunks[0].scales) else {
                return Ok(None);
            };
            let out = self.alloc_tensor("fast-gate-up-out", out_shape, DType::F32);
            let (label, wgsl, rows_per_wg) = if self.ctx.can_use_subgroup_32_exact() {
                (
                    "fast-gate-up-q4f32-sg32",
                    fast_gate_up_act_q4f32_sg32_wgsl(),
                    4,
                )
            } else {
                (
                    "fast-gate-up-q4f32-sg64",
                    fast_gate_up_act_q4f32_sg64_wgsl(),
                    2,
                )
            };
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
            ];
            let cached = self
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries);
            let (wx, wy, grid_x) = dispatch_rows(w_gate.rows.div_ceil(rows_per_wg));
            let (uc, uo) = uniforms.push(&U {
                n: w_gate.rows as u32,
                k: k as u32,
                act_mode,
                grid_x,
            });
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
                            resource: x.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_gate.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: sg.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: w_up.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: su.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: out.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            return Ok(Some(out));
        }
        Ok(None)
    }

    /// Linear GEMV/GEMM with optional fused activation epilogue (`epilogue`: `2` = GeLU-erf, `3` = GeLU-tanh).
    /// Supports both decode (`m == 1`, F16 HW + SG32) and prefill (`m > 4`, F16 HW tiled).
    #[allow(clippy::too_many_arguments)]
    pub fn try_linear_gemv_act_m1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w: &Matrix,
        bias: Option<&Tensor>,
        epilogue: u32,
    ) -> Result<Option<Tensor>> {
        let shape = x.shape();
        let k = *shape.last().unwrap_or(&0);
        let m: usize = shape[..shape.len().saturating_sub(1)].iter().product();
        if epilogue == 0
            || w.cols != k
            || w.dtype != WeightDtype::F16
            || !k.is_multiple_of(4)
            || !self.ctx.has_shader_f16
        {
            return Ok(None);
        }
        let n_total = w.rows;
        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = n_total;
        if m > 4 && n_total > 32 {
            let out = self.alloc_tensor("linear-act-tiled", out_shape, DType::F32);
            let use_64x128 = m >= 128 && n_total >= 512 && m * n_total >= 262_144;
            let (label, wgsl, bn) = if use_64x128 {
                (
                    "matmul-tiled-f16-hw-64x128",
                    MATMUL_TILED_F16_HW_64X128_WGSL,
                    128usize,
                )
            } else {
                (
                    "matmul-tiled-f16-hw-64x64",
                    MATMUL_TILED_F16_HW_64X64_WGSL,
                    64usize,
                )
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
                let total_wg = chunk.rows.div_ceil(bn) * m.div_ceil(64);
                let (wx, wy, grid_x) = dispatch_rows(total_wg);
                if wx == 0 {
                    continue;
                }
                let (uc, uo) = uniforms.push(&MatmulUniforms {
                    m: m as u32,
                    n_chunk: chunk.rows as u32,
                    n_total: n_total as u32,
                    k: k as u32,
                    col_offset: chunk.row_start as u32,
                    has_bias,
                    grid_x,
                    _pad1: epilogue,
                });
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
                self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            }
            return Ok(Some(out));
        }
        if m != 1 || !self.ctx.can_use_subgroup_32_exact() {
            return Ok(None);
        }
        let out = self.alloc_tensor("linear-act-out", out_shape, DType::F32);
        let (label, wgsl, rows_per_wg) = if n_total <= 2048 {
            (
                "matmul-gemv-f16-hw-sg32-n4",
                matmul_gemv_f16_hw_sg32_n4_wgsl(),
                4,
            )
        } else {
            ("matmul-gemv-f16-hw-sg32", matmul_gemv_f16_hw_sg32_wgsl(), 8)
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
            let (wx, wy, grid_x) = dispatch_rows(chunk.rows.div_ceil(rows_per_wg));
            if wx == 0 {
                continue;
            }
            let (uc, uo) = uniforms.push(&MatmulUniforms {
                m: 1,
                n_chunk: chunk.rows as u32,
                n_total: n_total as u32,
                k: k as u32,
                col_offset: chunk.row_start as u32,
                has_bias,
                grid_x,
                _pad1: epilogue,
            });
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
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        }
        Ok(Some(out))
    }

    /// Fused DeltaNet `in_proj_qkv` + `in_proj_z` GEMV for `m == 1`, single-chunk F16 + SG32.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_dn_qkvz_m1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w_qkv: &Matrix,
        w_z: &Matrix,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let shape = x.shape();
        let k = *shape.last().unwrap_or(&0);
        let m: usize = shape[..shape.len().saturating_sub(1)].iter().product();
        if m != 1
            || w_qkv.dtype != WeightDtype::F16
            || w_z.dtype != WeightDtype::F16
            || w_qkv.chunks.len() != 1
            || w_z.chunks.len() != 1
            || w_qkv.cols != k
            || w_z.cols != k
            || !k.is_multiple_of(4)
            || !(self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_32_exact())
        {
            return Ok(None);
        }
        let mut s_qkv = shape.to_vec();
        *s_qkv.last_mut().unwrap() = w_qkv.rows;
        let mut s_z = shape.to_vec();
        *s_z.last_mut().unwrap() = w_z.rows;
        let y_qkv = self.alloc_tensor("dn-qkv-out", s_qkv, DType::F32);
        let y_z = self.alloc_tensor("dn-z-out", s_z, DType::F32);
        let wg_qkv = w_qkv.rows.div_ceil(8);
        let wg_z = w_z.rows.div_ceil(8);
        let (wx, wy, grid_x) = dispatch_rows(wg_qkv + wg_z);
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_qkv: u32,
            n_z: u32,
            k: u32,
            wg_qkv: u32,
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
            bgl_storage(5, false),
        ];
        let label = "fast-deltanet-qkvz-f16-hw-sg32";
        let cached = self.kernels.get_or_compile_with_layout(
            label,
            crate::fast::shaders::fast_deltanet_qkvz_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            n_qkv: w_qkv.rows as u32,
            n_z: w_z.rows as u32,
            k: k as u32,
            wg_qkv: wg_qkv as u32,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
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
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_qkv.chunks[0].buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: w_z.chunks[0].buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: y_qkv.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: y_z.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        Ok(Some((y_qkv, y_z)))
    }
}
