use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{
    ADD_WGSL, ARGMAX_LAST_WGSL, EMBED_F16_WGSL, EMBED_Q4F32_WGSL, EMBED_WGSL, SILU_MUL_WGSL,
};
use crate::ops::shaders_b::{
    ADD_POS_EMBED_WGSL, CONCAT_3_WGSL, GELU_MUL_WGSL, SCALE_WGSL, SIGMOID_MUL_WGSL,
    SLICE_LAST_WGSL, SOFTCAP_WGSL, SPLIT_3_WGSL, SPLIT_Q_GATE_WGSL, SPLIT_QKV_WGSL, UNARY_ACT_WGSL,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedUniforms {
    n_tokens: u32,
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LenUniforms {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxUniforms {
    batch: u32,
    seq_len: u32,
    vocab_size: u32,
    grid_x: u32,
}

impl Ops {
    /// Embedding lookup over a (possibly row-sharded) vocab `Matrix` `[vocab_size, dim]`.
    pub fn embed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        token_ids: &Tensor,
        weight: &Matrix,
        batch: usize,
        seq_len: usize,
    ) -> Result<Tensor> {
        let n_tokens = batch * seq_len;
        if token_ids.numel() != n_tokens {
            return Err(MelatoninError::ShapeMismatch(format!(
                "embed token_ids len {} != batch*seq_len {}",
                token_ids.numel(),
                n_tokens
            )));
        }
        let dim = weight.cols;
        let out = self.alloc_tensor("embed-out", vec![batch, seq_len, dim], DType::F32);
        let total = n_tokens * dim;
        let (wg_x, wg_y) = dispatch_2d(total, 256);
        if wg_x == 0 {
            return Ok(out);
        }

        let is_q4 = weight.dtype == WeightDtype::Q4F32;
        let (label, wgsl) = match weight.dtype {
            WeightDtype::F32 => ("embed", EMBED_WGSL),
            WeightDtype::F16 => ("embed-f16", EMBED_F16_WGSL),
            WeightDtype::Q4F32 => ("embed-q4f32", EMBED_Q4F32_WGSL),
        };
        let cached = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            self.kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        };

        for chunk in &weight.chunks {
            let u = EmbedUniforms {
                n_tokens: n_tokens as u32,
                dim: dim as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
            };
            let (u_chunk, u_off) = uniforms.push(&u);
            let bg = if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 embed chunk missing scales buffer".into())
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
                                resource: token_ids.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: scale_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: out.buffer().as_entire_binding(),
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
                                resource: token_ids.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out.buffer().as_entire_binding(),
                            },
                        ],
                    })
            };
            let mut pass = self.begin_pass(encoder, "embed");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        Ok(out)
    }

    /// Elementwise addition `out = a + b`.
    pub fn add(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "add shape mismatch: {:?} vs {:?}",
                a.shape(),
                b.shape()
            )));
        }
        let len = a.numel();
        let out = self.alloc_tensor("add-out", a.shape().to_vec(), DType::F32);
        let (wg_x, wg_y) = dispatch_2d(len, 256);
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
            .get_or_compile_with_layout("add", ADD_WGSL, "main", &entries);

        let u = LenUniforms {
            len: len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("add"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "add");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(out)
    }

    /// Elementwise `silu(gate) * up`.
    pub fn silu_mul(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        gate: &Tensor,
        up: &Tensor,
    ) -> Result<Tensor> {
        if gate.shape() != up.shape() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "silu_mul shape mismatch: {:?} vs {:?}",
                gate.shape(),
                up.shape()
            )));
        }
        let len = gate.numel();
        let out = self.alloc_tensor("silu-mul-out", gate.shape().to_vec(), DType::F32);
        let (wg_x, wg_y) = dispatch_2d(len, 256);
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
                .get_or_compile_with_layout("silu-mul", SILU_MUL_WGSL, "main", &entries);

        let u = LenUniforms {
            len: len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("silu-mul"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gate.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: up.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "silu-mul");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(out)
    }

    /// Compute GPU `argmax` of the last position's logits (`[B, T, V] -> [B]` `u32`).
    pub fn argmax_last(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        logits: &Tensor,
    ) -> Result<Tensor> {
        let s = logits.shape();
        if s.len() != 3 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "argmax_last expects 3D [B, T, V], got {s:?}"
            )));
        }
        let (batch, seq_len, vocab_size) = (s[0], s[1], s[2]);
        let out = self.alloc_tensor("argmax-out", vec![batch], DType::U32);
        if batch == 0 || seq_len == 0 {
            return Ok(out);
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "argmax-last",
            ARGMAX_LAST_WGSL,
            "main",
            &entries,
        );

        let (wg_x, wg_y, grid_x) = dispatch_rows(batch);
        let u = ArgmaxUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            vocab_size: vocab_size as u32,
            grid_x,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("argmax-last"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: logits.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "argmax-last");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(out)
    }

    /// Elementwise scale: `out = x * factor`.
    pub fn scale(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        factor: f32,
    ) -> Result<Tensor> {
        let len = x.numel();
        let out = self.alloc_tensor("scale-out", x.shape().to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(len, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            len: u32,
            factor: f32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout("scale", SCALE_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            len: len as u32,
            factor,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scale"),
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
        let mut pass = self.begin_pass(encoder, "scale");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Elementwise softcap: `tanh(x / cap) * cap`.
    pub fn softcap(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        cap: f32,
    ) -> Result<Tensor> {
        let len = x.numel();
        let out = self.alloc_tensor("softcap-out", x.shape().to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(len, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            len: u32,
            cap: f32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("softcap", SOFTCAP_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            len: len as u32,
            cap,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("softcap"),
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
        let mut pass = self.begin_pass(encoder, "softcap");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Unary activation: `mode` 0 = SiLU, 1 = exact GELU (erf), 2 = tanh GELU (`gelu_pytorch_tanh`/`gelu_new`).
    pub fn unary_act(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        mode: u32,
    ) -> Result<Tensor> {
        let len = x.numel();
        let out = self.alloc_tensor("unary-act-out", x.shape().to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(len, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            len: u32,
            mode: u32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("unary-act", UNARY_ACT_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            len: len as u32,
            mode,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unary-act"),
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
        let mut pass = self.begin_pass(encoder, "unary-act");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Elementwise `gelu(gate) * up` (`mode`: 0 = erf GELU, 1 = `gelu_pytorch_tanh`).
    pub fn gelu_mul(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        gate: &Tensor,
        up: &Tensor,
        mode: u32,
    ) -> Result<Tensor> {
        if gate.shape() != up.shape() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "gelu_mul mismatch: {:?} vs {:?}",
                gate.shape(),
                up.shape()
            )));
        }
        let len = gate.numel();
        let out = self.alloc_tensor("gelu-mul-out", gate.shape().to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(len, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            len: u32,
            mode: u32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("gelu-mul", GELU_MUL_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            len: len as u32,
            mode,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gelu-mul"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: gate.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: up.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "gelu-mul");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Elementwise `x * sigmoid(gate)`. If `gate.numel() * broadcast_dim == x.numel()`, broadcasts gate across `broadcast_dim`.
    pub fn sigmoid_mul(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        gate: &Tensor,
    ) -> Result<Tensor> {
        let len = x.numel();
        let broadcast_dim = if gate.numel() == len {
            0usize
        } else if gate.numel() > 0 && len.is_multiple_of(gate.numel()) {
            len / gate.numel()
        } else {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sigmoid_mul incompatible shapes: x={:?}, gate={:?}",
                x.shape(),
                gate.shape()
            )));
        };
        let out = self.alloc_tensor("sigmoid-mul-out", x.shape().to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(len, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            len: u32,
            broadcast_dim: u32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "sigmoid-mul",
            SIGMOID_MUL_WGSL,
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            len: len as u32,
            broadcast_dim: broadcast_dim as u32,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sigmoid-mul"),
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
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "sigmoid-mul");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Add learned positional embeddings `wpe[pos_offset..pos_offset+T, :]` to `tok_emb [B, T, D]`.
    pub fn add_pos_embed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        tok_emb: &Tensor,
        wpe: &Tensor,
        pos_offset: usize,
    ) -> Result<Tensor> {
        let s = tok_emb.shape();
        let (batch, seq_len, dim) = (s[0], s[1], s[2]);
        let out = self.alloc_tensor("pos-embed-out", s.to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(batch * seq_len * dim, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            batch: u32,
            seq_len: u32,
            dim: u32,
            pos_offset: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "add-pos-embed",
            ADD_POS_EMBED_WGSL,
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            pos_offset: pos_offset as u32,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("add-pos-embed"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tok_emb.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wpe.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "add-pos-embed");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Split Qwen3.5 interleaved `[B, T, H*2*Dh]` into `(q [B, T, H, Dh], gate [B, T, H*Dh])`.
    pub fn split_q_gate(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        qg: &Tensor,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(Tensor, Tensor)> {
        let s = qg.shape();
        let (batch, seq_len) = (s[0], s[1]);
        let q = self.alloc_tensor(
            "split-q",
            vec![batch, seq_len, n_heads, head_dim],
            DType::F32,
        );
        let g = self.alloc_tensor(
            "split-g",
            vec![batch, seq_len, n_heads * head_dim],
            DType::F32,
        );
        let n_heads_total = batch * seq_len * n_heads;
        let (wx, wy) = dispatch_2d(n_heads_total * head_dim, 256);
        if wx == 0 {
            return Ok((q, g));
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_heads_total: u32,
            head_dim: u32,
            _p0: u32,
            _p1: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "split-q-gate",
            SPLIT_Q_GATE_WGSL,
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            n_heads_total: n_heads_total as u32,
            head_dim: head_dim as u32,
            _p0: 0,
            _p1: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("split-q-gate"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: qg.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: g.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "split-q-gate");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok((q, g))
    }

    /// Split fused QKV `[B, T, 3*H*Dh]` -> `(q, k, v)` each `[B, T, H, Dh]`.
    /// `interleaved`: `true` for GPT-NeoX `[H, 3*Dh]`, `false` for GPT-2 `[3, H*Dh]`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        qkv: &Tensor,
        n_heads: usize,
        head_dim: usize,
        interleaved: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let s = qkv.shape();
        let (batch, seq_len) = (s[0], s[1]);
        let shape = vec![batch, seq_len, n_heads, head_dim];
        let q = self.alloc_tensor("split-qkv-q", shape.clone(), DType::F32);
        let k = self.alloc_tensor("split-qkv-k", shape.clone(), DType::F32);
        let v = self.alloc_tensor("split-qkv-v", shape, DType::F32);
        let n_tokens = batch * seq_len;
        let (wx, wy) = dispatch_2d(n_tokens * n_heads * head_dim, 256);
        if wx == 0 {
            return Ok((q, k, v));
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_tokens: u32,
            n_heads: u32,
            head_dim: u32,
            mode: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("split-qkv", SPLIT_QKV_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            n_tokens: n_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            mode: u32::from(!interleaved),
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("split-qkv"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: qkv.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: v.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "split-qkv");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok((q, k, v))
    }

    /// Concatenate 3 tensors `[B, T, d0]`, `[B, T, d1]`, `[B, T, d2]` along last dim.
    pub fn concat_3(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        a: &Tensor,
        b: &Tensor,
        c: &Tensor,
    ) -> Result<Tensor> {
        let (sa, sb, sc) = (a.shape(), b.shape(), c.shape());
        let (batch, seq_len) = (sa[0], sa[1]);
        let (d0, d1, d2) = (sa[2], sb[2], sc[2]);
        let out = self.alloc_tensor("concat-3", vec![batch, seq_len, d0 + d1 + d2], DType::F32);
        let n_rows = batch * seq_len;
        let (wx, wy) = dispatch_2d(n_rows * (d0 + d1 + d2), 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_rows: u32,
            d0: u32,
            d1: u32,
            d2: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("concat-3", CONCAT_3_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            n_rows: n_rows as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("concat-3"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: c.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "concat-3");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }

    /// Split `[B, T, d0+d1+d2]` along last dim into `(a, b, c)`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_3(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        src: &Tensor,
        d0: usize,
        d1: usize,
        d2: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let s = src.shape();
        let (batch, seq_len) = (s[0], s[1]);
        let a = self.alloc_tensor("split3-a", vec![batch, seq_len, d0], DType::F32);
        let b = self.alloc_tensor("split3-b", vec![batch, seq_len, d1], DType::F32);
        let c = self.alloc_tensor("split3-c", vec![batch, seq_len, d2], DType::F32);
        let n_rows = batch * seq_len;
        let (wx, wy) = dispatch_2d(n_rows * (d0 + d1 + d2), 256);
        if wx == 0 {
            return Ok((a, b, c));
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_rows: u32,
            d0: u32,
            d1: u32,
            d2: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("split-3", SPLIT_3_WGSL, "main", &entries);
        let (uc, uo) = uniforms.push(&U {
            n_rows: n_rows as u32,
            d0: d0 as u32,
            d1: d1 as u32,
            d2: d2 as u32,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("split-3"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: a.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: c.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "split-3");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok((a, b, c))
    }

    /// Slice `[B, T, offset..offset+slice_dim]` out of `[B, T, total_dim]`.
    pub fn slice_last(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        src: &Tensor,
        offset: usize,
        slice_dim: usize,
    ) -> Result<Tensor> {
        let s = src.shape();
        let (batch, seq_len, total_dim) = (s[0], s[1], s[2]);
        let out = self.alloc_tensor("slice-last", vec![batch, seq_len, slice_dim], DType::F32);
        let n_rows = batch * seq_len;
        let (wx, wy) = dispatch_2d(n_rows * slice_dim, 256);
        if wx == 0 {
            return Ok(out);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            n_rows: u32,
            total_dim: u32,
            offset: u32,
            slice_dim: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "slice-last",
            SLICE_LAST_WGSL,
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            n_rows: n_rows as u32,
            total_dim: total_dim as u32,
            offset: offset as u32,
            slice_dim: slice_dim as u32,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("slice-last"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let mut pass = self.begin_pass(encoder, "slice-last");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[uo]);
        pass.dispatch_workgroups(wx, wy, 1);
        Ok(out)
    }
}
