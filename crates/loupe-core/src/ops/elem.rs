use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{LoupeError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{ADD_WGSL, ARGMAX_LAST_WGSL, EMBED_WGSL, SILU_MUL_WGSL};
use crate::ops::{dispatch_2d, Ops};
use crate::tensor::{DType, Matrix, Tensor};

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
    _pad: u32,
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
            return Err(LoupeError::ShapeMismatch(format!(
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

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout("embed", EMBED_WGSL, "main", &entries);

        for chunk in &weight.chunks {
            let u = EmbedUniforms {
                n_tokens: n_tokens as u32,
                dim: dim as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
            };
            let (u_chunk, u_off) = uniforms.push(&u);
            let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("embed"),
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
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("embed"),
                timestamp_writes: None,
            });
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
            return Err(LoupeError::ShapeMismatch(format!(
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
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("add"),
            timestamp_writes: None,
        });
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
            return Err(LoupeError::ShapeMismatch(format!(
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
        let cached = self
            .kernels
            .get_or_compile_with_layout("silu-mul", SILU_MUL_WGSL, "main", &entries);

        let u = LenUniforms {
            len: len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("silu-mul"),
            timestamp_writes: None,
        });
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
            return Err(LoupeError::ShapeMismatch(format!(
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

        let u = ArgmaxUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            vocab_size: vocab_size as u32,
            _pad: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("argmax-last"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(batch as u32, 1, 1);

        Ok(out)
    }
}
