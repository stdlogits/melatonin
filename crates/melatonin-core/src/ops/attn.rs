use bytemuck::{Pod, Zeroable};

use crate::cache::KvCache;
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{ATTN_SCORES_SOFTMAX_WGSL, ATTN_WEIGHTED_V_WGSL, KV_UPDATE_WGSL};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, PATTERN_LABEL, Tensor};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvUpdateUniforms {
    batch: u32,
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnScoresUniforms {
    batch: u32,
    seq_q: u32,
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    grid_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnWeightedVUniforms {
    batch: u32,
    seq_q: u32,
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    _pad: u32,
}

impl Ops {
    /// Scatter `k_in`, `v_in` (`[B, T, n_kv_heads, head_dim]`) into `kv_cache` at `pos_offset`.
    pub fn kv_cache_update(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        k_in: &Tensor,
        v_in: &Tensor,
        kv_cache: &KvCache,
        pos_offset: usize,
    ) -> Result<()> {
        let s = k_in.shape();
        if s.len() != 4 || v_in.shape() != s {
            return Err(MelatoninError::ShapeMismatch(format!(
                "kv_cache_update expects matching 4D tensors, got {:?} and {:?}",
                k_in.shape(),
                v_in.shape()
            )));
        }
        let (batch, seq_len, n_kv_heads, head_dim) = (s[0], s[1], s[2], s[3]);
        if pos_offset + seq_len > kv_cache.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "KV cache overflow: pos_offset={pos_offset} + seq_len={seq_len} > max_seq={}",
                kv_cache.max_seq
            )));
        }
        let total = batch * seq_len * n_kv_heads * head_dim;
        let (wg_x, wg_y) = dispatch_2d(total, 256);
        if wg_x == 0 {
            return Ok(());
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("kv-update", KV_UPDATE_WGSL, "main", &entries);

        let u = KvUpdateUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            max_seq: kv_cache.max_seq as u32,
            pos_offset: pos_offset as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kv-update"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: k_in.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: v_in.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: kv_cache.k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: kv_cache.v.buffer().as_entire_binding(),
                    },
                ],
            });

        let mut pass = self.begin_pass(encoder, "kv-update");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(())
    }

    /// Stage 1 of GQA attention: returns `pattern` (`[B, n_heads, seq_q, total_kv]`).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_scores_softmax(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        q: &Tensor,
        kv_cache: &KvCache,
        total_kv: usize,
        pos_offset: usize,
        scale: f32,
        softcap: Option<f32>,
    ) -> Result<Tensor> {
        let s = q.shape();
        if s.len() != 4 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "attn_scores_softmax expects 4D q, got {s:?}"
            )));
        }
        let (batch, seq_q, n_heads, head_dim) = (s[0], s[1], s[2], s[3]);
        let pattern = self.alloc_tensor(
            PATTERN_LABEL,
            vec![batch, n_heads, seq_q, total_kv],
            DType::F32,
        );
        let num_rows = batch * n_heads * seq_q;
        let (wg_x, wg_y, grid_x) = dispatch_rows(num_rows);
        if wg_x == 0 {
            return Ok(pattern);
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "attn-scores-softmax",
            ATTN_SCORES_SOFTMAX_WGSL,
            "main",
            &entries,
        );

        let u = AttnScoresUniforms {
            batch: batch as u32,
            seq_q: seq_q as u32,
            total_kv: total_kv as u32,
            max_seq: kv_cache.max_seq as u32,
            n_heads: n_heads as u32,
            n_kv_heads: kv_cache.n_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_offset: pos_offset as u32,
            scale,
            sliding_window: kv_cache.sliding_window.unwrap_or(0) as u32,
            softcap: softcap.unwrap_or(0.0),
            grid_x,
        };
        let (u_chunk, u_off) = uniforms.push(&u);

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("attn-scores-softmax"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kv_cache.k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pattern.buffer().as_entire_binding(),
                    },
                ],
            });

        let mut pass = self.begin_pass(encoder, "attn-scores-softmax");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(pattern)
    }

    /// Stage 2 of GQA attention: `pattern @ V -> z` (`[B, seq_q, n_heads, head_dim]`).
    pub fn attn_weighted_v(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        pattern: &Tensor,
        kv_cache: &KvCache,
    ) -> Result<Tensor> {
        let s = pattern.shape();
        if s.len() != 4 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "attn_weighted_v expects 4D pattern, got {s:?}"
            )));
        }
        let (batch, n_heads, seq_q, total_kv) = (s[0], s[1], s[2], s[3]);
        let head_dim = kv_cache.head_dim;

        let z = self.alloc_tensor("attn-z", vec![batch, seq_q, n_heads, head_dim], DType::F32);
        let total = batch * seq_q * n_heads * head_dim;
        let (wg_x, wg_y) = dispatch_2d(total, 64);
        if wg_x == 0 {
            return Ok(z);
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "attn-weighted-v",
            ATTN_WEIGHTED_V_WGSL,
            "main",
            &entries,
        );

        let u = AttnWeightedVUniforms {
            batch: batch as u32,
            seq_q: seq_q as u32,
            total_kv: total_kv as u32,
            max_seq: kv_cache.max_seq as u32,
            n_heads: n_heads as u32,
            n_kv_heads: kv_cache.n_kv_heads as u32,
            head_dim: head_dim as u32,
            _pad: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("attn-weighted-v"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pattern.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kv_cache.v.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: z.buffer().as_entire_binding(),
                    },
                ],
            });

        let mut pass = self.begin_pass(encoder, "attn-weighted-v");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(z)
    }
}
