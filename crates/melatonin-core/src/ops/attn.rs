use bytemuck::{Pod, Zeroable};

use crate::cache::KvCache;
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::fast::plan::{FLASH_DECODE_SPLITS, can_use_qk_rope_sg32};
use crate::fast::shaders::{
    FAST_FLASH_DECODE_COMBINE_WGSL, FAST_FLASH_DECODE_SPLIT_WGSL, FAST_FLASH_PREFILL_HD128_WGSL,
    FAST_FLASH_PREFILL_HD256_WGSL, FAST_QK_NORM_ROPE_KV_WGSL, FAST_SPLIT_QKV_KV_WGSL,
    fast_flash_decode_single_sg32_wgsl, fast_flash_decode_split_gqa2_sg32_wgsl,
    fast_flash_decode_split_sg32_wgsl, fast_flash_prefill_hd64_sg32_wgsl,
    fast_flash_prefill_hd128_sg32_wgsl, fast_flash_prefill_hd256_sg32_wgsl,
    fast_qk_norm_rope_kv_sg32_wgsl,
};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::norm::RmsNormMode;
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

/// Flags of the fused Q/K/V kernel that leave `q` alone and give `k` its SiLU and its norm.
pub(crate) const SILU_K_KV_FLAGS: u32 = 2 | 64 | 128;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkNormRopeKvUniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    eps: f32,
    attn_scaling: f32,
    norm_mode: u32,
    flags: u32,
    grid_x: u32,
    _pad: [u32; 3],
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

        self.dispatch_1(
            encoder,
            uniforms,
            "kv-update",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );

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

        self.dispatch_1(
            encoder,
            uniforms,
            "attn-scores-softmax",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );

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

        self.dispatch_1(
            encoder,
            uniforms,
            "attn-weighted-v",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );

        Ok(z)
    }

    /// Hook-aware FlashAttention producing `[B, seq_q, n_heads * head_dim]` directly (zero `attn.pattern`
    /// allocation!). Supports optional fused `sigmoid(gate)` (`gate_opt`: `[B, seq_q, H*Dh]` or `[B, seq_q, H]`).
    /// Returns `Ok(None)` if shape/alignment isn't eligible (caller falls back to materialized attention).
    #[allow(clippy::too_many_arguments)]
    pub fn try_flash_attn(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        q: &Tensor,
        kv_cache: &KvCache,
        total_kv: usize,
        pos_offset: usize,
        scale: f32,
        softcap: Option<f32>,
        gate_opt: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let s = q.shape();
        if s.len() != 4 {
            return Ok(None);
        }
        let (batch, seq_q, n_heads, head_dim) = (s[0], s[1], s[2], s[3]);
        if head_dim > 256 || !head_dim.is_multiple_of(4) {
            return Ok(None);
        }
        let gate_mode: u32 = match gate_opt {
            None => 0,
            Some(g) if g.numel() == batch * seq_q * n_heads * head_dim => 1,
            Some(g) if g.numel() == batch * seq_q * n_heads => 2,
            Some(_) => return Ok(None),
        };
        let gate_buf = gate_opt
            .map(|g| g.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let z = self.alloc_tensor(
            "flash-attn-z",
            vec![batch, seq_q, n_heads * head_dim],
            DType::F32,
        );
        if batch * seq_q * n_heads == 0 {
            return Ok(Some(z));
        }

        // Decode fast path: batch == 1 && seq_q == 1
        if batch == 1 && seq_q == 1 {
            let sw = kv_cache.sliding_window.unwrap_or(0) as u32;
            let kv_hi = total_kv.min(pos_offset + 1) as u32;
            let kv_lo = if sw > 0 && (pos_offset as u32) >= sw {
                (pos_offset as u32) - sw + 1
            } else {
                0
            };
            let active_kv = kv_hi.saturating_sub(kv_lo);
            let use_sg32 = self.ctx.can_use_subgroup_32_exact();
            if active_kv <= 192 && use_sg32 {
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct SingleU {
                    total_kv: u32,
                    max_seq: u32,
                    n_heads: u32,
                    n_kv_heads: u32,
                    head_dim: u32,
                    gate_mode: u32,
                    sliding_window: u32,
                    pos_offset: u32,
                    scale: f32,
                    softcap: f32,
                    _pad0: u32,
                    _pad1: u32,
                }
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                    bgl_storage(5, false),
                ];
                let cached = self.kernels.get_or_compile_with_layout(
                    "fast-flash-decode-single-sg32",
                    fast_flash_decode_single_sg32_wgsl(),
                    "main",
                    &entries,
                );
                let (uc, uo) = uniforms.push(&SingleU {
                    total_kv: total_kv as u32,
                    max_seq: kv_cache.max_seq as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: kv_cache.n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    gate_mode,
                    sliding_window: sw,
                    pos_offset: pos_offset as u32,
                    scale,
                    softcap: softcap.unwrap_or(0.0),
                    _pad0: 0,
                    _pad1: 0,
                });
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fast-flash-decode-single"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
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
                                resource: kv_cache.v.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: gate_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: z.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    encoder,
                    uniforms,
                    "fast-flash-decode-single",
                    &cached,
                    bg,
                    uo,
                    n_heads as u32,
                    1,
                );
            } else {
                let use_sg32 = self.ctx.can_use_subgroup_32_exact();
                let n_splits = if use_sg32 { FLASH_DECODE_SPLITS } else { 4 };
                let split_o = self.alloc_tensor(
                    "flash-split-o",
                    vec![n_heads, n_splits as usize, head_dim],
                    DType::F32,
                );
                let split_ml = self.alloc_tensor(
                    "flash-split-ml",
                    vec![n_heads, n_splits as usize, 2],
                    DType::F32,
                );
                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct SplitU {
                    total_kv: u32,
                    max_seq: u32,
                    n_heads: u32,
                    n_kv_heads: u32,
                    head_dim: u32,
                    n_splits: u32,
                    sliding_window: u32,
                    pos_offset: u32,
                    scale: f32,
                    softcap: f32,
                    _pad0: u32,
                    _pad1: u32,
                }
                let split_entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                    bgl_storage(5, false),
                ];
                let use_gqa2 = use_sg32
                    && head_dim > 64
                    && head_dim <= 128
                    && n_heads >= 16
                    && kv_cache.n_kv_heads > 0
                    && (n_heads / kv_cache.n_kv_heads) >= 2
                    && (n_heads / kv_cache.n_kv_heads).is_multiple_of(2);
                let (s_label, s_wgsl, s_wx) = if use_gqa2 {
                    (
                        "fast-flash-decode-split-gqa2-sg32",
                        fast_flash_decode_split_gqa2_sg32_wgsl(),
                        (n_heads / 2) as u32,
                    )
                } else if use_sg32 {
                    (
                        "fast-flash-decode-split-sg32",
                        fast_flash_decode_split_sg32_wgsl(),
                        n_heads as u32,
                    )
                } else {
                    (
                        "fast-flash-decode-split",
                        FAST_FLASH_DECODE_SPLIT_WGSL,
                        n_heads as u32,
                    )
                };
                let split_pipe = self.kernels.get_or_compile_with_layout(
                    s_label,
                    s_wgsl,
                    "main",
                    &split_entries,
                );
                let (uc, uo) = uniforms.push(&SplitU {
                    total_kv: total_kv as u32,
                    max_seq: kv_cache.max_seq as u32,
                    n_heads: n_heads as u32,
                    n_kv_heads: kv_cache.n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    n_splits,
                    sliding_window: sw,
                    pos_offset: pos_offset as u32,
                    scale,
                    softcap: softcap.unwrap_or(0.0),
                    _pad0: 0,
                    _pad1: 0,
                });
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(s_label),
                        layout: &split_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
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
                                resource: kv_cache.v.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: split_o.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: split_ml.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    encoder,
                    uniforms,
                    s_label,
                    &split_pipe,
                    bg,
                    uo,
                    s_wx,
                    n_splits,
                );

                #[repr(C)]
                #[derive(Clone, Copy, Pod, Zeroable)]
                struct CombineU {
                    n_heads: u32,
                    head_dim: u32,
                    n_splits: u32,
                    gate_mode: u32,
                }
                let comb_entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ];
                let comb_pipe = self.kernels.get_or_compile_with_layout(
                    "fast-flash-decode-combine",
                    FAST_FLASH_DECODE_COMBINE_WGSL,
                    "main",
                    &comb_entries,
                );
                let (uc2, uo2) = uniforms.push(&CombineU {
                    n_heads: n_heads as u32,
                    head_dim: head_dim as u32,
                    n_splits,
                    gate_mode,
                });
                let bg2 = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fast-flash-decode-combine"),
                        layout: &comb_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc2),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: split_o.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: split_ml.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: gate_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: z.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    encoder,
                    uniforms,
                    "fast-flash-decode-combine",
                    &comb_pipe,
                    bg2,
                    uo2,
                    n_heads as u32,
                    1,
                );
            }
            return Ok(Some(z));
        }

        // Prefill / multi-token / batched FlashAttention-2
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct PrefillU {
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
            gate_mode: u32,
            grid_x: u32,
            q_blocks: u32,
            _pad0: u32,
            _pad1: u32,
        }
        let has_sg32 = self.ctx.can_use_subgroup_32_exact();
        let (label, wgsl, bq): (&'static str, &'static str, usize) = if head_dim <= 64 && has_sg32 {
            (
                "fast-flash-prefill-hd64-sg32",
                fast_flash_prefill_hd64_sg32_wgsl(),
                16,
            )
        } else if head_dim <= 128 && has_sg32 {
            (
                "fast-flash-prefill-hd128-sg32",
                fast_flash_prefill_hd128_sg32_wgsl(),
                16,
            )
        } else if head_dim <= 128 {
            ("fast-flash-prefill-hd128", FAST_FLASH_PREFILL_HD128_WGSL, 8)
        } else if has_sg32 {
            (
                "fast-flash-prefill-hd256-sg32",
                fast_flash_prefill_hd256_sg32_wgsl(),
                8,
            )
        } else {
            ("fast-flash-prefill-hd256", FAST_FLASH_PREFILL_HD256_WGSL, 4)
        };
        let q_blocks = seq_q.div_ceil(bq);
        let (wx, wy, grid_x) = dispatch_rows(batch * n_heads * q_blocks);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let (uc, uo) = uniforms.push(&PrefillU {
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
            gate_mode,
            grid_x,
            q_blocks: q_blocks as u32,
            _pad0: 0,
            _pad1: 0,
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
                        resource: q.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kv_cache.k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: kv_cache.v.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: gate_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: z.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        Ok(Some(z))
    }

    /// Fused in-place Q/K/V per-head RMSNorm + RoPE + KV-cache scatter (1 dispatch instead of 5!).
    /// Mutates `q` in-place to `q_rot` and writes rotated `k` + `v` directly into `kv_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_qk_norm_rope_kv(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_norm: Option<&Tensor>,
        k_norm: Option<&Tensor>,
        has_v_norm: bool,
        norm_eps: f32,
        norm_mode: RmsNormMode,
        inv_freq: Option<&Tensor>,
        rotary_dim: usize,
        attn_scaling: f32,
        kv_cache: &KvCache,
        pos_offset: usize,
    ) -> Result<()> {
        let s = q.shape();
        let mut flags = 0u32;
        if q_norm.is_some() {
            flags |= 1;
        }
        if k_norm.is_some() {
            flags |= 2;
        }
        if inv_freq.is_some() && rotary_dim > 0 {
            flags |= 4;
        }
        if has_v_norm {
            flags |= 8;
        }
        let u = QkNormRopeKvUniforms {
            batch: s[0] as u32,
            seq_len: s[1] as u32,
            n_heads: s[2] as u32,
            n_kv_heads: kv_cache.n_kv_heads as u32,
            head_dim: s[3] as u32,
            rotary_dim: rotary_dim as u32,
            max_seq: kv_cache.max_seq as u32,
            pos_offset: pos_offset as u32,
            eps: norm_eps,
            attn_scaling,
            norm_mode: norm_mode as u32,
            flags,
            ..Zeroable::zeroed()
        };
        let dummy = &self.ctx.dummy_storage;
        self.qk_norm_rope_kv(
            encoder,
            uniforms,
            u,
            s[0] * s[1] * (s[2] + kv_cache.n_kv_heads),
            [
                q.buffer(),
                k.buffer(),
                v.buffer(),
                q_norm.map_or(dummy, |t| t.buffer()),
                k_norm.map_or(dummy, |t| t.buffer()),
                inv_freq.map_or(dummy, |t| t.buffer()),
                kv_cache.k.buffer(),
                kv_cache.v.buffer(),
            ],
        );
        Ok(())
    }

    /// `k = RMSNorm(silu(k))` without a weight, and `v` as it is, into the cache in one dispatch
    /// (Sprout). `k` and `v` are `[B, T, n_kv_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn fast_silu_k_kv(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        k: &Tensor,
        v: &Tensor,
        eps: f32,
        kv_cache: &KvCache,
        pos_offset: usize,
    ) -> Result<()> {
        let s = k.shape();
        let u = QkNormRopeKvUniforms {
            batch: s[0] as u32,
            seq_len: s[1] as u32,
            n_heads: s[2] as u32,
            n_kv_heads: s[2] as u32,
            head_dim: s[3] as u32,
            max_seq: kv_cache.max_seq as u32,
            pos_offset: pos_offset as u32,
            eps,
            attn_scaling: 1.0,
            norm_mode: RmsNormMode::Weightless as u32,
            flags: SILU_K_KV_FLAGS,
            ..Zeroable::zeroed()
        };
        let dummy = &self.ctx.dummy_storage;
        self.qk_norm_rope_kv(
            encoder,
            uniforms,
            u,
            s[0] * s[1] * s[2],
            [
                &self.ctx.dummy_storage_rw,
                k.buffer(),
                v.buffer(),
                dummy,
                dummy,
                dummy,
                kv_cache.k.buffer(),
                kv_cache.v.buffer(),
            ],
        );
        Ok(())
    }

    /// `buffers`: q, k, v, the norms' weights, the inverse frequencies, the cache's k and v.
    fn qk_norm_rope_kv(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        mut u: QkNormRopeKvUniforms,
        jobs: usize,
        buffers: [&wgpu::Buffer; 8],
    ) {
        let rotary_dim = if u.flags & 4 != 0 { u.rotary_dim } else { 0 };
        let use_sg32 = can_use_qk_rope_sg32(&self.ctx, u.head_dim as usize, rotary_dim as usize);
        let (wx, wy, grid_x) = dispatch_rows(if use_sg32 { jobs.div_ceil(4) } else { jobs });
        if wx == 0 {
            return;
        }
        u.grid_x = grid_x;
        let (label, wgsl) = if use_sg32 {
            (
                "fast-qk-norm-rope-kv-sg32",
                fast_qk_norm_rope_kv_sg32_wgsl(),
            )
        } else {
            ("fast-qk-norm-rope-kv", FAST_QK_NORM_ROPE_KV_WGSL)
        };
        let cached = self.kernels.get_or_compile_with_layout(
            label,
            wgsl,
            "main",
            &[
                bgl_uniform_dynamic(0),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
        );
        let (uc, uo) = uniforms.push(&u);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.binding(uc),
        }];
        entries.extend(
            buffers
                .iter()
                .zip(1..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }),
        );
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cached.bind_group_layout,
                entries: &entries,
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
    }

    /// Fused `split_qkv + kv_cache_update` for GPT-2 (`!interleaved`) / GPT-NeoX (`interleaved`).
    #[allow(clippy::too_many_arguments)]
    pub fn fast_split_qkv_kv(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        qkv: &Tensor,
        kv_cache: &KvCache,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        interleaved: bool,
    ) -> Result<Tensor> {
        let s = qkv.shape();
        let (batch, seq_len) = (s[0], s[1]);
        let q = self.alloc_tensor(
            "split-qkv-q",
            vec![batch, seq_len, n_heads, head_dim],
            DType::F32,
        );
        let (wx, wy) = dispatch_2d(batch * seq_len * n_heads * head_dim, 256);
        if wx == 0 {
            return Ok(q);
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            batch: u32,
            seq_len: u32,
            n_heads: u32,
            head_dim: u32,
            max_seq: u32,
            pos_offset: u32,
            mode: u32,
            _pad: u32,
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "fast-split-qkv-kv",
            FAST_SPLIT_QKV_KV_WGSL,
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&U {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            max_seq: kv_cache.max_seq as u32,
            pos_offset: pos_offset as u32,
            mode: u32::from(!interleaved),
            _pad: 0,
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fast-split-qkv-kv"),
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
                        resource: kv_cache.k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: kv_cache.v.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(
            encoder,
            uniforms,
            "fast-split-qkv-kv",
            &cached,
            bg,
            uo,
            wx,
            wy,
        );
        Ok(q)
    }
}
