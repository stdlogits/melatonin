use bytemuck::{Pod, Zeroable};

use crate::cache::DeltaNetCache;
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::fast::shaders::{
    FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL, FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL,
    FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL, FAST_DELTANET_AB_BATCH_F16_HW_WGSL,
    FAST_DELTANET_AB_F16_WGSL, fast_deltanet_ab_f16_hw_sg32_wgsl,
};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders_b::{
    CAUSAL_CONV1D_WGSL, CONV1D_TAIL_UPDATE_WGSL, DELTANET_BETA_DECAY_WGSL,
    DELTANET_GATE_WEIGHT_WGSL, DELTANET_QUERY_KEY_WGSL, DELTANET_QUERY_READ_REDUCE_WGSL,
    DELTANET_RULE_WGSL, DELTANET_RULE_WITH_READ_WGSL,
};
use crate::ops::shaders_fast::{
    DELTANET_RULE_DK128_WGSL, DELTANET_RULE_REG_WGSL, deltanet_rule_dk128_sg32_wgsl,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Conv1dUniforms {
    batch: u32,
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvTailUniforms {
    batch: u32,
    seq_len: u32,
    channels: u32,
    tail_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BetaDecayUniforms {
    n_tokens: u32,
    n_v_heads: u32,
    beta_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QueryKeyUniforms {
    n_tokens: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaRuleUniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateWeightUniforms {
    n_rows: u32,
    d_v: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaRuleReadUniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    norm_eps: f32,
    bd_stride: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QueryReadReduceUniforms {
    n_tokens: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
}

impl Ops {
    /// Causal depthwise 1D convolution over `x [B, T, C]` using and updating `cache.conv_tail`.
    pub fn causal_conv1d(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        weight: &Tensor,
        cache: &DeltaNetCache,
    ) -> Result<Tensor> {
        let s = x.shape();
        if s.len() != 3 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "causal_conv1d expects 3D [B, T, C], got {s:?}"
            )));
        }
        let (batch, seq_len, channels) = (s[0], s[1], s[2]);
        let kernel_size = cache.kernel_size;
        let tail_len = kernel_size.saturating_sub(1);
        let out = self.alloc_tensor("conv1d-out", vec![batch, seq_len, channels], DType::F32);

        // Pass 1: conv1d output reading `cache.conv_tail`
        {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "causal-conv1d",
                CAUSAL_CONV1D_WGSL,
                "main",
                &entries,
            );
            let u = Conv1dUniforms {
                batch: batch as u32,
                seq_len: seq_len as u32,
                channels: channels as u32,
                kernel_size: kernel_size as u32,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("causal-conv1d"),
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
                            resource: cache.conv_tail.buffer().as_entire_binding(),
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
            let (wx, wy) = dispatch_2d(batch * seq_len * channels, 256);
            if wx > 0 {
                self.dispatch_1(encoder, uniforms, "causal-conv1d", &cached, bg, uo, wx, wy);
            }
        }

        // Pass 2: compute new tail into scratch buffer, then copy into `cache.conv_tail`
        if tail_len > 0 {
            let new_tail = self.alloc_tensor(
                "conv1d-new-tail",
                vec![batch, channels, tail_len],
                DType::F32,
            );
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "conv1d-tail-update",
                CONV1D_TAIL_UPDATE_WGSL,
                "main",
                &entries,
            );
            let u = ConvTailUniforms {
                batch: batch as u32,
                seq_len: seq_len as u32,
                channels: channels as u32,
                tail_len: tail_len as u32,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("conv1d-tail-update"),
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
                            resource: cache.conv_tail.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: new_tail.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (wx, wy) = dispatch_2d(batch * channels * tail_len, 256);
            self.dispatch_1(
                encoder,
                uniforms,
                "conv1d-tail-update",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
            uniforms.flush_compute_pass(encoder);
            encoder.copy_buffer_to_buffer(
                new_tail.buffer(),
                0,
                cache.conv_tail.buffer(),
                0,
                new_tail.byte_size(),
            );
        }

        Ok(out)
    }

    /// Compute DeltaNet `(beta, decay)` of shape `[B, T, n_v_heads]`.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_beta_decay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        a_raw: &Tensor,
        b_raw: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        beta_scale: f32,
    ) -> Result<(Tensor, Tensor)> {
        let s = a_raw.shape();
        if s.len() != 3 || b_raw.shape() != s {
            return Err(MelatoninError::ShapeMismatch(format!(
                "deltanet_beta_decay expects [B, T, Hv], got {:?} / {:?}",
                a_raw.shape(),
                b_raw.shape()
            )));
        }
        let n_tokens = s[0] * s[1];
        let n_v_heads = s[2];
        let beta = self.alloc_tensor("dn-beta", s.to_vec(), DType::F32);
        let decay = self.alloc_tensor("dn-decay", s.to_vec(), DType::F32);

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
            bgl_storage(6, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "deltanet-beta-decay",
            DELTANET_BETA_DECAY_WGSL,
            "main",
            &entries,
        );
        let u = BetaDecayUniforms {
            n_tokens: n_tokens as u32,
            n_v_heads: n_v_heads as u32,
            beta_scale,
            _pad: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("deltanet-beta-decay"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: a_raw.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_raw.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: a_log.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dt_bias.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: beta.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: decay.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(n_tokens * n_v_heads, 256);
        if wx > 0 {
            self.dispatch_1(
                encoder,
                uniforms,
                "deltanet-beta-decay",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }
        Ok((beta, decay))
    }

    /// Compute `query_key [B, T, Hk*dk] = beta_bar * k_hat` (mode=0) or writeback `k_hat = query_key / beta_bar` (mode=1).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_query_key(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        beta: &Tensor,
        k: &Tensor,
        query_key: &Tensor,
        writeback: bool,
    ) -> Result<()> {
        let ks = k.shape();
        let bs = beta.shape();
        let (batch, seq_len, n_k_heads, d_k) = (ks[0], ks[1], ks[2], ks[3]);
        let n_v_heads = bs[2];
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "deltanet-query-key",
            DELTANET_QUERY_KEY_WGSL,
            "main",
            &entries,
        );
        let u = QueryKeyUniforms {
            n_tokens: (batch * seq_len) as u32,
            n_k_heads: n_k_heads as u32,
            n_v_heads: n_v_heads as u32,
            d_k: d_k as u32,
            mode: u32::from(writeback),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("deltanet-query-key"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: beta.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: k.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: query_key.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len * n_k_heads * d_k, 256);
        if wx > 0 {
            self.dispatch_1(
                encoder,
                uniforms,
                "deltanet-query-key",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }
        Ok(())
    }

    /// Run exact f32 Gated Delta Rule updating `cache.state` in-place and returning `o [B, T, Hv, dv]`.
    /// When `query_read_params` is `Some((gate, norm_w, norm_eps))`, also returns `query_read [B, T, Hk*dk]`.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_rule(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        beta: &Tensor,
        decay: &Tensor,
        cache: &DeltaNetCache,
        query_read_params: Option<(&Tensor, &Tensor, f32)>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let qs = q.shape();
        let vs = v.shape();
        let (batch, seq_len, n_k_heads, d_k) = (qs[0], qs[1], qs[2], qs[3]);
        let (n_v_heads, d_v) = (vs[2], vs[3]);
        let out_o = self.alloc_tensor("dn-o", vec![batch, seq_len, n_v_heads, d_v], DType::F32);

        let Some((gate, norm_w, norm_eps)) = query_read_params else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ];
            let (label, wgsl, n_v_blocks, total_jobs) =
                if d_k == 128 && self.ctx.can_use_subgroup_32_exact() {
                    let nvb = d_v.div_ceil(16).max(1);
                    (
                        "deltanet-rule-dk128-sg32",
                        deltanet_rule_dk128_sg32_wgsl(),
                        nvb,
                        batch * n_v_heads * nvb,
                    )
                } else if d_k == 128 {
                    let nvb = d_v.div_ceil(16).max(1);
                    (
                        "deltanet-rule-dk128",
                        DELTANET_RULE_DK128_WGSL,
                        nvb,
                        batch * n_v_heads * nvb,
                    )
                } else if d_k <= 128 {
                    let nvb = d_v.div_ceil(16).max(1);
                    (
                        "deltanet-rule-reg",
                        DELTANET_RULE_REG_WGSL,
                        nvb,
                        batch * n_v_heads * nvb,
                    )
                } else {
                    ("deltanet-rule", DELTANET_RULE_WGSL, 0, batch * n_v_heads)
                };
            let cached = self
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries);
            let (wx, wy, grid_x) = dispatch_rows(total_jobs);
            let u = DeltaRuleUniforms {
                batch: batch as u32,
                seq_len: seq_len as u32,
                n_k_heads: n_k_heads as u32,
                n_v_heads: n_v_heads as u32,
                d_k: d_k as u32,
                d_v: d_v as u32,
                grid_x,
                _pad1: n_v_blocks as u32,
            };
            let (uc, uo) = uniforms.push(&u);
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
                            resource: k.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: beta.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: decay.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cache.state.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: out_o.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, "deltanet-rule", &cached, bg, uo, wx, wy);
            return Ok((out_o, None));
        };

        // Pack [beta, decay] and precompute gate_w = norm_w * silu(gate) to stay <= 8 storage buffers
        uniforms.flush_compute_pass(encoder);
        let bd_len = beta.numel();
        let bd = self.alloc_tensor("dn-bd", vec![2 * bd_len], DType::F32);
        encoder.copy_buffer_to_buffer(beta.buffer(), 0, bd.buffer(), 0, beta.byte_size());
        encoder.copy_buffer_to_buffer(
            decay.buffer(),
            0,
            bd.buffer(),
            beta.byte_size(),
            decay.byte_size(),
        );

        let gate_w = self.alloc_tensor(
            "dn-gate-w",
            vec![batch, seq_len, n_v_heads, d_v],
            DType::F32,
        );
        {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "deltanet-gate-weight",
                DELTANET_GATE_WEIGHT_WGSL,
                "main",
                &entries,
            );
            let u = GateWeightUniforms {
                n_rows: (batch * seq_len * n_v_heads) as u32,
                d_v: d_v as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("deltanet-gate-weight"),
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
                            resource: norm_w.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: gate_w.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (wx, wy) = dispatch_2d(batch * seq_len * n_v_heads * d_v, 256);
            self.dispatch_1(
                encoder,
                uniforms,
                "deltanet-gate-weight",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }

        let read_sq = self.alloc_tensor(
            "dn-read-sq",
            vec![batch, seq_len, n_v_heads, d_k],
            DType::F32,
        );
        {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "deltanet-rule-with-read",
                DELTANET_RULE_WITH_READ_WGSL,
                "main",
                &entries,
            );
            let (wx, wy, grid_x) = dispatch_rows(batch * n_v_heads);
            let u = DeltaRuleReadUniforms {
                batch: batch as u32,
                seq_len: seq_len as u32,
                n_k_heads: n_k_heads as u32,
                n_v_heads: n_v_heads as u32,
                d_k: d_k as u32,
                d_v: d_v as u32,
                norm_eps,
                bd_stride: bd_len as u32,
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
                    label: Some("deltanet-rule-with-read"),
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
                            resource: k.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: v.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: bd.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: gate_w.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: cache.state.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: out_o.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: read_sq.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                encoder,
                uniforms,
                "deltanet-rule-with-read",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }

        // Reduce read_sq over value heads per key head, sqrt, sign by q
        let query_read = self.alloc_tensor(
            "dn-query-read",
            vec![batch, seq_len, n_k_heads * d_k],
            DType::F32,
        );
        {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "deltanet-query-read-reduce",
                DELTANET_QUERY_READ_REDUCE_WGSL,
                "main",
                &entries,
            );
            let u = QueryReadReduceUniforms {
                n_tokens: (batch * seq_len) as u32,
                n_k_heads: n_k_heads as u32,
                n_v_heads: n_v_heads as u32,
                d_k: d_k as u32,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("deltanet-query-read-reduce"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: read_sq.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: q.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: query_read.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (wx, wy) = dispatch_2d(batch * seq_len * n_k_heads * d_k, 256);
            self.dispatch_1(
                encoder,
                uniforms,
                "deltanet-query-read-reduce",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }

        Ok((out_o, Some(query_read)))
    }

    /// Zero-copy in-place Causal Conv1D + SiLU + Split3 into `(q [B, T, Hk, dk], k [B, T, Hk, dk], v [B, T, Hv, dv])`.
    /// Eliminates `copy_buffer_to_buffer` pass break, `unary_act(SiLU)`, and `split_3`!
    #[allow(clippy::too_many_arguments)]
    pub fn fast_conv1d_silu_split(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        mixed_qkv: &Tensor,
        conv_weight: &Tensor,
        cache: &DeltaNetCache,
        n_k_heads: usize,
        d_k: usize,
        n_v_heads: usize,
        d_v: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let s = mixed_qkv.shape();
        let (batch, seq_len) = (s[0], s[1]);
        let key_dim = n_k_heads * d_k;
        let val_dim = n_v_heads * d_v;
        let channels = 2 * key_dim + val_dim;
        let q = self.alloc_tensor("dn-q", vec![batch, seq_len, n_k_heads, d_k], DType::F32);
        let k = self.alloc_tensor("dn-k", vec![batch, seq_len, n_k_heads, d_k], DType::F32);
        let v = self.alloc_tensor("dn-v", vec![batch, seq_len, n_v_heads, d_v], DType::F32);
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct U {
            batch: u32,
            seq_len: u32,
            key_dim: u32,
            val_dim: u32,
            kernel_size: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        let u = U {
            batch: batch as u32,
            seq_len: seq_len as u32,
            key_dim: key_dim as u32,
            val_dim: val_dim as u32,
            kernel_size: cache.kernel_size as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if seq_len == 1 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "fast-conv1d-inplace-silu-split",
                FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL,
                "main",
                &entries,
            );
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-conv1d-inplace-silu-split"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: mixed_qkv.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cache.conv_tail.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: conv_weight.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: q.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: k.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (wx, wy) = dispatch_2d(batch * channels, 256);
            if wx > 0 {
                self.dispatch_1(
                    encoder,
                    uniforms,
                    "fast-conv1d-inplace-silu-split",
                    &cached,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "fast-conv1d-prefill-silu-split",
                FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL,
                "main",
                &entries,
            );
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-conv1d-prefill-silu-split"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: mixed_qkv.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cache.conv_tail.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: conv_weight.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: q.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: k.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: v.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (wx, wy) = dispatch_2d(batch * seq_len * channels, 256);
            if wx > 0 {
                self.dispatch_1(
                    encoder,
                    uniforms,
                    "fast-conv1d-prefill-silu-split",
                    &cached,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }

            let t_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
            ];
            let t_cached = self.kernels.get_or_compile_with_layout(
                "fast-conv1d-tail-update-inplace",
                FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL,
                "main",
                &t_entries,
            );
            let (uc2, uo2) = uniforms.push(&u);
            let bg2 = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-conv1d-tail-update-inplace"),
                    layout: &t_cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc2),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: mixed_qkv.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cache.conv_tail.buffer().as_entire_binding(),
                        },
                    ],
                });
            let (twx, twy) = dispatch_2d(batch * channels, 256);
            if twx > 0 {
                self.dispatch_1(
                    encoder,
                    uniforms,
                    "fast-conv1d-tail-update-inplace",
                    &t_cached,
                    bg2,
                    uo2,
                    twx,
                    twy,
                );
            }
        }
        Ok((q, k, v))
    }

    /// Fused DeltaNet `in_proj_a + in_proj_b + beta_decay` for F16 single-chunk weights (`M >= 1`).
    /// Returns `Ok(None)` when ineligible so caller falls back to separate `linear` + `beta_decay`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_fast_deltanet_ab(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        w_a: &Matrix,
        w_b: &Matrix,
        a_log: &Tensor,
        dt_bias: &Tensor,
        beta_scale: f32,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let s = x.shape();
        if s.len() != 3 {
            return Ok(None);
        }
        let (batch, seq_len, k) = (s[0], s[1], s[2]);
        let n_tokens = batch * seq_len;
        let n_v_heads = w_a.rows;
        if w_a.dtype != WeightDtype::F16
            || w_b.dtype != WeightDtype::F16
            || w_a.chunks.len() != 1
            || w_b.chunks.len() != 1
            || w_a.rows != w_b.rows
            || w_a.cols != k
            || w_b.cols != k
        {
            return Ok(None);
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ];
        if n_tokens == 1 {
            let has_hw_sg32 = self.ctx.has_shader_f16 && self.ctx.can_use_subgroup_32_exact();
            if !(if has_hw_sg32 {
                k.is_multiple_of(4)
            } else {
                k.is_multiple_of(8)
            }) {
                return Ok(None);
            }
            let beta = self.alloc_tensor("dn-beta", vec![batch, seq_len, n_v_heads], DType::F32);
            let decay = self.alloc_tensor("dn-decay", vec![batch, seq_len, n_v_heads], DType::F32);
            let (label, wgsl) = if has_hw_sg32 {
                (
                    "fast-deltanet-ab-f16-hw-sg32",
                    fast_deltanet_ab_f16_hw_sg32_wgsl(),
                )
            } else {
                ("fast-deltanet-ab-f16", FAST_DELTANET_AB_F16_WGSL)
            };
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct U {
                n_v_heads: u32,
                k: u32,
                beta_scale: f32,
                _pad: u32,
            }
            let cached = self
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries);
            let (uc, uo) = uniforms.push(&U {
                n_v_heads: n_v_heads as u32,
                k: k as u32,
                beta_scale,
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
                            resource: w_a.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_b.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: a_log.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: dt_bias.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: beta.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: decay.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                encoder,
                uniforms,
                label,
                &cached,
                bg,
                uo,
                n_v_heads as u32,
                1,
            );
            return Ok(Some((beta, decay)));
        }

        if self.ctx.has_shader_f16 && k.is_multiple_of(4) {
            let beta = self.alloc_tensor("dn-beta", vec![batch, seq_len, n_v_heads], DType::F32);
            let decay = self.alloc_tensor("dn-decay", vec![batch, seq_len, n_v_heads], DType::F32);
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct U {
                n_tokens: u32,
                n_v_heads: u32,
                k: u32,
                beta_scale: f32,
                grid_x: u32,
                _pad0: u32,
                _pad1: u32,
                _pad2: u32,
            }
            let cached = self.kernels.get_or_compile_with_layout(
                "fast-deltanet-ab-batch-f16-hw",
                FAST_DELTANET_AB_BATCH_F16_HW_WGSL,
                "main",
                &entries,
            );
            let (wx, wy, grid_x) = dispatch_rows(n_tokens.div_ceil(16) * n_v_heads.div_ceil(16));
            let (uc, uo) = uniforms.push(&U {
                n_tokens: n_tokens as u32,
                n_v_heads: n_v_heads as u32,
                k: k as u32,
                beta_scale,
                grid_x,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            });
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-deltanet-ab-batch-f16-hw"),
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
                            resource: w_a.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: w_b.chunks[0].buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: a_log.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: dt_bias.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: beta.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: decay.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                encoder,
                uniforms,
                "fast-deltanet-ab-batch-f16-hw",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
            return Ok(Some((beta, decay)));
        }
        Ok(None)
    }

    /// Gated Delta Rule with fused in-register L2 normalization of `q` (scaled by `1/sqrt(128)`)
    /// and `k` (requires `d_k == 128` + SG32, no `query_read` hook). `q_ready` leaves `q` as it is.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_rule_dk128_fused_l2(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        q_raw: &Tensor,
        q_ready: bool,
        k_raw: &Tensor,
        v: &Tensor,
        beta: &Tensor,
        decay: &Tensor,
        cache: &DeltaNetCache,
    ) -> Result<Tensor> {
        let qs = q_raw.shape();
        let vs = v.shape();
        let (batch, seq_len, n_k_heads, d_k) = (qs[0], qs[1], qs[2], qs[3]);
        let (n_v_heads, d_v) = (vs[2], vs[3]);
        let out_o = self.alloc_tensor("dn-o", vec![batch, seq_len, n_v_heads, d_v], DType::F32);
        let nvb = d_v.div_ceil(16).max(1);
        let (wx, wy, grid_x) = dispatch_rows(batch * n_v_heads * nvb);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "deltanet-rule-dk128-sg32",
            deltanet_rule_dk128_sg32_wgsl(),
            "main",
            &entries,
        );
        let (uc, uo) = uniforms.push(&DeltaRuleUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_k_heads: n_k_heads as u32,
            n_v_heads: n_v_heads as u32,
            d_k: d_k as u32,
            d_v: d_v as u32,
            grid_x,
            _pad1: (nvb as u32) | if q_ready { 131072 } else { 65536 },
        });
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("deltanet-rule-dk128-sg32"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_raw.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: k_raw.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: v.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: beta.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: decay.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: cache.state.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: out_o.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(
            encoder,
            uniforms,
            "deltanet-rule-dk128-sg32",
            &cached,
            bg,
            uo,
            wx,
            wy,
        );
        Ok(out_o)
    }
}
