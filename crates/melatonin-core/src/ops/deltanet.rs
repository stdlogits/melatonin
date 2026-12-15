use bytemuck::{Pod, Zeroable};

use crate::cache::DeltaNetCache;
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders_b::{
    CAUSAL_CONV1D_WGSL, CONV1D_TAIL_UPDATE_WGSL, DELTANET_BETA_DECAY_WGSL,
    DELTANET_GATE_WEIGHT_WGSL, DELTANET_QUERY_KEY_WGSL, DELTANET_QUERY_READ_REDUCE_WGSL,
    DELTANET_RULE_WGSL, DELTANET_RULE_WITH_READ_WGSL,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Tensor};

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
                let mut pass = self.begin_pass(encoder, "causal-conv1d");
                pass.set_pipeline(&cached.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx, wy, 1);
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
            {
                let mut pass = self.begin_pass(encoder, "conv1d-tail-update");
                pass.set_pipeline(&cached.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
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
            let mut pass = self.begin_pass(encoder, "deltanet-beta-decay");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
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
            let mut pass = self.begin_pass(encoder, "deltanet-query-key");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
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
            let cached = self.kernels.get_or_compile_with_layout(
                "deltanet-rule",
                DELTANET_RULE_WGSL,
                "main",
                &entries,
            );
            let (wx, wy, grid_x) = dispatch_rows(batch * n_v_heads);
            let u = DeltaRuleUniforms {
                batch: batch as u32,
                seq_len: seq_len as u32,
                n_k_heads: n_k_heads as u32,
                n_v_heads: n_v_heads as u32,
                d_k: d_k as u32,
                d_v: d_v as u32,
                grid_x,
                _pad1: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("deltanet-rule"),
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
            let mut pass = self.begin_pass(encoder, "deltanet-rule");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
            return Ok((out_o, None));
        };

        // Pack [beta, decay] and precompute gate_w = norm_w * silu(gate) to stay <= 8 storage buffers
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
            let mut pass = self.begin_pass(encoder, "deltanet-gate-weight");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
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
            let mut pass = self.begin_pass(encoder, "deltanet-rule-with-read");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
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
            let mut pass = self.begin_pass(encoder, "deltanet-query-read-reduce");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        Ok((out_o, Some(query_read)))
    }
}
