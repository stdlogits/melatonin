use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders_b::{
    MOE_COMBINE_WGSL, MOE_DENSE_ACT_SCATTER_POS_WGSL, MOE_DENSE_ACT_SYNC_WGSL, MOE_EXPERT_ACT_WGSL,
    MOE_EXPERT_DOWN_WGSL, MOE_EXPERT_NORM_WGSL, MOE_EXPERT_RESCALE_WGSL, MOE_ROUTER_TOPK_WGSL,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Tensor};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RouterTopkUniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk: u32,
    has_expert_scale: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertActUniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    inter_dim: u32,
    act_mode: u32,
    grid_x: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertDownUniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    inter_dim: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertNormUniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    d_model: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CombineUniforms {
    n_tokens: u32,
    top_k: u32,
    d_model: u32,
    has_shared: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DenseActSyncUniforms {
    n_tokens: u32,
    num_experts: u32,
    top_k: u32,
    inter_dim: u32,
    shared_dim: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DenseActScatterPosUniforms {
    batch: u32,
    seq_len: u32,
    n_pos: u32,
    single_pos: u32,
    num_experts: u32,
    top_k: u32,
    inter_dim: u32,
    shared_dim: u32,
}

impl Ops {
    /// Softmax + top-k routing over `router_logits [B, T, E]` -> `(weights [B, T, top_k], indices [B, T, top_k] u32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        router_logits: &Tensor,
        top_k: usize,
        norm_topk: bool,
        expert_scale: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let s = router_logits.shape();
        if s.len() != 3 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "moe_router_topk expects [B, T, E], got {s:?}"
            )));
        }
        let (batch, seq_len, num_experts) = (s[0], s[1], s[2]);
        let weights = self.alloc_tensor("moe-weights", vec![batch, seq_len, top_k], DType::F32);
        let indices = self.alloc_tensor("moe-indices", vec![batch, seq_len, top_k], DType::U32);

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-router-topk",
            MOE_ROUTER_TOPK_WGSL,
            "main",
            &entries,
        );
        let u = RouterTopkUniforms {
            n_tokens: (batch * seq_len) as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            norm_topk: u32::from(norm_topk),
            has_expert_scale: u32::from(expert_scale.is_some()),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let scale_buf = expert_scale
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-router-topk"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: router_logits.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scale_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: weights.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: indices.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len, 64);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-router-topk"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok((weights, indices))
    }

    /// Compute active routed expert neuron activations `[B, T, top_k, I]` with routing weight folded in.
    /// `act_mode`: `0` = SiLU, `1` = `gelu_pytorch_tanh`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_expert_act(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        gate_up: &Tensor,
        top_indices: &Tensor,
        top_weights: &Tensor,
        inter_dim: usize,
        act_mode: u32,
    ) -> Result<Tensor> {
        let xs = x.shape();
        let (batch, seq_len, d_model) = (xs[0], xs[1], xs[2]);
        let top_k = top_indices.shape()[2];
        let out = self.alloc_tensor(
            "moe-active-act",
            vec![batch, seq_len, top_k, inter_dim],
            DType::F32,
        );

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-expert-act",
            MOE_EXPERT_ACT_WGSL,
            "main",
            &entries,
        );
        let total_wg = inter_dim.div_ceil(4) * (batch * seq_len * top_k);
        let (wg_x, wg_y, grid_x) = dispatch_rows(total_wg);
        let u = ExpertActUniforms {
            n_tokens: (batch * seq_len) as u32,
            top_k: top_k as u32,
            d_model: d_model as u32,
            inter_dim: inter_dim as u32,
            act_mode,
            grid_x,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-expert-act"),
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
                        resource: gate_up.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: top_weights.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        if wg_x > 0 && wg_y > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-expert-act"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        Ok(out)
    }

    /// Down-project active expert activations `[B, T, top_k, I]` -> `expert_out [B, T, top_k, d_model]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_expert_down(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        active_act: &Tensor,
        down_proj: &Tensor,
        top_indices: &Tensor,
        d_model: usize,
    ) -> Result<Tensor> {
        let s = active_act.shape();
        let (batch, seq_len, top_k, inter_dim) = (s[0], s[1], s[2], s[3]);
        let out = self.alloc_tensor(
            "moe-expert-out",
            vec![batch, seq_len, top_k, d_model],
            DType::F32,
        );
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-expert-down",
            MOE_EXPERT_DOWN_WGSL,
            "main",
            &entries,
        );
        let total_wg = d_model.div_ceil(4) * (batch * seq_len * top_k);
        let (wg_x, wg_y, grid_x) = dispatch_rows(total_wg);
        let u = ExpertDownUniforms {
            n_tokens: (batch * seq_len) as u32,
            top_k: top_k as u32,
            d_model: d_model as u32,
            inter_dim: inter_dim as u32,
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
                label: Some("moe-expert-down"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: active_act.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: down_proj.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        if wg_x > 0 && wg_y > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-expert-down"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        Ok(out)
    }

    /// Compute per-expert L2 output norms `[B, T, E]` (0 for inactive experts).
    pub fn moe_expert_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        expert_out: &Tensor,
        top_indices: &Tensor,
        num_experts: usize,
    ) -> Result<Tensor> {
        let s = expert_out.shape();
        let (batch, seq_len, top_k, d_model) = (s[0], s[1], s[2], s[3]);
        let out = self.alloc_tensor(
            "moe-expert-norm",
            vec![batch, seq_len, num_experts],
            DType::F32,
        );
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-expert-norm",
            MOE_EXPERT_NORM_WGSL,
            "main",
            &entries,
        );
        let u = ExpertNormUniforms {
            n_tokens: (batch * seq_len) as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            d_model: d_model as u32,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-expert-norm"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: expert_out.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len * num_experts, 64);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-expert-norm"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(out)
    }

    /// Rescale `expert_out` in-place when `expert_norm` has been modified by a hook.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_expert_rescale(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        expert_out: &Tensor,
        top_indices: &Tensor,
        old_norm: &Tensor,
        new_norm: &Tensor,
        num_experts: usize,
    ) -> Result<()> {
        let s = expert_out.shape();
        let (batch, seq_len, top_k, d_model) = (s[0], s[1], s[2], s[3]);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-expert-rescale",
            MOE_EXPERT_RESCALE_WGSL,
            "main",
            &entries,
        );
        let u = ExpertNormUniforms {
            n_tokens: (batch * seq_len) as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            d_model: d_model as u32,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-expert-rescale"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: expert_out.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: old_norm.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: new_norm.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len * top_k * d_model, 256);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-expert-rescale"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(())
    }

    /// Combine routed `expert_out [B, T, top_k, D]` + optional `shared_out [B, T, D]` -> `[B, T, D]`.
    pub fn moe_combine(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        expert_out: &Tensor,
        shared_out: Option<&Tensor>,
    ) -> Result<Tensor> {
        let s = expert_out.shape();
        let (batch, seq_len, top_k, d_model) = (s[0], s[1], s[2], s[3]);
        let out = self.alloc_tensor("moe-combine", vec![batch, seq_len, d_model], DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-combine",
            MOE_COMBINE_WGSL,
            "main",
            &entries,
        );
        let u = CombineUniforms {
            n_tokens: (batch * seq_len) as u32,
            top_k: top_k as u32,
            d_model: d_model as u32,
            has_shared: u32::from(shared_out.is_some()),
        };
        let (uc, uo) = uniforms.push(&u);
        let sh_buf = shared_out
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-combine"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: expert_out.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len * d_model, 256);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-combine"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(out)
    }

    /// Scatter `(active_act, shared_act)` into dense `[B, T, E*I + I_sh]` (`gather_back = false`)
    /// or gather back after writes (`gather_back = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dense_act_sync(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        dense_act: &Tensor,
        active_act: &Tensor,
        shared_act: Option<&Tensor>,
        top_indices: &Tensor,
        num_experts: usize,
        gather_back: bool,
    ) -> Result<()> {
        let s = active_act.shape();
        let (batch, seq_len, top_k, inter_dim) = (s[0], s[1], s[2], s[3]);
        let shared_dim = shared_act.map(|t| t.shape()[2]).unwrap_or(0);
        let width = num_experts * inter_dim + shared_dim;

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, true),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-dense-act-sync",
            MOE_DENSE_ACT_SYNC_WGSL,
            "main",
            &entries,
        );
        let u = DenseActSyncUniforms {
            n_tokens: (batch * seq_len) as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            inter_dim: inter_dim as u32,
            shared_dim: shared_dim as u32,
            mode: u32::from(gather_back),
            _pad0: 0,
            _pad1: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let sh_buf = shared_act
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-dense-act-sync"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dense_act.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: active_act.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * seq_len * width, 256);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-dense-act-sync"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(())
    }

    /// Materialize only the selected positions `sel_pos` of MoE `mlp.act` into a compact dense
    /// tensor `[B, sel_pos.len(), E*I + I_sh]` for read-only hooks (e.g. `Last` in prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dense_act_scatter_positions(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        active_act: &Tensor,
        shared_act: Option<&Tensor>,
        top_indices: &Tensor,
        num_experts: usize,
        sel_pos: &[u32],
    ) -> Result<Tensor> {
        let s = active_act.shape();
        let (batch, seq_len, top_k, inter_dim) = (s[0], s[1], s[2], s[3]);
        let shared_dim = shared_act.map(|t| t.shape()[2]).unwrap_or(0);
        let width = num_experts * inter_dim + shared_dim;
        let n_pos = sel_pos.len();
        let dense_act =
            self.alloc_tensor("moe-dense-act-pos", vec![batch, n_pos, width], DType::F32);
        if n_pos == 0 {
            return Ok(dense_act);
        }

        let pos_tensor = if n_pos > 1 {
            Some(Tensor::from_u32_slice(
                &self.ctx,
                "moe-dense-act-sel-pos",
                vec![n_pos],
                sel_pos,
            )?)
        } else {
            None
        };
        let pos_buf = pos_tensor
            .as_ref()
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let sh_buf = shared_act
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "moe-dense-act-scatter-pos",
            MOE_DENSE_ACT_SCATTER_POS_WGSL,
            "main",
            &entries,
        );
        let u = DenseActScatterPosUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_pos: n_pos as u32,
            single_pos: sel_pos[0],
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            inter_dim: inter_dim as u32,
            shared_dim: shared_dim as u32,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("moe-dense-act-scatter-pos"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dense_act.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: active_act.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: top_indices.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: pos_buf.as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(batch * n_pos * width, 256);
        if wx > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("moe-dense-act-scatter-pos"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(dense_act)
    }
}
