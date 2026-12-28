//! Unified composable decoder runtime shared by all Phase B model families.
//!
//! Architecture loaders parse `config.json` and safetensors weights into a `DecoderModel`,
//! keeping model-specific code small and ensuring every site, cache, and hook contract is uniform.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::cache::{DeltaNetCache, KvCache, LayerCache, Session};
use crate::device::{GpuContext, UniformArena};
use crate::error::{MelatoninError, Result};
use crate::hooks::{
    ForwardOutput, HookProgram, HostForwardOutput, LogitsMode, Phase, PreparedHookProgram,
    RunContext,
};
use crate::model::ModelInfo;
use crate::ops::Ops;
use crate::ops::head_map::{HeadMap, HeadMapInput};
use crate::ops::hook_ops::HookRunner;
use crate::ops::norm::{GateAct, RmsNormMode};
use crate::ops::route::Router;
use crate::site::{SiteDescriptor, SiteKind};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};
use crate::weights::WeightSource;

pub enum NormLayer {
    Rms {
        weight: Option<Tensor>,
        eps: f32,
        mode: RmsNormMode,
    },
    LayerNorm {
        weight: Tensor,
        bias: Option<Tensor>,
        eps: f32,
    },
}

impl NormLayer {
    pub fn apply(
        &self,
        ops: &Ops,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
    ) -> Result<Tensor> {
        match self {
            NormLayer::Rms { weight, eps, mode } => {
                ops.rms_norm(encoder, uniforms, x, weight.as_ref(), *eps, *mode)
            }
            NormLayer::LayerNorm { weight, bias, eps } => {
                ops.layer_norm(encoder, uniforms, x, weight, bias.as_ref(), *eps)
            }
        }
    }

    pub fn try_apply_after_add_oop(
        &self,
        ops: &Ops,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        resid: &Tensor,
        delta: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        match self {
            NormLayer::Rms { weight, eps, mode } => ops.try_fast_add_rms_norm_oop(
                encoder,
                uniforms,
                resid,
                delta,
                weight.as_ref(),
                *eps,
                *mode,
            ),
            NormLayer::LayerNorm { weight, bias, eps } => ops.try_fast_add_layer_norm_oop(
                encoder,
                uniforms,
                resid,
                delta,
                weight,
                bias.as_ref(),
                *eps,
            ),
        }
    }
}

pub struct RopeConfig {
    pub inv_freq: Tensor,
    pub rotary_dim: usize,
    pub attn_scaling: f32,
}

pub enum QkvProjection {
    Separate {
        q_proj: Matrix,
        q_bias: Option<Tensor>,
        k_proj: Option<Matrix>,
        k_bias: Option<Tensor>,
        v_proj: Option<Matrix>,
        v_bias: Option<Tensor>,
        /// True for Qwen3.5 gated attention where `q_proj` packs `[q, gate]` per head (`2 * head_dim`).
        q_has_gate: bool,
        /// True for Gemma 4 full attention when `attention_k_eq_v = true` (reuse `k_proj` output as `v`).
        k_eq_v: bool,
    },
    Fused {
        qkv_proj: Matrix,
        qkv_bias: Option<Tensor>,
        /// `true` = GPT-NeoX `[H, 3*Dh]`, `false` = GPT-2 `[3, H*Dh]`.
        interleaved: bool,
    },
}

pub struct SoftmaxAttnWeights {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub sliding_window: Option<usize>,
    pub softcap: Option<f32>,
    pub qkv: QkvProjection,
    /// SiLU on queries and keys before their norms (Sprout).
    pub qk_silu: bool,
    pub q_norm: Option<(NormLayer, bool)>, // (norm, full_width_across_heads)
    pub k_norm: Option<(NormLayer, bool)>,
    pub v_norm: Option<NormLayer>,
    /// Each head's bilinear map of the normalized query (Sprout).
    pub q_map: Option<HeadMap>,
    pub rope: Option<RopeConfig>,
    /// Separate attention gate projection (Olmicro `attn_gate`).
    pub attn_gate: Option<Matrix>,
    pub o_proj: Matrix,
    pub o_bias: Option<Tensor>,
    /// If `Some(src)`, this layer reuses layer `src`'s KV cache (Gemma 4 KV sharing).
    pub kv_shared_source: Option<usize>,
}

impl SoftmaxAttnWeights {
    /// For bilinear attention over SiLU-gated queries and keys: the query's map and what comes
    /// before it, and the keys' epsilon, where two dispatches do all of it.
    pub(crate) fn fused_bilinear(&self) -> Option<(&HeadMap, HeadMapInput<'_>, f32)> {
        match (&self.q_map, &self.q_norm, &self.k_norm) {
            (
                Some(map),
                Some((
                    NormLayer::Rms {
                        weight: Some(weight),
                        eps,
                        mode: RmsNormMode::Standard,
                    },
                    false,
                )),
                Some((
                    NormLayer::Rms {
                        weight: None,
                        eps: k_eps,
                        ..
                    },
                    false,
                )),
            ) if self.qk_silu
                && matches!(
                    self.qkv,
                    QkvProjection::Separate {
                        q_has_gate: false,
                        k_eq_v: false,
                        ..
                    }
                )
                && self.v_norm.is_none()
                && self.rope.is_none()
                && self.kv_shared_source.is_none()
                && weight.numel() == self.n_heads * self.head_dim =>
            {
                Some((map, HeadMapInput::SiluRms { eps: *eps, weight }, *k_eps))
            }
            _ => None,
        }
    }
}

pub enum DeltaNetQkv {
    Fused(Matrix),
    Separate {
        q_proj: Matrix,
        k_proj: Matrix,
        v_proj: Matrix,
    },
}

impl DeltaNetQkv {
    /// Three projections as one matrix where they fit one, so that a layer reads its input once.
    pub(crate) fn joined(
        ctx: &GpuContext,
        label: &str,
        q_proj: Matrix,
        k_proj: Matrix,
        v_proj: Matrix,
    ) -> Self {
        match Matrix::stacked(ctx, label, &[&q_proj, &k_proj, &v_proj]) {
            Some(qkv) => Self::Fused(qkv),
            None => Self::Separate {
                q_proj,
                k_proj,
                v_proj,
            },
        }
    }
}

pub struct DeltaNetWeights {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub conv_kernel_size: usize,
    pub beta_scale: f32,
    pub qkv: DeltaNetQkv,
    /// Stacked depthwise conv1d weights `[2*key_dim + value_dim, kernel_size]`.
    pub conv_weight: Tensor,
    /// Each head's bilinear map of the normalized query (Sprout).
    pub q_map: Option<HeadMap>,
    pub in_proj_z: Matrix,
    pub gate_act: GateAct,
    pub in_proj_a: Matrix,
    pub in_proj_b: Matrix,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub o_norm_weight: Tensor,
    pub o_norm_eps: f32,
    pub out_proj: Matrix,
}

impl DeltaNetWeights {
    /// What a query's map is given: the queries as the convolution leaves them where the recurrence
    /// normalizes the keys itself, and normalized ones otherwise.
    pub(crate) fn map_input(&self, rule_normalizes: bool) -> HeadMapInput<'static> {
        if rule_normalizes {
            HeadMapInput::L2 {
                eps: 1e-6,
                scale: (self.d_k as f32).powf(-0.5),
            }
        } else {
            HeadMapInput::Ready
        }
    }

    /// The recurrence's flag for normalizing the keys, with the queries unless a map has done it.
    pub(crate) fn rule_norm_flag(&self) -> usize {
        if self.q_map.is_some() { 131072 } else { 65536 }
    }
}

pub enum MixerLayer {
    SoftmaxAttn(Box<SoftmaxAttnWeights>),
    GatedDeltaNet(Box<DeltaNetWeights>),
}

#[derive(Clone, Copy)]
pub enum GatedAct {
    Silu,
    GeluTanh,
}

#[derive(Clone, Copy)]
pub enum UngatedAct {
    GeluErf,
    GeluTanh,
}

pub struct SharedExpertWeights {
    pub gate_proj: Matrix,
    pub up_proj: Matrix,
    pub down_proj: Matrix,
    pub gate: Option<Matrix>,
    pub inter_dim: usize,
}

pub struct SparseMoeWeights {
    pub num_experts: usize,
    pub top_k: usize,
    pub inter_dim: usize,
    pub norm_topk: bool,
    pub act_mode: u32, // 0 = silu, 1 = gelu_pytorch_tanh
    pub router_weight: Matrix,
    /// Stacked `[E, 2 * I, D]` `f32`.
    pub gate_up_proj: Tensor,
    /// Stacked `[E, D, I]` `f32`.
    pub down_proj: Tensor,
    pub shared_expert: Option<SharedExpertWeights>,
}

pub enum MlpLayer {
    DenseGated {
        gate_proj: Matrix,
        up_proj: Matrix,
        down_proj: Matrix,
        inter_dim: usize,
        act: GatedAct,
    },
    DenseUngated {
        fc_proj: Matrix,
        fc_bias: Option<Tensor>,
        out_proj: Matrix,
        out_bias: Option<Tensor>,
        inter_dim: usize,
        act: UngatedAct,
    },
    SparseMoe(Box<SparseMoeWeights>),
}

pub struct LayerPleWeights {
    pub gate_proj: Matrix,
    pub out_proj: Matrix,
    pub post_norm: NormLayer,
    pub ple_dim: usize,
}

pub struct PleModelWeights {
    pub embed_tokens_per_layer: Matrix,
    pub model_projection: Matrix,
    pub projection_norm: NormLayer,
    pub ple_dim: usize,
    pub embed_scale: f32,
    pub proj_scale: f32,
    pub input_scale: f32,
}

pub struct DecoderBlock {
    pub n1: Option<NormLayer>,
    pub post1: Option<NormLayer>,
    pub n2: Option<NormLayer>,
    pub post2: Option<NormLayer>,
    pub parallel_residual: bool,
    pub mixer: MixerLayer,
    pub mlp: MlpLayer,
    pub ple: Option<LayerPleWeights>,
    pub layer_scalar: Option<f32>,
}

/// Block attention residuals (Sprout): what each sublayer reads is a router's mixture of the
/// embedding, the sum each closed cell of layers left, and the running cell.
pub struct ResidualRouting {
    /// Layers in a cell.
    pub cell_layers: usize,
    /// One per layer; `None` for the first, which reads the embedding itself.
    pub attn: Vec<Option<Router>>,
    pub mlp: Vec<Router>,
    /// Mixes the embedding and every cell into what `norm_final` reads.
    pub readout: Router,
}

pub struct DecoderModel {
    pub ops: Arc<Ops>,
    pub info: ModelInfo,
    pub sites: Vec<SiteDescriptor>,
    pub embed_tokens: Matrix,
    pub embed_scale: Option<f32>,
    pub embed_norm: Option<NormLayer>,
    pub pos_embed: Option<Tensor>,
    pub ple: Option<PleModelWeights>,
    pub blocks: Vec<DecoderBlock>,
    pub routing: Option<ResidualRouting>,
    pub norm_final: NormLayer,
    pub lm_head: Matrix,
    pub final_logit_softcapping: Option<f32>,
    pub(crate) fast_path: AtomicBool,
    pub(crate) unique_id: u64,
}

impl DecoderModel {
    /// Whether every sublayer of a routed model reads its router through one RMSNorm and adds what
    /// it computes as it is: the layout the fast path is written for.
    pub(crate) fn routes_plainly(&self) -> bool {
        self.embed_norm.is_none()
            && self.pos_embed.is_none()
            && matches!(self.norm_final, NormLayer::Rms { .. })
            && self.blocks.iter().all(|blk| {
                matches!(blk.n1, Some(NormLayer::Rms { .. }))
                    && matches!(blk.n2, Some(NormLayer::Rms { .. }))
                    && blk.post1.is_none()
                    && blk.post2.is_none()
                    && !blk.parallel_residual
            })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn sites(&self) -> &[SiteDescriptor] {
        &self.sites
    }

    pub fn new_session(&self, batch_size: usize, max_seq: usize) -> Session {
        let layers = self
            .blocks
            .iter()
            .map(|blk| match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => {
                    if let Some(src) = a.kv_shared_source {
                        LayerCache::SharedKv { source_layer: src }
                    } else {
                        LayerCache::Kv(KvCache::new(
                            &self.ops.ctx,
                            batch_size,
                            a.n_kv_heads,
                            max_seq,
                            a.head_dim,
                            a.sliding_window,
                        ))
                    }
                }
                MixerLayer::GatedDeltaNet(dn) => {
                    let conv_dim = 2 * dn.n_k_heads * dn.d_k + dn.n_v_heads * dn.d_v;
                    LayerCache::Recurrent(DeltaNetCache::new(
                        &self.ops.ctx,
                        batch_size,
                        dn.n_v_heads,
                        dn.d_k,
                        dn.d_v,
                        conv_dim,
                        dn.conv_kernel_size,
                    ))
                }
            })
            .collect();
        Session::new(layers, batch_size, max_seq)
    }

    /// Total unique GPU weight bytes held by this model (deduplicating tied embeddings).
    pub fn weight_bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::<usize>::new();
        let mut mat_bytes = |m: &Matrix| -> u64 {
            let mut counted = false;
            for c in &m.chunks {
                if seen.insert(Arc::as_ptr(&c.buffer) as usize) {
                    counted = true;
                }
            }
            if counted { m.byte_size() } else { 0 }
        };
        let norm_bytes = |n: &NormLayer| -> u64 {
            match n {
                NormLayer::Rms { weight, .. } => weight.as_ref().map_or(0, Tensor::byte_size),
                NormLayer::LayerNorm { weight, bias, .. } => {
                    weight.byte_size() + bias.as_ref().map_or(0, Tensor::byte_size)
                }
            }
        };
        let opt_t = |t: &Option<Tensor>| -> u64 { t.as_ref().map_or(0, Tensor::byte_size) };

        let mut total = mat_bytes(&self.embed_tokens)
            + mat_bytes(&self.lm_head)
            + self.embed_norm.as_ref().map_or(0, norm_bytes)
            + opt_t(&self.pos_embed)
            + norm_bytes(&self.norm_final);
        if let Some(ple) = &self.ple {
            total += mat_bytes(&ple.embed_tokens_per_layer)
                + mat_bytes(&ple.model_projection)
                + norm_bytes(&ple.projection_norm);
        }
        if let Some(r) = &self.routing {
            total += r
                .attn
                .iter()
                .flatten()
                .chain(&r.mlp)
                .chain([&r.readout])
                .map(|router| router.packed.byte_size())
                .sum::<u64>();
        }
        for blk in &self.blocks {
            total += blk.n1.as_ref().map_or(0, norm_bytes)
                + blk.post1.as_ref().map_or(0, norm_bytes)
                + blk.n2.as_ref().map_or(0, norm_bytes)
                + blk.post2.as_ref().map_or(0, norm_bytes);
            match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => {
                    match &a.qkv {
                        QkvProjection::Separate {
                            q_proj,
                            q_bias,
                            k_proj,
                            k_bias,
                            v_proj,
                            v_bias,
                            ..
                        } => {
                            total += mat_bytes(q_proj)
                                + opt_t(q_bias)
                                + k_proj.as_ref().map_or(0, &mut mat_bytes)
                                + opt_t(k_bias)
                                + v_proj.as_ref().map_or(0, &mut mat_bytes)
                                + opt_t(v_bias);
                        }
                        QkvProjection::Fused {
                            qkv_proj, qkv_bias, ..
                        } => {
                            total += mat_bytes(qkv_proj) + opt_t(qkv_bias);
                        }
                    }
                    if let Some((n, _)) = &a.q_norm {
                        total += norm_bytes(n);
                    }
                    if let Some((n, _)) = &a.k_norm {
                        total += norm_bytes(n);
                    }
                    if let Some(n) = &a.v_norm {
                        total += norm_bytes(n);
                    }
                    if let Some(r) = &a.rope {
                        total += r.inv_freq.byte_size();
                    }
                    if let Some(g) = &a.attn_gate {
                        total += mat_bytes(g);
                    }
                    if let Some(m) = &a.q_map {
                        total += mat_bytes(&m.columns);
                    }
                    total += mat_bytes(&a.o_proj) + opt_t(&a.o_bias);
                }
                MixerLayer::GatedDeltaNet(dn) => {
                    total += match &dn.qkv {
                        DeltaNetQkv::Fused(m) => mat_bytes(m),
                        DeltaNetQkv::Separate {
                            q_proj,
                            k_proj,
                            v_proj,
                        } => mat_bytes(q_proj) + mat_bytes(k_proj) + mat_bytes(v_proj),
                    };
                    if let Some(m) = &dn.q_map {
                        total += mat_bytes(&m.columns);
                    }
                    total += dn.conv_weight.byte_size()
                        + dn.a_log.byte_size()
                        + dn.dt_bias.byte_size()
                        + dn.o_norm_weight.byte_size()
                        + mat_bytes(&dn.in_proj_z)
                        + mat_bytes(&dn.in_proj_a)
                        + mat_bytes(&dn.in_proj_b)
                        + mat_bytes(&dn.out_proj);
                }
            }
            match &blk.mlp {
                MlpLayer::DenseGated {
                    gate_proj,
                    up_proj,
                    down_proj,
                    ..
                } => {
                    total += mat_bytes(gate_proj) + mat_bytes(up_proj) + mat_bytes(down_proj);
                }
                MlpLayer::DenseUngated {
                    fc_proj,
                    fc_bias,
                    out_proj,
                    out_bias,
                    ..
                } => {
                    total +=
                        mat_bytes(fc_proj) + opt_t(fc_bias) + mat_bytes(out_proj) + opt_t(out_bias);
                }
                MlpLayer::SparseMoe(moe) => {
                    total += mat_bytes(&moe.router_weight)
                        + moe.gate_up_proj.byte_size()
                        + moe.down_proj.byte_size();
                    if let Some(sh) = &moe.shared_expert {
                        total += mat_bytes(&sh.gate_proj)
                            + mat_bytes(&sh.up_proj)
                            + mat_bytes(&sh.down_proj)
                            + sh.gate.as_ref().map_or(0, &mut mat_bytes);
                    }
                }
            }
            if let Some(p) = &blk.ple {
                total +=
                    mat_bytes(&p.gate_proj) + mat_bytes(&p.out_proj) + norm_bytes(&p.post_norm);
            }
        }
        total
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward<'a>(
        &'a self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &'a HookProgram,
        prepared: Option<&'a PreparedHookProgram>,
        logits_mode: &LogitsMode,
        staging_hint: u64,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        finish_batch: bool,
    ) -> Result<(Tensor, HookRunner<'a>)> {
        if batch_size == 0 || !input_ids.len().is_multiple_of(batch_size) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "input_ids len {} not divisible by batch_size {batch_size}",
                input_ids.len()
            )));
        }
        let seq_len = input_ids.len() / batch_size;
        if seq_len == 0 {
            return Err(MelatoninError::ShapeMismatch("seq_len must be > 0".into()));
        }

        let (pos_offset, phase, step) = if let Some(sess) = session.as_deref() {
            if sess.batch_size != batch_size {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "session batch_size {} != {batch_size}",
                    sess.batch_size
                )));
            }
            let phase = if sess.pos == 0 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            (sess.pos, phase, sess.step)
        } else {
            (0, Phase::Prefill, 0)
        };
        let total_kv = pos_offset + seq_len;
        let run_ctx = RunContext {
            batch: batch_size,
            seq_len,
            pos_offset,
            phase,
            step,
        };

        let mut ephemeral_session = if session.is_none() {
            Some(self.new_session(batch_size, seq_len))
        } else {
            None
        };
        let active_session = match session {
            Some(s) => s,
            None => ephemeral_session.as_mut().unwrap(),
        };
        let declared_slots = prepared
            .map(|p| p.state_slots())
            .unwrap_or_else(|| hooks.state_slots());
        active_session.ensure_state_slots(&self.ops.ctx, declared_slots)?;

        let token_tensor = Tensor::from_u32_slice(
            &self.ops.ctx,
            "input-ids",
            vec![batch_size, seq_len],
            input_ids,
        )?;

        let mut runner = if let Some(prep) = prepared {
            HookRunner::with_prepared(&self.ops, prep, run_ctx, None)
        } else {
            HookRunner::new(&self.ops, hooks, run_ctx, None)
        };

        uniforms.enable_pass_batching();
        let logits = {
            let mut local_runner = if let Some(prep) = prepared {
                HookRunner::with_prepared_staging_hint(
                    &self.ops,
                    prep,
                    run_ctx,
                    Some(&active_session.state_bank),
                    staging_hint,
                )
            } else {
                HookRunner::new_with_staging_hint(
                    &self.ops,
                    hooks,
                    run_ctx,
                    Some(&active_session.state_bank),
                    staging_hint,
                )
            };

            // Embeddings
            let mut x = self.ops.embed(
                encoder,
                uniforms,
                &token_tensor,
                &self.embed_tokens,
                batch_size,
                seq_len,
            )?;
            if let Some(scale) = self.embed_scale {
                x = self.ops.scale(encoder, uniforms, &x, scale)?;
            }
            if let Some(enorm) = &self.embed_norm {
                local_runner.visit("embed.raw", &x, encoder, uniforms)?;
                x = enorm.apply(&self.ops, encoder, uniforms, &x)?;
            }
            if let Some(wpe) = &self.pos_embed {
                x = self
                    .ops
                    .add_pos_embed(encoder, uniforms, &x, wpe, pos_offset)?;
            }

            // Optional Gemma 4 Per-Layer Embeddings (computed from pre-hook `inputs_embeds` x)
            let ple_all = if let Some(ple) = &self.ple {
                let tok_ple_raw = self.ops.embed(
                    encoder,
                    uniforms,
                    &token_tensor,
                    &ple.embed_tokens_per_layer,
                    batch_size,
                    seq_len,
                )?;
                let tok_ple = self
                    .ops
                    .scale(encoder, uniforms, &tok_ple_raw, ple.embed_scale)?;
                let proj_raw =
                    self.ops
                        .linear(encoder, uniforms, &x, &ple.model_projection, None)?;
                let proj_scaled = self
                    .ops
                    .scale(encoder, uniforms, &proj_raw, ple.proj_scale)?;
                let n_layers = self.blocks.len();
                let proj_4d =
                    proj_scaled.reshape(vec![batch_size, seq_len, n_layers, ple.ple_dim])?;
                let proj_norm = ple
                    .projection_norm
                    .apply(&self.ops, encoder, uniforms, &proj_4d)?;
                let proj_flat =
                    proj_norm.reshape(vec![batch_size, seq_len, n_layers * ple.ple_dim])?;
                let combined = self.ops.add(encoder, uniforms, &proj_flat, &tok_ple)?;
                Some(
                    self.ops
                        .scale(encoder, uniforms, &combined, ple.input_scale)?,
                )
            } else {
                None
            };

            local_runner.visit("embed", &x, encoder, uniforms)?;

            let blocks: &[DecoderBlock] = if let Some(routing) = &self.routing {
                x = self.run_routed_blocks(
                    routing,
                    x,
                    batch_size,
                    seq_len,
                    pos_offset,
                    total_kv,
                    active_session,
                    &mut local_runner,
                    encoder,
                    uniforms,
                )?;
                &[]
            } else {
                &self.blocks
            };
            let n_blocks = blocks.len();
            let mut prefetched_ln1: Option<Tensor> = None;

            for (l, blk) in blocks.iter().enumerate() {
                local_runner.visit_layer(l, "resid_pre", &x, encoder, uniforms)?;

                let mixer_in = if let Some(n1) = &blk.n1 {
                    let h = if let Some(ph) = prefetched_ln1.take() {
                        ph
                    } else {
                        n1.apply(&self.ops, encoder, uniforms, &x)?
                    };
                    local_runner.visit_layer(l, "ln1.out", &h, encoder, uniforms)?;
                    h
                } else {
                    prefetched_ln1 = None;
                    x.clone()
                };

                let mut attn_out = match &blk.mixer {
                    MixerLayer::SoftmaxAttn(a) => self.run_softmax_attn(
                        l,
                        a,
                        &mixer_in,
                        batch_size,
                        seq_len,
                        pos_offset,
                        total_kv,
                        active_session,
                        &mut local_runner,
                        encoder,
                        uniforms,
                    )?,
                    MixerLayer::GatedDeltaNet(dn) => self.run_deltanet(
                        l,
                        dn,
                        &mixer_in,
                        batch_size,
                        seq_len,
                        active_session,
                        &mut local_runner,
                        encoder,
                        uniforms,
                    )?,
                };
                drop(mixer_in);

                if let Some(post1) = &blk.post1 {
                    local_runner.visit_layer(l, "attn.proj", &attn_out, encoder, uniforms)?;
                    attn_out = post1.apply(&self.ops, encoder, uniforms, &attn_out)?;
                }
                local_runner.visit_layer(l, "attn.out", &attn_out, encoder, uniforms)?;

                let (mlp_base_resid, mlp_in) = if blk.parallel_residual {
                    // GPT-NeoX parallel residual: MLP reads `resid_pre` (`x`) via `n2`
                    let h = if let Some(n2) = &blk.n2 {
                        let ln2 = n2.apply(&self.ops, encoder, uniforms, &x)?;
                        local_runner.visit_layer(l, "ln2.out", &ln2, encoder, uniforms)?;
                        ln2
                    } else {
                        x.clone()
                    };
                    let sum_attn = self.ops.add(encoder, uniforms, &x, &attn_out)?;
                    (sum_attn, h)
                } else if let Some(n2) = &blk.n2 {
                    if !local_runner.has_layer_write(l, "resid_mid")
                        && let Some((rm, ln2)) =
                            n2.try_apply_after_add_oop(&self.ops, encoder, uniforms, &x, &attn_out)?
                    {
                        local_runner.visit_layer(l, "resid_mid", &rm, encoder, uniforms)?;
                        local_runner.visit_layer(l, "ln2.out", &ln2, encoder, uniforms)?;
                        (rm, ln2)
                    } else {
                        let resid_mid = self.ops.add(encoder, uniforms, &x, &attn_out)?;
                        local_runner.visit_layer(l, "resid_mid", &resid_mid, encoder, uniforms)?;
                        let ln2 = n2.apply(&self.ops, encoder, uniforms, &resid_mid)?;
                        local_runner.visit_layer(l, "ln2.out", &ln2, encoder, uniforms)?;
                        (resid_mid, ln2)
                    }
                } else {
                    let resid_mid = self.ops.add(encoder, uniforms, &x, &attn_out)?;
                    local_runner.visit_layer(l, "resid_mid", &resid_mid, encoder, uniforms)?;
                    let h = resid_mid.clone();
                    (resid_mid, h)
                };
                drop(x);
                drop(attn_out);

                let mut mlp_out = self.run_mlp(
                    l,
                    &blk.mlp,
                    &mlp_in,
                    batch_size,
                    seq_len,
                    &mut local_runner,
                    encoder,
                    uniforms,
                )?;
                drop(mlp_in);

                if let Some(post2) = &blk.post2 {
                    local_runner.visit_layer(l, "mlp.proj", &mlp_out, encoder, uniforms)?;
                    mlp_out = post2.apply(&self.ops, encoder, uniforms, &mlp_out)?;
                }
                local_runner.visit_layer(l, "mlp.out", &mlp_out, encoder, uniforms)?;

                let can_fuse_next_n1 = l + 1 < n_blocks
                    && blk.ple.is_none()
                    && blk.layer_scalar.is_none()
                    && !local_runner.has_layer_write(l, "resid_post")
                    && !local_runner.has_layer_write(l + 1, "resid_pre");
                if can_fuse_next_n1
                    && let Some(next_n1) = &self.blocks[l + 1].n1
                    && let Some((rp, next_h)) = next_n1.try_apply_after_add_oop(
                        &self.ops,
                        encoder,
                        uniforms,
                        &mlp_base_resid,
                        &mlp_out,
                    )?
                {
                    x = rp;
                    prefetched_ln1 = Some(next_h);
                } else {
                    x = self.ops.add(encoder, uniforms, &mlp_base_resid, &mlp_out)?;
                }
                drop(mlp_base_resid);
                drop(mlp_out);

                // Optional Gemma 4 Per-Layer Input residual block
                if let (Some(l_ple), Some(all_ple)) = (&blk.ple, &ple_all) {
                    let ple_l = self.ops.slice_last(
                        encoder,
                        uniforms,
                        all_ple,
                        l * l_ple.ple_dim,
                        l_ple.ple_dim,
                    )?;
                    let p_gate = self
                        .ops
                        .linear(encoder, uniforms, &x, &l_ple.gate_proj, None)?;
                    // Gemma 4 uses gelu_pytorch_tanh for per_layer_input_gate
                    let p_act = self.ops.gelu_mul(encoder, uniforms, &p_gate, &ple_l, 1)?;
                    let p_proj =
                        self.ops
                            .linear(encoder, uniforms, &p_act, &l_ple.out_proj, None)?;
                    let p_out = l_ple
                        .post_norm
                        .apply(&self.ops, encoder, uniforms, &p_proj)?;
                    local_runner.visit_layer(l, "ple.out", &p_out, encoder, uniforms)?;
                    x = self.ops.add(encoder, uniforms, &x, &p_out)?;
                }

                if let Some(ls) = blk.layer_scalar {
                    x = self.ops.scale(encoder, uniforms, &x, ls)?;
                }

                local_runner.visit_layer(l, "resid_post", &x, encoder, uniforms)?;
            }

            let logits_hooked = local_runner.has_site("logits");
            let norm_final_hooked = local_runner.has_site("norm_final");
            if let LogitsMode::Positions(ref positions) = *logits_mode {
                for &p in positions {
                    if (p as usize) >= seq_len {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "logits position {p} out of range for seq_len {seq_len}"
                        )));
                    }
                }
            }
            if logits_hooked && matches!(logits_mode, LogitsMode::None) {
                return Err(MelatoninError::InvalidHook(
                    "cannot skip logits (LogitsMode::None) while site 'logits' has an active hook"
                        .to_owned(),
                ));
            }

            let logits = if !logits_hooked {
                match logits_mode {
                    LogitsMode::None => {
                        if norm_final_hooked {
                            let norm_final =
                                self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                            drop(x);
                            local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                        } else {
                            drop(x);
                        }
                        Tensor::unpooled(
                            &self.ops.ctx,
                            "logits-empty",
                            vec![batch_size, 0, self.info.vocab_size],
                            DType::F32,
                        )
                    }
                    LogitsMode::All => {
                        let norm_final = self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                        drop(x);
                        local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                        let mut logits =
                            self.ops
                                .linear(encoder, uniforms, &norm_final, &self.lm_head, None)?;
                        drop(norm_final);
                        if let Some(cap) = self.final_logit_softcapping {
                            logits = self.ops.softcap(encoder, uniforms, &logits, cap)?;
                        }
                        logits
                    }
                    LogitsMode::Last => {
                        let last_pos = [(seq_len - 1) as u32];
                        let h_sel = if norm_final_hooked {
                            let norm_final =
                                self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                            drop(x);
                            local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                            if seq_len == 1 {
                                norm_final
                            } else {
                                self.ops.gather_token_rows(
                                    encoder,
                                    uniforms,
                                    &norm_final,
                                    &last_pos,
                                )?
                            }
                        } else if seq_len == 1 {
                            let normed = self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                            drop(x);
                            normed
                        } else {
                            let x_sel = self
                                .ops
                                .gather_token_rows(encoder, uniforms, &x, &last_pos)?;
                            drop(x);
                            self.norm_final
                                .apply(&self.ops, encoder, uniforms, &x_sel)?
                        };
                        let mut logits =
                            self.ops
                                .linear(encoder, uniforms, &h_sel, &self.lm_head, None)?;
                        drop(h_sel);
                        if let Some(cap) = self.final_logit_softcapping {
                            logits = self.ops.softcap(encoder, uniforms, &logits, cap)?;
                        }
                        logits
                    }
                    LogitsMode::Positions(pos) if pos.is_empty() => {
                        if norm_final_hooked {
                            let norm_final =
                                self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                            drop(x);
                            local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                        } else {
                            drop(x);
                        }
                        Tensor::unpooled(
                            &self.ops.ctx,
                            "logits-empty",
                            vec![batch_size, 0, self.info.vocab_size],
                            DType::F32,
                        )
                    }
                    LogitsMode::Positions(pos) => {
                        let h_sel = if norm_final_hooked {
                            let norm_final =
                                self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                            drop(x);
                            local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                            self.ops
                                .gather_token_rows(encoder, uniforms, &norm_final, pos)?
                        } else {
                            let x_sel = self.ops.gather_token_rows(encoder, uniforms, &x, pos)?;
                            drop(x);
                            self.norm_final
                                .apply(&self.ops, encoder, uniforms, &x_sel)?
                        };
                        let mut logits =
                            self.ops
                                .linear(encoder, uniforms, &h_sel, &self.lm_head, None)?;
                        drop(h_sel);
                        if let Some(cap) = self.final_logit_softcapping {
                            logits = self.ops.softcap(encoder, uniforms, &logits, cap)?;
                        }
                        logits
                    }
                }
            } else {
                let norm_final = self.norm_final.apply(&self.ops, encoder, uniforms, &x)?;
                drop(x);
                local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;

                let mut full_logits =
                    self.ops
                        .linear(encoder, uniforms, &norm_final, &self.lm_head, None)?;
                drop(norm_final);
                if let Some(cap) = self.final_logit_softcapping {
                    full_logits = self.ops.softcap(encoder, uniforms, &full_logits, cap)?;
                }
                local_runner.visit("logits", &full_logits, encoder, uniforms)?;

                match logits_mode {
                    LogitsMode::All => full_logits,
                    LogitsMode::Last => {
                        let last_pos = [(seq_len - 1) as u32];
                        self.ops
                            .gather_token_rows(encoder, uniforms, &full_logits, &last_pos)?
                    }
                    LogitsMode::Positions(pos) => {
                        self.ops
                            .gather_token_rows(encoder, uniforms, &full_logits, pos)?
                    }
                    LogitsMode::None => unreachable!("checked above"),
                }
            };

            if finish_batch {
                local_runner.flush_deferred_reads(encoder, uniforms);
                uniforms.finish_pass_batching(encoder);
            }
            runner.absorb_local(local_runner);
            logits
        };

        active_session.pos = total_kv;
        if phase == Phase::Decode {
            active_session.step += 1;
        }
        runner.deferred_destroy.push(token_tensor);
        if let Some(ephem) = ephemeral_session {
            runner.deferred_destroy.extend(ephem.into_tensors());
        }
        Ok((logits, runner))
    }

    /// Every block of a routed model, and the readout: returns what `norm_final` reads.
    #[allow(clippy::too_many_arguments)]
    fn run_routed_blocks(
        &self,
        routing: &ResidualRouting,
        embed: Tensor,
        batch: usize,
        seq_len: usize,
        pos_offset: usize,
        total_kv: usize,
        session: &Session,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        // The embedding and the closed cells. `cell` is the running one: none where a cell opens.
        let mut bank = vec![embed];
        let mut cell: Option<Tensor> = None;
        for (l, blk) in self.blocks.iter().enumerate() {
            let (Some(n1), Some(n2)) = (&blk.n1, &blk.n2) else {
                return Err(MelatoninError::Config(format!(
                    "routed layer {l} has no input norms"
                )));
            };
            let h = if let Some(router) = &routing.attn[l] {
                let sources: Vec<&Tensor> = bank.iter().chain(&cell).collect();
                let site = |name: &str| format!("blocks.{l}.{name}");
                let (route, read) = (site("route_pre"), site("resid_pre"));
                self.routed_read(
                    router, &sources, n1, &route, &read, runner, encoder, uniforms,
                )?
            } else {
                // A write here is to what this layer reads: the routers still get the embedding.
                let x = if runner.has_layer_write(l, "resid_pre") {
                    self.ops.scale(encoder, uniforms, &bank[0], 1.0)?
                } else {
                    bank[0].clone()
                };
                runner.visit_layer(l, "resid_pre", &x, encoder, uniforms)?;
                n1.apply(&self.ops, encoder, uniforms, &x)?
            };
            runner.visit_layer(l, "ln1.out", &h, encoder, uniforms)?;

            let attn_out = match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => self.run_softmax_attn(
                    l, a, &h, batch, seq_len, pos_offset, total_kv, session, runner, encoder,
                    uniforms,
                )?,
                MixerLayer::GatedDeltaNet(dn) => self.run_deltanet(
                    l, dn, &h, batch, seq_len, session, runner, encoder, uniforms,
                )?,
            };
            drop(h);
            runner.visit_layer(l, "attn.out", &attn_out, encoder, uniforms)?;
            let mid = match cell.take() {
                Some(c) => self.ops.add(encoder, uniforms, &c, &attn_out)?,
                None => attn_out,
            };
            runner.visit_layer(l, "cell_mid", &mid, encoder, uniforms)?;

            let sources: Vec<&Tensor> = bank.iter().chain([&mid]).collect();
            let h = self.routed_read(
                &routing.mlp[l],
                &sources,
                n2,
                &format!("blocks.{l}.route_mid"),
                &format!("blocks.{l}.resid_mid"),
                runner,
                encoder,
                uniforms,
            )?;
            runner.visit_layer(l, "ln2.out", &h, encoder, uniforms)?;
            let mlp_out =
                self.run_mlp(l, &blk.mlp, &h, batch, seq_len, runner, encoder, uniforms)?;
            drop(h);
            runner.visit_layer(l, "mlp.out", &mlp_out, encoder, uniforms)?;
            let after = self.ops.add(encoder, uniforms, &mid, &mlp_out)?;
            runner.visit_layer(l, "resid_post", &after, encoder, uniforms)?;
            if (l + 1).is_multiple_of(routing.cell_layers) || l + 1 == self.blocks.len() {
                bank.push(after);
            } else {
                cell = Some(after);
            }
        }
        let sources: Vec<&Tensor> = bank.iter().collect();
        self.routed_mixture(
            &routing.readout,
            &sources,
            "route_final",
            "resid_final",
            runner,
            encoder,
            uniforms,
        )
    }

    /// A router's mixture of `sources` after `norm`, by way of the weights' and the mixture's sites.
    #[allow(clippy::too_many_arguments)]
    fn routed_read(
        &self,
        router: &Router,
        sources: &[&Tensor],
        norm: &NormLayer,
        route_site: &str,
        read_site: &str,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        if !runner.has_site(route_site) && !runner.has_write(read_site) {
            let (x, normed) = self.ops.route_norm(encoder, uniforms, sources, router)?;
            runner.visit(read_site, &x, encoder, uniforms)?;
            return Ok(normed);
        }
        let x = self.routed_mixture(
            router, sources, route_site, read_site, runner, encoder, uniforms,
        )?;
        norm.apply(&self.ops, encoder, uniforms, &x)
    }

    #[allow(clippy::too_many_arguments)]
    fn routed_mixture(
        &self,
        router: &Router,
        sources: &[&Tensor],
        route_site: &str,
        read_site: &str,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        let (mut x, weights) = self.ops.route_weights(encoder, uniforms, sources, router)?;
        runner.visit(route_site, &weights, encoder, uniforms)?;
        if runner.has_write(route_site) {
            x = self
                .ops
                .route_given(encoder, uniforms, sources, router, &weights)?;
        }
        runner.visit(read_site, &x, encoder, uniforms)?;
        Ok(x)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_softmax_attn(
        &self,
        l: usize,
        a: &SoftmaxAttnWeights,
        x: &Tensor,
        batch: usize,
        seq_len: usize,
        pos_offset: usize,
        total_kv: usize,
        session: &Session,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        let kv = session
            .kv_layer(l)
            .ok_or_else(|| MelatoninError::Config(format!("missing KV cache for layer {l}")))?;

        let no_qkv_hooks = !runner.has_layer_site(l, "attn.q")
            && !runner.has_layer_site(l, "attn.k")
            && !runner.has_layer_site(l, "attn.v")
            && !runner.has_layer_site(l, "attn.q_map")
            && !runner.has_layer_site(l, "attn.k_rot");

        let mut gate_opt: Option<Tensor> = None;

        // Fast fused path for GPT-2 / GPT-NeoX (Fused QKV, no RoPE/QKNorm, unhooked Q/K/V)
        let q_attn = if let QkvProjection::Fused {
            qkv_proj,
            qkv_bias,
            interleaved,
        } = &a.qkv
            && a.rope.is_none()
            && a.q_norm.is_none()
            && a.k_norm.is_none()
            && a.v_norm.is_none()
            && a.kv_shared_source.is_none()
            && no_qkv_hooks
        {
            let qkv = self
                .ops
                .linear(encoder, uniforms, x, qkv_proj, qkv_bias.as_ref())?;
            if let Some(ag) = &a.attn_gate {
                gate_opt = Some(self.ops.linear(encoder, uniforms, x, ag, None)?);
            }
            self.ops.fast_split_qkv_kv(
                encoder,
                uniforms,
                &qkv,
                kv,
                a.n_heads,
                a.head_dim,
                pos_offset,
                *interleaved,
            )?
        } else {
            let (q_raw, k_raw_opt, v_raw_opt) = match &a.qkv {
                QkvProjection::Separate {
                    q_proj,
                    q_bias,
                    k_proj,
                    k_bias,
                    v_proj,
                    v_bias,
                    q_has_gate,
                    k_eq_v,
                } => {
                    if !*k_eq_v
                        && a.kv_shared_source.is_none()
                        && q_bias.is_none()
                        && k_bias.is_none()
                        && v_bias.is_none()
                        && let (Some(kp), Some(vp)) = (k_proj.as_ref(), v_proj.as_ref())
                        && let Some((yq, yk, yv)) = self
                            .ops
                            .try_fast_qkv_m1(encoder, uniforms, x, q_proj, kp, vp)?
                    {
                        let q_4d = if *q_has_gate {
                            let (q, g) = self
                                .ops
                                .split_q_gate(encoder, uniforms, &yq, a.n_heads, a.head_dim)?;
                            gate_opt = Some(g);
                            q
                        } else {
                            yq.reshape(vec![batch, seq_len, a.n_heads, a.head_dim])?
                        };
                        (
                            q_4d,
                            Some(yk.reshape(vec![batch, seq_len, a.n_kv_heads, a.head_dim])?),
                            Some(yv.reshape(vec![batch, seq_len, a.n_kv_heads, a.head_dim])?),
                        )
                    } else {
                        let q_lin =
                            self.ops
                                .linear(encoder, uniforms, x, q_proj, q_bias.as_ref())?;
                        let q_4d = if *q_has_gate {
                            let (q, g) = self
                                .ops
                                .split_q_gate(encoder, uniforms, &q_lin, a.n_heads, a.head_dim)?;
                            gate_opt = Some(g);
                            q
                        } else {
                            q_lin.reshape(vec![batch, seq_len, a.n_heads, a.head_dim])?
                        };

                        if a.kv_shared_source.is_some() {
                            (q_4d, None, None)
                        } else {
                            let kp = k_proj.as_ref().expect("k_proj present on non-shared layer");
                            let k_lin = self
                                .ops
                                .linear(encoder, uniforms, x, kp, k_bias.as_ref())?
                                .reshape(vec![batch, seq_len, a.n_kv_heads, a.head_dim])?;
                            let v_lin = if *k_eq_v {
                                k_lin.clone()
                            } else {
                                let vp = v_proj.as_ref().expect("v_proj present");
                                self.ops
                                    .linear(encoder, uniforms, x, vp, v_bias.as_ref())?
                                    .reshape(vec![batch, seq_len, a.n_kv_heads, a.head_dim])?
                            };
                            (q_4d, Some(k_lin), Some(v_lin))
                        }
                    }
                }
                QkvProjection::Fused {
                    qkv_proj,
                    qkv_bias,
                    interleaved,
                } => {
                    let qkv = self
                        .ops
                        .linear(encoder, uniforms, x, qkv_proj, qkv_bias.as_ref())?;
                    let (q, k, v) = self.ops.split_qkv(
                        encoder,
                        uniforms,
                        &qkv,
                        a.n_heads,
                        a.head_dim,
                        *interleaved,
                    )?;
                    (q, Some(k), Some(v))
                }
            };

            if let Some(ag) = &a.attn_gate {
                gate_opt = Some(self.ops.linear(encoder, uniforms, x, ag, None)?);
            }

            // Check if Q/K/V norms + RoPE + KV-cache scatter can fuse into 1 dispatch.
            type FusedNormCfg<'a> = (
                Option<&'a Tensor>,
                Option<&'a Tensor>,
                bool,
                f32,
                RmsNormMode,
            );
            let fused_norm_cfg = (|| -> Option<FusedNormCfg<'_>> {
                if !no_qkv_hooks
                    || a.qk_silu
                    || a.q_map.is_some()
                    || a.kv_shared_source.is_some()
                    || a.head_dim > 256
                    || !a.head_dim.is_multiple_of(4)
                {
                    return None;
                }
                let mut eps = 1e-6f32;
                let mut mode = RmsNormMode::Standard;
                let mut have_norm = false;
                let qn_w = match &a.q_norm {
                    None => None,
                    Some((
                        NormLayer::Rms {
                            weight: Some(w),
                            eps: e,
                            mode: m,
                        },
                        false,
                    )) => {
                        eps = *e;
                        mode = *m;
                        have_norm = true;
                        Some(w)
                    }
                    _ => return None,
                };
                let kn_w = match &a.k_norm {
                    None => None,
                    Some((
                        NormLayer::Rms {
                            weight: Some(w),
                            eps: e,
                            mode: m,
                        },
                        false,
                    )) => {
                        if have_norm && (*e != eps || *m != mode) {
                            return None;
                        }
                        eps = *e;
                        mode = *m;
                        have_norm = true;
                        Some(w)
                    }
                    _ => return None,
                };
                let has_vn = match &a.v_norm {
                    None => false,
                    Some(NormLayer::Rms {
                        weight: None,
                        eps: e,
                        mode: RmsNormMode::Weightless,
                    }) => {
                        if have_norm && *e != eps {
                            return None;
                        }
                        eps = *e;
                        true
                    }
                    _ => return None,
                };
                Some((qn_w, kn_w, has_vn, eps, mode))
            })();

            if no_qkv_hooks
                && let Some((map, q_input, k_eps)) = a.fused_bilinear()
                && let (Some(kr), Some(vr)) = (k_raw_opt.as_ref(), v_raw_opt.as_ref())
            {
                self.ops
                    .fast_silu_k_kv(encoder, uniforms, kr, vr, k_eps, kv, pos_offset)?;
                self.ops.head_map(encoder, uniforms, &q_raw, map, q_input)?
            } else if let (Some((qn_w, kn_w, has_vn, eps, mode)), Some(kr), Some(vr)) =
                (fused_norm_cfg, k_raw_opt.as_ref(), v_raw_opt.as_ref())
            {
                let (inv_freq, rot_dim, attn_scaling) = match &a.rope {
                    Some(rc) => (Some(&rc.inv_freq), rc.rotary_dim, rc.attn_scaling),
                    None => (None, 0, 1.0),
                };
                self.ops.fast_qk_norm_rope_kv(
                    encoder,
                    uniforms,
                    &q_raw,
                    kr,
                    vr,
                    qn_w,
                    kn_w,
                    has_vn,
                    eps,
                    mode,
                    inv_freq,
                    rot_dim,
                    attn_scaling,
                    kv,
                    pos_offset,
                )?;
                if a.rope.is_some() {
                    runner.visit_layer(l, "attn.q_rot", &q_raw, encoder, uniforms)?;
                }
                q_raw
            } else {
                // Apply Q/K/V norms
                let q_raw = if a.qk_silu {
                    self.ops.unary_act(encoder, uniforms, &q_raw, 0)?
                } else {
                    q_raw
                };
                let q = if let Some((qn, full_width)) = &a.q_norm {
                    if *full_width {
                        let flat = q_raw.reshape(vec![batch, seq_len, a.n_heads * a.head_dim])?;
                        qn.apply(&self.ops, encoder, uniforms, &flat)?
                            .reshape(vec![batch, seq_len, a.n_heads, a.head_dim])?
                    } else {
                        qn.apply(&self.ops, encoder, uniforms, &q_raw)?
                    }
                } else {
                    q_raw
                };
                runner.visit_layer(l, "attn.q", &q, encoder, uniforms)?;
                let q = if let Some(map) = &a.q_map {
                    let mapped =
                        self.ops
                            .head_map(encoder, uniforms, &q, map, HeadMapInput::Ready)?;
                    runner.visit_layer(l, "attn.q_map", &mapped, encoder, uniforms)?;
                    mapped
                } else {
                    q
                };

                let k_opt = if let Some(kr) = k_raw_opt {
                    let kr = if a.qk_silu {
                        self.ops.unary_act(encoder, uniforms, &kr, 0)?
                    } else {
                        kr
                    };
                    let k = if let Some((kn, full_width)) = &a.k_norm {
                        if *full_width {
                            let flat =
                                kr.reshape(vec![batch, seq_len, a.n_kv_heads * a.head_dim])?;
                            kn.apply(&self.ops, encoder, uniforms, &flat)?
                                .reshape(vec![batch, seq_len, a.n_kv_heads, a.head_dim])?
                        } else {
                            kn.apply(&self.ops, encoder, uniforms, &kr)?
                        }
                    } else {
                        kr
                    };
                    runner.visit_layer(l, "attn.k", &k, encoder, uniforms)?;
                    Some(k)
                } else {
                    None
                };

                let v_opt = if let Some(vr) = v_raw_opt {
                    let v = if let Some(vn) = &a.v_norm {
                        vn.apply(&self.ops, encoder, uniforms, &vr)?
                    } else {
                        vr
                    };
                    runner.visit_layer(l, "attn.v", &v, encoder, uniforms)?;
                    Some(v)
                } else {
                    None
                };

                let (q_attn, k_attn_opt) = if let Some(rc) = &a.rope {
                    let q_rot = self.ops.rope(
                        encoder,
                        uniforms,
                        &q,
                        &rc.inv_freq,
                        rc.rotary_dim,
                        pos_offset,
                        rc.attn_scaling,
                    )?;
                    runner.visit_layer(l, "attn.q_rot", &q_rot, encoder, uniforms)?;
                    let k_rot_opt = if let Some(k) = &k_opt {
                        let kr = self.ops.rope(
                            encoder,
                            uniforms,
                            k,
                            &rc.inv_freq,
                            rc.rotary_dim,
                            pos_offset,
                            rc.attn_scaling,
                        )?;
                        runner.visit_layer(l, "attn.k_rot", &kr, encoder, uniforms)?;
                        Some(kr)
                    } else {
                        None
                    };
                    (q_rot, k_rot_opt)
                } else {
                    (q, k_opt)
                };

                if a.kv_shared_source.is_none() {
                    let k_to_cache = k_attn_opt.as_ref().expect("k present");
                    let v_to_cache = v_opt.as_ref().expect("v present");
                    self.ops.kv_cache_update(
                        encoder, uniforms, k_to_cache, v_to_cache, kv, pos_offset,
                    )?;
                }
                q_attn
            }
        };

        let mut z = if !runner.has_layer_site(l, "attn.pattern") {
            let fuse_gate = gate_opt.is_some() && !runner.has_layer_site(l, "attn.z_pre_gate");
            if fuse_gate && let Some(ref gate) = gate_opt {
                runner.visit_layer(l, "attn.gate", gate, encoder, uniforms)?;
            }
            let pass_gate = if fuse_gate { gate_opt.as_ref() } else { None };
            if let Some(zf) = self.ops.try_flash_attn(
                encoder, uniforms, &q_attn, kv, total_kv, pos_offset, a.scale, a.softcap, pass_gate,
            )? {
                if fuse_gate {
                    gate_opt = None;
                }
                zf
            } else {
                let pattern = self.ops.attn_scores_softmax(
                    encoder, uniforms, &q_attn, kv, total_kv, pos_offset, a.scale, a.softcap,
                )?;
                runner.visit_layer(l, "attn.pattern", &pattern, encoder, uniforms)?;
                let z0 = self
                    .ops
                    .attn_weighted_v(encoder, uniforms, &pattern, kv)?
                    .reshape(vec![batch, seq_len, a.n_heads * a.head_dim])?;
                if fuse_gate && let Some(gate) = gate_opt.take() {
                    self.ops.sigmoid_mul(encoder, uniforms, &z0, &gate)?
                } else {
                    z0
                }
            }
        } else {
            let pattern = self.ops.attn_scores_softmax(
                encoder, uniforms, &q_attn, kv, total_kv, pos_offset, a.scale, a.softcap,
            )?;
            runner.visit_layer(l, "attn.pattern", &pattern, encoder, uniforms)?;
            self.ops
                .attn_weighted_v(encoder, uniforms, &pattern, kv)?
                .reshape(vec![batch, seq_len, a.n_heads * a.head_dim])?
        };

        if let Some(gate) = gate_opt {
            runner.visit_layer(l, "attn.gate", &gate, encoder, uniforms)?;
            runner.visit_layer(l, "attn.z_pre_gate", &z, encoder, uniforms)?;
            z = self.ops.sigmoid_mul(encoder, uniforms, &z, &gate)?;
        }

        runner.visit_layer(l, "attn.z", &z, encoder, uniforms)?;
        self.ops
            .linear(encoder, uniforms, &z, &a.o_proj, a.o_bias.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_deltanet(
        &self,
        l: usize,
        dn: &DeltaNetWeights,
        x: &Tensor,
        batch: usize,
        seq_len: usize,
        session: &Session,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        let key_dim = dn.n_k_heads * dn.d_k;
        let val_dim = dn.n_v_heads * dn.d_v;

        let (mixed_qkv, mut prefetched_gate) = match &dn.qkv {
            DeltaNetQkv::Fused(w) => {
                if let Some((qkv, z)) =
                    self.ops
                        .try_fast_dn_qkvz_m1(encoder, uniforms, x, w, &dn.in_proj_z)?
                {
                    (qkv, Some(z))
                } else {
                    (self.ops.linear(encoder, uniforms, x, w, None)?, None)
                }
            }
            DeltaNetQkv::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let q0 = self.ops.linear(encoder, uniforms, x, q_proj, None)?;
                let k0 = self.ops.linear(encoder, uniforms, x, k_proj, None)?;
                let v0 = self.ops.linear(encoder, uniforms, x, v_proj, None)?;
                (self.ops.concat_3(encoder, uniforms, &q0, &k0, &v0)?, None)
            }
        };

        let rc = session.recurrent_layer(l).ok_or_else(|| {
            MelatoninError::Config(format!("missing DeltaNet cache for layer {l}"))
        })?;

        let (q_4d, k_4d, v) = if !runner.has_layer_site(l, "attn.conv_out") {
            self.ops.fast_conv1d_silu_split(
                encoder,
                uniforms,
                &mixed_qkv,
                &dn.conv_weight,
                rc,
                dn.n_k_heads,
                dn.d_k,
                dn.n_v_heads,
                dn.d_v,
            )?
        } else {
            let conv_out =
                self.ops
                    .causal_conv1d(encoder, uniforms, &mixed_qkv, &dn.conv_weight, rc)?;
            runner.visit_layer(l, "attn.conv_out", &conv_out, encoder, uniforms)?;

            let act = self.ops.unary_act(encoder, uniforms, &conv_out, 0)?; // SiLU
            let (q_raw, k_raw, v_raw) = self
                .ops
                .split_3(encoder, uniforms, &act, key_dim, key_dim, val_dim)?;
            (
                q_raw.reshape(vec![batch, seq_len, dn.n_k_heads, dn.d_k])?,
                k_raw.reshape(vec![batch, seq_len, dn.n_k_heads, dn.d_k])?,
                v_raw.reshape(vec![batch, seq_len, dn.n_v_heads, dn.d_v])?,
            )
        };

        let (beta, decay) = if let Some(bd) = self.ops.try_fast_deltanet_ab(
            encoder,
            uniforms,
            x,
            &dn.in_proj_a,
            &dn.in_proj_b,
            &dn.a_log,
            &dn.dt_bias,
            dn.beta_scale,
        )? {
            bd
        } else {
            let a_raw = self.ops.linear(encoder, uniforms, x, &dn.in_proj_a, None)?;
            let b_raw = self.ops.linear(encoder, uniforms, x, &dn.in_proj_b, None)?;
            self.ops.deltanet_beta_decay(
                encoder,
                uniforms,
                &a_raw,
                &b_raw,
                &dn.a_log,
                &dn.dt_bias,
                dn.beta_scale,
            )?
        };
        runner.visit_layer(l, "attn.beta", &beta, encoder, uniforms)?;
        runner.visit_layer(l, "attn.decay", &decay, encoder, uniforms)?;

        let gate = if let Some(g) = prefetched_gate.take() {
            g
        } else {
            self.ops.linear(encoder, uniforms, x, &dn.in_proj_z, None)?
        };
        runner.visit_layer(l, "attn.gate", &gate, encoder, uniforms)?;

        let qk_site = format!("blocks.{l}.attn.query_key");
        let qr_site = format!("blocks.{l}.attn.query_read");
        let q_scale = (dn.d_k as f32).powf(-0.5);
        let can_fuse_l2_rule = dn.d_k == 128
            && self.ops.ctx.can_use_subgroup_32_exact()
            && !runner.has_layer_site(l, "attn.q")
            && !runner.has_layer_site(l, "attn.q_map")
            && !runner.has_layer_site(l, "attn.k")
            && !runner.has_site(&qk_site)
            && !runner.has_site(&qr_site);

        let (o, query_read_opt) = if can_fuse_l2_rule {
            runner.visit_layer(l, "attn.v", &v, encoder, uniforms)?;
            let q = match &dn.q_map {
                Some(map) => {
                    let input = HeadMapInput::L2 {
                        eps: 1e-6,
                        scale: q_scale,
                    };
                    self.ops.head_map(encoder, uniforms, &q_4d, map, input)?
                }
                None => q_4d,
            };
            let o = self.ops.deltanet_rule_dk128_fused_l2(
                encoder,
                uniforms,
                &q,
                dn.q_map.is_some(),
                &k_4d,
                &v,
                &beta,
                &decay,
                rc,
            )?;
            (o, None)
        } else {
            let mut q = self.ops.l2_norm(encoder, uniforms, &q_4d, 1e-6, q_scale)?;
            let k = self.ops.l2_norm(encoder, uniforms, &k_4d, 1e-6, 1.0)?;
            runner.visit_layer(l, "attn.q", &q, encoder, uniforms)?;
            if let Some(map) = &dn.q_map {
                q = self
                    .ops
                    .head_map(encoder, uniforms, &q, map, HeadMapInput::Ready)?;
                runner.visit_layer(l, "attn.q_map", &q, encoder, uniforms)?;
            }
            runner.visit_layer(l, "attn.k", &k, encoder, uniforms)?;
            runner.visit_layer(l, "attn.v", &v, encoder, uniforms)?;

            // Query neuron key side: beta_bar * k_hat (only compute when hooked; writeback if written)
            if runner.has_site(&qk_site) {
                let query_key = self.ops.alloc_tensor(
                    "dn-query-key",
                    vec![batch, seq_len, key_dim],
                    DType::F32,
                );
                self.ops
                    .deltanet_query_key(encoder, uniforms, &beta, &k, &query_key, false)?;
                runner.visit(&qk_site, &query_key, encoder, uniforms)?;
                if runner.has_write(&qk_site) {
                    self.ops
                        .deltanet_query_key(encoder, uniforms, &beta, &k, &query_key, true)?;
                }
            }

            let qr_params = if runner.has_site(&qr_site) {
                Some((&gate, &dn.o_norm_weight, dn.o_norm_eps))
            } else {
                None
            };

            self.ops
                .deltanet_rule(encoder, uniforms, &q, &k, &v, &beta, &decay, rc, qr_params)?
        };
        runner.visit_layer(l, "attn.o", &o, encoder, uniforms)?;
        if let Some(qr) = query_read_opt {
            runner.visit(&qr_site, &qr, encoder, uniforms)?;
        }

        let gate_4d = gate.reshape(vec![batch, seq_len, dn.n_v_heads, dn.d_v])?;
        let z = self
            .ops
            .rms_norm_gated(
                encoder,
                uniforms,
                &o,
                &gate_4d,
                dn.gate_act,
                &dn.o_norm_weight,
                dn.o_norm_eps,
            )?
            .reshape(vec![batch, seq_len, val_dim])?;
        runner.visit_layer(l, "attn.z", &z, encoder, uniforms)?;

        self.ops.linear(encoder, uniforms, &z, &dn.out_proj, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mlp(
        &self,
        l: usize,
        mlp: &MlpLayer,
        x: &Tensor,
        batch: usize,
        seq_len: usize,
        runner: &mut HookRunner<'_>,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        match mlp {
            MlpLayer::DenseGated {
                gate_proj,
                up_proj,
                down_proj,
                act,
                ..
            } => {
                let act_mode = match act {
                    GatedAct::Silu => 0u32,
                    GatedAct::GeluTanh => 1u32,
                };
                let h = if !runner.has_layer_site(l, "mlp.gate")
                    && !runner.has_layer_site(l, "mlp.up")
                    && let Some(fused) = self.ops.try_fast_gate_up_act_m1(
                        encoder, uniforms, x, gate_proj, up_proj, act_mode,
                    )? {
                    fused
                } else {
                    let gate = self.ops.linear(encoder, uniforms, x, gate_proj, None)?;
                    runner.visit_layer(l, "mlp.gate", &gate, encoder, uniforms)?;
                    let up = self.ops.linear(encoder, uniforms, x, up_proj, None)?;
                    runner.visit_layer(l, "mlp.up", &up, encoder, uniforms)?;
                    match act {
                        GatedAct::Silu => self.ops.silu_mul(encoder, uniforms, &gate, &up)?,
                        GatedAct::GeluTanh => {
                            self.ops.gelu_mul(encoder, uniforms, &gate, &up, 1)?
                        }
                    }
                };
                runner.visit_layer(l, "mlp.act", &h, encoder, uniforms)?;
                self.ops.linear(encoder, uniforms, &h, down_proj, None)
            }
            MlpLayer::DenseUngated {
                fc_proj,
                fc_bias,
                out_proj,
                out_bias,
                act,
                ..
            } => {
                let (unary_mode, gemv_epilogue) = match act {
                    UngatedAct::GeluErf => (1u32, 2u32),
                    UngatedAct::GeluTanh => (2u32, 3u32),
                };
                let h = if !runner.has_layer_site(l, "mlp.pre")
                    && let Some(fused) = self.ops.try_linear_gemv_act_m1(
                        encoder,
                        uniforms,
                        x,
                        fc_proj,
                        fc_bias.as_ref(),
                        gemv_epilogue,
                    )? {
                    fused
                } else {
                    let pre = self
                        .ops
                        .linear(encoder, uniforms, x, fc_proj, fc_bias.as_ref())?;
                    runner.visit_layer(l, "mlp.pre", &pre, encoder, uniforms)?;
                    self.ops.unary_act(encoder, uniforms, &pre, unary_mode)?
                };
                runner.visit_layer(l, "mlp.act", &h, encoder, uniforms)?;
                self.ops
                    .linear(encoder, uniforms, &h, out_proj, out_bias.as_ref())
            }
            MlpLayer::SparseMoe(moe) => {
                let router_logits =
                    self.ops
                        .linear(encoder, uniforms, x, &moe.router_weight, None)?;
                runner.visit_layer(l, "mlp.router_logits", &router_logits, encoder, uniforms)?;
                let (router_weights, router_indices) = self.ops.moe_router_topk(
                    encoder,
                    uniforms,
                    &router_logits,
                    moe.top_k,
                    moe.norm_topk,
                    None,
                )?;
                runner.visit_layer(l, "mlp.router_weights", &router_weights, encoder, uniforms)?;
                runner.visit_layer(l, "mlp.router_indices", &router_indices, encoder, uniforms)?;

                let active_act = self.ops.moe_expert_act(
                    encoder,
                    uniforms,
                    x,
                    &moe.gate_up_proj,
                    &router_indices,
                    &router_weights,
                    moe.inter_dim,
                    moe.act_mode,
                )?;

                let shared_act_opt = if let Some(sh) = &moe.shared_expert {
                    let sg = self.ops.linear(encoder, uniforms, x, &sh.gate_proj, None)?;
                    let su = self.ops.linear(encoder, uniforms, x, &sh.up_proj, None)?;
                    let mut sa = self.ops.silu_mul(encoder, uniforms, &sg, &su)?;
                    if let Some(sh_gate) = &sh.gate {
                        let gl = self.ops.linear(encoder, uniforms, x, sh_gate, None)?;
                        sa = self.ops.sigmoid_mul(encoder, uniforms, &sa, &gl)?;
                    }
                    runner.visit_layer(l, "mlp.shared.act", &sa, encoder, uniforms)?;
                    Some(sa)
                } else {
                    None
                };

                // Expose logical MoE neuron space [B, T, E*I + I_sh] when hooked.
                // When only read/cache actions are active on a strict subset of positions
                // (e.g. `Last` in prefill), materialize only those selected positions.
                let act_site = format!("blocks.{l}.mlp.act");
                if runner.has_site(&act_site) {
                    if let Some(sel_pos) = runner.read_only_positions(&act_site) {
                        let compact_act = self.ops.moe_dense_act_scatter_positions(
                            encoder,
                            uniforms,
                            &active_act,
                            shared_act_opt.as_ref(),
                            &router_indices,
                            moe.num_experts,
                            &sel_pos,
                        )?;
                        runner.visit_remapped_positions(
                            &act_site,
                            &compact_act,
                            &sel_pos,
                            encoder,
                            uniforms,
                        )?;
                    } else {
                        let shared_dim =
                            moe.shared_expert.as_ref().map(|s| s.inter_dim).unwrap_or(0);
                        let dense_width = moe.num_experts * moe.inter_dim + shared_dim;
                        let dense_act = self.ops.alloc_tensor(
                            "moe-dense-act",
                            vec![batch, seq_len, dense_width],
                            DType::F32,
                        );
                        self.ops.moe_dense_act_sync(
                            encoder,
                            uniforms,
                            &dense_act,
                            &active_act,
                            shared_act_opt.as_ref(),
                            &router_indices,
                            moe.num_experts,
                            false,
                        )?;
                        runner.visit(&act_site, &dense_act, encoder, uniforms)?;
                        if runner.has_write(&act_site) {
                            self.ops.moe_dense_act_sync(
                                encoder,
                                uniforms,
                                &dense_act,
                                &active_act,
                                shared_act_opt.as_ref(),
                                &router_indices,
                                moe.num_experts,
                                true,
                            )?;
                        }
                    }
                }

                let expert_out = self.ops.moe_expert_down(
                    encoder,
                    uniforms,
                    &active_act,
                    &moe.down_proj,
                    &router_indices,
                    self.info.hidden_size,
                )?;
                runner.visit_layer(l, "mlp.expert_out", &expert_out, encoder, uniforms)?;

                let norm_site = format!("blocks.{l}.mlp.expert_norm");
                if runner.has_site(&norm_site) {
                    let expert_norm = self.ops.moe_expert_norm(
                        encoder,
                        uniforms,
                        &expert_out,
                        &router_indices,
                        moe.num_experts,
                    )?;
                    let old_norm = if runner.has_write(&norm_site) {
                        let copy = self.ops.alloc_tensor(
                            "moe-old-norm",
                            expert_norm.shape().to_vec(),
                            DType::F32,
                        );
                        uniforms.flush_compute_pass(encoder);
                        encoder.copy_buffer_to_buffer(
                            expert_norm.buffer(),
                            0,
                            copy.buffer(),
                            0,
                            expert_norm.byte_size(),
                        );
                        Some(copy)
                    } else {
                        None
                    };
                    runner.visit(&norm_site, &expert_norm, encoder, uniforms)?;
                    if let Some(old) = old_norm {
                        self.ops.moe_expert_rescale(
                            encoder,
                            uniforms,
                            &expert_out,
                            &router_indices,
                            &old,
                            &expert_norm,
                            moe.num_experts,
                        )?;
                    }
                }

                let shared_out = if let (Some(sh), Some(sa)) = (&moe.shared_expert, &shared_act_opt)
                {
                    Some(
                        self.ops
                            .linear(encoder, uniforms, sa, &sh.down_proj, None)?,
                    )
                } else {
                    None
                };

                self.ops
                    .moe_combine(encoder, uniforms, &expert_out, shared_out.as_ref())
            }
        }
    }

    pub async fn forward_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
    ) -> Result<ForwardOutput> {
        self.forward_with_logits_async(input_ids, batch_size, session, hooks, &LogitsMode::All)
            .await
    }

    pub async fn forward_with_logits_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
        logits_mode: &LogitsMode,
    ) -> Result<ForwardOutput> {
        let mut uniforms = self.ops.new_uniform_arena();
        let mut encoder =
            self.ops
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decoder-forward"),
                });

        let (logits, runner) = self.encode_forward(
            input_ids,
            batch_size,
            session,
            hooks,
            None,
            logits_mode,
            0,
            &mut encoder,
            &mut uniforms,
            true,
        )?;

        uniforms.upload();
        self.ops.ctx.queue.submit([encoder.finish()]);

        let (reads, gpu_cache) = runner.finish_reads_async().await?;
        Ok(ForwardOutput {
            logits,
            reads,
            gpu_cache,
        })
    }

    fn estimate_host_staging_hint(
        &self,
        input_ids_len: usize,
        batch_size: usize,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> u64 {
        let logits_rows = if !read_logits || batch_size == 0 {
            0
        } else {
            let seq_len = input_ids_len / batch_size;
            match logits_mode {
                LogitsMode::None => 0,
                LogitsMode::Last => batch_size,
                LogitsMode::All => batch_size * seq_len,
                LogitsMode::Positions(p) => batch_size * p.len(),
            }
        };
        let logits_bytes = (logits_rows * self.info.vocab_size * std::mem::size_of::<f32>()) as u64;
        (logits_bytes + 256 * 1024).min(16 * 1024 * 1024)
    }

    pub async fn forward_to_host_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<HostForwardOutput> {
        let hint =
            self.estimate_host_staging_hint(input_ids.len(), batch_size, logits_mode, read_logits);
        let mut uniforms = self.ops.new_uniform_arena();
        let mut encoder =
            self.ops
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decoder-forward-host"),
                });

        let (logits, mut runner) = self.encode_forward(
            input_ids,
            batch_size,
            session,
            hooks,
            None,
            logits_mode,
            hint,
            &mut encoder,
            &mut uniforms,
            true,
        )?;
        let logits_shape = logits.shape().to_vec();
        let logits_slice = if read_logits && logits.numel() > 0 {
            Some(runner.stage_tensor_copy(&logits, &mut encoder))
        } else {
            None
        };
        drop(logits);

        uniforms.upload();
        self.ops.ctx.queue.submit([encoder.finish()]);

        let (logits_vec, reads, gpu_cache) =
            runner.finish_reads_with_logits_async(logits_slice).await?;
        Ok(HostForwardOutput {
            logits: logits_vec,
            logits_shape,
            reads,
            gpu_cache,
        })
    }

    pub async fn forward_prepared_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
    ) -> Result<(ForwardOutput, usize)> {
        self.forward_prepared_with_logits_async(
            input_ids,
            batch_size,
            session,
            prepared,
            &LogitsMode::All,
        )
        .await
    }

    pub async fn forward_prepared_with_logits_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
        logits_mode: &LogitsMode,
    ) -> Result<(ForwardOutput, usize)> {
        let mut uniforms = self.ops.new_uniform_arena();
        let mut encoder =
            self.ops
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decoder-forward-prepared"),
                });

        let (logits, runner) = self.encode_forward(
            input_ids,
            batch_size,
            session,
            prepared.program(),
            Some(prepared),
            logits_mode,
            0,
            &mut encoder,
            &mut uniforms,
            true,
        )?;
        let uploads = runner.payload_uploads;

        uniforms.upload();
        self.ops.ctx.queue.submit([encoder.finish()]);

        let (reads, gpu_cache) = runner.finish_reads_async().await?;
        Ok((
            ForwardOutput {
                logits,
                reads,
                gpu_cache,
            },
            uploads,
        ))
    }

    pub async fn forward_prepared_to_host_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<(HostForwardOutput, usize)> {
        let hint =
            self.estimate_host_staging_hint(input_ids.len(), batch_size, logits_mode, read_logits);
        let mut uniforms = self.ops.new_uniform_arena();
        let mut encoder =
            self.ops
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("decoder-forward-prepared-host"),
                });

        let (logits, mut runner) = self.encode_forward(
            input_ids,
            batch_size,
            session,
            prepared.program(),
            Some(prepared),
            logits_mode,
            hint,
            &mut encoder,
            &mut uniforms,
            true,
        )?;
        let uploads = runner.payload_uploads;
        let logits_shape = logits.shape().to_vec();
        let logits_slice = if read_logits && logits.numel() > 0 {
            Some(runner.stage_tensor_copy(&logits, &mut encoder))
        } else {
            None
        };
        drop(logits);

        uniforms.upload();
        self.ops.ctx.queue.submit([encoder.finish()]);

        let (logits_vec, reads, gpu_cache) =
            runner.finish_reads_with_logits_async(logits_slice).await?;
        Ok((
            HostForwardOutput {
                logits: logits_vec,
                logits_shape,
                reads,
                gpu_cache,
            },
            uploads,
        ))
    }

    pub async fn generate_greedy_async(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        hooks: &HookProgram,
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Err(MelatoninError::ShapeMismatch(
                "prompt_ids cannot be empty".into(),
            ));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        let max_seq = prompt_ids.len() + max_new_tokens;
        let mut uniforms = self.ops.new_uniform_arena();
        let mut generated = Vec::with_capacity(max_new_tokens);

        let mut prepared = PreparedHookProgram::prepare(&self.ops, hooks)?;
        let mut session = self.new_session(1, max_seq);
        let mut next_input: Vec<u32> = prompt_ids.to_vec();
        // The session and hook buffers are destroyed whether or not a step fails: in the
        // browser, dropping them would hold their memory until garbage collection.
        let result: Result<()> = async {
            for _ in 0..max_new_tokens {
                uniforms.reset();
                let mut encoder =
                    self.ops
                        .ctx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("decoder-greedy-step"),
                        });
                let (logits, mut runner) = self.encode_forward(
                    &next_input,
                    1,
                    Some(&mut session),
                    prepared.program(),
                    Some(&prepared),
                    &LogitsMode::Last,
                    0,
                    &mut encoder,
                    &mut uniforms,
                    false,
                )?;
                let argmax_t = self.ops.argmax_last(&mut encoder, &mut uniforms, &logits)?;
                runner.flush_deferred_reads(&mut encoder, &mut uniforms);
                uniforms.finish_pass_batching(&mut encoder);
                let sl_argmax = runner
                    .staging
                    .stage_copy(&mut encoder, argmax_t.buffer(), 0, 4);
                runner.deferred_destroy.push(argmax_t);

                uniforms.upload();
                self.ops.ctx.queue.submit([encoder.finish()]);

                let (next_tok, _, _) = runner
                    .finish_reads_with_extra_async(move |chunks| {
                        bytemuck::cast_slice::<u8, u32>(crate::tensor::StagingArena::slice_bytes(
                            chunks, sl_argmax,
                        ))[0]
                    })
                    .await?;
                generated.push(next_tok);
                next_input.clear();
                next_input.push(next_tok);
            }
            Ok(())
        }
        .await;
        session.destroy_buffers();
        prepared.destroy_buffers();
        result?;
        Ok(generated)
    }
}

/// Automatically build the complete `SiteDescriptor` catalog for any `DecoderModel`.
pub fn build_decoder_sites(
    info: &ModelInfo,
    has_embed_norm: bool,
    blocks: &[DecoderBlock],
    routing: Option<&ResidualRouting>,
) -> Vec<SiteDescriptor> {
    let mut sites = Vec::new();
    let d = info.hidden_size;

    if has_embed_norm {
        sites.push(SiteDescriptor::new(
            "embed.raw",
            None,
            SiteKind::Embed,
            vec![d],
            None,
            "Scaled token embeddings before embed_norm",
        ));
    }
    sites.push(SiteDescriptor::new(
        "embed",
        None,
        SiteKind::Embed,
        vec![d],
        None,
        if routing.is_some() {
            "Embedding: what block 0 reads and every router's first source"
        } else {
            "Residual stream entering block 0"
        },
    ));

    for (l, blk) in blocks.iter().enumerate() {
        if let Some(router) = routing.and_then(|r| r.attn[l].as_ref()) {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.route_pre"),
                Some(l),
                SiteKind::ResidualRoute,
                vec![router.n_sources],
                Some(1),
                "Share of each source in what the mixer reads (embedding, closed cells, running cell)",
            ));
        }
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.resid_pre"),
            Some(l),
            SiteKind::Residual,
            vec![d],
            None,
            if routing.is_some() {
                "What the mixer reads: the router's mixture of the sources"
            } else {
                "Residual stream entering block"
            },
        ));
        if blk.n1.is_some() {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.ln1.out"),
                Some(l),
                SiteKind::Norm,
                vec![d],
                None,
                "Mixer input norm output",
            ));
        }
        match &blk.mixer {
            MixerLayer::SoftmaxAttn(a) => {
                let is_gated = a.attn_gate.is_some()
                    || matches!(
                        a.qkv,
                        QkvProjection::Separate {
                            q_has_gate: true,
                            ..
                        }
                    );
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.q"),
                    Some(l),
                    SiteKind::AttentionQ,
                    vec![a.n_heads, a.head_dim],
                    Some(if a.qk_silu { 1 } else { a.head_dim }),
                    if a.qk_silu {
                        "Queries after SiLU and q_norm (channels = query neurons)"
                    } else {
                        "Queries after q_norm (if any), pre-RoPE"
                    },
                ));
                if a.q_map.is_some() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.q_map"),
                        Some(l),
                        SiteKind::AttentionQMap,
                        vec![a.n_heads, a.head_dim],
                        Some(a.head_dim),
                        "Queries after the bilinear map, as they meet the keys",
                    ));
                }
                if a.kv_shared_source.is_none() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.k"),
                        Some(l),
                        SiteKind::AttentionK,
                        vec![a.n_kv_heads, a.head_dim],
                        Some(if a.qk_silu { 1 } else { a.head_dim }),
                        if a.qk_silu {
                            "Keys after SiLU and k_norm (channels = key neurons)"
                        } else {
                            "Keys after k_norm (if any), pre-RoPE"
                        },
                    ));
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.v"),
                        Some(l),
                        SiteKind::AttentionV,
                        vec![a.n_kv_heads, a.head_dim],
                        Some(a.head_dim),
                        "Values after v_norm (if any)",
                    ));
                }
                if a.rope.is_some() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.q_rot"),
                        Some(l),
                        SiteKind::AttentionQRot,
                        vec![a.n_heads, a.head_dim],
                        Some(a.head_dim),
                        "Queries after RoPE",
                    ));
                    if a.kv_shared_source.is_none() {
                        sites.push(SiteDescriptor::new(
                            format!("blocks.{l}.attn.k_rot"),
                            Some(l),
                            SiteKind::AttentionKRot,
                            vec![a.n_kv_heads, a.head_dim],
                            Some(a.head_dim),
                            "Keys after RoPE",
                        ));
                    }
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.pattern"),
                    Some(l),
                    SiteKind::AttentionPattern,
                    vec![],
                    None,
                    "Post-softmax attention weights [B, n_heads, T_q, T_total]",
                ));
                if is_gated {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.gate"),
                        Some(l),
                        SiteKind::AttentionGate,
                        vec![a.n_heads * a.head_dim],
                        Some(1),
                        "Elementwise attention output gate pre-sigmoid",
                    ));
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.z_pre_gate"),
                        Some(l),
                        SiteKind::AttentionZ,
                        vec![a.n_heads * a.head_dim],
                        Some(a.head_dim),
                        "Head outputs before elementwise gate",
                    ));
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.z"),
                    Some(l),
                    SiteKind::AttentionZ,
                    vec![a.n_heads * a.head_dim],
                    Some(if is_gated { 1 } else { a.head_dim }),
                    "Output projection input (heads = slices of head_dim; gated channels = attention neurons)",
                ));
            }
            MixerLayer::GatedDeltaNet(dn) => {
                let kd = dn.n_k_heads * dn.d_k;
                let vd = dn.n_v_heads * dn.d_v;
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.conv_out"),
                    Some(l),
                    SiteKind::DeltaNetConv,
                    vec![2 * kd + vd],
                    None,
                    "Causal conv1d output pre-SiLU",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.q"),
                    Some(l),
                    SiteKind::AttentionQ,
                    vec![dn.n_k_heads, dn.d_k],
                    Some(1),
                    "L2-normalized scaled DeltaNet queries (query-neuron query channel)",
                ));
                if dn.q_map.is_some() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.q_map"),
                        Some(l),
                        SiteKind::AttentionQMap,
                        vec![dn.n_k_heads, dn.d_k],
                        Some(dn.d_k),
                        "Queries after the bilinear map, as they read the state",
                    ));
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.k"),
                    Some(l),
                    SiteKind::AttentionK,
                    vec![dn.n_k_heads, dn.d_k],
                    Some(1),
                    "L2-normalized DeltaNet keys (query-neuron key channel)",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.v"),
                    Some(l),
                    SiteKind::AttentionV,
                    vec![dn.n_v_heads, dn.d_v],
                    Some(dn.d_v),
                    "Post-conv SiLU DeltaNet values",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.beta"),
                    Some(l),
                    SiteKind::DeltaNetBeta,
                    vec![dn.n_v_heads],
                    Some(1),
                    "DeltaNet write strength beta",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.decay"),
                    Some(l),
                    SiteKind::DeltaNetDecay,
                    vec![dn.n_v_heads],
                    Some(1),
                    "DeltaNet log decay g",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.gate"),
                    Some(l),
                    SiteKind::AttentionGate,
                    vec![vd],
                    Some(1),
                    match dn.gate_act {
                        GateAct::Silu => "DeltaNet output gate pre-SiLU",
                        GateAct::Sigmoid => "DeltaNet output gate pre-sigmoid",
                    },
                ));
                // (Behind a bilinear map no query channel has a key channel of its own.)
                if dn.q_map.is_none() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.query_key"),
                        Some(l),
                        SiteKind::DeltaNetQueryKey,
                        vec![kd],
                        Some(1),
                        "Query neuron key side (beta_bar * k_hat); writes propagate back to k_hat",
                    ));
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.o"),
                    Some(l),
                    SiteKind::DeltaNetO,
                    vec![dn.n_v_heads, dn.d_v],
                    Some(dn.d_v),
                    "Raw DeltaNet readout before RMSNormGated",
                ));
                if dn.q_map.is_none() {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.attn.query_read"),
                        Some(l),
                        SiteKind::DeltaNetQueryRead,
                        vec![kd],
                        Some(1),
                        "Query neuron query side: sign(q_hat) * ||q_hat * S * gate / rms||",
                    ));
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.attn.z"),
                    Some(l),
                    SiteKind::AttentionZ,
                    vec![vd],
                    Some(1),
                    "Gated normed DeltaNet output entering out_proj (attention neurons)",
                ));
            }
        }
        if blk.post1.is_some() {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.attn.proj"),
                Some(l),
                SiteKind::AttentionOut,
                vec![d],
                None,
                "Mixer output projection before post-attention norm",
            ));
        }
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.out"),
            Some(l),
            SiteKind::AttentionOut,
            vec![d],
            None,
            "Mixer contribution added to residual stream",
        ));
        if let Some(r) = routing {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.cell_mid"),
                Some(l),
                SiteKind::Residual,
                vec![d],
                None,
                "Running cell after the mixer",
            ));
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.route_mid"),
                Some(l),
                SiteKind::ResidualRoute,
                vec![r.mlp[l].n_sources],
                Some(1),
                "Share of each source in what the MLP reads (embedding, closed cells, running cell)",
            ));
        }
        if !blk.parallel_residual {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.resid_mid"),
                Some(l),
                SiteKind::Residual,
                vec![d],
                None,
                if routing.is_some() {
                    "What the MLP reads: the router's mixture of the sources"
                } else {
                    "Residual stream after mixer, entering MLP"
                },
            ));
        }
        if blk.n2.is_some() {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.ln2.out"),
                Some(l),
                SiteKind::Norm,
                vec![d],
                None,
                "MLP input norm output",
            ));
        }
        match &blk.mlp {
            MlpLayer::DenseGated { inter_dim, .. } => {
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.gate"),
                    Some(l),
                    SiteKind::MlpGate,
                    vec![*inter_dim],
                    Some(1),
                    "MLP gate_proj output",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.up"),
                    Some(l),
                    SiteKind::MlpUp,
                    vec![*inter_dim],
                    Some(1),
                    "MLP up_proj output",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.act"),
                    Some(l),
                    SiteKind::MlpAct,
                    vec![*inter_dim],
                    Some(1),
                    "MLP neuron activations entering down_proj",
                ));
            }
            MlpLayer::DenseUngated { inter_dim, .. } => {
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.pre"),
                    Some(l),
                    SiteKind::MlpPre,
                    vec![*inter_dim],
                    Some(1),
                    "Ungated MLP pre-activation",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.act"),
                    Some(l),
                    SiteKind::MlpAct,
                    vec![*inter_dim],
                    Some(1),
                    "MLP neuron activations entering output projection",
                ));
            }
            MlpLayer::SparseMoe(moe) => {
                let sh_dim = moe.shared_expert.as_ref().map(|s| s.inter_dim).unwrap_or(0);
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.router_logits"),
                    Some(l),
                    SiteKind::MoeRouterLogits,
                    vec![moe.num_experts],
                    Some(1),
                    "MoE router logits",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.router_weights"),
                    Some(l),
                    SiteKind::MoeRouterWeights,
                    vec![moe.top_k],
                    Some(1),
                    "Top-k routing weights",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.router_indices"),
                    Some(l),
                    SiteKind::MoeRouterIndices,
                    vec![moe.top_k],
                    Some(1),
                    "Top-k selected expert IDs",
                ));
                if sh_dim > 0 {
                    sites.push(SiteDescriptor::new(
                        format!("blocks.{l}.mlp.shared.act"),
                        Some(l),
                        SiteKind::MoeSharedAct,
                        vec![sh_dim],
                        Some(1),
                        "Shared expert activations (with sigmoid gate applied)",
                    ));
                }
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.act"),
                    Some(l),
                    SiteKind::MlpAct,
                    vec![moe.num_experts * moe.inter_dim + sh_dim],
                    Some(1),
                    "MoE neuron activations (e*I + i with routing weight, shared expert last)",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.expert_out"),
                    Some(l),
                    SiteKind::MoeExpertOut,
                    vec![moe.top_k, d],
                    Some(d),
                    "Per-active-expert weighted output vectors",
                ));
                sites.push(SiteDescriptor::new(
                    format!("blocks.{l}.mlp.expert_norm"),
                    Some(l),
                    SiteKind::MoeExpertNorm,
                    vec![moe.num_experts],
                    Some(1),
                    "Expert activations (output L2 norm per expert; writes rescale expert_out)",
                ));
            }
        }
        if blk.post2.is_some() {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.mlp.proj"),
                Some(l),
                SiteKind::MlpOut,
                vec![d],
                None,
                "MLP output projection before post-feedforward norm",
            ));
        }
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.mlp.out"),
            Some(l),
            SiteKind::MlpOut,
            vec![d],
            None,
            "MLP contribution added to residual stream",
        ));
        if blk.ple.is_some() {
            sites.push(SiteDescriptor::new(
                format!("blocks.{l}.ple.out"),
                Some(l),
                SiteKind::Residual,
                vec![d],
                None,
                "Per-layer input residual contribution (Gemma 4 PLE)",
            ));
        }
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.resid_post"),
            Some(l),
            SiteKind::Residual,
            vec![d],
            None,
            if routing.is_some() {
                "Running cell leaving block"
            } else {
                "Residual stream leaving block"
            },
        ));
    }

    if let Some(r) = routing {
        sites.push(SiteDescriptor::new(
            "route_final",
            None,
            SiteKind::ResidualRoute,
            vec![r.readout.n_sources],
            Some(1),
            "Share of the embedding and of each cell in what norm_final reads",
        ));
        sites.push(SiteDescriptor::new(
            "resid_final",
            None,
            SiteKind::Residual,
            vec![d],
            None,
            "What norm_final reads: the readout router's mixture of the embedding and the cells",
        ));
    }

    sites.push(SiteDescriptor::new(
        "norm_final",
        None,
        SiteKind::Norm,
        vec![d],
        None,
        "Final decoder norm output entering lm_head",
    ));
    sites.push(SiteDescriptor::new(
        "logits",
        None,
        SiteKind::Logits,
        vec![info.vocab_size],
        None,
        "Output logits",
    ));

    sites
}

// -----------------------------------------------------------------------------
// Shared weight loading helpers
// -----------------------------------------------------------------------------

pub fn load_matrix(ctx: &GpuContext, source: &dyn WeightSource, name: &str) -> Result<Matrix> {
    if let Some(m) = source.take_preloaded_matrix(name) {
        return Ok(m);
    }
    match source.weight_dtype_of(name) {
        WeightDtype::F32 => {
            let (shape, data) = source.load_f32(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Matrix::from_f32(ctx, name, shape[0], shape[1], &data)
        }
        WeightDtype::F16 => {
            let (shape, packed) = source.load_f16_packed(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Matrix::from_f16_packed(ctx, name, shape[0], shape[1], &packed)
        }
        WeightDtype::Q4F32 => {
            let (shape, words, scales) = source.load_q4_f32(name)?;
            if shape.len() != 2 {
                return Err(MelatoninError::WeightLoad(format!(
                    "expected 2D matrix for {name}, got {shape:?}"
                )));
            }
            Matrix::from_q4_f32(ctx, name, shape[0], shape[1], &words, &scales)
        }
    }
}

/// Load a Conv1D weight stored transposed as `[in_features, out_features]` (GPT-2) into `[out_features, in_features]`.
pub fn load_matrix_transposed(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    name: &str,
) -> Result<Matrix> {
    if let Some(m) = source.take_preloaded_matrix(name) {
        return Ok(m);
    }
    let (shape, data) = source.load_f32(name)?;
    if shape.len() != 2 {
        return Err(MelatoninError::WeightLoad(format!(
            "expected 2D matrix for {name}, got {shape:?}"
        )));
    }
    let (in_f, out_f) = (shape[0], shape[1]);
    let mut t = vec![0.0f32; out_f * in_f];
    for r in 0..in_f {
        for c in 0..out_f {
            t[c * in_f + r] = data[r * out_f + c];
        }
    }
    match source.preferred_weight_dtype() {
        WeightDtype::F32 | WeightDtype::Q4F32 => Matrix::from_f32(ctx, name, out_f, in_f, &t),
        WeightDtype::F16 => Matrix::from_f32_as_f16(ctx, name, out_f, in_f, &t),
    }
}

pub fn load_vec(ctx: &GpuContext, source: &dyn WeightSource, name: &str) -> Result<Tensor> {
    if let Some(t) = source.take_preloaded_tensor(name) {
        return Ok(t);
    }
    let (shape, data) = source.load_f32(name)?;
    Tensor::from_f32_slice(ctx, name, shape, &data)
}

pub fn load_opt_vec(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    name: &str,
) -> Result<Option<Tensor>> {
    if source.contains(name) {
        Ok(Some(load_vec(ctx, source, name)?))
    } else {
        Ok(None)
    }
}

pub fn load_scalar_f32(source: &dyn WeightSource, name: &str) -> Result<f32> {
    let (_, data) = source.load_f32(name)?;
    data.first()
        .copied()
        .ok_or_else(|| MelatoninError::WeightLoad(format!("empty scalar tensor {name}")))
}

/// Detect the decoder stack prefix (`"model.language_model."`, `"model."`, `"transformer."`, `"gpt_neox."`, `""`).
pub fn detect_prefix(source: &dyn WeightSource, suffix: &str) -> Result<String> {
    for candidate in [
        "model.language_model.",
        "model.",
        "transformer.",
        "gpt_neox.",
        "",
    ] {
        let key = format!("{candidate}{suffix}");
        if source.contains(&key) {
            return Ok(candidate.to_owned());
        }
    }
    Err(MelatoninError::WeightLoad(format!(
        "could not find weight ending with '{suffix}'"
    )))
}

/// Load a 1D depthwise conv weight `[C, 1, K]` or `[C, K]` into `[C, K]`.
pub fn load_conv1d_weight(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    name: &str,
) -> Result<Tensor> {
    let (shape, data) = source.load_f32(name)?;
    let (c, k) = match shape.as_slice() {
        [c, 1, k] => (*c, *k),
        [c, k] => (*c, *k),
        other => {
            return Err(MelatoninError::WeightLoad(format!(
                "unexpected conv1d shape {other:?} for {name}"
            )));
        }
    };
    Tensor::from_f32_slice(ctx, name, vec![c, k], &data)
}

/// Concatenate 3 separate conv1d weights (`q_conv1d`, `k_conv1d`, `v_conv1d`) into `[C_q+C_k+C_v, K]`.
pub fn load_concat_conv1d_weights(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    q_name: &str,
    k_name: &str,
    v_name: &str,
) -> Result<Tensor> {
    let (sq, dq) = source.load_f32(q_name)?;
    let (sk, dk) = source.load_f32(k_name)?;
    let (sv, dv) = source.load_f32(v_name)?;
    let k = *sq.last().unwrap_or(&0);
    let c_total = sq[0] + sk[0] + sv[0];
    let mut data = Vec::with_capacity(dq.len() + dk.len() + dv.len());
    data.extend_from_slice(&dq);
    data.extend_from_slice(&dk);
    data.extend_from_slice(&dv);
    Tensor::from_f32_slice(ctx, "concat-conv1d", vec![c_total, k], &data)
}

/// Load MoE expert weights supporting both HF transformers v5 fused 3D tensors (`experts.gate_up_proj`
/// `[E, 2*I, D]`, `experts.down_proj` `[E, D, I]`) and legacy per-expert `experts.{e}.{gate,up,down}_proj.weight`.
pub fn load_moe_expert_tensors(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    mlp_prefix: &str,
    num_experts: usize,
    inter_dim: usize,
    hidden_size: usize,
) -> Result<(Tensor, Tensor)> {
    let fused_gu = format!("{mlp_prefix}.experts.gate_up_proj");
    let fused_dn = format!("{mlp_prefix}.experts.down_proj");
    if source.contains(&fused_gu) && source.contains(&fused_dn) {
        let gu = load_vec(ctx, source, &fused_gu)?;
        let dn = load_vec(ctx, source, &fused_dn)?;
        return Ok((gu, dn));
    }

    // Legacy per-expert layout
    let mut gu_all = Vec::with_capacity(num_experts * 2 * inter_dim * hidden_size);
    let mut dn_all = Vec::with_capacity(num_experts * hidden_size * inter_dim);
    for e in 0..num_experts {
        let (_, g) = source.load_f32(&format!("{mlp_prefix}.experts.{e}.gate_proj.weight"))?;
        let (_, u) = source.load_f32(&format!("{mlp_prefix}.experts.{e}.up_proj.weight"))?;
        let (_, d) = source.load_f32(&format!("{mlp_prefix}.experts.{e}.down_proj.weight"))?;
        gu_all.extend_from_slice(&g);
        gu_all.extend_from_slice(&u);
        dn_all.extend_from_slice(&d);
    }
    let gu = Tensor::from_f32_slice(
        ctx,
        "moe-gate-up",
        vec![num_experts, 2 * inter_dim, hidden_size],
        &gu_all,
    )?;
    let dn = Tensor::from_f32_slice(
        ctx,
        "moe-down",
        vec![num_experts, hidden_size, inter_dim],
        &dn_all,
    )?;
    Ok((gu, dn))
}
