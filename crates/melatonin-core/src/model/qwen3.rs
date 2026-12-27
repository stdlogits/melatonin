use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde::Deserialize;

use crate::cache::{KvCache, LayerCache, Session};
use crate::device::GpuContext;
use crate::error::{MelatoninError, Result};
use crate::hooks::{
    ForwardOutput, HookProgram, HostForwardOutput, LogitsMode, Phase, PreparedHookProgram,
    RunContext,
};
use crate::model::ModelInfo;
use crate::ops::Ops;
use crate::ops::hook_ops::HookRunner;
use crate::ops::norm::RmsNormMode;
use crate::ops::rope::build_default_inv_freq;
use crate::site::{SiteDescriptor, SiteKind};
use crate::tensor::{DType, Matrix, Tensor, WeightDtype};
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}

fn default_hidden_act() -> String {
    "silu".to_owned()
}

fn default_max_pos() -> usize {
    40960
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

impl Qwen3Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn resolved_rope_theta(&self) -> f64 {
        if let Some(params) = &self.rope_parameters
            && let Some(theta) = params.get("rope_theta").and_then(|v| v.as_f64())
        {
            return theta;
        }
        self.rope_theta.unwrap_or(1_000_000.0)
    }

    pub fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        let is_sliding = self
            .layer_types
            .as_ref()
            .and_then(|v| v.get(layer_idx))
            .is_some_and(|t| t == "sliding_attention");
        if is_sliding {
            self.sliding_window
        } else {
            None
        }
    }
}

pub(crate) struct Qwen3LayerWeights {
    pub(crate) input_layernorm: Tensor,
    pub(crate) q_proj: Matrix,
    pub(crate) q_bias: Option<Tensor>,
    pub(crate) k_proj: Matrix,
    pub(crate) k_bias: Option<Tensor>,
    pub(crate) v_proj: Matrix,
    pub(crate) v_bias: Option<Tensor>,
    pub(crate) o_proj: Matrix,
    pub(crate) o_bias: Option<Tensor>,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) post_attention_layernorm: Tensor,
    pub(crate) gate_proj: Matrix,
    pub(crate) up_proj: Matrix,
    pub(crate) down_proj: Matrix,
}

pub struct Qwen3Model {
    pub ops: Arc<Ops>,
    pub config: Qwen3Config,
    info: ModelInfo,
    sites: Vec<SiteDescriptor>,
    pub(crate) embed_tokens: Matrix,
    pub(crate) layers: Vec<Qwen3LayerWeights>,
    pub(crate) norm: Tensor,
    pub(crate) lm_head: Matrix,
    pub(crate) inv_freq: Tensor,
    pub(crate) fast_path: AtomicBool,
    pub(crate) unique_id: u64,
}

fn load_matrix(ctx: &GpuContext, source: &dyn WeightSource, name: &str) -> Result<Matrix> {
    if let Some(m) = source.take_preloaded_matrix(name) {
        return Ok(m);
    }
    match source.preferred_weight_dtype() {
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

fn load_vec(ctx: &GpuContext, source: &dyn WeightSource, name: &str) -> Result<Tensor> {
    if let Some(t) = source.take_preloaded_tensor(name) {
        return Ok(t);
    }
    let (shape, data) = source.load_f32(name)?;
    Tensor::from_f32_slice(ctx, name, shape, &data)
}

fn load_opt_vec(ctx: &GpuContext, source: &dyn WeightSource, name: &str) -> Result<Option<Tensor>> {
    if source.contains(name) {
        Ok(Some(load_vec(ctx, source, name)?))
    } else {
        Ok(None)
    }
}

impl Qwen3Model {
    pub fn load(ctx: Arc<GpuContext>, source: &dyn WeightSource) -> Result<Self> {
        let cfg_str = source.config_json()?;
        let config: Qwen3Config = serde_json::from_str(&cfg_str)?;
        if config.hidden_act != "silu" {
            return Err(MelatoninError::Unsupported(format!(
                "qwen3 hidden_act '{}' not supported (expected 'silu')",
                config.hidden_act
            )));
        }

        let head_dim = config.head_dim();
        let ops = Ops::new(Arc::clone(&ctx));

        let embed_tokens = load_matrix(&ctx, source, "model.embed_tokens.weight")?;
        let lm_head = if config.tie_word_embeddings || !source.contains("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_matrix(&ctx, source, "lm_head.weight")?
        };
        let norm = load_vec(&ctx, source, "model.norm.weight")?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            layers.push(Qwen3LayerWeights {
                input_layernorm: load_vec(&ctx, source, &format!("{p}.input_layernorm.weight"))?,
                q_proj: load_matrix(&ctx, source, &format!("{p}.self_attn.q_proj.weight"))?,
                q_bias: if config.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{p}.self_attn.q_proj.bias"))?
                } else {
                    None
                },
                k_proj: load_matrix(&ctx, source, &format!("{p}.self_attn.k_proj.weight"))?,
                k_bias: if config.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{p}.self_attn.k_proj.bias"))?
                } else {
                    None
                },
                v_proj: load_matrix(&ctx, source, &format!("{p}.self_attn.v_proj.weight"))?,
                v_bias: if config.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{p}.self_attn.v_proj.bias"))?
                } else {
                    None
                },
                o_proj: load_matrix(&ctx, source, &format!("{p}.self_attn.o_proj.weight"))?,
                o_bias: if config.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{p}.self_attn.o_proj.bias"))?
                } else {
                    None
                },
                q_norm: load_vec(&ctx, source, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_vec(&ctx, source, &format!("{p}.self_attn.k_norm.weight"))?,
                post_attention_layernorm: load_vec(
                    &ctx,
                    source,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                gate_proj: load_matrix(&ctx, source, &format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_matrix(&ctx, source, &format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_matrix(&ctx, source, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let inv_freq = build_default_inv_freq(&ctx, head_dim, config.resolved_rope_theta())?;

        let info = ModelInfo {
            model_type: "qwen3".to_owned(),
            num_layers: config.num_hidden_layers,
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            num_attention_heads: config.num_attention_heads,
            num_key_value_heads: config.num_key_value_heads,
            head_dim,
            vocab_size: config.vocab_size,
            max_position_embeddings: config.max_position_embeddings,
        };

        let sites = build_qwen3_sites(&info);

        Ok(Self {
            ops,
            config,
            info,
            sites,
            embed_tokens,
            layers,
            norm,
            lm_head,
            inv_freq,
            fast_path: AtomicBool::new(false),
            unique_id: crate::model::next_model_id(),
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn sites(&self) -> &[SiteDescriptor] {
        &self.sites
    }

    pub fn new_session(&self, batch_size: usize, max_seq: usize) -> Session {
        let head_dim = self.info.head_dim;
        let layers = (0..self.info.num_layers)
            .map(|l| {
                LayerCache::Kv(KvCache::new(
                    &self.ops.ctx,
                    batch_size,
                    self.info.num_key_value_heads,
                    max_seq,
                    head_dim,
                    self.config.layer_sliding_window(l),
                ))
            })
            .collect();
        Session::new(layers, batch_size, max_seq)
    }

    pub(crate) fn embed_tokens(&self) -> &Matrix {
        &self.embed_tokens
    }

    pub(crate) fn lm_head(&self) -> &Matrix {
        &self.lm_head
    }

    pub(crate) fn norm_final(&self) -> (&Tensor, f32) {
        (&self.norm, self.config.rms_norm_eps)
    }

    pub(crate) fn layer_norms(
        &self,
        layer: usize,
    ) -> Result<(&Tensor, &Tensor, &Tensor, &Tensor, f32)> {
        let l = self.layers.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "layer {layer} out of range (num_layers={})",
                self.layers.len()
            ))
        })?;
        Ok((
            &l.input_layernorm,
            &l.post_attention_layernorm,
            &l.q_norm,
            &l.k_norm,
            self.config.rms_norm_eps,
        ))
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
        let opt_bytes = |t: &Option<Tensor>| -> u64 { t.as_ref().map_or(0, Tensor::byte_size) };
        let mut total = mat_bytes(&self.embed_tokens)
            + mat_bytes(&self.lm_head)
            + self.norm.byte_size()
            + self.inv_freq.byte_size();
        for l in &self.layers {
            total += l.input_layernorm.byte_size()
                + l.q_norm.byte_size()
                + l.k_norm.byte_size()
                + l.post_attention_layernorm.byte_size()
                + mat_bytes(&l.q_proj)
                + opt_bytes(&l.q_bias)
                + mat_bytes(&l.k_proj)
                + opt_bytes(&l.k_bias)
                + mat_bytes(&l.v_proj)
                + opt_bytes(&l.v_bias)
                + mat_bytes(&l.o_proj)
                + opt_bytes(&l.o_bias)
                + mat_bytes(&l.gate_proj)
                + mat_bytes(&l.up_proj)
                + mat_bytes(&l.down_proj);
        }
        total
    }

    pub(crate) fn apply_final_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut crate::device::UniformArena,
        x: &Tensor,
    ) -> Result<Tensor> {
        self.ops.rms_norm(
            encoder,
            uniforms,
            x,
            Some(&self.norm),
            self.config.rms_norm_eps,
            RmsNormMode::Standard,
        )
    }

    pub(crate) fn layer_mlp_matrices(&self, layer: usize) -> Result<(&Matrix, &Matrix, &Matrix)> {
        let l = self.layers.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "layer {layer} out of range (num_layers={})",
                self.layers.len()
            ))
        })?;
        Ok((&l.gate_proj, &l.up_proj, &l.down_proj))
    }

    pub(crate) fn layer_attn_matrices(
        &self,
        layer: usize,
    ) -> Result<(&Matrix, &Matrix, &Matrix, &Matrix)> {
        let l = self.layers.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "layer {layer} out of range (num_layers={})",
                self.layers.len()
            ))
        })?;
        Ok((&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj))
    }

    /// Encode the full Qwen3 forward pass into `encoder`, returning `(logits_tensor, hook_runner)`.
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
        uniforms: &mut crate::device::UniformArena,
        finish_batch: bool,
    ) -> Result<(Tensor, HookRunner<'a>, usize)> {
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

        // Wait: if a hook references `state_slot`, bind from `active_session.state_bank`!
        // We can run the loop with a local runner that borrows `&active_session.state_bank`,
        // then transfer its collected reads/staging/deferred pins into `runner` before mutating
        // `active_session.pos` / `step`.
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

            let mut x = self.ops.embed(
                encoder,
                uniforms,
                &token_tensor,
                &self.embed_tokens,
                batch_size,
                seq_len,
            )?;
            local_runner.visit("embed", &x, encoder, uniforms)?;

            let eps = self.config.rms_norm_eps;
            let n_heads = self.info.num_attention_heads;
            let n_kv_heads = self.info.num_key_value_heads;
            let head_dim = self.info.head_dim;
            let scale = (head_dim as f32).powf(-0.5);
            let n_layers = self.layers.len();
            let mut prefetched_ln1: Option<Tensor> = None;

            for (l, layer) in self.layers.iter().enumerate() {
                local_runner.visit_layer(l, "resid_pre", &x, encoder, uniforms)?;

                let ln1 = if let Some(h) = prefetched_ln1.take() {
                    h
                } else {
                    self.ops.rms_norm(
                        encoder,
                        uniforms,
                        &x,
                        Some(&layer.input_layernorm),
                        eps,
                        RmsNormMode::Standard,
                    )?
                };
                local_runner.visit_layer(l, "ln1.out", &ln1, encoder, uniforms)?;

                let (q_proj_raw, k_proj_raw, v_proj_raw) = if layer.q_bias.is_none()
                    && layer.k_bias.is_none()
                    && layer.v_bias.is_none()
                    && let Some((yq, yk, yv)) = self.ops.try_fast_qkv_m1(
                        encoder,
                        uniforms,
                        &ln1,
                        &layer.q_proj,
                        &layer.k_proj,
                        &layer.v_proj,
                    )? {
                    (yq, yk, yv)
                } else {
                    let qp = self.ops.linear(
                        encoder,
                        uniforms,
                        &ln1,
                        &layer.q_proj,
                        layer.q_bias.as_ref(),
                    )?;
                    let kp = self.ops.linear(
                        encoder,
                        uniforms,
                        &ln1,
                        &layer.k_proj,
                        layer.k_bias.as_ref(),
                    )?;
                    let vp = self.ops.linear(
                        encoder,
                        uniforms,
                        &ln1,
                        &layer.v_proj,
                        layer.v_bias.as_ref(),
                    )?;
                    (qp, kp, vp)
                };
                drop(ln1);

                let q_proj = q_proj_raw.reshape(vec![batch_size, seq_len, n_heads, head_dim])?;
                let k_proj = k_proj_raw.reshape(vec![batch_size, seq_len, n_kv_heads, head_dim])?;
                let v_proj = v_proj_raw.reshape(vec![batch_size, seq_len, n_kv_heads, head_dim])?;

                let kv = active_session.kv_layer(l).ok_or_else(|| {
                    MelatoninError::Config(format!("missing KV cache for layer {l}"))
                })?;

                let can_fuse_qk_rope = head_dim <= 256
                    && !local_runner.has_layer_site(l, "attn.q")
                    && !local_runner.has_layer_site(l, "attn.k")
                    && !local_runner.has_layer_site(l, "attn.v")
                    && !local_runner.has_layer_site(l, "attn.k_rot");

                let q_rot = if can_fuse_qk_rope {
                    self.ops.fast_qk_norm_rope_kv(
                        encoder,
                        uniforms,
                        &q_proj,
                        &k_proj,
                        &v_proj,
                        Some(&layer.q_norm),
                        Some(&layer.k_norm),
                        false,
                        eps,
                        RmsNormMode::Standard,
                        Some(&self.inv_freq),
                        head_dim,
                        1.0,
                        kv,
                        pos_offset,
                    )?;
                    drop(k_proj);
                    drop(v_proj);
                    local_runner.visit_layer(l, "attn.q_rot", &q_proj, encoder, uniforms)?;
                    q_proj
                } else {
                    let q = self.ops.rms_norm(
                        encoder,
                        uniforms,
                        &q_proj,
                        Some(&layer.q_norm),
                        eps,
                        RmsNormMode::Standard,
                    )?;
                    drop(q_proj);
                    local_runner.visit_layer(l, "attn.q", &q, encoder, uniforms)?;

                    let k = self.ops.rms_norm(
                        encoder,
                        uniforms,
                        &k_proj,
                        Some(&layer.k_norm),
                        eps,
                        RmsNormMode::Standard,
                    )?;
                    drop(k_proj);
                    local_runner.visit_layer(l, "attn.k", &k, encoder, uniforms)?;

                    local_runner.visit_layer(l, "attn.v", &v_proj, encoder, uniforms)?;

                    let q_rot = self.ops.rope(
                        encoder,
                        uniforms,
                        &q,
                        &self.inv_freq,
                        head_dim,
                        pos_offset,
                        1.0,
                    )?;
                    drop(q);
                    local_runner.visit_layer(l, "attn.q_rot", &q_rot, encoder, uniforms)?;

                    let k_rot = self.ops.rope(
                        encoder,
                        uniforms,
                        &k,
                        &self.inv_freq,
                        head_dim,
                        pos_offset,
                        1.0,
                    )?;
                    drop(k);
                    local_runner.visit_layer(l, "attn.k_rot", &k_rot, encoder, uniforms)?;

                    self.ops
                        .kv_cache_update(encoder, uniforms, &k_rot, &v_proj, kv, pos_offset)?;
                    drop(k_rot);
                    drop(v_proj);
                    q_rot
                };

                let z = if !local_runner.has_layer_site(l, "attn.pattern")
                    && let Some(zf) = self.ops.try_flash_attn(
                        encoder, uniforms, &q_rot, kv, total_kv, pos_offset, scale, None, None,
                    )? {
                    drop(q_rot);
                    zf
                } else {
                    let pattern = self.ops.attn_scores_softmax(
                        encoder, uniforms, &q_rot, kv, total_kv, pos_offset, scale, None,
                    )?;
                    drop(q_rot);
                    local_runner.visit_layer(l, "attn.pattern", &pattern, encoder, uniforms)?;

                    let z = self
                        .ops
                        .attn_weighted_v(encoder, uniforms, &pattern, kv)?
                        .reshape(vec![batch_size, seq_len, n_heads * head_dim])?;
                    drop(pattern);
                    z
                };
                local_runner.visit_layer(l, "attn.z", &z, encoder, uniforms)?;

                let attn_out =
                    self.ops
                        .linear(encoder, uniforms, &z, &layer.o_proj, layer.o_bias.as_ref())?;
                drop(z);
                local_runner.visit_layer(l, "attn.out", &attn_out, encoder, uniforms)?;

                let (resid_mid, ln2) = if !local_runner.has_layer_write(l, "resid_mid")
                    && let Some((rm, n2)) = self.ops.try_fast_add_rms_norm_oop(
                        encoder,
                        uniforms,
                        &x,
                        &attn_out,
                        Some(&layer.post_attention_layernorm),
                        eps,
                        RmsNormMode::Standard,
                    )? {
                    drop(x);
                    drop(attn_out);
                    local_runner.visit_layer(l, "resid_mid", &rm, encoder, uniforms)?;
                    (rm, n2)
                } else {
                    let rm = self.ops.add(encoder, uniforms, &x, &attn_out)?;
                    drop(x);
                    drop(attn_out);
                    local_runner.visit_layer(l, "resid_mid", &rm, encoder, uniforms)?;
                    let n2 = self.ops.rms_norm(
                        encoder,
                        uniforms,
                        &rm,
                        Some(&layer.post_attention_layernorm),
                        eps,
                        RmsNormMode::Standard,
                    )?;
                    (rm, n2)
                };
                local_runner.visit_layer(l, "ln2.out", &ln2, encoder, uniforms)?;

                let act = if !local_runner.has_layer_site(l, "mlp.gate")
                    && !local_runner.has_layer_site(l, "mlp.up")
                    && let Some(a) = self.ops.try_fast_gate_up_act_m1(
                        encoder,
                        uniforms,
                        &ln2,
                        &layer.gate_proj,
                        &layer.up_proj,
                        0,
                    )? {
                    drop(ln2);
                    a
                } else {
                    let gate = self
                        .ops
                        .linear(encoder, uniforms, &ln2, &layer.gate_proj, None)?;
                    local_runner.visit_layer(l, "mlp.gate", &gate, encoder, uniforms)?;

                    let up = self
                        .ops
                        .linear(encoder, uniforms, &ln2, &layer.up_proj, None)?;
                    drop(ln2);
                    local_runner.visit_layer(l, "mlp.up", &up, encoder, uniforms)?;

                    let a = self.ops.silu_mul(encoder, uniforms, &gate, &up)?;
                    drop(gate);
                    drop(up);
                    a
                };
                local_runner.visit_layer(l, "mlp.act", &act, encoder, uniforms)?;

                let mlp_out = self
                    .ops
                    .linear(encoder, uniforms, &act, &layer.down_proj, None)?;
                drop(act);
                local_runner.visit_layer(l, "mlp.out", &mlp_out, encoder, uniforms)?;

                if l + 1 < n_layers
                    && !local_runner.has_layer_write(l, "resid_post")
                    && !local_runner.has_layer_write(l + 1, "resid_pre")
                    && let Some((rp, next_ln1)) = self.ops.try_fast_add_rms_norm_oop(
                        encoder,
                        uniforms,
                        &resid_mid,
                        &mlp_out,
                        Some(&self.layers[l + 1].input_layernorm),
                        eps,
                        RmsNormMode::Standard,
                    )?
                {
                    x = rp;
                    prefetched_ln1 = Some(next_ln1);
                } else {
                    x = self.ops.add(encoder, uniforms, &resid_mid, &mlp_out)?;
                }
                drop(resid_mid);
                drop(mlp_out);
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
                            let norm_final = self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?;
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
                        let norm_final = self.ops.rms_norm(
                            encoder,
                            uniforms,
                            &x,
                            Some(&self.norm),
                            eps,
                            RmsNormMode::Standard,
                        )?;
                        drop(x);
                        local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                        let logits =
                            self.ops
                                .linear(encoder, uniforms, &norm_final, &self.lm_head, None)?;
                        drop(norm_final);
                        logits
                    }
                    LogitsMode::Last => {
                        let last_pos = [(seq_len - 1) as u32];
                        let h_sel = if norm_final_hooked {
                            let norm_final = self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?;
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
                            let normed = self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?;
                            drop(x);
                            normed
                        } else {
                            let x_sel = self
                                .ops
                                .gather_token_rows(encoder, uniforms, &x, &last_pos)?;
                            drop(x);
                            self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x_sel,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?
                        };
                        self.ops
                            .linear(encoder, uniforms, &h_sel, &self.lm_head, None)?
                    }
                    LogitsMode::Positions(pos) if pos.is_empty() => {
                        if norm_final_hooked {
                            let norm_final = self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?;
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
                            let norm_final = self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?;
                            drop(x);
                            local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;
                            self.ops
                                .gather_token_rows(encoder, uniforms, &norm_final, pos)?
                        } else {
                            let x_sel = self.ops.gather_token_rows(encoder, uniforms, &x, pos)?;
                            drop(x);
                            self.ops.rms_norm(
                                encoder,
                                uniforms,
                                &x_sel,
                                Some(&self.norm),
                                eps,
                                RmsNormMode::Standard,
                            )?
                        };
                        self.ops
                            .linear(encoder, uniforms, &h_sel, &self.lm_head, None)?
                    }
                }
            } else {
                let norm_final = self.ops.rms_norm(
                    encoder,
                    uniforms,
                    &x,
                    Some(&self.norm),
                    eps,
                    RmsNormMode::Standard,
                )?;
                drop(x);
                local_runner.visit("norm_final", &norm_final, encoder, uniforms)?;

                let full_logits =
                    self.ops
                        .linear(encoder, uniforms, &norm_final, &self.lm_head, None)?;
                drop(norm_final);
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
        Ok((logits, runner, seq_len))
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
                    label: Some("qwen3-forward"),
                });

        let (logits, runner, _) = self.encode_forward(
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
                    label: Some("qwen3-forward-host"),
                });

        let (logits, mut runner, _) = self.encode_forward(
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
                    label: Some("qwen3-forward-prepared"),
                });

        let (logits, runner, _) = self.encode_forward(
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
                    label: Some("qwen3-forward-prepared-host"),
                });

        let (logits, mut runner, _) = self.encode_forward(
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

    /// Prefill `prompt_ids` and greedily generate `max_new_tokens` tokens using GPU argmax and KV caching.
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
                            label: Some("qwen3-greedy-step"),
                        });
                let (logits, mut runner, _) = self.encode_forward(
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

fn build_qwen3_sites(info: &ModelInfo) -> Vec<SiteDescriptor> {
    let mut sites = Vec::with_capacity(3 + info.num_layers * 17);
    let d = info.hidden_size;
    let ff = info.intermediate_size;
    let h = info.num_attention_heads;
    let kv_h = info.num_key_value_heads;
    let hd = info.head_dim;

    sites.push(SiteDescriptor::new(
        "embed",
        None,
        SiteKind::Embed,
        vec![d],
        None,
        "Token embeddings entering block 0",
    ));

    for l in 0..info.num_layers {
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.resid_pre"),
            Some(l),
            SiteKind::Residual,
            vec![d],
            None,
            "Residual stream entering block",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.ln1.out"),
            Some(l),
            SiteKind::Norm,
            vec![d],
            None,
            "Output of input_layernorm",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.q"),
            Some(l),
            SiteKind::AttentionQ,
            vec![h, hd],
            Some(hd),
            "Queries after q_norm, before RoPE",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.k"),
            Some(l),
            SiteKind::AttentionK,
            vec![kv_h, hd],
            Some(hd),
            "Keys after k_norm, before RoPE",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.v"),
            Some(l),
            SiteKind::AttentionV,
            vec![kv_h, hd],
            Some(hd),
            "Values after v_proj",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.q_rot"),
            Some(l),
            SiteKind::AttentionQRot,
            vec![h, hd],
            Some(hd),
            "Queries after RoPE",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.k_rot"),
            Some(l),
            SiteKind::AttentionKRot,
            vec![kv_h, hd],
            Some(hd),
            "Keys after RoPE, written to KV cache",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.pattern"),
            Some(l),
            SiteKind::AttentionPattern,
            vec![],
            None,
            "Post-softmax attention weights [B, n_heads, T_q, T_total]",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.z"),
            Some(l),
            SiteKind::AttentionZ,
            vec![h * hd],
            Some(hd),
            "Concatenated head outputs entering o_proj (head h = slice h of width head_dim)",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.attn.out"),
            Some(l),
            SiteKind::AttentionOut,
            vec![d],
            None,
            "Attention output added to residual stream",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.resid_mid"),
            Some(l),
            SiteKind::Residual,
            vec![d],
            None,
            "Residual stream after attention, entering MLP",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.ln2.out"),
            Some(l),
            SiteKind::Norm,
            vec![d],
            None,
            "Output of post_attention_layernorm",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.mlp.gate"),
            Some(l),
            SiteKind::MlpGate,
            vec![ff],
            Some(1),
            "MLP gate_proj output pre-SiLU",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.mlp.up"),
            Some(l),
            SiteKind::MlpUp,
            vec![ff],
            Some(1),
            "MLP up_proj output",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.mlp.act"),
            Some(l),
            SiteKind::MlpAct,
            vec![ff],
            Some(1),
            "MLP neuron activations silu(gate) * up entering down_proj",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.mlp.out"),
            Some(l),
            SiteKind::MlpOut,
            vec![d],
            None,
            "MLP output added to residual stream",
        ));
        sites.push(SiteDescriptor::new(
            format!("blocks.{l}.resid_post"),
            Some(l),
            SiteKind::Residual,
            vec![d],
            None,
            "Residual stream leaving block",
        ));
    }

    sites.push(SiteDescriptor::new(
        "norm_final",
        None,
        SiteKind::Norm,
        vec![d],
        None,
        "Output of final decoder RMSNorm entering lm_head",
    ));
    sites.push(SiteDescriptor::new(
        "logits",
        None,
        SiteKind::Logits,
        vec![info.vocab_size],
        None,
        "Output logits from lm_head",
    ));

    sites
}
