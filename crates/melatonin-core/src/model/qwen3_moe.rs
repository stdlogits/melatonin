use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::Result;
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, GatedAct, MixerLayer, MlpLayer, NormLayer, QkvProjection,
    RopeConfig, SoftmaxAttnWeights, SparseMoeWeights, build_decoder_sites, detect_prefix,
    load_matrix, load_moe_expert_tensors, load_opt_vec, load_vec,
};
use crate::ops::Ops;
use crate::ops::norm::RmsNormMode;
use crate::ops::rope::build_default_inv_freq;
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_sparse_step() -> usize {
    1
}
fn default_max_pos() -> usize {
    40960
}

#[derive(Debug, Clone, Deserialize)]
struct Qwen3MoeConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_sparse_step")]
    decoder_sparse_step: usize,
    #[serde(default)]
    moe_intermediate_size: usize,
    #[serde(default)]
    num_experts_per_tok: usize,
    #[serde(default, alias = "num_local_experts")]
    num_experts: usize,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
}

pub fn load_qwen3_moe(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let cfg: Qwen3MoeConfig = serde_json::from_value(root_val.clone())?;
    let head_dim = cfg
        .head_dim
        .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
    let rope_theta = cfg
        .rope_parameters
        .as_ref()
        .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
        .or(cfg.rope_theta)
        .unwrap_or(1_000_000.0);

    let prefix = detect_prefix(source, "embed_tokens.weight")?;
    let ops = Ops::new(Arc::clone(&ctx));

    let embed_tokens = load_matrix(&ctx, source, &format!("{prefix}embed_tokens.weight"))?;
    let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
        embed_tokens.clone()
    } else {
        load_matrix(&ctx, source, "lm_head.weight")?
    };
    let norm_final = NormLayer::Rms {
        weight: Some(load_vec(&ctx, source, &format!("{prefix}norm.weight"))?),
        eps: cfg.rms_norm_eps,
        mode: RmsNormMode::Standard,
    };
    let inv_freq = build_default_inv_freq(&ctx, head_dim, rope_theta)?;
    let scale = (head_dim as f32).powf(-0.5);

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let mp = format!("{lp}.self_attn");

        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim,
            scale,
            sliding_window: None,
            softcap: None,
            qkv: QkvProjection::Separate {
                q_proj: load_matrix(&ctx, source, &format!("{mp}.q_proj.weight"))?,
                q_bias: if cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.q_proj.bias"))?
                } else {
                    None
                },
                k_proj: Some(load_matrix(&ctx, source, &format!("{mp}.k_proj.weight"))?),
                k_bias: if cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.k_proj.bias"))?
                } else {
                    None
                },
                v_proj: Some(load_matrix(&ctx, source, &format!("{mp}.v_proj.weight"))?),
                v_bias: if cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.v_proj.bias"))?
                } else {
                    None
                },
                q_has_gate: false,
                k_eq_v: false,
            },
            q_norm: Some((
                NormLayer::Rms {
                    weight: Some(load_vec(&ctx, source, &format!("{mp}.q_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                },
                false,
            )),
            k_norm: Some((
                NormLayer::Rms {
                    weight: Some(load_vec(&ctx, source, &format!("{mp}.k_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                },
                false,
            )),
            qk_silu: false,
            q_map: None,
            v_norm: None,
            rope: Some(RopeConfig {
                inv_freq: inv_freq.clone(),
                rotary_dim: head_dim,
                attn_scaling: 1.0,
            }),
            attn_gate: None,
            o_proj: load_matrix(&ctx, source, &format!("{mp}.o_proj.weight"))?,
            o_bias: if cfg.attention_bias {
                load_opt_vec(&ctx, source, &format!("{mp}.o_proj.bias"))?
            } else {
                None
            },
            kv_shared_source: None,
        }));

        let is_sparse = !cfg.mlp_only_layers.contains(&l)
            && cfg.num_experts > 0
            && (l + 1).is_multiple_of(cfg.decoder_sparse_step.max(1));

        let mlp = if is_sparse {
            let mlp_p = format!("{lp}.mlp");
            let router_weight = load_matrix(&ctx, source, &format!("{mlp_p}.gate.weight"))?;
            let (gate_up_proj, down_proj) = load_moe_expert_tensors(
                &ctx,
                source,
                &mlp_p,
                cfg.num_experts,
                cfg.moe_intermediate_size,
                cfg.hidden_size,
            )?;
            MlpLayer::SparseMoe(Box::new(SparseMoeWeights {
                num_experts: cfg.num_experts,
                top_k: cfg.num_experts_per_tok,
                inter_dim: cfg.moe_intermediate_size,
                norm_topk: cfg.norm_topk_prob,
                act_mode: 0,
                router_weight,
                gate_up_proj,
                down_proj,
                shared_expert: None,
            }))
        } else {
            MlpLayer::DenseGated {
                gate_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.down_proj.weight"))?,
                inter_dim: cfg.intermediate_size,
                act: GatedAct::Silu,
            }
        };

        blocks.push(DecoderBlock {
            n1: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.input_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
            post1: None,
            n2: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
            post2: None,
            parallel_residual: false,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: "qwen3_moe".to_owned(),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: if cfg.num_experts > 0 {
            cfg.num_experts * cfg.moe_intermediate_size
        } else {
            cfg.intermediate_size
        },
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.max_position_embeddings,
    };
    let sites = build_decoder_sites(&info, false, &blocks, None);

    Ok(DecoderModel {
        ops,
        info,
        sites,
        embed_tokens,
        embed_scale: None,
        embed_norm: None,
        pos_embed: None,
        ple: None,
        blocks,
        norm_final,
        lm_head,
        routing: None,
        final_logit_softcapping: None,
        fast_path: std::sync::atomic::AtomicBool::new(false),
        unique_id: crate::model::next_model_id(),
    })
}
