use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::Result;
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, DeltaNetQkv, DeltaNetWeights, GatedAct, MixerLayer, MlpLayer,
    NormLayer, QkvProjection, RopeConfig, SharedExpertWeights, SoftmaxAttnWeights,
    SparseMoeWeights, build_decoder_sites, detect_prefix, load_conv1d_weight, load_matrix,
    load_moe_expert_tensors, load_opt_vec, load_vec,
};
use crate::ops::Ops;
use crate::ops::norm::{GateAct, RmsNormMode};
use crate::ops::rope::build_default_inv_freq;
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_conv_k() -> usize {
    4
}
fn default_max_pos() -> usize {
    262144
}

#[derive(Debug, Clone, Deserialize)]
struct Qwen35TextConfig {
    vocab_size: usize,
    hidden_size: usize,
    #[serde(default)]
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default = "default_conv_k")]
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    // MoE fields (qwen3_5_moe)
    #[serde(default)]
    num_experts: usize,
    #[serde(default)]
    num_experts_per_tok: usize,
    #[serde(default)]
    moe_intermediate_size: usize,
    #[serde(default)]
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    full_attention_interval: Option<usize>,
    #[serde(default)]
    mlc_norms_pre_offset: bool,
}

pub fn load_qwen3_5(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
    is_moe: bool,
) -> Result<DecoderModel> {
    let text_val = root_val.get("text_config").unwrap_or(root_val);
    let mut cfg: Qwen35TextConfig = serde_json::from_value(text_val.clone())?;
    if root_val
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        cfg.tie_word_embeddings = true;
    }

    let head_dim = cfg
        .head_dim
        .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
    let rope_theta = cfg
        .rope_parameters
        .as_ref()
        .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
        .or(cfg.rope_theta)
        .unwrap_or(10_000_000.0);
    let partial_factor = cfg
        .rope_parameters
        .as_ref()
        .and_then(|p| p.get("partial_rotary_factor").and_then(|v| v.as_f64()))
        .or(cfg.partial_rotary_factor)
        .unwrap_or(0.25);
    let rotary_dim = ((head_dim as f64) * partial_factor) as usize;

    let prefix = detect_prefix(source, "embed_tokens.weight")?;
    let ops = Ops::new(Arc::clone(&ctx));

    let embed_tokens = load_matrix(&ctx, source, &format!("{prefix}embed_tokens.weight"))?;
    let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
        embed_tokens.clone()
    } else {
        load_matrix(&ctx, source, "lm_head.weight")?
    };
    let rms_mode = if cfg.mlc_norms_pre_offset {
        RmsNormMode::Standard
    } else {
        RmsNormMode::ZeroCentered
    };
    let norm_final = NormLayer::Rms {
        weight: Some(load_vec(&ctx, source, &format!("{prefix}norm.weight"))?),
        eps: cfg.rms_norm_eps,
        mode: rms_mode,
    };

    let inv_freq = build_default_inv_freq(&ctx, rotary_dim, rope_theta)?;
    let scale = (head_dim as f32).powf(-0.5);

    let interval = cfg.full_attention_interval.unwrap_or(4);
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let layer_type = cfg
            .layer_types
            .get(l)
            .map(String::as_str)
            .unwrap_or_else(|| {
                if (l + 1).is_multiple_of(interval) {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            });

        let n1 = Some(NormLayer::Rms {
            weight: Some(load_vec(
                &ctx,
                source,
                &format!("{lp}.input_layernorm.weight"),
            )?),
            eps: cfg.rms_norm_eps,
            mode: rms_mode,
        });
        let n2 = Some(NormLayer::Rms {
            weight: Some(load_vec(
                &ctx,
                source,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?),
            eps: cfg.rms_norm_eps,
            mode: rms_mode,
        });

        let mixer = if layer_type == "linear_attention" {
            let mp = format!("{lp}.linear_attn");
            MixerLayer::GatedDeltaNet(Box::new(DeltaNetWeights {
                n_k_heads: cfg.linear_num_key_heads,
                n_v_heads: cfg.linear_num_value_heads,
                d_k: cfg.linear_key_head_dim,
                d_v: cfg.linear_value_head_dim,
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                beta_scale: 1.0,
                qkv: DeltaNetQkv::Fused(load_matrix(
                    &ctx,
                    source,
                    &format!("{mp}.in_proj_qkv.weight"),
                )?),
                conv_weight: load_conv1d_weight(&ctx, source, &format!("{mp}.conv1d.weight"))?,
                q_map: None,
                gate_act: GateAct::Silu,
                in_proj_z: load_matrix(&ctx, source, &format!("{mp}.in_proj_z.weight"))?,
                in_proj_a: load_matrix(&ctx, source, &format!("{mp}.in_proj_a.weight"))?,
                in_proj_b: load_matrix(&ctx, source, &format!("{mp}.in_proj_b.weight"))?,
                a_log: load_vec(&ctx, source, &format!("{mp}.A_log"))?,
                dt_bias: load_vec(&ctx, source, &format!("{mp}.dt_bias"))?,
                o_norm_weight: load_vec(&ctx, source, &format!("{mp}.norm.weight"))?,
                o_norm_eps: cfg.rms_norm_eps,
                out_proj: load_matrix(&ctx, source, &format!("{mp}.out_proj.weight"))?,
            }))
        } else {
            let mp = format!("{lp}.self_attn");
            MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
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
                    q_has_gate: true,
                    k_eq_v: false,
                },
                q_norm: Some((
                    NormLayer::Rms {
                        weight: Some(load_vec(&ctx, source, &format!("{mp}.q_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: rms_mode,
                    },
                    false,
                )),
                k_norm: Some((
                    NormLayer::Rms {
                        weight: Some(load_vec(&ctx, source, &format!("{mp}.k_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: rms_mode,
                    },
                    false,
                )),
                qk_silu: false,
                q_map: None,
                v_norm: None,
                rope: Some(RopeConfig {
                    inv_freq: inv_freq.clone(),
                    rotary_dim,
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
            }))
        };

        let use_moe = is_moe && cfg.num_experts > 0 && !cfg.mlp_only_layers.contains(&l);
        let mlp = if use_moe {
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
            let shared_expert = if cfg.shared_expert_intermediate_size > 0
                && source.contains(&format!("{mlp_p}.shared_expert.gate_proj.weight"))
            {
                let sh_gate = if source.contains(&format!("{mlp_p}.shared_expert_gate.weight")) {
                    Some(load_matrix(
                        &ctx,
                        source,
                        &format!("{mlp_p}.shared_expert_gate.weight"),
                    )?)
                } else {
                    None
                };
                Some(SharedExpertWeights {
                    gate_proj: load_matrix(
                        &ctx,
                        source,
                        &format!("{mlp_p}.shared_expert.gate_proj.weight"),
                    )?,
                    up_proj: load_matrix(
                        &ctx,
                        source,
                        &format!("{mlp_p}.shared_expert.up_proj.weight"),
                    )?,
                    down_proj: load_matrix(
                        &ctx,
                        source,
                        &format!("{mlp_p}.shared_expert.down_proj.weight"),
                    )?,
                    gate: sh_gate,
                    inter_dim: cfg.shared_expert_intermediate_size,
                })
            } else {
                None
            };
            MlpLayer::SparseMoe(Box::new(SparseMoeWeights {
                num_experts: cfg.num_experts,
                top_k: cfg.num_experts_per_tok,
                inter_dim: cfg.moe_intermediate_size,
                norm_topk: true,
                act_mode: 0,
                router_weight,
                gate_up_proj,
                down_proj,
                shared_expert,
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
            n1,
            post1: None,
            n2,
            post2: None,
            parallel_residual: false,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let eff_inter = if is_moe && cfg.num_experts > 0 {
        cfg.num_experts * cfg.moe_intermediate_size + cfg.shared_expert_intermediate_size
    } else {
        cfg.intermediate_size
    };
    let info = ModelInfo {
        model_type: cfg
            .model_type
            .unwrap_or_else(|| if is_moe { "qwen3_5_moe" } else { "qwen3_5" }.to_owned()),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: eff_inter,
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
