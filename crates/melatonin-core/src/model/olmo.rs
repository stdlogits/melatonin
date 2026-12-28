use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::Result;
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, DeltaNetQkv, DeltaNetWeights, GatedAct, MixerLayer, MlpLayer,
    NormLayer, QkvProjection, RopeConfig, SoftmaxAttnWeights, build_decoder_sites, detect_prefix,
    load_concat_conv1d_weights, load_conv1d_weight, load_matrix, load_opt_vec, load_vec,
};
use crate::ops::Ops;
use crate::ops::norm::{GateAct, RmsNormMode};
use crate::ops::rope::{build_default_inv_freq, build_yarn_inv_freq};
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_conv_k() -> usize {
    4
}
fn default_max_pos() -> usize {
    65536
}

#[derive(Debug, Clone, Deserialize)]
struct OlmoHybridConfig {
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
    linear_allow_neg_eigval: bool,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    rope_theta: Option<f64>,
    // Olmicro extras
    #[serde(default)]
    embed_scale: Option<f32>,
    #[serde(default)]
    embedding_norm_eps: Option<f32>,
    #[serde(default)]
    use_attention_gate: bool,
    #[serde(default)]
    use_head_qk_norm: bool,
}

pub fn load_olmo_hybrid_or_olmicro(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
    is_olmicro: bool,
) -> Result<DecoderModel> {
    let cfg: OlmoHybridConfig = serde_json::from_value(root_val.clone())?;
    let head_dim = cfg
        .head_dim
        .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);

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

    let embed_norm = if is_olmicro && source.contains(&format!("{prefix}embed_norm.weight")) {
        Some(NormLayer::Rms {
            weight: Some(load_vec(
                &ctx,
                source,
                &format!("{prefix}embed_norm.weight"),
            )?),
            eps: cfg.embedding_norm_eps.unwrap_or(cfg.rms_norm_eps),
            mode: RmsNormMode::Standard,
        })
    } else {
        None
    };

    // RoPE (NoPE when rope_theta is null or is_olmicro)
    let rope_theta_opt = if is_olmicro {
        None
    } else {
        cfg.rope_parameters
            .as_ref()
            .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
            .or(cfg.rope_theta)
    };
    let inv_freq_opt = match rope_theta_opt {
        Some(theta) => Some(build_default_inv_freq(&ctx, head_dim, theta)?),
        None => None,
    };

    let scale = (head_dim as f32).powf(-0.5);
    let beta_scale = if cfg.linear_allow_neg_eigval {
        2.0
    } else {
        1.0
    };

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let layer_type = cfg
            .layer_types
            .get(l)
            .map(String::as_str)
            .unwrap_or("full_attention");
        let is_linear = layer_type == "linear_attention";

        let load_norm_vec = |primary: &str, fallback: &str| -> Result<_> {
            let p = format!("{lp}.{primary}");
            if source.contains(&p) {
                load_vec(&ctx, source, &p)
            } else {
                load_vec(&ctx, source, &format!("{lp}.{fallback}"))
            }
        };

        let (n1, post1, n2, post2) = if is_olmicro {
            // Olmicro: sandwich / peri-norm on both attention and DeltaNet layers
            (
                Some(NormLayer::Rms {
                    weight: Some(load_norm_vec(
                        "input_layernorm.weight",
                        "attention_layer_norm.weight",
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                Some(NormLayer::Rms {
                    weight: Some(load_norm_vec(
                        "post_attention_layernorm.weight",
                        "feedforward_layer_norm.weight",
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                Some(NormLayer::Rms {
                    weight: Some(load_vec(
                        &ctx,
                        source,
                        &format!("{lp}.ffn_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                Some(NormLayer::Rms {
                    weight: Some(load_vec(
                        &ctx,
                        source,
                        &format!("{lp}.post_feedforward_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
            )
        } else if is_linear {
            // OlmoHybrid DeltaNet: pre-norm
            (
                Some(NormLayer::Rms {
                    weight: Some(load_norm_vec(
                        "input_layernorm.weight",
                        "attention_layer_norm.weight",
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                None,
                Some(NormLayer::Rms {
                    weight: Some(load_norm_vec(
                        "post_attention_layernorm.weight",
                        "feedforward_layer_norm.weight",
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                None,
            )
        } else {
            // OlmoHybrid attention: post-norm only
            (
                None,
                Some(NormLayer::Rms {
                    weight: Some(load_norm_vec(
                        "post_attention_layernorm.weight",
                        "feedforward_layer_norm.weight",
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
                None,
                Some(NormLayer::Rms {
                    weight: Some(load_vec(
                        &ctx,
                        source,
                        &format!("{lp}.post_feedforward_layernorm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                }),
            )
        };

        let mixer = if is_linear {
            let mp = format!("{lp}.linear_attn");
            let conv_weight = if source.contains(&format!("{mp}.conv1d.weight")) {
                load_conv1d_weight(&ctx, source, &format!("{mp}.conv1d.weight"))?
            } else {
                load_concat_conv1d_weights(
                    &ctx,
                    source,
                    &format!("{mp}.q_conv1d.weight"),
                    &format!("{mp}.k_conv1d.weight"),
                    &format!("{mp}.v_conv1d.weight"),
                )?
            };
            MixerLayer::GatedDeltaNet(Box::new(DeltaNetWeights {
                n_k_heads: cfg.linear_num_key_heads,
                n_v_heads: cfg.linear_num_value_heads,
                d_k: cfg.linear_key_head_dim,
                d_v: cfg.linear_value_head_dim,
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                beta_scale,
                qkv: DeltaNetQkv::joined(
                    &ctx,
                    &format!("{mp}.qkv"),
                    load_matrix(&ctx, source, &format!("{mp}.q_proj.weight"))?,
                    load_matrix(&ctx, source, &format!("{mp}.k_proj.weight"))?,
                    load_matrix(&ctx, source, &format!("{mp}.v_proj.weight"))?,
                ),
                conv_weight,
                q_map: None,
                gate_act: GateAct::Silu,
                in_proj_z: load_matrix(&ctx, source, &format!("{mp}.g_proj.weight"))?,
                in_proj_a: load_matrix(&ctx, source, &format!("{mp}.a_proj.weight"))?,
                in_proj_b: load_matrix(&ctx, source, &format!("{mp}.b_proj.weight"))?,
                a_log: load_vec(&ctx, source, &format!("{mp}.A_log"))?,
                dt_bias: load_vec(&ctx, source, &format!("{mp}.dt_bias"))?,
                o_norm_weight: load_vec(&ctx, source, &format!("{mp}.o_norm.weight"))?,
                // Both Olmicro and OlmoHybrid hardcode eps=1e-5 for FLA's FusedRMSNormGated
                o_norm_eps: 1e-5,
                out_proj: load_matrix(&ctx, source, &format!("{mp}.o_proj.weight"))?,
            }))
        } else {
            let mp = format!("{lp}.self_attn");
            let full_width_qk = !(is_olmicro && cfg.use_head_qk_norm);
            let attn_gate = if is_olmicro
                && cfg.use_attention_gate
                && source.contains(&format!("{mp}.attn_gate.weight"))
            {
                Some(load_matrix(
                    &ctx,
                    source,
                    &format!("{mp}.attn_gate.weight"),
                )?)
            } else {
                None
            };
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
                    q_has_gate: false,
                    k_eq_v: false,
                },
                q_norm: Some((
                    NormLayer::Rms {
                        weight: Some(load_vec(&ctx, source, &format!("{mp}.q_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: RmsNormMode::Standard,
                    },
                    full_width_qk,
                )),
                k_norm: Some((
                    NormLayer::Rms {
                        weight: Some(load_vec(&ctx, source, &format!("{mp}.k_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: RmsNormMode::Standard,
                    },
                    full_width_qk,
                )),
                qk_silu: false,
                q_map: None,
                v_norm: None,
                rope: inv_freq_opt.as_ref().map(|inv| RopeConfig {
                    inv_freq: inv.clone(),
                    rotary_dim: head_dim,
                    attn_scaling: 1.0,
                }),
                attn_gate,
                o_proj: load_matrix(&ctx, source, &format!("{mp}.o_proj.weight"))?,
                o_bias: if cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.o_proj.bias"))?
                } else {
                    None
                },
                kv_shared_source: None,
            }))
        };

        let mlp = MlpLayer::DenseGated {
            gate_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.gate_proj.weight"))?,
            up_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.up_proj.weight"))?,
            down_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.down_proj.weight"))?,
            inter_dim: cfg.intermediate_size,
            act: GatedAct::Silu,
        };

        blocks.push(DecoderBlock {
            n1,
            post1,
            n2,
            post2,
            parallel_residual: false,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: if is_olmicro { "olmicro" } else { "olmo_hybrid" }.to_owned(),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.max_position_embeddings,
    };
    let sites = build_decoder_sites(&info, embed_norm.is_some(), &blocks, None);

    Ok(DecoderModel {
        ops,
        info,
        sites,
        embed_tokens,
        embed_scale: if is_olmicro { cfg.embed_scale } else { None },
        embed_norm,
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

// -----------------------------------------------------------------------------
// OLMo 3
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Olmo3Config {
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
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
}

fn build_olmo3_rope(
    ctx: &GpuContext,
    cfg: &Olmo3Config,
    head_dim: usize,
    layer_type: &str,
) -> Result<RopeConfig> {
    // Transformers 5.27 saves per-layer-type `rope_parameters`; older configs use top-level `rope_scaling` for full_attention.
    let params_opt = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.get(layer_type))
        .or_else(|| {
            if layer_type == "full_attention" {
                cfg.rope_scaling.as_ref()
            } else {
                None
            }
        });

    let base_theta = params_opt
        .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
        .or(cfg.rope_theta)
        .unwrap_or(500_000.0);

    let rope_type = params_opt
        .and_then(|p| p.get("rope_type").and_then(|v| v.as_str()))
        .unwrap_or("default");

    if rope_type == "yarn" {
        let p = params_opt.unwrap();
        let factor = p.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let orig_max = p
            .get("original_max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(8192) as usize;
        let beta_fast = p.get("beta_fast").and_then(|v| v.as_f64()).unwrap_or(32.0);
        let beta_slow = p.get("beta_slow").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let attn_factor = p.get("attention_factor").and_then(|v| v.as_f64());
        let truncate = p.get("truncate").and_then(|v| v.as_bool()).unwrap_or(true);
        let (inv_freq, attn_scaling) = build_yarn_inv_freq(
            ctx,
            head_dim,
            base_theta,
            factor,
            orig_max,
            beta_fast,
            beta_slow,
            attn_factor,
            truncate,
        )?;
        Ok(RopeConfig {
            inv_freq,
            rotary_dim: head_dim,
            attn_scaling,
        })
    } else {
        Ok(RopeConfig {
            inv_freq: build_default_inv_freq(ctx, head_dim, base_theta)?,
            rotary_dim: head_dim,
            attn_scaling: 1.0,
        })
    }
}

pub fn load_olmo3(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let cfg: Olmo3Config = serde_json::from_value(root_val.clone())?;
    let head_dim = cfg
        .head_dim
        .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);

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

    let rope_sliding = build_olmo3_rope(&ctx, &cfg, head_dim, "sliding_attention")?;
    let rope_full = build_olmo3_rope(&ctx, &cfg, head_dim, "full_attention")?;
    let scale = (head_dim as f32).powf(-0.5);

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let mp = format!("{lp}.self_attn");
        let layer_type = cfg
            .layer_types
            .get(l)
            .map(String::as_str)
            .unwrap_or("full_attention");
        let is_sliding = layer_type == "sliding_attention";
        let rc = if is_sliding {
            &rope_sliding
        } else {
            &rope_full
        };

        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim,
            scale,
            sliding_window: if is_sliding { cfg.sliding_window } else { None },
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
                true, // full-width across all heads
            )),
            k_norm: Some((
                NormLayer::Rms {
                    weight: Some(load_vec(&ctx, source, &format!("{mp}.k_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                },
                true,
            )),
            qk_silu: false,
            q_map: None,
            v_norm: None,
            rope: Some(RopeConfig {
                inv_freq: rc.inv_freq.clone(),
                rotary_dim: rc.rotary_dim,
                attn_scaling: rc.attn_scaling,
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

        let mlp = MlpLayer::DenseGated {
            gate_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.gate_proj.weight"))?,
            up_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.up_proj.weight"))?,
            down_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.down_proj.weight"))?,
            inter_dim: cfg.intermediate_size,
            act: GatedAct::Silu,
        };

        blocks.push(DecoderBlock {
            n1: None,
            post1: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
            n2: None,
            post2: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
            parallel_residual: false,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: "olmo3".to_owned(),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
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
