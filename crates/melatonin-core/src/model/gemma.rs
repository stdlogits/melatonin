use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::Result;
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, GatedAct, LayerPleWeights, MixerLayer, MlpLayer, NormLayer,
    PleModelWeights, QkvProjection, RopeConfig, SoftmaxAttnWeights, build_decoder_sites,
    detect_prefix, load_matrix, load_opt_vec, load_scalar_f32, load_vec,
};
use crate::ops::Ops;
use crate::ops::norm::RmsNormMode;
use crate::ops::rope::{
    build_default_inv_freq, build_proportional_inv_freq, build_scaled_inv_freq,
};
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_max_pos() -> usize {
    131072
}
fn default_true() -> bool {
    true
}

// -----------------------------------------------------------------------------
// Gemma 3 Text
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Gemma3TextConfig {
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
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    query_pre_attn_scalar: Option<f32>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_local_base_freq: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    sliding_window_pattern: Option<usize>,
    #[serde(default)]
    mlc_norms_pre_offset: bool,
}

pub fn load_gemma3(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let text_val = root_val.get("text_config").unwrap_or(root_val);
    let cfg: Gemma3TextConfig = serde_json::from_value(text_val.clone())?;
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

    let theta_full = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| {
            rp.get("full_attention")
                .and_then(|p| p.get("rope_theta"))
                .and_then(|v| v.as_f64())
        })
        .or(cfg.rope_theta)
        .unwrap_or(1_000_000.0);
    let linear_factor_full = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.get("full_attention"))
        .or(cfg.rope_scaling.as_ref())
        .and_then(|rs| {
            let rtype = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(|v| v.as_str());
            if rtype == Some("linear") {
                rs.get("factor").and_then(|v| v.as_f64())
            } else {
                None
            }
        })
        .unwrap_or(1.0);
    let theta_sliding = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| {
            rp.get("sliding_attention")
                .and_then(|p| p.get("rope_theta"))
                .and_then(|v| v.as_f64())
        })
        .or(cfg.rope_local_base_freq)
        .unwrap_or(10_000.0);

    let inv_full = build_scaled_inv_freq(&ctx, head_dim, theta_full, linear_factor_full)?;
    let inv_sliding = build_default_inv_freq(&ctx, head_dim, theta_sliding)?;
    let scale = cfg
        .query_pre_attn_scalar
        .unwrap_or(head_dim as f32)
        .powf(-0.5);

    let pattern = cfg.sliding_window_pattern.unwrap_or(6);
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let mp = format!("{lp}.self_attn");
        let layer_type = cfg
            .layer_types
            .get(l)
            .map(String::as_str)
            .unwrap_or_else(|| {
                if (l + 1).is_multiple_of(pattern) {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            });
        let is_sliding = layer_type == "sliding_attention";
        let inv = if is_sliding { &inv_sliding } else { &inv_full };

        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim,
            scale,
            sliding_window: if is_sliding { cfg.sliding_window } else { None },
            // Gemma3Attention.forward does not apply attn_logit_softcapping (only final_logit_softcapping)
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
                inv_freq: inv.clone(),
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

        let mlp = MlpLayer::DenseGated {
            gate_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.gate_proj.weight"))?,
            up_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.up_proj.weight"))?,
            down_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.down_proj.weight"))?,
            inter_dim: cfg.intermediate_size,
            act: GatedAct::GeluTanh,
        };

        blocks.push(DecoderBlock {
            n1: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.input_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: rms_mode,
            }),
            post1: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: rms_mode,
            }),
            n2: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: rms_mode,
            }),
            post2: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: rms_mode,
            }),
            parallel_residual: false,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: "gemma3_text".to_owned(),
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
        embed_scale: Some((cfg.hidden_size as f32).sqrt()),
        embed_norm: None,
        pos_embed: None,
        ple: None,
        blocks,
        norm_final,
        lm_head,
        routing: None,
        final_logit_softcapping: cfg.final_logit_softcapping,
        fast_path: std::sync::atomic::AtomicBool::new(false),
        unique_id: crate::model::next_model_id(),
    })
}

// -----------------------------------------------------------------------------
// Gemma 4 & Gemma 4 Unified (12B and E2B)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Gemma4TextConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    global_head_dim: Option<usize>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    attention_k_eq_v: bool,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    num_kv_shared_layers: usize,
    #[serde(default)]
    hidden_size_per_layer_input: usize,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    per_layer_config: Option<serde_json::Value>,
    #[serde(default)]
    model_type: Option<String>,
}

fn build_gemma4_rope(
    ctx: &GpuContext,
    cfg: &Gemma4TextConfig,
    layer_type: &str,
    head_dim: usize,
) -> Result<RopeConfig> {
    let rp = cfg.rope_parameters.as_ref().and_then(|v| v.get(layer_type));
    let rope_type = rp
        .and_then(|p| p.get("rope_type").and_then(|v| v.as_str()))
        .unwrap_or("default");
    let theta = rp
        .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
        .unwrap_or(if layer_type == "full_attention" {
            1_000_000.0
        } else {
            10_000.0
        });
    let factor = rp
        .and_then(|p| p.get("factor").and_then(|v| v.as_f64()))
        .unwrap_or(1.0);
    let partial = rp
        .and_then(|p| p.get("partial_rotary_factor").and_then(|v| v.as_f64()))
        .unwrap_or(1.0);

    let inv_freq = if rope_type == "proportional" {
        build_proportional_inv_freq(ctx, head_dim, theta, partial, factor)?
    } else {
        build_default_inv_freq(ctx, head_dim, theta)?
    };
    Ok(RopeConfig {
        inv_freq,
        rotary_dim: head_dim,
        attn_scaling: 1.0,
    })
}

pub fn load_gemma4(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let text_val = root_val.get("text_config").unwrap_or(root_val);
    let mut cfg: Gemma4TextConfig = serde_json::from_value(text_val.clone())?;
    if root_val
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        cfg.tie_word_embeddings = true;
    }

    let sliding_head_dim = cfg
        .head_dim
        .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
    let full_head_dim = cfg.global_head_dim.unwrap_or(sliding_head_dim);

    let per_layer_usize = |l: usize, key: &str| -> Option<usize> {
        cfg.per_layer_config
            .as_ref()
            .and_then(|m| m.get(l.to_string()))
            .and_then(|entry| entry.get(key))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };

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

    let ple = if cfg.hidden_size_per_layer_input > 0 {
        let pd = cfg.hidden_size_per_layer_input;
        Some(PleModelWeights {
            embed_tokens_per_layer: load_matrix(
                &ctx,
                source,
                &format!("{prefix}embed_tokens_per_layer.weight"),
            )?,
            model_projection: load_matrix(
                &ctx,
                source,
                &format!("{prefix}per_layer_model_projection.weight"),
            )?,
            projection_norm: NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{prefix}per_layer_projection_norm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            },
            ple_dim: pd,
            embed_scale: (pd as f32).sqrt(),
            proj_scale: (cfg.hidden_size as f32).powf(-0.5),
            input_scale: 2.0f32.powf(-0.5),
        })
    } else {
        None
    };

    let first_shared = cfg
        .num_hidden_layers
        .saturating_sub(cfg.num_kv_shared_layers);
    let mut last_non_shared_by_type = std::collections::HashMap::<String, usize>::new();
    let mut rope_cache = std::collections::HashMap::<(String, usize), RopeConfig>::new();

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let mp = format!("{lp}.self_attn");
        let layer_type = cfg
            .layer_types
            .get(l)
            .map(String::as_str)
            .unwrap_or("sliding_attention");
        let is_sliding = layer_type == "sliding_attention";
        let l_head_dim = per_layer_usize(l, "head_dim").unwrap_or(if is_sliding {
            sliding_head_dim
        } else {
            full_head_dim
        });
        let k_eq_v = cfg.attention_k_eq_v && !is_sliding;
        let l_n_kv_heads = per_layer_usize(l, "num_key_value_heads").unwrap_or(if k_eq_v {
            cfg.num_global_key_value_heads
                .unwrap_or(cfg.num_key_value_heads)
        } else {
            cfg.num_key_value_heads
        });

        let kv_shared_source = if l >= first_shared {
            last_non_shared_by_type.get(layer_type).copied()
        } else {
            last_non_shared_by_type.insert(layer_type.to_owned(), l);
            None
        };
        let is_kv_shared = kv_shared_source.is_some();

        let rope_key = (layer_type.to_owned(), l_head_dim);
        if !rope_cache.contains_key(&rope_key) {
            let built = build_gemma4_rope(&ctx, &cfg, layer_type, l_head_dim)?;
            rope_cache.insert(rope_key.clone(), built);
        }
        let rc = &rope_cache[&rope_key];
        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: l_n_kv_heads,
            head_dim: l_head_dim,
            scale: 1.0, // Gemma 4 uses scaling = 1.0
            sliding_window: if is_sliding { cfg.sliding_window } else { None },
            softcap: None,
            qkv: QkvProjection::Separate {
                q_proj: load_matrix(&ctx, source, &format!("{mp}.q_proj.weight"))?,
                q_bias: if cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.q_proj.bias"))?
                } else {
                    None
                },
                k_proj: if is_kv_shared {
                    None
                } else {
                    Some(load_matrix(&ctx, source, &format!("{mp}.k_proj.weight"))?)
                },
                k_bias: if !is_kv_shared && cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.k_proj.bias"))?
                } else {
                    None
                },
                v_proj: if is_kv_shared || k_eq_v {
                    None
                } else {
                    Some(load_matrix(&ctx, source, &format!("{mp}.v_proj.weight"))?)
                },
                v_bias: if !is_kv_shared && !k_eq_v && cfg.attention_bias {
                    load_opt_vec(&ctx, source, &format!("{mp}.v_proj.bias"))?
                } else {
                    None
                },
                q_has_gate: false,
                k_eq_v,
            },
            q_norm: Some((
                NormLayer::Rms {
                    weight: Some(load_vec(&ctx, source, &format!("{mp}.q_norm.weight"))?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                },
                false,
            )),
            k_norm: if is_kv_shared {
                None
            } else {
                Some((
                    NormLayer::Rms {
                        weight: Some(load_vec(&ctx, source, &format!("{mp}.k_norm.weight"))?),
                        eps: cfg.rms_norm_eps,
                        mode: RmsNormMode::Standard,
                    },
                    false,
                ))
            },
            qk_silu: false,
            q_map: None,
            v_norm: if is_kv_shared {
                None
            } else {
                Some(NormLayer::Rms {
                    weight: None,
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Weightless,
                })
            },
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
            kv_shared_source,
        }));

        let gate_proj = load_matrix(&ctx, source, &format!("{lp}.mlp.gate_proj.weight"))?;
        let l_inter_dim = gate_proj.rows; // automatically handles `use_double_wide_mlp`!
        let mlp = MlpLayer::DenseGated {
            gate_proj,
            up_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.up_proj.weight"))?,
            down_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.down_proj.weight"))?,
            inter_dim: l_inter_dim,
            act: GatedAct::GeluTanh,
        };

        let layer_ple = if cfg.hidden_size_per_layer_input > 0 {
            Some(LayerPleWeights {
                gate_proj: load_matrix(&ctx, source, &format!("{lp}.per_layer_input_gate.weight"))?,
                out_proj: load_matrix(&ctx, source, &format!("{lp}.per_layer_projection.weight"))?,
                post_norm: NormLayer::Rms {
                    weight: Some(load_vec(
                        &ctx,
                        source,
                        &format!("{lp}.post_per_layer_input_norm.weight"),
                    )?),
                    eps: cfg.rms_norm_eps,
                    mode: RmsNormMode::Standard,
                },
                ple_dim: cfg.hidden_size_per_layer_input,
            })
        } else {
            None
        };

        let scalar_key = format!("{lp}.layer_scalar");
        let layer_scalar = if source.contains(&scalar_key) {
            Some(load_scalar_f32(source, &scalar_key)?)
        } else {
            None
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
            post1: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
            n2: Some(NormLayer::Rms {
                weight: Some(load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                )?),
                eps: cfg.rms_norm_eps,
                mode: RmsNormMode::Standard,
            }),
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
            ple: layer_ple,
            layer_scalar,
        });
    }

    let info = ModelInfo {
        model_type: cfg.model_type.unwrap_or_else(|| "gemma4_text".to_owned()),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: sliding_head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.max_position_embeddings,
    };
    let sites = build_decoder_sites(&info, false, &blocks, None);

    Ok(DecoderModel {
        ops,
        info,
        sites,
        embed_tokens,
        embed_scale: Some((cfg.hidden_size as f32).sqrt()),
        embed_norm: None,
        pos_embed: None,
        ple,
        blocks,
        norm_final,
        lm_head,
        routing: None,
        final_logit_softcapping: cfg.final_logit_softcapping,
        fast_path: std::sync::atomic::AtomicBool::new(false),
        unique_id: crate::model::next_model_id(),
    })
}
