use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::Result;
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, MixerLayer, MlpLayer, NormLayer, QkvProjection, RopeConfig,
    SoftmaxAttnWeights, UngatedAct, build_decoder_sites, detect_prefix, load_matrix,
    load_matrix_transposed, load_opt_vec, load_vec,
};
use crate::ops::Ops;
use crate::ops::rope::build_default_inv_freq;
use crate::weights::WeightSource;

fn default_ln_eps() -> f32 {
    1e-5
}
fn default_true() -> bool {
    true
}
fn default_gelu() -> String {
    "gelu".to_owned()
}
fn default_gelu_new() -> String {
    "gelu_new".to_owned()
}

// -----------------------------------------------------------------------------
// GPT-NeoX (Pythia)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct GptNeoxConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_eps: f32,
    #[serde(default)]
    max_position_embeddings: usize,
    #[serde(default = "default_true")]
    use_parallel_residual: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_gelu")]
    hidden_act: String,
    #[serde(default)]
    rotary_pct: Option<f64>,
    #[serde(default)]
    rotary_emb_base: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<serde_json::Value>,
}

pub fn load_gpt_neox(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let cfg: GptNeoxConfig = serde_json::from_value(root_val.clone())?;
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;

    let partial = cfg
        .rope_parameters
        .as_ref()
        .and_then(|p| p.get("partial_rotary_factor").and_then(|v| v.as_f64()))
        .or(cfg.rotary_pct)
        .unwrap_or(0.25);
    let theta = cfg
        .rope_parameters
        .as_ref()
        .and_then(|p| p.get("rope_theta").and_then(|v| v.as_f64()))
        .or(cfg.rotary_emb_base)
        .unwrap_or(10_000.0);
    let rotary_dim = ((head_dim as f64) * partial) as usize;

    let prefix = detect_prefix(source, "embed_in.weight")?;
    let ops = Ops::new(Arc::clone(&ctx));

    let embed_tokens = load_matrix(&ctx, source, &format!("{prefix}embed_in.weight"))?;
    let lm_head = if cfg.tie_word_embeddings || !source.contains("embed_out.weight") {
        embed_tokens.clone()
    } else {
        load_matrix(&ctx, source, "embed_out.weight")?
    };
    let norm_final = NormLayer::LayerNorm {
        weight: load_vec(&ctx, source, &format!("{prefix}final_layer_norm.weight"))?,
        bias: load_opt_vec(&ctx, source, &format!("{prefix}final_layer_norm.bias"))?,
        eps: cfg.layer_norm_eps,
    };

    let inv_freq = build_default_inv_freq(&ctx, rotary_dim, theta)?;
    let scale = (head_dim as f32).powf(-0.5);
    let act = match cfg.hidden_act.as_str() {
        "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => UngatedAct::GeluTanh,
        _ => UngatedAct::GeluErf,
    };

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let lp = format!("{prefix}layers.{l}");
        let mp = format!("{lp}.attention");

        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_attention_heads,
            head_dim,
            scale,
            sliding_window: None,
            softcap: None,
            qkv: QkvProjection::Fused {
                qkv_proj: load_matrix(&ctx, source, &format!("{mp}.query_key_value.weight"))?,
                qkv_bias: load_opt_vec(&ctx, source, &format!("{mp}.query_key_value.bias"))?,
                interleaved: true,
            },
            q_norm: None,
            k_norm: None,
            qk_silu: false,
            q_map: None,
            v_norm: None,
            rope: Some(RopeConfig {
                inv_freq: inv_freq.clone(),
                rotary_dim,
                attn_scaling: 1.0,
            }),
            attn_gate: None,
            o_proj: load_matrix(&ctx, source, &format!("{mp}.dense.weight"))?,
            o_bias: load_opt_vec(&ctx, source, &format!("{mp}.dense.bias"))?,
            kv_shared_source: None,
        }));

        let mlp = MlpLayer::DenseUngated {
            fc_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.dense_h_to_4h.weight"))?,
            fc_bias: load_opt_vec(&ctx, source, &format!("{lp}.mlp.dense_h_to_4h.bias"))?,
            out_proj: load_matrix(&ctx, source, &format!("{lp}.mlp.dense_4h_to_h.weight"))?,
            out_bias: load_opt_vec(&ctx, source, &format!("{lp}.mlp.dense_4h_to_h.bias"))?,
            inter_dim: cfg.intermediate_size,
            act,
        };

        blocks.push(DecoderBlock {
            n1: Some(NormLayer::LayerNorm {
                weight: load_vec(&ctx, source, &format!("{lp}.input_layernorm.weight"))?,
                bias: load_opt_vec(&ctx, source, &format!("{lp}.input_layernorm.bias"))?,
                eps: cfg.layer_norm_eps,
            }),
            post1: None,
            n2: Some(NormLayer::LayerNorm {
                weight: load_vec(
                    &ctx,
                    source,
                    &format!("{lp}.post_attention_layernorm.weight"),
                )?,
                bias: load_opt_vec(&ctx, source, &format!("{lp}.post_attention_layernorm.bias"))?,
                eps: cfg.layer_norm_eps,
            }),
            post2: None,
            parallel_residual: cfg.use_parallel_residual,
            mixer,
            mlp,
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: "gpt_neox".to_owned(),
        num_layers: cfg.num_hidden_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_attention_heads,
        head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.max_position_embeddings.max(2048),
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

// -----------------------------------------------------------------------------
// GPT-2
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Gpt2Config {
    vocab_size: usize,
    n_embd: usize,
    n_layer: usize,
    n_head: usize,
    #[serde(default)]
    n_inner: Option<usize>,
    #[serde(default)]
    n_positions: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_epsilon: f32,
    #[serde(default = "default_gelu_new")]
    activation_function: String,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
}

pub fn load_gpt2(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let cfg: Gpt2Config = serde_json::from_value(root_val.clone())?;
    let head_dim = cfg.n_embd / cfg.n_head;
    let inter_dim = cfg.n_inner.unwrap_or(4 * cfg.n_embd);

    let prefix = detect_prefix(source, "wte.weight")?;
    let ops = Ops::new(Arc::clone(&ctx));

    let embed_tokens = load_matrix(&ctx, source, &format!("{prefix}wte.weight"))?;
    let pos_embed = load_vec(&ctx, source, &format!("{prefix}wpe.weight"))?;
    let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
        embed_tokens.clone()
    } else {
        load_matrix(&ctx, source, "lm_head.weight")?
    };
    let norm_final = NormLayer::LayerNorm {
        weight: load_vec(&ctx, source, &format!("{prefix}ln_f.weight"))?,
        bias: load_opt_vec(&ctx, source, &format!("{prefix}ln_f.bias"))?,
        eps: cfg.layer_norm_epsilon,
    };

    let scale = (head_dim as f32).powf(-0.5);
    let act = match cfg.activation_function.as_str() {
        "gelu" => UngatedAct::GeluErf,
        _ => UngatedAct::GeluTanh, // gelu_new / gelu_pytorch_tanh
    };

    let mut blocks = Vec::with_capacity(cfg.n_layer);
    for l in 0..cfg.n_layer {
        let lp = format!("{prefix}h.{l}");

        let mixer = MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
            n_heads: cfg.n_head,
            n_kv_heads: cfg.n_head,
            head_dim,
            scale,
            sliding_window: None,
            softcap: None,
            qkv: QkvProjection::Fused {
                qkv_proj: load_matrix_transposed(
                    &ctx,
                    source,
                    &format!("{lp}.attn.c_attn.weight"),
                )?,
                qkv_bias: load_opt_vec(&ctx, source, &format!("{lp}.attn.c_attn.bias"))?,
                interleaved: false,
            },
            q_norm: None,
            k_norm: None,
            qk_silu: false,
            q_map: None,
            v_norm: None,
            rope: None,
            attn_gate: None,
            o_proj: load_matrix_transposed(&ctx, source, &format!("{lp}.attn.c_proj.weight"))?,
            o_bias: load_opt_vec(&ctx, source, &format!("{lp}.attn.c_proj.bias"))?,
            kv_shared_source: None,
        }));

        let mlp = MlpLayer::DenseUngated {
            fc_proj: load_matrix_transposed(&ctx, source, &format!("{lp}.mlp.c_fc.weight"))?,
            fc_bias: load_opt_vec(&ctx, source, &format!("{lp}.mlp.c_fc.bias"))?,
            out_proj: load_matrix_transposed(&ctx, source, &format!("{lp}.mlp.c_proj.weight"))?,
            out_bias: load_opt_vec(&ctx, source, &format!("{lp}.mlp.c_proj.bias"))?,
            inter_dim,
            act,
        };

        blocks.push(DecoderBlock {
            n1: Some(NormLayer::LayerNorm {
                weight: load_vec(&ctx, source, &format!("{lp}.ln_1.weight"))?,
                bias: load_opt_vec(&ctx, source, &format!("{lp}.ln_1.bias"))?,
                eps: cfg.layer_norm_epsilon,
            }),
            post1: None,
            n2: Some(NormLayer::LayerNorm {
                weight: load_vec(&ctx, source, &format!("{lp}.ln_2.weight"))?,
                bias: load_opt_vec(&ctx, source, &format!("{lp}.ln_2.bias"))?,
                eps: cfg.layer_norm_epsilon,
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
        model_type: "gpt2".to_owned(),
        num_layers: cfg.n_layer,
        hidden_size: cfg.n_embd,
        intermediate_size: inter_dim,
        num_attention_heads: cfg.n_head,
        num_key_value_heads: cfg.n_head,
        head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.n_positions.max(1024),
    };
    let sites = build_decoder_sites(&info, false, &blocks, None);

    Ok(DecoderModel {
        ops,
        info,
        sites,
        embed_tokens,
        embed_scale: None,
        embed_norm: None,
        pos_embed: Some(pos_embed),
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
