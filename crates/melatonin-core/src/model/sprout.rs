//! Sprout (`stdlogits/sprout-1.1`, reference code `sprout-lm`): bilinear attention over SiLU-gated
//! queries and keys, bilinear Gated DeltaNet between, and block attention residuals.

use std::sync::Arc;

use serde::Deserialize;

use crate::device::GpuContext;
use crate::error::{MelatoninError, Result};
use crate::model::ModelInfo;
use crate::model::decoder::{
    DecoderBlock, DecoderModel, DeltaNetQkv, DeltaNetWeights, GatedAct, MixerLayer, MlpLayer,
    NormLayer, QkvProjection, ResidualRouting, SoftmaxAttnWeights, build_decoder_sites,
    detect_prefix, load_conv1d_weight, load_matrix, load_scalar_f32, load_vec,
};
use crate::ops::Ops;
use crate::ops::head_map::HeadMap;
use crate::ops::norm::{GateAct, RmsNormMode};
use crate::ops::route::Router;
use crate::tensor::{Matrix, Tensor, WeightDtype};
use crate::weights::WeightSource;

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_four() -> usize {
    4
}
fn default_max_pos() -> usize {
    4096
}
fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct SproutConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    head_dim: usize,
    linear_num_key_heads: usize,
    #[serde(default)]
    linear_num_value_heads: Option<usize>,
    linear_key_head_dim: usize,
    #[serde(default)]
    linear_value_head_dim: Option<usize>,
    #[serde(default = "default_four")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "default_four")]
    routing_block_size: usize,
    #[serde(default = "yes")]
    qk_silu: bool,
    #[serde(default = "yes")]
    qk_bilinear: bool,
    #[serde(default = "yes")]
    gdn_qk_bilinear: bool,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    tie_word_embeddings: bool,
    /// The output projections already hold their branch's gain, as converted weights do.
    #[serde(default)]
    folded_branch_scales: bool,
}

/// An output projection times its branch's gain, so that what a sublayer computes is what it adds.
fn load_scaled_matrix(
    ctx: &GpuContext,
    source: &dyn WeightSource,
    name: &str,
    gain: Option<f32>,
) -> Result<Matrix> {
    let Some(gain) = gain else {
        return load_matrix(ctx, source, name);
    };
    if source.take_preloaded_matrix(name).is_some() {
        return Err(MelatoninError::Unsupported(format!(
            "{name} is on the GPU without its branch scale: convert the weights with folded_branch_scales"
        )));
    }
    let two = |shape: &[usize]| match *shape {
        [rows, cols] => Ok((rows, cols)),
        _ => Err(MelatoninError::WeightLoad(format!(
            "expected 2D matrix for {name}, got {shape:?}"
        ))),
    };
    if source.weight_dtype_of(name) == WeightDtype::Q4F32 {
        let (shape, words, mut scales) = source.load_q4_f32(name)?;
        let (rows, cols) = two(&shape)?;
        scales.iter_mut().for_each(|s| *s *= gain);
        return Matrix::from_q4_f32(ctx, name, rows, cols, &words, &scales);
    }
    let (shape, mut data) = source.load_f32(name)?;
    let (rows, cols) = two(&shape)?;
    data.iter_mut().for_each(|w| *w *= gain);
    match source.weight_dtype_of(name) {
        WeightDtype::F16 => Matrix::from_f32_as_f16(ctx, name, rows, cols, &data),
        _ => Matrix::from_f32(ctx, name, rows, cols, &data),
    }
}

pub fn load_sprout(
    ctx: Arc<GpuContext>,
    source: &dyn WeightSource,
    root_val: &serde_json::Value,
) -> Result<DecoderModel> {
    let cfg: SproutConfig = serde_json::from_value(root_val.clone())?;
    let (d, layers, cell) = (
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.routing_block_size.max(1),
    );
    let n_kv_heads = cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads);
    let eps = cfg.rms_norm_eps;
    let prefix = detect_prefix(source, "embed_tokens.weight")?;
    let ops = Ops::new(Arc::clone(&ctx));

    let vec_of = |name: &str| -> Result<Tensor> { load_vec(&ctx, source, name) };
    let matrix = |name: &str| -> Result<Matrix> { load_matrix(&ctx, source, name) };
    let rms = |weight: Tensor| NormLayer::Rms {
        weight: Some(weight),
        eps,
        mode: RmsNormMode::Standard,
    };
    let map = |name: String, n_heads: usize, dim: usize| -> Result<HeadMap> {
        let (_, maps) = source.load_f32(&name)?;
        HeadMap::new(
            &ctx,
            &name,
            n_heads,
            dim,
            &maps,
            source.preferred_weight_dtype(),
        )
    };
    let router = |name: String, n_sources: usize, norm: &Tensor| -> Result<Router> {
        let bias = vec_of(&format!("{name}.bias"))?;
        if bias.numel() != n_sources {
            return Err(MelatoninError::ShapeMismatch(format!(
                "{name} scores {} sources where the layer has {n_sources}",
                bias.numel()
            )));
        }
        Router::new(
            &ctx,
            &name,
            &vec_of(&format!("{name}.query"))?,
            &bias,
            eps,
            norm,
            eps,
        )
    };

    let embed_tokens = matrix(&format!("{prefix}embed_tokens.weight"))?;
    let lm_head = if cfg.tie_word_embeddings || !source.contains("lm_head.weight") {
        embed_tokens.clone()
    } else {
        matrix("lm_head.weight")?
    };
    let norm_final = vec_of(&format!("{prefix}norm.weight"))?;

    let branch = (2.0 / layers as f32).sqrt();
    let mut blocks = Vec::with_capacity(layers);
    let mut routing = ResidualRouting {
        cell_layers: cell,
        attn: Vec::with_capacity(layers),
        mlp: Vec::with_capacity(layers),
        readout: router(
            format!("{prefix}readout_router"),
            1 + layers.div_ceil(cell),
            &norm_final,
        )?,
    };
    for l in 0..layers {
        let lp = format!("{prefix}layers.{l}");
        let gain = |name: &str| -> Result<Option<f32>> {
            if cfg.folded_branch_scales {
                return Ok(None);
            }
            Ok(Some(
                branch * load_scalar_f32(source, &format!("{lp}.{name}"))?,
            ))
        };
        let n1 = vec_of(&format!("{lp}.input_layernorm.weight"))?;
        let n2 = vec_of(&format!("{lp}.post_attention_layernorm.weight"))?;

        // The embedding, the closed cells, and the running one unless a cell opens here.
        let closed = 1 + l / cell;
        routing.attn.push(if l == 0 {
            None
        } else {
            Some(router(
                format!("{lp}.attn_router"),
                closed + usize::from(!l.is_multiple_of(cell)),
                &n1,
            )?)
        });
        routing
            .mlp
            .push(router(format!("{lp}.mlp_router"), closed + 1, &n2)?);

        let full = match cfg.layer_types.get(l) {
            Some(kind) => kind == "full_attention",
            None => (l + 1).is_multiple_of(cell),
        };
        let mixer = if full {
            let mp = format!("{lp}.self_attn");
            MixerLayer::SoftmaxAttn(Box::new(SoftmaxAttnWeights {
                n_heads: cfg.num_attention_heads,
                n_kv_heads,
                head_dim: cfg.head_dim,
                scale: (cfg.head_dim as f32).powf(-0.5),
                sliding_window: None,
                softcap: None,
                qkv: QkvProjection::Separate {
                    q_proj: matrix(&format!("{mp}.q_proj.weight"))?,
                    q_bias: None,
                    k_proj: Some(matrix(&format!("{mp}.k_proj.weight"))?),
                    k_bias: None,
                    v_proj: Some(matrix(&format!("{mp}.v_proj.weight"))?),
                    v_bias: None,
                    q_has_gate: false,
                    k_eq_v: false,
                },
                qk_silu: cfg.qk_silu,
                q_norm: Some((rms(vec_of(&format!("{mp}.q_norm.weight"))?), false)),
                k_norm: Some((
                    NormLayer::Rms {
                        weight: None,
                        eps,
                        mode: RmsNormMode::Weightless,
                    },
                    false,
                )),
                v_norm: None,
                q_map: if cfg.qk_bilinear {
                    Some(map(
                        format!("{mp}.qk_bilinear"),
                        cfg.num_attention_heads,
                        cfg.head_dim,
                    )?)
                } else {
                    None
                },
                rope: None,
                attn_gate: Some(matrix(&format!("{mp}.attn_gate.weight"))?),
                o_proj: load_scaled_matrix(
                    &ctx,
                    source,
                    &format!("{mp}.o_proj.weight"),
                    gain("attn_scale")?,
                )?,
                o_bias: None,
                kv_shared_source: None,
            }))
        } else {
            let mp = format!("{lp}.linear_attn");
            MixerLayer::GatedDeltaNet(Box::new(DeltaNetWeights {
                n_k_heads: cfg.linear_num_key_heads,
                n_v_heads: cfg
                    .linear_num_value_heads
                    .unwrap_or(cfg.linear_num_key_heads),
                d_k: cfg.linear_key_head_dim,
                d_v: cfg.linear_value_head_dim.unwrap_or(cfg.linear_key_head_dim),
                conv_kernel_size: cfg.linear_conv_kernel_dim,
                beta_scale: 2.0,
                qkv: DeltaNetQkv::joined(
                    &ctx,
                    &format!("{mp}.qkv"),
                    matrix(&format!("{mp}.q_proj.weight"))?,
                    matrix(&format!("{mp}.k_proj.weight"))?,
                    matrix(&format!("{mp}.v_proj.weight"))?,
                ),
                conv_weight: load_conv1d_weight(&ctx, source, &format!("{mp}.conv1d.weight"))?,
                q_map: if cfg.gdn_qk_bilinear {
                    Some(map(
                        format!("{mp}.qk_bilinear"),
                        cfg.linear_num_key_heads,
                        cfg.linear_key_head_dim,
                    )?)
                } else {
                    None
                },
                in_proj_z: matrix(&format!("{mp}.g_proj.weight"))?,
                gate_act: GateAct::Sigmoid,
                in_proj_a: matrix(&format!("{mp}.a_proj.weight"))?,
                in_proj_b: matrix(&format!("{mp}.b_proj.weight"))?,
                a_log: vec_of(&format!("{mp}.A_log"))?,
                dt_bias: vec_of(&format!("{mp}.dt_bias"))?,
                o_norm_weight: vec_of(&format!("{mp}.o_norm.weight"))?,
                o_norm_eps: eps,
                out_proj: load_scaled_matrix(
                    &ctx,
                    source,
                    &format!("{mp}.o_proj.weight"),
                    gain("attn_scale")?,
                )?,
            }))
        };

        blocks.push(DecoderBlock {
            n1: Some(rms(n1)),
            post1: None,
            n2: Some(rms(n2)),
            post2: None,
            parallel_residual: false,
            mixer,
            mlp: MlpLayer::DenseGated {
                gate_proj: matrix(&format!("{lp}.mlp.gate_proj.weight"))?,
                up_proj: matrix(&format!("{lp}.mlp.up_proj.weight"))?,
                down_proj: load_scaled_matrix(
                    &ctx,
                    source,
                    &format!("{lp}.mlp.down_proj.weight"),
                    gain("mlp_scale")?,
                )?,
                inter_dim: cfg.intermediate_size,
                act: GatedAct::Silu,
            },
            ple: None,
            layer_scalar: None,
        });
    }

    let info = ModelInfo {
        model_type: "sprout".to_owned(),
        num_layers: layers,
        hidden_size: d,
        intermediate_size: cfg.intermediate_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: n_kv_heads,
        head_dim: cfg.head_dim,
        vocab_size: cfg.vocab_size,
        max_position_embeddings: cfg.max_position_embeddings,
    };
    let sites = build_decoder_sites(&info, false, &blocks, Some(&routing));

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
        routing: Some(routing),
        norm_final: rms(norm_final),
        lm_head,
        final_logit_softcapping: None,
        fast_path: std::sync::atomic::AtomicBool::new(false),
        unique_id: crate::model::next_model_id(),
    })
}
