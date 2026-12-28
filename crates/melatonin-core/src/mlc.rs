//! Loader for published MLC-LLM `q4f32_1` checkpoints (`mlc-chat-config.json`, `tensor-cache.json`,
//! and `params_shard_*.bin`) shared across native (`MlcDir`) and browser WASM (`WasmWeightBuilder`).

use half::f16;

use crate::error::{MelatoninError, Result};
use crate::tensor::Matrix;

/// Metadata extracted from `mlc-chat-config.json` needed to map and split MLC tensors onto
/// canonical Hugging Face names without dequantizing.
#[derive(Debug, Clone)]
pub struct MlcModelMeta {
    pub architecture: String,
    pub quantization: String,
    pub source_prefix: String,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
}

impl MlcModelMeta {
    /// Output row count for `q_proj` inside a fused `self_attn.c_attn` matrix.
    pub fn q_proj_width(&self) -> usize {
        let mult = if self.architecture == "qwen3_5" { 2 } else { 1 };
        mult * self.num_attention_heads * self.head_dim
    }

    /// Output row count for each of `k_proj` and `v_proj`.
    pub fn kv_proj_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Map a direct (non-quantized) MLC tensor name onto its canonical HF name.
    pub fn map_direct_name(&self, mlc_name: &str) -> String {
        let stripped = mlc_name
            .strip_prefix(&self.source_prefix)
            .unwrap_or(mlc_name);
        if let Some(stem) = stripped.strip_suffix(".conv1d_weight") {
            format!("{stem}.conv1d.weight")
        } else {
            stripped.to_owned()
        }
    }

    /// Resolve an MLC quantized matrix base name (without `.q_weight`/`.q_scale`) into one or more
    /// `(canonical_hf_name, row_start, row_count)` slices.
    pub fn resolve_q4_splits(
        &self,
        mlc_base: &str,
        total_rows: usize,
        cols: usize,
    ) -> Result<Vec<(String, usize, usize)>> {
        let stripped = mlc_base
            .strip_prefix(&self.source_prefix)
            .unwrap_or(mlc_base);

        if let Some(attn_prefix) = stripped.strip_suffix(".c_attn") {
            let q_w = self.q_proj_width();
            let kv_w = self.kv_proj_width();
            let expected = q_w + 2 * kv_w;
            if total_rows != expected || cols != self.hidden_size {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "MLC fused c_attn '{mlc_base}' shape [{total_rows}, {cols}] != [{expected}, {}]",
                    self.hidden_size
                )));
            }
            return Ok(vec![
                (format!("{attn_prefix}.q_proj.weight"), 0, q_w),
                (format!("{attn_prefix}.k_proj.weight"), q_w, kv_w),
                (format!("{attn_prefix}.v_proj.weight"), q_w + kv_w, kv_w),
            ]);
        }

        if let Some(mlp_prefix) = stripped.strip_suffix(".gate_up_proj") {
            let inter = self.intermediate_size;
            let expected = 2 * inter;
            if total_rows != expected || cols != self.hidden_size {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "MLC fused gate_up_proj '{mlc_base}' shape [{total_rows}, {cols}] != [{expected}, {}]",
                    self.hidden_size
                )));
            }
            return Ok(vec![
                (format!("{mlp_prefix}.gate_proj.weight"), 0, inter),
                (format!("{mlp_prefix}.up_proj.weight"), inter, inter),
            ]);
        }

        Ok(vec![(format!("{stripped}.weight"), 0, total_rows)])
    }
}

fn req_usize(obj: &serde_json::Value, key: &str) -> Result<usize> {
    obj.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| MelatoninError::Config(format!("mlc-chat-config.json missing '{key}'")))
}

fn opt_usize(obj: &serde_json::Value, key: &str) -> Option<usize> {
    obj.get(key).and_then(|v| v.as_u64()).map(|v| v as usize)
}

fn opt_f64(obj: &serde_json::Value, key: &str) -> Option<f64> {
    obj.get(key).and_then(|v| v.as_f64())
}

/// Normalize an MLC `mlc-chat-config.json` into a standard Hugging Face-compatible `config.json`
/// string understood by `LoadedModel::load`, plus `MlcModelMeta` for tensor mapping & splitting.
pub fn normalize_mlc_config(mlc_chat_config_json: &str) -> Result<(String, MlcModelMeta)> {
    let chat: serde_json::Value = serde_json::from_str(mlc_chat_config_json)?;
    let arch = chat
        .get("model_type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| MelatoninError::Config("mlc-chat-config.json missing 'model_type'".into()))?
        .to_owned();
    let quant = chat
        .get("quantization")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            MelatoninError::Config("mlc-chat-config.json missing 'quantization'".into())
        })?
        .to_owned();
    if quant != "q4f32_1" {
        return Err(MelatoninError::Unsupported(format!(
            "unsupported MLC quantization '{quant}' (melatonin currently supports 'q4f32_1')"
        )));
    }
    let raw_cfg = chat.get("model_config").ok_or_else(|| {
        MelatoninError::Config("mlc-chat-config.json missing 'model_config'".into())
    })?;

    match arch.as_str() {
        "qwen3" => {
            let vocab_size = opt_usize(raw_cfg, "vocab_size")
                .or_else(|| opt_usize(&chat, "vocab_size"))
                .ok_or_else(|| MelatoninError::Config("missing vocab_size".into()))?;
            let hidden_size = req_usize(raw_cfg, "hidden_size")?;
            let intermediate_size = req_usize(raw_cfg, "intermediate_size")?;
            let num_hidden_layers = req_usize(raw_cfg, "num_hidden_layers")?;
            let num_attention_heads = req_usize(raw_cfg, "num_attention_heads")?;
            let num_key_value_heads = req_usize(raw_cfg, "num_key_value_heads")?;
            let head_dim =
                opt_usize(raw_cfg, "head_dim").unwrap_or(hidden_size / num_attention_heads);
            let max_pos = opt_usize(raw_cfg, "context_window_size")
                .or_else(|| opt_usize(&chat, "context_window_size"))
                .unwrap_or(4096);
            let rms_norm_eps = opt_f64(raw_cfg, "rms_norm_eps").unwrap_or(1e-6);
            let rope_theta = opt_f64(raw_cfg, "rope_theta").unwrap_or(1_000_000.0);
            let attention_bias = raw_cfg
                .get("attention_bias")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tie_word_embeddings = raw_cfg
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);

            let normalized = serde_json::json!({
                "model_type": "qwen3",
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "rms_norm_eps": rms_norm_eps,
                "rope_theta": rope_theta,
                "max_position_embeddings": max_pos,
                "attention_bias": attention_bias,
                "tie_word_embeddings": tie_word_embeddings,
            });
            let meta = MlcModelMeta {
                architecture: arch,
                quantization: quant,
                source_prefix: String::new(),
                hidden_size,
                head_dim,
                num_attention_heads,
                num_key_value_heads,
                intermediate_size,
                num_hidden_layers,
                full_attention_interval: 1,
            };
            Ok((serde_json::to_string(&normalized)?, meta))
        }
        "gemma3_text" => {
            let text_cfg = raw_cfg.get("text_config").ok_or_else(|| {
                MelatoninError::Config("Gemma 3 mlc-chat-config.json missing 'text_config'".into())
            })?;
            let kwargs = text_cfg.get("kwargs");
            let vocab_size = opt_usize(raw_cfg, "vocab_size")
                .or_else(|| opt_usize(text_cfg, "vocab_size"))
                .or_else(|| opt_usize(&chat, "vocab_size"))
                .ok_or_else(|| MelatoninError::Config("missing vocab_size".into()))?;
            let hidden_size = req_usize(text_cfg, "hidden_size")?;
            let intermediate_size = req_usize(text_cfg, "intermediate_size")?;
            let num_hidden_layers = req_usize(text_cfg, "num_hidden_layers")?;
            let num_attention_heads = req_usize(text_cfg, "num_attention_heads")?;
            let num_key_value_heads = req_usize(text_cfg, "num_key_value_heads")?;
            let head_dim =
                opt_usize(text_cfg, "head_dim").unwrap_or(hidden_size / num_attention_heads);
            let max_pos = opt_usize(raw_cfg, "context_window_size")
                .or_else(|| opt_usize(text_cfg, "context_window_size"))
                .or_else(|| opt_usize(&chat, "context_window_size"))
                .unwrap_or(4096);
            let rms_norm_eps = opt_f64(text_cfg, "rms_norm_eps").unwrap_or(1e-6);
            let attention_bias = text_cfg
                .get("attention_bias")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let query_pre_attn_scalar =
                opt_f64(text_cfg, "query_pre_attn_scalar").unwrap_or(head_dim as f64);
            let sliding_window = opt_usize(text_cfg, "sliding_window_size")
                .or_else(|| opt_usize(text_cfg, "sliding_window"))
                .or_else(|| kwargs.and_then(|k| opt_usize(k, "sliding_window")));
            let final_logit_softcapping = text_cfg
                .get("final_logit_softcapping")
                .and_then(|v| v.as_f64())
                .or_else(|| {
                    kwargs.and_then(|k| k.get("final_logit_softcapping").and_then(|v| v.as_f64()))
                });

            let layer_types: Vec<String> = kwargs
                .and_then(|k| k.get("layer_types"))
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == num_hidden_layers)
                .map(|a| {
                    a.iter()
                        .map(|s| s.as_str().unwrap_or("sliding_attention").to_owned())
                        .collect()
                })
                .unwrap_or_else(|| {
                    let pattern = opt_usize(text_cfg, "sliding_window_pattern")
                        .or_else(|| kwargs.and_then(|k| opt_usize(k, "sliding_window_pattern")))
                        .or_else(|| kwargs.and_then(|k| opt_usize(k, "_sliding_window_pattern")))
                        .unwrap_or(6);
                    (0..num_hidden_layers)
                        .map(|l| {
                            if (l + 1).is_multiple_of(pattern) {
                                "full_attention".to_owned()
                            } else {
                                "sliding_attention".to_owned()
                            }
                        })
                        .collect()
                });

            let rope_theta = opt_f64(text_cfg, "position_embedding_base").unwrap_or(1_000_000.0);
            let rope_local_base_freq = opt_f64(text_cfg, "rope_local_base_freq")
                .or_else(|| kwargs.and_then(|k| opt_f64(k, "rope_local_base_freq")))
                .unwrap_or(10_000.0);
            let rope_scaling = text_cfg
                .get("rope_scaling")
                .filter(|v| !v.is_null())
                .or_else(|| {
                    kwargs
                        .and_then(|k| k.get("rope_scaling"))
                        .filter(|v| !v.is_null())
                })
                .cloned();

            let mut full_rope = serde_json::json!({
                "rope_type": "default",
                "rope_theta": rope_theta,
            });
            if let Some(serde_json::Value::Object(map)) = rope_scaling.as_ref()
                && let serde_json::Value::Object(dst) = &mut full_rope
            {
                for (k, v) in map {
                    dst.insert(k.clone(), v.clone());
                }
            }

            let normalized = serde_json::json!({
                "model_type": "gemma3_text",
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "rms_norm_eps": rms_norm_eps,
                "max_position_embeddings": max_pos,
                "attention_bias": attention_bias,
                "tie_word_embeddings": true,
                "layer_types": layer_types,
                "sliding_window": sliding_window,
                "query_pre_attn_scalar": query_pre_attn_scalar,
                "final_logit_softcapping": final_logit_softcapping,
                "rope_theta": rope_theta,
                "rope_local_base_freq": rope_local_base_freq,
                "rope_scaling": rope_scaling,
                "rope_parameters": {
                    "full_attention": full_rope,
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": rope_local_base_freq,
                    }
                },
                "mlc_norms_pre_offset": true,
            });
            let meta = MlcModelMeta {
                architecture: arch,
                quantization: quant,
                source_prefix: "language_model.".to_owned(),
                hidden_size,
                head_dim,
                num_attention_heads,
                num_key_value_heads,
                intermediate_size,
                num_hidden_layers,
                full_attention_interval: 6,
            };
            Ok((serde_json::to_string(&normalized)?, meta))
        }
        "qwen3_5" => {
            let vocab_size = opt_usize(raw_cfg, "vocab_size")
                .or_else(|| opt_usize(&chat, "vocab_size"))
                .ok_or_else(|| MelatoninError::Config("missing vocab_size".into()))?;
            let hidden_size = req_usize(raw_cfg, "hidden_size")?;
            let intermediate_size = req_usize(raw_cfg, "intermediate_size")?;
            let num_hidden_layers = req_usize(raw_cfg, "num_hidden_layers")?;
            let num_attention_heads = req_usize(raw_cfg, "num_attention_heads")?;
            let num_key_value_heads = req_usize(raw_cfg, "num_key_value_heads")?;
            let head_dim =
                opt_usize(raw_cfg, "head_dim").unwrap_or(hidden_size / num_attention_heads);
            let max_pos = opt_usize(raw_cfg, "context_window_size")
                .or_else(|| opt_usize(&chat, "context_window_size"))
                .unwrap_or(2048);
            let rms_norm_eps = opt_f64(raw_cfg, "rms_norm_eps").unwrap_or(1e-6);
            let attention_bias = raw_cfg
                .get("attention_bias")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tie_word_embeddings = raw_cfg
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let interval = opt_usize(raw_cfg, "full_attention_interval").unwrap_or(4);
            let layer_types: Vec<String> = (0..num_hidden_layers)
                .map(|l| {
                    if (l + 1).is_multiple_of(interval) {
                        "full_attention".to_owned()
                    } else {
                        "linear_attention".to_owned()
                    }
                })
                .collect();
            let rope_theta = opt_f64(raw_cfg, "rope_theta").unwrap_or(10_000_000.0);
            let partial_rotary_factor = opt_f64(raw_cfg, "partial_rotary_factor").unwrap_or(0.25);
            let linear_conv_kernel_dim = opt_usize(raw_cfg, "linear_conv_kernel_dim").unwrap_or(4);
            let linear_key_head_dim = opt_usize(raw_cfg, "linear_key_head_dim").unwrap_or(128);
            let linear_value_head_dim = opt_usize(raw_cfg, "linear_value_head_dim").unwrap_or(128);
            let linear_num_key_heads = opt_usize(raw_cfg, "linear_num_key_heads").unwrap_or(16);
            let linear_num_value_heads = opt_usize(raw_cfg, "linear_num_value_heads").unwrap_or(16);

            let normalized = serde_json::json!({
                "model_type": "qwen3_5",
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "rms_norm_eps": rms_norm_eps,
                "max_position_embeddings": max_pos,
                "attention_bias": attention_bias,
                "tie_word_embeddings": tie_word_embeddings,
                "layer_types": layer_types,
                "linear_conv_kernel_dim": linear_conv_kernel_dim,
                "linear_key_head_dim": linear_key_head_dim,
                "linear_value_head_dim": linear_value_head_dim,
                "linear_num_key_heads": linear_num_key_heads,
                "linear_num_value_heads": linear_num_value_heads,
                "rope_theta": rope_theta,
                "partial_rotary_factor": partial_rotary_factor,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": rope_theta,
                    "partial_rotary_factor": partial_rotary_factor,
                },
                "mlc_norms_pre_offset": true,
            });
            let meta = MlcModelMeta {
                architecture: arch,
                quantization: quant,
                source_prefix: String::new(),
                hidden_size,
                head_dim,
                num_attention_heads,
                num_key_value_heads,
                intermediate_size,
                num_hidden_layers,
                full_attention_interval: interval,
            };
            Ok((serde_json::to_string(&normalized)?, meta))
        }
        // MLC-LLM has neither: their files keep the Hugging Face config and names as they are.
        "olmicro" | "sprout" => {
            let hidden_size = req_usize(raw_cfg, "hidden_size")?;
            let num_attention_heads = req_usize(raw_cfg, "num_attention_heads")?;
            let meta = MlcModelMeta {
                architecture: arch,
                quantization: quant,
                source_prefix: String::new(),
                hidden_size,
                head_dim: opt_usize(raw_cfg, "head_dim")
                    .unwrap_or(hidden_size / num_attention_heads),
                num_attention_heads,
                num_key_value_heads: opt_usize(raw_cfg, "num_key_value_heads")
                    .unwrap_or(num_attention_heads),
                intermediate_size: req_usize(raw_cfg, "intermediate_size")?,
                num_hidden_layers: req_usize(raw_cfg, "num_hidden_layers")?,
                full_attention_interval: 0,
            };
            Ok((serde_json::to_string(raw_cfg)?, meta))
        }
        other => Err(MelatoninError::Unsupported(format!(
            "unsupported MLC architecture '{other}' (expected 'qwen3', 'gemma3_text', 'qwen3_5', 'olmicro', or 'sprout')"
        ))),
    }
}

/// Decode raw MLC tensor bytes into `Vec<f32>`, supporting `"raw"` (`float32`, `float16`) and
/// `"f32-to-bf16"` (`float32` stored as 16-bit bfloat16 words, unpacked via `u32 << 16`).
pub fn decode_mlc_f32_bytes(name: &str, dtype: &str, format: &str, raw: &[u8]) -> Result<Vec<f32>> {
    match (dtype, format) {
        ("float32", "raw") => {
            if !raw.len().is_multiple_of(4) {
                return Err(MelatoninError::WeightLoad(format!(
                    "MLC float32 tensor '{name}' byte len {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        }
        ("float32", "f32-to-bf16") => {
            if !raw.len().is_multiple_of(2) {
                return Err(MelatoninError::WeightLoad(format!(
                    "MLC f32-to-bf16 tensor '{name}' byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                .collect())
        }
        ("float16", "raw") => {
            if !raw.len().is_multiple_of(2) {
                return Err(MelatoninError::WeightLoad(format!(
                    "MLC float16 tensor '{name}' byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect())
        }
        _ => Err(MelatoninError::WeightLoad(format!(
            "MLC tensor '{name}' has unsupported (dtype={dtype}, format={format})"
        ))),
    }
}

/// Decode raw MLC `uint32` bytes into `Vec<u32>`.
pub fn decode_mlc_u32_bytes(name: &str, raw: &[u8]) -> Result<Vec<u32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(MelatoninError::WeightLoad(format!(
            "MLC uint32 tensor '{name}' byte len {} not divisible by 4",
            raw.len()
        )));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect())
}

/// Upload an MLC Q4 `(q_weight, q_scale)` pair into GPU `Matrix` handle(s), splitting fused
/// `c_attn` and `gate_up_proj` matrices along row boundaries without dequantizing.
#[allow(clippy::too_many_arguments)]
pub fn upload_mlc_q4_pair(
    ctx: &crate::device::GpuContext,
    meta: &MlcModelMeta,
    mlc_base: &str,
    total_rows: usize,
    cols: usize,
    q_weight_raw: &[u8],
    q_scale_raw: &[u8],
    scale_dtype: &str,
    scale_format: &str,
) -> Result<Vec<(String, Matrix)>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 tensor '{mlc_base}' cols {cols} must be a positive multiple of 32"
        )));
    }
    let row_weight_bytes = (cols / 8) * 4;
    let k_groups = cols / 32;
    if q_weight_raw.len() != total_rows * row_weight_bytes {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 weight '{mlc_base}' shape [{total_rows}, {cols}] expects {} bytes, got {}",
            total_rows * row_weight_bytes,
            q_weight_raw.len()
        )));
    }
    let q_scales = decode_mlc_f32_bytes(
        &format!("{mlc_base}.q_scale"),
        scale_dtype,
        scale_format,
        q_scale_raw,
    )?;
    if q_scales.len() != total_rows * k_groups {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 scale '{mlc_base}' shape [{total_rows}, {cols}] expects {} scales, got {}",
            total_rows * k_groups,
            q_scales.len()
        )));
    }

    let splits = meta.resolve_q4_splits(mlc_base, total_rows, cols)?;
    let mut out = Vec::with_capacity(splits.len());
    for (target_name, row_start, row_count) in splits {
        let w_slice =
            &q_weight_raw[row_start * row_weight_bytes..(row_start + row_count) * row_weight_bytes];
        let s_slice = &q_scales[row_start * k_groups..(row_start + row_count) * k_groups];
        let mat = Matrix::from_q4_f32_bytes(ctx, &target_name, row_count, cols, w_slice, s_slice)?;
        out.push((target_name, mat));
    }
    Ok(out)
}

/// Pure-CPU counterpart to [`upload_mlc_q4_pair`]: validates and splits a fused MLC Q4
/// `(q_weight, q_scale)` pair into `(canonical_name, [rows, cols], words, scales)` tuples
/// without requiring a WebGPU device.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn decode_mlc_q4_pair_cpu(
    meta: &MlcModelMeta,
    mlc_base: &str,
    total_rows: usize,
    cols: usize,
    q_weight_raw: &[u8],
    q_scale_raw: &[u8],
    scale_dtype: &str,
    scale_format: &str,
) -> Result<Vec<(String, Vec<usize>, Vec<u32>, Vec<f32>)>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 tensor '{mlc_base}' cols {cols} must be a positive multiple of 32"
        )));
    }
    let row_words = cols / 8;
    let row_weight_bytes = row_words * 4;
    let k_groups = cols / 32;
    if q_weight_raw.len() != total_rows * row_weight_bytes {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 weight '{mlc_base}' shape [{total_rows}, {cols}] expects {} bytes, got {}",
            total_rows * row_weight_bytes,
            q_weight_raw.len()
        )));
    }
    let q_scales = decode_mlc_f32_bytes(
        &format!("{mlc_base}.q_scale"),
        scale_dtype,
        scale_format,
        q_scale_raw,
    )?;
    if q_scales.len() != total_rows * k_groups {
        return Err(MelatoninError::ShapeMismatch(format!(
            "MLC q4 scale '{mlc_base}' shape [{total_rows}, {cols}] expects {} scales, got {}",
            total_rows * k_groups,
            q_scales.len()
        )));
    }

    let splits = meta.resolve_q4_splits(mlc_base, total_rows, cols)?;
    let mut out = Vec::with_capacity(splits.len());
    for (target_name, row_start, row_count) in splits {
        let w_bytes =
            &q_weight_raw[row_start * row_weight_bytes..(row_start + row_count) * row_weight_bytes];
        let words = decode_mlc_u32_bytes(&target_name, w_bytes)?;
        let scales = q_scales[row_start * k_groups..(row_start + row_count) * k_groups].to_vec();
        out.push((target_name, vec![row_count, cols], words, scales));
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use crate::tensor::{WeightDtype, dequantize_q4_f32_cpu};
    use crate::weights::WeightSource;
    use memmap2::Mmap;
    use serde::Deserialize;
    use std::collections::HashMap;
    use std::fs::File;
    use std::path::Path;

    #[derive(Deserialize)]
    struct MlcTensorCacheFile {
        metadata: MlcCacheMetadata,
        records: Vec<MlcShardRecord>,
    }

    #[derive(Deserialize)]
    struct MlcCacheMetadata {
        #[serde(rename = "ParamSize")]
        param_size: usize,
    }

    #[derive(Deserialize)]
    struct MlcShardRecord {
        #[serde(rename = "dataPath")]
        data_path: String,
        nbytes: u64,
        records: Vec<MlcTensorRecord>,
    }

    #[derive(Clone, Deserialize)]
    struct MlcTensorRecord {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        #[serde(default = "default_raw")]
        format: String,
        #[serde(rename = "byteOffset")]
        byte_offset: u64,
        nbytes: u64,
    }

    fn default_raw() -> String {
        "raw".to_owned()
    }

    enum MappedEntry {
        Direct {
            shard_idx: usize,
            rec: MlcTensorRecord,
        },
        Q4 {
            w_shard: usize,
            w_rec: MlcTensorRecord,
            s_shard: usize,
            s_rec: MlcTensorRecord,
            row_start: usize,
            row_count: usize,
            cols: usize,
        },
    }

    /// Memory-mapped local MLC `q4f32_1` checkpoint directory (`mlc-chat-config.json` +
    /// `tensor-cache.json` + `params_shard_*.bin`).
    pub struct MlcDir {
        config_json: String,
        mmaps: Vec<Mmap>,
        entries: HashMap<String, MappedEntry>,
        weight_dtype: WeightDtype,
    }

    impl MlcDir {
        pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
            let dir = dir.as_ref();
            let chat_raw = std::fs::read_to_string(dir.join("mlc-chat-config.json"))?;
            let (config_json, meta) = normalize_mlc_config(&chat_raw)?;

            let cache_raw = std::fs::read_to_string(dir.join("tensor-cache.json"))?;
            let cache: MlcTensorCacheFile = serde_json::from_str(&cache_raw)?;

            let mut mmaps = Vec::with_capacity(cache.records.len());
            let mut raw_records: HashMap<String, (usize, MlcTensorRecord)> = HashMap::new();

            for (shard_idx, shard) in cache.records.into_iter().enumerate() {
                let path = dir.join(&shard.data_path);
                let file = File::open(&path).map_err(|e| {
                    MelatoninError::WeightLoad(format!("missing MLC shard {}: {e}", path.display()))
                })?;
                let actual_len = file.metadata()?.len();
                if actual_len != shard.nbytes {
                    return Err(MelatoninError::WeightLoad(format!(
                        "MLC shard {} size mismatch: actual {actual_len} != manifest {}",
                        path.display(),
                        shard.nbytes
                    )));
                }
                // SAFETY: checkpoint shards are read-only while mapped.
                let mmap = unsafe { Mmap::map(&file)? };
                for rec in shard.records {
                    let end = rec.byte_offset.checked_add(rec.nbytes).ok_or_else(|| {
                        MelatoninError::WeightLoad(format!(
                            "MLC tensor '{}' byte extent overflow",
                            rec.name
                        ))
                    })?;
                    if end > shard.nbytes {
                        return Err(MelatoninError::WeightLoad(format!(
                            "MLC tensor '{}' extent [{}, {}) exceeds shard length {}",
                            rec.name, rec.byte_offset, end, shard.nbytes
                        )));
                    }
                    if raw_records.contains_key(&rec.name) {
                        return Err(MelatoninError::WeightLoad(format!(
                            "MLC tensor-cache.json repeats tensor '{}'",
                            rec.name
                        )));
                    }
                    raw_records.insert(rec.name.clone(), (shard_idx, rec));
                }
                mmaps.push(mmap);
            }

            if raw_records.len() != cache.metadata.param_size {
                return Err(MelatoninError::WeightLoad(format!(
                    "MLC tensor-cache.json ParamSize {} != parsed record count {}",
                    cache.metadata.param_size,
                    raw_records.len()
                )));
            }

            let mut entries = HashMap::new();
            let mut q_bases: Vec<String> = Vec::new();
            for (name, (shard_idx, rec)) in &raw_records {
                if let Some(base) = name.strip_suffix(".q_weight") {
                    q_bases.push(base.to_owned());
                } else if name.ends_with(".q_scale") {
                    continue;
                } else {
                    let mapped = meta.map_direct_name(name);
                    entries.insert(
                        mapped,
                        MappedEntry::Direct {
                            shard_idx: *shard_idx,
                            rec: rec.clone(),
                        },
                    );
                }
            }

            for base in q_bases {
                let (w_shard, w_rec) = raw_records[&format!("{base}.q_weight")].clone();
                let (s_shard, s_rec) = raw_records
                    .get(&format!("{base}.q_scale"))
                    .cloned()
                    .ok_or_else(|| {
                        MelatoninError::WeightLoad(format!(
                            "MLC q4 tensor '{base}.q_weight' missing matching '{base}.q_scale'"
                        ))
                    })?;
                if w_rec.shape.len() != 2 || s_rec.shape.len() != 2 {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "MLC q4 tensor '{base}' expected 2D shapes, got w={:?}, s={:?}",
                        w_rec.shape, s_rec.shape
                    )));
                }
                let total_rows = w_rec.shape[0];
                let cols = w_rec.shape[1] * 8;
                if s_rec.shape[0] != total_rows || s_rec.shape[1] * 32 != cols {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "MLC q4 tensor '{base}' incompatible shapes w={:?}, s={:?}",
                        w_rec.shape, s_rec.shape
                    )));
                }
                for (target_name, row_start, row_count) in
                    meta.resolve_q4_splits(&base, total_rows, cols)?
                {
                    entries.insert(
                        target_name,
                        MappedEntry::Q4 {
                            w_shard,
                            w_rec: w_rec.clone(),
                            s_shard,
                            s_rec: s_rec.clone(),
                            row_start,
                            row_count,
                            cols,
                        },
                    );
                }
            }

            Ok(Self {
                config_json,
                mmaps,
                entries,
                weight_dtype: WeightDtype::Q4F32,
            })
        }

        pub fn with_weight_dtype(mut self, dtype: WeightDtype) -> Self {
            self.weight_dtype = dtype;
            self
        }

        fn slice_bytes(&self, shard_idx: usize, rec: &MlcTensorRecord) -> &[u8] {
            let start = rec.byte_offset as usize;
            let end = start + rec.nbytes as usize;
            &self.mmaps[shard_idx][start..end]
        }
    }

    impl WeightSource for MlcDir {
        fn config_json(&self) -> Result<String> {
            Ok(self.config_json.clone())
        }

        fn contains(&self, name: &str) -> bool {
            self.entries.contains_key(name)
        }

        fn tensor_names(&self) -> Vec<String> {
            self.entries.keys().cloned().collect()
        }

        fn preferred_weight_dtype(&self) -> WeightDtype {
            self.weight_dtype
        }

        fn weight_dtype_of(&self, name: &str) -> WeightDtype {
            match (self.weight_dtype, self.entries.get(name)) {
                (WeightDtype::Q4F32, Some(MappedEntry::Direct { .. })) => WeightDtype::F16,
                (dtype, _) => dtype,
            }
        }

        fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            let entry = self
                .entries
                .get(name)
                .ok_or_else(|| MelatoninError::WeightLoad(format!("missing MLC tensor {name}")))?;
            match entry {
                MappedEntry::Direct { shard_idx, rec } => {
                    let raw = self.slice_bytes(*shard_idx, rec);
                    let vals = decode_mlc_f32_bytes(&rec.name, &rec.dtype, &rec.format, raw)?;
                    Ok((rec.shape.clone(), vals))
                }
                MappedEntry::Q4 { .. } => {
                    let (shape, words, scales) = self.load_q4_f32(name)?;
                    let vals = dequantize_q4_f32_cpu(shape[0], shape[1], &words, &scales)?;
                    Ok((shape, vals))
                }
            }
        }

        fn load_q4_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>, Vec<f32>)> {
            let entry = self
                .entries
                .get(name)
                .ok_or_else(|| MelatoninError::WeightLoad(format!("missing MLC tensor {name}")))?;
            match entry {
                MappedEntry::Q4 {
                    w_shard,
                    w_rec,
                    s_shard,
                    s_rec,
                    row_start,
                    row_count,
                    cols,
                } => {
                    let k_words = cols / 8;
                    let k_groups = cols / 32;
                    let w_all = self.slice_bytes(*w_shard, w_rec);
                    let w_byte_start = row_start * k_words * 4;
                    let w_byte_end = (row_start + row_count) * k_words * 4;
                    let words =
                        decode_mlc_u32_bytes(&w_rec.name, &w_all[w_byte_start..w_byte_end])?;

                    let s_all = self.slice_bytes(*s_shard, s_rec);
                    let elem_bytes = if s_rec.dtype == "float32" && s_rec.format == "raw" {
                        4usize
                    } else {
                        2usize
                    };
                    let s_byte_start = row_start * k_groups * elem_bytes;
                    let s_byte_end = (row_start + row_count) * k_groups * elem_bytes;
                    let scales = decode_mlc_f32_bytes(
                        &s_rec.name,
                        &s_rec.dtype,
                        &s_rec.format,
                        &s_all[s_byte_start..s_byte_end],
                    )?;
                    Ok((vec![*row_count, *cols], words, scales))
                }
                MappedEntry::Direct { .. } => Err(MelatoninError::WeightLoad(format!(
                    "MLC tensor '{name}' is not Q4-quantized"
                ))),
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::MlcDir;
