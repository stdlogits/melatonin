pub mod decoder;
pub mod gemma;
pub mod gpt;
pub mod olmo;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_moe;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cache::Session;
use crate::device::GpuContext;
use crate::error::{LoupeError, Result};
use crate::hooks::{ForwardOutput, HookProgram};
use crate::site::SiteDescriptor;
use crate::weights::WeightSource;

/// Basic architectural metadata reported by any loaded model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub model_type: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
}

/// Unified model enum dispatching to concrete architecture implementations.
pub enum LoadedModel {
    Qwen3(Box<qwen3::Qwen3Model>),
    Decoder(Box<decoder::DecoderModel>),
}

impl LoadedModel {
    /// Inspect `config.json` from `source` and load the matching architecture.
    pub fn load(ctx: Arc<GpuContext>, source: &dyn WeightSource) -> Result<Self> {
        let cfg_str = source.config_json()?;
        let val: serde_json::Value = serde_json::from_str(&cfg_str)?;
        let model_type = val
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| LoupeError::Config("config.json missing 'model_type'".into()))?;
        match model_type {
            "qwen3" => Ok(LoadedModel::Qwen3(Box::new(qwen3::Qwen3Model::load(
                ctx, source,
            )?))),
            "qwen3_moe" => Ok(LoadedModel::Decoder(Box::new(qwen3_moe::load_qwen3_moe(
                ctx, source, &val,
            )?))),
            "qwen3_5" | "qwen3_5_text" => Ok(LoadedModel::Decoder(Box::new(
                qwen3_5::load_qwen3_5(ctx, source, &val, false)?,
            ))),
            "qwen3_5_moe" | "qwen3_5_moe_text" => Ok(LoadedModel::Decoder(Box::new(
                qwen3_5::load_qwen3_5(ctx, source, &val, true)?,
            ))),
            "olmicro" => Ok(LoadedModel::Decoder(Box::new(
                olmo::load_olmo_hybrid_or_olmicro(ctx, source, &val, true)?,
            ))),
            "olmo_hybrid" => Ok(LoadedModel::Decoder(Box::new(
                olmo::load_olmo_hybrid_or_olmicro(ctx, source, &val, false)?,
            ))),
            "olmo3" => Ok(LoadedModel::Decoder(Box::new(olmo::load_olmo3(
                ctx, source, &val,
            )?))),
            "gemma3" | "gemma3_text" => Ok(LoadedModel::Decoder(Box::new(gemma::load_gemma3(
                ctx, source, &val,
            )?))),
            "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text" => {
                Ok(LoadedModel::Decoder(Box::new(gemma::load_gemma4(
                    ctx, source, &val,
                )?)))
            }
            "gpt_neox" => Ok(LoadedModel::Decoder(Box::new(gpt::load_gpt_neox(
                ctx, source, &val,
            )?))),
            "gpt2" => Ok(LoadedModel::Decoder(Box::new(gpt::load_gpt2(
                ctx, source, &val,
            )?))),
            other => Err(LoupeError::Unsupported(format!(
                "model_type '{other}' is not implemented"
            ))),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir(ctx: Arc<GpuContext>, dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let source = crate::weights::SafetensorsDir::open(dir)?;
        Self::load(ctx, &source)
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        match self {
            LoadedModel::Qwen3(m) => &m.ops.ctx,
            LoadedModel::Decoder(m) => &m.ops.ctx,
        }
    }

    pub fn info(&self) -> &ModelInfo {
        match self {
            LoadedModel::Qwen3(m) => m.info(),
            LoadedModel::Decoder(m) => m.info(),
        }
    }

    pub fn sites(&self) -> &[SiteDescriptor] {
        match self {
            LoadedModel::Qwen3(m) => m.sites(),
            LoadedModel::Decoder(m) => m.sites(),
        }
    }

    pub fn new_session(&self, batch_size: usize, max_seq: usize) -> Session {
        match self {
            LoadedModel::Qwen3(m) => m.new_session(batch_size, max_seq),
            LoadedModel::Decoder(m) => m.new_session(batch_size, max_seq),
        }
    }

    pub async fn forward_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
    ) -> Result<ForwardOutput> {
        match self {
            LoadedModel::Qwen3(m) => m.forward_async(input_ids, batch_size, session, hooks).await,
            LoadedModel::Decoder(m) => m.forward_async(input_ids, batch_size, session, hooks).await,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
    ) -> Result<ForwardOutput> {
        pollster::block_on(self.forward_async(input_ids, batch_size, session, hooks))
    }

    /// Run prefill followed by `max_new_tokens` greedy decode steps with KV/recurrent caching.
    pub async fn generate_greedy_async(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        hooks: &HookProgram,
    ) -> Result<Vec<u32>> {
        match self {
            LoadedModel::Qwen3(m) => {
                m.generate_greedy_async(prompt_ids, max_new_tokens, hooks)
                    .await
            }
            LoadedModel::Decoder(m) => {
                m.generate_greedy_async(prompt_ids, max_new_tokens, hooks)
                    .await
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn generate_greedy_blocking(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        hooks: &HookProgram,
    ) -> Result<Vec<u32>> {
        pollster::block_on(self.generate_greedy_async(prompt_ids, max_new_tokens, hooks))
    }

    pub fn cached_pipeline_count(&self) -> usize {
        match self {
            LoadedModel::Qwen3(m) => m.ops.kernels.cached_count(),
            LoadedModel::Decoder(m) => m.ops.kernels.cached_count(),
        }
    }
}
