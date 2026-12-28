pub mod decoder;
pub mod gemma;
pub mod gpt;
pub mod olmo;
pub mod qwen3;
pub mod qwen3_5;
pub mod qwen3_moe;
pub mod sprout;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-unique monotonic identifier for a loaded model instance.
pub(crate) fn next_model_id() -> u64 {
    NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed)
}

use serde::{Deserialize, Serialize};

use crate::cache::Session;
use crate::device::GpuContext;
use crate::error::{MelatoninError, Result};
use crate::fast::FastGenerateOptions;
use crate::hooks::{
    ForwardOutput, HookProgram, HostForwardOutput, LogitsMode, PreparedHookProgram,
};
use crate::ops::Ops;
use crate::ops::head_map::HeadMap;
use crate::ops::interp::{
    DOT_SKIP, DotWeight, FootprintReadResult, LensReadResult, MultiLayerLensReadResult,
    ReadRowForm, SaeTopKResult, SaeWeights, SampleParams, SampleResult, TopKLogitsOptions,
    TopKLogitsResult, TopUnitsResult,
};
use crate::site::SiteDescriptor;
#[cfg(not(target_arch = "wasm32"))]
use crate::tensor::WeightDtype;
use crate::tensor::{Matrix, Tensor};
use crate::weights::WeightSource;

/// GPU-resident lens projection matrix (`[d_model, d_model]` or stacked `[num_layers, d_model, d_model]`)
/// created once and reused across `lens_read`, `lens_read_layers`, and `s_lens_footprint` calls
/// without per-call upload.
///
/// ### Matrix orientation
/// Every `[d_model, d_model]` plane is stored row-major in `[out_dim, in_dim]` (PyTorch `nn.Linear`
/// weight) layout and applied as `y = x @ M^T` (row `j` of `M` produces output coordinate `y[j]`).
/// Callers storing a right-multiply matrix `K` for `x @ K` (`[in_dim, out_dim]`, e.g. S-lens pack
/// files) must transpose `K` before passing it here.
#[derive(Clone)]
pub struct LensMatrix {
    matrices: Vec<Matrix>,
    d_model: usize,
}

impl LensMatrix {
    /// Upload one `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` row-major f32
    /// lens matrix onto the GPU.
    pub fn from_f32(ctx: &GpuContext, d_model: usize, data: &[f32]) -> Result<Self> {
        let plane = d_model.checked_mul(d_model).unwrap_or(0);
        if plane == 0 || data.is_empty() || !data.len().is_multiple_of(plane) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "LensMatrix data len {} must be a positive multiple of d_model^2 ({plane})",
                data.len()
            )));
        }
        let num_layers = data.len() / plane;
        let mut matrices = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let slice = &data[l * plane..(l + 1) * plane];
            matrices.push(Matrix::from_f32(
                ctx,
                &format!("lens-matrix-{l}"),
                d_model,
                d_model,
                slice,
            )?);
        }
        Ok(Self { matrices, d_model })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn num_layers(&self) -> usize {
        self.matrices.len()
    }

    pub fn byte_size(&self) -> u64 {
        self.matrices.iter().map(Matrix::byte_size).sum()
    }

    pub fn layer(&self, layer: usize) -> Result<&Matrix> {
        self.matrices.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "LensMatrix layer {layer} out of range (num_layers={})",
                self.matrices.len()
            ))
        })
    }
}

/// A lens matrix is the caller's to free, between calls (wgpu's WebGPU backend does not destroy a
/// dropped buffer, so the page would hold its gigabyte of planes until garbage collection). The
/// last holder of each plane destroys it.
impl Drop for LensMatrix {
    fn drop(&mut self) {
        for chunk in self.matrices.iter().flat_map(|m| &m.chunks) {
            if Arc::strong_count(&chunk.buffer) == 1 {
                chunk.buffer.destroy();
            }
        }
    }
}

/// Static read/write vectors for a set of MLP neurons at one layer (exact dequantized f32).
#[derive(Debug, Clone)]
pub struct NeuronWeights {
    pub d_model: usize,
    /// `[n_ids, d_model]` rows of `gate_proj` (`None` for ungated MLPs).
    pub gate: Option<Vec<f32>>,
    /// `[n_ids, d_model]` rows of `up_proj` (or `fc_proj` for ungated MLPs).
    pub up: Vec<f32>,
    /// `[n_ids, d_model]` write vectors (columns of `down_proj` / `out_proj`).
    pub down: Vec<f32>,
}

/// Static Q/K/V/O weight slices for a set of attention heads at one layer (exact dequantized f32).
#[derive(Debug, Clone)]
pub struct HeadWeights {
    pub head_dim: usize,
    /// Key/query head dimension (`d_k` on DeltaNet, equals `head_dim` on softmax attention).
    pub key_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// `[n_ids, key_dim, d_model]` query projection rows for each head.
    pub q: Vec<f32>,
    /// `[n_ids, key_dim, d_model]` key projection rows for each head's KV group.
    pub k: Vec<f32>,
    /// `[n_ids, head_dim, d_model]` value projection rows for each head's KV group.
    pub v: Vec<f32>,
    /// `[n_ids, head_dim, d_model]` output write columns `W_O^h` transposed to `[head_dim, d_model]`.
    pub o: Vec<f32>,
    /// `[n_ids, key_dim, key_dim]` row-major bilinear maps `B_h`, by which a query meets a key as
    /// `qᵀ B_h k` (empty where queries meet keys channel by channel).
    pub qk_map: Vec<f32>,
}

/// Static read/write vectors for a set of OV attention neurons at one gated layer (exact dequantized f32).
#[derive(Debug, Clone)]
pub struct OvWeights {
    pub head_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// `[n_ids, d_model]` value projection rows (folded with summed conv1d taps on DeltaNet).
    pub value: Vec<f32>,
    /// `[n_ids, d_model]` gate projection rows (`in_proj_z`, `attn_gate`, or `q_proj` gate half).
    pub gate: Vec<f32>,
    /// `[n_ids, d_model]` output write columns of `o_proj` / `out_proj`.
    pub o: Vec<f32>,
}

/// Normalization op family applied at a norm site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

impl NormKind {
    pub fn as_str(self) -> &'static str {
        match self {
            NormKind::RmsNorm => "rms_norm",
            NormKind::LayerNorm => "layer_norm",
        }
    }
}

/// Effective normalization parameters as applied during `forward` (exact f32).
///
/// For zero-centered RMSNorms (Gemma 3/4 and Qwen3.5 safetensors), `weight` already includes
/// the `+ 1.0` offset (`1 + w`). For MLC pre-offset Q4 norms and standard RMSNorms/LayerNorms,
/// `weight` is the stored gain directly. For weightless RMSNorms (Gemma 4 `v_norm`), `weight`
/// is an all-ones vector of length `head_dim`.
#[derive(Debug, Clone)]
pub struct NormWeights {
    pub kind: NormKind,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub eps: f32,
}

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

/// GPU storage memory breakdown tracked by `melatonin` (exact across native and browser).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MemoryStats {
    pub weight_bytes: u64,
    pub session_cache_bytes: u64,
    pub pool_allocated_bytes: u64,
    pub pool_in_use_bytes: u64,
    pub pool_peak_allocated_bytes: u64,
    pub pool_peak_in_use_bytes: u64,
    pub total_peak_gpu_bytes: u64,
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
            .ok_or_else(|| MelatoninError::Config("config.json missing 'model_type'".into()))?;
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
            "sprout" => Ok(LoadedModel::Decoder(Box::new(sprout::load_sprout(
                ctx, source, &val,
            )?))),
            "gemma3" | "gemma3_text" => Ok(LoadedModel::Decoder(Box::new(gemma::load_gemma3(
                ctx, source, &val,
            )?))),
            "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text" => Ok(
                LoadedModel::Decoder(Box::new(gemma::load_gemma4(ctx, source, &val)?)),
            ),
            "gpt_neox" => Ok(LoadedModel::Decoder(Box::new(gpt::load_gpt_neox(
                ctx, source, &val,
            )?))),
            "gpt2" => Ok(LoadedModel::Decoder(Box::new(gpt::load_gpt2(
                ctx, source, &val,
            )?))),
            other => Err(MelatoninError::Unsupported(format!(
                "model_type '{other}' is not implemented"
            ))),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir(ctx: Arc<GpuContext>, dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let dir = dir.as_ref();
        if dir.join("tensor-cache.json").exists() && dir.join("mlc-chat-config.json").exists() {
            let source = crate::mlc::MlcDir::open(dir)?;
            return Self::load(ctx, &source);
        }
        let source = crate::weights::SafetensorsDir::open(dir)?;
        Self::load(ctx, &source)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir_with_dtype(
        ctx: Arc<GpuContext>,
        dir: impl AsRef<std::path::Path>,
        dtype: WeightDtype,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        if dir.join("tensor-cache.json").exists() && dir.join("mlc-chat-config.json").exists() {
            let source = crate::mlc::MlcDir::open(dir)?.with_weight_dtype(dtype);
            return Self::load(ctx, &source);
        }
        let source = crate::weights::SafetensorsDir::open(dir)?.with_weight_dtype(dtype);
        Self::load(ctx, &source)
    }

    /// Load a model with `fast_path` enabled (strips all interpretability overhead).
    pub fn load_fast(ctx: Arc<GpuContext>, source: &dyn WeightSource) -> Result<Self> {
        Ok(Self::load(ctx, source)?.with_fast_path(true))
    }

    /// Enable or disable the zero-interpretability fast path on this model.
    ///
    /// When `true`, `forward_*`, `sample_next_*`, `generate_greedy_*`, and `generate_fast_*`
    /// bypass all interpretability sites/hooks/caches and execute fused single-`ComputePass`
    /// FlashAttention prefill + pre-compiled zero-allocation `FastDecodePlan` decode.
    /// Passing non-empty hooks while `fast_path` is enabled returns `MelatoninError::InvalidHook`.
    pub fn set_fast_path(&self, enabled: bool) {
        match self {
            LoadedModel::Qwen3(m) => m.fast_path.store(enabled, Ordering::Relaxed),
            LoadedModel::Decoder(m) => m.fast_path.store(enabled, Ordering::Relaxed),
        }
    }

    /// Builder-style helper to enable or disable `fast_path`.
    pub fn with_fast_path(self, enabled: bool) -> Self {
        self.set_fast_path(enabled);
        self
    }

    /// Returns `true` if the zero-interpretability fast path is enabled.
    pub fn is_fast_path(&self) -> bool {
        match self {
            LoadedModel::Qwen3(m) => m.fast_path.load(Ordering::Relaxed),
            LoadedModel::Decoder(m) => m.fast_path.load(Ordering::Relaxed),
        }
    }

    pub fn ops(&self) -> &Arc<Ops> {
        match self {
            LoadedModel::Qwen3(m) => &m.ops,
            LoadedModel::Decoder(m) => &m.ops,
        }
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        &self.ops().ctx
    }

    pub fn embed_scale(&self) -> f32 {
        match self {
            LoadedModel::Qwen3(_) => 1.0,
            LoadedModel::Decoder(m) => m.embed_scale.unwrap_or(1.0),
        }
    }

    /// The norm between the scaled embedding and block 0, where the model has one.
    fn embed_norm(&self) -> Option<&decoder::NormLayer> {
        match self {
            LoadedModel::Qwen3(_) => None,
            LoadedModel::Decoder(m) => m.embed_norm.as_ref(),
        }
    }

    pub fn final_logit_softcapping(&self) -> Option<f32> {
        match self {
            LoadedModel::Qwen3(_) => None,
            LoadedModel::Decoder(m) => m.final_logit_softcapping,
        }
    }

    pub fn embed_tokens(&self) -> &Matrix {
        match self {
            LoadedModel::Qwen3(m) => m.embed_tokens(),
            LoadedModel::Decoder(m) => &m.embed_tokens,
        }
    }

    pub fn lm_head(&self) -> &Matrix {
        match self {
            LoadedModel::Qwen3(m) => m.lm_head(),
            LoadedModel::Decoder(m) => &m.lm_head,
        }
    }

    pub fn apply_final_norm(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut crate::device::UniformArena,
        x: &Tensor,
    ) -> Result<Tensor> {
        match self {
            LoadedModel::Qwen3(m) => m.apply_final_norm(encoder, uniforms, x),
            LoadedModel::Decoder(m) => m.norm_final.apply(&m.ops, encoder, uniforms, x),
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
        self.ctx().check_not_lost()?;
        if self.is_fast_path() {
            return crate::fast::fast_forward_with_logits_async(
                self,
                input_ids,
                batch_size,
                session,
                hooks,
                logits_mode,
            )
            .await;
        }
        match self {
            LoadedModel::Qwen3(m) => {
                m.forward_with_logits_async(input_ids, batch_size, session, hooks, logits_mode)
                    .await
            }
            LoadedModel::Decoder(m) => {
                m.forward_with_logits_async(input_ids, batch_size, session, hooks, logits_mode)
                    .await
            }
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

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_with_logits_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
        logits_mode: &LogitsMode,
    ) -> Result<ForwardOutput> {
        pollster::block_on(self.forward_with_logits_async(
            input_ids,
            batch_size,
            session,
            hooks,
            logits_mode,
        ))
    }

    /// Run prefill followed by `max_new_tokens` greedy decode steps with KV/recurrent caching.
    pub async fn generate_greedy_async(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        hooks: &HookProgram,
    ) -> Result<Vec<u32>> {
        if self.is_fast_path() {
            return crate::fast::fast_generate_greedy_async(
                self,
                prompt_ids,
                max_new_tokens,
                hooks,
            )
            .await;
        }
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

    /// High-throughput zero-interpretability generation (works regardless of `is_fast_path()`,
    /// always bypassing hooks and interpretability caches for maximum speed).
    pub async fn generate_fast_async(
        &self,
        prompt_ids: &[u32],
        session: Option<&mut Session>,
        opts: FastGenerateOptions,
        on_token: Option<&mut dyn FnMut(u32) -> bool>,
    ) -> Result<Vec<u32>> {
        crate::fast::fast_generate_async(self, prompt_ids, session, opts, on_token).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn generate_fast_blocking(
        &self,
        prompt_ids: &[u32],
        session: Option<&mut Session>,
        opts: FastGenerateOptions,
    ) -> Result<Vec<u32>> {
        pollster::block_on(self.generate_fast_async(prompt_ids, session, opts, None))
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
        self.ops().kernels.cached_count()
    }

    pub fn weight_bytes(&self) -> u64 {
        match self {
            LoadedModel::Qwen3(m) => m.weight_bytes(),
            LoadedModel::Decoder(m) => m.weight_bytes(),
        }
    }

    pub fn memory_stats(&self, session: Option<&Session>) -> MemoryStats {
        let weight_bytes = self.weight_bytes();
        let session_cache_bytes = session.map(|s| s.cache_bytes()).unwrap_or(0);
        let pool = &self.ops().pool;
        let pool_allocated_bytes = pool.allocated_bytes();
        let pool_in_use_bytes = pool.in_use_bytes();
        let pool_peak_allocated_bytes = pool.peak_allocated_bytes();
        let pool_peak_in_use_bytes = pool.peak_in_use_bytes();
        MemoryStats {
            weight_bytes,
            session_cache_bytes,
            pool_allocated_bytes,
            pool_in_use_bytes,
            pool_peak_allocated_bytes,
            pool_peak_in_use_bytes,
            total_peak_gpu_bytes: weight_bytes + session_cache_bytes + pool_peak_allocated_bytes,
        }
    }

    pub fn reset_pool_peak(&self) {
        self.ops().pool.reset_peak();
    }

    // -------------------------------------------------------------------------
    // Phase C2: Prepared hook programs & generic interpretability ops
    // -------------------------------------------------------------------------

    /// Pre-upload all static hook payloads and pre-compile custom shaders for zero-upload
    /// reuse across decode steps.
    pub fn prepare_hooks(&self, hooks: &HookProgram) -> Result<PreparedHookProgram> {
        PreparedHookProgram::prepare(self.ops(), hooks)
    }

    /// Execute one forward pass using a pre-uploaded `PreparedHookProgram`.
    /// Returns `(output, payload_uploads)` where `payload_uploads == 0` on decode steps.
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
        self.ctx().check_not_lost()?;
        match self {
            LoadedModel::Qwen3(m) => {
                m.forward_prepared_with_logits_async(
                    input_ids,
                    batch_size,
                    session,
                    prepared,
                    logits_mode,
                )
                .await
            }
            LoadedModel::Decoder(m) => {
                m.forward_prepared_with_logits_async(
                    input_ids,
                    batch_size,
                    session,
                    prepared,
                    logits_mode,
                )
                .await
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_prepared_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
    ) -> Result<(ForwardOutput, usize)> {
        pollster::block_on(self.forward_prepared_async(input_ids, batch_size, session, prepared))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_prepared_with_logits_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
        logits_mode: &LogitsMode,
    ) -> Result<(ForwardOutput, usize)> {
        pollster::block_on(self.forward_prepared_with_logits_async(
            input_ids,
            batch_size,
            session,
            prepared,
            logits_mode,
        ))
    }

    /// Execute one forward pass and coalesce both hook reads and optional host logits readback
    /// into a single `CommandEncoder`, single `queue.submit`, and single `StagingArena` `map_async`.
    pub async fn forward_to_host_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<HostForwardOutput> {
        self.ctx().check_not_lost()?;
        if self.is_fast_path() {
            return crate::fast::fast_forward_to_host_async(
                self,
                input_ids,
                batch_size,
                session,
                hooks,
                logits_mode,
                read_logits,
            )
            .await;
        }
        match self {
            LoadedModel::Qwen3(m) => {
                m.forward_to_host_async(
                    input_ids,
                    batch_size,
                    session,
                    hooks,
                    logits_mode,
                    read_logits,
                )
                .await
            }
            LoadedModel::Decoder(m) => {
                m.forward_to_host_async(
                    input_ids,
                    batch_size,
                    session,
                    hooks,
                    logits_mode,
                    read_logits,
                )
                .await
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_to_host_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<HostForwardOutput> {
        pollster::block_on(self.forward_to_host_async(
            input_ids,
            batch_size,
            session,
            hooks,
            logits_mode,
            read_logits,
        ))
    }

    /// Execute one prepared forward pass and coalesce both hook reads and optional host logits
    /// readback into a single `CommandEncoder`, single `queue.submit`, and single `StagingArena`
    /// `map_async`.
    pub async fn forward_prepared_to_host_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<(HostForwardOutput, usize)> {
        self.ctx().check_not_lost()?;
        match self {
            LoadedModel::Qwen3(m) => {
                m.forward_prepared_to_host_async(
                    input_ids,
                    batch_size,
                    session,
                    prepared,
                    logits_mode,
                    read_logits,
                )
                .await
            }
            LoadedModel::Decoder(m) => {
                m.forward_prepared_to_host_async(
                    input_ids,
                    batch_size,
                    session,
                    prepared,
                    logits_mode,
                    read_logits,
                )
                .await
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_prepared_to_host_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        prepared: &PreparedHookProgram,
        logits_mode: &LogitsMode,
        read_logits: bool,
    ) -> Result<(HostForwardOutput, usize)> {
        pollster::block_on(self.forward_prepared_to_host_async(
            input_ids,
            batch_size,
            session,
            prepared,
            logits_mode,
            read_logits,
        ))
    }

    /// Upload a `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens matrix once
    /// for zero-upload reuse in `lens_read_with_matrix_*` and `s_lens_footprint_with_matrix_*`.
    pub fn create_lens_matrix(&self, data: &[f32]) -> Result<LensMatrix> {
        LensMatrix::from_f32(self.ctx(), self.info().hidden_size, data)
    }

    /// R-lens / logit-lens read directly on a GPU tensor `[N, d_model]`.
    pub async fn lens_read_tensor_async(
        &self,
        vectors: &Tensor,
        lens_matrix: Option<&Matrix>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        let ops = self.ops();
        let mut uniforms = ops.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut enc = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lens-read-fused"),
            });
        let mapped = if let Some(mat) = lens_matrix {
            ops.linear(&mut enc, &mut uniforms, vectors, mat, None)?
        } else {
            vectors.clone()
        };
        let normed = self.apply_final_norm(&mut enc, &mut uniforms, &mapped)?;
        drop(mapped);

        ops.finish_vocab_lens_read_async(
            enc,
            uniforms,
            &normed,
            self.lm_head(),
            self.final_logit_softcapping(),
            top_k,
            probe_token_ids,
        )
        .await
    }

    /// R-lens / logit-lens read from host `vectors [n_rows, d_model]` using a GPU-resident
    /// `Matrix` (`None` is logit lens).
    pub async fn lens_read_with_matrix_async(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: Option<&Matrix>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        let d = self.info().hidden_size;
        if vectors.len() != n_rows * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_read vectors len {} != n_rows ({n_rows}) * d_model ({d})",
                vectors.len()
            )));
        }
        if let Some(m) = lens_matrix
            && (m.rows != d || m.cols != d)
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "resident lens_matrix shape [{}, {}] != [{d}, {d}]",
                m.rows, m.cols
            )));
        }
        let vec_t = Tensor::from_f32_slice(self.ctx(), "lens-vecs", vec![n_rows, d], vectors)?;
        self.lens_read_tensor_async(&vec_t, lens_matrix, top_k, probe_token_ids)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn lens_read_with_matrix_blocking(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: Option<&Matrix>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        pollster::block_on(self.lens_read_with_matrix_async(
            vectors,
            n_rows,
            lens_matrix,
            top_k,
            probe_token_ids,
        ))
    }

    /// R-lens / logit-lens read from host `vectors [n_rows, d_model]`.
    /// Optional `lens_matrix` is row-major `[d_model, d_model]` (`x = h @ J^T`); `None` is logit lens.
    pub async fn lens_read_async(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: Option<&[f32]>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        let d = self.info().hidden_size;
        let mat_opt = match lens_matrix {
            Some(m) => Some(Matrix::from_f32(self.ctx(), "lens-j", d, d, m)?),
            None => None,
        };
        self.lens_read_with_matrix_async(vectors, n_rows, mat_opt.as_ref(), top_k, probe_token_ids)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn lens_read_blocking(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: Option<&[f32]>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        pollster::block_on(self.lens_read_async(
            vectors,
            n_rows,
            lens_matrix,
            top_k,
            probe_token_ids,
        ))
    }

    /// Multi-layer GPU R-lens / logit-lens read over `vectors [n_layers, d_model]` and per-layer
    /// resident lens matrices `lens_matrices` (empty slice => logit lens / identity for every row),
    /// executed in a single `CommandEncoder`, single `queue.submit`, and single `StagingArena`
    /// readback.
    ///
    /// For each layer `l in 0..n_layers`, semantics match `lens_read`:
    /// `p_l = softmax(softcap(W_U · final_norm(h_l @ J_l^T)))`.
    /// When `aggregate_top_w` is `Some(w)` (`1..=256`), also computes the exact full-vocabulary
    /// top-`w` of `strength(v) = mean_l p_l(v)` (ties broken by lower token ID ascending) and
    /// each winning token's `[w, n_layers]` per-layer probabilities `p_l(v)`.
    pub async fn lens_read_layers_async(
        &self,
        vectors: &[f32],
        n_layers: usize,
        lens_matrices: &[Option<&Matrix>],
        top_k: usize,
        probe_token_ids: &[u32],
        aggregate_top_w: Option<usize>,
    ) -> Result<MultiLayerLensReadResult> {
        self.lens_read_layers_ranked_async(
            vectors,
            n_layers,
            lens_matrices,
            top_k,
            probe_token_ids,
            aggregate_top_w,
            &[],
        )
        .await
    }

    /// `lens_read_layers_async`, and each row's own tokens (`row_token_ids [n_layers, m]`,
    /// `m <= 9`): their probability, and their rank by the logits the top-k ranks.
    #[allow(clippy::too_many_arguments)]
    pub async fn lens_read_layers_ranked_async(
        &self,
        vectors: &[f32],
        n_layers: usize,
        lens_matrices: &[Option<&Matrix>],
        top_k: usize,
        probe_token_ids: &[u32],
        aggregate_top_w: Option<usize>,
        row_token_ids: &[u32],
    ) -> Result<MultiLayerLensReadResult> {
        self.ctx().check_not_lost()?;
        let d = self.info().hidden_size;
        if n_layers == 0 {
            return Err(MelatoninError::ShapeMismatch(
                "lens_read_layers requires n_layers >= 1".into(),
            ));
        }
        if vectors.len() != n_layers * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_read_layers vectors len {} != n_layers ({n_layers}) * d_model ({d})",
                vectors.len()
            )));
        }
        if !lens_matrices.is_empty() && lens_matrices.len() != n_layers {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_read_layers lens_matrices len {} != n_layers ({n_layers})",
                lens_matrices.len()
            )));
        }
        let vec_t =
            Tensor::from_f32_slice(self.ctx(), "lens-layers-vecs", vec![n_layers, d], vectors)?;
        let ops = self.ops();
        let mut uniforms = ops.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut encoder = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lens-read-layers"),
            });
        let mapped = ops.lens_project_layers(&mut encoder, &mut uniforms, &vec_t, lens_matrices)?;
        let normed = self.apply_final_norm(&mut encoder, &mut uniforms, &mapped)?;
        drop(mapped);
        ops.finish_vocab_lens_read_layers_async(
            encoder,
            uniforms,
            &normed,
            self.lm_head(),
            self.final_logit_softcapping(),
            top_k,
            probe_token_ids,
            aggregate_top_w,
            row_token_ids,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn lens_read_layers_blocking(
        &self,
        vectors: &[f32],
        n_layers: usize,
        lens_matrices: &[Option<&Matrix>],
        top_k: usize,
        probe_token_ids: &[u32],
        aggregate_top_w: Option<usize>,
    ) -> Result<MultiLayerLensReadResult> {
        pollster::block_on(self.lens_read_layers_async(
            vectors,
            n_layers,
            lens_matrices,
            top_k,
            probe_token_ids,
            aggregate_top_w,
        ))
    }

    /// S-lens footprint read using a GPU-resident `k_matrix` (`None` uses identity projection).
    ///
    /// ### `k_matrix` orientation
    /// `k_matrix` is row-major `[d_embed, d_resid]` (`[d_model, d_model]`, matching `lens_read`
    /// and PyTorch `nn.Linear`) and is applied as `u = (h - neutral_mean) @ k_matrix^T`, so row `j`
    /// of `k_matrix` produces embedding-basis coordinate `u[j]`. Callers whose S-lens matrix is
    /// stored as `[d_resid, d_embed]` for `(h - neutral_mean) @ K` must transpose it first.
    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint_with_matrix_async(
        &self,
        vectors: &[f32],
        n_rows: usize,
        k_matrix: Option<&Matrix>,
        neutral_mean: Option<&[f32]>,
        mean_e: &[f32],
        cov_e: Option<&[f32]>,
        var_u: Option<&[f32]>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        self.s_lens_footprint_ranked_async(
            vectors,
            n_rows,
            k_matrix,
            neutral_mean,
            mean_e,
            cov_e,
            var_u,
            mask_ids,
            top_k,
            probe_token_ids,
            &[],
        )
        .await
    }

    /// `s_lens_footprint_with_matrix_async`, and each row's own tokens
    /// (`row_token_ids [n_rows, m]`, `m <= 9`): their footprint, and their rank among the
    /// unmasked tokens.
    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint_ranked_async(
        &self,
        vectors: &[f32],
        n_rows: usize,
        k_matrix: Option<&Matrix>,
        neutral_mean: Option<&[f32]>,
        mean_e: &[f32],
        cov_e: Option<&[f32]>,
        var_u: Option<&[f32]>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
        row_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        let d = self.info().hidden_size;
        if vectors.len() != n_rows * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "s_lens_footprint vectors len {} != {n_rows} * {d}",
                vectors.len()
            )));
        }
        if mean_e.len() != d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "mean_e len {} != d_model {d}",
                mean_e.len()
            )));
        }
        if let Some(mu) = neutral_mean
            && mu.len() != d
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "neutral_mean len {} != d_model {d}",
                mu.len()
            )));
        }
        if let Some(m) = k_matrix
            && (m.rows != d || m.cols != d)
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "resident k_matrix shape [{}, {}] != [{d}, {d}]",
                m.rows, m.cols
            )));
        }

        // Compute centered h and u = h_centered @ K^T
        let mut h_c = vectors.to_vec();
        if let Some(mu) = neutral_mean {
            for r in 0..n_rows {
                for j in 0..d {
                    h_c[r * d + j] -= mu[j];
                }
            }
        }
        let u_host = if let Some(k_m) = k_matrix {
            let h_t = Tensor::from_f32_slice(self.ctx(), "sl-h", vec![n_rows, d], &h_c)?;
            let ops = self.ops();
            let mut uniforms = ops.new_uniform_arena();
            let mut enc = ops
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("slens-proj"),
                });
            let u_t = ops.linear(&mut enc, &mut uniforms, &h_t, k_m, None)?;
            uniforms.upload();
            ops.ctx.queue.submit([enc.finish()]);
            let out = u_t.to_vec_f32_async(self.ctx()).await?;
            h_t.destroy_transient();
            out
        } else {
            h_c
        };

        let mut u_dot_mean = vec![0.0f32; n_rows];
        let mut inv_denom = vec![1.0f32; n_rows];
        for r in 0..n_rows {
            let ur = &u_host[r * d..(r + 1) * d];
            let mut dm = 0.0f64;
            for j in 0..d {
                dm += (ur[j] as f64) * (mean_e[j] as f64);
            }
            u_dot_mean[r] = dm as f32;

            let var = if let Some(vu) = var_u {
                if vu.len() != n_rows {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "var_u len {} != n_rows {n_rows}",
                        vu.len()
                    )));
                }
                vu[r] as f64
            } else if let Some(cov) = cov_e {
                if cov.len() != d * d {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "cov_e len {} != d_model^2 ({})",
                        cov.len(),
                        d * d
                    )));
                }
                let mut quad = 0.0f64;
                for i in 0..d {
                    let ui = ur[i] as f64;
                    if ui == 0.0 {
                        continue;
                    }
                    let row = &cov[i * d..(i + 1) * d];
                    let mut inner = 0.0f64;
                    for j in 0..d {
                        inner += (row[j] as f64) * (ur[j] as f64);
                    }
                    quad += ui * inner;
                }
                quad
            } else {
                1.0
            };
            inv_denom[r] = (1.0 / var.max(1e-30).sqrt()) as f32;
        }

        // A model that norms its embeddings adds `gain ⊙ (s·E[v]) / rms(s·E[v])` to the residual:
        // the gain goes over to `u`, and each row's own scale is read on the GPU.
        let embed_norm = match self.embed_norm() {
            Some(norm) => Some(self.read_norm_layer_async(norm, d).await?),
            None => None,
        };
        let mut u_host = u_host;
        if let Some(norm) = &embed_norm {
            for (i, x) in u_host.iter_mut().enumerate() {
                *x *= norm.weight[i % d];
            }
        }
        let u_tensor = Tensor::from_f32_slice(self.ctx(), "sl-u", vec![n_rows, d], &u_host)?;
        self.ops()
            .s_lens_footprint_async(
                &u_tensor,
                &u_dot_mean,
                &inv_denom,
                self.embed_tokens(),
                self.embed_scale(),
                embed_norm.map(|norm| norm.eps),
                mask_ids,
                top_k,
                probe_token_ids,
                row_token_ids,
            )
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn s_lens_footprint_with_matrix_blocking(
        &self,
        vectors: &[f32],
        n_rows: usize,
        k_matrix: Option<&Matrix>,
        neutral_mean: Option<&[f32]>,
        mean_e: &[f32],
        cov_e: Option<&[f32]>,
        var_u: Option<&[f32]>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        pollster::block_on(self.s_lens_footprint_with_matrix_async(
            vectors,
            n_rows,
            k_matrix,
            neutral_mean,
            mean_e,
            cov_e,
            var_u,
            mask_ids,
            top_k,
            probe_token_ids,
        ))
    }

    /// A host `K [d_model, d_model]` as the footprint reads project through it.
    pub fn footprint_matrix(&self, k: &[f32]) -> Result<Matrix> {
        let d = self.info().hidden_size;
        if k.len() != d * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "k_matrix len {} != d_model^2 ({})",
                k.len(),
                d * d
            )));
        }
        Matrix::from_f32(self.ctx(), "sl-k", d, d, k)
    }

    /// S-lens footprint read (`z_L(v) = (u·x[v] - u·mean_E) / sqrt(max(var_u, 1e-30))`), over what
    /// each token adds to the residual: `x[v] = s_E*E[v]`, through `embed_norm` where the model has
    /// one. `mean_E` and `cov_e` are those rows' own.
    /// - `vectors`: `[n_rows, d_model]` site activations `h`.
    /// - `neutral_mean`: optional `[d_model]` centering vector subtracted from `h`.
    /// - `k_matrix`: optional `[d_model, d_model]` row-major `[d_embed, d_resid]` projection
    ///   applied as `u = (h - μ) @ k_matrix^T` (row `j` produces embedding coordinate `u[j]`;
    ///   transpose first if your matrix is stored in `[d_resid, d_embed]` layout for `(h - μ) @ K`).
    /// - `mean_e`: `[d_model]` mean of `x[v]` over the vocabulary.
    /// - `cov_e`: optional `[d_model, d_model]` covariance of `x[v]` (used if `var_u` is `None`).
    /// - `var_u`: optional `[n_rows]` precomputed denominator variance `u^T Σ_E u`.
    /// - `mask_ids`: token IDs masked to `-inf` (e.g. non-word / special tokens).
    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint_async(
        &self,
        vectors: &[f32],
        n_rows: usize,
        k_matrix: Option<&[f32]>,
        neutral_mean: Option<&[f32]>,
        mean_e: &[f32],
        cov_e: Option<&[f32]>,
        var_u: Option<&[f32]>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        let k_mat_opt = k_matrix.map(|k| self.footprint_matrix(k)).transpose()?;
        self.s_lens_footprint_with_matrix_async(
            vectors,
            n_rows,
            k_mat_opt.as_ref(),
            neutral_mean,
            mean_e,
            cov_e,
            var_u,
            mask_ids,
            top_k,
            probe_token_ids,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn s_lens_footprint_blocking(
        &self,
        vectors: &[f32],
        n_rows: usize,
        k_matrix: Option<&[f32]>,
        neutral_mean: Option<&[f32]>,
        mean_e: &[f32],
        cov_e: Option<&[f32]>,
        var_u: Option<&[f32]>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        pollster::block_on(self.s_lens_footprint_async(
            vectors,
            n_rows,
            k_matrix,
            neutral_mean,
            mean_e,
            cov_e,
            var_u,
            mask_ids,
            top_k,
            probe_token_ids,
        ))
    }

    /// Encode host vectors `[n_rows, d_model]` with a GPU-resident `SaeWeights` into dense `[n_rows, F]`.
    pub async fn sae_encode_async(
        &self,
        sae: &SaeWeights,
        x: &[f32],
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        let d = sae.d_model();
        if x.len() != n_rows * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sae_encode x len {} != {n_rows} * {d}",
                x.len()
            )));
        }
        let xt = Tensor::from_f32_slice(self.ctx(), "sae-x", vec![n_rows, d], x)?;
        let ops = self.ops();
        let mut uniforms = ops.new_uniform_arena();
        let mut enc = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sae-encode"),
            });
        let acts = ops.sae_encode(&mut enc, &mut uniforms, &xt, sae)?;
        uniforms.upload();
        ops.ctx.queue.submit([enc.finish()]);
        acts.to_vec_f32_async(self.ctx()).await
    }

    /// Encode host vectors `[n_rows, d_model]` with a GPU-resident `SaeWeights` into sparse top-k features.
    pub async fn sae_encode_topk_async(
        &self,
        sae: &SaeWeights,
        x: &[f32],
        n_rows: usize,
        top_k: usize,
    ) -> Result<SaeTopKResult> {
        let d = sae.d_model();
        if x.len() != n_rows * d {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sae_encode_topk x len {} != {n_rows} * {d}",
                x.len()
            )));
        }
        let xt = Tensor::from_f32_slice(self.ctx(), "sae-x", vec![n_rows, d], x)?;
        self.ops().sae_encode_topk_async(&xt, sae, top_k).await
    }

    /// Decode SAE feature activations `[n_rows, F]` back to `[n_rows, d_model]`.
    pub async fn sae_decode_async(
        &self,
        sae: &SaeWeights,
        acts: &[f32],
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        let f = sae.n_features();
        if acts.len() != n_rows * f {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sae_decode acts len {} != {n_rows} * {f}",
                acts.len()
            )));
        }
        let at = Tensor::from_f32_slice(self.ctx(), "sae-acts", vec![n_rows, f], acts)?;
        let ops = self.ops();
        let mut uniforms = ops.new_uniform_arena();
        let mut enc = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sae-decode"),
            });
        let recon = ops.sae_decode(&mut enc, &mut uniforms, &at, sae)?;
        uniforms.upload();
        ops.ctx.queue.submit([enc.finish()]);
        recon.to_vec_f32_async(self.ctx()).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn sae_encode_blocking(
        &self,
        sae: &SaeWeights,
        x: &[f32],
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.sae_encode_async(sae, x, n_rows))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn sae_encode_topk_blocking(
        &self,
        sae: &SaeWeights,
        x: &[f32],
        n_rows: usize,
        top_k: usize,
    ) -> Result<SaeTopKResult> {
        pollster::block_on(self.sae_encode_topk_async(sae, x, n_rows, top_k))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn sae_decode_blocking(
        &self,
        sae: &SaeWeights,
        acts: &[f32],
        n_rows: usize,
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.sae_decode_async(sae, acts, n_rows))
    }

    /// Per-position unit activity reducer (`act_top` per `+` and `-` pole) normalized by
    /// caller-supplied per-unit scales.
    pub async fn top_units_async(
        &self,
        acts: &[f32],
        n_rows: usize,
        scale_pos: &[f32],
        scale_neg: Option<&[f32]>,
        top_k: usize,
    ) -> Result<TopUnitsResult> {
        let n_units = scale_pos.len();
        if acts.len() != n_rows * n_units {
            return Err(MelatoninError::ShapeMismatch(format!(
                "top_units acts len {} != {n_rows} * {n_units}",
                acts.len()
            )));
        }
        let at = Tensor::from_f32_slice(self.ctx(), "tu-acts", vec![n_rows, n_units], acts)?;
        self.ops()
            .top_units_async(&at, scale_pos, scale_neg, top_k)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn top_units_blocking(
        &self,
        acts: &[f32],
        n_rows: usize,
        scale_pos: &[f32],
        scale_neg: Option<&[f32]>,
        top_k: usize,
    ) -> Result<TopUnitsResult> {
        pollster::block_on(self.top_units_async(acts, n_rows, scale_pos, scale_neg, top_k))
    }

    /// Capture post-softmax attention pattern rows for chosen `heads` and query `positions` at `layer`.
    /// Empty `heads` selects all heads; empty `positions` selects all query positions in the pass.
    pub async fn read_attn_rows_async(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        layer: usize,
        heads: &[u32],
        positions: &[u32],
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let site = format!("blocks.{layer}.attn.pattern");
        let mut hooks = HookProgram::new();
        hooks.read_full(&site);
        let out = self
            .forward_async(input_ids, batch_size, session, &hooks)
            .await?;
        let pat = out.reads.get(&site).ok_or_else(|| {
            MelatoninError::InvalidHook(format!(
                "site '{site}' did not fire (layer {layer} may not be softmax attention)"
            ))
        })?;
        if pat.shape.len() != 4 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "unexpected attn.pattern shape {:?}",
                pat.shape
            )));
        }
        let (b, nh, tq, tk) = (pat.shape[0], pat.shape[1], pat.shape[2], pat.shape[3]);
        let sel_h: Vec<usize> = if heads.is_empty() {
            (0..nh).collect()
        } else {
            for &h in heads {
                if (h as usize) >= nh {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "head {h} out of range (n_heads={nh})"
                    )));
                }
            }
            heads.iter().map(|&h| h as usize).collect()
        };
        let sel_p: Vec<usize> = if positions.is_empty() {
            (0..tq).collect()
        } else {
            for &p in positions {
                if (p as usize) >= tq {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "position {p} out of range (T_q={tq})"
                    )));
                }
            }
            positions.iter().map(|&p| p as usize).collect()
        };
        let mut sliced = Vec::with_capacity(b * sel_h.len() * sel_p.len() * tk);
        for bi in 0..b {
            for &hi in &sel_h {
                for &pi in &sel_p {
                    let base = ((bi * nh + hi) * tq + pi) * tk;
                    sliced.extend_from_slice(&pat.data[base..base + tk]);
                }
            }
        }
        Ok((vec![b, sel_h.len(), sel_p.len(), tk], sliced))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_attn_rows_blocking(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        layer: usize,
        heads: &[u32],
        positions: &[u32],
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        pollster::block_on(
            self.read_attn_rows_async(input_ids, batch_size, session, layer, heads, positions),
        )
    }

    /// Read rows of `embed_tokens` directly from GPU storage (dequantizing f16 if needed).
    pub async fn embed_rows_async(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.ops()
            .gather_matrix_rows_async(self.embed_tokens(), token_ids)
            .await
    }

    /// Read rows of `lm_head` directly from GPU storage (dequantizing f16 if needed).
    pub async fn unembed_rows_async(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.ops()
            .gather_matrix_rows_async(self.lm_head(), token_ids)
            .await
    }

    /// Read static gate/up/down weight vectors for selected MLP neurons at `layer`.
    pub async fn neuron_weights_async(
        &self,
        layer: usize,
        neuron_ids: &[u32],
    ) -> Result<NeuronWeights> {
        let d_model = self.info().hidden_size;
        let ops = self.ops();
        match self {
            LoadedModel::Qwen3(m) => {
                let (gate_m, up_m, down_m) = m.layer_mlp_matrices(layer)?;
                let mut res = ops
                    .gather_matrix_batch_async(&[
                        crate::ops::interp::GatherJob::Rows(gate_m, neuron_ids),
                        crate::ops::interp::GatherJob::Rows(up_m, neuron_ids),
                        crate::ops::interp::GatherJob::Cols(down_m, neuron_ids),
                    ])
                    .await?;
                let down = res.pop().unwrap_or_default();
                let up = res.pop().unwrap_or_default();
                let gate = res.pop().unwrap_or_default();
                Ok(NeuronWeights {
                    d_model,
                    gate: Some(gate),
                    up,
                    down,
                })
            }
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match &blk.mlp {
                    decoder::MlpLayer::DenseGated {
                        gate_proj,
                        up_proj,
                        down_proj,
                        ..
                    } => {
                        let mut res = ops
                            .gather_matrix_batch_async(&[
                                crate::ops::interp::GatherJob::Rows(gate_proj, neuron_ids),
                                crate::ops::interp::GatherJob::Rows(up_proj, neuron_ids),
                                crate::ops::interp::GatherJob::Cols(down_proj, neuron_ids),
                            ])
                            .await?;
                        let down = res.pop().unwrap_or_default();
                        let up = res.pop().unwrap_or_default();
                        let gate = res.pop().unwrap_or_default();
                        Ok(NeuronWeights {
                            d_model,
                            gate: Some(gate),
                            up,
                            down,
                        })
                    }
                    decoder::MlpLayer::DenseUngated {
                        fc_proj, out_proj, ..
                    } => {
                        let mut res = ops
                            .gather_matrix_batch_async(&[
                                crate::ops::interp::GatherJob::Rows(fc_proj, neuron_ids),
                                crate::ops::interp::GatherJob::Cols(out_proj, neuron_ids),
                            ])
                            .await?;
                        let down = res.pop().unwrap_or_default();
                        let up = res.pop().unwrap_or_default();
                        Ok(NeuronWeights {
                            d_model,
                            gate: None,
                            up,
                            down,
                        })
                    }
                    decoder::MlpLayer::SparseMoe(moe) => {
                        let total_routed = moe.num_experts * moe.inter_dim;
                        let sh_dim = moe.shared_expert.as_ref().map(|s| s.inter_dim).unwrap_or(0);
                        let mut gate_out = Vec::with_capacity(neuron_ids.len() * d_model);
                        let mut up_out = Vec::with_capacity(neuron_ids.len() * d_model);
                        let mut down_out = Vec::with_capacity(neuron_ids.len() * d_model);
                        let gu_all = moe.gate_up_proj.to_vec_f32_async(self.ctx()).await?;
                        let dn_all = moe.down_proj.to_vec_f32_async(self.ctx()).await?;
                        for &nid in neuron_ids {
                            let idx = nid as usize;
                            if idx < total_routed {
                                let e = idx / moe.inter_dim;
                                let i = idx % moe.inter_dim;
                                let g_base = (e * 2 * moe.inter_dim + i) * d_model;
                                let u_base = (e * 2 * moe.inter_dim + moe.inter_dim + i) * d_model;
                                gate_out.extend_from_slice(&gu_all[g_base..g_base + d_model]);
                                up_out.extend_from_slice(&gu_all[u_base..u_base + d_model]);
                                for row in 0..d_model {
                                    down_out.push(dn_all[(e * d_model + row) * moe.inter_dim + i]);
                                }
                            } else if idx < total_routed + sh_dim {
                                let sh = moe.shared_expert.as_ref().unwrap();
                                let local = (idx - total_routed) as u32;
                                let g = ops
                                    .gather_matrix_rows_async(&sh.gate_proj, &[local])
                                    .await?;
                                let u = ops.gather_matrix_rows_async(&sh.up_proj, &[local]).await?;
                                let dn = ops
                                    .gather_matrix_cols_async(&sh.down_proj, &[local])
                                    .await?;
                                gate_out.extend_from_slice(&g);
                                up_out.extend_from_slice(&u);
                                down_out.extend_from_slice(&dn);
                            } else {
                                return Err(MelatoninError::ShapeMismatch(format!(
                                    "MoE neuron id {nid} out of range (total={})",
                                    total_routed + sh_dim
                                )));
                            }
                        }
                        Ok(NeuronWeights {
                            d_model,
                            gate: Some(gate_out),
                            up: up_out,
                            down: down_out,
                        })
                    }
                }
            }
        }
    }

    /// Dots of `vectors [m, d_model]` with the write vectors of selected MLP neurons at `layer`
    /// (columns of `down_proj` / `out_proj`), computed on the GPU without reading the weights back:
    /// `[m, neuron_ids.len()]`, `out[r, j] = vectors[r] · down_proj[:, neuron_ids[j]]`. The values
    /// match a host product over `neuron_weights_async(..).down` to f32 rounding.
    pub async fn neuron_write_dots_async(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let d_model = self.info().hidden_size;
        let ops = self.ops();
        let down = match self {
            LoadedModel::Qwen3(m) => m.layer_mlp_matrices(layer)?.2,
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match &blk.mlp {
                    decoder::MlpLayer::DenseGated { down_proj, .. } => down_proj,
                    decoder::MlpLayer::DenseUngated { out_proj, .. } => out_proj,
                    decoder::MlpLayer::SparseMoe(moe) => {
                        // Routed neuron `e·I + i` is column `i` of rows `e·D..(e+1)·D` of the
                        // stacked `[E·D, I]` down projection; the shared expert's come after.
                        let total_routed = moe.num_experts * moe.inter_dim;
                        let sh_dim = moe.shared_expert.as_ref().map_or(0, |s| s.inter_dim);
                        let mut routed = Vec::with_capacity(2 * neuron_ids.len());
                        let mut shared = Vec::with_capacity(2 * neuron_ids.len());
                        for &nid in neuron_ids {
                            let idx = nid as usize;
                            if idx < total_routed {
                                let (e, i) = (idx / moe.inter_dim, idx % moe.inter_dim);
                                routed.extend([i as u32, (e * d_model) as u32]);
                                shared.extend([0, DOT_SKIP]);
                            } else if idx < total_routed + sh_dim {
                                routed.extend([0, DOT_SKIP]);
                                shared.extend([(idx - total_routed) as u32, 0]);
                            } else {
                                return Err(MelatoninError::ShapeMismatch(format!(
                                    "MoE neuron id {nid} out of range (total={})",
                                    total_routed + sh_dim
                                )));
                            }
                        }
                        let mut parts = vec![(
                            DotWeight::of_f32_tensor(
                                &moe.down_proj,
                                moe.num_experts * d_model,
                                moe.inter_dim,
                            ),
                            routed,
                        )];
                        if let Some(sh) = &moe.shared_expert {
                            parts.push((DotWeight::of_matrix(&sh.down_proj), shared));
                        }
                        return ops
                            .col_segment_dots_async(&parts, vectors, d_model, neuron_ids.len())
                            .await;
                    }
                }
            }
        };
        ops.matrix_col_dots_async(down, vectors, neuron_ids).await
    }

    /// Dots of `vectors [m, d_model]` with the read vectors of selected MLP neurons at `layer`, each
    /// taken in `form` first, computed on the GPU without reading the weights back: `[parts, m,
    /// neuron_ids.len()]`, the parts a gated MLP's gate and up rows, or an ungated one's up rows
    /// alone. A routed MoE's experts read through stacked weights: use `neuron_weights_async`.
    pub async fn neuron_read_dots_async(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
        form: ReadRowForm<'_>,
    ) -> Result<Vec<f32>> {
        let matrices = match self {
            LoadedModel::Qwen3(m) => {
                let (gate, up, _) = m.layer_mlp_matrices(layer)?;
                vec![gate, up]
            }
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match &blk.mlp {
                    decoder::MlpLayer::DenseGated {
                        gate_proj, up_proj, ..
                    } => vec![gate_proj, up_proj],
                    decoder::MlpLayer::DenseUngated { fc_proj, .. } => vec![fc_proj],
                    decoder::MlpLayer::SparseMoe(_) => {
                        return Err(MelatoninError::Unsupported(format!(
                            "layer {layer} is a mixture of experts: its neurons' read dots are not on the GPU"
                        )));
                    }
                }
            }
        };
        self.ops()
            .matrix_row_dots_async(&matrices, vectors, neuron_ids, form)
            .await
    }

    /// Dots of `vectors [m, d_model]` with the write vectors of selected softmax attention heads at
    /// `layer` (each head's `head_dim` columns of `o_proj`), computed on the GPU without reading the
    /// weights back: `[m, head_ids.len() · head_dim]`, `out[r, j·hd + c] = vectors[r] ·
    /// o_proj[:, head_ids[j]·hd + c]`. The values match a host product over
    /// `head_weights_async(..).o` to f32 rounding.
    pub async fn head_write_dots_async(
        &self,
        layer: usize,
        vectors: &[f32],
        head_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let (o_proj, n_heads, hd) = match self {
            LoadedModel::Qwen3(m) => (
                m.layer_attn_matrices(layer)?.3,
                self.info().num_attention_heads,
                self.info().head_dim,
            ),
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match &blk.mixer {
                    decoder::MixerLayer::SoftmaxAttn(a) => (&a.o_proj, a.n_heads, a.head_dim),
                    decoder::MixerLayer::GatedDeltaNet(dn) => (&dn.out_proj, dn.n_v_heads, dn.d_v),
                }
            }
        };
        let mut cols = Vec::with_capacity(head_ids.len() * hd);
        for &h in head_ids {
            if (h as usize) >= n_heads {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "head {h} out of range (n_heads={n_heads})"
                )));
            }
            cols.extend((0..hd as u32).map(|c| h * hd as u32 + c));
        }
        self.ops()
            .matrix_col_dots_async(o_proj, vectors, &cols)
            .await
    }

    /// Dots of `vectors [m, d_model]` with the write vectors of selected OV attention channels at
    /// a gated `layer` (individual columns of `o_proj` / `out_proj`), computed on the GPU: `[m, unit_ids.len()]`.
    pub async fn ov_write_dots_async(
        &self,
        layer: usize,
        vectors: &[f32],
        unit_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let LoadedModel::Decoder(m) = self else {
            return Err(MelatoninError::Unsupported(format!(
                "layer {layer} is not gated: it has no OV neurons"
            )));
        };
        let blk = m.blocks.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "layer {layer} out of range (num_layers={})",
                m.blocks.len()
            ))
        })?;
        let (o_proj, width) = match &blk.mixer {
            decoder::MixerLayer::SoftmaxAttn(a) => {
                let q_has_gate = matches!(
                    &a.qkv,
                    decoder::QkvProjection::Separate {
                        q_has_gate: true,
                        ..
                    }
                );
                if !q_has_gate && a.attn_gate.is_none() {
                    return Err(MelatoninError::Unsupported(format!(
                        "layer {layer} is not gated: it has no OV neurons"
                    )));
                }
                (&a.o_proj, a.n_heads * a.head_dim)
            }
            decoder::MixerLayer::GatedDeltaNet(dn) => (&dn.out_proj, dn.n_v_heads * dn.d_v),
        };
        for &u in unit_ids {
            if (u as usize) >= width {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "ov unit {u} out of range (width={width})"
                )));
            }
        }
        self.ops()
            .matrix_col_dots_async(o_proj, vectors, unit_ids)
            .await
    }

    /// Compute every head's write Gram matrix `[n_heads, head_dim, head_dim]` at `layer` directly
    /// on GPU from `o_proj` / `out_proj`, without reading any model weights back to CPU.
    pub async fn head_write_grams_async(
        &self,
        layer: usize,
        gamma: Option<&[f32]>,
        centred: bool,
    ) -> Result<Vec<f32>> {
        let (o_proj, n_heads, head_dim) = match self {
            LoadedModel::Qwen3(m) => (
                m.layer_attn_matrices(layer)?.3,
                self.info().num_attention_heads,
                self.info().head_dim,
            ),
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match &blk.mixer {
                    decoder::MixerLayer::SoftmaxAttn(a) => (&a.o_proj, a.n_heads, a.head_dim),
                    decoder::MixerLayer::GatedDeltaNet(dn) => (&dn.out_proj, dn.n_v_heads, dn.d_v),
                }
            }
        };
        self.ops()
            .head_write_grams_async(o_proj, n_heads, head_dim, gamma, centred)
            .await
    }

    /// Rows through resident lens matrices, one per block of rows, in one GPU submission:
    /// `vectors [c, m, d_model]` with `blocks [c]` → `[c, m, d_model]`, block `b`'s rows times
    /// `M_b` (`x @ M_b`) or, with `transpose`, times `M_bᵀ` (`x @ M_bᵀ`, the orientation
    /// `lens_read` applies). A `None` block passes its rows through unchanged.
    pub async fn lens_transport_async(
        &self,
        vectors: &[f32],
        blocks: &[Option<&Matrix>],
        transpose: bool,
    ) -> Result<Vec<f32>> {
        self.ops()
            .lens_transport_async(vectors, self.info().hidden_size, blocks, transpose)
            .await
    }

    /// Read static Q/K/V/O weight slices for selected softmax attention heads at `layer`.
    pub async fn head_weights_async(&self, layer: usize, head_ids: &[u32]) -> Result<HeadWeights> {
        let d_model = self.info().hidden_size;
        let ops = self.ops();
        match self {
            LoadedModel::Qwen3(m) => {
                let (q_m, k_m, v_m, o_m) = m.layer_attn_matrices(layer)?;
                let n_heads = self.info().num_attention_heads;
                let n_kv = self.info().num_key_value_heads;
                let hd = self.info().head_dim;
                let groups = n_heads / n_kv;
                let mut q_rows = Vec::with_capacity(head_ids.len() * hd);
                let mut kv_rows = Vec::with_capacity(head_ids.len() * hd);
                let mut o_cols = Vec::with_capacity(head_ids.len() * hd);
                for &h in head_ids {
                    if (h as usize) >= n_heads {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "head {h} out of range (n_heads={n_heads})"
                        )));
                    }
                    let kv_h = (h as usize) / groups;
                    for c in 0..hd {
                        q_rows.push(h * (hd as u32) + c as u32);
                        kv_rows.push((kv_h * hd + c) as u32);
                        o_cols.push(h * (hd as u32) + c as u32);
                    }
                }
                let mut res = ops
                    .gather_matrix_batch_async(&[
                        crate::ops::interp::GatherJob::Rows(q_m, &q_rows),
                        crate::ops::interp::GatherJob::Rows(k_m, &kv_rows),
                        crate::ops::interp::GatherJob::Rows(v_m, &kv_rows),
                        crate::ops::interp::GatherJob::Cols(o_m, &o_cols),
                    ])
                    .await?;
                let o = res.pop().unwrap_or_default();
                let v = res.pop().unwrap_or_default();
                let k = res.pop().unwrap_or_default();
                let q = res.pop().unwrap_or_default();
                Ok(HeadWeights {
                    head_dim: hd,
                    key_dim: hd,
                    d_model,
                    n_heads,
                    n_kv_heads: n_kv,
                    q,
                    k,
                    v,
                    o,
                    qk_map: Vec::new(),
                })
            }
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                let a = match &blk.mixer {
                    decoder::MixerLayer::SoftmaxAttn(a) => a,
                    decoder::MixerLayer::GatedDeltaNet(dn) => {
                        let n_v = dn.n_v_heads;
                        let n_k = dn.n_k_heads;
                        let d_v = dn.d_v;
                        let d_k = dn.d_k;
                        let key_width = n_k * d_k;
                        let groups = (n_v / n_k.max(1)).max(1);
                        for &h in head_ids {
                            if (h as usize) >= n_v {
                                return Err(MelatoninError::ShapeMismatch(format!(
                                    "head {h} out of range (n_v_heads={n_v})"
                                )));
                            }
                        }
                        let mut o_cols = Vec::with_capacity(head_ids.len() * d_v);
                        let mut q_rows = Vec::with_capacity(head_ids.len() * d_k);
                        let mut k_rows = Vec::with_capacity(head_ids.len() * d_k);
                        let mut v_rows = Vec::with_capacity(head_ids.len() * d_v);
                        let mut q_tap_idx = Vec::with_capacity(head_ids.len() * d_k);
                        let mut k_tap_idx = Vec::with_capacity(head_ids.len() * d_k);
                        let mut v_tap_idx = Vec::with_capacity(head_ids.len() * d_v);
                        let fused = matches!(&dn.qkv, decoder::DeltaNetQkv::Fused(_));
                        for &h in head_ids {
                            let hu = h as usize;
                            let kh = (hu / groups).min(n_k.saturating_sub(1));
                            for c in 0..d_v {
                                let vc = hu * d_v + c;
                                o_cols.push(vc as u32);
                                v_rows.push(if fused {
                                    (2 * key_width + vc) as u32
                                } else {
                                    vc as u32
                                });
                                v_tap_idx.push(2 * key_width + vc);
                            }
                            for c in 0..d_k {
                                let kc = kh * d_k + c;
                                q_rows.push(kc as u32);
                                k_rows.push(if fused {
                                    (key_width + kc) as u32
                                } else {
                                    kc as u32
                                });
                                q_tap_idx.push(kc);
                                k_tap_idx.push(key_width + kc);
                            }
                        }
                        let (mut q, mut k, mut v, o, conv_raw) = match &dn.qkv {
                            decoder::DeltaNetQkv::Fused(m) => {
                                let mut res = ops
                                    .gather_matrix_batch_async(&[
                                        crate::ops::interp::GatherJob::Rows(m, &q_rows),
                                        crate::ops::interp::GatherJob::Rows(m, &k_rows),
                                        crate::ops::interp::GatherJob::Rows(m, &v_rows),
                                        crate::ops::interp::GatherJob::Cols(&dn.out_proj, &o_cols),
                                        crate::ops::interp::GatherJob::Tensor(&dn.conv_weight),
                                    ])
                                    .await?;
                                let conv = res.pop().unwrap_or_default();
                                let o = res.pop().unwrap_or_default();
                                let v = res.pop().unwrap_or_default();
                                let k = res.pop().unwrap_or_default();
                                let q = res.pop().unwrap_or_default();
                                (q, k, v, o, conv)
                            }
                            decoder::DeltaNetQkv::Separate {
                                q_proj,
                                k_proj,
                                v_proj,
                            } => {
                                let mut res = ops
                                    .gather_matrix_batch_async(&[
                                        crate::ops::interp::GatherJob::Rows(q_proj, &q_rows),
                                        crate::ops::interp::GatherJob::Rows(k_proj, &k_rows),
                                        crate::ops::interp::GatherJob::Rows(v_proj, &v_rows),
                                        crate::ops::interp::GatherJob::Cols(&dn.out_proj, &o_cols),
                                        crate::ops::interp::GatherJob::Tensor(&dn.conv_weight),
                                    ])
                                    .await?;
                                let conv = res.pop().unwrap_or_default();
                                let o = res.pop().unwrap_or_default();
                                let v = res.pop().unwrap_or_default();
                                let k = res.pop().unwrap_or_default();
                                let q = res.pop().unwrap_or_default();
                                (q, k, v, o, conv)
                            }
                        };
                        let ks = dn.conv_kernel_size;
                        let n_ch = conv_raw.len() / ks.max(1);
                        let mut taps = vec![1.0f32; n_ch];
                        for c in 0..n_ch {
                            let mut s = 0.0f32;
                            for j in 0..ks {
                                s += conv_raw[c * ks + j];
                            }
                            taps[c] = s;
                        }
                        for (row_i, &ch) in q_tap_idx.iter().enumerate() {
                            let t = taps.get(ch).copied().unwrap_or(1.0);
                            let base = row_i * d_model;
                            for x in &mut q[base..base + d_model] {
                                *x *= t;
                            }
                        }
                        for (row_i, &ch) in k_tap_idx.iter().enumerate() {
                            let t = taps.get(ch).copied().unwrap_or(1.0);
                            let base = row_i * d_model;
                            for x in &mut k[base..base + d_model] {
                                *x *= t;
                            }
                        }
                        for (row_i, &ch) in v_tap_idx.iter().enumerate() {
                            let t = taps.get(ch).copied().unwrap_or(1.0);
                            let base = row_i * d_model;
                            for x in &mut v[base..base + d_model] {
                                *x *= t;
                            }
                        }
                        let key_heads = head_ids
                            .iter()
                            .map(|&h| (h as usize / groups).min(n_k.saturating_sub(1)));
                        let qk_map = self.read_head_maps(dn.q_map.as_ref(), key_heads).await?;
                        return Ok(HeadWeights {
                            head_dim: d_v,
                            key_dim: d_k,
                            d_model,
                            n_heads: n_v,
                            n_kv_heads: n_k,
                            q,
                            k,
                            v,
                            o,
                            qk_map,
                        });
                    }
                };
                let n_heads = a.n_heads;
                let n_kv = a.n_kv_heads;
                let hd = a.head_dim;
                let groups = n_heads / n_kv;
                for &h in head_ids {
                    if (h as usize) >= n_heads {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "head {h} out of range (n_heads={n_heads})"
                        )));
                    }
                }
                let mut o_cols = Vec::with_capacity(head_ids.len() * hd);
                for &h in head_ids {
                    for c in 0..hd {
                        o_cols.push(h * (hd as u32) + c as u32);
                    }
                }
                let (q, k, v, o) = match &a.qkv {
                    decoder::QkvProjection::Separate {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_has_gate,
                        k_eq_v,
                        ..
                    } => {
                        let q_stride = if *q_has_gate { 2 * hd } else { hd };
                        let mut q_rows = Vec::with_capacity(head_ids.len() * hd);
                        let mut kv_rows = Vec::with_capacity(head_ids.len() * hd);
                        for &h in head_ids {
                            let kv_h = (h as usize) / groups;
                            for c in 0..hd {
                                q_rows.push((h as usize * q_stride + c) as u32);
                                kv_rows.push((kv_h * hd + c) as u32);
                            }
                        }
                        // Resolve KV matrices (following kv_shared_source for Gemma 4 E2B if needed)
                        let (k_mat, v_mat): (&Matrix, &Matrix) = if let Some(kp) = k_proj {
                            let vp = if *k_eq_v {
                                kp
                            } else {
                                v_proj.as_ref().unwrap_or(kp)
                            };
                            (kp, vp)
                        } else if let Some(src_l) = a.kv_shared_source {
                            match &m.blocks[src_l].mixer {
                                decoder::MixerLayer::SoftmaxAttn(sa) => match &sa.qkv {
                                    decoder::QkvProjection::Separate {
                                        k_proj: Some(kp),
                                        v_proj: vp,
                                        k_eq_v: keqv,
                                        ..
                                    } => (kp, if *keqv { kp } else { vp.as_ref().unwrap_or(kp) }),
                                    _ => {
                                        return Err(MelatoninError::Unsupported(
                                            "invalid kv_shared_source projection".into(),
                                        ));
                                    }
                                },
                                _ => {
                                    return Err(MelatoninError::Unsupported(
                                        "invalid kv_shared_source mixer".into(),
                                    ));
                                }
                            }
                        } else {
                            return Err(MelatoninError::Unsupported(format!(
                                "layer {layer} has no k_proj"
                            )));
                        };
                        let mut res = ops
                            .gather_matrix_batch_async(&[
                                crate::ops::interp::GatherJob::Rows(q_proj, &q_rows),
                                crate::ops::interp::GatherJob::Rows(k_mat, &kv_rows),
                                crate::ops::interp::GatherJob::Rows(v_mat, &kv_rows),
                                crate::ops::interp::GatherJob::Cols(&a.o_proj, &o_cols),
                            ])
                            .await?;
                        let o = res.pop().unwrap_or_default();
                        let v = res.pop().unwrap_or_default();
                        let k = res.pop().unwrap_or_default();
                        let q = res.pop().unwrap_or_default();
                        (q, k, v, o)
                    }
                    decoder::QkvProjection::Fused {
                        qkv_proj,
                        interleaved,
                        ..
                    } => {
                        let mut q_rows = Vec::with_capacity(head_ids.len() * hd);
                        let mut k_rows = Vec::with_capacity(head_ids.len() * hd);
                        let mut v_rows = Vec::with_capacity(head_ids.len() * hd);
                        for &h in head_ids {
                            let hu = h as usize;
                            if *interleaved {
                                // GPT-NeoX: [H, 3*Dh]
                                for c in 0..hd {
                                    q_rows.push((hu * 3 * hd + c) as u32);
                                    k_rows.push((hu * 3 * hd + hd + c) as u32);
                                    v_rows.push((hu * 3 * hd + 2 * hd + c) as u32);
                                }
                            } else {
                                // GPT-2: [3, H*Dh]
                                let qkv_span = n_heads * hd;
                                for c in 0..hd {
                                    q_rows.push((hu * hd + c) as u32);
                                    k_rows.push((qkv_span + hu * hd + c) as u32);
                                    v_rows.push((2 * qkv_span + hu * hd + c) as u32);
                                }
                            }
                        }
                        let mut res = ops
                            .gather_matrix_batch_async(&[
                                crate::ops::interp::GatherJob::Rows(qkv_proj, &q_rows),
                                crate::ops::interp::GatherJob::Rows(qkv_proj, &k_rows),
                                crate::ops::interp::GatherJob::Rows(qkv_proj, &v_rows),
                                crate::ops::interp::GatherJob::Cols(&a.o_proj, &o_cols),
                            ])
                            .await?;
                        let o = res.pop().unwrap_or_default();
                        let v = res.pop().unwrap_or_default();
                        let k = res.pop().unwrap_or_default();
                        let q = res.pop().unwrap_or_default();
                        (q, k, v, o)
                    }
                };
                let qk_map = self
                    .read_head_maps(a.q_map.as_ref(), head_ids.iter().map(|&h| h as usize))
                    .await?;
                Ok(HeadWeights {
                    head_dim: hd,
                    key_dim: hd,
                    d_model,
                    n_heads,
                    n_kv_heads: n_kv,
                    q,
                    k,
                    v,
                    o,
                    qk_map,
                })
            }
        }
    }

    /// `[heads, dim, dim]` row-major maps `B_h` of the asked heads (nothing without a map).
    async fn read_head_maps(
        &self,
        map: Option<&HeadMap>,
        heads: impl Iterator<Item = usize>,
    ) -> Result<Vec<f32>> {
        let Some(map) = map else {
            return Ok(Vec::new());
        };
        let dim = map.dim;
        let rows: Vec<u32> = heads
            .flat_map(|h| (h * dim) as u32..((h + 1) * dim) as u32)
            .collect();
        let columns = self
            .ops()
            .gather_matrix_rows_async(&map.columns, &rows)
            .await?;
        let mut out = vec![0.0f32; columns.len()];
        for (from, to) in columns
            .chunks_exact(dim * dim)
            .zip(out.chunks_exact_mut(dim * dim))
        {
            for j in 0..dim {
                for i in 0..dim {
                    to[i * dim + j] = from[j * dim + i];
                }
            }
        }
        Ok(out)
    }

    /// Read static value/gate/output weight vectors for selected OV attention neurons at a gated `layer`.
    pub async fn ov_weights_async(&self, layer: usize, unit_ids: &[u32]) -> Result<OvWeights> {
        let d_model = self.info().hidden_size;
        let ops = self.ops();
        let LoadedModel::Decoder(m) = self else {
            return Err(MelatoninError::Unsupported(format!(
                "layer {layer} is not gated: it has no OV neurons"
            )));
        };
        let blk = m.blocks.get(layer).ok_or_else(|| {
            MelatoninError::ShapeMismatch(format!(
                "layer {layer} out of range (num_layers={})",
                m.blocks.len()
            ))
        })?;
        match &blk.mixer {
            decoder::MixerLayer::GatedDeltaNet(dn) => {
                let width = dn.n_v_heads * dn.d_v;
                let key_width = dn.n_k_heads * dn.d_k;
                for &u in unit_ids {
                    if (u as usize) >= width {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "ov unit {u} out of range (width={width})"
                        )));
                    }
                }
                let o = ops.gather_matrix_cols_async(&dn.out_proj, unit_ids).await?;
                let gate = ops
                    .gather_matrix_rows_async(&dn.in_proj_z, unit_ids)
                    .await?;
                let mut value = match &dn.qkv {
                    decoder::DeltaNetQkv::Fused(mat) => {
                        let v_rows: Vec<u32> = unit_ids
                            .iter()
                            .map(|&u| (2 * key_width) as u32 + u)
                            .collect();
                        ops.gather_matrix_rows_async(mat, &v_rows).await?
                    }
                    decoder::DeltaNetQkv::Separate { v_proj, .. } => {
                        ops.gather_matrix_rows_async(v_proj, unit_ids).await?
                    }
                };
                let conv_raw = dn.conv_weight.to_vec_f32_async(&ops.ctx).await?;
                let ks = dn.conv_kernel_size;
                let n_ch = conv_raw.len() / ks.max(1);
                let mut taps = vec![1.0f32; n_ch];
                for c in 0..n_ch {
                    let mut s = 0.0f32;
                    for j in 0..ks {
                        s += conv_raw[c * ks + j];
                    }
                    taps[c] = s;
                }
                for (row_i, &u) in unit_ids.iter().enumerate() {
                    let ch = 2 * key_width + u as usize;
                    let t = taps.get(ch).copied().unwrap_or(1.0);
                    let base = row_i * d_model;
                    for x in &mut value[base..base + d_model] {
                        *x *= t;
                    }
                }
                Ok(OvWeights {
                    head_dim: dn.d_v,
                    d_model,
                    n_heads: dn.n_v_heads,
                    n_kv_heads: dn.n_k_heads,
                    value,
                    gate,
                    o,
                })
            }
            decoder::MixerLayer::SoftmaxAttn(a) => {
                let hd = a.head_dim;
                let n_heads = a.n_heads;
                let n_kv = a.n_kv_heads;
                let width = n_heads * hd;
                let groups = (n_heads / n_kv.max(1)).max(1);
                for &u in unit_ids {
                    if (u as usize) >= width {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "ov unit {u} out of range (width={width})"
                        )));
                    }
                }
                let (q_proj_opt, q_has_gate, v_mat) = match &a.qkv {
                    decoder::QkvProjection::Separate {
                        q_proj,
                        k_proj,
                        v_proj,
                        q_has_gate,
                        k_eq_v,
                        ..
                    } => {
                        let v_ref = if *k_eq_v {
                            k_proj.as_ref()
                        } else {
                            v_proj.as_ref().or(k_proj.as_ref())
                        };
                        let v_mat = v_ref.ok_or_else(|| {
                            MelatoninError::Unsupported(format!(
                                "layer {layer} has no v_proj for OV weights"
                            ))
                        })?;
                        (Some(q_proj), *q_has_gate, v_mat)
                    }
                    decoder::QkvProjection::Fused { .. } => {
                        return Err(MelatoninError::Unsupported(format!(
                            "layer {layer} is not gated: it has no OV neurons"
                        )));
                    }
                };
                if !q_has_gate && a.attn_gate.is_none() {
                    return Err(MelatoninError::Unsupported(format!(
                        "layer {layer} is not gated: it has no OV neurons"
                    )));
                }
                let o = ops.gather_matrix_cols_async(&a.o_proj, unit_ids).await?;
                let mut v_rows = Vec::with_capacity(unit_ids.len());
                let mut g_rows = Vec::with_capacity(unit_ids.len());
                for &u in unit_ids {
                    let h = (u as usize) / hd;
                    let c = (u as usize) % hd;
                    let kv_h = h / groups;
                    v_rows.push((kv_h * hd + c) as u32);
                    g_rows.push((h * 2 * hd + hd + c) as u32);
                }
                let value = ops.gather_matrix_rows_async(v_mat, &v_rows).await?;
                let gate = if let Some(ag) = &a.attn_gate {
                    ops.gather_matrix_rows_async(ag, unit_ids).await?
                } else {
                    ops.gather_matrix_rows_async(q_proj_opt.unwrap(), &g_rows)
                        .await?
                };
                Ok(OvWeights {
                    head_dim: hd,
                    d_model,
                    n_heads,
                    n_kv_heads: n_kv,
                    value,
                    gate,
                    o,
                })
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn embed_rows_blocking(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        pollster::block_on(self.embed_rows_async(token_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn unembed_rows_blocking(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        pollster::block_on(self.unembed_rows_async(token_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn neuron_weights_blocking(
        &self,
        layer: usize,
        neuron_ids: &[u32],
    ) -> Result<NeuronWeights> {
        pollster::block_on(self.neuron_weights_async(layer, neuron_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn neuron_read_dots_blocking(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
        form: ReadRowForm<'_>,
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.neuron_read_dots_async(layer, vectors, neuron_ids, form))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn neuron_write_dots_blocking(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.neuron_write_dots_async(layer, vectors, neuron_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn head_weights_blocking(&self, layer: usize, head_ids: &[u32]) -> Result<HeadWeights> {
        pollster::block_on(self.head_weights_async(layer, head_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn head_write_dots_blocking(
        &self,
        layer: usize,
        vectors: &[f32],
        head_ids: &[u32],
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.head_write_dots_async(layer, vectors, head_ids))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn lens_transport_blocking(
        &self,
        vectors: &[f32],
        blocks: &[Option<&Matrix>],
        transpose: bool,
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.lens_transport_async(vectors, blocks, transpose))
    }

    /// List canonical norm site names available on this model for `norm_weights_async`.
    pub fn norm_sites(&self) -> Vec<String> {
        let mut out = Vec::new();
        match self {
            LoadedModel::Qwen3(m) => {
                for l in 0..m.info().num_layers {
                    out.push(format!("blocks.{l}.ln1"));
                    out.push(format!("blocks.{l}.attn.q_norm"));
                    out.push(format!("blocks.{l}.attn.k_norm"));
                    out.push(format!("blocks.{l}.ln2"));
                }
                out.push("norm_final".to_owned());
            }
            LoadedModel::Decoder(m) => {
                if m.embed_norm.is_some() {
                    out.push("embed_norm".to_owned());
                }
                if m.ple.is_some() {
                    out.push("ple.projection_norm".to_owned());
                }
                for (l, blk) in m.blocks.iter().enumerate() {
                    if blk.n1.is_some() {
                        out.push(format!("blocks.{l}.ln1"));
                    }
                    match &blk.mixer {
                        decoder::MixerLayer::SoftmaxAttn(a) => {
                            if a.q_norm.is_some() {
                                out.push(format!("blocks.{l}.attn.q_norm"));
                            }
                            if a.k_norm.is_some() {
                                out.push(format!("blocks.{l}.attn.k_norm"));
                            }
                            if a.v_norm.is_some() {
                                out.push(format!("blocks.{l}.attn.v_norm"));
                            }
                        }
                        decoder::MixerLayer::GatedDeltaNet(_) => {
                            out.push(format!("blocks.{l}.attn.o_norm"));
                        }
                    }
                    if blk.post1.is_some() {
                        out.push(format!("blocks.{l}.attn.post_norm"));
                    }
                    if blk.n2.is_some() {
                        out.push(format!("blocks.{l}.ln2"));
                    }
                    if blk.post2.is_some() {
                        out.push(format!("blocks.{l}.mlp.post_norm"));
                    }
                    if blk.ple.is_some() {
                        out.push(format!("blocks.{l}.ple.post_norm"));
                    }
                }
                out.push("norm_final".to_owned());
            }
        }
        out
    }

    async fn read_norm_layer_async(
        &self,
        norm: &decoder::NormLayer,
        fallback_dim: usize,
    ) -> Result<NormWeights> {
        let ctx = self.ctx();
        match norm {
            decoder::NormLayer::Rms { weight, eps, mode } => {
                let effective = match mode {
                    crate::ops::norm::RmsNormMode::Standard => {
                        let w = weight.as_ref().ok_or_else(|| {
                            MelatoninError::WeightLoad("standard RMSNorm missing weight".into())
                        })?;
                        w.to_vec_f32_async(ctx).await?
                    }
                    crate::ops::norm::RmsNormMode::ZeroCentered => {
                        let w = weight.as_ref().ok_or_else(|| {
                            MelatoninError::WeightLoad(
                                "zero-centered RMSNorm missing weight".into(),
                            )
                        })?;
                        let mut v = w.to_vec_f32_async(ctx).await?;
                        for x in &mut v {
                            *x += 1.0;
                        }
                        v
                    }
                    crate::ops::norm::RmsNormMode::Weightless => vec![1.0f32; fallback_dim],
                };
                Ok(NormWeights {
                    kind: NormKind::RmsNorm,
                    weight: effective,
                    bias: None,
                    eps: *eps,
                })
            }
            decoder::NormLayer::LayerNorm { weight, bias, eps } => {
                let w = weight.to_vec_f32_async(ctx).await?;
                let b = match bias {
                    Some(bt) => Some(bt.to_vec_f32_async(ctx).await?),
                    None => None,
                };
                Ok(NormWeights {
                    kind: NormKind::LayerNorm,
                    weight: w,
                    bias: b,
                    eps: *eps,
                })
            }
        }
    }

    /// Read the effective f32 gain vector (and optional LayerNorm bias) of any norm site,
    /// matching the exact scale applied in `forward` (folding Gemma/Qwen3.5 `1 + w` offsets,
    /// MLC pre-offset norms, and weightless norms).
    pub async fn norm_weights_async(&self, site: &str) -> Result<NormWeights> {
        let d_model = self.info().hidden_size;
        let ctx = self.ctx();

        if site == "norm_final" || site == "norm_final.out" {
            return match self {
                LoadedModel::Qwen3(m) => {
                    let (w, eps) = m.norm_final();
                    Ok(NormWeights {
                        kind: NormKind::RmsNorm,
                        weight: w.to_vec_f32_async(ctx).await?,
                        bias: None,
                        eps,
                    })
                }
                LoadedModel::Decoder(m) => self.read_norm_layer_async(&m.norm_final, d_model).await,
            };
        }
        if site == "embed_norm" || site == "embed_norm.out" {
            if let LoadedModel::Decoder(m) = self
                && let Some(n) = &m.embed_norm
            {
                return self.read_norm_layer_async(n, d_model).await;
            }
            return Err(MelatoninError::InvalidSite(format!(
                "model has no norm site '{site}'"
            )));
        }
        if site == "ple.projection_norm" {
            if let LoadedModel::Decoder(m) = self
                && let Some(ple) = &m.ple
            {
                return self
                    .read_norm_layer_async(&ple.projection_norm, ple.ple_dim)
                    .await;
            }
            return Err(MelatoninError::InvalidSite(format!(
                "model has no norm site '{site}'"
            )));
        }

        let Some(rest) = site.strip_prefix("blocks.") else {
            return Err(MelatoninError::InvalidSite(format!(
                "unknown norm site '{site}'"
            )));
        };
        let Some((layer_str, suffix)) = rest.split_once('.') else {
            return Err(MelatoninError::InvalidSite(format!(
                "unknown norm site '{site}'"
            )));
        };
        let layer: usize = layer_str.parse().map_err(|_| {
            MelatoninError::InvalidSite(format!("invalid layer index in norm site '{site}'"))
        })?;

        match self {
            LoadedModel::Qwen3(m) => {
                let (ln1, ln2, qn, kn, eps) = m.layer_norms(layer)?;
                let tensor = match suffix {
                    "ln1" | "ln1.out" | "input_layernorm" => ln1,
                    "ln2" | "ln2.out" | "pre_feedforward_layernorm" => ln2,
                    "attn.q_norm" => qn,
                    "attn.k_norm" => kn,
                    _ => {
                        return Err(MelatoninError::InvalidSite(format!(
                            "qwen3 has no norm site '{site}'"
                        )));
                    }
                };
                Ok(NormWeights {
                    kind: NormKind::RmsNorm,
                    weight: tensor.to_vec_f32_async(ctx).await?,
                    bias: None,
                    eps,
                })
            }
            LoadedModel::Decoder(m) => {
                let blk = m.blocks.get(layer).ok_or_else(|| {
                    MelatoninError::ShapeMismatch(format!(
                        "layer {layer} out of range (num_layers={})",
                        m.blocks.len()
                    ))
                })?;
                match suffix {
                    "ln1" | "ln1.out" | "input_layernorm" => {
                        let n = blk.n1.as_ref().ok_or_else(|| {
                            MelatoninError::InvalidSite(format!(
                                "block {layer} has no input norm ('{site}')"
                            ))
                        })?;
                        self.read_norm_layer_async(n, d_model).await
                    }
                    "attn.post_norm" | "post_attn_norm" | "post_attention_layernorm" => {
                        let n = blk.post1.as_ref().ok_or_else(|| {
                            MelatoninError::InvalidSite(format!(
                                "block {layer} has no post-attention residual norm ('{site}')"
                            ))
                        })?;
                        self.read_norm_layer_async(n, d_model).await
                    }
                    "ln2" | "ln2.out" | "pre_feedforward_layernorm" => {
                        let n = blk.n2.as_ref().ok_or_else(|| {
                            MelatoninError::InvalidSite(format!(
                                "block {layer} has no MLP input norm ('{site}')"
                            ))
                        })?;
                        self.read_norm_layer_async(n, d_model).await
                    }
                    "mlp.post_norm" | "post_mlp_norm" | "post_feedforward_layernorm" => {
                        let n = blk.post2.as_ref().ok_or_else(|| {
                            MelatoninError::InvalidSite(format!(
                                "block {layer} has no post-feedforward residual norm ('{site}')"
                            ))
                        })?;
                        self.read_norm_layer_async(n, d_model).await
                    }
                    "attn.q_norm" => match &blk.mixer {
                        decoder::MixerLayer::SoftmaxAttn(a) => {
                            let (n, full_width) = a.q_norm.as_ref().ok_or_else(|| {
                                MelatoninError::InvalidSite(format!(
                                    "block {layer} has no q_norm ('{site}')"
                                ))
                            })?;
                            let dim = if *full_width {
                                a.n_heads * a.head_dim
                            } else {
                                a.head_dim
                            };
                            self.read_norm_layer_async(n, dim).await
                        }
                        decoder::MixerLayer::GatedDeltaNet(_) => Err(MelatoninError::InvalidSite(
                            format!("block {layer} is Gated DeltaNet and has no q_norm"),
                        )),
                    },
                    "attn.k_norm" => match &blk.mixer {
                        decoder::MixerLayer::SoftmaxAttn(a) => {
                            let (n, full_width) = a.k_norm.as_ref().ok_or_else(|| {
                                MelatoninError::InvalidSite(format!(
                                    "block {layer} has no k_norm ('{site}')"
                                ))
                            })?;
                            let dim = if *full_width {
                                a.n_kv_heads * a.head_dim
                            } else {
                                a.head_dim
                            };
                            self.read_norm_layer_async(n, dim).await
                        }
                        decoder::MixerLayer::GatedDeltaNet(_) => Err(MelatoninError::InvalidSite(
                            format!("block {layer} is Gated DeltaNet and has no k_norm"),
                        )),
                    },
                    "attn.v_norm" => match &blk.mixer {
                        decoder::MixerLayer::SoftmaxAttn(a) => {
                            let n = a.v_norm.as_ref().ok_or_else(|| {
                                MelatoninError::InvalidSite(format!(
                                    "block {layer} has no v_norm ('{site}')"
                                ))
                            })?;
                            self.read_norm_layer_async(n, a.head_dim).await
                        }
                        decoder::MixerLayer::GatedDeltaNet(_) => Err(MelatoninError::InvalidSite(
                            format!("block {layer} is Gated DeltaNet and has no v_norm"),
                        )),
                    },
                    "attn.o_norm" => match &blk.mixer {
                        decoder::MixerLayer::GatedDeltaNet(dn) => Ok(NormWeights {
                            kind: NormKind::RmsNorm,
                            weight: dn.o_norm_weight.to_vec_f32_async(ctx).await?,
                            bias: None,
                            eps: dn.o_norm_eps,
                        }),
                        decoder::MixerLayer::SoftmaxAttn(_) => Err(MelatoninError::InvalidSite(
                            format!("block {layer} is softmax attention and has no o_norm"),
                        )),
                    },
                    "ple.post_norm" => {
                        let ple = blk.ple.as_ref().ok_or_else(|| {
                            MelatoninError::InvalidSite(format!(
                                "block {layer} has no ple.post_norm ('{site}')"
                            ))
                        })?;
                        self.read_norm_layer_async(&ple.post_norm, d_model).await
                    }
                    _ => Err(MelatoninError::InvalidSite(format!(
                        "unknown norm site '{site}'"
                    ))),
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn norm_weights_blocking(&self, site: &str) -> Result<NormWeights> {
        pollster::block_on(self.norm_weights_async(site))
    }

    /// Sample one next token on GPU from an existing logits tensor.
    pub async fn sample_from_logits_async(
        &self,
        logits: &Tensor,
        params: SampleParams,
    ) -> Result<SampleResult> {
        self.ops().sample_next_async(logits, params).await
    }

    /// Run one forward step (with optional cached `session` and `hooks`/`prepared`) and sample
    /// the next token on GPU, returning both `SampleResult` and `ForwardOutput`.
    pub async fn sample_next_async(
        &self,
        input_ids: &[u32],
        session: Option<&mut Session>,
        hooks: &HookProgram,
        prepared: Option<&PreparedHookProgram>,
        params: SampleParams,
    ) -> Result<(SampleResult, ForwardOutput)> {
        if self.is_fast_path() {
            if let Some(prep) = prepared
                && !prep.program().is_empty()
            {
                return Err(MelatoninError::InvalidHook(
                    "cannot run prepared hooks while fast_path is enabled; call set_fast_path(false) for interpretability"
                        .to_owned(),
                ));
            }
            return crate::fast::fast_sample_next_async(self, input_ids, session, hooks, params)
                .await;
        }
        let ops = self.ops();
        let mut uniforms = ops.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut encoder = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sample-next-fused"),
            });
        let active_hooks = prepared.map(|p| p.program()).unwrap_or(hooks);
        let (logits, mut runner) = match self {
            LoadedModel::Qwen3(m) => {
                let (l, r, _) = m.encode_forward(
                    input_ids,
                    1,
                    session,
                    active_hooks,
                    prepared,
                    &LogitsMode::Last,
                    64 * 1024,
                    &mut encoder,
                    &mut uniforms,
                    false,
                )?;
                (l, r)
            }
            LoadedModel::Decoder(m) => m.encode_forward(
                input_ids,
                1,
                session,
                active_hooks,
                prepared,
                &LogitsMode::Last,
                64 * 1024,
                &mut encoder,
                &mut uniforms,
                false,
            )?,
        };
        let pending_sample = ops.encode_sample_next_with_runner(
            &mut encoder,
            &mut uniforms,
            &logits,
            params,
            &mut runner,
        )?;
        uniforms.upload();
        ops.ctx.queue.submit([encoder.finish()]);

        let (sample, reads, gpu_cache) = runner
            .finish_reads_with_extra_async(move |chunks| pending_sample.finalize(chunks))
            .await?;
        Ok((
            sample,
            ForwardOutput {
                logits,
                reads,
                gpu_cache,
            },
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn sample_next_blocking(
        &self,
        input_ids: &[u32],
        session: Option<&mut Session>,
        hooks: &HookProgram,
        prepared: Option<&PreparedHookProgram>,
        params: SampleParams,
    ) -> Result<(SampleResult, ForwardOutput)> {
        pollster::block_on(self.sample_next_async(input_ids, session, hooks, prepared, params))
    }

    /// Exact device-side top-K selection directly on a GPU logits tensor (with optional sparse
    /// presence/frequency penalties and additive logit bias).
    pub async fn top_k_logits_async(
        &self,
        logits: &Tensor,
        k: usize,
        opts: &TopKLogitsOptions,
    ) -> Result<TopKLogitsResult> {
        self.ops().top_k_logits_async(logits, k, opts).await
    }

    /// Run one forward step (`LogitsMode::Last`) and compute exact device-side top-K logits
    /// directly on the GPU-resident logits row without transferring `[V]` to the host.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_top_k_async(
        &self,
        input_ids: &[u32],
        session: Option<&mut Session>,
        hooks: &HookProgram,
        prepared: Option<&PreparedHookProgram>,
        k: usize,
        opts: &TopKLogitsOptions,
    ) -> Result<(TopKLogitsResult, ForwardOutput)> {
        let out = if let Some(prep) = prepared {
            self.forward_prepared_with_logits_async(input_ids, 1, session, prep, &LogitsMode::Last)
                .await?
                .0
        } else {
            self.forward_with_logits_async(input_ids, 1, session, hooks, &LogitsMode::Last)
                .await?
        };
        let topk = self.ops().top_k_logits_async(&out.logits, k, opts).await?;
        Ok((topk, out))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_top_k_blocking(
        &self,
        input_ids: &[u32],
        session: Option<&mut Session>,
        hooks: &HookProgram,
        prepared: Option<&PreparedHookProgram>,
        k: usize,
        opts: &TopKLogitsOptions,
    ) -> Result<(TopKLogitsResult, ForwardOutput)> {
        pollster::block_on(self.forward_top_k_async(input_ids, session, hooks, prepared, k, opts))
    }
}
