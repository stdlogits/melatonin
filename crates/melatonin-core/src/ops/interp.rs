//! Phase C2 generic interpretability ops:
//! - R-lens / logit-lens reads (sharded GPU logsumexp + top-k + probe token probabilities)
//! - S-lens footprint reads (sharded embedding projection + masking + GPU top-k)
//! - SAE encode (ReLU / JumpReLU, dense or GPU top-k) and decode
//! - Unit activity reducers (`act_top` per `+` / `-` pole with caller-supplied scales)
//! - Static weight matrix row/column reads (F32 & packed F16, exact dequantized values)
//! - GPU sampling (temperature, top-k, top-p, entropy, logprob, top-k alternatives)

use bytemuck::{Pod, Zeroable};

use crate::device::{GpuContext, UniformArena};
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders_c::{
    BIAS_SHIFT_WGSL, EMBED_ROW_SCALE_WGSL, FOOTPRINT_AFFINE_WGSL, FOOTPRINT_MASK_WGSL,
    HEAD_WRITE_GRAMS_WGSL, LENS_AGG_BLOCK_TOPK_WGSL, LENS_AGG_GATHER_PROBS_WGSL,
    LENS_MATVEC_ROW_WGSL, LENS_MERGE_TOPK_WGSL, LENS_ROW_LSE_WGSL, LOGITS_RADIX_HIST_WGSL,
    LOGITS_SPARSE_ADJUST_WGSL, LOGITS_THRESHOLD_GATHER_WGSL, LOGITS_TIE_BLOCK_COUNT_WGSL,
    MATRIX_COL_DOTS_WGSL, MATRIX_GATHER_COLS_Q4F32_WGSL, MATRIX_GATHER_COLS_WGSL,
    MATRIX_GATHER_ROWS_Q4F32_WGSL, MATRIX_GATHER_ROWS_WGSL, MATRIX_ROW_DOTS_WGSL,
    PREPARE_HEAD_WRITES_WGSL, ROW_ID_GATHER_WGSL, ROW_ID_RANK_WGSL, SAE_ACT_WGSL,
    TOP_UNITS_POLE_WGSL, VOCAB_BLOCK_STATS_TOPK_WGSL, VOCAB_GATHER_COLS_WGSL,
};
use crate::ops::shaders_fast::{
    lens_agg_block_topk_sg32_wgsl, lens_matvec_row_sg32_wgsl, vocab_block_stats_topk_sg32_wgsl,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Matrix, StagingArena, StagingSlice, Tensor, WeightDtype};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VocabBlockUniforms {
    n_rows: u32,
    cols: u32,
    k: u32,
    n_blocks: u32,
    block_cols: u32,
    col_offset: u32,
    inv_temp: f32,
    grid_x: u32,
    blk_offset: u32,
    total_blocks: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensMatvecRowUniforms {
    row_idx: u32,
    n_chunk: u32,
    dim: u32,
    col_offset: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensRowLseUniforms {
    n_rows: u32,
    total_blocks: u32,
    grid_x: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensMergeTopkUniforms {
    n_rows: u32,
    n_candidates: u32,
    k_out: u32,
    apply_softmax: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensAggBlockUniforms {
    n_layers: u32,
    cols: u32,
    w: u32,
    n_blocks: u32,
    block_cols: u32,
    col_offset: u32,
    blk_offset: u32,
    inv_n_layers: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LensAggGatherUniforms {
    n_layers: u32,
    cols: u32,
    w: u32,
    col_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VocabGatherUniforms {
    n_rows: u32,
    cols: u32,
    n_probes: u32,
    col_offset: u32,
    inv_temp: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FootprintAffineUniforms {
    n_rows: u32,
    cols: u32,
    col_offset: u32,
    has_mask: u32,
    scale_e: f32,
    has_row_scale: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedRowScaleUniforms {
    rows: u32,
    cols: u32,
    dtype: u32,
    grid_x: u32,
    scale: f32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SaeActUniforms {
    n_rows: u32,
    n_features: u32,
    mode: u32,
    has_max_act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BiasShiftUniforms {
    n_rows: u32,
    dim: u32,
    sign: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TopUnitsUniforms {
    n_rows: u32,
    n_units: u32,
    k: u32,
    has_neg_scale: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatrixGatherRowsUniforms {
    n_ids: u32,
    cols: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatrixGatherColsUniforms {
    n_ids: u32,
    cols: u32,
    total_rows: u32,
    row_start: u32,
    chunk_rows: u32,
    is_f16: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatrixColDotsUniforms {
    n_ids: u32,
    cols: u32,
    span: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,
    vec_base: u32,
    out_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatrixRowDotsUniforms {
    n_ids: u32,
    cols: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,
    has_gain: u32,
    centred: u32,
    unit: u32,
}

/// How a row of an input weight is taken before it is dotted: as the norm before the weight reads
/// it (times the norm's `gain`, less its mean under a LayerNorm) and, with `unit`, at unit length.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadRowForm<'a> {
    pub gain: Option<&'a [f32]>,
    pub centred: bool,
    pub unit: bool,
}

/// A weight `[rows, cols]` resident on the GPU, as `col_segment_dots_async` reads it: its element
/// type, its width and its row shards (`buffer`, q4 `scales`, first row, row count).
pub(crate) struct DotWeight<'a> {
    pub dtype: WeightDtype,
    pub cols: usize,
    pub shards: Vec<(&'a wgpu::Buffer, Option<&'a wgpu::Buffer>, usize, usize)>,
}

impl<'a> DotWeight<'a> {
    pub fn of_matrix(m: &'a Matrix) -> Self {
        Self {
            dtype: m.dtype,
            cols: m.cols,
            shards: m
                .chunks
                .iter()
                .map(|c| {
                    (
                        &**c.buffer,
                        c.scales.as_deref().map(|b| &**b),
                        c.row_start,
                        c.rows,
                    )
                })
                .collect(),
        }
    }

    /// An f32 tensor read as one shard of `[rows, cols]`.
    pub fn of_f32_tensor(t: &'a Tensor, rows: usize, cols: usize) -> Self {
        Self {
            dtype: WeightDtype::F32,
            cols,
            shards: vec![(t.buffer(), None, 0, rows)],
        }
    }
}

impl DotWeight<'_> {
    /// The kernel's dtype code, or the refusal for a q4 weight it cannot read.
    fn kernel_dtype(&self) -> Result<u32> {
        Ok(match self.dtype {
            WeightDtype::F32 => 0,
            WeightDtype::F16 => 1,
            WeightDtype::Q4F32 => {
                if !self.cols.is_multiple_of(32) || self.shards.iter().any(|s| s.1.is_none()) {
                    return Err(MelatoninError::WeightLoad(
                        "Q4F32 column dots need 32-aligned columns and a scales buffer per shard"
                            .into(),
                    ));
                }
                2
            }
        })
    }
}

/// The row base `col_segment_dots_async` reads as "this id is not in this weight".
pub(crate) const DOT_SKIP: u32 = u32::MAX;

/// One dispatch's slice of a column-dot product: `m` vectors `span` wide from element
/// `vec_base`, written from element `out_base`.
#[derive(Clone, Copy)]
struct ColDotsBlock {
    m: usize,
    span: usize,
    vec_base: usize,
    out_base: usize,
}

/// The column-dot grid is `[ids / 32, vectors]` workgroups, each under WebGPU's 65535.
fn check_col_dots_grid(m: usize, n_ids: usize) -> Result<()> {
    if m > 65535 || n_ids.div_ceil(32) > 65535 {
        return Err(MelatoninError::ShapeMismatch(format!(
            "column dots take at most 65535 vectors and {} ids, got {m} and {n_ids}",
            65535 * 32
        )));
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitsSparseAdjustUniforms {
    n: u32,
    vocab: u32,
    presence: f32,
    frequency: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitsRadixHistUniforms {
    vocab: u32,
    prefix_val: u32,
    prefix_mask: u32,
    shift: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitsTieBlockCountUniforms {
    vocab: u32,
    thresh: u32,
    grid_x: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitsThresholdGatherUniforms {
    vocab: u32,
    thresh: u32,
    tie_id_limit: u32,
    capacity: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Sparse presence and frequency penalties applied before exact device-side top-K selection.
///
/// For each `(token_id, count)` with `count > 0`:
/// `logits[token_id] -= frequency * (count as f32) + presence`.
#[derive(Debug, Clone, Default)]
pub struct LogitPenalties {
    pub presence: f32,
    pub frequency: f32,
    pub counts: Vec<(u32, u32)>,
}

/// Options for exact device-side top-K selection on a logits row.
///
/// Penalties are applied first, followed by additive `bias` entries, matching OpenAI / drowse
/// sampling order.
#[derive(Debug, Clone, Default)]
pub struct TopKLogitsOptions {
    pub bias: Vec<(u32, f32)>,
    pub penalties: Option<LogitPenalties>,
}

/// Exact top-K `(token_id, adjusted_logit)` pairs in descending logit order with ties broken by
/// lower token ID.
#[derive(Debug, Clone)]
pub struct TopKLogitsResult {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
}

#[inline]
fn f32_to_ordered_u32_cpu(v: f32) -> u32 {
    let b_raw = v.to_bits();
    if (b_raw & 0x7F80_0000) == 0x7F80_0000 && (b_raw & 0x007F_FFFF) != 0 {
        return 0;
    }
    let b = if (b_raw & 0x7FFF_FFFF) == 0 { 0 } else { b_raw };
    if (b & 0x8000_0000) != 0 {
        !b
    } else {
        b ^ 0x8000_0000
    }
}

/// Output of a GPU R-lens or logit-lens read across `N` rows.
#[derive(Debug, Clone)]
pub struct LensReadResult {
    pub n_rows: usize,
    pub top_k: usize,
    /// Flattened `[n_rows, top_k]` token IDs ranked by probability descending (tie-break: id ascending).
    pub top_ids: Vec<u32>,
    /// Flattened `[n_rows, top_k]` exact softmax probabilities over the full vocabulary.
    pub top_probs: Vec<f32>,
    /// Flattened `[n_rows, probe_token_ids.len()]` exact probabilities for requested token IDs.
    pub probe_probs: Vec<f32>,
    /// Exact full-vocabulary `logsumexp` per row (`[n_rows]`).
    pub logsumexp: Vec<f32>,
}

/// Optional fused full-vocabulary layer-aggregated top-`w` output from `lens_read_layers_*`.
#[derive(Debug, Clone)]
pub struct LensAggregateResult {
    pub top_w: usize,
    pub n_layers: usize,
    /// `[top_w]` token IDs ranked by `strength(v) = mean_l p_l(v)` descending (tie-break: id ascending).
    pub ids: Vec<u32>,
    /// `[top_w]` exact `strength(ids[i]) = mean_l p_l(ids[i])` over the full vocabulary.
    pub strengths: Vec<f32>,
    /// Flattened `[top_w, n_layers]` exact per-layer probabilities `p_l(ids[i])`.
    pub per_layer_probs: Vec<f32>,
}

/// Output of a multi-layer GPU R-lens or logit-lens read executed in a single submission and
/// single readback.
#[derive(Debug, Clone)]
pub struct MultiLayerLensReadResult {
    pub n_layers: usize,
    pub top_k: usize,
    /// Flattened `[n_layers, top_k]` token IDs ranked by probability descending (tie-break: id ascending).
    pub top_ids: Vec<u32>,
    /// Flattened `[n_layers, top_k]` exact softmax probabilities over the full vocabulary.
    pub top_probs: Vec<f32>,
    /// Flattened `[n_layers, probe_token_ids.len()]` exact probabilities for requested token IDs.
    pub probe_probs: Vec<f32>,
    /// Exact full-vocabulary `logsumexp` per layer (`[n_layers]`).
    pub logsumexp: Vec<f32>,
    /// Flattened `[n_layers, m]` probabilities of each row's own tokens (empty when none asked).
    pub row_probs: Vec<f32>,
    /// Flattened `[n_layers, m]` ranks of those tokens: how many have a strictly greater logit.
    pub row_ranks: Vec<u32>,
    /// Present when `aggregate_top_w` is `Some(w)` with `w > 0`.
    pub aggregate: Option<LensAggregateResult>,
}

/// Output of a GPU S-lens footprint read across `N` rows.
#[derive(Debug, Clone)]
pub struct FootprintReadResult {
    pub n_rows: usize,
    pub top_k: usize,
    pub top_ids: Vec<u32>,
    pub top_scores: Vec<f32>,
    pub probe_scores: Vec<f32>,
    /// Flattened `[n_rows, m]` footprints of each row's own tokens, the mask aside.
    pub row_scores: Vec<f32>,
    /// Flattened `[n_rows, m]` ranks: how many unmasked tokens have a strictly greater footprint.
    pub row_ranks: Vec<u32>,
}

struct RowIds {
    n_rows: usize,
    m: usize,
    ids: Tensor,
    targets: Tensor,
    counts: Tensor,
}

/// GPU-resident Sparse Autoencoder weights (supports both ReLU and JumpReLU, optional `b_dec`
/// input centering, optional `max_act` normalization, and encoder-only mode when `w_dec` is `None`).
///
/// ### `max_act` normalization
/// When `max_act` (`[n_features]`) is provided, `sae_encode` and `sae_encode_topk` divide every
/// post-activation feature value by `max(max_act[j], 1e-30)` (producing normalized `act / max_act`
/// scores). Omit `max_act` (`None`) when raw unnormalized activations are desired (matching native
/// drowse's SAE readout).
pub struct SaeWeights {
    pub w_enc: Matrix,             // [n_features, d_model]
    pub b_enc: Tensor,             // [n_features]
    pub w_dec: Option<Matrix>,     // [d_model, n_features]; None for encoder-only SAEs
    pub b_dec: Option<Tensor>,     // [d_model]
    pub threshold: Option<Tensor>, // [n_features] (if Some -> JumpReLU, else ReLU)
    pub max_act: Option<Tensor>,   // [n_features]
    pub subtract_b_dec: bool,
}

impl SaeWeights {
    /// Upload SAE weights onto the GPU.
    ///
    /// Pass `w_dec = None` to construct an encoder-only SAE (halving GPU weight memory; `sae_encode`
    /// and `sae_encode_topk` work identically, `b_dec` can still be supplied for `subtract_b_dec`,
    /// and `sae_decode` returns `MelatoninError::Unsupported`).
    ///
    /// When `max_act` is `Some`, every post-activation feature value `a[j]` is divided by
    /// `max(max_act[j], 1e-30)`. Pass `max_act = None` to keep raw unnormalized activations.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32(
        ctx: &GpuContext,
        d_model: usize,
        n_features: usize,
        w_enc: &[f32],
        b_enc: &[f32],
        w_dec: Option<&[f32]>,
        b_dec: Option<&[f32]>,
        threshold: Option<&[f32]>,
        max_act: Option<&[f32]>,
        subtract_b_dec: bool,
    ) -> Result<Self> {
        let w_enc_m = Matrix::from_f32(ctx, "sae-w-enc", n_features, d_model, w_enc)?;
        let b_enc_t = Tensor::from_f32_slice(ctx, "sae-b-enc", vec![n_features], b_enc)?;
        let w_dec_m = match w_dec {
            Some(v) => Some(Matrix::from_f32(ctx, "sae-w-dec", d_model, n_features, v)?),
            None => None,
        };
        let b_dec_t = match b_dec {
            Some(v) => Some(Tensor::from_f32_slice(ctx, "sae-b-dec", vec![d_model], v)?),
            None => None,
        };
        let threshold_t = match threshold {
            Some(v) => Some(Tensor::from_f32_slice(
                ctx,
                "sae-thresh",
                vec![n_features],
                v,
            )?),
            None => None,
        };
        let max_act_t = match max_act {
            Some(v) => Some(Tensor::from_f32_slice(
                ctx,
                "sae-max-act",
                vec![n_features],
                v,
            )?),
            None => None,
        };
        Ok(Self {
            w_enc: w_enc_m,
            b_enc: b_enc_t,
            w_dec: w_dec_m,
            b_dec: b_dec_t,
            threshold: threshold_t,
            max_act: max_act_t,
            subtract_b_dec,
        })
    }

    pub fn d_model(&self) -> usize {
        self.w_enc.cols
    }

    pub fn n_features(&self) -> usize {
        self.w_enc.rows
    }

    /// Returns `true` if decoder weights (`w_dec`) are loaded and `sae_decode` is available.
    pub fn has_decoder(&self) -> bool {
        self.w_dec.is_some()
    }

    /// Total GPU buffer bytes occupied by this SAE's weights.
    pub fn byte_size(&self) -> u64 {
        self.w_enc.byte_size()
            + self.b_enc.byte_size()
            + self.w_dec.as_ref().map_or(0, Matrix::byte_size)
            + self.b_dec.as_ref().map_or(0, Tensor::byte_size)
            + self.threshold.as_ref().map_or(0, Tensor::byte_size)
            + self.max_act.as_ref().map_or(0, Tensor::byte_size)
    }
}

/// Sparse top-k output from `sae_encode_topk`.
#[derive(Debug, Clone)]
pub struct SaeTopKResult {
    pub n_rows: usize,
    pub top_k: usize,
    pub ids: Vec<u32>,
    pub acts: Vec<f32>,
}

/// Output of per-position unit activity reduction (`act_top` per `+` and `-` pole).
#[derive(Debug, Clone)]
pub struct TopUnitsResult {
    pub n_rows: usize,
    pub top_k: usize,
    /// `[n_rows, top_k]` unit IDs for `+` pole.
    pub pos_ids: Vec<u32>,
    /// `[n_rows, top_k]` scale-normalized scores (`act / scale_pos`) for `+` pole.
    pub pos_scores: Vec<f32>,
    /// `[n_rows, top_k]` raw activations for `+` pole.
    pub pos_raw: Vec<f32>,
    /// `[n_rows, top_k]` unit IDs for `-` pole.
    pub neg_ids: Vec<u32>,
    /// `[n_rows, top_k]` scale-normalized scores (`-act / scale_neg`) for `-` pole.
    pub neg_scores: Vec<f32>,
    /// `[n_rows, top_k]` raw activations for `-` pole.
    pub neg_raw: Vec<f32>,
}

/// Parameters for GPU sampling (`temperature`, `top_k`, `top_p`, deterministic seed).
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    /// `<= 0.0` selects deterministic greedy argmax.
    pub temperature: f32,
    /// Keep top-k candidates (`0` = full candidate pool up to GPU block cap).
    pub top_k: usize,
    /// Nucleus probability threshold in `(0, 1]` (`1.0` disables nucleus truncation).
    pub top_p: f32,
    /// Deterministic RNG seed (mixed via murmur3 finalizer).
    pub seed: u64,
    /// Number of top-k alternatives (from the raw T=1 distribution) to return alongside the draw.
    pub return_top_k: usize,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 64,
            top_p: 1.0,
            seed: 0,
            return_top_k: 8,
        }
    }
}

/// Output of one GPU sampling step.
#[derive(Debug, Clone)]
pub struct SampleResult {
    pub token_id: u32,
    /// Log-probability of `token_id` under the sampler distribution (after temperature).
    pub logprob: f32,
    /// Exact full-vocabulary Shannon entropy (nats) under the temperature-scaled distribution.
    pub entropy: f32,
    /// Top-k alternative token IDs (ordered by probability descending, id ascending).
    pub top_ids: Vec<u32>,
    /// Exact probabilities of `top_ids` under the temperature-scaled distribution.
    pub top_probs: Vec<f32>,
}

/// Compact per-shard GPU reduction outputs pulled back to host for merging.
struct ShardReduction {
    stats: Vec<f32>,
    top_vals: Vec<f32>,
    top_ids: Vec<u32>,
    probes: Vec<f32>,
    k_blk: usize,
}

/// Staged slices for a single-submit fused `forward + sample_next` readback inside `HookRunner::staging`.
pub(crate) struct PendingSampleSlices {
    pub vocab: usize,
    pub n_blocks: usize,
    pub k_blk: usize,
    pub sl_stats: StagingSlice,
    pub sl_vals: StagingSlice,
    pub sl_ids: StagingSlice,
    pub params: SampleParams,
}

impl PendingSampleSlices {
    pub(crate) fn finalize(self, chunks: &[&[u8]]) -> SampleResult {
        let stats =
            bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, self.sl_stats));
        let top_vals =
            bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, self.sl_vals));
        let top_ids =
            bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, self.sl_ids));
        finalize_sample_from_blocks(
            self.vocab,
            self.n_blocks,
            self.k_blk,
            stats,
            top_vals,
            top_ids,
            self.params,
        )
    }
}

/// One matrix/tensor readback job packed into `Ops::gather_matrix_batch_async` (1 submit, 1 map).
pub(crate) enum GatherJob<'a> {
    Rows(&'a Matrix, &'a [u32]),
    Cols(&'a Matrix, &'a [u32]),
    Tensor(&'a Tensor),
}

/// Summary stats + top-k candidates merged across all GPU blocks & vocab shards for `n_rows`.
struct MergedVocabReduction {
    lse: Vec<f32>,
    entropy: Vec<f32>,
    top_ids: Vec<u32>,
    top_vals: Vec<f32>,
    probe_vals: Vec<f32>,
}

/// Finalize a `SampleResult` on host from GPU blockwise `(max, sum_exp, sum_x_exp)` + top-k
/// reduction outputs (`VOCAB_BLOCK_STATS_TOPK_WGSL`) for a single logits row (`n_rows == 1`).
/// Shared identically by the standard interpretability path and the fast decode/prefill path.
pub(crate) fn finalize_sample_from_blocks(
    vocab: usize,
    n_blocks: usize,
    k_blk: usize,
    stats: &[f32],
    top_vals: &[f32],
    top_ids: &[u32],
    params: SampleParams,
) -> SampleResult {
    let greedy = params.temperature <= 0.0;
    let pool_k = if greedy {
        params.return_top_k.max(1).min(vocab)
    } else {
        let want = if params.top_k == 0 { 256 } else { params.top_k };
        want.max(params.return_top_k).clamp(1, vocab)
    };
    let reduced = ShardReduction {
        stats: stats[..n_blocks * 4].to_vec(),
        top_vals: top_vals[..n_blocks * k_blk].to_vec(),
        top_ids: top_ids[..n_blocks * k_blk].to_vec(),
        probes: Vec::new(),
        k_blk,
    };
    let merged = Ops::merge_vocab_reductions(1, pool_k, 0, &[reduced]);
    finalize_sample_from_merged(&merged, params)
}

fn finalize_sample_from_merged(
    merged: &MergedVocabReduction,
    params: SampleParams,
) -> SampleResult {
    let lse = merged.lse[0];
    let entropy = merged.entropy[0];
    let greedy = params.temperature <= 0.0;

    let ret_k = params.return_top_k.min(merged.top_ids.len());
    let top_ids = merged.top_ids[..ret_k].to_vec();
    let top_probs: Vec<f32> = merged.top_vals[..ret_k]
        .iter()
        .map(|&v| (v - lse).exp())
        .collect();

    if greedy {
        let token_id = merged.top_ids[0];
        let logprob = merged.top_vals[0] - lse;
        return SampleResult {
            token_id,
            logprob,
            entropy,
            top_ids,
            top_probs,
        };
    }

    // Top-k + Top-p nucleus filtering over the sorted candidate pool
    let active_k = if params.top_k == 0 {
        merged.top_ids.len()
    } else {
        params.top_k.min(merged.top_ids.len())
    };
    let mut probs: Vec<f64> = merged.top_vals[..active_k]
        .iter()
        .map(|&v| ((v - lse) as f64).exp())
        .collect();
    let sum_all: f64 = probs.iter().sum();
    if sum_all > 0.0 {
        for p in &mut probs {
            *p /= sum_all;
        }
    }
    // Apply top-p nucleus cutoff (always keep at least 1 token)
    let mut keep = active_k;
    if params.top_p < 1.0 && params.top_p > 0.0 {
        let mut cum = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= params.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    let kept_sum: f64 = probs[..keep].iter().sum();
    let u = murmur3_f32(params.seed) as f64 * kept_sum;
    let mut acc = 0.0f64;
    let mut chosen = keep - 1;
    for (i, &p) in probs[..keep].iter().enumerate() {
        acc += p;
        if u < acc {
            chosen = i;
            break;
        }
    }
    let token_id = merged.top_ids[chosen];
    let logprob = merged.top_vals[chosen] - lse;

    SampleResult {
        token_id,
        logprob,
        entropy,
        top_ids,
        top_probs,
    }
}

/// Deterministic RNG helper shared by GPU and CPU samplers.
pub(crate) fn murmur3_f32(seed: u64) -> f32 {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    // Uniform float in [0, 1)
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

impl Ops {
    /// Add or subtract a 1D vector `bias [dim]` across all leading rows of `x [..., dim]`.
    pub fn bias_shift(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        bias: &Tensor,
        sign: f32,
    ) -> Result<Tensor> {
        let shape = x.shape();
        let dim = *shape.last().unwrap_or(&0);
        if bias.numel() != dim {
            return Err(MelatoninError::ShapeMismatch(format!(
                "bias_shift dim mismatch: x last dim {dim}, bias len {}",
                bias.numel()
            )));
        }
        let n_rows = x.numel() / dim.max(1);
        let out = self.alloc_tensor("bias-shift", shape.to_vec(), DType::F32);
        let (wx, wy) = dispatch_2d(x.numel(), 256);
        if wx == 0 {
            return Ok(out);
        }
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "bias-shift",
            BIAS_SHIFT_WGSL,
            "main",
            &entries,
        );
        let u = BiasShiftUniforms {
            n_rows: n_rows as u32,
            dim: dim as u32,
            sign,
            _pad0: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bias-shift"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bias.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(encoder, uniforms, "bias-shift", &cached, bg, uo, wx, wy);
        Ok(out)
    }

    #[inline]
    fn vocab_block_stats_pipeline(&self) -> std::sync::Arc<crate::kernel::CachedPipeline> {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        if self.ctx.can_use_subgroup_32_exact() {
            self.kernels.get_or_compile_with_layout(
                "vocab-block-stats-topk-sg32",
                vocab_block_stats_topk_sg32_wgsl(),
                "main",
                &entries,
            )
        } else {
            self.kernels.get_or_compile_with_layout(
                "vocab-block-stats-topk",
                VOCAB_BLOCK_STATS_TOPK_WGSL,
                "main",
                &entries,
            )
        }
    }

    /// Encode blockwise `(max, sum_exp, sum_x_exp)` + top-k + optional probe gathers on one
    /// `[n_rows, cols]` score matrix into an existing `encoder` + `uniforms` (batched).
    #[allow(clippy::too_many_arguments)]
    fn encode_reduce_vocab_shard(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        scores: &Tensor,
        n_rows: usize,
        cols: usize,
        col_offset: usize,
        k_block: usize,
        inv_temp: f32,
        probe_buf: Option<&Tensor>,
        n_probes: usize,
    ) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>, usize)> {
        let block_cols = 2048usize;
        let n_blocks = cols.div_ceil(block_cols).max(1);
        let k_clamped = k_block.clamp(1, 256).min(cols);

        let block_stats = self.alloc_tensor("vb-stats", vec![n_rows * n_blocks * 4], DType::F32);
        let top_vals =
            self.alloc_tensor("vb-tvals", vec![n_rows * n_blocks * k_clamped], DType::F32);
        let top_ids = self.alloc_tensor("vb-tids", vec![n_rows * n_blocks * k_clamped], DType::U32);
        let probe_out = if n_probes > 0 {
            Some(Tensor::from_f32_slice(
                &self.ctx,
                "vb-probes",
                vec![n_rows * n_probes],
                &vec![f32::NEG_INFINITY; n_rows * n_probes],
            )?)
        } else {
            None
        };

        {
            let cached = self.vocab_block_stats_pipeline();
            let (wx, wy, grid_x) = dispatch_rows(n_rows * n_blocks);
            let u = VocabBlockUniforms {
                n_rows: n_rows as u32,
                cols: cols as u32,
                k: k_clamped as u32,
                n_blocks: n_blocks as u32,
                block_cols: block_cols as u32,
                col_offset: col_offset as u32,
                inv_temp,
                grid_x,
                blk_offset: 0,
                total_blocks: n_blocks as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vocab-block-stats-topk"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: scores.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: block_stats.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: top_vals.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: top_ids.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                encoder,
                uniforms,
                "vocab-block-stats-topk",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }

        if let (Some(pbuf), Some(pout)) = (probe_buf, &probe_out) {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            let cached = self.kernels.get_or_compile_with_layout(
                "vocab-gather-cols",
                VOCAB_GATHER_COLS_WGSL,
                "main",
                &entries,
            );
            let (wx, wy) = dispatch_2d(n_rows * n_probes, 256);
            let u = VocabGatherUniforms {
                n_rows: n_rows as u32,
                cols: cols as u32,
                n_probes: n_probes as u32,
                col_offset: col_offset as u32,
                inv_temp,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vocab-gather-cols"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: scores.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: pbuf.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: pout.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                encoder,
                uniforms,
                "vocab-gather-cols",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }

        Ok((block_stats, top_vals, top_ids, probe_out, k_clamped))
    }

    /// Run GPU blockwise `(max, sum_exp, sum_x_exp)` + top-k + optional probe gathers on one
    /// `[n_rows, cols]` score matrix starting at global column `col_offset`.
    #[allow(clippy::too_many_arguments)]
    async fn reduce_vocab_shard_async(
        &self,
        scores: &Tensor,
        n_rows: usize,
        cols: usize,
        col_offset: usize,
        k_block: usize,
        inv_temp: f32,
        probe_buf: Option<&Tensor>,
        n_probes: usize,
    ) -> Result<ShardReduction> {
        let mut uniforms = self.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vocab-shard-reduce"),
            });
        let (block_stats, top_vals, top_ids, probe_out, k_clamped) = self
            .encode_reduce_vocab_shard(
                &mut enc,
                &mut uniforms,
                scores,
                n_rows,
                cols,
                col_offset,
                k_block,
                inv_temp,
                probe_buf,
                n_probes,
            )?;
        uniforms.finish_pass_batching(&mut enc);

        // Pack all compact reduction outputs into a single pooled StagingArena (1 map_async).
        let total_hint = block_stats.byte_size()
            + top_vals.byte_size()
            + top_ids.byte_size()
            + probe_out.as_ref().map_or(0, Tensor::byte_size);
        let mut arena = self.new_staging_arena(total_hint);
        let sl_stats = arena.stage_copy(&mut enc, block_stats.buffer(), 0, block_stats.byte_size());
        let sl_vals = arena.stage_copy(&mut enc, top_vals.buffer(), 0, top_vals.byte_size());
        let sl_ids = arena.stage_copy(&mut enc, top_ids.buffer(), 0, top_ids.byte_size());
        let sl_probes = probe_out
            .as_ref()
            .map(|pout| arena.stage_copy(&mut enc, pout.buffer(), 0, pout.byte_size()));

        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let (stats_vec, vals_vec, ids_vec, probes_vec) = arena
            .map_and_read_async(|chunks| {
                let stats_vec =
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_stats))
                        .to_vec();
                let vals_vec =
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_vals))
                        .to_vec();
                let ids_vec =
                    bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl_ids))
                        .to_vec();
                let probes_vec = match sl_probes {
                    Some(sl) => {
                        bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl))
                            .to_vec()
                    }
                    None => Vec::new(),
                };
                (stats_vec, vals_vec, ids_vec, probes_vec)
            })
            .await?;
        if let Some(pout) = probe_out {
            pout.destroy_transient();
        }

        Ok(ShardReduction {
            stats: stats_vec,
            top_vals: vals_vec,
            top_ids: ids_vec,
            probes: probes_vec,
            k_blk: k_clamped,
        })
    }

    /// Merge blockwise stats and top-k candidates across shards for `n_rows`.
    #[allow(clippy::too_many_arguments)]
    fn merge_vocab_reductions(
        n_rows: usize,
        top_k: usize,
        n_probes: usize,
        shard_outputs: &[ShardReduction],
    ) -> MergedVocabReduction {
        let mut lse = vec![0.0f32; n_rows];
        let mut entropy = vec![0.0f32; n_rows];
        let mut top_ids = Vec::with_capacity(n_rows * top_k);
        let mut top_vals = Vec::with_capacity(n_rows * top_k);
        let mut probe_vals = vec![f32::NEG_INFINITY; n_rows * n_probes];

        for row in 0..n_rows {
            // 1. Exact global max across all blocks & shards
            let mut g_max = f64::NEG_INFINITY;
            for sh in shard_outputs {
                let n_blocks = (sh.stats.len() / 4) / n_rows;
                for b in 0..n_blocks {
                    let m = sh.stats[(row * n_blocks + b) * 4] as f64;
                    if m > g_max {
                        g_max = m;
                    }
                }
            }

            // 2. Exact global sum_exp and sum_x_exp -> logsumexp & Shannon entropy
            let mut sum_e = 0.0f64;
            let mut sum_xe = 0.0f64;
            let mut candidates: Vec<(f32, u32)> = Vec::new();
            for sh in shard_outputs {
                let n_blocks = (sh.stats.len() / 4) / n_rows;
                for b in 0..n_blocks {
                    let base = (row * n_blocks + b) * 4;
                    let bm = sh.stats[base] as f64;
                    let se = sh.stats[base + 1] as f64;
                    let sxe = sh.stats[base + 2] as f64;
                    if bm.is_finite() && se > 0.0 {
                        let scale = (bm - g_max).exp();
                        sum_e += se * scale;
                        sum_xe += sxe * scale;
                    }
                    let tbase = (row * n_blocks + b) * sh.k_blk;
                    for r in 0..sh.k_blk {
                        let id = sh.top_ids[tbase + r];
                        if id != u32::MAX {
                            candidates.push((sh.top_vals[tbase + r], id));
                        }
                    }
                }
                for p in 0..n_probes {
                    let pv = sh.probes[row * n_probes + p];
                    if pv > probe_vals[row * n_probes + p] {
                        probe_vals[row * n_probes + p] = pv;
                    }
                }
            }

            let row_lse = if sum_e > 0.0 { g_max + sum_e.ln() } else { 0.0 };
            let row_ent = if sum_e > 0.0 {
                (row_lse - sum_xe / sum_e).max(0.0)
            } else {
                0.0
            };
            lse[row] = row_lse as f32;
            entropy[row] = row_ent as f32;

            // Exact sort: value descending, token id ascending on ties
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for i in 0..top_k {
                if let Some(&(v, id)) = candidates.get(i) {
                    top_vals.push(v);
                    top_ids.push(id);
                } else {
                    top_vals.push(f32::NEG_INFINITY);
                    top_ids.push(0);
                }
            }
        }

        MergedVocabReduction {
            lse,
            entropy,
            top_ids,
            top_vals,
            probe_vals,
        }
    }

    /// Sharded GPU lens read: applies `lm_head` shard-by-shard (+ optional softcap), reduces
    /// `logsumexp` + top-k + `probe_token_ids` on GPU in ONE `CommandEncoder`, ONE `ComputePass`,
    /// ONE `queue.submit()`, and ONE pooled `StagingArena` `map_async()`.
    #[allow(clippy::too_many_arguments)]
    pub async fn vocab_lens_read_async(
        &self,
        normed_vectors: &Tensor,
        lm_head: &Matrix,
        final_softcap: Option<f32>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        let mut uniforms = self.new_uniform_arena();
        uniforms.enable_pass_batching();
        let encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vocab-lens-read"),
            });
        self.finish_vocab_lens_read_async(
            encoder,
            uniforms,
            normed_vectors,
            lm_head,
            final_softcap,
            top_k,
            probe_token_ids,
        )
        .await
    }

    /// Encode all `lm_head` shards + reduction into an existing `encoder` + `uniforms`, submit
    /// ONCE, and read back ONCE via a single pooled `StagingArena`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn finish_vocab_lens_read_async(
        &self,
        mut encoder: wgpu::CommandEncoder,
        mut uniforms: crate::device::PooledUniformArena,
        normed_vectors: &Tensor,
        lm_head: &Matrix,
        final_softcap: Option<f32>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<LensReadResult> {
        let shape = normed_vectors.shape();
        if shape.len() != 2 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "vocab_lens_read expects 2D [N, d_model], got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let k_req = top_k.clamp(1, lm_head.rows);
        let k_per_blk = k_req.min(256);

        let probe_buf = if !probe_token_ids.is_empty() {
            Some(Tensor::from_u32_slice(
                &self.ctx,
                "lens-probes",
                vec![probe_token_ids.len()],
                probe_token_ids,
            )?)
        } else {
            None
        };

        uniforms.enable_pass_batching();
        let mut staged_tensors: Vec<(Tensor, Tensor, Tensor, Option<Tensor>, usize)> =
            Vec::with_capacity(lm_head.chunks.len());
        let mut total_hint = 0u64;
        for chunk in &lm_head.chunks {
            let shard_mat = Matrix {
                rows: chunk.rows,
                cols: chunk.cols,
                dtype: lm_head.dtype,
                chunks: vec![crate::tensor::MatrixChunk {
                    buffer: std::sync::Arc::clone(&chunk.buffer),
                    scales: chunk.scales.clone(),
                    row_start: 0,
                    rows: chunk.rows,
                    cols: chunk.cols,
                }],
            };
            let mut shard_logits = self.linear(
                &mut encoder,
                &mut uniforms,
                normed_vectors,
                &shard_mat,
                None,
            )?;
            if let Some(cap) = final_softcap {
                shard_logits = self.softcap(&mut encoder, &mut uniforms, &shard_logits, cap)?;
            }
            let (st, tv, ti, po, kb) = self.encode_reduce_vocab_shard(
                &mut encoder,
                &mut uniforms,
                &shard_logits,
                n_rows,
                chunk.rows,
                chunk.row_start,
                k_per_blk,
                1.0,
                probe_buf.as_ref(),
                probe_token_ids.len(),
            )?;
            total_hint += st.byte_size()
                + tv.byte_size()
                + ti.byte_size()
                + po.as_ref().map_or(0, Tensor::byte_size);
            staged_tensors.push((st, tv, ti, po, kb));
        }

        uniforms.finish_pass_batching(&mut encoder);
        let mut arena = self.new_staging_arena(total_hint);
        let mut slices = Vec::with_capacity(staged_tensors.len());
        for (st, tv, ti, po, kb) in &staged_tensors {
            let sl_st = arena.stage_copy(&mut encoder, st.buffer(), 0, st.byte_size());
            let sl_tv = arena.stage_copy(&mut encoder, tv.buffer(), 0, tv.byte_size());
            let sl_ti = arena.stage_copy(&mut encoder, ti.buffer(), 0, ti.byte_size());
            let sl_po = po
                .as_ref()
                .map(|p| arena.stage_copy(&mut encoder, p.buffer(), 0, p.byte_size()));
            slices.push((sl_st, sl_tv, sl_ti, sl_po, *kb));
        }

        uniforms.upload();
        self.ctx.queue.submit([encoder.finish()]);

        let shard_outputs: Vec<ShardReduction> = arena
            .map_and_read_async(|chunks| {
                slices
                    .into_iter()
                    .map(|(sl_st, sl_tv, sl_ti, sl_po, kb)| ShardReduction {
                        stats: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                            chunks, sl_st,
                        ))
                        .to_vec(),
                        top_vals: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                            chunks, sl_tv,
                        ))
                        .to_vec(),
                        top_ids: bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(
                            chunks, sl_ti,
                        ))
                        .to_vec(),
                        probes: match sl_po {
                            Some(sl) => bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                                chunks, sl,
                            ))
                            .to_vec(),
                            None => Vec::new(),
                        },
                        k_blk: kb,
                    })
                    .collect()
            })
            .await?;
        for (_, _, _, po, _) in staged_tensors {
            if let Some(p) = po {
                p.destroy_transient();
            }
        }
        if let Some(pb) = probe_buf {
            pb.destroy_transient();
        }

        let merged =
            Self::merge_vocab_reductions(n_rows, k_req, probe_token_ids.len(), &shard_outputs);
        let mut top_probs = Vec::with_capacity(n_rows * k_req);
        let mut probe_probs = Vec::with_capacity(n_rows * probe_token_ids.len());
        for r in 0..n_rows {
            let lse = merged.lse[r];
            for i in 0..k_req {
                top_probs.push((merged.top_vals[r * k_req + i] - lse).exp());
            }
            for p in 0..probe_token_ids.len() {
                probe_probs.push((merged.probe_vals[r * probe_token_ids.len() + p] - lse).exp());
            }
        }

        Ok(LensReadResult {
            n_rows,
            top_k: k_req,
            top_ids: merged.top_ids,
            top_probs,
            probe_probs,
            logsumexp: merged.lse,
        })
    }

    /// The buffers a read of each row's own tokens goes through: `ids [n_rows, m]`, `m` from 0
    /// (no buffers) to 9.
    fn row_ids(&self, ids: &[u32], n_rows: usize, vocab: usize) -> Result<Option<RowIds>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let m = ids.len() / n_rows.max(1);
        if n_rows == 0 || !ids.len().is_multiple_of(n_rows) || m > 9 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "row token ids ({}) must be {n_rows} rows of 1 to 9",
                ids.len()
            )));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "row token id {id} is outside the vocabulary of {vocab}"
            )));
        }
        let shape = vec![n_rows, m];
        Ok(Some(RowIds {
            n_rows,
            m,
            ids: Tensor::from_u32_slice(&self.ctx, "row-ids", shape.clone(), ids)?,
            targets: Tensor::from_f32_slice(
                &self.ctx,
                "row-id-scores",
                shape.clone(),
                &vec![f32::NEG_INFINITY; ids.len()],
            )?,
            counts: Tensor::from_u32_slice(&self.ctx, "row-id-ranks", shape, &vec![0; ids.len()])?,
        }))
    }

    fn encode_kernel(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        (label, wgsl): (&'static str, &'static str),
        (chunk, offset): (usize, u32),
        buffers: &[(&wgpu::Buffer, bool)],
        (wx, wy): (u32, u32),
    ) {
        let mut entries = vec![bgl_uniform_dynamic(0)];
        let mut bound = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniforms.binding(chunk),
        }];
        for (binding, (buffer, read_only)) in (1..).zip(buffers) {
            entries.push(bgl_storage(binding, *read_only));
            bound.push(wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
        }
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &cached.bind_group_layout,
                entries: &bound,
            });
        self.dispatch_1(encoder, uniforms, label, &cached, bg, offset, wx, wy);
    }

    /// `[rows]` of one embedding shard: what RMSNorm (its gain aside) and `embed_scale` multiply
    /// each row by.
    fn encode_embed_row_scale(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        shard: &Matrix,
        embed_scale: f32,
        eps: f32,
    ) -> Result<Tensor> {
        let weight = DotWeight::of_matrix(shard);
        let dtype = weight.kernel_dtype()?;
        let out = self.alloc_tensor("ers-out", vec![shard.rows], DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let label = "embed-row-scale";
        let cached =
            self.kernels
                .get_or_compile_with_layout(label, EMBED_ROW_SCALE_WGSL, "main", &entries);
        for &(buffer, scales, _, rows) in &weight.shards {
            let (wx, wy, grid_x) = dispatch_rows(rows);
            let (uc, uo) = uniforms.push(&EmbedRowScaleUniforms {
                rows: rows as u32,
                cols: shard.cols as u32,
                dtype,
                grid_x,
                scale: embed_scale,
                eps,
                _pad0: 0,
                _pad1: 0,
            });
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: scales
                                .unwrap_or(&self.ctx.dummy_storage)
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: out.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
        }
        Ok(out)
    }

    fn encode_row_gather(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        scores: &Tensor,
        cols: usize,
        col_offset: usize,
        rows: &RowIds,
    ) {
        let u = [rows.n_rows, cols, rows.m, col_offset].map(|x| x as u32);
        let (uc, uo) = uniforms.push(&u);
        self.encode_kernel(
            encoder,
            uniforms,
            ("row-id-gather", ROW_ID_GATHER_WGSL),
            (uc, uo),
            &[
                (scores.buffer(), true),
                (rows.ids.buffer(), true),
                (rows.targets.buffer(), false),
            ],
            dispatch_2d(rows.n_rows * rows.m, 64),
        );
    }

    fn encode_row_rank(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        scores: &Tensor,
        cols: usize,
        rows: &RowIds,
    ) {
        let n_blocks = cols.div_ceil(2048);
        let (wx, wy, grid_x) = dispatch_rows(rows.n_rows * n_blocks);
        let u = [
            rows.n_rows,
            cols,
            rows.m,
            n_blocks,
            grid_x as usize,
            0,
            0,
            0,
        ]
        .map(|x| x as u32);
        let (uc, uo) = uniforms.push(&u);
        self.encode_kernel(
            encoder,
            uniforms,
            ("row-id-rank", ROW_ID_RANK_WGSL),
            (uc, uo),
            &[
                (scores.buffer(), true),
                (rows.targets.buffer(), true),
                (rows.counts.buffer(), false),
            ],
            (wx, wy),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_footprint_mask(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        scores: &Tensor,
        dropped: &Tensor,
        n_rows: usize,
        cols: usize,
        col_offset: usize,
    ) {
        let u = [n_rows, cols, col_offset, 0].map(|x| x as u32);
        let (uc, uo) = uniforms.push(&u);
        self.encode_kernel(
            encoder,
            uniforms,
            ("footprint-mask", FOOTPRINT_MASK_WGSL),
            (uc, uo),
            &[(scores.buffer(), false), (dropped.buffer(), true)],
            dispatch_2d(n_rows * cols, 256),
        );
    }

    /// Project row `l` of `vectors [L, d]` through optional f32 `[d, d]` lens matrix `J_l`
    /// (`mapped[l] = vectors[l] @ J_l^T`, or direct copy when `J_l` is `None`), all encoded into
    /// a single `CommandEncoder`.
    pub fn lens_project_layers(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        vectors: &Tensor,
        lens_matrices: &[Option<&Matrix>],
    ) -> Result<Tensor> {
        let shape = vectors.shape();
        if shape.len() != 2 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_project_layers expects 2D [L, d], got {shape:?}"
            )));
        }
        let n_layers = shape[0];
        let d = shape[1];
        if !lens_matrices.is_empty() && lens_matrices.len() != n_layers {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_matrices len {} != n_layers {n_layers}",
                lens_matrices.len()
            )));
        }
        if lens_matrices.is_empty() || lens_matrices.iter().all(Option::is_none) {
            return Ok(vectors.clone());
        }

        let mapped = self.alloc_tensor("lens-mapped-layers", vec![n_layers, d], DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let use_sg32 = d.is_multiple_of(4) && self.ctx.can_use_subgroup_32_exact();
        let (label, wgsl, rows_per_wg) = if use_sg32 {
            ("lens-matvec-row-sg32", lens_matvec_row_sg32_wgsl(), 8usize)
        } else {
            ("lens-matvec-row", LENS_MATVEC_ROW_WGSL, 4usize)
        };
        let cached = self
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let row_bytes = (d * std::mem::size_of::<f32>()) as u64;

        for (l, mat_opt) in lens_matrices.iter().enumerate() {
            let Some(mat) = mat_opt else {
                let off = (l as u64) * row_bytes;
                if row_bytes > 0 {
                    uniforms.flush_compute_pass(encoder);
                    encoder.copy_buffer_to_buffer(
                        vectors.buffer(),
                        off,
                        mapped.buffer(),
                        off,
                        row_bytes,
                    );
                }
                continue;
            };
            if mat.rows != d || mat.cols != d {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "lens_matrices[{l}] shape [{}, {}] != [{d}, {d}]",
                    mat.rows, mat.cols
                )));
            }
            if mat.dtype != WeightDtype::F32 {
                return Err(MelatoninError::Unsupported(format!(
                    "lens_matrices[{l}] must be f32"
                )));
            }
            for chunk in &mat.chunks {
                let (wx, wy, grid_x) = dispatch_rows(chunk.rows.div_ceil(rows_per_wg));
                if wx == 0 {
                    continue;
                }
                let u = LensMatvecRowUniforms {
                    row_idx: l as u32,
                    n_chunk: chunk.rows as u32,
                    dim: d as u32,
                    col_offset: chunk.row_start as u32,
                    grid_x,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some(label),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: vectors.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: mapped.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(encoder, uniforms, label, &cached, bg, uo, wx, wy);
            }
        }
        Ok(mapped)
    }

    /// Encode the full multi-layer GPU R-lens read + optional exact full-vocabulary aggregate
    /// (`strength(v) = mean_l p_l(v)`) into `encoder`, submit once, and read back all outputs
    /// through a single pooled `StagingArena` (`1 queue.submit`, `1 map_async`).
    #[allow(clippy::too_many_arguments)]
    pub async fn finish_vocab_lens_read_layers_async(
        &self,
        mut encoder: wgpu::CommandEncoder,
        mut uniforms: crate::device::PooledUniformArena,
        normed_vectors: &Tensor,
        lm_head: &Matrix,
        final_softcap: Option<f32>,
        top_k: usize,
        probe_token_ids: &[u32],
        aggregate_top_w: Option<usize>,
        row_token_ids: &[u32],
    ) -> Result<MultiLayerLensReadResult> {
        let shape = normed_vectors.shape();
        if shape.len() != 2 || shape[0] == 0 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "vocab_lens_read_layers expects 2D [L>=1, d_model], got {shape:?}"
            )));
        }
        let n_layers = shape[0];
        let vocab_size = lm_head.rows;
        if top_k == 0 || top_k > 256 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens_read_layers top_k ({top_k}) must be in 1..=256"
            )));
        }
        let k_eff = top_k.min(vocab_size);
        let agg_w = match aggregate_top_w {
            None | Some(0) => None,
            Some(w) if w > 256 => {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "lens_read_layers aggregate_top_w ({w}) must be in 1..=256"
                )));
            }
            Some(w) => Some(w.min(vocab_size)),
        };

        let max_binding = self.ctx.limits.max_storage_buffer_binding_size;
        for (ci, chunk) in lm_head.chunks.iter().enumerate() {
            let chunk_bytes =
                (n_layers as u64) * (chunk.rows as u64) * (std::mem::size_of::<f32>() as u64);
            if chunk_bytes > max_binding {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "lens_read_layers chunk {ci} logits ({n_layers} x {} = {chunk_bytes} bytes) exceeds max_storage_buffer_binding_size ({max_binding} bytes)",
                    chunk.rows
                )));
            }
        }

        const BLOCK_COLS: usize = 2048;
        let mut chunk_blocks = Vec::with_capacity(lm_head.chunks.len());
        let mut total_blocks = 0usize;
        for chunk in &lm_head.chunks {
            let nb = chunk.rows.div_ceil(BLOCK_COLS).max(1);
            chunk_blocks.push((total_blocks, nb));
            total_blocks += nb;
        }

        let n_probes = probe_token_ids.len();
        let probe_buf = if n_probes > 0 {
            Some(Tensor::from_u32_slice(
                &self.ctx,
                "lens-layers-probes",
                vec![n_probes],
                probe_token_ids,
            )?)
        } else {
            None
        };
        let probe_out = if n_probes > 0 {
            Some(Tensor::from_f32_slice(
                &self.ctx,
                "lens-layers-probe-logits",
                vec![n_layers * n_probes],
                &vec![f32::NEG_INFINITY; n_layers * n_probes],
            )?)
        } else {
            None
        };

        let block_stats = self.alloc_tensor(
            "ll-blk-stats",
            vec![n_layers * total_blocks * 4],
            DType::F32,
        );
        let blk_top_vals = self.alloc_tensor(
            "ll-blk-tvals",
            vec![n_layers * total_blocks * k_eff],
            DType::F32,
        );
        let blk_top_ids = self.alloc_tensor(
            "ll-blk-tids",
            vec![n_layers * total_blocks * k_eff],
            DType::U32,
        );

        uniforms.enable_pass_batching();
        let stats_pipe = self.vocab_block_stats_pipeline();
        let gather_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let gather_pipe = if n_probes > 0 {
            Some(self.kernels.get_or_compile_with_layout(
                "vocab-gather-cols",
                VOCAB_GATHER_COLS_WGSL,
                "main",
                &gather_entries,
            ))
        } else {
            None
        };

        let row_ids = self.row_ids(row_token_ids, n_layers, vocab_size)?;

        // Pass 1: Batched [L, d] @ lm_head_chunk^T + softcap + block stats/topk + probe gathers.
        // Keep chunk_logits alive only for a second pass (the aggregate, the rows' ranks).
        let mut kept_chunk_logits: Vec<(Tensor, usize, usize, usize, usize)> = Vec::new();
        for (ci, chunk) in lm_head.chunks.iter().enumerate() {
            let (blk_offset, nb) = chunk_blocks[ci];
            let shard_mat = Matrix {
                rows: chunk.rows,
                cols: chunk.cols,
                dtype: lm_head.dtype,
                chunks: vec![crate::tensor::MatrixChunk {
                    buffer: std::sync::Arc::clone(&chunk.buffer),
                    scales: chunk.scales.clone(),
                    row_start: 0,
                    rows: chunk.rows,
                    cols: chunk.cols,
                }],
            };
            let mut chunk_logits = self.linear(
                &mut encoder,
                &mut uniforms,
                normed_vectors,
                &shard_mat,
                None,
            )?;
            if let Some(cap) = final_softcap {
                chunk_logits = self.softcap(&mut encoder, &mut uniforms, &chunk_logits, cap)?;
            }

            {
                let (wx, wy, grid_x) = dispatch_rows(n_layers * nb);
                let u = VocabBlockUniforms {
                    n_rows: n_layers as u32,
                    cols: chunk.rows as u32,
                    k: k_eff as u32,
                    n_blocks: nb as u32,
                    block_cols: BLOCK_COLS as u32,
                    col_offset: chunk.row_start as u32,
                    inv_temp: 1.0,
                    grid_x,
                    blk_offset: blk_offset as u32,
                    total_blocks: total_blocks as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ll-vocab-block-stats-topk"),
                        layout: &stats_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: chunk_logits.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: block_stats.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: blk_top_vals.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: blk_top_ids.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    &mut encoder,
                    &mut uniforms,
                    "ll-vocab-block-stats-topk",
                    &stats_pipe,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }

            if let (Some(pbuf), Some(pout), Some(gp)) = (&probe_buf, &probe_out, &gather_pipe) {
                let (wx, wy) = dispatch_2d(n_layers * n_probes, 256);
                let u = VocabGatherUniforms {
                    n_rows: n_layers as u32,
                    cols: chunk.rows as u32,
                    n_probes: n_probes as u32,
                    col_offset: chunk.row_start as u32,
                    inv_temp: 1.0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ll-vocab-gather-cols"),
                        layout: &gp.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: chunk_logits.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pbuf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: pout.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    &mut encoder,
                    &mut uniforms,
                    "ll-vocab-gather-cols",
                    gp,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }

            if let Some(ids) = &row_ids {
                self.encode_row_gather(
                    &mut encoder,
                    &mut uniforms,
                    &chunk_logits,
                    chunk.rows,
                    chunk.row_start,
                    ids,
                );
            }

            if agg_w.is_some() || row_ids.is_some() {
                kept_chunk_logits.push((chunk_logits, chunk.rows, chunk.row_start, blk_offset, nb));
            }
        }

        if let Some(ids) = &row_ids {
            for (chunk_logits, chunk_rows, ..) in &kept_chunk_logits {
                self.encode_row_rank(&mut encoder, &mut uniforms, chunk_logits, *chunk_rows, ids);
            }
        }

        // Pass 2: Reduce per-layer exact logsumexp on GPU (`row_lse [L]`).
        let row_lse = self.alloc_tensor("ll-row-lse", vec![n_layers], DType::F32);
        {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
            ];
            let pipe = self.kernels.get_or_compile_with_layout(
                "lens-row-lse",
                LENS_ROW_LSE_WGSL,
                "main",
                &entries,
            );
            let (wx, wy, grid_x) = dispatch_rows(n_layers);
            let u = LensRowLseUniforms {
                n_rows: n_layers as u32,
                total_blocks: total_blocks as u32,
                grid_x,
                _pad0: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lens-row-lse"),
                    layout: &pipe.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: block_stats.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: row_lse.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                &mut encoder,
                &mut uniforms,
                "lens-row-lse",
                &pipe,
                bg,
                uo,
                wx,
                wy,
            );
        }
        drop(block_stats);

        // Pass 3: Merge per-layer blockwise top-k on GPU into exact `[L, k_eff]` probs & ids.
        let final_top_probs = self.alloc_tensor("ll-top-probs", vec![n_layers * k_eff], DType::F32);
        let final_top_ids = self.alloc_tensor("ll-top-ids", vec![n_layers * k_eff], DType::U32);
        let merge_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ];
        let merge_pipe = self.kernels.get_or_compile_with_layout(
            "lens-merge-topk",
            LENS_MERGE_TOPK_WGSL,
            "main",
            &merge_entries,
        );
        {
            let (wx, wy, grid_x) = dispatch_rows(n_layers);
            let u = LensMergeTopkUniforms {
                n_rows: n_layers as u32,
                n_candidates: (total_blocks * k_eff) as u32,
                k_out: k_eff as u32,
                apply_softmax: 1,
                grid_x,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lens-merge-per-layer"),
                    layout: &merge_pipe.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: blk_top_vals.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: blk_top_ids.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: row_lse.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: final_top_probs.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: final_top_ids.buffer().as_entire_binding(),
                        },
                    ],
                });
            self.dispatch_1(
                &mut encoder,
                &mut uniforms,
                "lens-merge-per-layer",
                &merge_pipe,
                bg,
                uo,
                wx,
                wy,
            );
        }
        drop(blk_top_vals);
        drop(blk_top_ids);

        // Pass 4 (optional): Exact full-vocabulary fused aggregate `strength(v) = mean_l p_l(v)`
        // + global top-w merge + per-layer probability gather `[w, L]`.
        let agg_tensors = if let Some(w) = agg_w {
            let agg_blk_vals =
                self.alloc_tensor("ll-agg-bvals", vec![total_blocks * w], DType::F32);
            let agg_blk_ids = self.alloc_tensor("ll-agg-bids", vec![total_blocks * w], DType::U32);
            let agg_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
            ];
            let (agg_label, agg_wgsl) = if self.ctx.can_use_subgroup_32_exact() {
                ("lens-agg-block-topk-sg32", lens_agg_block_topk_sg32_wgsl())
            } else {
                ("lens-agg-block-topk", LENS_AGG_BLOCK_TOPK_WGSL)
            };
            let agg_pipe =
                self.kernels
                    .get_or_compile_with_layout(agg_label, agg_wgsl, "main", &agg_entries);

            for (chunk_logits, chunk_rows, col_offset, blk_offset, nb) in &kept_chunk_logits {
                let (wx, wy, grid_x) = dispatch_rows(*nb);
                let u = LensAggBlockUniforms {
                    n_layers: n_layers as u32,
                    cols: *chunk_rows as u32,
                    w: w as u32,
                    n_blocks: *nb as u32,
                    block_cols: BLOCK_COLS as u32,
                    col_offset: *col_offset as u32,
                    blk_offset: *blk_offset as u32,
                    inv_n_layers: 1.0 / (n_layers as f32),
                    grid_x,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("lens-agg-block-topk"),
                        layout: &agg_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: chunk_logits.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: row_lse.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: agg_blk_vals.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: agg_blk_ids.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    &mut encoder,
                    &mut uniforms,
                    agg_label,
                    &agg_pipe,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }

            let agg_strengths = self.alloc_tensor("ll-agg-strengths", vec![w], DType::F32);
            let agg_ids = self.alloc_tensor("ll-agg-ids", vec![w], DType::U32);
            {
                let u = LensMergeTopkUniforms {
                    n_rows: 1,
                    n_candidates: (total_blocks * w) as u32,
                    k_out: w as u32,
                    apply_softmax: 0,
                    grid_x: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("lens-agg-merge"),
                        layout: &merge_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: agg_blk_vals.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: agg_blk_ids.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: row_lse.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: agg_strengths.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: agg_ids.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    &mut encoder,
                    &mut uniforms,
                    "lens-agg-merge",
                    &merge_pipe,
                    bg,
                    uo,
                    1,
                    1,
                );
            }
            drop(agg_blk_vals);
            drop(agg_blk_ids);

            let agg_layer_probs =
                self.alloc_tensor("ll-agg-lprobs", vec![w * n_layers], DType::F32);
            let agg_gather_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            let agg_gather_pipe = self.kernels.get_or_compile_with_layout(
                "lens-agg-gather-probs",
                LENS_AGG_GATHER_PROBS_WGSL,
                "main",
                &agg_gather_entries,
            );
            let (wx, wy) = dispatch_2d(w * n_layers, 256);
            for (chunk_logits, chunk_rows, col_offset, _, _) in &kept_chunk_logits {
                let u = LensAggGatherUniforms {
                    n_layers: n_layers as u32,
                    cols: *chunk_rows as u32,
                    w: w as u32,
                    col_offset: *col_offset as u32,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("lens-agg-gather-probs"),
                        layout: &agg_gather_pipe.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: chunk_logits.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: row_lse.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: agg_ids.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: agg_layer_probs.buffer().as_entire_binding(),
                            },
                        ],
                    });
                self.dispatch_1(
                    &mut encoder,
                    &mut uniforms,
                    "lens-agg-gather-probs",
                    &agg_gather_pipe,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }
            drop(kept_chunk_logits);
            Some((w, agg_ids, agg_strengths, agg_layer_probs))
        } else {
            None
        };

        // Flush single ComputePass and stage every compact output into ONE pooled StagingArena.
        uniforms.finish_pass_batching(&mut encoder);
        let mut hint = row_lse.byte_size()
            + final_top_ids.byte_size()
            + final_top_probs.byte_size()
            + probe_out.as_ref().map_or(0, Tensor::byte_size)
            + row_ids
                .as_ref()
                .map_or(0, |r| r.targets.byte_size() + r.counts.byte_size());
        if let Some((_, ref a_ids, ref a_str, ref a_lp)) = agg_tensors {
            hint += a_ids.byte_size() + a_str.byte_size() + a_lp.byte_size();
        }
        let mut arena = self.new_staging_arena(hint);
        let sl_lse = arena.stage_copy(&mut encoder, row_lse.buffer(), 0, row_lse.byte_size());
        let sl_tids = arena.stage_copy(
            &mut encoder,
            final_top_ids.buffer(),
            0,
            final_top_ids.byte_size(),
        );
        let sl_tprobs = arena.stage_copy(
            &mut encoder,
            final_top_probs.buffer(),
            0,
            final_top_probs.byte_size(),
        );
        let sl_probes = probe_out
            .as_ref()
            .map(|p| arena.stage_copy(&mut encoder, p.buffer(), 0, p.byte_size()));
        let sl_rows = row_ids.as_ref().map(|r| {
            (
                arena.stage_copy(&mut encoder, r.targets.buffer(), 0, r.targets.byte_size()),
                arena.stage_copy(&mut encoder, r.counts.buffer(), 0, r.counts.byte_size()),
            )
        });
        let sl_agg = agg_tensors.as_ref().map(|(w, a_ids, a_str, a_lp)| {
            (
                *w,
                arena.stage_copy(&mut encoder, a_ids.buffer(), 0, a_ids.byte_size()),
                arena.stage_copy(&mut encoder, a_str.buffer(), 0, a_str.byte_size()),
                arena.stage_copy(&mut encoder, a_lp.buffer(), 0, a_lp.byte_size()),
            )
        });

        uniforms.upload();
        self.ctx.queue.submit([encoder.finish()]);

        arena
            .map_and_read_async(|chunks| {
                let logsumexp =
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_lse))
                        .to_vec();
                let top_ids =
                    bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl_tids))
                        .to_vec();
                let top_probs =
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_tprobs))
                        .to_vec();
                let probe_probs = match sl_probes {
                    Some(sl) => {
                        let raw =
                            bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl));
                        let mut probs = Vec::with_capacity(raw.len());
                        for l in 0..n_layers {
                            let lse = logsumexp[l];
                            for p in 0..n_probes {
                                probs.push((raw[l * n_probes + p] - lse).exp());
                            }
                        }
                        probs
                    }
                    None => Vec::new(),
                };
                let aggregate = sl_agg.map(|(w, s_ids, s_str, s_lp)| LensAggregateResult {
                    top_w: w,
                    n_layers,
                    ids: bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, s_ids))
                        .to_vec(),
                    strengths: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                        chunks, s_str,
                    ))
                    .to_vec(),
                    per_layer_probs: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                        chunks, s_lp,
                    ))
                    .to_vec(),
                });
                let (row_probs, row_ranks) = match sl_rows {
                    Some((sl_logits, sl_counts)) => {
                        let logits: &[f32] =
                            bytemuck::cast_slice(StagingArena::slice_bytes(chunks, sl_logits));
                        let m = logits.len() / n_layers;
                        (
                            logits
                                .iter()
                                .enumerate()
                                .map(|(i, v)| (v - logsumexp[i / m]).exp())
                                .collect(),
                            bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(
                                chunks, sl_counts,
                            ))
                            .to_vec(),
                        )
                    }
                    None => (Vec::new(), Vec::new()),
                };
                MultiLayerLensReadResult {
                    n_layers,
                    row_probs,
                    row_ranks,
                    top_k: k_eff,
                    top_ids,
                    top_probs,
                    probe_probs,
                    logsumexp,
                    aggregate,
                }
            })
            .await
    }

    /// Sharded GPU S-lens footprint read:
    /// `z_L(v) = (embed_scale * (u · E[v]) - u · mean_E) / sqrt(max(var_u, 1e-30))`
    /// with masked token IDs set to `-inf` and top-k reduced on GPU per vocab shard.
    ///
    /// `mask_ids` becomes one bit per vocabulary id (ids past the vocabulary are ignored), so the
    /// mask costs each score one bit test however many ids it drops. `embed_norm_eps` is the
    /// epsilon of an RMSNorm the scaled embeddings go through (its gain is the caller's, in
    /// `u_vectors`).
    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint_async(
        &self,
        u_vectors: &Tensor,
        u_dot_mean: &[f32],
        inv_denom: &[f32],
        embed_tokens: &Matrix,
        embed_scale: f32,
        embed_norm_eps: Option<f32>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
        row_token_ids: &[u32],
    ) -> Result<FootprintReadResult> {
        let shape = u_vectors.shape();
        if shape.len() != 2 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "s_lens_footprint expects 2D [N, d_model], got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let k_req = top_k.clamp(1, embed_tokens.rows);
        let k_per_blk = k_req.min(256);

        let u_dot_mean_t = Tensor::from_f32_slice(&self.ctx, "sl-udm", vec![n_rows], u_dot_mean)?;
        let inv_denom_t = Tensor::from_f32_slice(&self.ctx, "sl-invd", vec![n_rows], inv_denom)?;
        let vocab = embed_tokens.rows;
        let mut dropped = vec![0u32; vocab.div_ceil(32)];
        let mut has_mask = false;
        for &id in mask_ids {
            if (id as usize) < vocab {
                dropped[(id >> 5) as usize] |= 1u32 << (id & 31);
                has_mask = true;
            }
        }
        let mask_t = if has_mask {
            Some(Tensor::from_u32_slice(
                &self.ctx,
                "sl-mask",
                vec![dropped.len()],
                &dropped,
            )?)
        } else {
            None
        };
        let probe_buf = if !probe_token_ids.is_empty() {
            Some(Tensor::from_u32_slice(
                &self.ctx,
                "sl-probes",
                vec![probe_token_ids.len()],
                probe_token_ids,
            )?)
        } else {
            None
        };

        let row_ids = self.row_ids(row_token_ids, n_rows, vocab)?;
        let mut kept_scores = Vec::new();

        let mut uniforms = self.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("slens-all-shards"),
            });
        let aff_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
        ];
        let aff_cached = self.kernels.get_or_compile_with_layout(
            "footprint-affine",
            FOOTPRINT_AFFINE_WGSL,
            "main",
            &aff_entries,
        );
        let mask_buf = mask_t
            .as_ref()
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);

        let mut staged_tensors = Vec::with_capacity(embed_tokens.chunks.len());
        let mut total_hint = 0u64;
        for chunk in &embed_tokens.chunks {
            let shard_mat = Matrix {
                rows: chunk.rows,
                cols: chunk.cols,
                dtype: embed_tokens.dtype,
                chunks: vec![crate::tensor::MatrixChunk {
                    buffer: std::sync::Arc::clone(&chunk.buffer),
                    scales: chunk.scales.clone(),
                    row_start: 0,
                    rows: chunk.rows,
                    cols: chunk.cols,
                }],
            };
            let shard_scores = self.linear(&mut enc, &mut uniforms, u_vectors, &shard_mat, None)?;
            let row_scale = embed_norm_eps
                .map(|eps| {
                    self.encode_embed_row_scale(
                        &mut enc,
                        &mut uniforms,
                        &shard_mat,
                        embed_scale,
                        eps,
                    )
                })
                .transpose()?;

            // Apply (scale * dot - u_dot_mean) * inv_denom and mask excluded IDs in-place
            {
                let u = FootprintAffineUniforms {
                    n_rows: n_rows as u32,
                    cols: chunk.rows as u32,
                    col_offset: chunk.row_start as u32,
                    has_mask: u32::from(has_mask && row_ids.is_none()),
                    scale_e: embed_scale,
                    has_row_scale: u32::from(row_scale.is_some()),
                    _pad0: 0,
                    _pad1: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("footprint-affine"),
                        layout: &aff_cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: shard_scores.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: u_dot_mean_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: inv_denom_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: mask_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: row_scale
                                    .as_ref()
                                    .map_or(&self.ctx.dummy_storage, |t| t.buffer())
                                    .as_entire_binding(),
                            },
                        ],
                    });
                let (wx, wy) = dispatch_2d(n_rows * chunk.rows, 256);
                self.dispatch_1(
                    &mut enc,
                    &mut uniforms,
                    "footprint-affine",
                    &aff_cached,
                    bg,
                    uo,
                    wx,
                    wy,
                );
            }

            // A row's own token is read before the mask, so a dropped one still has a footprint.
            if let Some(ids) = &row_ids {
                self.encode_row_gather(
                    &mut enc,
                    &mut uniforms,
                    &shard_scores,
                    chunk.rows,
                    chunk.row_start,
                    ids,
                );
                if let Some(mask) = &mask_t {
                    self.encode_footprint_mask(
                        &mut enc,
                        &mut uniforms,
                        &shard_scores,
                        mask,
                        n_rows,
                        chunk.rows,
                        chunk.row_start,
                    );
                }
            }

            let (st, tv, ti, po, kb) = self.encode_reduce_vocab_shard(
                &mut enc,
                &mut uniforms,
                &shard_scores,
                n_rows,
                chunk.rows,
                chunk.row_start,
                k_per_blk,
                1.0,
                probe_buf.as_ref(),
                probe_token_ids.len(),
            )?;
            total_hint += st.byte_size()
                + tv.byte_size()
                + ti.byte_size()
                + po.as_ref().map_or(0, Tensor::byte_size);
            staged_tensors.push((st, tv, ti, po, kb));
            if row_ids.is_some() {
                kept_scores.push((shard_scores, chunk.rows));
            }
        }
        if let Some(ids) = &row_ids {
            for (scores, cols) in &kept_scores {
                self.encode_row_rank(&mut enc, &mut uniforms, scores, *cols, ids);
            }
            total_hint += ids.targets.byte_size() + ids.counts.byte_size();
        }

        uniforms.finish_pass_batching(&mut enc);
        let mut arena = self.new_staging_arena(total_hint);
        let mut slices = Vec::with_capacity(staged_tensors.len());
        for (st, tv, ti, po, kb) in &staged_tensors {
            let sl_st = arena.stage_copy(&mut enc, st.buffer(), 0, st.byte_size());
            let sl_tv = arena.stage_copy(&mut enc, tv.buffer(), 0, tv.byte_size());
            let sl_ti = arena.stage_copy(&mut enc, ti.buffer(), 0, ti.byte_size());
            let sl_po = po
                .as_ref()
                .map(|p| arena.stage_copy(&mut enc, p.buffer(), 0, p.byte_size()));
            slices.push((sl_st, sl_tv, sl_ti, sl_po, *kb));
        }
        let sl_rows = row_ids.as_ref().map(|ids| {
            (
                arena.stage_copy(&mut enc, ids.targets.buffer(), 0, ids.targets.byte_size()),
                arena.stage_copy(&mut enc, ids.counts.buffer(), 0, ids.counts.byte_size()),
            )
        });
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let (shard_outputs, row_scores, row_ranks) = arena
            .map_and_read_async(|chunks| {
                let shards: Vec<ShardReduction> = slices
                    .into_iter()
                    .map(|(sl_st, sl_tv, sl_ti, sl_po, kb)| ShardReduction {
                        stats: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                            chunks, sl_st,
                        ))
                        .to_vec(),
                        top_vals: bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                            chunks, sl_tv,
                        ))
                        .to_vec(),
                        top_ids: bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(
                            chunks, sl_ti,
                        ))
                        .to_vec(),
                        probes: match sl_po {
                            Some(sl) => bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                                chunks, sl,
                            ))
                            .to_vec(),
                            None => Vec::new(),
                        },
                        k_blk: kb,
                    })
                    .collect();
                let (scores, ranks) = match sl_rows {
                    Some((sl_scores, sl_counts)) => (
                        bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(
                            chunks, sl_scores,
                        ))
                        .to_vec(),
                        bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(
                            chunks, sl_counts,
                        ))
                        .to_vec(),
                    ),
                    None => (Vec::new(), Vec::new()),
                };
                (shards, scores, ranks)
            })
            .await?;
        for (_, _, _, po, _) in staged_tensors {
            if let Some(p) = po {
                p.destroy_transient();
            }
        }
        u_dot_mean_t.destroy_transient();
        inv_denom_t.destroy_transient();
        if let Some(mt) = mask_t {
            mt.destroy_transient();
        }
        if let Some(pb) = probe_buf {
            pb.destroy_transient();
        }

        let merged =
            Self::merge_vocab_reductions(n_rows, k_req, probe_token_ids.len(), &shard_outputs);
        Ok(FootprintReadResult {
            row_scores,
            row_ranks,
            n_rows,
            top_k: k_req,
            top_ids: merged.top_ids,
            top_scores: merged.top_vals,
            probe_scores: merged.probe_vals,
        })
    }

    /// Encode site activations `[..., d_model]` into dense SAE feature activations `[..., F]`.
    pub fn sae_encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        sae: &SaeWeights,
    ) -> Result<Tensor> {
        let shifted = if sae.subtract_b_dec
            && let Some(b_dec) = &sae.b_dec
        {
            self.bias_shift(encoder, uniforms, x, b_dec, -1.0)?
        } else {
            x.clone()
        };
        let acts = self.linear(encoder, uniforms, &shifted, &sae.w_enc, Some(&sae.b_enc))?;
        let n_features = sae.n_features();
        let n_rows = acts.numel() / n_features.max(1);

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
        ];
        let cached =
            self.kernels
                .get_or_compile_with_layout("sae-act", SAE_ACT_WGSL, "main", &entries);
        let u = SaeActUniforms {
            n_rows: n_rows as u32,
            n_features: n_features as u32,
            mode: u32::from(sae.threshold.is_some()),
            has_max_act: u32::from(sae.max_act.is_some()),
        };
        let (uc, uo) = uniforms.push(&u);
        let thresh_buf = sae
            .threshold
            .as_ref()
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let max_buf = sae
            .max_act
            .as_ref()
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sae-act"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: acts.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: thresh_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: max_buf.as_entire_binding(),
                    },
                ],
            });
        let (wx, wy) = dispatch_2d(acts.numel(), 256);
        if wx > 0 {
            let mut pass = self.begin_pass(encoder, "sae-act");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        Ok(acts)
    }

    /// Encode activations into top-k SAE features directly on GPU (returns only `[N, top_k]`).
    pub async fn sae_encode_topk_async(
        &self,
        x: &Tensor,
        sae: &SaeWeights,
        top_k: usize,
    ) -> Result<SaeTopKResult> {
        let mut uniforms = self.new_uniform_arena();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sae-encode-topk"),
            });
        let acts = self.sae_encode(&mut enc, &mut uniforms, x, sae)?;
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let n_features = sae.n_features();
        let n_rows = acts.numel() / n_features.max(1);
        let k_req = top_k.clamp(1, n_features);
        let reduced = self
            .reduce_vocab_shard_async(&acts, n_rows, n_features, 0, k_req.min(256), 1.0, None, 0)
            .await?;
        let merged = Self::merge_vocab_reductions(n_rows, k_req, 0, &[reduced]);
        Ok(SaeTopKResult {
            n_rows,
            top_k: k_req,
            ids: merged.top_ids,
            acts: merged.top_vals,
        })
    }

    /// Decode SAE feature activations `[..., F]` back to `[..., d_model]`.
    /// Returns `MelatoninError::Unsupported` if `sae` was created without decoder weights (`w_dec = None`).
    pub fn sae_decode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        acts: &Tensor,
        sae: &SaeWeights,
    ) -> Result<Tensor> {
        let w_dec = sae.w_dec.as_ref().ok_or_else(|| {
            MelatoninError::Unsupported(
                "cannot decode with an encoder-only SAE (created without w_dec)".to_owned(),
            )
        })?;
        self.linear(encoder, uniforms, acts, w_dec, sae.b_dec.as_ref())
    }

    /// Per-position unit activity reducer (neuron-lens `act_top` per `+` and `-` pole).
    pub async fn top_units_async(
        &self,
        acts: &Tensor,
        scale_pos: &[f32],
        scale_neg: Option<&[f32]>,
        top_k: usize,
    ) -> Result<TopUnitsResult> {
        let shape = acts.shape();
        if shape.is_empty() {
            return Err(MelatoninError::ShapeMismatch(
                "top_units expects rank >= 1".into(),
            ));
        }
        let n_units = *shape.last().unwrap();
        let n_rows = acts.numel() / n_units.max(1);
        if scale_pos.len() != n_units {
            return Err(MelatoninError::ShapeMismatch(format!(
                "scale_pos len {} != n_units {n_units}",
                scale_pos.len()
            )));
        }
        if let Some(sn) = scale_neg
            && sn.len() != n_units
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "scale_neg len {} != n_units {n_units}",
                sn.len()
            )));
        }
        let k = top_k.clamp(1, 64.min(n_units));

        let sp_t = Tensor::from_f32_slice(&self.ctx, "tu-sp", vec![n_units], scale_pos)?;
        let sn_t = match scale_neg {
            Some(sn) => Some(Tensor::from_f32_slice(
                &self.ctx,
                "tu-sn",
                vec![n_units],
                sn,
            )?),
            None => None,
        };
        let out_ids = self.alloc_tensor("tu-ids", vec![n_rows * 2 * k], DType::U32);
        let out_scores = self.alloc_tensor("tu-scores", vec![n_rows * 2 * k], DType::F32);
        let out_raw = self.alloc_tensor("tu-raw", vec![n_rows * 2 * k], DType::F32);

        let mut uniforms = self.new_uniform_arena();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("top-units"),
            });

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
            bgl_storage(6, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "top-units-pole",
            TOP_UNITS_POLE_WGSL,
            "main",
            &entries,
        );
        let (wx, wy, grid_x) = dispatch_rows(n_rows);
        let u = TopUnitsUniforms {
            n_rows: n_rows as u32,
            n_units: n_units as u32,
            k: k as u32,
            has_neg_scale: u32::from(sn_t.is_some()),
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let sn_buf = sn_t
            .as_ref()
            .map(|t| t.buffer())
            .unwrap_or(&self.ctx.dummy_storage);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("top-units-pole"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: acts.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sp_t.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: sn_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_ids.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_scores.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_raw.buffer().as_entire_binding(),
                    },
                ],
            });
        if wx > 0 {
            let mut pass = self.begin_pass(&mut enc, "top-units-pole");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        let total_hint = out_ids.byte_size() + out_scores.byte_size() + out_raw.byte_size();
        let mut arena = self.new_staging_arena(total_hint);
        let sl_ids = arena.stage_copy(&mut enc, out_ids.buffer(), 0, out_ids.byte_size());
        let sl_scores = arena.stage_copy(&mut enc, out_scores.buffer(), 0, out_scores.byte_size());
        let sl_raw = arena.stage_copy(&mut enc, out_raw.buffer(), 0, out_raw.byte_size());

        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let (all_ids, all_scores, all_raw) = arena
            .map_and_read_async(|chunks| {
                (
                    bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl_ids))
                        .to_vec(),
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_scores))
                        .to_vec(),
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_raw))
                        .to_vec(),
                )
            })
            .await?;
        sp_t.destroy_transient();
        if let Some(s) = sn_t {
            s.destroy_transient();
        }

        let mut pos_ids = Vec::with_capacity(n_rows * k);
        let mut pos_scores = Vec::with_capacity(n_rows * k);
        let mut pos_raw = Vec::with_capacity(n_rows * k);
        let mut neg_ids = Vec::with_capacity(n_rows * k);
        let mut neg_scores = Vec::with_capacity(n_rows * k);
        let mut neg_raw = Vec::with_capacity(n_rows * k);
        for r in 0..n_rows {
            let pb = (r * 2) * k;
            let nb = (r * 2 + 1) * k;
            pos_ids.extend_from_slice(&all_ids[pb..pb + k]);
            pos_scores.extend_from_slice(&all_scores[pb..pb + k]);
            pos_raw.extend_from_slice(&all_raw[pb..pb + k]);
            neg_ids.extend_from_slice(&all_ids[nb..nb + k]);
            neg_scores.extend_from_slice(&all_scores[nb..nb + k]);
            neg_raw.extend_from_slice(&all_raw[nb..nb + k]);
        }

        Ok(TopUnitsResult {
            n_rows,
            top_k: k,
            pos_ids,
            pos_scores,
            pos_raw,
            neg_ids,
            neg_scores,
            neg_raw,
        })
    }

    /// Encode a row gather into an existing `encoder` + `uniforms` (batched), pushing transient
    /// index buffers into `transients`.
    fn encode_gather_matrix_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        matrix: &Matrix,
        row_ids: &[u32],
        transients: &mut Vec<Tensor>,
    ) -> Result<Tensor> {
        for &r in row_ids {
            if (r as usize) >= matrix.rows {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "row index {r} out of range for matrix with {} rows",
                    matrix.rows
                )));
            }
        }
        let ids_t = Tensor::from_u32_slice(&self.ctx, "mgr-ids", vec![row_ids.len()], row_ids)?;
        let out = self.alloc_tensor("mgr-out", vec![row_ids.len(), matrix.cols], DType::F32);
        let is_q4 = matrix.dtype == WeightDtype::Q4F32;
        let cached = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-rows-q4f32",
                MATRIX_GATHER_ROWS_Q4F32_WGSL,
                "main",
                &entries,
            )
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-rows",
                MATRIX_GATHER_ROWS_WGSL,
                "main",
                &entries,
            )
        };
        let (wx, wy) = dispatch_2d(row_ids.len() * matrix.cols, 256);
        let is_f16 = u32::from(matrix.dtype == WeightDtype::F16);

        for chunk in &matrix.chunks {
            let u = MatrixGatherRowsUniforms {
                n_ids: row_ids.len() as u32,
                cols: matrix.cols as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
                is_f16,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 matrix chunk missing scales buffer".into())
                })?;
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("matrix-gather-rows-q4f32"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: scale_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: out.buffer().as_entire_binding(),
                            },
                        ],
                    })
            } else {
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("matrix-gather-rows"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out.buffer().as_entire_binding(),
                            },
                        ],
                    })
            };
            self.dispatch_1(
                encoder,
                uniforms,
                "matrix-gather-rows",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }
        transients.push(ids_t);
        Ok(out)
    }

    /// Encode a column gather into an existing `encoder` + `uniforms` (batched), pushing transient
    /// index buffers into `transients`.
    fn encode_gather_matrix_cols(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        matrix: &Matrix,
        col_ids: &[u32],
        transients: &mut Vec<Tensor>,
    ) -> Result<Tensor> {
        for &c in col_ids {
            if (c as usize) >= matrix.cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "col index {c} out of range for matrix with {} cols",
                    matrix.cols
                )));
            }
        }
        let ids_t = Tensor::from_u32_slice(&self.ctx, "mgc-ids", vec![col_ids.len()], col_ids)?;
        let out = self.alloc_tensor("mgc-out", vec![col_ids.len(), matrix.rows], DType::F32);
        let is_q4 = matrix.dtype == WeightDtype::Q4F32;
        let cached = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-cols-q4f32",
                MATRIX_GATHER_COLS_Q4F32_WGSL,
                "main",
                &entries,
            )
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-cols",
                MATRIX_GATHER_COLS_WGSL,
                "main",
                &entries,
            )
        };
        let is_f16 = u32::from(matrix.dtype == WeightDtype::F16);

        for chunk in &matrix.chunks {
            let (wx, wy) = dispatch_2d(col_ids.len() * chunk.rows, 256);
            let u = MatrixGatherColsUniforms {
                n_ids: col_ids.len() as u32,
                cols: matrix.cols as u32,
                total_rows: matrix.rows as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
                is_f16,
                _pad0: 0,
                _pad1: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 matrix chunk missing scales buffer".into())
                })?;
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("matrix-gather-cols-q4f32"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: scale_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: out.buffer().as_entire_binding(),
                            },
                        ],
                    })
            } else {
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("matrix-gather-cols"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out.buffer().as_entire_binding(),
                            },
                        ],
                    })
            };
            self.dispatch_1(
                encoder,
                uniforms,
                "matrix-gather-cols",
                &cached,
                bg,
                uo,
                wx,
                wy,
            );
        }
        transients.push(ids_t);
        Ok(out)
    }

    /// Execute a batch of row/column matrix gathers and/or tensor readbacks in ONE `ComputePass`,
    /// ONE `queue.submit()`, and ONE pooled `StagingArena` `map_async()`.
    pub(crate) async fn gather_matrix_batch_async(
        &self,
        jobs: &[GatherJob<'_>],
    ) -> Result<Vec<Vec<f32>>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let mut uniforms = self.new_uniform_arena();
        uniforms.enable_pass_batching();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matrix-gather-batch"),
            });
        let mut transients: Vec<Tensor> = Vec::new();
        let mut outputs: Vec<Option<Tensor>> = Vec::with_capacity(jobs.len());
        let mut total_hint = 0u64;

        for job in jobs {
            let out_opt = match *job {
                GatherJob::Rows(mat, ids) => {
                    if ids.is_empty() {
                        None
                    } else {
                        let t = self.encode_gather_matrix_rows(
                            &mut enc,
                            &mut uniforms,
                            mat,
                            ids,
                            &mut transients,
                        )?;
                        total_hint += t.byte_size();
                        Some(t)
                    }
                }
                GatherJob::Cols(mat, ids) => {
                    if ids.is_empty() {
                        None
                    } else {
                        let t = self.encode_gather_matrix_cols(
                            &mut enc,
                            &mut uniforms,
                            mat,
                            ids,
                            &mut transients,
                        )?;
                        total_hint += t.byte_size();
                        Some(t)
                    }
                }
                GatherJob::Tensor(t) => {
                    if t.numel() == 0 {
                        None
                    } else {
                        total_hint += t.byte_size();
                        Some(t.clone())
                    }
                }
            };
            outputs.push(out_opt);
        }

        uniforms.finish_pass_batching(&mut enc);
        let mut arena = self.new_staging_arena(total_hint);
        let mut slices = Vec::with_capacity(outputs.len());
        for out_opt in &outputs {
            slices.push(
                out_opt
                    .as_ref()
                    .map(|t| arena.stage_copy(&mut enc, t.buffer(), 0, t.byte_size())),
            );
        }
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let res = arena
            .map_and_read_async(|chunks| {
                slices
                    .into_iter()
                    .map(|sl_opt| match sl_opt {
                        Some(sl) if sl.byte_len > 0 => {
                            bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl))
                                .to_vec()
                        }
                        _ => Vec::new(),
                    })
                    .collect()
            })
            .await;
        for t in transients {
            t.destroy_transient();
        }
        res
    }

    /// Gather rows `row_ids` from a resident (f32 or packed-f16, possibly row-sharded) GPU `Matrix`
    /// into `[row_ids.len(), cols]` f32 (exact dequantized values).
    pub async fn gather_matrix_rows_async(
        &self,
        matrix: &Matrix,
        row_ids: &[u32],
    ) -> Result<Vec<f32>> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut batch = self
            .gather_matrix_batch_async(&[GatherJob::Rows(matrix, row_ids)])
            .await?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Gather columns `col_ids` from a resident GPU `Matrix` `[rows, cols]` into
    /// `[col_ids.len(), rows]` f32 (each column becomes a row of length `rows`).
    pub async fn gather_matrix_cols_async(
        &self,
        matrix: &Matrix,
        col_ids: &[u32],
    ) -> Result<Vec<f32>> {
        if col_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut batch = self
            .gather_matrix_batch_async(&[GatherJob::Cols(matrix, col_ids)])
            .await?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Compute every head's write Gram matrix `[n_heads, head_dim, head_dim]` directly on GPU from
    /// `o_proj [d_model, n_heads * head_dim]` without reading any weights back to CPU.
    ///
    /// Optionally subtracts each write column's mean (`centred`, for LayerNorm models) and scales
    /// by `gamma[d_model]` (for sandwich-norm models such as Gemma 3).
    pub async fn head_write_grams_async(
        &self,
        o_proj: &Matrix,
        n_heads: usize,
        head_dim: usize,
        gamma: Option<&[f32]>,
        centred: bool,
    ) -> Result<Vec<f32>> {
        let width = n_heads * head_dim;
        let d = o_proj.rows;
        if width == 0 || d == 0 {
            return Ok(Vec::new());
        }
        if width > o_proj.cols {
            return Err(MelatoninError::ShapeMismatch(format!(
                "head_write_grams width {width} exceeds o_proj cols {}",
                o_proj.cols
            )));
        }
        if let Some(g) = gamma
            && g.len() != d
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "head_write_grams gamma len {} != d_model {d}",
                g.len()
            )));
        }
        let col_ids: Vec<u32> = (0..width as u32).collect();
        let ids_t = Tensor::from_u32_slice(&self.ctx, "hwg-ids", vec![width], &col_ids)?;
        let gamma_t = match gamma {
            Some(g) => Some(Tensor::from_f32_slice(&self.ctx, "hwg-gamma", vec![d], g)?),
            None => None,
        };
        let o_buf = self.alloc_tensor("hwg-o", vec![width, d], DType::F32);
        let gram_out = self.alloc_tensor("hwg-out", vec![n_heads, head_dim, head_dim], DType::F32);

        let mut uniforms = self.new_uniform_arena();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("head-write-grams"),
            });

        // Pass 1: gather columns of o_proj into o_buf [width, d] on GPU.
        let is_q4 = o_proj.dtype == WeightDtype::Q4F32;
        let gather_cached = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-cols-q4f32",
                MATRIX_GATHER_COLS_Q4F32_WGSL,
                "main",
                &entries,
            )
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            self.kernels.get_or_compile_with_layout(
                "matrix-gather-cols",
                MATRIX_GATHER_COLS_WGSL,
                "main",
                &entries,
            )
        };
        let is_f16 = u32::from(o_proj.dtype == WeightDtype::F16);
        for chunk in &o_proj.chunks {
            let (wx, wy) = dispatch_2d(width * chunk.rows, 256);
            let u = MatrixGatherColsUniforms {
                n_ids: width as u32,
                cols: o_proj.cols as u32,
                total_rows: d as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
                is_f16,
                _pad0: 0,
                _pad1: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 matrix chunk missing scales buffer".into())
                })?;
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hwg-gather-q4"),
                        layout: &gather_cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: scale_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: o_buf.buffer().as_entire_binding(),
                            },
                        ],
                    })
            } else {
                self.ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hwg-gather"),
                        layout: &gather_cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: chunk.buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: o_buf.buffer().as_entire_binding(),
                            },
                        ],
                    })
            };
            let mut pass = self.begin_pass(&mut enc, "hwg-gather");
            pass.set_pipeline(&gather_cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        // Pass 2 (optional): center rows and/or multiply by post-attention norm gain gamma.
        if centred || gamma_t.is_some() {
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct PrepUniforms {
                n_rows: u32,
                d: u32,
                centred: u32,
                has_gamma: u32,
                grid_x: u32,
                _pad0: u32,
                _pad1: u32,
                _pad2: u32,
            }
            let prep_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, false),
                bgl_storage(2, true),
            ];
            let prep_cached = self.kernels.get_or_compile_with_layout(
                "prepare-head-writes",
                PREPARE_HEAD_WRITES_WGSL,
                "main",
                &prep_entries,
            );
            let (wx, wy, gx) = dispatch_rows(width);
            let pu = PrepUniforms {
                n_rows: width as u32,
                d: d as u32,
                centred: u32::from(centred),
                has_gamma: u32::from(gamma_t.is_some()),
                grid_x: gx,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (uc, uo) = uniforms.push(&pu);
            let g_buf = gamma_t
                .as_ref()
                .map(|t| t.buffer())
                .unwrap_or(&self.ctx.dummy_storage);
            let pbg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hwg-prep"),
                    layout: &prep_cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: o_buf.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: g_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut pass = self.begin_pass(&mut enc, "hwg-prep");
            pass.set_pipeline(&prep_cached.pipeline);
            pass.set_bind_group(0, &pbg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        // Pass 3: tiled batched Gram matrix [n_heads, hd, hd] = o_h @ o_h^T.
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct GramUniforms {
            n_heads: u32,
            hd: u32,
            d: u32,
            tiles_per_dim: u32,
            grid_x: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        let gram_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let gram_cached = self.kernels.get_or_compile_with_layout(
            "head-write-grams",
            HEAD_WRITE_GRAMS_WGSL,
            "main",
            &gram_entries,
        );
        let tpd = head_dim.div_ceil(16);
        let total_wg = n_heads * tpd * tpd;
        let (wx, wy, gx) = dispatch_rows(total_wg);
        let gu = GramUniforms {
            n_heads: n_heads as u32,
            hd: head_dim as u32,
            d: d as u32,
            tiles_per_dim: tpd as u32,
            grid_x: gx,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&gu);
        let gbg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hwg-gram"),
                layout: &gram_cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: o_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: gram_out.buffer().as_entire_binding(),
                    },
                ],
            });
        {
            let mut pass = self.begin_pass(&mut enc, "hwg-gram");
            pass.set_pipeline(&gram_cached.pipeline);
            pass.set_bind_group(0, &gbg, &[uo]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        let staging = self
            .ctx
            .create_staging_read_buffer("hwg-stg", gram_out.byte_size());
        enc.copy_buffer_to_buffer(gram_out.buffer(), 0, &staging, 0, gram_out.byte_size());
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);
        let result = self
            .ctx
            .read_staging_f32_async(&staging, gram_out.numel())
            .await;
        ids_t.destroy_transient();
        if let Some(gt) = gamma_t {
            gt.destroy_transient();
        }
        result
    }

    /// Dots of vectors with selected rows of resident GPU matrices `[rows, cols]`, computed on the
    /// GPU without reading a weight back, in one submission: `vectors [m, cols]` →
    /// `[matrices.len(), m, row_ids.len()]`, each row taken in `form` first.
    pub async fn matrix_row_dots_async(
        &self,
        matrices: &[&Matrix],
        vectors: &[f32],
        row_ids: &[u32],
        form: ReadRowForm<'_>,
    ) -> Result<Vec<f32>> {
        let Some(cols) = matrices.first().map(|m| m.cols) else {
            return Ok(Vec::new());
        };
        if cols == 0 || !vectors.len().is_multiple_of(cols) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "dot vectors hold {} values, not a whole number of rows of {cols}",
                vectors.len()
            )));
        }
        for matrix in matrices {
            if matrix.cols != cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "row dots take weights of one width, got {cols} and {}",
                    matrix.cols
                )));
            }
            if let Some(&r) = row_ids.iter().find(|&&r| (r as usize) >= matrix.rows) {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "row index {r} out of range for matrix with {} rows",
                    matrix.rows
                )));
            }
        }
        if let Some(gain) = form.gain.filter(|g| g.len() != cols) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "a read gain holds {} values, expected {cols}",
                gain.len()
            )));
        }
        let (m, n_ids) = (vectors.len() / cols, row_ids.len());
        if m == 0 || n_ids == 0 {
            return Ok(Vec::new());
        }
        check_col_dots_grid(m, n_ids)?;
        let weights: Vec<DotWeight<'_>> =
            matrices.iter().map(|m| DotWeight::of_matrix(m)).collect();
        let dtypes = weights
            .iter()
            .map(DotWeight::kernel_dtype)
            .collect::<Result<Vec<_>>>()?;

        let vec_t = Tensor::from_f32_slice(&self.ctx, "mrd-vecs", vec![m, cols], vectors)?;
        let ids_t = Tensor::from_u32_slice(&self.ctx, "mrd-ids", vec![n_ids], row_ids)?;
        let gain_t = form
            .gain
            .map(|g| Tensor::from_f32_slice(&self.ctx, "mrd-gain", vec![cols], g))
            .transpose()?;
        let outs: Vec<Tensor> = weights
            .iter()
            .map(|_| self.alloc_tensor("mrd-out", vec![m, n_ids], DType::F32))
            .collect();
        let bytes = outs[0].byte_size();

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "matrix-row-dots",
            MATRIX_ROW_DOTS_WGSL,
            "main",
            &entries,
        );
        let mut uniforms = self.new_uniform_arena();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matrix-row-dots"),
            });
        let staging = self
            .ctx
            .create_staging_read_buffer("mrd-stg", bytes * outs.len() as u64);
        for (part, ((w, dtype), out)) in weights.iter().zip(dtypes).zip(&outs).enumerate() {
            for &(buffer, scales, row_start, rows) in &w.shards {
                let (uc, uo) = uniforms.push(&MatrixRowDotsUniforms {
                    n_ids: n_ids as u32,
                    cols: cols as u32,
                    row_start: row_start as u32,
                    chunk_rows: rows as u32,
                    dtype,
                    has_gain: gain_t.is_some() as u32,
                    centred: form.centred as u32,
                    unit: form.unit as u32,
                });
                let buffers = [
                    ids_t.buffer(),
                    vec_t.buffer(),
                    buffer,
                    scales.unwrap_or(&self.ctx.dummy_storage),
                    gain_t
                        .as_ref()
                        .map_or(&self.ctx.dummy_storage, |g| g.buffer()),
                    out.buffer(),
                ];
                let mut bound = vec![wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.binding(uc),
                }];
                bound.extend(
                    buffers
                        .iter()
                        .enumerate()
                        .map(|(i, b)| wgpu::BindGroupEntry {
                            binding: i as u32 + 1,
                            resource: b.as_entire_binding(),
                        }),
                );
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("matrix-row-dots"),
                        layout: &cached.bind_group_layout,
                        entries: &bound,
                    });
                let mut pass = self.begin_pass(&mut enc, "matrix-row-dots");
                pass.set_pipeline(&cached.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(n_ids.div_ceil(32) as u32, m as u32, 1);
            }
            enc.copy_buffer_to_buffer(out.buffer(), 0, &staging, part as u64 * bytes, bytes);
        }
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);
        let dots = self
            .ctx
            .read_staging_f32_async(&staging, outs.len() * m * n_ids)
            .await;
        for t in [vec_t, ids_t].into_iter().chain(gain_t) {
            t.destroy_transient();
        }
        dots
    }

    /// Dots of vectors with selected columns of a resident GPU `Matrix` `[rows, cols]`, computed
    /// on the GPU without reading the weight back: `vectors [m, rows]` → `[m, col_ids.len()]`,
    /// `out[r, j] = Σ_k vectors[r, k] · W[k, col_ids[j]]` (the dequantized weight for f16 and q4).
    pub async fn matrix_col_dots_async(
        &self,
        matrix: &Matrix,
        vectors: &[f32],
        col_ids: &[u32],
    ) -> Result<Vec<f32>> {
        for &c in col_ids {
            if (c as usize) >= matrix.cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "col index {c} out of range for matrix with {} cols",
                    matrix.cols
                )));
            }
        }
        let ids: Vec<u32> = col_ids.iter().flat_map(|&c| [c, 0]).collect();
        self.col_segment_dots_async(
            &[(DotWeight::of_matrix(matrix), ids)],
            vectors,
            matrix.rows,
            col_ids.len(),
        )
        .await
    }

    /// Dots of `vectors [m, span]` with column segments of one or more weights, summed in one
    /// submission into `[m, n_ids]`. Each part pairs a weight with `[n_ids, 2]` (column, row base)
    /// entries: id `j` reads `W[base + k, col]` for `k < span`, and a base of `DOT_SKIP` leaves the
    /// id to another part. Every id must be read by exactly one part.
    pub(crate) async fn col_segment_dots_async(
        &self,
        parts: &[(DotWeight<'_>, Vec<u32>)],
        vectors: &[f32],
        span: usize,
        n_ids: usize,
    ) -> Result<Vec<f32>> {
        if span == 0 || !vectors.len().is_multiple_of(span) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "dot vectors hold {} values, not a whole number of rows of {span}",
                vectors.len()
            )));
        }
        let m = vectors.len() / span;
        if m == 0 || n_ids == 0 {
            return Ok(Vec::new());
        }
        check_col_dots_grid(m, n_ids)?;
        for (w, ids) in parts {
            if ids.len() != 2 * n_ids {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "column dot ids hold {} entries, expected {}",
                    ids.len(),
                    2 * n_ids
                )));
            }
            w.kernel_dtype()?;
        }

        let vec_t = Tensor::from_f32_slice(&self.ctx, "mcd-vecs", vec![m, span], vectors)?;
        let id_ts = parts
            .iter()
            .map(|(_, ids)| Tensor::from_u32_slice(&self.ctx, "mcd-ids", vec![n_ids, 2], ids))
            .collect::<Result<Vec<_>>>()?;
        let out = self.alloc_tensor("mcd-out", vec![m, n_ids], DType::F32);

        let mut uniforms = self.new_uniform_arena();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matrix-col-dots"),
            });
        enc.clear_buffer(out.buffer(), 0, Some(out.byte_size()));
        for ((w, _), ids_t) in parts.iter().zip(&id_ts) {
            let block = ColDotsBlock {
                m,
                span,
                vec_base: 0,
                out_base: 0,
            };
            self.encode_col_dots(
                &mut enc,
                &mut uniforms,
                w,
                ids_t,
                n_ids,
                &vec_t,
                &out,
                block,
            )?;
        }

        let staging = self
            .ctx
            .create_staging_read_buffer("mcd-stg", out.byte_size());
        enc.copy_buffer_to_buffer(out.buffer(), 0, &staging, 0, out.byte_size());
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);
        let dots = self.ctx.read_staging_f32_async(&staging, out.numel()).await;
        vec_t.destroy_transient();
        for t in id_ts {
            t.destroy_transient();
        }
        dots
    }

    /// Encode `MATRIX_COL_DOTS_WGSL` over every shard of `w`: `block.m` rows of `vecs` from
    /// element `block.vec_base` (each `block.span` wide) dotted with the columns `ids` selects
    /// (`[n_ids, 2]`), added into `out` from element `block.out_base` as `[m, n_ids]`.
    #[allow(clippy::too_many_arguments)]
    fn encode_col_dots(
        &self,
        enc: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        w: &DotWeight<'_>,
        ids: &Tensor,
        n_ids: usize,
        vecs: &Tensor,
        out: &Tensor,
        block: ColDotsBlock,
    ) -> Result<()> {
        let dtype = w.kernel_dtype()?;
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
            "matrix-col-dots",
            MATRIX_COL_DOTS_WGSL,
            "main",
            &entries,
        );
        for &(buffer, scales, row_start, rows) in &w.shards {
            let u = MatrixColDotsUniforms {
                n_ids: n_ids as u32,
                cols: w.cols as u32,
                span: block.span as u32,
                row_start: row_start as u32,
                chunk_rows: rows as u32,
                dtype,
                vec_base: block.vec_base as u32,
                out_base: block.out_base as u32,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("matrix-col-dots"),
                    layout: &cached.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: ids.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: vecs.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: scales
                                .unwrap_or(&self.ctx.dummy_storage)
                                .as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: out.buffer().as_entire_binding(),
                        },
                    ],
                });
            let mut pass = self.begin_pass(enc, "matrix-col-dots");
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(n_ids.div_ceil(32) as u32, block.m as u32, 1);
        }
        Ok(())
    }

    /// Rows through resident `[d, d]` matrices, one matrix per block of rows, in one submission
    /// and one readback per buffer-sized pass: `vectors [c, m, d]` with `blocks [c]` →
    /// `[c, m, d]`, block `b`'s rows times `M_b` (`x @ M_b`) or, with `transpose`, times `M_bᵀ`
    /// (`x @ M_bᵀ`, the orientation a lens read applies). A `None` block passes its rows through.
    /// `x @ Mᵀ` runs the linear kernels; `x @ M` reads `M` by columns (`MATRIX_COL_DOTS_WGSL`),
    /// so neither orientation transposes or copies the matrix.
    pub async fn lens_transport_async(
        &self,
        vectors: &[f32],
        d: usize,
        blocks: &[Option<&Matrix>],
        transpose: bool,
    ) -> Result<Vec<f32>> {
        // Rows per submission: each pass's input and output stay under one storage binding.
        let row_bytes = (d.max(1) * std::mem::size_of::<f32>()) as u64;
        let pass_rows = (self.ctx.limits.max_storage_buffer_binding_size / row_bytes) as usize;
        self.lens_transport_in_passes_async(vectors, d, blocks, transpose, pass_rows)
            .await
    }

    /// `lens_transport_async` with at most `pass_rows` rows per submission (a pass may cut a block).
    pub async fn lens_transport_in_passes_async(
        &self,
        vectors: &[f32],
        d: usize,
        blocks: &[Option<&Matrix>],
        transpose: bool,
        pass_rows: usize,
    ) -> Result<Vec<f32>> {
        self.ctx.check_not_lost()?;
        let c = blocks.len();
        if d == 0 || c == 0 || !vectors.len().is_multiple_of(c * d) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "lens transport vectors hold {} values, not [{c}, m, {d}]",
                vectors.len()
            )));
        }
        let m = vectors.len() / (c * d);
        for (b, mat) in blocks.iter().enumerate() {
            if let Some(mat) = mat
                && (mat.rows != d || mat.cols != d)
            {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "lens transport matrix {b} is [{}, {}], not [{d}, {d}]",
                    mat.rows, mat.cols
                )));
            }
        }
        let total = c * m;
        if total == 0 {
            return Ok(Vec::new());
        }
        let row_bytes = (d * std::mem::size_of::<f32>()) as u64;
        let pass_rows = pass_rows.clamp(1, 65535);
        let mut result = Vec::with_capacity(total * d);
        let identity: Vec<u32> = (0..d as u32).flat_map(|j| [j, 0]).collect();
        let ids_t = Tensor::from_u32_slice(&self.ctx, "lens-transport-ids", vec![d, 2], &identity)?;
        let mut first = 0;
        while first < total {
            let last = (first + pass_rows).min(total);
            let rows = last - first;
            let span = first / m..last.div_ceil(m);
            // The pass's rows on the device, for the column dots and the pass-through copies (the
            // linear kernels take each block's rows as their own tensor).
            let vec_t = if !transpose || blocks[span.clone()].iter().any(Option::is_none) {
                Some(Tensor::from_f32_slice(
                    &self.ctx,
                    "lens-transport-in",
                    vec![rows, d],
                    &vectors[first * d..last * d],
                )?)
            } else {
                None
            };
            let out = self.alloc_tensor("lens-transport-out", vec![rows, d], DType::F32);
            let mut uniforms = self.new_uniform_arena();
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("lens-transport"),
                });
            if !transpose {
                enc.clear_buffer(out.buffer(), 0, Some(out.byte_size()));
            }
            let mut inputs = Vec::new();
            for b in span {
                let lo = (b * m).max(first);
                let hi = ((b + 1) * m).min(last);
                let at = (lo - first) * d;
                match blocks[b] {
                    None => enc.copy_buffer_to_buffer(
                        vec_t
                            .as_ref()
                            .expect("a pass-through block has the pass's rows")
                            .buffer(),
                        at as u64 * 4,
                        out.buffer(),
                        at as u64 * 4,
                        (hi - lo) as u64 * row_bytes,
                    ),
                    Some(mat) if transpose => {
                        let x = Tensor::from_f32_slice(
                            &self.ctx,
                            "lens-transport-block",
                            vec![hi - lo, d],
                            &vectors[lo * d..hi * d],
                        )?;
                        let y = self.linear(&mut enc, &mut uniforms, &x, mat, None)?;
                        enc.copy_buffer_to_buffer(
                            y.buffer(),
                            0,
                            out.buffer(),
                            at as u64 * 4,
                            (hi - lo) as u64 * row_bytes,
                        );
                        inputs.push(x);
                    }
                    Some(mat) => {
                        let block = ColDotsBlock {
                            m: hi - lo,
                            span: d,
                            vec_base: at,
                            out_base: at,
                        };
                        let w = DotWeight::of_matrix(mat);
                        self.encode_col_dots(
                            &mut enc,
                            &mut uniforms,
                            &w,
                            &ids_t,
                            d,
                            vec_t.as_ref().expect("column dots have the pass's rows"),
                            &out,
                            block,
                        )?;
                    }
                }
            }
            let staging = self
                .ctx
                .create_staging_read_buffer("lens-transport-stg", out.byte_size());
            enc.copy_buffer_to_buffer(out.buffer(), 0, &staging, 0, out.byte_size());
            uniforms.upload();
            self.ctx.queue.submit([enc.finish()]);
            let part = self.ctx.read_staging_f32_async(&staging, out.numel()).await;
            if let Some(t) = vec_t {
                t.destroy_transient();
            }
            for x in inputs {
                x.destroy_transient();
            }
            result.extend(part?);
            first = last;
        }
        ids_t.destroy_transient();
        Ok(result)
    }

    /// Encode GPU-accelerated sampling from the last row of `logits` directly into an existing
    /// batched `CommandEncoder` + `HookRunner::staging`, flushing the batched compute pass and
    /// all deferred hook reads so forward + sampling execute in ONE `ComputePass`, ONE
    /// `queue.submit()`, and ONE `map_async()`.
    pub(crate) fn encode_sample_next_with_runner(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        logits: &Tensor,
        params: SampleParams,
        runner: &mut crate::ops::hook_ops::HookRunner<'_>,
    ) -> Result<PendingSampleSlices> {
        let shape = logits.shape();
        let vocab = *shape.last().ok_or_else(|| {
            MelatoninError::ShapeMismatch("sample_next expects logits of rank >= 1".into())
        })?;
        let n_rows = logits.numel() / vocab.max(1);
        if n_rows == 0 || vocab == 0 {
            return Err(MelatoninError::ShapeMismatch("empty logits tensor".into()));
        }
        let last_row = if n_rows == 1 {
            logits.reshape(vec![1, vocab])?
        } else {
            let row_bytes = (vocab * 4) as u64;
            let src_off = ((n_rows - 1) as u64) * row_bytes;
            let t = self.alloc_tensor("sample-last-row", vec![1, vocab], DType::F32);
            uniforms.flush_compute_pass(encoder);
            encoder.copy_buffer_to_buffer(logits.buffer(), src_off, t.buffer(), 0, row_bytes);
            t
        };

        let greedy = params.temperature <= 0.0;
        let inv_temp = if greedy {
            1.0
        } else {
            1.0 / params.temperature
        };
        let pool_k = if greedy {
            params.return_top_k.max(1).min(vocab)
        } else {
            let want = if params.top_k == 0 { 256 } else { params.top_k };
            want.max(params.return_top_k).clamp(1, vocab)
        };
        let k_clamped = pool_k.clamp(1, 256).min(vocab);
        let block_cols = 2048usize;
        let n_blocks = vocab.div_ceil(block_cols).max(1);

        let block_stats = self.alloc_tensor("vb-stats", vec![n_blocks * 4], DType::F32);
        let top_vals = self.alloc_tensor("vb-tvals", vec![n_blocks * k_clamped], DType::F32);
        let top_ids = self.alloc_tensor("vb-tids", vec![n_blocks * k_clamped], DType::U32);

        let cached = self.vocab_block_stats_pipeline();
        let (wx, wy, grid_x) = dispatch_rows(n_blocks);
        let u = VocabBlockUniforms {
            n_rows: 1,
            cols: vocab as u32,
            k: k_clamped as u32,
            n_blocks: n_blocks as u32,
            block_cols: block_cols as u32,
            col_offset: 0,
            inv_temp,
            grid_x,
            blk_offset: 0,
            total_blocks: n_blocks as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vocab-block-stats-topk"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: last_row.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: block_stats.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: top_vals.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: top_ids.buffer().as_entire_binding(),
                    },
                ],
            });
        self.dispatch_1(
            encoder,
            uniforms,
            "vocab-block-stats-topk",
            &cached,
            bg,
            uo,
            wx,
            wy,
        );

        // Flush the single ComputePass (forward + sampling) and all deferred hook copies!
        runner.flush_deferred_reads(encoder, uniforms);
        uniforms.finish_pass_batching(encoder);

        let sl_stats =
            runner
                .staging
                .stage_copy(encoder, block_stats.buffer(), 0, block_stats.byte_size());
        let sl_vals =
            runner
                .staging
                .stage_copy(encoder, top_vals.buffer(), 0, top_vals.byte_size());
        let sl_ids = runner
            .staging
            .stage_copy(encoder, top_ids.buffer(), 0, top_ids.byte_size());
        // Keep pooled buffers pinned until map_async completes
        runner.deferred_destroy.push(block_stats);
        runner.deferred_destroy.push(top_vals);
        runner.deferred_destroy.push(top_ids);

        Ok(PendingSampleSlices {
            vocab,
            n_blocks,
            k_blk: k_clamped,
            sl_stats,
            sl_vals,
            sl_ids,
            params,
        })
    }

    /// GPU-accelerated sampling from the last position of `logits [1, T, V]` (or `[1, V]`):
    /// computes exact full-vocab logsumexp, entropy, and top-k candidates on GPU, applies
    /// temperature, top-k, and top-p nucleus filtering, and draws deterministically from `seed`.
    pub async fn sample_next_async(
        &self,
        logits: &Tensor,
        params: SampleParams,
    ) -> Result<SampleResult> {
        let shape = logits.shape();
        let vocab = *shape.last().ok_or_else(|| {
            MelatoninError::ShapeMismatch("sample_next expects logits of rank >= 1".into())
        })?;
        let n_rows = logits.numel() / vocab.max(1);
        if n_rows == 0 || vocab == 0 {
            return Err(MelatoninError::ShapeMismatch("empty logits tensor".into()));
        }

        // Slice last row on GPU if n_rows > 1 so we only reduce 1 row
        let last_row = if n_rows == 1 {
            logits.reshape(vec![1, vocab])?
        } else {
            let row_bytes = (vocab * 4) as u64;
            let src_off = ((n_rows - 1) as u64) * row_bytes;
            let t = self.alloc_tensor("sample-last-row", vec![1, vocab], DType::F32);
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sample-slice-last"),
                });
            enc.copy_buffer_to_buffer(logits.buffer(), src_off, t.buffer(), 0, row_bytes);
            self.ctx.queue.submit([enc.finish()]);
            t
        };

        let greedy = params.temperature <= 0.0;
        let inv_temp = if greedy {
            1.0
        } else {
            1.0 / params.temperature
        };
        let pool_k = if greedy {
            params.return_top_k.max(1).min(vocab)
        } else {
            let want = if params.top_k == 0 { 256 } else { params.top_k };
            want.max(params.return_top_k).clamp(1, vocab)
        };
        let k_per_blk = pool_k.min(256);

        let reduced = self
            .reduce_vocab_shard_async(&last_row, 1, vocab, 0, k_per_blk, inv_temp, None, 0)
            .await?;
        let merged = Self::merge_vocab_reductions(1, pool_k, 0, &[reduced]);
        Ok(finalize_sample_from_merged(&merged, params))
    }

    /// Exact device-side top-K selection on the last row of a GPU logits tensor (`[V]` or `[..., V]`),
    /// optionally applying sparse presence/frequency penalties followed by sparse additive logit bias.
    ///
    /// Exact for arbitrary `k` (including `k = 1024+` on 262k vocabularies): returns `(ids, logits)`
    /// in descending logit order with ties broken by lower token ID, identical to sorting on host.
    pub async fn top_k_logits_async(
        &self,
        logits: &Tensor,
        k: usize,
        opts: &TopKLogitsOptions,
    ) -> Result<TopKLogitsResult> {
        self.ctx.check_not_lost()?;
        let shape = logits.shape();
        let vocab = *shape.last().ok_or_else(|| {
            MelatoninError::ShapeMismatch("top_k_logits expects logits of rank >= 1".into())
        })?;
        let n_rows = logits.numel() / vocab.max(1);
        if n_rows == 0 || vocab == 0 {
            return Err(MelatoninError::ShapeMismatch("empty logits tensor".into()));
        }
        if k == 0 {
            return Ok(TopKLogitsResult {
                ids: Vec::new(),
                logits: Vec::new(),
            });
        }
        let k = k.min(vocab);

        // Deduplicate & validate sparse penalties and biases on host so GPU updates are race-free.
        let mut pen_ids: Vec<u32> = Vec::new();
        let mut pen_counts: Vec<u32> = Vec::new();
        let (presence, frequency) = if let Some(p) = &opts.penalties {
            if p.presence != 0.0 || p.frequency != 0.0 {
                let mut merged = std::collections::HashMap::<u32, u32>::new();
                for &(id, cnt) in &p.counts {
                    if (id as usize) >= vocab {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "penalty token id {id} out of range for vocab {vocab}"
                        )));
                    }
                    if cnt > 0 {
                        let e = merged.entry(id).or_insert(0);
                        *e = e.saturating_add(cnt);
                    }
                }
                for (id, cnt) in merged {
                    pen_ids.push(id);
                    pen_counts.push(cnt);
                }
            }
            (p.presence, p.frequency)
        } else {
            (0.0, 0.0)
        };

        let mut bias_ids: Vec<u32> = Vec::new();
        let mut bias_bits: Vec<u32> = Vec::new();
        if !opts.bias.is_empty() {
            let mut merged = std::collections::HashMap::<u32, f32>::new();
            for &(id, val) in &opts.bias {
                if (id as usize) >= vocab {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "logit_bias token id {id} out of range for vocab {vocab}"
                    )));
                }
                *merged.entry(id).or_insert(0.0) += val;
            }
            for (id, val) in merged {
                if val != 0.0 {
                    bias_ids.push(id);
                    bias_bits.push(val.to_bits());
                }
            }
        }

        let needs_copy = n_rows > 1 || !pen_ids.is_empty() || !bias_ids.is_empty();
        let work_row = if needs_copy {
            let row_bytes = (vocab * 4) as u64;
            let src_off = ((n_rows - 1) as u64) * row_bytes;
            let dst = self.alloc_tensor("topk-logits-row", vec![vocab], DType::F32);
            let mut uniforms = self.new_uniform_arena();
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("topk-logits-adjust"),
                });
            enc.copy_buffer_to_buffer(logits.buffer(), src_off, dst.buffer(), 0, row_bytes);

            let adjust_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ];
            let cached = if !pen_ids.is_empty() || !bias_ids.is_empty() {
                Some(self.kernels.get_or_compile_with_layout(
                    "logits-sparse-adjust",
                    LOGITS_SPARSE_ADJUST_WGSL,
                    "main",
                    &adjust_entries,
                ))
            } else {
                None
            };

            if !pen_ids.is_empty() {
                let ids_t = Tensor::from_u32_slice(
                    &self.ctx,
                    "topk-pen-ids",
                    vec![pen_ids.len()],
                    &pen_ids,
                )?;
                let cnt_t = Tensor::from_u32_slice(
                    &self.ctx,
                    "topk-pen-cnt",
                    vec![pen_counts.len()],
                    &pen_counts,
                )?;
                let (wx, wy) = dispatch_2d(pen_ids.len(), 256);
                let u = LogitsSparseAdjustUniforms {
                    n: pen_ids.len() as u32,
                    vocab: vocab as u32,
                    presence,
                    frequency,
                    mode: 0,
                    grid_x: wx,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let c = cached.as_ref().unwrap();
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("topk-penalties"),
                        layout: &c.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: cnt_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: dst.buffer().as_entire_binding(),
                            },
                        ],
                    });
                let mut pass = self.begin_pass(&mut enc, "topk-penalties");
                pass.set_pipeline(&c.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx, wy, 1);
            }

            if !bias_ids.is_empty() {
                let ids_t = Tensor::from_u32_slice(
                    &self.ctx,
                    "topk-bias-ids",
                    vec![bias_ids.len()],
                    &bias_ids,
                )?;
                let val_t = Tensor::from_u32_slice(
                    &self.ctx,
                    "topk-bias-vals",
                    vec![bias_bits.len()],
                    &bias_bits,
                )?;
                let (wx, wy) = dispatch_2d(bias_ids.len(), 256);
                let u = LogitsSparseAdjustUniforms {
                    n: bias_ids.len() as u32,
                    vocab: vocab as u32,
                    presence: 0.0,
                    frequency: 0.0,
                    mode: 1,
                    grid_x: wx,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (uc, uo) = uniforms.push(&u);
                let c = cached.as_ref().unwrap();
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("topk-bias"),
                        layout: &c.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(uc),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: ids_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: val_t.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: dst.buffer().as_entire_binding(),
                            },
                        ],
                    });
                let mut pass = self.begin_pass(&mut enc, "topk-bias");
                pass.set_pipeline(&c.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx, wy, 1);
            }

            uniforms.upload();
            self.ctx.queue.submit([enc.finish()]);
            dst
        } else {
            logits.reshape(vec![vocab])?
        };

        // Fast path for tiny vocabularies (<= 4096 elements = <= 16 KiB): direct single readback.
        let max_gather = (k.saturating_mul(4)).max(4096).min(vocab);
        if vocab <= max_gather {
            let host = work_row.to_vec_f32_async(&self.ctx).await?;
            let mut pairs: Vec<(u32, f32)> = host
                .into_iter()
                .enumerate()
                .map(|(i, v)| (i as u32, v))
                .collect();
            pairs.sort_unstable_by(|a, b| {
                f32_to_ordered_u32_cpu(b.1)
                    .cmp(&f32_to_ordered_u32_cpu(a.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            pairs.truncate(k);
            let mut ids = Vec::with_capacity(k);
            let mut vals = Vec::with_capacity(k);
            for (id, v) in pairs {
                ids.push(id);
                vals.push(v);
            }
            return Ok(TopKLogitsResult { ids, logits: vals });
        }

        // Exact 4-pass 8-bit GPU radix select with early exit when candidate set <= max_gather.
        let hist_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let hist_pipe = self.kernels.get_or_compile_with_layout(
            "logits-radix-hist",
            LOGITS_RADIX_HIST_WGSL,
            "main",
            &hist_entries,
        );
        let hist_buf = self.ctx.create_storage_buffer("topk-hist", 256 * 4);
        let hist_stg = self
            .ctx
            .create_staging_read_buffer("topk-hist-stg", 256 * 4);
        let (wx_v, wy_v) = dispatch_2d(vocab, 256);

        let mut prefix_val: u32 = 0;
        let mut prefix_mask: u32 = 0;
        let mut strictly_above: usize = 0;
        let mut chosen_thresh: u32 = 0;
        let mut chosen_tie_limit: u32 = vocab as u32;
        let mut gather_cap: usize = 0;
        let mut early_exited = false;

        for pass_idx in 0..4u32 {
            let shift = 24 - pass_idx * 8;
            let mut uniforms = self.new_uniform_arena();
            let u = LogitsRadixHistUniforms {
                vocab: vocab as u32,
                prefix_val,
                prefix_mask,
                shift,
                grid_x: wx_v,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("topk-radix-hist"),
                    layout: &hist_pipe.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: work_row.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: hist_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("topk-radix-hist"),
                });
            enc.clear_buffer(&hist_buf, 0, None);
            {
                let mut pass = self.begin_pass(&mut enc, "topk-radix-hist");
                pass.set_pipeline(&hist_pipe.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx_v, wy_v, 1);
            }
            enc.copy_buffer_to_buffer(&hist_buf, 0, &hist_stg, 0, 256 * 4);
            uniforms.upload();
            self.ctx.queue.submit([enc.finish()]);
            let hist = self.ctx.read_staging_u32_async(&hist_stg, 256).await?;

            let mut found_bucket = 0u32;
            let mut bucket_count = 0usize;
            for b in (0..256u32).rev() {
                let c = hist[b as usize] as usize;
                if strictly_above + c >= k {
                    found_bucket = b;
                    bucket_count = c;
                    break;
                }
                strictly_above += c;
            }
            prefix_val |= found_bucket << shift;
            prefix_mask |= 0xFFu32 << shift;

            if strictly_above + bucket_count <= max_gather {
                chosen_thresh = prefix_val;
                chosen_tie_limit = vocab as u32;
                gather_cap = strictly_above + bucket_count;
                early_exited = true;
                break;
            }
        }

        if !early_exited {
            // Massive exact ties at `T = prefix_val`: find the exact 256-id block cutoff so we
            // gather only the lowest-ID ties (at most `k + 255` elements total).
            let needed_ties = k - strictly_above;
            let num_blocks = vocab.div_ceil(256);
            let tie_entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, false),
            ];
            let tie_pipe = self.kernels.get_or_compile_with_layout(
                "logits-tie-block-count",
                LOGITS_TIE_BLOCK_COUNT_WGSL,
                "main",
                &tie_entries,
            );
            let block_buf = self
                .ctx
                .create_storage_buffer("topk-tie-blocks", (num_blocks * 4) as u64);
            let block_stg = self
                .ctx
                .create_staging_read_buffer("topk-tie-blocks-stg", (num_blocks * 4) as u64);
            let mut uniforms = self.new_uniform_arena();
            let u = LogitsTieBlockCountUniforms {
                vocab: vocab as u32,
                thresh: prefix_val,
                grid_x: wx_v,
                _pad0: 0,
            };
            let (uc, uo) = uniforms.push(&u);
            let bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("topk-tie-blocks"),
                    layout: &tie_pipe.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniforms.binding(uc),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: work_row.buffer().as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: block_buf.as_entire_binding(),
                        },
                    ],
                });
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("topk-tie-blocks"),
                });
            {
                let mut pass = self.begin_pass(&mut enc, "topk-tie-blocks");
                pass.set_pipeline(&tie_pipe.pipeline);
                pass.set_bind_group(0, &bg, &[uo]);
                pass.dispatch_workgroups(wx_v, wy_v, 1);
            }
            enc.copy_buffer_to_buffer(&block_buf, 0, &block_stg, 0, (num_blocks * 4) as u64);
            uniforms.upload();
            self.ctx.queue.submit([enc.finish()]);
            let block_counts = self
                .ctx
                .read_staging_u32_async(&block_stg, num_blocks)
                .await?;

            let mut cum_ties = 0usize;
            let mut cutoff_block = num_blocks.saturating_sub(1);
            for (b, &c) in block_counts.iter().enumerate() {
                cum_ties += c as usize;
                if cum_ties >= needed_ties {
                    cutoff_block = b;
                    break;
                }
            }
            chosen_thresh = prefix_val;
            chosen_tie_limit = (((cutoff_block + 1) * 256).min(vocab)) as u32;
            gather_cap = strictly_above + cum_ties;
        }

        // Gather all `gather_cap` candidate `(id, logit)` pairs on GPU and read back only those.
        let gather_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let gather_pipe = self.kernels.get_or_compile_with_layout(
            "logits-threshold-gather",
            LOGITS_THRESHOLD_GATHER_WGSL,
            "main",
            &gather_entries,
        );
        let cap_bytes = (gather_cap.max(1) * 4) as u64;
        let count_buf = self.ctx.create_storage_buffer("topk-cnt", 4);
        let out_ids_buf = self.ctx.create_storage_buffer("topk-ids", cap_bytes);
        let out_vals_buf = self.ctx.create_storage_buffer("topk-vals", cap_bytes);

        let mut uniforms = self.new_uniform_arena();
        let u = LogitsThresholdGatherUniforms {
            vocab: vocab as u32,
            thresh: chosen_thresh,
            tie_id_limit: chosen_tie_limit,
            capacity: gather_cap as u32,
            grid_x: wx_v,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (uc, uo) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("topk-gather"),
                layout: &gather_pipe.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(uc),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: work_row.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: count_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_ids_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_vals_buf.as_entire_binding(),
                    },
                ],
            });

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("topk-gather"),
            });
        enc.clear_buffer(&count_buf, 0, None);
        {
            let mut pass = self.begin_pass(&mut enc, "topk-gather");
            pass.set_pipeline(&gather_pipe.pipeline);
            pass.set_bind_group(0, &bg, &[uo]);
            pass.dispatch_workgroups(wx_v, wy_v, 1);
        }
        let mut arena = self.new_staging_arena(4 + 2 * cap_bytes);
        let sl_cnt = arena.stage_copy(&mut enc, &count_buf, 0, 4);
        let sl_ids = arena.stage_copy(&mut enc, &out_ids_buf, 0, cap_bytes);
        let sl_vals = arena.stage_copy(&mut enc, &out_vals_buf, 0, cap_bytes);
        uniforms.upload();
        self.ctx.queue.submit([enc.finish()]);

        let (raw_ids, raw_vals) = arena
            .map_and_read_async(|chunks| {
                let actual_count =
                    (bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl_cnt))[0]
                        as usize)
                        .min(gather_cap);
                let ids =
                    bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl_ids))
                        [..actual_count]
                        .to_vec();
                let vals =
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl_vals))
                        [..actual_count]
                        .to_vec();
                (ids, vals)
            })
            .await?;

        let mut pairs: Vec<(u32, f32)> = raw_ids.into_iter().zip(raw_vals).collect();
        pairs.sort_unstable_by(|a, b| {
            f32_to_ordered_u32_cpu(b.1)
                .cmp(&f32_to_ordered_u32_cpu(a.1))
                .then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(k);
        let mut ids = Vec::with_capacity(pairs.len());
        let mut vals = Vec::with_capacity(pairs.len());
        for (id, v) in pairs {
            ids.push(id);
            vals.push(v);
        }
        Ok(TopKLogitsResult { ids, logits: vals })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn top_k_logits_blocking(
        &self,
        logits: &Tensor,
        k: usize,
        opts: &TopKLogitsOptions,
    ) -> Result<TopKLogitsResult> {
        pollster::block_on(self.top_k_logits_async(logits, k, opts))
    }
}
