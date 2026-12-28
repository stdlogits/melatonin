//! Pre-compiled, zero-allocation, single-ComputePass decode graph (`FastDecodePlan`).
//!
//! Compiled lazily once per `(model, Session)` on the first `B=1, T=1` fast-path decode step.
//! Subsequent decode tokens execute inside ONE `wgpu::ComputePass` with ZERO `create_bind_group`
//! calls, ZERO `BufferPool` locks, ZERO `KernelCache` lookups, and ZERO staging buffer allocations.
//!
//! For greedy batch generation (`generate_greedy_async` / `generate_fast`), up to `MAX_BATCH_STEPS`
//! consecutive decode steps run back-to-back inside a single `ComputePass` and `queue.submit`,
//! feeding each step's parallel GPU argmax output directly into the next step's embedding lookup.

use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::cache::Session;
use crate::device::{GpuContext, OwnedBuffer};
use crate::error::{MelatoninError, Result};
use crate::fast::shaders::{
    FAST_ADD_INTO_WGSL, FAST_ADD_LAYER_NORM_WGSL, FAST_ADD_RMS_NORM_WGSL, FAST_ARGMAX_STAGE1_WGSL,
    FAST_ARGMAX_STAGE2_WGSL, FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL, FAST_DELTANET_AB_F16_WGSL,
    FAST_EMBED_SINGLE_Q4F32_WGSL, FAST_EMBED_SINGLE_WGSL, FAST_FLASH_DECODE_COMBINE_WGSL,
    FAST_FLASH_DECODE_SPLIT_WGSL, FAST_GATE_UP_ACT_F16_PORTABLE_WGSL, FAST_L2_NORM_QK_INPLACE_WGSL,
    FAST_QK_NORM_ROPE_KV_WGSL, FAST_QKV_GEMV_F16_PORTABLE_WGSL, FAST_SPLIT_QKV_KV_WGSL,
    fast_add_layer_norm_sg32_wgsl, fast_add_rms_norm_sg32_wgsl, fast_add_rms_norm_sg64_wgsl,
    fast_argmax_stage1_sg32_wgsl, fast_deltanet_ab_f16_hw_sg32_wgsl,
    fast_deltanet_qkvz_f16_hw_sg32_wgsl, fast_flash_decode_single_sg32_wgsl,
    fast_flash_decode_split_gqa2_sg32_wgsl, fast_flash_decode_split_sg32_wgsl,
    fast_gate_up_act_f16_hw_sg32_wgsl, fast_gate_up_act_f16_hw_sg64_wgsl,
    fast_gate_up_act_q4f32_sg32_wgsl, fast_gate_up_act_q4f32_sg64_wgsl,
    fast_ln_matmul_gemv_f16_hw_sg32_wgsl, fast_ln_split_qkv_gemv_f16_hw_sg32_wgsl,
    fast_norm_deltanet_ab_f16_hw_sg32_wgsl, fast_norm_dn_qkvz_f16_hw_sg32_wgsl,
    fast_norm_gate_up_act_f16_hw_sg32_wgsl, fast_norm_qkv_gemv_f16_hw_sg32_wgsl,
    fast_qk_norm_rope_kv_sg32_wgsl, fast_qkv_gemv_f16_hw_sg32_wgsl, fast_qkv_gemv_f16_hw_sg64_wgsl,
};
use crate::kernel::{CachedPipeline, bgl_storage, bgl_uniform_dynamic};
use crate::model::decoder::{
    DecoderModel, DeltaNetQkv, GatedAct, MixerLayer, MlpLayer, NormLayer, QkvProjection, UngatedAct,
};
use crate::model::qwen3::Qwen3Model;
use crate::ops::attn::SILU_K_KV_FLAGS;
use crate::ops::head_map::{HeadMap, HeadMapInput};
use crate::ops::interp::{SampleParams, SampleResult, finalize_sample_from_blocks};
use crate::ops::norm::{RmsNormMode, rms_norm_gated_kernel};
use crate::ops::route::{RouteAux, Router};
use crate::ops::shaders::{
    ADD_WGSL, MATMUL_GEMV_F16_WGSL, MATMUL_GEMV_Q4F32_WGSL, MATMUL_GEMV_WGSL, RMS_NORM_WGSL,
    SILU_MUL_WGSL,
};
use crate::ops::shaders_b::{
    CONCAT_3_WGSL, DELTANET_BETA_DECAY_WGSL, DELTANET_RULE_WGSL, GELU_MUL_WGSL, LAYER_NORM_WGSL,
    SOFTCAP_WGSL, SPLIT_Q_GATE_WGSL, SPLIT_QKV_WGSL, UNARY_ACT_WGSL,
};
use crate::ops::shaders_c::VOCAB_BLOCK_STATS_TOPK_WGSL;
use crate::ops::shaders_fast::{
    DELTANET_RULE_DK128_WGSL, DELTANET_RULE_REG_WGSL, MATMUL_GEMV_F16_VEC4_WGSL,
    MATMUL_GEMV_F32_VEC4_WGSL, RMS_NORM_VEC4_WGSL, deltanet_rule_dk128_sg32_wgsl,
    layer_norm_vec4_sg32_wgsl, matmul_gemv_f16_hw_sg32_n4_wgsl, matmul_gemv_f16_hw_sg32_wgsl,
    matmul_gemv_f16_hw_sg64_wgsl, matmul_gemv_f16_sg64_wgsl, matmul_gemv_f32_sg32_wgsl,
    matmul_gemv_f32_sg64_wgsl, matmul_gemv_q4f32_sg32_wgsl, matmul_gemv_q4f32_sg64_wgsl,
    rms_norm_vec4_sg32_wgsl, rms_norm_vec4_sg64_wgsl,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{Matrix, WeightDtype};

/// Maximum consecutive GPU-autonomous greedy decode steps encoded into a single submission.
/// Kept at 8 so each submission stays well under ~50-100 ms even on mobile GPUs.
pub const MAX_BATCH_STEPS: usize = 8;

/// Maximum KV splits allocated in `FastWorkspace` (8 for 0-barrier 1-warp SG32 Split-K,
/// 4 for portable multi-warp Split-K).
pub const FLASH_DECODE_SPLITS: u32 = 8;

/// Active KV-length cutoff below which single-pass 8-warp FlashDecoding runs (1 dispatch/layer,
/// zero `split_o`/`split_ml` writes, zero `combine` dispatch!). Above this cutoff, 0-barrier
/// 8-split Split-K + vectorized `vec4` Combine saturates all GPU cores cleanly.
const FLASH_DECODE_SINGLE_MAX_KV: u32 = 192;

#[inline]
pub(crate) fn can_use_qk_rope_sg32(ctx: &GpuContext, head_dim: usize, rotary_dim: usize) -> bool {
    ctx.can_use_subgroup_32_exact()
        && head_dim <= 256
        && head_dim.is_multiple_of(4)
        && (rotary_dim == 0
            || (rotary_dim <= 256
                && rotary_dim.is_multiple_of(8)
                && (rotary_dim / 8).is_power_of_two()))
}

// =============================================================================
// Uniform structs matching `fast/shaders.rs` and shared kernels byte-for-byte
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedSingleUniforms {
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
    dtype: u32,
    pos_offset: u32,
    has_pos: u32,
    scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulUniforms {
    m: u32,
    n_chunk: u32,
    n_total: u32,
    k: u32,
    col_offset: u32,
    has_bias: u32,
    grid_x: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkvGemvUniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateUpActUniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaNetQkvzUniforms {
    n_qkv: u32,
    n_z: u32,
    k: u32,
    wg_qkv: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormQkvGemvUniforms {
    n_q: u32,
    n_k: u32,
    n_v: u32,
    k: u32,
    wg_q: u32,
    wg_k: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormGateUpActUniforms {
    n: u32,
    k: u32,
    act_mode: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormDnQkvzUniforms {
    n_qkv: u32,
    n_z: u32,
    k: u32,
    wg_qkv: u32,
    grid_x: u32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormDeltaNetAbUniforms {
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    norm_mode: u32,
    eps: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LnSplitQkvUniforms {
    k: u32,
    n_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    has_ln_bias: u32,
    has_qkv_bias: u32,
    interleaved: u32,
    eps: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LnMatmulUniforms {
    n_chunk: u32,
    k: u32,
    col_offset: u32,
    has_ln_bias: u32,
    has_bias: u32,
    epilogue_mode: u32,
    eps: f32,
    grid_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    mode: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LayerNormUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    has_bias: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkNormRopeKvUniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    eps: f32,
    attn_scaling: f32,
    norm_mode: u32,
    flags: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplitQkvKvUniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    max_seq: u32,
    pos_offset: u32,
    mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeSplitUniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_splits: u32,
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeSingleUniforms {
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    gate_mode: u32,
    sliding_window: u32,
    pos_offset: u32,
    scale: f32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeCombineUniforms {
    n_heads: u32,
    head_dim: u32,
    n_splits: u32,
    gate_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Conv1dSplitUniforms {
    batch: u32,
    seq_len: u32,
    key_dim: u32,
    val_dim: u32,
    kernel_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct L2NormQkUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    q_scale: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaNetAbUniforms {
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BetaDecayUniforms {
    n_tokens: u32,
    n_v_heads: u32,
    beta_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaRuleUniforms {
    batch: u32,
    seq_len: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_k: u32,
    d_v: u32,
    grid_x: u32,
    n_v_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormGatedUniforms {
    num_rows: u32,
    dim: u32,
    eps: f32,
    grid_x: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxStage1Uniforms {
    vocab_size: u32,
    softcap: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxStage2Uniforms {
    step_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LenUniforms {
    len: u32,
    a: u32,
    b: u32,
    c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SoftcapUniforms {
    len: u32,
    cap: f32,
    _pad0: u32,
    _pad1: u32,
}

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

// =============================================================================
// Dynamic uniform templates & compiled dispatch descriptors
// =============================================================================

#[derive(Clone, Copy)]
enum DynTemplate {
    Embed(EmbedSingleUniforms),
    QkNormRopeKv(QkNormRopeKvUniforms),
    SplitQkvKv(SplitQkvKvUniforms),
    LnSplitQkv(LnSplitQkvUniforms),
    FlashDecodeSingle(FlashDecodeSingleUniforms),
    FlashDecodeSplit(FlashDecodeSplitUniforms),
    ArgmaxStage2,
}

#[derive(Clone, Copy)]
enum UniformSlot {
    Static(u32),
    Dynamic(usize),
}

struct CompiledDispatch {
    pipeline: Arc<CachedPipeline>,
    bind_group: wgpu::BindGroup,
    wg_x: u32,
    wg_y: u32,
    uniform: UniformSlot,
    min_kv: u32,
    max_kv: u32,
}

/// Pre-allocated zero-allocation GPU resources for `FastDecodePlan::run_sample_step_async`.
struct SampleResources {
    n_blocks: usize,
    wx: u32,
    wy: u32,
    gx: u32,
    stats_buf: OwnedBuffer,
    tvals_buf: OwnedBuffer,
    tids_buf: OwnedBuffer,
    uniform_buf: OwnedBuffer,
    staging_buf: OwnedBuffer,
    stats_pipe: Arc<CachedPipeline>,
    stats_bg: wgpu::BindGroup,
    softcap_buf: Option<OwnedBuffer>,
    _softcap_uniform: Option<OwnedBuffer>,
    softcap_pipe: Option<Arc<CachedPipeline>>,
    softcap_bg: Option<wgpu::BindGroup>,
    softcap_wx: u32,
    softcap_wy: u32,
}

impl SampleResources {
    fn new(
        ops: &Ops,
        align: usize,
        logits_buf: &wgpu::Buffer,
        vocab: usize,
        final_softcap: Option<f32>,
    ) -> Self {
        const BLOCK_COLS: usize = 2048;
        const MAX_K_BLK: usize = 256;
        let ctx = &ops.ctx;
        let n_blocks = vocab.div_ceil(BLOCK_COLS).max(1);
        let stats_buf = alloc_owned(ctx, "fast-s-stats", n_blocks * 4);
        let tvals_buf = alloc_owned(ctx, "fast-s-tvals", n_blocks * MAX_K_BLK);
        let tids_buf = alloc_owned(ctx, "fast-s-tids", n_blocks * MAX_K_BLK);

        let uniform_buf = OwnedBuffer::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fast-sample-u"),
            size: align as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let max_staging_bytes = ((n_blocks * (4 + MAX_K_BLK + MAX_K_BLK)) * 4) as u64;
        let staging_buf = ctx.create_staging_read_buffer("fast-sample-stg", max_staging_bytes);

        let (softcap_buf, _softcap_uniform, softcap_pipe, softcap_bg, softcap_wx, softcap_wy) =
            if let Some(cap) = final_softcap {
                let sc_buf = alloc_owned(ctx, "fast-s-sc", vocab);
                let sc_u_raw = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("fast-s-sc-u"),
                    size: align as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let sc_u_data = SoftcapUniforms {
                    len: vocab as u32,
                    cap,
                    _pad0: 0,
                    _pad1: 0,
                };
                ctx.queue
                    .write_buffer(&sc_u_raw, 0, bytemuck::bytes_of(&sc_u_data));
                let sc_u = OwnedBuffer::new(sc_u_raw);
                let sc_entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, false),
                ];
                let sc_pipe = ops.kernels.get_or_compile_with_layout(
                    "softcap",
                    SOFTCAP_WGSL,
                    "main",
                    &sc_entries,
                );
                let (wx, wy) = dispatch_2d(vocab, 256);
                let sc_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-s-sc-bg"),
                    layout: &sc_pipe.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &sc_u,
                                offset: 0,
                                size: NonZeroU64::new(align as u64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: logits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sc_buf.as_entire_binding(),
                        },
                    ],
                });
                (Some(sc_buf), Some(sc_u), Some(sc_pipe), Some(sc_bg), wx, wy)
            } else {
                (None, None, None, None, 0, 0)
            };

        let stats_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let (st_label, st_wgsl) = if ctx.can_use_subgroup_32_exact() {
            (
                "vocab-block-stats-topk-sg32",
                crate::ops::shaders_fast::vocab_block_stats_topk_sg32_wgsl(),
            )
        } else {
            ("vocab-block-stats-topk", VOCAB_BLOCK_STATS_TOPK_WGSL)
        };
        let stats_pipe =
            ops.kernels
                .get_or_compile_with_layout(st_label, st_wgsl, "main", &stats_entries);
        let (wx, wy, gx) = dispatch_rows(n_blocks);
        let logits_src: &wgpu::Buffer = softcap_buf.as_deref().unwrap_or(logits_buf);
        let stats_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fast-sample-bg"),
            layout: &stats_pipe.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(align as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: logits_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: stats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tvals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: tids_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            n_blocks,
            wx,
            wy,
            gx,
            stats_buf,
            tvals_buf,
            tids_buf,
            uniform_buf,
            staging_buf,
            stats_pipe,
            stats_bg,
            softcap_buf,
            _softcap_uniform,
            softcap_pipe,
            softcap_bg,
            softcap_wx,
            softcap_wy,
        }
    }
}

/// Persistent GPU scratch buffers for `B=1, T=1` fast-path decode (all destroyed on drop).
struct FastWorkspace {
    resid: OwnedBuffer,
    /// A routed model's streams: the embedding, then one per cell of layers. The sources of a
    /// router are the first `n_sources` of them.
    cells: Vec<OwnedBuffer>,
    norm_buf: OwnedBuffer,
    q_buf: OwnedBuffer,
    q_split_buf: OwnedBuffer,
    k_buf: OwnedBuffer,
    v_buf: OwnedBuffer,
    gate_buf: OwnedBuffer,
    attn_z: OwnedBuffer,
    attn_out: OwnedBuffer,
    mlp_a: OwnedBuffer,
    mlp_b: OwnedBuffer,
    mlp_act: OwnedBuffer,
    mlp_out: OwnedBuffer,
    split_o: OwnedBuffer,
    split_ml: OwnedBuffer,
    dn_qkv: OwnedBuffer,
    dn_q: OwnedBuffer,
    dn_q_map: OwnedBuffer,
    dn_k: OwnedBuffer,
    dn_v: OwnedBuffer,
    dn_a_raw: OwnedBuffer,
    dn_b_raw: OwnedBuffer,
    dn_beta: OwnedBuffer,
    dn_decay: OwnedBuffer,
    dn_o: OwnedBuffer,
    logits: OwnedBuffer,
    argmax_val: OwnedBuffer,
    argmax_idx: OwnedBuffer,
    token_slot: OwnedBuffer,
    gen_out: OwnedBuffer,
    staging_gen: OwnedBuffer,
}

/// Pre-compiled single-pass WebGPU decode graph cached on a `Session`.
pub struct FastDecodePlan {
    pub(crate) model_id: u64,
    pub(crate) vocab_size: usize,
    align: usize,
    ws: FastWorkspace,
    sample: SampleResources,
    _static_uniforms: OwnedBuffer,
    dyn_uniforms: OwnedBuffer,
    dyn_templates: Vec<DynTemplate>,
    dyn_cpu: Vec<u8>,
    /// Forward pass up through `logits` (pre-softcap when `final_softcap` is set).
    forward_ops: Vec<CompiledDispatch>,
    /// 2-stage parallel argmax ops writing to `token_slot[0]` and `gen_out[step_idx]`.
    argmax_ops: Vec<CompiledDispatch>,
}

fn alloc_owned(ctx: &GpuContext, label: &str, elems_4b: usize) -> OwnedBuffer {
    OwnedBuffer::new(ctx.create_storage_buffer(label, ((elems_4b.max(1)) * 4) as u64))
}

/// Builder helper that collects static uniforms, dynamic uniform templates, and pre-built dispatches.
struct PlanBuilder<'a> {
    ops: &'a Ops,
    align: usize,
    static_cpu: Vec<u8>,
    dyn_templates: Vec<DynTemplate>,
    pending_ops: Vec<PendingDispatch>,
}

struct PendingDispatch {
    pipeline: Arc<CachedPipeline>,
    wg_x: u32,
    wg_y: u32,
    uniform: UniformSlot,
    storage_buffers: Vec<wgpu::Buffer>, // cloned lightweight Arc handles inside wgpu::Buffer
    min_kv: u32,
    max_kv: u32,
}

impl<'a> PlanBuilder<'a> {
    fn new(ops: &'a Ops) -> Self {
        let align = (ops.ctx.limits.min_uniform_buffer_offset_alignment as usize).max(256);
        Self {
            ops,
            align,
            static_cpu: Vec::new(),
            dyn_templates: Vec::new(),
            pending_ops: Vec::new(),
        }
    }

    fn push_static<T: Pod>(&mut self, val: &T) -> UniformSlot {
        let off = self.static_cpu.len() as u32;
        let bytes = bytemuck::bytes_of(val);
        let slot_size = bytes.len().div_ceil(self.align) * self.align;
        let start = self.static_cpu.len();
        self.static_cpu.resize(start + slot_size, 0);
        self.static_cpu[start..start + bytes.len()].copy_from_slice(bytes);
        UniformSlot::Static(off)
    }

    fn push_dynamic(&mut self, tmpl: DynTemplate) -> UniformSlot {
        let idx = self.dyn_templates.len();
        self.dyn_templates.push(tmpl);
        UniformSlot::Dynamic(idx)
    }

    fn record(
        &mut self,
        pipeline: Arc<CachedPipeline>,
        wg_x: u32,
        wg_y: u32,
        uniform: UniformSlot,
        buffers: &[&wgpu::Buffer],
    ) {
        self.record_kv_range(pipeline, wg_x, wg_y, uniform, buffers, 0, u32::MAX);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_kv_range(
        &mut self,
        pipeline: Arc<CachedPipeline>,
        wg_x: u32,
        wg_y: u32,
        uniform: UniformSlot,
        buffers: &[&wgpu::Buffer],
        min_kv: u32,
        max_kv: u32,
    ) {
        if wg_x == 0 || wg_y == 0 {
            return;
        }
        self.pending_ops.push(PendingDispatch {
            pipeline,
            wg_x,
            wg_y,
            uniform,
            storage_buffers: buffers.iter().map(|b| (*b).clone()).collect(),
            min_kv,
            max_kv,
        });
    }

    fn can_fuse_epilogue_m1(&self, w: &Matrix) -> bool {
        let k_mod4 = w.cols.is_multiple_of(4);
        let has_sg32 = self.ops.ctx.can_use_subgroup_32_exact();
        let has_sg64 = self.ops.ctx.can_use_subgroup_64();
        let has_f16 = self.ops.ctx.has_shader_f16;
        match w.dtype {
            WeightDtype::F16 => k_mod4 && has_f16 && (has_sg32 || has_sg64),
            WeightDtype::F32 => k_mod4 && has_sg32,
            WeightDtype::Q4F32 => has_sg32,
        }
    }

    fn can_fuse_norm_prologue_hw(&self, d: usize) -> bool {
        self.ops.ctx.has_shader_f16
            && self.ops.ctx.can_use_subgroup_32_exact()
            && d.is_multiple_of(4)
    }

    /// Record fused `RMSNorm(resid) -> Q+K+V GEMV` (`k <= 2048`, `F16` single-chunk, `sg32`).
    #[allow(clippy::too_many_arguments)]
    fn record_norm_qkv_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        norm_w: Option<&wgpu::Buffer>,
        norm_eps: f32,
        norm_mode: RmsNormMode,
        w_q: &Matrix,
        w_k: &Matrix,
        w_v: &Matrix,
        y_q: &wgpu::Buffer,
        y_k: &wgpu::Buffer,
        y_v: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(7, false),
            bgl_storage(8, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-norm-qkv-f16-hw-sg32",
            fast_norm_qkv_gemv_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let wg_q = w_q.rows.div_ceil(8);
        let wg_k = w_k.rows.div_ceil(8);
        let wg_v = w_v.rows.div_ceil(8);
        let (wx, wy, grid_x) = dispatch_rows(wg_q + wg_k + wg_v);
        let slot = self.push_static(&NormQkvGemvUniforms {
            n_q: w_q.rows as u32,
            n_k: w_k.rows as u32,
            n_v: w_v.rows as u32,
            k: w_q.cols as u32,
            wg_q: wg_q as u32,
            wg_k: wg_k as u32,
            grid_x,
            norm_mode: norm_mode as u32,
            eps: norm_eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let nw_buf = norm_w.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                resid_buf,
                nw_buf,
                &w_q.chunks[0].buffer,
                &w_k.chunks[0].buffer,
                &w_v.chunks[0].buffer,
                y_q,
                y_k,
                y_v,
            ],
        );
    }

    /// Record fused `RMSNorm(resid) -> Gate+Up+Act GEMV` (`k <= 2048`, `F16` single-chunk, `sg32`).
    #[allow(clippy::too_many_arguments)]
    fn record_norm_gate_up_act_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        norm_w: Option<&wgpu::Buffer>,
        norm_eps: f32,
        norm_mode: RmsNormMode,
        w_gate: &Matrix,
        w_up: &Matrix,
        act: GatedAct,
        out_buf: &wgpu::Buffer,
    ) {
        let act_mode = match act {
            GatedAct::Silu => 0u32,
            GatedAct::GeluTanh => 1u32,
        };
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-norm-gate-up-f16-hw-sg32",
            fast_norm_gate_up_act_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let (wx, wy, grid_x) = dispatch_rows(w_gate.rows.div_ceil(4));
        let slot = self.push_static(&NormGateUpActUniforms {
            n: w_gate.rows as u32,
            k: w_gate.cols as u32,
            act_mode,
            grid_x,
            norm_mode: norm_mode as u32,
            eps: norm_eps,
            _pad0: 0,
            _pad1: 0,
        });
        let nw_buf = norm_w.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                resid_buf,
                nw_buf,
                &w_gate.chunks[0].buffer,
                &w_up.chunks[0].buffer,
                out_buf,
            ],
        );
    }

    /// Record fused `RMSNorm(resid) -> DeltaNet in_proj_qkv + in_proj_z` (`k <= 2048`, `F16`, `sg32`).
    #[allow(clippy::too_many_arguments)]
    fn record_norm_dn_qkvz_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        norm_w: Option<&wgpu::Buffer>,
        norm_eps: f32,
        norm_mode: RmsNormMode,
        w_qkv: &Matrix,
        w_z: &Matrix,
        y_qkv: &wgpu::Buffer,
        y_z: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
            bgl_storage(6, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-norm-dn-qkvz-f16-hw-sg32",
            fast_norm_dn_qkvz_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let wg_qkv = w_qkv.rows.div_ceil(8);
        let wg_z = w_z.rows.div_ceil(8);
        let (wx, wy, grid_x) = dispatch_rows(wg_qkv + wg_z);
        let slot = self.push_static(&NormDnQkvzUniforms {
            n_qkv: w_qkv.rows as u32,
            n_z: w_z.rows as u32,
            k: w_qkv.cols as u32,
            wg_qkv: wg_qkv as u32,
            grid_x,
            norm_mode: norm_mode as u32,
            eps: norm_eps,
            _pad0: 0,
        });
        let nw_buf = norm_w.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                resid_buf,
                nw_buf,
                &w_qkv.chunks[0].buffer,
                &w_z.chunks[0].buffer,
                y_qkv,
                y_z,
            ],
        );
    }

    /// Record fused `RMSNorm(resid) -> DeltaNet in_proj_a + in_proj_b + beta_decay` (`k <= 2048`).
    #[allow(clippy::too_many_arguments)]
    fn record_norm_deltanet_ab_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        norm_w: Option<&wgpu::Buffer>,
        norm_eps: f32,
        norm_mode: RmsNormMode,
        w_a: &Matrix,
        w_b: &Matrix,
        a_log: &wgpu::Buffer,
        dt_bias: &wgpu::Buffer,
        n_v_heads: usize,
        beta_scale: f32,
        beta_out: &wgpu::Buffer,
        decay_out: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, true),
            bgl_storage(7, false),
            bgl_storage(8, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-norm-dn-ab-f16-hw-sg32",
            fast_norm_deltanet_ab_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let slot = self.push_static(&NormDeltaNetAbUniforms {
            n_v_heads: n_v_heads as u32,
            k: w_a.cols as u32,
            beta_scale,
            norm_mode: norm_mode as u32,
            eps: norm_eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let nw_buf = norm_w.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(
            pipe,
            n_v_heads.div_ceil(4) as u32,
            1,
            slot,
            &[
                resid_buf,
                nw_buf,
                &w_a.chunks[0].buffer,
                &w_b.chunks[0].buffer,
                a_log,
                dt_bias,
                beta_out,
                decay_out,
            ],
        );
    }

    /// Record fused `LayerNorm(resid) -> c_attn -> Split QKV + KV-cache scatter` (3 passes -> 1!).
    #[allow(clippy::too_many_arguments)]
    fn record_ln_split_qkv_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        ln_w: &wgpu::Buffer,
        ln_b: Option<&wgpu::Buffer>,
        eps: f32,
        w_qkv: &Matrix,
        b_qkv: Option<&wgpu::Buffer>,
        n_heads: usize,
        head_dim: usize,
        max_seq: usize,
        interleaved: bool,
        q_out: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
            bgl_storage(7, false),
            bgl_storage(8, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-ln-split-qkv-f16-hw-sg32",
            fast_ln_split_qkv_gemv_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let n_total = 3 * n_heads * head_dim;
        let (wx, wy, grid_x) = dispatch_rows(n_total.div_ceil(8));
        let slot = self.push_dynamic(DynTemplate::LnSplitQkv(LnSplitQkvUniforms {
            k: w_qkv.cols as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            max_seq: max_seq as u32,
            pos_offset: 0,
            has_ln_bias: u32::from(ln_b.is_some()),
            has_qkv_bias: u32::from(b_qkv.is_some()),
            interleaved: u32::from(interleaved),
            eps,
            grid_x,
            _pad0: 0,
            _pad1: 0,
        }));
        let lnb_buf = ln_b.unwrap_or(&self.ops.ctx.dummy_storage);
        let bqkv_buf = b_qkv.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                resid_buf,
                ln_w,
                lnb_buf,
                &w_qkv.chunks[0].buffer,
                bqkv_buf,
                q_out,
                k_cache,
                v_cache,
            ],
        );
    }

    /// Record fused `LayerNorm(resid) -> Linear GEMV (+ bias + optional GeLU epilogue)`.
    #[allow(clippy::too_many_arguments)]
    fn record_ln_matmul_m1(
        &mut self,
        resid_buf: &wgpu::Buffer,
        ln_w: &wgpu::Buffer,
        ln_b: Option<&wgpu::Buffer>,
        eps: f32,
        w: &Matrix,
        bias: Option<&wgpu::Buffer>,
        epilogue_mode: u32,
        out_buf: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-ln-matmul-f16-hw-sg32",
            fast_ln_matmul_gemv_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let lnb_buf = ln_b.unwrap_or(&self.ops.ctx.dummy_storage);
        let b_buf = bias.unwrap_or(&self.ops.ctx.dummy_storage);
        let has_ln_bias = u32::from(ln_b.is_some());
        let has_bias = u32::from(bias.is_some());
        for chunk in &w.chunks {
            let (wx, wy, grid_x) = dispatch_rows(chunk.rows.div_ceil(8));
            if wx == 0 {
                continue;
            }
            let slot = self.push_static(&LnMatmulUniforms {
                n_chunk: chunk.rows as u32,
                k: w.cols as u32,
                col_offset: chunk.row_start as u32,
                has_ln_bias,
                has_bias,
                epilogue_mode,
                eps,
                grid_x,
            });
            self.record(
                Arc::clone(&pipe),
                wx,
                wy,
                slot,
                &[resid_buf, ln_w, lnb_buf, &chunk.buffer, b_buf, out_buf],
            );
        }
    }

    /// Record zero-barrier fused DeltaNet `in_proj_qkv` + `in_proj_z` GEMV (`F16` single-chunk, `sg32`).
    fn record_deltanet_qkvz_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        w_qkv: &Matrix,
        w_z: &Matrix,
        y_qkv: &wgpu::Buffer,
        y_z: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-dn-qkvz-f16-hw-sg32",
            fast_deltanet_qkvz_f16_hw_sg32_wgsl(),
            "main",
            &entries,
        );
        let wg_qkv = w_qkv.rows.div_ceil(8);
        let wg_z = w_z.rows.div_ceil(8);
        let (wx, wy, grid_x) = dispatch_rows(wg_qkv + wg_z);
        let slot = self.push_static(&DeltaNetQkvzUniforms {
            n_qkv: w_qkv.rows as u32,
            n_z: w_z.rows as u32,
            k: w_qkv.cols as u32,
            wg_qkv: wg_qkv as u32,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                x_buf,
                &w_qkv.chunks[0].buffer,
                &w_z.chunks[0].buffer,
                y_qkv,
                y_z,
            ],
        );
    }

    fn record_linear_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        w: &Matrix,
        bias: Option<&wgpu::Buffer>,
        out_buf: &wgpu::Buffer,
    ) -> Result<()> {
        let _ = self.record_linear_m1_epilogue(x_buf, w, bias, out_buf, 0)?;
        Ok(())
    }

    /// Record an `M == 1` linear GEMV with optional fused epilogue (`epilogue_mode`:
    /// `0` = store, `1` = residual `+=`, `2` = `gelu_erf`, `3` = `gelu_tanh`).
    /// Returns `true` if `epilogue_mode` was handled inside the GEMV kernel itself; if `false`
    /// (on portable fallback shaders when `epilogue_mode != 0`), caller runs the epilogue separately.
    fn record_linear_m1_epilogue(
        &mut self,
        x_buf: &wgpu::Buffer,
        w: &Matrix,
        bias: Option<&wgpu::Buffer>,
        out_buf: &wgpu::Buffer,
        epilogue_mode: u32,
    ) -> Result<bool> {
        let k = w.cols;
        let n_total = w.rows;
        let is_q4 = w.dtype == WeightDtype::Q4F32;
        let k_mod8 = k.is_multiple_of(8);
        let k_mod4 = k.is_multiple_of(4);
        let has_sg64 = self.ops.ctx.can_use_subgroup_64();
        let has_sg32 = self.ops.ctx.can_use_subgroup_32_exact();
        let has_f16 = self.ops.ctx.has_shader_f16;

        let (label, wgsl, rows_per_wg, supports_epilogue): (
            &'static str,
            &'static str,
            usize,
            bool,
        ) = match w.dtype {
            WeightDtype::F16 if k_mod4 && has_f16 && has_sg32 && n_total <= 2048 => (
                "matmul-gemv-f16-hw-sg32-n4",
                matmul_gemv_f16_hw_sg32_n4_wgsl(),
                4,
                true,
            ),
            WeightDtype::F16 if k_mod4 && has_f16 && has_sg32 => (
                "matmul-gemv-f16-hw-sg32",
                matmul_gemv_f16_hw_sg32_wgsl(),
                8,
                true,
            ),
            WeightDtype::F16 if k_mod4 && has_f16 && has_sg64 => (
                "matmul-gemv-f16-hw-sg64",
                matmul_gemv_f16_hw_sg64_wgsl(),
                4,
                true,
            ),
            WeightDtype::F16 if k_mod8 && has_sg64 => (
                "matmul-gemv-f16-sg64",
                matmul_gemv_f16_sg64_wgsl(),
                4,
                false,
            ),
            WeightDtype::F16 if k_mod8 => {
                ("matmul-gemv-f16-vec4", MATMUL_GEMV_F16_VEC4_WGSL, 8, false)
            }
            WeightDtype::F16 => ("matmul-gemv-f16", MATMUL_GEMV_F16_WGSL, 4, false),
            WeightDtype::F32 if k_mod4 && has_sg32 => {
                ("matmul-gemv-f32-sg32", matmul_gemv_f32_sg32_wgsl(), 8, true)
            }
            WeightDtype::F32 if k_mod4 && has_sg64 => (
                "matmul-gemv-f32-sg64",
                matmul_gemv_f32_sg64_wgsl(),
                4,
                false,
            ),
            WeightDtype::F32 if k_mod4 => {
                ("matmul-gemv-f32-vec4", MATMUL_GEMV_F32_VEC4_WGSL, 8, false)
            }
            WeightDtype::F32 => ("matmul-gemv", MATMUL_GEMV_WGSL, 4, false),
            WeightDtype::Q4F32 if has_sg32 => (
                "matmul-gemv-q4f32-sg32",
                matmul_gemv_q4f32_sg32_wgsl(),
                8,
                true,
            ),
            WeightDtype::Q4F32 if has_sg64 => (
                "matmul-gemv-q4f32-sg64",
                matmul_gemv_q4f32_sg64_wgsl(),
                4,
                false,
            ),
            WeightDtype::Q4F32 => ("matmul-gemv-q4f32", MATMUL_GEMV_Q4F32_WGSL, 4, false),
        };

        let pipe = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, true),
            ];
            self.ops
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.ops
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries)
        };

        let bias_buf = bias.unwrap_or(&self.ops.ctx.dummy_storage);
        let has_bias = u32::from(bias.is_some());
        let applied_epilogue = if supports_epilogue { epilogue_mode } else { 0 };

        for chunk in &w.chunks {
            let (wx, wy, grid_x) = dispatch_rows(chunk.rows.div_ceil(rows_per_wg));
            if wx == 0 {
                continue;
            }
            let u = MatmulUniforms {
                m: 1,
                n_chunk: chunk.rows as u32,
                n_total: n_total as u32,
                k: k as u32,
                col_offset: chunk.row_start as u32,
                has_bias,
                grid_x,
                _pad1: applied_epilogue,
            };
            let slot = self.push_static(&u);
            if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 matrix chunk missing scales buffer".into())
                })?;
                self.record(
                    Arc::clone(&pipe),
                    wx,
                    wy,
                    slot,
                    &[x_buf, &chunk.buffer, bias_buf, out_buf, scale_buf],
                );
            } else {
                self.record(
                    Arc::clone(&pipe),
                    wx,
                    wy,
                    slot,
                    &[x_buf, &chunk.buffer, bias_buf, out_buf],
                );
            }
        }
        Ok(supports_epilogue || epilogue_mode == 0)
    }

    /// Record fused Q+K+V GEMV (1 dispatch) if F16 single-chunk `k % 8 == 0` with no biases;
    /// otherwise falls back cleanly to 3 linear dispatches in the same single pass.
    #[allow(clippy::too_many_arguments)]
    fn record_qkv_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        w_q: &Matrix,
        b_q: Option<&wgpu::Buffer>,
        w_k: &Matrix,
        b_k: Option<&wgpu::Buffer>,
        w_v: &Matrix,
        b_v: Option<&wgpu::Buffer>,
        y_q: &wgpu::Buffer,
        y_k: &wgpu::Buffer,
        y_v: &wgpu::Buffer,
    ) -> Result<()> {
        let has_hw_sg = self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_64();
        let can_fuse = w_q.dtype == WeightDtype::F16
            && w_k.dtype == WeightDtype::F16
            && w_v.dtype == WeightDtype::F16
            && w_q.chunks.len() == 1
            && w_k.chunks.len() == 1
            && w_v.chunks.len() == 1
            && w_q.cols == w_k.cols
            && w_q.cols == w_v.cols
            && (if has_hw_sg {
                w_q.cols.is_multiple_of(4)
            } else {
                w_q.cols.is_multiple_of(8)
            })
            && b_q.is_none()
            && b_k.is_none()
            && b_v.is_none();

        if !can_fuse {
            self.record_linear_m1(x_buf, w_q, b_q, y_q)?;
            self.record_linear_m1(x_buf, w_k, b_k, y_k)?;
            self.record_linear_m1(x_buf, w_v, b_v, y_v)?;
            return Ok(());
        }

        let (label, wgsl, rows_per_wg) =
            if self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_32_exact() {
                ("fast-qkv-f16-hw-sg32", fast_qkv_gemv_f16_hw_sg32_wgsl(), 8)
            } else if self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_64() {
                ("fast-qkv-f16-hw-sg64", fast_qkv_gemv_f16_hw_sg64_wgsl(), 4)
            } else {
                ("fast-qkv-f16-portable", FAST_QKV_GEMV_F16_PORTABLE_WGSL, 8)
            };
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
            bgl_storage(6, false),
            bgl_storage(7, false),
        ];
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let wg_q = w_q.rows.div_ceil(rows_per_wg);
        let wg_k = w_k.rows.div_ceil(rows_per_wg);
        let wg_v = w_v.rows.div_ceil(rows_per_wg);
        let (wx, wy, grid_x) = dispatch_rows(wg_q + wg_k + wg_v);
        let u = QkvGemvUniforms {
            n_q: w_q.rows as u32,
            n_k: w_k.rows as u32,
            n_v: w_v.rows as u32,
            k: w_q.cols as u32,
            wg_q: wg_q as u32,
            wg_k: wg_k as u32,
            grid_x,
            _pad: 0,
        };
        let slot = self.push_static(&u);
        self.record(
            pipe,
            wx,
            wy,
            slot,
            &[
                x_buf,
                &w_q.chunks[0].buffer,
                &w_k.chunks[0].buffer,
                &w_v.chunks[0].buffer,
                y_q,
                y_k,
                y_v,
            ],
        );
        Ok(())
    }

    /// Record fused Gate+Up+Act GEMV (1 dispatch) when eligible, else 3 dispatches in the same pass.
    #[allow(clippy::too_many_arguments)]
    fn record_gate_up_act_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        w_gate: &Matrix,
        w_up: &Matrix,
        act: GatedAct,
        scratch_g: &wgpu::Buffer,
        scratch_u: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) -> Result<()> {
        let act_mode = match act {
            GatedAct::Silu => 0u32,
            GatedAct::GeluTanh => 1u32,
        };
        let single_chunk = w_gate.chunks.len() == 1
            && w_up.chunks.len() == 1
            && w_gate.rows == w_up.rows
            && w_gate.cols == w_up.cols
            && w_gate.dtype == w_up.dtype;

        let has_hw_sg = self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_64();
        if single_chunk
            && w_gate.dtype == WeightDtype::F16
            && (if has_hw_sg {
                w_gate.cols.is_multiple_of(4)
            } else {
                w_gate.cols.is_multiple_of(8)
            })
        {
            let (label, wgsl, rows_per_wg) =
                if self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_32_exact() {
                    (
                        "fast-gate-up-f16-hw-sg32",
                        fast_gate_up_act_f16_hw_sg32_wgsl(),
                        4,
                    )
                } else if self.ops.ctx.has_shader_f16 && self.ops.ctx.can_use_subgroup_64() {
                    (
                        "fast-gate-up-f16-hw-sg64",
                        fast_gate_up_act_f16_hw_sg64_wgsl(),
                        2,
                    )
                } else {
                    (
                        "fast-gate-up-f16-portable",
                        FAST_GATE_UP_ACT_F16_PORTABLE_WGSL,
                        4,
                    )
                };
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            let pipe = self
                .ops
                .kernels
                .get_or_compile_with_layout(label, wgsl, "main", &entries);
            let (wx, wy, grid_x) = dispatch_rows(w_gate.rows.div_ceil(rows_per_wg));
            let u = GateUpActUniforms {
                n: w_gate.rows as u32,
                k: w_gate.cols as u32,
                act_mode,
                grid_x,
            };
            let slot = self.push_static(&u);
            self.record(
                pipe,
                wx,
                wy,
                slot,
                &[
                    x_buf,
                    &w_gate.chunks[0].buffer,
                    &w_up.chunks[0].buffer,
                    out_buf,
                ],
            );
            return Ok(());
        }

        if single_chunk && w_gate.dtype == WeightDtype::Q4F32 && self.ops.ctx.can_use_subgroup_64()
        {
            let sg = w_gate.chunks[0].scales.as_ref().ok_or_else(|| {
                MelatoninError::WeightLoad("Q4F32 gate_proj missing scales".into())
            })?;
            let su = w_up.chunks[0]
                .scales
                .as_ref()
                .ok_or_else(|| MelatoninError::WeightLoad("Q4F32 up_proj missing scales".into()))?;
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
            ];
            let (q4_label, q4_wgsl, rows_per_wg) = if self.ops.ctx.can_use_subgroup_32_exact() {
                (
                    "fast-gate-up-q4f32-sg32",
                    fast_gate_up_act_q4f32_sg32_wgsl(),
                    4,
                )
            } else {
                (
                    "fast-gate-up-q4f32-sg64",
                    fast_gate_up_act_q4f32_sg64_wgsl(),
                    2,
                )
            };
            let pipe = self
                .ops
                .kernels
                .get_or_compile_with_layout(q4_label, q4_wgsl, "main", &entries);
            let (wx, wy, grid_x) = dispatch_rows(w_gate.rows.div_ceil(rows_per_wg));
            let u = GateUpActUniforms {
                n: w_gate.rows as u32,
                k: w_gate.cols as u32,
                act_mode,
                grid_x,
            };
            let slot = self.push_static(&u);
            self.record(
                pipe,
                wx,
                wy,
                slot,
                &[
                    x_buf,
                    &w_gate.chunks[0].buffer,
                    sg,
                    &w_up.chunks[0].buffer,
                    su,
                    out_buf,
                ],
            );
            return Ok(());
        }

        // Fallback: separate gate + up + act_mul in the same single ComputePass
        self.record_linear_m1(x_buf, w_gate, None, scratch_g)?;
        self.record_linear_m1(x_buf, w_up, None, scratch_u)?;
        let (wx, wy) = dispatch_2d(w_gate.rows, 256);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        match act {
            GatedAct::Silu => {
                let pipe = self.ops.kernels.get_or_compile_with_layout(
                    "silu-mul",
                    SILU_MUL_WGSL,
                    "main",
                    &entries,
                );
                let slot = self.push_static(&LenUniforms {
                    len: w_gate.rows as u32,
                    a: 0,
                    b: 0,
                    c: 0,
                });
                self.record(pipe, wx, wy, slot, &[scratch_g, scratch_u, out_buf]);
            }
            GatedAct::GeluTanh => {
                let pipe = self.ops.kernels.get_or_compile_with_layout(
                    "gelu-mul",
                    GELU_MUL_WGSL,
                    "main",
                    &entries,
                );
                let slot = self.push_static(&LenUniforms {
                    len: w_gate.rows as u32,
                    a: 1,
                    b: 0,
                    c: 0,
                });
                self.record(pipe, wx, wy, slot, &[scratch_g, scratch_u, out_buf]);
            }
        }
        Ok(())
    }

    fn record_rms_norm_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        weight: Option<&wgpu::Buffer>,
        dim: usize,
        eps: f32,
        mode: RmsNormMode,
        out_buf: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let (label, wgsl) = if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_32_exact() {
            ("rms-norm-vec4-sg32", rms_norm_vec4_sg32_wgsl())
        } else if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_64() {
            ("rms-norm-vec4-sg64", rms_norm_vec4_sg64_wgsl())
        } else if dim.is_multiple_of(4) {
            ("rms-norm-vec4", RMS_NORM_VEC4_WGSL)
        } else {
            ("rms-norm", RMS_NORM_WGSL)
        };
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let u = RmsNormUniforms {
            num_rows: 1,
            dim: dim as u32,
            eps,
            mode: mode as u32,
            grid_x: 1,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let slot = self.push_static(&u);
        let w_buf = weight.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(pipe, 1, 1, slot, &[x_buf, w_buf, out_buf]);
    }

    fn record_layer_norm_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        weight: &wgpu::Buffer,
        bias: Option<&wgpu::Buffer>,
        dim: usize,
        eps: f32,
        out_buf: &wgpu::Buffer,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let (ln_label, ln_wgsl) =
            if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_32_exact() {
                ("layer-norm-vec4-sg32", layer_norm_vec4_sg32_wgsl())
            } else {
                ("layer-norm", LAYER_NORM_WGSL)
            };
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(ln_label, ln_wgsl, "main", &entries);
        let u = LayerNormUniforms {
            num_rows: 1,
            dim: dim as u32,
            eps,
            has_bias: u32::from(bias.is_some()),
            grid_x: 1,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let slot = self.push_static(&u);
        let b_buf = bias.unwrap_or(&self.ops.ctx.dummy_storage);
        self.record(pipe, 1, 1, slot, &[x_buf, weight, b_buf, out_buf]);
    }

    fn record_norm_layer_m1(
        &mut self,
        norm: &NormLayer,
        x_buf: &wgpu::Buffer,
        dim: usize,
        out_buf: &wgpu::Buffer,
    ) {
        match norm {
            NormLayer::Rms { weight, eps, mode } => {
                self.record_rms_norm_m1(
                    x_buf,
                    weight.as_ref().map(|t| t.buffer()),
                    dim,
                    *eps,
                    *mode,
                    out_buf,
                );
            }
            NormLayer::LayerNorm { weight, bias, eps } => {
                self.record_layer_norm_m1(
                    x_buf,
                    weight.buffer(),
                    bias.as_ref().map(|t| t.buffer()),
                    dim,
                    *eps,
                    out_buf,
                );
            }
        }
    }

    /// Record fused in-place `resid += delta; out = norm(resid)` (1 dispatch instead of 2!).
    /// Requires `dim % 4 == 0` (guaranteed by `compile_qwen3` / `compile_decoder`).
    fn record_add_and_norm_m1(
        &mut self,
        norm: &NormLayer,
        resid_buf: &wgpu::Buffer,
        delta_buf: &wgpu::Buffer,
        dim: usize,
        out_buf: &wgpu::Buffer,
    ) {
        debug_assert!(dim.is_multiple_of(4));
        match norm {
            NormLayer::Rms { weight, eps, mode } => {
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, false),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ];
                let (label, wgsl) = if self.ops.ctx.can_use_subgroup_32_exact() {
                    ("fast-add-rms-norm-sg32", fast_add_rms_norm_sg32_wgsl())
                } else if self.ops.ctx.can_use_subgroup_64() {
                    ("fast-add-rms-norm-sg64", fast_add_rms_norm_sg64_wgsl())
                } else {
                    ("fast-add-rms-norm", FAST_ADD_RMS_NORM_WGSL)
                };
                let pipe = self
                    .ops
                    .kernels
                    .get_or_compile_with_layout(label, wgsl, "main", &entries);
                let u = RmsNormUniforms {
                    num_rows: 1,
                    dim: dim as u32,
                    eps: *eps,
                    mode: *mode as u32,
                    grid_x: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let slot = self.push_static(&u);
                let w_buf = weight
                    .as_ref()
                    .map(|t| t.buffer())
                    .unwrap_or(&self.ops.ctx.dummy_storage);
                self.record(pipe, 1, 1, slot, &[resid_buf, delta_buf, w_buf, out_buf]);
            }
            NormLayer::LayerNorm { weight, bias, eps } => {
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, false),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                    bgl_storage(5, false),
                ];
                let (ln_label, ln_wgsl) = if self.ops.ctx.can_use_subgroup_32_exact() {
                    ("fast-add-layer-norm-sg32", fast_add_layer_norm_sg32_wgsl())
                } else {
                    ("fast-add-layer-norm", FAST_ADD_LAYER_NORM_WGSL)
                };
                let pipe = self
                    .ops
                    .kernels
                    .get_or_compile_with_layout(ln_label, ln_wgsl, "main", &entries);
                let u = LayerNormUniforms {
                    num_rows: 1,
                    dim: dim as u32,
                    eps: *eps,
                    has_bias: u32::from(bias.is_some()),
                    grid_x: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let slot = self.push_static(&u);
                let b_buf = bias
                    .as_ref()
                    .map(|t| t.buffer())
                    .unwrap_or(&self.ops.ctx.dummy_storage);
                self.record(
                    pipe,
                    1,
                    1,
                    slot,
                    &[resid_buf, delta_buf, weight.buffer(), b_buf, out_buf],
                );
            }
        }
    }

    fn record_add_out(
        &mut self,
        a_buf: &wgpu::Buffer,
        b_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        len: usize,
    ) {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout("add", ADD_WGSL, "main", &entries);
        let (wx, wy) = dispatch_2d(len, 256);
        let slot = self.push_static(&LenUniforms {
            len: len as u32,
            a: 0,
            b: 0,
            c: 0,
        });
        self.record(pipe, wx, wy, slot, &[a_buf, b_buf, out_buf]);
    }

    /// `to += x @ w`, by way of `spare` where the kernel for `w` cannot add in place.
    fn record_linear_add_m1(
        &mut self,
        x_buf: &wgpu::Buffer,
        w: &Matrix,
        bias: Option<&wgpu::Buffer>,
        to: &wgpu::Buffer,
        spare: &wgpu::Buffer,
    ) -> Result<()> {
        if self.can_fuse_epilogue_m1(w) {
            self.record_linear_m1_epilogue(x_buf, w, bias, to, 1)?;
            return Ok(());
        }
        self.record_linear_m1(x_buf, w, bias, spare)?;
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "fast-add-into",
            FAST_ADD_INTO_WGSL,
            "main",
            &entries,
        );
        let (wx, wy) = dispatch_2d(w.rows, 256);
        let slot = self.push_static(&LenUniforms {
            len: w.rows as u32,
            a: 0,
            b: 0,
            c: 0,
        });
        self.record(pipe, wx, wy, slot, &[to, spare]);
        Ok(())
    }

    /// What a routed sublayer reads: the router's mixture of the first streams after its norm.
    fn record_route_m1(&mut self, cells: &[OwnedBuffer], router: &Router, out_buf: &wgpu::Buffer) {
        let buffers: Vec<&wgpu::Buffer> = cells[..router.n_sources]
            .iter()
            .map(|cell| &**cell)
            .chain([router.packed.buffer(), out_buf])
            .collect();
        let slot = self.push_static(&router.uniforms(1, 1));
        let pipe = router.pipeline(self.ops, RouteAux::Only);
        self.record(pipe, 1, 1, slot, &buffers);
    }

    fn record_head_map_m1(
        &mut self,
        q_buf: &wgpu::Buffer,
        map: &HeadMap,
        input: HeadMapInput<'_>,
        out_buf: &wgpu::Buffer,
    ) {
        let (wx, wy, grid_x) = dispatch_rows(map.n_heads);
        let slot = self.push_static(&input.uniforms(1, map, grid_x));
        let weight = input.weight(&self.ops.ctx);
        let pipe = map.pipeline(self.ops);
        self.record(pipe, wx, wy, slot, &[q_buf, map.buffer(), weight, out_buf]);
    }

    fn record_embed_single(
        &mut self,
        token_slot: &wgpu::Buffer,
        embed: &Matrix,
        wpe: Option<&wgpu::Buffer>,
        scale: f32,
        out_buf: &wgpu::Buffer,
    ) -> Result<()> {
        let dim = embed.cols;
        let (wx, wy) = dispatch_2d(dim, 256);
        let is_q4 = embed.dtype == WeightDtype::Q4F32;
        let has_pos = u32::from(wpe.is_some());
        let wpe_buf = wpe.unwrap_or(&self.ops.ctx.dummy_storage);

        let pipe = if is_q4 {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
            ];
            self.ops.kernels.get_or_compile_with_layout(
                "fast-embed-single-q4f32",
                FAST_EMBED_SINGLE_Q4F32_WGSL,
                "main",
                &entries,
            )
        } else {
            let entries = [
                bgl_uniform_dynamic(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ];
            self.ops.kernels.get_or_compile_with_layout(
                "fast-embed-single",
                FAST_EMBED_SINGLE_WGSL,
                "main",
                &entries,
            )
        };

        let dtype_code = u32::from(embed.dtype == WeightDtype::F16);
        for chunk in &embed.chunks {
            let u = EmbedSingleUniforms {
                dim: dim as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
                dtype: dtype_code,
                pos_offset: 0,
                has_pos,
                scale,
                _pad: 0,
            };
            let slot = if has_pos != 0 {
                self.push_dynamic(DynTemplate::Embed(u))
            } else {
                self.push_static(&u)
            };
            if is_q4 {
                let scale_buf = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 embed chunk missing scales".into())
                })?;
                self.record(
                    Arc::clone(&pipe),
                    wx,
                    wy,
                    slot,
                    &[token_slot, &chunk.buffer, scale_buf, wpe_buf, out_buf],
                );
            } else {
                self.record(
                    Arc::clone(&pipe),
                    wx,
                    wy,
                    slot,
                    &[token_slot, &chunk.buffer, wpe_buf, out_buf],
                );
            }
        }
        Ok(())
    }

    fn build_uniform_buffers(&mut self) -> (OwnedBuffer, OwnedBuffer) {
        let static_size = self.static_cpu.len().max(self.align) as u64;
        let static_raw = self.ops.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fast-static-uniforms"),
            size: static_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !self.static_cpu.is_empty() {
            self.ops
                .ctx
                .queue
                .write_buffer(&static_raw, 0, &self.static_cpu);
        }

        let dyn_slots = self.dyn_templates.len().max(1);
        let dyn_size = (dyn_slots * MAX_BATCH_STEPS * self.align) as u64;
        let dyn_raw = self.ops.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fast-dyn-uniforms"),
            size: dyn_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (OwnedBuffer::new(static_raw), OwnedBuffer::new(dyn_raw))
    }

    fn materialize_ops(
        ops: &Ops,
        align: usize,
        static_buf: &wgpu::Buffer,
        dyn_buf: &wgpu::Buffer,
        pending: Vec<PendingDispatch>,
    ) -> Vec<CompiledDispatch> {
        let mut out = Vec::with_capacity(pending.len());
        let bind_size = NonZeroU64::new(align as u64);
        for p in pending {
            let u_buf = match p.uniform {
                UniformSlot::Static(_) => static_buf,
                UniformSlot::Dynamic(_) => dyn_buf,
            };
            let mut entries = Vec::with_capacity(1 + p.storage_buffers.len());
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: u_buf,
                    offset: 0,
                    size: bind_size,
                }),
            });
            for (i, sb) in p.storage_buffers.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: (i + 1) as u32,
                    resource: sb.as_entire_binding(),
                });
            }
            let bg = ops
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("fast-decode-bg"),
                    layout: &p.pipeline.bind_group_layout,
                    entries: &entries,
                });
            out.push(CompiledDispatch {
                pipeline: p.pipeline,
                bind_group: bg,
                wg_x: p.wg_x,
                wg_y: p.wg_y,
                uniform: p.uniform,
                min_kv: p.min_kv,
                max_kv: p.max_kv,
            });
        }
        out
    }
}

fn alloc_workspace_for_qwen3(ctx: &GpuContext, m: &Qwen3Model) -> FastWorkspace {
    let info = m.info();
    let d = info.hidden_size;
    let ff = info.intermediate_size;
    let q_dim = info.num_attention_heads * info.head_dim;
    let kv_dim = info.num_key_value_heads * info.head_dim;
    let split_o_elems = info.num_attention_heads * (FLASH_DECODE_SPLITS as usize) * info.head_dim;
    let split_ml_elems = info.num_attention_heads * (FLASH_DECODE_SPLITS as usize) * 2;
    FastWorkspace {
        resid: alloc_owned(ctx, "fast-resid", d),
        cells: Vec::new(),
        norm_buf: alloc_owned(ctx, "fast-norm", d),
        q_buf: alloc_owned(ctx, "fast-q", q_dim),
        q_split_buf: alloc_owned(ctx, "fast-q-split", 1),
        k_buf: alloc_owned(ctx, "fast-k", kv_dim),
        v_buf: alloc_owned(ctx, "fast-v", kv_dim),
        gate_buf: alloc_owned(ctx, "fast-gate", 1),
        attn_z: alloc_owned(ctx, "fast-attn-z", q_dim),
        attn_out: alloc_owned(ctx, "fast-attn-out", d),
        mlp_a: alloc_owned(ctx, "fast-mlp-a", ff),
        mlp_b: alloc_owned(ctx, "fast-mlp-b", ff),
        mlp_act: alloc_owned(ctx, "fast-mlp-act", ff),
        mlp_out: alloc_owned(ctx, "fast-mlp-out", d),
        split_o: alloc_owned(ctx, "fast-split-o", split_o_elems),
        split_ml: alloc_owned(ctx, "fast-split-ml", split_ml_elems),
        dn_qkv: alloc_owned(ctx, "fast-dn-qkv", 1),
        dn_q: alloc_owned(ctx, "fast-dn-q", 1),
        dn_q_map: alloc_owned(ctx, "fast-dn-q-map", 1),
        dn_k: alloc_owned(ctx, "fast-dn-k", 1),
        dn_v: alloc_owned(ctx, "fast-dn-v", 1),
        dn_a_raw: alloc_owned(ctx, "fast-dn-a", 1),
        dn_b_raw: alloc_owned(ctx, "fast-dn-b", 1),
        dn_beta: alloc_owned(ctx, "fast-dn-beta", 1),
        dn_decay: alloc_owned(ctx, "fast-dn-decay", 1),
        dn_o: alloc_owned(ctx, "fast-dn-o", 1),
        logits: alloc_owned(ctx, "fast-logits", info.vocab_size),
        argmax_val: alloc_owned(ctx, "fast-argmax-val", 64),
        argmax_idx: alloc_owned(ctx, "fast-argmax-idx", 64),
        token_slot: alloc_owned(ctx, "fast-tok-slot", 1),
        gen_out: alloc_owned(ctx, "fast-gen-out", MAX_BATCH_STEPS),
        staging_gen: ctx.create_staging_read_buffer("fast-gen-stg", (MAX_BATCH_STEPS * 4) as u64),
    }
}

fn alloc_workspace_for_decoder(ctx: &GpuContext, m: &DecoderModel) -> FastWorkspace {
    let info = m.info();
    let d = info.hidden_size;
    let mut max_q = info.num_attention_heads * info.head_dim;
    let mut max_q_split = 1usize;
    let mut max_kv = info.num_key_value_heads * info.head_dim;
    let mut max_gate = 1usize;
    let mut max_attn_z = max_q;
    let mut max_split_o = 1usize;
    let mut max_split_ml = 1usize;
    let mut max_inter = info.intermediate_size.max(1);
    let mut max_dn_qkv = 1usize;
    let mut max_dn_qk = 1usize;
    let mut max_dn_q_map = 1usize;
    let mut max_dn_v = 1usize;
    let mut max_dn_hv = 1usize;

    for blk in &m.blocks {
        match &blk.mixer {
            MixerLayer::SoftmaxAttn(a) => {
                let q_w = a.n_heads * a.head_dim;
                let kv_w = a.n_kv_heads * a.head_dim;
                match &a.qkv {
                    QkvProjection::Separate { q_has_gate, .. } => {
                        max_q = max_q.max(if *q_has_gate { 2 * q_w } else { q_w });
                        if *q_has_gate {
                            max_q_split = max_q_split.max(q_w);
                            max_gate = max_gate.max(q_w);
                        }
                    }
                    QkvProjection::Fused { .. } => {
                        max_q = max_q.max(3 * q_w);
                        max_q_split = max_q_split.max(q_w);
                    }
                }
                if let Some(gate) = &a.attn_gate {
                    max_gate = max_gate.max(gate.rows);
                }
                if a.q_map.is_some() {
                    max_q_split = max_q_split.max(q_w);
                }
                max_kv = max_kv.max(kv_w);
                max_attn_z = max_attn_z.max(q_w);
                max_split_o =
                    max_split_o.max(a.n_heads * (FLASH_DECODE_SPLITS as usize) * a.head_dim);
                max_split_ml = max_split_ml.max(a.n_heads * (FLASH_DECODE_SPLITS as usize) * 2);
            }
            MixerLayer::GatedDeltaNet(dn) => {
                let kd = dn.n_k_heads * dn.d_k;
                let vd = dn.n_v_heads * dn.d_v;
                max_dn_qkv = max_dn_qkv.max(2 * kd + vd);
                max_dn_qk = max_dn_qk.max(kd);
                if dn.q_map.is_some() {
                    max_dn_q_map = max_dn_q_map.max(kd);
                }
                max_dn_v = max_dn_v.max(vd);
                max_dn_hv = max_dn_hv.max(dn.n_v_heads);
                max_gate = max_gate.max(vd);
                max_attn_z = max_attn_z.max(vd);
            }
        }
        match &blk.mlp {
            MlpLayer::DenseGated { inter_dim, .. } | MlpLayer::DenseUngated { inter_dim, .. } => {
                max_inter = max_inter.max(*inter_dim);
            }
            MlpLayer::SparseMoe(_) => {}
        }
    }

    FastWorkspace {
        resid: alloc_owned(ctx, "fast-resid", d),
        cells: (0..m.routing.as_ref().map_or(0, |r| r.readout.n_sources))
            .map(|_| alloc_owned(ctx, "fast-cell", d))
            .collect(),
        norm_buf: alloc_owned(ctx, "fast-norm", d),
        q_buf: alloc_owned(ctx, "fast-q", max_q),
        q_split_buf: alloc_owned(ctx, "fast-q-split", max_q_split),
        k_buf: alloc_owned(ctx, "fast-k", max_kv),
        v_buf: alloc_owned(ctx, "fast-v", max_kv),
        gate_buf: alloc_owned(ctx, "fast-gate", max_gate),
        attn_z: alloc_owned(ctx, "fast-attn-z", max_attn_z),
        attn_out: alloc_owned(ctx, "fast-attn-out", d),
        mlp_a: alloc_owned(ctx, "fast-mlp-a", max_inter),
        mlp_b: alloc_owned(ctx, "fast-mlp-b", max_inter),
        mlp_act: alloc_owned(ctx, "fast-mlp-act", max_inter),
        mlp_out: alloc_owned(ctx, "fast-mlp-out", d),
        split_o: alloc_owned(ctx, "fast-split-o", max_split_o),
        split_ml: alloc_owned(ctx, "fast-split-ml", max_split_ml),
        dn_qkv: alloc_owned(ctx, "fast-dn-qkv", max_dn_qkv),
        dn_q: alloc_owned(ctx, "fast-dn-q", max_dn_qk),
        dn_q_map: alloc_owned(ctx, "fast-dn-q-map", max_dn_q_map),
        dn_k: alloc_owned(ctx, "fast-dn-k", max_dn_qk),
        dn_v: alloc_owned(ctx, "fast-dn-v", max_dn_v),
        dn_a_raw: alloc_owned(ctx, "fast-dn-a", max_dn_hv),
        dn_b_raw: alloc_owned(ctx, "fast-dn-b", max_dn_hv),
        dn_beta: alloc_owned(ctx, "fast-dn-beta", max_dn_hv),
        dn_decay: alloc_owned(ctx, "fast-dn-decay", max_dn_hv),
        dn_o: alloc_owned(ctx, "fast-dn-o", max_dn_v),
        logits: alloc_owned(ctx, "fast-logits", info.vocab_size),
        argmax_val: alloc_owned(ctx, "fast-argmax-val", 64),
        argmax_idx: alloc_owned(ctx, "fast-argmax-idx", 64),
        token_slot: alloc_owned(ctx, "fast-tok-slot", 1),
        gen_out: alloc_owned(ctx, "fast-gen-out", MAX_BATCH_STEPS),
        staging_gen: ctx.create_staging_read_buffer("fast-gen-stg", (MAX_BATCH_STEPS * 4) as u64),
    }
}

impl FastDecodePlan {
    /// Compile a zero-allocation, single-ComputePass decode plan for `Qwen3Model` + `Session`.
    pub fn compile_qwen3(m: &Qwen3Model, session: &Session) -> Result<Option<Self>> {
        let info = m.info();
        if session.batch_size != 1
            || info.head_dim > 256
            || !info.head_dim.is_multiple_of(4)
            || !info.hidden_size.is_multiple_of(4)
        {
            return Ok(None);
        }

        let ws = alloc_workspace_for_qwen3(&m.ops.ctx, m);
        let mut b = PlanBuilder::new(&m.ops);
        let d = info.hidden_size;
        let eps = m.config.rms_norm_eps;
        let n_heads = info.num_attention_heads;
        let n_kv_heads = info.num_key_value_heads;
        let head_dim = info.head_dim;
        let scale = (head_dim as f32).powf(-0.5);

        // 1. Embed token_slot[0] -> ws.resid
        b.record_embed_single(&ws.token_slot, &m.embed_tokens, None, 1.0, &ws.resid)?;

        let can_norm_hw = b.can_fuse_norm_prologue_hw(d);
        let layer_can_norm_qkv = |l: usize| -> bool {
            let layer = &m.layers[l];
            can_norm_hw
                && layer.q_proj.dtype == WeightDtype::F16
                && layer.k_proj.dtype == WeightDtype::F16
                && layer.v_proj.dtype == WeightDtype::F16
                && layer.q_proj.chunks.len() == 1
                && layer.k_proj.chunks.len() == 1
                && layer.v_proj.chunks.len() == 1
                && layer.q_bias.is_none()
                && layer.k_bias.is_none()
                && layer.v_bias.is_none()
        };
        let layer_can_norm_mlp = |l: usize| -> bool {
            let layer = &m.layers[l];
            can_norm_hw
                && layer.gate_proj.dtype == WeightDtype::F16
                && layer.up_proj.dtype == WeightDtype::F16
                && layer.gate_proj.chunks.len() == 1
                && layer.up_proj.chunks.len() == 1
                && layer.gate_proj.rows == layer.up_proj.rows
        };

        // 2. Layer 0 ln1: skip when Layer 0 fuses RMSNorm directly inside QKV GEMV!
        let mut norm_buf_ready = false;
        if !m.layers.is_empty() && !layer_can_norm_qkv(0) {
            b.record_rms_norm_m1(
                &ws.resid,
                Some(m.layers[0].input_layernorm.buffer()),
                d,
                eps,
                RmsNormMode::Standard,
                &ws.norm_buf,
            );
            norm_buf_ready = true;
        }

        let qk_rope_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, true),
            bgl_storage(7, false),
            bgl_storage(8, false),
        ];
        let use_qk_sg32 = can_use_qk_rope_sg32(&m.ops.ctx, head_dim, head_dim);
        let qk_rope_pipe = if use_qk_sg32 {
            m.ops.kernels.get_or_compile_with_layout(
                "fast-qk-norm-rope-kv-sg32",
                fast_qk_norm_rope_kv_sg32_wgsl(),
                "main",
                &qk_rope_entries,
            )
        } else {
            m.ops.kernels.get_or_compile_with_layout(
                "fast-qk-norm-rope-kv",
                FAST_QK_NORM_ROPE_KV_WGSL,
                "main",
                &qk_rope_entries,
            )
        };

        let single_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let single_pipe = if m.ops.ctx.can_use_subgroup_32_exact() {
            Some(m.ops.kernels.get_or_compile_with_layout(
                "fast-flash-decode-single-sg32",
                fast_flash_decode_single_sg32_wgsl(),
                "main",
                &single_entries,
            ))
        } else {
            None
        };

        let split_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ];
        let use_split_gqa2 = m.ops.ctx.can_use_subgroup_32_exact()
            && head_dim > 64
            && head_dim <= 128
            && n_heads >= 16
            && n_kv_heads > 0
            && (n_heads / n_kv_heads) >= 2
            && (n_heads / n_kv_heads).is_multiple_of(2);
        let (sp_label, sp_wgsl, sp_wx) = if use_split_gqa2 {
            (
                "fast-flash-decode-split-gqa2-sg32",
                fast_flash_decode_split_gqa2_sg32_wgsl(),
                (n_heads / 2) as u32,
            )
        } else if m.ops.ctx.can_use_subgroup_32_exact() {
            (
                "fast-flash-decode-split-sg32",
                fast_flash_decode_split_sg32_wgsl(),
                n_heads as u32,
            )
        } else {
            (
                "fast-flash-decode-split",
                FAST_FLASH_DECODE_SPLIT_WGSL,
                n_heads as u32,
            )
        };
        let split_pipe =
            m.ops
                .kernels
                .get_or_compile_with_layout(sp_label, sp_wgsl, "main", &split_entries);

        let comb_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let comb_pipe = m.ops.kernels.get_or_compile_with_layout(
            "fast-flash-decode-combine",
            FAST_FLASH_DECODE_COMBINE_WGSL,
            "main",
            &comb_entries,
        );

        let n_splits = if m.ops.ctx.can_use_subgroup_32_exact() {
            FLASH_DECODE_SPLITS
        } else {
            4
        };
        let n_layers = m.layers.len();
        for (l, layer) in m.layers.iter().enumerate() {
            // Fused [RMSNorm +] QKV GEMV
            if !norm_buf_ready && layer_can_norm_qkv(l) {
                b.record_norm_qkv_m1(
                    &ws.resid,
                    Some(layer.input_layernorm.buffer()),
                    eps,
                    RmsNormMode::Standard,
                    &layer.q_proj,
                    &layer.k_proj,
                    &layer.v_proj,
                    &ws.q_buf,
                    &ws.k_buf,
                    &ws.v_buf,
                );
            } else {
                if !norm_buf_ready {
                    b.record_rms_norm_m1(
                        &ws.resid,
                        Some(layer.input_layernorm.buffer()),
                        d,
                        eps,
                        RmsNormMode::Standard,
                        &ws.norm_buf,
                    );
                }
                b.record_qkv_m1(
                    &ws.norm_buf,
                    &layer.q_proj,
                    layer.q_bias.as_ref().map(|t| t.buffer()),
                    &layer.k_proj,
                    layer.k_bias.as_ref().map(|t| t.buffer()),
                    &layer.v_proj,
                    layer.v_bias.as_ref().map(|t| t.buffer()),
                    &ws.q_buf,
                    &ws.k_buf,
                    &ws.v_buf,
                )?;
            }

            // Fused Q-norm + K-norm + RoPE(Q,K) + KV cache scatter (5 passes -> 1!)
            let kv = session
                .kv_layer(l)
                .ok_or_else(|| MelatoninError::Config(format!("missing KV cache layer {l}")))?;
            let qkr_wgs = if use_qk_sg32 {
                (n_heads + n_kv_heads).div_ceil(4)
            } else {
                n_heads + n_kv_heads
            };
            let (qkr_wx, qkr_wy, qkr_gx) = dispatch_rows(qkr_wgs);
            let qkr_slot = b.push_dynamic(DynTemplate::QkNormRopeKv(QkNormRopeKvUniforms {
                batch: 1,
                seq_len: 1,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                rotary_dim: head_dim as u32,
                max_seq: kv.max_seq as u32,
                pos_offset: 0,
                eps,
                attn_scaling: 1.0,
                norm_mode: 0,
                flags: 1 | 2 | 4, // q_norm + k_norm + rope
                grid_x: qkr_gx,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }));
            b.record(
                Arc::clone(&qk_rope_pipe),
                qkr_wx,
                qkr_wy,
                qkr_slot,
                &[
                    &ws.q_buf,
                    &ws.k_buf,
                    &ws.v_buf,
                    layer.q_norm.buffer(),
                    layer.k_norm.buffer(),
                    m.inv_freq.buffer(),
                    kv.k.buffer(),
                    kv.v.buffer(),
                ],
            );

            // Adaptive FlashDecoding: 1-dispatch Single-Pass for active_kv <= FLASH_DECODE_SINGLE_MAX_KV,
            // GQA-2 Split-K + Combine for longer contexts!
            let (sp_min_kv, sp_max_kv) = if let Some(ref sp_one) = single_pipe {
                let s_slot =
                    b.push_dynamic(DynTemplate::FlashDecodeSingle(FlashDecodeSingleUniforms {
                        total_kv: 1,
                        max_seq: kv.max_seq as u32,
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv_heads as u32,
                        head_dim: head_dim as u32,
                        gate_mode: 0,
                        sliding_window: kv.sliding_window.unwrap_or(0) as u32,
                        pos_offset: 0,
                        scale,
                        softcap: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                    }));
                b.record_kv_range(
                    Arc::clone(sp_one),
                    n_heads as u32,
                    1,
                    s_slot,
                    &[
                        &ws.q_buf,
                        kv.k.buffer(),
                        kv.v.buffer(),
                        &m.ops.ctx.dummy_storage,
                        &ws.attn_z,
                    ],
                    0,
                    FLASH_DECODE_SINGLE_MAX_KV,
                );
                (FLASH_DECODE_SINGLE_MAX_KV + 1, u32::MAX)
            } else {
                (0, u32::MAX)
            };
            let sp_slot = b.push_dynamic(DynTemplate::FlashDecodeSplit(FlashDecodeSplitUniforms {
                total_kv: 1,
                max_seq: kv.max_seq as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                n_splits,
                sliding_window: kv.sliding_window.unwrap_or(0) as u32,
                pos_offset: 0,
                scale,
                softcap: 0.0,
                _pad0: 0,
                _pad1: 0,
            }));
            b.record_kv_range(
                Arc::clone(&split_pipe),
                sp_wx,
                n_splits,
                sp_slot,
                &[
                    &ws.q_buf,
                    kv.k.buffer(),
                    kv.v.buffer(),
                    &ws.split_o,
                    &ws.split_ml,
                ],
                sp_min_kv,
                sp_max_kv,
            );
            let comb_slot = b.push_static(&FlashDecodeCombineUniforms {
                n_heads: n_heads as u32,
                head_dim: head_dim as u32,
                n_splits,
                gate_mode: 0,
            });
            b.record_kv_range(
                Arc::clone(&comb_pipe),
                n_heads as u32,
                1,
                comb_slot,
                &[
                    &ws.split_o,
                    &ws.split_ml,
                    &m.ops.ctx.dummy_storage,
                    &ws.attn_z,
                ],
                sp_min_kv,
                sp_max_kv,
            );

            // o_proj (+ optional fused residual add directly into ws.resid -> fused norm-gate-up!)
            if layer_can_norm_mlp(l) && b.can_fuse_epilogue_m1(&layer.o_proj) {
                let _ = b.record_linear_m1_epilogue(
                    &ws.attn_z,
                    &layer.o_proj,
                    layer.o_bias.as_ref().map(|t| t.buffer()),
                    &ws.resid,
                    1,
                )?;
                b.record_norm_gate_up_act_m1(
                    &ws.resid,
                    Some(layer.post_attention_layernorm.buffer()),
                    eps,
                    RmsNormMode::Standard,
                    &layer.gate_proj,
                    &layer.up_proj,
                    GatedAct::Silu,
                    &ws.mlp_act,
                );
            } else {
                b.record_linear_m1(
                    &ws.attn_z,
                    &layer.o_proj,
                    layer.o_bias.as_ref().map(|t| t.buffer()),
                    &ws.attn_out,
                )?;
                let ln2 = NormLayer::Rms {
                    weight: Some(layer.post_attention_layernorm.clone()),
                    eps,
                    mode: RmsNormMode::Standard,
                };
                b.record_add_and_norm_m1(&ln2, &ws.resid, &ws.attn_out, d, &ws.norm_buf);
                b.record_gate_up_act_m1(
                    &ws.norm_buf,
                    &layer.gate_proj,
                    &layer.up_proj,
                    GatedAct::Silu,
                    &ws.mlp_a,
                    &ws.mlp_b,
                    &ws.mlp_act,
                )?;
            }

            // down_proj (+ optional fused residual add directly into ws.resid when next layer fuses ln1!)
            if l + 1 < n_layers
                && layer_can_norm_qkv(l + 1)
                && b.can_fuse_epilogue_m1(&layer.down_proj)
            {
                let _ =
                    b.record_linear_m1_epilogue(&ws.mlp_act, &layer.down_proj, None, &ws.resid, 1)?;
                norm_buf_ready = false;
            } else {
                b.record_linear_m1(&ws.mlp_act, &layer.down_proj, None, &ws.mlp_out)?;
                let next_norm_w = if l + 1 < n_layers {
                    &m.layers[l + 1].input_layernorm
                } else {
                    &m.norm
                };
                let next_norm = NormLayer::Rms {
                    weight: Some(next_norm_w.clone()),
                    eps,
                    mode: RmsNormMode::Standard,
                };
                b.record_add_and_norm_m1(&next_norm, &ws.resid, &ws.mlp_out, d, &ws.norm_buf);
                norm_buf_ready = true;
            }
        }

        // If final norm wasn't already fused into ws.norm_buf (e.g. 0-layer test model)
        if !norm_buf_ready {
            b.record_rms_norm_m1(
                &ws.resid,
                Some(m.norm.buffer()),
                d,
                eps,
                RmsNormMode::Standard,
                &ws.norm_buf,
            );
        }

        // lm_head -> ws.logits
        b.record_linear_m1(&ws.norm_buf, &m.lm_head, None, &ws.logits)?;

        // Argmax stage 1 + stage 2 (stored separately so logits/sampling can skip argmax)
        let forward_count = b.pending_ops.len();
        Self::append_argmax_ops(&mut b, &ws, info.vocab_size, None);

        let (static_buf, dyn_buf) = b.build_uniform_buffers();
        let mut all_ops =
            PlanBuilder::materialize_ops(&m.ops, b.align, &static_buf, &dyn_buf, b.pending_ops);
        let argmax_ops = all_ops.split_off(forward_count);
        let dyn_cpu = vec![0u8; b.dyn_templates.len().max(1) * MAX_BATCH_STEPS * b.align];

        let sample = SampleResources::new(&m.ops, b.align, &ws.logits, info.vocab_size, None);

        Ok(Some(Self {
            model_id: m.unique_id,
            vocab_size: info.vocab_size,
            align: b.align,
            ws,
            sample,
            _static_uniforms: static_buf,
            dyn_uniforms: dyn_buf,
            dyn_templates: b.dyn_templates,
            dyn_cpu,
            forward_ops: all_ops,
            argmax_ops,
        }))
    }

    /// Compile a zero-allocation, single-ComputePass decode plan for `DecoderModel` + `Session`
    /// (supports Qwen3.5, GPT-2, GPT-NeoX, Gemma 3, OLMo 3, Olmicro; returns `Ok(None)` for
    /// exotic configs like SparseMoE / Gemma 4 PLE / full-width QK-norm, which use fast prefill).
    pub fn compile_decoder(m: &DecoderModel, session: &Session) -> Result<Option<Self>> {
        let info = m.info();
        if session.batch_size != 1
            || m.ple.is_some()
            || (m.routing.is_some() && !m.routes_plainly())
            || !info.hidden_size.is_multiple_of(4)
        {
            return Ok(None);
        }
        for blk in &m.blocks {
            if blk.ple.is_some() || blk.layer_scalar.is_some() {
                return Ok(None);
            }
            if matches!(blk.mlp, MlpLayer::SparseMoe(_)) {
                return Ok(None);
            }
            match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => {
                    if a.head_dim > 256 || !a.head_dim.is_multiple_of(4) {
                        return Ok(None);
                    }
                    if a.kv_shared_source.is_some() {
                        return Ok(None);
                    }
                    if a.qk_silu || a.q_map.is_some() {
                        if a.fused_bilinear().is_none() {
                            return Ok(None);
                        }
                        continue;
                    }
                    if let Some((n, full_w)) = &a.q_norm
                        && (*full_w || !matches!(n, NormLayer::Rms { .. }))
                    {
                        return Ok(None);
                    }
                    if let Some((n, full_w)) = &a.k_norm
                        && (*full_w || !matches!(n, NormLayer::Rms { .. }))
                    {
                        return Ok(None);
                    }
                    if let (
                        Some((
                            NormLayer::Rms {
                                eps: qe, mode: qm, ..
                            },
                            _,
                        )),
                        Some((
                            NormLayer::Rms {
                                eps: ke, mode: km, ..
                            },
                            _,
                        )),
                    ) = (&a.q_norm, &a.k_norm)
                        && (qe.to_bits() != ke.to_bits() || qm != km)
                    {
                        return Ok(None);
                    }
                    if let Some(vn) = &a.v_norm {
                        let NormLayer::Rms {
                            mode: RmsNormMode::Weightless,
                            eps: ve,
                            ..
                        } = vn
                        else {
                            return Ok(None);
                        };
                        if let Some((NormLayer::Rms { eps: qe, .. }, _)) = &a.q_norm
                            && ve.to_bits() != qe.to_bits()
                        {
                            return Ok(None);
                        }
                    }
                    if matches!(a.qkv, QkvProjection::Fused { .. })
                        && (a.q_norm.is_some() || a.k_norm.is_some() || a.v_norm.is_some())
                    {
                        return Ok(None);
                    }
                }
                MixerLayer::GatedDeltaNet(dn) => {
                    if dn.conv_kernel_size == 0 || dn.conv_kernel_size > 8 || dn.d_k > 128 {
                        return Ok(None);
                    }
                }
            }
        }

        let ws = alloc_workspace_for_decoder(&m.ops.ctx, m);
        let mut b = PlanBuilder::new(&m.ops);
        let d = info.hidden_size;

        // 1. Embed (+ optional scale + optional learned pos_embed + optional norm) -> ws.resid,
        //    or the first of a routed model's streams
        let embed_to: &wgpu::Buffer = if m.routing.is_some() {
            &ws.cells[0]
        } else if m.embed_norm.is_some() {
            &ws.mlp_out
        } else {
            &ws.resid
        };
        b.record_embed_single(
            &ws.token_slot,
            &m.embed_tokens,
            m.pos_embed.as_ref().map(|t| t.buffer()),
            m.embed_scale.unwrap_or(1.0),
            embed_to,
        )?;
        if let Some(norm) = &m.embed_norm {
            b.record_norm_layer_m1(norm, embed_to, d, &ws.resid);
        }

        // Pipelines reused across layers
        let qk_rope_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, true),
            bgl_storage(6, true),
            bgl_storage(7, false),
            bgl_storage(8, false),
        ];
        let qk_rope_pipe = m.ops.kernels.get_or_compile_with_layout(
            "fast-qk-norm-rope-kv",
            FAST_QK_NORM_ROPE_KV_WGSL,
            "main",
            &qk_rope_entries,
        );
        let qk_rope_sg32_pipe = if m.ops.ctx.can_use_subgroup_32_exact() {
            Some(m.ops.kernels.get_or_compile_with_layout(
                "fast-qk-norm-rope-kv-sg32",
                fast_qk_norm_rope_kv_sg32_wgsl(),
                "main",
                &qk_rope_entries,
            ))
        } else {
            None
        };
        let split_qkv_kv_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let split_qkv_kv_pipe = m.ops.kernels.get_or_compile_with_layout(
            "fast-split-qkv-kv",
            FAST_SPLIT_QKV_KV_WGSL,
            "main",
            &split_qkv_kv_entries,
        );
        let single_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let single_pipe = if m.ops.ctx.can_use_subgroup_32_exact() {
            Some(m.ops.kernels.get_or_compile_with_layout(
                "fast-flash-decode-single-sg32",
                fast_flash_decode_single_sg32_wgsl(),
                "main",
                &single_entries,
            ))
        } else {
            None
        };
        let split_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_storage(5, false),
        ];
        let (sp_label, sp_wgsl) = if m.ops.ctx.can_use_subgroup_32_exact() {
            (
                "fast-flash-decode-split-sg32",
                fast_flash_decode_split_sg32_wgsl(),
            )
        } else {
            ("fast-flash-decode-split", FAST_FLASH_DECODE_SPLIT_WGSL)
        };
        let split_pipe =
            m.ops
                .kernels
                .get_or_compile_with_layout(sp_label, sp_wgsl, "main", &split_entries);
        let split_gqa2_pipe = if m.ops.ctx.can_use_subgroup_32_exact() {
            Some(m.ops.kernels.get_or_compile_with_layout(
                "fast-flash-decode-split-gqa2-sg32",
                fast_flash_decode_split_gqa2_sg32_wgsl(),
                "main",
                &split_entries,
            ))
        } else {
            None
        };
        let comb_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let comb_pipe = m.ops.kernels.get_or_compile_with_layout(
            "fast-flash-decode-combine",
            FAST_FLASH_DECODE_COMBINE_WGSL,
            "main",
            &comb_entries,
        );

        let can_norm_hw = b.can_fuse_norm_prologue_hw(d);
        let block_can_fuse_n1 = |blk: &crate::model::decoder::DecoderBlock| -> bool {
            if !can_norm_hw {
                return false;
            }
            match (&blk.n1, &blk.mixer) {
                (Some(NormLayer::LayerNorm { .. }), MixerLayer::SoftmaxAttn(a)) => {
                    a.rope.is_none()
                        && a.attn_gate.is_none()
                        && matches!(
                            &a.qkv,
                            QkvProjection::Fused { qkv_proj, .. }
                                if qkv_proj.dtype == WeightDtype::F16
                                    && qkv_proj.chunks.len() == 1
                        )
                }
                (Some(NormLayer::Rms { .. }), MixerLayer::SoftmaxAttn(a)) => {
                    a.attn_gate.is_none()
                        && matches!(
                            &a.qkv,
                            QkvProjection::Separate {
                                q_proj,
                                q_bias: None,
                                k_proj: Some(kp),
                                k_bias: None,
                                v_proj: Some(vp),
                                v_bias: None,
                                k_eq_v: false,
                                ..
                            } if q_proj.dtype == WeightDtype::F16
                                && kp.dtype == WeightDtype::F16
                                && vp.dtype == WeightDtype::F16
                                && q_proj.chunks.len() == 1
                                && kp.chunks.len() == 1
                                && vp.chunks.len() == 1
                        )
                }
                (Some(NormLayer::Rms { .. }), MixerLayer::GatedDeltaNet(dn)) => {
                    matches!(
                        &dn.qkv,
                        DeltaNetQkv::Fused(w)
                            if w.dtype == WeightDtype::F16
                                && w.chunks.len() == 1
                                && dn.in_proj_z.dtype == WeightDtype::F16
                                && dn.in_proj_z.chunks.len() == 1
                                && dn.in_proj_a.dtype == WeightDtype::F16
                                && dn.in_proj_a.chunks.len() == 1
                                && dn.in_proj_b.dtype == WeightDtype::F16
                                && dn.in_proj_b.chunks.len() == 1
                    )
                }
                _ => false,
            }
        };
        let block_can_fuse_n2 = |blk: &crate::model::decoder::DecoderBlock| -> bool {
            if !can_norm_hw || blk.parallel_residual || blk.post1.is_some() {
                return false;
            }
            match (&blk.n2, &blk.mlp) {
                (
                    Some(NormLayer::Rms { .. }),
                    MlpLayer::DenseGated {
                        gate_proj, up_proj, ..
                    },
                ) => {
                    gate_proj.dtype == WeightDtype::F16
                        && up_proj.dtype == WeightDtype::F16
                        && gate_proj.chunks.len() == 1
                        && up_proj.chunks.len() == 1
                        && gate_proj.rows == up_proj.rows
                }
                (Some(NormLayer::LayerNorm { .. }), MlpLayer::DenseUngated { fc_proj, .. }) => {
                    fc_proj.dtype == WeightDtype::F16
                }
                _ => false,
            }
        };
        let mixer_fuses_n1: Vec<bool> = m.blocks.iter().map(block_can_fuse_n1).collect();

        // Track whether `ws.norm_buf` already holds the normalized input for the current block's n1
        let mut norm_buf_ready = false;
        let n_blocks = m.blocks.len();
        let n_splits = if m.ops.ctx.can_use_subgroup_32_exact() {
            FLASH_DECODE_SPLITS
        } else {
            4
        };

        for (l, blk) in m.blocks.iter().enumerate() {
            // The stream a routed model's layer adds to, which nothing has written where a cell opens.
            let cell: Option<(&wgpu::Buffer, bool)> = m.routing.as_ref().map(|r| {
                let running = &ws.cells[1 + l / r.cell_layers];
                (&**running, l.is_multiple_of(r.cell_layers))
            });
            let fuse_n1 = cell.is_none() && !norm_buf_ready && mixer_fuses_n1[l];
            let fuse_n2 = cell.is_none() && block_can_fuse_n2(blk);
            let mixer_o_proj: &Matrix = match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => &a.o_proj,
                MixerLayer::GatedDeltaNet(dn) => &dn.out_proj,
            };
            let fuse_mixer_resid_add = fuse_n2 && b.can_fuse_epilogue_m1(mixer_o_proj);

            // Prepare mixer input (`ws.norm_buf` if n1 present and not fused into mixer prologue)
            let mixer_in: &wgpu::Buffer = if let Some(r) = &m.routing {
                match (&r.attn[l], &blk.n1) {
                    (Some(router), _) => b.record_route_m1(&ws.cells, router, &ws.norm_buf),
                    (None, Some(n1)) => b.record_norm_layer_m1(n1, &ws.cells[0], d, &ws.norm_buf),
                    (None, None) => return Ok(None),
                }
                &ws.norm_buf
            } else if fuse_n1 {
                &ws.resid
            } else if let Some(n1) = &blk.n1 {
                if !norm_buf_ready {
                    b.record_norm_layer_m1(n1, &ws.resid, d, &ws.norm_buf);
                }
                &ws.norm_buf
            } else {
                &ws.resid
            };
            norm_buf_ready = false;

            // Run mixer -> `ws.resid` (in-place += when `fuse_mixer_resid_add`) else `ws.attn_out`
            match &blk.mixer {
                MixerLayer::SoftmaxAttn(a) => {
                    let kv = session.kv_layer(l).ok_or_else(|| {
                        MelatoninError::Config(format!("missing KV cache for layer {l}"))
                    })?;
                    let mut gate_mode = 0u32;

                    let q_for_attn: &wgpu::Buffer = match &a.qkv {
                        QkvProjection::Separate {
                            q_proj,
                            q_bias,
                            k_proj,
                            k_bias,
                            v_proj,
                            v_bias,
                            q_has_gate,
                            k_eq_v,
                        } => {
                            let kp = k_proj.as_ref().expect("k_proj present");
                            if *k_eq_v {
                                b.record_linear_m1(
                                    mixer_in,
                                    q_proj,
                                    q_bias.as_ref().map(|t| t.buffer()),
                                    &ws.q_buf,
                                )?;
                                b.record_linear_m1(
                                    mixer_in,
                                    kp,
                                    k_bias.as_ref().map(|t| t.buffer()),
                                    &ws.k_buf,
                                )?;
                            } else {
                                let vp = v_proj.as_ref().expect("v_proj present");
                                if fuse_n1 {
                                    let Some(NormLayer::Rms { weight, eps, mode }) = &blk.n1 else {
                                        unreachable!();
                                    };
                                    b.record_norm_qkv_m1(
                                        &ws.resid,
                                        weight.as_ref().map(|t| t.buffer()),
                                        *eps,
                                        *mode,
                                        q_proj,
                                        kp,
                                        vp,
                                        &ws.q_buf,
                                        &ws.k_buf,
                                        &ws.v_buf,
                                    );
                                } else {
                                    b.record_qkv_m1(
                                        mixer_in,
                                        q_proj,
                                        q_bias.as_ref().map(|t| t.buffer()),
                                        kp,
                                        k_bias.as_ref().map(|t| t.buffer()),
                                        vp,
                                        v_bias.as_ref().map(|t| t.buffer()),
                                        &ws.q_buf,
                                        &ws.k_buf,
                                        &ws.v_buf,
                                    )?;
                                }
                            }

                            let q_active: &wgpu::Buffer = if *q_has_gate {
                                gate_mode = 1;
                                let sg_entries = [
                                    bgl_uniform_dynamic(0),
                                    bgl_storage(1, true),
                                    bgl_storage(2, false),
                                    bgl_storage(3, false),
                                ];
                                let sg_pipe = m.ops.kernels.get_or_compile_with_layout(
                                    "split-q-gate",
                                    SPLIT_Q_GATE_WGSL,
                                    "main",
                                    &sg_entries,
                                );
                                let (wx, wy) = dispatch_2d(a.n_heads * a.head_dim, 256);
                                let slot = b.push_static(&LenUniforms {
                                    len: a.n_heads as u32,
                                    a: a.head_dim as u32,
                                    b: 0,
                                    c: 0,
                                });
                                b.record(
                                    sg_pipe,
                                    wx,
                                    wy,
                                    slot,
                                    &[&ws.q_buf, &ws.q_split_buf, &ws.gate_buf],
                                );
                                &ws.q_split_buf
                            } else {
                                &ws.q_buf
                            };

                            if let Some((map, q_input, k_eps)) = a.fused_bilinear() {
                                // SiLU + weightless norm of K, scattered with V; then the queries' map
                                let use_sg32 = qk_rope_sg32_pipe.is_some()
                                    && can_use_qk_rope_sg32(&m.ops.ctx, a.head_dim, 0);
                                let (wx, wy, grid_x) = dispatch_rows(if use_sg32 {
                                    a.n_kv_heads.div_ceil(4)
                                } else {
                                    a.n_kv_heads
                                });
                                let slot = b.push_dynamic(DynTemplate::QkNormRopeKv(
                                    QkNormRopeKvUniforms {
                                        batch: 1,
                                        seq_len: 1,
                                        n_heads: a.n_kv_heads as u32,
                                        n_kv_heads: a.n_kv_heads as u32,
                                        head_dim: a.head_dim as u32,
                                        max_seq: kv.max_seq as u32,
                                        eps: k_eps,
                                        attn_scaling: 1.0,
                                        norm_mode: RmsNormMode::Weightless as u32,
                                        flags: SILU_K_KV_FLAGS,
                                        grid_x,
                                        ..Zeroable::zeroed()
                                    },
                                ));
                                let dummy = &m.ops.ctx.dummy_storage;
                                b.record(
                                    Arc::clone(match &qk_rope_sg32_pipe {
                                        Some(pipe) if use_sg32 => pipe,
                                        _ => &qk_rope_pipe,
                                    }),
                                    wx,
                                    wy,
                                    slot,
                                    &[
                                        &m.ops.ctx.dummy_storage_rw,
                                        &ws.k_buf,
                                        &ws.v_buf,
                                        dummy,
                                        dummy,
                                        dummy,
                                        kv.k.buffer(),
                                        kv.v.buffer(),
                                    ],
                                );
                                b.record_head_map_m1(q_active, map, q_input, &ws.q_split_buf);
                                &ws.q_split_buf
                            } else {
                                // Fused QK-Norm + RoPE + KV-cache scatter
                                let mut flags = 0u32;
                                let mut norm_eps = 1e-6f32;
                                let mut norm_mode = 0u32;
                                let q_nw = match &a.q_norm {
                                    Some((NormLayer::Rms { weight, eps, mode }, _)) => {
                                        flags |= 1;
                                        norm_eps = *eps;
                                        norm_mode = *mode as u32;
                                        weight
                                            .as_ref()
                                            .map(|t| t.buffer())
                                            .unwrap_or(&m.ops.ctx.dummy_storage)
                                    }
                                    _ => &m.ops.ctx.dummy_storage,
                                };
                                let k_nw = match &a.k_norm {
                                    Some((NormLayer::Rms { weight, eps, mode }, _)) => {
                                        flags |= 2;
                                        norm_eps = *eps;
                                        norm_mode = *mode as u32;
                                        weight
                                            .as_ref()
                                            .map(|t| t.buffer())
                                            .unwrap_or(&m.ops.ctx.dummy_storage)
                                    }
                                    _ => &m.ops.ctx.dummy_storage,
                                };
                                if a.v_norm.is_some() {
                                    flags |= 8;
                                }
                                if *k_eq_v {
                                    flags |= 32;
                                }
                                let (inv_freq_buf, rotary_dim, attn_scaling) = match &a.rope {
                                    Some(rc) => {
                                        flags |= 4;
                                        (
                                            rc.inv_freq.buffer(),
                                            rc.rotary_dim as u32,
                                            rc.attn_scaling,
                                        )
                                    }
                                    None => (&m.ops.ctx.dummy_storage, 0u32, 1.0f32),
                                };
                                let use_qk_sg32 = qk_rope_sg32_pipe.is_some()
                                    && can_use_qk_rope_sg32(
                                        &m.ops.ctx,
                                        a.head_dim,
                                        rotary_dim as usize,
                                    );
                                let qkr_wgs = if use_qk_sg32 {
                                    (a.n_heads + a.n_kv_heads).div_ceil(4)
                                } else {
                                    a.n_heads + a.n_kv_heads
                                };
                                let (qkr_wx, qkr_wy, qkr_gx) = dispatch_rows(qkr_wgs);
                                let qkr_slot = b.push_dynamic(DynTemplate::QkNormRopeKv(
                                    QkNormRopeKvUniforms {
                                        batch: 1,
                                        seq_len: 1,
                                        n_heads: a.n_heads as u32,
                                        n_kv_heads: a.n_kv_heads as u32,
                                        head_dim: a.head_dim as u32,
                                        rotary_dim,
                                        max_seq: kv.max_seq as u32,
                                        pos_offset: 0,
                                        eps: norm_eps,
                                        attn_scaling,
                                        norm_mode,
                                        flags,
                                        grid_x: qkr_gx,
                                        _pad0: 0,
                                        _pad1: 0,
                                        _pad2: 0,
                                    },
                                ));
                                let qkr_p = if use_qk_sg32 {
                                    Arc::clone(qk_rope_sg32_pipe.as_ref().unwrap())
                                } else {
                                    Arc::clone(&qk_rope_pipe)
                                };
                                b.record(
                                    qkr_p,
                                    qkr_wx,
                                    qkr_wy,
                                    qkr_slot,
                                    &[
                                        q_active,
                                        &ws.k_buf,
                                        &ws.v_buf,
                                        q_nw,
                                        k_nw,
                                        inv_freq_buf,
                                        kv.k.buffer(),
                                        kv.v.buffer(),
                                    ],
                                );
                                q_active
                            }
                        }
                        QkvProjection::Fused {
                            qkv_proj,
                            qkv_bias,
                            interleaved,
                        } => {
                            if fuse_n1 {
                                // GPT-2 mega-fusion: LayerNorm + c_attn + split_qkv_kv in 1 dispatch!
                                let Some(NormLayer::LayerNorm { weight, bias, eps }) = &blk.n1
                                else {
                                    unreachable!();
                                };
                                b.record_ln_split_qkv_m1(
                                    &ws.resid,
                                    weight.buffer(),
                                    bias.as_ref().map(|t| t.buffer()),
                                    *eps,
                                    qkv_proj,
                                    qkv_bias.as_ref().map(|t| t.buffer()),
                                    a.n_heads,
                                    a.head_dim,
                                    kv.max_seq,
                                    *interleaved,
                                    &ws.q_split_buf,
                                    kv.k.buffer(),
                                    kv.v.buffer(),
                                );
                            } else {
                                b.record_linear_m1(
                                    mixer_in,
                                    qkv_proj,
                                    qkv_bias.as_ref().map(|t| t.buffer()),
                                    &ws.q_buf,
                                )?;
                                if let Some(rc) = &a.rope {
                                    // GPT-NeoX: split QKV -> fused RoPE + KV scatter
                                    let sq_entries = [
                                        bgl_uniform_dynamic(0),
                                        bgl_storage(1, true),
                                        bgl_storage(2, false),
                                        bgl_storage(3, false),
                                        bgl_storage(4, false),
                                    ];
                                    let sq_pipe = m.ops.kernels.get_or_compile_with_layout(
                                        "split-qkv",
                                        SPLIT_QKV_WGSL,
                                        "main",
                                        &sq_entries,
                                    );
                                    let (wx, wy) = dispatch_2d(a.n_heads * a.head_dim, 256);
                                    let slot = b.push_static(&LenUniforms {
                                        len: 1,
                                        a: a.n_heads as u32,
                                        b: a.head_dim as u32,
                                        c: u32::from(!*interleaved),
                                    });
                                    b.record(
                                        sq_pipe,
                                        wx,
                                        wy,
                                        slot,
                                        &[&ws.q_buf, &ws.q_split_buf, &ws.k_buf, &ws.v_buf],
                                    );
                                    let use_qk_sg32 = qk_rope_sg32_pipe.is_some()
                                        && can_use_qk_rope_sg32(
                                            &m.ops.ctx,
                                            a.head_dim,
                                            rc.rotary_dim,
                                        );
                                    let qkr_wgs = if use_qk_sg32 {
                                        (a.n_heads + a.n_kv_heads).div_ceil(4)
                                    } else {
                                        a.n_heads + a.n_kv_heads
                                    };
                                    let (qkr_wx, qkr_wy, qkr_gx) = dispatch_rows(qkr_wgs);
                                    let qkr_slot = b.push_dynamic(DynTemplate::QkNormRopeKv(
                                        QkNormRopeKvUniforms {
                                            batch: 1,
                                            seq_len: 1,
                                            n_heads: a.n_heads as u32,
                                            n_kv_heads: a.n_kv_heads as u32,
                                            head_dim: a.head_dim as u32,
                                            rotary_dim: rc.rotary_dim as u32,
                                            max_seq: kv.max_seq as u32,
                                            pos_offset: 0,
                                            eps: 1e-6,
                                            attn_scaling: rc.attn_scaling,
                                            norm_mode: 0,
                                            flags: 4, // rope only
                                            grid_x: qkr_gx,
                                            _pad0: 0,
                                            _pad1: 0,
                                            _pad2: 0,
                                        },
                                    ));
                                    let qkr_p = if use_qk_sg32 {
                                        Arc::clone(qk_rope_sg32_pipe.as_ref().unwrap())
                                    } else {
                                        Arc::clone(&qk_rope_pipe)
                                    };
                                    b.record(
                                        qkr_p,
                                        qkr_wx,
                                        qkr_wy,
                                        qkr_slot,
                                        &[
                                            &ws.q_split_buf,
                                            &ws.k_buf,
                                            &ws.v_buf,
                                            &m.ops.ctx.dummy_storage,
                                            &m.ops.ctx.dummy_storage,
                                            rc.inv_freq.buffer(),
                                            kv.k.buffer(),
                                            kv.v.buffer(),
                                        ],
                                    );
                                } else {
                                    // GPT-2 fallback: fused split QKV + direct scatter to KV cache
                                    let (wx, wy) = dispatch_2d(a.n_heads * a.head_dim, 256);
                                    let slot = b.push_dynamic(DynTemplate::SplitQkvKv(
                                        SplitQkvKvUniforms {
                                            batch: 1,
                                            seq_len: 1,
                                            n_heads: a.n_heads as u32,
                                            head_dim: a.head_dim as u32,
                                            max_seq: kv.max_seq as u32,
                                            pos_offset: 0,
                                            mode: u32::from(!*interleaved),
                                            _pad: 0,
                                        },
                                    ));
                                    b.record(
                                        Arc::clone(&split_qkv_kv_pipe),
                                        wx,
                                        wy,
                                        slot,
                                        &[&ws.q_buf, &ws.q_split_buf, kv.k.buffer(), kv.v.buffer()],
                                    );
                                }
                            }
                            &ws.q_split_buf
                        }
                    };

                    if let Some(ag) = &a.attn_gate {
                        gate_mode = if ag.rows == a.n_heads { 2 } else { 1 };
                        b.record_linear_m1(mixer_in, ag, None, &ws.gate_buf)?;
                    }

                    // Adaptive FlashDecoding (1-dispatch Single-Pass for active_kv <= FLASH_DECODE_SINGLE_MAX_KV,
                    // GQA-2 Split-K + Combine for longer contexts; both fuse sigmoid(gate)!)
                    let gate_src: &wgpu::Buffer = if gate_mode != 0 {
                        &ws.gate_buf
                    } else {
                        &m.ops.ctx.dummy_storage
                    };
                    let (sp_min_kv, sp_max_kv) = if let Some(ref sp_one) = single_pipe {
                        let s_slot = b.push_dynamic(DynTemplate::FlashDecodeSingle(
                            FlashDecodeSingleUniforms {
                                total_kv: 1,
                                max_seq: kv.max_seq as u32,
                                n_heads: a.n_heads as u32,
                                n_kv_heads: a.n_kv_heads as u32,
                                head_dim: a.head_dim as u32,
                                gate_mode,
                                sliding_window: kv.sliding_window.unwrap_or(0) as u32,
                                pos_offset: 0,
                                scale: a.scale,
                                softcap: a.softcap.unwrap_or(0.0),
                                _pad0: 0,
                                _pad1: 0,
                            },
                        ));
                        b.record_kv_range(
                            Arc::clone(sp_one),
                            a.n_heads as u32,
                            1,
                            s_slot,
                            &[
                                q_for_attn,
                                kv.k.buffer(),
                                kv.v.buffer(),
                                gate_src,
                                &ws.attn_z,
                            ],
                            0,
                            FLASH_DECODE_SINGLE_MAX_KV,
                        );
                        (FLASH_DECODE_SINGLE_MAX_KV + 1, u32::MAX)
                    } else {
                        (0, u32::MAX)
                    };
                    let sp_slot =
                        b.push_dynamic(DynTemplate::FlashDecodeSplit(FlashDecodeSplitUniforms {
                            total_kv: 1,
                            max_seq: kv.max_seq as u32,
                            n_heads: a.n_heads as u32,
                            n_kv_heads: a.n_kv_heads as u32,
                            head_dim: a.head_dim as u32,
                            n_splits,
                            sliding_window: kv.sliding_window.unwrap_or(0) as u32,
                            pos_offset: 0,
                            scale: a.scale,
                            softcap: a.softcap.unwrap_or(0.0),
                            _pad0: 0,
                            _pad1: 0,
                        }));
                    let use_gqa2 = split_gqa2_pipe.is_some()
                        && a.head_dim > 64
                        && a.head_dim <= 128
                        && a.n_heads >= 16
                        && a.n_kv_heads > 0
                        && (a.n_heads / a.n_kv_heads) >= 2
                        && (a.n_heads / a.n_kv_heads).is_multiple_of(2);
                    let (sp_pipe_use, sp_wx_use) = if use_gqa2 {
                        (
                            Arc::clone(split_gqa2_pipe.as_ref().unwrap()),
                            (a.n_heads / 2) as u32,
                        )
                    } else {
                        (Arc::clone(&split_pipe), a.n_heads as u32)
                    };
                    b.record_kv_range(
                        sp_pipe_use,
                        sp_wx_use,
                        n_splits,
                        sp_slot,
                        &[
                            q_for_attn,
                            kv.k.buffer(),
                            kv.v.buffer(),
                            &ws.split_o,
                            &ws.split_ml,
                        ],
                        sp_min_kv,
                        sp_max_kv,
                    );
                    let comb_slot = b.push_static(&FlashDecodeCombineUniforms {
                        n_heads: a.n_heads as u32,
                        head_dim: a.head_dim as u32,
                        n_splits,
                        gate_mode,
                    });
                    b.record_kv_range(
                        Arc::clone(&comb_pipe),
                        a.n_heads as u32,
                        1,
                        comb_slot,
                        &[&ws.split_o, &ws.split_ml, gate_src, &ws.attn_z],
                        sp_min_kv,
                        sp_max_kv,
                    );

                    // o_proj -> ws.resid (+=) when MLP fuses n2, else ws.attn_out
                    if let Some((to, opens)) = cell {
                        let bias = a.o_bias.as_ref().map(|t| t.buffer());
                        if opens {
                            b.record_linear_m1(&ws.attn_z, &a.o_proj, bias, to)?;
                        } else {
                            b.record_linear_add_m1(&ws.attn_z, &a.o_proj, bias, to, &ws.attn_out)?;
                        }
                    } else if fuse_mixer_resid_add {
                        let _ = b.record_linear_m1_epilogue(
                            &ws.attn_z,
                            &a.o_proj,
                            a.o_bias.as_ref().map(|t| t.buffer()),
                            &ws.resid,
                            1,
                        )?;
                    } else {
                        b.record_linear_m1(
                            &ws.attn_z,
                            &a.o_proj,
                            a.o_bias.as_ref().map(|t| t.buffer()),
                            &ws.attn_out,
                        )?;
                    }
                }
                MixerLayer::GatedDeltaNet(dn) => {
                    let rc = session.recurrent_layer(l).ok_or_else(|| {
                        MelatoninError::Config(format!("missing DeltaNet cache layer {l}"))
                    })?;
                    let key_dim = dn.n_k_heads * dn.d_k;
                    let val_dim = dn.n_v_heads * dn.d_v;
                    let conv_dim = 2 * key_dim + val_dim;

                    let fused_qkvz = fuse_n1
                        || matches!(&dn.qkv, DeltaNetQkv::Fused(w)
                            if m.ops.ctx.has_shader_f16
                                && m.ops.ctx.can_use_subgroup_32_exact()
                                && w.dtype == WeightDtype::F16
                                && dn.in_proj_z.dtype == WeightDtype::F16
                                && w.chunks.len() == 1
                                && dn.in_proj_z.chunks.len() == 1
                                && w.cols.is_multiple_of(4)
                        );
                    if fuse_n1 {
                        let Some(NormLayer::Rms { weight, eps, mode }) = &blk.n1 else {
                            unreachable!();
                        };
                        let DeltaNetQkv::Fused(w_qkv) = &dn.qkv else {
                            unreachable!();
                        };
                        b.record_norm_dn_qkvz_m1(
                            &ws.resid,
                            weight.as_ref().map(|t| t.buffer()),
                            *eps,
                            *mode,
                            w_qkv,
                            &dn.in_proj_z,
                            &ws.dn_qkv,
                            &ws.gate_buf,
                        );
                    } else if fused_qkvz {
                        let DeltaNetQkv::Fused(w_qkv) = &dn.qkv else {
                            unreachable!();
                        };
                        b.record_deltanet_qkvz_m1(
                            mixer_in,
                            w_qkv,
                            &dn.in_proj_z,
                            &ws.dn_qkv,
                            &ws.gate_buf,
                        );
                    } else {
                        match &dn.qkv {
                            DeltaNetQkv::Fused(w) => {
                                b.record_linear_m1(mixer_in, w, None, &ws.dn_qkv)?;
                            }
                            DeltaNetQkv::Separate {
                                q_proj,
                                k_proj,
                                v_proj,
                            } => {
                                b.record_qkv_m1(
                                    mixer_in, q_proj, None, k_proj, None, v_proj, None, &ws.dn_q,
                                    &ws.dn_k, &ws.dn_v,
                                )?;
                                let c3_entries = [
                                    bgl_uniform_dynamic(0),
                                    bgl_storage(1, true),
                                    bgl_storage(2, true),
                                    bgl_storage(3, true),
                                    bgl_storage(4, false),
                                ];
                                let c3_pipe = m.ops.kernels.get_or_compile_with_layout(
                                    "concat-3",
                                    CONCAT_3_WGSL,
                                    "main",
                                    &c3_entries,
                                );
                                let (wx, wy) = dispatch_2d(conv_dim, 256);
                                let slot = b.push_static(&LenUniforms {
                                    len: 1,
                                    a: key_dim as u32,
                                    b: key_dim as u32,
                                    c: val_dim as u32,
                                });
                                b.record(
                                    c3_pipe,
                                    wx,
                                    wy,
                                    slot,
                                    &[&ws.dn_q, &ws.dn_k, &ws.dn_v, &ws.dn_qkv],
                                );
                            }
                        }
                    }

                    // 1. Fused in-place Conv1d + Tail Update + SiLU + Split3 (replaces 5 ops + copy!)
                    let conv_entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, false),
                        bgl_storage(3, true),
                        bgl_storage(4, false),
                        bgl_storage(5, false),
                        bgl_storage(6, false),
                    ];
                    let conv_pipe = m.ops.kernels.get_or_compile_with_layout(
                        "fast-conv1d-inplace-silu-split",
                        FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL,
                        "main",
                        &conv_entries,
                    );
                    let (c_wx, c_wy) = dispatch_2d(conv_dim, 256);
                    let c_slot = b.push_static(&Conv1dSplitUniforms {
                        batch: 1,
                        seq_len: 1,
                        key_dim: key_dim as u32,
                        val_dim: val_dim as u32,
                        kernel_size: dn.conv_kernel_size as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    });
                    b.record(
                        conv_pipe,
                        c_wx,
                        c_wy,
                        c_slot,
                        &[
                            &ws.dn_qkv,
                            rc.conv_tail.buffer(),
                            dn.conv_weight.buffer(),
                            &ws.dn_q,
                            &ws.dn_k,
                            &ws.dn_v,
                        ],
                    );

                    // 2. Fused in-place L2 norm of Q and K (SKIPPED when dk=128+SG32 fuses L2 into DeltaRule!)
                    let fuse_l2_in_rule = dn.d_k == 128 && m.ops.ctx.can_use_subgroup_32_exact();
                    if !fuse_l2_in_rule {
                        let l2_entries = [
                            bgl_uniform_dynamic(0),
                            bgl_storage(1, false),
                            bgl_storage(2, false),
                        ];
                        let l2_pipe = m.ops.kernels.get_or_compile_with_layout(
                            "fast-l2-norm-qk-inplace",
                            FAST_L2_NORM_QK_INPLACE_WGSL,
                            "main",
                            &l2_entries,
                        );
                        let (l2_wx, l2_wy, l2_gx) = dispatch_rows(2 * dn.n_k_heads);
                        let l2_slot = b.push_static(&L2NormQkUniforms {
                            num_rows: dn.n_k_heads as u32,
                            dim: dn.d_k as u32,
                            eps: 1e-6,
                            q_scale: (dn.d_k as f32).powf(-0.5),
                            grid_x: l2_gx,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        });
                        b.record(l2_pipe, l2_wx, l2_wy, l2_slot, &[&ws.dn_q, &ws.dn_k]);
                    }
                    let q_for_rule: &wgpu::Buffer = match &dn.q_map {
                        Some(map) => {
                            let input = dn.map_input(fuse_l2_in_rule);
                            b.record_head_map_m1(&ws.dn_q, map, input, &ws.dn_q_map);
                            &ws.dn_q_map
                        }
                        None => &ws.dn_q,
                    };

                    // 3. Fused [RMSNorm +] in_proj_a + in_proj_b + beta_decay
                    if fuse_n1 {
                        let Some(NormLayer::Rms { weight, eps, mode }) = &blk.n1 else {
                            unreachable!();
                        };
                        b.record_norm_deltanet_ab_m1(
                            &ws.resid,
                            weight.as_ref().map(|t| t.buffer()),
                            *eps,
                            *mode,
                            &dn.in_proj_a,
                            &dn.in_proj_b,
                            dn.a_log.buffer(),
                            dn.dt_bias.buffer(),
                            dn.n_v_heads,
                            dn.beta_scale,
                            &ws.dn_beta,
                            &ws.dn_decay,
                        );
                    } else {
                        let use_ab_hw_sg32 = m.ops.ctx.has_shader_f16
                            && m.ops.ctx.can_use_subgroup_32_exact()
                            && dn.in_proj_a.cols.is_multiple_of(4);
                        if dn.in_proj_a.dtype == WeightDtype::F16
                            && dn.in_proj_b.dtype == WeightDtype::F16
                            && dn.in_proj_a.chunks.len() == 1
                            && dn.in_proj_b.chunks.len() == 1
                            && (use_ab_hw_sg32 || dn.in_proj_a.cols.is_multiple_of(8))
                        {
                            let ab_entries = [
                                bgl_uniform_dynamic(0),
                                bgl_storage(1, true),
                                bgl_storage(2, true),
                                bgl_storage(3, true),
                                bgl_storage(4, true),
                                bgl_storage(5, true),
                                bgl_storage(6, false),
                                bgl_storage(7, false),
                            ];
                            let (ab_label, ab_wgsl, ab_wx) = if use_ab_hw_sg32 {
                                (
                                    "fast-deltanet-ab-f16-hw-sg32",
                                    fast_deltanet_ab_f16_hw_sg32_wgsl(),
                                    dn.n_v_heads.div_ceil(4) as u32,
                                )
                            } else {
                                (
                                    "fast-deltanet-ab-f16",
                                    FAST_DELTANET_AB_F16_WGSL,
                                    dn.n_v_heads as u32,
                                )
                            };
                            let ab_pipe = m.ops.kernels.get_or_compile_with_layout(
                                ab_label,
                                ab_wgsl,
                                "main",
                                &ab_entries,
                            );
                            let ab_slot = b.push_static(&DeltaNetAbUniforms {
                                n_v_heads: dn.n_v_heads as u32,
                                k: dn.in_proj_a.cols as u32,
                                beta_scale: dn.beta_scale,
                                _pad: 0,
                            });
                            b.record(
                                ab_pipe,
                                ab_wx,
                                1,
                                ab_slot,
                                &[
                                    mixer_in,
                                    &dn.in_proj_a.chunks[0].buffer,
                                    &dn.in_proj_b.chunks[0].buffer,
                                    dn.a_log.buffer(),
                                    dn.dt_bias.buffer(),
                                    &ws.dn_beta,
                                    &ws.dn_decay,
                                ],
                            );
                        } else {
                            b.record_linear_m1(mixer_in, &dn.in_proj_a, None, &ws.dn_a_raw)?;
                            b.record_linear_m1(mixer_in, &dn.in_proj_b, None, &ws.dn_b_raw)?;
                            let bd_entries = [
                                bgl_uniform_dynamic(0),
                                bgl_storage(1, true),
                                bgl_storage(2, true),
                                bgl_storage(3, true),
                                bgl_storage(4, true),
                                bgl_storage(5, false),
                                bgl_storage(6, false),
                            ];
                            let bd_pipe = m.ops.kernels.get_or_compile_with_layout(
                                "deltanet-beta-decay",
                                DELTANET_BETA_DECAY_WGSL,
                                "main",
                                &bd_entries,
                            );
                            let (wx, wy) = dispatch_2d(dn.n_v_heads, 256);
                            let bd_slot = b.push_static(&BetaDecayUniforms {
                                n_tokens: 1,
                                n_v_heads: dn.n_v_heads as u32,
                                beta_scale: dn.beta_scale,
                                _pad: 0,
                            });
                            b.record(
                                bd_pipe,
                                wx,
                                wy,
                                bd_slot,
                                &[
                                    &ws.dn_a_raw,
                                    &ws.dn_b_raw,
                                    dn.a_log.buffer(),
                                    dn.dt_bias.buffer(),
                                    &ws.dn_beta,
                                    &ws.dn_decay,
                                ],
                            );
                        }
                    }

                    // 4. in_proj_z -> ws.gate_buf (SKIPPED when fused into fast-dn-qkvz!)
                    if !fused_qkvz {
                        b.record_linear_m1(mixer_in, &dn.in_proj_z, None, &ws.gate_buf)?;
                    }

                    // 5. Register-unrolled DeltaNet recurrent rule -> ws.dn_o
                    let dr_entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, true),
                        bgl_storage(5, true),
                        bgl_storage(6, false),
                        bgl_storage(7, false),
                    ];
                    let nvb = dn.d_v.div_ceil(16).max(1);
                    let (dr_label, dr_wgsl, dr_jobs, dr_nvb) = if fuse_l2_in_rule {
                        (
                            "deltanet-rule-dk128-sg32",
                            deltanet_rule_dk128_sg32_wgsl(),
                            dn.n_v_heads * nvb,
                            nvb | dn.rule_norm_flag(),
                        )
                    } else if dn.d_k == 128 {
                        (
                            "deltanet-rule-dk128",
                            DELTANET_RULE_DK128_WGSL,
                            dn.n_v_heads * nvb,
                            nvb,
                        )
                    } else if dn.d_k <= 128 {
                        (
                            "deltanet-rule-reg",
                            DELTANET_RULE_REG_WGSL,
                            dn.n_v_heads * nvb,
                            nvb,
                        )
                    } else {
                        ("deltanet-rule", DELTANET_RULE_WGSL, dn.n_v_heads, 0)
                    };
                    let dr_pipe = m.ops.kernels.get_or_compile_with_layout(
                        dr_label,
                        dr_wgsl,
                        "main",
                        &dr_entries,
                    );
                    let (dr_wx, dr_wy, dr_gx) = dispatch_rows(dr_jobs);
                    let dr_slot = b.push_static(&DeltaRuleUniforms {
                        batch: 1,
                        seq_len: 1,
                        n_k_heads: dn.n_k_heads as u32,
                        n_v_heads: dn.n_v_heads as u32,
                        d_k: dn.d_k as u32,
                        d_v: dn.d_v as u32,
                        grid_x: dr_gx,
                        n_v_blocks: dr_nvb as u32,
                    });
                    b.record(
                        dr_pipe,
                        dr_wx,
                        dr_wy,
                        dr_slot,
                        &[
                            q_for_rule,
                            &ws.dn_k,
                            &ws.dn_v,
                            &ws.dn_beta,
                            &ws.dn_decay,
                            rc.state.buffer(),
                            &ws.dn_o,
                        ],
                    );

                    // 6. rms_norm_gated(dn_o, gate_buf) -> ws.attn_z (zero-barrier SG32 when dim%4==0!)
                    let rng_entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, false),
                    ];
                    let use_rng_sg32 =
                        dn.d_v.is_multiple_of(4) && m.ops.ctx.can_use_subgroup_32_exact();
                    let (rng_label, rng_wgsl) = rms_norm_gated_kernel(dn.gate_act, use_rng_sg32);
                    let rng_wgs = if use_rng_sg32 {
                        dn.n_v_heads.div_ceil(4)
                    } else {
                        dn.n_v_heads
                    };
                    let rng_pipe = m.ops.kernels.get_or_compile_with_layout(
                        rng_label,
                        rng_wgsl,
                        "main",
                        &rng_entries,
                    );
                    let (rng_wx, rng_wy, rng_gx) = dispatch_rows(rng_wgs);
                    let rng_slot = b.push_static(&RmsNormGatedUniforms {
                        num_rows: dn.n_v_heads as u32,
                        dim: dn.d_v as u32,
                        eps: dn.o_norm_eps,
                        grid_x: rng_gx,
                    });
                    b.record(
                        rng_pipe,
                        rng_wx,
                        rng_wy,
                        rng_slot,
                        &[
                            &ws.dn_o,
                            &ws.gate_buf,
                            dn.o_norm_weight.buffer(),
                            &ws.attn_z,
                        ],
                    );

                    // 7. out_proj -> ws.resid (+=) when MLP fuses n2, else ws.attn_out
                    if let Some((to, opens)) = cell {
                        if opens {
                            b.record_linear_m1(&ws.attn_z, &dn.out_proj, None, to)?;
                        } else {
                            b.record_linear_add_m1(
                                &ws.attn_z,
                                &dn.out_proj,
                                None,
                                to,
                                &ws.attn_out,
                            )?;
                        }
                    } else if fuse_mixer_resid_add {
                        let _ = b.record_linear_m1_epilogue(
                            &ws.attn_z,
                            &dn.out_proj,
                            None,
                            &ws.resid,
                            1,
                        )?;
                    } else {
                        b.record_linear_m1(&ws.attn_z, &dn.out_proj, None, &ws.attn_out)?;
                    }
                }
            }

            if let (Some((to, _)), Some(r)) = (cell, &m.routing) {
                b.record_route_m1(&ws.cells, &r.mlp[l], &ws.norm_buf);
                Self::record_mlp_m1(&mut b, &ws, &blk.mlp, &ws.norm_buf, to, Some(&ws.mlp_out))?;
                continue;
            }

            if fuse_mixer_resid_add {
                // `ws.resid` already has `+= attn_out`! Run MLP with fused n2 prologue, and
                // fold `ws.resid += mlp_out` into down_proj/out_proj if the next block fuses n1!
                let next_fuses_n1 = l + 1 < n_blocks && mixer_fuses_n1[l + 1];
                let mlp_out_proj: &Matrix = match &blk.mlp {
                    MlpLayer::DenseGated { down_proj, .. } => down_proj,
                    MlpLayer::DenseUngated { out_proj, .. } => out_proj,
                    MlpLayer::SparseMoe(_) => unreachable!(),
                };
                let fuse_mlp_resid_add =
                    blk.post2.is_none() && next_fuses_n1 && b.can_fuse_epilogue_m1(mlp_out_proj);

                match (&blk.n2, &blk.mlp) {
                    (
                        Some(NormLayer::Rms { weight, eps, mode }),
                        MlpLayer::DenseGated {
                            gate_proj,
                            up_proj,
                            down_proj,
                            act,
                            ..
                        },
                    ) => {
                        b.record_norm_gate_up_act_m1(
                            &ws.resid,
                            weight.as_ref().map(|t| t.buffer()),
                            *eps,
                            *mode,
                            gate_proj,
                            up_proj,
                            *act,
                            &ws.mlp_act,
                        );
                        if fuse_mlp_resid_add {
                            let _ = b.record_linear_m1_epilogue(
                                &ws.mlp_act,
                                down_proj,
                                None,
                                &ws.resid,
                                1,
                            )?;
                        } else {
                            b.record_linear_m1(&ws.mlp_act, down_proj, None, &ws.mlp_out)?;
                        }
                    }
                    (
                        Some(NormLayer::LayerNorm { weight, bias, eps }),
                        MlpLayer::DenseUngated {
                            fc_proj,
                            fc_bias,
                            out_proj,
                            out_bias,
                            act,
                            ..
                        },
                    ) => {
                        let ep_mode = match act {
                            UngatedAct::GeluErf => 2u32,
                            UngatedAct::GeluTanh => 3u32,
                        };
                        b.record_ln_matmul_m1(
                            &ws.resid,
                            weight.buffer(),
                            bias.as_ref().map(|t| t.buffer()),
                            *eps,
                            fc_proj,
                            fc_bias.as_ref().map(|t| t.buffer()),
                            ep_mode,
                            &ws.mlp_act,
                        );
                        if fuse_mlp_resid_add {
                            let _ = b.record_linear_m1_epilogue(
                                &ws.mlp_act,
                                out_proj,
                                out_bias.as_ref().map(|t| t.buffer()),
                                &ws.resid,
                                1,
                            )?;
                        } else {
                            b.record_linear_m1(
                                &ws.mlp_act,
                                out_proj,
                                out_bias.as_ref().map(|t| t.buffer()),
                                &ws.mlp_out,
                            )?;
                        }
                    }
                    _ => unreachable!(),
                }

                if fuse_mlp_resid_add {
                    norm_buf_ready = false;
                } else {
                    let mlp_delta: &wgpu::Buffer = if let Some(post2) = &blk.post2 {
                        b.record_norm_layer_m1(post2, &ws.mlp_out, d, &ws.attn_out);
                        &ws.attn_out
                    } else {
                        &ws.mlp_out
                    };
                    let next_norm: Option<&NormLayer> = if l + 1 < n_blocks {
                        m.blocks[l + 1].n1.as_ref()
                    } else {
                        Some(&m.norm_final)
                    };
                    if let Some(nn) = next_norm {
                        b.record_add_and_norm_m1(nn, &ws.resid, mlp_delta, d, &ws.norm_buf);
                        norm_buf_ready = true;
                    } else {
                        return Ok(None);
                    }
                }
                continue;
            }

            // Optional post1 sandwich norm (Gemma 3 / OLMo 3)
            let attn_delta: &wgpu::Buffer = if let Some(post1) = &blk.post1 {
                b.record_norm_layer_m1(post1, &ws.attn_out, d, &ws.mlp_out);
                &ws.mlp_out
            } else {
                &ws.attn_out
            };

            // Residual add + n2 norm
            let mlp_in: &wgpu::Buffer = if blk.parallel_residual {
                // GPT-NeoX parallel residual: compute n2(resid) FIRST, then resid += attn_delta
                if let Some(n2) = &blk.n2 {
                    b.record_norm_layer_m1(n2, &ws.resid, d, &ws.norm_buf);
                    // resid += attn_delta -> store in ws.mlp_out then copy? Even cleaner:
                    // add(resid, attn_delta -> ws.attn_z[0..d])? No, ws.norm_buf already holds n2(resid),
                    // so we can update resid using add(resid, attn_delta -> ws.mlp_out) and swap?
                    // Easiest alias-safe way: run a tiny add_out into ws.mlp_out, then run MLP into
                    // ws.attn_out, then add(ws.mlp_out, ws.attn_out -> ws.resid)!
                    // Wait: we'll handle parallel_residual right below!
                    &ws.norm_buf
                } else {
                    &ws.resid
                }
            } else if let Some(n2) = &blk.n2 {
                // Standard / Qwen3.5 / GPT-2 / Gemma 3: FUSED resid += attn_delta; norm_buf = n2(resid)
                b.record_add_and_norm_m1(n2, &ws.resid, attn_delta, d, &ws.norm_buf);
                &ws.norm_buf
            } else {
                // No n2: resid_mid = resid + attn_delta -> ws.norm_buf (and update resid after)
                b.record_add_out(&ws.resid, attn_delta, &ws.norm_buf, d);
                &ws.norm_buf
            };

            if blk.parallel_residual {
                // Save sum_attn = resid + attn_delta in ws.mlp_out while running MLP on mlp_in
                b.record_add_out(&ws.resid, attn_delta, &ws.mlp_out, d);
                Self::record_mlp_m1(&mut b, &ws, &blk.mlp, mlp_in, &ws.attn_out, None)?;
                let mlp_delta: &wgpu::Buffer = if let Some(post2) = &blk.post2 {
                    b.record_norm_layer_m1(post2, &ws.attn_out, d, &ws.norm_buf);
                    &ws.norm_buf
                } else {
                    &ws.attn_out
                };
                b.record_add_out(&ws.mlp_out, mlp_delta, &ws.resid, d);
            } else {
                // Standard sequential residual
                let base_resid_is_norm_buf = blk.n2.is_none();
                Self::record_mlp_m1(&mut b, &ws, &blk.mlp, mlp_in, &ws.mlp_out, None)?;
                let mlp_delta: &wgpu::Buffer = if let Some(post2) = &blk.post2 {
                    b.record_norm_layer_m1(post2, &ws.mlp_out, d, &ws.attn_out);
                    &ws.attn_out
                } else {
                    &ws.mlp_out
                };

                if base_resid_is_norm_buf {
                    // resid_mid is in ws.norm_buf -> write resid_post = ws.norm_buf + mlp_delta -> ws.resid
                    b.record_add_out(&ws.norm_buf, mlp_delta, &ws.resid, d);
                } else {
                    // Fuse resid += mlp_delta with next block's n1 (or norm_final if last block!)
                    let next_norm: Option<&NormLayer> = if l + 1 < n_blocks {
                        m.blocks[l + 1].n1.as_ref()
                    } else {
                        Some(&m.norm_final)
                    };
                    if let Some(nn) = next_norm {
                        b.record_add_and_norm_m1(nn, &ws.resid, mlp_delta, d, &ws.norm_buf);
                        norm_buf_ready = true;
                    } else {
                        b.record_add_out(&ws.resid, mlp_delta, &ws.attn_out, d);
                        // Copy back? Only happens if next block has n1=None (never in standard models)
                        // Better: swap isn't needed if we just return None for n1=None+n2=Some
                        return Ok(None);
                    }
                }
            }
        }

        // Final norm (if not already fused with last block's residual add)
        if let Some(r) = &m.routing {
            b.record_route_m1(&ws.cells, &r.readout, &ws.norm_buf);
        } else if !norm_buf_ready {
            b.record_norm_layer_m1(&m.norm_final, &ws.resid, d, &ws.norm_buf);
        }

        // lm_head -> ws.logits
        b.record_linear_m1(&ws.norm_buf, &m.lm_head, None, &ws.logits)?;

        // Argmax stage 1 + stage 2 (stage 1 applies final_logit_softcapping in registers!)
        let forward_count = b.pending_ops.len();
        Self::append_argmax_ops(&mut b, &ws, info.vocab_size, m.final_logit_softcapping);

        let (static_buf, dyn_buf) = b.build_uniform_buffers();
        let mut all_ops =
            PlanBuilder::materialize_ops(&m.ops, b.align, &static_buf, &dyn_buf, b.pending_ops);
        let argmax_ops = all_ops.split_off(forward_count);
        let dyn_cpu = vec![0u8; b.dyn_templates.len().max(1) * MAX_BATCH_STEPS * b.align];

        let sample = SampleResources::new(
            &m.ops,
            b.align,
            &ws.logits,
            info.vocab_size,
            m.final_logit_softcapping,
        );

        Ok(Some(Self {
            model_id: m.unique_id,
            vocab_size: info.vocab_size,
            align: b.align,
            ws,
            sample,
            _static_uniforms: static_buf,
            dyn_uniforms: dyn_buf,
            dyn_templates: b.dyn_templates,
            dyn_cpu,
            forward_ops: all_ops,
            argmax_ops,
        }))
    }

    /// With `spare`, what the MLP computes is added to `out_buf`; without, it is written there.
    fn record_mlp_m1(
        b: &mut PlanBuilder<'_>,
        ws: &FastWorkspace,
        mlp: &MlpLayer,
        mlp_in: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        spare: Option<&wgpu::Buffer>,
    ) -> Result<()> {
        let project = |b: &mut PlanBuilder<'_>, x: &wgpu::Buffer, w: &Matrix, bias| match spare {
            Some(spare) => b.record_linear_add_m1(x, w, bias, out_buf, spare),
            None => b.record_linear_m1(x, w, bias, out_buf),
        };
        match mlp {
            MlpLayer::DenseGated {
                gate_proj,
                up_proj,
                down_proj,
                act,
                ..
            } => {
                b.record_gate_up_act_m1(
                    mlp_in,
                    gate_proj,
                    up_proj,
                    *act,
                    &ws.mlp_a,
                    &ws.mlp_b,
                    &ws.mlp_act,
                )?;
                project(b, &ws.mlp_act, down_proj, None)
            }
            MlpLayer::DenseUngated {
                fc_proj,
                fc_bias,
                out_proj,
                out_bias,
                inter_dim,
                act,
            } => {
                // Fuse GELU activation directly into fc_proj GEMV epilogue (eliminates unary-act dispatch!)
                let ep_mode = match act {
                    UngatedAct::GeluErf => 2u32,
                    UngatedAct::GeluTanh => 3u32,
                };
                let fused_act = b.record_linear_m1_epilogue(
                    mlp_in,
                    fc_proj,
                    fc_bias.as_ref().map(|t| t.buffer()),
                    &ws.mlp_act,
                    ep_mode,
                )?;
                if !fused_act {
                    let mode = match act {
                        UngatedAct::GeluErf => 1u32,
                        UngatedAct::GeluTanh => 2u32,
                    };
                    let act_entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, false),
                    ];
                    let act_pipe = b.ops.kernels.get_or_compile_with_layout(
                        "unary-act",
                        UNARY_ACT_WGSL,
                        "main",
                        &act_entries,
                    );
                    let (wx, wy) = dispatch_2d(*inter_dim, 256);
                    let slot = b.push_static(&LenUniforms {
                        len: *inter_dim as u32,
                        a: mode,
                        b: 0,
                        c: 0,
                    });
                    b.record(act_pipe, wx, wy, slot, &[&ws.mlp_act, &ws.mlp_a]);
                    let bias = out_bias.as_ref().map(|t| t.buffer());
                    return project(b, &ws.mlp_a, out_proj, bias);
                }
                let bias = out_bias.as_ref().map(|t| t.buffer());
                project(b, &ws.mlp_act, out_proj, bias)
            }
            MlpLayer::SparseMoe(_) => Err(MelatoninError::Unsupported(
                "SparseMoe does not use static FastDecodePlan".into(),
            )),
        }
    }

    fn append_argmax_ops(
        b: &mut PlanBuilder<'_>,
        ws: &FastWorkspace,
        vocab_size: usize,
        final_softcap: Option<f32>,
    ) {
        let s1_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
        ];
        let (s1_label, s1_wgsl) = if b.ops.ctx.can_use_subgroup_32_exact() {
            ("fast-argmax-s1-sg32", fast_argmax_stage1_sg32_wgsl())
        } else {
            ("fast-argmax-s1", FAST_ARGMAX_STAGE1_WGSL)
        };
        let s1_pipe =
            b.ops
                .kernels
                .get_or_compile_with_layout(s1_label, s1_wgsl, "main", &s1_entries);
        let s1_slot = b.push_static(&ArgmaxStage1Uniforms {
            vocab_size: vocab_size as u32,
            softcap: final_softcap.unwrap_or(0.0),
            _pad0: 0,
            _pad1: 0,
        });
        b.record(
            s1_pipe,
            64,
            1,
            s1_slot,
            &[&ws.logits, &ws.argmax_val, &ws.argmax_idx],
        );

        let s2_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let s2_pipe = b.ops.kernels.get_or_compile_with_layout(
            "fast-argmax-s2",
            FAST_ARGMAX_STAGE2_WGSL,
            "main",
            &s2_entries,
        );
        let s2_slot = b.push_dynamic(DynTemplate::ArgmaxStage2);
        b.record(
            s2_pipe,
            1,
            1,
            s2_slot,
            &[&ws.argmax_val, &ws.argmax_idx, &ws.token_slot, &ws.gen_out],
        );
    }

    fn write_step_uniforms(&mut self, ctx: &GpuContext, base_pos: usize, num_steps: usize) {
        let n_slots = self.dyn_templates.len();
        if n_slots == 0 {
            return;
        }
        let align = self.align;
        for step in 0..num_steps {
            let pos = (base_pos + step) as u32;
            let total_kv = pos + 1;
            for (slot_idx, tmpl) in self.dyn_templates.iter().enumerate() {
                let byte_off = (step * n_slots + slot_idx) * align;
                match *tmpl {
                    DynTemplate::Embed(mut u) => {
                        u.pos_offset = pos;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::QkNormRopeKv(mut u) => {
                        u.pos_offset = pos;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::SplitQkvKv(mut u) => {
                        u.pos_offset = pos;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::LnSplitQkv(mut u) => {
                        u.pos_offset = pos;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::FlashDecodeSingle(mut u) => {
                        u.pos_offset = pos;
                        u.total_kv = total_kv;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::FlashDecodeSplit(mut u) => {
                        u.pos_offset = pos;
                        u.total_kv = total_kv;
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                    DynTemplate::ArgmaxStage2 => {
                        let u = ArgmaxStage2Uniforms {
                            step_idx: step as u32,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        let bytes = bytemuck::bytes_of(&u);
                        self.dyn_cpu[byte_off..byte_off + bytes.len()].copy_from_slice(bytes);
                    }
                }
            }
        }
        let used_bytes = num_steps * n_slots * align;
        ctx.queue
            .write_buffer(&self.dyn_uniforms, 0, &self.dyn_cpu[..used_bytes]);
    }

    #[inline]
    fn dispatch_list<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        ops: &'a [CompiledDispatch],
        step: usize,
        kv_len: u32,
        n_dyn_slots: usize,
        align: usize,
    ) {
        let step_base = step * n_dyn_slots;
        for op in ops {
            if kv_len < op.min_kv || kv_len > op.max_kv {
                continue;
            }
            let dyn_off = match op.uniform {
                UniformSlot::Static(o) => o,
                UniformSlot::Dynamic(slot) => ((step_base + slot) * align) as u32,
            };
            pass.set_pipeline(&op.pipeline.pipeline);
            pass.set_bind_group(0, &op.bind_group, &[dyn_off]);
            pass.dispatch_workgroups(op.wg_x, op.wg_y, 1);
        }
    }

    /// Execute `num_steps` (`1..=MAX_BATCH_STEPS`) GPU-autonomous greedy decode steps starting
    /// from `first_token` at `base_pos`, ALL inside ONE `ComputePass`, ONE `queue.submit`, and
    /// ONE tiny `map_async` readback!
    pub async fn run_greedy_batch_async(
        &mut self,
        ctx: &GpuContext,
        first_token: u32,
        base_pos: usize,
        num_steps: usize,
    ) -> Result<Vec<u32>> {
        debug_assert!((1..=MAX_BATCH_STEPS).contains(&num_steps));
        ctx.check_not_lost()?;
        ctx.queue
            .write_buffer(&self.ws.token_slot, 0, bytemuck::bytes_of(&first_token));
        self.write_step_uniforms(ctx, base_pos, num_steps);

        let n_dyn = self.dyn_templates.len();
        let align = self.align;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-greedy-batch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fast-greedy-pass"),
                timestamp_writes: None,
            });
            for step in 0..num_steps {
                let kv_len = (base_pos + step + 1) as u32;
                Self::dispatch_list(&mut pass, &self.forward_ops, step, kv_len, n_dyn, align);
                Self::dispatch_list(&mut pass, &self.argmax_ops, step, kv_len, n_dyn, align);
            }
        }
        encoder.copy_buffer_to_buffer(
            &self.ws.gen_out,
            0,
            &self.ws.staging_gen,
            0,
            (num_steps * 4) as u64,
        );
        ctx.queue.submit([encoder.finish()]);
        ctx.read_staging_u32_async(&self.ws.staging_gen, num_steps)
            .await
    }

    /// Execute ONE fast-path decode step + exact full-vocab GPU sampling (`VOCAB_BLOCK_STATS_TOPK`)
    /// with ZERO per-step buffer allocations, ZERO `create_bind_group` calls, and ONE `map_async`!
    pub async fn run_sample_step_async(
        &mut self,
        ops: &Ops,
        token: u32,
        pos: usize,
        params: SampleParams,
    ) -> Result<SampleResult> {
        let ctx = &ops.ctx;
        ctx.check_not_lost()?;
        ctx.queue
            .write_buffer(&self.ws.token_slot, 0, bytemuck::bytes_of(&token));
        self.write_step_uniforms(ctx, pos, 1);

        let vocab = self.vocab_size;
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
        let k_blk = pool_k.min(256);
        const BLOCK_COLS: usize = 2048;
        let n_blocks = self.sample.n_blocks;

        let st_u = VocabBlockUniforms {
            n_rows: 1,
            cols: vocab as u32,
            k: k_blk as u32,
            n_blocks: n_blocks as u32,
            block_cols: BLOCK_COLS as u32,
            col_offset: 0,
            inv_temp,
            grid_x: self.sample.gx,
            blk_offset: 0,
            total_blocks: n_blocks as u32,
            _pad0: 0,
            _pad1: 0,
        };
        ctx.queue
            .write_buffer(&self.sample.uniform_buf, 0, bytemuck::bytes_of(&st_u));

        let n_dyn = self.dyn_templates.len();
        let align = self.align;
        let kv_len = (pos + 1) as u32;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-sample-step"),
            });
        if ops.profiler.is_active() {
            for op in &self.forward_ops {
                if kv_len < op.min_kv || kv_len > op.max_kv {
                    continue;
                }
                let dyn_off = match op.uniform {
                    UniformSlot::Static(o) => o,
                    UniformSlot::Dynamic(slot) => (slot * align) as u32,
                };
                let mut pass = ops.begin_pass(&mut encoder, &op.pipeline.label);
                pass.set_pipeline(&op.pipeline.pipeline);
                pass.set_bind_group(0, &op.bind_group, &[dyn_off]);
                pass.dispatch_workgroups(op.wg_x, op.wg_y, 1);
            }
            if let (Some(pipe), Some(bg)) = (&self.sample.softcap_pipe, &self.sample.softcap_bg) {
                let mut pass = ops.begin_pass(&mut encoder, &pipe.label);
                pass.set_pipeline(&pipe.pipeline);
                pass.set_bind_group(0, bg, &[0]);
                pass.dispatch_workgroups(self.sample.softcap_wx, self.sample.softcap_wy, 1);
            }
            let mut pass = ops.begin_pass(&mut encoder, &self.sample.stats_pipe.label);
            pass.set_pipeline(&self.sample.stats_pipe.pipeline);
            pass.set_bind_group(0, &self.sample.stats_bg, &[0]);
            pass.dispatch_workgroups(self.sample.wx, self.sample.wy, 1);
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fast-sample-pass"),
                timestamp_writes: None,
            });
            Self::dispatch_list(&mut pass, &self.forward_ops, 0, kv_len, n_dyn, align);
            if let (Some(pipe), Some(bg)) = (&self.sample.softcap_pipe, &self.sample.softcap_bg) {
                pass.set_pipeline(&pipe.pipeline);
                pass.set_bind_group(0, bg, &[0]);
                pass.dispatch_workgroups(self.sample.softcap_wx, self.sample.softcap_wy, 1);
            }
            pass.set_pipeline(&self.sample.stats_pipe.pipeline);
            pass.set_bind_group(0, &self.sample.stats_bg, &[0]);
            pass.dispatch_workgroups(self.sample.wx, self.sample.wy, 1);
        }

        let stats_words = n_blocks * 4;
        let top_words = n_blocks * k_blk;
        let stats_bytes = (stats_words * 4) as u64;
        let top_bytes = (top_words * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &self.sample.stats_buf,
            0,
            &self.sample.staging_buf,
            0,
            stats_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.sample.tvals_buf,
            0,
            &self.sample.staging_buf,
            stats_bytes,
            top_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.sample.tids_buf,
            0,
            &self.sample.staging_buf,
            stats_bytes + top_bytes,
            top_bytes,
        );
        ctx.queue.submit([encoder.finish()]);

        let total_words = stats_words + top_words * 2;
        let raw = ctx
            .read_staging_u32_async(&self.sample.staging_buf, total_words)
            .await?;
        let stats_slice: &[f32] = bytemuck::cast_slice(&raw[..stats_words]);
        let vals_slice: &[f32] = bytemuck::cast_slice(&raw[stats_words..stats_words + top_words]);
        let ids_slice: &[u32] = &raw[stats_words + top_words..];

        Ok(finalize_sample_from_blocks(
            vocab,
            n_blocks,
            k_blk,
            stats_slice,
            vals_slice,
            ids_slice,
            params,
        ))
    }

    /// Execute ONE fast-path decode step and read back `[1, 1, vocab_size]` logits (or skip readback
    /// when `read_logits == false`, e.g. `LogitsMode::None`).
    pub async fn run_logits_step_async(
        &mut self,
        ops: &Ops,
        token: u32,
        pos: usize,
        read_logits: bool,
    ) -> Result<Vec<f32>> {
        let ctx = &ops.ctx;
        ctx.check_not_lost()?;
        ctx.queue
            .write_buffer(&self.ws.token_slot, 0, bytemuck::bytes_of(&token));
        self.write_step_uniforms(ctx, pos, 1);

        let vocab = self.vocab_size;
        let n_dyn = self.dyn_templates.len();
        let align = self.align;
        let kv_len = (pos + 1) as u32;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-logits-step"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fast-logits-pass"),
                timestamp_writes: None,
            });
            Self::dispatch_list(&mut pass, &self.forward_ops, 0, kv_len, n_dyn, align);
            if read_logits
                && let (Some(pipe), Some(bg)) = (&self.sample.softcap_pipe, &self.sample.softcap_bg)
            {
                pass.set_pipeline(&pipe.pipeline);
                pass.set_bind_group(0, bg, &[0]);
                pass.dispatch_workgroups(self.sample.softcap_wx, self.sample.softcap_wy, 1);
            }
        }

        if !read_logits {
            ctx.queue.submit([encoder.finish()]);
            return Ok(Vec::new());
        }

        let logits_src: &wgpu::Buffer = self
            .sample
            .softcap_buf
            .as_deref()
            .unwrap_or(&self.ws.logits);
        let byte_len = (vocab * 4) as u64;
        let mut arena = ops.new_staging_arena(byte_len);
        let s_logits = arena.stage_copy(&mut encoder, logits_src, 0, byte_len);
        ctx.queue.submit([encoder.finish()]);

        arena
            .map_and_read_async(|chunks| {
                bytemuck::cast_slice(crate::tensor::StagingArena::slice_bytes(chunks, s_logits))
                    .to_vec()
            })
            .await
    }
}
