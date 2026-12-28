//! Single-ComputePass fused fast-path prefill (and multi-token / stateless forward).
//!
//! Eliminates all interpretability hooks, `attn.pattern` materialization, and per-op
//! `ComputePass` barriers by recording the entire forward pass — embeddings, 64×64 tiled GEMMs,
//! fused `add+norm`, fused `qk_norm+rope+kv_scatter`, tiled **FlashAttention** (`BQ=8, BKV=16`
//! for `hd<=128` or `BQ=4, BKV=8` for `hd<=256`), in-place DeltaNet `conv1d+silu+split` +
//! register-unrolled recurrence, `lm_head`, and optional `VOCAB_BLOCK_STATS_TOPK` / `FAST_ARGMAX`
//! — into ONE `wgpu::ComputePass` and ONE `queue.submit`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::cache::{DeltaNetCache, KvCache, LayerCache, Session};
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::fast::shaders::{
    FAST_ADD_LAYER_NORM_WGSL, FAST_ADD_RMS_NORM_WGSL, FAST_ARGMAX_STAGE1_WGSL,
    FAST_ARGMAX_STAGE2_WGSL, FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL,
    FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL, FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL,
    FAST_DELTANET_AB_BATCH_F16_HW_WGSL, FAST_FLASH_PREFILL_HD128_WGSL,
    FAST_FLASH_PREFILL_HD256_WGSL, FAST_L2_NORM_QK_INPLACE_WGSL, FAST_QK_NORM_ROPE_KV_WGSL,
    FAST_SPLIT_QKV_KV_WGSL, fast_add_layer_norm_sg32_wgsl, fast_add_rms_norm_sg32_wgsl,
    fast_add_rms_norm_sg64_wgsl, fast_argmax_stage1_sg32_wgsl, fast_flash_prefill_hd64_sg32_wgsl,
    fast_flash_prefill_hd128_sg32_wgsl, fast_flash_prefill_hd256_sg32_wgsl,
    fast_qk_norm_rope_kv_sg32_wgsl,
};
use crate::hooks::LogitsMode;
use crate::kernel::{CachedPipeline, bgl_storage, bgl_uniform_dynamic};
use crate::model::decoder::{
    DecoderModel, DeltaNetQkv, GatedAct, MixerLayer, MlpLayer, NormLayer, QkvProjection,
    ResidualRouting, UngatedAct,
};
use crate::model::qwen3::Qwen3Model;
use crate::ops::attn::SILU_K_KV_FLAGS;
use crate::ops::head_map::{HEAD_MAP_ROWS, HeadMap, HeadMapInput};
use crate::ops::interp::{SampleParams, SampleResult, finalize_sample_from_blocks};
use crate::ops::norm::{RmsNormMode, rms_norm_gated_kernel};
use crate::ops::route::{RouteAux, Router};
use crate::ops::shaders::{
    ADD_WGSL, EMBED_F16_WGSL, EMBED_Q4F32_WGSL, EMBED_WGSL, HOOK_GATHER_ROWS_WGSL,
    MATMUL_GEMV_F16_WGSL, MATMUL_GEMV_Q4F32_WGSL, MATMUL_GEMV_WGSL, MATMUL_TILED_F16_WGSL,
    MATMUL_TILED_Q4F32_WGSL, MATMUL_TILED_WGSL, RMS_NORM_WGSL, SILU_MUL_WGSL,
};
use crate::ops::shaders_b::{
    ADD_POS_EMBED_WGSL, CONCAT_3_WGSL, DELTANET_BETA_DECAY_WGSL, DELTANET_RULE_WGSL, GELU_MUL_WGSL,
    LAYER_NORM_WGSL, SCALE_WGSL, SOFTCAP_WGSL, SPLIT_Q_GATE_WGSL, SPLIT_QKV_WGSL, UNARY_ACT_WGSL,
};
use crate::ops::shaders_c::VOCAB_BLOCK_STATS_TOPK_WGSL;
use crate::ops::shaders_fast::{
    DELTANET_RULE_DK128_WGSL, DELTANET_RULE_REG_WGSL, MATMUL_GEMV_F16_VEC4_WGSL,
    MATMUL_GEMV_F32_VEC4_WGSL, MATMUL_TILED_F16_64X64_WGSL, MATMUL_TILED_F16_HW_64X64_WGSL,
    MATMUL_TILED_F16_HW_64X128_WGSL, MATMUL_TILED_F32_64X64_WGSL,
    MATMUL_TILED_GATE_UP_ACT_F16_HW_64X64_WGSL, MATMUL_TILED_Q4F32_64X32_WGSL,
    MATMUL_TILED_QKV_F16_HW_64X128_WGSL, RMS_NORM_VEC4_WGSL, deltanet_rule_dk128_sg32_wgsl,
    layer_norm_vec4_sg32_wgsl, matmul_gemv_f16_hw_sg32_n4_wgsl, matmul_gemv_f16_hw_sg32_wgsl,
    matmul_gemv_f16_hw_sg64_wgsl, matmul_gemv_f16_sg64_wgsl, matmul_gemv_f32_sg32_wgsl,
    matmul_gemv_f32_sg64_wgsl, matmul_gemv_q4f32_sg32_wgsl, matmul_gemv_q4f32_sg64_wgsl,
    rms_norm_vec4_sg32_wgsl, rms_norm_vec4_sg64_wgsl,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, Matrix, StagingArena, Tensor, WeightDtype};

// =============================================================================
// Uniform structs matching shaders byte-for-byte
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedUniforms {
    n_tokens: u32,
    dim: u32,
    row_start: u32,
    chunk_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleUniforms {
    len: u32,
    factor: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddPosUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    pos_offset: u32,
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
struct FlashPrefillUniforms {
    batch: u32,
    seq_q: u32,
    total_kv: u32,
    max_seq: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    gate_mode: u32,
    grid_x: u32,
    q_blocks: u32,
    _pad0: u32,
    _pad1: u32,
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
struct BetaDecayUniforms {
    n_tokens: u32,
    n_v_heads: u32,
    beta_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaNetAbBatchUniforms {
    n_tokens: u32,
    n_v_heads: u32,
    k: u32,
    beta_scale: f32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
struct GatherRowsUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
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

// =============================================================================
// Single-ComputePass recorder
// =============================================================================

struct PassDispatch {
    pipeline: Arc<CachedPipeline>,
    bind_group: wgpu::BindGroup,
    u_offset: u32,
    wg_x: u32,
    wg_y: u32,
}

struct PassRecorder<'a> {
    ops: &'a Ops,
    uniforms: &'a mut UniformArena,
    dispatches: Vec<PassDispatch>,
    /// Transient host-uploaded buffers (unpooled) destroyed only after `queue.submit`.
    transients: Vec<Tensor>,
}

impl<'a> PassRecorder<'a> {
    fn new(ops: &'a Ops, uniforms: &'a mut UniformArena) -> Self {
        Self {
            ops,
            uniforms,
            dispatches: Vec::with_capacity(256),
            transients: Vec::new(),
        }
    }

    fn push_dispatch<U: Pod>(
        &mut self,
        pipeline: Arc<CachedPipeline>,
        u: &U,
        buffers: &[&wgpu::Buffer],
        wg_x: u32,
        wg_y: u32,
    ) {
        if wg_x == 0 || wg_y == 0 {
            return;
        }
        let (u_chunk, u_offset) = self.uniforms.push(u);
        let mut entries = Vec::with_capacity(1 + buffers.len());
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: self.uniforms.binding(u_chunk),
        });
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: buf.as_entire_binding(),
            });
        }
        let bind_group = self
            .ops
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fast-prefill-bg"),
                layout: &pipeline.bind_group_layout,
                entries: &entries,
            });
        self.dispatches.push(PassDispatch {
            pipeline,
            bind_group,
            u_offset,
            wg_x,
            wg_y,
        });
    }

    fn finish_into_single_pass(
        self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
    ) -> Vec<Tensor> {
        if self.ops.profiler.is_active() {
            for d in &self.dispatches {
                let mut pass = self.ops.begin_pass(encoder, &d.pipeline.label);
                pass.set_pipeline(&d.pipeline.pipeline);
                pass.set_bind_group(0, &d.bind_group, &[d.u_offset]);
                pass.dispatch_workgroups(d.wg_x, d.wg_y, 1);
            }
        } else {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            for d in &self.dispatches {
                pass.set_pipeline(&d.pipeline.pipeline);
                pass.set_bind_group(0, &d.bind_group, &[d.u_offset]);
                pass.dispatch_workgroups(d.wg_x, d.wg_y, 1);
            }
        }
        self.transients
    }

    // -------------------------------------------------------------------------
    // Kernel encoders (all appended to the single ComputePass)
    // -------------------------------------------------------------------------

    fn embed(
        &mut self,
        token_ids: &[u32],
        batch: usize,
        seq_len: usize,
        weight: &Matrix,
    ) -> Result<Tensor> {
        let n_tokens = token_ids.len();
        let dim = weight.cols;
        let ids_t =
            Tensor::from_u32_slice(&self.ops.ctx, "fast-tok-ids", vec![n_tokens], token_ids)?;
        let out = self
            .ops
            .alloc_tensor("fast-embed", vec![batch, seq_len, dim], DType::F32);
        let (wx, wy) = dispatch_2d(n_tokens * dim, 256);
        let is_q4 = weight.dtype == WeightDtype::Q4F32;

        let pipe = match weight.dtype {
            WeightDtype::F32 => {
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, false),
                ];
                self.ops
                    .kernels
                    .get_or_compile_with_layout("embed", EMBED_WGSL, "main", &entries)
            }
            WeightDtype::F16 => {
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, false),
                ];
                self.ops.kernels.get_or_compile_with_layout(
                    "embed-f16",
                    EMBED_F16_WGSL,
                    "main",
                    &entries,
                )
            }
            WeightDtype::Q4F32 => {
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                ];
                self.ops.kernels.get_or_compile_with_layout(
                    "embed-q4f32",
                    EMBED_Q4F32_WGSL,
                    "main",
                    &entries,
                )
            }
        };

        for chunk in &weight.chunks {
            let u = EmbedUniforms {
                n_tokens: n_tokens as u32,
                dim: dim as u32,
                row_start: chunk.row_start as u32,
                chunk_rows: chunk.rows as u32,
            };
            if is_q4 {
                let scales = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 embed chunk missing scales".into())
                })?;
                self.push_dispatch(
                    Arc::clone(&pipe),
                    &u,
                    &[ids_t.buffer(), &chunk.buffer, scales, out.buffer()],
                    wx,
                    wy,
                );
            } else {
                self.push_dispatch(
                    Arc::clone(&pipe),
                    &u,
                    &[ids_t.buffer(), &chunk.buffer, out.buffer()],
                    wx,
                    wy,
                );
            }
        }
        self.transients.push(ids_t);
        Ok(out)
    }

    fn scale(&mut self, x: &Tensor, factor: f32) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-scale", x.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout("scale", SCALE_WGSL, "main", &entries);
        let (wx, wy) = dispatch_2d(x.numel(), 256);
        let u = ScaleUniforms {
            len: x.numel() as u32,
            factor,
            _pad0: 0,
            _pad1: 0,
        };
        self.push_dispatch(pipe, &u, &[x.buffer(), out.buffer()], wx, wy);
        out
    }

    fn add_pos_embed(&mut self, x: &Tensor, wpe: &Tensor, pos_offset: usize) -> Tensor {
        let shape = x.shape();
        let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
        let out = self
            .ops
            .alloc_tensor("fast-add-pos", shape.to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "add-pos-embed",
            ADD_POS_EMBED_WGSL,
            "main",
            &entries,
        );
        let (wx, wy) = dispatch_2d(x.numel(), 256);
        let u = AddPosUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            pos_offset: pos_offset as u32,
        };
        self.push_dispatch(pipe, &u, &[x.buffer(), wpe.buffer(), out.buffer()], wx, wy);
        out
    }

    fn linear(&mut self, x: &Tensor, w: &Matrix, bias: Option<&Tensor>) -> Result<Tensor> {
        let (out, _) = self.linear_epilogue(x, w, bias, 0)?;
        Ok(out)
    }

    /// Linear projection with optional fused activation epilogue (`epilogue`: `0` = store,
    /// `2` = `gelu_erf`, `3` = `gelu_tanh`). Returns `(out, epilogue_was_fused)`.
    fn linear_epilogue(
        &mut self,
        x: &Tensor,
        w: &Matrix,
        bias: Option<&Tensor>,
        epilogue: u32,
    ) -> Result<(Tensor, bool)> {
        let shape = x.shape();
        let k = *shape.last().unwrap();
        if k != w.cols {
            return Err(MelatoninError::ShapeMismatch(format!(
                "fast linear k mismatch: input {k}, weight {}",
                w.cols
            )));
        }
        let m: usize = shape[..shape.len() - 1].iter().product();
        let n_total = w.rows;
        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = n_total;
        let out = self.ops.alloc_tensor("fast-lin", out_shape, DType::F32);

        let use_gemv = m <= 4;
        let is_q4 = w.dtype == WeightDtype::Q4F32;
        let k_mod8 = k.is_multiple_of(8);
        let k_mod4 = k.is_multiple_of(4);
        let has_sg64 = self.ops.ctx.can_use_subgroup_64();
        let has_sg32 = self.ops.ctx.can_use_subgroup_32_exact();
        let has_f16 = self.ops.ctx.has_shader_f16;

        #[derive(Clone, Copy)]
        enum Plan {
            GemvRows4,
            GemvRows8,
            Tiled16x16,
            Tiled32x32,
            Tiled64x32,
            Tiled64x64,
            Tiled64x128,
        }

        let (label, wgsl, plan, supports_epi): (&'static str, &'static str, Plan, bool) =
            match (use_gemv, w.dtype) {
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg32 && n_total <= 2048 => (
                    "matmul-gemv-f16-hw-sg32-n4",
                    matmul_gemv_f16_hw_sg32_n4_wgsl(),
                    Plan::GemvRows4,
                    true,
                ),
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg32 => (
                    "matmul-gemv-f16-hw-sg32",
                    matmul_gemv_f16_hw_sg32_wgsl(),
                    Plan::GemvRows8,
                    true,
                ),
                (true, WeightDtype::F16) if k_mod4 && has_f16 && has_sg64 => (
                    "matmul-gemv-f16-hw-sg64",
                    matmul_gemv_f16_hw_sg64_wgsl(),
                    Plan::GemvRows4,
                    true,
                ),
                (true, WeightDtype::F16) if k_mod8 && has_sg64 => (
                    "matmul-gemv-f16-sg64",
                    matmul_gemv_f16_sg64_wgsl(),
                    Plan::GemvRows4,
                    false,
                ),
                (true, WeightDtype::F16) if k_mod8 => (
                    "matmul-gemv-f16-vec4",
                    MATMUL_GEMV_F16_VEC4_WGSL,
                    Plan::GemvRows8,
                    false,
                ),
                (true, WeightDtype::F16) => (
                    "matmul-gemv-f16",
                    MATMUL_GEMV_F16_WGSL,
                    Plan::GemvRows4,
                    false,
                ),
                (true, WeightDtype::F32) if k_mod4 && has_sg32 => (
                    "matmul-gemv-f32-sg32",
                    matmul_gemv_f32_sg32_wgsl(),
                    Plan::GemvRows8,
                    true,
                ),
                (true, WeightDtype::F32) if k_mod4 && has_sg64 => (
                    "matmul-gemv-f32-sg64",
                    matmul_gemv_f32_sg64_wgsl(),
                    Plan::GemvRows4,
                    false,
                ),
                (true, WeightDtype::F32) if k_mod4 => (
                    "matmul-gemv-f32-vec4",
                    MATMUL_GEMV_F32_VEC4_WGSL,
                    Plan::GemvRows8,
                    false,
                ),
                (true, WeightDtype::F32) => {
                    ("matmul-gemv", MATMUL_GEMV_WGSL, Plan::GemvRows4, false)
                }
                (true, WeightDtype::Q4F32) if has_sg32 => (
                    "matmul-gemv-q4f32-sg32",
                    matmul_gemv_q4f32_sg32_wgsl(),
                    Plan::GemvRows8,
                    true,
                ),
                (true, WeightDtype::Q4F32) if has_sg64 => (
                    "matmul-gemv-q4f32-sg64",
                    matmul_gemv_q4f32_sg64_wgsl(),
                    Plan::GemvRows4,
                    false,
                ),
                (true, WeightDtype::Q4F32) => (
                    "matmul-gemv-q4f32",
                    MATMUL_GEMV_Q4F32_WGSL,
                    Plan::GemvRows4,
                    false,
                ),
                (false, WeightDtype::F16)
                    if k_mod4
                        && has_f16
                        && m >= 128
                        && n_total >= 512
                        && m * n_total >= 262_144 =>
                {
                    (
                        "matmul-tiled-f16-hw-64x128",
                        MATMUL_TILED_F16_HW_64X128_WGSL,
                        Plan::Tiled64x128,
                        true,
                    )
                }
                (false, WeightDtype::F16) if k_mod4 && has_f16 && n_total > 32 => (
                    "matmul-tiled-f16-hw-64x64",
                    MATMUL_TILED_F16_HW_64X64_WGSL,
                    Plan::Tiled64x64,
                    true,
                ),
                (false, WeightDtype::F16) if k_mod4 && n_total > 32 => (
                    "matmul-tiled-f16-64x64",
                    MATMUL_TILED_F16_64X64_WGSL,
                    Plan::Tiled64x64,
                    false,
                ),
                (false, WeightDtype::F16) => (
                    "matmul-tiled-f16",
                    MATMUL_TILED_F16_WGSL,
                    Plan::Tiled16x16,
                    false,
                ),
                (false, WeightDtype::F32) if k_mod4 && n_total > 32 => (
                    "matmul-tiled-f32-64x64",
                    MATMUL_TILED_F32_64X64_WGSL,
                    Plan::Tiled64x64,
                    false,
                ),
                (false, WeightDtype::F32) => {
                    ("matmul-tiled", MATMUL_TILED_WGSL, Plan::Tiled16x16, false)
                }
                (false, WeightDtype::Q4F32) if m >= 32 => (
                    "matmul-tiled-q4f32-64x32",
                    MATMUL_TILED_Q4F32_64X32_WGSL,
                    Plan::Tiled64x32,
                    false,
                ),
                (false, WeightDtype::Q4F32) => (
                    "matmul-tiled-q4f32",
                    MATMUL_TILED_Q4F32_WGSL,
                    Plan::Tiled32x32,
                    false,
                ),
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

        let bias_buf = bias
            .map(|b| b.buffer())
            .unwrap_or(&self.ops.ctx.dummy_storage);
        let has_bias = u32::from(bias.is_some());
        let applied_epi = if supports_epi { epilogue } else { 0 };

        for chunk in &w.chunks {
            let total_wg = match plan {
                Plan::GemvRows4 => chunk.rows.div_ceil(4) * m,
                Plan::GemvRows8 => chunk.rows.div_ceil(8) * m,
                Plan::Tiled16x16 => chunk.rows.div_ceil(16) * m.div_ceil(16),
                Plan::Tiled32x32 => chunk.rows.div_ceil(32) * m.div_ceil(32),
                Plan::Tiled64x32 => chunk.rows.div_ceil(32) * m.div_ceil(64),
                Plan::Tiled64x64 => chunk.rows.div_ceil(64) * m.div_ceil(64),
                Plan::Tiled64x128 => chunk.rows.div_ceil(128) * m.div_ceil(64),
            };
            let (wx, wy, grid_x) = dispatch_rows(total_wg);
            let u = MatmulUniforms {
                m: m as u32,
                n_chunk: chunk.rows as u32,
                n_total: n_total as u32,
                k: k as u32,
                col_offset: chunk.row_start as u32,
                has_bias,
                grid_x,
                _pad1: applied_epi,
            };
            if is_q4 {
                let scales = chunk.scales.as_ref().ok_or_else(|| {
                    MelatoninError::WeightLoad("Q4F32 chunk missing scales".into())
                })?;
                self.push_dispatch(
                    Arc::clone(&pipe),
                    &u,
                    &[x.buffer(), &chunk.buffer, bias_buf, out.buffer(), scales],
                    wx,
                    wy,
                );
            } else {
                self.push_dispatch(
                    Arc::clone(&pipe),
                    &u,
                    &[x.buffer(), &chunk.buffer, bias_buf, out.buffer()],
                    wx,
                    wy,
                );
            }
        }
        Ok((out, supports_epi || epilogue == 0))
    }

    fn try_tiled_gate_up_act(
        &mut self,
        x: &Tensor,
        w_gate: &Matrix,
        w_up: &Matrix,
        act: GatedAct,
    ) -> Option<Tensor> {
        let shape = x.shape();
        let k = *shape.last()?;
        let m: usize = shape[..shape.len() - 1].iter().product();
        if m <= 4
            || !self.ops.ctx.has_shader_f16
            || w_gate.dtype != WeightDtype::F16
            || w_up.dtype != WeightDtype::F16
            || w_gate.chunks.len() != 1
            || w_up.chunks.len() != 1
            || w_gate.rows != w_up.rows
            || w_gate.cols != k
            || w_up.cols != k
            || !k.is_multiple_of(4)
            || w_gate.rows <= 32
        {
            return None;
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct TiledGuU {
            m: u32,
            n: u32,
            k: u32,
            act_mode: u32,
            grid_x: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        let mut out_shape = shape.to_vec();
        *out_shape.last_mut().unwrap() = w_gate.rows;
        let out = self
            .ops
            .alloc_tensor("fast-gate-up-tiled", out_shape, DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "matmul-tiled-gate-up-f16-hw-64x64",
            MATMUL_TILED_GATE_UP_ACT_F16_HW_64X64_WGSL,
            "main",
            &entries,
        );
        let total_wg = w_gate.rows.div_ceil(64) * m.div_ceil(64);
        let (wx, wy, grid_x) = dispatch_rows(total_wg);
        let act_mode = match act {
            GatedAct::Silu => 0u32,
            GatedAct::GeluTanh => 1u32,
        };
        let u = TiledGuU {
            m: m as u32,
            n: w_gate.rows as u32,
            k: k as u32,
            act_mode,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.push_dispatch(
            pipe,
            &u,
            &[
                x.buffer(),
                &w_gate.chunks[0].buffer,
                &w_up.chunks[0].buffer,
                out.buffer(),
            ],
            wx,
            wy,
        );
        Some(out)
    }

    fn try_tiled_qkv(
        &mut self,
        x: &Tensor,
        w_q: &Matrix,
        w_k: &Matrix,
        w_v: &Matrix,
    ) -> Option<(Tensor, Tensor, Tensor)> {
        let shape = x.shape();
        let k = *shape.last()?;
        let m: usize = shape[..shape.len() - 1].iter().product();
        if m < 64
            || !self.ops.ctx.has_shader_f16
            || w_q.dtype != WeightDtype::F16
            || w_k.dtype != WeightDtype::F16
            || w_v.dtype != WeightDtype::F16
            || w_q.chunks.len() != 1
            || w_k.chunks.len() != 1
            || w_v.chunks.len() != 1
            || w_q.cols != k
            || w_k.cols != k
            || w_v.cols != k
            || !k.is_multiple_of(4)
            || w_q.rows < 128
            || w_k.rows < 128
            || w_v.rows < 128
        {
            return None;
        }
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct TiledQkvU {
            m: u32,
            n_q: u32,
            n_k: u32,
            n_v: u32,
            k: u32,
            q_tiles: u32,
            qk_tiles: u32,
            grid_x: u32,
        }
        let mut q_shape = shape.to_vec();
        *q_shape.last_mut().unwrap() = w_q.rows;
        let mut k_shape = shape.to_vec();
        *k_shape.last_mut().unwrap() = w_k.rows;
        let mut v_shape = shape.to_vec();
        *v_shape.last_mut().unwrap() = w_v.rows;
        let y_q = self
            .ops
            .alloc_tensor("fast-qkv-tiled-q", q_shape, DType::F32);
        let y_k = self
            .ops
            .alloc_tensor("fast-qkv-tiled-k", k_shape, DType::F32);
        let y_v = self
            .ops
            .alloc_tensor("fast-qkv-tiled-v", v_shape, DType::F32);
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
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "matmul-tiled-qkv-f16-hw-64x128",
            MATMUL_TILED_QKV_F16_HW_64X128_WGSL,
            "main",
            &entries,
        );
        let q_tiles = w_q.rows.div_ceil(128);
        let k_tiles = w_k.rows.div_ceil(128);
        let v_tiles = w_v.rows.div_ceil(128);
        let total_wg = (q_tiles + k_tiles + v_tiles) * m.div_ceil(64);
        let (wx, wy, grid_x) = dispatch_rows(total_wg);
        let u = TiledQkvU {
            m: m as u32,
            n_q: w_q.rows as u32,
            n_k: w_k.rows as u32,
            n_v: w_v.rows as u32,
            k: k as u32,
            q_tiles: q_tiles as u32,
            qk_tiles: (q_tiles + k_tiles) as u32,
            grid_x,
        };
        self.push_dispatch(
            pipe,
            &u,
            &[
                x.buffer(),
                &w_q.chunks[0].buffer,
                &w_k.chunks[0].buffer,
                &w_v.chunks[0].buffer,
                y_q.buffer(),
                y_k.buffer(),
                y_v.buffer(),
            ],
            wx,
            wy,
        );
        Some((y_q, y_k, y_v))
    }

    fn rms_norm(
        &mut self,
        x: &Tensor,
        weight: Option<&Tensor>,
        eps: f32,
        mode: RmsNormMode,
    ) -> Tensor {
        let dim = *x.shape().last().unwrap();
        let num_rows = x.numel() / dim;
        let out = self
            .ops
            .alloc_tensor("fast-rms", x.shape().to_vec(), DType::F32);
        let (label, wgsl) = if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_32_exact() {
            ("rms-norm-vec4-sg32", rms_norm_vec4_sg32_wgsl())
        } else if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_64() {
            ("rms-norm-vec4-sg64", rms_norm_vec4_sg64_wgsl())
        } else if dim.is_multiple_of(4) {
            ("rms-norm-vec4", RMS_NORM_VEC4_WGSL)
        } else {
            ("rms-norm", RMS_NORM_WGSL)
        };
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let (wx, wy, grid_x) = dispatch_rows(num_rows);
        let u = RmsNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            mode: mode as u32,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let w_buf = weight
            .map(|t| t.buffer())
            .unwrap_or(&self.ops.ctx.dummy_storage);
        self.push_dispatch(pipe, &u, &[x.buffer(), w_buf, out.buffer()], wx, wy);
        out
    }

    fn layer_norm(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        eps: f32,
    ) -> Tensor {
        let dim = *x.shape().last().unwrap();
        let num_rows = x.numel() / dim;
        let out = self
            .ops
            .alloc_tensor("fast-ln", x.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let (label, wgsl) = if dim.is_multiple_of(4) && self.ops.ctx.can_use_subgroup_32_exact() {
            ("layer-norm-vec4-sg32", layer_norm_vec4_sg32_wgsl())
        } else {
            ("layer-norm", LAYER_NORM_WGSL)
        };
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let (wx, wy, grid_x) = dispatch_rows(num_rows);
        let u = LayerNormUniforms {
            num_rows: num_rows as u32,
            dim: dim as u32,
            eps,
            has_bias: u32::from(bias.is_some()),
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let b_buf = bias
            .map(|t| t.buffer())
            .unwrap_or(&self.ops.ctx.dummy_storage);
        self.push_dispatch(
            pipe,
            &u,
            &[x.buffer(), weight.buffer(), b_buf, out.buffer()],
            wx,
            wy,
        );
        out
    }

    fn norm_layer(&mut self, norm: &NormLayer, x: &Tensor) -> Tensor {
        match norm {
            NormLayer::Rms { weight, eps, mode } => self.rms_norm(x, weight.as_ref(), *eps, *mode),
            NormLayer::LayerNorm { weight, bias, eps } => {
                self.layer_norm(x, weight, bias.as_ref(), *eps)
            }
        }
    }

    /// Fused in-place `resid += delta; out = norm(resid)` (requires `dim % 4 == 0`).
    fn add_and_norm(&mut self, norm: &NormLayer, resid: &Tensor, delta: &Tensor) -> Tensor {
        let dim = *resid.shape().last().unwrap();
        let num_rows = resid.numel() / dim;
        let out = self
            .ops
            .alloc_tensor("fast-add-norm", resid.shape().to_vec(), DType::F32);
        let (wx, wy, grid_x) = dispatch_rows(num_rows);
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
                    num_rows: num_rows as u32,
                    dim: dim as u32,
                    eps: *eps,
                    mode: *mode as u32,
                    grid_x,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let w_buf = weight
                    .as_ref()
                    .map(|t| t.buffer())
                    .unwrap_or(&self.ops.ctx.dummy_storage);
                self.push_dispatch(
                    pipe,
                    &u,
                    &[resid.buffer(), delta.buffer(), w_buf, out.buffer()],
                    wx,
                    wy,
                );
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
                let (label, wgsl) = if self.ops.ctx.can_use_subgroup_32_exact() {
                    ("fast-add-layer-norm-sg32", fast_add_layer_norm_sg32_wgsl())
                } else {
                    ("fast-add-layer-norm", FAST_ADD_LAYER_NORM_WGSL)
                };
                let pipe = self
                    .ops
                    .kernels
                    .get_or_compile_with_layout(label, wgsl, "main", &entries);
                let u = LayerNormUniforms {
                    num_rows: num_rows as u32,
                    dim: dim as u32,
                    eps: *eps,
                    has_bias: u32::from(bias.is_some()),
                    grid_x,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let b_buf = bias
                    .as_ref()
                    .map(|t| t.buffer())
                    .unwrap_or(&self.ops.ctx.dummy_storage);
                self.push_dispatch(
                    pipe,
                    &u,
                    &[
                        resid.buffer(),
                        delta.buffer(),
                        weight.buffer(),
                        b_buf,
                        out.buffer(),
                    ],
                    wx,
                    wy,
                );
            }
        }
        out
    }

    fn add(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-add", a.shape().to_vec(), DType::F32);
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
        let (wx, wy) = dispatch_2d(a.numel(), 256);
        let u = LenUniforms {
            len: a.numel() as u32,
            a: 0,
            b: 0,
            c: 0,
        };
        self.push_dispatch(pipe, &u, &[a.buffer(), b.buffer(), out.buffer()], wx, wy);
        out
    }

    /// What a routed sublayer reads: the router's mixture of `sources` after the sublayer's norm.
    fn route_normed(&mut self, sources: &[&Tensor], router: &Router) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-route", sources[0].shape().to_vec(), DType::F32);
        let rows = out.numel() / router.dim;
        let (wx, wy, grid_x) = dispatch_rows(rows);
        let buffers: Vec<&wgpu::Buffer> = sources
            .iter()
            .copied()
            .chain([&router.packed, &out])
            .map(|t| t.buffer())
            .collect();
        let pipe = router.pipeline(self.ops, RouteAux::Only);
        self.push_dispatch(pipe, &router.uniforms(rows, grid_x), &buffers, wx, wy);
        out
    }

    /// Queries `[rows, n_heads, dim]` through each head's bilinear map.
    fn head_map(&mut self, q: &Tensor, map: &HeadMap, input: HeadMapInput<'_>) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-head-map", q.shape().to_vec(), DType::F32);
        let rows = q.numel() / (map.n_heads * map.dim);
        let (wx, wy, grid_x) = dispatch_rows(rows.div_ceil(HEAD_MAP_ROWS) * map.n_heads);
        let u = input.uniforms(rows, map, grid_x);
        let ctx = &self.ops.ctx;
        let buffers = [q.buffer(), map.buffer(), input.weight(ctx), out.buffer()];
        self.push_dispatch(map.pipeline(self.ops), &u, &buffers, wx, wy);
        out
    }

    fn silu_mul(&mut self, gate: &Tensor, up: &Tensor) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-silu-mul", gate.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "silu-mul",
            SILU_MUL_WGSL,
            "main",
            &entries,
        );
        let (wx, wy) = dispatch_2d(gate.numel(), 256);
        let u = LenUniforms {
            len: gate.numel() as u32,
            a: 0,
            b: 0,
            c: 0,
        };
        self.push_dispatch(
            pipe,
            &u,
            &[gate.buffer(), up.buffer(), out.buffer()],
            wx,
            wy,
        );
        out
    }

    fn gelu_mul(&mut self, gate: &Tensor, up: &Tensor) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-gelu-mul", gate.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "gelu-mul",
            GELU_MUL_WGSL,
            "main",
            &entries,
        );
        let (wx, wy) = dispatch_2d(gate.numel(), 256);
        let u = LenUniforms {
            len: gate.numel() as u32,
            a: 1, // gelu_pytorch_tanh
            b: 0,
            c: 0,
        };
        self.push_dispatch(
            pipe,
            &u,
            &[gate.buffer(), up.buffer(), out.buffer()],
            wx,
            wy,
        );
        out
    }

    fn unary_act(&mut self, x: &Tensor, mode: u32) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-act", x.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "unary-act",
            UNARY_ACT_WGSL,
            "main",
            &entries,
        );
        let (wx, wy) = dispatch_2d(x.numel(), 256);
        let u = LenUniforms {
            len: x.numel() as u32,
            a: mode,
            b: 0,
            c: 0,
        };
        self.push_dispatch(pipe, &u, &[x.buffer(), out.buffer()], wx, wy);
        out
    }

    fn softcap(&mut self, x: &Tensor, cap: f32) -> Tensor {
        let out = self
            .ops
            .alloc_tensor("fast-softcap", x.shape().to_vec(), DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
        ];
        let pipe =
            self.ops
                .kernels
                .get_or_compile_with_layout("softcap", SOFTCAP_WGSL, "main", &entries);
        let (wx, wy) = dispatch_2d(x.numel(), 256);
        let u = SoftcapUniforms {
            len: x.numel() as u32,
            cap,
            _pad0: 0,
            _pad1: 0,
        };
        self.push_dispatch(pipe, &u, &[x.buffer(), out.buffer()], wx, wy);
        out
    }

    fn gather_token_rows(&mut self, x: &Tensor, pos: &[u32]) -> Result<Tensor> {
        let shape = x.shape();
        let (batch, seq_len, dim) = (shape[0], shape[1], shape[2]);
        for &p in pos {
            if (p as usize) >= seq_len {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "logits position {p} out of range for seq_len {seq_len}"
                )));
            }
        }
        if pos.is_empty() {
            return Ok(Tensor::unpooled(
                &self.ops.ctx,
                "fast-gather-empty",
                vec![batch, 0, dim],
                DType::F32,
            ));
        }
        let pos_t = Tensor::from_u32_slice(&self.ops.ctx, "fast-gather-pos", vec![pos.len()], pos)?;
        let out =
            self.ops
                .alloc_tensor("fast-gather-rows", vec![batch, pos.len(), dim], DType::F32);
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let pipe = self.ops.kernels.get_or_compile_with_layout(
            "hook-gather-rows",
            HOOK_GATHER_ROWS_WGSL,
            "main",
            &entries,
        );
        let u = GatherRowsUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            n_pos: pos.len() as u32,
        };
        let (wx, wy) = dispatch_2d(batch * pos.len() * dim, 256);
        self.push_dispatch(
            pipe,
            &u,
            &[x.buffer(), pos_t.buffer(), out.buffer()],
            wx,
            wy,
        );
        self.transients.push(pos_t);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv(
        &mut self,
        q_buf: &wgpu::Buffer,
        k_buf: &wgpu::Buffer,
        v_buf: &wgpu::Buffer,
        q_norm_w: &wgpu::Buffer,
        k_norm_w: &wgpu::Buffer,
        inv_freq: &wgpu::Buffer,
        kv: &KvCache,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        eps: f32,
        attn_scaling: f32,
        norm_mode: u32,
        flags: u32,
    ) {
        let entries = [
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
        let use_sg32 = self.ops.ctx.can_use_subgroup_32_exact()
            && head_dim <= 256
            && head_dim.is_multiple_of(4)
            && (rotary_dim == 0 || matches!(rotary_dim, 8 | 16 | 32 | 64 | 128 | 256));
        let (label, wgsl) = if use_sg32 {
            (
                "fast-qk-norm-rope-kv-sg32",
                fast_qk_norm_rope_kv_sg32_wgsl(),
            )
        } else {
            ("fast-qk-norm-rope-kv", FAST_QK_NORM_ROPE_KV_WGSL)
        };
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let total_jobs = if (flags & 16) != 0 {
            batch * seq_len * n_heads
        } else {
            batch * seq_len * (n_heads + n_kv_heads)
        };
        let wg_count = if use_sg32 {
            total_jobs.div_ceil(4)
        } else {
            total_jobs
        };
        let (wx, wy, grid_x) = dispatch_rows(wg_count);
        let u = QkNormRopeKvUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            max_seq: kv.max_seq as u32,
            pos_offset: pos_offset as u32,
            eps,
            attn_scaling,
            norm_mode,
            flags,
            grid_x,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.push_dispatch(
            pipe,
            &u,
            &[
                q_buf,
                k_buf,
                v_buf,
                q_norm_w,
                k_norm_w,
                inv_freq,
                kv.k.buffer(),
                kv.v.buffer(),
            ],
            wx,
            wy,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_prefill(
        &mut self,
        q: &Tensor,
        kv: &KvCache,
        gate: Option<&Tensor>,
        gate_mode: u32,
        batch: usize,
        seq_q: usize,
        total_kv: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        scale: f32,
        softcap: Option<f32>,
    ) -> Tensor {
        let z_out = self.ops.alloc_tensor(
            "fast-flash-z",
            vec![batch, seq_q, n_heads * head_dim],
            DType::F32,
        );
        let has_sg32 = self.ops.ctx.can_use_subgroup_32_exact();
        let (label, wgsl, bq) = if head_dim <= 64 && has_sg32 {
            (
                "fast-flash-prefill-hd64-sg32",
                fast_flash_prefill_hd64_sg32_wgsl(),
                16usize,
            )
        } else if head_dim <= 128 && has_sg32 {
            (
                "fast-flash-prefill-hd128-sg32",
                fast_flash_prefill_hd128_sg32_wgsl(),
                16usize,
            )
        } else if head_dim <= 128 {
            (
                "fast-flash-prefill-hd128",
                FAST_FLASH_PREFILL_HD128_WGSL,
                8usize,
            )
        } else if has_sg32 {
            (
                "fast-flash-prefill-hd256-sg32",
                fast_flash_prefill_hd256_sg32_wgsl(),
                8usize,
            )
        } else {
            (
                "fast-flash-prefill-hd256",
                FAST_FLASH_PREFILL_HD256_WGSL,
                4usize,
            )
        };
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_storage(5, false),
        ];
        let pipe = self
            .ops
            .kernels
            .get_or_compile_with_layout(label, wgsl, "main", &entries);
        let q_blocks = seq_q.div_ceil(bq);
        let (wx, wy, grid_x) = dispatch_rows(batch * n_heads * q_blocks);
        let u = FlashPrefillUniforms {
            batch: batch as u32,
            seq_q: seq_q as u32,
            total_kv: total_kv as u32,
            max_seq: kv.max_seq as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_offset: pos_offset as u32,
            scale,
            sliding_window: kv.sliding_window.unwrap_or(0) as u32,
            softcap: softcap.unwrap_or(0.0),
            gate_mode,
            grid_x,
            q_blocks: q_blocks as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let gate_buf = gate
            .map(|t| t.buffer())
            .unwrap_or(&self.ops.ctx.dummy_storage);
        self.push_dispatch(
            pipe,
            &u,
            &[
                q.buffer(),
                kv.k.buffer(),
                kv.v.buffer(),
                gate_buf,
                z_out.buffer(),
            ],
            wx,
            wy,
        );
        z_out
    }

    fn mlp(&mut self, mlp: &MlpLayer, x: &Tensor) -> Result<Tensor> {
        match mlp {
            MlpLayer::DenseGated {
                gate_proj,
                up_proj,
                down_proj,
                act,
                ..
            } => {
                let act_out =
                    if let Some(fused) = self.try_tiled_gate_up_act(x, gate_proj, up_proj, *act) {
                        fused
                    } else {
                        let g = self.linear(x, gate_proj, None)?;
                        let u = self.linear(x, up_proj, None)?;
                        let a = match act {
                            GatedAct::Silu => self.silu_mul(&g, &u),
                            GatedAct::GeluTanh => self.gelu_mul(&g, &u),
                        };
                        drop(g);
                        drop(u);
                        a
                    };
                let out = self.linear(&act_out, down_proj, None)?;
                drop(act_out);
                Ok(out)
            }
            MlpLayer::DenseUngated {
                fc_proj,
                fc_bias,
                out_proj,
                out_bias,
                act,
                ..
            } => {
                let ep_mode = match act {
                    UngatedAct::GeluErf => 2u32,
                    UngatedAct::GeluTanh => 3u32,
                };
                let (fc, fused_epi) =
                    self.linear_epilogue(x, fc_proj, fc_bias.as_ref(), ep_mode)?;
                let act_out = if fused_epi {
                    fc
                } else {
                    let mode = match act {
                        UngatedAct::GeluErf => 1u32,
                        UngatedAct::GeluTanh => 2u32,
                    };
                    let a = self.unary_act(&fc, mode);
                    drop(fc);
                    a
                };
                let out = self.linear(&act_out, out_proj, out_bias.as_ref())?;
                drop(act_out);
                Ok(out)
            }
            MlpLayer::SparseMoe(_) => Err(MelatoninError::Unsupported(
                "SparseMoe falls back to standard forward".into(),
            )),
        }
    }

    /// Encode final logits selection + norm + lm_head + optional softcap directly into the pass.
    fn encode_logits_head(
        &mut self,
        x: &Tensor,
        x_is_normed: bool,
        norm_final: &NormLayer,
        lm_head: &Matrix,
        final_softcap: Option<f32>,
        logits_mode: &LogitsMode,
    ) -> Result<Tensor> {
        let shape = x.shape();
        let (batch, seq_len, _dim) = (shape[0], shape[1], shape[2]);
        let vocab = lm_head.rows;

        match logits_mode {
            LogitsMode::None => Ok(Tensor::unpooled(
                &self.ops.ctx,
                "fast-logits-empty",
                vec![batch, 0, vocab],
                DType::F32,
            )),
            LogitsMode::Positions(pos) if pos.is_empty() => Ok(Tensor::unpooled(
                &self.ops.ctx,
                "fast-logits-empty",
                vec![batch, 0, vocab],
                DType::F32,
            )),
            LogitsMode::All => {
                let h = if x_is_normed {
                    x.clone()
                } else {
                    self.norm_layer(norm_final, x)
                };
                let raw = self.linear(&h, lm_head, None)?;
                drop(h);
                if let Some(cap) = final_softcap {
                    let sc = self.softcap(&raw, cap);
                    drop(raw);
                    Ok(sc)
                } else {
                    Ok(raw)
                }
            }
            LogitsMode::Last => {
                let h = if seq_len == 1 {
                    if x_is_normed {
                        x.clone()
                    } else {
                        self.norm_layer(norm_final, x)
                    }
                } else if x_is_normed {
                    self.gather_token_rows(x, &[(seq_len - 1) as u32])?
                } else {
                    let sel = self.gather_token_rows(x, &[(seq_len - 1) as u32])?;
                    let normed = self.norm_layer(norm_final, &sel);
                    drop(sel);
                    normed
                };
                let raw = self.linear(&h, lm_head, None)?;
                drop(h);
                if let Some(cap) = final_softcap {
                    let sc = self.softcap(&raw, cap);
                    drop(raw);
                    Ok(sc)
                } else {
                    Ok(raw)
                }
            }
            LogitsMode::Positions(pos) => {
                let h = if x_is_normed {
                    self.gather_token_rows(x, pos)?
                } else {
                    let sel = self.gather_token_rows(x, pos)?;
                    let normed = self.norm_layer(norm_final, &sel);
                    drop(sel);
                    normed
                };
                let raw = self.linear(&h, lm_head, None)?;
                drop(h);
                if let Some(cap) = final_softcap {
                    let sc = self.softcap(&raw, cap);
                    drop(raw);
                    Ok(sc)
                } else {
                    Ok(raw)
                }
            }
        }
    }
}

// =============================================================================
// Eligibility checks (guarantee exact behavior on all exotic architectures)
// =============================================================================

pub(crate) fn can_fast_prefill_qwen3(m: &Qwen3Model) -> bool {
    let info = m.info();
    info.head_dim <= 256 && info.head_dim.is_multiple_of(4) && info.hidden_size.is_multiple_of(4)
}

pub(crate) fn can_fast_prefill_decoder(m: &DecoderModel) -> bool {
    let info = m.info();
    if m.ple.is_some()
        || (m.routing.is_some() && !m.routes_plainly())
        || !info.hidden_size.is_multiple_of(4)
    {
        return false;
    }
    for blk in &m.blocks {
        if blk.ple.is_some() || blk.layer_scalar.is_some() {
            return false;
        }
        if matches!(blk.mlp, MlpLayer::SparseMoe(_)) {
            return false;
        }
        match &blk.mixer {
            MixerLayer::SoftmaxAttn(a) => {
                if a.head_dim > 256 || !a.head_dim.is_multiple_of(4) || a.kv_shared_source.is_some()
                {
                    return false;
                }
                if a.qk_silu || a.q_map.is_some() {
                    if a.fused_bilinear().is_none() {
                        return false;
                    }
                    continue;
                }
                if let Some((n, full_w)) = &a.q_norm
                    && (*full_w || !matches!(n, NormLayer::Rms { .. }))
                {
                    return false;
                }
                if let Some((n, full_w)) = &a.k_norm
                    && (*full_w || !matches!(n, NormLayer::Rms { .. }))
                {
                    return false;
                }
                if let (
                    Some((
                        NormLayer::Rms {
                            eps: q_eps,
                            mode: q_mode,
                            ..
                        },
                        _,
                    )),
                    Some((
                        NormLayer::Rms {
                            eps: k_eps,
                            mode: k_mode,
                            ..
                        },
                        _,
                    )),
                ) = (&a.q_norm, &a.k_norm)
                    && (q_eps.to_bits() != k_eps.to_bits() || q_mode != k_mode)
                {
                    return false;
                }
                if let Some(vn) = &a.v_norm {
                    let NormLayer::Rms {
                        mode: RmsNormMode::Weightless,
                        eps: v_eps,
                        ..
                    } = vn
                    else {
                        return false;
                    };
                    if let Some((NormLayer::Rms { eps: q_eps, .. }, _)) = &a.q_norm
                        && v_eps.to_bits() != q_eps.to_bits()
                    {
                        return false;
                    }
                    if let Some((NormLayer::Rms { eps: k_eps, .. }, _)) = &a.k_norm
                        && v_eps.to_bits() != k_eps.to_bits()
                    {
                        return false;
                    }
                }
                if matches!(a.qkv, QkvProjection::Fused { .. })
                    && (a.q_norm.is_some() || a.k_norm.is_some() || a.v_norm.is_some())
                {
                    return false;
                }
            }
            MixerLayer::GatedDeltaNet(dn) => {
                if dn.conv_kernel_size == 0 || dn.conv_kernel_size > 8 || dn.d_k > 128 {
                    return false;
                }
            }
        }
    }
    true
}

// =============================================================================
// Core body encoders for Qwen3Model and DecoderModel
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn encode_qwen3_body(
    rec: &mut PassRecorder<'_>,
    m: &Qwen3Model,
    input_ids: &[u32],
    batch_size: usize,
    seq_len: usize,
    session: &Session,
    pos_offset: usize,
    logits_mode: &LogitsMode,
) -> Result<Tensor> {
    let info = m.info();
    let eps = m.config.rms_norm_eps;
    let n_heads = info.num_attention_heads;
    let n_kv_heads = info.num_key_value_heads;
    let head_dim = info.head_dim;
    let scale = (head_dim as f32).powf(-0.5);
    let total_kv = pos_offset + seq_len;

    let resid = rec.embed(input_ids, batch_size, seq_len, &m.embed_tokens)?;
    let n_layers = m.layers.len();

    let mut cur_norm = m.layers.first().map(|first| {
        rec.rms_norm(
            &resid,
            Some(&first.input_layernorm),
            eps,
            RmsNormMode::Standard,
        )
    });

    for (l, layer) in m.layers.iter().enumerate() {
        let ln1 = cur_norm.take().unwrap();
        let (q, k, v) = if layer.q_bias.is_none()
            && layer.k_bias.is_none()
            && layer.v_bias.is_none()
            && let Some(qkv) = rec.try_tiled_qkv(&ln1, &layer.q_proj, &layer.k_proj, &layer.v_proj)
        {
            qkv
        } else {
            let q = rec.linear(&ln1, &layer.q_proj, layer.q_bias.as_ref())?;
            let k = rec.linear(&ln1, &layer.k_proj, layer.k_bias.as_ref())?;
            let v = rec.linear(&ln1, &layer.v_proj, layer.v_bias.as_ref())?;
            (q, k, v)
        };
        drop(ln1);

        let kv = session
            .kv_layer(l)
            .ok_or_else(|| MelatoninError::Config(format!("missing KV cache layer {l}")))?;
        rec.qk_norm_rope_kv(
            q.buffer(),
            k.buffer(),
            v.buffer(),
            layer.q_norm.buffer(),
            layer.k_norm.buffer(),
            m.inv_freq.buffer(),
            kv,
            batch_size,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            pos_offset,
            eps,
            1.0,
            0,
            1 | 2 | 4,
        );
        drop(k);
        drop(v);

        let attn_z = rec.flash_prefill(
            &q, kv, None, 0, batch_size, seq_len, total_kv, n_heads, n_kv_heads, head_dim,
            pos_offset, scale, None,
        );
        drop(q);

        let attn_out = rec.linear(&attn_z, &layer.o_proj, layer.o_bias.as_ref())?;
        drop(attn_z);

        let ln2_layer = NormLayer::Rms {
            weight: Some(layer.post_attention_layernorm.clone()),
            eps,
            mode: RmsNormMode::Standard,
        };
        let ln2 = rec.add_and_norm(&ln2_layer, &resid, &attn_out);
        drop(attn_out);

        let act = if let Some(fused) =
            rec.try_tiled_gate_up_act(&ln2, &layer.gate_proj, &layer.up_proj, GatedAct::Silu)
        {
            drop(ln2);
            fused
        } else {
            let gate = rec.linear(&ln2, &layer.gate_proj, None)?;
            let up = rec.linear(&ln2, &layer.up_proj, None)?;
            drop(ln2);
            let a = rec.silu_mul(&gate, &up);
            drop(gate);
            drop(up);
            a
        };
        let mlp_out = rec.linear(&act, &layer.down_proj, None)?;
        drop(act);

        if l + 1 < n_layers {
            let next_ln1 = NormLayer::Rms {
                weight: Some(m.layers[l + 1].input_layernorm.clone()),
                eps,
                mode: RmsNormMode::Standard,
            };
            cur_norm = Some(rec.add_and_norm(&next_ln1, &resid, &mlp_out));
        } else {
            // Last layer: if LogitsMode::All (or seq_len == 1), fuse resid += mlp_out + norm_final!
            // For LogitsMode::Last/Positions with seq_len > 1, only add resid (norm runs on selected rows).
            let fuse_final = matches!(logits_mode, LogitsMode::All)
                || (matches!(logits_mode, LogitsMode::Last) && seq_len == 1);
            if fuse_final {
                let norm_f = NormLayer::Rms {
                    weight: Some(m.norm.clone()),
                    eps,
                    mode: RmsNormMode::Standard,
                };
                cur_norm = Some(rec.add_and_norm(&norm_f, &resid, &mlp_out));
            } else if !matches!(logits_mode, LogitsMode::None) {
                let next_r = rec.add(&resid, &mlp_out);
                drop(mlp_out);
                let norm_f = NormLayer::Rms {
                    weight: Some(m.norm.clone()),
                    eps,
                    mode: RmsNormMode::Standard,
                };
                let logits =
                    rec.encode_logits_head(&next_r, false, &norm_f, &m.lm_head, None, logits_mode)?;
                drop(next_r);
                drop(resid);
                return Ok(logits);
            }
        }
        drop(mlp_out);
    }

    let norm_f = NormLayer::Rms {
        weight: Some(m.norm.clone()),
        eps,
        mode: RmsNormMode::Standard,
    };
    let (head_in, is_normed) = match cur_norm {
        Some(n) => (n, true),
        None => (resid.clone(), false),
    };
    let logits =
        rec.encode_logits_head(&head_in, is_normed, &norm_f, &m.lm_head, None, logits_mode)?;
    drop(head_in);
    drop(resid);
    Ok(logits)
}

/// The streams of a routed model: the embedding, the sum each closed cell left, and the running one.
struct Cells<'a> {
    routing: &'a ResidualRouting,
    bank: Vec<Tensor>,
    running: Option<Tensor>,
}

impl Cells<'_> {
    fn sources(&self) -> Vec<&Tensor> {
        self.bank.iter().chain(&self.running).collect()
    }

    fn write(&mut self, rec: &mut PassRecorder<'_>, out: Tensor) {
        self.running = Some(match self.running.take() {
            Some(cell) => rec.add(&cell, &out),
            None => out,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_decoder_body(
    rec: &mut PassRecorder<'_>,
    m: &DecoderModel,
    input_ids: &[u32],
    batch_size: usize,
    seq_len: usize,
    session: &Session,
    pos_offset: usize,
    logits_mode: &LogitsMode,
) -> Result<Tensor> {
    let total_kv = pos_offset + seq_len;
    let mut resid = rec.embed(input_ids, batch_size, seq_len, &m.embed_tokens)?;
    if let Some(sc) = m.embed_scale {
        let scaled = rec.scale(&resid, sc);
        drop(resid);
        resid = scaled;
    }
    if let Some(wpe) = &m.pos_embed {
        let added = rec.add_pos_embed(&resid, wpe, pos_offset);
        drop(resid);
        resid = added;
    }
    if let Some(norm) = &m.embed_norm {
        let normed = rec.norm_layer(norm, &resid);
        drop(resid);
        resid = normed;
    }

    let n_blocks = m.blocks.len();
    let mut cur_norm: Option<Tensor> = None;
    let mut cells = m.routing.as_ref().map(|routing| Cells {
        routing,
        bank: vec![resid.clone()],
        running: None,
    });

    for (l, blk) in m.blocks.iter().enumerate() {
        let mixer_in = if let Some(cells) = &cells
            && let Some(router) = &cells.routing.attn[l]
        {
            rec.route_normed(&cells.sources(), router)
        } else if let Some(n1) = &blk.n1 {
            match cur_norm.take() {
                Some(n) => n,
                None => rec.norm_layer(n1, &resid),
            }
        } else {
            cur_norm = None;
            resid.clone()
        };

        let attn_out = match &blk.mixer {
            MixerLayer::SoftmaxAttn(a) => {
                let kv = session.kv_layer(l).ok_or_else(|| {
                    MelatoninError::Config(format!("missing KV cache for layer {l}"))
                })?;
                let mut gate_t: Option<Tensor> = None;
                let mut gate_mode = 0u32;

                let q_for_attn = match &a.qkv {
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
                        let (q_raw, k_t, v_t) = if !*k_eq_v
                            && q_bias.is_none()
                            && k_bias.is_none()
                            && v_bias.is_none()
                            && let (Some(kp), Some(vp)) = (k_proj.as_ref(), v_proj.as_ref())
                            && let Some((yq, yk, yv)) = rec.try_tiled_qkv(&mixer_in, q_proj, kp, vp)
                        {
                            (yq, yk, Some(yv))
                        } else {
                            let q_raw = rec.linear(&mixer_in, q_proj, q_bias.as_ref())?;
                            let kp = k_proj.as_ref().expect("k_proj present");
                            let k_t = rec.linear(&mixer_in, kp, k_bias.as_ref())?;
                            let v_t = if *k_eq_v {
                                None
                            } else {
                                let vp = v_proj.as_ref().expect("v_proj present");
                                Some(rec.linear(&mixer_in, vp, v_bias.as_ref())?)
                            };
                            (q_raw, k_t, v_t)
                        };

                        let q_active = if *q_has_gate {
                            gate_mode = 1;
                            let q_sp = rec.ops.alloc_tensor(
                                "fast-q-sp",
                                vec![batch_size, seq_len, a.n_heads * a.head_dim],
                                DType::F32,
                            );
                            let g_sp = rec.ops.alloc_tensor(
                                "fast-g-sp",
                                vec![batch_size, seq_len, a.n_heads * a.head_dim],
                                DType::F32,
                            );
                            let entries = [
                                bgl_uniform_dynamic(0),
                                bgl_storage(1, true),
                                bgl_storage(2, false),
                                bgl_storage(3, false),
                            ];
                            let pipe = rec.ops.kernels.get_or_compile_with_layout(
                                "split-q-gate",
                                SPLIT_Q_GATE_WGSL,
                                "main",
                                &entries,
                            );
                            let (wx, wy) =
                                dispatch_2d(batch_size * seq_len * a.n_heads * a.head_dim, 256);
                            let u = LenUniforms {
                                len: (batch_size * seq_len * a.n_heads) as u32,
                                a: a.head_dim as u32,
                                b: 0,
                                c: 0,
                            };
                            rec.push_dispatch(
                                pipe,
                                &u,
                                &[q_raw.buffer(), q_sp.buffer(), g_sp.buffer()],
                                wx,
                                wy,
                            );
                            drop(q_raw);
                            gate_t = Some(g_sp);
                            q_sp
                        } else {
                            q_raw
                        };

                        if let Some((map, q_input, k_eps)) = a.fused_bilinear() {
                            let v = v_t.as_ref().expect("v_proj present");
                            let dummy = &rec.ops.ctx.dummy_storage;
                            rec.qk_norm_rope_kv(
                                &rec.ops.ctx.dummy_storage_rw,
                                k_t.buffer(),
                                v.buffer(),
                                dummy,
                                dummy,
                                dummy,
                                kv,
                                batch_size,
                                seq_len,
                                a.n_kv_heads,
                                a.n_kv_heads,
                                a.head_dim,
                                0,
                                pos_offset,
                                k_eps,
                                1.0,
                                RmsNormMode::Weightless as u32,
                                SILU_K_KV_FLAGS,
                            );
                            rec.head_map(&q_active, map, q_input)
                        } else {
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
                                        .unwrap_or(&rec.ops.ctx.dummy_storage)
                                }
                                _ => &rec.ops.ctx.dummy_storage,
                            };
                            let k_nw = match &a.k_norm {
                                Some((NormLayer::Rms { weight, eps, mode }, _)) => {
                                    flags |= 2;
                                    norm_eps = *eps;
                                    norm_mode = *mode as u32;
                                    weight
                                        .as_ref()
                                        .map(|t| t.buffer())
                                        .unwrap_or(&rec.ops.ctx.dummy_storage)
                                }
                                _ => &rec.ops.ctx.dummy_storage,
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
                                    (rc.inv_freq.buffer(), rc.rotary_dim, rc.attn_scaling)
                                }
                                None => (&rec.ops.ctx.dummy_storage, 0usize, 1.0f32),
                            };
                            let v_buf = v_t
                                .as_ref()
                                .map(|t| t.buffer())
                                .unwrap_or(&rec.ops.ctx.dummy_storage);
                            rec.qk_norm_rope_kv(
                                q_active.buffer(),
                                k_t.buffer(),
                                v_buf,
                                q_nw,
                                k_nw,
                                inv_freq_buf,
                                kv,
                                batch_size,
                                seq_len,
                                a.n_heads,
                                a.n_kv_heads,
                                a.head_dim,
                                rotary_dim,
                                pos_offset,
                                norm_eps,
                                attn_scaling,
                                norm_mode,
                                flags,
                            );
                            drop(k_t);
                            drop(v_t);
                            q_active
                        }
                    }
                    QkvProjection::Fused {
                        qkv_proj,
                        qkv_bias,
                        interleaved,
                    } => {
                        let qkv = rec.linear(&mixer_in, qkv_proj, qkv_bias.as_ref())?;
                        let q_t = rec.ops.alloc_tensor(
                            "fast-q-fused",
                            vec![batch_size, seq_len, a.n_heads * a.head_dim],
                            DType::F32,
                        );
                        if let Some(rc) = &a.rope {
                            let k_t = rec.ops.alloc_tensor(
                                "fast-k-fused",
                                vec![batch_size, seq_len, a.n_heads * a.head_dim],
                                DType::F32,
                            );
                            let v_t = rec.ops.alloc_tensor(
                                "fast-v-fused",
                                vec![batch_size, seq_len, a.n_heads * a.head_dim],
                                DType::F32,
                            );
                            let entries = [
                                bgl_uniform_dynamic(0),
                                bgl_storage(1, true),
                                bgl_storage(2, false),
                                bgl_storage(3, false),
                                bgl_storage(4, false),
                            ];
                            let pipe = rec.ops.kernels.get_or_compile_with_layout(
                                "split-qkv",
                                SPLIT_QKV_WGSL,
                                "main",
                                &entries,
                            );
                            let (wx, wy) =
                                dispatch_2d(batch_size * seq_len * a.n_heads * a.head_dim, 256);
                            let u = LenUniforms {
                                len: (batch_size * seq_len) as u32,
                                a: a.n_heads as u32,
                                b: a.head_dim as u32,
                                c: u32::from(!*interleaved),
                            };
                            rec.push_dispatch(
                                pipe,
                                &u,
                                &[qkv.buffer(), q_t.buffer(), k_t.buffer(), v_t.buffer()],
                                wx,
                                wy,
                            );
                            drop(qkv);
                            rec.qk_norm_rope_kv(
                                q_t.buffer(),
                                k_t.buffer(),
                                v_t.buffer(),
                                &rec.ops.ctx.dummy_storage,
                                &rec.ops.ctx.dummy_storage,
                                rc.inv_freq.buffer(),
                                kv,
                                batch_size,
                                seq_len,
                                a.n_heads,
                                a.n_kv_heads,
                                a.head_dim,
                                rc.rotary_dim,
                                pos_offset,
                                1e-6,
                                rc.attn_scaling,
                                0,
                                4,
                            );
                            drop(k_t);
                            drop(v_t);
                        } else {
                            let entries = [
                                bgl_uniform_dynamic(0),
                                bgl_storage(1, true),
                                bgl_storage(2, false),
                                bgl_storage(3, false),
                                bgl_storage(4, false),
                            ];
                            let pipe = rec.ops.kernels.get_or_compile_with_layout(
                                "fast-split-qkv-kv",
                                FAST_SPLIT_QKV_KV_WGSL,
                                "main",
                                &entries,
                            );
                            let (wx, wy) =
                                dispatch_2d(batch_size * seq_len * a.n_heads * a.head_dim, 256);
                            let u = SplitQkvKvUniforms {
                                batch: batch_size as u32,
                                seq_len: seq_len as u32,
                                n_heads: a.n_heads as u32,
                                head_dim: a.head_dim as u32,
                                max_seq: kv.max_seq as u32,
                                pos_offset: pos_offset as u32,
                                mode: u32::from(!*interleaved),
                                _pad: 0,
                            };
                            rec.push_dispatch(
                                pipe,
                                &u,
                                &[qkv.buffer(), q_t.buffer(), kv.k.buffer(), kv.v.buffer()],
                                wx,
                                wy,
                            );
                            drop(qkv);
                        }
                        q_t
                    }
                };

                if let Some(ag) = &a.attn_gate {
                    gate_mode = if ag.rows == a.n_heads { 2 } else { 1 };
                    gate_t = Some(rec.linear(&mixer_in, ag, None)?);
                }

                let z = rec.flash_prefill(
                    &q_for_attn,
                    kv,
                    gate_t.as_ref(),
                    gate_mode,
                    batch_size,
                    seq_len,
                    total_kv,
                    a.n_heads,
                    a.n_kv_heads,
                    a.head_dim,
                    pos_offset,
                    a.scale,
                    a.softcap,
                );
                drop(q_for_attn);
                drop(gate_t);
                let out = rec.linear(&z, &a.o_proj, a.o_bias.as_ref())?;
                drop(z);
                out
            }
            MixerLayer::GatedDeltaNet(dn) => {
                let rc = session.recurrent_layer(l).ok_or_else(|| {
                    MelatoninError::Config(format!("missing DeltaNet cache layer {l}"))
                })?;
                let key_dim = dn.n_k_heads * dn.d_k;
                let val_dim = dn.n_v_heads * dn.d_v;
                let conv_dim = 2 * key_dim + val_dim;

                let qkv_t = match &dn.qkv {
                    DeltaNetQkv::Fused(w) => rec.linear(&mixer_in, w, None)?,
                    DeltaNetQkv::Separate {
                        q_proj,
                        k_proj,
                        v_proj,
                    } => {
                        let qt = rec.linear(&mixer_in, q_proj, None)?;
                        let kt = rec.linear(&mixer_in, k_proj, None)?;
                        let vt = rec.linear(&mixer_in, v_proj, None)?;
                        let cat = rec.ops.alloc_tensor(
                            "fast-dn-cat",
                            vec![batch_size, seq_len, conv_dim],
                            DType::F32,
                        );
                        let entries = [
                            bgl_uniform_dynamic(0),
                            bgl_storage(1, true),
                            bgl_storage(2, true),
                            bgl_storage(3, true),
                            bgl_storage(4, false),
                        ];
                        let pipe = rec.ops.kernels.get_or_compile_with_layout(
                            "concat-3",
                            CONCAT_3_WGSL,
                            "main",
                            &entries,
                        );
                        let (wx, wy) = dispatch_2d(batch_size * seq_len * conv_dim, 256);
                        let u = LenUniforms {
                            len: (batch_size * seq_len) as u32,
                            a: key_dim as u32,
                            b: key_dim as u32,
                            c: val_dim as u32,
                        };
                        rec.push_dispatch(
                            pipe,
                            &u,
                            &[qt.buffer(), kt.buffer(), vt.buffer(), cat.buffer()],
                            wx,
                            wy,
                        );
                        drop(qt);
                        drop(kt);
                        drop(vt);
                        cat
                    }
                };

                let dn_q = rec.ops.alloc_tensor(
                    "fast-dn-q",
                    vec![batch_size, seq_len, dn.n_k_heads, dn.d_k],
                    DType::F32,
                );
                let dn_k = rec.ops.alloc_tensor(
                    "fast-dn-k",
                    vec![batch_size, seq_len, dn.n_k_heads, dn.d_k],
                    DType::F32,
                );
                let dn_v = rec.ops.alloc_tensor(
                    "fast-dn-v",
                    vec![batch_size, seq_len, dn.n_v_heads, dn.d_v],
                    DType::F32,
                );

                // 1. Causal Conv1D + tail update + SiLU + split3
                //    For prefill (`seq_len > 1`), use fully parallel `(b, t, c)` Conv1D + tiny
                //    in-place tail update (~30x faster than serial-over-`t`!).
                {
                    let u = Conv1dSplitUniforms {
                        batch: batch_size as u32,
                        seq_len: seq_len as u32,
                        key_dim: key_dim as u32,
                        val_dim: val_dim as u32,
                        kernel_size: dn.conv_kernel_size as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    if seq_len > 1 {
                        let entries = [
                            bgl_uniform_dynamic(0),
                            bgl_storage(1, true),
                            bgl_storage(2, true),
                            bgl_storage(3, true),
                            bgl_storage(4, false),
                            bgl_storage(5, false),
                            bgl_storage(6, false),
                        ];
                        let pipe = rec.ops.kernels.get_or_compile_with_layout(
                            "fast-conv1d-prefill-silu-split",
                            FAST_CONV1D_PREFILL_SILU_SPLIT_WGSL,
                            "main",
                            &entries,
                        );
                        let (wx, wy) = dispatch_2d(batch_size * seq_len * conv_dim, 256);
                        rec.push_dispatch(
                            pipe,
                            &u,
                            &[
                                qkv_t.buffer(),
                                rc.conv_tail.buffer(),
                                dn.conv_weight.buffer(),
                                dn_q.buffer(),
                                dn_k.buffer(),
                                dn_v.buffer(),
                            ],
                            wx,
                            wy,
                        );
                        let tail_entries = [
                            bgl_uniform_dynamic(0),
                            bgl_storage(1, true),
                            bgl_storage(2, false),
                        ];
                        let tail_pipe = rec.ops.kernels.get_or_compile_with_layout(
                            "fast-conv1d-tail-update-inplace",
                            FAST_CONV1D_TAIL_UPDATE_INPLACE_WGSL,
                            "main",
                            &tail_entries,
                        );
                        let (twx, twy) = dispatch_2d(batch_size * conv_dim, 256);
                        rec.push_dispatch(
                            tail_pipe,
                            &u,
                            &[qkv_t.buffer(), rc.conv_tail.buffer()],
                            twx,
                            twy,
                        );
                    } else {
                        let entries = [
                            bgl_uniform_dynamic(0),
                            bgl_storage(1, true),
                            bgl_storage(2, false),
                            bgl_storage(3, true),
                            bgl_storage(4, false),
                            bgl_storage(5, false),
                            bgl_storage(6, false),
                        ];
                        let pipe = rec.ops.kernels.get_or_compile_with_layout(
                            "fast-conv1d-inplace-silu-split",
                            FAST_CONV1D_INPLACE_SILU_SPLIT_WGSL,
                            "main",
                            &entries,
                        );
                        let (wx, wy) = dispatch_2d(batch_size * conv_dim, 256);
                        rec.push_dispatch(
                            pipe,
                            &u,
                            &[
                                qkv_t.buffer(),
                                rc.conv_tail.buffer(),
                                dn.conv_weight.buffer(),
                                dn_q.buffer(),
                                dn_k.buffer(),
                                dn_v.buffer(),
                            ],
                            wx,
                            wy,
                        );
                    }
                    drop(qkv_t);
                }

                let use_rule_sg32 = dn.d_k == 128 && rec.ops.ctx.can_use_subgroup_32_exact();

                // 2. Fused in-place L2 norm of Q and K (skipped when `deltanet-rule-dk128-sg32`
                //    fuses L2 norm directly in registers via bit 16!).
                if !use_rule_sg32 {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, false),
                        bgl_storage(2, false),
                    ];
                    let pipe = rec.ops.kernels.get_or_compile_with_layout(
                        "fast-l2-norm-qk-inplace",
                        FAST_L2_NORM_QK_INPLACE_WGSL,
                        "main",
                        &entries,
                    );
                    let n_rows = batch_size * seq_len * dn.n_k_heads;
                    let (wx, wy, grid_x) = dispatch_rows(2 * n_rows);
                    let u = L2NormQkUniforms {
                        num_rows: n_rows as u32,
                        dim: dn.d_k as u32,
                        eps: 1e-6,
                        q_scale: (dn.d_k as f32).powf(-0.5),
                        grid_x,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    rec.push_dispatch(pipe, &u, &[dn_q.buffer(), dn_k.buffer()], wx, wy);
                }
                let dn_q = match &dn.q_map {
                    Some(map) => rec.head_map(&dn_q, map, dn.map_input(use_rule_sg32)),
                    None => dn_q,
                };

                // 3. in_proj_a, in_proj_b -> beta, decay (fused hardware-f16 batch kernel!)
                let beta = rec.ops.alloc_tensor(
                    "fast-dn-beta",
                    vec![batch_size, seq_len, dn.n_v_heads],
                    DType::F32,
                );
                let decay = rec.ops.alloc_tensor(
                    "fast-dn-decay",
                    vec![batch_size, seq_len, dn.n_v_heads],
                    DType::F32,
                );
                let can_fuse_ab = rec.ops.ctx.has_shader_f16
                    && dn.in_proj_a.dtype == WeightDtype::F16
                    && dn.in_proj_b.dtype == WeightDtype::F16
                    && dn.in_proj_a.chunks.len() == 1
                    && dn.in_proj_b.chunks.len() == 1
                    && dn.in_proj_a.cols.is_multiple_of(4);
                if can_fuse_ab {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, true),
                        bgl_storage(5, true),
                        bgl_storage(6, false),
                        bgl_storage(7, false),
                    ];
                    let pipe = rec.ops.kernels.get_or_compile_with_layout(
                        "fast-deltanet-ab-batch-f16-hw",
                        FAST_DELTANET_AB_BATCH_F16_HW_WGSL,
                        "main",
                        &entries,
                    );
                    let n_tokens = batch_size * seq_len;
                    let total_wg = n_tokens.div_ceil(16) * dn.n_v_heads.div_ceil(16);
                    let (wx, wy, grid_x) = dispatch_rows(total_wg);
                    let u = DeltaNetAbBatchUniforms {
                        n_tokens: n_tokens as u32,
                        n_v_heads: dn.n_v_heads as u32,
                        k: dn.in_proj_a.cols as u32,
                        beta_scale: dn.beta_scale,
                        grid_x,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    rec.push_dispatch(
                        pipe,
                        &u,
                        &[
                            mixer_in.buffer(),
                            &dn.in_proj_a.chunks[0].buffer,
                            &dn.in_proj_b.chunks[0].buffer,
                            dn.a_log.buffer(),
                            dn.dt_bias.buffer(),
                            beta.buffer(),
                            decay.buffer(),
                        ],
                        wx,
                        wy,
                    );
                } else {
                    let a_raw = rec.linear(&mixer_in, &dn.in_proj_a, None)?;
                    let b_raw = rec.linear(&mixer_in, &dn.in_proj_b, None)?;
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, true),
                        bgl_storage(5, false),
                        bgl_storage(6, false),
                    ];
                    let pipe = rec.ops.kernels.get_or_compile_with_layout(
                        "deltanet-beta-decay",
                        DELTANET_BETA_DECAY_WGSL,
                        "main",
                        &entries,
                    );
                    let (wx, wy) = dispatch_2d(batch_size * seq_len * dn.n_v_heads, 256);
                    let u = BetaDecayUniforms {
                        n_tokens: (batch_size * seq_len) as u32,
                        n_v_heads: dn.n_v_heads as u32,
                        beta_scale: dn.beta_scale,
                        _pad: 0,
                    };
                    rec.push_dispatch(
                        pipe,
                        &u,
                        &[
                            a_raw.buffer(),
                            b_raw.buffer(),
                            dn.a_log.buffer(),
                            dn.dt_bias.buffer(),
                            beta.buffer(),
                            decay.buffer(),
                        ],
                        wx,
                        wy,
                    );
                    drop(a_raw);
                    drop(b_raw);
                }

                // 4. in_proj_z
                let z_gate = rec.linear(&mixer_in, &dn.in_proj_z, None)?;

                // 5. Register-unrolled DeltaNet recurrent rule (SG32 double-buffered + fused L2 norm!)
                let dn_o = rec.ops.alloc_tensor(
                    "fast-dn-o",
                    vec![batch_size, seq_len, dn.n_v_heads, dn.d_v],
                    DType::F32,
                );
                {
                    let entries = [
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
                    let (label, wgsl, jobs, n_v_blocks) = if use_rule_sg32 {
                        (
                            "deltanet-rule-dk128-sg32",
                            deltanet_rule_dk128_sg32_wgsl(),
                            batch_size * dn.n_v_heads * nvb,
                            nvb | dn.rule_norm_flag(),
                        )
                    } else if dn.d_k == 128 {
                        (
                            "deltanet-rule-dk128",
                            DELTANET_RULE_DK128_WGSL,
                            batch_size * dn.n_v_heads * nvb,
                            nvb,
                        )
                    } else if dn.d_k <= 128 {
                        (
                            "deltanet-rule-reg",
                            DELTANET_RULE_REG_WGSL,
                            batch_size * dn.n_v_heads * nvb,
                            nvb,
                        )
                    } else {
                        (
                            "deltanet-rule",
                            DELTANET_RULE_WGSL,
                            batch_size * dn.n_v_heads,
                            0,
                        )
                    };
                    let pipe = rec
                        .ops
                        .kernels
                        .get_or_compile_with_layout(label, wgsl, "main", &entries);
                    let (wx, wy, grid_x) = dispatch_rows(jobs);
                    let u = DeltaRuleUniforms {
                        batch: batch_size as u32,
                        seq_len: seq_len as u32,
                        n_k_heads: dn.n_k_heads as u32,
                        n_v_heads: dn.n_v_heads as u32,
                        d_k: dn.d_k as u32,
                        d_v: dn.d_v as u32,
                        grid_x,
                        n_v_blocks: n_v_blocks as u32,
                    };
                    rec.push_dispatch(
                        pipe,
                        &u,
                        &[
                            dn_q.buffer(),
                            dn_k.buffer(),
                            dn_v.buffer(),
                            beta.buffer(),
                            decay.buffer(),
                            rc.state.buffer(),
                            dn_o.buffer(),
                        ],
                        wx,
                        wy,
                    );
                    drop(dn_q);
                    drop(dn_k);
                    drop(dn_v);
                    drop(beta);
                    drop(decay);
                }

                // 6. Gated RMSNorm (SG32 4 rows/WG zero-barrier when available!)
                let normed_o = rec.ops.alloc_tensor(
                    "fast-dn-gated",
                    vec![batch_size, seq_len, val_dim],
                    DType::F32,
                );
                {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, false),
                    ];
                    let use_g_sg32 =
                        rec.ops.ctx.can_use_subgroup_32_exact() && dn.d_v.is_multiple_of(4);
                    let (label, wgsl) = rms_norm_gated_kernel(dn.gate_act, use_g_sg32);
                    let pipe = rec
                        .ops
                        .kernels
                        .get_or_compile_with_layout(label, wgsl, "main", &entries);
                    let n_rows = batch_size * seq_len * dn.n_v_heads;
                    let wg_cnt = if use_g_sg32 {
                        n_rows.div_ceil(4)
                    } else {
                        n_rows
                    };
                    let (wx, wy, grid_x) = dispatch_rows(wg_cnt);
                    let u = RmsNormGatedUniforms {
                        num_rows: n_rows as u32,
                        dim: dn.d_v as u32,
                        eps: dn.o_norm_eps,
                        grid_x,
                    };
                    rec.push_dispatch(
                        pipe,
                        &u,
                        &[
                            dn_o.buffer(),
                            z_gate.buffer(),
                            dn.o_norm_weight.buffer(),
                            normed_o.buffer(),
                        ],
                        wx,
                        wy,
                    );
                    drop(dn_o);
                    drop(z_gate);
                }

                let out = rec.linear(&normed_o, &dn.out_proj, None)?;
                drop(normed_o);
                out
            }
        };
        drop(mixer_in);

        if let Some(cells) = &mut cells {
            cells.write(rec, attn_out);
            let mlp_in = rec.route_normed(&cells.sources(), &cells.routing.mlp[l]);
            let mlp_out = rec.mlp(&blk.mlp, &mlp_in)?;
            drop(mlp_in);
            cells.write(rec, mlp_out);
            if (l + 1).is_multiple_of(cells.routing.cell_layers) || l + 1 == n_blocks {
                cells.bank.extend(cells.running.take());
            }
            continue;
        }

        let attn_delta = if let Some(post1) = &blk.post1 {
            let p = rec.norm_layer(post1, &attn_out);
            drop(attn_out);
            p
        } else {
            attn_out
        };

        if blk.parallel_residual {
            let mlp_in = match &blk.n2 {
                Some(n2) => rec.norm_layer(n2, &resid),
                None => resid.clone(),
            };
            let mlp_raw = rec.mlp(&blk.mlp, &mlp_in)?;
            drop(mlp_in);
            let mlp_delta = if let Some(post2) = &blk.post2 {
                let p = rec.norm_layer(post2, &mlp_raw);
                drop(mlp_raw);
                p
            } else {
                mlp_raw
            };
            let r1 = rec.add(&resid, &attn_delta);
            drop(attn_delta);
            drop(resid);
            resid = rec.add(&r1, &mlp_delta);
            drop(r1);
            drop(mlp_delta);
        } else {
            let mlp_in = if let Some(n2) = &blk.n2 {
                rec.add_and_norm(n2, &resid, &attn_delta)
            } else {
                let next_r = rec.add(&resid, &attn_delta);
                drop(resid);
                resid = next_r;
                resid.clone()
            };
            drop(attn_delta);

            let mlp_raw = rec.mlp(&blk.mlp, &mlp_in)?;
            drop(mlp_in);
            let mlp_delta = if let Some(post2) = &blk.post2 {
                let p = rec.norm_layer(post2, &mlp_raw);
                drop(mlp_raw);
                p
            } else {
                mlp_raw
            };

            let next_norm_opt = if l + 1 < n_blocks {
                m.blocks[l + 1].n1.as_ref()
            } else {
                let fuse_final = matches!(logits_mode, LogitsMode::All)
                    || (matches!(logits_mode, LogitsMode::Last) && seq_len == 1);
                if fuse_final {
                    Some(&m.norm_final)
                } else {
                    None
                }
            };

            if let Some(nn) = next_norm_opt {
                cur_norm = Some(rec.add_and_norm(nn, &resid, &mlp_delta));
            } else {
                let next_r = rec.add(&resid, &mlp_delta);
                drop(resid);
                resid = next_r;
            }
            drop(mlp_delta);
        }
    }

    if let Some(cells) = &cells {
        cur_norm = Some(rec.route_normed(&cells.sources(), &cells.routing.readout));
    }
    let (head_in, is_normed) = match cur_norm {
        Some(n) => (n, true),
        None => (resid.clone(), false),
    };
    let logits = rec.encode_logits_head(
        &head_in,
        is_normed,
        &m.norm_final,
        &m.lm_head,
        m.final_logit_softcapping,
        logits_mode,
    )?;
    drop(head_in);
    drop(resid);
    Ok(logits)
}

// =============================================================================
// Public fast prefill entrypoints
// =============================================================================

/// Build a temporary session when the caller passes `session == None` so stateless prefill still
/// uses FlashAttention with zero `attn.pattern` allocation.
fn make_temp_qwen3_session(m: &Qwen3Model, batch_size: usize, seq_len: usize) -> Session {
    let info = m.info();
    let layers = (0..info.num_layers)
        .map(|l| {
            LayerCache::Kv(KvCache::new(
                &m.ops.ctx,
                batch_size,
                info.num_key_value_heads,
                seq_len,
                info.head_dim,
                m.config.layer_sliding_window(l),
            ))
        })
        .collect();
    Session::new(layers, batch_size, seq_len)
}

fn make_temp_decoder_session(m: &DecoderModel, batch_size: usize, seq_len: usize) -> Session {
    let layers = m
        .blocks
        .iter()
        .map(|blk| match &blk.mixer {
            MixerLayer::SoftmaxAttn(a) => LayerCache::Kv(KvCache::new(
                &m.ops.ctx,
                batch_size,
                a.n_kv_heads,
                seq_len,
                a.head_dim,
                a.sliding_window,
            )),
            MixerLayer::GatedDeltaNet(dn) => LayerCache::Recurrent(DeltaNetCache::new(
                &m.ops.ctx,
                batch_size,
                dn.n_v_heads,
                dn.d_k,
                dn.d_v,
                2 * dn.n_k_heads * dn.d_k + dn.n_v_heads * dn.d_v,
                dn.conv_kernel_size,
            )),
        })
        .collect();
    Session::new(layers, batch_size, seq_len)
}

pub(crate) enum FastModelRef<'a> {
    Qwen3(&'a Qwen3Model),
    Decoder(&'a DecoderModel),
}

impl<'a> FastModelRef<'a> {
    fn ops(&self) -> &'a Ops {
        match self {
            FastModelRef::Qwen3(m) => &m.ops,
            FastModelRef::Decoder(m) => &m.ops,
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            FastModelRef::Qwen3(m) => m.info().vocab_size,
            FastModelRef::Decoder(m) => m.info().vocab_size,
        }
    }

    fn make_temp_session(&self, batch_size: usize, seq_len: usize) -> Session {
        match self {
            FastModelRef::Qwen3(m) => make_temp_qwen3_session(m, batch_size, seq_len),
            FastModelRef::Decoder(m) => make_temp_decoder_session(m, batch_size, seq_len),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_body(
        &self,
        rec: &mut PassRecorder<'_>,
        input_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        session: &Session,
        pos_offset: usize,
        logits_mode: &LogitsMode,
    ) -> Result<Tensor> {
        match self {
            FastModelRef::Qwen3(m) => encode_qwen3_body(
                rec,
                m,
                input_ids,
                batch_size,
                seq_len,
                session,
                pos_offset,
                logits_mode,
            ),
            FastModelRef::Decoder(m) => encode_decoder_body(
                rec,
                m,
                input_ids,
                batch_size,
                seq_len,
                session,
                pos_offset,
                logits_mode,
            ),
        }
    }
}

/// Run single-ComputePass fast prefill returning GPU logits `Tensor`.
pub(crate) async fn fast_prefill_tensor_async(
    model: FastModelRef<'_>,
    input_ids: &[u32],
    batch_size: usize,
    session: Option<&mut Session>,
    logits_mode: &LogitsMode,
) -> Result<Tensor> {
    if batch_size == 0 || !input_ids.len().is_multiple_of(batch_size) {
        return Err(MelatoninError::ShapeMismatch(format!(
            "input_ids len {} not divisible by batch_size {batch_size}",
            input_ids.len()
        )));
    }
    let seq_len = input_ids.len() / batch_size;
    if seq_len == 0 {
        return Err(MelatoninError::ShapeMismatch("empty input_ids".into()));
    }

    let ops = model.ops();
    let temp_session = if session.is_none() {
        Some(model.make_temp_session(batch_size, seq_len))
    } else {
        None
    };

    let (pos_offset, logits) = {
        let active_session = match session.as_deref() {
            Some(s) => s,
            None => temp_session.as_ref().unwrap(),
        };
        if active_session.batch_size != batch_size {
            return Err(MelatoninError::ShapeMismatch(format!(
                "session batch_size {} != {batch_size}",
                active_session.batch_size
            )));
        }
        let pos_offset = active_session.pos;
        if pos_offset + seq_len > active_session.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + {} exceeds session max_seq {}",
                pos_offset, seq_len, active_session.max_seq
            )));
        }

        let mut uniforms = ops.new_uniform_arena();
        let mut rec = PassRecorder::new(ops, &mut uniforms);
        let logits = model.encode_body(
            &mut rec,
            input_ids,
            batch_size,
            seq_len,
            active_session,
            pos_offset,
            logits_mode,
        )?;
        let mut encoder = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-prefill"),
            });
        let transients = rec.finish_into_single_pass(&mut encoder, "fast-prefill-pass");
        uniforms.upload();
        ops.ctx.queue.submit([encoder.finish()]);
        for t in transients {
            t.destroy_transient();
        }
        (pos_offset, logits)
    };

    if let Some(mut ts) = temp_session {
        ts.destroy_buffers();
    }
    if let Some(s) = session {
        s.pos = pos_offset + seq_len;
        if pos_offset > 0 {
            s.step += 1;
        }
    }
    Ok(logits)
}

/// Run single-ComputePass fast prefill AND coalesce optional host logits readback into ONE submit.
pub(crate) async fn fast_prefill_to_host_async(
    model: FastModelRef<'_>,
    input_ids: &[u32],
    batch_size: usize,
    session: Option<&mut Session>,
    logits_mode: &LogitsMode,
    read_logits: bool,
) -> Result<(Vec<f32>, Vec<usize>)> {
    if batch_size == 0 || !input_ids.len().is_multiple_of(batch_size) {
        return Err(MelatoninError::ShapeMismatch(format!(
            "input_ids len {} not divisible by batch_size {batch_size}",
            input_ids.len()
        )));
    }
    let seq_len = input_ids.len() / batch_size;
    if seq_len == 0 {
        return Err(MelatoninError::ShapeMismatch("empty input_ids".into()));
    }

    let ops = model.ops();
    let temp_session = if session.is_none() {
        Some(model.make_temp_session(batch_size, seq_len))
    } else {
        None
    };

    let (pos_offset, logits_vec, logits_shape) = {
        let active_session = match session.as_deref() {
            Some(s) => s,
            None => temp_session.as_ref().unwrap(),
        };
        if active_session.batch_size != batch_size {
            return Err(MelatoninError::ShapeMismatch(format!(
                "session batch_size {} != {batch_size}",
                active_session.batch_size
            )));
        }
        let pos_offset = active_session.pos;
        if pos_offset + seq_len > active_session.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + {} exceeds session max_seq {}",
                pos_offset, seq_len, active_session.max_seq
            )));
        }

        let mut uniforms = ops.new_uniform_arena();
        let mut rec = PassRecorder::new(ops, &mut uniforms);
        let logits = model.encode_body(
            &mut rec,
            input_ids,
            batch_size,
            seq_len,
            active_session,
            pos_offset,
            logits_mode,
        )?;
        let shape = logits.shape().to_vec();
        let mut encoder = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-prefill-host"),
            });
        let transients = rec.finish_into_single_pass(&mut encoder, "fast-prefill-host-pass");

        let want_read = read_logits && logits.numel() > 0;
        let out_vec = if want_read {
            let mut arena = ops.new_staging_arena(logits.byte_size());
            let sl = arena.stage_copy(&mut encoder, logits.buffer(), 0, logits.byte_size());
            uniforms.upload();
            ops.ctx.queue.submit([encoder.finish()]);
            for t in transients {
                t.destroy_transient();
            }
            arena
                .map_and_read_async(|chunks| {
                    bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl)).to_vec()
                })
                .await?
        } else {
            uniforms.upload();
            ops.ctx.queue.submit([encoder.finish()]);
            for t in transients {
                t.destroy_transient();
            }
            Vec::new()
        };
        (pos_offset, out_vec, shape)
    };

    if let Some(mut ts) = temp_session {
        ts.destroy_buffers();
    }
    if let Some(s) = session {
        s.pos = pos_offset + seq_len;
        if pos_offset > 0 {
            s.step += 1;
        }
    }
    Ok((logits_vec, logits_shape))
}

/// Run single-ComputePass fast prefill (`B=1`, `LogitsMode::Last`) + exact GPU sampling
/// (`VOCAB_BLOCK_STATS_TOPK`) in ONE `ComputePass`, ONE `queue.submit`, and ONE `StagingArena` readback!
pub(crate) async fn fast_prefill_and_sample_async(
    model: FastModelRef<'_>,
    input_ids: &[u32],
    session: Option<&mut Session>,
    params: SampleParams,
) -> Result<(SampleResult, Tensor)> {
    let seq_len = input_ids.len();
    if seq_len == 0 {
        return Err(MelatoninError::ShapeMismatch("empty input_ids".into()));
    }
    let ops = model.ops();
    let vocab = model.vocab_size();
    let temp_session = if session.is_none() {
        Some(model.make_temp_session(1, seq_len))
    } else {
        None
    };

    let (pos_offset, sample, logits) = {
        let active_session = match session.as_deref() {
            Some(s) => s,
            None => temp_session.as_ref().unwrap(),
        };
        let pos_offset = active_session.pos;
        if pos_offset + seq_len > active_session.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + {} exceeds session max_seq {}",
                pos_offset, seq_len, active_session.max_seq
            )));
        }

        let mut uniforms = ops.new_uniform_arena();
        let mut rec = PassRecorder::new(ops, &mut uniforms);
        let logits = model.encode_body(
            &mut rec,
            input_ids,
            1,
            seq_len,
            active_session,
            pos_offset,
            &LogitsMode::Last,
        )?;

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
        let n_blocks = vocab.div_ceil(BLOCK_COLS).max(1);

        let block_stats = ops.alloc_tensor("fp-s-stats", vec![n_blocks * 4], DType::F32);
        let top_vals = ops.alloc_tensor("fp-s-tvals", vec![n_blocks * k_blk], DType::F32);
        let top_ids = ops.alloc_tensor("fp-s-tids", vec![n_blocks * k_blk], DType::U32);

        let stats_entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, false),
            bgl_storage(3, false),
            bgl_storage(4, false),
        ];
        let (st_label, st_wgsl) = if ops.ctx.can_use_subgroup_32_exact() {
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
        let (st_wx, st_wy, st_gx) = dispatch_rows(n_blocks);
        let st_u = VocabBlockUniforms {
            n_rows: 1,
            cols: vocab as u32,
            k: k_blk as u32,
            n_blocks: n_blocks as u32,
            block_cols: BLOCK_COLS as u32,
            col_offset: 0,
            inv_temp,
            grid_x: st_gx,
            blk_offset: 0,
            total_blocks: n_blocks as u32,
            _pad0: 0,
            _pad1: 0,
        };
        rec.push_dispatch(
            stats_pipe,
            &st_u,
            &[
                logits.buffer(),
                block_stats.buffer(),
                top_vals.buffer(),
                top_ids.buffer(),
            ],
            st_wx,
            st_wy,
        );

        let mut encoder = ops
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fast-prefill-sample"),
            });
        let transients = rec.finish_into_single_pass(&mut encoder, "fast-prefill-sample-pass");

        let mut arena = ops.new_staging_arena(
            block_stats.byte_size() + top_vals.byte_size() + top_ids.byte_size(),
        );
        let s_stats = arena.stage_copy(
            &mut encoder,
            block_stats.buffer(),
            0,
            block_stats.byte_size(),
        );
        let s_vals = arena.stage_copy(&mut encoder, top_vals.buffer(), 0, top_vals.byte_size());
        let s_ids = arena.stage_copy(&mut encoder, top_ids.buffer(), 0, top_ids.byte_size());

        uniforms.upload();
        ops.ctx.queue.submit([encoder.finish()]);
        for t in transients {
            t.destroy_transient();
        }

        let (stats_vec, vals_vec, ids_vec) = arena
            .map_and_read_async(|chunks| {
                let st: Vec<f32> =
                    bytemuck::cast_slice(StagingArena::slice_bytes(chunks, s_stats)).to_vec();
                let tv: Vec<f32> =
                    bytemuck::cast_slice(StagingArena::slice_bytes(chunks, s_vals)).to_vec();
                let ti: Vec<u32> =
                    bytemuck::cast_slice(StagingArena::slice_bytes(chunks, s_ids)).to_vec();
                (st, tv, ti)
            })
            .await?;

        let sample = finalize_sample_from_blocks(
            vocab, n_blocks, k_blk, &stats_vec, &vals_vec, &ids_vec, params,
        );
        (pos_offset, sample, logits)
    };

    if let Some(mut ts) = temp_session {
        ts.destroy_buffers();
    }
    if let Some(s) = session {
        s.pos = pos_offset + seq_len;
        if pos_offset > 0 {
            s.step += 1;
        }
    }
    Ok((sample, logits))
}

/// Run single-ComputePass fast prefill (`B=1`, `LogitsMode::Last`) + 2-stage parallel GPU argmax
/// in ONE `ComputePass`, ONE `queue.submit`, and a 4-byte readback!
pub(crate) async fn fast_prefill_and_argmax_async(
    model: FastModelRef<'_>,
    input_ids: &[u32],
    session: &mut Session,
) -> Result<u32> {
    let seq_len = input_ids.len();
    if seq_len == 0 {
        return Err(MelatoninError::ShapeMismatch("empty input_ids".into()));
    }
    let ops = model.ops();
    let vocab = model.vocab_size();
    let pos_offset = session.pos;
    if pos_offset + seq_len > session.max_seq {
        return Err(MelatoninError::ShapeMismatch(format!(
            "sequence length {} + {} exceeds session max_seq {}",
            pos_offset, seq_len, session.max_seq
        )));
    }

    let mut uniforms = ops.new_uniform_arena();
    let mut rec = PassRecorder::new(ops, &mut uniforms);
    let logits = model.encode_body(
        &mut rec,
        input_ids,
        1,
        seq_len,
        session,
        pos_offset,
        &LogitsMode::Last,
    )?;

    let blk_val = ops.alloc_tensor("fp-am-val", vec![64], DType::F32);
    let blk_idx = ops.alloc_tensor("fp-am-idx", vec![64], DType::U32);
    let tok_slot = ops.alloc_tensor("fp-am-slot", vec![1], DType::U32);
    let gen_out = ops.alloc_tensor("fp-am-out", vec![1], DType::U32);

    let s1_entries = [
        bgl_uniform_dynamic(0),
        bgl_storage(1, true),
        bgl_storage(2, false),
        bgl_storage(3, false),
    ];
    let (s1_label, s1_wgsl) = if ops.ctx.can_use_subgroup_32_exact() {
        ("fast-argmax-s1-sg32", fast_argmax_stage1_sg32_wgsl())
    } else {
        ("fast-argmax-s1", FAST_ARGMAX_STAGE1_WGSL)
    };
    let s1_pipe = ops
        .kernels
        .get_or_compile_with_layout(s1_label, s1_wgsl, "main", &s1_entries);
    // Note: `encode_logits_head` already applied final_softcap if configured, so softcap=0.0 here.
    rec.push_dispatch(
        s1_pipe,
        &ArgmaxStage1Uniforms {
            vocab_size: vocab as u32,
            softcap: 0.0,
            _pad0: 0,
            _pad1: 0,
        },
        &[logits.buffer(), blk_val.buffer(), blk_idx.buffer()],
        64,
        1,
    );

    let s2_entries = [
        bgl_uniform_dynamic(0),
        bgl_storage(1, true),
        bgl_storage(2, true),
        bgl_storage(3, false),
        bgl_storage(4, false),
    ];
    let s2_pipe = ops.kernels.get_or_compile_with_layout(
        "fast-argmax-s2",
        FAST_ARGMAX_STAGE2_WGSL,
        "main",
        &s2_entries,
    );
    rec.push_dispatch(
        s2_pipe,
        &ArgmaxStage2Uniforms {
            step_idx: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
        &[
            blk_val.buffer(),
            blk_idx.buffer(),
            tok_slot.buffer(),
            gen_out.buffer(),
        ],
        1,
        1,
    );

    let mut encoder = ops
        .ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fast-prefill-argmax"),
        });
    let transients = rec.finish_into_single_pass(&mut encoder, "fast-prefill-argmax-pass");

    let mut arena = ops.new_staging_arena(4);
    let sl = arena.stage_copy(&mut encoder, gen_out.buffer(), 0, 4);
    uniforms.upload();
    ops.ctx.queue.submit([encoder.finish()]);
    for t in transients {
        t.destroy_transient();
    }

    let next_tok = arena
        .map_and_read_async(|chunks| {
            bytemuck::cast_slice::<u8, u32>(StagingArena::slice_bytes(chunks, sl))[0]
        })
        .await?;

    session.pos = pos_offset + seq_len;
    if pos_offset > 0 {
        session.step += 1;
    }
    Ok(next_tok)
}
