use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};

use crate::cache::StateBank;
use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::hooks::{
    CustomWorkgroups, HOOK_FLAG_COLD, HookAction, HookProgram, PatchSource, Phase, PhaseFilter,
    PositionSpec, PreparedHookProgram, ReadResult, ReadSpec, RunContext, SiteAction, WriteOp,
};
use crate::kernel::{LayoutKind, bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::{
    HOOK_ADD_WGSL, HOOK_GATHER_ROWS_WGSL, HOOK_GATHER_UNITS_WGSL, HOOK_PATCH_WGSL,
    HOOK_PROJECT_APPLY_WGSL, HOOK_PROJECT_DOTS_WGSL, HOOK_SCALE_SHIFT_UNITS_WGSL,
    HOOK_SET_UNITS_WGSL, HOOK_UNIT_MEANS_WGSL,
};
use crate::ops::{Ops, dispatch_2d, dispatch_rows};
use crate::tensor::{DType, PATTERN_SLICE_LABEL, StagingArena, StagingSlice, Tensor};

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
struct GatherUnitsUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HookAddUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    scale: f32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectDotsUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    rank: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectApplyUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    rank: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SetUnitsUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    value_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaleShiftUnitsUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    n_units: u32,
    unit_width: u32,
    scale_mode: u32,
    shift_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UnitMeansUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_units: u32,
    unit_width: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PatchUniforms {
    batch: u32,
    seq_len: u32,
    dim: u32,
    n_pos: u32,
    alpha: f32,
    src_mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct HookContextUniform {
    pub batch: u32,
    pub seq_len: u32,
    pub dim: u32,
    pub pos_offset: u32,
    pub phase: u32,
    pub step: u32,
    pub pos_start: u32,
    pub pos_end: u32,
    pub n_pos: u32,
    pub n_rows: u32,
    pub grid_x: u32,
    /// Bitmask of `HOOK_FLAG_*` constants (`bit 0` = `HOOK_FLAG_COLD`, cold sequence start).
    pub flags: u32,
    /// Eight user-defined uniform `u32` scalars (bytes 48..80), guaranteed uniform across
    /// invocations in WGSL uniformity analysis.
    pub uniforms: [u32; 8],
}

/// Pending asynchronous staging readback scheduled during a forward pass into the shared
/// `StagingArena`.
pub struct PendingRead {
    pub tag: String,
    pub shape: Vec<usize>,
    pub slice: StagingSlice,
    pub numel: usize,
    pub dtype: DType,
}

/// Readback deferred until the end of the batched `ComputePass` so read-only hooks never force
/// mid-forward compute-pass breaks.
pub(crate) struct DeferredStageCopy {
    pub tensor: Tensor,
    pub src_off: u64,
    pub byte_len: u64,
    pub tag: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub dtype: DType,
}

/// If `pos` selects a contiguous byte range inside `[batch, seq_len, dim]` (`elem_bytes` per
/// element), return `Some((src_byte_offset, byte_len))` so the read/cache can copy directly via
/// `copy_buffer_to_buffer` with zero `gather_rows` shader dispatch or position buffer upload.
fn contiguous_slice_bytes(
    batch: usize,
    seq_len: usize,
    dim: usize,
    pos: &[u32],
    elem_bytes: usize,
) -> Option<(u64, u64)> {
    if pos.is_empty() {
        return Some((0, 0));
    }
    let first = pos[0] as usize;
    let is_contiguous = pos
        .iter()
        .enumerate()
        .all(|(i, &p)| p as usize == first + i);
    if !is_contiguous {
        return None;
    }
    if first == 0 && pos.len() == seq_len {
        return Some((0, (batch * seq_len * dim * elem_bytes) as u64));
    }
    if batch == 1 {
        let row_bytes = (dim * elem_bytes) as u64;
        return Some(((first as u64) * row_bytes, (pos.len() as u64) * row_bytes));
    }
    None
}

impl PreparedHookProgram {
    /// Pre-upload all static hook payloads onto the GPU and pre-compile any custom WGSL
    /// pipelines so subsequent decode steps execute with zero payload allocations/uploads.
    pub fn prepare(ops: &Ops, program: &HookProgram) -> Result<Self> {
        let mut buffers = HashMap::new();
        for (site, actions) in &program.sites {
            for (action_idx, sa) in actions.iter().enumerate() {
                match &sa.action {
                    HookAction::Read {
                        spec: ReadSpec::Units { indices, .. },
                        ..
                    } => {
                        if !indices.is_empty() {
                            buffers.insert(
                                (site.clone(), action_idx, 0),
                                Tensor::from_u32_slice(
                                    &ops.ctx,
                                    "prep-read-units",
                                    vec![indices.len()],
                                    indices,
                                )?,
                            );
                        }
                    }
                    HookAction::Write { op, .. } => match op {
                        WriteOp::Add { vector, .. } => {
                            if !vector.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-add-vec",
                                        vec![vector.len()],
                                        vector,
                                    )?,
                                );
                            }
                        }
                        WriteOp::ProjectOut {
                            read_rows,
                            write_rows,
                            rank,
                            dim,
                            ..
                        } => {
                            if *rank > 0 && !read_rows.is_empty() && !write_rows.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-proj-r",
                                        vec![*rank, *dim],
                                        read_rows,
                                    )?,
                                );
                                buffers.insert(
                                    (site.clone(), action_idx, 1),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-proj-w",
                                        vec![*rank, *dim],
                                        write_rows,
                                    )?,
                                );
                            }
                        }
                        WriteOp::SetUnits {
                            indices, values, ..
                        } => {
                            if !indices.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_u32_slice(
                                        &ops.ctx,
                                        "prep-set-units",
                                        vec![indices.len()],
                                        indices,
                                    )?,
                                );
                            }
                            if !values.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 1),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-set-vals",
                                        vec![values.len()],
                                        values,
                                    )?,
                                );
                            }
                        }
                        WriteOp::ScaleShiftUnits {
                            indices,
                            scale,
                            shift,
                            ..
                        } => {
                            if !indices.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_u32_slice(
                                        &ops.ctx,
                                        "prep-ss-units",
                                        vec![indices.len()],
                                        indices,
                                    )?,
                                );
                            }
                            if !scale.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 1),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-ss-scale",
                                        vec![scale.len()],
                                        scale,
                                    )?,
                                );
                            }
                            if !shift.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 2),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-ss-shift",
                                        vec![shift.len()],
                                        shift,
                                    )?,
                                );
                            }
                        }
                        WriteOp::MeanAblateUnits { indices, .. } => {
                            if !indices.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_u32_slice(
                                        &ops.ctx,
                                        "prep-mean-units",
                                        vec![indices.len()],
                                        indices,
                                    )?,
                                );
                            }
                        }
                        WriteOp::Patch {
                            source: PatchSource::HostData { values, shape },
                            ..
                        } => {
                            if !values.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-patch-src",
                                        shape.clone(),
                                        values,
                                    )?,
                                );
                            }
                        }
                        WriteOp::CustomWgsl {
                            source,
                            entry_point,
                            params,
                            ..
                        } => {
                            let _ = ops.kernels.get_or_compile(
                                &format!("custom-hook:{site}"),
                                source,
                                entry_point,
                                LayoutKind::CustomHook,
                            );
                            if !params.is_empty() {
                                buffers.insert(
                                    (site.clone(), action_idx, 0),
                                    Tensor::from_f32_slice(
                                        &ops.ctx,
                                        "prep-custom-params",
                                        vec![params.len()],
                                        params,
                                    )?,
                                );
                            }
                        }
                        WriteOp::Patch {
                            source: PatchSource::GpuTensor(_),
                            ..
                        } => {}
                    },
                    HookAction::Read { .. } | HookAction::CacheToGpu { .. } => {}
                }
            }
        }
        let pos_zero = Tensor::from_u32_slice(&ops.ctx, "prep-pos-0", vec![1], &[0u32])?;
        let active = vec![true; program.action_count()];
        Ok(Self {
            program: program.clone(),
            active,
            buffers,
            pos_zero,
        })
    }
}

/// Executes attached hooks at named sites during a forward pass, collecting pending staging
/// readbacks (packed into a shared `StagingArena`) and GPU-cached tensors.
pub struct HookRunner<'a> {
    ops: &'a Ops,
    program: &'a HookProgram,
    prepared: Option<&'a PreparedHookProgram>,
    run_ctx: RunContext,
    cold: bool,
    state_bank: Option<&'a StateBank>,
    pub staging: StagingArena,
    pub pending_reads: Vec<PendingRead>,
    pub gpu_cache: HashMap<String, Tensor>,
    /// Number of host-to-GPU payload uploads performed during this pass (`0` for prepared decode steps).
    pub payload_uploads: usize,
    /// Unpooled transient buffers kept alive through `queue.submit()` and destroyed after readback.
    pub(crate) deferred_destroy: Vec<Tensor>,
    /// Readbacks deferred to post-pass batch copy so read-only hooks keep a single `ComputePass`.
    pub(crate) deferred_stage_copies: Vec<DeferredStageCopy>,
    /// Raw buffer addresses of tensors referenced by `deferred_stage_copies` (must not be mutated in-place).
    pinned_buf_ptrs: HashSet<usize>,
}

impl<'a> HookRunner<'a> {
    pub fn new(
        ops: &'a Ops,
        program: &'a HookProgram,
        run_ctx: RunContext,
        state_bank: Option<&'a StateBank>,
    ) -> Self {
        Self::new_with_staging_hint(ops, program, run_ctx, state_bank, 0)
    }

    pub fn new_with_staging_hint(
        ops: &'a Ops,
        program: &'a HookProgram,
        run_ctx: RunContext,
        state_bank: Option<&'a StateBank>,
        staging_hint: u64,
    ) -> Self {
        Self {
            ops,
            program,
            prepared: None,
            cold: run_ctx.is_cold(),
            run_ctx,
            state_bank,
            staging: ops.new_staging_arena(staging_hint),
            pending_reads: Vec::new(),
            gpu_cache: HashMap::new(),
            payload_uploads: 0,
            deferred_destroy: Vec::new(),
            deferred_stage_copies: Vec::new(),
            pinned_buf_ptrs: HashSet::new(),
        }
    }

    pub fn with_prepared(
        ops: &'a Ops,
        prepared: &'a PreparedHookProgram,
        run_ctx: RunContext,
        state_bank: Option<&'a StateBank>,
    ) -> Self {
        Self::with_prepared_staging_hint(ops, prepared, run_ctx, state_bank, 0)
    }

    pub fn with_prepared_staging_hint(
        ops: &'a Ops,
        prepared: &'a PreparedHookProgram,
        run_ctx: RunContext,
        state_bank: Option<&'a StateBank>,
        staging_hint: u64,
    ) -> Self {
        Self {
            ops,
            program: &prepared.program,
            prepared: Some(prepared),
            cold: run_ctx.is_cold(),
            run_ctx,
            state_bank,
            staging: ops.new_staging_arena(staging_hint),
            pending_reads: Vec::new(),
            gpu_cache: HashMap::new(),
            payload_uploads: 0,
            deferred_destroy: Vec::new(),
            deferred_stage_copies: Vec::new(),
            pinned_buf_ptrs: HashSet::new(),
        }
    }

    /// Move all collected reads, caches, deferred staging copies, and lifetime pins from a
    /// block-scoped `local_runner` into `self` before dropping the state-bank borrow.
    pub(crate) fn absorb_local(&mut self, local: HookRunner<'_>) {
        self.staging = local.staging;
        self.pending_reads = local.pending_reads;
        self.gpu_cache = local.gpu_cache;
        self.payload_uploads = local.payload_uploads;
        self.deferred_destroy.extend(local.deferred_destroy);
        self.deferred_stage_copies
            .extend(local.deferred_stage_copies);
        self.pinned_buf_ptrs.extend(local.pinned_buf_ptrs);
    }

    /// Returns `true` if `tensor`'s underlying GPU buffer is pinned by a deferred readback and
    /// therefore must not be mutated in-place before `flush_deferred_reads`.
    #[inline]
    pub(crate) fn is_buffer_pinned(&self, tensor: &Tensor) -> bool {
        !self.pinned_buf_ptrs.is_empty()
            && self
                .pinned_buf_ptrs
                .contains(&(tensor.buffer() as *const wgpu::Buffer as usize))
    }

    /// Flush any batched compute dispatches and record all deferred staging copies in one trailing
    /// copy block at the end of the forward pass.
    pub(crate) fn flush_deferred_reads(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) {
        uniforms.flush_compute_pass(encoder);
        if self.deferred_stage_copies.is_empty() {
            return;
        }
        for d in self.deferred_stage_copies.drain(..) {
            let slice = self
                .staging
                .stage_copy(encoder, d.tensor.buffer(), d.src_off, d.byte_len);
            self.pending_reads.push(PendingRead {
                tag: d.tag,
                shape: d.shape,
                slice,
                numel: d.numel,
                dtype: d.dtype,
            });
            self.deferred_destroy.push(d.tensor);
        }
        self.pinned_buf_ptrs.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_or_defer_read(
        &mut self,
        tensor: &Tensor,
        src_off: u64,
        byte_len: u64,
        tag: &str,
        shape: Vec<usize>,
        numel: usize,
        dtype: DType,
        allow_defer: bool,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) {
        // Defer copies <= 4 MiB while batching so read-only hooks keep a single ComputePass
        // without inflating peak pool memory on giant prefill tensors.
        const MAX_DEFER_BYTES: u64 = 4 * 1024 * 1024;
        if allow_defer
            && uniforms.is_batching()
            && byte_len > 0
            && tensor.byte_size() <= MAX_DEFER_BYTES
        {
            self.pinned_buf_ptrs
                .insert(tensor.buffer() as *const wgpu::Buffer as usize);
            self.deferred_stage_copies.push(DeferredStageCopy {
                tensor: tensor.clone(),
                src_off,
                byte_len,
                tag: tag.to_owned(),
                shape,
                numel,
                dtype,
            });
        } else {
            uniforms.flush_compute_pass(encoder);
            let slice = self
                .staging
                .stage_copy(encoder, tensor.buffer(), src_off, byte_len);
            self.pending_reads.push(PendingRead {
                tag: tag.to_owned(),
                shape,
                slice,
                numel,
                dtype,
            });
        }
    }

    /// Stage an additional GPU tensor (such as `logits`) into the same packed `StagingArena`
    /// so it is read back alongside all hook reads in a single `queue.submit` and `map_async`.
    pub fn stage_tensor_copy(
        &mut self,
        tensor: &Tensor,
        encoder: &mut wgpu::CommandEncoder,
    ) -> StagingSlice {
        let byte_len = tensor.byte_size();
        self.staging
            .stage_copy(encoder, tensor.buffer(), 0, byte_len)
    }

    /// Explicitly override the `HOOK_FLAG_COLD` hint exposed in `HookContext::flags`.
    pub fn with_cold(mut self, cold: bool) -> Self {
        self.cold = cold;
        self
    }

    fn get_or_upload_pos(&mut self, pos: &[u32]) -> Result<Tensor> {
        if pos == [0u32]
            && let Some(prep) = self.prepared
        {
            return Ok(prep.pos_zero.clone());
        }
        self.payload_uploads += 1;
        let t = Tensor::from_u32_slice(&self.ops.ctx, "hook-pos", vec![pos.len()], pos)?;
        self.deferred_destroy.push(t.clone());
        Ok(t)
    }

    fn get_or_upload_f32(
        &mut self,
        site: &str,
        action_idx: usize,
        sub_id: u8,
        label: &str,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<Tensor> {
        if let Some(t) = self
            .prepared
            .and_then(|p| p.get_buf(site, action_idx, sub_id))
        {
            return Ok(t.clone());
        }
        self.payload_uploads += 1;
        let t = Tensor::from_f32_slice(&self.ops.ctx, label, shape, data)?;
        self.deferred_destroy.push(t.clone());
        Ok(t)
    }

    fn get_or_upload_u32(
        &mut self,
        site: &str,
        action_idx: usize,
        sub_id: u8,
        label: &str,
        shape: Vec<usize>,
        data: &[u32],
    ) -> Result<Tensor> {
        if let Some(t) = self
            .prepared
            .and_then(|p| p.get_buf(site, action_idx, sub_id))
        {
            return Ok(t.clone());
        }
        self.payload_uploads += 1;
        let t = Tensor::from_u32_slice(&self.ops.ctx, label, shape, data)?;
        self.deferred_destroy.push(t.clone());
        Ok(t)
    }

    /// Fast-path layer hook visit: avoids allocating `format!("blocks.{layer}.{suffix}")` when no hooks exist.
    #[inline]
    pub fn visit_layer(
        &mut self,
        layer: usize,
        suffix: &str,
        tensor: &Tensor,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        if self.program.is_empty() {
            return Ok(());
        }
        let site = format!("blocks.{layer}.{suffix}");
        self.visit(&site, tensor, encoder, uniforms)
    }

    fn action_is_enabled(&self, sa: &SiteAction) -> bool {
        if let Some(prep) = self.prepared
            && !prep.is_active(sa.id)
        {
            return false;
        }
        sa.action
            .phase()
            .matches(self.run_ctx.phase, self.run_ctx.step)
    }

    fn action_fires(&self, sa: &SiteAction) -> bool {
        self.action_is_enabled(sa)
            && sa
                .action
                .positions()
                .has_any(self.run_ctx.seq_len, self.run_ctx.pos_offset)
    }

    pub fn has_site(&self, site: &str) -> bool {
        self.program
            .actions(site)
            .is_some_and(|acts| acts.iter().any(|sa| self.action_fires(sa)))
    }

    pub fn has_write(&self, site: &str) -> bool {
        self.program.actions(site).is_some_and(|acts| {
            acts.iter()
                .any(|sa| matches!(sa.action, HookAction::Write { .. }) && self.action_fires(sa))
        })
    }

    /// Fast O(1)-empty check for whether `blocks.{layer}.{suffix}` has any active hook action.
    #[inline]
    pub fn has_layer_site(&self, layer: usize, suffix: &str) -> bool {
        if self.program.is_empty() {
            return false;
        }
        self.has_site(&format!("blocks.{layer}.{suffix}"))
    }

    /// Fast O(1)-empty check for whether `blocks.{layer}.{suffix}` has any active write hook.
    #[inline]
    pub fn has_layer_write(&self, layer: usize, suffix: &str) -> bool {
        if self.program.is_empty() {
            return false;
        }
        self.has_write(&format!("blocks.{layer}.{suffix}"))
    }

    /// If `site` has active read/cache actions, NO active write actions, and the union of their
    /// selected positions is a strict subset of `0..seq_len`, return those sorted deduplicated
    /// relative positions so derived sites (such as MoE `mlp.act`) can materialize only those rows.
    ///
    /// Returns `None` if `site` has no active actions, has an active write, or covers all `seq_len`
    /// positions.
    pub fn read_only_positions(&self, site: &str) -> Option<Vec<u32>> {
        let actions = self.program.actions(site)?;
        let mut selected: Vec<u32> = Vec::new();
        let mut any_active = false;
        for sa in actions {
            if !self.action_fires(sa) {
                continue;
            }
            if matches!(sa.action, HookAction::Write { .. }) {
                return None;
            }
            any_active = true;
            selected.extend(
                sa.action
                    .positions()
                    .resolve(self.run_ctx.seq_len, self.run_ctx.pos_offset),
            );
        }
        if !any_active {
            return None;
        }
        selected.sort_unstable();
        selected.dedup();
        if selected.is_empty() || selected.len() >= self.run_ctx.seq_len {
            return None;
        }
        Some(selected)
    }

    /// Visit a token-indexed site tensor of shape `[batch, seq_len, ...]` (or general tensor for `ReadFull` + `All`).
    ///
    /// Actions with `before_writes == true` run first (in registration order), followed by all
    /// remaining actions (in registration order).
    pub fn visit(
        &mut self,
        site: &str,
        tensor: &Tensor,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        let Some(actions) = self.program.actions(site) else {
            return Ok(());
        };
        let has_any_write = actions
            .iter()
            .any(|sa| matches!(sa.action, HookAction::Write { .. }) && self.action_is_enabled(sa));
        let has_pre = actions
            .iter()
            .any(|sa| sa.action.is_before_writes() && self.action_is_enabled(sa));
        if has_pre {
            for (action_idx, sa) in actions.iter().enumerate() {
                if !sa.action.is_before_writes() || !self.action_is_enabled(sa) {
                    continue;
                }
                self.exec_action(
                    site,
                    action_idx,
                    sa,
                    tensor,
                    !has_any_write,
                    encoder,
                    uniforms,
                )?;
            }
        }
        for (action_idx, sa) in actions.iter().enumerate() {
            if sa.action.is_before_writes() || !self.action_is_enabled(sa) {
                continue;
            }
            let later_write = has_any_write
                && actions[action_idx + 1..].iter().any(|later| {
                    !later.action.is_before_writes()
                        && matches!(later.action, HookAction::Write { .. })
                        && self.action_is_enabled(later)
                });
            self.exec_action(
                site,
                action_idx,
                sa,
                tensor,
                !later_write,
                encoder,
                uniforms,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_action(
        &mut self,
        site: &str,
        action_idx: usize,
        sa: &SiteAction,
        tensor: &Tensor,
        allow_defer: bool,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        match &sa.action {
            HookAction::Read {
                tag,
                spec,
                positions,
                ..
            } => self.exec_read(
                site,
                action_idx,
                tag,
                tensor,
                spec,
                positions,
                allow_defer,
                encoder,
                uniforms,
            ),
            HookAction::CacheToGpu {
                slot, positions, ..
            } => self.exec_cache_to_gpu(site, slot, tensor, positions, encoder, uniforms),
            HookAction::Write { op, positions, .. } => {
                if self.is_buffer_pinned(tensor) {
                    self.flush_deferred_reads(encoder, uniforms);
                }
                self.exec_write(site, action_idx, tensor, op, positions, encoder, uniforms)
            }
        }
    }

    /// Visit a read-only compact tensor `[batch, sel_pos.len(), ...]` whose row `i` holds sequence
    /// position `sel_pos[i]` (sorted ascending, as returned by `read_only_positions`).
    pub fn visit_remapped_positions(
        &mut self,
        site: &str,
        tensor: &Tensor,
        sel_pos: &[u32],
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        let Some(actions) = self.program.actions(site) else {
            return Ok(());
        };
        let s = tensor.shape();
        if s.len() < 3 || s[0] != self.run_ctx.batch || s[1] != sel_pos.len() {
            return Err(MelatoninError::InvalidHook(format!(
                "remapped site '{site}' shape {s:?} does not match [{}, {}, ...]",
                self.run_ctx.batch,
                sel_pos.len()
            )));
        }
        let batch = s[0];
        let compact_seq = s[1];
        let trailing = s[2..].to_vec();
        let dim: usize = trailing.iter().product();

        for (action_idx, sa) in actions.iter().enumerate() {
            if !self.action_is_enabled(sa) {
                continue;
            }
            let orig_pos = sa
                .action
                .positions()
                .resolve(self.run_ctx.seq_len, self.run_ctx.pos_offset);
            let mut local_pos = Vec::with_capacity(orig_pos.len());
            for p in orig_pos {
                let idx = sel_pos.binary_search(&p).map_err(|_| {
                    MelatoninError::InvalidHook(format!(
                        "remapped site '{site}' missing position {p}"
                    ))
                })?;
                local_pos.push(idx as u32);
            }
            let is_identity = local_pos.len() == compact_seq
                && local_pos.iter().enumerate().all(|(i, &p)| p as usize == i);

            match &sa.action {
                HookAction::Read { tag, spec, .. } => match spec {
                    ReadSpec::Full => {
                        if is_identity {
                            let byte_len = tensor.byte_size();
                            self.stage_or_defer_read(
                                tensor,
                                0,
                                byte_len,
                                tag,
                                tensor.shape().to_vec(),
                                tensor.numel(),
                                tensor.dtype(),
                                true,
                                encoder,
                                uniforms,
                            );
                        } else {
                            let mut out_shape = vec![batch, local_pos.len()];
                            out_shape.extend_from_slice(&trailing);
                            let numel: usize = out_shape.iter().product();
                            if local_pos.is_empty() {
                                self.pending_reads.push(PendingRead {
                                    tag: tag.to_owned(),
                                    shape: out_shape,
                                    slice: StagingSlice::default(),
                                    numel: 0,
                                    dtype: tensor.dtype(),
                                });
                            } else if let Some((src_off, byte_len)) = contiguous_slice_bytes(
                                batch,
                                compact_seq,
                                dim,
                                &local_pos,
                                tensor.dtype().byte_size(),
                            ) {
                                self.stage_or_defer_read(
                                    tensor,
                                    src_off,
                                    byte_len,
                                    tag,
                                    out_shape,
                                    numel,
                                    tensor.dtype(),
                                    true,
                                    encoder,
                                    uniforms,
                                );
                            } else {
                                let gathered = self.gather_rows(
                                    tensor,
                                    batch,
                                    compact_seq,
                                    dim,
                                    &local_pos,
                                    encoder,
                                    uniforms,
                                )?;
                                let g_bytes = gathered.byte_size();
                                self.stage_or_defer_read(
                                    &gathered,
                                    0,
                                    g_bytes,
                                    tag,
                                    out_shape,
                                    numel,
                                    DType::F32,
                                    true,
                                    encoder,
                                    uniforms,
                                );
                            }
                        }
                    }
                    ReadSpec::Units {
                        indices,
                        unit_width,
                    } => {
                        self.exec_read_units_resolved(
                            site,
                            action_idx,
                            tag,
                            tensor,
                            batch,
                            compact_seq,
                            dim,
                            &local_pos,
                            indices,
                            *unit_width,
                            true,
                            encoder,
                            uniforms,
                        )?;
                    }
                },
                HookAction::CacheToGpu { slot, .. } => {
                    if is_identity {
                        let copy = Tensor::unpooled(
                            &self.ops.ctx,
                            &format!("cache:{slot}"),
                            tensor.shape().to_vec(),
                            tensor.dtype(),
                        );
                        let byte_len = tensor.byte_size();
                        if byte_len > 0 {
                            uniforms.flush_compute_pass(encoder);
                            encoder.copy_buffer_to_buffer(
                                tensor.buffer(),
                                0,
                                copy.buffer(),
                                0,
                                byte_len,
                            );
                        }
                        self.gpu_cache.insert(slot.to_owned(), copy);
                    } else {
                        let mut out_shape = vec![batch, local_pos.len()];
                        out_shape.extend_from_slice(&trailing);
                        if local_pos.is_empty() {
                            let empty = Tensor::unpooled(
                                &self.ops.ctx,
                                &format!("cache:{slot}"),
                                out_shape,
                                DType::F32,
                            );
                            self.gpu_cache.insert(slot.to_owned(), empty);
                        } else {
                            let gathered = self.gather_rows(
                                tensor,
                                batch,
                                compact_seq,
                                dim,
                                &local_pos,
                                encoder,
                                uniforms,
                            )?;
                            let copy = Tensor::unpooled(
                                &self.ops.ctx,
                                &format!("cache:{slot}"),
                                out_shape,
                                DType::F32,
                            );
                            uniforms.flush_compute_pass(encoder);
                            encoder.copy_buffer_to_buffer(
                                gathered.buffer(),
                                0,
                                copy.buffer(),
                                0,
                                gathered.byte_size(),
                            );
                            self.gpu_cache.insert(slot.to_owned(), copy);
                        }
                    }
                }
                HookAction::Write { .. } => {
                    return Err(MelatoninError::InvalidHook(format!(
                        "visit_remapped_positions called on site '{site}' with an active write"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Resolve `(batch, seq_len, flat_dim, trailing_shape)` for a token-indexed site `[B, T, ...]`.
    fn token_layout(
        &self,
        site: &str,
        tensor: &Tensor,
    ) -> Result<(usize, usize, usize, Vec<usize>)> {
        let s = tensor.shape();
        if s.len() < 3 || s[0] != self.run_ctx.batch || s[1] != self.run_ctx.seq_len {
            return Err(MelatoninError::InvalidHook(format!(
                "site '{site}' shape {s:?} is not token-indexed [{}, {}, ...]",
                self.run_ctx.batch, self.run_ctx.seq_len
            )));
        }
        let trailing = s[2..].to_vec();
        let dim: usize = trailing.iter().product();
        Ok((s[0], s[1], dim, trailing))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_read(
        &mut self,
        site: &str,
        action_idx: usize,
        tag: &str,
        tensor: &Tensor,
        spec: &ReadSpec,
        positions: &PositionSpec,
        allow_defer: bool,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        match spec {
            ReadSpec::Full => {
                if matches!(positions, PositionSpec::All) {
                    let byte_len = tensor.byte_size();
                    self.stage_or_defer_read(
                        tensor,
                        0,
                        byte_len,
                        tag,
                        tensor.shape().to_vec(),
                        tensor.numel(),
                        tensor.dtype(),
                        allow_defer,
                        encoder,
                        uniforms,
                    );
                    return Ok(());
                }

                let s = tensor.shape();
                // 4-D attention pattern site `[B, H, T_q, T_k]`: slice query axis 2 directly
                // per `(batch, head)` so reading one query position copies O(H * T_k) bytes
                // instead of quadratic O(H * T_q * T_k).
                if s.len() == 4
                    && s[0] == self.run_ctx.batch
                    && s[2] == self.run_ctx.seq_len
                    && site.ends_with(".attn.pattern")
                {
                    let (batch, n_heads, t_q, t_k) = (s[0], s[1], s[2], s[3]);
                    let pos = positions.resolve(t_q, self.run_ctx.pos_offset);
                    let out_shape = vec![batch, n_heads, pos.len(), t_k];
                    let numel: usize = out_shape.iter().product();
                    if pos.is_empty() {
                        self.pending_reads.push(PendingRead {
                            tag: tag.to_owned(),
                            shape: out_shape,
                            slice: StagingSlice::default(),
                            numel: 0,
                            dtype: tensor.dtype(),
                        });
                        return Ok(());
                    }
                    uniforms.flush_compute_pass(encoder);
                    let elem_bytes = tensor.dtype().byte_size() as u64;
                    let row_bytes = (t_k as u64) * elem_bytes;
                    let head_stride = (t_q as u64) * row_bytes;
                    let batch_stride = (n_heads as u64) * head_stride;
                    let total_bytes = (numel as u64) * elem_bytes;
                    let pooled_out = self.ops.alloc_tensor(
                        PATTERN_SLICE_LABEL,
                        out_shape.clone(),
                        tensor.dtype(),
                    );
                    let mut dst_off = 0u64;
                    let contiguous = pos.windows(2).all(|w| w[1] == w[0] + 1);
                    for b in 0..batch {
                        for h in 0..n_heads {
                            let base = (b as u64) * batch_stride + (h as u64) * head_stride;
                            if contiguous {
                                let copy_bytes = (pos.len() as u64) * row_bytes;
                                let src_off = base + (pos[0] as u64) * row_bytes;
                                encoder.copy_buffer_to_buffer(
                                    tensor.buffer(),
                                    src_off,
                                    pooled_out.buffer(),
                                    dst_off,
                                    copy_bytes,
                                );
                                dst_off += copy_bytes;
                            } else {
                                for &q in &pos {
                                    let src_off = base + (q as u64) * row_bytes;
                                    encoder.copy_buffer_to_buffer(
                                        tensor.buffer(),
                                        src_off,
                                        pooled_out.buffer(),
                                        dst_off,
                                        row_bytes,
                                    );
                                    dst_off += row_bytes;
                                }
                            }
                        }
                    }
                    let slice =
                        self.staging
                            .stage_copy(encoder, pooled_out.buffer(), 0, total_bytes);
                    self.pending_reads.push(PendingRead {
                        tag: tag.to_owned(),
                        shape: out_shape,
                        slice,
                        numel,
                        dtype: tensor.dtype(),
                    });
                    return Ok(());
                }

                let (batch, seq_len, dim, trailing) = self.token_layout(site, tensor)?;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                let mut out_shape = vec![batch, pos.len()];
                out_shape.extend_from_slice(&trailing);
                let numel: usize = out_shape.iter().product();
                if pos.is_empty() {
                    self.pending_reads.push(PendingRead {
                        tag: tag.to_owned(),
                        shape: out_shape,
                        slice: StagingSlice::default(),
                        numel: 0,
                        dtype: tensor.dtype(),
                    });
                    return Ok(());
                }

                if let Some((src_off, byte_len)) =
                    contiguous_slice_bytes(batch, seq_len, dim, &pos, tensor.dtype().byte_size())
                {
                    self.stage_or_defer_read(
                        tensor,
                        src_off,
                        byte_len,
                        tag,
                        out_shape,
                        numel,
                        tensor.dtype(),
                        allow_defer,
                        encoder,
                        uniforms,
                    );
                    return Ok(());
                }

                let gathered =
                    self.gather_rows(tensor, batch, seq_len, dim, &pos, encoder, uniforms)?;
                let g_bytes = gathered.byte_size();
                self.stage_or_defer_read(
                    &gathered,
                    0,
                    g_bytes,
                    tag,
                    out_shape,
                    numel,
                    DType::F32,
                    true,
                    encoder,
                    uniforms,
                );
                Ok(())
            }
            ReadSpec::Units {
                indices,
                unit_width,
            } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                self.exec_read_units_resolved(
                    site,
                    action_idx,
                    tag,
                    tensor,
                    batch,
                    seq_len,
                    dim,
                    &pos,
                    indices,
                    *unit_width,
                    true,
                    encoder,
                    uniforms,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_read_units_resolved(
        &mut self,
        site: &str,
        action_idx: usize,
        tag: &str,
        tensor: &Tensor,
        batch: usize,
        seq_len: usize,
        dim: usize,
        pos: &[u32],
        indices: &[u32],
        unit_width: u32,
        allow_defer: bool,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        let uw = unit_width.max(1) as usize;
        for &u in indices {
            if (u as usize + 1) * uw > dim {
                return Err(MelatoninError::InvalidHook(format!(
                    "site '{site}': unit index {u} with width {uw} exceeds dim {dim}"
                )));
            }
        }
        let out_shape = if uw == 1 {
            vec![batch, pos.len(), indices.len()]
        } else {
            vec![batch, pos.len(), indices.len(), uw]
        };
        let numel: usize = out_shape.iter().product();
        if numel == 0 {
            self.pending_reads.push(PendingRead {
                tag: tag.to_owned(),
                shape: out_shape,
                slice: StagingSlice::default(),
                numel: 0,
                dtype: DType::F32,
            });
            return Ok(());
        }

        let gathered = self
            .ops
            .alloc_tensor("hook-gather-units", out_shape.clone(), DType::F32);
        let pos_buf = self.get_or_upload_pos(pos)?;
        let unit_buf = self.get_or_upload_u32(
            site,
            action_idx,
            0,
            "hook-units",
            vec![indices.len()],
            indices,
        )?;

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, false),
        ];
        let cached = self.ops.kernels.get_or_compile_with_layout(
            "hook-gather-units",
            HOOK_GATHER_UNITS_WGSL,
            "main",
            &entries,
        );
        let u = GatherUnitsUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            n_pos: pos.len() as u32,
            n_units: indices.len() as u32,
            unit_width: uw as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ops
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hook-gather-units"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tensor.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pos_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: unit_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: gathered.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wg_x, wg_y) = dispatch_2d(numel, 256);
        self.ops.dispatch_1(
            encoder,
            uniforms,
            "hook-gather-units",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );

        let g_bytes = gathered.byte_size();
        self.stage_or_defer_read(
            &gathered,
            0,
            g_bytes,
            tag,
            out_shape,
            numel,
            DType::F32,
            allow_defer,
            encoder,
            uniforms,
        );
        Ok(())
    }

    fn exec_cache_to_gpu(
        &mut self,
        site: &str,
        slot: &str,
        tensor: &Tensor,
        positions: &PositionSpec,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        if matches!(positions, PositionSpec::All) {
            let copy = Tensor::unpooled(
                &self.ops.ctx,
                &format!("cache:{slot}"),
                tensor.shape().to_vec(),
                tensor.dtype(),
            );
            let byte_len = tensor.byte_size();
            if byte_len > 0 {
                uniforms.flush_compute_pass(encoder);
                encoder.copy_buffer_to_buffer(tensor.buffer(), 0, copy.buffer(), 0, byte_len);
            }
            self.gpu_cache.insert(slot.to_owned(), copy);
            return Ok(());
        }
        let (batch, seq_len, dim, trailing) = self.token_layout(site, tensor)?;
        let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
        let mut out_shape = vec![batch, pos.len()];
        out_shape.extend_from_slice(&trailing);
        if pos.is_empty() {
            let empty = Tensor::unpooled(
                &self.ops.ctx,
                &format!("cache:{slot}"),
                out_shape,
                DType::F32,
            );
            self.gpu_cache.insert(slot.to_owned(), empty);
            return Ok(());
        }
        if let Some((src_off, byte_len)) =
            contiguous_slice_bytes(batch, seq_len, dim, &pos, tensor.dtype().byte_size())
        {
            let copy = Tensor::unpooled(
                &self.ops.ctx,
                &format!("cache:{slot}"),
                out_shape,
                tensor.dtype(),
            );
            if byte_len > 0 {
                uniforms.flush_compute_pass(encoder);
                encoder.copy_buffer_to_buffer(tensor.buffer(), src_off, copy.buffer(), 0, byte_len);
            }
            self.gpu_cache.insert(slot.to_owned(), copy);
            return Ok(());
        }
        let gathered = self.gather_rows(tensor, batch, seq_len, dim, &pos, encoder, uniforms)?;
        let copy = Tensor::unpooled(
            &self.ops.ctx,
            &format!("cache:{slot}"),
            out_shape,
            DType::F32,
        );
        uniforms.flush_compute_pass(encoder);
        encoder.copy_buffer_to_buffer(gathered.buffer(), 0, copy.buffer(), 0, gathered.byte_size());
        self.gpu_cache.insert(slot.to_owned(), copy);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &mut self,
        tensor: &Tensor,
        batch: usize,
        seq_len: usize,
        dim: usize,
        pos: &[u32],
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<Tensor> {
        let out =
            self.ops
                .alloc_tensor("hook-gather-rows", vec![batch, pos.len(), dim], DType::F32);
        let pos_buf = self.get_or_upload_pos(pos)?;
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.ops.kernels.get_or_compile_with_layout(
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
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ops
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hook-gather-rows"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tensor.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pos_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * dim, 256);
        self.ops.dispatch_1(
            encoder,
            uniforms,
            "hook-gather-rows",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_write(
        &mut self,
        site: &str,
        action_idx: usize,
        tensor: &Tensor,
        op: &WriteOp,
        positions: &PositionSpec,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        match op {
            WriteOp::Add { vector, scale } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() {
                    return Ok(());
                }
                let mode = if vector.len() == dim {
                    0u32
                } else if vector.len() == pos.len() * dim {
                    1u32
                } else if vector.len() == batch * pos.len() * dim {
                    2u32
                } else {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' Add vector len {} does not match dim {dim}, n_pos*dim {}, or batch*n_pos*dim {}",
                        vector.len(),
                        pos.len() * dim,
                        batch * pos.len() * dim
                    )));
                };

                let pos_buf = self.get_or_upload_pos(&pos)?;
                let vec_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    0,
                    "hook-add-vec",
                    vec![vector.len()],
                    vector,
                )?;
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, false),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                ];
                let cached = self.ops.kernels.get_or_compile_with_layout(
                    "hook-add",
                    HOOK_ADD_WGSL,
                    "main",
                    &entries,
                );
                let u = HookAddUniforms {
                    batch: batch as u32,
                    seq_len: seq_len as u32,
                    dim: dim as u32,
                    n_pos: pos.len() as u32,
                    scale: *scale,
                    mode,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (u_chunk, u_off) = uniforms.push(&u);
                let bg = self
                    .ops
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hook-add"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(u_chunk),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: tensor.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pos_buf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: vec_buf.buffer().as_entire_binding(),
                            },
                        ],
                    });
                let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * dim, 256);
                self.ops.dispatch_1(
                    encoder, uniforms, "hook-add", &cached, bg, u_off, wg_x, wg_y,
                );
                Ok(())
            }
            WriteOp::ProjectOut {
                read_rows,
                write_rows,
                rank,
                dim: op_dim,
                scale,
            } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                if *op_dim != dim || read_rows.len() != rank * dim || write_rows.len() != rank * dim
                {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' ProjectOut expects rank*dim ({rank}*{dim}), got read={} write={}",
                        read_rows.len(),
                        write_rows.len()
                    )));
                }
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() || *rank == 0 {
                    return Ok(());
                }

                let pos_buf = self.get_or_upload_pos(&pos)?;
                let r_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    0,
                    "hook-proj-r",
                    vec![*rank, dim],
                    read_rows,
                )?;
                let w_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    1,
                    "hook-proj-w",
                    vec![*rank, dim],
                    write_rows,
                )?;
                let coeffs = self.ops.alloc_tensor(
                    "hook-proj-coeffs",
                    vec![batch * pos.len(), *rank],
                    DType::F32,
                );

                // Pass 1: coeffs = X_sel @ R^T
                {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, false),
                    ];
                    let cached = self.ops.kernels.get_or_compile_with_layout(
                        "hook-project-dots",
                        HOOK_PROJECT_DOTS_WGSL,
                        "main",
                        &entries,
                    );
                    let total_jobs = batch * pos.len() * rank;
                    let (wg_x, wg_y, grid_x) = dispatch_rows(total_jobs);
                    let u = ProjectDotsUniforms {
                        batch: batch as u32,
                        seq_len: seq_len as u32,
                        dim: dim as u32,
                        n_pos: pos.len() as u32,
                        rank: *rank as u32,
                        grid_x,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let (u_chunk, u_off) = uniforms.push(&u);
                    let bg = self
                        .ops
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hook-project-dots"),
                            layout: &cached.bind_group_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: uniforms.binding(u_chunk),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tensor.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: pos_buf.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: r_buf.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: coeffs.buffer().as_entire_binding(),
                                },
                            ],
                        });
                    self.ops.dispatch_1(
                        encoder,
                        uniforms,
                        "hook-project-dots",
                        &cached,
                        bg,
                        u_off,
                        wg_x,
                        wg_y,
                    );
                }

                // Pass 2: X_sel -= scale * (coeffs @ W)
                {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, false),
                        bgl_storage(2, true),
                        bgl_storage(3, true),
                        bgl_storage(4, true),
                    ];
                    let cached = self.ops.kernels.get_or_compile_with_layout(
                        "hook-project-apply",
                        HOOK_PROJECT_APPLY_WGSL,
                        "main",
                        &entries,
                    );
                    let u = ProjectApplyUniforms {
                        batch: batch as u32,
                        seq_len: seq_len as u32,
                        dim: dim as u32,
                        n_pos: pos.len() as u32,
                        rank: *rank as u32,
                        scale: *scale,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    let (u_chunk, u_off) = uniforms.push(&u);
                    let bg = self
                        .ops
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hook-project-apply"),
                            layout: &cached.bind_group_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: uniforms.binding(u_chunk),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tensor.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: pos_buf.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: coeffs.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: w_buf.buffer().as_entire_binding(),
                                },
                            ],
                        });
                    let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * dim, 256);
                    self.ops.dispatch_1(
                        encoder,
                        uniforms,
                        "hook-project-apply",
                        &cached,
                        bg,
                        u_off,
                        wg_x,
                        wg_y,
                    );
                }
                Ok(())
            }
            WriteOp::SetUnits {
                indices,
                values,
                unit_width,
            } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let uw = (*unit_width).max(1) as usize;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() || indices.is_empty() {
                    return Ok(());
                }
                for &u in indices {
                    if (u as usize + 1) * uw > dim {
                        return Err(MelatoninError::InvalidHook(format!(
                            "site '{site}': unit index {u} with width {uw} exceeds dim {dim}"
                        )));
                    }
                }
                let value_mode = if values.len() == 1 {
                    0u32
                } else if values.len() == indices.len() {
                    1u32
                } else if values.len() == indices.len() * uw {
                    2u32
                } else {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' SetUnits values len {} must be 1, {}, or {}",
                        values.len(),
                        indices.len(),
                        indices.len() * uw
                    )));
                };

                let pos_buf = self.get_or_upload_pos(&pos)?;
                let unit_buf = self.get_or_upload_u32(
                    site,
                    action_idx,
                    0,
                    "hook-units",
                    vec![indices.len()],
                    indices,
                )?;
                let val_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    1,
                    "hook-vals",
                    vec![values.len()],
                    values,
                )?;
                self.dispatch_set_units(
                    tensor,
                    &pos_buf,
                    &unit_buf,
                    &val_buf,
                    batch,
                    seq_len,
                    dim,
                    pos.len(),
                    indices.len(),
                    uw,
                    value_mode,
                    encoder,
                    uniforms,
                )
            }
            WriteOp::ScaleShiftUnits {
                indices,
                scale,
                shift,
                unit_width,
            } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let uw = (*unit_width).max(1) as usize;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() || indices.is_empty() {
                    return Ok(());
                }
                for &u in indices {
                    if (u as usize + 1) * uw > dim {
                        return Err(MelatoninError::InvalidHook(format!(
                            "site '{site}': unit index {u} with width {uw} exceeds dim {dim}"
                        )));
                    }
                }
                let scale_mode = if scale.len() == 1 {
                    0u32
                } else if scale.len() == indices.len() {
                    1u32
                } else if scale.len() == indices.len() * uw {
                    2u32
                } else {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' ScaleShiftUnits scale len {} must be 1, {}, or {}",
                        scale.len(),
                        indices.len(),
                        indices.len() * uw
                    )));
                };
                let shift_mode = if shift.len() == 1 {
                    0u32
                } else if shift.len() == indices.len() {
                    1u32
                } else if shift.len() == indices.len() * uw {
                    2u32
                } else {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' ScaleShiftUnits shift len {} must be 1, {}, or {}",
                        shift.len(),
                        indices.len(),
                        indices.len() * uw
                    )));
                };
                let pos_buf = self.get_or_upload_pos(&pos)?;
                let unit_buf = self.get_or_upload_u32(
                    site,
                    action_idx,
                    0,
                    "hook-ss-units",
                    vec![indices.len()],
                    indices,
                )?;
                let scale_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    1,
                    "hook-ss-scale",
                    vec![scale.len()],
                    scale,
                )?;
                let shift_buf = self.get_or_upload_f32(
                    site,
                    action_idx,
                    2,
                    "hook-ss-shift",
                    vec![shift.len()],
                    shift,
                )?;

                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, false),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, true),
                    bgl_storage(5, true),
                ];
                let cached = self.ops.kernels.get_or_compile_with_layout(
                    "hook-scale-shift-units",
                    HOOK_SCALE_SHIFT_UNITS_WGSL,
                    "main",
                    &entries,
                );
                let u = ScaleShiftUnitsUniforms {
                    batch: batch as u32,
                    seq_len: seq_len as u32,
                    dim: dim as u32,
                    n_pos: pos.len() as u32,
                    n_units: indices.len() as u32,
                    unit_width: uw as u32,
                    scale_mode,
                    shift_mode,
                };
                let (u_chunk, u_off) = uniforms.push(&u);
                let bg = self
                    .ops
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hook-scale-shift-units"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(u_chunk),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: tensor.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pos_buf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: unit_buf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: scale_buf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: shift_buf.buffer().as_entire_binding(),
                            },
                        ],
                    });
                let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * indices.len() * uw, 256);
                self.ops.dispatch_1(
                    encoder,
                    uniforms,
                    "hook-scale-shift-units",
                    &cached,
                    bg,
                    u_off,
                    wg_x,
                    wg_y,
                );
                Ok(())
            }
            WriteOp::MeanAblateUnits {
                indices,
                unit_width,
            } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let uw = (*unit_width).max(1) as usize;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() || indices.is_empty() {
                    return Ok(());
                }
                for &u in indices {
                    if (u as usize + 1) * uw > dim {
                        return Err(MelatoninError::InvalidHook(format!(
                            "site '{site}': unit index {u} with width {uw} exceeds dim {dim}"
                        )));
                    }
                }

                let pos_buf = self.get_or_upload_pos(&pos)?;
                let unit_buf = self.get_or_upload_u32(
                    site,
                    action_idx,
                    0,
                    "hook-units",
                    vec![indices.len()],
                    indices,
                )?;
                let means =
                    self.ops
                        .alloc_tensor("hook-unit-means", vec![indices.len() * uw], DType::F32);

                // Pass 1: compute means across (batch, seq_len)
                {
                    let entries = [
                        bgl_uniform_dynamic(0),
                        bgl_storage(1, true),
                        bgl_storage(2, true),
                        bgl_storage(3, false),
                    ];
                    let cached = self.ops.kernels.get_or_compile_with_layout(
                        "hook-unit-means",
                        HOOK_UNIT_MEANS_WGSL,
                        "main",
                        &entries,
                    );
                    let u = UnitMeansUniforms {
                        batch: batch as u32,
                        seq_len: seq_len as u32,
                        dim: dim as u32,
                        n_units: indices.len() as u32,
                        unit_width: uw as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    let (u_chunk, u_off) = uniforms.push(&u);
                    let bg = self
                        .ops
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hook-unit-means"),
                            layout: &cached.bind_group_layout,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: uniforms.binding(u_chunk),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: tensor.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: unit_buf.buffer().as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: means.buffer().as_entire_binding(),
                                },
                            ],
                        });
                    let (wg_x, wg_y) = dispatch_2d(indices.len() * uw, 256);
                    self.ops.dispatch_1(
                        encoder,
                        uniforms,
                        "hook-unit-means",
                        &cached,
                        bg,
                        u_off,
                        wg_x,
                        wg_y,
                    );
                }

                // Pass 2: write means back into selected positions
                self.dispatch_set_units(
                    tensor,
                    &pos_buf,
                    &unit_buf,
                    &means,
                    batch,
                    seq_len,
                    dim,
                    pos.len(),
                    indices.len(),
                    uw,
                    2,
                    encoder,
                    uniforms,
                )
            }
            WriteOp::Patch { source, alpha } => {
                let (batch, seq_len, dim, _) = self.token_layout(site, tensor)?;
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() {
                    return Ok(());
                }
                let src_tensor = match source {
                    PatchSource::GpuTensor(t) => t.clone(),
                    PatchSource::HostData { values, shape } => self.get_or_upload_f32(
                        site,
                        action_idx,
                        0,
                        "hook-patch-src",
                        shape.clone(),
                        values,
                    )?,
                };
                let src_mode = if src_tensor.numel() == dim {
                    0u32
                } else if src_tensor.numel() == batch * pos.len() * dim {
                    1u32
                } else if src_tensor.numel() == batch * seq_len * dim {
                    2u32
                } else {
                    return Err(MelatoninError::InvalidHook(format!(
                        "site '{site}' Patch source numel {} doesn't match dim {dim}, selected {}, or full {}",
                        src_tensor.numel(),
                        batch * pos.len() * dim,
                        batch * seq_len * dim
                    )));
                };

                let pos_buf = self.get_or_upload_pos(&pos)?;
                let entries = [
                    bgl_uniform_dynamic(0),
                    bgl_storage(1, false),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                ];
                let cached = self.ops.kernels.get_or_compile_with_layout(
                    "hook-patch",
                    HOOK_PATCH_WGSL,
                    "main",
                    &entries,
                );
                let u = PatchUniforms {
                    batch: batch as u32,
                    seq_len: seq_len as u32,
                    dim: dim as u32,
                    n_pos: pos.len() as u32,
                    alpha: *alpha,
                    src_mode,
                    _pad0: 0,
                    _pad1: 0,
                };
                let (u_chunk, u_off) = uniforms.push(&u);
                let bg = self
                    .ops
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hook-patch"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniforms.binding(u_chunk),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: tensor.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: pos_buf.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: src_tensor.buffer().as_entire_binding(),
                            },
                        ],
                    });
                let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * dim, 256);
                self.ops.dispatch_1(
                    encoder,
                    uniforms,
                    "hook-patch",
                    &cached,
                    bg,
                    u_off,
                    wg_x,
                    wg_y,
                );
                Ok(())
            }
            WriteOp::CustomWgsl {
                source,
                entry_point,
                params,
                uniforms: user_uniforms,
                state_slot,
                workgroups,
            } => {
                let s = tensor.shape();
                let (batch, seq_len, dim) =
                    if s.len() >= 3 && s[0] == self.run_ctx.batch && s[1] == self.run_ctx.seq_len {
                        (s[0], s[1], s[2..].iter().product())
                    } else {
                        (1, 1, tensor.numel())
                    };
                let pos = positions.resolve(seq_len, self.run_ctx.pos_offset);
                if pos.is_empty() {
                    return Ok(());
                }
                let pos_start = pos[0];
                let pos_end = *pos.last().unwrap() + 1;
                let n_pos = pos.len();
                let n_rows = batch * n_pos;

                let (wg, grid_x) = match *workgroups {
                    CustomWorkgroups::Auto => {
                        let (wx, wy) = dispatch_2d(tensor.numel(), 256);
                        ([wx, wy, 1], wx.max(1))
                    }
                    CustomWorkgroups::PerRow => {
                        let (wx, wy, gx) = dispatch_rows(n_rows);
                        ([wx, wy, 1], gx)
                    }
                    CustomWorkgroups::Explicit(dims) => (dims, dims[0].max(1)),
                };
                let max_wg = self.ops.ctx.limits.max_compute_workgroups_per_dimension;
                if wg[0] > max_wg || wg[1] > max_wg || wg[2] > max_wg {
                    return Err(MelatoninError::InvalidHook(format!(
                        "custom hook workgroups {:?} exceed adapter limit {max_wg}",
                        wg
                    )));
                }

                let cached = self.ops.kernels.get_or_compile(
                    &format!("custom-hook:{site}"),
                    source,
                    entry_point,
                    LayoutKind::CustomHook,
                );
                let u = HookContextUniform {
                    batch: batch as u32,
                    seq_len: seq_len as u32,
                    dim: dim as u32,
                    pos_offset: self.run_ctx.pos_offset as u32,
                    phase: self.run_ctx.phase as u32,
                    step: self.run_ctx.step as u32,
                    pos_start,
                    pos_end,
                    n_pos: n_pos as u32,
                    n_rows: n_rows as u32,
                    grid_x,
                    flags: if self.cold { HOOK_FLAG_COLD } else { 0 },
                    uniforms: *user_uniforms,
                };
                let (u_chunk, u_off) = uniforms.push(&u);
                let pos_tensor = self.get_or_upload_pos(&pos)?;
                let params_tensor = if params.is_empty() {
                    None
                } else {
                    Some(self.get_or_upload_f32(
                        site,
                        action_idx,
                        0,
                        "custom-hook-params",
                        vec![params.len()],
                        params,
                    )?)
                };
                let params_buf = params_tensor
                    .as_ref()
                    .map(|t| t.buffer())
                    .unwrap_or(&self.ops.ctx.dummy_storage);
                let state_buf = if let Some(slot) = state_slot {
                    self.state_bank
                        .and_then(|sb| sb.get(slot))
                        .map(|t| t.buffer())
                        .ok_or_else(|| {
                            MelatoninError::InvalidHook(format!(
                                "custom hook on '{site}' references missing state slot '{slot}'"
                            ))
                        })?
                } else {
                    &self.ops.ctx.dummy_storage_rw
                };

                let bg = self
                    .ops
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("custom-hook"),
                        layout: &cached.bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: tensor.buffer().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: uniforms.binding(u_chunk),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: state_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: pos_tensor.buffer().as_entire_binding(),
                            },
                        ],
                    });

                if wg[0] > 0 && wg[1] > 0 && wg[2] > 0 {
                    uniforms.flush_compute_pass(encoder);
                    let mut pass = self.ops.begin_pass(encoder, "custom-hook");
                    pass.set_pipeline(&cached.pipeline);
                    pass.set_bind_group(0, &bg, &[u_off]);
                    pass.dispatch_workgroups(wg[0], wg[1], wg[2]);
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_set_units(
        &self,
        tensor: &Tensor,
        pos_buf: &Tensor,
        unit_buf: &Tensor,
        val_buf: &Tensor,
        batch: usize,
        seq_len: usize,
        dim: usize,
        n_pos: usize,
        n_units: usize,
        unit_width: usize,
        value_mode: u32,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
    ) -> Result<()> {
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, false),
            bgl_storage(2, true),
            bgl_storage(3, true),
            bgl_storage(4, true),
        ];
        let cached = self.ops.kernels.get_or_compile_with_layout(
            "hook-set-units",
            HOOK_SET_UNITS_WGSL,
            "main",
            &entries,
        );
        let u = SetUnitsUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            dim: dim as u32,
            n_pos: n_pos as u32,
            n_units: n_units as u32,
            unit_width: unit_width as u32,
            value_mode,
            _pad: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ops
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hook-set-units"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tensor.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pos_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: unit_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: val_buf.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wg_x, wg_y) = dispatch_2d(batch * n_pos * n_units * unit_width, 256);
        self.ops.dispatch_1(
            encoder,
            uniforms,
            "hook-set-units",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );
        Ok(())
    }

    /// Asynchronously read back all scheduled read staging slices after `queue.submit()`,
    /// mapping the packed `StagingArena` in a single `map_async` batch.
    pub async fn finish_reads_async(
        self,
    ) -> Result<(HashMap<String, ReadResult>, HashMap<String, Tensor>)> {
        let (_, reads, gpu_cache) = self.finish_reads_with_logits_async(None).await?;
        Ok((reads, gpu_cache))
    }

    /// Asynchronously read back an optional staged `logits` tensor together with all scheduled
    /// hook reads in a single `map_async` batch.
    pub async fn finish_reads_with_logits_async(
        self,
        logits_slice: Option<StagingSlice>,
    ) -> Result<(
        Vec<f32>,
        HashMap<String, ReadResult>,
        HashMap<String, Tensor>,
    )> {
        self.finish_reads_with_extra_async(move |chunks| match logits_slice {
            Some(sl) if sl.byte_len > 0 => {
                bytemuck::cast_slice::<u8, f32>(StagingArena::slice_bytes(chunks, sl)).to_vec()
            }
            _ => Vec::new(),
        })
        .await
    }

    /// Asynchronously map the shared `StagingArena` once, running `read_extra` alongside all
    /// scheduled hook reads, then releasing transient/pinned tensors.
    pub(crate) async fn finish_reads_with_extra_async<T, F>(
        self,
        read_extra: F,
    ) -> Result<(T, HashMap<String, ReadResult>, HashMap<String, Tensor>)>
    where
        F: FnOnce(&[&[u8]]) -> T,
    {
        debug_assert!(
            self.deferred_stage_copies.is_empty(),
            "finish_reads called with {} unflushed deferred staging copies",
            self.deferred_stage_copies.len()
        );
        let pending = self.pending_reads;
        let gpu_cache = self.gpu_cache;
        let deferred_destroy = self.deferred_destroy;
        let ops = self.ops;
        let (extra_val, reads) = self
            .staging
            .map_and_read_async(|chunks| {
                let extra_val = read_extra(chunks);
                let mut reads = HashMap::with_capacity(pending.len());
                for p in pending {
                    let data = if p.numel == 0 || p.slice.byte_len == 0 {
                        Vec::new()
                    } else {
                        let bytes = StagingArena::slice_bytes(chunks, p.slice);
                        match p.dtype {
                            DType::F32 => bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
                            DType::U32 => bytemuck::cast_slice::<u8, u32>(bytes)
                                .iter()
                                .map(|&x| x as f32)
                                .collect(),
                        }
                    };
                    reads.insert(
                        p.tag,
                        ReadResult {
                            shape: p.shape,
                            data,
                        },
                    );
                }
                (extra_val, reads)
            })
            .await?;
        for t in deferred_destroy {
            t.destroy_transient();
        }
        ops.pool.flush_evicted();
        Ok((extra_val, reads, gpu_cache))
    }
}

/// Parameters for dispatching a standalone `CustomWgsl` kernel without loading a model.
pub struct CustomWgslCall<'a> {
    pub source: &'a str,
    pub entry_point: &'a str,
    pub data: &'a [f32],
    /// `[rows, dim]` (treated as `batch = 1, seq_len = rows`) or `[batch, seq_len, dim]`.
    pub shape: &'a [usize],
    pub params: &'a [f32],
    pub uniforms: [u32; 8],
    pub state: Option<&'a [f32]>,
    pub positions: PositionSpec,
    pub workgroups: CustomWorkgroups,
    pub pos_offset: usize,
    pub phase: Phase,
    pub step: usize,
    /// Optional explicit override for `HOOK_FLAG_COLD`. Defaults to `phase == Phase::Prefill && pos_offset == 0`.
    pub cold: Option<bool>,
}

/// Output returned by `Ops::run_custom_wgsl_async` / `Ops::run_custom_wgsl_blocking`.
#[derive(Debug, Clone)]
pub struct CustomWgslOutput {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub state: Option<Vec<f32>>,
}

impl Ops {
    /// Gather selected token positions `pos` (relative indices in `0..seq_len`) from a 3D
    /// `[batch, seq_len, dim]` tensor into a pooled `[batch, pos.len(), dim]` tensor.
    pub fn gather_token_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        tensor: &Tensor,
        pos: &[u32],
    ) -> Result<Tensor> {
        let s = tensor.shape();
        if s.len() != 3 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "gather_token_rows expects 3D [batch, seq_len, dim], got {s:?}"
            )));
        }
        let (batch, seq_len, dim) = (s[0], s[1], s[2]);
        for &p in pos {
            if (p as usize) >= seq_len {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "logits position {p} out of range for seq_len {seq_len}"
                )));
            }
        }
        if pos.is_empty() {
            return Ok(Tensor::unpooled(
                &self.ctx,
                "gather-token-rows-empty",
                vec![batch, 0, dim],
                DType::F32,
            ));
        }
        let out = self.alloc_tensor("gather-token-rows", vec![batch, pos.len(), dim], DType::F32);
        // Fast path for single-batch single-row gather (e.g. LogitsMode::Last in prefill):
        // direct buffer copy with zero shader dispatch or position buffer upload.
        if batch == 1 && pos.len() == 1 {
            let row_bytes = (dim * std::mem::size_of::<f32>()) as u64;
            let src_offset = (pos[0] as u64) * row_bytes;
            if row_bytes > 0 {
                uniforms.flush_compute_pass(encoder);
                encoder.copy_buffer_to_buffer(
                    tensor.buffer(),
                    src_offset,
                    out.buffer(),
                    0,
                    row_bytes,
                );
            }
            return Ok(out);
        }
        let pos_buf = Tensor::from_u32_slice(&self.ctx, "gather-token-pos", vec![pos.len()], pos)?;
        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self.kernels.get_or_compile_with_layout(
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
        let (u_chunk, u_off) = uniforms.push(&u);
        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gather-token-rows"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tensor.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pos_buf.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });
        let (wg_x, wg_y) = dispatch_2d(batch * pos.len() * dim, 256);
        self.dispatch_1(
            encoder,
            uniforms,
            "gather-token-rows",
            &cached,
            bg,
            u_off,
            wg_x,
            wg_y,
        );
        Ok(out)
    }

    /// Dispatch a `CustomWgsl` kernel directly on a host-provided `[rows, d]` or `[B, T, d]`
    /// tensor using the exact same `@group(0)` ABI, `HookContext`, `positions` binding, and
    /// `PerRow` 2D flattening as live model execution — without loading a model.
    pub async fn run_custom_wgsl_async(
        &self,
        call: CustomWgslCall<'_>,
    ) -> Result<CustomWgslOutput> {
        let (batch, seq_len, dim, out_shape) = match call.shape {
            [rows, d] => (1usize, *rows, *d, vec![*rows, *d]),
            [b, t, d] => (*b, *t, *d, vec![*b, *t, *d]),
            other => {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "run_custom_wgsl expects 2D [rows, dim] or 3D [batch, seq_len, dim], got {other:?}"
                )));
            }
        };
        let expected = batch * seq_len * dim;
        if call.data.len() != expected {
            return Err(MelatoninError::ShapeMismatch(format!(
                "run_custom_wgsl data length {} != product of shape {:?}",
                call.data.len(),
                call.shape
            )));
        }

        let tensor = Tensor::from_f32_slice(
            &self.ctx,
            "standalone-custom-wgsl-data",
            vec![batch, seq_len, dim],
            call.data,
        )?;
        let mut state_bank = StateBank::new();
        let state_slot = if let Some(st) = call.state {
            state_bank.set_f32(&self.ctx, "state", st)?;
            Some("state".to_owned())
        } else {
            None
        };

        let mut prog = HookProgram::new();
        prog.write(
            "standalone",
            WriteOp::CustomWgsl {
                source: call.source.to_owned(),
                entry_point: call.entry_point.to_owned(),
                params: call.params.to_vec(),
                uniforms: call.uniforms,
                state_slot: state_slot.clone(),
                workgroups: call.workgroups,
            },
            call.positions,
            PhaseFilter::Any,
        );

        let run_ctx = RunContext {
            batch,
            seq_len,
            pos_offset: call.pos_offset,
            phase: call.phase,
            step: call.step,
        };
        let cold = call.cold.unwrap_or_else(|| run_ctx.is_cold());
        let mut runner = HookRunner::new(self, &prog, run_ctx, Some(&state_bank)).with_cold(cold);
        let mut uniforms = self.new_uniform_arena();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("standalone-custom-wgsl"),
            });
        runner.visit("standalone", &tensor, &mut encoder, &mut uniforms)?;
        uniforms.upload();
        self.ctx.queue.submit([encoder.finish()]);
        for t in runner.deferred_destroy.drain(..) {
            t.destroy_transient();
        }

        let data = tensor.to_vec_f32_async(&self.ctx).await?;
        tensor.destroy_transient();
        let state = if let Some(slot) = &state_slot {
            let t = state_bank.get(slot).expect("state slot exists");
            Some(t.to_vec_f32_async(&self.ctx).await?)
        } else {
            None
        };
        state_bank.clear();
        Ok(CustomWgslOutput {
            data,
            shape: out_shape,
            state,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_custom_wgsl_blocking(&self, call: CustomWgslCall<'_>) -> Result<CustomWgslOutput> {
        pollster::block_on(self.run_custom_wgsl_async(call))
    }
}
