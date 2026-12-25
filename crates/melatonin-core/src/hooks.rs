use std::collections::{BTreeMap, HashMap};

use crate::error::{MelatoninError, Result};
use crate::tensor::Tensor;

/// Bitmask flag in `HookContext::flags` indicating a cold sequence start
/// (`phase == Phase::Prefill && pos_offset == 0`, or explicit `cold = true`).
pub const HOOK_FLAG_COLD: u32 = 1 << 0;

/// Execution phase of a forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prefill = 0,
    Decode = 1,
}

/// Which sequence positions should have `lm_head` logits computed and returned by `forward`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LogitsMode {
    /// Compute logits for every token position (`[batch, seq_len, vocab_size]`). Default.
    #[default]
    All,
    /// Compute logits only for the final token position (`[batch, 1, vocab_size]`).
    Last,
    /// Skip `lm_head` completely; returns an empty `[batch, 0, vocab_size]` tensor without
    /// allocating logits scratch.
    None,
    /// Compute logits only for the specified relative token positions in `0..seq_len`
    /// (`[batch, positions.len(), vocab_size]`).
    Positions(Vec<u32>),
}

/// Filter determining which phases/steps a hook fires on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhaseFilter {
    #[default]
    Any,
    PrefillOnly,
    DecodeOnly,
    StepRange {
        start: usize,
        end: usize,
    },
}

impl PhaseFilter {
    pub fn matches(self, phase: Phase, step: usize) -> bool {
        match self {
            PhaseFilter::Any => true,
            PhaseFilter::PrefillOnly => phase == Phase::Prefill,
            PhaseFilter::DecodeOnly => phase == Phase::Decode,
            PhaseFilter::StepRange { start, end } => step >= start && step < end,
        }
    }
}

/// Position selection for reads and writes on token-indexed sites.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PositionSpec {
    /// Every position in the current forward pass (`0..seq_len`).
    #[default]
    All,
    /// Last position of the current forward pass (`seq_len - 1`).
    Last,
    /// Relative range `[start, end)` within the current forward pass.
    Range { start: usize, end: usize },
    /// Explicit relative indices within `0..seq_len`.
    Indices(Vec<u32>),
    /// Explicit absolute sequence positions matched against `pos_offset + t`.
    Absolute(Vec<u32>),
    /// All tokens whose absolute sequence position is `>= min_pos` (e.g. `FromAbsolute(1)` skips sink pos 0).
    FromAbsolute(usize),
}

impl PositionSpec {
    /// Resolve to relative token indices in `0..seq_len` for the current pass.
    pub fn resolve(&self, seq_len: usize, pos_offset: usize) -> Vec<u32> {
        match self {
            PositionSpec::All => (0..seq_len as u32).collect(),
            PositionSpec::Last => {
                if seq_len == 0 {
                    Vec::new()
                } else {
                    vec![(seq_len - 1) as u32]
                }
            }
            PositionSpec::Range { start, end } => {
                let s = (*start).min(seq_len);
                let e = (*end).min(seq_len);
                (s as u32..e as u32).collect()
            }
            PositionSpec::Indices(idxs) => idxs
                .iter()
                .copied()
                .filter(|&i| (i as usize) < seq_len)
                .collect(),
            PositionSpec::Absolute(abs) => {
                let mut out = Vec::new();
                for &a in abs {
                    let a_usize = a as usize;
                    if a_usize >= pos_offset && a_usize < pos_offset + seq_len {
                        out.push((a_usize - pos_offset) as u32);
                    }
                }
                out
            }
            PositionSpec::FromAbsolute(min_pos) => (0..seq_len)
                .filter(|&t| pos_offset + t >= *min_pos)
                .map(|t| t as u32)
                .collect(),
        }
    }

    /// Return `true` iff at least one position in `0..seq_len` matches this spec.
    pub fn has_any(&self, seq_len: usize, pos_offset: usize) -> bool {
        if seq_len == 0 {
            return false;
        }
        match self {
            PositionSpec::All | PositionSpec::Last => true,
            PositionSpec::Range { start, end } => (*start).min(seq_len) < (*end).min(seq_len),
            PositionSpec::Indices(idxs) => idxs.iter().any(|&i| (i as usize) < seq_len),
            PositionSpec::Absolute(abs) => abs.iter().any(|&a| {
                let a = a as usize;
                a >= pos_offset && a < pos_offset + seq_len
            }),
            PositionSpec::FromAbsolute(min_pos) => pos_offset + seq_len > *min_pos,
        }
    }
}

/// What a read hook extracts from a site.
#[derive(Debug, Clone)]
pub enum ReadSpec {
    /// Capture the full site at the selected positions.
    Full,
    /// Gather specific units (width `unit_width`, e.g. `1` for neurons, `head_dim` for heads).
    Units { indices: Vec<u32>, unit_width: u32 },
}

/// Source data for a `Patch` write intervention.
#[derive(Clone)]
pub enum PatchSource {
    /// Zero-round-trip GPU tensor captured in an earlier pass via `CacheToGpu`.
    GpuTensor(Tensor),
    /// Host-provided `f32` buffer matching `[selected_positions * batch, dim]` or `[dim]`.
    HostData { values: Vec<f32>, shape: Vec<usize> },
}

/// Workgroup dispatch strategy for `WriteOp::CustomWgsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CustomWorkgroups {
    /// Automatic 1D element dispatch (`dispatch_2d(batch * seq_len * dim, 256)`).
    #[default]
    Auto,
    /// Exactly one workgroup per selected `(batch, position)` row (`batch * n_pos` rows),
    /// flattened onto a 2D grid `(grid_x, ceil(n_rows / grid_x), 1)` with `grid_x <= 65535`.
    ///
    /// Inside the kernel:
    /// - `let row_idx = wg.y * ctx.grid_x + wg.x;` (guard `if (row_idx >= ctx.n_rows) { return; }`)
    /// - `let b = row_idx / ctx.n_pos; let p_idx = row_idx - b * ctx.n_pos; let t = positions[p_idx];`
    /// - `let row_base = (b * ctx.seq_len + t) * ctx.dim;`
    PerRow,
    /// Explicit `[x, y, z]` workgroup dimensions (validated against adapter limits).
    Explicit([u32; 3]),
}

/// Write intervention applied in-place to a site's GPU buffer.
#[derive(Clone)]
pub enum WriteOp {
    /// Add `scale * vector` to each selected token row (`vector` len = `dim`, or `n_pos * dim`).
    Add { vector: Vec<f32>, scale: f32 },
    /// Project out (or scale) a rank-`K` subspace given dual read rows `R [K, D]` and write rows `W [K, D]`:
    /// `x <- x - scale * ((x @ R^T) @ W)`.
    ProjectOut {
        read_rows: Vec<f32>,
        write_rows: Vec<f32>,
        rank: usize,
        dim: usize,
        scale: f32,
    },
    /// Set selected units (`unit_width` floats each) to explicit values (`len == 1`, `len == indices.len()`,
    /// or `len == indices.len() * unit_width`).
    SetUnits {
        indices: Vec<u32>,
        values: Vec<f32>,
        unit_width: u32,
    },
    /// Sparse affine transform on selected units (`unit_width` floats each):
    /// `x' = scale * x + shift`.
    /// Each of `scale` and `shift` independently accepts `len == 1` (scalar broadcast),
    /// `len == indices.len()` (per-unit scalar broadcast across `unit_width`), or
    /// `len == indices.len() * unit_width` (per-element).
    ScaleShiftUnits {
        indices: Vec<u32>,
        scale: Vec<f32>,
        shift: Vec<f32>,
        unit_width: u32,
    },
    /// Replace selected units at selected positions with their mean across all `(batch, pos)` rows
    /// of the current pass, computed on GPU.
    MeanAblateUnits { indices: Vec<u32>, unit_width: u32 },
    /// Replace (or blend: `(1 - alpha) * x + alpha * src`) from a cached activation.
    Patch { source: PatchSource, alpha: f32 },
    /// Execute a user-provided WGSL compute shader bound to the fixed `@group(0)` hook ABI.
    CustomWgsl {
        source: String,
        entry_point: String,
        params: Vec<f32>,
        /// Up to 8 user-defined `u32` uniform scalars passed in `HookContext` (bytes 48..80) so
        /// shaders can branch or loop around `workgroupBarrier()` in WGSL uniform control flow.
        uniforms: [u32; 8],
        state_slot: Option<String>,
        workgroups: CustomWorkgroups,
    },
}

/// One ordered action attached to a site.
#[derive(Clone)]
pub enum HookAction {
    Read {
        tag: String,
        spec: ReadSpec,
        positions: PositionSpec,
        phase: PhaseFilter,
        /// When `true`, runs in a pre-write pass before any write on the same site even if
        /// registered (or appended in wire format) after writes. When `false` (default), executes
        /// in exact registration order.
        before_writes: bool,
    },
    CacheToGpu {
        slot: String,
        positions: PositionSpec,
        phase: PhaseFilter,
        /// When `true`, captures the site before any write on the same site even if registered
        /// after writes. When `false` (default), executes in exact registration order.
        before_writes: bool,
    },
    Write {
        op: WriteOp,
        positions: PositionSpec,
        phase: PhaseFilter,
    },
}

impl HookAction {
    pub fn positions(&self) -> &PositionSpec {
        match self {
            HookAction::Read { positions, .. }
            | HookAction::CacheToGpu { positions, .. }
            | HookAction::Write { positions, .. } => positions,
        }
    }

    pub fn phase(&self) -> PhaseFilter {
        match self {
            HookAction::Read { phase, .. }
            | HookAction::CacheToGpu { phase, .. }
            | HookAction::Write { phase, .. } => *phase,
        }
    }

    pub fn is_before_writes(&self) -> bool {
        match self {
            HookAction::Read { before_writes, .. }
            | HookAction::CacheToGpu { before_writes, .. } => *before_writes,
            HookAction::Write { .. } => false,
        }
    }
}

/// One registered action on a site, carrying its deterministic global `id` (`0..num_actions`)
/// assigned in registration / wire order.
#[derive(Clone)]
pub struct SiteAction {
    pub id: usize,
    pub action: HookAction,
}

/// Runtime hook program attached to a forward pass.
///
/// Swapping or modifying a `HookProgram` between passes never rebuilds the model.
/// Every action registered on a `HookProgram` receives a sequential global `action_id` (`0..action_count()`)
/// in registration order, which indexes `PreparedHookProgram::set_active(&[bool])`.
#[derive(Clone, Default)]
pub struct HookProgram {
    pub sites: HashMap<String, Vec<SiteAction>>,
    /// Declared persistent `StateBank` slots `(slot_name -> element_count)` auto-allocated zeroed
    /// on first use and zeroed in place across `Session::reset`.
    pub state_slots: BTreeMap<String, usize>,
    next_id: usize,
}

impl HookProgram {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.next_id == 0 && self.state_slots.is_empty()
    }

    /// Declare a persistent `StateBank` slot of `len` `f32` elements required by this program.
    ///
    /// Declared slots are automatically zero-allocated on a `Session` on first use and zeroed in
    /// place across `Session::reset` without host bookkeeping or GPU buffer reallocation.
    pub fn declare_state(&mut self, name: impl Into<String>, len: usize) -> &mut Self {
        self.state_slots.insert(name.into(), len);
        self
    }

    pub fn state_slots(&self) -> &BTreeMap<String, usize> {
        &self.state_slots
    }

    /// Total number of registered actions across all sites.
    pub fn action_count(&self) -> usize {
        self.next_id
    }

    /// The global `action_id` of the most recently registered action, if any.
    pub fn last_action_id(&self) -> Option<usize> {
        self.next_id.checked_sub(1)
    }

    pub fn has_site(&self, site: &str) -> bool {
        self.sites.get(site).is_some_and(|v| !v.is_empty())
    }

    pub fn actions(&self, site: &str) -> Option<&[SiteAction]> {
        self.sites.get(site).map(Vec::as_slice)
    }

    /// Iterate `(site, &SiteAction)` across all sites sorted by global `action_id` (registration order).
    pub fn iter_ordered(&self) -> Vec<(&str, &SiteAction)> {
        let mut all: Vec<(&str, &SiteAction)> = Vec::with_capacity(self.next_id);
        for (site, acts) in &self.sites {
            for sa in acts {
                all.push((site.as_str(), sa));
            }
        }
        all.sort_by_key(|(_, sa)| sa.id);
        all
    }

    pub fn push(&mut self, site: impl Into<String>, action: HookAction) -> &mut Self {
        let id = self.next_id;
        self.next_id += 1;
        self.sites
            .entry(site.into())
            .or_default()
            .push(SiteAction { id, action });
        self
    }

    pub fn read_full(&mut self, site: impl Into<String>) -> &mut Self {
        let s = site.into();
        self.push(
            s.clone(),
            HookAction::Read {
                tag: s,
                spec: ReadSpec::Full,
                positions: PositionSpec::All,
                phase: PhaseFilter::Any,
                before_writes: false,
            },
        )
    }

    pub fn read_full_tagged(
        &mut self,
        site: impl Into<String>,
        tag: impl Into<String>,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::Read {
                tag: tag.into(),
                spec: ReadSpec::Full,
                positions,
                phase,
                before_writes: false,
            },
        )
    }

    pub fn read_full_before_writes(
        &mut self,
        site: impl Into<String>,
        tag: impl Into<String>,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::Read {
                tag: tag.into(),
                spec: ReadSpec::Full,
                positions,
                phase,
                before_writes: true,
            },
        )
    }

    pub fn read_units(
        &mut self,
        site: impl Into<String>,
        tag: impl Into<String>,
        indices: Vec<u32>,
        unit_width: u32,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::Read {
                tag: tag.into(),
                spec: ReadSpec::Units {
                    indices,
                    unit_width,
                },
                positions,
                phase,
                before_writes: false,
            },
        )
    }

    pub fn read_units_before_writes(
        &mut self,
        site: impl Into<String>,
        tag: impl Into<String>,
        indices: Vec<u32>,
        unit_width: u32,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::Read {
                tag: tag.into(),
                spec: ReadSpec::Units {
                    indices,
                    unit_width,
                },
                positions,
                phase,
                before_writes: true,
            },
        )
    }

    pub fn cache_to_gpu(
        &mut self,
        site: impl Into<String>,
        slot: impl Into<String>,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::CacheToGpu {
                slot: slot.into(),
                positions,
                phase,
                before_writes: false,
            },
        )
    }

    pub fn cache_to_gpu_before_writes(
        &mut self,
        site: impl Into<String>,
        slot: impl Into<String>,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::CacheToGpu {
                slot: slot.into(),
                positions,
                phase,
                before_writes: true,
            },
        )
    }

    pub fn write(
        &mut self,
        site: impl Into<String>,
        op: WriteOp,
        positions: PositionSpec,
        phase: PhaseFilter,
    ) -> &mut Self {
        self.push(
            site,
            HookAction::Write {
                op,
                positions,
                phase,
            },
        )
    }
}

/// Host-side tensor returned by a read hook.
#[derive(Debug, Clone)]
pub struct ReadResult {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Per-pass execution metadata passed to ops and hook contexts.
#[derive(Debug, Clone, Copy)]
pub struct RunContext {
    pub batch: usize,
    pub seq_len: usize,
    pub pos_offset: usize,
    pub phase: Phase,
    pub step: usize,
}

impl RunContext {
    /// Returns `true` when this forward starts a new sequence (`Prefill` at `pos_offset == 0`).
    pub fn is_cold(&self) -> bool {
        self.phase == Phase::Prefill && self.pos_offset == 0
    }
}

/// Output of one forward pass.
pub struct ForwardOutput {
    pub logits: Tensor,
    pub reads: HashMap<String, ReadResult>,
    pub gpu_cache: HashMap<String, Tensor>,
}

/// Pre-uploaded GPU-resident hook program for zero-allocation reuse across decode steps.
///
/// Created via `PreparedHookProgram::prepare(ops, &program)` (or `model.prepare_hooks(&program)`).
/// Uploads all static hook payloads (`Add`, `ProjectOut`, `SetUnits`, `MeanAblateUnits`,
/// `Patch::HostData`, `CustomWgsl::params`, `ReadSpec::Units`), pre-caches the `[0u32]` single-step
/// position buffer for decode, and pre-compiles all custom WGSL pipelines.
#[derive(Clone)]
pub struct PreparedHookProgram {
    pub program: HookProgram,
    /// Per-action active mask indexed by `SiteAction::id` (`0..program.action_count()`).
    /// All actions start active (`true`); mutate via `set_active` / `set_action_active` between forwards
    /// without re-preparing or re-uploading GPU buffers.
    pub(crate) active: Vec<bool>,
    /// Pre-uploaded static payload buffers keyed by `(site, action_idx, sub_id)`.
    pub(crate) buffers: HashMap<(String, usize, u8), Tensor>,
    /// Pre-uploaded `[0u32]` position buffer reused on every single-token decode step.
    pub(crate) pos_zero: Tensor,
}

impl PreparedHookProgram {
    pub fn program(&self) -> &HookProgram {
        &self.program
    }

    pub fn state_slots(&self) -> &BTreeMap<String, usize> {
        &self.program.state_slots
    }

    pub fn num_actions(&self) -> usize {
        self.active.len()
    }

    pub fn active(&self) -> &[bool] {
        &self.active
    }

    pub fn is_active(&self, action_id: usize) -> bool {
        self.active.get(action_id).copied().unwrap_or(false)
    }

    /// Replace the per-action active mask (`mask.len()` must equal `num_actions()`).
    pub fn set_active(&mut self, mask: &[bool]) -> Result<()> {
        if mask.len() != self.active.len() {
            return Err(MelatoninError::InvalidHook(format!(
                "active mask length {} != prepared action count {}",
                mask.len(),
                self.active.len()
            )));
        }
        self.active.copy_from_slice(mask);
        Ok(())
    }

    /// Enable or disable a single action by its global `action_id` (`0..num_actions()`).
    pub fn set_action_active(&mut self, action_id: usize, active: bool) -> Result<()> {
        let n = self.active.len();
        let slot = self.active.get_mut(action_id).ok_or_else(|| {
            MelatoninError::InvalidHook(format!(
                "action_id {action_id} out of range (num_actions={n})"
            ))
        })?;
        *slot = active;
        Ok(())
    }

    /// Enable or disable every action in this prepared program.
    pub fn set_all_active(&mut self, active: bool) {
        self.active.fill(active);
    }

    /// Explicitly destroy GPU buffers owned solely by this prepared hook program. Call only
    /// between forwards (never while an unsubmitted command encoder references them).
    pub fn destroy_buffers(&mut self) {
        for (_, t) in self.buffers.drain() {
            t.destroy_transient();
        }
        let dummy = self.pos_zero.clone();
        drop(dummy);
        // `pos_zero` will be destroyed only if no other clone holds it when `self` drops via
        // explicit call; clone-guarded destroy on `self.pos_zero` is safe when strong_count == 1.
    }

    pub fn get_buf(&self, site: &str, action_idx: usize, sub_id: u8) -> Option<&Tensor> {
        self.buffers.get(&(site.to_owned(), action_idx, sub_id))
    }

    pub fn num_preloaded_buffers(&self) -> usize {
        self.buffers.len()
    }
}

/// Output of a forward pass whose logits and hook reads were coalesced into a single GPU-to-CPU
/// staging readback (`forward_to_host_*` / `forward_prepared_to_host_*`).
pub struct HostForwardOutput {
    pub logits: Vec<f32>,
    pub logits_shape: Vec<usize>,
    pub reads: HashMap<String, ReadResult>,
    pub gpu_cache: HashMap<String, Tensor>,
}
