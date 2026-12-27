use std::collections::{BTreeMap, HashMap, HashSet};

use crate::device::GpuContext;
use crate::error::{MelatoninError, Result};
use crate::tensor::{DType, Tensor};

/// Per-layer KV cache for softmax attention layers.
/// Layout: `[batch, n_kv_heads, max_seq, head_dim]`, stored in `f32`.
pub struct KvCache {
    pub k: Tensor,
    pub v: Tensor,
    pub n_kv_heads: usize,
    pub max_seq: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
}

impl KvCache {
    pub fn new(
        ctx: &GpuContext,
        batch: usize,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
    ) -> Self {
        let shape = vec![batch, n_kv_heads, max_seq, head_dim];
        Self {
            k: Tensor::unpooled(ctx, "kv-cache-k", shape.clone(), DType::F32),
            v: Tensor::unpooled(ctx, "kv-cache-v", shape, DType::F32),
            n_kv_heads,
            max_seq,
            head_dim,
            sliding_window,
        }
    }
}

/// Per-layer recurrent cache for Gated DeltaNet layers.
pub struct DeltaNetCache {
    /// Fast-weight memory `[batch, n_v_heads, d_k, d_v]`, `f32`.
    pub state: Tensor,
    /// Trailing causal conv1d inputs `[batch, conv_dim, kernel_size - 1]`, `f32`.
    pub conv_tail: Tensor,
    pub n_v_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub conv_dim: usize,
    pub kernel_size: usize,
}

impl DeltaNetCache {
    pub fn new(
        ctx: &GpuContext,
        batch: usize,
        n_v_heads: usize,
        d_k: usize,
        d_v: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) -> Self {
        let state_len = batch * n_v_heads * d_k * d_v;
        let tail_width = kernel_size.saturating_sub(1);
        let tail_len = batch * conv_dim * tail_width;
        let state = Tensor::from_f32_slice(
            ctx,
            "deltanet-state",
            vec![batch, n_v_heads, d_k, d_v],
            &vec![0.0f32; state_len],
        )
        .expect("valid deltanet state");
        let conv_tail = Tensor::from_f32_slice(
            ctx,
            "deltanet-conv-tail",
            vec![batch, conv_dim, tail_width],
            &vec![0.0f32; tail_len],
        )
        .expect("valid deltanet conv_tail");
        Self {
            state,
            conv_tail,
            n_v_heads,
            d_k,
            d_v,
            conv_dim,
            kernel_size,
        }
    }

    pub fn zero(&self, ctx: &GpuContext) {
        let state_zeros = vec![0u8; self.state.byte_size() as usize];
        if !state_zeros.is_empty() {
            ctx.queue.write_buffer(self.state.buffer(), 0, &state_zeros);
        }
        let tail_zeros = vec![0u8; self.conv_tail.byte_size() as usize];
        if !tail_zeros.is_empty() {
            ctx.queue
                .write_buffer(self.conv_tail.buffer(), 0, &tail_zeros);
        }
    }
}

/// Polymorphic per-layer cache supporting softmax KV, DeltaNet recurrence, and KV sharing.
pub enum LayerCache {
    Kv(KvCache),
    Recurrent(DeltaNetCache),
    SharedKv { source_layer: usize },
    Empty,
}

/// Named GPU-resident buffers persisting across decode steps for stateful hooks
/// (e.g. drowse gating token `t`'s steering on token `t - 1`'s probe readings without host round trips).
///
/// Slots fall into two lifecycles:
/// - **Declared (persistent) slots** — registered via `HookProgram::declare_state` (or wire
///   `"state_slots"`) or `StateBank::declare_zeros`. `Session::reset` zeroes them in place
///   without reallocating their GPU buffers; `Session::clear_state` / `StateBank::clear` drops them.
/// - **Ad-hoc slots** — created directly via `create_zeros` / `set_f32` without being declared.
///   `Session::reset` drops them.
#[derive(Default)]
pub struct StateBank {
    slots: HashMap<String, Tensor>,
    persistent: HashSet<String>,
}

impl StateBank {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
            persistent: HashSet::new(),
        }
    }

    pub fn create_zeros(&mut self, ctx: &GpuContext, name: impl Into<String>, len: usize) {
        let name = name.into();
        let data = vec![0.0f32; len.max(1)];
        let tensor = Tensor::from_f32_slice(ctx, &format!("state:{name}"), vec![len.max(1)], &data)
            .expect("valid 1d tensor");
        self.slots.insert(name, tensor);
    }

    /// Declare a persistent zeroed slot that survives `Session::reset` (zeroed in place).
    ///
    /// If the slot already exists with the same length, it is zeroed in place without reallocating
    /// and marked persistent. If it exists with a different length, returns `ShapeMismatch`.
    pub fn declare_zeros(
        &mut self,
        ctx: &GpuContext,
        name: impl Into<String>,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Err(MelatoninError::InvalidHook(
                "declared state slot length must be >= 1".to_owned(),
            ));
        }
        let name = name.into();
        if let Some(existing) = self.slots.get(&name) {
            if existing.numel() != len {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "state slot '{name}' already exists with {} elements, cannot declare length {len}",
                    existing.numel()
                )));
            }
            self.zero_slot(ctx, &name)?;
        } else {
            let data = vec![0.0f32; len];
            let tensor = Tensor::from_f32_slice(ctx, &format!("state:{name}"), vec![len], &data)?;
            self.slots.insert(name.clone(), tensor);
        }
        self.persistent.insert(name);
        Ok(())
    }

    /// Ensure every declared `(name, len)` slot exists on GPU (allocating missing ones zeroed)
    /// and mark each as persistent so `Session::reset` zeroes them in place without dropping them.
    /// Existing slots with matching length keep their current contents untouched.
    pub fn ensure_declared(
        &mut self,
        ctx: &GpuContext,
        declared: &BTreeMap<String, usize>,
    ) -> Result<()> {
        for (name, &len) in declared {
            if len == 0 {
                return Err(MelatoninError::InvalidHook(format!(
                    "declared state slot '{name}' length must be >= 1"
                )));
            }
            if let Some(existing) = self.slots.get(name) {
                if existing.numel() != len {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "state slot '{name}' has {} elements, but program declares length {len}",
                        existing.numel()
                    )));
                }
            } else {
                let data = vec![0.0f32; len];
                let tensor =
                    Tensor::from_f32_slice(ctx, &format!("state:{name}"), vec![len], &data)?;
                self.slots.insert(name.clone(), tensor);
            }
            self.persistent.insert(name.clone());
        }
        Ok(())
    }

    /// Drop ad-hoc (non-declared) slots and zero all declared (persistent) slots in place
    /// without reallocating their GPU buffers.
    pub fn reset_declared(&mut self, ctx: &GpuContext) {
        let dropped: Vec<String> = self
            .slots
            .keys()
            .filter(|k| !self.persistent.contains(*k))
            .cloned()
            .collect();
        for key in dropped {
            if let Some(t) = self.slots.remove(&key) {
                t.destroy_transient();
            }
        }
        for tensor in self.slots.values() {
            let byte_len = tensor.byte_size() as usize;
            if byte_len > 0 {
                let zeros = vec![0u8; byte_len];
                ctx.queue.write_buffer(tensor.buffer(), 0, &zeros);
            }
        }
    }

    pub fn is_persistent(&self, name: &str) -> bool {
        self.persistent.contains(name)
    }

    pub fn set_f32(
        &mut self,
        ctx: &GpuContext,
        name: impl Into<String>,
        data: &[f32],
    ) -> Result<()> {
        let name = name.into();
        let tensor = Tensor::from_f32_slice(ctx, &format!("state:{name}"), vec![data.len()], data)?;
        self.slots.insert(name, tensor);
        Ok(())
    }

    /// Overwrite an existing state slot in place without reallocating its GPU buffer.
    pub fn write_f32(&self, ctx: &GpuContext, name: &str, data: &[f32]) -> Result<()> {
        let tensor = self
            .slots
            .get(name)
            .ok_or_else(|| MelatoninError::InvalidHook(format!("state slot '{name}' not found")))?;
        if tensor.numel() != data.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "state slot '{name}' has {} elements, got {}",
                tensor.numel(),
                data.len()
            )));
        }
        if !data.is_empty() {
            ctx.queue
                .write_buffer(tensor.buffer(), 0, bytemuck::cast_slice(data));
        }
        Ok(())
    }

    /// Zero an existing state slot in place without reallocating its GPU buffer.
    pub fn zero_slot(&self, ctx: &GpuContext, name: &str) -> Result<()> {
        let tensor = self
            .slots
            .get(name)
            .ok_or_else(|| MelatoninError::InvalidHook(format!("state slot '{name}' not found")))?;
        let byte_len = tensor.byte_size() as usize;
        if byte_len > 0 {
            let zeros = vec![0u8; byte_len];
            ctx.queue.write_buffer(tensor.buffer(), 0, &zeros);
        }
        Ok(())
    }

    /// Zero all existing state slots in place without reallocating their GPU buffers.
    pub fn zero_all(&self, ctx: &GpuContext) {
        for tensor in self.slots.values() {
            let byte_len = tensor.byte_size() as usize;
            if byte_len > 0 {
                let zeros = vec![0u8; byte_len];
                ctx.queue.write_buffer(tensor.buffer(), 0, &zeros);
            }
        }
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.slots.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.slots.contains_key(name)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Drop every state slot (both ad-hoc and declared/persistent), destroying transient GPU buffers.
    pub fn clear(&mut self) {
        for (_, t) in self.slots.drain() {
            t.destroy_transient();
        }
        self.persistent.clear();
    }
}

/// Persistent execution state across prefill and decode steps.
pub struct Session {
    pub layers: Vec<LayerCache>,
    pub batch_size: usize,
    pub max_seq: usize,
    /// Number of tokens currently stored in the cache.
    pub pos: usize,
    /// Decode step index (`0` during/after prefill, increments on each decode pass).
    pub step: usize,
    /// Persistent GPU-resident state bank accessible by hooks.
    pub state_bank: StateBank,
    /// Lazily compiled single-pass fast-path decode graph (only allocated when `fast_path` is used).
    pub(crate) fast_decode: Option<Box<crate::fast::FastDecodePlan>>,
}

impl Session {
    pub fn new(layers: Vec<LayerCache>, batch_size: usize, max_seq: usize) -> Self {
        Self {
            layers,
            batch_size,
            max_seq,
            pos: 0,
            step: 0,
            state_bank: StateBank::new(),
            fast_decode: None,
        }
    }

    /// Reset sequence position, decode step, recurrent caches, and `StateBank`.
    ///
    /// Declared (persistent) state slots survive reset and are zeroed in place without
    /// reallocating GPU buffers; ad-hoc slots are dropped. Call `clear_state` to drop
    /// every slot including declared ones.
    pub fn reset(&mut self, ctx: &GpuContext) {
        self.pos = 0;
        self.step = 0;
        for layer in &self.layers {
            if let LayerCache::Recurrent(rc) = layer {
                rc.zero(ctx);
            }
        }
        self.state_bank.reset_declared(ctx);
    }

    /// Truncate the session's cached sequence back to `new_len` tokens (`0 <= new_len <= self.pos`)
    /// so a regenerate or fork reuses the prefix KV cache without re-prefilling.
    ///
    /// Behavior per cache layout:
    /// - **Dense `KvCache` (`sliding_window: None`)**: O(1), zero GPU work — keys/values are stored
    ///   linearly in `0..max_seq`, so positions `0..new_len` remain intact and future forwards
    ///   overwrite `new_len..`.
    /// - **Sliding-window `KvCache` (`sliding_window: Some(w)`)**: O(1), zero GPU work — melatonin
    ///   currently stores linear `[B, n_kv_heads, max_seq, head_dim]` buffers and applies the
    ///   window mask in `ATTN_SCORES_SOFTMAX_WGSL`, so all prefix positions `0..new_len` remain
    ///   intact.
    /// - **`SharedKv`**: O(1), zero GPU work — shares the source layer's linear `KvCache`.
    /// - **`Recurrent` (Gated DeltaNet: Qwen3.5, Qwen3.5-MoE, Olmo Hybrid, Olmicro)**: `new_len == 0`
    ///   succeeds (equivalent to `reset`) and `new_len == self.pos` is a no-op; any
    ///   `0 < new_len < self.pos` returns `MelatoninError::Unsupported` because fast-weight
    ///   recurrent state and causal conv tails are updated in place and cannot be rewound.
    ///
    /// When `new_len < self.pos`, `step` is wound back by `old_pos - new_len` (saturating at `0`)
    /// and `StateBank` is reset via `reset_declared(ctx)` (zeroing declared slots in place and
    /// dropping ad-hoc slots) so stateful hooks do not reuse state from the discarded suffix.
    /// Call `write_state` afterward if the host snapshotted custom state at `new_len`.
    pub fn truncate(&mut self, ctx: &GpuContext, new_len: usize) -> Result<()> {
        if new_len > self.pos {
            return Err(MelatoninError::ShapeMismatch(format!(
                "cannot truncate session to {new_len}: current pos is {}",
                self.pos
            )));
        }
        if new_len == self.pos {
            return Ok(());
        }
        if new_len == 0 {
            self.reset(ctx);
            return Ok(());
        }
        let has_recurrent = self
            .layers
            .iter()
            .any(|layer| matches!(layer, LayerCache::Recurrent(_)));
        if has_recurrent {
            return Err(MelatoninError::Unsupported(format!(
                "cannot truncate session to non-zero length {new_len} (from pos={}): model contains recurrent Gated DeltaNet layers whose fast-weight state and causal conv tail cannot be rewound; call reset() and re-prefill instead",
                self.pos
            )));
        }
        let delta = self.pos - new_len;
        self.pos = new_len;
        self.step = self.step.saturating_sub(delta);
        self.state_bank.reset_declared(ctx);
        Ok(())
    }

    /// Explicitly drop all `StateBank` slots (including declared/persistent ones).
    pub fn clear_state(&mut self) {
        self.state_bank.clear();
    }

    /// Declare a persistent zeroed `StateBank` slot that survives `Session::reset` (zeroed in place).
    pub fn declare_state(
        &mut self,
        ctx: &GpuContext,
        name: impl Into<String>,
        len: usize,
    ) -> Result<()> {
        self.state_bank.declare_zeros(ctx, name, len)
    }

    /// Ensure all declared `(name, len)` state slots exist on GPU and are marked persistent.
    pub fn ensure_state_slots(
        &mut self,
        ctx: &GpuContext,
        declared: &BTreeMap<String, usize>,
    ) -> Result<()> {
        self.state_bank.ensure_declared(ctx, declared)
    }

    /// Overwrite an existing `StateBank` slot in place without reallocating its GPU buffer.
    pub fn write_state(&self, ctx: &GpuContext, name: &str, data: &[f32]) -> Result<()> {
        self.state_bank.write_f32(ctx, name, data)
    }

    /// Zero an existing `StateBank` slot in place without reallocating its GPU buffer.
    pub fn zero_state(&self, ctx: &GpuContext, name: &str) -> Result<()> {
        self.state_bank.zero_slot(ctx, name)
    }

    /// Zero all existing `StateBank` slots in place without reallocating their GPU buffers.
    pub fn zero_all_state(&self, ctx: &GpuContext) {
        self.state_bank.zero_all(ctx);
    }

    pub fn kv_layer(&self, layer_idx: usize) -> Option<&KvCache> {
        match self.layers.get(layer_idx)? {
            LayerCache::Kv(kv) => Some(kv),
            LayerCache::SharedKv { source_layer } => self.kv_layer(*source_layer),
            _ => None,
        }
    }

    pub fn recurrent_layer(&self, layer_idx: usize) -> Option<&DeltaNetCache> {
        match self.layers.get(layer_idx)? {
            LayerCache::Recurrent(rc) => Some(rc),
            _ => None,
        }
    }

    /// Total GPU storage bytes allocated by this session's KV / DeltaNet caches and state bank.
    pub fn cache_bytes(&self) -> u64 {
        let mut total = 0u64;
        for layer in &self.layers {
            match layer {
                LayerCache::Kv(kv) => {
                    total += kv.k.byte_size() + kv.v.byte_size();
                }
                LayerCache::Recurrent(rc) => {
                    total += rc.state.byte_size() + rc.conv_tail.byte_size();
                }
                LayerCache::SharedKv { .. } | LayerCache::Empty => {}
            }
        }
        for t in self.state_bank.slots.values() {
            total += t.byte_size();
        }
        total
    }

    /// Extract every owned GPU tensor in this session so a caller can keep them alive through
    /// `queue.submit()` and destroy them afterwards.
    pub fn into_tensors(self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for layer in self.layers {
            match layer {
                LayerCache::Kv(kv) => {
                    out.push(kv.k);
                    out.push(kv.v);
                }
                LayerCache::Recurrent(rc) => {
                    out.push(rc.state);
                    out.push(rc.conv_tail);
                }
                LayerCache::SharedKv { .. } | LayerCache::Empty => {}
            }
        }
        for (_, t) in self.state_bank.slots {
            out.push(t);
        }
        out
    }

    /// Explicitly destroy all GPU buffers owned by this session. Call only between forwards
    /// (never while an unsubmitted command encoder references the session).
    pub fn destroy_buffers(&mut self) {
        self.fast_decode = None;
        for layer in self.layers.drain(..) {
            match layer {
                LayerCache::Kv(kv) => {
                    kv.k.destroy_transient();
                    kv.v.destroy_transient();
                }
                LayerCache::Recurrent(rc) => {
                    rc.state.destroy_transient();
                    rc.conv_tail.destroy_transient();
                }
                LayerCache::SharedKv { .. } | LayerCache::Empty => {}
            }
        }
        for (_, t) in self.state_bank.slots.drain() {
            t.destroy_transient();
        }
        self.state_bank.persistent.clear();
    }
}
