use std::collections::HashMap;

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
#[derive(Default)]
pub struct StateBank {
    slots: HashMap<String, Tensor>,
}

impl StateBank {
    pub fn new() -> Self {
        Self {
            slots: HashMap::new(),
        }
    }

    pub fn create_zeros(&mut self, ctx: &GpuContext, name: impl Into<String>, len: usize) {
        let name = name.into();
        let data = vec![0.0f32; len.max(1)];
        let tensor = Tensor::from_f32_slice(ctx, &format!("state:{name}"), vec![len.max(1)], &data)
            .expect("valid 1d tensor");
        self.slots.insert(name, tensor);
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
        let tensor = self.slots.get(name).ok_or_else(|| {
            MelatoninError::InvalidHook(format!("state slot '{name}' not found"))
        })?;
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
        let tensor = self.slots.get(name).ok_or_else(|| {
            MelatoninError::InvalidHook(format!("state slot '{name}' not found"))
        })?;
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

    pub fn clear(&mut self) {
        self.slots.clear();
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
        }
    }

    pub fn reset(&mut self, ctx: &GpuContext) {
        self.pos = 0;
        self.step = 0;
        for layer in &self.layers {
            if let LayerCache::Recurrent(rc) = layer {
                rc.zero(ctx);
            }
        }
        self.state_bank.clear();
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
}
