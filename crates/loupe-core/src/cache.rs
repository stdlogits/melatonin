use std::collections::HashMap;

use crate::device::GpuContext;
use crate::error::Result;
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

/// Per-layer recurrent cache for Gated DeltaNet layers (Phase B).
pub struct DeltaNetCache {
    /// Fast-weight memory `[batch, n_v_heads, d_k, d_v]`, `f32`.
    pub state: Tensor,
    /// Trailing causal conv1d inputs `[batch, conv_dim, kernel_size - 1]`, `f32`.
    pub conv_tail: Tensor,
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

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.slots.get(name)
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

    pub fn reset(&mut self) {
        self.pos = 0;
        self.step = 0;
    }

    pub fn kv_layer(&self, layer_idx: usize) -> Option<&KvCache> {
        match self.layers.get(layer_idx)? {
            LayerCache::Kv(kv) => Some(kv),
            LayerCache::SharedKv { source_layer } => self.kv_layer(*source_layer),
            _ => None,
        }
    }
}
