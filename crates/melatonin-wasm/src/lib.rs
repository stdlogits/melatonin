use std::collections::HashMap;
use std::sync::Arc;

use js_sys::{Array, Float32Array, Object, Reflect, Uint32Array, Uint8Array};
use melatonin_core::{
    decode_raw_f16_packed, decode_raw_f32, GpuContext, HookProgram, InMemorySafetensors,
    LoadedModel, Matrix, PatchSource, PhaseFilter, PositionSpec, PreloadedWeightSource,
    PreparedHookProgram, SaeWeights, SampleParams, Session, Tensor, WeightDtype, WriteOp,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

fn parse_weight_dtype(s: Option<&str>) -> Result<WeightDtype, JsValue> {
    match s.unwrap_or("f16") {
        "f16" | "F16" => Ok(WeightDtype::F16),
        "f32" | "F32" => Ok(WeightDtype::F32),
        other => Err(js_err(format!("unsupported weight_dtype '{other}' (expected 'f16' or 'f32')"))),
    }
}

/// Shared WebGPU device & adapter context for browser `melatonin`.
#[wasm_bindgen]
pub struct WasmGpuContext {
    inner: Arc<GpuContext>,
}

#[wasm_bindgen]
impl WasmGpuContext {
    /// Request a WebGPU adapter and device (`navigator.gpu`).
    pub async fn init() -> Result<WasmGpuContext, JsValue> {
        let inner = GpuContext::new_async().await.map_err(js_err)?;
        Ok(Self { inner })
    }

    pub fn adapter_name(&self) -> String {
        self.inner.adapter_name.clone()
    }

    pub fn max_storage_buffer_binding_size(&self) -> f64 {
        self.inner.limits.max_storage_buffer_binding_size as f64
    }

    pub fn max_buffer_size(&self) -> f64 {
        self.inner.limits.max_buffer_size as f64
    }
}

/// Incremental streaming weight builder: uploads tensors one-by-one straight to WebGPU buffers
/// so large checkpoints never hold full safetensors shards in wasm32 linear memory.
#[wasm_bindgen]
pub struct WasmWeightBuilder {
    ctx: Arc<GpuContext>,
    source: Option<PreloadedWeightSource>,
    weight_dtype: WeightDtype,
    is_gpt2: bool,
}

#[wasm_bindgen]
impl WasmWeightBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        ctx: &WasmGpuContext,
        config_json: String,
        weight_dtype: Option<String>,
    ) -> Result<WasmWeightBuilder, JsValue> {
        let dtype = parse_weight_dtype(weight_dtype.as_deref())?;
        let is_gpt2 = serde_json::from_str::<serde_json::Value>(&config_json)
            .ok()
            .and_then(|v| v.get("model_type").and_then(|m| m.as_str()).map(|s| s == "gpt2"))
            .unwrap_or(false);
        let source = PreloadedWeightSource::new(config_json, dtype);
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            source: Some(source),
            weight_dtype: dtype,
            is_gpt2,
        })
    }

    /// Decode and upload one safetensors tensor straight into GPU memory (2D matrices -> `Matrix`,
    /// 1D non-scalar vectors -> `Tensor`, scalars & >=3D tensors -> compact CPU f32).
    pub fn add_tensor_bytes(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        raw: &[u8],
    ) -> Result<(), JsValue> {
        let source = self
            .source
            .as_mut()
            .ok_or_else(|| js_err("WasmWeightBuilder already consumed"))?;

        let is_gpt2_conv1d = self.is_gpt2
            && shape.len() == 2
            && (name.ends_with(".c_attn.weight")
                || name.ends_with(".c_proj.weight")
                || name.ends_with(".c_fc.weight"));

        if shape.len() == 2 && !is_gpt2_conv1d {
            let (rows, cols) = (shape[0], shape[1]);
            let mat = match self.weight_dtype {
                WeightDtype::F16 => {
                    let packed =
                        decode_raw_f16_packed(name, dtype, rows, cols, raw).map_err(js_err)?;
                    Matrix::from_f16_packed(&self.ctx, name, rows, cols, &packed)
                        .map_err(js_err)?
                }
                WeightDtype::F32 => {
                    let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
                    Matrix::from_f32(&self.ctx, name, rows, cols, &data).map_err(js_err)?
                }
            };
            source.insert_matrix(name.to_owned(), mat);
        } else if is_gpt2_conv1d {
            let (in_f, out_f) = (shape[0], shape[1]);
            let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
            let mut transposed = vec![0.0f32; out_f * in_f];
            for r in 0..in_f {
                for c in 0..out_f {
                    transposed[c * in_f + r] = data[r * out_f + c];
                }
            }
            let mat = match self.weight_dtype {
                WeightDtype::F16 => {
                    Matrix::from_f32_as_f16(&self.ctx, name, out_f, in_f, &transposed)
                        .map_err(js_err)?
                }
                WeightDtype::F32 => {
                    Matrix::from_f32(&self.ctx, name, out_f, in_f, &transposed).map_err(js_err)?
                }
            };
            source.insert_matrix(name.to_owned(), mat);
        } else if shape.len() == 1 && shape[0] > 1 {
            let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
            let tensor =
                Tensor::from_f32_slice(&self.ctx, name, shape.to_vec(), &data).map_err(js_err)?;
            source.insert_tensor(name.to_owned(), tensor);
        } else {
            let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
            source.insert_f32(name.to_owned(), shape.to_vec(), data);
        }

        Ok(())
    }

    /// Finalize the model graph from all uploaded weights.
    pub fn build(&mut self) -> Result<WasmModel, JsValue> {
        let source = self
            .source
            .take()
            .ok_or_else(|| js_err("WasmWeightBuilder already consumed"))?;
        let model = LoadedModel::load(Arc::clone(&self.ctx), &source).map_err(js_err)?;
        Ok(WasmModel {
            ctx: Arc::clone(&self.ctx),
            model,
            weight_dtype: self.weight_dtype,
        })
    }
}

/// Persistent KV / recurrent cache, GPU activation cache, and `StateBank` across prefill & decode.
#[wasm_bindgen]
pub struct WasmSession {
    inner: Session,
    ctx: Arc<GpuContext>,
    gpu_cache: HashMap<String, Tensor>,
}

#[wasm_bindgen]
impl WasmSession {
    pub fn pos(&self) -> usize {
        self.inner.pos
    }

    pub fn step(&self) -> usize {
        self.inner.step
    }

    pub fn reset(&mut self) {
        self.inner.reset(&self.ctx);
        self.gpu_cache.clear();
    }

    pub fn set_state(&mut self, slot: &str, data: &[f32]) -> Result<(), JsValue> {
        self.inner
            .state_bank
            .set_f32(&self.ctx, slot, data)
            .map_err(js_err)
    }

    pub async fn get_state(&self, slot: &str) -> Result<Float32Array, JsValue> {
        let tensor = self
            .inner
            .state_bank
            .get(slot)
            .ok_or_else(|| js_err(format!("state slot '{slot}' not found")))?;
        let data = tensor.to_vec_f32_async(&self.ctx).await.map_err(js_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum JsPosSpec {
    All,
    Last,
    Range { start: usize, end: usize },
    Indices { indices: Vec<u32> },
    Absolute { indices: Vec<u32> },
    FromAbs { start: usize },
}

impl From<JsPosSpec> for PositionSpec {
    fn from(p: JsPosSpec) -> Self {
        match p {
            JsPosSpec::All => PositionSpec::All,
            JsPosSpec::Last => PositionSpec::Last,
            JsPosSpec::Range { start, end } => PositionSpec::Range { start, end },
            JsPosSpec::Indices { indices } => PositionSpec::Indices(indices),
            JsPosSpec::Absolute { indices } => PositionSpec::Absolute(indices),
            JsPosSpec::FromAbs { start } => PositionSpec::FromAbsolute(start),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum JsPhaseSpec {
    Any,
    Prefill,
    Decode,
    StepRange { start: usize, end: usize },
}

impl From<JsPhaseSpec> for PhaseFilter {
    fn from(p: JsPhaseSpec) -> Self {
        match p {
            JsPhaseSpec::Any => PhaseFilter::Any,
            JsPhaseSpec::Prefill => PhaseFilter::PrefillOnly,
            JsPhaseSpec::Decode => PhaseFilter::DecodeOnly,
            JsPhaseSpec::StepRange { start, end } => PhaseFilter::StepRange { start, end },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum JsHookEntry {
    Read {
        site: String,
        tag: Option<String>,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    ReadUnits {
        site: String,
        tag: Option<String>,
        indices: Vec<u32>,
        unit_width: u32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    Cache {
        site: String,
        slot: String,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    Add {
        site: String,
        buf_idx: usize,
        scale: f32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    ProjectOut {
        site: String,
        read_buf_idx: usize,
        write_buf_idx: usize,
        rank: usize,
        dim: usize,
        scale: f32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    SetUnits {
        site: String,
        indices: Vec<u32>,
        val_buf_idx: usize,
        unit_width: u32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    MeanAblateUnits {
        site: String,
        indices: Vec<u32>,
        unit_width: u32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    Patch {
        site: String,
        buf_idx: Option<usize>,
        shape: Option<Vec<usize>>,
        cache_slot: Option<String>,
        alpha: f32,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
    CustomWgsl {
        site: String,
        source: String,
        entry_point: String,
        params_buf_idx: Option<usize>,
        state_slot: Option<String>,
        workgroups: Option<[u32; 3]>,
        positions: JsPosSpec,
        phase: JsPhaseSpec,
    },
}

fn decode_hook_program(
    hooks_json: Option<String>,
    hook_buffers: Option<Array>,
    gpu_cache: Option<&HashMap<String, Tensor>>,
) -> Result<HookProgram, JsValue> {
    let mut prog = HookProgram::new();
    let Some(json_str) = hooks_json else {
        return Ok(prog);
    };
    let entries: Vec<JsHookEntry> = serde_json::from_str(&json_str).map_err(js_err)?;
    let mut bufs: Vec<Vec<f32>> = Vec::new();
    if let Some(arr) = hook_buffers {
        for i in 0..arr.length() {
            let v = arr.get(i);
            let f32arr = Float32Array::new(&v);
            bufs.push(f32arr.to_vec());
        }
    }
    let get_buf = |idx: usize| -> Result<Vec<f32>, JsValue> {
        bufs.get(idx)
            .cloned()
            .ok_or_else(|| js_err(format!("hook buffer index {idx} out of range")))
    };

    for entry in entries {
        match entry {
            JsHookEntry::Read {
                site,
                tag,
                positions,
                phase,
            } => {
                let tag_str = tag.unwrap_or_else(|| site.clone());
                prog.read_full_tagged(site, tag_str, positions.into(), phase.into());
            }
            JsHookEntry::ReadUnits {
                site,
                tag,
                indices,
                unit_width,
                positions,
                phase,
            } => {
                let tag_str = tag.unwrap_or_else(|| site.clone());
                prog.read_units(
                    site,
                    tag_str,
                    indices,
                    unit_width,
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::Cache {
                site,
                slot,
                positions,
                phase,
            } => {
                prog.cache_to_gpu(site, slot, positions.into(), phase.into());
            }
            JsHookEntry::Add {
                site,
                buf_idx,
                scale,
                positions,
                phase,
            } => {
                prog.write(
                    site,
                    WriteOp::Add {
                        vector: get_buf(buf_idx)?,
                        scale,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::ProjectOut {
                site,
                read_buf_idx,
                write_buf_idx,
                rank,
                dim,
                scale,
                positions,
                phase,
            } => {
                prog.write(
                    site,
                    WriteOp::ProjectOut {
                        read_rows: get_buf(read_buf_idx)?,
                        write_rows: get_buf(write_buf_idx)?,
                        rank,
                        dim,
                        scale,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::SetUnits {
                site,
                indices,
                val_buf_idx,
                unit_width,
                positions,
                phase,
            } => {
                prog.write(
                    site,
                    WriteOp::SetUnits {
                        indices,
                        values: get_buf(val_buf_idx)?,
                        unit_width,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::MeanAblateUnits {
                site,
                indices,
                unit_width,
                positions,
                phase,
            } => {
                prog.write(
                    site,
                    WriteOp::MeanAblateUnits {
                        indices,
                        unit_width,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::Patch {
                site,
                buf_idx,
                shape,
                cache_slot,
                alpha,
                positions,
                phase,
            } => {
                let source = if let Some(slot) = cache_slot {
                    let t = gpu_cache
                        .and_then(|c| c.get(&slot))
                        .ok_or_else(|| js_err(format!("GPU cache slot '{slot}' not found")))?
                        .clone();
                    PatchSource::GpuTensor(t)
                } else if let Some(idx) = buf_idx {
                    let values = get_buf(idx)?;
                    let sh = shape.unwrap_or_else(|| vec![values.len()]);
                    PatchSource::HostData { values, shape: sh }
                } else {
                    return Err(js_err("Patch hook requires either cache_slot or buf_idx"));
                };
                prog.write(
                    site,
                    WriteOp::Patch { source, alpha },
                    positions.into(),
                    phase.into(),
                );
            }
            JsHookEntry::CustomWgsl {
                site,
                source,
                entry_point,
                params_buf_idx,
                state_slot,
                workgroups,
                positions,
                phase,
            } => {
                let params = match params_buf_idx {
                    Some(idx) => get_buf(idx)?,
                    None => Vec::new(),
                };
                prog.write(
                    site,
                    WriteOp::CustomWgsl {
                        source,
                        entry_point,
                        params,
                        state_slot,
                        workgroups,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
        }
    }
    Ok(prog)
}

/// Pre-uploaded GPU hook program for zero-allocation reuse across decode steps.
#[wasm_bindgen]
pub struct WasmPreparedHookProgram {
    inner: PreparedHookProgram,
}

#[wasm_bindgen]
impl WasmPreparedHookProgram {
    pub fn num_preloaded_buffers(&self) -> usize {
        self.inner.num_preloaded_buffers()
    }
}

/// GPU-resident Sparse Autoencoder weights (ReLU or JumpReLU).
#[wasm_bindgen]
pub struct WasmSae {
    inner: SaeWeights,
}

#[wasm_bindgen]
impl WasmSae {
    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    pub fn n_features(&self) -> usize {
        self.inner.n_features()
    }
}

/// Loaded WebGPU interpretability model in the browser.
#[wasm_bindgen]
pub struct WasmModel {
    ctx: Arc<GpuContext>,
    model: LoadedModel,
    weight_dtype: WeightDtype,
}

#[wasm_bindgen]
impl WasmModel {
    /// Load directly from in-memory safetensors shard `Uint8Array`s (convenient for small models/tests).
    pub fn from_safetensors(
        ctx: &WasmGpuContext,
        config_json: String,
        shards: Array,
        weight_dtype: Option<String>,
    ) -> Result<WasmModel, JsValue> {
        let dtype = parse_weight_dtype(weight_dtype.as_deref())?;
        let mut shard_vecs = Vec::with_capacity(shards.length() as usize);
        for i in 0..shards.length() {
            let arr = Uint8Array::new(&shards.get(i));
            shard_vecs.push(arr.to_vec());
        }
        let source = InMemorySafetensors::new(config_json, shard_vecs)
            .map_err(js_err)?
            .with_weight_dtype(dtype);
        let model = LoadedModel::load(Arc::clone(&ctx.inner), &source).map_err(js_err)?;
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            model,
            weight_dtype: dtype,
        })
    }

    pub fn info(&self) -> Result<JsValue, JsValue> {
        let i = self.model.info();
        let val = serde_json::json!({
            "model_type": i.model_type,
            "num_layers": i.num_layers,
            "hidden_size": i.hidden_size,
            "vocab_size": i.vocab_size,
            "max_position_embeddings": i.max_position_embeddings,
            "weight_dtype": match self.weight_dtype {
                WeightDtype::F16 => "f16",
                WeightDtype::F32 => "f32",
            },
        });
        val.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }

    pub fn site_names(&self) -> Array {
        let arr = Array::new();
        for s in self.model.sites() {
            arr.push(&JsValue::from_str(&s.name));
        }
        arr
    }

    pub fn sites(&self) -> Result<JsValue, JsValue> {
        let list: Vec<_> = self
            .model
            .sites()
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "layer": s.layer,
                    "kind": format!("{:?}", s.kind),
                    "shape": s.feature_dims,
                    "unit_width": s.unit_width,
                    "description": s.description,
                })
            })
            .collect();
        list.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }

    pub fn new_session(&self, max_seq: usize) -> WasmSession {
        WasmSession {
            inner: self.model.new_session(1, max_seq),
            ctx: Arc::clone(&self.ctx),
            gpu_cache: HashMap::new(),
        }
    }

    fn encode_memory_stats(s: melatonin_core::MemoryStats) -> Result<JsValue, JsValue> {
        let val = serde_json::json!({
            "weight_bytes": s.weight_bytes as f64,
            "session_cache_bytes": s.session_cache_bytes as f64,
            "pool_allocated_bytes": s.pool_allocated_bytes as f64,
            "pool_in_use_bytes": s.pool_in_use_bytes as f64,
            "pool_peak_allocated_bytes": s.pool_peak_allocated_bytes as f64,
            "pool_peak_in_use_bytes": s.pool_peak_in_use_bytes as f64,
            "total_peak_gpu_bytes": s.total_peak_gpu_bytes as f64,
        });
        val.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }

    pub fn memory_stats(&self) -> Result<JsValue, JsValue> {
        Self::encode_memory_stats(self.model.memory_stats(None))
    }

    pub fn memory_stats_with_session(&self, session: &WasmSession) -> Result<JsValue, JsValue> {
        Self::encode_memory_stats(self.model.memory_stats(Some(&session.inner)))
    }

    pub fn reset_pool_peak(&self) {
        self.model.reset_pool_peak();
    }

    async fn build_forward_js(&self, out: melatonin_core::ForwardOutput) -> Result<JsValue, JsValue> {
        let logits_vec = out.logits.to_vec_f32_async(&self.ctx).await.map_err(js_err)?;
        let result = Object::new();
        let logits_arr = Float32Array::from(logits_vec.as_slice());
        let logits_shape = Array::new();
        for &d in out.logits.shape() {
            logits_shape.push(&JsValue::from_f64(d as f64));
        }
        Reflect::set(&result, &JsValue::from_str("logits"), &logits_arr)?;
        Reflect::set(&result, &JsValue::from_str("logitsShape"), &logits_shape)?;

        let reads_obj = Object::new();
        for (name, r) in out.reads {
            let entry = Object::new();
            let arr = Float32Array::from(r.data.as_slice());
            let shape = Array::new();
            for &d in &r.shape {
                shape.push(&JsValue::from_f64(d as f64));
            }
            Reflect::set(&entry, &JsValue::from_str("data"), &arr)?;
            Reflect::set(&entry, &JsValue::from_str("shape"), &shape)?;
            Reflect::set(&reads_obj, &JsValue::from_str(&name), &entry)?;
        }
        Reflect::set(&result, &JsValue::from_str("reads"), &reads_obj)?;

        Ok(result.into())
    }

    /// Run a stateless forward pass asynchronously on WebGPU.
    pub async fn forward(
        &self,
        tokens: &[u32],
        batch_size: usize,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let out = self
            .model
            .forward_async(tokens, batch_size, None, &prog)
            .await
            .map_err(js_err)?;
        self.build_forward_js(out).await
    }

    /// Run a stateful forward pass using a persistent KV/recurrent `WasmSession`.
    pub async fn forward_with_session(
        &self,
        tokens: &[u32],
        batch_size: usize,
        session: &mut WasmSession,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, Some(&session.gpu_cache))?;
        let out = self
            .model
            .forward_async(tokens, batch_size, Some(&mut session.inner), &prog)
            .await
            .map_err(js_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_forward_js(out).await
    }

    /// Prefill `prompt` and decode `max_new_tokens` greedily on WebGPU.
    pub async fn generate_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<Uint32Array, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let generated = self
            .model
            .generate_greedy_async(prompt, max_new_tokens, &prog)
            .await
            .map_err(js_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }

    // -------------------------------------------------------------------------
    // Phase C2: Prepared hook programs & generic interpretability ops
    // -------------------------------------------------------------------------

    pub fn prepare_hooks(
        &self,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<WasmPreparedHookProgram, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let inner = self.model.prepare_hooks(&prog).map_err(js_err)?;
        Ok(WasmPreparedHookProgram { inner })
    }

    pub async fn forward_prepared(
        &self,
        tokens: &[u32],
        batch_size: usize,
        prepared: &WasmPreparedHookProgram,
    ) -> Result<JsValue, JsValue> {
        let (out, _uploads) = self
            .model
            .forward_prepared_async(tokens, batch_size, None, &prepared.inner)
            .await
            .map_err(js_err)?;
        self.build_forward_js(out).await
    }

    pub async fn forward_prepared_with_session(
        &self,
        tokens: &[u32],
        batch_size: usize,
        session: &mut WasmSession,
        prepared: &WasmPreparedHookProgram,
    ) -> Result<JsValue, JsValue> {
        let (out, _uploads) = self
            .model
            .forward_prepared_async(tokens, batch_size, Some(&mut session.inner), &prepared.inner)
            .await
            .map_err(js_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_forward_js(out).await
    }

    pub async fn lens_read(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: Option<Float32Array>,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<JsValue, JsValue> {
        let mat_vec = lens_matrix.map(|m| m.to_vec());
        let res = self
            .model
            .lens_read_async(vectors, n_rows, mat_vec.as_deref(), top_k, probe_token_ids)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("nRows"), &JsValue::from_f64(res.n_rows as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topK"), &JsValue::from_f64(res.top_k as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topIds"), &Uint32Array::from(res.top_ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("topProbs"), &Float32Array::from(res.top_probs.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("probeProbs"), &Float32Array::from(res.probe_probs.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("logsumexp"), &Float32Array::from(res.logsumexp.as_slice()))?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint(
        &self,
        vectors: &[f32],
        n_rows: usize,
        mean_e: &[f32],
        k_matrix: Option<Float32Array>,
        neutral_mean: Option<Float32Array>,
        cov_e: Option<Float32Array>,
        var_u: Option<Float32Array>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<JsValue, JsValue> {
        let km = k_matrix.map(|a| a.to_vec());
        let nm = neutral_mean.map(|a| a.to_vec());
        let ce = cov_e.map(|a| a.to_vec());
        let vu = var_u.map(|a| a.to_vec());
        let res = self
            .model
            .s_lens_footprint_async(
                vectors,
                n_rows,
                km.as_deref(),
                nm.as_deref(),
                mean_e,
                ce.as_deref(),
                vu.as_deref(),
                mask_ids,
                top_k,
                probe_token_ids,
            )
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("nRows"), &JsValue::from_f64(res.n_rows as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topK"), &JsValue::from_f64(res.top_k as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topIds"), &Uint32Array::from(res.top_ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("topScores"), &Float32Array::from(res.top_scores.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("probeScores"), &Float32Array::from(res.probe_scores.as_slice()))?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_sae(
        &self,
        d_model: usize,
        n_features: usize,
        w_enc: &[f32],
        b_enc: &[f32],
        w_dec: &[f32],
        b_dec: Option<Float32Array>,
        threshold: Option<Float32Array>,
        max_act: Option<Float32Array>,
        subtract_b_dec: bool,
    ) -> Result<WasmSae, JsValue> {
        let bd = b_dec.map(|a| a.to_vec());
        let th = threshold.map(|a| a.to_vec());
        let ma = max_act.map(|a| a.to_vec());
        let inner = SaeWeights::from_f32(
            &self.ctx,
            d_model,
            n_features,
            w_enc,
            b_enc,
            w_dec,
            bd.as_deref(),
            th.as_deref(),
            ma.as_deref(),
            subtract_b_dec,
        )
        .map_err(js_err)?;
        Ok(WasmSae { inner })
    }

    pub async fn sae_encode(
        &self,
        sae: &WasmSae,
        x: &[f32],
        n_rows: usize,
    ) -> Result<Float32Array, JsValue> {
        let acts = self
            .model
            .sae_encode_async(&sae.inner, x, n_rows)
            .await
            .map_err(js_err)?;
        Ok(Float32Array::from(acts.as_slice()))
    }

    pub async fn sae_encode_topk(
        &self,
        sae: &WasmSae,
        x: &[f32],
        n_rows: usize,
        top_k: usize,
    ) -> Result<JsValue, JsValue> {
        let res = self
            .model
            .sae_encode_topk_async(&sae.inner, x, n_rows, top_k)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("nRows"), &JsValue::from_f64(res.n_rows as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topK"), &JsValue::from_f64(res.top_k as f64))?;
        Reflect::set(&obj, &JsValue::from_str("ids"), &Uint32Array::from(res.ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("acts"), &Float32Array::from(res.acts.as_slice()))?;
        Ok(obj.into())
    }

    pub async fn sae_decode(
        &self,
        sae: &WasmSae,
        acts: &[f32],
        n_rows: usize,
    ) -> Result<Float32Array, JsValue> {
        let recon = self
            .model
            .sae_decode_async(&sae.inner, acts, n_rows)
            .await
            .map_err(js_err)?;
        Ok(Float32Array::from(recon.as_slice()))
    }

    pub async fn top_units(
        &self,
        acts: &[f32],
        n_rows: usize,
        scale_pos: &[f32],
        scale_neg: Option<Float32Array>,
        top_k: usize,
    ) -> Result<JsValue, JsValue> {
        let sn = scale_neg.map(|a| a.to_vec());
        let res = self
            .model
            .top_units_async(acts, n_rows, scale_pos, sn.as_deref(), top_k)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("nRows"), &JsValue::from_f64(res.n_rows as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topK"), &JsValue::from_f64(res.top_k as f64))?;
        Reflect::set(&obj, &JsValue::from_str("posIds"), &Uint32Array::from(res.pos_ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("posScores"), &Float32Array::from(res.pos_scores.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("posRaw"), &Float32Array::from(res.pos_raw.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("negIds"), &Uint32Array::from(res.neg_ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("negScores"), &Float32Array::from(res.neg_scores.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("negRaw"), &Float32Array::from(res.neg_raw.as_slice()))?;
        Ok(obj.into())
    }

    pub async fn read_attn_rows(
        &self,
        tokens: &[u32],
        batch_size: usize,
        layer: usize,
        heads: &[u32],
        positions: &[u32],
    ) -> Result<JsValue, JsValue> {
        let (shape, data) = self
            .model
            .read_attn_rows_async(tokens, batch_size, None, layer, heads, positions)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        let sh = Array::new();
        for d in shape {
            sh.push(&JsValue::from_f64(d as f64));
        }
        Reflect::set(&obj, &JsValue::from_str("shape"), &sh)?;
        Reflect::set(&obj, &JsValue::from_str("data"), &Float32Array::from(data.as_slice()))?;
        Ok(obj.into())
    }

    pub async fn embed_rows(&self, token_ids: &[u32]) -> Result<Float32Array, JsValue> {
        let data = self.model.embed_rows_async(token_ids).await.map_err(js_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    pub async fn unembed_rows(&self, token_ids: &[u32]) -> Result<Float32Array, JsValue> {
        let data = self.model.unembed_rows_async(token_ids).await.map_err(js_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    pub async fn neuron_weights(
        &self,
        layer: usize,
        neuron_ids: &[u32],
    ) -> Result<JsValue, JsValue> {
        let w = self
            .model
            .neuron_weights_async(layer, neuron_ids)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("dModel"), &JsValue::from_f64(w.d_model as f64))?;
        match w.gate {
            Some(g) => Reflect::set(&obj, &JsValue::from_str("gate"), &Float32Array::from(g.as_slice()))?,
            None => Reflect::set(&obj, &JsValue::from_str("gate"), &JsValue::NULL)?,
        };
        Reflect::set(&obj, &JsValue::from_str("up"), &Float32Array::from(w.up.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("down"), &Float32Array::from(w.down.as_slice()))?;
        Ok(obj.into())
    }

    pub async fn head_weights(
        &self,
        layer: usize,
        head_ids: &[u32],
    ) -> Result<JsValue, JsValue> {
        let w = self
            .model
            .head_weights_async(layer, head_ids)
            .await
            .map_err(js_err)?;
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("headDim"), &JsValue::from_f64(w.head_dim as f64))?;
        Reflect::set(&obj, &JsValue::from_str("dModel"), &JsValue::from_f64(w.d_model as f64))?;
        Reflect::set(&obj, &JsValue::from_str("q"), &Float32Array::from(w.q.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("k"), &Float32Array::from(w.k.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("v"), &Float32Array::from(w.v.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("o"), &Float32Array::from(w.o.as_slice()))?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_sample_js(
        &self,
        sample: melatonin_core::SampleResult,
        out: melatonin_core::ForwardOutput,
    ) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(&obj, &JsValue::from_str("tokenId"), &JsValue::from_f64(sample.token_id as f64))?;
        Reflect::set(&obj, &JsValue::from_str("logprob"), &JsValue::from_f64(sample.logprob as f64))?;
        Reflect::set(&obj, &JsValue::from_str("entropy"), &JsValue::from_f64(sample.entropy as f64))?;
        Reflect::set(&obj, &JsValue::from_str("topIds"), &Uint32Array::from(sample.top_ids.as_slice()))?;
        Reflect::set(&obj, &JsValue::from_str("topProbs"), &Float32Array::from(sample.top_probs.as_slice()))?;
        let reads_obj = Object::new();
        for (name, r) in out.reads {
            let entry = Object::new();
            let shape = Array::new();
            for &d in &r.shape {
                shape.push(&JsValue::from_f64(d as f64));
            }
            Reflect::set(&entry, &JsValue::from_str("data"), &Float32Array::from(r.data.as_slice()))?;
            Reflect::set(&entry, &JsValue::from_str("shape"), &shape)?;
            Reflect::set(&reads_obj, &JsValue::from_str(&name), &entry)?;
        }
        Reflect::set(&obj, &JsValue::from_str("reads"), &reads_obj)?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sample_next(
        &self,
        tokens: &[u32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        return_top_k: usize,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            return_top_k,
        };
        let (sample, out) = self
            .model
            .sample_next_async(tokens, None, &prog, None, params)
            .await
            .map_err(js_err)?;
        self.build_sample_js(sample, out).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sample_next_with_session(
        &self,
        tokens: &[u32],
        session: &mut WasmSession,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        return_top_k: usize,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, Some(&session.gpu_cache))?;
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            return_top_k,
        };
        let (sample, out) = self
            .model
            .sample_next_async(tokens, Some(&mut session.inner), &prog, None, params)
            .await
            .map_err(js_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_sample_js(sample, out).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sample_next_prepared_with_session(
        &self,
        tokens: &[u32],
        session: &mut WasmSession,
        prepared: &WasmPreparedHookProgram,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        return_top_k: usize,
    ) -> Result<JsValue, JsValue> {
        let empty = HookProgram::new();
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            return_top_k,
        };
        let (sample, out) = self
            .model
            .sample_next_async(
                tokens,
                Some(&mut session.inner),
                &empty,
                Some(&prepared.inner),
                params,
            )
            .await
            .map_err(js_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_sample_js(sample, out).await
    }
}
