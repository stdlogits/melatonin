use std::collections::HashMap;
use std::sync::Arc;

use js_sys::{Array, Float32Array, Object, Reflect, Uint8Array, Uint32Array};
use melatonin_core::{
    CpuModel, CpuPreloadedWeightSource, CpuSession, CustomWgslCall, CustomWorkgroups,
    FastGenerateOptions, GpuContext, HOOK_PROGRAM_WIRE_VERSION, HookProgram, InMemorySafetensors,
    LensMatrix, LoadedModel, LogitPenalties, LogitsMode, Matrix, MelatoninError, MlcModelMeta, Ops,
    Phase, PositionSpec, PreloadedWeightSource, PreparedHookProgram, ReadRowForm, SaeWeights,
    SampleParams, Session, Tensor, TopKLogitsOptions, TopKLogitsResult, WeightDtype,
    WirePositionSpec, WireWorkgroups, decode_hook_program_wire, decode_mlc_f32_bytes,
    decode_mlc_q4_pair_cpu, decode_raw_f16_packed, decode_raw_f32, normalize_mlc_config,
    upload_mlc_q4_pair,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

/// Current supported `HookProgram` wire format version.
#[wasm_bindgen]
pub fn hook_program_wire_version() -> u32 {
    HOOK_PROGRAM_WIRE_VERSION
}

mod lens_bundle;
pub use lens_bundle::{WasmLensBundle, WasmVocabGram};

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

fn core_err(e: MelatoninError) -> JsValue {
    match &e {
        MelatoninError::DeviceLost { reason, .. } => {
            let err = js_sys::Error::new(&e.to_string());
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("name"),
                &JsValue::from_str("MelatoninGpuError"),
            );
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("code"),
                &JsValue::from_str("DEVICE_LOST"),
            );
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("reason"),
                &JsValue::from_str(reason),
            );
            err.into()
        }
        MelatoninError::OutOfMemory(_) => {
            let err = js_sys::Error::new(&e.to_string());
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("name"),
                &JsValue::from_str("MelatoninGpuError"),
            );
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("code"),
                &JsValue::from_str("OUT_OF_MEMORY"),
            );
            err.into()
        }
        MelatoninError::GpuInit(_) | MelatoninError::BufferMap(_) => {
            let err = js_sys::Error::new(&e.to_string());
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("name"),
                &JsValue::from_str("MelatoninGpuError"),
            );
            let _ = Reflect::set(
                &err,
                &JsValue::from_str("code"),
                &JsValue::from_str("GPU_ERROR"),
            );
            err.into()
        }
        _ => JsValue::from_str(&e.to_string()),
    }
}

fn build_top_k_options(
    bias_ids: Option<Uint32Array>,
    bias_vals: Option<Float32Array>,
    presence: f32,
    frequency: f32,
    pen_ids: Option<Uint32Array>,
    pen_counts: Option<Uint32Array>,
) -> Result<TopKLogitsOptions, JsValue> {
    let bias = match (bias_ids, bias_vals) {
        (Some(ids), Some(vals)) => {
            let iv = ids.to_vec();
            let vv = vals.to_vec();
            if iv.len() != vv.len() {
                return Err(js_err(format!(
                    "topK bias ids len ({}) != values len ({})",
                    iv.len(),
                    vv.len()
                )));
            }
            iv.into_iter().zip(vv).collect()
        }
        (None, None) => Vec::new(),
        _ => {
            return Err(js_err(
                "topK bias requires both ids and values when provided",
            ));
        }
    };
    let penalties = match (pen_ids, pen_counts) {
        (Some(ids), Some(counts)) => {
            let iv = ids.to_vec();
            let cv = counts.to_vec();
            if iv.len() != cv.len() {
                return Err(js_err(format!(
                    "topK penalty ids len ({}) != counts len ({})",
                    iv.len(),
                    cv.len()
                )));
            }
            Some(LogitPenalties {
                presence,
                frequency,
                counts: iv.into_iter().zip(cv).collect(),
            })
        }
        (None, None) => None,
        _ => {
            return Err(js_err(
                "topK penalties requires both ids and counts when provided",
            ));
        }
    };
    Ok(TopKLogitsOptions { bias, penalties })
}

fn top_k_result_to_js(res: TopKLogitsResult) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    Reflect::set(
        &obj,
        &JsValue::from_str("ids"),
        &Uint32Array::from(res.ids.as_slice()),
    )?;
    Reflect::set(
        &obj,
        &JsValue::from_str("logits"),
        &Float32Array::from(res.logits.as_slice()),
    )?;
    Ok(obj.into())
}

fn parse_weight_dtype(s: Option<&str>) -> Result<WeightDtype, JsValue> {
    match s.unwrap_or("f16") {
        "f16" | "F16" => Ok(WeightDtype::F16),
        "f32" | "F32" => Ok(WeightDtype::F32),
        "q4" | "q4f32" | "q4f32_1" | "Q4F32" => Ok(WeightDtype::Q4F32),
        other => Err(js_err(format!(
            "unsupported weight_dtype '{other}' (expected 'f16', 'f32', or 'q4f32')"
        ))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireLogitsPositions {
    positions: Vec<u32>,
}

fn parse_logits_mode(s: Option<String>) -> Result<LogitsMode, JsValue> {
    let Some(raw) = s else {
        return Ok(LogitsMode::All);
    };
    match raw.as_str() {
        "all" => Ok(LogitsMode::All),
        "last" => Ok(LogitsMode::Last),
        "none" => Ok(LogitsMode::None),
        _ => {
            let parsed: WireLogitsPositions = serde_json::from_str(&raw).map_err(|e| {
                js_err(format!(
                    "invalid logits mode '{raw}' (expected 'all', 'last', 'none', or {{\"positions\":[...]}}): {e}"
                ))
            })?;
            Ok(LogitsMode::Positions(parsed.positions))
        }
    }
}

/// Shared WebGPU device & adapter context for browser `melatonin`.
#[wasm_bindgen]
pub struct WasmGpuContext {
    inner: Arc<GpuContext>,
    ops: Arc<Ops>,
}

#[wasm_bindgen]
impl WasmGpuContext {
    /// Request a WebGPU adapter and device (`navigator.gpu`).
    pub async fn init() -> Result<WasmGpuContext, JsValue> {
        let inner = GpuContext::new_async().await.map_err(core_err)?;
        let ops = Ops::new(Arc::clone(&inner));
        Ok(Self { inner, ops })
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

    pub fn has_subgroups(&self) -> bool {
        self.inner.has_subgroups
    }

    pub fn has_shader_f16(&self) -> bool {
        self.inner.has_shader_f16
    }

    pub fn runtime_subgroup_size(&self) -> u32 {
        self.inner.runtime_subgroup_size
    }

    pub fn is_device_lost(&self) -> bool {
        self.inner.is_device_lost()
    }

    pub fn device_lost_info(&self) -> Result<JsValue, JsValue> {
        match self.inner.device_lost_info() {
            None => Ok(JsValue::NULL),
            Some(info) => {
                let obj = Object::new();
                Reflect::set(
                    &obj,
                    &JsValue::from_str("reason"),
                    &JsValue::from_str(&info.reason),
                )?;
                Reflect::set(
                    &obj,
                    &JsValue::from_str("message"),
                    &JsValue::from_str(&info.message),
                )?;
                Ok(obj.into())
            }
        }
    }

    pub fn last_oom_error(&self) -> Option<String> {
        self.inner.last_oom_error()
    }

    /// The pending out-of-memory message, cleared so it is reported once.
    pub fn take_last_oom_error(&self) -> Option<String> {
        self.inner.take_last_oom_error()
    }

    /// Resolves with `{ reason, message }` when the underlying WebGPU device is lost.
    pub async fn wait_device_lost(&self) -> Result<JsValue, JsValue> {
        let info = self.inner.wait_device_lost_async().await;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("reason"),
            &JsValue::from_str(&info.reason),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("message"),
            &JsValue::from_str(&info.message),
        )?;
        Ok(obj.into())
    }

    /// Resolves with the next uncaptured WebGPU out-of-memory error message, or `undefined` if lost.
    pub async fn wait_next_oom(&self) -> Option<String> {
        self.inner.wait_next_oom_async().await
    }

    /// Resolves once the GPU has done all it was given so far.
    pub async fn settled(&self) {
        self.inner.settled_async().await;
    }

    /// Explicitly destroy the underlying WebGPU device (triggers `wait_device_lost`).
    pub fn destroy(&self) {
        self.inner.destroy();
    }

    /// Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
    /// presence/frequency penalties and additive logit bias.
    #[allow(clippy::too_many_arguments)]
    pub async fn top_k_logits(
        &self,
        logits: &[f32],
        k: usize,
        bias_ids: Option<Uint32Array>,
        bias_vals: Option<Float32Array>,
        presence: f32,
        frequency: f32,
        pen_ids: Option<Uint32Array>,
        pen_counts: Option<Uint32Array>,
    ) -> Result<JsValue, JsValue> {
        self.inner.check_not_lost().map_err(core_err)?;
        let opts = build_top_k_options(
            bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts,
        )?;
        let t = Tensor::from_f32_slice(&self.inner, "topk-row-in", vec![logits.len()], logits)
            .map_err(core_err)?;
        let res = self
            .ops
            .top_k_logits_async(&t, k, &opts)
            .await
            .map_err(core_err)?;
        top_k_result_to_js(res)
    }

    /// Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seq_len, dim]`
    /// float32 buffer without loading a model, returning `{ data: Float32Array, shape: number[], state: Float32Array | null }`.
    #[allow(clippy::too_many_arguments)]
    pub async fn run_custom_wgsl(
        &self,
        source: &str,
        data: &[f32],
        shape: &[usize],
        entry_point: Option<String>,
        params: Option<Float32Array>,
        uniforms: Option<Uint32Array>,
        state: Option<Float32Array>,
        positions_json: Option<String>,
        workgroups_json: Option<String>,
        pos_offset: Option<usize>,
        phase: Option<String>,
        step: Option<usize>,
        cold: Option<bool>,
    ) -> Result<JsValue, JsValue> {
        let ep = entry_point.unwrap_or_else(|| "main".to_owned());
        let param_vec = params.map(|p| p.to_vec()).unwrap_or_default();
        let mut u_arr = [0u32; 8];
        if let Some(u) = uniforms {
            let v = u.to_vec();
            if v.len() > 8 {
                return Err(js_err(format!(
                    "custom_wgsl uniforms accepts at most 8 u32 values, got {}",
                    v.len()
                )));
            }
            for (dst, src) in u_arr.iter_mut().zip(v.iter()) {
                *dst = *src;
            }
        }
        let state_vec = state.map(|s| s.to_vec());
        let positions: PositionSpec = match positions_json {
            Some(ref s) => serde_json::from_str::<WirePositionSpec>(s)
                .map_err(|e| js_err(format!("invalid positions JSON: {e}")))?
                .into(),
            None => PositionSpec::All,
        };
        let workgroups: CustomWorkgroups = match workgroups_json {
            Some(ref s) => serde_json::from_str::<WireWorkgroups>(s)
                .map_err(|e| js_err(format!("invalid workgroups JSON: {e}")))?
                .into(),
            None => CustomWorkgroups::Auto,
        };
        let run_phase = match phase.as_deref().unwrap_or("prefill") {
            "prefill" => Phase::Prefill,
            "decode" => Phase::Decode,
            other => {
                return Err(js_err(format!(
                    "unknown phase '{other}' (expected 'prefill' or 'decode')"
                )));
            }
        };

        let out = self
            .ops
            .run_custom_wgsl_async(CustomWgslCall {
                source,
                entry_point: &ep,
                data,
                shape,
                params: &param_vec,
                uniforms: u_arr,
                state: state_vec.as_deref(),
                positions,
                workgroups,
                pos_offset: pos_offset.unwrap_or(0),
                phase: run_phase,
                step: step.unwrap_or(0),
                cold,
            })
            .await
            .map_err(core_err)?;

        let result = Object::new();
        Reflect::set(
            &result,
            &JsValue::from_str("data"),
            &Float32Array::from(out.data.as_slice()),
        )?;
        let shape_arr = Array::new();
        for &d in &out.shape {
            shape_arr.push(&JsValue::from_f64(d as f64));
        }
        Reflect::set(&result, &JsValue::from_str("shape"), &shape_arr)?;
        let state_val = match out.state {
            Some(v) => Float32Array::from(v.as_slice()).into(),
            None => JsValue::NULL,
        };
        Reflect::set(&result, &JsValue::from_str("state"), &state_val)?;
        Ok(result.into())
    }
}

/// A static causal mask, which no model reads from its checkpoint.
fn is_unused_mask(name: &str, shape: &[usize]) -> bool {
    name.ends_with(".attention.masked_bias")
        || name.ends_with(".attn.masked_bias")
        || (shape.len() >= 2 && (name.ends_with(".attention.bias") || name.ends_with(".attn.bias")))
}

/// GPT-2 keeps these `[in, out]`: they are turned over as they are taken in.
fn is_gpt2_conv1d(name: &str) -> bool {
    [".c_attn.weight", ".c_proj.weight", ".c_fc.weight"]
        .iter()
        .any(|end| name.ends_with(end))
}

/// A learned positional embedding, which stays `f32`.
fn is_position_table(name: &str, shape: &[usize]) -> bool {
    shape.len() == 2 && (name == "wpe.weight" || name.ends_with(".wpe.weight"))
}

/// A small 2D weight that is kept on the CPU as `f32`.
fn is_small_f32_matrix(name: &str, shape: &[usize]) -> bool {
    shape.len() == 2
        && (name.ends_with(".conv1d.weight")
            || name.ends_with(".q_conv1d.weight")
            || name.ends_with(".k_conv1d.weight")
            || name.ends_with(".v_conv1d.weight")
            || (shape[0] < 32 && name.ends_with(".q_norm.weight"))
            || name.contains(".experts."))
}

/// A 2D tensor that does not become a weight matrix.
fn is_kept_apart(name: &str, shape: &[usize]) -> bool {
    is_unused_mask(name, shape)
        || is_position_table(name, shape)
        || is_small_f32_matrix(name, shape)
}

/// Incremental streaming weight builder: uploads tensors one-by-one straight to WebGPU buffers
/// so large checkpoints never hold full safetensors shards in wasm32 linear memory.
#[wasm_bindgen]
pub struct WasmWeightBuilder {
    ctx: Arc<GpuContext>,
    source: Option<PreloadedWeightSource>,
    weight_dtype: WeightDtype,
    is_gpt2: bool,
    mlc_meta: Option<MlcModelMeta>,
    /// The matrix that is arriving in blocks of rows, its name, and the row it goes on from.
    arriving: Option<(String, Matrix, usize)>,
}

impl WasmWeightBuilder {
    /// Write one block of a matrix' rows. The blocks of one matrix come in order, with nothing
    /// between them; the first makes the matrix and the last hands it to the model.
    fn arrive(
        &mut self,
        name: String,
        (rows, cols, dtype): (usize, usize, WeightDtype),
        row_start: usize,
        weights: &[u8],
        scales: &[f32],
    ) -> Result<(), JsValue> {
        if row_start == 0 {
            let matrix = Matrix::unwritten(&self.ctx, &name, rows, cols, dtype).map_err(js_err)?;
            self.arriving = Some((name.clone(), matrix, 0));
        }
        let (own, matrix, next) = self
            .arriving
            .as_mut()
            .filter(|(own, _, next)| *own == name && *next == row_start)
            .ok_or_else(|| {
                js_err(format!(
                    "rows of '{name}' from {row_start} on came out of order"
                ))
            })?;
        matrix
            .write_rows(&self.ctx, row_start, weights, scales)
            .map_err(js_err)?;
        let row_bytes = match dtype {
            WeightDtype::F32 => cols * 4,
            WeightDtype::F16 => cols.div_ceil(2) * 4,
            WeightDtype::Q4F32 => cols / 8 * 4,
        };
        *next += weights.len() / row_bytes;
        if *next == rows {
            let (own, matrix) = (std::mem::take(own), matrix.clone());
            self.arriving = None;
            self.source
                .as_mut()
                .ok_or_else(|| js_err("WasmWeightBuilder already consumed"))?
                .insert_matrix(own, matrix);
        }
        Ok(())
    }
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
            .and_then(|v| {
                v.get("model_type")
                    .and_then(|m| m.as_str())
                    .map(|s| s == "gpt2")
            })
            .unwrap_or(false);
        let source = PreloadedWeightSource::new(config_json, dtype);
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            source: Some(source),
            weight_dtype: dtype,
            is_gpt2,
            mlc_meta: None,
            arriving: None,
        })
    }

    /// Construct a streaming weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
    pub fn from_mlc(
        ctx: &WasmGpuContext,
        mlc_chat_config_json: String,
    ) -> Result<WasmWeightBuilder, JsValue> {
        let (config_json, meta) = normalize_mlc_config(&mlc_chat_config_json).map_err(js_err)?;
        let source = PreloadedWeightSource::new(config_json, WeightDtype::Q4F32);
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            source: Some(source),
            weight_dtype: WeightDtype::Q4F32,
            is_gpt2: false,
            mlc_meta: Some(meta),
            arriving: None,
        })
    }

    /// Upload a direct (non-quantized) MLC tensor (norms, `conv1d_weight`, `A_log`, `dt_bias`)
    /// directly onto WebGPU, handling both `"raw"` and `"f32-to-bf16"` encodings.
    pub fn add_mlc_tensor_bytes(
        &mut self,
        mlc_name: &str,
        dtype: &str,
        format: &str,
        shape: &[usize],
        raw: &[u8],
    ) -> Result<(), JsValue> {
        let meta = self
            .mlc_meta
            .as_ref()
            .ok_or_else(|| js_err("add_mlc_tensor_bytes requires WasmWeightBuilder.from_mlc"))?;
        let source = self
            .source
            .as_mut()
            .ok_or_else(|| js_err("WasmWeightBuilder already consumed"))?;
        let canonical = meta.map_direct_name(mlc_name);
        let data = decode_mlc_f32_bytes(mlc_name, dtype, format, raw).map_err(js_err)?;
        if shape.len() == 1 && shape[0] > 1 {
            let tensor = Tensor::from_f32_slice(&self.ctx, &canonical, shape.to_vec(), &data)
                .map_err(js_err)?;
            source.insert_tensor(canonical, tensor);
        } else {
            source.insert_f32(canonical, shape.to_vec(), data);
        }
        Ok(())
    }

    /// Upload an MLC Q4 `(q_weight, q_scale)` pair straight to WebGPU buffers, splitting fused
    /// `c_attn` and `gate_up_proj` matrices along row boundaries without dequantizing.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mlc_q4_pair(
        &mut self,
        mlc_base: &str,
        total_rows: usize,
        cols: usize,
        q_weight_raw: &[u8],
        q_scale_raw: &[u8],
        scale_dtype: &str,
        scale_format: &str,
    ) -> Result<(), JsValue> {
        let meta = self
            .mlc_meta
            .as_ref()
            .ok_or_else(|| js_err("add_mlc_q4_pair requires WasmWeightBuilder.from_mlc"))?;
        let source = self
            .source
            .as_mut()
            .ok_or_else(|| js_err("WasmWeightBuilder already consumed"))?;
        let uploaded = upload_mlc_q4_pair(
            &self.ctx,
            meta,
            mlc_base,
            total_rows,
            cols,
            q_weight_raw,
            q_scale_raw,
            scale_dtype,
            scale_format,
        )
        .map_err(js_err)?;
        for (name, mat) in uploaded {
            source.insert_matrix(name, mat);
        }
        Ok(())
    }

    /// Whether an MLC Q4 pair may come in blocks of rows ([`Self::add_mlc_q4_rows`]): a fused one,
    /// which becomes several matrices, may not.
    pub fn takes_mlc_q4_rows(&self, mlc_base: &str, total_rows: usize, cols: usize) -> bool {
        self.mlc_meta
            .as_ref()
            .and_then(|meta| meta.resolve_q4_splits(mlc_base, total_rows, cols).ok())
            .is_some_and(|splits| {
                splits.len() == 1 && splits[0].1 == 0 && splits[0].2 == total_rows
            })
    }

    /// Upload the rows of an MLC Q4 pair from `row_start` on. Its blocks come in order.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mlc_q4_rows(
        &mut self,
        mlc_base: &str,
        total_rows: usize,
        cols: usize,
        row_start: usize,
        q_weight_raw: &[u8],
        q_scale_raw: &[u8],
        scale_dtype: &str,
        scale_format: &str,
    ) -> Result<(), JsValue> {
        let meta = self
            .mlc_meta
            .as_ref()
            .ok_or_else(|| js_err("add_mlc_q4_rows requires WasmWeightBuilder.from_mlc"))?;
        let name = meta
            .resolve_q4_splits(mlc_base, total_rows, cols)
            .map_err(js_err)?
            .swap_remove(0)
            .0;
        let scales = decode_mlc_f32_bytes(mlc_base, scale_dtype, scale_format, q_scale_raw)
            .map_err(js_err)?;
        let shape = (total_rows, cols, WeightDtype::Q4F32);
        self.arrive(name, shape, row_start, q_weight_raw, &scales)
    }

    /// Whether a safetensors tensor may come in blocks of rows ([`Self::add_tensor_rows`]): a 2D
    /// matrix that [`Self::add_tensor_bytes`] would pack to f16 as it is.
    pub fn takes_rows(&self, name: &str, dtype: &str, shape: &[usize]) -> bool {
        self.weight_dtype == WeightDtype::F16
            && matches!(dtype, "F32" | "F16" | "BF16")
            && shape.len() == 2
            && !(self.is_gpt2 && is_gpt2_conv1d(name))
            && !is_kept_apart(name, shape)
    }

    /// Decode and upload the rows of a safetensors matrix from `row_start` on. Its blocks come in
    /// order. A block passes through wasm32 memory, which never shrinks; the matrix never does.
    pub fn add_tensor_rows(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        row_start: usize,
        raw: &[u8],
    ) -> Result<(), JsValue> {
        if !self.takes_rows(name, dtype, shape) || shape[1] == 0 {
            return Err(js_err(format!("'{name}' does not come in blocks of rows")));
        }
        let (rows, cols) = (shape[0], shape[1]);
        let count = raw.len() / (cols * if dtype == "F32" { 4 } else { 2 });
        let packed = decode_raw_f16_packed(name, dtype, count, cols, raw).map_err(js_err)?;
        let bytes: &[u8] = bytemuck::cast_slice(&packed);
        self.arrive(
            name.to_owned(),
            (rows, cols, WeightDtype::F16),
            row_start,
            bytes,
            &[],
        )
    }

    /// Decode and upload one safetensors tensor straight into GPU memory (2D matrices -> `Matrix`,
    /// 1D non-scalar vectors & 2D positional embeddings -> `Tensor`, scalars & >=3D tensors ->
    /// compact CPU f32). Non-float buffers (e.g. GPT-NeoX `U8` causal masks) and unused static
    /// causal-mask buffers (`*.attn.bias` / `*.attention.bias` >= 2D, `*.masked_bias`) are skipped.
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

        // Skip non-float buffers (e.g. Pythia `U8` causal attention masks) and unused static
        // attention mask tensors (`*.attn.bias` / `*.attention.bias` of rank >= 2, `*.masked_bias`).
        if !matches!(dtype, "F32" | "F16" | "BF16") || is_unused_mask(name, shape) {
            return Ok(());
        }

        let is_gpt2_conv1d = self.is_gpt2 && shape.len() == 2 && is_gpt2_conv1d(name);
        let is_pos_embed = is_position_table(name, shape);
        let is_cpu_f32_2d = is_small_f32_matrix(name, shape);

        if is_pos_embed {
            let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
            let tensor =
                Tensor::from_f32_slice(&self.ctx, name, shape.to_vec(), &data).map_err(js_err)?;
            source.insert_tensor(name.to_owned(), tensor);
        } else if is_cpu_f32_2d {
            let data = decode_raw_f32(name, dtype, raw).map_err(js_err)?;
            source.insert_f32(name.to_owned(), shape.to_vec(), data);
        } else if shape.len() == 2 && !is_gpt2_conv1d {
            let (rows, cols) = (shape[0], shape[1]);
            let mat = match self.weight_dtype {
                WeightDtype::F16 => {
                    let packed =
                        decode_raw_f16_packed(name, dtype, rows, cols, raw).map_err(js_err)?;
                    Matrix::from_f16_packed(&self.ctx, name, rows, cols, &packed).map_err(js_err)?
                }
                WeightDtype::F32 | WeightDtype::Q4F32 => {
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
                WeightDtype::F32 | WeightDtype::Q4F32 => {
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

impl Drop for WasmSession {
    fn drop(&mut self) {
        self.inner.destroy_buffers();
        for (_, t) in self.gpu_cache.drain() {
            t.destroy_transient();
        }
    }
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
        for (_, t) in self.gpu_cache.drain() {
            t.destroy_transient();
        }
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<(), JsValue> {
        let old_pos = self.inner.pos;
        self.inner.truncate(&self.ctx, new_len).map_err(js_err)?;
        if new_len < old_pos {
            for (_, t) in self.gpu_cache.drain() {
                t.destroy_transient();
            }
        }
        Ok(())
    }

    pub fn clear_state(&mut self) {
        self.inner.clear_state();
    }

    pub fn declare_state(&mut self, slot: &str, length: usize) -> Result<(), JsValue> {
        self.inner
            .declare_state(&self.ctx, slot, length)
            .map_err(js_err)
    }

    pub fn create_state_zeros(&mut self, slot: &str, length: usize) {
        self.inner.state_bank.create_zeros(&self.ctx, slot, length);
    }

    pub fn set_state(&mut self, slot: &str, data: &[f32]) -> Result<(), JsValue> {
        self.inner
            .state_bank
            .set_f32(&self.ctx, slot, data)
            .map_err(js_err)
    }

    pub fn write_state(&self, slot: &str, data: &[f32]) -> Result<(), JsValue> {
        self.inner
            .write_state(&self.ctx, slot, data)
            .map_err(js_err)
    }

    pub fn zero_state(&self, slot: &str) -> Result<(), JsValue> {
        self.inner.zero_state(&self.ctx, slot).map_err(js_err)
    }

    pub fn zero_all_state(&self) {
        self.inner.zero_all_state(&self.ctx);
    }

    pub fn has_state(&self, slot: &str) -> bool {
        self.inner.state_bank.contains(slot)
    }

    pub async fn get_state(&self, slot: &str) -> Result<Float32Array, JsValue> {
        let tensor = self
            .inner
            .state_bank
            .get(slot)
            .ok_or_else(|| js_err(format!("state slot '{slot}' not found")))?;
        let data = tensor.to_vec_f32_async(&self.ctx).await.map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }
}

fn decode_hook_program(
    hooks_json: Option<String>,
    hook_buffers: Option<Array>,
    gpu_cache: Option<&HashMap<String, Tensor>>,
) -> Result<HookProgram, JsValue> {
    let Some(json_str) = hooks_json else {
        return Ok(HookProgram::new());
    };
    let mut bufs: Vec<Vec<f32>> = Vec::new();
    if let Some(arr) = hook_buffers {
        for i in 0..arr.length() {
            let v = arr.get(i);
            let f32arr = Float32Array::new(&v);
            bufs.push(f32arr.to_vec());
        }
    }
    let buf_refs: Vec<&[f32]> = bufs.iter().map(Vec::as_slice).collect();
    decode_hook_program_wire(&json_str, &buf_refs, gpu_cache).map_err(js_err)
}

/// Pre-uploaded GPU hook program for zero-allocation reuse across decode steps.
#[wasm_bindgen]
pub struct WasmPreparedHookProgram {
    inner: PreparedHookProgram,
}

impl Drop for WasmPreparedHookProgram {
    fn drop(&mut self) {
        self.inner.destroy_buffers();
    }
}

#[wasm_bindgen]
impl WasmPreparedHookProgram {
    pub fn num_preloaded_buffers(&self) -> usize {
        self.inner.num_preloaded_buffers()
    }

    pub fn num_actions(&self) -> usize {
        self.inner.num_actions()
    }

    pub fn active(&self) -> Uint8Array {
        let bytes: Vec<u8> = self.inner.active().iter().map(|&b| u8::from(b)).collect();
        Uint8Array::from(bytes.as_slice())
    }

    pub fn set_active(&mut self, mask: &[u8]) -> Result<(), JsValue> {
        let bools: Vec<bool> = mask.iter().map(|&b| b != 0).collect();
        self.inner.set_active(&bools).map_err(js_err)
    }

    pub fn set_action_active(&mut self, action_id: usize, active: bool) -> Result<(), JsValue> {
        self.inner
            .set_action_active(action_id, active)
            .map_err(js_err)
    }

    pub fn set_all_active(&mut self, active: bool) {
        self.inner.set_all_active(active);
    }

    pub fn state_slots(&self) -> Result<JsValue, JsValue> {
        self.inner
            .state_slots()
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }
}

/// GPU-resident `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix.
#[wasm_bindgen]
pub struct WasmLensMatrix {
    inner: LensMatrix,
}

#[wasm_bindgen]
impl WasmLensMatrix {
    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    pub fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    pub fn byte_size(&self) -> f64 {
        self.inner.byte_size() as f64
    }
}

/// Ordered list of optional GPU-resident lens matrices passed to `lens_read_layers` (one per
/// row) and `lens_transport` (one per block of rows).
#[wasm_bindgen]
pub struct WasmLensMatrixList {
    entries: Vec<Option<melatonin_core::Matrix>>,
}

#[wasm_bindgen]
impl WasmLensMatrixList {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(&mut self, matrix: &WasmLensMatrix, layer: usize) -> Result<(), JsValue> {
        let mat = matrix.inner.layer(layer).map_err(js_err)?;
        self.entries.push(Some(mat.clone()));
        Ok(())
    }

    pub fn push_identity(&mut self) {
        self.entries.push(None);
    }
}

impl Default for WasmLensMatrixList {
    fn default() -> Self {
        Self::new()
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

    pub fn has_decoder(&self) -> bool {
        self.inner.has_decoder()
    }

    pub fn byte_size(&self) -> f64 {
        self.inner.byte_size() as f64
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
                WeightDtype::Q4F32 => "q4f32",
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

    /// Enable or disable the zero-interpretability fast path on this model.
    pub fn set_fast_path(&self, enabled: bool) {
        self.model.set_fast_path(enabled);
    }

    /// Whether the zero-interpretability fast path is currently enabled.
    pub fn is_fast_path(&self) -> bool {
        self.model.is_fast_path()
    }

    fn build_host_forward_js(out: melatonin_core::HostForwardOutput) -> Result<JsValue, JsValue> {
        let logits_arr = if out.logits.is_empty() {
            Float32Array::new_with_length(0)
        } else {
            Float32Array::from(out.logits.as_slice())
        };
        let result = Object::new();
        let logits_shape = Array::new();
        for &d in &out.logits_shape {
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
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let mode = parse_logits_mode(logits_mode)?;
        let out = self
            .model
            .forward_to_host_async(tokens, batch_size, None, &prog, &mode, true)
            .await
            .map_err(core_err)?;
        Self::build_host_forward_js(out)
    }

    /// Run a stateful forward pass using a persistent KV/recurrent `WasmSession`.
    pub async fn forward_with_session(
        &self,
        tokens: &[u32],
        batch_size: usize,
        session: &mut WasmSession,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, Some(&session.gpu_cache))?;
        let mode = parse_logits_mode(logits_mode)?;
        let out = self
            .model
            .forward_to_host_async(
                tokens,
                batch_size,
                Some(&mut session.inner),
                &prog,
                &mode,
                true,
            )
            .await
            .map_err(core_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        Self::build_host_forward_js(out)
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
            .map_err(core_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }

    /// High-throughput zero-interpretability generation (always uses fused fast path and
    /// GPU-autonomous multi-step greedy batching when `temperature <= 0`).
    #[allow(clippy::too_many_arguments)]
    pub async fn generate_fast(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        eos_token_ids: Option<Uint32Array>,
        on_token: Option<js_sys::Function>,
    ) -> Result<Uint32Array, JsValue> {
        let opts = FastGenerateOptions {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            eos_token_ids: eos_token_ids.map(|a| a.to_vec()).unwrap_or_default(),
        };
        let mut cb = on_token.map(|f| {
            move |tok: u32| -> bool {
                match f.call1(&JsValue::NULL, &JsValue::from_f64(tok as f64)) {
                    Ok(v) => !matches!(v.as_bool(), Some(false)),
                    Err(_) => false,
                }
            }
        });
        let generated = self
            .model
            .generate_fast_async(
                prompt,
                None,
                opts,
                cb.as_mut().map(|f| f as &mut dyn FnMut(u32) -> bool),
            )
            .await
            .map_err(core_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }

    /// High-throughput zero-interpretability generation using a persistent `WasmSession`.
    #[allow(clippy::too_many_arguments)]
    pub async fn generate_fast_with_session(
        &self,
        prompt: &[u32],
        session: &mut WasmSession,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        eos_token_ids: Option<Uint32Array>,
        on_token: Option<js_sys::Function>,
    ) -> Result<Uint32Array, JsValue> {
        let opts = FastGenerateOptions {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            eos_token_ids: eos_token_ids.map(|a| a.to_vec()).unwrap_or_default(),
        };
        let mut cb = on_token.map(|f| {
            move |tok: u32| -> bool {
                match f.call1(&JsValue::NULL, &JsValue::from_f64(tok as f64)) {
                    Ok(v) => !matches!(v.as_bool(), Some(false)),
                    Err(_) => false,
                }
            }
        });
        let generated = self
            .model
            .generate_fast_async(
                prompt,
                Some(&mut session.inner),
                opts,
                cb.as_mut().map(|f| f as &mut dyn FnMut(u32) -> bool),
            )
            .await
            .map_err(core_err)?;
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
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let mode = parse_logits_mode(logits_mode)?;
        let (out, _uploads) = self
            .model
            .forward_prepared_to_host_async(tokens, batch_size, None, &prepared.inner, &mode, true)
            .await
            .map_err(core_err)?;
        Self::build_host_forward_js(out)
    }

    pub async fn forward_prepared_with_session(
        &self,
        tokens: &[u32],
        batch_size: usize,
        session: &mut WasmSession,
        prepared: &WasmPreparedHookProgram,
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        let mode = parse_logits_mode(logits_mode)?;
        let (out, _uploads) = self
            .model
            .forward_prepared_to_host_async(
                tokens,
                batch_size,
                Some(&mut session.inner),
                &prepared.inner,
                &mode,
                true,
            )
            .await
            .map_err(core_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        Self::build_host_forward_js(out)
    }

    pub fn create_lens_matrix(&self, data: &[f32]) -> Result<WasmLensMatrix, JsValue> {
        let inner = self.model.create_lens_matrix(data).map_err(js_err)?;
        Ok(WasmLensMatrix { inner })
    }

    fn build_lens_read_js(res: melatonin_core::LensReadResult) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("nRows"),
            &JsValue::from_f64(res.n_rows as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(res.top_k as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topIds"),
            &Uint32Array::from(res.top_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topProbs"),
            &Float32Array::from(res.top_probs.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("probeProbs"),
            &Float32Array::from(res.probe_probs.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("logsumexp"),
            &Float32Array::from(res.logsumexp.as_slice()),
        )?;
        Ok(obj.into())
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
        Self::build_lens_read_js(res)
    }

    pub async fn lens_read_with_matrix(
        &self,
        vectors: &[f32],
        n_rows: usize,
        lens_matrix: &WasmLensMatrix,
        layer: usize,
        top_k: usize,
        probe_token_ids: &[u32],
    ) -> Result<JsValue, JsValue> {
        let mat = lens_matrix.inner.layer(layer).map_err(js_err)?;
        let res = self
            .model
            .lens_read_with_matrix_async(vectors, n_rows, Some(mat), top_k, probe_token_ids)
            .await
            .map_err(js_err)?;
        Self::build_lens_read_js(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn lens_read_layers(
        &self,
        vectors: &[f32],
        n_layers: usize,
        lens_matrices: Option<WasmLensMatrixList>,
        top_k: usize,
        probe_token_ids: &[u32],
        aggregate_top_w: Option<usize>,
        row_token_ids: Option<Vec<u32>>,
    ) -> Result<JsValue, JsValue> {
        let refs: Vec<Option<&melatonin_core::Matrix>> = match &lens_matrices {
            Some(list) => list.entries.iter().map(|m| m.as_ref()).collect(),
            None => Vec::new(),
        };
        let res = self
            .model
            .lens_read_layers_ranked_async(
                vectors,
                n_layers,
                &refs,
                top_k,
                probe_token_ids,
                aggregate_top_w,
                row_token_ids.as_deref().unwrap_or_default(),
            )
            .await
            .map_err(core_err)?;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("nLayers"),
            &JsValue::from_f64(res.n_layers as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(res.top_k as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topIds"),
            &Uint32Array::from(res.top_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topProbs"),
            &Float32Array::from(res.top_probs.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("probeProbs"),
            &Float32Array::from(res.probe_probs.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("logsumexp"),
            &Float32Array::from(res.logsumexp.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("rowProbs"),
            &Float32Array::from(res.row_probs.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("rowRanks"),
            &Uint32Array::from(res.row_ranks.as_slice()),
        )?;
        match res.aggregate {
            Some(agg) => {
                let agg_obj = Object::new();
                Reflect::set(
                    &agg_obj,
                    &JsValue::from_str("topW"),
                    &JsValue::from_f64(agg.top_w as f64),
                )?;
                Reflect::set(
                    &agg_obj,
                    &JsValue::from_str("nLayers"),
                    &JsValue::from_f64(agg.n_layers as f64),
                )?;
                Reflect::set(
                    &agg_obj,
                    &JsValue::from_str("ids"),
                    &Uint32Array::from(agg.ids.as_slice()),
                )?;
                Reflect::set(
                    &agg_obj,
                    &JsValue::from_str("strengths"),
                    &Float32Array::from(agg.strengths.as_slice()),
                )?;
                Reflect::set(
                    &agg_obj,
                    &JsValue::from_str("perLayerProbs"),
                    &Float32Array::from(agg.per_layer_probs.as_slice()),
                )?;
                Reflect::set(&obj, &JsValue::from_str("aggregate"), &agg_obj)?;
            }
            None => {
                Reflect::set(&obj, &JsValue::from_str("aggregate"), &JsValue::NULL)?;
            }
        }
        Ok(obj.into())
    }

    fn build_footprint_js(res: melatonin_core::FootprintReadResult) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("nRows"),
            &JsValue::from_f64(res.n_rows as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(res.top_k as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topIds"),
            &Uint32Array::from(res.top_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topScores"),
            &Float32Array::from(res.top_scores.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("rowScores"),
            &Float32Array::from(res.row_scores.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("rowRanks"),
            &Uint32Array::from(res.row_ranks.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("probeScores"),
            &Float32Array::from(res.probe_scores.as_slice()),
        )?;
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
        row_token_ids: Option<Vec<u32>>,
    ) -> Result<JsValue, JsValue> {
        let km = k_matrix
            .map(|a| self.model.footprint_matrix(&a.to_vec()))
            .transpose()
            .map_err(js_err)?;
        let nm = neutral_mean.map(|a| a.to_vec());
        let ce = cov_e.map(|a| a.to_vec());
        let vu = var_u.map(|a| a.to_vec());
        let res = self
            .model
            .s_lens_footprint_ranked_async(
                vectors,
                n_rows,
                km.as_ref(),
                nm.as_deref(),
                mean_e,
                ce.as_deref(),
                vu.as_deref(),
                mask_ids,
                top_k,
                probe_token_ids,
                row_token_ids.as_deref().unwrap_or_default(),
            )
            .await
            .map_err(js_err)?;
        Self::build_footprint_js(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn s_lens_footprint_with_matrix(
        &self,
        vectors: &[f32],
        n_rows: usize,
        mean_e: &[f32],
        k_matrix: &WasmLensMatrix,
        layer: usize,
        neutral_mean: Option<Float32Array>,
        cov_e: Option<Float32Array>,
        var_u: Option<Float32Array>,
        mask_ids: &[u32],
        top_k: usize,
        probe_token_ids: &[u32],
        row_token_ids: Option<Vec<u32>>,
    ) -> Result<JsValue, JsValue> {
        let mat = k_matrix.inner.layer(layer).map_err(js_err)?;
        let nm = neutral_mean.map(|a| a.to_vec());
        let ce = cov_e.map(|a| a.to_vec());
        let vu = var_u.map(|a| a.to_vec());
        let res = self
            .model
            .s_lens_footprint_ranked_async(
                vectors,
                n_rows,
                Some(mat),
                nm.as_deref(),
                mean_e,
                ce.as_deref(),
                vu.as_deref(),
                mask_ids,
                top_k,
                probe_token_ids,
                row_token_ids.as_deref().unwrap_or_default(),
            )
            .await
            .map_err(js_err)?;
        Self::build_footprint_js(res)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_sae(
        &self,
        d_model: usize,
        n_features: usize,
        w_enc: &[f32],
        b_enc: &[f32],
        w_dec: Option<Float32Array>,
        b_dec: Option<Float32Array>,
        threshold: Option<Float32Array>,
        max_act: Option<Float32Array>,
        subtract_b_dec: bool,
    ) -> Result<WasmSae, JsValue> {
        let wd = w_dec.map(|a| a.to_vec());
        let bd = b_dec.map(|a| a.to_vec());
        let th = threshold.map(|a| a.to_vec());
        let ma = max_act.map(|a| a.to_vec());
        let inner = SaeWeights::from_f32(
            &self.ctx,
            d_model,
            n_features,
            w_enc,
            b_enc,
            wd.as_deref(),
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
        Reflect::set(
            &obj,
            &JsValue::from_str("nRows"),
            &JsValue::from_f64(res.n_rows as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(res.top_k as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("ids"),
            &Uint32Array::from(res.ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("acts"),
            &Float32Array::from(res.acts.as_slice()),
        )?;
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
        Reflect::set(
            &obj,
            &JsValue::from_str("nRows"),
            &JsValue::from_f64(res.n_rows as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(res.top_k as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("posIds"),
            &Uint32Array::from(res.pos_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("posScores"),
            &Float32Array::from(res.pos_scores.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("posRaw"),
            &Float32Array::from(res.pos_raw.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("negIds"),
            &Uint32Array::from(res.neg_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("negScores"),
            &Float32Array::from(res.neg_scores.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("negRaw"),
            &Float32Array::from(res.neg_raw.as_slice()),
        )?;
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
            .map_err(core_err)?;
        let obj = Object::new();
        let sh = Array::new();
        for d in shape {
            sh.push(&JsValue::from_f64(d as f64));
        }
        Reflect::set(&obj, &JsValue::from_str("shape"), &sh)?;
        Reflect::set(
            &obj,
            &JsValue::from_str("data"),
            &Float32Array::from(data.as_slice()),
        )?;
        Ok(obj.into())
    }

    pub async fn embed_rows(&self, token_ids: &[u32]) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .embed_rows_async(token_ids)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    pub async fn unembed_rows(&self, token_ids: &[u32]) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .unembed_rows_async(token_ids)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    /// Dots of `vectors [m, hidden_size]` with the write vectors of `neuron_ids` at `layer`
    /// (columns of `down_proj`), computed on the GPU: `[m, neuron_ids.len()]`.
    pub async fn neuron_write_dots(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
    ) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .neuron_write_dots_async(layer, vectors, neuron_ids)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    /// Dots of `vectors [m, hidden_size]` with the read rows of `neuron_ids` at `layer` (the gate
    /// and up rows, or an ungated MLP's up rows), computed on the GPU: `[parts, m,
    /// neuron_ids.len()]`. A row is taken times `gain [hidden_size]` (none when empty), less its
    /// mean when `centred` and at unit length when `unit`.
    pub async fn neuron_read_dots(
        &self,
        layer: usize,
        vectors: &[f32],
        neuron_ids: &[u32],
        gain: &[f32],
        centred: bool,
        unit: bool,
    ) -> Result<Float32Array, JsValue> {
        let form = ReadRowForm {
            gain: (!gain.is_empty()).then_some(gain),
            centred,
            unit,
        };
        let data = self
            .model
            .neuron_read_dots_async(layer, vectors, neuron_ids, form)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    /// Dots of `vectors [m, hidden_size]` with the write vectors of `head_ids` at `layer` (each
    /// head's `head_dim` columns of `o_proj`), computed on the GPU: `[m, head_ids.len() · head_dim]`.
    pub async fn head_write_dots(
        &self,
        layer: usize,
        vectors: &[f32],
        head_ids: &[u32],
    ) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .head_write_dots_async(layer, vectors, head_ids)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    pub async fn ov_write_dots(
        &self,
        layer: usize,
        vectors: &[f32],
        unit_ids: &[u32],
    ) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .ov_write_dots_async(layer, vectors, unit_ids)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    pub async fn head_write_grams(
        &self,
        layer: usize,
        gamma: Option<Vec<f32>>,
        centred: bool,
    ) -> Result<Float32Array, JsValue> {
        let data = self
            .model
            .head_write_grams_async(layer, gamma.as_deref(), centred)
            .await
            .map_err(core_err)?;
        Ok(Float32Array::from(data.as_slice()))
    }

    /// Rows through resident lens matrices, one entry of `lens_matrices` per block of rows
    /// (`vectors [c, m, hidden_size]`; an identity entry passes its rows through): `x @ M`, or
    /// with `transpose` `x @ Mᵀ`, in one GPU submission → `[c, m, hidden_size]`.
    pub async fn lens_transport(
        &self,
        vectors: &[f32],
        lens_matrices: WasmLensMatrixList,
        transpose: bool,
    ) -> Result<Float32Array, JsValue> {
        let refs: Vec<Option<&melatonin_core::Matrix>> =
            lens_matrices.entries.iter().map(|m| m.as_ref()).collect();
        let data = self
            .model
            .lens_transport_async(vectors, &refs, transpose)
            .await
            .map_err(core_err)?;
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
            .map_err(core_err)?;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("dModel"),
            &JsValue::from_f64(w.d_model as f64),
        )?;
        match w.gate {
            Some(g) => Reflect::set(
                &obj,
                &JsValue::from_str("gate"),
                &Float32Array::from(g.as_slice()),
            )?,
            None => Reflect::set(&obj, &JsValue::from_str("gate"), &JsValue::NULL)?,
        };
        Reflect::set(
            &obj,
            &JsValue::from_str("up"),
            &Float32Array::from(w.up.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("down"),
            &Float32Array::from(w.down.as_slice()),
        )?;
        Ok(obj.into())
    }

    pub async fn head_weights(&self, layer: usize, head_ids: &[u32]) -> Result<JsValue, JsValue> {
        let w = self
            .model
            .head_weights_async(layer, head_ids)
            .await
            .map_err(core_err)?;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("headDim"),
            &JsValue::from_f64(w.head_dim as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("keyDim"),
            &JsValue::from_f64(w.key_dim as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("dModel"),
            &JsValue::from_f64(w.d_model as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("q"),
            &Float32Array::from(w.q.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("k"),
            &Float32Array::from(w.k.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("v"),
            &Float32Array::from(w.v.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("o"),
            &Float32Array::from(w.o.as_slice()),
        )?;
        if !w.qk_map.is_empty() {
            Reflect::set(
                &obj,
                &JsValue::from_str("qkMap"),
                &Float32Array::from(w.qk_map.as_slice()),
            )?;
        }
        Ok(obj.into())
    }

    pub async fn ov_weights(&self, layer: usize, unit_ids: &[u32]) -> Result<JsValue, JsValue> {
        let w = self
            .model
            .ov_weights_async(layer, unit_ids)
            .await
            .map_err(core_err)?;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("headDim"),
            &JsValue::from_f64(w.head_dim as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("dModel"),
            &JsValue::from_f64(w.d_model as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("nHeads"),
            &JsValue::from_f64(w.n_heads as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("nKvHeads"),
            &JsValue::from_f64(w.n_kv_heads as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("value"),
            &Float32Array::from(w.value.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("gate"),
            &Float32Array::from(w.gate.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("o"),
            &Float32Array::from(w.o.as_slice()),
        )?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_sample_js(
        &self,
        sample: melatonin_core::SampleResult,
        out: melatonin_core::ForwardOutput,
    ) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("tokenId"),
            &JsValue::from_f64(sample.token_id as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("logprob"),
            &JsValue::from_f64(sample.logprob as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("entropy"),
            &JsValue::from_f64(sample.entropy as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topIds"),
            &Uint32Array::from(sample.top_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topProbs"),
            &Float32Array::from(sample.top_probs.as_slice()),
        )?;
        let reads_obj = Object::new();
        for (name, r) in out.reads {
            let entry = Object::new();
            let shape = Array::new();
            for &d in &r.shape {
                shape.push(&JsValue::from_f64(d as f64));
            }
            Reflect::set(
                &entry,
                &JsValue::from_str("data"),
                &Float32Array::from(r.data.as_slice()),
            )?;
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
            .map_err(core_err)?;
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
            .map_err(core_err)?;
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
            .map_err(core_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_sample_js(sample, out).await
    }

    /// List canonical norm site names available on this model for `norm_weights`.
    pub fn norm_sites(&self) -> Result<JsValue, JsValue> {
        serde_wasm_bindgen::to_value(&self.model.norm_sites()).map_err(js_err)
    }

    /// Read effective f32 norm gain (and optional LayerNorm bias) for `site` exactly as applied in forward.
    pub async fn norm_weights(&self, site: &str) -> Result<JsValue, JsValue> {
        let nw = self
            .model
            .norm_weights_async(site)
            .await
            .map_err(core_err)?;
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("kind"),
            &JsValue::from_str(nw.kind.as_str()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("weight"),
            &Float32Array::from(nw.weight.as_slice()),
        )?;
        let bias_val = match nw.bias {
            Some(b) => Float32Array::from(b.as_slice()).into(),
            None => JsValue::NULL,
        };
        Reflect::set(&obj, &JsValue::from_str("bias"), &bias_val)?;
        Reflect::set(
            &obj,
            &JsValue::from_str("eps"),
            &JsValue::from_f64(nw.eps as f64),
        )?;
        Ok(obj.into())
    }

    /// Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
    /// presence/frequency penalties and additive logit bias.
    #[allow(clippy::too_many_arguments)]
    pub async fn top_k_logits(
        &self,
        logits: &[f32],
        k: usize,
        bias_ids: Option<Uint32Array>,
        bias_vals: Option<Float32Array>,
        presence: f32,
        frequency: f32,
        pen_ids: Option<Uint32Array>,
        pen_counts: Option<Uint32Array>,
    ) -> Result<JsValue, JsValue> {
        self.ctx.check_not_lost().map_err(core_err)?;
        let opts = build_top_k_options(
            bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts,
        )?;
        let t = Tensor::from_f32_slice(&self.ctx, "topk-row-in", vec![logits.len()], logits)
            .map_err(core_err)?;
        let res = self
            .model
            .top_k_logits_async(&t, k, &opts)
            .await
            .map_err(core_err)?;
        top_k_result_to_js(res)
    }

    async fn build_forward_top_k_js(
        &self,
        topk: TopKLogitsResult,
        out: melatonin_core::ForwardOutput,
    ) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("ids"),
            &Uint32Array::from(topk.ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("logits"),
            &Float32Array::from(topk.logits.as_slice()),
        )?;
        let reads_obj = Object::new();
        for (name, r) in out.reads {
            let entry = Object::new();
            let shape = Array::new();
            for &d in &r.shape {
                shape.push(&JsValue::from_f64(d as f64));
            }
            Reflect::set(
                &entry,
                &JsValue::from_str("data"),
                &Float32Array::from(r.data.as_slice()),
            )?;
            Reflect::set(&entry, &JsValue::from_str("shape"), &shape)?;
            Reflect::set(&reads_obj, &JsValue::from_str(&name), &entry)?;
        }
        Reflect::set(&obj, &JsValue::from_str("reads"), &reads_obj)?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn forward_top_k(
        &self,
        tokens: &[u32],
        k: usize,
        bias_ids: Option<Uint32Array>,
        bias_vals: Option<Float32Array>,
        presence: f32,
        frequency: f32,
        pen_ids: Option<Uint32Array>,
        pen_counts: Option<Uint32Array>,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, None)?;
        let opts = build_top_k_options(
            bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts,
        )?;
        let (topk, out) = self
            .model
            .forward_top_k_async(tokens, None, &prog, None, k, &opts)
            .await
            .map_err(core_err)?;
        self.build_forward_top_k_js(topk, out).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn forward_top_k_with_session(
        &self,
        tokens: &[u32],
        session: &mut WasmSession,
        k: usize,
        bias_ids: Option<Uint32Array>,
        bias_vals: Option<Float32Array>,
        presence: f32,
        frequency: f32,
        pen_ids: Option<Uint32Array>,
        pen_counts: Option<Uint32Array>,
        hooks_json: Option<String>,
        hook_buffers: Option<Array>,
    ) -> Result<JsValue, JsValue> {
        let prog = decode_hook_program(hooks_json, hook_buffers, Some(&session.gpu_cache))?;
        let opts = build_top_k_options(
            bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts,
        )?;
        let (topk, out) = self
            .model
            .forward_top_k_async(tokens, Some(&mut session.inner), &prog, None, k, &opts)
            .await
            .map_err(core_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_forward_top_k_js(topk, out).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn forward_top_k_prepared_with_session(
        &self,
        tokens: &[u32],
        session: &mut WasmSession,
        prepared: &WasmPreparedHookProgram,
        k: usize,
        bias_ids: Option<Uint32Array>,
        bias_vals: Option<Float32Array>,
        presence: f32,
        frequency: f32,
        pen_ids: Option<Uint32Array>,
        pen_counts: Option<Uint32Array>,
    ) -> Result<JsValue, JsValue> {
        let empty = HookProgram::new();
        let opts = build_top_k_options(
            bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts,
        )?;
        let (topk, out) = self
            .model
            .forward_top_k_async(
                tokens,
                Some(&mut session.inner),
                &empty,
                Some(&prepared.inner),
                k,
                &opts,
            )
            .await
            .map_err(core_err)?;
        for (slot, tensor) in &out.gpu_cache {
            session.gpu_cache.insert(slot.clone(), tensor.clone());
        }
        self.build_forward_top_k_js(topk, out).await
    }
}

// =============================================================================
// Pure-Rust WASM SIMD128 CPU Fallback Bindings (works without WebGPU!)
// =============================================================================

/// Streaming CPU weight builder for browsers/devices without WebGPU (`backend: "cpu"` or `"auto"`).
#[wasm_bindgen]
pub struct WasmCpuWeightBuilder {
    source: Option<CpuPreloadedWeightSource>,
    mlc_meta: Option<MlcModelMeta>,
}

#[wasm_bindgen]
impl WasmCpuWeightBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        config_json: String,
        weight_dtype: Option<String>,
    ) -> Result<WasmCpuWeightBuilder, JsValue> {
        let dtype = parse_weight_dtype(weight_dtype.as_deref())?;
        Ok(Self {
            source: Some(CpuPreloadedWeightSource::new(config_json, dtype)),
            mlc_meta: None,
        })
    }

    /// Construct a streaming CPU weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
    pub fn from_mlc(mlc_chat_config_json: String) -> Result<WasmCpuWeightBuilder, JsValue> {
        let (config_json, meta) = normalize_mlc_config(&mlc_chat_config_json).map_err(js_err)?;
        Ok(Self {
            source: Some(CpuPreloadedWeightSource::new(
                config_json,
                WeightDtype::Q4F32,
            )),
            mlc_meta: Some(meta),
        })
    }

    pub fn add_mlc_tensor_bytes(
        &mut self,
        mlc_name: &str,
        dtype: &str,
        format: &str,
        shape: &[usize],
        raw: &[u8],
    ) -> Result<(), JsValue> {
        let meta = self
            .mlc_meta
            .as_ref()
            .ok_or_else(|| js_err("add_mlc_tensor_bytes requires WasmCpuWeightBuilder.from_mlc"))?;
        let source = self
            .source
            .as_mut()
            .ok_or_else(|| js_err("WasmCpuWeightBuilder already consumed"))?;
        let canonical = meta.map_direct_name(mlc_name);
        let data = decode_mlc_f32_bytes(mlc_name, dtype, format, raw).map_err(js_err)?;
        source.add_f32(canonical, shape.to_vec(), data);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_mlc_q4_pair(
        &mut self,
        mlc_base: &str,
        total_rows: usize,
        cols: usize,
        q_weight_raw: &[u8],
        q_scale_raw: &[u8],
        scale_dtype: &str,
        scale_format: &str,
    ) -> Result<(), JsValue> {
        let meta = self
            .mlc_meta
            .as_ref()
            .ok_or_else(|| js_err("add_mlc_q4_pair requires WasmCpuWeightBuilder.from_mlc"))?;
        let source = self
            .source
            .as_mut()
            .ok_or_else(|| js_err("WasmCpuWeightBuilder already consumed"))?;
        let splits = decode_mlc_q4_pair_cpu(
            meta,
            mlc_base,
            total_rows,
            cols,
            q_weight_raw,
            q_scale_raw,
            scale_dtype,
            scale_format,
        )
        .map_err(js_err)?;
        for (name, shape, words, scales) in splits {
            source.add_q4_f32(name, shape, words, scales);
        }
        Ok(())
    }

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
            .ok_or_else(|| js_err("WasmCpuWeightBuilder already consumed"))?;
        source
            .add_raw_safetensor(name.to_owned(), dtype, shape.to_vec(), raw)
            .map_err(js_err)
    }

    pub fn build(&mut self) -> Result<WasmCpuModel, JsValue> {
        let source = self
            .source
            .take()
            .ok_or_else(|| js_err("WasmCpuWeightBuilder already consumed"))?;
        let model = CpuModel::load(&source).map_err(js_err)?;
        Ok(WasmCpuModel { model })
    }
}

/// Persistent KV/recurrent cache for `WasmCpuModel`.
#[wasm_bindgen]
pub struct WasmCpuSession {
    inner: CpuSession,
}

#[wasm_bindgen]
impl WasmCpuSession {
    pub fn pos(&self) -> usize {
        self.inner.pos
    }

    pub fn step(&self) -> usize {
        self.inner.step
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<(), JsValue> {
        self.inner.truncate(new_len).map_err(js_err)
    }
}

/// Pure-Rust WASM SIMD128 CPU fast-path model (works on any browser/OS/mobile without WebGPU).
#[wasm_bindgen]
pub struct WasmCpuModel {
    model: CpuModel,
}

#[wasm_bindgen]
impl WasmCpuModel {
    pub fn from_safetensors(
        config_json: String,
        shards: Array,
        weight_dtype: Option<String>,
    ) -> Result<WasmCpuModel, JsValue> {
        let dtype = parse_weight_dtype(weight_dtype.as_deref())?;
        let mut shard_vecs = Vec::with_capacity(shards.length() as usize);
        for i in 0..shards.length() {
            let arr = Uint8Array::new(&shards.get(i));
            shard_vecs.push(arr.to_vec());
        }
        let source = InMemorySafetensors::new(config_json, shard_vecs)
            .map_err(js_err)?
            .with_weight_dtype(dtype);
        let model = CpuModel::load(&source).map_err(js_err)?;
        Ok(Self { model })
    }

    pub fn info(&self) -> Result<JsValue, JsValue> {
        let i = self.model.info();
        let val = serde_json::json!({
            "model_type": i.model_type,
            "num_layers": i.num_layers,
            "hidden_size": i.hidden_size,
            "vocab_size": i.vocab_size,
            "max_position_embeddings": i.max_position_embeddings,
            "weight_dtype": match self.model.weight_dtype() {
                WeightDtype::F16 => "f16",
                WeightDtype::F32 => "f32",
                WeightDtype::Q4F32 => "q4f32",
            },
        });
        val.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }

    pub fn new_session(&self, max_seq: usize) -> WasmCpuSession {
        WasmCpuSession {
            inner: self.model.new_session(max_seq),
        }
    }

    fn encode_cpu_memory_stats(&self, cache_bytes: u64) -> Result<JsValue, JsValue> {
        let weight_bytes = self.model.weight_bytes();
        let val = serde_json::json!({
            "weight_bytes": weight_bytes as f64,
            "session_cache_bytes": cache_bytes as f64,
            "pool_allocated_bytes": 0.0,
            "pool_in_use_bytes": 0.0,
            "pool_peak_allocated_bytes": 0.0,
            "pool_peak_in_use_bytes": 0.0,
            "total_peak_gpu_bytes": 0.0,
        });
        val.serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(js_err)
    }

    pub fn memory_stats(&self) -> Result<JsValue, JsValue> {
        self.encode_cpu_memory_stats(0)
    }

    pub fn memory_stats_with_session(&self, session: &WasmCpuSession) -> Result<JsValue, JsValue> {
        self.encode_cpu_memory_stats(session.inner.cache_bytes())
    }

    fn build_cpu_forward_js(logits: Vec<f32>, shape: Vec<usize>) -> Result<JsValue, JsValue> {
        let logits_arr = if logits.is_empty() {
            Float32Array::new_with_length(0)
        } else {
            Float32Array::from(logits.as_slice())
        };
        let result = Object::new();
        let logits_shape = Array::new();
        for d in shape {
            logits_shape.push(&JsValue::from_f64(d as f64));
        }
        Reflect::set(&result, &JsValue::from_str("logits"), &logits_arr)?;
        Reflect::set(&result, &JsValue::from_str("logitsShape"), &logits_shape)?;
        Reflect::set(&result, &JsValue::from_str("reads"), &Object::new())?;
        Ok(result.into())
    }

    pub fn forward(
        &self,
        tokens: &[u32],
        batch_size: usize,
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        if batch_size != 1 {
            return Err(js_err("CPU backend currently expects batchSize == 1"));
        }
        let mode = parse_logits_mode(logits_mode)?;
        let (logits, shape) = self
            .model
            .forward_logits(tokens, None, &mode)
            .map_err(js_err)?;
        Self::build_cpu_forward_js(logits, shape)
    }

    pub fn forward_with_session(
        &self,
        tokens: &[u32],
        batch_size: usize,
        session: &mut WasmCpuSession,
        logits_mode: Option<String>,
    ) -> Result<JsValue, JsValue> {
        if batch_size != 1 {
            return Err(js_err("CPU backend currently expects batchSize == 1"));
        }
        let mode = parse_logits_mode(logits_mode)?;
        let (logits, shape) = self
            .model
            .forward_logits(tokens, Some(&mut session.inner), &mode)
            .map_err(js_err)?;
        Self::build_cpu_forward_js(logits, shape)
    }

    fn build_cpu_sample_js(sample: melatonin_core::SampleResult) -> Result<JsValue, JsValue> {
        let obj = Object::new();
        Reflect::set(
            &obj,
            &JsValue::from_str("tokenId"),
            &JsValue::from_f64(sample.token_id as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("logprob"),
            &JsValue::from_f64(sample.logprob as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("entropy"),
            &JsValue::from_f64(sample.entropy as f64),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topIds"),
            &Uint32Array::from(sample.top_ids.as_slice()),
        )?;
        Reflect::set(
            &obj,
            &JsValue::from_str("topProbs"),
            &Float32Array::from(sample.top_probs.as_slice()),
        )?;
        Reflect::set(&obj, &JsValue::from_str("reads"), &Object::new())?;
        Ok(obj.into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_next(
        &self,
        tokens: &[u32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        return_top_k: usize,
    ) -> Result<JsValue, JsValue> {
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            return_top_k,
        };
        let sample = self
            .model
            .sample_next(tokens, None, params)
            .map_err(js_err)?;
        Self::build_cpu_sample_js(sample)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_next_with_session(
        &self,
        tokens: &[u32],
        session: &mut WasmCpuSession,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        return_top_k: usize,
    ) -> Result<JsValue, JsValue> {
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            return_top_k,
        };
        let sample = self
            .model
            .sample_next(tokens, Some(&mut session.inner), params)
            .map_err(js_err)?;
        Self::build_cpu_sample_js(sample)
    }

    pub fn generate_greedy(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<Uint32Array, JsValue> {
        let generated = self
            .model
            .generate_greedy(prompt, max_new_tokens)
            .map_err(js_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_fast(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        eos_token_ids: Option<Uint32Array>,
        on_token: Option<js_sys::Function>,
    ) -> Result<Uint32Array, JsValue> {
        let opts = FastGenerateOptions {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            eos_token_ids: eos_token_ids.map(|a| a.to_vec()).unwrap_or_default(),
        };
        let mut cb = on_token.map(|f| {
            move |tok: u32| -> bool {
                match f.call1(&JsValue::NULL, &JsValue::from_f64(tok as f64)) {
                    Ok(v) => !matches!(v.as_bool(), Some(false)),
                    Err(_) => false,
                }
            }
        });
        let generated = self
            .model
            .generate_fast(
                prompt,
                None,
                opts,
                cb.as_mut().map(|f| f as &mut dyn FnMut(u32) -> bool),
            )
            .map_err(js_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_fast_with_session(
        &self,
        prompt: &[u32],
        session: &mut WasmCpuSession,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: f64,
        eos_token_ids: Option<Uint32Array>,
        on_token: Option<js_sys::Function>,
    ) -> Result<Uint32Array, JsValue> {
        let opts = FastGenerateOptions {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed: seed as u64,
            eos_token_ids: eos_token_ids.map(|a| a.to_vec()).unwrap_or_default(),
        };
        let mut cb = on_token.map(|f| {
            move |tok: u32| -> bool {
                match f.call1(&JsValue::NULL, &JsValue::from_f64(tok as f64)) {
                    Ok(v) => !matches!(v.as_bool(), Some(false)),
                    Err(_) => false,
                }
            }
        });
        let generated = self
            .model
            .generate_fast(
                prompt,
                Some(&mut session.inner),
                opts,
                cb.as_mut().map(|f| f as &mut dyn FnMut(u32) -> bool),
            )
            .map_err(js_err)?;
        Ok(Uint32Array::from(generated.as_slice()))
    }
}
