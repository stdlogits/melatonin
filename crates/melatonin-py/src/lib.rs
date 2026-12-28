use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use melatonin_core::{
    CustomWgslCall, CustomWorkgroups, FastGenerateOptions, GpuContext, HOOK_FLAG_COLD,
    HOOK_PROGRAM_WIRE_VERSION, HookProgram, LensMatrix, LoadedModel, LogitPenalties, LogitsMode,
    Ops, PatchSource, Phase, PhaseFilter, PositionSpec, PreparedHookProgram, ReadRowForm,
    SaeWeights, SampleParams, Session, Tensor, TopKLogitsOptions, WeightDtype, WriteOp,
    decode_hook_program_wire, encode_hook_program_wire,
};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

mod lens_bundle;

fn to_py_err(e: melatonin_core::MelatoninError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_logits_mode(
    logits: Option<&Bound<'_, PyAny>>,
    return_logits: bool,
    logits_hooked: bool,
) -> PyResult<(LogitsMode, bool)> {
    let Some(obj) = logits else {
        return if return_logits {
            Ok((LogitsMode::All, true))
        } else if logits_hooked {
            Ok((LogitsMode::All, false))
        } else {
            Ok((LogitsMode::None, false))
        };
    };
    if obj.is_none() {
        return if return_logits {
            Ok((LogitsMode::All, true))
        } else if logits_hooked {
            Ok((LogitsMode::All, false))
        } else {
            Ok((LogitsMode::None, false))
        };
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "all" => Ok((LogitsMode::All, true)),
            "last" => Ok((LogitsMode::Last, true)),
            "none" => Ok((LogitsMode::None, false)),
            other => Err(PyValueError::new_err(format!(
                "unknown logits mode '{other}' (expected 'all', 'last', 'none', list[int], or {{'positions': [...]}})"
            ))),
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        if let Some(pos_obj) = dict.get_item("positions")? {
            let positions: Vec<u32> = pos_obj.extract()?;
            return Ok((LogitsMode::Positions(positions), true));
        }
        return Err(PyValueError::new_err(
            "logits dict must contain a 'positions' list of integers",
        ));
    }
    if let Ok(positions) = obj.extract::<Vec<u32>>() {
        return Ok((LogitsMode::Positions(positions), true));
    }
    Err(PyValueError::new_err(
        "logits must be 'all', 'last', 'none', list[int], or {'positions': [...]}",
    ))
}

fn parse_positions(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PositionSpec> {
    let Some(obj) = obj else {
        return Ok(PositionSpec::All);
    };
    if obj.is_none() {
        return Ok(PositionSpec::All);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "all" => Ok(PositionSpec::All),
            "last" => Ok(PositionSpec::Last),
            other => Err(PyValueError::new_err(format!(
                "unknown positions spec '{other}' (expected 'all', 'last', list[int], ('range', s, e), or ('abs', [...]))"
            ))),
        };
    }
    if let Ok(tuple) = obj.cast::<PyTuple>()
        && tuple.len() >= 2
        && let Ok(tag) = tuple.get_item(0)?.extract::<String>()
    {
        match tag.as_str() {
            "range" if tuple.len() == 3 => {
                let start: usize = tuple.get_item(1)?.extract()?;
                let end: usize = tuple.get_item(2)?.extract()?;
                return Ok(PositionSpec::Range { start, end });
            }
            "abs" if tuple.len() == 2 => {
                let idxs: Vec<u32> = tuple.get_item(1)?.extract()?;
                return Ok(PositionSpec::Absolute(idxs));
            }
            "from_abs" if tuple.len() == 2 => {
                let min_pos: usize = tuple.get_item(1)?.extract()?;
                return Ok(PositionSpec::FromAbsolute(min_pos));
            }
            _ => {}
        }
    }
    if let Ok(idxs) = obj.extract::<Vec<u32>>() {
        return Ok(PositionSpec::Indices(idxs));
    }
    Err(PyValueError::new_err(
        "invalid positions spec (expected 'all', 'last', list[int], ('range', start, end), or ('abs', list[int]))",
    ))
}

fn parse_phase(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PhaseFilter> {
    let Some(obj) = obj else {
        return Ok(PhaseFilter::Any);
    };
    if obj.is_none() {
        return Ok(PhaseFilter::Any);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "any" => Ok(PhaseFilter::Any),
            "prefill" => Ok(PhaseFilter::PrefillOnly),
            "decode" => Ok(PhaseFilter::DecodeOnly),
            other => Err(PyValueError::new_err(format!(
                "unknown phase filter '{other}' (expected 'any', 'prefill', 'decode', or ('steps', start, end))"
            ))),
        };
    }
    if let Ok(tuple) = obj.cast::<PyTuple>()
        && tuple.len() == 3
        && let Ok(tag) = tuple.get_item(0)?.extract::<String>()
        && tag == "steps"
    {
        let start: usize = tuple.get_item(1)?.extract()?;
        let end: usize = tuple.get_item(2)?.extract()?;
        return Ok(PhaseFilter::StepRange { start, end });
    }
    Err(PyValueError::new_err("invalid phase filter"))
}

fn extract_f32_array(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<usize>, Vec<f32>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape().to_vec();
        let data = arr.as_array().iter().copied().collect();
        return Ok((shape, data));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let shape = arr.shape().to_vec();
        let data = arr.as_array().iter().map(|&v| v as f32).collect();
        return Ok((shape, data));
    }
    if let Ok(v) = obj.extract::<f32>() {
        return Ok((vec![1], vec![v]));
    }
    if let Ok(v) = obj.extract::<Vec<f32>>() {
        let len = v.len();
        return Ok((vec![len], v));
    }
    Err(PyValueError::new_err(
        "expected float32/float64 numpy array, list[float], or float",
    ))
}

fn vec_to_numpy<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: Vec<f32>,
) -> PyResult<Py<PyArrayDyn<f32>>> {
    let arr = numpy::ndarray::ArrayD::from_shape_vec(shape.to_vec(), data)
        .map_err(|e| PyValueError::new_err(format!("reshape error: {e}")))?;
    Ok(arr.into_pyarray(py).unbind())
}

fn vec_u32_to_numpy<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: Vec<u32>,
) -> PyResult<Py<PyArrayDyn<u32>>> {
    let arr = numpy::ndarray::ArrayD::from_shape_vec(shape.to_vec(), data)
        .map_err(|e| PyValueError::new_err(format!("reshape error: {e}")))?;
    Ok(arr.into_pyarray(py).unbind())
}

/// Pre-uploaded GPU hook program for zero-upload reuse across decode steps.
#[pyclass(name = "PreparedHookProgram")]
#[derive(Clone)]
pub struct PyPreparedHookProgram {
    inner: PreparedHookProgram,
}

fn parse_custom_workgroups(obj: Option<&Bound<'_, PyAny>>) -> PyResult<CustomWorkgroups> {
    let Some(obj) = obj else {
        return Ok(CustomWorkgroups::Auto);
    };
    if obj.is_none() {
        return Ok(CustomWorkgroups::Auto);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.as_str() {
            "auto" => Ok(CustomWorkgroups::Auto),
            "per_row" => Ok(CustomWorkgroups::PerRow),
            other => Err(PyValueError::new_err(format!(
                "unknown workgroups spec '{other}' (expected None, 'auto', 'per_row', or [x, y, z])"
            ))),
        };
    }
    if let Ok(dims) = obj.extract::<[u32; 3]>() {
        return Ok(CustomWorkgroups::Explicit(dims));
    }
    Err(PyValueError::new_err(
        "workgroups must be None, 'auto', 'per_row', or a 3-element [x, y, z] sequence",
    ))
}

fn extract_wire_buffers(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<f32>>> {
    let Some(obj) = obj else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let iter = obj.try_iter()?;
    let mut bufs = Vec::new();
    for item in iter {
        let item = item?;
        let (_, data) = extract_f32_array(&item)?;
        bufs.push(data);
    }
    Ok(bufs)
}

fn parse_custom_uniforms(obj: Option<&Bound<'_, PyAny>>) -> PyResult<[u32; 8]> {
    let Some(obj) = obj else {
        return Ok([0u32; 8]);
    };
    if obj.is_none() {
        return Ok([0u32; 8]);
    }
    let vals: Vec<u32> = obj.extract()?;
    if vals.len() > 8 {
        return Err(PyValueError::new_err(format!(
            "custom_wgsl uniforms accepts at most 8 u32 values, got {}",
            vals.len()
        )));
    }
    let mut out = [0u32; 8];
    out[..vals.len()].copy_from_slice(&vals);
    Ok(out)
}

fn parse_run_phase(phase: &str) -> PyResult<Phase> {
    match phase {
        "prefill" => Ok(Phase::Prefill),
        "decode" => Ok(Phase::Decode),
        other => Err(PyValueError::new_err(format!(
            "unknown phase '{other}' (expected 'prefill' or 'decode')"
        ))),
    }
}

static STANDALONE_OPS: OnceLock<Arc<Ops>> = OnceLock::new();

fn standalone_ops() -> PyResult<&'static Arc<Ops>> {
    if let Some(ops) = STANDALONE_OPS.get() {
        return Ok(ops);
    }
    let ctx = GpuContext::new_blocking().map_err(to_py_err)?;
    let ops = Ops::new(ctx);
    let _ = STANDALONE_OPS.set(ops);
    Ok(STANDALONE_OPS.get().expect("initialized standalone ops"))
}

#[pymethods]
impl PyPreparedHookProgram {
    #[getter]
    fn num_preloaded_buffers(&self) -> usize {
        self.inner.num_preloaded_buffers()
    }

    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.num_actions()
    }

    #[getter]
    fn active(&self) -> Vec<bool> {
        self.inner.active().to_vec()
    }

    #[getter]
    fn state_slots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, &len) in self.inner.state_slots() {
            d.set_item(name, len)?;
        }
        Ok(d)
    }

    fn set_active(&mut self, mask: Vec<bool>) -> PyResult<()> {
        self.inner.set_active(&mask).map_err(to_py_err)
    }

    fn set_action_active(&mut self, action_id: usize, active: bool) -> PyResult<()> {
        self.inner
            .set_action_active(action_id, active)
            .map_err(to_py_err)
    }

    fn set_all_active(&mut self, active: bool) {
        self.inner.set_all_active(active);
    }
}

/// GPU-resident Sparse Autoencoder weights (ReLU or JumpReLU).
#[pyclass(name = "Sae")]
pub struct PySae {
    inner: SaeWeights,
}

#[pymethods]
impl PySae {
    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn has_decoder(&self) -> bool {
        self.inner.has_decoder()
    }

    #[getter]
    fn byte_size(&self) -> u64 {
        self.inner.byte_size()
    }
}

/// GPU-resident `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens matrix.
#[pyclass(name = "LensMatrix")]
#[derive(Clone)]
pub struct PyLensMatrix {
    inner: LensMatrix,
}

#[pymethods]
impl PyLensMatrix {
    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    #[getter]
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    #[getter]
    fn byte_size(&self) -> u64 {
        self.inner.byte_size()
    }
}

/// Opaque GPU-resident activation handle returned by `cache_to_gpu` hooks and passable to `patch_gpu`.
#[pyclass(name = "GpuTensor")]
#[derive(Clone)]
pub struct PyGpuTensor {
    inner: Tensor,
    ctx: Arc<GpuContext>,
}

#[pymethods]
impl PyGpuTensor {
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Py<PyArrayDyn<f32>>> {
        let data = self
            .inner
            .to_vec_f32_blocking(&self.ctx)
            .map_err(to_py_err)?;
        vec_to_numpy(py, self.inner.shape(), data)
    }
}

/// Persistent KV/recurrent cache + GPU hook `StateBank` across prefill and decode steps.
#[pyclass(name = "Session")]
pub struct PySession {
    inner: Session,
    ctx: Arc<GpuContext>,
}

#[pymethods]
impl PySession {
    #[getter]
    fn pos(&self) -> usize {
        self.inner.pos
    }

    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    fn reset(&mut self) {
        self.inner.reset(&self.ctx);
    }

    fn truncate(&mut self, length: usize) -> PyResult<()> {
        self.inner.truncate(&self.ctx, length).map_err(to_py_err)
    }

    fn clear_state(&mut self) {
        self.inner.clear_state();
    }

    fn declare_state(&mut self, name: &str, length: usize) -> PyResult<()> {
        self.inner
            .declare_state(&self.ctx, name, length)
            .map_err(to_py_err)
    }

    fn create_state_zeros(&mut self, name: &str, length: usize) {
        self.inner.state_bank.create_zeros(&self.ctx, name, length);
    }

    fn set_state(&mut self, name: &str, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let (_, data) = extract_f32_array(values)?;
        self.inner
            .state_bank
            .set_f32(&self.ctx, name, &data)
            .map_err(to_py_err)
    }

    fn write_state(&self, name: &str, values: &Bound<'_, PyAny>) -> PyResult<()> {
        let (_, data) = extract_f32_array(values)?;
        self.inner
            .write_state(&self.ctx, name, &data)
            .map_err(to_py_err)
    }

    fn zero_state(&self, name: &str) -> PyResult<()> {
        self.inner.zero_state(&self.ctx, name).map_err(to_py_err)
    }

    fn zero_all_state(&self) {
        self.inner.zero_all_state(&self.ctx);
    }

    fn has_state(&self, name: &str) -> bool {
        self.inner.state_bank.contains(name)
    }

    fn read_state<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Py<PyArrayDyn<f32>>> {
        let t = self
            .inner
            .state_bank
            .get(name)
            .ok_or_else(|| PyValueError::new_err(format!("missing state slot '{name}'")))?;
        let data = t.to_vec_f32_blocking(&self.ctx).map_err(to_py_err)?;
        vec_to_numpy(py, t.shape(), data)
    }
}

/// Runtime hook program attachable to any forward pass or decode loop.
#[pyclass(name = "HookProgram")]
#[derive(Clone, Default)]
pub struct PyHookProgram {
    inner: HookProgram,
}

#[pymethods]
impl PyHookProgram {
    #[new]
    fn new() -> Self {
        Self {
            inner: HookProgram::new(),
        }
    }

    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.action_count()
    }

    fn __len__(&self) -> usize {
        self.inner.action_count()
    }

    #[getter]
    fn state_slots<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, &len) in self.inner.state_slots() {
            d.set_item(name, len)?;
        }
        Ok(d)
    }

    fn declare_state(&mut self, name: &str, length: usize) -> PyResult<()> {
        if length == 0 {
            return Err(PyValueError::new_err(
                "declared state slot length must be >= 1",
            ));
        }
        self.inner.declare_state(name, length);
        Ok(())
    }

    #[staticmethod]
    #[pyo3(signature = (json, buffers=None, gpu_cache=None))]
    fn from_wire(
        json: &str,
        buffers: Option<&Bound<'_, PyAny>>,
        gpu_cache: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let bufs = extract_wire_buffers(buffers)?;
        let slices: Vec<&[f32]> = bufs.iter().map(Vec::as_slice).collect();
        let cache_map = if let Some(dict) = gpu_cache {
            let mut map = HashMap::new();
            for (k, v) in dict.iter() {
                let key: String = k.extract()?;
                let tensor = v.extract::<PyRef<'_, PyGpuTensor>>()?;
                map.insert(key, tensor.inner.clone());
            }
            Some(map)
        } else {
            None
        };
        let inner =
            decode_hook_program_wire(json, &slices, cache_map.as_ref()).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn to_wire<'py>(&self, py: Python<'py>) -> PyResult<(String, Vec<Py<PyArrayDyn<f32>>>)> {
        let (json, bufs) = encode_hook_program_wire(&self.inner).map_err(to_py_err)?;
        let mut py_bufs = Vec::with_capacity(bufs.len());
        for b in bufs {
            let len = b.len();
            py_bufs.push(vec_to_numpy(py, &[len], b)?);
        }
        Ok((json, py_bufs))
    }

    #[pyo3(signature = (site, tag=None, positions=None, phase=None, before_writes=false))]
    fn read(
        &mut self,
        site: &str,
        tag: Option<&str>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
        before_writes: bool,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        if before_writes {
            self.inner
                .read_full_before_writes(site, tag.unwrap_or(site), pos, ph);
        } else {
            self.inner
                .read_full_tagged(site, tag.unwrap_or(site), pos, ph);
        }
        Ok(())
    }

    #[pyo3(signature = (site, indices, unit_width=1, tag=None, positions=None, phase=None, before_writes=false))]
    #[allow(clippy::too_many_arguments)]
    fn read_units(
        &mut self,
        site: &str,
        indices: Vec<u32>,
        unit_width: u32,
        tag: Option<&str>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
        before_writes: bool,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        if before_writes {
            self.inner.read_units_before_writes(
                site,
                tag.unwrap_or(site),
                indices,
                unit_width,
                pos,
                ph,
            );
        } else {
            self.inner
                .read_units(site, tag.unwrap_or(site), indices, unit_width, pos, ph);
        }
        Ok(())
    }

    #[pyo3(signature = (site, slot, positions=None, phase=None, before_writes=false))]
    fn cache_to_gpu(
        &mut self,
        site: &str,
        slot: &str,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
        before_writes: bool,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        if before_writes {
            self.inner.cache_to_gpu_before_writes(site, slot, pos, ph);
        } else {
            self.inner.cache_to_gpu(site, slot, pos, ph);
        }
        Ok(())
    }

    #[pyo3(signature = (site, vector, scale=1.0, positions=None, phase=None))]
    fn add(
        &mut self,
        site: &str,
        vector: &Bound<'_, PyAny>,
        scale: f32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (_, data) = extract_f32_array(vector)?;
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::Add {
                vector: data,
                scale,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, read_rows, write_rows, scale=1.0, positions=None, phase=None))]
    fn project_out(
        &mut self,
        site: &str,
        read_rows: &Bound<'_, PyAny>,
        write_rows: &Bound<'_, PyAny>,
        scale: f32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (r_shape, r_data) = extract_f32_array(read_rows)?;
        let (w_shape, w_data) = extract_f32_array(write_rows)?;
        if r_shape != w_shape {
            return Err(PyValueError::new_err(format!(
                "read_rows shape {r_shape:?} != write_rows shape {w_shape:?}"
            )));
        }
        let (rank, dim) = match r_shape.as_slice() {
            [d] => (1, *d),
            [k, d] => (*k, *d),
            other => {
                return Err(PyValueError::new_err(format!(
                    "read_rows/write_rows must be 1D [D] or 2D [K, D], got {other:?}"
                )));
            }
        };
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::ProjectOut {
                read_rows: r_data,
                write_rows: w_data,
                rank,
                dim,
                scale,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, indices, values, unit_width=1, positions=None, phase=None))]
    fn set_units(
        &mut self,
        site: &str,
        indices: Vec<u32>,
        values: &Bound<'_, PyAny>,
        unit_width: u32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (_, val_data) = extract_f32_array(values)?;
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::SetUnits {
                indices,
                values: val_data,
                unit_width,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, indices, scale, shift, unit_width=1, positions=None, phase=None))]
    #[allow(clippy::too_many_arguments)]
    fn scale_shift_units(
        &mut self,
        site: &str,
        indices: Vec<u32>,
        scale: &Bound<'_, PyAny>,
        shift: &Bound<'_, PyAny>,
        unit_width: u32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (_, scale_data) = extract_f32_array(scale)?;
        let (_, shift_data) = extract_f32_array(shift)?;
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::ScaleShiftUnits {
                indices,
                scale: scale_data,
                shift: shift_data,
                unit_width,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, indices, unit_width=1, positions=None, phase=None))]
    fn mean_ablate_units(
        &mut self,
        site: &str,
        indices: Vec<u32>,
        unit_width: u32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::MeanAblateUnits {
                indices,
                unit_width,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, values, alpha=1.0, positions=None, phase=None))]
    fn patch(
        &mut self,
        site: &str,
        values: &Bound<'_, PyAny>,
        alpha: f32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (shape, data) = extract_f32_array(values)?;
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::Patch {
                source: PatchSource::HostData {
                    values: data,
                    shape,
                },
                alpha,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, tensor, alpha=1.0, positions=None, phase=None))]
    fn patch_gpu(
        &mut self,
        site: &str,
        tensor: &PyGpuTensor,
        alpha: f32,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::Patch {
                source: PatchSource::GpuTensor(tensor.inner.clone()),
                alpha,
            },
            pos,
            ph,
        );
        Ok(())
    }

    #[pyo3(signature = (site, source, entry_point="main", params=None, state_slot=None, workgroups=None, positions=None, phase=None, uniforms=None))]
    #[allow(clippy::too_many_arguments)]
    fn custom_wgsl(
        &mut self,
        site: &str,
        source: &str,
        entry_point: &str,
        params: Option<&Bound<'_, PyAny>>,
        state_slot: Option<String>,
        workgroups: Option<&Bound<'_, PyAny>>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
        uniforms: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let param_vec = match params {
            Some(p) if !p.is_none() => extract_f32_array(p)?.1,
            _ => Vec::new(),
        };
        let u_arr = parse_custom_uniforms(uniforms)?;
        let wg = parse_custom_workgroups(workgroups)?;
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::CustomWgsl {
                source: source.to_owned(),
                entry_point: entry_point.to_owned(),
                params: param_vec,
                uniforms: u_arr,
                state_slot,
                workgroups: wg,
            },
            pos,
            ph,
        );
        Ok(())
    }
}

/// Output of `Model.forward(...)`.
#[pyclass(name = "ForwardOutput")]
pub struct PyForwardOutput {
    #[pyo3(get)]
    logits: Option<Py<PyArrayDyn<f32>>>,
    #[pyo3(get)]
    reads: Py<PyDict>,
    #[pyo3(get)]
    gpu_cache: Py<PyDict>,
}

/// Loaded GPU language model.
#[pyclass(name = "Model")]
pub struct PyModel {
    inner: LoadedModel,
}

fn parse_input_ids(obj: &Bound<'_, PyAny>) -> PyResult<(usize, Vec<u32>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, i64>>() {
        let shape = arr.shape();
        let batch = match shape.len() {
            1 => 1,
            2 => shape[0],
            _ => {
                return Err(PyValueError::new_err(
                    "input_ids must be 1D [T] or 2D [B, T]",
                ));
            }
        };
        let ids: Vec<u32> = arr.as_array().iter().map(|&v| v as u32).collect();
        return Ok((batch, ids));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, u32>>() {
        let shape = arr.shape();
        let batch = match shape.len() {
            1 => 1,
            2 => shape[0],
            _ => {
                return Err(PyValueError::new_err(
                    "input_ids must be 1D [T] or 2D [B, T]",
                ));
            }
        };
        let ids: Vec<u32> = arr.as_array().iter().copied().collect();
        return Ok((batch, ids));
    }
    if let Ok(ids) = obj.extract::<Vec<u32>>() {
        return Ok((1, ids));
    }
    if let Ok(rows) = obj.extract::<Vec<Vec<u32>>>() {
        let batch = rows.len();
        if batch == 0 {
            return Err(PyValueError::new_err("input_ids batch cannot be empty"));
        }
        let seq = rows[0].len();
        let mut flat = Vec::with_capacity(batch * seq);
        for row in rows {
            if row.len() != seq {
                return Err(PyValueError::new_err("ragged batch in input_ids"));
            }
            flat.extend(row);
        }
        return Ok((batch, flat));
    }
    Err(PyValueError::new_err(
        "input_ids must be a 1D/2D list or numpy array of integers",
    ))
}

#[pymethods]
impl PyModel {
    /// Load a model checkpoint directory (`safetensors` or MLC `q4f32_1`).
    ///
    /// When `weight_dtype="f16"`, 2-D linear projection and token embedding/unembedding matrices
    /// are packed as IEEE `f16` (accumulated in `f32`), while 1-D parameters (norms, biases,
    /// DeltaNet `A_log`/`dt_bias`), `wpe.weight`, `conv1d`, per-layer scalars, and 3-D stacked
    /// MoE expert tensors intentionally stay `f32`.
    #[staticmethod]
    #[pyo3(signature = (checkpoint_dir, weight_dtype=None, fast_path=false))]
    fn load(checkpoint_dir: &str, weight_dtype: Option<&str>, fast_path: bool) -> PyResult<Self> {
        let ctx = GpuContext::new_blocking().map_err(to_py_err)?;
        let inner = match weight_dtype {
            None => LoadedModel::load_dir(ctx, checkpoint_dir).map_err(to_py_err)?,
            Some(dt) => {
                let dtype = match dt {
                    "f32" | "F32" => WeightDtype::F32,
                    "f16" | "F16" => WeightDtype::F16,
                    "q4" | "q4f32" | "q4f32_1" | "Q4F32" => WeightDtype::Q4F32,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown weight_dtype '{other}' (expected 'f32', 'f16', or 'q4f32')"
                        )));
                    }
                };
                LoadedModel::load_dir_with_dtype(ctx, checkpoint_dir, dtype).map_err(to_py_err)?
            }
        };
        if fast_path {
            inner.set_fast_path(true);
        }
        Ok(Self { inner })
    }

    #[getter]
    fn fast_path(&self) -> bool {
        self.inner.is_fast_path()
    }

    fn set_fast_path(&self, enabled: bool) {
        self.inner.set_fast_path(enabled);
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let i = self.inner.info();
        let d = PyDict::new(py);
        d.set_item("model_type", &i.model_type)?;
        d.set_item("num_layers", i.num_layers)?;
        d.set_item("hidden_size", i.hidden_size)?;
        d.set_item("intermediate_size", i.intermediate_size)?;
        d.set_item("num_attention_heads", i.num_attention_heads)?;
        d.set_item("num_key_value_heads", i.num_key_value_heads)?;
        d.set_item("head_dim", i.head_dim)?;
        d.set_item("vocab_size", i.vocab_size)?;
        d.set_item("max_position_embeddings", i.max_position_embeddings)?;
        d.set_item(
            "weight_dtype",
            match self.inner.embed_tokens().dtype {
                WeightDtype::F32 => "f32",
                WeightDtype::F16 => "f16",
                WeightDtype::Q4F32 => "q4f32",
            },
        )?;
        d.set_item("adapter_name", &self.inner.ctx().adapter_name)?;
        Ok(d)
    }

    fn site_names(&self) -> Vec<String> {
        self.inner.sites().iter().map(|s| s.name.clone()).collect()
    }

    fn sites<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for s in self.inner.sites() {
            let d = PyDict::new(py);
            d.set_item("name", &s.name)?;
            d.set_item("layer", s.layer)?;
            d.set_item("kind", format!("{:?}", s.kind))?;
            d.set_item("feature_dims", &s.feature_dims)?;
            d.set_item("unit_width", s.unit_width)?;
            d.set_item("description", &s.description)?;
            list.append(d)?;
        }
        Ok(list)
    }

    fn cached_pipeline_count(&self) -> usize {
        self.inner.cached_pipeline_count()
    }

    #[pyo3(signature = (session=None))]
    fn memory_stats<'py>(
        &self,
        py: Python<'py>,
        session: Option<&PySession>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.memory_stats(session.map(|x| &x.inner));
        let d = PyDict::new(py);
        d.set_item("weight_bytes", s.weight_bytes)?;
        d.set_item("session_cache_bytes", s.session_cache_bytes)?;
        d.set_item("pool_allocated_bytes", s.pool_allocated_bytes)?;
        d.set_item("pool_in_use_bytes", s.pool_in_use_bytes)?;
        d.set_item("pool_peak_allocated_bytes", s.pool_peak_allocated_bytes)?;
        d.set_item("pool_peak_in_use_bytes", s.pool_peak_in_use_bytes)?;
        d.set_item("total_peak_gpu_bytes", s.total_peak_gpu_bytes)?;
        Ok(d)
    }

    fn reset_pool_peak(&self) {
        self.inner.reset_pool_peak();
    }

    #[pyo3(signature = (max_seq, batch_size=1))]
    fn new_session(&self, max_seq: usize, batch_size: usize) -> PySession {
        PySession {
            inner: self.inner.new_session(batch_size, max_seq),
            ctx: Arc::clone(self.inner.ctx()),
        }
    }

    #[pyo3(signature = (input_ids, session=None, hooks=None, return_logits=true, logits=None))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        session: Option<&mut PySession>,
        hooks: Option<&Bound<'py, PyAny>>,
        return_logits: bool,
        logits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyForwardOutput> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        let sess = session.map(|s| &mut s.inner);

        let logits_hooked = match hooks {
            Some(obj) if !obj.is_none() => {
                if let Ok(prep) = obj.extract::<PyRef<'_, PyPreparedHookProgram>>() {
                    prep.inner.program().has_site("logits")
                } else if let Ok(prog) = obj.extract::<PyRef<'_, PyHookProgram>>() {
                    prog.inner.has_site("logits")
                } else {
                    false
                }
            }
            _ => false,
        };
        let (logits_mode, want_logits) = parse_logits_mode(logits, return_logits, logits_hooked)?;

        let out = match hooks {
            None => {
                let empty = HookProgram::new();
                self.inner
                    .forward_to_host_blocking(&ids, batch, sess, &empty, &logits_mode, want_logits)
                    .map_err(to_py_err)?
            }
            Some(obj) if obj.is_none() => {
                let empty = HookProgram::new();
                self.inner
                    .forward_to_host_blocking(&ids, batch, sess, &empty, &logits_mode, want_logits)
                    .map_err(to_py_err)?
            }
            Some(obj) => {
                if let Ok(prep) = obj.extract::<PyRef<'_, PyPreparedHookProgram>>() {
                    self.inner
                        .forward_prepared_to_host_blocking(
                            &ids,
                            batch,
                            sess,
                            &prep.inner,
                            &logits_mode,
                            want_logits,
                        )
                        .map_err(to_py_err)?
                        .0
                } else if let Ok(prog) = obj.extract::<PyRef<'_, PyHookProgram>>() {
                    self.inner
                        .forward_to_host_blocking(
                            &ids,
                            batch,
                            sess,
                            &prog.inner,
                            &logits_mode,
                            want_logits,
                        )
                        .map_err(to_py_err)?
                } else {
                    return Err(PyValueError::new_err(
                        "hooks must be HookProgram, PreparedHookProgram, or None",
                    ));
                }
            }
        };

        self.wrap_host_forward_output(py, out, want_logits)
    }

    fn prepare_hooks(&self, hooks: &PyHookProgram) -> PyResult<PyPreparedHookProgram> {
        let inner = self.inner.prepare_hooks(&hooks.inner).map_err(to_py_err)?;
        Ok(PyPreparedHookProgram { inner })
    }

    #[pyo3(signature = (json, buffers=None))]
    fn prepare_hooks_from_wire(
        &self,
        json: &str,
        buffers: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPreparedHookProgram> {
        let bufs = extract_wire_buffers(buffers)?;
        let slices: Vec<&[f32]> = bufs.iter().map(Vec::as_slice).collect();
        let prog = decode_hook_program_wire(json, &slices, None).map_err(to_py_err)?;
        let inner = self.inner.prepare_hooks(&prog).map_err(to_py_err)?;
        Ok(PyPreparedHookProgram { inner })
    }

    #[pyo3(signature = (input_ids, prepared, session=None, return_logits=true, logits=None))]
    fn forward_prepared<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        prepared: &PyPreparedHookProgram,
        session: Option<&mut PySession>,
        return_logits: bool,
        logits: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(PyForwardOutput, usize)> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        let sess = session.map(|s| &mut s.inner);
        let logits_hooked = prepared.inner.program().has_site("logits");
        let (logits_mode, want_logits) = parse_logits_mode(logits, return_logits, logits_hooked)?;
        let (out, uploads) = self
            .inner
            .forward_prepared_to_host_blocking(
                &ids,
                batch,
                sess,
                &prepared.inner,
                &logits_mode,
                want_logits,
            )
            .map_err(to_py_err)?;
        Ok((
            self.wrap_host_forward_output(py, out, want_logits)?,
            uploads,
        ))
    }

    fn create_lens_matrix(&self, matrix: &Bound<'_, PyAny>) -> PyResult<PyLensMatrix> {
        let (shape, data) = extract_f32_array(matrix)?;
        let d = self.inner.info().hidden_size;
        let valid = match shape.as_slice() {
            [r, c] => *r == d && *c == d,
            [l, r, c] => *l > 0 && *r == d && *c == d,
            _ => false,
        };
        if !valid {
            return Err(PyValueError::new_err(format!(
                "lens matrix must have shape [{d}, {d}] or [L, {d}, {d}], got {shape:?}"
            )));
        }
        let inner = self.inner.create_lens_matrix(&data).map_err(to_py_err)?;
        Ok(PyLensMatrix { inner })
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens, hooks=None))]
    fn generate_greedy(
        &self,
        prompt_ids: &Bound<'_, PyAny>,
        max_new_tokens: usize,
        hooks: Option<&PyHookProgram>,
    ) -> PyResult<Vec<u32>> {
        let (batch, ids) = parse_input_ids(prompt_ids)?;
        if batch != 1 {
            return Err(PyValueError::new_err(
                "generate_greedy currently expects batch_size == 1",
            ));
        }
        let empty = HookProgram::new();
        let prog = hooks.map(|h| &h.inner).unwrap_or(&empty);
        self.inner
            .generate_greedy_blocking(&ids, max_new_tokens, prog)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens, *, session=None, temperature=0.0, top_k=64, top_p=1.0, seed=0, eos_token_ids=None))]
    #[allow(clippy::too_many_arguments)]
    fn generate_fast(
        &self,
        prompt_ids: &Bound<'_, PyAny>,
        max_new_tokens: usize,
        session: Option<&mut PySession>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        eos_token_ids: Option<Vec<u32>>,
    ) -> PyResult<Vec<u32>> {
        let (batch, ids) = parse_input_ids(prompt_ids)?;
        if batch != 1 {
            return Err(PyValueError::new_err(
                "generate_fast currently expects batch_size == 1",
            ));
        }
        let opts = FastGenerateOptions {
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
            eos_token_ids: eos_token_ids.unwrap_or_default(),
        };
        self.inner
            .generate_fast_blocking(&ids, session.map(|s| &mut s.inner), opts)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (vectors, lens_matrix=None, top_k=10, probe_token_ids=None, lens_layer=0))]
    fn lens_read<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'py, PyAny>,
        lens_matrix: Option<&Bound<'py, PyAny>>,
        top_k: usize,
        probe_token_ids: Option<Vec<u32>>,
        lens_layer: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (v_shape, v_data) = extract_f32_array(vectors)?;
        let d = self.inner.info().hidden_size;
        let n_rows = match v_shape.as_slice() {
            [dim] if *dim == d => 1,
            [n, dim] if *dim == d => *n,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "vectors must have shape [d] or [N, d] with d={d}, got {v_shape:?}"
                )));
            }
        };
        let probes = probe_token_ids.unwrap_or_default();
        let res = match lens_matrix {
            Some(m) if !m.is_none() => {
                if let Ok(resident) = m.extract::<PyRef<'_, PyLensMatrix>>() {
                    let mat = resident.inner.layer(lens_layer).map_err(to_py_err)?;
                    self.inner
                        .lens_read_with_matrix_blocking(&v_data, n_rows, Some(mat), top_k, &probes)
                        .map_err(to_py_err)?
                } else {
                    let mat_data = extract_f32_array(m)?.1;
                    self.inner
                        .lens_read_blocking(&v_data, n_rows, Some(&mat_data), top_k, &probes)
                        .map_err(to_py_err)?
                }
            }
            _ => self
                .inner
                .lens_read_with_matrix_blocking(&v_data, n_rows, None, top_k, &probes)
                .map_err(to_py_err)?,
        };
        let dict = PyDict::new(py);
        dict.set_item(
            "top_ids",
            vec_u32_to_numpy(py, &[res.n_rows, res.top_k], res.top_ids)?,
        )?;
        dict.set_item(
            "top_probs",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.top_probs)?,
        )?;
        dict.set_item(
            "probe_probs",
            vec_to_numpy(py, &[res.n_rows, probes.len()], res.probe_probs)?,
        )?;
        dict.set_item("logsumexp", vec_to_numpy(py, &[res.n_rows], res.logsumexp)?)?;
        Ok(dict)
    }

    /// Multi-layer GPU R-lens / logit-lens read over `[L, d_model]` rows and per-layer resident
    /// lens matrices in a single GPU submission and single readback, with optional exact
    /// full-vocabulary aggregate `strength(v) = mean_l p_l(v)`.
    #[pyo3(signature = (vectors, lens_matrices=None, lens_layers=None, top_k=10, probe_token_ids=None, aggregate_top_w=None))]
    #[allow(clippy::too_many_arguments)]
    fn lens_read_layers<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'py, PyAny>,
        lens_matrices: Option<&Bound<'py, PyAny>>,
        lens_layers: Option<Vec<usize>>,
        top_k: usize,
        probe_token_ids: Option<Vec<u32>>,
        aggregate_top_w: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (v_shape, v_data) = extract_f32_array(vectors)?;
        let d = self.inner.info().hidden_size;
        let n_layers = match v_shape.as_slice() {
            [dim] if *dim == d => 1,
            [l, dim] if *dim == d => *l,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "vectors must have shape [d] or [L, d] with d={d}, got {v_shape:?}"
                )));
            }
        };
        let probes = probe_token_ids.unwrap_or_default();

        // Collect owned Matrix clones (cheap Arc clones) so we can pass `&[Option<&Matrix>]`.
        let mut owned: Vec<Option<melatonin_core::Matrix>> = Vec::new();
        if let Some(m) = lens_matrices
            && !m.is_none()
        {
            if let Ok(resident) = m.extract::<PyRef<'_, PyLensMatrix>>() {
                if let Some(ref ll) = lens_layers {
                    if ll.len() != n_layers {
                        return Err(PyValueError::new_err(format!(
                            "lens_layers len {} != n_layers {n_layers}",
                            ll.len()
                        )));
                    }
                    for &idx in ll {
                        owned.push(Some(resident.inner.layer(idx).map_err(to_py_err)?.clone()));
                    }
                } else {
                    for l in 0..n_layers {
                        owned.push(Some(resident.inner.layer(l).map_err(to_py_err)?.clone()));
                    }
                }
            } else if let Ok(seq) = m.extract::<Vec<Option<PyRef<'_, PyLensMatrix>>>>() {
                if seq.len() != n_layers {
                    return Err(PyValueError::new_err(format!(
                        "lens_matrices list len {} != n_layers {n_layers}",
                        seq.len()
                    )));
                }
                if let Some(ref ll) = lens_layers
                    && ll.len() != n_layers
                {
                    return Err(PyValueError::new_err(format!(
                        "lens_layers len {} != n_layers {n_layers}",
                        ll.len()
                    )));
                }
                for (l, item) in seq.iter().enumerate() {
                    match item {
                        Some(resident) => {
                            let idx = lens_layers.as_ref().map_or(0, |ll| ll[l]);
                            owned.push(Some(resident.inner.layer(idx).map_err(to_py_err)?.clone()));
                        }
                        None => owned.push(None),
                    }
                }
            } else {
                // Accept a stacked [L, d, d] numpy array directly
                let (m_shape, m_data) = extract_f32_array(m)?;
                if m_shape.as_slice() != [n_layers, d, d] {
                    return Err(PyValueError::new_err(format!(
                        "lens_matrices array must have shape [{n_layers}, {d}, {d}], got {m_shape:?}"
                    )));
                }
                let stacked = self.inner.create_lens_matrix(&m_data).map_err(to_py_err)?;
                for l in 0..n_layers {
                    owned.push(Some(stacked.layer(l).map_err(to_py_err)?.clone()));
                }
            }
        }
        let refs: Vec<Option<&melatonin_core::Matrix>> = owned.iter().map(|m| m.as_ref()).collect();
        let res = self
            .inner
            .lens_read_layers_blocking(&v_data, n_layers, &refs, top_k, &probes, aggregate_top_w)
            .map_err(to_py_err)?;

        let dict = PyDict::new(py);
        dict.set_item(
            "top_ids",
            vec_u32_to_numpy(py, &[res.n_layers, res.top_k], res.top_ids)?,
        )?;
        dict.set_item(
            "top_probs",
            vec_to_numpy(py, &[res.n_layers, res.top_k], res.top_probs)?,
        )?;
        dict.set_item(
            "probe_probs",
            vec_to_numpy(py, &[res.n_layers, probes.len()], res.probe_probs)?,
        )?;
        dict.set_item(
            "logsumexp",
            vec_to_numpy(py, &[res.n_layers], res.logsumexp)?,
        )?;
        if let Some(agg) = res.aggregate {
            let agg_dict = PyDict::new(py);
            agg_dict.set_item("ids", vec_u32_to_numpy(py, &[agg.top_w], agg.ids)?)?;
            agg_dict.set_item("strengths", vec_to_numpy(py, &[agg.top_w], agg.strengths)?)?;
            agg_dict.set_item(
                "per_layer_probs",
                vec_to_numpy(py, &[agg.top_w, agg.n_layers], agg.per_layer_probs)?,
            )?;
            dict.set_item("aggregate", agg_dict)?;
        } else {
            dict.set_item("aggregate", py.None())?;
        }
        Ok(dict)
    }

    /// S-lens footprint read across `[N, d_model]` residual vectors.
    ///
    /// `k_matrix` is row-major `[d_embed, d_resid]` (`[d_model, d_model]`) and is applied as
    /// `u = (h - neutral_mean) @ k_matrix.T` (row `j` produces embedding coordinate `u[j]`).
    /// Transpose first if your matrix is stored in `[d_resid, d_embed]` layout for `(h - mu) @ K`.
    #[pyo3(signature = (vectors, mean_e, k_matrix=None, neutral_mean=None, cov_e=None, var_u=None, mask_ids=None, top_k=10, probe_token_ids=None, k_layer=0))]
    #[allow(clippy::too_many_arguments)]
    fn s_lens_footprint<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'py, PyAny>,
        mean_e: &Bound<'py, PyAny>,
        k_matrix: Option<&Bound<'py, PyAny>>,
        neutral_mean: Option<&Bound<'py, PyAny>>,
        cov_e: Option<&Bound<'py, PyAny>>,
        var_u: Option<&Bound<'py, PyAny>>,
        mask_ids: Option<Vec<u32>>,
        top_k: usize,
        probe_token_ids: Option<Vec<u32>>,
        k_layer: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (v_shape, v_data) = extract_f32_array(vectors)?;
        let d = self.inner.info().hidden_size;
        let n_rows = match v_shape.as_slice() {
            [dim] if *dim == d => 1,
            [n, dim] if *dim == d => *n,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "vectors must have shape [d] or [N, d] with d={d}, got {v_shape:?}"
                )));
            }
        };
        let (_, me_data) = extract_f32_array(mean_e)?;
        let nm = match neutral_mean {
            Some(m) if !m.is_none() => Some(extract_f32_array(m)?.1),
            _ => None,
        };
        let ce = match cov_e {
            Some(m) if !m.is_none() => Some(extract_f32_array(m)?.1),
            _ => None,
        };
        let vu = match var_u {
            Some(m) if !m.is_none() => Some(extract_f32_array(m)?.1),
            _ => None,
        };
        let masks = mask_ids.unwrap_or_default();
        let probes = probe_token_ids.unwrap_or_default();
        let res = match k_matrix {
            Some(m) if !m.is_none() => {
                if let Ok(resident) = m.extract::<PyRef<'_, PyLensMatrix>>() {
                    let mat = resident.inner.layer(k_layer).map_err(to_py_err)?;
                    self.inner
                        .s_lens_footprint_with_matrix_blocking(
                            &v_data,
                            n_rows,
                            Some(mat),
                            nm.as_deref(),
                            &me_data,
                            ce.as_deref(),
                            vu.as_deref(),
                            &masks,
                            top_k,
                            &probes,
                        )
                        .map_err(to_py_err)?
                } else {
                    let km = extract_f32_array(m)?.1;
                    self.inner
                        .s_lens_footprint_blocking(
                            &v_data,
                            n_rows,
                            Some(&km),
                            nm.as_deref(),
                            &me_data,
                            ce.as_deref(),
                            vu.as_deref(),
                            &masks,
                            top_k,
                            &probes,
                        )
                        .map_err(to_py_err)?
                }
            }
            _ => self
                .inner
                .s_lens_footprint_with_matrix_blocking(
                    &v_data,
                    n_rows,
                    None,
                    nm.as_deref(),
                    &me_data,
                    ce.as_deref(),
                    vu.as_deref(),
                    &masks,
                    top_k,
                    &probes,
                )
                .map_err(to_py_err)?,
        };
        let dict = PyDict::new(py);
        dict.set_item(
            "top_ids",
            vec_u32_to_numpy(py, &[res.n_rows, res.top_k], res.top_ids)?,
        )?;
        dict.set_item(
            "top_scores",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.top_scores)?,
        )?;
        dict.set_item(
            "probe_scores",
            vec_to_numpy(py, &[res.n_rows, probes.len()], res.probe_scores)?,
        )?;
        Ok(dict)
    }

    /// Create a GPU-resident Sparse Autoencoder (ReLU or JumpReLU).
    ///
    /// - `w_dec`: optional `[d_model, n_features]` decoder weight matrix. Omit (`None`) to create
    ///   an encoder-only SAE (halves GPU memory; `sae_encode` / `sae_encode_topk` work identically,
    ///   `b_dec` still centers inputs when `subtract_b_dec=True`, and `sae_decode` raises an error).
    /// - `max_act`: optional `[n_features]` per-feature scale. When provided, `sae_encode` and
    ///   `sae_encode_topk` divide every post-activation value by `max(max_act[j], 1e-30)`. Omit
    ///   (`None`) to return raw unnormalized activations (matching native drowse's SAE readout).
    #[pyo3(signature = (w_enc, b_enc, w_dec=None, b_dec=None, threshold=None, max_act=None, subtract_b_dec=false))]
    #[allow(clippy::too_many_arguments)]
    fn create_sae(
        &self,
        w_enc: &Bound<'_, PyAny>,
        b_enc: &Bound<'_, PyAny>,
        w_dec: Option<&Bound<'_, PyAny>>,
        b_dec: Option<&Bound<'_, PyAny>>,
        threshold: Option<&Bound<'_, PyAny>>,
        max_act: Option<&Bound<'_, PyAny>>,
        subtract_b_dec: bool,
    ) -> PyResult<PySae> {
        let (we_shape, we_data) = extract_f32_array(w_enc)?;
        if we_shape.len() != 2 {
            return Err(PyValueError::new_err(
                "w_enc must be 2D [n_features, d_model]",
            ));
        }
        let (n_features, d_model) = (we_shape[0], we_shape[1]);
        let (_, be_data) = extract_f32_array(b_enc)?;
        let wd = match w_dec {
            Some(x) if !x.is_none() => Some(extract_f32_array(x)?.1),
            _ => None,
        };
        let bd = match b_dec {
            Some(x) if !x.is_none() => Some(extract_f32_array(x)?.1),
            _ => None,
        };
        let th = match threshold {
            Some(x) if !x.is_none() => Some(extract_f32_array(x)?.1),
            _ => None,
        };
        let ma = match max_act {
            Some(x) if !x.is_none() => Some(extract_f32_array(x)?.1),
            _ => None,
        };
        let inner = SaeWeights::from_f32(
            self.inner.ctx(),
            d_model,
            n_features,
            &we_data,
            &be_data,
            wd.as_deref(),
            bd.as_deref(),
            th.as_deref(),
            ma.as_deref(),
            subtract_b_dec,
        )
        .map_err(to_py_err)?;
        Ok(PySae { inner })
    }

    fn sae_encode<'py>(
        &self,
        py: Python<'py>,
        sae: &PySae,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (shape, data) = extract_f32_array(x)?;
        let d = sae.inner.d_model();
        let n_rows = data.len() / d.max(1);
        let acts = self
            .inner
            .sae_encode_blocking(&sae.inner, &data, n_rows)
            .map_err(to_py_err)?;
        let mut out_shape = shape;
        if let Some(last) = out_shape.last_mut() {
            *last = sae.inner.n_features();
        }
        vec_to_numpy(py, &out_shape, acts)
    }

    fn sae_encode_topk<'py>(
        &self,
        py: Python<'py>,
        sae: &PySae,
        x: &Bound<'py, PyAny>,
        top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (_, data) = extract_f32_array(x)?;
        let d = sae.inner.d_model();
        let n_rows = data.len() / d.max(1);
        let res = self
            .inner
            .sae_encode_topk_blocking(&sae.inner, &data, n_rows, top_k)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item(
            "ids",
            vec_u32_to_numpy(py, &[res.n_rows, res.top_k], res.ids)?,
        )?;
        dict.set_item(
            "acts",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.acts)?,
        )?;
        Ok(dict)
    }

    fn sae_decode<'py>(
        &self,
        py: Python<'py>,
        sae: &PySae,
        acts: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (shape, data) = extract_f32_array(acts)?;
        let f = sae.inner.n_features();
        let n_rows = data.len() / f.max(1);
        let recon = self
            .inner
            .sae_decode_blocking(&sae.inner, &data, n_rows)
            .map_err(to_py_err)?;
        let mut out_shape = shape;
        if let Some(last) = out_shape.last_mut() {
            *last = sae.inner.d_model();
        }
        vec_to_numpy(py, &out_shape, recon)
    }

    #[pyo3(signature = (acts, scale_pos, scale_neg=None, top_k=16))]
    fn top_units<'py>(
        &self,
        py: Python<'py>,
        acts: &Bound<'py, PyAny>,
        scale_pos: &Bound<'py, PyAny>,
        scale_neg: Option<&Bound<'py, PyAny>>,
        top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (a_shape, a_data) = extract_f32_array(acts)?;
        let (_, sp_data) = extract_f32_array(scale_pos)?;
        let sn_data = match scale_neg {
            Some(x) if !x.is_none() => Some(extract_f32_array(x)?.1),
            _ => None,
        };
        let n_units = sp_data.len();
        if a_shape.last().copied().unwrap_or(0) != n_units {
            return Err(PyValueError::new_err(format!(
                "acts trailing dim {:?} != scale_pos len {n_units}",
                a_shape.last()
            )));
        }
        let n_rows = a_data.len() / n_units.max(1);
        let res = self
            .inner
            .top_units_blocking(&a_data, n_rows, &sp_data, sn_data.as_deref(), top_k)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item(
            "pos_ids",
            vec_u32_to_numpy(py, &[res.n_rows, res.top_k], res.pos_ids)?,
        )?;
        dict.set_item(
            "pos_scores",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.pos_scores)?,
        )?;
        dict.set_item(
            "pos_raw",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.pos_raw)?,
        )?;
        dict.set_item(
            "neg_ids",
            vec_u32_to_numpy(py, &[res.n_rows, res.top_k], res.neg_ids)?,
        )?;
        dict.set_item(
            "neg_scores",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.neg_scores)?,
        )?;
        dict.set_item(
            "neg_raw",
            vec_to_numpy(py, &[res.n_rows, res.top_k], res.neg_raw)?,
        )?;
        Ok(dict)
    }

    #[pyo3(signature = (input_ids, layer, heads=None, positions=None, session=None))]
    fn attn_rows<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        layer: usize,
        heads: Option<Vec<u32>>,
        positions: Option<Vec<u32>>,
        session: Option<&mut PySession>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        let sess = session.map(|s| &mut s.inner);
        let h = heads.unwrap_or_default();
        let p = positions.unwrap_or_default();
        let (shape, data) = self
            .inner
            .read_attn_rows_blocking(&ids, batch, sess, layer, &h, &p)
            .map_err(to_py_err)?;
        vec_to_numpy(py, &shape, data)
    }

    fn embed_rows<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let d = self.inner.info().hidden_size;
        let n = token_ids.len();
        let data = self
            .inner
            .embed_rows_blocking(&token_ids)
            .map_err(to_py_err)?;
        vec_to_numpy(py, &[n, d], data)
    }

    fn unembed_rows<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let d = self.inner.info().hidden_size;
        let n = token_ids.len();
        let data = self
            .inner
            .unembed_rows_blocking(&token_ids)
            .map_err(to_py_err)?;
        vec_to_numpy(py, &[n, d], data)
    }

    fn neuron_weights<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        neuron_ids: Vec<u32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = neuron_ids.len();
        let w = self
            .inner
            .neuron_weights_blocking(layer, &neuron_ids)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        if let Some(g) = w.gate {
            dict.set_item("gate", vec_to_numpy(py, &[n, w.d_model], g)?)?;
        } else {
            dict.set_item("gate", py.None())?;
        }
        dict.set_item("up", vec_to_numpy(py, &[n, w.d_model], w.up)?)?;
        dict.set_item("down", vec_to_numpy(py, &[n, w.d_model], w.down)?)?;
        Ok(dict)
    }

    fn neuron_write_dots<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        vectors: &Bound<'py, PyAny>,
        neuron_ids: Vec<u32>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (_, vectors) = extract_f32_array(vectors)?;
        let d_model = self.inner.info().hidden_size;
        let m = vectors.len() / d_model.max(1);
        let dots = self
            .inner
            .neuron_write_dots_blocking(layer, &vectors, &neuron_ids)
            .map_err(to_py_err)?;
        vec_to_numpy(py, &[m, neuron_ids.len()], dots)
    }

    /// Dots of `vectors [m, d]` with the read rows of `neuron_ids` at `layer`: `[parts, m, n]`, the
    /// parts gate then up (an ungated MLP's up alone). With `gain [d]` a row is taken as the norm
    /// before the MLP reads it (`centred` under a LayerNorm), with `unit` at unit length.
    #[pyo3(signature = (layer, vectors, neuron_ids, gain=None, centred=false, unit=false))]
    #[allow(clippy::too_many_arguments)]
    fn neuron_read_dots<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        vectors: &Bound<'py, PyAny>,
        neuron_ids: Vec<u32>,
        gain: Option<&Bound<'py, PyAny>>,
        centred: bool,
        unit: bool,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (_, vectors) = extract_f32_array(vectors)?;
        let gain = gain.map(extract_f32_array).transpose()?.map(|(_, g)| g);
        let d_model = self.inner.info().hidden_size;
        let m = vectors.len() / d_model.max(1);
        let form = ReadRowForm {
            gain: gain.as_deref(),
            centred,
            unit,
        };
        let dots = self
            .inner
            .neuron_read_dots_blocking(layer, &vectors, &neuron_ids, form)
            .map_err(to_py_err)?;
        let n = neuron_ids.len();
        let parts = dots.len() / (m * n).max(1);
        vec_to_numpy(py, &[parts, m, n], dots)
    }

    /// Dots of `vectors [m, d]` with each head's `head_dim` columns of `o_proj` at `layer`:
    /// `[m, len(head_ids) · head_dim]`.
    fn head_write_dots<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        vectors: &Bound<'py, PyAny>,
        head_ids: Vec<u32>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (_, vectors) = extract_f32_array(vectors)?;
        let d_model = self.inner.info().hidden_size;
        let m = vectors.len() / d_model.max(1);
        let dots = self
            .inner
            .head_write_dots_blocking(layer, &vectors, &head_ids)
            .map_err(to_py_err)?;
        let width = dots.len() / m.max(1);
        vec_to_numpy(py, &[m, width], dots)
    }

    /// Rows `[c, m, d]` through resident lens matrices, one entry of `lens_matrices` per block
    /// (`None` passes its rows through): `x @ M`, or with `transpose` `x @ Mᵀ`. Returns the
    /// input's shape. `lens_layers` picks each entry's plane in a stacked matrix (default 0).
    #[pyo3(signature = (vectors, lens_matrices, transpose, lens_layers=None))]
    fn lens_transport<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'py, PyAny>,
        lens_matrices: Vec<Option<PyRef<'py, PyLensMatrix>>>,
        transpose: bool,
        lens_layers: Option<Vec<usize>>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let (shape, data) = extract_f32_array(vectors)?;
        if let Some(ll) = &lens_layers
            && ll.len() != lens_matrices.len()
        {
            return Err(PyValueError::new_err(format!(
                "lens_layers len {} != lens_matrices len {}",
                ll.len(),
                lens_matrices.len()
            )));
        }
        let mut owned: Vec<Option<melatonin_core::Matrix>> =
            Vec::with_capacity(lens_matrices.len());
        for (b, entry) in lens_matrices.iter().enumerate() {
            let plane = lens_layers.as_ref().map_or(0, |ll| ll[b]);
            owned.push(match entry {
                Some(resident) => Some(resident.inner.layer(plane).map_err(to_py_err)?.clone()),
                None => None,
            });
        }
        let refs: Vec<Option<&melatonin_core::Matrix>> = owned.iter().map(Option::as_ref).collect();
        let out = self
            .inner
            .lens_transport_blocking(&data, &refs, transpose)
            .map_err(to_py_err)?;
        vec_to_numpy(py, &shape, out)
    }

    fn head_weights<'py>(
        &self,
        py: Python<'py>,
        layer: usize,
        head_ids: Vec<u32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = head_ids.len();
        let w = self
            .inner
            .head_weights_blocking(layer, &head_ids)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("q", vec_to_numpy(py, &[n, w.key_dim, w.d_model], w.q)?)?;
        dict.set_item("k", vec_to_numpy(py, &[n, w.key_dim, w.d_model], w.k)?)?;
        dict.set_item("v", vec_to_numpy(py, &[n, w.head_dim, w.d_model], w.v)?)?;
        dict.set_item("o", vec_to_numpy(py, &[n, w.head_dim, w.d_model], w.o)?)?;
        if !w.qk_map.is_empty() {
            let maps = vec_to_numpy(py, &[n, w.key_dim, w.key_dim], w.qk_map)?;
            dict.set_item("qk_map", maps)?;
        }
        Ok(dict)
    }

    fn norm_sites(&self) -> Vec<String> {
        self.inner.norm_sites()
    }

    fn norm_weights<'py>(&self, py: Python<'py>, site: &str) -> PyResult<Bound<'py, PyDict>> {
        let nw = self.inner.norm_weights_blocking(site).map_err(to_py_err)?;
        let n = nw.weight.len();
        let dict = PyDict::new(py);
        dict.set_item("kind", nw.kind.as_str())?;
        dict.set_item("weight", vec_to_numpy(py, &[n], nw.weight)?)?;
        if let Some(b) = nw.bias {
            let bn = b.len();
            dict.set_item("bias", vec_to_numpy(py, &[bn], b)?)?;
        } else {
            dict.set_item("bias", py.None())?;
        }
        dict.set_item("eps", nw.eps)?;
        Ok(dict)
    }

    #[pyo3(signature = (logits_row, k, *, bias=None, penalties=None))]
    fn top_k<'py>(
        &self,
        py: Python<'py>,
        logits_row: &Bound<'py, PyAny>,
        k: usize,
        bias: Option<&Bound<'py, PyAny>>,
        penalties: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = parse_top_k_options(bias, penalties)?;
        let res = if let Ok(gpu_t) = logits_row.extract::<PyRef<'_, PyGpuTensor>>() {
            self.inner
                .ops()
                .top_k_logits_blocking(&gpu_t.inner, k, &opts)
                .map_err(to_py_err)?
        } else {
            let (shape, data) = extract_f32_array(logits_row)?;
            let t = Tensor::from_f32_slice(self.inner.ctx(), "py-topk-in", shape, &data)
                .map_err(to_py_err)?;
            self.inner
                .ops()
                .top_k_logits_blocking(&t, k, &opts)
                .map_err(to_py_err)?
        };
        let n = res.ids.len();
        let dict = PyDict::new(py);
        dict.set_item("ids", vec_u32_to_numpy(py, &[n], res.ids)?)?;
        dict.set_item("logits", vec_to_numpy(py, &[n], res.logits)?)?;
        Ok(dict)
    }

    #[pyo3(signature = (input_ids, k, *, session=None, hooks=None, bias=None, penalties=None))]
    #[allow(clippy::too_many_arguments)]
    fn forward_top_k<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        k: usize,
        session: Option<&mut PySession>,
        hooks: Option<&Bound<'py, PyAny>>,
        bias: Option<&Bound<'py, PyAny>>,
        penalties: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        if batch != 1 {
            return Err(PyValueError::new_err(
                "forward_top_k expects batch_size == 1",
            ));
        }
        let sess = session.map(|s| &mut s.inner);
        let opts = parse_top_k_options(bias, penalties)?;
        let empty = HookProgram::new();
        let (topk, out) = match hooks {
            None => self
                .inner
                .forward_top_k_blocking(&ids, sess, &empty, None, k, &opts)
                .map_err(to_py_err)?,
            Some(obj) if obj.is_none() => self
                .inner
                .forward_top_k_blocking(&ids, sess, &empty, None, k, &opts)
                .map_err(to_py_err)?,
            Some(obj) => {
                if let Ok(prep) = obj.extract::<PyRef<'_, PyPreparedHookProgram>>() {
                    self.inner
                        .forward_top_k_blocking(&ids, sess, &empty, Some(&prep.inner), k, &opts)
                        .map_err(to_py_err)?
                } else if let Ok(prog) = obj.extract::<PyRef<'_, PyHookProgram>>() {
                    self.inner
                        .forward_top_k_blocking(&ids, sess, &prog.inner, None, k, &opts)
                        .map_err(to_py_err)?
                } else {
                    return Err(PyValueError::new_err(
                        "hooks must be HookProgram, PreparedHookProgram, or None",
                    ));
                }
            }
        };
        let reads_dict = PyDict::new(py);
        for (tag, res) in out.reads {
            reads_dict.set_item(tag, vec_to_numpy(py, &res.shape, res.data)?)?;
        }
        let n = topk.ids.len();
        let dict = PyDict::new(py);
        dict.set_item("ids", vec_u32_to_numpy(py, &[n], topk.ids)?)?;
        dict.set_item("logits", vec_to_numpy(py, &[n], topk.logits)?)?;
        dict.set_item("reads", reads_dict)?;
        Ok(dict)
    }

    #[pyo3(signature = (input_ids, session=None, hooks=None, temperature=1.0, top_k=64, top_p=1.0, seed=0, return_top_k=8))]
    #[allow(clippy::too_many_arguments)]
    fn sample_next<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        session: Option<&mut PySession>,
        hooks: Option<&Bound<'py, PyAny>>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        return_top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        if batch != 1 {
            return Err(PyValueError::new_err("sample_next expects batch_size == 1"));
        }
        let sess = session.map(|s| &mut s.inner);
        let params = SampleParams {
            temperature,
            top_k,
            top_p,
            seed,
            return_top_k,
        };
        let empty = HookProgram::new();
        let (sample, out) = match hooks {
            None => self
                .inner
                .sample_next_blocking(&ids, sess, &empty, None, params)
                .map_err(to_py_err)?,
            Some(obj) if obj.is_none() => self
                .inner
                .sample_next_blocking(&ids, sess, &empty, None, params)
                .map_err(to_py_err)?,
            Some(obj) => {
                if let Ok(prep) = obj.extract::<PyRef<'_, PyPreparedHookProgram>>() {
                    self.inner
                        .sample_next_blocking(&ids, sess, &empty, Some(&prep.inner), params)
                        .map_err(to_py_err)?
                } else if let Ok(prog) = obj.extract::<PyRef<'_, PyHookProgram>>() {
                    self.inner
                        .sample_next_blocking(&ids, sess, &prog.inner, None, params)
                        .map_err(to_py_err)?
                } else {
                    return Err(PyValueError::new_err(
                        "hooks must be HookProgram, PreparedHookProgram, or None",
                    ));
                }
            }
        };
        let reads_dict = PyDict::new(py);
        for (tag, res) in out.reads {
            reads_dict.set_item(tag, vec_to_numpy(py, &res.shape, res.data)?)?;
        }
        let dict = PyDict::new(py);
        dict.set_item("token_id", sample.token_id)?;
        dict.set_item("logprob", sample.logprob)?;
        dict.set_item("entropy", sample.entropy)?;
        dict.set_item("top_ids", sample.top_ids)?;
        dict.set_item("top_probs", sample.top_probs)?;
        dict.set_item("reads", reads_dict)?;
        Ok(dict)
    }
}

impl PyModel {
    fn wrap_host_forward_output<'py>(
        &self,
        py: Python<'py>,
        out: melatonin_core::HostForwardOutput,
        return_logits: bool,
    ) -> PyResult<PyForwardOutput> {
        let logits = if return_logits {
            Some(vec_to_numpy(py, &out.logits_shape, out.logits)?)
        } else {
            None
        };

        let reads_dict = PyDict::new(py);
        for (tag, res) in out.reads {
            let arr = vec_to_numpy(py, &res.shape, res.data)?;
            reads_dict.set_item(tag, arr)?;
        }

        let gpu_cache_dict = PyDict::new(py);
        let ctx = Arc::clone(self.inner.ctx());
        let cache_entries: HashMap<String, Tensor> = out.gpu_cache;
        for (slot, tensor) in cache_entries {
            let py_t = Py::new(
                py,
                PyGpuTensor {
                    inner: tensor,
                    ctx: Arc::clone(&ctx),
                },
            )?;
            gpu_cache_dict.set_item(slot, py_t)?;
        }

        Ok(PyForwardOutput {
            logits,
            reads: reads_dict.unbind(),
            gpu_cache: gpu_cache_dict.unbind(),
        })
    }
}

type PyF32Array = Py<PyArrayDyn<f32>>;

/// Dispatch a `CustomWgsl` kernel directly on a `[rows, d]` or `[batch, seq_len, d]` float32 array
/// without loading a model. Returns `(result_array, state_array_or_None)`.
#[pyfunction]
#[pyo3(signature = (source, data, *, entry_point="main", params=None, uniforms=None, state=None, positions=None, workgroups=None, pos_offset=0, phase="prefill", step=0, cold=None))]
#[allow(clippy::too_many_arguments)]
fn run_custom_wgsl<'py>(
    py: Python<'py>,
    source: &str,
    data: &Bound<'_, PyAny>,
    entry_point: &str,
    params: Option<&Bound<'_, PyAny>>,
    uniforms: Option<&Bound<'_, PyAny>>,
    state: Option<&Bound<'_, PyAny>>,
    positions: Option<&Bound<'_, PyAny>>,
    workgroups: Option<&Bound<'_, PyAny>>,
    pos_offset: usize,
    phase: &str,
    step: usize,
    cold: Option<bool>,
) -> PyResult<(PyF32Array, Option<PyF32Array>)> {
    let (data_shape, data_vec) = extract_f32_array(data)?;
    let param_vec = match params {
        Some(p) if !p.is_none() => extract_f32_array(p)?.1,
        _ => Vec::new(),
    };
    let u_arr = parse_custom_uniforms(uniforms)?;
    let state_in = match state {
        Some(s) if !s.is_none() => Some(extract_f32_array(s)?),
        _ => None,
    };
    let pos = parse_positions(positions)?;
    let wg = parse_custom_workgroups(workgroups)?;
    let run_phase = parse_run_phase(phase)?;

    let ops = standalone_ops()?;
    let out = ops
        .run_custom_wgsl_blocking(CustomWgslCall {
            source,
            entry_point,
            data: &data_vec,
            shape: &data_shape,
            params: &param_vec,
            uniforms: u_arr,
            state: state_in.as_ref().map(|(_, v)| v.as_slice()),
            positions: pos,
            workgroups: wg,
            pos_offset,
            phase: run_phase,
            step,
            cold,
        })
        .map_err(to_py_err)?;

    let out_arr = vec_to_numpy(py, &out.shape, out.data)?;
    let state_arr = match (out.state, state_in) {
        (Some(v), Some((st_shape, _))) => Some(vec_to_numpy(py, &st_shape, v)?),
        _ => None,
    };
    Ok((out_arr, state_arr))
}

fn parse_sparse_f32_pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, f32)>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let id: u32 = if let Ok(i) = k.extract::<u32>() {
                i
            } else {
                let s: String = k.extract()?;
                s.parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid token id key '{s}'")))?
            };
            let val: f32 = v.extract()?;
            out.push((id, val));
        }
        return Ok(out);
    }
    obj.extract::<Vec<(u32, f32)>>()
}

fn parse_sparse_u32_pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32)>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let id: u32 = if let Ok(i) = k.extract::<u32>() {
                i
            } else {
                let s: String = k.extract()?;
                s.parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid token id key '{s}'")))?
            };
            let cnt: u32 = v.extract()?;
            out.push((id, cnt));
        }
        return Ok(out);
    }
    obj.extract::<Vec<(u32, u32)>>()
}

fn parse_top_k_options(
    bias: Option<&Bound<'_, PyAny>>,
    penalties: Option<&Bound<'_, PyAny>>,
) -> PyResult<TopKLogitsOptions> {
    let bias_vec = match bias {
        Some(b) if !b.is_none() => parse_sparse_f32_pairs(b)?,
        _ => Vec::new(),
    };
    let pen_opt = match penalties {
        Some(p) if !p.is_none() => {
            let d = p.cast::<PyDict>().map_err(|_| {
                PyValueError::new_err(
                    "penalties must be a dict {'presence', 'frequency', 'counts'}",
                )
            })?;
            let presence: f32 = match d.get_item("presence")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            };
            let frequency: f32 = match d.get_item("frequency")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            };
            let counts = match d.get_item("counts")? {
                Some(v) if !v.is_none() => parse_sparse_u32_pairs(&v)?,
                _ => Vec::new(),
            };
            Some(LogitPenalties {
                presence,
                frequency,
                counts,
            })
        }
        _ => None,
    };
    Ok(TopKLogitsOptions {
        bias: bias_vec,
        penalties: pen_opt,
    })
}

/// Standalone exact device-side top-K selection on a `[V]` (or `[..., V]`) float32 array or `GpuTensor`,
/// optionally applying sparse presence/frequency penalties followed by additive logit bias.
#[pyfunction]
#[pyo3(signature = (logits_row, k, *, bias=None, penalties=None))]
fn top_k<'py>(
    py: Python<'py>,
    logits_row: &Bound<'py, PyAny>,
    k: usize,
    bias: Option<&Bound<'py, PyAny>>,
    penalties: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = parse_top_k_options(bias, penalties)?;
    let ops = standalone_ops()?;
    let res = if let Ok(gpu_t) = logits_row.extract::<PyRef<'_, PyGpuTensor>>() {
        ops.top_k_logits_blocking(&gpu_t.inner, k, &opts)
            .map_err(to_py_err)?
    } else {
        let (shape, data) = extract_f32_array(logits_row)?;
        let t = Tensor::from_f32_slice(&ops.ctx, "py-topk-in", shape, &data).map_err(to_py_err)?;
        ops.top_k_logits_blocking(&t, k, &opts).map_err(to_py_err)?
    };
    let n = res.ids.len();
    let dict = PyDict::new(py);
    dict.set_item("ids", vec_u32_to_numpy(py, &[n], res.ids)?)?;
    dict.set_item("logits", vec_to_numpy(py, &[n], res.logits)?)?;
    Ok(dict)
}

#[pymodule]
fn melatonin_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HOOK_PROGRAM_WIRE_VERSION", HOOK_PROGRAM_WIRE_VERSION)?;
    m.add("HOOK_FLAG_COLD", HOOK_FLAG_COLD)?;
    m.add_function(wrap_pyfunction!(run_custom_wgsl, m)?)?;
    m.add_function(wrap_pyfunction!(top_k, m)?)?;
    m.add_class::<PyModel>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyHookProgram>()?;
    m.add_class::<PyPreparedHookProgram>()?;
    m.add_class::<PySae>()?;
    m.add_class::<PyLensMatrix>()?;
    m.add_class::<lens_bundle::PyLensBundle>()?;
    m.add_class::<PyForwardOutput>()?;
    m.add_class::<PyGpuTensor>()?;
    Ok(())
}
