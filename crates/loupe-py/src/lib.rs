use std::collections::HashMap;
use std::sync::Arc;

use loupe_core::{
    GpuContext, HookProgram, LoadedModel, PatchSource, PhaseFilter, PositionSpec, Session, Tensor,
    WriteOp,
};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

fn to_py_err(e: loupe_core::LoupeError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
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

fn vec_to_numpy<'py>(py: Python<'py>, shape: &[usize], data: Vec<f32>) -> PyResult<Py<PyArrayDyn<f32>>> {
    let arr = numpy::ndarray::ArrayD::from_shape_vec(shape.to_vec(), data)
        .map_err(|e| PyValueError::new_err(format!("reshape error: {e}")))?;
    Ok(arr.into_pyarray(py).unbind())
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
        let data = self.inner.to_vec_f32_blocking(&self.ctx).map_err(to_py_err)?;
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

    #[pyo3(signature = (site, tag=None, positions=None, phase=None))]
    fn read(
        &mut self,
        site: &str,
        tag: Option<&str>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner
            .read_full_tagged(site, tag.unwrap_or(site), pos, ph);
        Ok(())
    }

    #[pyo3(signature = (site, indices, unit_width=1, tag=None, positions=None, phase=None))]
    fn read_units(
        &mut self,
        site: &str,
        indices: Vec<u32>,
        unit_width: u32,
        tag: Option<&str>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner
            .read_units(site, tag.unwrap_or(site), indices, unit_width, pos, ph);
        Ok(())
    }

    #[pyo3(signature = (site, slot, positions=None, phase=None))]
    fn cache_to_gpu(
        &mut self,
        site: &str,
        slot: &str,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.cache_to_gpu(site, slot, pos, ph);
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
        self.inner
            .write(site, WriteOp::Add { vector: data, scale }, pos, ph);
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
                )))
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

    #[pyo3(signature = (site, source, entry_point="main", params=None, state_slot=None, workgroups=None, positions=None, phase=None))]
    #[allow(clippy::too_many_arguments)]
    fn custom_wgsl(
        &mut self,
        site: &str,
        source: &str,
        entry_point: &str,
        params: Option<&Bound<'_, PyAny>>,
        state_slot: Option<String>,
        workgroups: Option<[u32; 3]>,
        positions: Option<&Bound<'_, PyAny>>,
        phase: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let param_vec = match params {
            Some(p) if !p.is_none() => extract_f32_array(p)?.1,
            _ => Vec::new(),
        };
        let pos = parse_positions(positions)?;
        let ph = parse_phase(phase)?;
        self.inner.write(
            site,
            WriteOp::CustomWgsl {
                source: source.to_owned(),
                entry_point: entry_point.to_owned(),
                params: param_vec,
                state_slot,
                workgroups,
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
            _ => return Err(PyValueError::new_err("input_ids must be 1D [T] or 2D [B, T]")),
        };
        let ids: Vec<u32> = arr.as_array().iter().map(|&v| v as u32).collect();
        return Ok((batch, ids));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, u32>>() {
        let shape = arr.shape();
        let batch = match shape.len() {
            1 => 1,
            2 => shape[0],
            _ => return Err(PyValueError::new_err("input_ids must be 1D [T] or 2D [B, T]")),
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
    #[staticmethod]
    fn load(checkpoint_dir: &str) -> PyResult<Self> {
        let ctx = GpuContext::new_blocking().map_err(to_py_err)?;
        let inner = LoadedModel::load_dir(ctx, checkpoint_dir).map_err(to_py_err)?;
        Ok(Self { inner })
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

    #[pyo3(signature = (max_seq, batch_size=1))]
    fn new_session(&self, max_seq: usize, batch_size: usize) -> PySession {
        PySession {
            inner: self.inner.new_session(batch_size, max_seq),
            ctx: Arc::clone(self.inner.ctx()),
        }
    }

    #[pyo3(signature = (input_ids, session=None, hooks=None, return_logits=true))]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        input_ids: &Bound<'py, PyAny>,
        session: Option<&mut PySession>,
        hooks: Option<&PyHookProgram>,
        return_logits: bool,
    ) -> PyResult<PyForwardOutput> {
        let (batch, ids) = parse_input_ids(input_ids)?;
        let empty = HookProgram::new();
        let prog = hooks.map(|h| &h.inner).unwrap_or(&empty);
        let sess = session.map(|s| &mut s.inner);

        let out = self
            .inner
            .forward_blocking(&ids, batch, sess, prog)
            .map_err(to_py_err)?;

        let logits = if return_logits {
            let data = out
                .logits
                .to_vec_f32_blocking(self.inner.ctx())
                .map_err(to_py_err)?;
            Some(vec_to_numpy(py, out.logits.shape(), data)?)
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
}

#[pymodule]
fn loupe_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyHookProgram>()?;
    m.add_class::<PyForwardOutput>()?;
    m.add_class::<PyGpuTensor>()?;
    Ok(())
}
