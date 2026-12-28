//! `melatonin.LensBundle`: `stdlogits.lens.v1` bundles and the matrices they are read through.

use std::path::PathBuf;

use melatonin_core::{LensBundle, LensKind, LensPoint};
use numpy::{PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::{PyLensMatrix, PyModel, extract_f32_array, to_py_err, vec_to_numpy};

fn square_f64(py: Python<'_>, d: usize, data: Vec<f64>) -> PyResult<Py<PyArrayDyn<f64>>> {
    let arr = numpy::ndarray::ArrayD::from_shape_vec(vec![d, d], data)
        .map_err(|e| PyValueError::new_err(format!("reshape error: {e}")))?;
    Ok(numpy::IntoPyArray::into_pyarray(arr, py).unbind())
}

fn extract_gram(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        return Ok(Some(arr.as_array().iter().copied().collect()));
    }
    let data = extract_f32_array(obj)?.1;
    Ok(Some(data.into_iter().map(f64::from).collect()))
}

/// A `stdlogits.lens.v1` bundle, from a path or the file's `bytes`.
#[pyclass(name = "LensBundle", frozen)]
pub struct PyLensBundle {
    inner: LensBundle,
}

impl PyLensBundle {
    fn square(&self, py: Python<'_>, data: Vec<f32>) -> PyResult<Py<PyArrayDyn<f32>>> {
        let d = self.inner.d_model();
        vec_to_numpy(py, &[d, d], data)
    }

    fn read(
        &self,
        py: Python<'_>,
        kind: LensKind,
        point: &str,
        layer: usize,
        gram: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        let point: LensPoint = point.parse().map_err(to_py_err)?;
        let gram = extract_gram(gram)?;
        let data = py
            .detach(|| self.inner.matrix(kind, point, layer, gram.as_deref()))
            .map_err(to_py_err)?;
        self.square(py, data)
    }

    fn gram(
        &self,
        py: Python<'_>,
        matrix: &Bound<'_, PyAny>,
        kept: Option<Vec<u32>>,
        readout: bool,
    ) -> PyResult<Py<PyArrayDyn<f64>>> {
        let d = self.inner.d_model();
        let (shape, data) = extract_f32_array(matrix)?;
        if !matches!(shape[..], [_, c] if c == d) {
            return Err(PyValueError::new_err(format!(
                "vocabulary matrix must have shape [V, {d}], got {shape:?}"
            )));
        }
        let out = py.detach(|| -> melatonin_core::Result<Vec<f64>> {
            let kept = kept.as_deref();
            if readout {
                self.inner.readout_gram(&data, kept)
            } else {
                self.inner.embed_gram(&data, kept)
            }
        });
        square_f64(py, d, out.map_err(to_py_err)?)
    }
}

#[pymethods]
impl PyLensBundle {
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bytes = match source.cast::<PyBytes>() {
            Ok(b) => b.as_bytes().to_vec(),
            Err(_) => std::fs::read(source.extract::<PathBuf>()?)?,
        };
        let inner = LensBundle::from_bytes(bytes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    #[getter]
    fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    /// The bundle's `meta`, with `rslens.LensBundleMeta`'s defaults.
    #[getter]
    fn meta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let json = self.inner.meta().to_json().map_err(to_py_err)?;
        py.import("json")?.call_method1("loads", (json,))
    }

    /// `[d, d]` float64 Gram of a `[V, d]` unembedding under the bundle's final norm.
    #[pyo3(signature = (unembed, kept=None))]
    fn readout_gram(
        &self,
        py: Python<'_>,
        unembed: &Bound<'_, PyAny>,
        kept: Option<Vec<u32>>,
    ) -> PyResult<Py<PyArrayDyn<f64>>> {
        self.gram(py, unembed, kept, true)
    }

    /// `[d, d]` float64 Gram of a `[V, d]` embedding.
    #[pyo3(signature = (embed, kept=None))]
    fn embed_gram(
        &self,
        py: Python<'_>,
        embed: &Bound<'_, PyAny>,
        kept: Option<Vec<u32>>,
    ) -> PyResult<Py<PyArrayDyn<f64>>> {
        self.gram(py, embed, kept, false)
    }

    /// Conditioned R-lens: a vector `x` reads as `x @ M.T`.
    fn r_write(&self, py: Python<'_>, point: &str, layer: usize) -> PyResult<Py<PyArrayDyn<f32>>> {
        self.read(py, LensKind::RWrite, point, layer, None)
    }

    /// Raw R through the read metric: a covector `x` reads as `x @ M.T`.
    fn r_read(
        &self,
        py: Python<'_>,
        point: &str,
        layer: usize,
        readout_gram: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        self.read(py, LensKind::RRead, point, layer, Some(readout_gram))
    }

    /// Conditioned S-lens: a covector `x` reads as `u = x @ M`.
    fn s_read(&self, py: Python<'_>, point: &str, layer: usize) -> PyResult<Py<PyArrayDyn<f32>>> {
        self.read(py, LensKind::SRead, point, layer, None)
    }

    /// Raw S through the polar whitener: a vector `x` reads as `u = x @ M`.
    fn s_write(
        &self,
        py: Python<'_>,
        point: &str,
        layer: usize,
        embed_gram: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyArrayDyn<f32>>> {
        self.read(py, LensKind::SWrite, point, layer, Some(embed_gram))
    }

    /// One of the four matrices as a GPU `LensMatrix` for `lens_read_layers` (R) or
    /// `s_lens_footprint` (S, uploaded transposed to `[d_embed, d_resid]`). `kind` is
    /// 'r_write', 'r_read', 's_read' or 's_write'; `gram` is the Gram the read ones need.
    #[pyo3(signature = (model, kind, point, layer, gram=None))]
    fn lens_matrix(
        &self,
        py: Python<'_>,
        model: &PyModel,
        kind: &str,
        point: &str,
        layer: usize,
        gram: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyLensMatrix> {
        let d = self.inner.d_model();
        let hidden = model.inner.info().hidden_size;
        if d != hidden {
            return Err(PyValueError::new_err(format!(
                "lens bundle has d_model {d}, the model {hidden}"
            )));
        }
        let kind: LensKind = kind.parse().map_err(to_py_err)?;
        let point: LensPoint = point.parse().map_err(to_py_err)?;
        let gram = extract_gram(gram)?;
        let data = py
            .detach(|| {
                self.inner
                    .lens_matrix_data(kind, point, layer, gram.as_deref())
            })
            .map_err(to_py_err)?;
        let inner = model.inner.create_lens_matrix(&data).map_err(to_py_err)?;
        Ok(PyLensMatrix { inner })
    }
}
