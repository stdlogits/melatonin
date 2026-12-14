use pyo3::prelude::*;

#[pymodule]
fn loupe_native(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
