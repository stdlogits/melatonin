//! `stdlogits.lens.v1` bundles in wasm memory. Matrices are computed on the CPU.

use melatonin_core::{LensBundle, LensKind, LensPoint, VocabGram};
use wasm_bindgen::prelude::*;

use crate::js_err;

#[wasm_bindgen]
pub struct WasmLensBundle {
    inner: LensBundle,
}

#[wasm_bindgen]
impl WasmLensBundle {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<WasmLensBundle, JsValue> {
        let inner = LensBundle::from_bytes(bytes).map_err(js_err)?;
        Ok(Self { inner })
    }

    pub fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    pub fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    pub fn meta_json(&self) -> Result<String, JsValue> {
        self.inner.meta().to_json().map_err(js_err)
    }

    pub fn matrix(
        &self,
        kind: &str,
        point: &str,
        layer: usize,
        gram: Option<Vec<f64>>,
    ) -> Result<Vec<f32>, JsValue> {
        let kind: LensKind = kind.parse().map_err(js_err)?;
        let point: LensPoint = point.parse().map_err(js_err)?;
        self.inner
            .matrix(kind, point, layer, gram.as_deref())
            .map_err(js_err)
    }

    /// [`Self::matrix`] in `LensMatrix` orientation.
    pub fn lens_matrix_data(
        &self,
        kind: &str,
        point: &str,
        layer: usize,
        gram: Option<Vec<f64>>,
    ) -> Result<Vec<f32>, JsValue> {
        let kind: LensKind = kind.parse().map_err(js_err)?;
        let point: LensPoint = point.parse().map_err(js_err)?;
        self.inner
            .lens_matrix_data(kind, point, layer, gram.as_deref())
            .map_err(js_err)
    }

    pub fn readout_gram_builder(&self) -> Result<WasmVocabGram, JsValue> {
        let inner = self.inner.readout_gram_builder().map_err(js_err)?;
        Ok(WasmVocabGram { inner })
    }

    pub fn embed_gram_builder(&self) -> Result<WasmVocabGram, JsValue> {
        let inner = self.inner.embed_gram_builder().map_err(js_err)?;
        Ok(WasmVocabGram { inner })
    }
}

/// A vocabulary Gram fed a block of rows at a time, so the vocabulary matrix is never copied
/// into wasm memory whole.
#[wasm_bindgen]
pub struct WasmVocabGram {
    inner: VocabGram,
}

#[wasm_bindgen]
impl WasmVocabGram {
    pub fn push(&mut self, rows: &[f32]) -> Result<(), JsValue> {
        self.inner.push(rows).map_err(js_err)
    }

    pub fn finish(&self) -> Vec<f64> {
        self.inner.finish()
    }
}
