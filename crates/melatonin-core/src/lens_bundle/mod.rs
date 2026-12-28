//! `stdlogits.lens.v1` safetensors bundles, as written by `rslens.save_rs_lenses`, and the
//! Canonical Readout Law that `rslens.RSLenses` applies when one is read.
//!
//! A bundle stores raw lenses, their Hessians and residual covariances. [`LensBundle`] turns
//! them into four matrices per `(point, layer)`, each `[d, d]` row-major f32:
//!
//! | Method | Input `x` | Read as |
//! |---|---|---|
//! | [`LensBundle::r_write`] | a vector (residual, or a neuron's or head's write) | `x @ M^T` |
//! | [`LensBundle::r_read`] | a covector (a unit's read direction) | `x @ M^T` |
//! | [`LensBundle::s_read`] | a covector | `u = x @ M` |
//! | [`LensBundle::s_write`] | a vector | `u = x @ M` |
//!
//! R outputs go to the unembedding (after the final norm), S outputs `u` to the embedding.
//! [`LensBundle::lens_matrix_data`] returns any of them in [`LensMatrix`](crate::LensMatrix)'s
//! `x @ M^T` orientation.

mod law;
mod linalg;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::{MelatoninError, Result};

pub const LENS_BUNDLE_FORMAT: &str = "stdlogits.lens.v1";

const REQUIRED: [&str; 14] = [
    "S_mid",
    "S_out",
    "R_mid",
    "R_out",
    "cov_in",
    "cov_mid",
    "HR_mid_out",
    "HR_mid_in",
    "HR_out_out",
    "HR_out_in",
    "HS_mid_out",
    "HS_mid_in",
    "HS_out_out",
    "HS_out_in",
];

/// The `meta` JSON of a bundle, with `rslens.LensBundleMeta`'s defaults.
#[derive(Debug, Clone, Serialize)]
pub struct LensBundleMeta {
    pub format: String,
    pub rules: String,
    /// Empty when the bundle does not record one.
    pub rules_hash: String,
    pub kind: String,
    pub target_layer: Option<i64>,
    pub skip_first: i64,
    pub doc_weighting: String,
    pub n_docs: i64,
    /// A JSON `null` entry (a non-finite statistic) is NaN.
    pub split_half: BTreeMap<String, Vec<f64>>,
    pub d_model: i64,
    pub n_layers: i64,
    pub extra: Map<String, Value>,
}

fn bad(message: impl Into<String>) -> MelatoninError {
    MelatoninError::WeightLoad(format!("lens bundle: {}", message.into()))
}

fn unsupported(message: impl Into<String>) -> MelatoninError {
    MelatoninError::Unsupported(format!("lens bundle: {}", message.into()))
}

fn shape_error(message: impl Into<String>) -> MelatoninError {
    MelatoninError::ShapeMismatch(format!("lens bundle: {}", message.into()))
}

fn int(data: &Map<String, Value>, key: &str, default: i64) -> Result<i64> {
    match data.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_i64()
            .or_else(|| v.as_f64().filter(|x| x.fract() == 0.0).map(|x| x as i64))
            .ok_or_else(|| bad(format!("meta '{key}' must be an integer, got {v}"))),
    }
}

fn string(data: &Map<String, Value>, key: &str, default: &str) -> Result<String> {
    match data.get(key) {
        None => Ok(default.to_string()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(v) => Err(bad(format!("meta '{key}' must be a string, got {v}"))),
    }
}

fn object(data: &Map<String, Value>, key: &str) -> Result<Map<String, Value>> {
    match data.get(key) {
        None => Ok(Map::new()),
        Some(Value::Object(o)) => Ok(o.clone()),
        Some(v) => Err(bad(format!("meta '{key}' must be an object, got {v}"))),
    }
}

/// Python truthiness, which `load_rs_lenses` applies to the flags in `extra`.
fn flag(extra: &Map<String, Value>, key: &str) -> bool {
    match extra.get(key) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

impl LensBundleMeta {
    /// The metadata as JSON; NaN entries of `split_half` become `null`.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    fn from_metadata(metadata: Option<&HashMap<String, String>>) -> Result<Self> {
        let metadata = metadata.filter(|m| !m.is_empty()).ok_or_else(|| {
            bad(format!(
                "missing metadata; expected format '{LENS_BUNDLE_FORMAT}'"
            ))
        })?;
        let format = metadata.get("format").map(String::as_str);
        if format != Some(LENS_BUNDLE_FORMAT) {
            return Err(unsupported(format!(
                "format '{}'; expected '{LENS_BUNDLE_FORMAT}'",
                format.unwrap_or("(none)")
            )));
        }
        let raw = metadata
            .get("meta")
            .ok_or_else(|| bad("metadata is missing the 'meta' JSON entry"))?;
        let Value::Object(data) = serde_json::from_str(raw)? else {
            return Err(bad("'meta' JSON must decode to an object"));
        };
        let inner = data.get("format").and_then(Value::as_str);
        if inner != Some(LENS_BUNDLE_FORMAT) {
            return Err(unsupported(format!(
                "inner metadata format '{}' != '{LENS_BUNDLE_FORMAT}'",
                inner.unwrap_or("(none)")
            )));
        }
        let mut split_half = BTreeMap::new();
        for (key, values) in object(&data, "split_half")? {
            let values = values
                .as_array()
                .ok_or_else(|| bad(format!("meta split_half['{key}'] must be a list")))?
                .iter()
                .map(|v| match v {
                    Value::Null => Ok(f64::NAN),
                    v => v.as_f64().ok_or_else(|| {
                        bad(format!("meta split_half['{key}'] holds a non-number {v}"))
                    }),
                })
                .collect::<Result<Vec<_>>>()?;
            split_half.insert(key, values);
        }
        Ok(Self {
            format: LENS_BUNDLE_FORMAT.to_string(),
            rules: string(&data, "rules", "relp")?,
            rules_hash: string(&data, "rules_hash", "")?,
            kind: string(&data, "kind", "RS")?,
            target_layer: match data.get("target_layer") {
                None | Some(Value::Null) => None,
                Some(_) => Some(int(&data, "target_layer", 0)?),
            },
            skip_first: int(&data, "skip_first", 16)?,
            doc_weighting: string(&data, "doc_weighting", "positions")?,
            n_docs: int(&data, "n_docs", 0)?,
            split_half,
            d_model: int(&data, "d_model", 0)?,
            n_layers: int(&data, "n_layers", 0)?,
            extra: object(&data, "extra")?,
        })
    }
}

/// Where a residual is read or written in block `l`: `In` is the attention input (`Out` of
/// block `l - 1`), `Mid` the MLP input (after attention's write), `Out` after the MLP's write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensPoint {
    In,
    Mid,
    Out,
}

impl std::str::FromStr for LensPoint {
    type Err = MelatoninError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "in" => Ok(Self::In),
            "mid" => Ok(Self::Mid),
            "out" => Ok(Self::Out),
            _ => Err(MelatoninError::InvalidSite(format!(
                "unknown lens point '{s}'; expected 'in', 'mid' or 'out'"
            ))),
        }
    }
}

/// Which of the law's four matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensKind {
    RWrite,
    RRead,
    SRead,
    SWrite,
}

impl LensKind {
    fn needs_gram(self) -> bool {
        matches!(self, Self::RRead | Self::SWrite)
    }
}

impl std::str::FromStr for LensKind {
    type Err = MelatoninError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "r_write" => Ok(Self::RWrite),
            "r_read" => Ok(Self::RRead),
            "s_read" => Ok(Self::SRead),
            "s_write" => Ok(Self::SWrite),
            _ => Err(MelatoninError::Config(format!(
                "unknown lens kind '{s}'; expected 'r_write', 'r_read', 's_read' or 's_write'"
            ))),
        }
    }
}

struct TensorEntry {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Range<usize>,
}

/// A parsed bundle. It owns the file's bytes and decodes one plane at a time.
pub struct LensBundle {
    meta: LensBundleMeta,
    bytes: Vec<u8>,
    tensors: HashMap<String, TensorEntry>,
    d_model: usize,
    n_layers: usize,
}

impl LensBundle {
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let parse = |e: safetensors::SafeTensorError| bad(format!("not a safetensors file: {e}"));
        let (header_len, header) = SafeTensors::read_metadata(&bytes).map_err(parse)?;
        let meta = LensBundleMeta::from_metadata(header.metadata().as_ref())?;
        let start = 8 + header_len;
        SafeTensors::deserialize(&bytes).map_err(parse)?;
        let tensors: HashMap<String, TensorEntry> = header
            .tensors()
            .into_iter()
            .map(|(name, info)| {
                let (a, b) = info.data_offsets;
                let entry = TensorEntry {
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    bytes: start + a..start + b,
                };
                (name, entry)
            })
            .collect();

        if tensors.contains_key("basis") {
            return Err(unsupported(
                "it carries a 'basis' (a lens fitted in a subspace), which is not supported",
            ));
        }
        if flag(&meta.extra, "is_bar")
            || ["R_attn", "HR_attn_out", "HR_attn_in"]
                .iter()
                .any(|k| tensors.contains_key(*k))
        {
            return Err(unsupported("BAR bundles are not supported"));
        }
        let missing: Vec<&str> = REQUIRED
            .into_iter()
            .filter(|k| !tensors.contains_key(*k))
            .collect();
        if !missing.is_empty() {
            return Err(bad(format!("missing required tensors: {missing:?}")));
        }

        let (n_layers, d_model) = match tensors["S_mid"].shape[..] {
            [l, d, c] if l > 0 && d > 0 && d == c => (l, d),
            ref shape => {
                return Err(shape_error(format!(
                    "S_mid must be [n_layers, d, d], got {shape:?}"
                )));
            }
        };
        let bundle = Self {
            meta,
            bytes,
            tensors,
            d_model,
            n_layers,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    fn validate(&self) -> Result<()> {
        let (l, d) = (self.n_layers, self.d_model);
        for name in REQUIRED {
            match name {
                "cov_in" => self.expect(name, &[l + 1, d, d])?,
                _ => self.expect(name, &[l, d, d])?,
            }
        }
        for (name, shape) in [
            ("gamma_in", vec![l + 1, d]),
            ("gamma_mid", vec![l, d]),
            ("final_norm_weight", vec![d]),
        ] {
            if self.tensors.contains_key(name) {
                self.expect(name, &shape)?;
            }
        }
        // `R_in` and its Hessians hold a leading run of layers (layer 0 alone, as fitted).
        for name in ["R_in", "HR_in_out", "HR_in_in"] {
            if let Some(t) = self.tensors.get(name) {
                let rows = t.shape.first().copied().unwrap_or(0).clamp(1, l);
                self.expect(name, &[rows, d, d])?;
            }
        }
        let rows = |name: &str| self.tensors.get(name).map(|t| t.shape[0]);
        if rows("HR_in_out") != rows("HR_in_in") {
            return Err(shape_error(
                "HR_in_out and HR_in_in must cover the same layers",
            ));
        }
        for (name, got, want) in [
            ("d_model", self.meta.d_model, d),
            ("n_layers", self.meta.n_layers, l),
        ] {
            if got != 0 && got != want as i64 {
                return Err(shape_error(format!(
                    "meta {name} is {got}, but the tensors give {want}"
                )));
            }
        }
        Ok(())
    }

    fn expect(&self, name: &str, shape: &[usize]) -> Result<()> {
        let t = &self.tensors[name];
        if t.shape != shape {
            return Err(shape_error(format!(
                "{name} must be {shape:?}, got {:?}",
                t.shape
            )));
        }
        if !matches!(t.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64) {
            return Err(unsupported(format!("{name} has dtype {:?}", t.dtype)));
        }
        Ok(())
    }

    pub fn meta(&self) -> &LensBundleMeta {
        &self.meta
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn final_norm_centred(&self) -> bool {
        flag(&self.meta.extra, "final_norm_centred")
    }

    pub fn final_norm_weight(&self) -> Result<Option<Vec<f64>>> {
        self.optional_row("final_norm_weight", 0, self.d_model)
    }

    /// Element range `index * len .. (index + 1) * len` of a tensor, as f64.
    fn read(&self, name: &str, index: usize, len: usize) -> Result<Vec<f64>> {
        let t = &self.tensors[name];
        let size = t.dtype.bitsize() / 8;
        let bytes = &self.bytes[t.bytes.clone()][index * len * size..(index + 1) * len * size];
        let out: Vec<f64> = match t.dtype {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f64::from(f32::from_le_bytes(b)))
                .collect(),
            Dtype::F64 => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| f64::from_le_bytes(b))
                .collect(),
            Dtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f64())
                .collect(),
            _ => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f64())
                .collect(),
        };
        if !out.iter().all(|x| x.is_finite()) {
            return Err(bad(format!("{name}[{index}] holds a non-finite value")));
        }
        Ok(out)
    }

    fn plane(&self, name: &str, index: usize) -> Result<Vec<f64>> {
        self.read(name, index, self.d_model * self.d_model)
    }

    fn optional_row(&self, name: &str, index: usize, len: usize) -> Result<Option<Vec<f64>>> {
        if !self.tensors.contains_key(name) {
            return Ok(None);
        }
        self.read(name, index, len).map(Some)
    }

    fn check_layer(&self, layer: usize) -> Result<()> {
        if layer >= self.n_layers {
            return Err(MelatoninError::InvalidSite(format!(
                "lens layer {layer} out of range [0, {})",
                self.n_layers
            )));
        }
        Ok(())
    }

    fn covers(&self, name: &str, layer: usize) -> bool {
        self.tensors.get(name).is_some_and(|t| layer < t.shape[0])
    }

    fn r_at(&self, point: LensPoint, layer: usize) -> Result<Vec<f64>> {
        self.check_layer(layer)?;
        match point {
            LensPoint::Mid => self.plane("R_mid", layer),
            LensPoint::Out => self.plane("R_out", layer),
            LensPoint::In if self.covers("R_in", layer) => self.plane("R_in", layer),
            LensPoint::In if layer > 0 => self.plane("R_out", layer - 1),
            LensPoint::In => Err(bad("no R_in, so layer 0 has no 'in' R-lens")),
        }
    }

    /// `(sigma_out, sigma_in)` of the R-lens at a point.
    fn hr_at(&self, point: LensPoint, layer: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        let (names, index) = match point {
            LensPoint::Mid => (("HR_mid_out", "HR_mid_in"), layer),
            LensPoint::Out => (("HR_out_out", "HR_out_in"), layer),
            LensPoint::In if self.covers("HR_in_out", layer) => (("HR_in_out", "HR_in_in"), layer),
            LensPoint::In if layer > 0 => (("HR_out_out", "HR_out_in"), layer - 1),
            LensPoint::In => {
                return Err(bad(
                    "no HR_in_out/HR_in_in, so layer 0 has no 'in' R-Hessian",
                ));
            }
        };
        Ok((self.plane(names.0, index)?, self.plane(names.1, index)?))
    }

    /// The raw S-lens and its `(sigma_out, sigma_in)`. Block 0's input is the embedding
    /// itself: the identity, with no sampling noise.
    fn s_at(&self, point: LensPoint, layer: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        self.check_layer(layer)?;
        let (point, layer) = match point {
            LensPoint::In if layer == 0 => {
                let d = self.d_model;
                let mut identity = vec![0.0; d * d];
                (0..d).for_each(|i| identity[i * d + i] = 1.0);
                return Ok((identity, vec![0.0; d * d], vec![0.0; d * d]));
            }
            LensPoint::In => (LensPoint::Out, layer - 1),
            other => (other, layer),
        };
        let (lens, out, inn) = match point {
            LensPoint::Mid => ("S_mid", "HS_mid_out", "HS_mid_in"),
            _ => ("S_out", "HS_out_out", "HS_out_in"),
        };
        Ok((
            self.plane(lens, layer)?,
            self.plane(out, layer)?,
            self.plane(inn, layer)?,
        ))
    }

    fn check_gram(&self, gram: &[f64]) -> Result<()> {
        let d = self.d_model;
        if gram.len() != d * d {
            return Err(shape_error(format!(
                "vocabulary Gram has {} values, expected [{d}, {d}]",
                gram.len()
            )));
        }
        if !gram.iter().all(|x| x.is_finite()) {
            return Err(bad("vocabulary Gram holds a non-finite value"));
        }
        Ok(())
    }

    fn finish(&self, matrix: Vec<f64>) -> Result<Vec<f32>> {
        let out: Vec<f32> = matrix.into_iter().map(|x| x as f32).collect();
        if !out.iter().all(|x| x.is_finite()) {
            return Err(bad("the readout matrix is not finite in f32"));
        }
        Ok(out)
    }

    /// `RSLenses.r_conditioned`: the Hessian-conditioned R-lens, read as `x @ M^T`.
    pub fn r_write(&self, point: LensPoint, layer: usize) -> Result<Vec<f32>> {
        let lens = self.r_at(point, layer)?;
        let (out, inn) = self.hr_at(point, layer)?;
        self.finish(law::condition(lens, out, inn, self.d_model)?)
    }

    /// Raw `R @ read_metric`, read as `x @ M^T`. `readout_gram` is [`Self::readout_gram`]'s.
    pub fn r_read(&self, point: LensPoint, layer: usize, readout_gram: &[f64]) -> Result<Vec<f32>> {
        self.check_gram(readout_gram)?;
        let d = self.d_model;
        let lens = self.r_at(point, layer)?;
        let (_, sigma_in) = self.hr_at(point, layer)?;
        let (cov_name, gamma_name, index) = match point {
            LensPoint::In => ("cov_in", "gamma_in", layer),
            LensPoint::Mid => ("cov_mid", "gamma_mid", layer),
            LensPoint::Out => ("cov_in", "gamma_in", layer + 1),
        };
        let metric = law::read_metric(
            &lens,
            self.plane(cov_name, index)?,
            self.optional_row(gamma_name, index, d)?,
            readout_gram,
            sigma_in,
            d,
        )?;
        self.finish(linalg::mul(&lens, &metric, d))
    }

    /// `RSLenses.s_conditioned`: the Hessian-conditioned S-lens, read as `u = x @ M`.
    pub fn s_read(&self, point: LensPoint, layer: usize) -> Result<Vec<f32>> {
        let (lens, out, inn) = self.s_at(point, layer)?;
        self.finish(law::condition(lens, out, inn, self.d_model)?)
    }

    /// `polar^T @` raw S, read as `u = x @ M`. `embed_gram` is [`Self::embed_gram`]'s.
    pub fn s_write(&self, point: LensPoint, layer: usize, embed_gram: &[f64]) -> Result<Vec<f32>> {
        self.check_gram(embed_gram)?;
        let d = self.d_model;
        let (lens, sigma_out, _) = self.s_at(point, layer)?;
        let polar = law::polar(&lens, embed_gram, sigma_out, d)?;
        self.finish(linalg::mul(&linalg::transpose(&polar, d), &lens, d))
    }

    /// One of the four matrices by kind. `gram` is the readout Gram for `RRead`, the embedding
    /// Gram for `SWrite`, and unused otherwise.
    pub fn matrix(
        &self,
        kind: LensKind,
        point: LensPoint,
        layer: usize,
        gram: Option<&[f64]>,
    ) -> Result<Vec<f32>> {
        let gram = match (kind.needs_gram(), gram) {
            (false, _) => &[],
            (true, Some(gram)) => gram,
            (true, None) => {
                return Err(MelatoninError::Config(format!(
                    "lens kind {kind:?} needs a vocabulary Gram"
                )));
            }
        };
        match kind {
            LensKind::RWrite => self.r_write(point, layer),
            LensKind::RRead => self.r_read(point, layer, gram),
            LensKind::SRead => self.s_read(point, layer),
            LensKind::SWrite => self.s_write(point, layer, gram),
        }
    }

    /// [`Self::matrix`] in `LensMatrix`'s `y = x @ M^T` orientation, which transposes the S
    /// matrices: `lens_read_layers` takes the R ones, `s_lens_footprint` the S ones.
    pub fn lens_matrix_data(
        &self,
        kind: LensKind,
        point: LensPoint,
        layer: usize,
        gram: Option<&[f64]>,
    ) -> Result<Vec<f32>> {
        let m = self.matrix(kind, point, layer, gram)?;
        Ok(match kind {
            LensKind::RWrite | LensKind::RRead => m,
            LensKind::SRead | LensKind::SWrite => linalg::transpose(&m, self.d_model),
        })
    }

    /// Accumulator for the readout Gram of an unembedding, under the bundle's final norm.
    pub fn readout_gram_builder(&self) -> Result<VocabGram> {
        VocabGram::new(
            self.d_model,
            self.final_norm_weight()?,
            self.final_norm_centred(),
        )
    }

    /// Accumulator for the embedding Gram.
    pub fn embed_gram_builder(&self) -> Result<VocabGram> {
        VocabGram::new(self.d_model, None, false)
    }

    /// `rslens.readout_gram` of a row-major `[V, d]` unembedding, over `kept` token ids or all.
    pub fn readout_gram(&self, unembed: &[f32], kept: Option<&[u32]>) -> Result<Vec<f64>> {
        self.readout_gram_builder()?.of(unembed, kept)
    }

    /// `rslens.embed_gram` of a row-major `[V, d]` embedding, over `kept` token ids or all.
    pub fn embed_gram(&self, embed: &[f32], kept: Option<&[u32]>) -> Result<Vec<f64>> {
        self.embed_gram_builder()?.of(embed, kept)
    }
}

const GRAM_CHUNK: usize = 256;

/// Centred vocabulary Gram `W_bar^T W_bar`, accumulated over blocks of rows.
pub struct VocabGram {
    d: usize,
    scale: Option<Vec<f64>>,
    centred: bool,
    rows: usize,
    sum: Vec<f64>,
    upper: Vec<f64>,
}

impl VocabGram {
    /// Each row is multiplied by `final_norm_weight`, then mean-subtracted if `centred`
    /// (a LayerNorm final norm).
    pub fn new(d: usize, final_norm_weight: Option<Vec<f64>>, centred: bool) -> Result<Self> {
        if d == 0 || final_norm_weight.as_ref().is_some_and(|w| w.len() != d) {
            return Err(shape_error(format!(
                "vocabulary Gram needs d > 0 and a final norm of length {d}"
            )));
        }
        Ok(Self {
            d,
            scale: final_norm_weight,
            centred,
            rows: 0,
            sum: vec![0.0; d],
            upper: vec![0.0; d * d],
        })
    }

    /// Add `[n, d]` row-major vocabulary rows.
    pub fn push(&mut self, rows: &[f32]) -> Result<()> {
        let d = self.d;
        if !rows.len().is_multiple_of(d) {
            return Err(shape_error(format!(
                "vocabulary rows have {} values, not a multiple of d = {d}",
                rows.len()
            )));
        }
        for chunk in rows.chunks(GRAM_CHUNK * d) {
            let mut u: Vec<f64> = chunk.iter().map(|&x| f64::from(x)).collect();
            for row in u.chunks_exact_mut(d) {
                if let Some(scale) = &self.scale {
                    row.iter_mut().zip(scale).for_each(|(x, g)| *x *= g);
                }
                if self.centred {
                    let mean = row.iter().sum::<f64>() / d as f64;
                    row.iter_mut().for_each(|x| *x -= mean);
                }
                self.sum
                    .iter_mut()
                    .zip(row.iter())
                    .for_each(|(s, x)| *s += x);
            }
            linalg::add_gram_upper(&mut self.upper, &u, d);
            self.rows += chunk.len() / d;
        }
        Ok(())
    }

    /// The `[d, d]` Gram about the mean row.
    pub fn finish(&self) -> Vec<f64> {
        let d = self.d;
        let mut out = vec![0.0; d * d];
        if self.rows == 0 {
            return out;
        }
        let n = self.rows as f64;
        for i in 0..d {
            for j in i..d {
                let v = self.upper[i * d + j] - self.sum[i] * self.sum[j] / n;
                out[i * d + j] = v;
                out[j * d + i] = v;
            }
        }
        out
    }

    fn of(mut self, w: &[f32], kept: Option<&[u32]>) -> Result<Vec<f64>> {
        let d = self.d;
        match kept {
            None => self.push(w)?,
            Some(kept) => {
                if !w.len().is_multiple_of(d) {
                    return Err(shape_error("vocabulary matrix is not [V, d]"));
                }
                let mut block = Vec::with_capacity(GRAM_CHUNK * d);
                for ids in kept.chunks(GRAM_CHUNK) {
                    block.clear();
                    for &id in ids {
                        let row = (id as usize)
                            .checked_mul(d)
                            .and_then(|a| w.get(a..a + d))
                            .ok_or_else(|| {
                                shape_error(format!("kept token id {id} out of range"))
                            })?;
                        block.extend_from_slice(row);
                    }
                    self.push(&block)?;
                }
            }
        }
        Ok(self.finish())
    }
}
