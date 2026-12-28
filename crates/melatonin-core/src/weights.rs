use std::collections::HashMap;
use std::sync::Mutex;

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::error::{MelatoninError, Result};
use crate::tensor::{Matrix, Tensor, WeightDtype, pack_f32_rows_to_f16};

/// Abstract source of model configuration and safetensors weights.
///
/// Implemented by `SafetensorsDir` (mmap on native), `InMemorySafetensors` (native + wasm32),
/// and `PreloadedWeightSource` (streaming async browser WebGPU uploads).
pub trait WeightSource {
    fn config_json(&self) -> Result<String>;
    fn contains(&self, name: &str) -> bool;
    fn tensor_names(&self) -> Vec<String>;
    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;

    /// Preferred GPU storage precision for 2D weight matrices (`F32` by default; `F16` packs two
    /// IEEE-754 f16 values per `u32` word while keeping all activations and accumulation in f32).
    fn preferred_weight_dtype(&self) -> WeightDtype {
        WeightDtype::F32
    }

    /// GPU storage precision of one 2D weight matrix: F16 for one that a 4-bit checkpoint keeps whole.
    fn weight_dtype_of(&self, _name: &str) -> WeightDtype {
        self.preferred_weight_dtype()
    }

    /// Decode a 2D weight tensor `[rows, cols]` directly into packed f16 pairs `[rows * ceil(cols / 2)]`.
    fn load_f16_packed(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>)> {
        let (shape, data) = self.load_f32(name)?;
        if shape.len() != 2 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "load_f16_packed expects 2D tensor {name}, got {shape:?}"
            )));
        }
        let packed = pack_f32_rows_to_f16(shape[0], shape[1], &data);
        Ok((shape, packed))
    }

    /// Load a 2D MLC `q4f32_1` matrix as `(shape [rows, cols], q_weight u32s, q_scale f32s)`.
    fn load_q4_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>, Vec<f32>)> {
        Err(MelatoninError::Unsupported(format!(
            "weight source does not contain Q4F32 tensor '{name}'"
        )))
    }

    /// Optional pre-uploaded GPU matrix (used by streaming async loaders to avoid full-shard copies).
    fn take_preloaded_matrix(&self, _name: &str) -> Option<Matrix> {
        None
    }

    /// Optional pre-uploaded GPU tensor (for 1D/3D weights).
    fn take_preloaded_tensor(&self, _name: &str) -> Option<Tensor> {
        None
    }
}

/// Decode raw safetensors bytes (`"F32"`, `"BF16"`, or `"F16"`) into `Vec<f32>`.
pub fn decode_raw_f32(name: &str, dtype_str: &str, raw: &[u8]) -> Result<Vec<f32>> {
    let out = match dtype_str {
        "F32" => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        "BF16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        "F16" => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        other => {
            return Err(MelatoninError::WeightLoad(format!(
                "tensor {name} has unsupported dtype {other}"
            )));
        }
    };
    Ok(out)
}

/// Decode raw safetensors bytes of a 2D `[rows, cols]` tensor directly into packed f16 pairs
/// (`[rows * ceil(cols / 2)]` `u32`s) without allocating an intermediate `Vec<f32>`.
pub fn decode_raw_f16_packed(
    name: &str,
    dtype_str: &str,
    rows: usize,
    cols: usize,
    raw: &[u8],
) -> Result<Vec<u32>> {
    let k_packed = cols.div_ceil(2);
    let mut out = Vec::with_capacity(rows * k_packed);
    match dtype_str {
        "F16" => {
            let elems = raw.as_chunks::<2>().0;
            if elems.len() != rows * cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "tensor {name}: expected {} f16 elements, got {}",
                    rows * cols,
                    elems.len()
                )));
            }
            for r in 0..rows {
                let row = &elems[r * cols..(r + 1) * cols];
                for j in 0..k_packed {
                    let lo = u16::from_le_bytes(row[j * 2]) as u32;
                    let hi = if j * 2 + 1 < cols {
                        u16::from_le_bytes(row[j * 2 + 1]) as u32
                    } else {
                        0
                    };
                    out.push(lo | (hi << 16));
                }
            }
        }
        "BF16" => {
            let elems = raw.as_chunks::<2>().0;
            if elems.len() != rows * cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "tensor {name}: expected {} bf16 elements, got {}",
                    rows * cols,
                    elems.len()
                )));
            }
            for r in 0..rows {
                let row = &elems[r * cols..(r + 1) * cols];
                for j in 0..k_packed {
                    let lo =
                        f16::from_f32(bf16::from_le_bytes(row[j * 2]).to_f32()).to_bits() as u32;
                    let hi = if j * 2 + 1 < cols {
                        f16::from_f32(bf16::from_le_bytes(row[j * 2 + 1]).to_f32()).to_bits() as u32
                    } else {
                        0
                    };
                    out.push(lo | (hi << 16));
                }
            }
        }
        "F32" => {
            let elems = raw.as_chunks::<4>().0;
            if elems.len() != rows * cols {
                return Err(MelatoninError::ShapeMismatch(format!(
                    "tensor {name}: expected {} f32 elements, got {}",
                    rows * cols,
                    elems.len()
                )));
            }
            for r in 0..rows {
                let row = &elems[r * cols..(r + 1) * cols];
                for j in 0..k_packed {
                    let lo = f16::from_f32(f32::from_le_bytes(row[j * 2])).to_bits() as u32;
                    let hi = if j * 2 + 1 < cols {
                        f16::from_f32(f32::from_le_bytes(row[j * 2 + 1])).to_bits() as u32
                    } else {
                        0
                    };
                    out.push(lo | (hi << 16));
                }
            }
        }
        other => {
            return Err(MelatoninError::WeightLoad(format!(
                "tensor {name} has unsupported dtype {other}"
            )));
        }
    }
    Ok(out)
}

fn st_dtype_str(dt: StDtype) -> &'static str {
    match dt {
        StDtype::F32 => "F32",
        StDtype::BF16 => "BF16",
        StDtype::F16 => "F16",
        _ => "UNSUPPORTED",
    }
}

/// Decode a safetensors tensor view (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
fn decode_view_f32(
    name: &str,
    view: safetensors::tensor::TensorView<'_>,
) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape = view.shape().to_vec();
    let out = decode_raw_f32(name, st_dtype_str(view.dtype()), view.data())?;
    Ok((shape, out))
}

fn decode_view_f16_packed(
    name: &str,
    view: safetensors::tensor::TensorView<'_>,
) -> Result<(Vec<usize>, Vec<u32>)> {
    let shape = view.shape().to_vec();
    if shape.len() != 2 {
        return Err(MelatoninError::ShapeMismatch(format!(
            "tensor {name}: expected 2D shape for f16 packing, got {shape:?}"
        )));
    }
    let out = decode_raw_f16_packed(
        name,
        st_dtype_str(view.dtype()),
        shape[0],
        shape[1],
        view.data(),
    )?;
    Ok((shape, out))
}

/// Streaming weight store holding pre-uploaded GPU matrices/tensors plus optional CPU f32 tensors.
/// Used by `melatonin-wasm` to upload safetensors tensor-by-tensor straight into WebGPU buffers without
/// ever holding a full checkpoint shard in wasm linear memory.
pub struct PreloadedWeightSource {
    config: String,
    weight_dtype: WeightDtype,
    names: Vec<String>,
    matrices: Mutex<HashMap<String, Matrix>>,
    tensors: Mutex<HashMap<String, Tensor>>,
    cpu_f32: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl PreloadedWeightSource {
    pub fn new(config: String, weight_dtype: WeightDtype) -> Self {
        Self {
            config,
            weight_dtype,
            names: Vec::new(),
            matrices: Mutex::new(HashMap::new()),
            tensors: Mutex::new(HashMap::new()),
            cpu_f32: HashMap::new(),
        }
    }

    pub fn insert_matrix(&mut self, name: String, matrix: Matrix) {
        self.names.push(name.clone());
        self.matrices.lock().unwrap().insert(name, matrix);
    }

    pub fn insert_tensor(&mut self, name: String, tensor: Tensor) {
        self.names.push(name.clone());
        self.tensors.lock().unwrap().insert(name, tensor);
    }

    pub fn insert_f32(&mut self, name: String, shape: Vec<usize>, data: Vec<f32>) {
        self.names.push(name.clone());
        self.cpu_f32.insert(name, (shape, data));
    }
}

impl WeightSource for PreloadedWeightSource {
    fn config_json(&self) -> Result<String> {
        Ok(self.config.clone())
    }

    fn contains(&self, name: &str) -> bool {
        self.cpu_f32.contains_key(name)
            || self.matrices.lock().unwrap().contains_key(name)
            || self.tensors.lock().unwrap().contains_key(name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn preferred_weight_dtype(&self) -> WeightDtype {
        self.weight_dtype
    }

    fn weight_dtype_of(&self, name: &str) -> WeightDtype {
        match self.weight_dtype {
            WeightDtype::Q4F32 if self.cpu_f32.contains_key(name) => WeightDtype::F16,
            dtype => dtype,
        }
    }

    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.cpu_f32
            .get(name)
            .cloned()
            .ok_or_else(|| MelatoninError::WeightLoad(format!("missing cpu f32 tensor {name}")))
    }

    fn take_preloaded_matrix(&self, name: &str) -> Option<Matrix> {
        self.matrices.lock().unwrap().remove(name)
    }

    fn take_preloaded_tensor(&self, name: &str) -> Option<Tensor> {
        self.tensors.lock().unwrap().remove(name)
    }
}

/// In-memory safetensors weight source (works on native and `wasm32-unknown-unknown`).
pub struct InMemorySafetensors {
    config: String,
    shards: Vec<Vec<u8>>,
    index: HashMap<String, usize>,
    weight_dtype: WeightDtype,
}

impl InMemorySafetensors {
    pub fn new(config_json: String, shards: Vec<Vec<u8>>) -> Result<Self> {
        let mut index = HashMap::new();
        for (shard_idx, bytes) in shards.iter().enumerate() {
            let st = SafeTensors::deserialize(bytes)
                .map_err(|e| MelatoninError::WeightLoad(format!("safetensors parse error: {e}")))?;
            for name in st.names() {
                index.insert(name.to_owned(), shard_idx);
            }
        }
        Ok(Self {
            config: config_json,
            shards,
            index,
            weight_dtype: WeightDtype::F32,
        })
    }

    pub fn with_weight_dtype(mut self, dtype: WeightDtype) -> Self {
        self.weight_dtype = dtype;
        self
    }
}

impl WeightSource for InMemorySafetensors {
    fn config_json(&self) -> Result<String> {
        Ok(self.config.clone())
    }

    fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.index.keys().cloned().collect()
    }

    fn preferred_weight_dtype(&self) -> WeightDtype {
        self.weight_dtype
    }

    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| MelatoninError::WeightLoad(format!("missing tensor {name}")))?;
        let st = SafeTensors::deserialize(&self.shards[shard_idx])
            .map_err(|e| MelatoninError::WeightLoad(format!("safetensors parse error: {e}")))?;
        let view = st
            .tensor(name)
            .map_err(|e| MelatoninError::WeightLoad(format!("tensor {name}: {e}")))?;
        decode_view_f32(name, view)
    }

    fn load_f16_packed(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>)> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| MelatoninError::WeightLoad(format!("missing tensor {name}")))?;
        let st = SafeTensors::deserialize(&self.shards[shard_idx])
            .map_err(|e| MelatoninError::WeightLoad(format!("safetensors parse error: {e}")))?;
        let view = st
            .tensor(name)
            .map_err(|e| MelatoninError::WeightLoad(format!("tensor {name}: {e}")))?;
        decode_view_f16_packed(name, view)
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use memmap2::Mmap;
    use serde::Deserialize;
    use std::fs::File;
    use std::path::{Path, PathBuf};

    #[derive(Deserialize)]
    struct SafetensorsIndex {
        weight_map: HashMap<String, String>,
    }

    /// Memory-mapped local checkpoint directory supporting single or sharded `.safetensors` files.
    pub struct SafetensorsDir {
        dir: PathBuf,
        mmaps: Vec<Mmap>,
        tensor_to_shard: HashMap<String, usize>,
        weight_dtype: WeightDtype,
    }

    impl SafetensorsDir {
        pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
            let dir = dir.as_ref().to_path_buf();
            let index_path = dir.join("model.safetensors.index.json");
            let single_path = dir.join("model.safetensors");

            let shard_files: Vec<PathBuf> = if index_path.exists() {
                let raw = std::fs::read_to_string(&index_path)?;
                let idx: SafetensorsIndex = serde_json::from_str(&raw)?;
                let mut unique: Vec<String> = idx.weight_map.into_values().collect();
                unique.sort();
                unique.dedup();
                unique.into_iter().map(|f| dir.join(f)).collect()
            } else if single_path.exists() {
                vec![single_path]
            } else {
                // Fallback: collect all *.safetensors sorted
                let mut found = Vec::new();
                for entry in std::fs::read_dir(&dir)? {
                    let p = entry?.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                        found.push(p);
                    }
                }
                found.sort();
                if found.is_empty() {
                    return Err(MelatoninError::WeightLoad(format!(
                        "no .safetensors files found in {}",
                        dir.display()
                    )));
                }
                found
            };

            let mut mmaps = Vec::with_capacity(shard_files.len());
            let mut tensor_to_shard = HashMap::new();

            for (shard_idx, path) in shard_files.iter().enumerate() {
                let file = File::open(path)?;
                // SAFETY: checkpoint files are read-only while mapped.
                let mmap = unsafe { Mmap::map(&file)? };
                let st = SafeTensors::deserialize(&mmap).map_err(|e| {
                    MelatoninError::WeightLoad(format!("failed to read {}: {e}", path.display()))
                })?;
                for name in st.names() {
                    tensor_to_shard.insert(name.to_owned(), shard_idx);
                }
                mmaps.push(mmap);
            }

            Ok(Self {
                dir,
                mmaps,
                tensor_to_shard,
                weight_dtype: WeightDtype::F32,
            })
        }

        pub fn with_weight_dtype(mut self, dtype: WeightDtype) -> Self {
            self.weight_dtype = dtype;
            self
        }
    }

    impl WeightSource for SafetensorsDir {
        fn config_json(&self) -> Result<String> {
            Ok(std::fs::read_to_string(self.dir.join("config.json"))?)
        }

        fn contains(&self, name: &str) -> bool {
            self.tensor_to_shard.contains_key(name)
        }

        fn tensor_names(&self) -> Vec<String> {
            self.tensor_to_shard.keys().cloned().collect()
        }

        fn preferred_weight_dtype(&self) -> WeightDtype {
            self.weight_dtype
        }

        fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            let &shard_idx = self
                .tensor_to_shard
                .get(name)
                .ok_or_else(|| MelatoninError::WeightLoad(format!("missing tensor {name}")))?;
            let st = SafeTensors::deserialize(&self.mmaps[shard_idx])
                .map_err(|e| MelatoninError::WeightLoad(format!("safetensors error: {e}")))?;
            let view = st
                .tensor(name)
                .map_err(|e| MelatoninError::WeightLoad(format!("tensor {name}: {e}")))?;
            decode_view_f32(name, view)
        }

        fn load_f16_packed(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>)> {
            let &shard_idx = self
                .tensor_to_shard
                .get(name)
                .ok_or_else(|| MelatoninError::WeightLoad(format!("missing tensor {name}")))?;
            let st = SafeTensors::deserialize(&self.mmaps[shard_idx])
                .map_err(|e| MelatoninError::WeightLoad(format!("safetensors error: {e}")))?;
            let view = st
                .tensor(name)
                .map_err(|e| MelatoninError::WeightLoad(format!("tensor {name}: {e}")))?;
            decode_view_f16_packed(name, view)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::SafetensorsDir;
