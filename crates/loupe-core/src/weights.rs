use std::collections::HashMap;

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::error::{LoupeError, Result};

/// Abstract source of model configuration and safetensors weights.
///
/// Implemented by `SafetensorsDir` (mmap on native) and `InMemorySafetensors` (native + wasm32).
pub trait WeightSource {
    fn config_json(&self) -> Result<String>;
    fn contains(&self, name: &str) -> bool;
    fn tensor_names(&self) -> Vec<String>;
    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)>;
}

/// Decode a safetensors tensor view (`BF16`, `F16`, or `F32`) into `Vec<f32>`.
fn decode_view_f32(name: &str, view: safetensors::tensor::TensorView<'_>) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape = view.shape().to_vec();
    let raw = view.data();
    let out = match view.dtype() {
        StDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        StDtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        StDtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        other => {
            return Err(LoupeError::WeightLoad(format!(
                "tensor {name} has unsupported dtype {other:?}"
            )));
        }
    };
    Ok((shape, out))
}

/// In-memory safetensors weight source (works on native and `wasm32-unknown-unknown`).
pub struct InMemorySafetensors {
    config: String,
    shards: Vec<Vec<u8>>,
    index: HashMap<String, usize>,
}

impl InMemorySafetensors {
    pub fn new(config_json: String, shards: Vec<Vec<u8>>) -> Result<Self> {
        let mut index = HashMap::new();
        for (shard_idx, bytes) in shards.iter().enumerate() {
            let st = SafeTensors::deserialize(bytes)
                .map_err(|e| LoupeError::WeightLoad(format!("safetensors parse error: {e}")))?;
            for name in st.names() {
                index.insert(name.to_owned(), shard_idx);
            }
        }
        Ok(Self {
            config: config_json,
            shards,
            index,
        })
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

    fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let &shard_idx = self
            .index
            .get(name)
            .ok_or_else(|| LoupeError::WeightLoad(format!("missing tensor {name}")))?;
        let st = SafeTensors::deserialize(&self.shards[shard_idx])
            .map_err(|e| LoupeError::WeightLoad(format!("safetensors parse error: {e}")))?;
        let view = st
            .tensor(name)
            .map_err(|e| LoupeError::WeightLoad(format!("tensor {name}: {e}")))?;
        decode_view_f32(name, view)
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
                    return Err(LoupeError::WeightLoad(format!(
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
                    LoupeError::WeightLoad(format!("failed to read {}: {e}", path.display()))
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
            })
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

        fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
            let &shard_idx = self
                .tensor_to_shard
                .get(name)
                .ok_or_else(|| LoupeError::WeightLoad(format!("missing tensor {name}")))?;
            let st = SafeTensors::deserialize(&self.mmaps[shard_idx])
                .map_err(|e| LoupeError::WeightLoad(format!("safetensors error: {e}")))?;
            let view = st
                .tensor(name)
                .map_err(|e| LoupeError::WeightLoad(format!("tensor {name}: {e}")))?;
            decode_view_f32(name, view)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::SafetensorsDir;
