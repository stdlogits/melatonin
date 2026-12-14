pub mod cache;
pub mod device;
pub mod error;
pub mod hooks;
pub mod kernel;
pub mod model;
pub mod ops;
pub mod site;
pub mod tensor;
pub mod weights;

pub use cache::{LayerCache, Session, StateBank};
pub use device::GpuContext;
pub use error::{MelatoninError, Result};
pub use hooks::{
    ForwardOutput, HookAction, HookProgram, PatchSource, Phase, PhaseFilter, PositionSpec,
    PreparedHookProgram, ReadResult, ReadSpec, RunContext, WriteOp,
};
pub use model::{HeadWeights, LoadedModel, MemoryStats, ModelInfo, NeuronWeights};
pub use ops::interp::{
    FootprintReadResult, LensReadResult, SaeTopKResult, SaeWeights, SampleParams, SampleResult,
    TopUnitsResult,
};
pub use ops::profiler::OpTimingEntry;
pub use ops::Ops;
pub use site::{SiteDescriptor, SiteId, SiteKind};
pub use tensor::{DType, Matrix, Tensor, WeightDtype};
pub use weights::{
    decode_raw_f16_packed, decode_raw_f32, InMemorySafetensors, PreloadedWeightSource, WeightSource,
};

#[cfg(not(target_arch = "wasm32"))]
pub use weights::SafetensorsDir;
