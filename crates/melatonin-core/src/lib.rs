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
pub mod wire;

pub use cache::{LayerCache, Session, StateBank};
pub use device::GpuContext;
pub use error::{MelatoninError, Result};
pub use hooks::{
    CustomWorkgroups, ForwardOutput, HookAction, HookProgram, PatchSource, Phase, PhaseFilter,
    PositionSpec, PreparedHookProgram, ReadResult, ReadSpec, RunContext, SiteAction, WriteOp,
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
pub use wire::{
    decode_hook_program_wire, encode_hook_program_wire, HookProgramWire, WireAction,
    WirePhaseFilter, WirePositionSpec, WireWorkgroups, HOOK_PROGRAM_WIRE_VERSION,
};

#[cfg(not(target_arch = "wasm32"))]
pub use weights::SafetensorsDir;
