pub mod cache;
pub mod cpu;
pub mod device;
pub mod error;
pub mod fast;
pub mod hooks;
pub mod kernel;
pub mod lens_bundle;
pub mod mlc;
pub mod model;
pub mod ops;
pub mod site;
pub mod tensor;
pub mod weights;
pub mod wire;

pub use cache::{LayerCache, Session, StateBank};
pub use cpu::{CpuModel, CpuPreloadedWeightSource, CpuSession};
pub use device::{DeviceLostInfo, GpuContext, GpuInitOptions, OwnedBuffer};
pub use error::{MelatoninError, Result};
pub use fast::FastGenerateOptions;
pub use hooks::{
    CustomWorkgroups, ForwardOutput, HOOK_FLAG_COLD, HookAction, HookProgram, HostForwardOutput,
    LogitsMode, PatchSource, Phase, PhaseFilter, PositionSpec, PreparedHookProgram, ReadResult,
    ReadSpec, RunContext, SiteAction, WriteOp,
};
pub use lens_bundle::{
    LENS_BUNDLE_FORMAT, LensBundle, LensBundleMeta, LensKind, LensPoint, VocabGram,
};
pub use mlc::{
    MlcModelMeta, decode_mlc_f32_bytes, decode_mlc_q4_pair_cpu, decode_mlc_u32_bytes,
    normalize_mlc_config, upload_mlc_q4_pair,
};
pub use model::{
    HeadWeights, LensMatrix, LoadedModel, MemoryStats, ModelInfo, NeuronWeights, NormKind,
    NormWeights, OvWeights,
};
pub use ops::Ops;
pub use ops::hook_ops::{CustomWgslCall, CustomWgslOutput};
pub use ops::interp::{
    FootprintReadResult, LensAggregateResult, LensReadResult, LogitPenalties,
    MultiLayerLensReadResult, ReadRowForm, SaeTopKResult, SaeWeights, SampleParams, SampleResult,
    TopKLogitsOptions, TopKLogitsResult, TopUnitsResult,
};
pub use ops::profiler::OpTimingEntry;
pub use site::{SiteDescriptor, SiteId, SiteKind};
pub use tensor::{DType, Matrix, Tensor, WeightDtype, dequantize_q4_f32_cpu};
pub use weights::{
    InMemorySafetensors, PreloadedWeightSource, WeightSource, decode_raw_f16_packed, decode_raw_f32,
};
pub use wire::{
    HOOK_PROGRAM_WIRE_VERSION, HookProgramWire, WireAction, WirePhaseFilter, WirePositionSpec,
    WireWorkgroups, decode_hook_program_wire, encode_hook_program_wire,
};

#[cfg(not(target_arch = "wasm32"))]
pub use mlc::MlcDir;
#[cfg(not(target_arch = "wasm32"))]
pub use weights::SafetensorsDir;
