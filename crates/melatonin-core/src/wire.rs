//! Versioned JSON + binary-buffer wire format for `HookProgram`.
//!
//! External steering / interpretability engines (such as `drowse-core`) emit this format as data
//! without linking `melatonin-core` or `wgpu`. Both `melatonin-py` and `melatonin-wasm` decode
//! through this single validator and decoder.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::{MelatoninError, Result};
use crate::hooks::{
    CustomWorkgroups, HookAction, HookProgram, PatchSource, PhaseFilter, PositionSpec, ReadSpec,
    WriteOp,
};
use crate::tensor::Tensor;

/// Current supported hook-program wire format version.
/// Decoders strictly require `format == HOOK_PROGRAM_WIRE_VERSION` and refuse any other version.
pub const HOOK_PROGRAM_WIRE_VERSION: u32 = 1;

fn default_one_u32() -> u32 {
    1
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_main() -> String {
    "main".to_owned()
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Top-level versioned wire envelope for a `HookProgram`.
///
/// Each entry in `actions` receives sequential `action_id = 0..actions.len()`, which directly
/// indexes `PreparedHookProgram::set_active(&[bool])`.
///
/// Optional `state_slots` declares persistent `StateBank` slots (`slot_name -> element_count`)
/// that are auto-allocated zeroed on first use and zeroed in place across `Session::reset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookProgramWire {
    pub format: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub state_slots: BTreeMap<String, usize>,
    pub actions: Vec<WireAction>,
}

/// Position selection in wire format.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WirePositionSpec {
    #[default]
    All,
    Last,
    Range {
        start: usize,
        end: usize,
    },
    Indices {
        indices: Vec<u32>,
    },
    Absolute {
        indices: Vec<u32>,
    },
    FromAbs {
        start: usize,
    },
}

impl From<WirePositionSpec> for PositionSpec {
    fn from(p: WirePositionSpec) -> Self {
        match p {
            WirePositionSpec::All => PositionSpec::All,
            WirePositionSpec::Last => PositionSpec::Last,
            WirePositionSpec::Range { start, end } => PositionSpec::Range { start, end },
            WirePositionSpec::Indices { indices } => PositionSpec::Indices(indices),
            WirePositionSpec::Absolute { indices } => PositionSpec::Absolute(indices),
            WirePositionSpec::FromAbs { start } => PositionSpec::FromAbsolute(start),
        }
    }
}

impl From<&PositionSpec> for WirePositionSpec {
    fn from(p: &PositionSpec) -> Self {
        match p {
            PositionSpec::All => WirePositionSpec::All,
            PositionSpec::Last => WirePositionSpec::Last,
            PositionSpec::Range { start, end } => WirePositionSpec::Range {
                start: *start,
                end: *end,
            },
            PositionSpec::Indices(indices) => WirePositionSpec::Indices {
                indices: indices.clone(),
            },
            PositionSpec::Absolute(indices) => WirePositionSpec::Absolute {
                indices: indices.clone(),
            },
            PositionSpec::FromAbsolute(start) => WirePositionSpec::FromAbs { start: *start },
        }
    }
}

/// Phase / step filter in wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WirePhaseFilter {
    #[default]
    Any,
    Prefill,
    Decode,
    StepRange {
        start: usize,
        end: usize,
    },
}

impl From<WirePhaseFilter> for PhaseFilter {
    fn from(p: WirePhaseFilter) -> Self {
        match p {
            WirePhaseFilter::Any => PhaseFilter::Any,
            WirePhaseFilter::Prefill => PhaseFilter::PrefillOnly,
            WirePhaseFilter::Decode => PhaseFilter::DecodeOnly,
            WirePhaseFilter::StepRange { start, end } => PhaseFilter::StepRange { start, end },
        }
    }
}

impl From<PhaseFilter> for WirePhaseFilter {
    fn from(p: PhaseFilter) -> Self {
        match p {
            PhaseFilter::Any => WirePhaseFilter::Any,
            PhaseFilter::PrefillOnly => WirePhaseFilter::Prefill,
            PhaseFilter::DecodeOnly => WirePhaseFilter::Decode,
            PhaseFilter::StepRange { start, end } => WirePhaseFilter::StepRange { start, end },
        }
    }
}

/// Workgroup dispatch strategy for `custom_wgsl` in wire format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireWorkgroups {
    #[default]
    Auto,
    PerRow,
    Explicit {
        dims: [u32; 3],
    },
}

impl From<WireWorkgroups> for CustomWorkgroups {
    fn from(w: WireWorkgroups) -> Self {
        match w {
            WireWorkgroups::Auto => CustomWorkgroups::Auto,
            WireWorkgroups::PerRow => CustomWorkgroups::PerRow,
            WireWorkgroups::Explicit { dims } => CustomWorkgroups::Explicit(dims),
        }
    }
}

impl From<CustomWorkgroups> for WireWorkgroups {
    fn from(w: CustomWorkgroups) -> Self {
        match w {
            CustomWorkgroups::Auto => WireWorkgroups::Auto,
            CustomWorkgroups::PerRow => WireWorkgroups::PerRow,
            CustomWorkgroups::Explicit(dims) => WireWorkgroups::Explicit { dims },
        }
    }
}

/// One action entry in `HookProgramWire::actions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum WireAction {
    Read {
        site: String,
        #[serde(default)]
        tag: Option<String>,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
        #[serde(default, skip_serializing_if = "is_false")]
        before_writes: bool,
    },
    ReadUnits {
        site: String,
        #[serde(default)]
        tag: Option<String>,
        indices: Vec<u32>,
        #[serde(default = "default_one_u32")]
        unit_width: u32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
        #[serde(default, skip_serializing_if = "is_false")]
        before_writes: bool,
    },
    Cache {
        site: String,
        slot: String,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
        #[serde(default, skip_serializing_if = "is_false")]
        before_writes: bool,
    },
    Add {
        site: String,
        buf_idx: usize,
        #[serde(default = "default_one_f32")]
        scale: f32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    ProjectOut {
        site: String,
        read_buf_idx: usize,
        write_buf_idx: usize,
        rank: usize,
        dim: usize,
        #[serde(default = "default_one_f32")]
        scale: f32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    SetUnits {
        site: String,
        indices: Vec<u32>,
        val_buf_idx: usize,
        #[serde(default = "default_one_u32")]
        unit_width: u32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    ScaleShiftUnits {
        site: String,
        indices: Vec<u32>,
        scale_buf_idx: usize,
        shift_buf_idx: usize,
        #[serde(default = "default_one_u32")]
        unit_width: u32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    MeanAblateUnits {
        site: String,
        indices: Vec<u32>,
        #[serde(default = "default_one_u32")]
        unit_width: u32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    Patch {
        site: String,
        #[serde(default)]
        buf_idx: Option<usize>,
        #[serde(default)]
        shape: Option<Vec<usize>>,
        #[serde(default)]
        cache_slot: Option<String>,
        #[serde(default = "default_one_f32")]
        alpha: f32,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
    CustomWgsl {
        site: String,
        source: String,
        #[serde(default = "default_main")]
        entry_point: String,
        #[serde(default)]
        params_buf_idx: Option<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        uniforms: Vec<u32>,
        #[serde(default)]
        state_slot: Option<String>,
        #[serde(default)]
        workgroups: WireWorkgroups,
        #[serde(default)]
        positions: WirePositionSpec,
        #[serde(default)]
        phase: WirePhaseFilter,
    },
}

/// Validate and decode a versioned wire JSON string plus binary `f32` payload buffers into a `HookProgram`.
///
/// Refuses any `format != HOOK_PROGRAM_WIRE_VERSION`, unknown fields, or out-of-range buffer indices.
/// Actions are registered in exact `actions` array order so `action_id == array_index`.
pub fn decode_hook_program_wire(
    json: &str,
    buffers: &[&[f32]],
    gpu_cache: Option<&HashMap<String, Tensor>>,
) -> Result<HookProgram> {
    let wire: HookProgramWire = serde_json::from_str(json)
        .map_err(|e| MelatoninError::InvalidHook(format!("invalid hook wire JSON: {e}")))?;
    if wire.format != HOOK_PROGRAM_WIRE_VERSION {
        return Err(MelatoninError::InvalidHook(format!(
            "unsupported hook program wire format version {} (supported: {HOOK_PROGRAM_WIRE_VERSION})",
            wire.format
        )));
    }

    let get_buf = |idx: usize, role: &str| -> Result<Vec<f32>> {
        buffers.get(idx).map(|s| s.to_vec()).ok_or_else(|| {
            MelatoninError::InvalidHook(format!(
                "wire {role} buf_idx {idx} out of range (got {} buffers)",
                buffers.len()
            ))
        })
    };

    let mut prog = HookProgram::new();
    for (slot_name, slot_len) in wire.state_slots {
        if slot_len == 0 {
            return Err(MelatoninError::InvalidHook(format!(
                "wire state_slots['{slot_name}'] length must be >= 1"
            )));
        }
        prog.declare_state(slot_name, slot_len);
    }
    for entry in wire.actions {
        match entry {
            WireAction::Read {
                site,
                tag,
                positions,
                phase,
                before_writes,
            } => {
                let tag_str = tag.unwrap_or_else(|| site.clone());
                if before_writes {
                    prog.read_full_before_writes(site, tag_str, positions.into(), phase.into());
                } else {
                    prog.read_full_tagged(site, tag_str, positions.into(), phase.into());
                }
            }
            WireAction::ReadUnits {
                site,
                tag,
                indices,
                unit_width,
                positions,
                phase,
                before_writes,
            } => {
                let tag_str = tag.unwrap_or_else(|| site.clone());
                if before_writes {
                    prog.read_units_before_writes(
                        site,
                        tag_str,
                        indices,
                        unit_width,
                        positions.into(),
                        phase.into(),
                    );
                } else {
                    prog.read_units(
                        site,
                        tag_str,
                        indices,
                        unit_width,
                        positions.into(),
                        phase.into(),
                    );
                }
            }
            WireAction::Cache {
                site,
                slot,
                positions,
                phase,
                before_writes,
            } => {
                if before_writes {
                    prog.cache_to_gpu_before_writes(site, slot, positions.into(), phase.into());
                } else {
                    prog.cache_to_gpu(site, slot, positions.into(), phase.into());
                }
            }
            WireAction::Add {
                site,
                buf_idx,
                scale,
                positions,
                phase,
            } => {
                let vector = get_buf(buf_idx, "add")?;
                prog.write(
                    site,
                    WriteOp::Add { vector, scale },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::ProjectOut {
                site,
                read_buf_idx,
                write_buf_idx,
                rank,
                dim,
                scale,
                positions,
                phase,
            } => {
                let read_rows = get_buf(read_buf_idx, "project_out.read")?;
                let write_rows = get_buf(write_buf_idx, "project_out.write")?;
                if read_rows.len() != rank * dim || write_rows.len() != rank * dim {
                    return Err(MelatoninError::InvalidHook(format!(
                        "project_out on '{site}' expects rank*dim ({}*{}) floats, got read={} write={}",
                        rank,
                        dim,
                        read_rows.len(),
                        write_rows.len()
                    )));
                }
                prog.write(
                    site,
                    WriteOp::ProjectOut {
                        read_rows,
                        write_rows,
                        rank,
                        dim,
                        scale,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::SetUnits {
                site,
                indices,
                val_buf_idx,
                unit_width,
                positions,
                phase,
            } => {
                let values = get_buf(val_buf_idx, "set_units")?;
                prog.write(
                    site,
                    WriteOp::SetUnits {
                        indices,
                        values,
                        unit_width,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::ScaleShiftUnits {
                site,
                indices,
                scale_buf_idx,
                shift_buf_idx,
                unit_width,
                positions,
                phase,
            } => {
                let scale = get_buf(scale_buf_idx, "scale_shift_units.scale")?;
                let shift = get_buf(shift_buf_idx, "scale_shift_units.shift")?;
                prog.write(
                    site,
                    WriteOp::ScaleShiftUnits {
                        indices,
                        scale,
                        shift,
                        unit_width,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::MeanAblateUnits {
                site,
                indices,
                unit_width,
                positions,
                phase,
            } => {
                prog.write(
                    site,
                    WriteOp::MeanAblateUnits {
                        indices,
                        unit_width,
                    },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::Patch {
                site,
                buf_idx,
                shape,
                cache_slot,
                alpha,
                positions,
                phase,
            } => {
                let source = match (buf_idx, cache_slot) {
                    (Some(_), Some(_)) => {
                        return Err(MelatoninError::InvalidHook(format!(
                            "patch on '{site}' cannot set both buf_idx and cache_slot"
                        )));
                    }
                    (None, None) => {
                        return Err(MelatoninError::InvalidHook(format!(
                            "patch on '{site}' requires either buf_idx or cache_slot"
                        )));
                    }
                    (None, Some(slot)) => {
                        let t = gpu_cache
                            .and_then(|c| c.get(&slot))
                            .ok_or_else(|| {
                                MelatoninError::InvalidHook(format!(
                                    "GPU cache slot '{slot}' not found"
                                ))
                            })?
                            .clone();
                        PatchSource::GpuTensor(t)
                    }
                    (Some(idx), None) => {
                        let values = get_buf(idx, "patch")?;
                        let sh = shape.unwrap_or_else(|| vec![values.len()]);
                        PatchSource::HostData { values, shape: sh }
                    }
                };
                prog.write(
                    site,
                    WriteOp::Patch { source, alpha },
                    positions.into(),
                    phase.into(),
                );
            }
            WireAction::CustomWgsl {
                site,
                source,
                entry_point,
                params_buf_idx,
                uniforms,
                state_slot,
                workgroups,
                positions,
                phase,
            } => {
                if uniforms.len() > 8 {
                    return Err(MelatoninError::InvalidHook(format!(
                        "custom_wgsl on '{site}' accepts at most 8 u32 uniforms, got {}",
                        uniforms.len()
                    )));
                }
                let mut u_arr = [0u32; 8];
                u_arr[..uniforms.len()].copy_from_slice(&uniforms);
                let params = match params_buf_idx {
                    Some(idx) => get_buf(idx, "custom_wgsl.params")?,
                    None => Vec::new(),
                };
                prog.write(
                    site,
                    WriteOp::CustomWgsl {
                        source,
                        entry_point,
                        params,
                        uniforms: u_arr,
                        state_slot,
                        workgroups: workgroups.into(),
                    },
                    positions.into(),
                    phase.into(),
                );
            }
        }
    }
    Ok(prog)
}

/// Encode a `HookProgram` into the versioned wire format `(json, buffers)` in exact `action_id` order.
///
/// Returns an error if the program contains `PatchSource::GpuTensor` (which cannot be serialized
/// to host float buffers).
pub fn encode_hook_program_wire(program: &HookProgram) -> Result<(String, Vec<Vec<f32>>)> {
    let mut buffers: Vec<Vec<f32>> = Vec::new();
    let mut push_buf = |v: &[f32]| -> usize {
        let idx = buffers.len();
        buffers.push(v.to_vec());
        idx
    };

    let mut actions = Vec::with_capacity(program.action_count());
    for (site, sa) in program.iter_ordered() {
        let site = site.to_owned();
        let entry = match &sa.action {
            HookAction::Read {
                tag,
                spec: ReadSpec::Full,
                positions,
                phase,
                before_writes,
            } => WireAction::Read {
                site: site.clone(),
                tag: if *tag == site {
                    None
                } else {
                    Some(tag.clone())
                },
                positions: positions.into(),
                phase: (*phase).into(),
                before_writes: *before_writes,
            },
            HookAction::Read {
                tag,
                spec:
                    ReadSpec::Units {
                        indices,
                        unit_width,
                    },
                positions,
                phase,
                before_writes,
            } => WireAction::ReadUnits {
                site: site.clone(),
                tag: if *tag == site {
                    None
                } else {
                    Some(tag.clone())
                },
                indices: indices.clone(),
                unit_width: *unit_width,
                positions: positions.into(),
                phase: (*phase).into(),
                before_writes: *before_writes,
            },
            HookAction::CacheToGpu {
                slot,
                positions,
                phase,
                before_writes,
            } => WireAction::Cache {
                site,
                slot: slot.clone(),
                positions: positions.into(),
                phase: (*phase).into(),
                before_writes: *before_writes,
            },
            HookAction::Write {
                op,
                positions,
                phase,
            } => match op {
                WriteOp::Add { vector, scale } => WireAction::Add {
                    site,
                    buf_idx: push_buf(vector),
                    scale: *scale,
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
                WriteOp::ProjectOut {
                    read_rows,
                    write_rows,
                    rank,
                    dim,
                    scale,
                } => WireAction::ProjectOut {
                    site,
                    read_buf_idx: push_buf(read_rows),
                    write_buf_idx: push_buf(write_rows),
                    rank: *rank,
                    dim: *dim,
                    scale: *scale,
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
                WriteOp::SetUnits {
                    indices,
                    values,
                    unit_width,
                } => WireAction::SetUnits {
                    site,
                    indices: indices.clone(),
                    val_buf_idx: push_buf(values),
                    unit_width: *unit_width,
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
                WriteOp::ScaleShiftUnits {
                    indices,
                    scale,
                    shift,
                    unit_width,
                } => WireAction::ScaleShiftUnits {
                    site,
                    indices: indices.clone(),
                    scale_buf_idx: push_buf(scale),
                    shift_buf_idx: push_buf(shift),
                    unit_width: *unit_width,
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
                WriteOp::MeanAblateUnits {
                    indices,
                    unit_width,
                } => WireAction::MeanAblateUnits {
                    site,
                    indices: indices.clone(),
                    unit_width: *unit_width,
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
                WriteOp::Patch { source, alpha } => match source {
                    PatchSource::HostData { values, shape } => WireAction::Patch {
                        site,
                        buf_idx: Some(push_buf(values)),
                        shape: Some(shape.clone()),
                        cache_slot: None,
                        alpha: *alpha,
                        positions: positions.into(),
                        phase: (*phase).into(),
                    },
                    PatchSource::GpuTensor(_) => {
                        return Err(MelatoninError::InvalidHook(format!(
                            "cannot encode PatchSource::GpuTensor on '{site}' to wire format"
                        )));
                    }
                },
                WriteOp::CustomWgsl {
                    source,
                    entry_point,
                    params,
                    uniforms,
                    state_slot,
                    workgroups,
                } => WireAction::CustomWgsl {
                    site,
                    source: source.clone(),
                    entry_point: entry_point.clone(),
                    params_buf_idx: if params.is_empty() {
                        None
                    } else {
                        Some(push_buf(params))
                    },
                    uniforms: if uniforms == &[0u32; 8] {
                        Vec::new()
                    } else {
                        uniforms.to_vec()
                    },
                    state_slot: state_slot.clone(),
                    workgroups: (*workgroups).into(),
                    positions: positions.into(),
                    phase: (*phase).into(),
                },
            },
        };
        actions.push(entry);
    }

    let wire = HookProgramWire {
        format: HOOK_PROGRAM_WIRE_VERSION,
        state_slots: program.state_slots.clone(),
        actions,
    };
    let json = serde_json::to_string(&wire).map_err(|e| {
        MelatoninError::InvalidHook(format!("failed to encode hook wire JSON: {e}"))
    })?;
    Ok((json, buffers))
}
