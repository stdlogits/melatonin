use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use crate::device::GpuContext;

/// Distinguishes explicit bind group layouts vs auto-derived layouts in the pipeline cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayoutKind {
    Auto,
    /// Fixed `@group(0)` ABI for custom WGSL hook shaders:
    /// - `@binding(0)`: `var<storage, read_write> site_data: array<f32>`
    /// - `@binding(1)`: `var<uniform> ctx: HookContext` (dynamic offset)
    /// - `@binding(2)`: `var<storage, read> params: array<f32>`
    /// - `@binding(3)`: `var<storage, read_write> state: array<f32>`
    /// - `@binding(4)`: `var<storage, read> positions: array<u32>` (resolved active positions in `0..seq_len`)
    CustomHook,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PipelineKey {
    source_hash: u64,
    entry_point: String,
    layout_kind: LayoutKind,
}

pub struct CachedPipeline {
    pub label: String,
    pub pipeline: wgpu::ComputePipeline,
    pub bind_group_layout: wgpu::BindGroupLayout,
}

/// Caches compiled `wgpu::ComputePipeline`s by WGSL source hash, entry point, and layout kind.
///
/// Built-in op shaders and runtime custom WGSL hooks share this cache, so changing hooks between
/// forward passes or decode steps never rebuilds the model or recompiles unchanged kernels.
pub struct KernelCache {
    ctx: Arc<GpuContext>,
    custom_hook_bgl: wgpu::BindGroupLayout,
    custom_hook_pl: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<PipelineKey, Arc<CachedPipeline>>>,
}

impl KernelCache {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        let custom_hook_bgl =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("melatonin-custom-hook-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: true,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

        let custom_hook_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("melatonin-custom-hook-pl"),
                bind_group_layouts: &[Some(&custom_hook_bgl)],
                immediate_size: 0,
            });

        Arc::new(Self {
            ctx,
            custom_hook_bgl,
            custom_hook_pl,
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    pub fn get_or_compile(
        &self,
        label: &str,
        wgsl_source: &str,
        entry_point: &str,
        layout_kind: LayoutKind,
    ) -> Arc<CachedPipeline> {
        let key = PipelineKey {
            source_hash: hash_str(wgsl_source),
            entry_point: entry_point.to_owned(),
            layout_kind,
        };

        if let Some(existing) = self.pipelines.lock().unwrap().get(&key) {
            return Arc::clone(existing);
        }

        let module = self
            .ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });

        let pipeline = match layout_kind {
            LayoutKind::Auto => {
                // Build explicit layout with dynamic uniform on binding 0? No: let's provide
                // explicit layout helper for built-in ops that use dynamic uniform offsets!
                self.ctx
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: None,
                        module: &module,
                        entry_point: Some(entry_point),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            }
            LayoutKind::CustomHook => {
                self.ctx
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: Some(&self.custom_hook_pl),
                        module: &module,
                        entry_point: Some(entry_point),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            }
        };

        let bind_group_layout = match layout_kind {
            LayoutKind::Auto => pipeline.get_bind_group_layout(0),
            LayoutKind::CustomHook => self.custom_hook_bgl.clone(),
        };

        let cached = Arc::new(CachedPipeline {
            label: label.to_owned(),
            pipeline,
            bind_group_layout,
        });
        self.pipelines
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&cached));
        cached
    }

    /// Compile and cache a built-in op pipeline whose `@group(0)` has dynamic-offset uniform at
    /// `uniform_binding` and storage buffers at the remaining bindings.
    pub fn get_or_compile_with_layout(
        &self,
        label: &str,
        wgsl_source: &str,
        entry_point: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> Arc<CachedPipeline> {
        let key = PipelineKey {
            source_hash: hash_str(wgsl_source),
            entry_point: entry_point.to_owned(),
            layout_kind: LayoutKind::Auto,
        };

        if let Some(existing) = self.pipelines.lock().unwrap().get(&key) {
            return Arc::clone(existing);
        }

        let bgl = self
            .ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            });
        let pl = self
            .ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let module = self
            .ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });
        let pipeline = self
            .ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });

        let cached = Arc::new(CachedPipeline {
            label: label.to_owned(),
            pipeline,
            bind_group_layout: bgl,
        });
        self.pipelines
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&cached));
        cached
    }

    pub fn cached_count(&self) -> usize {
        self.pipelines.lock().unwrap().len()
    }
}

fn hash_str(s: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut hasher);
    hasher.finish()
}

/// Convenience helper for declaring `@group(0)` bind group layout entries.
pub fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn bgl_uniform_dynamic(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}
