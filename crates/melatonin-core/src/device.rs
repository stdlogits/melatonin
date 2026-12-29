use std::sync::{Arc, Mutex};

use bytemuck::Pod;
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::error::{MelatoninError, Result};

/// Details reported when the underlying `wgpu::Device` is lost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLostInfo {
    /// `"destroyed"` when explicitly destroyed via `destroy()`, otherwise `"unknown"`.
    pub reason: String,
    pub message: String,
}

type LostCallback = Box<dyn FnOnce(DeviceLostInfo) + Send>;
type OomWaiter = oneshot::Sender<String>;

fn format_adapter_name(info: &wgpu::AdapterInfo) -> String {
    let trimmed = info.name.trim();
    if !trimmed.is_empty() {
        return trimmed.to_owned();
    }
    let parts: Vec<&str> = [info.driver.trim(), info.driver_info.trim()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();
    if !parts.is_empty() {
        return parts.join(" ");
    }
    String::new()
}

/// Optional overrides for `GpuContext::new_with_options_async` (useful for testing portable
/// non-subgroup/non-f16 fallbacks or constrained mobile WebGPU limits).
#[derive(Debug, Clone, Default)]
pub struct GpuInitOptions {
    pub disable_subgroups: bool,
    pub disable_shader_f16: bool,
    pub max_storage_buffer_binding_size_cap: Option<u64>,
}

/// Shared `wgpu` device, queue, adapter limits, and helper utilities.
///
/// Works identically on native (Metal / Vulkan / DX12) and `wasm32-unknown-unknown` (browser WebGPU).
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub limits: wgpu::Limits,
    pub adapter_name: String,
    pub has_timestamp_query: bool,
    pub has_subgroups: bool,
    pub has_shader_f16: bool,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub runtime_subgroup_size: u32,
    pub dummy_storage: wgpu::Buffer,
    pub dummy_storage_rw: wgpu::Buffer,
    lost_info: Arc<Mutex<Option<DeviceLostInfo>>>,
    lost_callbacks: Arc<Mutex<Vec<LostCallback>>>,
    last_oom: Arc<Mutex<Option<String>>>,
    oom_waiters: Arc<Mutex<Vec<OomWaiter>>>,
}

impl GpuContext {
    /// Asynchronously request a high-performance WebGPU adapter and device with maximum supported
    /// storage buffer limits and optional hardware compute features (`subgroups`, `shader-f16`).
    pub async fn new_async() -> Result<Arc<Self>> {
        Self::new_with_options_async(GpuInitOptions::default()).await
    }

    /// Asynchronously initialize a `GpuContext` with explicit capability/limit overrides.
    pub async fn new_with_options_async(opts: GpuInitOptions) -> Result<Arc<Self>> {
        let instance = wgpu::Instance::default();
        let mut adapter_opt = None;
        let mut last_err = String::new();
        for pref in [
            wgpu::PowerPreference::HighPerformance,
            wgpu::PowerPreference::None,
            wgpu::PowerPreference::LowPower,
        ] {
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: pref,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
            {
                Ok(a) => {
                    adapter_opt = Some(a);
                    break;
                }
                Err(e) => {
                    last_err = format!("{e}");
                }
            }
        }
        let adapter = adapter_opt.ok_or_else(|| {
            MelatoninError::GpuInit(format!("request_adapter failed: {last_err}"))
        })?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();

        let storage_binding_cap = opts
            .max_storage_buffer_binding_size_cap
            .map(|cap| cap.min(adapter_limits.max_storage_buffer_binding_size))
            .unwrap_or(adapter_limits.max_storage_buffer_binding_size);

        let maxed_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: storage_binding_cap,
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: adapter_limits.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: adapter_limits.max_compute_workgroup_size_z,
            max_compute_workgroups_per_dimension: adapter_limits
                .max_compute_workgroups_per_dimension,
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage,
            ..Default::default()
        };

        #[cfg(not(target_arch = "wasm32"))]
        let base_features = if adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        #[cfg(target_arch = "wasm32")]
        let base_features = wgpu::Features::empty();

        let want_subgroups =
            !opts.disable_subgroups && adapter_features.contains(wgpu::Features::SUBGROUP);
        let want_f16 =
            !opts.disable_shader_f16 && adapter_features.contains(wgpu::Features::SHADER_F16);

        let mut full_features = base_features;
        if want_subgroups {
            full_features |= wgpu::Features::SUBGROUP;
        }
        if want_f16 {
            full_features |= wgpu::Features::SHADER_F16;
        }

        // Resilient request_device ladder for desktop & mobile browsers:
        // 1. Full optional features (subgroups + shader-f16) + maxed limits
        // 2. shader-f16 only (without subgroups) + maxed limits
        // 3. Base features + maxed limits
        // 4. Empty features + conservative default limits (capped by adapter limits)
        let conservative_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size.min(256 * 1024 * 1024),
            max_storage_buffer_binding_size: storage_binding_cap.min(128 * 1024 * 1024),
            ..wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits)
        };
        let mut candidates: Vec<(wgpu::Features, wgpu::Limits)> = Vec::with_capacity(4);
        candidates.push((full_features, maxed_limits.clone()));
        if want_subgroups && want_f16 {
            candidates.push((
                base_features | wgpu::Features::SHADER_F16,
                maxed_limits.clone(),
            ));
        }
        if full_features != base_features {
            candidates.push((base_features, maxed_limits));
        }
        candidates.push((wgpu::Features::empty(), conservative_limits));

        let mut dev_result = None;
        let mut dev_err = String::new();
        for (req_features, req_limits) in candidates {
            match adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("melatonin-device"),
                    required_features: req_features,
                    required_limits: req_limits,
                    ..Default::default()
                })
                .await
            {
                Ok(pair) => {
                    dev_result = Some((pair.0, pair.1, req_features));
                    break;
                }
                Err(e) => {
                    dev_err = format!("{e}");
                }
            }
        }
        let (device, queue, enabled_features) = dev_result
            .ok_or_else(|| MelatoninError::GpuInit(format!("request_device failed: {dev_err}")))?;
        let has_timestamp_query = enabled_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let has_subgroups = enabled_features.contains(wgpu::Features::SUBGROUP);
        let has_shader_f16 = enabled_features.contains(wgpu::Features::SHADER_F16);
        let subgroup_min_size = adapter_info.subgroup_min_size;
        let subgroup_max_size = adapter_info.subgroup_max_size;

        let lost_info: Arc<Mutex<Option<DeviceLostInfo>>> = Arc::new(Mutex::new(None));
        let lost_callbacks: Arc<Mutex<Vec<LostCallback>>> = Arc::new(Mutex::new(Vec::new()));
        let last_oom: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let oom_waiters: Arc<Mutex<Vec<OomWaiter>>> = Arc::new(Mutex::new(Vec::new()));

        {
            let lost_slot = Arc::clone(&lost_info);
            let cbs_slot = Arc::clone(&lost_callbacks);
            let oom_waiters_slot = Arc::clone(&oom_waiters);
            device.set_device_lost_callback(move |reason, message| {
                let reason_str = match reason {
                    wgpu::DeviceLostReason::Destroyed => "destroyed",
                    wgpu::DeviceLostReason::Unknown => "unknown",
                }
                .to_owned();
                let info = DeviceLostInfo {
                    reason: reason_str,
                    message,
                };
                if let Ok(mut guard) = lost_slot.lock() {
                    *guard = Some(info.clone());
                }
                let callbacks: Vec<LostCallback> = cbs_slot
                    .lock()
                    .map(|mut g| std::mem::take(&mut *g))
                    .unwrap_or_default();
                for cb in callbacks {
                    cb(info.clone());
                }
                // Drop pending OOM waiters so they resolve cleanly on device loss.
                if let Ok(mut g) = oom_waiters_slot.lock() {
                    g.clear();
                }
            });
        }

        {
            let oom_slot = Arc::clone(&last_oom);
            let waiters_slot = Arc::clone(&oom_waiters);
            device.on_uncaptured_error(Arc::new(move |err| match err {
                wgpu::Error::OutOfMemory { source } => {
                    let msg = source.to_string();
                    if let Ok(mut guard) = oom_slot.lock() {
                        *guard = Some(msg.clone());
                    }
                    let waiters: Vec<OomWaiter> = waiters_slot
                        .lock()
                        .map(|mut g| std::mem::take(&mut *g))
                        .unwrap_or_default();
                    for tx in waiters {
                        let _ = tx.send(msg.clone());
                    }
                }
                wgpu::Error::Internal {
                    source,
                    description,
                } => {
                    let lower = description.to_ascii_lowercase();
                    if lower.contains("out of memory") || lower.contains("oom") {
                        let msg = format!("{description}: {source}");
                        if let Ok(mut guard) = oom_slot.lock() {
                            *guard = Some(msg.clone());
                        }
                        let waiters: Vec<OomWaiter> = waiters_slot
                            .lock()
                            .map(|mut g| std::mem::take(&mut *g))
                            .unwrap_or_default();
                        for tx in waiters {
                            let _ = tx.send(msg.clone());
                        }
                    }
                }
                wgpu::Error::Validation { description, .. } => {
                    if std::env::var_os("MELATONIN_LOG_WGPU").is_some() {
                        eprintln!("[wgpu validation] {description}");
                    }
                }
            }));
        }

        let limits = device.limits();
        let dummy_storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("melatonin-dummy-storage"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let dummy_storage_rw = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("melatonin-dummy-storage-rw"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let mut ctx = Self {
            device,
            queue,
            limits,
            adapter_name: format_adapter_name(&adapter_info),
            has_timestamp_query,
            has_subgroups,
            has_shader_f16,
            subgroup_min_size,
            subgroup_max_size,
            runtime_subgroup_size: if has_subgroups && subgroup_min_size == subgroup_max_size {
                subgroup_min_size
            } else {
                0
            },
            dummy_storage,
            dummy_storage_rw,
            lost_info,
            lost_callbacks,
            last_oom,
            oom_waiters,
        };

        // When adapter reports a variable subgroup size range (e.g. Apple Metal reports 4..64 even
        // though Apple GPUs execute 32-lane simdgroups), probe the actual runtime subgroup width
        // with a 1-workgroup shader so we can unlock zero-barrier SG32 kernels safely across all OSes.
        if ctx.has_subgroups && ctx.runtime_subgroup_size == 0 {
            ctx.runtime_subgroup_size = ctx.probe_runtime_subgroup_size_async().await;
        }

        Ok(Arc::new(ctx))
    }

    /// Synchronously initialize a `GpuContext` on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Arc<Self>> {
        pollster::block_on(Self::new_async())
    }

    /// Synchronously initialize a `GpuContext` with explicit capability/limit overrides on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_with_options_blocking(opts: GpuInitOptions) -> Result<Arc<Self>> {
        pollster::block_on(Self::new_with_options_async(opts))
    }

    /// Probe the actual runtime `@builtin(subgroup_size)` for a 1D `@workgroup_size(128, 1, 1)`
    /// compute shader (returns `0` if probing fails or subgroup reduction doesn't match `sg_size`).
    async fn probe_runtime_subgroup_size_async(&self) -> u32 {
        let src = crate::ops::shaders_fast::wgsl_with_subgroups(
            r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let ones = subgroupAdd(1u);
    if (lid.x == 0u) {
        out[0] = sg_size;
        out[1] = ones;
    }
}
"#,
        );
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sg-probe-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("sg-probe-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("sg-probe"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sg-probe"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let out_buf = self.create_storage_buffer("sg-probe-out", 16);
        let stg = self.create_staging_read_buffer("sg-probe-stg", 16);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sg-probe-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out_buf.as_entire_binding(),
            }],
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sg-probe"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sg-probe"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stg, 0, 16);
        self.queue.submit([enc.finish()]);
        let res = self.read_staging_u32_async(&stg, 2).await;
        out_buf.destroy();
        match res {
            Ok(v)
                if v.len() == 2
                    && v[0] == v[1]
                    && v[0].is_power_of_two()
                    && v[0] >= 4
                    && v[0] <= 64 =>
            {
                v[0]
            }
            _ => 0,
        }
    }

    /// True when subgroup reductions over 64-lane rows are guaranteed not to cross row boundaries
    /// (covers Apple=32, NVIDIA=32, AMD=32/64, Intel=8/16/32, Mali=16, Adreno=64).
    #[inline]
    pub fn can_use_subgroup_64(&self) -> bool {
        self.has_subgroups && self.subgroup_min_size >= 4 && self.subgroup_max_size <= 64
    }

    /// True when hardware subgroup size is verified to be exactly 32 (zero-barrier warp reductions).
    #[inline]
    pub fn can_use_subgroup_32_exact(&self) -> bool {
        self.has_subgroups && self.runtime_subgroup_size == 32
    }

    /// Returns device-lost details if this device has been lost or destroyed.
    pub fn device_lost_info(&self) -> Option<DeviceLostInfo> {
        self.lost_info.lock().ok().and_then(|g| g.clone())
    }

    /// Returns `true` if the underlying WebGPU device has been lost or destroyed.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost_info().is_some()
    }

    /// Returns the most recent uncaptured out-of-memory error message, if any.
    pub fn last_oom_error(&self) -> Option<String> {
        self.last_oom.lock().ok().and_then(|g| g.clone())
    }

    /// Consume and return the most recent uncaptured out-of-memory error message, if any.
    pub fn take_last_oom_error(&self) -> Option<String> {
        self.last_oom.lock().ok().and_then(|mut g| g.take())
    }

    /// Fail fast with a typed `MelatoninError::DeviceLost` if the device is already lost.
    pub fn check_not_lost(&self) -> Result<()> {
        if let Some(info) = self.device_lost_info() {
            return Err(MelatoninError::DeviceLost {
                reason: info.reason,
                message: info.message,
            });
        }
        Ok(())
    }

    /// Register a one-shot callback fired when the device is lost (or immediately if already lost).
    pub fn on_device_lost<F>(&self, cb: F)
    where
        F: FnOnce(DeviceLostInfo) + Send + 'static,
    {
        if let Some(info) = self.device_lost_info() {
            cb(info);
            return;
        }
        if let Ok(mut guard) = self.lost_callbacks.lock() {
            // Re-check under the lock in case the device was lost concurrently.
            if let Some(info) = self.device_lost_info() {
                drop(guard);
                cb(info);
                return;
            }
            guard.push(Box::new(cb));
        }
    }

    /// Wait asynchronously until the device is lost and return its `DeviceLostInfo`.
    pub async fn wait_device_lost_async(&self) -> DeviceLostInfo {
        if let Some(info) = self.device_lost_info() {
            return info;
        }
        let (tx, rx) = oneshot::channel();
        self.on_device_lost(move |info| {
            let _ = tx.send(info);
        });
        rx.await.unwrap_or(DeviceLostInfo {
            reason: "unknown".to_owned(),
            message: "device lost channel closed".to_owned(),
        })
    }

    /// Wait until the GPU has done all it was given so far, so what the queue kept of the uploads
    /// is free again.
    pub async fn settled_async(&self) {
        let (tx, rx) = oneshot::channel();
        self.queue.submit([]);
        self.queue.on_submitted_work_done(move || {
            let _ = tx.send(());
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let _ = rx.await;
    }

    /// Wait asynchronously for the next uncaptured out-of-memory error (`None` if device is lost).
    pub async fn wait_next_oom_async(&self) -> Option<String> {
        if self.is_device_lost() {
            return None;
        }
        let (tx, rx) = oneshot::channel();
        if let Ok(mut guard) = self.oom_waiters.lock() {
            if self.is_device_lost() {
                return None;
            }
            guard.push(tx);
        }
        rx.await.ok()
    }

    /// Explicitly destroy the underlying GPU device (triggers `device_lost` callbacks).
    pub fn destroy(&self) {
        self.device.destroy();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }

    pub(crate) fn classify_map_error(&self, raw: String) -> MelatoninError {
        if let Some(info) = self.device_lost_info() {
            return MelatoninError::DeviceLost {
                reason: info.reason,
                message: info.message,
            };
        }
        if let Some(oom) = self.take_last_oom_error() {
            return MelatoninError::OutOfMemory(oom);
        }
        let lower = raw.to_ascii_lowercase();
        if lower.contains("device") && lower.contains("lost") {
            return MelatoninError::DeviceLost {
                reason: "unknown".to_owned(),
                message: raw,
            };
        }
        if lower.contains("out of memory") || lower.contains("oom") {
            return MelatoninError::OutOfMemory(raw);
        }
        MelatoninError::BufferMap(raw)
    }

    pub fn create_storage_buffer(&self, label: &str, size_bytes: u64) -> wgpu::Buffer {
        let size = size_bytes.max(4);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn create_storage_buffer_init(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        if bytes.is_empty() {
            return self.create_storage_buffer(label, 4);
        }
        let unpadded = bytes.len() as u64;
        let align_mask = wgpu::COPY_BUFFER_ALIGNMENT - 1;
        let padded = ((unpadded + align_mask) & !align_mask).max(wgpu::COPY_BUFFER_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        // Guard against `mapped_at_creation` failures if the device was just lost or hit OOM,
        // avoiding `wgpu::util::DeviceExt::create_buffer_init`'s `.expect(...)` panic.
        if let Ok(mut view) = buffer.get_mapped_range_mut(..) {
            view.slice(..bytes.len()).copy_from_slice(bytes);
            drop(view);
            buffer.unmap();
        }
        buffer
    }

    /// A `MAP_READ | COPY_DST` buffer that is destroyed when dropped (see [`OwnedBuffer`]).
    pub fn create_staging_read_buffer(&self, label: &str, size_bytes: u64) -> OwnedBuffer {
        let size = size_bytes.max(4);
        OwnedBuffer(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }))
    }

    /// Asynchronously map a `MAP_READ` staging buffer and return its `f32` contents.
    pub async fn read_staging_f32_async(
        &self,
        staging: &wgpu::Buffer,
        num_elems: usize,
    ) -> Result<Vec<f32>> {
        self.check_not_lost()?;
        if num_elems == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (num_elems * std::mem::size_of::<f32>()) as u64;
        let slice = staging.slice(..byte_len);
        let (tx, rx) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let map_res = rx
            .await
            .map_err(|_| self.classify_map_error("map_async channel dropped".into()))?;
        map_res.map_err(|e| self.classify_map_error(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| self.classify_map_error(format!("{e:?}")))?;
        let data: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(data)
    }

    /// Asynchronously map a `MAP_READ` staging buffer and return its `u32` contents.
    pub async fn read_staging_u32_async(
        &self,
        staging: &wgpu::Buffer,
        num_elems: usize,
    ) -> Result<Vec<u32>> {
        self.check_not_lost()?;
        if num_elems == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (num_elems * std::mem::size_of::<u32>()) as u64;
        let slice = staging.slice(..byte_len);
        let (tx, rx) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let map_res = rx
            .await
            .map_err(|_| self.classify_map_error("map_async channel dropped".into()))?;
        map_res.map_err(|e| self.classify_map_error(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| self.classify_map_error(format!("{e:?}")))?;
        let data: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(data)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_staging_f32_blocking(
        &self,
        staging: &wgpu::Buffer,
        num_elems: usize,
    ) -> Result<Vec<f32>> {
        pollster::block_on(self.read_staging_f32_async(staging, num_elems))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_staging_u32_blocking(
        &self,
        staging: &wgpu::Buffer,
        num_elems: usize,
    ) -> Result<Vec<u32>> {
        pollster::block_on(self.read_staging_u32_async(staging, num_elems))
    }
}

/// A buffer that is destroyed when it is dropped.
///
/// wgpu's WebGPU backend drops a buffer without calling `GPUBuffer.destroy()`, so in the browser
/// a dropped buffer keeps its memory until the page's garbage collector happens to run. A run of
/// one-off readbacks (a weight gather per neuron chunk, say) then piles up gigabytes of dead
/// staging in the GPU process before it is freed. Destroying on drop frees each one as soon as
/// the work that used it completes (WebGPU and wgpu-core both defer the free past submitted work),
/// on every backend.
///
/// Only a buffer whose every use is submitted before it is dropped belongs in one: destroying a
/// buffer that a recorded but unsubmitted command buffer references makes that submit fail.
/// Staging read buffers qualify, since each is read back (or abandoned with its encoder) before
/// it goes out of scope.
pub struct OwnedBuffer(wgpu::Buffer);

impl OwnedBuffer {
    pub fn new(buffer: wgpu::Buffer) -> Self {
        Self(buffer)
    }
}

impl std::ops::Deref for OwnedBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        &self.0
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

const UNIFORM_CHUNK_BYTES: usize = 256 * 1024;

struct UniformChunk {
    buffer: wgpu::Buffer,
    cpu: Vec<u8>,
    cursor: usize,
}

impl Drop for UniformChunk {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// Queued compute dispatch recorded into `UniformArena` when compute-pass batching is enabled.
pub(crate) struct BatchedDispatch {
    pub pipeline: Arc<crate::kernel::CachedPipeline>,
    pub bind_group: wgpu::BindGroup,
    pub uniform_offset: u32,
    pub wg_x: u32,
    pub wg_y: u32,
}

/// Chunked uniform arena for encoding an entire forward pass into one `CommandEncoder`.
///
/// Each dispatch pushes a `Pod` uniform struct at aligned offset and binds `(chunk_idx, offset)`
/// with a dynamic uniform offset. `upload()` copies each touched chunk once right before
/// `queue.submit()`. Chunks are never reallocated mid-pass, so earlier bind groups remain valid.
///
/// When compute-pass batching is enabled (`enable_pass_batching()`), consecutive compute
/// dispatches accumulate in `batched` and replay inside a single `wgpu::ComputePass` on
/// `flush_compute_pass(encoder)`, eliminating hundreds of per-op compute pass transitions on
/// Metal / Dawn / WebKit without altering any shader or numerical result.
pub struct UniformArena {
    ctx: Arc<GpuContext>,
    align: usize,
    chunks: Vec<UniformChunk>,
    active_chunk: usize,
    batch_enabled: bool,
    batched: Vec<BatchedDispatch>,
}

impl UniformArena {
    pub fn new(ctx: Arc<GpuContext>) -> Self {
        let align = (ctx.limits.min_uniform_buffer_offset_alignment as usize).max(256);
        let mut arena = Self {
            ctx,
            align,
            chunks: Vec::new(),
            active_chunk: 0,
            batch_enabled: false,
            batched: Vec::new(),
        };
        arena.alloc_chunk();
        arena
    }

    /// Enable coalescing consecutive compute dispatches into a single `wgpu::ComputePass`.
    #[inline]
    pub(crate) fn enable_pass_batching(&mut self) {
        self.batch_enabled = true;
    }

    #[inline]
    pub(crate) fn is_batching(&self) -> bool {
        self.batch_enabled
    }

    #[inline]
    pub(crate) fn push_dispatch(
        &mut self,
        pipeline: Arc<crate::kernel::CachedPipeline>,
        bind_group: wgpu::BindGroup,
        uniform_offset: u32,
        wg_x: u32,
        wg_y: u32,
    ) {
        self.batched.push(BatchedDispatch {
            pipeline,
            bind_group,
            uniform_offset,
            wg_x,
            wg_y,
        });
    }

    /// Replay all queued compute dispatches into one `wgpu::ComputePass` and clear the queue.
    /// Must be called before any non-compute command (`copy_buffer_to_buffer`, `clear_buffer`),
    /// custom unbatched pass, or `encoder.finish()`.
    #[inline]
    pub(crate) fn flush_compute_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.batched.is_empty() {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("melatonin-batched-compute"),
            timestamp_writes: None,
        });
        for d in &self.batched {
            pass.set_pipeline(&d.pipeline.pipeline);
            pass.set_bind_group(0, &d.bind_group, &[d.uniform_offset]);
            pass.dispatch_workgroups(d.wg_x, d.wg_y, 1);
        }
        drop(pass);
        self.batched.clear();
    }

    /// Flush any queued compute dispatches and disable pass batching so subsequent standalone
    /// ops outside the batched scope dispatch immediately.
    #[inline]
    pub(crate) fn finish_pass_batching(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.flush_compute_pass(encoder);
        self.batch_enabled = false;
    }

    fn alloc_chunk(&mut self) {
        let buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("melatonin-uniform-arena"),
            size: UNIFORM_CHUNK_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.chunks.push(UniformChunk {
            buffer,
            cpu: vec![0u8; UNIFORM_CHUNK_BYTES],
            cursor: 0,
        });
    }

    /// Append a uniform value and return `(chunk_index, dynamic_byte_offset)`.
    pub fn push<T: Pod>(&mut self, value: &T) -> (usize, u32) {
        let bytes = bytemuck::bytes_of(value);
        let slot_size = bytes.len().div_ceil(self.align) * self.align;
        assert!(
            slot_size <= UNIFORM_CHUNK_BYTES,
            "uniform struct larger than chunk"
        );

        if self.chunks[self.active_chunk].cursor + slot_size > UNIFORM_CHUNK_BYTES {
            self.active_chunk += 1;
            if self.active_chunk >= self.chunks.len() {
                self.alloc_chunk();
            }
            self.chunks[self.active_chunk].cursor = 0;
        }

        let chunk = &mut self.chunks[self.active_chunk];
        let offset = chunk.cursor;
        chunk.cpu[offset..offset + bytes.len()].copy_from_slice(bytes);
        chunk.cursor += slot_size;
        (self.active_chunk, offset as u32)
    }

    pub fn chunk_buffer(&self, chunk_idx: usize) -> &wgpu::Buffer {
        &self.chunks[chunk_idx].buffer
    }

    pub fn binding(&self, chunk_idx: usize) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.chunks[chunk_idx].buffer,
            offset: 0,
            size: std::num::NonZeroU64::new(self.align as u64),
        })
    }

    /// Upload all written uniform bytes to GPU before `queue.submit()`.
    pub fn upload(&self) {
        debug_assert!(
            self.batched.is_empty(),
            "UniformArena::upload called with {} unflushed batched compute dispatches",
            self.batched.len()
        );
        for chunk in &self.chunks[..=self.active_chunk] {
            if chunk.cursor > 0 {
                self.ctx
                    .queue
                    .write_buffer(&chunk.buffer, 0, &chunk.cpu[..chunk.cursor]);
            }
        }
    }

    /// Reset cursors for the next forward pass (reusing GPU buffers).
    pub fn reset(&mut self) {
        for chunk in &mut self.chunks {
            chunk.cursor = 0;
        }
        self.active_chunk = 0;
        self.batch_enabled = false;
        self.batched.clear();
    }
}

/// Reusable pool of `UniformArena`s so per-token forwards never allocate/destroy 256 KB
/// GPU uniform buffers and host vectors on every step.
pub struct UniformPool {
    ctx: Arc<GpuContext>,
    free: std::sync::Mutex<Vec<UniformArena>>,
}

impl UniformPool {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            free: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn acquire(self: &Arc<Self>) -> PooledUniformArena {
        let arena = self
            .free
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| UniformArena::new(Arc::clone(&self.ctx)));
        PooledUniformArena {
            arena: Some(arena),
            pool: Arc::clone(self),
        }
    }
}

/// Borrowed `UniformArena` that resets and returns to `UniformPool` on drop.
pub struct PooledUniformArena {
    arena: Option<UniformArena>,
    pool: Arc<UniformPool>,
}

impl std::ops::Deref for PooledUniformArena {
    type Target = UniformArena;
    fn deref(&self) -> &Self::Target {
        self.arena.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for PooledUniformArena {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.arena.as_mut().unwrap()
    }
}

impl Drop for PooledUniformArena {
    fn drop(&mut self) {
        if let Some(mut arena) = self.arena.take() {
            arena.reset();
            let mut free = self.pool.free.lock().unwrap();
            // Keep at most 4 arenas (<= 1 MB total); trim extra chunks on oversized arenas.
            if free.len() < 4 {
                if arena.chunks.len() > 2 {
                    arena.chunks.truncate(2);
                }
                free.push(arena);
            }
        }
    }
}
