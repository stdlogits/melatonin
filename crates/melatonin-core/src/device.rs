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

/// Shared `wgpu` device, queue, adapter limits, and helper utilities.
///
/// Works identically on native (Metal / Vulkan / DX12) and `wasm32-unknown-unknown` (browser WebGPU).
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub limits: wgpu::Limits,
    pub adapter_name: String,
    pub has_timestamp_query: bool,
    pub dummy_storage: wgpu::Buffer,
    pub dummy_storage_rw: wgpu::Buffer,
    lost_info: Arc<Mutex<Option<DeviceLostInfo>>>,
    lost_callbacks: Arc<Mutex<Vec<LostCallback>>>,
    last_oom: Arc<Mutex<Option<String>>>,
    oom_waiters: Arc<Mutex<Vec<OomWaiter>>>,
}

impl GpuContext {
    /// Asynchronously request a high-performance WebGPU adapter and device with maximum supported
    /// storage buffer limits.
    pub async fn new_async() -> Result<Arc<Self>> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| MelatoninError::GpuInit(format!("request_adapter failed: {e}")))?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let required_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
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
        let required_features = if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        #[cfg(target_arch = "wasm32")]
        let required_features = wgpu::Features::empty();
        let has_timestamp_query = required_features.contains(wgpu::Features::TIMESTAMP_QUERY);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("melatonin-device"),
                required_features,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| MelatoninError::GpuInit(format!("request_device failed: {e}")))?;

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
                wgpu::Error::Validation { .. } => {}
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

        Ok(Arc::new(Self {
            device,
            queue,
            limits,
            adapter_name: format_adapter_name(&adapter_info),
            has_timestamp_query,
            dummy_storage,
            dummy_storage_rw,
            lost_info,
            lost_callbacks,
            last_oom,
            oom_waiters,
        }))
    }

    /// Synchronously initialize a `GpuContext` on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Arc<Self>> {
        pollster::block_on(Self::new_async())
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

/// Chunked uniform arena for encoding an entire forward pass into one `CommandEncoder`.
///
/// Each dispatch pushes a `Pod` uniform struct at aligned offset and binds `(chunk_idx, offset)`
/// with a dynamic uniform offset. `upload()` copies each touched chunk once right before
/// `queue.submit()`. Chunks are never reallocated mid-pass, so earlier bind groups remain valid.
pub struct UniformArena {
    ctx: Arc<GpuContext>,
    align: usize,
    chunks: Vec<UniformChunk>,
    active_chunk: usize,
}

impl UniformArena {
    pub fn new(ctx: Arc<GpuContext>) -> Self {
        let align = (ctx.limits.min_uniform_buffer_offset_alignment as usize).max(256);
        let mut arena = Self {
            ctx,
            align,
            chunks: Vec::new(),
            active_chunk: 0,
        };
        arena.alloc_chunk();
        arena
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
