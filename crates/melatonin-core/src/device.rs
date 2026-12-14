use std::sync::Arc;

use bytemuck::Pod;
use futures_channel::oneshot;
use wgpu::util::DeviceExt;

use crate::error::{MelatoninError, Result};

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
        let required_features = if adapter
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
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
            adapter_name: adapter_info.name,
            has_timestamp_query,
            dummy_storage,
            dummy_storage_rw,
        }))
    }

    /// Synchronously initialize a `GpuContext` on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Arc<Self>> {
        pollster::block_on(Self::new_async())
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
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    pub fn create_staging_read_buffer(&self, label: &str, size_bytes: u64) -> wgpu::Buffer {
        let size = size_bytes.max(4);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// Asynchronously map a `MAP_READ` staging buffer and return its `f32` contents.
    pub async fn read_staging_f32_async(
        &self,
        staging: &wgpu::Buffer,
        num_elems: usize,
    ) -> Result<Vec<f32>> {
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
            .map_err(|_| MelatoninError::BufferMap("map_async channel dropped".into()))?;
        map_res.map_err(|e| MelatoninError::BufferMap(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| MelatoninError::BufferMap(format!("{e:?}")))?;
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
            .map_err(|_| MelatoninError::BufferMap("map_async channel dropped".into()))?;
        map_res.map_err(|e| MelatoninError::BufferMap(format!("{e:?}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| MelatoninError::BufferMap(format!("{e:?}")))?;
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

const UNIFORM_CHUNK_BYTES: usize = 256 * 1024;

struct UniformChunk {
    buffer: wgpu::Buffer,
    cpu: Vec<u8>,
    cursor: usize,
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
