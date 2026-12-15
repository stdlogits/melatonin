use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::GpuContext;
use crate::error::{MelatoninError, Result};

/// Element type of GPU activation tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    U32,
}

impl DType {
    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::U32 => 4,
        }
    }
}

/// Storage type of model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightDtype {
    F32,
    F16,
}

/// Size-bucketed pool of reusable GPU storage buffers for scratch activations.
pub struct BufferPool {
    ctx: Arc<GpuContext>,
    free: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    allocated_bytes: AtomicU64,
    in_use_bytes: AtomicU64,
    peak_allocated_bytes: AtomicU64,
    peak_in_use_bytes: AtomicU64,
}

const MAX_POOLED_PER_SIZE: usize = 32;

impl BufferPool {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            free: Mutex::new(HashMap::new()),
            allocated_bytes: AtomicU64::new(0),
            in_use_bytes: AtomicU64::new(0),
            peak_allocated_bytes: AtomicU64::new(0),
            peak_in_use_bytes: AtomicU64::new(0),
        })
    }

    pub fn acquire(self: &Arc<Self>, label: &str, size_bytes: u64) -> Arc<PooledBuffer> {
        let size = size_bytes.max(4);
        let reused = {
            let mut map = self.free.lock().unwrap();
            map.get_mut(&size).and_then(|v| v.pop())
        };
        let buf = match reused {
            Some(b) => b,
            None => {
                let alloc = self.allocated_bytes.fetch_add(size, Ordering::Relaxed) + size;
                self.peak_allocated_bytes
                    .fetch_max(alloc, Ordering::Relaxed);
                self.ctx.create_storage_buffer(label, size)
            }
        };
        let in_use = self.in_use_bytes.fetch_add(size, Ordering::Relaxed) + size;
        self.peak_in_use_bytes.fetch_max(in_use, Ordering::Relaxed);
        Arc::new(PooledBuffer {
            buffer: Some(buf),
            size,
            pool: Some(Arc::clone(self)),
        })
    }

    fn release(&self, size: u64, buf: wgpu::Buffer) {
        self.in_use_bytes.fetch_sub(size, Ordering::Relaxed);
        let mut map = self.free.lock().unwrap();
        let bucket = map.entry(size).or_default();
        if bucket.len() < MAX_POOLED_PER_SIZE {
            bucket.push(buf);
        } else {
            self.allocated_bytes.fetch_sub(size, Ordering::Relaxed);
        }
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    pub fn in_use_bytes(&self) -> u64 {
        self.in_use_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_allocated_bytes(&self) -> u64 {
        self.peak_allocated_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_in_use_bytes(&self) -> u64 {
        self.peak_in_use_bytes.load(Ordering::Relaxed)
    }

    pub fn reset_peak(&self) {
        self.peak_allocated_bytes.store(
            self.allocated_bytes.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        self.peak_in_use_bytes
            .store(self.in_use_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

/// GPU storage buffer optionally backed by a `BufferPool`.
pub struct PooledBuffer {
    buffer: Option<wgpu::Buffer>,
    size: u64,
    pool: Option<Arc<BufferPool>>,
}

impl PooledBuffer {
    pub fn unpooled(buffer: wgpu::Buffer, size: u64) -> Arc<Self> {
        Arc::new(Self {
            buffer: Some(buffer),
            size,
            pool: None,
        })
    }

    pub fn raw(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("buffer dropped")
    }

    pub fn size_bytes(&self) -> u64 {
        self.size
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let (Some(pool), Some(buf)) = (&self.pool, self.buffer.take()) {
            pool.release(self.size, buf);
        }
    }
}

/// Lightweight handle to a GPU-resident tensor.
#[derive(Clone)]
pub struct Tensor {
    buf: Arc<PooledBuffer>,
    shape: Vec<usize>,
    dtype: DType,
}

impl Tensor {
    pub fn from_pooled(buf: Arc<PooledBuffer>, shape: Vec<usize>, dtype: DType) -> Self {
        Self { buf, shape, dtype }
    }

    pub fn unpooled(ctx: &GpuContext, label: &str, shape: Vec<usize>, dtype: DType) -> Self {
        let numel: usize = shape.iter().product();
        let size_bytes = (numel * dtype.byte_size()).max(4) as u64;
        let buffer = ctx.create_storage_buffer(label, size_bytes);
        Self {
            buf: PooledBuffer::unpooled(buffer, size_bytes),
            shape,
            dtype,
        }
    }

    pub fn from_f32_slice(
        ctx: &GpuContext,
        label: &str,
        shape: Vec<usize>,
        data: &[f32],
    ) -> Result<Self> {
        let numel: usize = shape.iter().product();
        if numel != data.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "shape {shape:?} has {numel} elements, got {}",
                data.len()
            )));
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buffer = ctx.create_storage_buffer_init(label, bytes);
        let size_bytes = bytes.len().max(4) as u64;
        Ok(Self {
            buf: PooledBuffer::unpooled(buffer, size_bytes),
            shape,
            dtype: DType::F32,
        })
    }

    pub fn from_u32_slice(
        ctx: &GpuContext,
        label: &str,
        shape: Vec<usize>,
        data: &[u32],
    ) -> Result<Self> {
        let numel: usize = shape.iter().product();
        if numel != data.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "shape {shape:?} has {numel} elements, got {}",
                data.len()
            )));
        }
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let buffer = ctx.create_storage_buffer_init(label, bytes);
        let size_bytes = bytes.len().max(4) as u64;
        Ok(Self {
            buf: PooledBuffer::unpooled(buffer, size_bytes),
            shape,
            dtype: DType::U32,
        })
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        self.buf.raw()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_size(&self) -> u64 {
        (self.numel() * self.dtype.byte_size()) as u64
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self> {
        let new_numel: usize = new_shape.iter().product();
        if new_numel != self.numel() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "cannot reshape {:?} ({}) to {new_shape:?} ({new_numel})",
                self.shape,
                self.numel()
            )));
        }
        Ok(Self {
            buf: Arc::clone(&self.buf),
            shape: new_shape,
            dtype: self.dtype,
        })
    }

    /// Copy tensor contents back to host asynchronously (`f32`).
    pub async fn to_vec_f32_async(&self, ctx: &GpuContext) -> Result<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "expected F32 tensor, got {:?}",
                self.dtype
            )));
        }
        let numel = self.numel();
        if numel == 0 {
            return Ok(Vec::new());
        }
        let byte_len = self.byte_size();
        let staging = ctx.create_staging_read_buffer("tensor-readback", byte_len);
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tensor-readback-enc"),
            });
        encoder.copy_buffer_to_buffer(self.buffer(), 0, &staging, 0, byte_len);
        ctx.queue.submit([encoder.finish()]);
        ctx.read_staging_f32_async(&staging, numel).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn to_vec_f32_blocking(&self, ctx: &GpuContext) -> Result<Vec<f32>> {
        pollster::block_on(self.to_vec_f32_async(ctx))
    }
}

/// One row-contiguous storage buffer chunk of a weight `Matrix`.
#[derive(Clone)]
pub struct MatrixChunk {
    pub buffer: Arc<wgpu::Buffer>,
    pub row_start: usize,
    pub rows: usize,
    pub cols: usize,
}

/// 2D weight matrix `[rows, cols]` automatically row-sharded to fit under
/// `max_storage_buffer_binding_size` on both native and browser WebGPU.
#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub dtype: WeightDtype,
    pub chunks: Vec<MatrixChunk>,
}

impl Matrix {
    pub fn from_f32(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        data: &[f32],
    ) -> Result<Self> {
        if rows * cols != data.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "matrix {label} shape [{rows}, {cols}] expects {}, got {}",
                rows * cols,
                data.len()
            )));
        }
        let max_binding = ctx.limits.max_storage_buffer_binding_size as usize;
        let row_bytes = cols * std::mem::size_of::<f32>();
        let max_rows_per_chunk = (max_binding / row_bytes.max(1)).max(1);
        // Align chunk row counts to a multiple of 16 when sharding (for tiled GEMM cleanliness)
        let chunk_rows = if max_rows_per_chunk >= rows {
            rows
        } else {
            (max_rows_per_chunk / 16).max(1) * 16
        };

        let mut chunks = Vec::new();
        let mut row_start = 0;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let slice = &data[row_start * cols..(row_start + count) * cols];
            let chunk_label = if chunks.is_empty() && count == rows {
                label.to_owned()
            } else {
                format!("{label}#chunk{}", chunks.len())
            };
            let buffer =
                Arc::new(ctx.create_storage_buffer_init(&chunk_label, bytemuck::cast_slice(slice)));
            chunks.push(MatrixChunk {
                buffer,
                row_start,
                rows: count,
                cols,
            });
            row_start += count;
        }

        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::F32,
            chunks,
        })
    }

    /// Create a packed-f16 weight matrix (`[rows, cols]` where each row holds `ceil(cols / 2)`
    /// `u32` words, each packing two IEEE-754 f16 values via `pack2x16float` / `unpack2x16float`).
    /// Requires no `shader-f16` WebGPU feature; activations and accumulation stay f32.
    pub fn from_f16_packed(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        packed: &[u32],
    ) -> Result<Self> {
        let k_packed = cols.div_ceil(2);
        if rows * k_packed != packed.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "f16 matrix {label} shape [{rows}, {cols}] expects {} packed u32s, got {}",
                rows * k_packed,
                packed.len()
            )));
        }
        let max_binding = ctx.limits.max_storage_buffer_binding_size as usize;
        let row_bytes = k_packed * std::mem::size_of::<u32>();
        let max_rows_per_chunk = (max_binding / row_bytes.max(1)).max(1);
        let chunk_rows = if max_rows_per_chunk >= rows {
            rows
        } else {
            (max_rows_per_chunk / 16).max(1) * 16
        };

        let mut chunks = Vec::new();
        let mut row_start = 0;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let slice = &packed[row_start * k_packed..(row_start + count) * k_packed];
            let chunk_label = if chunks.is_empty() && count == rows {
                label.to_owned()
            } else {
                format!("{label}#f16chunk{}", chunks.len())
            };
            let buffer =
                Arc::new(ctx.create_storage_buffer_init(&chunk_label, bytemuck::cast_slice(slice)));
            chunks.push(MatrixChunk {
                buffer,
                row_start,
                rows: count,
                cols,
            });
            row_start += count;
        }

        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::F16,
            chunks,
        })
    }

    /// Convert f32 row-major `[rows, cols]` data into a packed-f16 GPU `Matrix`.
    pub fn from_f32_as_f16(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        data: &[f32],
    ) -> Result<Self> {
        if rows * cols != data.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "matrix {label} shape [{rows}, {cols}] expects {}, got {}",
                rows * cols,
                data.len()
            )));
        }
        let packed = pack_f32_rows_to_f16(rows, cols, data);
        Self::from_f16_packed(ctx, label, rows, cols, &packed)
    }

    /// Total GPU weight bytes stored across all chunks.
    pub fn byte_size(&self) -> u64 {
        match self.dtype {
            WeightDtype::F32 => (self.rows * self.cols * 4) as u64,
            WeightDtype::F16 => (self.rows * self.cols.div_ceil(2) * 4) as u64,
        }
    }
}

/// Pack row-major `[rows, cols]` f32 values into `[rows, ceil(cols / 2)]` `u32` words
/// (low 16 bits = col `2j`, high 16 bits = col `2j + 1`, zero-padded if `cols` is odd).
pub fn pack_f32_rows_to_f16(rows: usize, cols: usize, data: &[f32]) -> Vec<u32> {
    let k_packed = cols.div_ceil(2);
    let mut out = Vec::with_capacity(rows * k_packed);
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        for j in 0..k_packed {
            let lo = half::f16::from_f32(row[j * 2]).to_bits() as u32;
            let hi = if j * 2 + 1 < cols {
                half::f16::from_f32(row[j * 2 + 1]).to_bits() as u32
            } else {
                0
            };
            out.push(lo | (hi << 16));
        }
    }
    out
}
