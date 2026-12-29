use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::{GpuContext, OwnedBuffer};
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

/// Storage precision for 2-D model weight `Matrix` buffers.
///
/// Activations, residuals, caches, hooks, and matmul accumulators are always `f32` regardless of
/// `WeightDtype`. Under `F16`, all 2-D linear projection and token embedding/unembedding matrices
/// are stored as packed IEEE `f16` (two values per `u32`, unpacked via `unpack2x16float`), while
/// 1-D parameters (norms, biases, DeltaNet `A_log`/`dt_bias`), learned positional embeddings
/// (`wpe.weight`), small `conv1d` weights, per-layer scalars, and 3-D stacked sparse MoE expert
/// tensors intentionally stay `f32` for numerical fidelity at negligible memory cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightDtype {
    /// All weights stored in `f32` (default for native safetensors).
    F32,
    /// 2-D `Matrix` weights stored as packed IEEE `f16` (default for browser safetensors);
    /// 1-D norms/biases, `wpe.weight`, `conv1d`, scalars, and 3-D MoE tensors stay `f32`.
    F16,
    /// MLC `q4f32_1`: 4-bit unsigned nibbles packed 8 per `u32` (`[rows, cols / 8]`),
    /// symmetric zero-point `7`, with one `f32` scale per group of 32 input elements
    /// (`[rows, cols / 32]`): `w = (f32((word >> (4 * i)) & 15) - 7.0) * scale[row, col / 32]`.
    /// Norms and 1-D parameters remain `f32`.
    Q4F32,
}

/// Size-bucketed pool of reusable GPU storage buffers for scratch activations.
pub struct BufferPool {
    ctx: Arc<GpuContext>,
    free: Mutex<HashMap<u64, Vec<wgpu::Buffer>>>,
    /// Evicted buffers held until after the enclosing `queue.submit()` so we never destroy a
    /// buffer referenced by an unsubmitted command encoder.
    evicted: Mutex<Vec<wgpu::Buffer>>,
    /// The attention-pattern sizes still pooled, oldest first.
    pattern_sizes: Mutex<VecDeque<u64>>,
    allocated_bytes: AtomicU64,
    in_use_bytes: AtomicU64,
    peak_allocated_bytes: AtomicU64,
    peak_in_use_bytes: AtomicU64,
}

const MAX_POOLED_PER_SIZE: usize = 32;

pub(crate) const PATTERN_LABEL: &str = "attn-pattern";
pub(crate) const PATTERN_SLICE_LABEL: &str = "hook-attn-pattern-slice";
/// An attention pattern's size grows with the sequence, so decoding asks for a new one at every
/// token. Only this many of the latest sizes stay pooled.
const MAX_PATTERN_SIZES: usize = 8;

impl BufferPool {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            free: Mutex::new(HashMap::new()),
            evicted: Mutex::new(Vec::new()),
            pattern_sizes: Mutex::new(VecDeque::new()),
            allocated_bytes: AtomicU64::new(0),
            in_use_bytes: AtomicU64::new(0),
            peak_allocated_bytes: AtomicU64::new(0),
            peak_in_use_bytes: AtomicU64::new(0),
        })
    }

    pub fn acquire(self: &Arc<Self>, label: &str, size_bytes: u64) -> Arc<PooledBuffer> {
        let size = size_bytes.max(4);
        if label == PATTERN_LABEL || label == PATTERN_SLICE_LABEL {
            self.note_pattern_size(size);
        }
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

    fn note_pattern_size(&self, size: u64) {
        let mut sizes = self.pattern_sizes.lock().unwrap();
        if sizes.contains(&size) {
            return;
        }
        sizes.push_back(size);
        if sizes.len() <= MAX_PATTERN_SIZES {
            return;
        }
        let Some(old) = sizes.pop_front() else { return };
        let bucket = self.free.lock().unwrap().remove(&old).unwrap_or_default();
        self.allocated_bytes
            .fetch_sub(old * bucket.len() as u64, Ordering::Relaxed);
        self.evicted.lock().unwrap().extend(bucket);
    }

    fn release(&self, size: u64, buf: wgpu::Buffer) {
        self.in_use_bytes.fetch_sub(size, Ordering::Relaxed);
        let mut map = self.free.lock().unwrap();
        let bucket = map.entry(size).or_default();
        if bucket.len() < MAX_POOLED_PER_SIZE {
            bucket.push(buf);
        } else {
            self.allocated_bytes.fetch_sub(size, Ordering::Relaxed);
            drop(map);
            self.evicted.lock().unwrap().push(buf);
        }
    }

    /// Destroy any buffers evicted from buckets during recent encodes. Call only after the
    /// command buffer that referenced them has been submitted to the queue.
    pub fn flush_evicted(&self) {
        let mut evicted = self.evicted.lock().unwrap();
        for buf in evicted.drain(..) {
            // In the browser a dropped buffer holds its memory until garbage collection. Natively
            // another thread may still be encoding with it, and destroying it would make that
            // thread's submit fail, so it is only dropped.
            #[cfg(target_arch = "wasm32")]
            buf.destroy();
            #[cfg(not(target_arch = "wasm32"))]
            drop(buf);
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

impl Drop for BufferPool {
    fn drop(&mut self) {
        self.flush_evicted();
        if let Ok(mut map) = self.free.lock() {
            for (_, bucket) in map.drain() {
                for buf in bucket {
                    buf.destroy();
                }
            }
        }
    }
}

/// Size-bucketed pool of reusable `MAP_READ | COPY_DST` staging buffers so steady-state decode
/// readbacks (hook reads, logits, lens reads) avoid per-token staging buffer creation and map
/// everything through a single `map_async` roundtrip.
pub struct StagingPool {
    ctx: Arc<GpuContext>,
    free: Mutex<HashMap<u64, Vec<OwnedBuffer>>>,
}

const STAGING_MIN_BUCKET_BYTES: u64 = 256 * 1024;
const STAGING_MAX_POOLED_BYTES: u64 = 16 * 1024 * 1024;
const STAGING_MAX_POOLED_PER_BUCKET: usize = 4;

impl StagingPool {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            free: Mutex::new(HashMap::new()),
        })
    }

    fn bucket_size(min_bytes: u64) -> u64 {
        let clamped = min_bytes.max(STAGING_MIN_BUCKET_BYTES);
        if clamped <= STAGING_MAX_POOLED_BYTES {
            clamped.next_power_of_two()
        } else {
            // Round up to 4-byte WebGPU copy alignment; oversized one-off buffers are not pooled.
            (clamped + 3) & !3
        }
    }

    pub fn acquire(&self, min_bytes: u64) -> (OwnedBuffer, u64) {
        let cap = Self::bucket_size(min_bytes);
        if cap <= STAGING_MAX_POOLED_BYTES {
            let mut map = self.free.lock().unwrap();
            if let Some(buf) = map.get_mut(&cap).and_then(Vec::pop) {
                return (buf, cap);
            }
        }
        let buf = self.ctx.create_staging_read_buffer("staging-arena", cap);
        (buf, cap)
    }

    /// Return an unmapped staging buffer to the pool. Callers MUST call `buffer.unmap()` first
    /// if the buffer was mapped. One the pool does not keep (oversized, or its bucket full) is
    /// destroyed as it drops here.
    pub fn release(&self, buf: OwnedBuffer, cap: u64) {
        if cap > STAGING_MAX_POOLED_BYTES {
            return;
        }
        let mut map = self.free.lock().unwrap();
        let bucket = map.entry(cap).or_default();
        if bucket.len() < STAGING_MAX_POOLED_PER_BUCKET {
            bucket.push(buf);
        }
    }
}

/// Handle to a byte slice scheduled inside a `StagingArena`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StagingSlice {
    pub chunk_idx: usize,
    pub byte_offset: u64,
    pub byte_len: u64,
}

struct StagingChunk {
    buffer: OwnedBuffer,
    capacity: u64,
    used: u64,
}

/// Packs multiple GPU-to-CPU readbacks from one `CommandEncoder` into a single pooled `MAP_READ`
/// staging buffer (growing into additional chunks only if a forward exceeds the initial chunk),
/// reading everything back in a single `map_async` batch.
pub struct StagingArena {
    ctx: Arc<GpuContext>,
    pool: Arc<StagingPool>,
    initial_hint: u64,
    chunks: Vec<StagingChunk>,
}

impl StagingArena {
    pub fn new(ctx: Arc<GpuContext>, pool: Arc<StagingPool>, initial_hint: u64) -> Self {
        Self {
            ctx,
            pool,
            initial_hint,
            chunks: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.iter().all(|c| c.used == 0)
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    fn alloc(&mut self, byte_len: u64) -> (usize, u64) {
        let aligned = (byte_len + 3) & !3;
        if let Some((idx, chunk)) = self
            .chunks
            .iter_mut()
            .enumerate()
            .last()
            .filter(|(_, c)| c.used + aligned <= c.capacity)
        {
            let offset = chunk.used;
            chunk.used += aligned;
            return (idx, offset);
        }
        let min_bytes = if self.chunks.is_empty() {
            aligned.max(self.initial_hint)
        } else {
            aligned
        };
        let (buffer, capacity) = self.pool.acquire(min_bytes);
        let idx = self.chunks.len();
        self.chunks.push(StagingChunk {
            buffer,
            capacity,
            used: aligned,
        });
        (idx, 0)
    }

    /// Record `copy_buffer_to_buffer` from `src[src_offset..src_offset+byte_len]` into this arena.
    pub fn stage_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        src_offset: u64,
        byte_len: u64,
    ) -> StagingSlice {
        if byte_len == 0 {
            return StagingSlice::default();
        }
        let (chunk_idx, byte_offset) = self.alloc(byte_len);
        encoder.copy_buffer_to_buffer(
            src,
            src_offset,
            &self.chunks[chunk_idx].buffer,
            byte_offset,
            byte_len,
        );
        StagingSlice {
            chunk_idx,
            byte_offset,
            byte_len,
        }
    }

    /// Map all used chunks in parallel, invoke `reader` with direct byte views of each chunk,
    /// then unmap and return every chunk to the `StagingPool`.
    pub async fn map_and_read_async<F, T>(self, reader: F) -> Result<T>
    where
        F: FnOnce(&[&[u8]]) -> T,
    {
        if self.is_empty() {
            let empty: Vec<&[u8]> = vec![&[]; self.chunks.len()];
            let out = reader(&empty);
            for chunk in self.chunks {
                self.pool.release(chunk.buffer, chunk.capacity);
            }
            return Ok(out);
        }
        self.ctx.check_not_lost()?;

        let mut receivers = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            if chunk.used == 0 {
                receivers.push(None);
                continue;
            }
            let slice = chunk.buffer.slice(..chunk.used);
            let (tx, rx) = futures_channel::oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            receivers.push(Some(rx));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        }

        for rx in receivers.into_iter().flatten() {
            let map_res = rx.await.map_err(|_| {
                self.ctx
                    .classify_map_error("map_async channel dropped".into())
            })?;
            map_res.map_err(|e| self.ctx.classify_map_error(format!("{e:?}")))?;
        }

        let mut views = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            if chunk.used > 0 {
                let view = chunk
                    .buffer
                    .slice(..chunk.used)
                    .get_mapped_range()
                    .map_err(|e| self.ctx.classify_map_error(format!("{e:?}")))?;
                views.push(Some(view));
            } else {
                views.push(None);
            }
        }
        let byte_slices: Vec<&[u8]> = views.iter().map(|v| v.as_deref().unwrap_or(&[])).collect();
        let out = reader(&byte_slices);
        drop(byte_slices);
        drop(views);

        for chunk in self.chunks {
            if chunk.used > 0 {
                chunk.buffer.unmap();
            }
            self.pool.release(chunk.buffer, chunk.capacity);
        }
        Ok(out)
    }

    /// Extract a `StagingSlice` as `&[u8]` from the mapped chunk byte slices.
    pub fn slice_bytes<'a>(chunks: &'a [&'a [u8]], s: StagingSlice) -> &'a [u8] {
        if s.byte_len == 0 {
            return &[];
        }
        let start = s.byte_offset as usize;
        let end = start + s.byte_len as usize;
        &chunks[s.chunk_idx][start..end]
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
        ctx.check_not_lost()?;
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
        ctx.check_not_lost()?;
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

    /// Destroys this tensor's buffer now if it is unpooled and this is its last handle; a pooled
    /// buffer goes back to its pool as the handle drops. For a transient input or output whose
    /// work has completed, since in the browser a dropped buffer otherwise holds its memory until
    /// garbage collection (see [`OwnedBuffer`]).
    pub fn destroy_transient(self) {
        if self.buf.pool.is_none() && Arc::strong_count(&self.buf) == 1 {
            self.buf.raw().destroy();
        }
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
/// Backed by `OwnedBuffer` so dropping a `Matrix` or `LoadedModel` explicitly destroys its
/// `GPUBuffer`s on WebGPU instead of waiting for browser GC.
#[derive(Clone)]
pub struct MatrixChunk {
    pub buffer: Arc<OwnedBuffer>,
    /// Optional per-group `f32` scale buffer (`[rows, cols / 32]`) for `WeightDtype::Q4F32`.
    pub scales: Option<Arc<OwnedBuffer>>,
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
        ctx.check_not_lost()?;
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
            let buffer = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&chunk_label, bytemuck::cast_slice(slice)),
            ));
            chunks.push(MatrixChunk {
                buffer,
                scales: None,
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
        ctx.check_not_lost()?;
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
            let buffer = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&chunk_label, bytemuck::cast_slice(slice)),
            ));
            chunks.push(MatrixChunk {
                buffer,
                scales: None,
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

    /// A matrix whose rows are still to be written with [`Matrix::write_rows`]: sharded exactly as
    /// [`Matrix::from_f16_packed`] and [`Matrix::from_q4_f32`] shard theirs.
    ///
    /// A large table can then be uploaded in blocks of rows. wasm32 linear memory never shrinks,
    /// so a table that passes through it whole keeps its size for as long as the page is open.
    pub fn unwritten(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        dtype: WeightDtype,
    ) -> Result<Self> {
        ctx.check_not_lost()?;
        let (row_bytes, align, tag) = match dtype {
            WeightDtype::F32 => (cols * 4, 16, "chunk"),
            WeightDtype::F16 => (cols.div_ceil(2) * 4, 16, "f16chunk"),
            WeightDtype::Q4F32 => (cols / 8 * 4, 32, "q4chunk"),
        };
        if cols == 0 || (dtype == WeightDtype::Q4F32 && !cols.is_multiple_of(32)) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "matrix {label} cannot have {cols} columns"
            )));
        }
        let max_binding = ctx.limits.max_storage_buffer_binding_size as usize;
        let max_rows_per_chunk = (max_binding / row_bytes).max(1);
        let chunk_rows = if max_rows_per_chunk >= rows {
            rows
        } else {
            (max_rows_per_chunk / align).max(1) * align
        };
        let mut chunks = Vec::new();
        let mut row_start = 0;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let chunk_label = if count == rows {
                label.to_owned()
            } else {
                format!("{label}#{tag}{}", chunks.len())
            };
            let owned = |label: &str, bytes: usize| {
                Arc::new(OwnedBuffer::new(
                    ctx.create_storage_buffer(label, bytes as u64),
                ))
            };
            chunks.push(MatrixChunk {
                buffer: owned(&chunk_label, count * row_bytes),
                scales: (dtype == WeightDtype::Q4F32)
                    .then(|| owned(&format!("{chunk_label}.scale"), count * (cols / 32) * 4)),
                row_start,
                rows: count,
                cols,
            });
            row_start += count;
        }
        Ok(Self {
            rows,
            cols,
            dtype,
            chunks,
        })
    }

    /// Write a block of rows of an [`Matrix::unwritten`] matrix, from `row_start` on. `weights` is
    /// laid out as the matrix' format is (`f16` pairs packed row by row, or `q4f32` words), and
    /// `scales` are the block's group scales where the format has them.
    pub fn write_rows(
        &self,
        ctx: &GpuContext,
        row_start: usize,
        weights: &[u8],
        scales: &[f32],
    ) -> Result<()> {
        let (row_bytes, groups) = match self.dtype {
            WeightDtype::F32 => (self.cols * 4, 0),
            WeightDtype::F16 => (self.cols.div_ceil(2) * 4, 0),
            WeightDtype::Q4F32 => (self.cols / 8 * 4, self.cols / 32),
        };
        let count = weights.len() / row_bytes;
        if !weights.len().is_multiple_of(row_bytes)
            || scales.len() != count * groups
            || row_start + count > self.rows
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "a block of {} weight bytes and {} scales from row {row_start} does not fit a [{}, {}] matrix",
                weights.len(),
                scales.len(),
                self.rows,
                self.cols
            )));
        }
        for chunk in &self.chunks {
            let from = row_start.max(chunk.row_start);
            let to = (row_start + count).min(chunk.row_start + chunk.rows);
            if from >= to {
                continue;
            }
            let (own, at) = (from - row_start..to - row_start, from - chunk.row_start);
            ctx.queue.write_buffer(
                &chunk.buffer,
                (at * row_bytes) as u64,
                &weights[own.start * row_bytes..own.end * row_bytes],
            );
            if let Some(buffer) = &chunk.scales {
                ctx.queue.write_buffer(
                    buffer,
                    (at * groups * 4) as u64,
                    bytemuck::cast_slice(&scales[own.start * groups..own.end * groups]),
                );
            }
        }
        Ok(())
    }

    /// Create an MLC `q4f32_1` weight matrix (`[rows, cols]`, `cols % 32 == 0`).
    /// - `q_weight`: `[rows * (cols / 8)]` packed `u32` words (8 unsigned 4-bit nibbles per word).
    /// - `q_scale`: `[rows * (cols / 32)]` `f32` per-group scales (group size 32, zero-point 7).
    ///
    /// Automatically row-shards both `q_weight` and `q_scale` identically to fit under
    /// `max_storage_buffer_binding_size`.
    pub fn from_q4_f32(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        q_weight: &[u32],
        q_scale: &[f32],
    ) -> Result<Self> {
        ctx.check_not_lost()?;
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} cols {cols} must be a positive multiple of 32"
            )));
        }
        let k_words = cols / 8;
        let k_groups = cols / 32;
        if rows * k_words != q_weight.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} shape [{rows}, {cols}] expects {} u32 words, got {}",
                rows * k_words,
                q_weight.len()
            )));
        }
        if rows * k_groups != q_scale.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} shape [{rows}, {cols}] expects {} f32 scales, got {}",
                rows * k_groups,
                q_scale.len()
            )));
        }
        let max_binding = ctx.limits.max_storage_buffer_binding_size as usize;
        let row_bytes = k_words * std::mem::size_of::<u32>();
        let max_rows_per_chunk = (max_binding / row_bytes.max(1)).max(1);
        // Align chunk rows to 32 when sharding (matches 32x32 tiled Q4 GEMM)
        let chunk_rows = if max_rows_per_chunk >= rows {
            rows
        } else {
            (max_rows_per_chunk / 32).max(1) * 32
        };

        let mut chunks = Vec::new();
        let mut row_start = 0;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let w_slice = &q_weight[row_start * k_words..(row_start + count) * k_words];
            let s_slice = &q_scale[row_start * k_groups..(row_start + count) * k_groups];
            let chunk_label = if chunks.is_empty() && count == rows {
                label.to_owned()
            } else {
                format!("{label}#q4chunk{}", chunks.len())
            };
            let scale_label = format!("{chunk_label}.scale");
            let buffer = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&chunk_label, bytemuck::cast_slice(w_slice)),
            ));
            let scales = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&scale_label, bytemuck::cast_slice(s_slice)),
            ));
            chunks.push(MatrixChunk {
                buffer,
                scales: Some(scales),
                row_start,
                rows: count,
                cols,
            });
            row_start += count;
        }

        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::Q4F32,
            chunks,
        })
    }

    /// Create an MLC `q4f32_1` weight matrix directly from little-endian raw `q_weight` bytes
    /// (`rows * (cols / 8) * 4` bytes) and `f32` `q_scale` values (`rows * (cols / 32)` floats),
    /// avoiding an intermediate `Vec<u32>` copy on large embedding tables in wasm32.
    pub fn from_q4_f32_bytes(
        ctx: &GpuContext,
        label: &str,
        rows: usize,
        cols: usize,
        q_weight_le: &[u8],
        q_scale: &[f32],
    ) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(32) {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} cols {cols} must be a positive multiple of 32"
            )));
        }
        let k_words = cols / 8;
        let k_groups = cols / 32;
        if rows * k_words * 4 != q_weight_le.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} shape [{rows}, {cols}] expects {} weight bytes, got {}",
                rows * k_words * 4,
                q_weight_le.len()
            )));
        }
        if rows * k_groups != q_scale.len() {
            return Err(MelatoninError::ShapeMismatch(format!(
                "q4f32 matrix {label} shape [{rows}, {cols}] expects {} f32 scales, got {}",
                rows * k_groups,
                q_scale.len()
            )));
        }
        let max_binding = ctx.limits.max_storage_buffer_binding_size as usize;
        let row_bytes = k_words * std::mem::size_of::<u32>();
        let max_rows_per_chunk = (max_binding / row_bytes.max(1)).max(1);
        let chunk_rows = if max_rows_per_chunk >= rows {
            rows
        } else {
            (max_rows_per_chunk / 32).max(1) * 32
        };

        let mut chunks = Vec::new();
        let mut row_start = 0;
        while row_start < rows {
            let count = (rows - row_start).min(chunk_rows);
            let w_slice = &q_weight_le[row_start * row_bytes..(row_start + count) * row_bytes];
            let s_slice = &q_scale[row_start * k_groups..(row_start + count) * k_groups];
            let chunk_label = if chunks.is_empty() && count == rows {
                label.to_owned()
            } else {
                format!("{label}#q4chunk{}", chunks.len())
            };
            let scale_label = format!("{chunk_label}.scale");
            let buffer = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&chunk_label, w_slice),
            ));
            let scales = Arc::new(OwnedBuffer::new(
                ctx.create_storage_buffer_init(&scale_label, bytemuck::cast_slice(s_slice)),
            ));
            chunks.push(MatrixChunk {
                buffer,
                scales: Some(scales),
                row_start,
                rows: count,
                cols,
            });
            row_start += count;
        }

        Ok(Self {
            rows,
            cols,
            dtype: WeightDtype::Q4F32,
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

    /// `parts` one under the other, copied on the GPU: `None` where their formats or widths differ,
    /// or where the whole does not fit one binding.
    pub fn stacked(ctx: &GpuContext, label: &str, parts: &[&Self]) -> Option<Self> {
        let (dtype, cols) = parts.first().map(|p| (p.dtype, p.cols))?;
        if parts
            .iter()
            .any(|p| p.dtype != dtype || p.cols != cols || p.chunks.len() != 1)
        {
            return None;
        }
        let rows = parts.iter().map(|p| p.rows).sum::<usize>();
        let row_bytes = match dtype {
            WeightDtype::F32 => cols * 4,
            WeightDtype::F16 => cols.div_ceil(2) * 4,
            WeightDtype::Q4F32 => cols / 8 * 4,
        };
        if (rows * row_bytes) as u64 > ctx.limits.max_storage_buffer_binding_size {
            return None;
        }
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        let mut join = |label: &str, row_bytes: usize, of: fn(&MatrixChunk) -> &wgpu::Buffer| {
            let whole = ctx.create_storage_buffer(label, (rows * row_bytes) as u64);
            let mut at = 0;
            for part in parts {
                let bytes = (part.rows * row_bytes) as u64;
                encoder.copy_buffer_to_buffer(of(&part.chunks[0]), 0, &whole, at, bytes);
                at += bytes;
            }
            Arc::new(OwnedBuffer::new(whole))
        };
        let buffer = join(label, row_bytes, |c| &c.buffer);
        let scales = (dtype == WeightDtype::Q4F32).then(|| {
            join(&format!("{label}.scale"), cols / 32 * 4, |c| {
                c.scales.as_ref().expect("Q4F32 chunk scales")
            })
        });
        ctx.queue.submit([encoder.finish()]);
        Some(Self {
            rows,
            cols,
            dtype,
            chunks: vec![MatrixChunk {
                buffer,
                scales,
                row_start: 0,
                rows,
                cols,
            }],
        })
    }

    /// Total GPU weight bytes stored across all chunks.
    pub fn byte_size(&self) -> u64 {
        match self.dtype {
            WeightDtype::F32 => (self.rows * self.cols * 4) as u64,
            WeightDtype::F16 => (self.rows * self.cols.div_ceil(2) * 4) as u64,
            WeightDtype::Q4F32 => {
                (self.rows * (self.cols / 8) * 4 + self.rows * (self.cols / 32) * 4) as u64
            }
        }
    }
}

/// Dequantize an MLC `q4f32_1` matrix on CPU to row-major `[rows, cols]` `f32`:
/// `w[r, c] = (f32((q_weight[r, c/8] >> (4 * (c % 8))) & 15) - 7.0) * q_scale[r, c/32]`.
pub fn dequantize_q4_f32_cpu(
    rows: usize,
    cols: usize,
    q_weight: &[u32],
    q_scale: &[f32],
) -> Result<Vec<f32>> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(MelatoninError::ShapeMismatch(format!(
            "dequantize_q4_f32_cpu cols {cols} must be a positive multiple of 32"
        )));
    }
    let k_words = cols / 8;
    let k_groups = cols / 32;
    if q_weight.len() != rows * k_words || q_scale.len() != rows * k_groups {
        return Err(MelatoninError::ShapeMismatch(format!(
            "dequantize_q4_f32_cpu shape mismatch for [{rows}, {cols}]: words={}, scales={}",
            q_weight.len(),
            q_scale.len()
        )));
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let w_row = &q_weight[r * k_words..(r + 1) * k_words];
        let s_row = &q_scale[r * k_groups..(r + 1) * k_groups];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for g in 0..k_groups {
            let s = s_row[g];
            for wi in 0..4 {
                let word = w_row[g * 4 + wi];
                let base = g * 32 + wi * 8;
                for nib in 0..8 {
                    let q = ((word >> (nib * 4)) & 15) as f32;
                    o_row[base + nib] = (q - 7.0) * s;
                }
            }
        }
    }
    Ok(out)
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
