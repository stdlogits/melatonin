pub mod attn;
pub mod deltanet;
pub mod elem;
pub mod head_map;
pub mod hook_ops;
pub mod interp;
pub mod matmul;
pub mod moe;
pub mod norm;
pub mod profiler;
pub mod rope;
pub mod route;
pub mod shaders;
pub mod shaders_b;
pub mod shaders_c;
pub mod shaders_fast;

use std::sync::Arc;

use crate::device::{GpuContext, PooledUniformArena, UniformPool};
use crate::kernel::KernelCache;
use crate::ops::profiler::PassProfiler;
use crate::tensor::{BufferPool, DType, StagingArena, StagingPool, Tensor};

/// Core GPU op dispatcher backed by a shared `GpuContext`, `KernelCache`, `BufferPool`, and `StagingPool`.
pub struct Ops {
    pub ctx: Arc<GpuContext>,
    pub kernels: Arc<KernelCache>,
    pub pool: Arc<BufferPool>,
    pub staging_pool: Arc<StagingPool>,
    pub uniform_pool: Arc<UniformPool>,
    pub profiler: PassProfiler,
}

impl Ops {
    pub fn new(ctx: Arc<GpuContext>) -> Arc<Self> {
        let kernels = KernelCache::new(Arc::clone(&ctx));
        let pool = BufferPool::new(Arc::clone(&ctx));
        let staging_pool = StagingPool::new(Arc::clone(&ctx));
        let uniform_pool = UniformPool::new(Arc::clone(&ctx));
        let profiler = PassProfiler::new(&ctx);
        Arc::new(Self {
            ctx,
            kernels,
            pool,
            staging_pool,
            uniform_pool,
            profiler,
        })
    }

    /// Create a per-submission `StagingArena` backed by this `Ops`'s reusable `StagingPool`.
    pub fn new_staging_arena(&self, initial_hint: u64) -> StagingArena {
        StagingArena::new(
            Arc::clone(&self.ctx),
            Arc::clone(&self.staging_pool),
            initial_hint,
        )
    }

    /// Begin a compute pass, attaching hardware timestamp queries only when `profiler` is active.
    pub fn begin_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
        label: &str,
    ) -> wgpu::ComputePass<'a> {
        let timestamp_writes = self.profiler.pass_timestamp_writes(label);
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        })
    }

    /// Dispatch a single-bind-group compute kernel, coalescing into `uniforms`'s active batched
    /// `ComputePass` when pass batching is enabled and hardware profiling is inactive.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn dispatch_1(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut crate::device::UniformArena,
        label: &str,
        cached: &Arc<crate::kernel::CachedPipeline>,
        bg: wgpu::BindGroup,
        u_off: u32,
        wx: u32,
        wy: u32,
    ) {
        if uniforms.is_batching() && !self.profiler.is_active() {
            uniforms.push_dispatch(Arc::clone(cached), bg, u_off, wx, wy);
        } else {
            uniforms.flush_compute_pass(encoder);
            let mut pass = self.begin_pass(encoder, label);
            pass.set_pipeline(&cached.pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
    }

    pub fn alloc_tensor(&self, label: &str, shape: Vec<usize>, dtype: DType) -> Tensor {
        let numel: usize = shape.iter().product();
        let size_bytes = (numel * dtype.byte_size()).max(4) as u64;
        let buf = self.pool.acquire(label, size_bytes);
        Tensor::from_pooled(buf, shape, dtype)
    }

    pub fn new_uniform_arena(&self) -> PooledUniformArena {
        self.uniform_pool.acquire()
    }
}

/// Split a 1D workgroup count into `(wg_x, wg_y)` respecting WebGPU's 65535 per-dimension limit.
pub fn dispatch_2d(total_items: usize, wg_size: usize) -> (u32, u32) {
    if total_items == 0 {
        return (0, 0);
    }
    let total_wg = total_items.div_ceil(wg_size);
    const MAX_X: usize = 65535;
    if total_wg <= MAX_X {
        (total_wg as u32, 1)
    } else {
        (MAX_X as u32, total_wg.div_ceil(MAX_X) as u32)
    }
}

/// Split a 1D row count (1 workgroup per row) into `(wg_x, wg_y, grid_x)`.
pub fn dispatch_rows(num_rows: usize) -> (u32, u32, u32) {
    if num_rows == 0 {
        return (0, 0, 1);
    }
    const MAX_X: usize = 65535;
    if num_rows <= MAX_X {
        (num_rows as u32, 1, num_rows as u32)
    } else {
        (MAX_X as u32, num_rows.div_ceil(MAX_X) as u32, MAX_X as u32)
    }
}
