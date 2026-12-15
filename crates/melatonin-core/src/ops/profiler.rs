//! Optional pass-level GPU timestamp profiler using `wgpu::Features::TIMESTAMP_QUERY`.
//!
//! Disabled by default (one relaxed `AtomicBool` check per compute pass). When enabled on a
//! device supporting `TIMESTAMP_QUERY`, records hardware start/end timestamps around every
//! compute pass and aggregates elapsed GPU microseconds by kernel label.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::device::GpuContext;
#[cfg(not(target_arch = "wasm32"))]
use crate::device::OwnedBuffer;
use crate::error::{MelatoninError, Result};

const MAX_QUERIES: u32 = wgpu::QUERY_SET_MAX_QUERIES; // 4096 -> up to 2048 compute passes

#[derive(Debug, Clone)]
pub struct OpTimingEntry {
    pub label: String,
    pub calls: usize,
    pub total_us: f64,
}

struct ActiveRun {
    passes: Vec<(String, u32, u32)>, // (label, begin_idx, end_idx)
    overflowed: usize,
}

/// Optional GPU compute-pass timestamp profiler attached to `Ops`.
pub struct PassProfiler {
    active: AtomicBool,
    query_set: Option<wgpu::QuerySet>,
    #[cfg(not(target_arch = "wasm32"))]
    resolve_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    staging_buf: Option<OwnedBuffer>,
    run: Mutex<Option<ActiveRun>>,
}

impl PassProfiler {
    pub fn new(ctx: &GpuContext) -> Self {
        if !ctx.has_timestamp_query {
            return Self {
                active: AtomicBool::new(false),
                query_set: None,
                #[cfg(not(target_arch = "wasm32"))]
                resolve_buf: None,
                #[cfg(not(target_arch = "wasm32"))]
                staging_buf: None,
                run: Mutex::new(None),
            };
        }
        let query_set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("melatonin-pass-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: MAX_QUERIES,
        });
        #[cfg(not(target_arch = "wasm32"))]
        let (resolve_buf, staging_buf) = {
            let byte_size = (MAX_QUERIES as u64) * std::mem::size_of::<u64>() as u64;
            let resolve_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("melatonin-ts-resolve"),
                size: byte_size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = ctx.create_staging_read_buffer("melatonin-ts-staging", byte_size);
            (Some(resolve_buf), Some(staging_buf))
        };
        Self {
            active: AtomicBool::new(false),
            query_set: Some(query_set),
            #[cfg(not(target_arch = "wasm32"))]
            resolve_buf,
            #[cfg(not(target_arch = "wasm32"))]
            staging_buf,
            run: Mutex::new(None),
        }
    }

    pub fn is_supported(&self) -> bool {
        self.query_set.is_some()
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Begin recording compute-pass timestamps until `finish_blocking` / `finish_async`.
    pub fn start(&self) -> Result<()> {
        if self.query_set.is_none() {
            return Err(MelatoninError::Unsupported(
                "GPU adapter/device does not support TIMESTAMP_QUERY".into(),
            ));
        }
        let mut guard = self.run.lock().unwrap();
        *guard = Some(ActiveRun {
            passes: Vec::with_capacity(512),
            overflowed: 0,
        });
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    /// Allocate a pair of timestamp query indices for one compute pass, returning
    /// `Some(ComputePassTimestampWrites)` if profiling is active and slots remain.
    pub fn pass_timestamp_writes(
        &self,
        label: &str,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        if !self.active.load(Ordering::Acquire) {
            return None;
        }
        let qs = self.query_set.as_ref()?;
        let mut guard = self.run.lock().unwrap();
        let run = guard.as_mut()?;
        let begin = (run.passes.len() as u32) * 2;
        if begin + 1 >= MAX_QUERIES {
            run.overflowed += 1;
            return None;
        }
        let end = begin + 1;
        run.passes.push((label.to_owned(), begin, end));
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Resolve recorded timestamps, read back from GPU, and aggregate microseconds per label.
    /// Returns `(sorted_entries_desc, total_gpu_us, overflowed_passes)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finish_blocking(&self, ctx: &GpuContext) -> Result<(Vec<OpTimingEntry>, f64, usize)> {
        self.active.store(false, Ordering::Release);
        let run = self
            .run
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| MelatoninError::Unsupported("profiler was not started".into()))?;
        let qs = self.query_set.as_ref().unwrap();
        let resolve_buf = self.resolve_buf.as_ref().unwrap();
        let staging_buf = self.staging_buf.as_ref().unwrap();

        let query_count = (run.passes.len() as u32) * 2;
        if query_count == 0 {
            return Ok((Vec::new(), 0.0, run.overflowed));
        }
        let byte_len = (query_count as u64) * 8;
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("melatonin-ts-resolve-enc"),
            });
        enc.resolve_query_set(qs, 0..query_count, resolve_buf, 0);
        enc.copy_buffer_to_buffer(resolve_buf, 0, staging_buf, 0, byte_len);
        ctx.queue.submit([enc.finish()]);

        // Read u64 timestamps as pairs of u32s via existing staging reader.
        let raw_u32 = ctx.read_staging_u32_blocking(staging_buf, (query_count as usize) * 2)?;
        let mut ticks = Vec::with_capacity(query_count as usize);
        for chunk in raw_u32.as_chunks::<2>().0 {
            let v = (chunk[0] as u64) | ((chunk[1] as u64) << 32);
            ticks.push(v);
        }

        let ns_per_tick = ctx.queue.get_timestamp_period() as f64;
        let mut agg: HashMap<String, (usize, f64)> = HashMap::new();
        let mut total_us = 0.0f64;
        for (label, b, e) in &run.passes {
            let t0 = ticks[*b as usize];
            let t1 = ticks[*e as usize];
            let dt_us = t1.saturating_sub(t0) as f64 * ns_per_tick / 1_000.0;
            total_us += dt_us;
            let entry = agg.entry(label.clone()).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += dt_us;
        }

        let mut entries: Vec<OpTimingEntry> = agg
            .into_iter()
            .map(|(label, (calls, total_us))| OpTimingEntry {
                label,
                calls,
                total_us,
            })
            .collect();
        entries.sort_by(|a, b| b.total_us.total_cmp(&a.total_us));
        Ok((entries, total_us, run.overflowed))
    }
}
