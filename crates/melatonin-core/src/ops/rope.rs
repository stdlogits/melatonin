use bytemuck::{Pod, Zeroable};

use crate::device::UniformArena;
use crate::error::{MelatoninError, Result};
use crate::kernel::{bgl_storage, bgl_uniform_dynamic};
use crate::ops::shaders::ROPE_WGSL;
use crate::ops::{Ops, dispatch_2d};
use crate::tensor::{DType, Tensor};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeUniforms {
    batch: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    attn_scaling: f32,
    _pad: u32,
}

/// Precompute standard RoPE `inv_freq` (`1 / theta^(2i / rotary_dim)`) on CPU in `f64` and upload
/// as a `f32` GPU tensor of shape `[rotary_dim / 2]`.
pub fn build_default_inv_freq(
    ctx: &crate::device::GpuContext,
    rotary_dim: usize,
    theta: f64,
) -> Result<Tensor> {
    build_scaled_inv_freq(ctx, rotary_dim, theta, 1.0)
}

/// Precompute linearly-scaled RoPE `inv_freq` (`1 / (factor * theta^(2i / rotary_dim))`) on CPU
/// in `f64` (e.g. Gemma 3 4B global attention `rope_scaling = { rope_type: "linear", factor: 8 }`).
pub fn build_scaled_inv_freq(
    ctx: &crate::device::GpuContext,
    rotary_dim: usize,
    theta: f64,
    factor: f64,
) -> Result<Tensor> {
    let half = rotary_dim / 2;
    let mut vals = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = (2 * i) as f64 / rotary_dim as f64;
        vals.push((1.0 / (factor * theta.powf(exponent))) as f32);
    }
    Tensor::from_f32_slice(ctx, "rope-inv-freq", vec![half], &vals)
}

/// Precompute proportional RoPE `inv_freq` (Gemma 4): first `int(partial_rotary_factor * head_dim / 2)`
/// entries use `1 / (factor * theta^(2i / head_dim))`, remaining entries are `0.0` (identity).
pub fn build_proportional_inv_freq(
    ctx: &crate::device::GpuContext,
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: f64,
    factor: f64,
) -> Result<Tensor> {
    let half = head_dim / 2;
    let rope_angles = ((partial_rotary_factor * head_dim as f64) / 2.0) as usize;
    let mut vals = vec![0.0f32; half];
    for (i, slot) in vals.iter_mut().take(rope_angles.min(half)).enumerate() {
        let exponent = (2 * i) as f64 / head_dim as f64;
        *slot = (1.0 / (factor * theta.powf(exponent))) as f32;
    }
    Tensor::from_f32_slice(ctx, "rope-prop-inv-freq", vec![half], &vals)
}

/// Precompute YaRN RoPE `(inv_freq, attention_scaling)` matching HF `_compute_yarn_parameters`.
#[allow(clippy::too_many_arguments)]
pub fn build_yarn_inv_freq(
    ctx: &crate::device::GpuContext,
    rotary_dim: usize,
    theta: f64,
    factor: f64,
    original_max_position_embeddings: usize,
    beta_fast: f64,
    beta_slow: f64,
    attention_factor: Option<f64>,
    truncate: bool,
) -> Result<(Tensor, f32)> {
    let attn_scale = attention_factor.unwrap_or_else(|| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * factor.ln() + 1.0
        }
    }) as f32;

    let find_correction_dim = |num_rotations: f64| -> f64 {
        (rotary_dim as f64
            * (original_max_position_embeddings as f64
                / (num_rotations * 2.0 * std::f64::consts::PI))
                .ln())
            / (2.0 * theta.ln())
    };

    let mut low = find_correction_dim(beta_fast);
    let mut high = find_correction_dim(beta_slow);
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    let low = low.max(0.0);
    let mut high = high.min((rotary_dim - 1) as f64);
    if (low - high).abs() < 1e-12 {
        high += 0.001;
    }

    let half = rotary_dim / 2;
    let mut vals = Vec::with_capacity(half);
    for i in 0..half {
        let pos_freq = theta.powf((2 * i) as f64 / rotary_dim as f64);
        let inv_extrap = 1.0 / pos_freq;
        let inv_interp = 1.0 / (factor * pos_freq);
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let extrap_factor = 1.0 - ramp;
        let inv_f = inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor;
        vals.push(inv_f as f32);
    }
    Ok((
        Tensor::from_f32_slice(ctx, "rope-yarn-inv-freq", vec![half], &vals)?,
        attn_scale,
    ))
}

impl Ops {
    /// Apply half-rotation RoPE to `x` of shape `[batch, seq_len, n_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &mut UniformArena,
        x: &Tensor,
        inv_freq: &Tensor,
        rotary_dim: usize,
        pos_offset: usize,
        attn_scaling: f32,
    ) -> Result<Tensor> {
        let s = x.shape();
        if s.len() != 4 {
            return Err(MelatoninError::ShapeMismatch(format!(
                "rope expects 4D [B, T, H, Dh], got {s:?}"
            )));
        }
        let (batch, seq_len, n_heads, head_dim) = (s[0], s[1], s[2], s[3]);
        if rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || inv_freq.numel() != rotary_dim / 2
        {
            return Err(MelatoninError::ShapeMismatch(format!(
                "invalid rotary_dim {rotary_dim} for head_dim {head_dim} and inv_freq len {}",
                inv_freq.numel()
            )));
        }

        let out = self.alloc_tensor("rope-out", s.to_vec(), DType::F32);
        let work_per_head = rotary_dim / 2 + (head_dim - rotary_dim);
        let total = batch * seq_len * n_heads * work_per_head;
        let (wg_x, wg_y) = dispatch_2d(total, 256);
        if wg_x == 0 {
            return Ok(out);
        }

        let entries = [
            bgl_uniform_dynamic(0),
            bgl_storage(1, true),
            bgl_storage(2, true),
            bgl_storage(3, false),
        ];
        let cached = self
            .kernels
            .get_or_compile_with_layout("rope", ROPE_WGSL, "main", &entries);

        let u = RopeUniforms {
            batch: batch as u32,
            seq_len: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_offset: pos_offset as u32,
            attn_scaling,
            _pad: 0,
        };
        let (u_chunk, u_off) = uniforms.push(&u);

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rope"),
                layout: &cached.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding(u_chunk),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: inv_freq.buffer().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out.buffer().as_entire_binding(),
                    },
                ],
            });

        let mut pass = self.begin_pass(encoder, "rope");
        pass.set_pipeline(&cached.pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        Ok(out)
    }
}
