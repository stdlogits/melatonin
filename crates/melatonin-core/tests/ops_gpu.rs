use melatonin_core::ops::hook_ops::HookRunner;
use melatonin_core::ops::norm::RmsNormMode;
use melatonin_core::ops::rope::build_default_inv_freq;
use melatonin_core::{
    CustomWorkgroups, DType, GpuContext, HookProgram, Matrix, Ops, Phase, PhaseFilter,
    PositionSpec, ReadRowForm, RunContext, StateBank, Tensor, WeightDtype, WriteOp,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_matmul_gemv_and_tiled_and_hooks_on_metal() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());

    // 1. Test GEMV (M=2) and tiled GEMM (M=7) against CPU reference
    for m in [1usize, 2, 7, 19] {
        let k = 37;
        let n = 53;
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| ((i * 13) % 23) as f32 * 0.1 - 1.1)
            .collect();

        let mut expected = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut s = 0.0f32;
                for ki in 0..k {
                    s += x_data[mi * k + ki] * w_data[ni * k + ki];
                }
                expected[mi * n + ni] = s;
            }
        }

        let x = Tensor::from_f32_slice(&ctx, "x", vec![1, m, k], &x_data).unwrap();
        let w = Matrix::from_f32(&ctx, "w", n, k, &w_data).unwrap();
        let mut uniforms = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let y = ops.linear(&mut enc, &mut uniforms, &x, &w, None).unwrap();
        uniforms.upload();
        ctx.queue.submit([enc.finish()]);
        let got = y.to_vec_f32_blocking(&ctx).unwrap();
        let err = max_abs_diff(&got, &expected);
        assert!(err < 1e-4, "matmul M={m} err={err}");
    }

    // 2. Test RMSNorm + RoPE
    let x_data: Vec<f32> = (0..2 * 4 * 8).map(|i| (i as f32) * 0.05 - 1.5).collect();
    let w_data: Vec<f32> = (0..8).map(|i| 0.5 + i as f32 * 0.1).collect();
    let x = Tensor::from_f32_slice(&ctx, "x", vec![1, 2, 4, 8], &x_data).unwrap();
    let w = Tensor::from_f32_slice(&ctx, "w", vec![8], &w_data).unwrap();
    let inv_freq = build_default_inv_freq(&ctx, 8, 10000.0).unwrap();

    let mut uniforms = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let normed = ops
        .rms_norm(
            &mut enc,
            &mut uniforms,
            &x,
            Some(&w),
            1e-6,
            RmsNormMode::Standard,
        )
        .unwrap();
    let roted = ops
        .rope(&mut enc, &mut uniforms, &normed, &inv_freq, 8, 3, 1.0)
        .unwrap();
    uniforms.upload();
    ctx.queue.submit([enc.finish()]);
    let got_norm = normed.to_vec_f32_blocking(&ctx).unwrap();
    let got_rot = roted.to_vec_f32_blocking(&ctx).unwrap();

    // CPU check on first row of RMSNorm
    let row0 = &x_data[0..8];
    let mean_sq = row0.iter().map(|v| v * v).sum::<f32>() / 8.0;
    let inv_rms = 1.0 / (mean_sq + 1e-6f32).sqrt();
    let exp_row0: Vec<f32> = row0
        .iter()
        .zip(&w_data)
        .map(|(v, g)| v * inv_rms * g)
        .collect();
    assert!(max_abs_diff(&got_norm[0..8], &exp_row0) < 1e-5);
    // Check RoPE preserves L2 norm
    let norm_before: f32 = got_norm[0..8].iter().map(|v| v * v).sum();
    let norm_after: f32 = got_rot[0..8].iter().map(|v| v * v).sum();
    assert!((norm_before - norm_after).abs() < 1e-5);

    // 3. Test dual-frame ProjectOut + CustomWgsl with StateBank
    let dim = 6;
    let t_data: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // pos 0
        -1.0, 0.5, 2.0, -3.0, 1.0, 0.0, // pos 1
    ];
    let site_tensor = Tensor::from_f32_slice(&ctx, "site", vec![1, 2, dim], &t_data).unwrap();

    // Non-equal dual read/write rows (Mahalanobis-style biorthogonal: R @ W^T = I_2)
    let r_rows = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // r0 = e0
        0.0, 0.5, 0.5, 0.0, 0.0, 0.0, // r1 = 0.5*(e1+e2)
    ];
    let w_rows = vec![
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, // w0 (r0.w0=1, r1.w0=0)
        0.0, 2.0, 0.0, 0.0, 1.0, 0.0, // w1 (r0.w1=0, r1.w1=1)
    ];

    let mut state_bank = StateBank::new();
    state_bank.set_f32(&ctx, "gate", &[10.0]).unwrap();

    let custom_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
};
@group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;

// Every invocation reads state[0] before invocation 0 updates it: the storage
// barrier orders the reads before the write within the one workgroup this
// 12-element site dispatches (without it, a GPU that runs invocations in order,
// such as lavapipe, lets later ones read the updated value).
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let gate = state[0];
    storageBarrier();
    if (idx < ctx.batch * ctx.seq_len * ctx.dim) {
        site_data[idx] += params[0] * gate;
    }
    if (idx == 0u) {
        state[0] = gate + 5.0;
    }
}
"#;

    let mut prog = HookProgram::new();
    prog.write(
        "test.site",
        WriteOp::ProjectOut {
            read_rows: r_rows.clone(),
            write_rows: w_rows.clone(),
            rank: 2,
            dim,
            scale: 1.0,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_full_tagged(
        "test.site",
        "after_proj",
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.write(
        "test.site",
        WriteOp::CustomWgsl {
            source: custom_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![0.25],
            uniforms: [0; 8],
            state_slot: Some("gate".to_owned()),
            workgroups: CustomWorkgroups::Auto,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_full_tagged(
        "test.site",
        "after_custom",
        PositionSpec::All,
        PhaseFilter::Any,
    );

    let run_ctx = RunContext {
        batch: 1,
        seq_len: 2,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut runner = HookRunner::new(&ops, &prog, run_ctx, Some(&state_bank));
    let mut uniforms = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    runner
        .visit("test.site", &site_tensor, &mut enc, &mut uniforms)
        .unwrap();
    uniforms.upload();
    ctx.queue.submit([enc.finish()]);
    let (reads, _) = pollster::block_on(runner.finish_reads_async()).unwrap();

    // Verify dual-frame ProjectOut: after_proj @ R^T == 0!
    let after_proj = &reads["after_proj"].data;
    for pos in 0..2 {
        let row = &after_proj[pos * dim..(pos + 1) * dim];
        let dot0: f32 = row.iter().zip(&r_rows[0..dim]).map(|(a, b)| a * b).sum();
        let dot1: f32 = row
            .iter()
            .zip(&r_rows[dim..2 * dim])
            .map(|(a, b)| a * b)
            .sum();
        assert!(dot0.abs() < 1e-5, "dot0={dot0}");
        assert!(dot1.abs() < 1e-5, "dot1={dot1}");
    }

    // Verify custom WGSL added 0.25 * 10.0 = 2.5 and updated state[0] to 15.0
    let after_custom = &reads["after_custom"].data;
    for (a, b) in after_proj.iter().zip(after_custom) {
        assert!(((b - a) - 2.5).abs() < 1e-5);
    }
    let st = state_bank
        .get("gate")
        .unwrap()
        .to_vec_f32_blocking(&ctx)
        .unwrap();
    assert!((st[0] - 15.0).abs() < 1e-5);
}

#[test]
fn test_oversized_dispatch_exceeding_65535_workgroups() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());

    // N = 262_148 rows with M = 1 requires 65_537 GEMV workgroups (> WebGPU's 65_535 limit).
    let n = 262_148usize;
    let k = 8usize;
    let x_data: Vec<f32> = (0..k).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let mut w_data = vec![0.0f32; n * k];
    let probe_rows = [0usize, 1, 65_535 * 4 - 1, 65_535 * 4, 262_144, n - 1];
    for &r in &probe_rows {
        for ki in 0..k {
            w_data[r * k + ki] = ((r % 97) as f32 * 0.01) + (ki as f32 * 0.1);
        }
    }

    let x = Tensor::from_f32_slice(&ctx, "x-big", vec![1, 1, k], &x_data).unwrap();
    let w = Matrix::from_f32(&ctx, "w-big", n, k, &w_data).unwrap();
    let mut uniforms = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let y = ops.linear(&mut enc, &mut uniforms, &x, &w, None).unwrap();
    uniforms.upload();
    ctx.queue.submit([enc.finish()]);
    let got = y.to_vec_f32_blocking(&ctx).unwrap();
    assert_eq!(got.len(), n);

    for &r in &probe_rows {
        let expected: f32 = (0..k).map(|ki| x_data[ki] * w_data[r * k + ki]).sum();
        let diff = (got[r] - expected).abs();
        assert!(
            diff < 1e-4,
            "row {r}: got={} expected={expected} diff={diff}",
            got[r]
        );
    }
}

#[test]
fn test_matrix_written_in_blocks_of_rows_equals_one_made_whole() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());
    let (n, k) = (101usize, 64usize);
    let x_data: Vec<f32> = (0..k).map(|i| ((i * 11) % 19) as f32 * 0.1 - 0.9).collect();
    let x = Tensor::from_f32_slice(&ctx, "x", vec![1, 1, k], &x_data).unwrap();
    let product = |w: &Matrix| {
        let mut uniforms = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let y = ops.linear(&mut enc, &mut uniforms, &x, w, None).unwrap();
        uniforms.upload();
        ctx.queue.submit([enc.finish()]);
        y.to_vec_f32_blocking(&ctx).unwrap()
    };
    let words: Vec<u32> = (0..n * k / 2)
        .map(|i| {
            let half = |j: usize| u32::from(half::f16::from_f32((j % 15) as f32 * 0.125).to_bits());
            half(i * 2) | (half(i * 2 + 1) << 16)
        })
        .collect();
    let q4: Vec<u32> = (0..n * k / 8)
        .map(|i| (i as u32).wrapping_mul(0x9E37_79B1))
        .collect();
    let scales: Vec<f32> = (0..n * k / 32)
        .map(|i| 0.01 + (i % 7) as f32 * 0.003)
        .collect();
    let whole = [
        Matrix::from_f16_packed(&ctx, "f16", n, k, &words).unwrap(),
        Matrix::from_q4_f32(&ctx, "q4", n, k, &q4, &scales).unwrap(),
    ];
    for own in whole {
        let (raw, groups): (&[u8], usize) = match own.dtype {
            WeightDtype::F16 => (bytemuck::cast_slice(&words), 0),
            _ => (bytemuck::cast_slice(&q4), k / 32),
        };
        let row = raw.len() / n;
        let blocks = Matrix::unwritten(&ctx, "blocks", n, k, own.dtype).unwrap();
        assert_eq!(blocks.byte_size(), own.byte_size());
        for from in (0..n).step_by(13) {
            let to = (from + 13).min(n);
            blocks
                .write_rows(
                    &ctx,
                    from,
                    &raw[from * row..to * row],
                    &scales[from * groups..to * groups],
                )
                .unwrap();
        }
        assert_eq!(product(&blocks), product(&own));
        assert!(
            blocks
                .write_rows(&ctx, n - 1, &raw[..2 * row], &scales[..2 * groups])
                .is_err()
        );
    }
}

#[test]
fn test_packed_f16_matmul_and_embed_parity() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());

    // Test both even K and odd K, GEMV (M=1,2) and tiled GEMM (M=7), plus packed-f16 embed.
    for (m, n, k) in [(1usize, 33, 37), (2, 48, 32), (7, 53, 37), (6, 40, 64)] {
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i * 11) % 19) as f32 * 0.1 - 0.9)
            .collect();
        // Use exact representable binary fractions so f16 storage introduces 0 rounding error.
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| (((i * 7) % 15) as f32 - 7.0) * 0.125)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i % 9) as f32 * 0.0625 - 0.25).collect();

        let x = Tensor::from_f32_slice(&ctx, "x", vec![1, m, k], &x_data).unwrap();
        let bias = Tensor::from_f32_slice(&ctx, "b", vec![n], &bias_data).unwrap();
        let w_f32 = Matrix::from_f32(&ctx, "w32", n, k, &w_data).unwrap();
        let w_f16 = Matrix::from_f32_as_f16(&ctx, "w16", n, k, &w_data).unwrap();
        assert!(w_f16.byte_size() < w_f32.byte_size());

        let mut uniforms = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let y32 = ops
            .linear(&mut enc, &mut uniforms, &x, &w_f32, Some(&bias))
            .unwrap();
        let y16 = ops
            .linear(&mut enc, &mut uniforms, &x, &w_f16, Some(&bias))
            .unwrap();
        uniforms.upload();
        ctx.queue.submit([enc.finish()]);
        let g32 = y32.to_vec_f32_blocking(&ctx).unwrap();
        let g16 = y16.to_vec_f32_blocking(&ctx).unwrap();
        let err = max_abs_diff(&g32, &g16);
        assert!(err < 1e-4, "f16 matmul ({m},{n},{k}) err={err}");
    }

    // Embed lookup with odd dim=37
    let (v, d) = (16usize, 37usize);
    let e_data: Vec<f32> = (0..v * d).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
    let e32 = Matrix::from_f32(&ctx, "e32", v, d, &e_data).unwrap();
    let e16 = Matrix::from_f32_as_f16(&ctx, "e16", v, d, &e_data).unwrap();
    let ids = Tensor::from_u32_slice(&ctx, "ids", vec![1, 4], &[0, 3, 15, 7]).unwrap();
    let mut uniforms = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let o32 = ops
        .embed(&mut enc, &mut uniforms, &ids, &e32, 1, 4)
        .unwrap();
    let o16 = ops
        .embed(&mut enc, &mut uniforms, &ids, &e16, 1, 4)
        .unwrap();
    uniforms.upload();
    ctx.queue.submit([enc.finish()]);
    let err = max_abs_diff(
        &o32.to_vec_f32_blocking(&ctx).unwrap(),
        &o16.to_vec_f32_blocking(&ctx).unwrap(),
    );
    assert!(err < 1e-5, "f16 embed err={err}");
}

#[test]
fn test_c2_prepared_hook_zero_uploads_and_exact_parity() {
    use melatonin_core::ops::hook_ops::HookRunner;
    use melatonin_core::{
        HookProgram, Phase, PhaseFilter, PositionSpec, PreparedHookProgram, RunContext, WriteOp,
    };

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());
    let dim = 32usize;
    let init: Vec<f32> = (0..dim).map(|i| (i as f32 - 16.0) * 0.1).collect();

    let mut prog = HookProgram::new();
    prog.write(
        "s",
        WriteOp::Add {
            vector: (0..dim).map(|i| (i as f32) * 0.05).collect(),
            scale: 1.5,
        },
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    prog.write(
        "s",
        WriteOp::SetUnits {
            indices: vec![1, 5, 12],
            values: vec![-2.0, 3.5, 0.25],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_units(
        "s",
        "u",
        vec![0, 1, 5, 12, 31],
        1,
        PositionSpec::Last,
        PhaseFilter::Any,
    );

    let prepared = PreparedHookProgram::prepare(&ops, &prog).unwrap();
    assert_eq!(prepared.num_preloaded_buffers(), 4);

    let run_ctx = RunContext {
        batch: 1,
        seq_len: 1,
        pos_offset: 7,
        phase: Phase::Decode,
        step: 3,
    };

    // Unprepared
    let t_unprep = Tensor::from_f32_slice(&ctx, "t0", vec![1, 1, dim], &init).unwrap();
    let mut u0 = ops.new_uniform_arena();
    let mut enc0 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r0 = HookRunner::new(&ops, &prog, run_ctx, None);
    r0.visit("s", &t_unprep, &mut enc0, &mut u0).unwrap();
    assert!(r0.payload_uploads > 0);
    u0.upload();
    ctx.queue.submit([enc0.finish()]);
    let (reads0, _) = pollster::block_on(r0.finish_reads_async()).unwrap();

    // Prepared: MUST perform zero host-to-GPU payload uploads on decode!
    let t_prep = Tensor::from_f32_slice(&ctx, "t1", vec![1, 1, dim], &init).unwrap();
    let mut u1 = ops.new_uniform_arena();
    let mut enc1 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r1 = HookRunner::with_prepared(&ops, &prepared, run_ctx, None);
    r1.visit("s", &t_prep, &mut enc1, &mut u1).unwrap();
    assert_eq!(
        r1.payload_uploads, 0,
        "prepared decode step should upload 0 payload buffers"
    );
    u1.upload();
    ctx.queue.submit([enc1.finish()]);
    let (reads1, _) = pollster::block_on(r1.finish_reads_async()).unwrap();

    assert_eq!(
        max_abs_diff(
            &t_unprep.to_vec_f32_blocking(&ctx).unwrap(),
            &t_prep.to_vec_f32_blocking(&ctx).unwrap()
        ),
        0.0
    );
    assert_eq!(max_abs_diff(&reads0["u"].data, &reads1["u"].data), 0.0);
}

#[test]
fn test_c2_sharded_vocab_lens_and_matrix_gather() {
    use melatonin_core::tensor::MatrixChunk;
    use std::sync::Arc;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // Build an explicitly 2-shard vocab matrix [160, 19] (odd cols to test f16 packing too)
    let (v, d) = (160usize, 19usize);
    let w_data: Vec<f32> = (0..v * d)
        .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let c0 = Matrix::from_f32(&ctx, "sh0", 96, d, &w_data[..96 * d]).unwrap();
    let c1 = Matrix::from_f32(&ctx, "sh1", 64, d, &w_data[96 * d..]).unwrap();
    let sharded = Matrix {
        rows: v,
        cols: d,
        dtype: melatonin_core::WeightDtype::F32,
        chunks: vec![
            MatrixChunk {
                buffer: Arc::clone(&c0.chunks[0].buffer),
                scales: None,
                row_start: 0,
                rows: 96,
                cols: d,
            },
            MatrixChunk {
                buffer: Arc::clone(&c1.chunks[0].buffer),
                scales: None,
                row_start: 96,
                rows: 64,
                cols: d,
            },
        ],
    };

    let x_data: Vec<f32> = (0..2 * d).map(|i| ((i as f32) - 18.0) * 0.1).collect();
    let x = Tensor::from_f32_slice(&ctx, "x", vec![2, d], &x_data).unwrap();
    let probes = [0u32, 95, 96, 159];
    let res = pollster::block_on(ops.vocab_lens_read_async(&x, &sharded, Some(5.0), 40, &probes))
        .unwrap();

    // CPU exact f64 reference
    for r in 0..2 {
        let mut logits = vec![0.0f64; v];
        for tok in 0..v {
            let mut s = 0.0f64;
            for j in 0..d {
                s += (x_data[r * d + j] as f64) * (w_data[tok * d + j] as f64);
            }
            logits[tok] = 5.0 * (s / 5.0).tanh();
        }
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = logits.iter().map(|&l| (l - max_l).exp()).sum();
        let lse = max_l + sum_e.ln();
        assert!((res.logsumexp[r] as f64 - lse).abs() < 1e-5);

        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
        for k in 0..40 {
            assert_eq!(res.top_ids[r * 40 + k] as usize, order[k]);
            let p_ref = (logits[order[k]] - lse).exp();
            assert!((res.top_probs[r * 40 + k] as f64 - p_ref).abs() < 1e-6);
        }
        for (pi, &tok) in probes.iter().enumerate() {
            let p_ref = (logits[tok as usize] - lse).exp();
            assert!((res.probe_probs[r * probes.len() + pi] as f64 - p_ref).abs() < 1e-6);
        }
    }

    // Matrix row & col gather on both sharded F32 and packed F16 (odd cols = 19)
    let f16_mat = Matrix::from_f32_as_f16(&ctx, "f16m", v, d, &w_data).unwrap();
    let row_ids = [0u32, 95, 96, 159];
    let col_ids = [0u32, 1, 17, 18];
    let r32 = pollster::block_on(ops.gather_matrix_rows_async(&sharded, &row_ids)).unwrap();
    let r16 = pollster::block_on(ops.gather_matrix_rows_async(&f16_mat, &row_ids)).unwrap();
    let c32 = pollster::block_on(ops.gather_matrix_cols_async(&sharded, &col_ids)).unwrap();
    let c16 = pollster::block_on(ops.gather_matrix_cols_async(&f16_mat, &col_ids)).unwrap();
    // All w_data values are exact multiples of 1/16 -> exact in f16!
    assert_eq!(max_abs_diff(&r32, &r16), 0.0);
    assert_eq!(max_abs_diff(&c32, &c16), 0.0);
    for (ci, &col) in col_ids.iter().enumerate() {
        for row in 0..v {
            assert_eq!(c32[ci * v + row], w_data[row * d + col as usize]);
        }
    }
}

#[test]
fn test_prepared_active_mask_and_phase_gating() {
    use melatonin_core::PreparedHookProgram;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());
    let dim = 8usize;
    let init: Vec<f32> = (0..2 * dim).map(|i| (i as f32) * 0.25 - 1.0).collect();

    let mut prog = HookProgram::new();
    // id 0: Add on all positions, any phase
    prog.write(
        "s",
        WriteOp::Add {
            vector: vec![1.0; dim],
            scale: 2.0,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    // id 1: ScaleShiftUnits on decode only
    prog.write(
        "s",
        WriteOp::ScaleShiftUnits {
            indices: vec![0, 3],
            scale: vec![0.5],
            shift: vec![10.0],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::DecodeOnly,
    );
    // id 2: Read full on all positions, any phase
    prog.read_full_tagged("s", "snap", PositionSpec::All, PhaseFilter::Any);
    // id 3: Write on an out-of-range position index (never fires for seq_len=2)
    prog.write(
        "other",
        WriteOp::Add {
            vector: vec![5.0; dim],
            scale: 1.0,
        },
        PositionSpec::Indices(vec![9]),
        PhaseFilter::Any,
    );

    let mut prepared = PreparedHookProgram::prepare(&ops, &prog).unwrap();
    assert_eq!(prepared.num_actions(), 4);
    assert_eq!(prepared.active(), &[true, true, true, true]);
    assert!(prepared.set_active(&[true, false]).is_err());
    assert!(prepared.set_action_active(4, false).is_err());

    let prefill_ctx = RunContext {
        batch: 1,
        seq_len: 2,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };

    // Out-of-range position on "other" -> has_site / has_write must be false even though active=true
    {
        let r = HookRunner::with_prepared(&ops, &prepared, prefill_ctx, None);
        assert!(!r.has_site("other"));
        assert!(!r.has_write("other"));
    }

    // All disabled -> has_site / has_write false, tensor untouched, 0 reads, 0 uploads
    prepared.set_all_active(false);
    assert_eq!(prepared.active(), &[false, false, false, false]);
    {
        let t = Tensor::from_f32_slice(&ctx, "t_off", vec![1, 2, dim], &init).unwrap();
        let mut u = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut r = HookRunner::with_prepared(&ops, &prepared, prefill_ctx, None);
        assert!(!r.has_site("s"));
        assert!(!r.has_write("s"));
        r.visit("s", &t, &mut enc, &mut u).unwrap();
        assert_eq!(r.payload_uploads, 0);
        u.upload();
        ctx.queue.submit([enc.finish()]);
        let (reads, _) = pollster::block_on(r.finish_reads_async()).unwrap();
        assert!(reads.is_empty());
        assert_eq!(
            max_abs_diff(&t.to_vec_f32_blocking(&ctx).unwrap(), &init),
            0.0
        );
    }

    // Enable only id=1 (DecodeOnly) during Prefill -> has_site / has_write MUST be false!
    prepared.set_active(&[false, true, false, false]).unwrap();
    {
        let r = HookRunner::with_prepared(&ops, &prepared, prefill_ctx, None);
        assert!(!r.has_site("s"));
        assert!(!r.has_write("s"));
    }

    // Enable only id=2 (Read) -> has_site=true, has_write=false
    prepared.set_active(&[false, false, true, false]).unwrap();
    {
        let t = Tensor::from_f32_slice(&ctx, "t_ro", vec![1, 2, dim], &init).unwrap();
        let mut u = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut r = HookRunner::with_prepared(&ops, &prepared, prefill_ctx, None);
        assert!(r.has_site("s"));
        assert!(!r.has_write("s"));
        r.visit("s", &t, &mut enc, &mut u).unwrap();
        assert_eq!(r.payload_uploads, 0);
        u.upload();
        ctx.queue.submit([enc.finish()]);
        let (reads, _) = pollster::block_on(r.finish_reads_async()).unwrap();
        assert_eq!(max_abs_diff(&reads["snap"].data, &init), 0.0);
    }

    // Enable id=0 (Add) + id=1 (DecodeOnly ScaleShift) + id=2 (Read) during Decode step (seq_len=1)
    prepared.set_active(&[true, true, true, false]).unwrap();
    let dec_init = init[..dim].to_vec();
    let dec_ctx = RunContext {
        batch: 1,
        seq_len: 1,
        pos_offset: 2,
        phase: Phase::Decode,
        step: 1,
    };
    {
        let t = Tensor::from_f32_slice(&ctx, "t_dec", vec![1, 1, dim], &dec_init).unwrap();
        let mut u = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut r = HookRunner::with_prepared(&ops, &prepared, dec_ctx, None);
        assert!(r.has_site("s"));
        assert!(r.has_write("s"));
        r.visit("s", &t, &mut enc, &mut u).unwrap();
        assert_eq!(r.payload_uploads, 0);
        u.upload();
        ctx.queue.submit([enc.finish()]);
        let (reads, _) = pollster::block_on(r.finish_reads_async()).unwrap();
        let mut expected: Vec<f32> = dec_init.iter().map(|&v| v + 2.0).collect();
        expected[0] = expected[0] * 0.5 + 10.0;
        expected[3] = expected[3] * 0.5 + 10.0;
        assert!(max_abs_diff(&reads["snap"].data, &expected) < 1e-5);
    }
}

#[test]
fn test_moe_inactive_mlp_act_skips_dense_materialization() {
    use melatonin_core::{LoadedModel, PreloadedWeightSource, WeightDtype};

    let ctx = GpuContext::new_blocking().expect("GPU context");

    // 128 experts * 768 intermediate * 512 tokens * 4 bytes = 192 MiB > WebGPU's 128 MiB binding limit!
    // Meanwhile hidden_size = 16 keeps model weights tiny (~19 MiB) so the test runs in milliseconds.
    let vocab = 32usize;
    let d = 16usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 8usize;
    let num_experts = 128usize;
    let moe_i = 768usize;
    let top_k = 2usize;
    let prefill_len = 512usize;

    let cfg_json = format!(
        r#"{{
            "model_type": "qwen3_moe",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {moe_i},
            "moe_intermediate_size": {moe_i},
            "num_hidden_layers": 1,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k},
            "decoder_sparse_step": 1,
            "norm_topk_prob": true,
            "tie_word_embeddings": true,
            "max_position_embeddings": 1024
        }}"#
    );

    let mut src = PreloadedWeightSource::new(cfg_json, WeightDtype::F32);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(31) + seed) % 23) as f32 - 11.0) * 0.02)
            .collect()
    };

    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    src.insert_f32(
        "model.layers.0.input_layernorm.weight".into(),
        vec![d],
        vec![1.0; d],
    );
    src.insert_f32(
        "model.layers.0.post_attention_layernorm.weight".into(),
        vec![d],
        vec![1.0; d],
    );
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        src.insert_f32(
            format!("model.layers.0.self_attn.{proj}.weight"),
            vec![d, d],
            fill(d * d, proj.len() * 7),
        );
    }
    src.insert_f32(
        "model.layers.0.self_attn.q_norm.weight".into(),
        vec![head_dim],
        vec![1.0; head_dim],
    );
    src.insert_f32(
        "model.layers.0.self_attn.k_norm.weight".into(),
        vec![head_dim],
        vec![1.0; head_dim],
    );
    src.insert_f32(
        "model.layers.0.mlp.gate.weight".into(),
        vec![num_experts, d],
        fill(num_experts * d, 13),
    );
    src.insert_f32(
        "model.layers.0.mlp.experts.gate_up_proj".into(),
        vec![num_experts, 2 * moe_i, d],
        fill(num_experts * 2 * moe_i * d, 17),
    );
    src.insert_f32(
        "model.layers.0.mlp.experts.down_proj".into(),
        vec![num_experts, d, moe_i],
        fill(num_experts * d * moe_i, 29),
    );

    let model = LoadedModel::load(ctx.clone(), &src).expect("load synthetic 128-expert MoE");
    let tokens: Vec<u32> = (0..prefill_len).map(|i| (i % vocab) as u32).collect();
    let empty = HookProgram::new();

    // Baseline unhooked prefill
    let mut sess_base = model.new_session(1, 600);
    let base_out = model
        .forward_blocking(&tokens, 1, Some(&mut sess_base), &empty)
        .unwrap();
    let base_logits = base_out.logits.to_vec_f32_blocking(&ctx).unwrap();

    // Hook blocks.0.mlp.act with ScaleShiftUnits (dense buffer at T=512 would be 192 MiB!)
    let mut prog_inactive = HookProgram::new();
    prog_inactive.write(
        "blocks.0.mlp.act",
        WriteOp::ScaleShiftUnits {
            indices: vec![0, moe_i as u32, (2 * moe_i + 5) as u32],
            scale: vec![0.0],
            shift: vec![5.0],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let mut prep_inactive = model.prepare_hooks(&prog_inactive).unwrap();
    prep_inactive.set_active(&[false]).unwrap();

    model.reset_pool_peak();
    let mut sess_inact = model.new_session(1, 600);
    let (inact_out, _) = model
        .forward_prepared_blocking(&tokens, 1, Some(&mut sess_inact), &prep_inactive)
        .unwrap();
    let stats_inact = model.memory_stats(Some(&sess_inact));
    assert!(
        stats_inact.pool_peak_allocated_bytes < 32 * 1024 * 1024,
        "inactive hook materialized dense MoE mlp.act! peak={} bytes",
        stats_inact.pool_peak_allocated_bytes
    );
    let inact_logits = inact_out.logits.to_vec_f32_blocking(&ctx).unwrap();
    assert_eq!(max_abs_diff(&base_logits, &inact_logits), 0.0);

    // Phase-filtered (DecodeOnly) hook active=true must ALSO skip materialization on 512-token prefill,
    // then fire cleanly on 1-token decode (where dense mlp.act is only 384 KiB).
    let mut prog_dec = HookProgram::new();
    prog_dec.write(
        "blocks.0.mlp.act",
        WriteOp::ScaleShiftUnits {
            indices: (0..(num_experts * moe_i) as u32).step_by(64).collect(),
            scale: vec![0.0],
            shift: vec![3.0],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::DecodeOnly,
    );
    let prep_dec = model.prepare_hooks(&prog_dec).unwrap();

    model.reset_pool_peak();
    let mut sess_dec = model.new_session(1, 600);
    let (dec_pre_out, _) = model
        .forward_prepared_blocking(&tokens, 1, Some(&mut sess_dec), &prep_dec)
        .unwrap();
    let stats_dec_pre = model.memory_stats(Some(&sess_dec));
    assert!(
        stats_dec_pre.pool_peak_allocated_bytes < 32 * 1024 * 1024,
        "DecodeOnly hook materialized dense MoE mlp.act during prefill! peak={} bytes",
        stats_dec_pre.pool_peak_allocated_bytes
    );
    assert_eq!(
        max_abs_diff(
            &base_logits,
            &dec_pre_out.logits.to_vec_f32_blocking(&ctx).unwrap()
        ),
        0.0
    );

    // Now decode 1 token: the DecodeOnly hook fires and must differ from unhooked decode!
    let base_step = model
        .forward_blocking(&[7u32], 1, Some(&mut sess_base), &empty)
        .unwrap()
        .logits
        .to_vec_f32_blocking(&ctx)
        .unwrap();
    let (hooked_step_out, uploads) = model
        .forward_prepared_blocking(&[7u32], 1, Some(&mut sess_dec), &prep_dec)
        .unwrap();
    assert_eq!(uploads, 0);
    let hooked_step = hooked_step_out.logits.to_vec_f32_blocking(&ctx).unwrap();
    assert!(
        max_abs_diff(&base_step, &hooked_step) > 1e-3,
        "expected DecodeOnly MoE mlp.act hook to fire on decode step"
    );
}

#[test]
fn test_scale_shift_units_gpu_and_prepared() {
    use melatonin_core::PreparedHookProgram;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // Case 1: unit_width = 1, per-unit scale + per-unit shift on Indices([0, 2])
    let seq = 3usize;
    let dim = 10usize;
    let init: Vec<f32> = (0..seq * dim).map(|i| (i as f32) * 0.2 - 2.0).collect();
    let mut prog = HookProgram::new();
    prog.write(
        "u1",
        WriteOp::ScaleShiftUnits {
            indices: vec![1, 4, 8],
            scale: vec![0.5, 0.0, -2.0],
            shift: vec![1.0, 3.5, 0.25],
            unit_width: 1,
        },
        PositionSpec::Indices(vec![0, 2]),
        PhaseFilter::Any,
    );
    let prep = melatonin_core::PreparedHookProgram::prepare(&ops, &prog).unwrap();
    let t = Tensor::from_f32_slice(&ctx, "t_u1", vec![1, seq, dim], &init).unwrap();
    let run_ctx = RunContext {
        batch: 1,
        seq_len: seq,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut runner = HookRunner::with_prepared(&ops, &prep, run_ctx, None);
    let mut u = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    runner.visit("u1", &t, &mut enc, &mut u).unwrap();
    u.upload();
    ctx.queue.submit([enc.finish()]);
    let got = t.to_vec_f32_blocking(&ctx).unwrap();

    let mut expected = init.clone();
    for p in [0usize, 2] {
        for (k, &unit) in [1usize, 4, 8].iter().enumerate() {
            let sc = [0.5f32, 0.0, -2.0][k];
            let sh = [1.0f32, 3.5, 0.25][k];
            let idx = p * dim + unit;
            expected[idx] = expected[idx] * sc + sh;
        }
    }
    assert!(max_abs_diff(&got, &expected) < 1e-5);

    // Case 2: unit_width = 4 (e.g., attention heads), scalar scale + per-element shift on FromAbsolute(2)
    let uw = 4usize;
    let dim2 = 16usize; // 4 heads of width 4
    let init2: Vec<f32> = (0..seq * dim2).map(|i| (i as f32) * 0.1 - 1.5).collect();
    let per_elem_shift: Vec<f32> = (0..2 * uw).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let mut prog2 = HookProgram::new();
    prog2.write(
        "u4",
        WriteOp::ScaleShiftUnits {
            indices: vec![1, 3],
            scale: vec![0.25],             // scalar
            shift: per_elem_shift.clone(), // per-element (2 * 4 = 8)
            unit_width: uw as u32,
        },
        PositionSpec::FromAbsolute(2),
        PhaseFilter::Any,
    );
    let prep2 = PreparedHookProgram::prepare(&ops, &prog2).unwrap();
    let t2 = Tensor::from_f32_slice(&ctx, "t_u4", vec![1, seq, dim2], &init2).unwrap();
    // pos_offset = 1 -> absolute positions are [1, 2, 3]; FromAbsolute(2) selects local positions [1, 2].
    let run_ctx2 = RunContext {
        batch: 1,
        seq_len: seq,
        pos_offset: 1,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut runner2 = HookRunner::with_prepared(&ops, &prep2, run_ctx2, None);
    let mut u2 = ops.new_uniform_arena();
    let mut enc2 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    runner2.visit("u4", &t2, &mut enc2, &mut u2).unwrap();
    u2.upload();
    ctx.queue.submit([enc2.finish()]);
    let got2 = t2.to_vec_f32_blocking(&ctx).unwrap();

    let mut expected2 = init2.clone();
    for p in [1usize, 2] {
        for (ui, &head) in [1usize, 3].iter().enumerate() {
            for c in 0..uw {
                let idx = p * dim2 + head * uw + c;
                expected2[idx] = expected2[idx] * 0.25 + per_elem_shift[ui * uw + c];
            }
        }
    }
    assert!(max_abs_diff(&got2, &expected2) < 1e-5);

    // Case 3: Decode step (seq_len=1) with PreparedHookProgram uploads 0 payload buffers
    let t_dec = Tensor::from_f32_slice(&ctx, "t_dec", vec![1, 1, dim2], &init2[..dim2]).unwrap();
    let dec_ctx = RunContext {
        batch: 1,
        seq_len: 1,
        pos_offset: 5,
        phase: Phase::Decode,
        step: 1,
    };
    let mut runner_dec = HookRunner::with_prepared(&ops, &prep2, dec_ctx, None);
    let mut u_dec = ops.new_uniform_arena();
    let mut enc_dec = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    runner_dec
        .visit("u4", &t_dec, &mut enc_dec, &mut u_dec)
        .unwrap();
    assert_eq!(runner_dec.payload_uploads, 0);
    u_dec.upload();
    ctx.queue.submit([enc_dec.finish()]);
    let got_dec = t_dec.to_vec_f32_blocking(&ctx).unwrap();
    let mut exp_dec = init2[..dim2].to_vec();
    for (ui, &head) in [1usize, 3].iter().enumerate() {
        for c in 0..uw {
            let idx = head * uw + c;
            exp_dec[idx] = exp_dec[idx] * 0.25 + per_elem_shift[ui * uw + c];
        }
    }
    assert!(max_abs_diff(&got_dec, &exp_dec) < 1e-5);
}

#[test]
fn test_custom_wgsl_per_row_small_dim_positions_and_large_grid() {
    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // One-workgroup-per-row kernel using HookContext.{n_pos, n_rows, grid_x} and @binding(4) positions.
    let per_row_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, _pad: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + params[0] + f32(p);
        j += 64u;
    }
}
"#;

    // 1. Regression check for d < 256 (d = 64, seq_len = 16):
    //    Auto dispatches dispatch_2d(16 * 64, 256) = 4 workgroups -> silently drops rows 4..15!
    //    PerRow dispatches 16 workgroups -> updates all 16 rows.
    let seq = 16usize;
    let dim = 64usize;
    let zeros = vec![0.0f32; seq * dim];
    let run_ctx = RunContext {
        batch: 1,
        seq_len: seq,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };

    let mut prog_auto = HookProgram::new();
    prog_auto.write(
        "s",
        WriteOp::CustomWgsl {
            source: per_row_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![1.0],
            uniforms: [0; 8],
            state_slot: None,
            workgroups: CustomWorkgroups::Auto,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let t_auto = Tensor::from_f32_slice(&ctx, "t_auto", vec![1, seq, dim], &zeros).unwrap();
    let mut u = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r_auto = HookRunner::new(&ops, &prog_auto, run_ctx, None);
    r_auto.visit("s", &t_auto, &mut enc, &mut u).unwrap();
    u.upload();
    ctx.queue.submit([enc.finish()]);
    let got_auto = t_auto.to_vec_f32_blocking(&ctx).unwrap();
    // Prove Auto dropped row 4 (16*64/256 = 4 groups -> rows 0..3 only):
    assert_eq!(got_auto[3 * dim], 4.0);
    assert_eq!(
        got_auto[4 * dim],
        0.0,
        "Auto was expected to drop row 4 at d=64"
    );

    // Now run the exact same kernel with CustomWorkgroups::PerRow
    let mut prog_per_row = HookProgram::new();
    prog_per_row.write(
        "s",
        WriteOp::CustomWgsl {
            source: per_row_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![1.0],
            uniforms: [0; 8],
            state_slot: None,
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let t_pr = Tensor::from_f32_slice(&ctx, "t_pr", vec![1, seq, dim], &zeros).unwrap();
    let mut u2 = ops.new_uniform_arena();
    let mut enc2 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r_pr = HookRunner::new(&ops, &prog_per_row, run_ctx, None);
    r_pr.visit("s", &t_pr, &mut enc2, &mut u2).unwrap();
    u2.upload();
    ctx.queue.submit([enc2.finish()]);
    let got_pr = t_pr.to_vec_f32_blocking(&ctx).unwrap();
    for p in 0..seq {
        for j in 0..dim {
            assert_eq!(got_pr[p * dim + j], 1.0 + p as f32);
        }
    }

    // 2. Non-contiguous PositionSpec::Indices([1, 4, 9, 14]) via @binding(4) positions
    let selected = vec![1u32, 4, 9, 14];
    let mut prog_idx = HookProgram::new();
    prog_idx.write(
        "s",
        WriteOp::CustomWgsl {
            source: per_row_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![10.0],
            uniforms: [0; 8],
            state_slot: None,
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::Indices(selected.clone()),
        PhaseFilter::Any,
    );
    let t_idx = Tensor::from_f32_slice(&ctx, "t_idx", vec![1, seq, dim], &zeros).unwrap();
    let mut u3 = ops.new_uniform_arena();
    let mut enc3 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r_idx = HookRunner::new(&ops, &prog_idx, run_ctx, None);
    r_idx.visit("s", &t_idx, &mut enc3, &mut u3).unwrap();
    u3.upload();
    ctx.queue.submit([enc3.finish()]);
    let got_idx = t_idx.to_vec_f32_blocking(&ctx).unwrap();
    for p in 0..seq {
        let exp = if selected.contains(&(p as u32)) {
            10.0 + p as f32
        } else {
            0.0
        };
        for j in 0..dim {
            assert_eq!(
                got_idx[p * dim + j],
                exp,
                "pos {p} col {j} mismatch (expected {exp})"
            );
        }
    }

    // 3. Large 2D grid > 65,535 rows: batch=100, seq_len=700 -> n_rows=70,000
    let big_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, _pad: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    x[b * ctx.seq_len + p] = f32(row) + 1.0;
}
"#;
    let (big_b, big_t) = (100usize, 700usize);
    let t_big = Tensor::from_f32_slice(
        &ctx,
        "t_big",
        vec![big_b, big_t, 1],
        &vec![0.0; big_b * big_t],
    )
    .unwrap();
    let mut prog_big = HookProgram::new();
    prog_big.write(
        "s",
        WriteOp::CustomWgsl {
            source: big_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![],
            uniforms: [0; 8],
            state_slot: None,
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let big_ctx = RunContext {
        batch: big_b,
        seq_len: big_t,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut u4 = ops.new_uniform_arena();
    let mut enc4 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut r_big = HookRunner::new(&ops, &prog_big, big_ctx, None);
    r_big.visit("s", &t_big, &mut enc4, &mut u4).unwrap();
    u4.upload();
    ctx.queue.submit([enc4.finish()]);
    let got_big = t_big.to_vec_f32_blocking(&ctx).unwrap();
    for probe in [0usize, 1, 65_534, 65_535, 65_536, 69_999] {
        assert_eq!(got_big[probe], (probe + 1) as f32, "probe row {probe}");
    }
}

#[test]
fn test_session_reset_and_inplace_state_bank() {
    use melatonin_core::Session;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let mut sess = Session::new(vec![], 1, 32);
    sess.pos = 5;
    sess.step = 2;

    sess.state_bank.create_zeros(&ctx, "foot", 4);
    sess.state_bank.set_f32(&ctx, "other", &[1.0, 2.0]).unwrap();
    let foot_ptr = sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer;
    let other_ptr = sess.state_bank.get("other").unwrap().buffer() as *const wgpu::Buffer;

    // In-place write must not reallocate and must validate slot name & length
    assert!(sess.write_state(&ctx, "missing", &[0.0]).is_err());
    assert!(sess.write_state(&ctx, "foot", &[1.0, 2.0]).is_err());
    sess.write_state(&ctx, "foot", &[3.0, -4.0, 5.5, 6.25])
        .unwrap();
    assert!(std::ptr::eq(
        sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer,
        foot_ptr
    ));
    let got = sess
        .state_bank
        .get("foot")
        .unwrap()
        .to_vec_f32_blocking(&ctx)
        .unwrap();
    assert_eq!(got, vec![3.0, -4.0, 5.5, 6.25]);

    // In-place zero_state must not reallocate and must leave other slots intact
    assert!(sess.zero_state(&ctx, "missing").is_err());
    sess.zero_state(&ctx, "foot").unwrap();
    assert!(std::ptr::eq(
        sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer,
        foot_ptr
    ));
    assert_eq!(
        sess.state_bank
            .get("foot")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap(),
        vec![0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        sess.state_bank
            .get("other")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap(),
        vec![1.0, 2.0]
    );

    // In-place zero_all_state zeros every slot without reallocating
    sess.write_state(&ctx, "foot", &[9.0, 8.0, 7.0, 6.0])
        .unwrap();
    sess.zero_all_state(&ctx);
    assert!(std::ptr::eq(
        sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer,
        foot_ptr
    ));
    assert!(std::ptr::eq(
        sess.state_bank.get("other").unwrap().buffer() as *const wgpu::Buffer,
        other_ptr
    ));
    assert_eq!(
        sess.state_bank
            .get("foot")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap(),
        vec![0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        sess.state_bank
            .get("other")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap(),
        vec![0.0, 0.0]
    );

    // Session::reset clears pos, step, and StateBank
    sess.reset(&ctx);
    assert_eq!(sess.pos, 0);
    assert_eq!(sess.step, 0);
    assert!(sess.state_bank.is_empty());
    assert!(!sess.state_bank.contains("foot"));
}

#[test]
fn test_hook_program_wire_v1_roundtrip_and_validation() {
    use melatonin_core::{
        HOOK_PROGRAM_WIRE_VERSION, PatchSource, decode_hook_program_wire, encode_hook_program_wire,
    };

    let mut prog = HookProgram::new();
    prog.read_full_tagged(
        "blocks.0.resid_pre",
        "r0",
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_units(
        "blocks.0.mlp.act",
        "u0",
        vec![1, 3, 5],
        1,
        PositionSpec::Last,
        PhaseFilter::DecodeOnly,
    );
    prog.cache_to_gpu(
        "blocks.0.resid_mid",
        "slot0",
        PositionSpec::Range { start: 1, end: 4 },
        PhaseFilter::PrefillOnly,
    );
    prog.write(
        "blocks.0.resid_post",
        WriteOp::Add {
            vector: vec![0.1, 0.2, 0.3, 0.4],
            scale: 1.5,
        },
        PositionSpec::Indices(vec![0, 2]),
        PhaseFilter::StepRange { start: 1, end: 5 },
    );
    prog.write(
        "blocks.0.resid_post",
        WriteOp::ProjectOut {
            read_rows: vec![1.0, 0.0, 0.0, 1.0],
            write_rows: vec![0.5, 0.0, 0.0, 0.5],
            rank: 1,
            dim: 4,
            scale: 0.8,
        },
        PositionSpec::Absolute(vec![3, 7]),
        PhaseFilter::Any,
    );
    prog.write(
        "blocks.1.mlp.act",
        WriteOp::SetUnits {
            indices: vec![0, 2],
            values: vec![1.0, -1.0],
            unit_width: 1,
        },
        PositionSpec::FromAbsolute(2),
        PhaseFilter::Any,
    );
    prog.write(
        "blocks.1.attn.z",
        WriteOp::ScaleShiftUnits {
            indices: vec![1],
            scale: vec![0.25],
            shift: vec![0.5, 0.6, 0.7, 0.8],
            unit_width: 4,
        },
        PositionSpec::All,
        PhaseFilter::DecodeOnly,
    );
    prog.write(
        "blocks.1.mlp.act",
        WriteOp::MeanAblateUnits {
            indices: vec![3, 4],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.write(
        "blocks.1.resid_mid",
        WriteOp::Patch {
            source: PatchSource::HostData {
                values: vec![1.0, 2.0, 3.0, 4.0],
                shape: vec![1, 1, 4],
            },
            alpha: 0.5,
        },
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    prog.write(
        "blocks.1.resid_post",
        WriteOp::CustomWgsl {
            source: "@compute @workgroup_size(1) fn main() {}".to_owned(),
            entry_point: "main".to_owned(),
            params: vec![0.75, 1.25],
            uniforms: [0; 8],
            state_slot: Some("foot".to_owned()),
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );

    assert_eq!(prog.action_count(), 10);
    let (json1, bufs1) = encode_hook_program_wire(&prog).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json1).unwrap();
    assert_eq!(parsed["format"], HOOK_PROGRAM_WIRE_VERSION);
    assert_eq!(parsed["actions"].as_array().unwrap().len(), 10);

    let refs1: Vec<&[f32]> = bufs1.iter().map(Vec::as_slice).collect();
    let decoded = decode_hook_program_wire(&json1, &refs1, None).unwrap();
    assert_eq!(decoded.action_count(), 10);
    let (json2, bufs2) = encode_hook_program_wire(&decoded).unwrap();
    assert_eq!(json1, json2);
    assert_eq!(bufs1, bufs2);

    // Validation failures
    assert!(decode_hook_program_wire(r#"{"format": 2, "actions": []}"#, &[], None).is_err());
    assert!(decode_hook_program_wire(r#"{"format": 0, "actions": []}"#, &[], None).is_err());
    assert!(decode_hook_program_wire(r#"{"actions": []}"#, &[], None).is_err());
    assert!(
        decode_hook_program_wire(r#"{"format": 1, "actions": [], "extra": true}"#, &[], None)
            .is_err()
    );
    assert!(
        decode_hook_program_wire(
            r#"{"format": 1, "actions": [{"op": "add", "site": "s", "buf_idx": 0}]}"#,
            &[],
            None
        )
        .is_err()
    );
    assert!(
        decode_hook_program_wire(
            r#"{"format": 1, "actions": [{"op": "patch", "site": "s"}]}"#,
            &[],
            None
        )
        .is_err()
    );
    assert!(decode_hook_program_wire(
        r#"{"format": 1, "actions": [{"op": "patch", "site": "s", "buf_idx": 0, "cache_slot": "c"}]}"#,
        &[&[1.0f32]],
        None
    )
    .is_err());
    assert!(decode_hook_program_wire(
        r#"{"format": 1, "actions": [{"op": "project_out", "site": "s", "read_buf_idx": 0, "write_buf_idx": 0, "rank": 2, "dim": 4}]}"#,
        &[&[1.0f32; 4]],
        None
    )
    .is_err());
}

#[test]
fn test_v03_declared_state_slots_survive_session_reset_and_wire() {
    use melatonin_core::{
        PreparedHookProgram, Session, decode_hook_program_wire, encode_hook_program_wire,
    };

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    let bump_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
    if (wg.x == 0u && wg.y == 0u) {
        state[0] = state[0] + 1.0;
        x[0] = x[0] + state[0];
    }
}
"#;

    let mut prog = HookProgram::new();
    prog.declare_state("foot", 4);
    prog.write(
        "s",
        WriteOp::CustomWgsl {
            source: bump_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![],
            uniforms: [0; 8],
            state_slot: Some("foot".to_owned()),
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );

    // Wire round-trip includes state_slots and rejects length 0
    let (json, bufs) = encode_hook_program_wire(&prog).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["state_slots"]["foot"], 4);
    let refs: Vec<&[f32]> = bufs.iter().map(Vec::as_slice).collect();
    let decoded = decode_hook_program_wire(&json, &refs, None).unwrap();
    assert_eq!(decoded.state_slots().get("foot"), Some(&4));
    assert!(
        decode_hook_program_wire(
            r#"{"format": 1, "state_slots": {"bad": 0}, "actions": []}"#,
            &[],
            None
        )
        .is_err()
    );

    let prepared = PreparedHookProgram::prepare(&ops, &decoded).unwrap();
    let mut sess = Session::new(vec![], 1, 32);
    // Ad-hoc slot should be dropped on reset; declared slot should survive zeroed in place
    sess.state_bank.create_zeros(&ctx, "adhoc", 2);
    sess.ensure_state_slots(&ctx, prepared.state_slots())
        .unwrap();
    let foot_ptr = sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer;

    let run_once = |s: &Session| -> f32 {
        let t = Tensor::from_f32_slice(&ctx, "t", vec![1, 1, 4], &[10.0, 0.0, 0.0, 0.0]).unwrap();
        let rctx = RunContext {
            batch: 1,
            seq_len: 1,
            pos_offset: s.pos,
            phase: if s.pos == 0 {
                Phase::Prefill
            } else {
                Phase::Decode
            },
            step: s.step,
        };
        let mut runner = HookRunner::with_prepared(&ops, &prepared, rctx, Some(&s.state_bank));
        let mut u = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        runner.visit("s", &t, &mut enc, &mut u).unwrap();
        u.upload();
        ctx.queue.submit([enc.finish()]);
        t.to_vec_f32_blocking(&ctx).unwrap()[0]
    };

    assert_eq!(run_once(&sess), 11.0);
    assert_eq!(run_once(&sess), 12.0);
    assert_eq!(
        sess.state_bank
            .get("foot")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap()[0],
        2.0
    );

    // Session::reset drops adhoc slot and zeroes declared slot in place without reallocating!
    sess.reset(&ctx);
    assert!(!sess.state_bank.contains("adhoc"));
    assert!(sess.state_bank.contains("foot"));
    assert!(std::ptr::eq(
        sess.state_bank.get("foot").unwrap().buffer() as *const wgpu::Buffer,
        foot_ptr
    ));
    assert_eq!(
        sess.state_bank
            .get("foot")
            .unwrap()
            .to_vec_f32_blocking(&ctx)
            .unwrap(),
        vec![0.0; 4]
    );
    // Re-running reused PreparedHookProgram works with zero host re-creation
    assert_eq!(run_once(&sess), 11.0);

    // Explicit clear_state drops declared slots too
    sess.clear_state();
    assert!(sess.state_bank.is_empty());
    assert!(!sess.state_bank.contains("foot"));
}

#[test]
fn test_v03_custom_wgsl_uniforms_barrier_loop_and_cold_flag() {
    use melatonin_core::{
        CustomWgslCall, HOOK_FLAG_COLD, decode_hook_program_wire, encode_hook_program_wire,
    };

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // Kernel loops over uniform `ctx.u0` with `workgroupBarrier()` INSIDE the loop —
    // only valid in WGSL uniformity analysis because `ctx.u0` is in `var<uniform>`.
    // Also verifies `ctx.flags & 1u` (HOOK_FLAG_COLD) and all 8 uniform slots (`u0..u7`).
    let barrier_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

var<workgroup> sh_tile: array<f32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;

    var acc: f32 = 0.0;
    for (var tile: u32 = 0u; tile < ctx.u0; tile = tile + 1u) {
        sh_tile[lid.x] = f32(tile + 1u) * f32(ctx.u1);
        workgroupBarrier();
        acc = acc + sh_tile[(lid.x + 1u) & 31u];
        workgroupBarrier();
    }
    let tail_sum = f32(ctx.u2 + ctx.u3 + ctx.u4 + ctx.u5 + ctx.u6 + ctx.u7);
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + acc + tail_sum;
        j += 32u;
    }
    if (row == 0u && lid.x == 0u) {
        let is_cold = (ctx.flags & 1u) != 0u;
        state[0] = select(200.0, 100.0, is_cold);
    }
}
"#;

    let uniforms = [5u32, 3, 1, 2, 3, 4, 5, 6]; // tiles sum = (1+2+3+4+5)*3 = 45, tail = 21 -> +66
    let data = vec![1.0f32; 4 * 17]; // arbitrary odd dim = 17 < 256
    let init_state = [0.0f32; 1];

    // 1. Cold prefill (pos_offset=0, phase=Prefill, cold=None -> HOOK_FLAG_COLD set)
    assert_eq!(HOOK_FLAG_COLD, 1);
    let out_cold = ops
        .run_custom_wgsl_blocking(CustomWgslCall {
            source: barrier_wgsl,
            entry_point: "main",
            data: &data,
            shape: &[4, 17],
            params: &[],
            uniforms,
            state: Some(&init_state),
            positions: PositionSpec::All,
            workgroups: CustomWorkgroups::PerRow,
            pos_offset: 0,
            phase: Phase::Prefill,
            step: 0,
            cold: None,
        })
        .unwrap();
    assert_eq!(out_cold.shape, vec![4, 17]);
    assert!(out_cold.data.iter().all(|&v| (v - 67.0).abs() < 1e-5));
    assert_eq!(out_cold.state.unwrap(), vec![100.0]);

    // 2. Continuation decode (pos_offset=4, phase=Decode, cold=None -> HOOK_FLAG_COLD cleared)
    let out_warm = ops
        .run_custom_wgsl_blocking(CustomWgslCall {
            source: barrier_wgsl,
            entry_point: "main",
            data: &data[..17],
            shape: &[1, 17],
            params: &[],
            uniforms,
            state: Some(&init_state),
            positions: PositionSpec::All,
            workgroups: CustomWorkgroups::PerRow,
            pos_offset: 4,
            phase: Phase::Decode,
            step: 1,
            cold: None,
        })
        .unwrap();
    assert_eq!(out_warm.state.unwrap(), vec![200.0]);

    // 3. Explicit cold overrides
    let out_force_cold = ops
        .run_custom_wgsl_blocking(CustomWgslCall {
            source: barrier_wgsl,
            entry_point: "main",
            data: &data[..17],
            shape: &[1, 17],
            params: &[],
            uniforms,
            state: Some(&init_state),
            positions: PositionSpec::All,
            workgroups: CustomWorkgroups::PerRow,
            pos_offset: 4,
            phase: Phase::Decode,
            step: 1,
            cold: Some(true),
        })
        .unwrap();
    assert_eq!(out_force_cold.state.unwrap(), vec![100.0]);

    // 4. Wire round-trip for uniforms and rejection of > 8 values
    let mut prog = HookProgram::new();
    prog.write(
        "s",
        WriteOp::CustomWgsl {
            source: barrier_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![],
            uniforms,
            state_slot: None,
            workgroups: CustomWorkgroups::PerRow,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let (json, _) = encode_hook_program_wire(&prog).unwrap();
    let decoded = decode_hook_program_wire(&json, &[], None).unwrap();
    let (json2, _) = encode_hook_program_wire(&decoded).unwrap();
    assert_eq!(json, json2);
    assert!(decode_hook_program_wire(
        r#"{"format": 1, "actions": [{"op": "custom_wgsl", "site": "s", "source": "", "uniforms": [1,2,3,4,5,6,7,8,9]}]}"#,
        &[],
        None
    )
    .is_err());
}

#[test]
fn test_v03_standalone_custom_wgsl_over_65535_rows_and_adversarial() {
    use melatonin_core::CustomWgslCall;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    let big_wgsl = r#"
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    x[base] = x[base] + f32(p) + params[0];
}
"#;

    let rows = 70_000usize;
    let dim = 3usize;
    let mut data = vec![0.0f32; rows * dim];
    data[0] = -0.0;
    data[65_535 * dim] = 1e-6;
    data[(rows - 1) * dim] = 100.0;
    let out = ops
        .run_custom_wgsl_blocking(CustomWgslCall {
            source: big_wgsl,
            entry_point: "main",
            data: &data,
            shape: &[rows, dim],
            params: &[0.5],
            uniforms: [0; 8],
            state: None,
            positions: PositionSpec::All,
            workgroups: CustomWorkgroups::PerRow,
            pos_offset: 0,
            phase: Phase::Prefill,
            step: 0,
            cold: None,
        })
        .unwrap();
    assert_eq!(out.shape, vec![rows, dim]);
    assert!(out.state.is_none());
    assert!((out.data[0] - 0.5).abs() < 1e-6);
    assert!((out.data[65_534 * dim] - 65_534.5).abs() < 1e-2);
    assert!((out.data[65_535 * dim] - 65_535.5).abs() < 1e-2);
    assert!((out.data[(rows - 1) * dim] - (rows as f32 - 1.0 + 100.5)).abs() < 1e-1);
}

#[test]
fn test_v03_moe_last_read_skips_full_dense_materialization() {
    use melatonin_core::{LoadedModel, PreloadedWeightSource, WeightDtype};

    let ctx = GpuContext::new_blocking().expect("GPU context");

    // Target shape matching drowse's MoE prefill benchmark: T=512, 64 experts, width 64
    // (full dense mlp.act = 512 * 64 * 64 * 4 = 8.00 MiB; Last-only compact = 16 KiB).
    let vocab = 256usize;
    let d = 64usize;
    let n_heads = 4usize;
    let n_kv = 2usize;
    let head_dim = 16usize;
    let num_experts = 64usize;
    let moe_i = 64usize;
    let top_k = 2usize;
    let prefill_len = 512usize;

    let cfg_json = format!(
        r#"{{
            "model_type": "qwen3_moe",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {moe_i},
            "moe_intermediate_size": {moe_i},
            "num_hidden_layers": 2,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "num_experts": {num_experts},
            "num_experts_per_tok": {top_k},
            "decoder_sparse_step": 1,
            "norm_topk_prob": true,
            "tie_word_embeddings": true,
            "max_position_embeddings": 1024
        }}"#
    );

    let mut src = PreloadedWeightSource::new(cfg_json, WeightDtype::F32);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(31) + seed) % 23) as f32 - 11.0) * 0.02)
            .collect()
    };
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        src.insert_f32(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim, d],
            fill(n_heads * head_dim * d, 3 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 5 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 7 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, n_heads * head_dim],
            fill(d * n_heads * head_dim, 11 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.mlp.gate.weight"),
            vec![num_experts, d],
            fill(num_experts * d, 13 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.experts.gate_up_proj"),
            vec![num_experts, 2 * moe_i, d],
            fill(num_experts * 2 * moe_i * d, 17 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.experts.down_proj"),
            vec![num_experts, d, moe_i],
            fill(num_experts * d * moe_i, 29 + l),
        );
    }

    let model = LoadedModel::load(ctx.clone(), &src).expect("load 64x64 MoE");
    let tokens: Vec<u32> = (0..prefill_len).map(|i| (i % vocab) as u32).collect();
    let empty = HookProgram::new();

    // Warm pool and pipelines
    let _ = model.forward_blocking(&tokens, 1, None, &empty).unwrap();

    // 1. Bare unsteered peak
    model.reset_pool_peak();
    let _ = model.forward_blocking(&tokens, 1, None, &empty).unwrap();
    let bare_peak = model.memory_stats(None).pool_peak_allocated_bytes;

    // 2. Last-position ReadUnits + inactive ScaleShiftUnits on blocks.1.mlp.act
    let neuron_ids = vec![0u32, 5, 64 + 7, 63 * 64 + 63];
    let mut prog_last = HookProgram::new();
    prog_last.write(
        "blocks.1.mlp.act",
        WriteOp::ScaleShiftUnits {
            indices: vec![5],
            scale: vec![0.0],
            shift: vec![1.0],
            unit_width: 1,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog_last.read_units(
        "blocks.1.mlp.act",
        "gate_neurons",
        neuron_ids.clone(),
        1,
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    let mut prep_last = model.prepare_hooks(&prog_last).unwrap();
    prep_last.set_active(&[false, true]).unwrap();

    model.reset_pool_peak();
    let (out_last, uploads_last) = model
        .forward_prepared_blocking(&tokens, 1, None, &prep_last)
        .unwrap();
    let last_read_peak = model.memory_stats(None).pool_peak_allocated_bytes;
    assert_eq!(
        uploads_last, 0,
        "prepared Last ReadUnits on MoE mlp.act should upload 0 buffers"
    );

    // 3. Sparse multi-position ReadFull (Indices([0, 127, 511]))
    let mut prog_sparse = HookProgram::new();
    prog_sparse.read_full_tagged(
        "blocks.1.mlp.act",
        "sparse_rows",
        PositionSpec::Indices(vec![0, 127, 511]),
        PhaseFilter::Any,
    );
    model.reset_pool_peak();
    let out_sparse = model
        .forward_blocking(&tokens, 1, None, &prog_sparse)
        .unwrap();
    let sparse_read_peak = model.memory_stats(None).pool_peak_allocated_bytes;

    // 4. Full dense ReadFull (All) — materializes the full 8 MiB dense buffer
    let mut prog_all = HookProgram::new();
    prog_all.read_full("blocks.1.mlp.act");
    model.reset_pool_peak();
    let out_all = model.forward_blocking(&tokens, 1, None, &prog_all).unwrap();
    let full_dense_peak = model.memory_stats(None).pool_peak_allocated_bytes;

    let dense_bytes = (prefill_len * num_experts * moe_i * 4) as u64;
    eprintln!(
        "[v0.3 MoE T={prefill_len} E={num_experts} I={moe_i}] bare={:.2} MiB, last_read={:.2} MiB, sparse3_read={:.2} MiB, full_dense={:.2} MiB (dense={:.2} MiB)",
        bare_peak as f64 / 1048576.0,
        last_read_peak as f64 / 1048576.0,
        sparse_read_peak as f64 / 1048576.0,
        full_dense_peak as f64 / 1048576.0,
        dense_bytes as f64 / 1048576.0,
    );

    assert!(
        last_read_peak.saturating_sub(bare_peak) < dense_bytes / 16,
        "Last read materialized dense MoE buffer! bare={bare_peak} last={last_read_peak}"
    );
    assert!(
        sparse_read_peak.saturating_sub(bare_peak) < dense_bytes / 8,
        "3-pos read materialized dense MoE buffer! bare={bare_peak} sparse={sparse_read_peak}"
    );
    assert!(
        full_dense_peak.saturating_sub(last_read_peak) >= dense_bytes - 256 * 1024,
        "expected full_dense to be ~8 MiB above last_read: full={full_dense_peak} last={last_read_peak}"
    );

    // Exact bit-for-bit parity against full dense ReadFull
    let width = num_experts * moe_i;
    let all_data = &out_all.reads["blocks.1.mlp.act"].data;
    let got_last = &out_last.reads["gate_neurons"].data;
    assert_eq!(
        out_last.reads["gate_neurons"].shape,
        vec![1, 1, neuron_ids.len()]
    );
    for (k, &n_id) in neuron_ids.iter().enumerate() {
        let ref_v = all_data[(prefill_len - 1) * width + n_id as usize];
        assert_eq!(got_last[k], ref_v, "neuron {n_id} mismatch at Last");
    }
    let got_sparse = &out_sparse.reads["sparse_rows"].data;
    assert_eq!(out_sparse.reads["sparse_rows"].shape, vec![1, 3, width]);
    for (ri, &pos) in [0usize, 127, 511].iter().enumerate() {
        assert_eq!(
            max_abs_diff(
                &got_sparse[ri * width..(ri + 1) * width],
                &all_data[pos * width..(pos + 1) * width],
            ),
            0.0
        );
    }
}

#[test]
fn test_v03_read_before_writes_ordering_and_wire() {
    use melatonin_core::{PreparedHookProgram, decode_hook_program_wire, encode_hook_program_wire};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());
    let dim = 8usize;
    let init: Vec<f32> = (0..2 * dim).map(|i| (i as f32) * 0.5 - 2.0).collect();

    // Register write FIRST (id = 0), then append before_writes read (id = 1),
    // post-write read (id = 2), and before_writes cache (id = 3).
    let mut prog = HookProgram::new();
    prog.write(
        "s",
        WriteOp::Add {
            vector: vec![10.0; dim],
            scale: 1.0,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_full_before_writes("s", "pre", PositionSpec::All, PhaseFilter::Any);
    prog.read_full_tagged("s", "post", PositionSpec::All, PhaseFilter::Any);
    prog.cache_to_gpu_before_writes("s", "pre_cache", PositionSpec::All, PhaseFilter::Any);
    assert_eq!(prog.action_count(), 4);

    // Wire round-trip preserves before_writes=true and omits it when false
    let (json, bufs) = encode_hook_program_wire(&prog).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["actions"][1]["before_writes"], true);
    assert!(parsed["actions"][2].get("before_writes").is_none());
    assert_eq!(parsed["actions"][3]["before_writes"], true);
    let refs: Vec<&[f32]> = bufs.iter().map(Vec::as_slice).collect();
    let decoded = decode_hook_program_wire(&json, &refs, None).unwrap();

    let prep = PreparedHookProgram::prepare(&ops, &decoded).unwrap();
    let t = Tensor::from_f32_slice(&ctx, "t_bw", vec![1, 2, dim], &init).unwrap();
    let rctx = RunContext {
        batch: 1,
        seq_len: 2,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut runner = HookRunner::with_prepared(&ops, &prep, rctx, None);
    let mut u = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    runner.visit("s", &t, &mut enc, &mut u).unwrap();
    u.upload();
    ctx.queue.submit([enc.finish()]);
    let (reads, cache) = pollster::block_on(runner.finish_reads_async()).unwrap();

    let expected_post: Vec<f32> = init.iter().map(|&v| v + 10.0).collect();
    assert_eq!(max_abs_diff(&reads["pre"].data, &init), 0.0);
    assert_eq!(max_abs_diff(&reads["post"].data, &expected_post), 0.0);
    assert_eq!(
        max_abs_diff(
            &cache["pre_cache"].to_vec_f32_blocking(&ctx).unwrap(),
            &init
        ),
        0.0
    );
}

fn build_tiny_qwen3_source(
    vocab: usize,
    d: usize,
    inter: usize,
    n_layers: usize,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::{PreloadedWeightSource, WeightDtype};
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = d / n_heads;
    let config = format!(
        r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": {n_layers},
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }}"#
    );
    let mut src = PreloadedWeightSource::new(config, WeightDtype::F32);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37) + seed) % 29) as f32 - 14.0) * 0.015)
            .collect()
    };
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    for l in 0..n_layers {
        let lp = format!("model.layers.{l}");
        src.insert_f32(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim, d],
            fill(n_heads * head_dim * d, 3 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 5 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 7 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, n_heads * head_dim],
            fill(d * n_heads * head_dim, 11 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            fill(inter * d, 13 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            fill(inter * d, 17 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            fill(d * inter, 23 + l),
        );
    }
    src
}

#[test]
fn test_v031_logits_mode_none_last_positions_and_hook_guard() {
    use melatonin_core::{LoadedModel, LogitsMode, MelatoninError};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    // Big vocab so full [1, 64, 16384] logits = 4 MiB while the rest of the tiny model is < 100 KiB.
    let vocab = 16_384usize;
    let d = 32usize;
    let seq = 64usize;
    let src = build_tiny_qwen3_source(vocab, d, 64, 2);
    let model = LoadedModel::load(ctx.clone(), &src).expect("load qwen3");

    let tokens: Vec<u32> = (0..seq).map(|i| (i * 17 % vocab) as u32).collect();
    let empty = HookProgram::new();

    // 1. None & Last BEFORE any All pass so BufferPool peak proves logits scratch is never allocated
    model.reset_pool_peak();
    let out_none = model
        .forward_with_logits_blocking(&tokens, 1, None, &empty, &LogitsMode::None)
        .unwrap();
    let peak_none = model.memory_stats(None).pool_peak_allocated_bytes;
    assert_eq!(out_none.logits.shape(), &[1, 0, vocab]);
    assert!(
        out_none
            .logits
            .to_vec_f32_blocking(&ctx)
            .unwrap()
            .is_empty()
    );

    model.reset_pool_peak();
    let out_last = model
        .forward_with_logits_blocking(&tokens, 1, None, &empty, &LogitsMode::Last)
        .unwrap();
    let peak_last = model.memory_stats(None).pool_peak_allocated_bytes;
    assert_eq!(out_last.logits.shape(), &[1, 1, vocab]);

    let out_pos = model
        .forward_with_logits_blocking(
            &tokens,
            1,
            None,
            &empty,
            &LogitsMode::Positions(vec![0, 17, 63]),
        )
        .unwrap();
    assert_eq!(out_pos.logits.shape(), &[1, 3, vocab]);

    // Now run All and compare peaks + exact values
    model.reset_pool_peak();
    let out_all = model
        .forward_with_logits_blocking(&tokens, 1, None, &empty, &LogitsMode::All)
        .unwrap();
    let peak_all = model.memory_stats(None).pool_peak_allocated_bytes;
    let full_logits_bytes = (seq * vocab * 4) as u64;
    assert!(
        peak_all.saturating_sub(peak_none) >= full_logits_bytes - 256 * 1024,
        "LogitsMode::None should avoid ~4 MiB logits scratch: none={peak_none}, all={peak_all}"
    );
    assert!(
        peak_all.saturating_sub(peak_last) >= full_logits_bytes - 512 * 1024,
        "LogitsMode::Last should avoid ~4 MiB logits scratch: last={peak_last}, all={peak_all}"
    );

    let all_v = out_all.logits.to_vec_f32_blocking(&ctx).unwrap();
    let last_v = out_last.logits.to_vec_f32_blocking(&ctx).unwrap();
    let pos_v = out_pos.logits.to_vec_f32_blocking(&ctx).unwrap();
    assert!(
        max_abs_diff(&last_v, &all_v[(seq - 1) * vocab..]) < 1e-5,
        "Last logits diverged from All"
    );
    for (k, &p) in [0usize, 17, 63].iter().enumerate() {
        assert!(
            max_abs_diff(
                &pos_v[k * vocab..(k + 1) * vocab],
                &all_v[p * vocab..(p + 1) * vocab]
            ) < 1e-5,
            "Positions[{k}] (pos={p}) logits diverged from All"
        );
    }

    // 2. Active hook on "logits" + LogitsMode::None must fail with InvalidHook
    let mut hooked_logits = HookProgram::new();
    hooked_logits.write(
        "logits",
        WriteOp::Add {
            vector: vec![1.0; vocab],
            scale: 0.5,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    let err = model
        .forward_with_logits_blocking(&tokens, 1, None, &hooked_logits, &LogitsMode::None)
        .err()
        .expect("LogitsMode::None must reject active 'logits' hook");
    assert!(matches!(err, MelatoninError::InvalidHook(_)));

    // 3. Active hook on "logits" + LogitsMode::Last must apply the write and return shifted last row
    let out_hook_last = model
        .forward_with_logits_blocking(&tokens, 1, None, &hooked_logits, &LogitsMode::Last)
        .unwrap();
    let hook_last_v = out_hook_last.logits.to_vec_f32_blocking(&ctx).unwrap();
    let expected_shifted: Vec<f32> = all_v[(seq - 1) * vocab..]
        .iter()
        .map(|&v| v + 0.5)
        .collect();
    assert!(max_abs_diff(&hook_last_v, &expected_shifted) < 1e-5);

    // 4. Out-of-range position fails with ShapeMismatch
    let err_oob = model
        .forward_with_logits_blocking(
            &tokens,
            1,
            None,
            &empty,
            &LogitsMode::Positions(vec![seq as u32]),
        )
        .err()
        .expect("OOB position must fail");
    assert!(matches!(err_oob, MelatoninError::ShapeMismatch(_)));
}

#[test]
fn test_v031_resident_lens_matrix_single_and_stacked() {
    use melatonin_core::LoadedModel;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let vocab = 128usize;
    let d = 32usize;
    let src = build_tiny_qwen3_source(vocab, d, 64, 2);
    let model = LoadedModel::load(ctx.clone(), &src).expect("load qwen3");

    let n_rows = 3usize;
    let vecs: Vec<f32> = (0..n_rows * d)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let mat0: Vec<f32> = (0..d * d)
        .map(|i| {
            if i / d == i % d {
                1.0
            } else {
                ((i % 7) as f32 - 3.0) * 0.02
            }
        })
        .collect();
    let mat1: Vec<f32> = (0..d * d)
        .map(|i| {
            if i / d == i % d {
                0.8
            } else {
                ((i % 11) as f32 - 5.0) * 0.015
            }
        })
        .collect();
    let mut stacked = Vec::with_capacity(2 * d * d);
    stacked.extend_from_slice(&mat0);
    stacked.extend_from_slice(&mat1);

    let single_handle = model.create_lens_matrix(&mat0).unwrap();
    assert_eq!(single_handle.d_model(), d);
    assert_eq!(single_handle.num_layers(), 1);
    assert_eq!(single_handle.byte_size(), (d * d * 4) as u64);
    assert!(single_handle.layer(1).is_err());

    let stacked_handle = model.create_lens_matrix(&stacked).unwrap();
    assert_eq!(stacked_handle.num_layers(), 2);
    assert_eq!(stacked_handle.byte_size(), (2 * d * d * 4) as u64);

    let probes = vec![0u32, 5, 42, 127];
    let inline0 = model
        .lens_read_blocking(&vecs, n_rows, Some(&mat0), 8, &probes)
        .unwrap();
    let res0 = model
        .lens_read_with_matrix_blocking(
            &vecs,
            n_rows,
            Some(single_handle.layer(0).unwrap()),
            8,
            &probes,
        )
        .unwrap();
    assert_eq!(inline0.top_ids, res0.top_ids);
    assert_eq!(max_abs_diff(&inline0.top_probs, &res0.top_probs), 0.0);
    assert_eq!(max_abs_diff(&inline0.probe_probs, &res0.probe_probs), 0.0);

    let inline1 = model
        .lens_read_blocking(&vecs, n_rows, Some(&mat1), 8, &probes)
        .unwrap();
    let res1 = model
        .lens_read_with_matrix_blocking(
            &vecs,
            n_rows,
            Some(stacked_handle.layer(1).unwrap()),
            8,
            &probes,
        )
        .unwrap();
    assert_eq!(inline1.top_ids, res1.top_ids);
    assert_eq!(max_abs_diff(&inline1.top_probs, &res1.top_probs), 0.0);

    // S-lens footprint with resident k_matrix matches inline k_matrix bit-for-bit
    let mean_e: Vec<f32> = (0..d).map(|i| (i as f32) * 0.01).collect();
    let fp_inline = model
        .s_lens_footprint_blocking(
            &vecs,
            n_rows,
            Some(&mat1),
            None,
            &mean_e,
            None,
            None,
            &[],
            6,
            &probes,
        )
        .unwrap();
    let fp_res = model
        .s_lens_footprint_with_matrix_blocking(
            &vecs,
            n_rows,
            Some(stacked_handle.layer(1).unwrap()),
            None,
            &mean_e,
            None,
            None,
            &[],
            6,
            &probes,
        )
        .unwrap();
    assert_eq!(fp_inline.top_ids, fp_res.top_ids);
    assert_eq!(max_abs_diff(&fp_inline.top_scores, &fp_res.top_scores), 0.0);
    assert_eq!(
        max_abs_diff(&fp_inline.probe_scores, &fp_res.probe_scores),
        0.0
    );
}

#[test]
fn test_v031_session_truncate_kv_and_refuse_recurrent() {
    use melatonin_core::cache::DeltaNetCache;
    use melatonin_core::{LayerCache, LoadedModel, MelatoninError, Session};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let vocab = 128usize;
    let d = 32usize;
    let src = build_tiny_qwen3_source(vocab, d, 64, 2);
    let model = LoadedModel::load(ctx.clone(), &src).expect("load qwen3");
    let empty = HookProgram::new();

    let prefix: Vec<u32> = vec![1, 5, 9, 13, 17, 21];
    let branch_a: Vec<u32> = vec![30, 31, 32];
    let branch_b: Vec<u32> = vec![40, 41];

    // Reference: fresh session runs prefix + branch_b directly
    let mut sess_ref = model.new_session(1, 32);
    let _ = model
        .forward_blocking(&prefix, 1, Some(&mut sess_ref), &empty)
        .unwrap();
    let out_ref_b = model
        .forward_blocking(&branch_b, 1, Some(&mut sess_ref), &empty)
        .unwrap();
    let logits_ref_b = out_ref_b.logits.to_vec_f32_blocking(&ctx).unwrap();

    // Forked session: prefill prefix, decode branch_a one by one, truncate back to prefix.len(), run branch_b
    let mut sess = model.new_session(1, 32);
    sess.declare_state(&ctx, "foot", 4).unwrap();
    sess.write_state(&ctx, "foot", &[1.0, 2.0, 3.0, 4.0])
        .unwrap();
    let _ = model
        .forward_blocking(&prefix, 1, Some(&mut sess), &empty)
        .unwrap();
    assert_eq!(sess.pos, 6);
    assert_eq!(sess.step, 0);
    for &tok in &branch_a {
        let _ = model
            .forward_blocking(&[tok], 1, Some(&mut sess), &empty)
            .unwrap();
    }
    assert_eq!(sess.pos, 9);
    assert_eq!(sess.step, 3);

    // Out-of-bounds truncate fails
    assert!(matches!(
        sess.truncate(&ctx, 10),
        Err(MelatoninError::ShapeMismatch(_))
    ));
    // No-op truncate preserves state_bank
    sess.truncate(&ctx, 9).unwrap();
    let foot_same = sess
        .state_bank
        .get("foot")
        .unwrap()
        .to_vec_f32_blocking(&ctx)
        .unwrap();
    assert_eq!(foot_same, vec![1.0, 2.0, 3.0, 4.0]);

    // Real truncate back to prefix.len() = 6: zeroes declared slot in place and rewinds pos/step
    sess.truncate(&ctx, prefix.len()).unwrap();
    assert_eq!(sess.pos, 6);
    assert_eq!(sess.step, 0);
    let foot_zeroed = sess
        .state_bank
        .get("foot")
        .unwrap()
        .to_vec_f32_blocking(&ctx)
        .unwrap();
    assert_eq!(foot_zeroed, vec![0.0, 0.0, 0.0, 0.0]);

    let out_fork_b = model
        .forward_blocking(&branch_b, 1, Some(&mut sess), &empty)
        .unwrap();
    let logits_fork_b = out_fork_b.logits.to_vec_f32_blocking(&ctx).unwrap();
    assert_eq!(max_abs_diff(&logits_fork_b, &logits_ref_b), 0.0);

    // Recurrent DeltaNet session: truncate(pos) and truncate(0) succeed, 0 < len < pos returns Unsupported
    let dn = DeltaNetCache::new(&ctx, 1, 2, 8, 8, 16, 4);
    let mut rec_sess = Session::new(vec![LayerCache::Recurrent(dn)], 1, 32);
    rec_sess.pos = 7;
    rec_sess.step = 2;
    rec_sess.truncate(&ctx, 7).unwrap();
    assert!(matches!(
        rec_sess.truncate(&ctx, 4),
        Err(MelatoninError::Unsupported(_))
    ));
    assert_eq!(
        rec_sess.pos, 7,
        "failed truncate must not mutate session pos"
    );
    rec_sess.truncate(&ctx, 0).unwrap();
    assert_eq!(rec_sess.pos, 0);
    assert_eq!(rec_sess.step, 0);
}

#[test]
fn test_v04_q4f32_gemv_tiled_embed_gather_and_mlc_config() {
    use melatonin_core::{Matrix, WeightDtype, dequantize_q4_f32_cpu, normalize_mlc_config};
    use std::sync::Arc;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // Non-multiple-of-32 rows (N = 77) and K = 96 (3 groups of 32) to exercise all edge guards
    let (n, k) = (77usize, 96usize);
    let k_words = k / 8;
    let k_groups = k / 32;
    let q_words: Vec<u32> = (0..n * k_words)
        .map(|i| {
            let mut word = 0u32;
            for nib in 0..8 {
                let v = ((i * 13 + nib * 7 + 3) % 16) as u32;
                word |= v << (nib * 4);
            }
            word
        })
        .collect();
    let q_scales: Vec<f32> = (0..n * k_groups)
        .map(|i| 0.01 + ((i * 19 + 5) % 23) as f32 * 0.005)
        .collect();

    let w_f32 = dequantize_q4_f32_cpu(n, k, &q_words, &q_scales).unwrap();
    let mat_q4 = Matrix::from_q4_f32(&ctx, "q4-w", n, k, &q_words, &q_scales).unwrap();
    let mat_f32 = Matrix::from_f32(&ctx, "f32-w", n, k, &w_f32).unwrap();
    assert_eq!(mat_q4.dtype, WeightDtype::Q4F32);
    assert_eq!(
        mat_q4.byte_size(),
        (n * k_words * 4 + n * k_groups * 4) as u64
    );

    let bias_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 38.0) * 0.02).collect();
    let bias_t = Tensor::from_f32_slice(&ctx, "bias", vec![n], &bias_vals).unwrap();

    // 1. Decode GEMV (M = 1 and M = 3)
    for m in [1usize, 3] {
        let x_vals: Vec<f32> = (0..m * k)
            .map(|i| ((i * 29 + 7) % 31) as f32 * 0.07 - 1.0)
            .collect();
        let x_t = Tensor::from_f32_slice(&ctx, "x", vec![m, k], &x_vals).unwrap();
        let mut u = ops.new_uniform_arena();
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let y_q4 = ops
            .linear(&mut enc, &mut u, &x_t, &mat_q4, Some(&bias_t))
            .unwrap();
        let y_ref = ops
            .linear(&mut enc, &mut u, &x_t, &mat_f32, Some(&bias_t))
            .unwrap();
        u.upload();
        ctx.queue.submit([enc.finish()]);
        let got = y_q4.to_vec_f32_blocking(&ctx).unwrap();
        let expected = y_ref.to_vec_f32_blocking(&ctx).unwrap();
        let diff = max_abs_diff(&got, &expected);
        assert!(diff < 1e-5, "Q4 GEMV M={m} diff={diff}");
    }

    // 2. Prefill tiled GEMM (M = 45, non-multiple of 32)
    let m_pre = 45usize;
    let x_pre: Vec<f32> = (0..m_pre * k)
        .map(|i| ((i * 17 + 11) % 37) as f32 * 0.05 - 0.9)
        .collect();
    let x_pre_t = Tensor::from_f32_slice(&ctx, "x-pre", vec![m_pre, k], &x_pre).unwrap();
    let mut u = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let y_q4_pre = ops
        .linear(&mut enc, &mut u, &x_pre_t, &mat_q4, Some(&bias_t))
        .unwrap();
    let y_ref_pre = ops
        .linear(&mut enc, &mut u, &x_pre_t, &mat_f32, Some(&bias_t))
        .unwrap();
    u.upload();
    ctx.queue.submit([enc.finish()]);
    let got_pre = y_q4_pre.to_vec_f32_blocking(&ctx).unwrap();
    let exp_pre = y_ref_pre.to_vec_f32_blocking(&ctx).unwrap();
    let diff_pre = max_abs_diff(&got_pre, &exp_pre);
    assert!(diff_pre < 1e-5, "Q4 tiled GEMM M={m_pre} diff={diff_pre}");

    // 3. Embed + gather_matrix_rows + gather_matrix_cols (bit-exact vs CPU dequantization!)
    let tok_ids = vec![0u32, 13, 45, 76];
    let tok_t = Tensor::from_u32_slice(&ctx, "toks", vec![1, tok_ids.len()], &tok_ids).unwrap();
    let mut u2 = ops.new_uniform_arena();
    let mut enc2 = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let emb_q4 = ops
        .embed(&mut enc2, &mut u2, &tok_t, &mat_q4, 1, tok_ids.len())
        .unwrap();
    u2.upload();
    ctx.queue.submit([enc2.finish()]);
    let got_emb = emb_q4.to_vec_f32_blocking(&ctx).unwrap();
    for (i, &r) in tok_ids.iter().enumerate() {
        let rr = r as usize;
        assert_eq!(
            max_abs_diff(&got_emb[i * k..(i + 1) * k], &w_f32[rr * k..(rr + 1) * k]),
            0.0,
            "embed row {r} mismatch"
        );
    }

    let got_rows = pollster::block_on(ops.gather_matrix_rows_async(&mat_q4, &tok_ids)).unwrap();
    assert_eq!(max_abs_diff(&got_rows, &got_emb), 0.0);

    let col_ids = vec![0u32, 7, 8, 31, 32, 63, 95];
    let got_cols = pollster::block_on(ops.gather_matrix_cols_async(&mat_q4, &col_ids)).unwrap();
    for (ci, &c) in col_ids.iter().enumerate() {
        for r in 0..n {
            assert_eq!(
                got_cols[ci * n + r],
                w_f32[r * k + c as usize],
                "gather_cols mismatch at col={c}, row={r}"
            );
        }
    }

    // 4. Sharded Q4 matrix (2 chunks) works across linear + vocab_lens_read
    let c0 = Matrix::from_q4_f32(
        &ctx,
        "q4s0",
        32,
        k,
        &q_words[..32 * k_words],
        &q_scales[..32 * k_groups],
    )
    .unwrap();
    let c1 = Matrix::from_q4_f32(
        &ctx,
        "q4s1",
        n - 32,
        k,
        &q_words[32 * k_words..],
        &q_scales[32 * k_groups..],
    )
    .unwrap();
    let sharded_q4 = Matrix {
        rows: n,
        cols: k,
        dtype: WeightDtype::Q4F32,
        chunks: vec![
            melatonin_core::tensor::MatrixChunk {
                buffer: Arc::clone(&c0.chunks[0].buffer),
                scales: c0.chunks[0].scales.clone(),
                row_start: 0,
                rows: 32,
                cols: k,
            },
            melatonin_core::tensor::MatrixChunk {
                buffer: Arc::clone(&c1.chunks[0].buffer),
                scales: c1.chunks[0].scales.clone(),
                row_start: 32,
                rows: n - 32,
                cols: k,
            },
        ],
    };
    let lens_q4 = pollster::block_on(ops.vocab_lens_read_async(
        &x_pre_t,
        &sharded_q4,
        None,
        8,
        &[0, 31, 32, 76],
    ))
    .unwrap();
    let lens_f32 = pollster::block_on(ops.vocab_lens_read_async(
        &x_pre_t,
        &mat_f32,
        None,
        8,
        &[0, 31, 32, 76],
    ))
    .unwrap();
    assert_eq!(lens_q4.top_ids, lens_f32.top_ids);
    assert!(max_abs_diff(&lens_q4.top_probs, &lens_f32.top_probs) < 1e-5);
    assert!(max_abs_diff(&lens_q4.probe_probs, &lens_f32.probe_probs) < 1e-5);

    // 5. normalize_mlc_config preserves Gemma 3 4B linear RoPE scaling factor=8 & pre-offset norms
    let gemma4b_chat = r#"{
        "model_type": "gemma3_text",
        "quantization": "q4f32_1",
        "model_config": {
            "vocab_size": 262208,
            "context_window_size": 4096,
            "text_config": {
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_hidden_layers": 34,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "position_embedding_base": 1000000,
                "rope_local_base_freq": 10000,
                "rope_scaling": { "factor": 8, "rope_type": "linear" },
                "sliding_window_pattern": 6,
                "sliding_window_size": 1024,
                "query_pre_attn_scalar": 256,
                "rms_norm_eps": 1e-6,
                "attention_bias": false
            }
        }
    }"#;
    let (norm_json, meta) = normalize_mlc_config(gemma4b_chat).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&norm_json).unwrap();
    assert_eq!(parsed["vocab_size"], 262208);
    assert_eq!(parsed["mlc_norms_pre_offset"], true);
    assert_eq!(
        parsed["rope_parameters"]["full_attention"]["rope_type"],
        "linear"
    );
    assert_eq!(parsed["rope_parameters"]["full_attention"]["factor"], 8);
    assert_eq!(meta.source_prefix, "language_model.");
}

#[test]
fn test_v042_device_lost_and_adapter_name() {
    let ctx = GpuContext::new_blocking().expect("GPU context");
    assert!(
        !ctx.adapter_name.is_empty(),
        "native adapter_name should be populated"
    );
    assert!(!ctx.is_device_lost());
    assert!(ctx.device_lost_info().is_none());

    let (tx, rx) = std::sync::mpsc::channel();
    ctx.on_device_lost(move |info| {
        let _ = tx.send(info);
    });
    let ops = Ops::new(ctx.clone());
    let t = Tensor::from_f32_slice(&ctx, "t-before-loss", vec![4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    ctx.destroy();

    let info = pollster::block_on(ctx.wait_device_lost_async());
    assert_eq!(info.reason, "destroyed");
    assert!(ctx.is_device_lost());
    let cb_info = rx.recv().expect("device lost callback should fire");
    assert_eq!(cb_info.reason, "destroyed");

    let err = ctx.check_not_lost().expect_err("lost device must fail");
    assert!(matches!(
        err,
        melatonin_core::MelatoninError::DeviceLost { ref reason, .. } if reason == "destroyed"
    ));

    // Both uploading new tensors and running ops on existing tensors fail with typed DeviceLost
    let upload_err = Tensor::from_f32_slice(&ctx, "t-lost", vec![4], &[1.0, 2.0, 3.0, 4.0]);
    assert!(matches!(
        upload_err,
        Err(melatonin_core::MelatoninError::DeviceLost { .. })
    ));
    let res = ops.top_k_logits_blocking(&t, 2, &melatonin_core::TopKLogitsOptions::default());
    assert!(matches!(
        res,
        Err(melatonin_core::MelatoninError::DeviceLost { .. })
    ));
}

#[test]
fn test_v054_s_lens_footprint_mask_bits_across_shards() {
    use melatonin_core::tensor::MatrixChunk;
    use std::sync::Arc;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // A two-shard embedding [160, 19]; the mask drops every third id, both shard edges and an
    // id past the vocabulary (ignored), and one probe is a dropped id.
    let (v, d) = (160usize, 19usize);
    let e_data: Vec<f32> = (0..v * d)
        .map(|i| (((i * 41 + 7) % 31) as f32 - 15.0) * 0.0625)
        .collect();
    let c0 = Matrix::from_f32(&ctx, "e0", 96, d, &e_data[..96 * d]).unwrap();
    let c1 = Matrix::from_f32(&ctx, "e1", 64, d, &e_data[96 * d..]).unwrap();
    let embed = Matrix {
        rows: v,
        cols: d,
        dtype: melatonin_core::WeightDtype::F32,
        chunks: vec![
            MatrixChunk {
                buffer: Arc::clone(&c0.chunks[0].buffer),
                scales: None,
                row_start: 0,
                rows: 96,
                cols: d,
            },
            MatrixChunk {
                buffer: Arc::clone(&c1.chunks[0].buffer),
                scales: None,
                row_start: 96,
                rows: 64,
                cols: d,
            },
        ],
    };
    let mut mask_ids: Vec<u32> = (0..v as u32).filter(|t| t % 3 == 1).collect();
    mask_ids.extend([95u32, 96, 159, 1000]);
    let dropped = |t: usize| t % 3 == 1 || t == 95 || t == 96 || t == 159;
    let n_rows = 3usize;
    let u_data: Vec<f32> = (0..n_rows * d)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.07)
        .collect();
    let u = Tensor::from_f32_slice(&ctx, "u", vec![n_rows, d], &u_data).unwrap();
    let u_dot_mean = [0.25f32, -0.5, 0.0];
    let inv_denom = [1.0f32, 0.5, 2.0];
    let (scale_e, top_k) = (1.5f32, 40usize);
    let probes = [0u32, 1, 97, 158];
    let res = pollster::block_on(ops.s_lens_footprint_async(
        &u,
        &u_dot_mean,
        &inv_denom,
        &embed,
        scale_e,
        None,
        &mask_ids,
        top_k,
        &probes,
        &[],
    ))
    .unwrap();
    assert_eq!(res.top_k, top_k);

    for r in 0..n_rows {
        let z: Vec<f64> = (0..v)
            .map(|t| {
                if dropped(t) {
                    return f64::NEG_INFINITY;
                }
                let dot: f64 = (0..d)
                    .map(|j| (u_data[r * d + j] as f64) * (e_data[t * d + j] as f64))
                    .sum();
                ((scale_e as f64) * dot - u_dot_mean[r] as f64) * inv_denom[r] as f64
            })
            .collect();
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then_with(|| a.cmp(&b)));
        for k in 0..top_k {
            let id = res.top_ids[r * top_k + k] as usize;
            assert!(!dropped(id), "row {r} rank {k}: dropped id {id}");
            assert_eq!(id, order[k], "row {r} rank {k}");
            assert!((res.top_scores[r * top_k + k] as f64 - z[id]).abs() < 1e-5);
        }
        for (pi, &tok) in probes.iter().enumerate() {
            let got = res.probe_scores[r * probes.len() + pi];
            if dropped(tok as usize) {
                assert_eq!(got, f32::MIN, "row {r}: dropped probe {tok}");
            } else {
                assert!((got as f64 - z[tok as usize]).abs() < 1e-5);
            }
        }
    }
    assert!(res.row_scores.is_empty() && res.row_ranks.is_empty());

    // Each row's own tokens: its top-1, the same in the other shard's twin rows (the embedding
    // repeats every 31 ids, so there are ties), a low one and two dropped ids.
    let m = 6usize;
    let row_ids: Vec<u32> = (0..n_rows)
        .flat_map(|r| {
            let top = res.top_ids[r * top_k];
            [top, (top + 93) % v as u32, 2, 97, 95, 1]
        })
        .collect();
    let ranked = pollster::block_on(ops.s_lens_footprint_async(
        &u,
        &u_dot_mean,
        &inv_denom,
        &embed,
        scale_e,
        None,
        &mask_ids,
        top_k,
        &[],
        &row_ids,
    ))
    .unwrap();
    assert_eq!(
        ranked.top_ids, res.top_ids,
        "asking for ids changes nothing"
    );
    assert_eq!(ranked.top_scores, res.top_scores);
    for r in 0..n_rows {
        let z = |t: usize| -> f64 {
            let dot: f64 = (0..d)
                .map(|j| (u_data[r * d + j] as f64) * (e_data[t * d + j] as f64))
                .sum();
            ((scale_e as f64) * dot - u_dot_mean[r] as f64) * inv_denom[r] as f64
        };
        for j in 0..m {
            let id = row_ids[r * m + j] as usize;
            let above = (0..v).filter(|&t| !dropped(t) && z(t) > z(id)).count();
            assert!(
                (ranked.row_scores[r * m + j] as f64 - z(id)).abs() < 1e-5,
                "row {r} id {id}"
            );
            assert_eq!(
                ranked.row_ranks[r * m + j] as usize,
                above,
                "row {r} id {id}"
            );
        }
        assert_eq!(ranked.row_ranks[r * m], 0);
    }

    // Embeddings that go through an RMSNorm: every row is read at the size the norm gives it.
    let eps = 0.05f32;
    let all: Vec<u32> = (0..9).map(|t| t * 17).collect();
    let normed = pollster::block_on(ops.s_lens_footprint_async(
        &u,
        &u_dot_mean,
        &inv_denom,
        &embed,
        scale_e,
        Some(eps),
        &mask_ids,
        top_k,
        &probes,
        &all.repeat(n_rows),
    ))
    .unwrap();
    for r in 0..n_rows {
        let z = |t: usize| -> f64 {
            let row = &e_data[t * d..(t + 1) * d];
            let scaled = row.iter().map(|&e| (e as f64) * scale_e as f64);
            let mean = scaled.clone().map(|e| e * e).sum::<f64>() / d as f64;
            let dot: f64 = scaled
                .zip(&u_data[r * d..])
                .map(|(e, &u)| e * u as f64)
                .sum();
            (dot / (mean + eps as f64).sqrt() - u_dot_mean[r] as f64) * inv_denom[r] as f64
        };
        for k in 0..top_k {
            let id = normed.top_ids[r * top_k + k] as usize;
            assert!(!dropped(id), "row {r} rank {k}: dropped id {id}");
            assert!((normed.top_scores[r * top_k + k] as f64 - z(id)).abs() < 1e-5);
        }
        for (j, &id) in all.iter().enumerate() {
            let score = normed.row_scores[r * all.len() + j] as f64;
            assert!((score - z(id as usize)).abs() < 1e-5, "row {r} id {id}");
        }
    }
}

/// Each row's own tokens through the multi-layer lens read, against a CPU count: two lm_head
/// shards, small integers throughout so every logit is exact and equal ones are ties.
#[test]
fn test_v055_lens_read_row_token_ranks() {
    let ctx = GpuContext::new_blocking().expect("gpu context");
    let ops = Ops::new(ctx.clone());

    let (n_rows, d, v, split) = (5usize, 8usize, 4500usize, 3000usize);
    let w: Vec<f32> = (0..v * d)
        // Ids 1000 apart share a row, so each logit appears in both shards.
        .map(|i| (((i / d % 1000) * 37 + (i % d) * 11) % 19) as f32 - 9.0)
        .collect();
    let c0 = Matrix::from_f32(&ctx, "lm0", split, d, &w[..split * d]).unwrap();
    let c1 = Matrix::from_f32(&ctx, "lm1", v - split, d, &w[split * d..]).unwrap();
    let chunk = |m: &Matrix, row_start: usize| melatonin_core::tensor::MatrixChunk {
        buffer: std::sync::Arc::clone(&m.chunks[0].buffer),
        scales: None,
        row_start,
        rows: m.rows,
        cols: d,
    };
    let lm_head = Matrix {
        rows: v,
        cols: d,
        dtype: melatonin_core::WeightDtype::F32,
        chunks: vec![chunk(&c0, 0), chunk(&c1, split)],
    };
    let rows: Vec<f32> = (0..n_rows * d)
        .map(|i| ((i * 7 + 3) % 5) as f32 - 2.0)
        .collect();
    let logit =
        |r: usize, t: usize| -> f32 { (0..d).map(|j| rows[r * d + j] * w[t * d + j]).sum() };
    let read = |row_ids: &[u32]| {
        let vecs = Tensor::from_f32_slice(&ctx, "rank-rows", vec![n_rows, d], &rows).unwrap();
        let uniforms = ops.new_uniform_arena();
        let encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        pollster::block_on(ops.finish_vocab_lens_read_layers_async(
            encoder,
            uniforms,
            &vecs,
            &lm_head,
            None,
            4,
            &[],
            None,
            row_ids,
        ))
    };
    let plain = read(&[]).unwrap();
    assert!(plain.row_probs.is_empty() && plain.row_ranks.is_empty());
    let m = 4usize;
    let row_ids: Vec<u32> = (0..n_rows)
        .flat_map(|r| {
            let top = plain.top_ids[r * 4];
            // The top-1, a twin of it in the other rows (tied, so also rank 0), and both shards.
            [top, (top + 1000) % v as u32, 7, (split + r) as u32]
        })
        .collect();
    let res = read(&row_ids).unwrap();
    assert_eq!(res.top_ids, plain.top_ids);
    for r in 0..n_rows {
        for j in 0..m {
            let id = row_ids[r * m + j] as usize;
            let at = logit(r, id);
            let above = (0..v).filter(|&t| logit(r, t) > at).count();
            assert_eq!(res.row_ranks[r * m + j] as usize, above, "row {r} id {id}");
            let p = (at - res.logsumexp[r]).exp();
            assert!((res.row_probs[r * m + j] - p).abs() <= 1e-6 * p.max(1.0));
        }
        assert_eq!(&res.row_ranks[r * m..r * m + 2], &[0, 0], "row {r}");
    }
    assert!(read(&vec![v as u32; n_rows]).is_err());
    assert!(read(&[0; 7]).is_err());
}

fn host_exact_top_k(
    logits: &[f32],
    k: usize,
    opts: &melatonin_core::TopKLogitsOptions,
) -> (Vec<u32>, Vec<f32>) {
    let mut adj = logits.to_vec();
    if let Some(p) = &opts.penalties
        && (p.presence != 0.0 || p.frequency != 0.0)
    {
        let mut counts = std::collections::HashMap::<u32, u32>::new();
        for &(id, cnt) in &p.counts {
            if cnt > 0 {
                *counts.entry(id).or_insert(0) += cnt;
            }
        }
        for (id, cnt) in counts {
            adj[id as usize] -= p.frequency * (cnt as f32) + p.presence;
        }
    }
    if !opts.bias.is_empty() {
        let mut biases = std::collections::HashMap::<u32, f32>::new();
        for &(id, val) in &opts.bias {
            *biases.entry(id).or_insert(0.0) += val;
        }
        for (id, val) in biases {
            adj[id as usize] += val;
        }
    }
    let ord = |v: f32| -> u32 {
        let b_raw = v.to_bits();
        if (b_raw & 0x7F80_0000) == 0x7F80_0000 && (b_raw & 0x007F_FFFF) != 0 {
            return 0;
        }
        let b = if (b_raw & 0x7FFF_FFFF) == 0 { 0 } else { b_raw };
        if (b & 0x8000_0000) != 0 {
            !b
        } else {
            b ^ 0x8000_0000
        }
    };
    let mut pairs: Vec<(u32, f32)> = adj
        .into_iter()
        .enumerate()
        .map(|(i, v)| (i as u32, v))
        .collect();
    pairs.sort_unstable_by(|a, b| ord(b.1).cmp(&ord(a.1)).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(k.min(pairs.len()));
    let ids = pairs.iter().map(|&(i, _)| i).collect();
    let vals = pairs.iter().map(|&(_, v)| v).collect();
    (ids, vals)
}

#[test]
fn test_v042_exact_top_k_logits_random_ties_extremes() {
    use melatonin_core::{LogitPenalties, TopKLogitsOptions};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // 1. Realistic Gemma-262k vocab with k=1024, sparse bias + presence/frequency penalties
    let vocab = 262_144usize;
    let mut state: u64 = 0x5eed_cafe_1234_5678;
    let mut next_f32 = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 30.0
    };
    let mut row: Vec<f32> = (0..vocab).map(|_| next_f32()).collect();
    // Inject deliberate ties near the top
    for i in (500..2500).step_by(17) {
        row[i] = 14.25;
    }
    let opts = TopKLogitsOptions {
        bias: vec![
            (10, 20.0),
            (262_143, 25.0),
            (500, -5.0),
            (1000, 12.5),
            (1000, 2.5), // duplicate id summed deterministically
        ],
        penalties: Some(LogitPenalties {
            presence: 0.75,
            frequency: 0.4,
            counts: vec![(10, 3), (262_143, 1), (777, 0), (500, 2)],
        }),
    };
    let t = Tensor::from_f32_slice(&ctx, "logits-262k", vec![vocab], &row).unwrap();
    let got = ops.top_k_logits_blocking(&t, 1024, &opts).unwrap();
    let (exp_ids, exp_vals) = host_exact_top_k(&row, 1024, &opts);
    assert_eq!(got.ids, exp_ids, "262k random+bias+penalties ids mismatch");
    for (i, (&g, &e)) in got.logits.iter().zip(exp_vals.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "262k logit bit mismatch at rank {i}: got={g} exp={e}"
        );
    }

    // 2. Adversarial all-equal 262k row mixing +0.0 and -0.0 -> must break ties by lower id!
    let all_zero: Vec<f32> = (0..vocab)
        .map(|i| if i % 2 == 0 { 0.0f32 } else { -0.0f32 })
        .collect();
    let t_zero = Tensor::from_f32_slice(&ctx, "logits-zero", vec![vocab], &all_zero).unwrap();
    let got_z = ops
        .top_k_logits_blocking(&t_zero, 1024, &TopKLogitsOptions::default())
        .unwrap();
    let expected_z_ids: Vec<u32> = (0..1024u32).collect();
    assert_eq!(got_z.ids, expected_z_ids, "all-zero tie breaking failed");

    // 3. Adversarial massive ties at threshold (forces all 4 radix passes + tie block scan)
    let mut tied = vec![2.75f32; 65_536];
    tied[60_000] = 10.0;
    tied[12_345] = 9.0;
    tied[55_555] = 9.0;
    tied[..500].fill(-1.0); // first 500 elements below threshold -> ties start at id=500!
    let t_tied = Tensor::from_f32_slice(&ctx, "logits-tied", vec![tied.len()], &tied).unwrap();
    let got_tied = ops
        .top_k_logits_blocking(&t_tied, 1024, &TopKLogitsOptions::default())
        .unwrap();
    let (exp_t_ids, exp_t_vals) = host_exact_top_k(&tied, 1024, &TopKLogitsOptions::default());
    assert_eq!(got_tied.ids, exp_t_ids, "massive threshold ties mismatch");
    assert_eq!(got_tied.logits, exp_t_vals);

    // 4. NaN-free extremes: ±inf, ±f32::MAX, ±1e30, ±subnormals, -0.0, +0.0
    let mut extremes = vec![-1.0e20f32; 16_384];
    let special_vals = [
        f32::INFINITY,
        f32::MAX,
        1.0e30,
        f32::from_bits(1), // smallest positive subnormal
        0.0f32,
        -0.0f32,
        f32::from_bits(0x8000_0001), // largest negative subnormal
        -1.0e30,
        f32::MIN,
        f32::NEG_INFINITY,
    ];
    for (idx, &val) in special_vals.iter().enumerate() {
        extremes[100 + idx * 97] = val;
        extremes[15_000 - idx * 113] = val; // duplicate each extreme to test tie-breaking
    }
    let t_ext =
        Tensor::from_f32_slice(&ctx, "logits-ext", vec![extremes.len()], &extremes).unwrap();
    let got_ext = ops
        .top_k_logits_blocking(&t_ext, 1024, &TopKLogitsOptions::default())
        .unwrap();
    let (exp_e_ids, exp_e_vals) = host_exact_top_k(&extremes, 1024, &TopKLogitsOptions::default());
    assert_eq!(got_ext.ids, exp_e_ids, "extremes top-K ids mismatch");
    for (i, (&g, &e)) in got_ext.logits.iter().zip(exp_e_vals.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "extremes logit bit mismatch at rank {i}: got={g} exp={e}"
        );
    }
}

#[test]
fn test_v05_packed_staging_contiguous_reads_and_host_forward() {
    let ctx = GpuContext::new_blocking().expect("gpu context");
    let ops = Ops::new(ctx.clone());

    // 1. Verify HookRunner packs 26 contiguous reads (Last, Range, All) + non-contiguous Indices
    //    into a single StagingArena chunk with zero payload uploads on PreparedHookProgram.
    let (batch, seq_len, dim) = (1usize, 8usize, 64usize);
    let data: Vec<f32> = (0..(batch * seq_len * dim))
        .map(|i| (i as f32) * 0.25 - 10.0)
        .collect();
    let tensor = Tensor::from_f32_slice(&ctx, "m4-site", vec![batch, seq_len, dim], &data).unwrap();

    let mut prog = HookProgram::new();
    for l in 0..26 {
        prog.read_full_tagged(
            format!("blocks.{l}.resid_post"),
            format!("r.{l}"),
            PositionSpec::Last,
            PhaseFilter::Any,
        );
    }
    prog.read_full_tagged(
        "blocks.0.resid_post",
        "range_2_5",
        PositionSpec::Range { start: 2, end: 5 },
        PhaseFilter::Any,
    );
    prog.read_full_tagged(
        "blocks.0.resid_post",
        "indices_1_6",
        PositionSpec::Indices(vec![1, 6]),
        PhaseFilter::Any,
    );
    let prep = melatonin_core::PreparedHookProgram::prepare(&ops, &prog).unwrap();

    let run_ctx = RunContext {
        batch,
        seq_len,
        pos_offset: 0,
        phase: Phase::Prefill,
        step: 0,
    };
    let mut uniforms = ops.new_uniform_arena();
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("m4-packed-reads"),
        });
    let mut runner = HookRunner::with_prepared_staging_hint(&ops, &prep, run_ctx, None, 256 * 1024);
    for l in 0..26 {
        runner
            .visit(
                &format!("blocks.{l}.resid_post"),
                &tensor,
                &mut encoder,
                &mut uniforms,
            )
            .unwrap();
    }
    // Also stage a simulated logits tensor in the exact same StagingArena
    let fake_logits_data: Vec<f32> = (0..128).map(|i| (i as f32) * -0.5).collect();
    let fake_logits =
        Tensor::from_f32_slice(&ctx, "m4-logits", vec![1, 1, 128], &fake_logits_data).unwrap();
    let logits_slice = runner.stage_tensor_copy(&fake_logits, &mut encoder);

    assert_eq!(
        runner.staging.num_chunks(),
        1,
        "26 last-position reads + range + indices + logits should pack into 1 staging chunk"
    );
    // Only the non-contiguous Indices([1, 6]) read should upload a position buffer (1 upload);
    // all 26 Last reads and Range(2..5) take the zero-upload contiguous copy fast path.
    assert_eq!(
        runner.payload_uploads, 1,
        "contiguous Last and Range reads must not upload position buffers"
    );

    uniforms.upload();
    ctx.queue.submit([encoder.finish()]);
    let (logits_out, reads, _) =
        pollster::block_on(runner.finish_reads_with_logits_async(Some(logits_slice))).unwrap();
    assert_eq!(logits_out, fake_logits_data);

    let last_expected = &data[(seq_len - 1) * dim..seq_len * dim];
    for l in 0..26 {
        let r = &reads[&format!("r.{l}")];
        assert_eq!(r.shape, vec![1, 1, dim]);
        assert_eq!(r.data.as_slice(), last_expected);
    }
    let r_range = &reads["range_2_5"];
    assert_eq!(r_range.shape, vec![1, 3, dim]);
    assert_eq!(r_range.data.as_slice(), &data[2 * dim..5 * dim]);

    let r_idx = &reads["indices_1_6"];
    assert_eq!(r_idx.shape, vec![1, 2, dim]);
    assert_eq!(&r_idx.data[0..dim], &data[dim..2 * dim]);
    assert_eq!(&r_idx.data[dim..2 * dim], &data[6 * dim..7 * dim]);
}

#[test]
fn test_v05_multi_layer_lens_read_and_fused_aggregate() {
    let ctx = GpuContext::new_blocking().expect("gpu context");
    let ops = Ops::new(ctx.clone());

    // Multi-chunk lm_head (split explicitly into 2 chunks) to exercise sharded vocab + softcap
    let (n_layers, d, v) = (6usize, 64usize, 5120usize);
    let mut seed: u64 = 0x1337_beef_4242_9999;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0
    };

    let mut w_data = vec![0.0f32; v * d];
    for x in &mut w_data {
        *x = next_f32() * 0.25;
    }
    let chunk0_rows = 3072usize;
    let chunk1_rows = v - chunk0_rows;
    let buf0 = std::sync::Arc::new(melatonin_core::device::OwnedBuffer::new(
        ctx.create_storage_buffer_init(
            "lm-chunk0",
            bytemuck::cast_slice(&w_data[..chunk0_rows * d]),
        ),
    ));
    let buf1 = std::sync::Arc::new(melatonin_core::device::OwnedBuffer::new(
        ctx.create_storage_buffer_init(
            "lm-chunk1",
            bytemuck::cast_slice(&w_data[chunk0_rows * d..]),
        ),
    ));
    let lm_head = Matrix {
        rows: v,
        cols: d,
        dtype: melatonin_core::WeightDtype::F32,
        chunks: vec![
            melatonin_core::tensor::MatrixChunk {
                buffer: buf0,
                scales: None,
                row_start: 0,
                rows: chunk0_rows,
                cols: d,
            },
            melatonin_core::tensor::MatrixChunk {
                buffer: buf1,
                scales: None,
                row_start: chunk0_rows,
                rows: chunk1_rows,
                cols: d,
            },
        ],
    };

    let vecs: Vec<f32> = (0..(n_layers * d)).map(|_| next_f32()).collect();
    // Mix custom J_l matrices and an identity (None) slot
    let mut j_raws: Vec<Option<Vec<f32>>> = Vec::with_capacity(n_layers);
    let mut j_mats: Vec<Option<Matrix>> = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        if l == 2 {
            j_raws.push(None);
            j_mats.push(None);
        } else {
            let m: Vec<f32> = (0..(d * d)).map(|_| next_f32() * 0.2).collect();
            let mat = Matrix::from_f32(&ctx, &format!("j-{l}"), d, d, &m).unwrap();
            j_raws.push(Some(m));
            j_mats.push(Some(mat));
        }
    }

    let softcap = Some(30.0f32);
    let probes = vec![0u32, 17, 3071, 3072, 4999, 5119];
    let top_k = 16usize;
    let agg_w = 24usize;

    // Run single-submission multi-layer lens read + fused aggregate
    let vec_t = Tensor::from_f32_slice(&ctx, "ll-vecs", vec![n_layers, d], &vecs).unwrap();
    let mat_refs: Vec<Option<&Matrix>> = j_mats.iter().map(|m| m.as_ref()).collect();
    let mut uniforms = ops.new_uniform_arena();
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test-ll"),
        });
    let mapped = ops
        .lens_project_layers(&mut encoder, &mut uniforms, &vec_t, &mat_refs)
        .unwrap();
    let res = pollster::block_on(ops.finish_vocab_lens_read_layers_async(
        encoder,
        uniforms,
        &mapped,
        &lm_head,
        softcap,
        top_k,
        &probes,
        Some(agg_w),
        &[],
    ))
    .unwrap();

    // Host f64 reference over full [n_layers, V]
    let mut host_probs = vec![vec![0.0f64; v]; n_layers];
    let mut host_lse = vec![0.0f64; n_layers];
    for l in 0..n_layers {
        let h = &vecs[l * d..(l + 1) * d];
        let mut x = vec![0.0f64; d];
        if let Some(ref j) = j_raws[l] {
            for r in 0..d {
                let mut s = 0.0f64;
                for c in 0..d {
                    s += (h[c] as f64) * (j[r * d + c] as f64);
                }
                x[r] = s;
            }
        } else {
            for c in 0..d {
                x[c] = h[c] as f64;
            }
        }
        let mut logits = vec![0.0f64; v];
        let mut max_z = f64::NEG_INFINITY;
        for tok in 0..v {
            let mut dot = 0.0f64;
            for c in 0..d {
                dot += x[c] * (w_data[tok * d + c] as f64);
            }
            let z = if let Some(cap) = softcap {
                (cap as f64) * (dot / (cap as f64)).tanh()
            } else {
                dot
            };
            logits[tok] = z;
            if z > max_z {
                max_z = z;
            }
        }
        let sum_e: f64 = logits.iter().map(|&z| (z - max_z).exp()).sum();
        let lse = max_z + sum_e.ln();
        host_lse[l] = lse;
        for tok in 0..v {
            host_probs[l][tok] = (logits[tok] - lse).exp();
        }

        // Check per-layer lse, top-k, and probes
        assert!(
            (res.logsumexp[l] as f64 - lse).abs() < 1e-4,
            "layer {l} lse diff: got {} ref {lse}",
            res.logsumexp[l]
        );
        let mut order: Vec<usize> = (0..v).collect();
        order.sort_by(|&a, &b| {
            host_probs[l][b]
                .total_cmp(&host_probs[l][a])
                .then_with(|| a.cmp(&b))
        });
        for r in 0..top_k {
            assert_eq!(res.top_ids[l * top_k + r] as usize, order[r]);
            assert!(
                (res.top_probs[l * top_k + r] as f64 - host_probs[l][order[r]]).abs() < 1e-6,
                "layer {l} rank {r} prob mismatch"
            );
        }
        for (pi, &pid) in probes.iter().enumerate() {
            assert!(
                (res.probe_probs[l * probes.len() + pi] as f64 - host_probs[l][pid as usize]).abs()
                    < 1e-6,
                "layer {l} probe {pid} mismatch"
            );
        }
    }

    // Check fused full-vocabulary aggregate against host f64 mean_l p_l(v)
    let agg = res.aggregate.expect("aggregate must be present");
    assert_eq!(agg.top_w, agg_w);
    assert_eq!(agg.n_layers, n_layers);
    let mut host_str: Vec<(f64, usize)> = (0..v)
        .map(|tok| {
            let s: f64 = (0..n_layers).map(|l| host_probs[l][tok]).sum::<f64>() / (n_layers as f64);
            (s, tok)
        })
        .collect();
    host_str.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for r in 0..agg_w {
        let (ref_s, ref_id) = host_str[r];
        assert_eq!(
            agg.ids[r] as usize, ref_id,
            "aggregate rank {r} id mismatch"
        );
        assert!(
            (agg.strengths[r] as f64 - ref_s).abs() < 1e-6,
            "aggregate rank {r} strength mismatch: got {} ref {ref_s}",
            agg.strengths[r]
        );
        for l in 0..n_layers {
            assert!(
                (agg.per_layer_probs[r * n_layers + l] as f64 - host_probs[l][ref_id]).abs() < 1e-6,
                "aggregate rank {r} layer {l} prob mismatch"
            );
        }
    }

    // Also verify a token outside every layer's top-1 still wins the full-vocab aggregate!
    // Construct 4 layers where token 100 is rank #2 (p ~ 0.35) in every layer, while each layer
    // has a different rank #1 token (tokens 1, 2, 3, 4 with p ~ 0.45 in 1 layer and ~0 elsewhere).
    // Then mean_l p_l(100) ~ 0.35 beats mean_l p_l(1..4) ~ 0.1125 even though top_k = 1 never saw 100!
    let (fl_l, fl_d, fl_v) = (4usize, 8usize, 256usize);
    let mut fl_w = vec![0.0f32; fl_v * fl_d];
    for l in 0..fl_l {
        // Token (l + 1) aligns with basis vector l (weight 10.0)
        fl_w[(l + 1) * fl_d + l] = 10.0;
    }
    // Token 100 aligns with basis vector 4 (weight 9.5 -> rank #2 in every layer)
    fl_w[100 * fl_d + 4] = 9.5;
    let fl_lm = Matrix::from_f32(&ctx, "fl-lm", fl_v, fl_d, &fl_w).unwrap();
    let mut fl_vecs = vec![0.0f32; fl_l * fl_d];
    for l in 0..fl_l {
        fl_vecs[l * fl_d + l] = 1.0;
        fl_vecs[l * fl_d + 4] = 1.0;
    }
    let fl_vt = Tensor::from_f32_slice(&ctx, "fl-vecs", vec![fl_l, fl_d], &fl_vecs).unwrap();
    let fl_u = ops.new_uniform_arena();
    let fl_enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fl-agg"),
        });
    let fl_res = pollster::block_on(ops.finish_vocab_lens_read_layers_async(
        fl_enc,
        fl_u,
        &fl_vt,
        &fl_lm,
        None,
        1, // per-layer top_k = 1 NEVER sees token 100!
        &[],
        Some(5),
        &[],
    ))
    .unwrap();
    for (l, &top_id) in fl_res.top_ids.iter().enumerate().take(fl_l) {
        assert_eq!(top_id, (l + 1) as u32);
    }
    let fl_agg = fl_res.aggregate.expect("fl aggregate");
    assert_eq!(
        fl_agg.ids[0], 100,
        "token 100 must win full-vocab aggregate even when absent from every layer's top-1"
    );
    assert!(fl_agg.strengths[0] > fl_agg.strengths[1]);
}

#[test]
fn test_v05_encoder_only_sae_and_max_act() {
    let ctx = GpuContext::new_blocking().expect("gpu context");
    let ops = Ops::new(ctx.clone());

    let (d, f, n_rows) = (32usize, 128usize, 4usize);
    let mut seed: u64 = 0x5ae0_1234_9999_abcd;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 2.0
    };
    let w_enc: Vec<f32> = (0..(f * d)).map(|_| next_f32() * 0.3).collect();
    let b_enc: Vec<f32> = (0..f).map(|_| next_f32() * 0.1).collect();
    let w_dec: Vec<f32> = (0..(d * f)).map(|_| next_f32() * 0.3).collect();
    let b_dec: Vec<f32> = (0..d).map(|_| next_f32() * 0.1).collect();
    let thresh: Vec<f32> = (0..f).map(|_| next_f32().abs() * 0.2).collect();
    let max_act: Vec<f32> = (0..f).map(|i| 1.5 + (i as f32) * 0.05).collect();
    let x: Vec<f32> = (0..(n_rows * d)).map(|_| next_f32()).collect();
    let x_t = Tensor::from_f32_slice(&ctx, "sae-x", vec![n_rows, d], &x).unwrap();

    let full_sae = melatonin_core::SaeWeights::from_f32(
        &ctx,
        d,
        f,
        &w_enc,
        &b_enc,
        Some(&w_dec),
        Some(&b_dec),
        Some(&thresh),
        None,
        true,
    )
    .unwrap();
    let enc_only = melatonin_core::SaeWeights::from_f32(
        &ctx,
        d,
        f,
        &w_enc,
        &b_enc,
        None,
        Some(&b_dec),
        Some(&thresh),
        None,
        true,
    )
    .unwrap();
    let enc_norm = melatonin_core::SaeWeights::from_f32(
        &ctx,
        d,
        f,
        &w_enc,
        &b_enc,
        None,
        Some(&b_dec),
        Some(&thresh),
        Some(&max_act),
        true,
    )
    .unwrap();

    assert!(full_sae.has_decoder());
    assert!(!enc_only.has_decoder());
    assert!(
        enc_only.byte_size() < full_sae.byte_size() * 6 / 10,
        "encoder-only SAE should drop w_dec (~half VRAM): enc_only={} full={}",
        enc_only.byte_size(),
        full_sae.byte_size()
    );

    // Encode + encode_topk must match full SAE bit-for-bit
    let mut u = ops.new_uniform_arena();
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sae-enc-cmp"),
        });
    let a_full = ops.sae_encode(&mut enc, &mut u, &x_t, &full_sae).unwrap();
    let a_only = ops.sae_encode(&mut enc, &mut u, &x_t, &enc_only).unwrap();
    let a_norm = ops.sae_encode(&mut enc, &mut u, &x_t, &enc_norm).unwrap();
    // Calling sae_decode on encoder-only SAE must fail cleanly with Unsupported
    let dec_err = ops.sae_decode(&mut enc, &mut u, &a_only, &enc_only);
    assert!(matches!(
        dec_err,
        Err(melatonin_core::MelatoninError::Unsupported(_))
    ));
    u.upload();
    ctx.queue.submit([enc.finish()]);

    let v_full = a_full.to_vec_f32_blocking(&ctx).unwrap();
    let v_only = a_only.to_vec_f32_blocking(&ctx).unwrap();
    let v_norm = a_norm.to_vec_f32_blocking(&ctx).unwrap();
    assert_eq!(
        v_full, v_only,
        "encoder-only SAE must match full SAE encode"
    );
    for r in 0..n_rows {
        for j in 0..f {
            let expected = v_only[r * f + j] / max_act[j];
            assert!(
                (v_norm[r * f + j] - expected).abs() < 1e-6,
                "max_act division mismatch at ({r}, {j})"
            );
        }
    }

    let tk_full = pollster::block_on(ops.sae_encode_topk_async(&x_t, &full_sae, 16)).unwrap();
    let tk_only = pollster::block_on(ops.sae_encode_topk_async(&x_t, &enc_only, 16)).unwrap();
    assert_eq!(tk_full.ids, tk_only.ids);
    assert_eq!(tk_full.acts, tk_only.acts);
}

/// Host `f64` dots of `vectors [m, rows]` with gathered columns `cols [n, rows]` → `[m, n]`.
fn host_col_dots(vectors: &[f32], cols: &[f32], rows: usize) -> Vec<f64> {
    let (m, n) = (vectors.len() / rows, cols.len() / rows);
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        for j in 0..n {
            out[r * n + j] = (0..rows)
                .map(|k| vectors[r * rows + k] as f64 * cols[j * rows + k] as f64)
                .sum();
        }
    }
    out
}

/// A read row in `form`, on the host.
fn host_read_row(row: &[f32], form: ReadRowForm<'_>) -> Vec<f32> {
    let mut out: Vec<f64> = row
        .iter()
        .enumerate()
        .map(|(i, &w)| w as f64 * form.gain.map_or(1.0, |g| g[i] as f64))
        .collect();
    if form.centred {
        let mean = out.iter().sum::<f64>() / out.len() as f64;
        out.iter_mut().for_each(|w| *w -= mean);
    }
    if form.unit {
        let norm = out.iter().map(|w| w * w).sum::<f64>().sqrt().max(1e-12);
        out.iter_mut().for_each(|w| *w /= norm);
    }
    out.into_iter().map(|w| w as f32).collect()
}

/// `got` against `want` within f32 accumulation error: `tol · Σ_k |v_k w_k|` scaled by the
/// largest magnitude, so the bound does not depend on cancellation in one dot.
fn assert_dots_close(label: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let scale = want.iter().fold(1.0f64, |a, &b| a.max(b.abs()));
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            ((g as f64) - w).abs() <= tol * scale,
            "{label}: dot {i} = {g}, host {w}"
        );
    }
}

#[test]
fn test_v052_matrix_col_dots_match_gathered_columns() {
    use melatonin_core::tensor::MatrixChunk;
    use melatonin_core::{WeightDtype, dequantize_q4_f32_cpu};
    use std::sync::Arc;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let ops = Ops::new(ctx.clone());

    // q4f32_1 weight [77, 96] (3 groups of 32), single and split at row 32, beside its exact f32
    // dequantization (single and split at row 50) and a packed f16 copy.
    let (n, k) = (77usize, 96usize);
    let (k_words, k_groups) = (k / 8, k / 32);
    let q_words: Vec<u32> = (0..n * k_words)
        .map(|i| {
            (0..8).fold(0u32, |w, nib| {
                w | ((((i * 13 + nib * 7 + 3) % 16) as u32) << (nib * 4))
            })
        })
        .collect();
    let q_scales: Vec<f32> = (0..n * k_groups)
        .map(|i| 0.01 + ((i * 19 + 5) % 23) as f32 * 0.005)
        .collect();
    let w_f32 = dequantize_q4_f32_cpu(n, k, &q_words, &q_scales).unwrap();
    let shard = |m: &Matrix, row_start: usize| MatrixChunk {
        buffer: Arc::clone(&m.chunks[0].buffer),
        scales: m.chunks[0].scales.clone(),
        row_start,
        rows: m.rows,
        cols: m.cols,
    };
    let split = |dtype, a: Matrix, b: Matrix| Matrix {
        rows: a.rows + b.rows,
        cols: a.cols,
        dtype,
        chunks: vec![shard(&a, 0), shard(&b, a.rows)],
    };
    let q4 = Matrix::from_q4_f32(&ctx, "cd-q4", n, k, &q_words, &q_scales).unwrap();
    let q4_split = split(
        WeightDtype::Q4F32,
        Matrix::from_q4_f32(
            &ctx,
            "cd-q4a",
            32,
            k,
            &q_words[..32 * k_words],
            &q_scales[..32 * k_groups],
        )
        .unwrap(),
        Matrix::from_q4_f32(
            &ctx,
            "cd-q4b",
            n - 32,
            k,
            &q_words[32 * k_words..],
            &q_scales[32 * k_groups..],
        )
        .unwrap(),
    );
    let f32_split = split(
        WeightDtype::F32,
        Matrix::from_f32(&ctx, "cd-f32a", 50, k, &w_f32[..50 * k]).unwrap(),
        Matrix::from_f32(&ctx, "cd-f32b", n - 50, k, &w_f32[50 * k..]).unwrap(),
    );
    let f16 = Matrix::from_f32_as_f16(&ctx, "cd-f16", n, k, &w_f32).unwrap();
    // Odd width (19) for the packed f16 pairs.
    let w_odd: Vec<f32> = (0..n * 19)
        .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.0613)
        .collect();
    let f16_odd = Matrix::from_f32_as_f16(&ctx, "cd-f16-odd", n, 19, &w_odd).unwrap();

    let vectors: Vec<f32> = (0..3 * n)
        .map(|i| ((i * 17 + 5) % 31) as f32 * 0.07 - 1.0)
        .collect();
    let sparse = [95u32, 0, 7, 8, 31, 32, 63, 95, 40];
    let every: Vec<u32> = (0..k as u32).collect();
    for (label, matrix) in [
        ("q4", &q4),
        ("q4 split", &q4_split),
        ("f32 split", &f32_split),
        ("f16", &f16),
    ] {
        for ids in [&sparse[..], &every[..]] {
            for m in [1usize, 3] {
                let v = &vectors[..m * n];
                let cols = pollster::block_on(ops.gather_matrix_cols_async(matrix, ids)).unwrap();
                let got = pollster::block_on(ops.matrix_col_dots_async(matrix, v, ids)).unwrap();
                let want = host_col_dots(v, &cols, n);
                assert_dots_close(&format!("{label} m={m} n={}", ids.len()), &got, &want, 1e-6);
            }
        }
    }
    let odd_ids = [18u32, 0, 1, 17];
    let cols = pollster::block_on(ops.gather_matrix_cols_async(&f16_odd, &odd_ids)).unwrap();
    let got = pollster::block_on(ops.matrix_col_dots_async(&f16_odd, &vectors, &odd_ids)).unwrap();
    assert_dots_close("f16 odd", &got, &host_col_dots(&vectors, &cols, n), 1e-6);

    // Rows of the same weights, as they stand and as a norm's input reads them.
    let gain: Vec<f32> = (0..k).map(|i| 0.4 + (i % 7) as f32 * 0.21).collect();
    let across: Vec<f32> = (0..3 * k)
        .map(|i| ((i * 17 + 5) % 31) as f32 * 0.07 - 1.0)
        .collect();
    let row_ids: Vec<u32> = [76u32, 0, 31, 32, 49, 50, 76]
        .into_iter()
        .chain(0..n as u32)
        .collect();
    let plain = ReadRowForm::default();
    let read = ReadRowForm {
        gain: Some(&gain),
        centred: false,
        unit: true,
    };
    let forms = [
        ("plain", plain),
        ("unit", read),
        (
            "centred",
            ReadRowForm {
                centred: true,
                ..read
            },
        ),
    ];
    for (label, matrix) in [
        ("q4", &q4),
        ("q4 split", &q4_split),
        ("f32 split", &f32_split),
        ("f16", &f16),
    ] {
        let rows = pollster::block_on(ops.gather_matrix_rows_async(matrix, &row_ids)).unwrap();
        for (what, form) in forms {
            let taken: Vec<f32> = rows
                .chunks(k)
                .flat_map(|row| host_read_row(row, form))
                .collect();
            let want = host_col_dots(&across, &taken, k);
            let got = pollster::block_on(ops.matrix_row_dots_async(
                &[matrix, &q4],
                &across,
                &row_ids,
                form,
            ))
            .unwrap();
            assert_eq!(got.len(), 2 * want.len());
            assert_dots_close(
                &format!("{label} rows {what}"),
                &got[..want.len()],
                &want,
                2e-6,
            );
        }
    }
    let rows = pollster::block_on(ops.gather_matrix_rows_async(&f16_odd, &[76, 0])).unwrap();
    let got =
        pollster::block_on(ops.matrix_row_dots_async(&[&f16_odd], &vectors[..38], &[76, 0], plain))
            .unwrap();
    assert_dots_close(
        "f16 odd rows",
        &got,
        &host_col_dots(&vectors[..38], &rows, 19),
        1e-6,
    );
    assert!(pollster::block_on(ops.matrix_row_dots_async(&[&q4], &across, &[77], plain)).is_err());
    let short = ReadRowForm {
        gain: Some(&gain[1..]),
        ..plain
    };
    assert!(pollster::block_on(ops.matrix_row_dots_async(&[&q4], &across, &[0], short)).is_err());

    // Empty requests and refusals.
    assert!(
        pollster::block_on(ops.matrix_col_dots_async(&q4, &vectors[..n], &[]))
            .unwrap()
            .is_empty()
    );
    assert!(pollster::block_on(ops.matrix_col_dots_async(&q4, &vectors[..n], &[96])).is_err());
    assert!(pollster::block_on(ops.matrix_col_dots_async(&q4, &vectors[..n - 1], &[0])).is_err());
}

/// A one-layer qwen3_moe (a `Decoder` with softmax attention, 2 heads of 16, and a sparse MLP of
/// `num_experts` experts of width `moe_i`) over deterministic weights.
fn build_tiny_qwen3_moe_source(
    vocab: usize,
    d: usize,
    num_experts: usize,
    moe_i: usize,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::{PreloadedWeightSource, WeightDtype};
    let cfg = format!(
        r#"{{
            "model_type": "qwen3_moe", "vocab_size": {vocab}, "hidden_size": {d},
            "intermediate_size": {moe_i}, "moe_intermediate_size": {moe_i},
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 16, "num_experts": {num_experts}, "num_experts_per_tok": 2,
            "decoder_sparse_step": 1, "norm_topk_prob": true, "tie_word_embeddings": true,
            "max_position_embeddings": 128
        }}"#
    );
    let mut src = PreloadedWeightSource::new(cfg, WeightDtype::F32);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(31) + seed) % 23) as f32 - 11.0) * 0.02)
            .collect()
    };
    let lp = "model.layers.0";
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    for norm in ["input_layernorm", "post_attention_layernorm"] {
        src.insert_f32(format!("{lp}.{norm}.weight"), vec![d], vec![1.0; d]);
    }
    for (name, rows, cols, seed) in [
        ("q_proj", 32, d, 3),
        ("k_proj", 32, d, 5),
        ("v_proj", 32, d, 7),
        ("o_proj", d, 32, 11),
    ] {
        src.insert_f32(
            format!("{lp}.self_attn.{name}.weight"),
            vec![rows, cols],
            fill(rows * cols, seed),
        );
    }
    for norm in ["q_norm", "k_norm"] {
        src.insert_f32(
            format!("{lp}.self_attn.{norm}.weight"),
            vec![16],
            vec![1.0; 16],
        );
    }
    src.insert_f32(
        format!("{lp}.mlp.gate.weight"),
        vec![num_experts, d],
        fill(num_experts * d, 13),
    );
    src.insert_f32(
        format!("{lp}.mlp.experts.gate_up_proj"),
        vec![num_experts, 2 * moe_i, d],
        fill(num_experts * 2 * moe_i * d, 17),
    );
    src.insert_f32(
        format!("{lp}.mlp.experts.down_proj"),
        vec![num_experts, d, moe_i],
        fill(num_experts * d * moe_i, 29),
    );
    src
}

#[test]
fn test_v052_neuron_write_dots_match_neuron_weights() {
    use melatonin_core::LoadedModel;

    let ctx = GpuContext::new_blocking().expect("GPU context");

    // Dense gated MLP (qwen3, d = 32, 64 neurons).
    let d = 32usize;
    let model = LoadedModel::load(ctx.clone(), &build_tiny_qwen3_source(64, d, 64, 2)).unwrap();
    let vectors: Vec<f32> = (0..2 * d)
        .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let ids = [63u32, 0, 1, 31, 32, 5, 5];
    for layer in 0..2 {
        let down = model.neuron_weights_blocking(layer, &ids).unwrap().down;
        let got = model
            .neuron_write_dots_blocking(layer, &vectors, &ids)
            .unwrap();
        assert_dots_close(
            &format!("qwen3 layer {layer}"),
            &got,
            &host_col_dots(&vectors, &down, d),
            1e-6,
        );
    }
    assert!(
        model
            .neuron_write_dots_blocking(0, &vectors, &[64])
            .is_err()
    );
    assert!(model.neuron_write_dots_blocking(2, &vectors, &[0]).is_err());

    // Their read rows: gate, then up.
    let plain = ReadRowForm::default();
    let weights = model.neuron_weights_blocking(1, &ids).unwrap();
    let got = model
        .neuron_read_dots_blocking(1, &vectors, &ids, plain)
        .unwrap();
    let mut want = host_col_dots(&vectors, &weights.gate.unwrap(), d);
    want.extend(host_col_dots(&vectors, &weights.up, d));
    assert_dots_close("qwen3 read rows", &got, &want, 1e-6);
    assert!(
        model
            .neuron_read_dots_blocking(2, &vectors, &ids, plain)
            .is_err()
    );

    // Routed MoE neurons `e·I + i` (qwen3_moe, 4 experts of width 32): columns of the stacked
    // `[E, D, I]` down projection.
    let (num_experts, moe_i) = (4usize, 32usize);
    let src = build_tiny_qwen3_moe_source(64, d, num_experts, moe_i);
    let moe = LoadedModel::load(ctx.clone(), &src).expect("load MoE");
    let moe_ids = [0u32, 31, 32, 2 * 32 + 7, 3 * 32 + 31, 31];
    let down = moe.neuron_weights_blocking(0, &moe_ids).unwrap().down;
    let got = moe
        .neuron_write_dots_blocking(0, &vectors, &moe_ids)
        .unwrap();
    assert_dots_close(
        "qwen3_moe routed",
        &got,
        &host_col_dots(&vectors, &down, d),
        1e-6,
    );
    assert!(
        moe.neuron_write_dots_blocking(0, &vectors, &[(num_experts * moe_i) as u32])
            .is_err()
    );
}

#[test]
fn test_v053_head_write_dots_match_head_weights() {
    use melatonin_core::LoadedModel;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let d = 32usize;
    let vectors: Vec<f32> = (0..3 * d)
        .map(|i| ((i * 5 + 1) % 17) as f32 * 0.1 - 0.8)
        .collect();

    // Qwen3 (2 heads of 16) and the qwen3_moe `Decoder` (2 heads of 16): each head's columns of
    // o_proj, against the gathered `o` rows, in any order and with repeats.
    let qwen3 = LoadedModel::load(ctx.clone(), &build_tiny_qwen3_source(64, d, 64, 2)).unwrap();
    let moe = LoadedModel::load(ctx.clone(), &build_tiny_qwen3_moe_source(64, d, 4, 32)).unwrap();
    for (label, model, layers) in [("qwen3", &qwen3, 2usize), ("qwen3_moe", &moe, 1)] {
        for layer in 0..layers {
            for heads in [&[0u32, 1][..], &[1], &[1, 0, 1]] {
                let o = model.head_weights_blocking(layer, heads).unwrap().o;
                let got = model
                    .head_write_dots_blocking(layer, &vectors, heads)
                    .unwrap();
                assert_eq!(got.len(), 3 * heads.len() * 16);
                assert_dots_close(
                    &format!("{label} layer {layer} heads {heads:?}"),
                    &got,
                    &host_col_dots(&vectors, &o, d),
                    1e-6,
                );
            }
        }
        assert!(model.head_write_dots_blocking(0, &vectors, &[2]).is_err());
        assert!(
            model
                .head_write_dots_blocking(layers, &vectors, &[0])
                .is_err()
        );
    }
}

/// Host `[c, m, d]` rows through `planes[b]` (`None`: identity): `x @ M`, or `x @ Mᵀ`.
fn host_lens_transport(
    vectors: &[f32],
    d: usize,
    planes: &[Option<&[f32]>],
    transpose: bool,
) -> Vec<f64> {
    let m = vectors.len() / (planes.len() * d);
    let mut out = vec![0.0f64; vectors.len()];
    for (b, plane) in planes.iter().enumerate() {
        for r in 0..m {
            let x = &vectors[(b * m + r) * d..(b * m + r + 1) * d];
            for j in 0..d {
                out[(b * m + r) * d + j] = match plane {
                    None => x[j] as f64,
                    Some(p) => (0..d)
                        .map(|i| {
                            let w = if transpose {
                                p[j * d + i]
                            } else {
                                p[i * d + j]
                            };
                            x[i] as f64 * w as f64
                        })
                        .sum(),
                };
            }
        }
    }
    out
}

#[test]
fn test_v053_lens_transport_both_orientations_blocks_and_passes() {
    use melatonin_core::LoadedModel;
    use melatonin_core::tensor::Matrix;

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let d = 32usize;
    let model = LoadedModel::load(ctx.clone(), &build_tiny_qwen3_source(64, d, 64, 2)).unwrap();
    let stacked: Vec<f32> = (0..2 * d * d)
        .map(|i| ((i * 29 + 7) % 31) as f32 * 0.03 - 0.45)
        .collect();
    let lens = model.create_lens_matrix(&stacked).unwrap();
    let (p0, p1) = (&stacked[..d * d], &stacked[d * d..]);
    let (m0, m1) = (lens.layer(0).unwrap(), lens.layer(1).unwrap());

    // Four blocks (planes 0, identity, 1, 0) of 1, 3 and 8 rows: GEMV, GEMV and tiled `x @ Mᵀ`.
    for m in [1usize, 3, 8] {
        let vectors: Vec<f32> = (0..4 * m * d)
            .map(|i| ((i * 13 + m) % 19) as f32 * 0.1 - 0.9)
            .collect();
        let blocks = [Some(m0), None, Some(m1), Some(m0)];
        let planes = [Some(p0), None, Some(p1), Some(p0)];
        for transpose in [false, true] {
            let want = host_lens_transport(&vectors, d, &planes, transpose);
            let got = model
                .lens_transport_blocking(&vectors, &blocks, transpose)
                .unwrap();
            let label = format!("m={m} transpose={transpose}");
            assert_dots_close(&label, &got, &want, 1e-6);
            // Passes that cut blocks give the same rows.
            for pass_rows in [1usize, 2, 5] {
                let split =
                    pollster::block_on(model.ops().lens_transport_in_passes_async(
                        &vectors, d, &blocks, transpose, pass_rows,
                    ))
                    .unwrap();
                assert_dots_close(&format!("{label} pass {pass_rows}"), &split, &want, 1e-6);
            }
        }
    }

    // A plane outlives a dropped holder while a clone still holds it.
    let held = lens.clone();
    drop(lens);
    let x: Vec<f32> = (0..d).map(|i| i as f32 * 0.05).collect();
    let got = model
        .lens_transport_blocking(&x, &[Some(held.layer(1).unwrap())], true)
        .unwrap();
    assert_dots_close(
        "clone after drop",
        &got,
        &host_lens_transport(&x, d, &[Some(p1)], true),
        1e-6,
    );

    // Refusals: a ragged input, a non-square matrix, no blocks.
    assert!(
        model
            .lens_transport_blocking(&x[..d - 1], &[Some(held.layer(0).unwrap())], false)
            .is_err()
    );
    let wide = Matrix::from_f32(&ctx, "wide", d, 2 * d, &vec![0.5; 2 * d * d]).unwrap();
    assert!(
        model
            .lens_transport_blocking(&x, &[Some(&wide)], false)
            .is_err()
    );
    assert!(model.lens_transport_blocking(&x, &[], false).is_err());
    assert!(
        model
            .lens_transport_blocking(&[], &[Some(held.layer(0).unwrap())], true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn test_v055_attn_pattern_query_position_slice() {
    use melatonin_core::{HookProgram, LoadedModel, PhaseFilter, PositionSpec};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let model = LoadedModel::load(ctx, &build_tiny_qwen3_source(64, 32, 64, 2)).unwrap();
    let tokens = [3u32, 11, 27, 45, 9, 52];

    // Full [1, H, T, T] read
    let mut hp_all = HookProgram::new();
    hp_all.read_full("blocks.0.attn.pattern");
    hp_all.read_full("blocks.1.attn.pattern");
    let out_all = model.forward_blocking(&tokens, 1, None, &hp_all).unwrap();
    let full0 = &out_all.reads["blocks.0.attn.pattern"];
    assert_eq!(full0.shape, vec![1, 2, 6, 6]);

    // Single query position [1, H, 1, T] slice via Absolute([4]) and Last
    let mut hp_slice = HookProgram::new();
    hp_slice.read_full_tagged(
        "blocks.0.attn.pattern",
        "p4",
        PositionSpec::Absolute(vec![4]),
        PhaseFilter::Any,
    );
    hp_slice.read_full_tagged(
        "blocks.1.attn.pattern",
        "last",
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    let out_slice = model.forward_blocking(&tokens, 1, None, &hp_slice).unwrap();
    let p4 = &out_slice.reads["p4"];
    assert_eq!(p4.shape, vec![1, 2, 1, 6]);
    for h in 0..2 {
        for k in 0..6 {
            let want = full0.data[h * 36 + 4 * 6 + k];
            let got = p4.data[h * 6 + k];
            assert!(
                (got - want).abs() < 1e-6,
                "h={h} k={k} got={got} want={want}"
            );
        }
    }
    let full1 = &out_all.reads["blocks.1.attn.pattern"];
    let last = &out_slice.reads["last"];
    assert_eq!(last.shape, vec![1, 2, 1, 6]);
    for h in 0..2 {
        for k in 0..6 {
            let want = full1.data[h * 36 + 5 * 6 + k];
            let got = last.data[h * 6 + k];
            assert!(
                (got - want).abs() < 1e-6,
                "l1 h={h} k={k} got={got} want={want}"
            );
        }
    }

    // Ungated Qwen3 properly rejects ov_write_dots_async (channels within a head are rotationally invariant)
    let vecs: Vec<f32> = (0..2 * 32).map(|i| (i as f32 * 0.07).sin()).collect();
    let unit_ids: Vec<u32> = (0..32).collect();
    let ov_err = pollster::block_on(model.ov_write_dots_async(0, &vecs, &unit_ids));
    assert!(
        matches!(ov_err, Err(melatonin_core::MelatoninError::Unsupported(_))),
        "expected Unsupported for ov_write_dots on ungated Qwen3, got {ov_err:?}"
    );

    // GPU head_write_grams_async matches exact CPU O_h @ O_h^T (plain, centred, and with gamma)
    let hw = pollster::block_on(model.head_weights_async(0, &[0, 1])).unwrap();
    assert_eq!(hw.key_dim, hw.head_dim);
    let hd = hw.head_dim;
    let d = hw.d_model;
    let gamma: Vec<f32> = (0..d)
        .map(|k| 0.5 + (k as f32 * 0.13).cos() * 0.3)
        .collect();
    for (use_gamma, centred) in [(false, false), (false, true), (true, false), (true, true)] {
        let g_slice = if use_gamma {
            Some(gamma.as_slice())
        } else {
            None
        };
        let gpu_grams =
            pollster::block_on(model.head_write_grams_async(0, g_slice, centred)).unwrap();
        assert_eq!(gpu_grams.len(), 2 * hd * hd);
        let mut cpu_grams = vec![0.0f64; 2 * hd * hd];
        for h in 0..2 {
            let mut rows = vec![0.0f64; hd * d];
            for i in 0..hd {
                let mut mean = 0.0f64;
                if centred {
                    for k in 0..d {
                        mean += hw.o[(h * hd + i) * d + k] as f64;
                    }
                    mean /= d as f64;
                }
                for k in 0..d {
                    let mut v = hw.o[(h * hd + i) * d + k] as f64 - mean;
                    if use_gamma {
                        v *= gamma[k] as f64;
                    }
                    rows[i * d + k] = v;
                }
            }
            for i in 0..hd {
                for j in 0..hd {
                    let mut dot = 0.0f64;
                    for k in 0..d {
                        dot += rows[i * d + k] * rows[j * d + k];
                    }
                    cpu_grams[(h * hd + i) * hd + j] = dot;
                }
            }
        }
        assert_dots_close(
            &format!("head_write_grams gamma={use_gamma} centred={centred}"),
            &gpu_grams,
            &cpu_grams,
            1e-5,
        );
    }
}

#[test]
fn flushing_evicted_buffers_keeps_an_unsubmitted_encoder_valid() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());
    // One more than the pool keeps per size, so the last one dropped is evicted.
    let mut held: Vec<Tensor> = (0..33)
        .map(|_| ops.alloc_tensor("evict", vec![4], DType::F32))
        .collect();
    let used = held.pop().unwrap();
    let data = [1.0f32, 2.0, 3.0, 4.0];
    ctx.queue
        .write_buffer(used.buffer(), 0, bytemuck::cast_slice(&data));
    let staging = ctx.create_staging_read_buffer("evict-readback", 16);
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(used.buffer(), 0, &staging, 0, 16);
    drop(held);
    drop(used);
    ops.pool.flush_evicted();
    ctx.queue.submit([enc.finish()]);
    let got = ctx.read_staging_f32_blocking(&staging, 4).unwrap();
    assert_eq!(got, data);
}

#[test]
fn pool_keeps_a_bounded_number_of_attention_pattern_sizes() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx);
    for len in 1..=100usize {
        ops.alloc_tensor("attn-pattern", vec![len * 1024], DType::F32);
    }
    let latest: u64 = (93..=100u64).map(|len| len * 4096).sum();
    assert_eq!(ops.pool.allocated_bytes(), latest);
    ops.pool.flush_evicted();
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[allow(clippy::too_many_arguments)]
fn build_tiny_qwen3_source_with_dtype(
    vocab: usize,
    d: usize,
    inter: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::PreloadedWeightSource;
    let config = format!(
        r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": {n_layers},
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "max_position_embeddings": 256
        }}"#
    );
    let mut src = PreloadedWeightSource::new(config, dtype);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(37) + seed) % 29) as f32 - 14.0) * 0.015)
            .collect()
    };
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    for l in 0..n_layers {
        let lp = format!("model.layers.{l}");
        src.insert_f32(
            format!("{lp}.input_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.post_attention_layernorm.weight"),
            vec![d],
            vec![1.0; d],
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim, d],
            fill(n_heads * head_dim * d, 3 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 5 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 7 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, n_heads * head_dim],
            fill(d * n_heads * head_dim, 11 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![head_dim],
            vec![1.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            fill(inter * d, 13 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            fill(inter * d, 17 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            fill(d * inter, 19 + l),
        );
    }
    src
}

fn build_tiny_qwen3_5_source(
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::PreloadedWeightSource;
    // 2 layers: layer 0 = linear_attention (DeltaNet with dk=dv=128), layer 1 = full_attention
    // (gated GQA with head_dim=128), exercising BOTH FlashAttention HD128 + DELTANET_RULE_DK128!
    let (vocab, d, inter) = (96usize, 128usize, 256usize);
    let (n_heads, n_kv, head_dim) = (2usize, 1usize, 128usize);
    let (hk, hv, dk, dv, conv_k) = (1usize, 2usize, 128usize, 128usize, 4usize);
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_ch = 2 * key_dim + val_dim;

    let cfg = format!(
        r#"{{
            "model_type": "qwen3_5_text",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
            "tie_word_embeddings": true,
            "max_position_embeddings": 256,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": {conv_k},
            "linear_key_head_dim": {dk},
            "linear_value_head_dim": {dv},
            "linear_num_key_heads": {hk},
            "linear_num_value_heads": {hv}
        }}"#
    );
    let mut src = PreloadedWeightSource::new(cfg, dtype);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(41) + seed) % 29) as f32 - 14.0) * 0.012)
            .collect()
    };
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![0.0; d]);

    // Layer 0: Gated DeltaNet
    let lp0 = "model.layers.0";
    src.insert_f32(
        format!("{lp0}.input_layernorm.weight"),
        vec![d],
        vec![0.0; d],
    );
    src.insert_f32(
        format!("{lp0}.post_attention_layernorm.weight"),
        vec![d],
        vec![0.0; d],
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.in_proj_qkv.weight"),
        vec![conv_ch, d],
        fill(conv_ch * d, 3),
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.in_proj_z.weight"),
        vec![val_dim, d],
        fill(val_dim * d, 5),
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.in_proj_a.weight"),
        vec![hv, d],
        fill(hv * d, 7),
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.in_proj_b.weight"),
        vec![hv, d],
        fill(hv * d, 11),
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.conv1d.weight"),
        vec![conv_ch, 1, conv_k],
        fill(conv_ch * conv_k, 13),
    );
    src.insert_f32(format!("{lp0}.linear_attn.A_log"), vec![hv], vec![-1.0; hv]);
    src.insert_f32(
        format!("{lp0}.linear_attn.dt_bias"),
        vec![hv],
        vec![0.1; hv],
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.norm.weight"),
        vec![dv],
        vec![1.0; dv],
    );
    src.insert_f32(
        format!("{lp0}.linear_attn.out_proj.weight"),
        vec![d, val_dim],
        fill(d * val_dim, 17),
    );
    src.insert_f32(
        format!("{lp0}.mlp.gate_proj.weight"),
        vec![inter, d],
        fill(inter * d, 19),
    );
    src.insert_f32(
        format!("{lp0}.mlp.up_proj.weight"),
        vec![inter, d],
        fill(inter * d, 23),
    );
    src.insert_f32(
        format!("{lp0}.mlp.down_proj.weight"),
        vec![d, inter],
        fill(d * inter, 29),
    );

    // Layer 1: Gated GQA
    let lp1 = "model.layers.1";
    src.insert_f32(
        format!("{lp1}.input_layernorm.weight"),
        vec![d],
        vec![0.0; d],
    );
    src.insert_f32(
        format!("{lp1}.post_attention_layernorm.weight"),
        vec![d],
        vec![0.0; d],
    );
    src.insert_f32(
        format!("{lp1}.self_attn.q_proj.weight"),
        vec![2 * n_heads * head_dim, d],
        fill(2 * n_heads * head_dim * d, 31),
    );
    src.insert_f32(
        format!("{lp1}.self_attn.k_proj.weight"),
        vec![n_kv * head_dim, d],
        fill(n_kv * head_dim * d, 37),
    );
    src.insert_f32(
        format!("{lp1}.self_attn.v_proj.weight"),
        vec![n_kv * head_dim, d],
        fill(n_kv * head_dim * d, 41),
    );
    src.insert_f32(
        format!("{lp1}.self_attn.o_proj.weight"),
        vec![d, n_heads * head_dim],
        fill(d * n_heads * head_dim, 43),
    );
    src.insert_f32(
        format!("{lp1}.self_attn.q_norm.weight"),
        vec![head_dim],
        vec![0.0; head_dim],
    );
    src.insert_f32(
        format!("{lp1}.self_attn.k_norm.weight"),
        vec![head_dim],
        vec![0.0; head_dim],
    );
    src.insert_f32(
        format!("{lp1}.mlp.gate_proj.weight"),
        vec![inter, d],
        fill(inter * d, 47),
    );
    src.insert_f32(
        format!("{lp1}.mlp.up_proj.weight"),
        vec![inter, d],
        fill(inter * d, 53),
    );
    src.insert_f32(
        format!("{lp1}.mlp.down_proj.weight"),
        vec![d, inter],
        fill(d * inter, 59),
    );
    src
}

/// Fills every named tensor with small numbers of its own.
fn tiny_source(
    config: String,
    dtype: melatonin_core::WeightDtype,
    tensors: Vec<(String, Vec<usize>)>,
) -> melatonin_core::PreloadedWeightSource {
    let mut src = melatonin_core::PreloadedWeightSource::new(config, dtype);
    for (seed, (name, shape)) in tensors.into_iter().enumerate() {
        let n = shape.iter().product::<usize>();
        let norm = name.contains("norm");
        let data = (0..n)
            .map(|i| {
                let x = (((i.wrapping_mul(41) + 7 * seed) % 29) as f32 - 14.0) * 0.012;
                if norm { 1.0 + x } else { x }
            })
            .collect();
        src.insert_f32(name, shape, data);
    }
    src
}

/// An Olmicro: a norm on the embedding and on both sides of every sublayer, one Gated DeltaNet
/// layer (value heads twice as wide as key heads) and one gated full-attention layer.
fn build_tiny_olmicro_source(
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    let config = r#"{
        "model_type": "olmicro", "vocab_size": 96, "hidden_size": 128, "intermediate_size": 256,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 128,
        "rms_norm_eps": 1e-6, "embedding_norm_eps": 1e-6, "embed_scale": 8.0,
        "use_attention_gate": true, "use_head_qk_norm": true, "linear_allow_neg_eigval": true,
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
        "linear_key_head_dim": 128, "linear_value_head_dim": 256, "tie_word_embeddings": false,
        "max_position_embeddings": 256, "layer_types": ["linear_attention", "full_attention"]
    }"#;
    let mut all: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![96, 128]),
        ("model.embed_norm.weight".into(), vec![128]),
        ("model.norm.weight".into(), vec![128]),
        ("lm_head.weight".into(), vec![96, 128]),
    ];
    for l in 0..2 {
        let mut put = |name: &str, shape: &[usize]| {
            all.push((format!("model.layers.{l}.{name}"), shape.to_vec()))
        };
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "ffn_layernorm",
            "post_feedforward_layernorm",
        ] {
            put(&format!("{norm}.weight"), &[128]);
        }
        put("mlp.gate_proj.weight", &[256, 128]);
        put("mlp.up_proj.weight", &[256, 128]);
        put("mlp.down_proj.weight", &[128, 256]);
        if l == 0 {
            for (name, wide) in [("q", 256), ("k", 256), ("v", 512)] {
                put(&format!("linear_attn.{name}_proj.weight"), &[wide, 128]);
                put(&format!("linear_attn.{name}_conv1d.weight"), &[wide, 1, 4]);
            }
            put("linear_attn.g_proj.weight", &[512, 128]);
            put("linear_attn.a_proj.weight", &[2, 128]);
            put("linear_attn.b_proj.weight", &[2, 128]);
            put("linear_attn.A_log", &[2]);
            put("linear_attn.dt_bias", &[2]);
            put("linear_attn.o_norm.weight", &[256]);
            put("linear_attn.o_proj.weight", &[128, 512]);
        } else {
            for name in ["q", "k", "v"] {
                put(&format!("self_attn.{name}_proj.weight"), &[256, 128]);
            }
            put("self_attn.q_norm.weight", &[128]);
            put("self_attn.k_norm.weight", &[128]);
            put("self_attn.attn_gate.weight", &[256, 128]);
            put("self_attn.o_proj.weight", &[128, 256]);
        }
    }
    tiny_source(config.into(), dtype, all)
}

/// A Sprout: routers over cells of two layers, and a bilinear map on the queries of both mixers.
fn build_tiny_sprout_source(
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    let config = r#"{
        "model_type": "sprout", "vocab_size": 96, "hidden_size": 128, "intermediate_size": 256,
        "num_hidden_layers": 5, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
        "rms_norm_eps": 1e-6, "linear_conv_kernel_dim": 4, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 64,
        "routing_block_size": 2, "tie_word_embeddings": false, "max_position_embeddings": 256,
        "layer_types": ["linear_attention", "full_attention", "linear_attention",
                        "full_attention", "linear_attention"]
    }"#;
    let mut all: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![96, 128]),
        ("model.norm.weight".into(), vec![128]),
        ("model.readout_router.query".into(), vec![128]),
        ("model.readout_router.bias".into(), vec![4]),
        ("lm_head.weight".into(), vec![96, 128]),
    ];
    for l in 0..5 {
        let mut put = |name: &str, shape: &[usize]| {
            all.push((format!("model.layers.{l}.{name}"), shape.to_vec()))
        };
        put("input_layernorm.weight", &[128]);
        put("post_attention_layernorm.weight", &[128]);
        if l > 0 {
            put("attn_router.query", &[128]);
            put("attn_router.bias", &[1 + l / 2 + l % 2]);
        }
        put("mlp_router.query", &[128]);
        put("mlp_router.bias", &[2 + l / 2]);
        put("attn_scale", &[]);
        put("mlp_scale", &[]);
        put("mlp.gate_proj.weight", &[256, 128]);
        put("mlp.up_proj.weight", &[256, 128]);
        put("mlp.down_proj.weight", &[128, 256]);
        if l % 2 == 0 {
            for name in ["q", "k", "v", "g"] {
                put(&format!("linear_attn.{name}_proj.weight"), &[256, 128]);
            }
            put("linear_attn.conv1d.weight", &[768, 1, 4]);
            put("linear_attn.qk_bilinear", &[2, 128, 128]);
            put("linear_attn.a_proj.weight", &[4, 128]);
            put("linear_attn.b_proj.weight", &[4, 128]);
            put("linear_attn.A_log", &[4]);
            put("linear_attn.dt_bias", &[4]);
            put("linear_attn.o_norm.weight", &[64]);
            put("linear_attn.o_proj.weight", &[128, 256]);
        } else {
            put("self_attn.q_proj.weight", &[512, 128]);
            put("self_attn.k_proj.weight", &[256, 128]);
            put("self_attn.v_proj.weight", &[256, 128]);
            put("self_attn.q_norm.weight", &[2, 256]);
            put("self_attn.qk_bilinear", &[2, 256, 256]);
            put("self_attn.attn_gate.weight", &[512, 128]);
            put("self_attn.o_proj.weight", &[128, 512]);
        }
    }
    tiny_source(config.into(), dtype, all)
}

fn build_tiny_gpt2_source(
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::PreloadedWeightSource;
    let (vocab, d, inter, n_layers, n_head, max_pos) =
        (64usize, 64usize, 128usize, 2usize, 4usize, 128usize);
    let cfg = format!(
        r#"{{
            "model_type": "gpt2",
            "vocab_size": {vocab},
            "n_embd": {d},
            "n_inner": {inter},
            "n_layer": {n_layers},
            "n_head": {n_head},
            "n_positions": {max_pos},
            "layer_norm_epsilon": 1e-5,
            "activation_function": "gelu_new",
            "tie_word_embeddings": true
        }}"#
    );
    let mut src = PreloadedWeightSource::new(cfg, dtype);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(31) + seed) % 23) as f32 - 11.0) * 0.02)
            .collect()
    };
    src.insert_f32("wte.weight".into(), vec![vocab, d], fill(vocab * d, 1));
    src.insert_f32("wpe.weight".into(), vec![max_pos, d], fill(max_pos * d, 2));
    src.insert_f32("ln_f.weight".into(), vec![d], vec![1.0; d]);
    src.insert_f32("ln_f.bias".into(), vec![d], vec![0.0; d]);
    for l in 0..n_layers {
        let lp = format!("h.{l}");
        src.insert_f32(format!("{lp}.ln_1.weight"), vec![d], vec![1.0; d]);
        src.insert_f32(format!("{lp}.ln_1.bias"), vec![d], fill(d, 3 + l));
        src.insert_f32(format!("{lp}.ln_2.weight"), vec![d], vec![1.0; d]);
        src.insert_f32(format!("{lp}.ln_2.bias"), vec![d], fill(d, 5 + l));
        // Hugging Face GPT-2 Conv1D layout is [in_features, out_features]
        src.insert_f32(
            format!("{lp}.attn.c_attn.weight"),
            vec![d, 3 * d],
            fill(3 * d * d, 7 + l),
        );
        src.insert_f32(
            format!("{lp}.attn.c_attn.bias"),
            vec![3 * d],
            fill(3 * d, 11 + l),
        );
        src.insert_f32(
            format!("{lp}.attn.c_proj.weight"),
            vec![d, d],
            fill(d * d, 13 + l),
        );
        src.insert_f32(format!("{lp}.attn.c_proj.bias"), vec![d], fill(d, 17 + l));
        src.insert_f32(
            format!("{lp}.mlp.c_fc.weight"),
            vec![d, inter],
            fill(d * inter, 19 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.c_fc.bias"),
            vec![inter],
            fill(inter, 23 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.c_proj.weight"),
            vec![inter, d],
            fill(inter * d, 29 + l),
        );
        src.insert_f32(format!("{lp}.mlp.c_proj.bias"), vec![d], fill(d, 31 + l));
    }
    src
}

fn build_tiny_gemma3_source(
    dtype: melatonin_core::WeightDtype,
) -> melatonin_core::PreloadedWeightSource {
    use melatonin_core::PreloadedWeightSource;
    let (vocab, d, inter, n_heads, n_kv, head_dim) =
        (64usize, 64usize, 128usize, 2usize, 1usize, 32usize);
    let cfg = format!(
        r#"{{
            "model_type": "gemma3_text",
            "vocab_size": {vocab},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv},
            "head_dim": {head_dim},
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "tie_word_embeddings": true,
            "query_pre_attn_scalar": {head_dim},
            "sliding_window": 4,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_theta": 1000000.0,
            "rope_local_base_freq": 10000.0
        }}"#
    );
    let mut src = PreloadedWeightSource::new(cfg, dtype);
    let fill = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i.wrapping_mul(29) + seed) % 19) as f32 - 9.0) * 0.015)
            .collect()
    };
    src.insert_f32(
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        fill(vocab * d, 1),
    );
    src.insert_f32("model.norm.weight".into(), vec![d], vec![0.0; d]);
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        for nm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            src.insert_f32(format!("{lp}.{nm}.weight"), vec![d], vec![0.0; d]);
        }
        src.insert_f32(
            format!("{lp}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim, d],
            fill(n_heads * head_dim * d, 3 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 5 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.v_proj.weight"),
            vec![n_kv * head_dim, d],
            fill(n_kv * head_dim * d, 7 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![d, n_heads * head_dim],
            fill(d * n_heads * head_dim, 11 + l),
        );
        src.insert_f32(
            format!("{lp}.self_attn.q_norm.weight"),
            vec![head_dim],
            vec![0.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.self_attn.k_norm.weight"),
            vec![head_dim],
            vec![0.0; head_dim],
        );
        src.insert_f32(
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, d],
            fill(inter * d, 13 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, d],
            fill(inter * d, 17 + l),
        );
        src.insert_f32(
            format!("{lp}.mlp.down_proj.weight"),
            vec![d, inter],
            fill(d * inter, 19 + l),
        );
    }
    src
}

fn verify_std_vs_fast_model(label: &str, model: &melatonin_core::LoadedModel, prompt: &[u32]) {
    use melatonin_core::{FastGenerateOptions, LogitsMode, MelatoninError, SampleParams};

    let empty = HookProgram::new();

    // 1. Prefill LogitsMode::All and LogitsMode::Last
    model.set_fast_path(false);
    let std_all = model
        .forward_to_host_blocking(prompt, 1, None, &empty, &LogitsMode::All, true)
        .unwrap();
    let mut s_std = model.new_session(1, 64);
    let std_last = model
        .forward_to_host_blocking(prompt, 1, Some(&mut s_std), &empty, &LogitsMode::Last, true)
        .unwrap();

    model.set_fast_path(true);
    let fast_all = model
        .forward_to_host_blocking(prompt, 1, None, &empty, &LogitsMode::All, true)
        .unwrap();
    let mut s_fast = model.new_session(1, 64);
    let fast_last = model
        .forward_to_host_blocking(
            prompt,
            1,
            Some(&mut s_fast),
            &empty,
            &LogitsMode::Last,
            true,
        )
        .unwrap();

    let cos_all = cosine_sim_f32(&std_all.logits, &fast_all.logits);
    let diff_all = max_abs_diff(&std_all.logits, &fast_all.logits);
    assert!(
        cos_all > 0.99999 && diff_all < 5e-4,
        "{label} prefill All mismatch: cos={cos_all} max_abs={diff_all}"
    );
    let cos_last = cosine_sim_f32(&std_last.logits, &fast_last.logits);
    let diff_last = max_abs_diff(&std_last.logits, &fast_last.logits);
    assert!(
        cos_last > 0.99999 && diff_last < 5e-4,
        "{label} prefill Last mismatch: cos={cos_last} max_abs={diff_last}"
    );

    // 2. 10 sequential decode steps on persistent sessions
    let mut tok = 5u32;
    for step in 0..10 {
        model.set_fast_path(false);
        let d_std = model
            .forward_to_host_blocking(&[tok], 1, Some(&mut s_std), &empty, &LogitsMode::Last, true)
            .unwrap();
        model.set_fast_path(true);
        let d_fast = model
            .forward_to_host_blocking(
                &[tok],
                1,
                Some(&mut s_fast),
                &empty,
                &LogitsMode::Last,
                true,
            )
            .unwrap();
        let cos = cosine_sim_f32(&d_std.logits, &d_fast.logits);
        let diff = max_abs_diff(&d_std.logits, &d_fast.logits);
        assert!(
            cos > 0.99999 && diff < 5e-4,
            "{label} decode step {step} mismatch: cos={cos} max_abs={diff}"
        );
        tok = (tok + 7) % (model.info().vocab_size as u32);
    }

    // 3. sample_next (greedy & stochastic) parity
    for temp in [0.0f32, 0.8f32] {
        let params = SampleParams {
            temperature: temp,
            top_k: 16,
            top_p: 0.95,
            seed: 4242,
            return_top_k: 4,
        };
        let mut s1 = model.new_session(1, 64);
        let mut s2 = model.new_session(1, 64);
        model.set_fast_path(false);
        let (r1, _) = model
            .sample_next_blocking(prompt, Some(&mut s1), &empty, None, params)
            .unwrap();
        let (r1b, _) = model
            .sample_next_blocking(&[r1.token_id], Some(&mut s1), &empty, None, params)
            .unwrap();
        model.set_fast_path(true);
        let (r2, _) = model
            .sample_next_blocking(prompt, Some(&mut s2), &empty, None, params)
            .unwrap();
        let (r2b, _) = model
            .sample_next_blocking(&[r2.token_id], Some(&mut s2), &empty, None, params)
            .unwrap();
        assert_eq!(
            r1.token_id, r2.token_id,
            "{label} sample prefill temp={temp}"
        );
        assert_eq!(
            r1b.token_id, r2b.token_id,
            "{label} sample decode temp={temp}"
        );
        assert!((r1.entropy - r2.entropy).abs() < 1e-3);
        assert!((r1b.entropy - r2b.entropy).abs() < 1e-3);
    }

    // 4. generate_greedy (12 tokens -> spans MAX_BATCH_STEPS=8 + tail 4) & generate_fast EOS/callback
    model.set_fast_path(false);
    let g_std = model.generate_greedy_blocking(prompt, 12, &empty).unwrap();
    model.set_fast_path(true);
    let g_fast = model.generate_greedy_blocking(prompt, 12, &empty).unwrap();
    assert_eq!(g_std, g_fast, "{label} generate_greedy 12 tokens mismatch");

    let stop_tok = g_fast[4];
    let first_stop = g_fast.iter().position(|&t| t == stop_tok).unwrap();
    let g_eos = model
        .generate_fast_blocking(
            prompt,
            None,
            FastGenerateOptions {
                max_new_tokens: 12,
                temperature: 0.0,
                eos_token_ids: vec![stop_tok],
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        g_eos,
        g_fast[..=first_stop],
        "{label} generate_fast EOS stop mismatch"
    );

    let mut streamed = Vec::new();
    let mut cb = |t: u32| -> bool {
        streamed.push(t);
        streamed.len() < 3
    };
    let g_cb = pollster::block_on(model.generate_fast_async(
        prompt,
        None,
        FastGenerateOptions {
            max_new_tokens: 12,
            temperature: 0.0,
            ..Default::default()
        },
        Some(&mut cb),
    ))
    .unwrap();
    assert_eq!(
        g_cb,
        g_fast[..3],
        "{label} generate_fast callback early-stop"
    );
    assert_eq!(streamed, g_fast[..3]);

    // 5. fast_path + non-empty hooks rejected cleanly, and toggling back restores full hooks!
    let mut hp = HookProgram::new();
    hp.read_full("blocks.0.resid_post");
    model.set_fast_path(true);
    let err = model.forward_blocking(prompt, 1, None, &hp);
    assert!(
        matches!(err, Err(MelatoninError::InvalidHook(_))),
        "{label} expected InvalidHook when fast_path=true"
    );
    model.set_fast_path(false);
    let out_interp = model.forward_blocking(prompt, 1, None, &hp).unwrap();
    assert!(out_interp.reads.contains_key("blocks.0.resid_post"));
}

#[test]
fn test_fast_path_parity_qwen3_qwen35_gpt2_gemma3() {
    use melatonin_core::{LoadedModel, WeightDtype};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let prompt = [3u32, 11, 27, 45, 9, 52, 14, 21, 7];

    // Qwen3 F32 & F16 (head_dim=128 exercises FlashAttention HD128 + Split-K FlashDecoding)
    for (tag, dt) in [
        ("qwen3-f32", WeightDtype::F32),
        ("qwen3-f16", WeightDtype::F16),
    ] {
        let src = build_tiny_qwen3_source_with_dtype(96, 128, 256, 2, 2, 1, 128, dt);
        let model = LoadedModel::load(ctx.clone(), &src).unwrap();
        verify_std_vs_fast_model(tag, &model, &prompt);
    }

    // Qwen3.5 (hybrid Gated DeltaNet dk=128 + gated GQA head_dim=128)
    let src35 = build_tiny_qwen3_5_source(WeightDtype::F16);
    let m35 = LoadedModel::load(ctx.clone(), &src35).unwrap();
    verify_std_vs_fast_model("qwen3.5-f16", &m35, &prompt);

    // GPT-2 (fused Conv1D c_attn, learned wpe, LayerNorm, GELU-tanh)
    let src_gpt = build_tiny_gpt2_source(WeightDtype::F32);
    let m_gpt = LoadedModel::load(ctx.clone(), &src_gpt).unwrap();
    verify_std_vs_fast_model("gpt2-f32", &m_gpt, &prompt);

    // Gemma-3 (zero-centered RMSNorm, sliding window + full attn, softcap, post-norms)
    let src_gem = build_tiny_gemma3_source(WeightDtype::F32);
    let m_gem = LoadedModel::load(ctx.clone(), &src_gem).unwrap();
    verify_std_vs_fast_model("gemma3-f32", &m_gem, &prompt);

    for (tag, dt) in [("f32", WeightDtype::F32), ("f16", WeightDtype::F16)] {
        for (family, src) in [
            ("olmicro", build_tiny_olmicro_source(dt)),
            ("sprout", build_tiny_sprout_source(dt)),
        ] {
            let model = LoadedModel::load(ctx.clone(), &src).unwrap();
            let before = model.cached_pipeline_count();
            verify_std_vs_fast_model(&format!("{family}-{tag}"), &model, &prompt);
            assert!(model.cached_pipeline_count() > before);
        }
    }
}

#[test]
fn test_fast_path_mobile_portable_fallback_no_subgroups_no_f16() {
    use melatonin_core::{GpuInitOptions, LoadedModel, LogitsMode, WeightDtype};

    // Simulate a constrained mobile / older browser GPU with NO subgroups, NO shader-f16,
    // and capped 16 MiB max_storage_buffer_binding_size.
    let mobile_ctx = GpuContext::new_with_options_blocking(GpuInitOptions {
        disable_subgroups: true,
        disable_shader_f16: true,
        max_storage_buffer_binding_size_cap: Some(16 * 1024 * 1024),
    })
    .expect("mobile fallback GPU context");
    assert!(!mobile_ctx.has_subgroups);
    assert!(!mobile_ctx.has_shader_f16);
    assert!(mobile_ctx.limits.max_storage_buffer_binding_size <= 16 * 1024 * 1024);

    let full_ctx = GpuContext::new_blocking().expect("full GPU context");
    let prompt = [2u32, 19, 33, 41, 7, 55, 12];
    let empty = HookProgram::new();

    for (tag, src) in [
        (
            "mobile-qwen3-f16",
            build_tiny_qwen3_source_with_dtype(96, 128, 256, 2, 2, 1, 128, WeightDtype::F16),
        ),
        (
            "mobile-qwen3.5-f16",
            build_tiny_qwen3_5_source(WeightDtype::F16),
        ),
        (
            "mobile-olmicro-f16",
            build_tiny_olmicro_source(WeightDtype::F16),
        ),
        (
            "mobile-sprout-f16",
            build_tiny_sprout_source(WeightDtype::F16),
        ),
    ] {
        let m_mobile = LoadedModel::load(mobile_ctx.clone(), &src).unwrap();
        verify_std_vs_fast_model(tag, &m_mobile, &prompt);

        let m_full = LoadedModel::load_fast(full_ctx.clone(), &src).unwrap();
        m_mobile.set_fast_path(true);

        let out_mob = m_mobile
            .forward_to_host_blocking(&prompt, 1, None, &empty, &LogitsMode::Last, true)
            .unwrap();
        let out_full = m_full
            .forward_to_host_blocking(&prompt, 1, None, &empty, &LogitsMode::Last, true)
            .unwrap();
        let cos = cosine_sim_f32(&out_mob.logits, &out_full.logits);
        let diff = max_abs_diff(&out_mob.logits, &out_full.logits);
        assert!(
            cos > 0.99999 && diff < 5e-4,
            "{tag} vs full GPU mismatch: cos={cos} max_abs={diff}"
        );
        let g_mob = m_mobile
            .generate_greedy_blocking(&prompt, 10, &empty)
            .unwrap();
        let g_full = m_full
            .generate_greedy_blocking(&prompt, 10, &empty)
            .unwrap();
        assert_eq!(g_mob, g_full, "{tag} greedy parity vs full GPU");
    }
}

#[test]
fn test_cpu_fallback_engine_parity_all_architectures() {
    use melatonin_core::{
        CpuModel, CpuPreloadedWeightSource, FastGenerateOptions, LoadedModel, LogitsMode,
        SampleParams, WeightDtype,
    };

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let prompt = [3u32, 11, 27, 45, 9, 52, 14];
    let empty = HookProgram::new();

    for (tag, src) in [
        (
            "cpu-qwen3-f32",
            build_tiny_qwen3_source_with_dtype(64, 64, 128, 2, 2, 1, 32, WeightDtype::F32),
        ),
        (
            "cpu-qwen3-f16",
            build_tiny_qwen3_source_with_dtype(64, 64, 128, 2, 2, 1, 32, WeightDtype::F16),
        ),
        (
            "cpu-qwen3.5-f16",
            build_tiny_qwen3_5_source(WeightDtype::F16),
        ),
        ("cpu-gpt2-f32", build_tiny_gpt2_source(WeightDtype::F32)),
        ("cpu-gemma3-f32", build_tiny_gemma3_source(WeightDtype::F32)),
    ] {
        let gpu_model = LoadedModel::load(ctx.clone(), &src).unwrap();
        let cpu_model = CpuModel::load(&src).unwrap();

        let gpu_all = gpu_model
            .forward_to_host_blocking(&prompt, 1, None, &empty, &LogitsMode::All, true)
            .unwrap();
        let (cpu_all, cpu_shape) = cpu_model
            .forward_logits(&prompt, None, &LogitsMode::All)
            .unwrap();
        assert_eq!(cpu_shape, gpu_all.logits_shape);
        let cos = cosine_sim_f32(&gpu_all.logits, &cpu_all);
        let diff = max_abs_diff(&gpu_all.logits, &cpu_all);
        assert!(
            cos > 0.9999 && diff < 2e-3,
            "{tag} prefill vs GPU mismatch: cos={cos} max_abs={diff}"
        );

        let g_gpu = gpu_model
            .generate_greedy_blocking(&prompt, 10, &empty)
            .unwrap();
        let g_cpu = cpu_model.generate_greedy(&prompt, 10).unwrap();
        assert_eq!(g_gpu, g_cpu, "{tag} greedy 10 tokens mismatch vs GPU");

        let params = SampleParams {
            temperature: 0.7,
            top_k: 16,
            top_p: 0.9,
            seed: 9876,
            return_top_k: 4,
        };
        let (s_gpu, _) = gpu_model
            .sample_next_blocking(&prompt, None, &empty, None, params)
            .unwrap();
        let s_cpu = cpu_model.sample_next(&prompt, None, params).unwrap();
        assert_eq!(
            s_gpu.token_id, s_cpu.token_id,
            "{tag} stochastic sample mismatch"
        );

        // Verify EOS + streaming callback on CPU generate_fast
        let mut streamed = Vec::new();
        let mut cb = |tok: u32| -> bool {
            streamed.push(tok);
            true
        };
        let stop_tok = g_cpu[3];
        let first_stop = g_cpu.iter().position(|&t| t == stop_tok).unwrap();
        let g_eos = cpu_model
            .generate_fast(
                &prompt,
                None,
                FastGenerateOptions {
                    max_new_tokens: 10,
                    temperature: 0.0,
                    eos_token_ids: vec![stop_tok],
                    ..Default::default()
                },
                Some(&mut cb),
            )
            .unwrap();
        assert_eq!(g_eos, g_cpu[..=first_stop]);
        assert_eq!(streamed, g_cpu[..=first_stop]);
    }

    // Also verify Q4F32 CPU engine via CpuPreloadedWeightSource against GPU Q4F32!
    let (vocab, d, inter, n_heads, n_kv, head_dim) =
        (64usize, 64usize, 128usize, 2usize, 2usize, 32usize);
    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "vocab_size": {vocab}, "hidden_size": {d}, "intermediate_size": {inter},
            "num_hidden_layers": 1, "num_attention_heads": {n_heads},
            "num_key_value_heads": {n_kv}, "head_dim": {head_dim},
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true,
            "max_position_embeddings": 128
        }}"#
    );
    let mut q4_src = CpuPreloadedWeightSource::new(cfg, WeightDtype::Q4F32);
    let make_q4 = |rows: usize, cols: usize, seed: usize| -> (Vec<u32>, Vec<f32>) {
        let words: Vec<u32> = (0..rows * (cols / 8))
            .map(|i| {
                let mut w = 0u32;
                for j in 0..8 {
                    let nib = (((i * 13 + j * 7 + seed) % 15) + 1) as u32;
                    w |= nib << (j * 4);
                }
                w
            })
            .collect();
        let scales: Vec<f32> = (0..rows * (cols / 32))
            .map(|i| 0.005 + ((i + seed) % 7) as f32 * 0.002)
            .collect();
        (words, scales)
    };
    let (ew, es) = make_q4(vocab, d, 1);
    q4_src.add_q4_f32("model.embed_tokens.weight".into(), vec![vocab, d], ew, es);
    q4_src.add_f32("model.norm.weight".into(), vec![d], vec![1.0; d]);
    q4_src.add_f32(
        "model.layers.0.input_layernorm.weight".into(),
        vec![d],
        vec![1.0; d],
    );
    q4_src.add_f32(
        "model.layers.0.post_attention_layernorm.weight".into(),
        vec![d],
        vec![1.0; d],
    );
    q4_src.add_f32(
        "model.layers.0.self_attn.q_norm.weight".into(),
        vec![head_dim],
        vec![1.0; head_dim],
    );
    q4_src.add_f32(
        "model.layers.0.self_attn.k_norm.weight".into(),
        vec![head_dim],
        vec![1.0; head_dim],
    );
    for (name, r, c, seed) in [
        (
            "model.layers.0.self_attn.q_proj.weight",
            n_heads * head_dim,
            d,
            3,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            n_kv * head_dim,
            d,
            5,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            n_kv * head_dim,
            d,
            7,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            d,
            n_heads * head_dim,
            11,
        ),
        ("model.layers.0.mlp.gate_proj.weight", inter, d, 13),
        ("model.layers.0.mlp.up_proj.weight", inter, d, 17),
        ("model.layers.0.mlp.down_proj.weight", d, inter, 19),
    ] {
        let (w, s) = make_q4(r, c, seed);
        q4_src.add_q4_f32(name.into(), vec![r, c], w, s);
    }
    let gpu_q4 = LoadedModel::load_fast(ctx.clone(), &q4_src).unwrap();
    let cpu_q4 = CpuModel::load(&q4_src).unwrap();
    let gpu_q4_out = gpu_q4
        .forward_to_host_blocking(&prompt, 1, None, &empty, &LogitsMode::Last, true)
        .unwrap();
    let (cpu_q4_out, _) = cpu_q4
        .forward_logits(&prompt, None, &LogitsMode::Last)
        .unwrap();
    let cos_q4 = cosine_sim_f32(&gpu_q4_out.logits, &cpu_q4_out);
    assert!(cos_q4 > 0.99999, "Q4F32 CPU vs GPU mismatch: cos={cos_q4}");
    assert_eq!(
        gpu_q4.generate_greedy_blocking(&prompt, 8, &empty).unwrap(),
        cpu_q4.generate_greedy(&prompt, 8).unwrap()
    );
}

#[test]
fn test_fast_path_edge_cases_truncate_reset_eos_non_aligned_and_cpu_batch() {
    use melatonin_core::{CpuModel, FastGenerateOptions, LoadedModel, LogitsMode, WeightDtype};

    let ctx = GpuContext::new_blocking().expect("GPU context");
    let empty = HookProgram::new();

    // 1. Non-multiple-of-16/32 K and N dimensions (K = 68 = 4*17, inter = 132 = 4*33, vocab = 97)
    //    Verifies `k % 4 == 0` but `k % 8 != 0` across F16 & F32 in both std and fast_path!
    for dtype in [WeightDtype::F16, WeightDtype::F32] {
        let src = build_tiny_qwen3_source_with_dtype(97, 68, 132, 2, 2, 1, 32, dtype);
        let model = LoadedModel::load(ctx.clone(), &src).unwrap();
        let prompt = [
            1u32, 13, 42, 77, 5, 88, 19, 31, 64, 9, 22, 50, 71, 3, 18, 44, 60, 81, 12,
        ];
        verify_std_vs_fast_model(&format!("non-aligned-k68-{dtype:?}"), &model, &prompt);

        // Also verify CpuModel multi-chunk batched prefill (19 tokens = 8 + 8 + 3) + LogitsMode + step parity!
        let cpu = CpuModel::load(&src).unwrap();
        model.set_fast_path(true);
        let mut s_gpu = model.new_session(1, 64);
        let mut s_cpu = cpu.new_session(64);
        let gpu_last = model
            .forward_to_host_blocking(
                &prompt,
                1,
                Some(&mut s_gpu),
                &empty,
                &LogitsMode::Last,
                true,
            )
            .unwrap();
        let (cpu_last, cpu_shape) = cpu
            .forward_logits(&prompt, Some(&mut s_cpu), &LogitsMode::Last)
            .unwrap();
        assert_eq!(cpu_shape, gpu_last.logits_shape);
        assert_eq!(s_gpu.pos, s_cpu.pos);
        assert_eq!(
            s_gpu.step, s_cpu.step,
            "CPU prefill step must match GPU step (0)"
        );
        let cos = cosine_sim_f32(&gpu_last.logits, &cpu_last);
        assert!(
            cos > 0.9999,
            "non-aligned CPU batch vs GPU mismatch: cos={cos}"
        );

        // One decode step on both sessions -> step must advance identically to 1!
        let next_tok = [7u32];
        let gpu_dec = model
            .forward_to_host_blocking(
                &next_tok,
                1,
                Some(&mut s_gpu),
                &empty,
                &LogitsMode::Last,
                true,
            )
            .unwrap();
        let (cpu_dec, _) = cpu
            .forward_logits(&next_tok, Some(&mut s_cpu), &LogitsMode::Last)
            .unwrap();
        assert_eq!(s_gpu.pos, s_cpu.pos);
        assert_eq!(s_gpu.step, s_cpu.step);
        assert!(cosine_sim_f32(&gpu_dec.logits, &cpu_dec) > 0.9999);

        // LogitsMode::Positions across chunk boundaries (indices 0, 7, 8, 15, 18)
        let pos_mode = LogitsMode::Positions(vec![0, 7, 8, 15, 18]);
        let gpu_pos = model
            .forward_to_host_blocking(&prompt, 1, None, &empty, &pos_mode, true)
            .unwrap();
        let (cpu_pos, cpu_pos_shape) = cpu.forward_logits(&prompt, None, &pos_mode).unwrap();
        assert_eq!(cpu_pos_shape, gpu_pos.logits_shape);
        assert!(cosine_sim_f32(&gpu_pos.logits, &cpu_pos) > 0.9999);
    }

    // 2. Session truncate() + reset() AFTER FastDecodePlan compilation + multi-turn EOS (incl. EOS on token 0!)
    let src_kv = build_tiny_qwen3_source_with_dtype(96, 128, 256, 2, 2, 1, 64, WeightDtype::F16);
    let m_kv = LoadedModel::load_fast(ctx.clone(), &src_kv).unwrap();
    let prompt_a = [4u32, 18, 33, 51, 9, 27];
    let mut sess = m_kv.new_session(1, 64);

    let full_gen = m_kv
        .generate_fast_blocking(
            &prompt_a,
            Some(&mut sess),
            FastGenerateOptions {
                max_new_tokens: 10,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(full_gen.len(), 10);
    assert_eq!(sess.pos, prompt_a.len() + 9); // prompt + 9 fed decode steps (10th sampled at pos=prompt+9)

    // Truncate back to prompt length AFTER FastDecodePlan is compiled, then continue decoding -> must match!
    sess.truncate(&ctx, prompt_a.len()).unwrap();
    let cont_toks = m_kv
        .generate_fast_blocking(
            &[full_gen[0]],
            Some(&mut sess),
            FastGenerateOptions {
                max_new_tokens: 9,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        cont_toks,
        full_gen[1..],
        "truncate after FastDecodePlan compile diverged"
    );

    // Reset AFTER FastDecodePlan compile -> re-running full_gen must produce identical tokens!
    sess.reset(&ctx);
    let after_reset = m_kv
        .generate_fast_blocking(
            &prompt_a,
            Some(&mut sess),
            FastGenerateOptions {
                max_new_tokens: 10,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        after_reset, full_gen,
        "reset after FastDecodePlan compile diverged"
    );

    // EOS on the VERY FIRST generated token: on_token callback MUST still be invoked with that EOS token!
    sess.reset(&ctx);
    let mut seen_first_eos = Vec::new();
    let mut cb_eos = |tok: u32| -> bool {
        seen_first_eos.push(tok);
        true
    };
    let eos0 = pollster::block_on(m_kv.generate_fast_async(
        &prompt_a,
        Some(&mut sess),
        FastGenerateOptions {
            max_new_tokens: 10,
            temperature: 0.0,
            eos_token_ids: vec![full_gen[0]],
            ..Default::default()
        },
        Some(&mut cb_eos),
    ))
    .unwrap();
    assert_eq!(eos0, vec![full_gen[0]]);
    assert_eq!(
        seen_first_eos,
        vec![full_gen[0]],
        "on_token skipped first EOS token!"
    );

    // 3. Multi-turn persistent session with EOS on DeltaNet (Qwen3.5) + reset()
    let src_dn = build_tiny_qwen3_5_source(WeightDtype::F16);
    let m_dn = LoadedModel::load_fast(ctx.clone(), &src_dn).unwrap();
    let mut sess_dn = m_dn.new_session(1, 64);
    let dn_ref = m_dn
        .generate_fast_blocking(
            &prompt_a,
            Some(&mut sess_dn),
            FastGenerateOptions {
                max_new_tokens: 8,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
    // Reset DeltaNet session and re-run with EOS at token index 3, then continue a 2nd turn!
    sess_dn.reset(&ctx);
    let stop_dn = dn_ref[3];
    let first_stop_dn = dn_ref.iter().position(|&t| t == stop_dn).unwrap();
    let turn1 = m_dn
        .generate_fast_blocking(
            &prompt_a,
            Some(&mut sess_dn),
            FastGenerateOptions {
                max_new_tokens: 8,
                temperature: 0.0,
                eos_token_ids: vec![stop_dn],
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(turn1, dn_ref[..=first_stop_dn]);
    // Turn 2 continues from the exact uncorrupted DeltaNet state right after `stop_dn`!
    let turn2 = m_dn
        .generate_fast_blocking(
            &[stop_dn],
            Some(&mut sess_dn),
            FastGenerateOptions {
                max_new_tokens: dn_ref.len() - first_stop_dn - 1,
                temperature: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        turn2,
        dn_ref[first_stop_dn + 1..],
        "DeltaNet persistent session corrupted after EOS stop!"
    );
}
