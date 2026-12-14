use melatonin_core::ops::hook_ops::HookRunner;
use melatonin_core::ops::norm::RmsNormMode;
use melatonin_core::ops::rope::build_default_inv_freq;
use melatonin_core::{
    CustomWorkgroups, GpuContext, HookProgram, Matrix, Ops, Phase, PhaseFilter, PositionSpec,
    RunContext, StateBank, Tensor, WriteOp,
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
        let x_data: Vec<f32> = (0..m * k).map(|i| ((i * 17) % 29) as f32 * 0.1 - 1.4).collect();
        let w_data: Vec<f32> = (0..n * k).map(|i| ((i * 13) % 23) as f32 * 0.1 - 1.1).collect();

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
        .rms_norm(&mut enc, &mut uniforms, &x, Some(&w), 1e-6, RmsNormMode::Standard)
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
    let exp_row0: Vec<f32> = row0.iter().zip(&w_data).map(|(v, g)| v * inv_rms * g).collect();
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

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < ctx.batch * ctx.seq_len * ctx.dim) {
        site_data[idx] += params[0] * state[0];
    }
    if (idx == 0u) {
        state[0] = state[0] + 5.0;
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
    prog.read_full_tagged("test.site", "after_proj", PositionSpec::All, PhaseFilter::Any);
    prog.write(
        "test.site",
        WriteOp::CustomWgsl {
            source: custom_wgsl.to_owned(),
            entry_point: "main".to_owned(),
            params: vec![0.25],
            state_slot: Some("gate".to_owned()),
            workgroups: CustomWorkgroups::Auto,
        },
        PositionSpec::All,
        PhaseFilter::Any,
    );
    prog.read_full_tagged("test.site", "after_custom", PositionSpec::All, PhaseFilter::Any);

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
        let dot1: f32 = row.iter().zip(&r_rows[dim..2 * dim]).map(|(a, b)| a * b).sum();
        assert!(dot0.abs() < 1e-5, "dot0={dot0}");
        assert!(dot1.abs() < 1e-5, "dot1={dot1}");
    }

    // Verify custom WGSL added 0.25 * 10.0 = 2.5 and updated state[0] to 15.0
    let after_custom = &reads["after_custom"].data;
    for (a, b) in after_proj.iter().zip(after_custom) {
        assert!(((b - a) - 2.5).abs() < 1e-5);
    }
    let st = state_bank.get("gate").unwrap().to_vec_f32_blocking(&ctx).unwrap();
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
        assert!(diff < 1e-4, "row {r}: got={} expected={expected} diff={diff}", got[r]);
    }
}

#[test]
fn test_packed_f16_matmul_and_embed_parity() {
    let ctx = GpuContext::new_blocking().expect("gpu init");
    let ops = Ops::new(ctx.clone());

    // Test both even K and odd K, GEMV (M=1,2) and tiled GEMM (M=7), plus packed-f16 embed.
    for (m, n, k) in [(1usize, 33, 37), (2, 48, 32), (7, 53, 37), (6, 40, 64)] {
        let x_data: Vec<f32> = (0..m * k).map(|i| ((i * 11) % 19) as f32 * 0.1 - 0.9).collect();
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
        let y32 = ops.linear(&mut enc, &mut uniforms, &x, &w_f32, Some(&bias)).unwrap();
        let y16 = ops.linear(&mut enc, &mut uniforms, &x, &w_f16, Some(&bias)).unwrap();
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
    let o32 = ops.embed(&mut enc, &mut uniforms, &ids, &e32, 1, 4).unwrap();
    let o16 = ops.embed(&mut enc, &mut uniforms, &ids, &e16, 1, 4).unwrap();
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
    use melatonin_core::{HookProgram, Phase, PhaseFilter, PositionSpec, PreparedHookProgram, RunContext, WriteOp};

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
    prog.read_units("s", "u", vec![0, 1, 5, 12, 31], 1, PositionSpec::Last, PhaseFilter::Any);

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
    assert_eq!(r1.payload_uploads, 0, "prepared decode step should upload 0 payload buffers");
    u1.upload();
    ctx.queue.submit([enc1.finish()]);
    let (reads1, _) = pollster::block_on(r1.finish_reads_async()).unwrap();

    assert_eq!(
        max_abs_diff(&t_unprep.to_vec_f32_blocking(&ctx).unwrap(), &t_prep.to_vec_f32_blocking(&ctx).unwrap()),
        0.0
    );
    assert_eq!(max_abs_diff(&reads0["u"].data, &reads1["u"].data), 0.0);
}

#[test]
fn test_c2_sharded_vocab_lens_and_matrix_gather() {
    use melatonin_core::tensor::{MatrixChunk, WeightDtype};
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
        dtype: WeightDtype::F32,
        chunks: vec![
            MatrixChunk {
                buffer: Arc::clone(&c0.chunks[0].buffer),
                row_start: 0,
                rows: 96,
                cols: d,
            },
            MatrixChunk {
                buffer: Arc::clone(&c1.chunks[0].buffer),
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
