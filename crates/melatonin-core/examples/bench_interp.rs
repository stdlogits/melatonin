//! Interpretability readout accuracy & speed verifier (`fastPath: false` + readout ops).
//!
//! Usage:
//!   bench_interp <checkpoint_dir> <golden.json> --save
//!   bench_interp <checkpoint_dir> <golden.json> --verify

use std::time::Instant;

use melatonin_core::{
    GpuContext, HookProgram, LoadedModel, LogitsMode, PhaseFilter, PositionSpec, SampleParams,
    WeightDtype, WriteOp,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct GoldenReadouts {
    model_type: String,
    num_layers: usize,
    hidden_size: usize,
    /// First 16 floats of every layer's `resid_post` (last token of prefill-128).
    resid_post_samples: Vec<Vec<f32>>,
    /// First 16 floats of every layer's `mlp.act` (last token of prefill-128).
    mlp_act_samples: Vec<Vec<f32>>,
    /// First 16 floats of layer 0 & last layer `attn.z`.
    attn_z_samples: Vec<Vec<f32>>,
    /// First 32 floats of layer 0 `attn.pattern` (when hooked).
    attn_pattern_sample: Vec<f32>,
    /// Steered `blocks.0.resid_post` max error vs `r0 + 0.5`.
    steer_max_err: f32,
    /// Single-layer `lens_read` top-10 IDs, probs, and logsumexp.
    lens_top_ids: Vec<u32>,
    lens_top_probs: Vec<f32>,
    lens_lse: f32,
    /// Multi-layer `lens_read_layers` aggregate top-10 IDs and strengths.
    lens_layers_agg_ids: Vec<u32>,
    lens_layers_agg_strengths: Vec<f32>,
    /// Per-layer top-1 IDs from `lens_read_layers`.
    lens_layers_top0_ids: Vec<u32>,
    /// S-lens footprint top-10 IDs and scores.
    slens_top_ids: Vec<u32>,
    slens_top_scores: Vec<f32>,
    /// Static weight gathers & write-dots samples.
    neuron_down_sample: Vec<f32>,
    head_q_sample: Vec<f32>,
    neuron_dots: Vec<f32>,
    head_dots_sample: Vec<f32>,
    /// Decode 8-step `PreparedHookProgram` token IDs + last step's final-layer `resid_post[..16]`.
    decode_tokens: Vec<u32>,
    decode_last_resid_sample: Vec<f32>,
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn median3(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: bench_interp <checkpoint_dir> <golden.json> <--save|--verify>");
        std::process::exit(1);
    }
    let dir = &args[1];
    let golden_path = &args[2];
    let mode = &args[3];

    let ctx = GpuContext::new_blocking().expect("gpu init");
    let model =
        LoadedModel::load_dir_with_dtype(ctx.clone(), dir, WeightDtype::F16).expect("load model");
    assert!(!model.is_fast_path());
    let info = model.info().clone();
    let n_layers = info.num_layers;
    let d = info.hidden_size;

    let seed: Vec<u32> = match info.model_type.as_str() {
        "qwen3" => vec![785, 6722, 315, 9625, 374],
        "qwen3_5" | "qwen3_5_text" => vec![760, 6511, 314, 9338, 369],
        _ => vec![464, 3139, 286, 4881, 318],
    };
    let p128: Vec<u32> = (0..128).map(|i| seed[i % seed.len()]).collect();
    let p512: Vec<u32> = (0..512).map(|i| seed[i % seed.len()]).collect();

    // Build realistic drowse.ai HookProgram: read every layer's resid_post & mlp.act + layer 0/last attn.z
    let mut drowse_hooks = HookProgram::new();
    for l in 0..n_layers {
        drowse_hooks.read_full_tagged(
            format!("blocks.{l}.resid_post"),
            format!("r{l}"),
            PositionSpec::Last,
            PhaseFilter::Any,
        );
        drowse_hooks.read_full_tagged(
            format!("blocks.{l}.mlp.act"),
            format!("m{l}"),
            PositionSpec::Last,
            PhaseFilter::Any,
        );
    }
    drowse_hooks.read_full_tagged(
        "blocks.0.attn.z",
        "az0",
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    drowse_hooks.read_full_tagged(
        format!("blocks.{}.attn.z", n_layers - 1),
        "az_last",
        PositionSpec::Last,
        PhaseFilter::Any,
    );

    // 1. Run drowse prefill-128 & capture golden readouts
    let mut sess = model.new_session(1, 600);
    let out_p128 = model
        .forward_to_host_blocking(
            &p128,
            1,
            Some(&mut sess),
            &drowse_hooks,
            &LogitsMode::Last,
            true,
        )
        .expect("drowse p128");
    let mut resid_post_samples = Vec::with_capacity(n_layers);
    let mut mlp_act_samples = Vec::with_capacity(n_layers);
    let mut all_layer_resids = Vec::with_capacity(n_layers * d);
    for l in 0..n_layers {
        let r = &out_p128.reads[&format!("r{l}")].data;
        let m = &out_p128.reads[&format!("m{l}")].data;
        resid_post_samples.push(r[..16.min(r.len())].to_vec());
        mlp_act_samples.push(m[..16.min(m.len())].to_vec());
        all_layer_resids.extend_from_slice(r);
    }
    let attn_z_samples = vec![
        out_p128.reads["az0"].data[..16].to_vec(),
        out_p128.reads["az_last"].data[..16].to_vec(),
    ];

    // 2. Test attn.pattern read on first softmax attention layer (layer 0 on Qwen3/GPT2, layer 3 on Qwen3.5)
    let attn_layer = if info.model_type.starts_with("qwen3_5") {
        3
    } else {
        0
    };
    let mut pat_hooks = HookProgram::new();
    pat_hooks.read_full_tagged(
        format!("blocks.{attn_layer}.attn.pattern"),
        "pat",
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    let pat_out = model
        .forward_to_host_blocking(&seed, 1, None, &pat_hooks, &LogitsMode::None, false)
        .expect("attn.pattern read");
    let pat_data = &pat_out.reads["pat"].data;
    let attn_pattern_sample = pat_data[..32.min(pat_data.len())].to_vec();

    // 3. Steering test
    let mut steer_hooks = HookProgram::new();
    steer_hooks.read_full_before_writes(
        "blocks.0.resid_post",
        "before",
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    steer_hooks.write(
        "blocks.0.resid_post",
        WriteOp::Add {
            vector: vec![0.5f32; d],
            scale: 1.0,
        },
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    steer_hooks.read_full_tagged(
        "blocks.0.resid_post",
        "after",
        PositionSpec::Last,
        PhaseFilter::Any,
    );
    let st_out = model
        .forward_to_host_blocking(&seed, 1, None, &steer_hooks, &LogitsMode::Last, false)
        .expect("steer");
    let b0 = &st_out.reads["before"].data;
    let a0 = &st_out.reads["after"].data;
    let steer_max_err = b0
        .iter()
        .zip(a0)
        .map(|(&x, &y)| (y - (x + 0.5)).abs())
        .fold(0.0f32, f32::max);
    assert!(steer_max_err < 1e-5, "steer delta err {steer_max_err}");

    // 4. Lens read, multi-layer lens read + aggregate, S-lens footprint
    let last_resid = &all_layer_resids[(n_layers - 1) * d..];
    let probes = [seed[0], seed[1], seed[2]];
    let lr = model
        .lens_read_blocking(last_resid, 1, None, 10, &probes)
        .expect("lens_read");
    let lrl = model
        .lens_read_layers_blocking(&all_layer_resids, n_layers, &[], 5, &probes, Some(10))
        .expect("lens_read_layers");
    let agg = lrl.aggregate.as_ref().expect("aggregate");
    let lens_layers_top0_ids: Vec<u32> = (0..n_layers).map(|l| lrl.top_ids[l * 5]).collect();

    let mean_e = vec![0.01f32; d];
    let slens = pollster::block_on(model.s_lens_footprint_with_matrix_async(
        last_resid,
        1,
        None,
        None,
        &mean_e,
        None,
        None,
        &[],
        10,
        &probes,
    ))
    .expect("s_lens_footprint");

    // 5. Static weights & write dots
    let nw = pollster::block_on(model.neuron_weights_async(0, &[0, 3, 7, 15])).expect("nw");
    let hw = pollster::block_on(model.head_weights_async(attn_layer, &[0, 1])).expect("hw");
    let nd = pollster::block_on(model.neuron_write_dots_async(0, last_resid, &[0, 3, 7, 15]))
        .expect("nd");
    let hd = pollster::block_on(model.head_write_dots_async(attn_layer, last_resid, &[0, 1]))
        .expect("hd");

    // 6. Decode 8 tokens with PreparedHookProgram reading all layers' resid_post!
    let mut dec_hooks = HookProgram::new();
    for l in 0..n_layers {
        dec_hooks.read_full_tagged(
            format!("blocks.{l}.resid_post"),
            format!("r{l}"),
            PositionSpec::Last,
            PhaseFilter::Any,
        );
    }
    let prep = model.prepare_hooks(&dec_hooks).expect("prepare_hooks");
    let params = SampleParams {
        temperature: 0.0,
        return_top_k: 5,
        ..Default::default()
    };
    sess.reset(&ctx);
    let (r0, _) = model
        .sample_next_blocking(&p128, Some(&mut sess), &dec_hooks, Some(&prep), params)
        .expect("prep p128");
    let mut tok = r0.token_id;
    let mut decode_tokens = vec![tok];
    let mut decode_last_resid_sample = Vec::new();
    for step in 0..7 {
        let (r, reads) = model
            .sample_next_blocking(&[tok], Some(&mut sess), &dec_hooks, Some(&prep), params)
            .expect("prep dec");
        tok = r.token_id;
        decode_tokens.push(tok);
        if step == 6 {
            decode_last_resid_sample =
                reads.reads[&format!("r{}", n_layers - 1)].data[..16].to_vec();
        }
    }

    let current = GoldenReadouts {
        model_type: info.model_type.clone(),
        num_layers: n_layers,
        hidden_size: d,
        resid_post_samples,
        mlp_act_samples,
        attn_z_samples,
        attn_pattern_sample,
        steer_max_err,
        lens_top_ids: lr.top_ids.clone(),
        lens_top_probs: lr.top_probs.clone(),
        lens_lse: lr.logsumexp[0],
        lens_layers_agg_ids: agg.ids.clone(),
        lens_layers_agg_strengths: agg.strengths.clone(),
        lens_layers_top0_ids,
        slens_top_ids: slens.top_ids.clone(),
        slens_top_scores: slens.top_scores.clone(),
        neuron_down_sample: nw.down[..16].to_vec(),
        head_q_sample: hw.q[..16].to_vec(),
        neuron_dots: nd,
        head_dots_sample: hd[..16].to_vec(),
        decode_tokens,
        decode_last_resid_sample,
    };

    if mode == "--save" {
        std::fs::write(golden_path, serde_json::to_string_pretty(&current).unwrap())
            .expect("write golden");
        println!("Saved golden readouts to {golden_path}");
    } else if mode == "--verify" {
        let golden: GoldenReadouts =
            serde_json::from_str(&std::fs::read_to_string(golden_path).expect("read golden"))
                .expect("parse golden");
        let mut max_r = 0.0f32;
        let mut max_m = 0.0f32;
        for l in 0..n_layers {
            max_r = max_r.max(max_abs_diff(
                &current.resid_post_samples[l],
                &golden.resid_post_samples[l],
            ));
            max_m = max_m.max(max_abs_diff(
                &current.mlp_act_samples[l],
                &golden.mlp_act_samples[l],
            ));
        }
        let max_az = max_abs_diff(&current.attn_z_samples[0], &golden.attn_z_samples[0]).max(
            max_abs_diff(&current.attn_z_samples[1], &golden.attn_z_samples[1]),
        );
        let max_pat = max_abs_diff(&current.attn_pattern_sample, &golden.attn_pattern_sample);
        let max_lp = max_abs_diff(&current.lens_top_probs, &golden.lens_top_probs);
        let max_aggs = max_abs_diff(
            &current.lens_layers_agg_strengths,
            &golden.lens_layers_agg_strengths,
        );
        let max_sl = max_abs_diff(&current.slens_top_scores, &golden.slens_top_scores);
        let max_nw = max_abs_diff(&current.neuron_down_sample, &golden.neuron_down_sample);
        let max_hq = max_abs_diff(&current.head_q_sample, &golden.head_q_sample);
        let max_nd = max_abs_diff(&current.neuron_dots, &golden.neuron_dots);
        let max_hd = max_abs_diff(&current.head_dots_sample, &golden.head_dots_sample);
        let max_dec_r = max_abs_diff(
            &current.decode_last_resid_sample,
            &golden.decode_last_resid_sample,
        );
        println!(
            "VERIFY {}: resid_err={max_r:.2e} mlp_err={max_m:.2e} az_err={max_az:.2e} pat_err={max_pat:.2e} lens_p_err={max_lp:.2e} agg_err={max_aggs:.2e} slens_err={max_sl:.2e} nw_err={max_nw:.2e} hq_err={max_hq:.2e} nd_err={max_nd:.2e} hd_err={max_hd:.2e} dec_r_err={max_dec_r:.2e}",
            info.model_type
        );
        assert!(max_r < 2e-3, "resid_post drifted: {max_r}");
        assert!(max_m < 2e-3, "mlp.act drifted: {max_m}");
        assert!(max_az < 2e-3, "attn.z drifted: {max_az}");
        assert!(max_pat < 1e-5, "attn.pattern drifted: {max_pat}");
        assert_eq!(
            current.lens_top_ids, golden.lens_top_ids,
            "lens top IDs mismatch"
        );
        assert!(max_lp < 1e-4, "lens probs drifted: {max_lp}");
        assert_eq!(
            current.lens_layers_agg_ids, golden.lens_layers_agg_ids,
            "lens_read_layers aggregate IDs mismatch"
        );
        assert_eq!(
            current.lens_layers_top0_ids, golden.lens_layers_top0_ids,
            "lens_read_layers per-layer top0 mismatch"
        );
        assert_eq!(
            current.slens_top_ids, golden.slens_top_ids,
            "s_lens top IDs mismatch"
        );
        assert!(max_nw < 1e-6 && max_hq < 1e-6, "static weights mismatch");
        let max_nd_mag = golden
            .neuron_dots
            .iter()
            .fold(1.0f32, |m, &v| m.max(v.abs()));
        let max_hd_mag = golden
            .head_dots_sample
            .iter()
            .fold(1.0f32, |m, &v| m.max(v.abs()));
        assert!(
            max_nd < 1e-4 * max_nd_mag && max_hd < 1e-4 * max_hd_mag,
            "write dots mismatch: nd={max_nd} (mag={max_nd_mag}), hd={max_hd} (mag={max_hd_mag})"
        );
        assert!(max_dec_r < 2e-3, "decode resid_post drifted: {max_dec_r}");
        assert_eq!(
            current.decode_tokens, golden.decode_tokens,
            "decode tokens mismatch!"
        );
        println!("ALL GOLDEN INTERPRETABILITY READOUTS VERIFIED EXACT!");
    }

    // 7. Speed benchmarks (median of 3)
    let empty = HookProgram::new();
    let mut t_std_p128 = Vec::new();
    let mut t_std_p512 = Vec::new();
    let mut t_drowse_p128 = Vec::new();
    let mut t_drowse_dec = Vec::new();
    let mut t_lens = Vec::new();
    let mut t_lens_layers = Vec::new();
    let mut t_hw = Vec::new();

    for _ in 0..3 {
        sess.reset(&ctx);
        let t0 = Instant::now();
        let _ = model
            .forward_to_host_blocking(&p128, 1, Some(&mut sess), &empty, &LogitsMode::Last, true)
            .unwrap();
        t_std_p128.push(t0.elapsed().as_secs_f64() * 1000.0);

        sess.reset(&ctx);
        let t0 = Instant::now();
        let _ = model
            .forward_to_host_blocking(&p512, 1, Some(&mut sess), &empty, &LogitsMode::Last, true)
            .unwrap();
        t_std_p512.push(t0.elapsed().as_secs_f64() * 1000.0);

        sess.reset(&ctx);
        let t0 = Instant::now();
        let _ = model
            .forward_to_host_blocking(
                &p128,
                1,
                Some(&mut sess),
                &drowse_hooks,
                &LogitsMode::Last,
                true,
            )
            .unwrap();
        t_drowse_p128.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t0 = Instant::now();
        let mut dt = seed[0];
        for _ in 0..16 {
            let (r, _) = model
                .sample_next_blocking(&[dt], Some(&mut sess), &dec_hooks, Some(&prep), params)
                .unwrap();
            dt = r.token_id;
        }
        t_drowse_dec.push(t0.elapsed().as_secs_f64() * 1000.0 / 16.0);

        let t0 = Instant::now();
        let _ = model
            .lens_read_blocking(last_resid, 1, None, 10, &probes)
            .unwrap();
        t_lens.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t0 = Instant::now();
        let _ = model
            .lens_read_layers_blocking(&all_layer_resids, n_layers, &[], 5, &probes, Some(10))
            .unwrap();
        t_lens_layers.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t0 = Instant::now();
        let _ = pollster::block_on(model.head_weights_async(attn_layer, &[0, 1])).unwrap();
        t_hw.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let p128_m = median3(t_std_p128);
    let p512_m = median3(t_std_p512);
    let dp128_m = median3(t_drowse_p128);
    let ddec_m = median3(t_drowse_dec);
    let lens_m = median3(t_lens);
    let lrl_m = median3(t_lens_layers);
    let hw_m = median3(t_hw);
    println!(
        "SPEED {} | std_p128={p128_m:6.2}ms ({:6.1} tok/s) | std_p512={p512_m:6.2}ms ({:6.1} tok/s) | drowse_p128={dp128_m:6.2}ms ({:6.1} tok/s) | drowse_dec={ddec_m:5.2}ms ({:5.1} tok/s) | lens={lens_m:5.2}ms | lens_layers={lrl_m:5.2}ms | head_w={hw_m:4.2}ms",
        info.model_type,
        128_000.0 / p128_m,
        512_000.0 / p512_m,
        128_000.0 / dp128_m,
        1000.0 / ddec_m,
    );
}
