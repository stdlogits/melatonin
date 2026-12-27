//! Parity & wall-clock speed benchmark comparing standard (`fast_path = false`) vs
//! fast-path (`fast_path = true`) across prefill-128, prefill-512, `sample_next` decode,
//! and `generate_greedy` on real HuggingFace / MLC checkpoints.

use std::time::Instant;

use melatonin_core::{
    FastGenerateOptions, GpuContext, HookProgram, LoadedModel, LogitsMode, SampleParams,
    WeightDtype,
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: bench_fast <checkpoint_dir> [f16|f32|q4f32]");
        std::process::exit(1);
    }
    let dir = &args[1];
    let dtype = match args.get(2).map(String::as_str).unwrap_or("f16") {
        "f32" => WeightDtype::F32,
        "q4f32" => WeightDtype::Q4F32,
        _ => WeightDtype::F16,
    };

    let ctx = GpuContext::new_blocking().expect("gpu init");
    println!(
        "Adapter: {} | subgroups={} ({}..{}) | f16={}",
        ctx.adapter_name,
        ctx.has_subgroups,
        ctx.subgroup_min_size,
        ctx.subgroup_max_size,
        ctx.has_shader_f16
    );
    let model = LoadedModel::load_dir_with_dtype(ctx.clone(), dir, dtype).expect("load model");
    let info = model.info();
    println!(
        "Model: {} | L={} D={} H={}/{} Dh={} V={} | weights={:.1} MB",
        info.model_type,
        info.num_layers,
        info.hidden_size,
        info.num_attention_heads,
        info.num_key_value_heads,
        info.head_dim,
        info.vocab_size,
        model.weight_bytes() as f64 / (1024.0 * 1024.0),
    );

    let hooks = HookProgram::new();
    let prompt_short: Vec<u32> = (10..42).map(|x| x % info.vocab_size as u32).collect();
    let prompt_128: Vec<u32> = (0..128)
        .map(|i| ((i * 37 + 13) % info.vocab_size) as u32)
        .collect();
    let prompt_512: Vec<u32> = (0..512)
        .map(|i| ((i * 53 + 7) % info.vocab_size) as u32)
        .collect();

    // 1. Parity check: Prefill logits + 16-step decode logits + 32-token greedy generation
    model.set_fast_path(false);
    let mut s_std = model.new_session(1, 256);
    let out_std = model
        .forward_to_host_blocking(
            &prompt_short,
            1,
            Some(&mut s_std),
            &hooks,
            &LogitsMode::Last,
            true,
        )
        .expect("std prefill");
    let mut s_std_step_tok = out_std
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut std_step_logits = Vec::new();
    for _ in 0..8 {
        let o = model
            .forward_to_host_blocking(
                &[s_std_step_tok],
                1,
                Some(&mut s_std),
                &hooks,
                &LogitsMode::Last,
                true,
            )
            .expect("std step");
        s_std_step_tok = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        std_step_logits.push(o.logits);
    }
    s_std.destroy_buffers();
    let greedy_std = model
        .generate_greedy_blocking(&prompt_short, 32, &hooks)
        .expect("std greedy");

    model.set_fast_path(true);
    let mut s_fast = model.new_session(1, 256);
    let out_fast = model
        .forward_to_host_blocking(
            &prompt_short,
            1,
            Some(&mut s_fast),
            &hooks,
            &LogitsMode::Last,
            true,
        )
        .expect("fast prefill");
    let prefill_cos = cosine_sim(&out_std.logits, &out_fast.logits);
    let prefill_max = max_abs(&out_std.logits, &out_fast.logits);

    let mut s_fast_step_tok = out_fast
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut worst_dec_cos = 1.0f64;
    let mut worst_dec_max = 0.0f32;
    for expected in &std_step_logits {
        let o = model
            .forward_to_host_blocking(
                &[s_fast_step_tok],
                1,
                Some(&mut s_fast),
                &hooks,
                &LogitsMode::Last,
                true,
            )
            .expect("fast step");
        worst_dec_cos = worst_dec_cos.min(cosine_sim(expected, &o.logits));
        worst_dec_max = worst_dec_max.max(max_abs(expected, &o.logits));
        s_fast_step_tok = o
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
    }
    s_fast.destroy_buffers();
    let greedy_fast = model
        .generate_greedy_blocking(&prompt_short, 32, &hooks)
        .expect("fast greedy");

    let exact_match = greedy_std == greedy_fast;
    println!(
        "PARITY: prefill cos={prefill_cos:.8} max_abs={prefill_max:.5} | decode(8) min_cos={worst_dec_cos:.8} max_abs={worst_dec_max:.5} | greedy32_exact={exact_match}"
    );
    if !exact_match {
        println!("  std : {:?}", &greedy_std[..16]);
        println!("  fast: {:?}", &greedy_fast[..16]);
    }

    // 2. Benchmark BOTH modes (warmup + measured)
    for (label, fast) in [("STD (fast=false)", false), ("FAST (fast=true)", true)] {
        model.set_fast_path(fast);
        let mut sess = model.new_session(1, 768);

        // Warmup p128 + decode
        let _ = model
            .forward_to_host_blocking(
                &prompt_128,
                1,
                Some(&mut sess),
                &hooks,
                &LogitsMode::Last,
                true,
            )
            .unwrap();
        let params = SampleParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
            return_top_k: 4,
        };
        let mut tok = 1u32;
        for _ in 0..4 {
            tok = model
                .sample_next_blocking(&[tok], Some(&mut sess), &hooks, None, params)
                .unwrap()
                .0
                .token_id;
        }

        // Measure Prefill-128 (median of 3)
        let mut p128_ms = Vec::new();
        for _ in 0..3 {
            sess.reset(&ctx);
            let t0 = Instant::now();
            let _ = model
                .forward_to_host_blocking(
                    &prompt_128,
                    1,
                    Some(&mut sess),
                    &hooks,
                    &LogitsMode::Last,
                    true,
                )
                .unwrap();
            p128_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        p128_ms.sort_by(f64::total_cmp);
        let p128 = p128_ms[1];

        // Measure Decode sample_next (32 tokens starting at pos=128)
        let t0 = Instant::now();
        for _ in 0..32 {
            tok = model
                .sample_next_blocking(&[tok], Some(&mut sess), &hooks, None, params)
                .unwrap()
                .0
                .token_id;
        }
        let dec_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 32.0;

        // Measure Prefill-512 (median of 3)
        let mut p512_ms = Vec::new();
        for _ in 0..3 {
            sess.reset(&ctx);
            let t0 = Instant::now();
            let _ = model
                .forward_to_host_blocking(
                    &prompt_512,
                    1,
                    Some(&mut sess),
                    &hooks,
                    &LogitsMode::Last,
                    true,
                )
                .unwrap();
            p512_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        p512_ms.sort_by(f64::total_cmp);
        let p512 = p512_ms[1];
        sess.destroy_buffers();

        // Measure generate_greedy (32 tokens from 32-tok prompt, median of 3 after warmup)
        let _ = model
            .generate_greedy_blocking(&prompt_short, 32, &hooks)
            .unwrap();
        let mut gg_ms = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let _ = model
                .generate_greedy_blocking(&prompt_short, 32, &hooks)
                .unwrap();
            gg_ms.push((t0.elapsed().as_secs_f64() * 1000.0) / 32.0);
        }
        gg_ms.sort_by(f64::total_cmp);
        let gg = gg_ms[1];

        let persist_str = if fast {
            let mut ps = model.new_session(1, 512);
            let opts = FastGenerateOptions {
                max_new_tokens: 64,
                temperature: 0.0,
                ..Default::default()
            };
            // Warmup (compiles FastDecodePlan once)
            let _ = model
                .generate_fast_blocking(&prompt_short, Some(&mut ps), opts.clone())
                .unwrap();
            let mut pf_ms = Vec::new();
            for _ in 0..3 {
                ps.reset(&ctx);
                let t0 = Instant::now();
                let _ = model
                    .generate_fast_blocking(&prompt_short, Some(&mut ps), opts.clone())
                    .unwrap();
                pf_ms.push((t0.elapsed().as_secs_f64() * 1000.0) / 64.0);
            }
            pf_ms.sort_by(f64::total_cmp);
            // Also pure 64-tok decode after prefill (excludes prompt prefill!)
            ps.reset(&ctx);
            let _ = model
                .forward_to_host_blocking(
                    &prompt_short,
                    1,
                    Some(&mut ps),
                    &hooks,
                    &LogitsMode::None,
                    false,
                )
                .unwrap();
            let t0 = Instant::now();
            let _ = model
                .generate_fast_blocking(&[1u32], Some(&mut ps), opts)
                .unwrap();
            let pure_dec = (t0.elapsed().as_secs_f64() * 1000.0) / 64.0;
            ps.destroy_buffers();
            format!(
                " | persist64={:.2}ms ({:.1} tok/s) | pure_batch_dec={:.2}ms ({:.1} tok/s)",
                pf_ms[1],
                1000.0 / pf_ms[1],
                pure_dec,
                1000.0 / pure_dec,
            )
        } else {
            String::new()
        };

        println!(
            "{label:17} | p128={p128:6.2}ms ({:7.1} tok/s) | p512={p512:7.2}ms ({:7.1} tok/s) | sample_dec={dec_ms:5.2}ms ({:5.1} tok/s) | greedy32={gg:5.2}ms ({:5.1} tok/s){persist_str}",
            128_000.0 / p128,
            512_000.0 / p512,
            1000.0 / dec_ms,
            1000.0 / gg,
        );
        // Optional per-kernel GPU timestamp breakdown for fast mode
        if fast && model.ops().profiler.is_supported() {
            let mut ps = model.new_session(1, 768);
            let _ = model
                .forward_to_host_blocking(
                    &prompt_512,
                    1,
                    Some(&mut ps),
                    &hooks,
                    &LogitsMode::Last,
                    true,
                )
                .unwrap();
            let _ = model
                .sample_next_blocking(&[1u32], Some(&mut ps), &hooks, None, params)
                .unwrap();

            model.ops().profiler.start().unwrap();
            let _ = model
                .sample_next_blocking(&[2u32], Some(&mut ps), &hooks, None, params)
                .unwrap();
            let (dec_prof, dec_tot_us, _) = model.ops().profiler.finish_blocking(&ctx).unwrap();
            let dec_tot = dec_tot_us / 1000.0;
            println!("  [GPU TIMESTAMPS fast decode total={dec_tot:.2}ms]");
            for e in dec_prof.iter().take(12) {
                println!(
                    "    {:28} calls={:3}  {:6.2}ms ({:5.1}%)",
                    e.label,
                    e.calls,
                    e.total_us / 1000.0,
                    e.total_us / (dec_tot * 10.0),
                );
            }

            ps.reset(&ctx);
            model.ops().profiler.start().unwrap();
            let _ = model
                .forward_to_host_blocking(
                    &prompt_512,
                    1,
                    Some(&mut ps),
                    &hooks,
                    &LogitsMode::Last,
                    true,
                )
                .unwrap();
            let (p512_prof, p512_tot_us, _) = model.ops().profiler.finish_blocking(&ctx).unwrap();
            let p512_tot = p512_tot_us / 1000.0;
            println!("  [GPU TIMESTAMPS fast p512   total={p512_tot:.2}ms]");
            for e in p512_prof.iter().take(12) {
                println!(
                    "    {:28} calls={:3}  {:6.2}ms ({:5.1}%)",
                    e.label,
                    e.calls,
                    e.total_us / 1000.0,
                    e.total_us / (p512_tot * 10.0),
                );
            }
            ps.destroy_buffers();
        }
    }
}
