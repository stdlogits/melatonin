//! Hardware GPU timestamp profiler (`wgpu::Features::TIMESTAMP_QUERY`) for real checkpoints.
//!
//! Prints per-op GPU execution time breakdowns for prefill (128 & 512 tokens) and decode
//! (1 token at pos=128) on cached `Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-0.8B`, and `google/gemma-3-270m`.
//!
//! Usage:
//!   CARGO_HOME=$PWD/.cargo-home cargo run --release -p melatonin-core --example profile_ops

use std::path::PathBuf;

use melatonin_core::{
    GpuContext, HookProgram, LoadedModel, OpTimingEntry, SampleParams, WeightDtype,
};

fn find_hf_snapshot(repo_id: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let slug = format!("models--{}", repo_id.replace('/', "--"));
    let snaps_dir = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(slug)
        .join("snapshots");
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&snaps_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    entries.pop()
}

fn summarize_kernel_family(label: &str) -> String {
    if let Some(idx) = label.find('(') {
        if label.ends_with("(lm_head)") {
            return label.to_owned();
        }
        return format!("{}(blocks)", &label[..idx]);
    }
    label.to_owned()
}

fn print_profile(title: &str, entries: &[OpTimingEntry], total_us: f64, overflowed: usize) {
    println!(
        "\n--- {title} (total GPU pass time: {:.2} ms, overflowed: {overflowed}) ---",
        total_us / 1000.0
    );

    // Aggregate by kernel family (separating lm_head from block matmuls)
    let mut fam: std::collections::HashMap<String, (usize, f64)> = std::collections::HashMap::new();
    for e in entries {
        let key = summarize_kernel_family(&e.label);
        let slot = fam.entry(key).or_insert((0, 0.0));
        slot.0 += e.calls;
        slot.1 += e.total_us;
    }
    let mut fam_vec: Vec<(String, usize, f64)> =
        fam.into_iter().map(|(k, (c, t))| (k, c, t)).collect();
    fam_vec.sort_by(|a, b| b.2.total_cmp(&a.2));

    println!("  By kernel family:");
    for (label, calls, us) in fam_vec.iter().take(12) {
        let pct = if total_us > 0.0 {
            100.0 * us / total_us
        } else {
            0.0
        };
        println!(
            "    {:<34} calls={:<4}  {:8.2} ms  ({:5.1}%)",
            label,
            calls,
            us / 1000.0,
            pct
        );
    }

    println!("  Top individual op shapes:");
    for e in entries.iter().take(10) {
        let pct = if total_us > 0.0 {
            100.0 * e.total_us / total_us
        } else {
            0.0
        };
        println!(
            "    {:<34} calls={:<4}  {:8.2} ms  ({:5.1}%)",
            e.label,
            e.calls,
            e.total_us / 1000.0,
            pct
        );
    }
}

fn profile_model(repo_id: &str, dtype: WeightDtype, seed_tokens: &[u32]) {
    let Some(snap) = find_hf_snapshot(repo_id) else {
        eprintln!("Skipping {repo_id}: snapshot not found in HF cache");
        return;
    };
    let ctx = GpuContext::new_blocking().expect("init GpuContext");
    if !ctx.has_timestamp_query {
        eprintln!(
            "Device {} does not support TIMESTAMP_QUERY",
            ctx.adapter_name
        );
        return;
    }
    let model = LoadedModel::load_dir_with_dtype(ctx, &snap, dtype).expect("load model");
    let ops = model.ops();
    let empty_hooks = HookProgram::new();
    let sample_params = SampleParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 0,
        return_top_k: 1,
    };

    println!("\n================================================================");
    println!(
        "MODEL: {repo_id} ({dtype:?})  adapter={}",
        model.ctx().adapter_name
    );
    let info = model.info();
    println!(
        "  layers={} hidden={} inter={} vocab={} weight_MB={:.1}",
        info.num_layers,
        info.hidden_size,
        info.intermediate_size,
        info.vocab_size,
        model.weight_bytes() as f64 / (1024.0 * 1024.0)
    );

    let make_prompt =
        |n: usize| -> Vec<u32> { (0..n).map(|i| seed_tokens[i % seed_tokens.len()]).collect() };

    // Warmup prefill + decode
    {
        let mut sess = model.new_session(1, 600);
        let _ = model
            .sample_next_blocking(
                &make_prompt(128),
                Some(&mut sess),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("warmup prefill 128");
        let _ = model
            .sample_next_blocking(
                &[seed_tokens[0]],
                Some(&mut sess),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("warmup decode");
        let mut sess512 = model.new_session(1, 600);
        let _ = model
            .sample_next_blocking(
                &make_prompt(512),
                Some(&mut sess512),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("warmup prefill 512");
    }

    // 1. Profile prefill 128
    {
        let mut sess = model.new_session(1, 600);
        ops.profiler.start().expect("start profiler");
        let _ = model
            .sample_next_blocking(
                &make_prompt(128),
                Some(&mut sess),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("prefill 128");
        let (entries, total_us, ovf) = ops.profiler.finish_blocking(model.ctx()).expect("finish");
        print_profile(
            "Prefill 128 (forward + sample_next)",
            &entries,
            total_us,
            ovf,
        );

        // 2. Profile decode (1 token at pos=128)
        ops.profiler.start().expect("start profiler");
        let _ = model
            .sample_next_blocking(
                &[seed_tokens[0]],
                Some(&mut sess),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("decode 1 @ pos=128");
        let (entries, total_us, ovf) = ops.profiler.finish_blocking(model.ctx()).expect("finish");
        print_profile(
            "Decode 1 token @ pos=128 (forward + sample_next)",
            &entries,
            total_us,
            ovf,
        );
    }

    // 3. Profile prefill 512
    {
        let mut sess = model.new_session(1, 600);
        ops.profiler.start().expect("start profiler");
        let _ = model
            .sample_next_blocking(
                &make_prompt(512),
                Some(&mut sess),
                &empty_hooks,
                None,
                sample_params,
            )
            .expect("prefill 512");
        let (entries, total_us, ovf) = ops.profiler.finish_blocking(model.ctx()).expect("finish");
        print_profile(
            "Prefill 512 (forward + sample_next)",
            &entries,
            total_us,
            ovf,
        );
    }
}

fn main() {
    let dtype = match std::env::args().nth(1).as_deref() {
        Some("f32") => WeightDtype::F32,
        _ => WeightDtype::F16,
    };
    profile_model("Qwen/Qwen3-0.6B", dtype, &[785, 6722, 315, 9625, 374]);
    profile_model("Qwen/Qwen3.5-0.8B", dtype, &[760, 6511, 314, 9338, 369]);
    profile_model(
        "google/gemma-3-270m",
        dtype,
        &[2, 818, 5279, 529, 7001, 563],
    );
}
