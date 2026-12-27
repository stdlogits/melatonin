//! Zero-interpretability fast-path execution engine (`fast_path = true`).
//!
//! When enabled on a `LoadedModel`, all interpretability machinery (named site visits, hook
//! runners, activation caches, `StateBank`, `attn.pattern` materialization, and per-op
//! `ComputePass` boundaries) is bypassed in favor of:
//! - **Single-ComputePass fused prefill** with 64×64 register-blocked tiled GEMMs and tiled
//!   FlashAttention (`prefill.rs`).
//! - **Pre-compiled, zero-allocation, single-ComputePass `FastDecodePlan`** cached on `Session`
//!   with fused QKV / Gate+Up+SiLU / Add+Norm / QK-Norm+RoPE+KV / Split-K FlashDecoding /
//!   in-place DeltaNet Conv1D + pure-register recurrence (`plan.rs`).
//! - **GPU-autonomous multi-step greedy decode** running up to `MAX_BATCH_STEPS` consecutive
//!   tokens inside a single `ComputePass`, single `queue.submit`, and single tiny readback!

pub mod plan;
pub mod prefill;
pub mod shaders;

pub use plan::{FastDecodePlan, MAX_BATCH_STEPS};

use std::collections::HashMap;

use crate::cache::Session;
use crate::error::{MelatoninError, Result};
use crate::fast::prefill::{
    FastModelRef, can_fast_prefill_decoder, can_fast_prefill_qwen3, fast_prefill_and_argmax_async,
    fast_prefill_and_sample_async, fast_prefill_tensor_async, fast_prefill_to_host_async,
};
use crate::hooks::{ForwardOutput, HookProgram, HostForwardOutput, LogitsMode};
use crate::model::LoadedModel;
use crate::ops::interp::{SampleParams, SampleResult};
use crate::tensor::{DType, Tensor};

/// Options for high-throughput fast-path generation (`LoadedModel::generate_fast_async`).
#[derive(Debug, Clone)]
pub struct FastGenerateOptions {
    pub max_new_tokens: usize,
    /// `<= 0.0` runs GPU-autonomous multi-step greedy decoding (`MAX_BATCH_STEPS` tokens per submit).
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    /// Optional stop token IDs; generation stops as soon as any ID in this slice is emitted.
    pub eos_token_ids: Vec<u32>,
}

impl Default for FastGenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.0,
            top_k: 64,
            top_p: 1.0,
            seed: 0,
            eos_token_ids: Vec::new(),
        }
    }
}

fn ensure_no_hooks(hooks: &HookProgram) -> Result<()> {
    if !hooks.is_empty() {
        return Err(MelatoninError::InvalidHook(
            "cannot run hooks while fast_path is enabled; call set_fast_path(false) for interpretability"
                .to_owned(),
        ));
    }
    Ok(())
}

fn model_ref(model: &LoadedModel) -> FastModelRef<'_> {
    match model {
        LoadedModel::Qwen3(m) => FastModelRef::Qwen3(m),
        LoadedModel::Decoder(m) => FastModelRef::Decoder(m),
    }
}

fn model_id(model: &LoadedModel) -> u64 {
    match model {
        LoadedModel::Qwen3(m) => m.unique_id,
        LoadedModel::Decoder(m) => m.unique_id,
    }
}

fn can_fast_prefill(model: &LoadedModel) -> bool {
    match model {
        LoadedModel::Qwen3(m) => can_fast_prefill_qwen3(m),
        LoadedModel::Decoder(m) => can_fast_prefill_decoder(m),
    }
}

fn ensure_decode_plan<'s>(
    model: &LoadedModel,
    session: &'s mut Session,
) -> Result<Option<&'s mut FastDecodePlan>> {
    let mid = model_id(model);
    let needs_compile = match &session.fast_decode {
        Some(p) => p.model_id != mid,
        None => true,
    };
    if needs_compile {
        let compiled = match model {
            LoadedModel::Qwen3(m) => FastDecodePlan::compile_qwen3(m, session)?,
            LoadedModel::Decoder(m) => FastDecodePlan::compile_decoder(m, session)?,
        };
        session.fast_decode = compiled.map(Box::new);
    }
    Ok(session.fast_decode.as_deref_mut())
}

/// Fast-path replacement for `LoadedModel::forward_with_logits_async` when `fast_path == true`.
pub(crate) async fn fast_forward_with_logits_async(
    model: &LoadedModel,
    input_ids: &[u32],
    batch_size: usize,
    mut session: Option<&mut Session>,
    hooks: &HookProgram,
    logits_mode: &LogitsMode,
) -> Result<ForwardOutput> {
    ensure_no_hooks(hooks)?;
    model.ctx().check_not_lost()?;

    // B=1, T=1 cached decode -> pre-compiled single-pass FastDecodePlan!
    if batch_size == 1
        && input_ids.len() == 1
        && let Some(s) = session.as_deref_mut()
    {
        if s.pos + 1 > s.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + 1 exceeds session max_seq {}",
                s.pos, s.max_seq
            )));
        }
        let pos = s.pos;
        if let Some(plan) = ensure_decode_plan(model, s)? {
            let need_logits = !matches!(logits_mode, LogitsMode::None)
                && !matches!(logits_mode, LogitsMode::Positions(p) if p.is_empty());
            let logits = if !need_logits {
                plan.run_logits_step_async(model.ops(), input_ids[0], pos, false)
                    .await?;
                Tensor::unpooled(
                    model.ctx(),
                    "fast-logits-empty",
                    vec![1, 0, model.info().vocab_size],
                    DType::F32,
                )
            } else {
                let host = plan
                    .run_logits_step_async(model.ops(), input_ids[0], pos, true)
                    .await?;
                Tensor::from_f32_slice(
                    model.ctx(),
                    "fast-decode-logits",
                    vec![1, 1, model.info().vocab_size],
                    &host,
                )?
            };
            s.pos = pos + 1;
            if pos > 0 {
                s.step += 1;
            }
            return Ok(ForwardOutput {
                logits,
                reads: HashMap::new(),
                gpu_cache: HashMap::new(),
            });
        }
    }

    if can_fast_prefill(model) {
        let logits = fast_prefill_tensor_async(
            model_ref(model),
            input_ids,
            batch_size,
            session,
            logits_mode,
        )
        .await?;
        return Ok(ForwardOutput {
            logits,
            reads: HashMap::new(),
            gpu_cache: HashMap::new(),
        });
    }

    // Exotic architecture fallback (SparseMoE / Gemma 4 PLE / full-width QK-norm) with empty hooks
    match model {
        LoadedModel::Qwen3(m) => {
            m.forward_with_logits_async(input_ids, batch_size, session, hooks, logits_mode)
                .await
        }
        LoadedModel::Decoder(m) => {
            m.forward_with_logits_async(input_ids, batch_size, session, hooks, logits_mode)
                .await
        }
    }
}

/// Fast-path replacement for `LoadedModel::forward_to_host_async` when `fast_path == true`.
pub(crate) async fn fast_forward_to_host_async(
    model: &LoadedModel,
    input_ids: &[u32],
    batch_size: usize,
    mut session: Option<&mut Session>,
    hooks: &HookProgram,
    logits_mode: &LogitsMode,
    read_logits: bool,
) -> Result<HostForwardOutput> {
    ensure_no_hooks(hooks)?;
    model.ctx().check_not_lost()?;

    // B=1, T=1 cached decode -> zero-alloc pre-compiled FastDecodePlan
    if batch_size == 1
        && input_ids.len() == 1
        && let Some(s) = session.as_deref_mut()
    {
        if s.pos + 1 > s.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + 1 exceeds session max_seq {}",
                s.pos, s.max_seq
            )));
        }
        let pos = s.pos;
        if let Some(plan) = ensure_decode_plan(model, s)? {
            let empty_mode = matches!(logits_mode, LogitsMode::None)
                || matches!(logits_mode, LogitsMode::Positions(p) if p.is_empty());
            let want_read = read_logits && !empty_mode;
            let logits = plan
                .run_logits_step_async(model.ops(), input_ids[0], pos, want_read)
                .await?;
            s.pos = pos + 1;
            if pos > 0 {
                s.step += 1;
            }
            let logits_shape = if empty_mode {
                vec![1, 0, model.info().vocab_size]
            } else {
                vec![1, 1, model.info().vocab_size]
            };
            return Ok(HostForwardOutput {
                logits,
                logits_shape,
                reads: HashMap::new(),
                gpu_cache: HashMap::new(),
            });
        }
    }

    if can_fast_prefill(model) {
        let (logits, logits_shape) = fast_prefill_to_host_async(
            model_ref(model),
            input_ids,
            batch_size,
            session,
            logits_mode,
            read_logits,
        )
        .await?;
        return Ok(HostForwardOutput {
            logits,
            logits_shape,
            reads: HashMap::new(),
            gpu_cache: HashMap::new(),
        });
    }

    match model {
        LoadedModel::Qwen3(m) => {
            m.forward_to_host_async(
                input_ids,
                batch_size,
                session,
                hooks,
                logits_mode,
                read_logits,
            )
            .await
        }
        LoadedModel::Decoder(m) => {
            m.forward_to_host_async(
                input_ids,
                batch_size,
                session,
                hooks,
                logits_mode,
                read_logits,
            )
            .await
        }
    }
}

/// Fast-path replacement for `LoadedModel::sample_next_async` when `fast_path == true`.
/// Runs forward + `VOCAB_BLOCK_STATS_TOPK` inside ONE `ComputePass` and ONE `queue.submit`!
pub(crate) async fn fast_sample_next_async(
    model: &LoadedModel,
    input_ids: &[u32],
    mut session: Option<&mut Session>,
    hooks: &HookProgram,
    params: SampleParams,
) -> Result<(SampleResult, ForwardOutput)> {
    ensure_no_hooks(hooks)?;
    model.ctx().check_not_lost()?;

    // B=1, T=1 cached decode -> zero-alloc single-pass forward + GPU sampling in 1 submit!
    if input_ids.len() == 1
        && let Some(s) = session.as_deref_mut()
    {
        if s.pos + 1 > s.max_seq {
            return Err(MelatoninError::ShapeMismatch(format!(
                "sequence length {} + 1 exceeds session max_seq {}",
                s.pos, s.max_seq
            )));
        }
        let pos = s.pos;
        if let Some(plan) = ensure_decode_plan(model, s)? {
            let sample = plan
                .run_sample_step_async(model.ops(), input_ids[0], pos, params)
                .await?;
            s.pos = pos + 1;
            if pos > 0 {
                s.step += 1;
            }
            let empty_logits = Tensor::unpooled(
                model.ctx(),
                "fast-sample-logits-placeholder",
                vec![1, 0, model.info().vocab_size],
                DType::F32,
            );
            return Ok((
                sample,
                ForwardOutput {
                    logits: empty_logits,
                    reads: HashMap::new(),
                    gpu_cache: HashMap::new(),
                },
            ));
        }
    }

    if can_fast_prefill(model) {
        let (sample, logits) =
            fast_prefill_and_sample_async(model_ref(model), input_ids, session, params).await?;
        return Ok((
            sample,
            ForwardOutput {
                logits,
                reads: HashMap::new(),
                gpu_cache: HashMap::new(),
            },
        ));
    }

    let out = match model {
        LoadedModel::Qwen3(m) => {
            m.forward_with_logits_async(input_ids, 1, session, hooks, &LogitsMode::Last)
                .await?
        }
        LoadedModel::Decoder(m) => {
            m.forward_with_logits_async(input_ids, 1, session, hooks, &LogitsMode::Last)
                .await?
        }
    };
    let sample = model.ops().sample_next_async(&out.logits, params).await?;
    Ok((sample, out))
}

/// Fast-path replacement for `LoadedModel::generate_greedy_async` when `fast_path == true`.
/// Uses single-pass FlashAttention prefill + GPU-autonomous multi-step batched decode (up to
/// `MAX_BATCH_STEPS` consecutive decode tokens in ONE `ComputePass` and ONE `queue.submit`!).
pub(crate) async fn fast_generate_greedy_async(
    model: &LoadedModel,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    hooks: &HookProgram,
) -> Result<Vec<u32>> {
    ensure_no_hooks(hooks)?;
    fast_generate_async(
        model,
        prompt_ids,
        None,
        FastGenerateOptions {
            max_new_tokens,
            temperature: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
}

/// Dedicated streaming fast-path generation entrypoint supporting both greedy GPU-autonomous
/// multi-step batching AND temperature/top-k/top-p single-pass sampling, optional reusable
/// `Session`, optional `eos_token_ids`, and optional per-token streaming callback.
pub(crate) async fn fast_generate_async(
    model: &LoadedModel,
    prompt_ids: &[u32],
    mut session: Option<&mut Session>,
    opts: FastGenerateOptions,
    mut on_token: Option<&mut dyn FnMut(u32) -> bool>,
) -> Result<Vec<u32>> {
    model.ctx().check_not_lost()?;
    if prompt_ids.is_empty() {
        return Err(MelatoninError::ShapeMismatch("empty prompt_ids".into()));
    }
    if opts.max_new_tokens == 0 {
        return Ok(Vec::new());
    }

    // Fallback for exotic architectures (SparseMoE / Gemma 4 PLE / full-width QK-norm)
    if !can_fast_prefill(model) {
        let empty = HookProgram::new();
        let mut owned_sess = if session.is_none() {
            Some(model.new_session(1, prompt_ids.len() + opts.max_new_tokens + 1))
        } else {
            None
        };
        let s = match session.as_deref_mut() {
            Some(s) => s,
            None => owned_sess.as_mut().unwrap(),
        };
        let mut generated = Vec::with_capacity(opts.max_new_tokens);
        let mut next_input: Vec<u32> = prompt_ids.to_vec();
        for step in 0..opts.max_new_tokens {
            let params = SampleParams {
                temperature: opts.temperature,
                top_k: opts.top_k,
                top_p: opts.top_p,
                seed: opts.seed.wrapping_add(step as u64),
                return_top_k: 1,
            };
            let out = match model {
                LoadedModel::Qwen3(m) => {
                    m.forward_with_logits_async(&next_input, 1, Some(s), &empty, &LogitsMode::Last)
                        .await?
                }
                LoadedModel::Decoder(m) => {
                    m.forward_with_logits_async(&next_input, 1, Some(s), &empty, &LogitsMode::Last)
                        .await?
                }
            };
            let tok = model
                .ops()
                .sample_next_async(&out.logits, params)
                .await?
                .token_id;
            generated.push(tok);
            let hit_eos = opts.eos_token_ids.contains(&tok);
            if let Some(cb) = on_token.as_deref_mut()
                && !cb(tok)
            {
                break;
            }
            if hit_eos {
                break;
            }
            next_input = vec![tok];
        }
        if let Some(mut os) = owned_sess {
            os.destroy_buffers();
        }
        return Ok(generated);
    }

    let caller_provided_session = session.is_some();
    let mut owned_sess = if !caller_provided_session {
        Some(model.new_session(1, prompt_ids.len() + opts.max_new_tokens + 1))
    } else {
        None
    };
    let active_sess = match session {
        Some(s) => s,
        None => owned_sess.as_mut().unwrap(),
    };

    let mut generated = Vec::with_capacity(opts.max_new_tokens);
    let greedy = opts.temperature <= 0.0;

    // 1. Single-pass FlashAttention Prefill (+ fused argmax or sampling for token 0!)
    let first_tok = if greedy {
        fast_prefill_and_argmax_async(model_ref(model), prompt_ids, active_sess).await?
    } else {
        let params = SampleParams {
            temperature: opts.temperature,
            top_k: opts.top_k,
            top_p: opts.top_p,
            seed: opts.seed,
            return_top_k: 1,
        };
        let (sr, _logits) =
            fast_prefill_and_sample_async(model_ref(model), prompt_ids, Some(active_sess), params)
                .await?;
        sr.token_id
    };

    generated.push(first_tok);
    let mut stopped = opts.eos_token_ids.contains(&first_tok);
    if let Some(cb) = on_token.as_deref_mut()
        && !cb(first_tok)
    {
        stopped = true;
    }

    // 2. Decode loop using pre-compiled zero-allocation single-ComputePass FastDecodePlan
    if !stopped && opts.max_new_tokens > 1 {
        let mut last_tok = first_tok;
        let remaining_total = opts.max_new_tokens - 1;

        if greedy && on_token.is_none() {
            // GPU-autonomous multi-step greedy batching!
            // Up to MAX_BATCH_STEPS consecutive tokens run inside ONE ComputePass + ONE submit!
            let has_recurrent = active_sess
                .layers
                .iter()
                .any(|l| matches!(l, crate::cache::LayerCache::Recurrent(_)));
            let reusing_recurrent_with_eos =
                caller_provided_session && !opts.eos_token_ids.is_empty() && has_recurrent;
            let batch_cap = if reusing_recurrent_with_eos {
                1
            } else if opts.eos_token_ids.is_empty() {
                MAX_BATCH_STEPS
            } else {
                4.min(MAX_BATCH_STEPS)
            };
            let mut produced = 0usize;
            while produced < remaining_total {
                let base_pos = active_sess.pos;
                if base_pos >= active_sess.max_seq {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "sequence length {} + 1 exceeds session max_seq {}",
                        base_pos, active_sess.max_seq
                    )));
                }
                let max_fit = active_sess.max_seq - base_pos;
                let batch_n = if opts.eos_token_ids.is_empty() {
                    let want = (remaining_total - produced).min(batch_cap);
                    if base_pos + want > active_sess.max_seq {
                        return Err(MelatoninError::ShapeMismatch(format!(
                            "sequence length {} + {} exceeds session max_seq {}",
                            base_pos, want, active_sess.max_seq
                        )));
                    }
                    want
                } else {
                    (remaining_total - produced).min(batch_cap).min(max_fit)
                };
                let plan = ensure_decode_plan(model, active_sess)?.ok_or_else(|| {
                    MelatoninError::Unsupported("FastDecodePlan unavailable".into())
                })?;
                let batch_toks = plan
                    .run_greedy_batch_async(model.ctx(), last_tok, base_pos, batch_n)
                    .await?;

                let mut accepted = 0usize;
                let mut hit_eos = false;
                for &tok in &batch_toks {
                    generated.push(tok);
                    last_tok = tok;
                    produced += 1;
                    accepted += 1;
                    if opts.eos_token_ids.contains(&tok) {
                        hit_eos = true;
                        break;
                    }
                }
                active_sess.pos = base_pos + accepted;
                active_sess.step += accepted;
                if hit_eos {
                    break;
                }
            }
        } else if greedy {
            // Streaming greedy with per-token callback: 1-step GPU argmax (4-byte readback, 0 allocs)
            for _ in 0..remaining_total {
                let pos = active_sess.pos;
                if pos + 1 > active_sess.max_seq {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "sequence length {} + 1 exceeds session max_seq {}",
                        pos, active_sess.max_seq
                    )));
                }
                let plan = ensure_decode_plan(model, active_sess)?.ok_or_else(|| {
                    MelatoninError::Unsupported("FastDecodePlan unavailable".into())
                })?;
                let tok = plan
                    .run_greedy_batch_async(model.ctx(), last_tok, pos, 1)
                    .await?[0];
                active_sess.pos = pos + 1;
                active_sess.step += 1;
                generated.push(tok);
                last_tok = tok;
                let hit_eos = opts.eos_token_ids.contains(&tok);
                if let Some(cb) = on_token.as_deref_mut()
                    && !cb(tok)
                {
                    break;
                }
                if hit_eos {
                    break;
                }
            }
        } else {
            // Sampled decode (temperature > 0): 1-pass forward + exact GPU VOCAB_BLOCK_STATS_TOPK
            for step in 1..opts.max_new_tokens {
                let pos = active_sess.pos;
                if pos + 1 > active_sess.max_seq {
                    return Err(MelatoninError::ShapeMismatch(format!(
                        "sequence length {} + 1 exceeds session max_seq {}",
                        pos, active_sess.max_seq
                    )));
                }
                let params = SampleParams {
                    temperature: opts.temperature,
                    top_k: opts.top_k,
                    top_p: opts.top_p,
                    seed: opts.seed.wrapping_add(step as u64),
                    return_top_k: 1,
                };
                let plan = ensure_decode_plan(model, active_sess)?.ok_or_else(|| {
                    MelatoninError::Unsupported("FastDecodePlan unavailable".into())
                })?;
                let sr = plan
                    .run_sample_step_async(model.ops(), last_tok, pos, params)
                    .await?;
                active_sess.pos = pos + 1;
                active_sess.step += 1;
                let tok = sr.token_id;
                generated.push(tok);
                last_tok = tok;
                let hit_eos = opts.eos_token_ids.contains(&tok);
                if let Some(cb) = on_token.as_deref_mut()
                    && !cb(tok)
                {
                    break;
                }
                if hit_eos {
                    break;
                }
            }
        }
    }

    if let Some(mut os) = owned_sess {
        os.destroy_buffers();
    }
    Ok(generated)
}
