# Changelog

All notable changes to `melatonin` (`melatonin-core`, `melatonin-py`, `melatonin-wasm`, and `@stdlogits/melatonin`) are documented in this file.

## [Unreleased]

### Added
- `lensReadLayers` and `sLensFootprint` take `rowTokenIds`, each row's own tokens (1 to 9), and return their probability or footprint and their rank, the number of tokens scoring strictly higher, computed on the GPU from the scores the top k ranks.
- **Sprout** (`stdlogits/sprout-1.1`, `model_type: "sprout"`): bilinear attention and bilinear Gated DeltaNet, and a residual that is routed. It runs hooked and on the fast path, prefill and decode, in f32, f16 and 4 bits. New sites: `route_pre`, `route_mid`, `route_final`, `resid_final`, `cell_mid` and `attn.q_map` (`DESIGN.md` §3.2, §3.3).
- `head_weights` returns each head's bilinear map as `qk_map` (`qkMap` in JS) where the model has one.
- Olmicro on the fast path: its embedding norm, the norms behind its sublayers, its gated attention and a DeltaNet layer whose value heads are wider than its key heads.
- Olmicro and Sprout load from 4-bit MLC shards. A matrix the shards keep in f16 or f32 stays in f16 on the GPU.
- `neuron_read_dots` / `model.neuronReadDots`: `vectors [m, d]` dotted with the gate and up rows of selected MLP neurons on the GPU, each row optionally taken as the norm before the MLP reads it (gain, centring) and at unit length. drowse.ai's search for the neurons that fire on a word read both weights of every layer back to do this.
- **Lens bundles (`LensBundle` in Rust, Python and JS).** Reads `stdlogits.lens.v1` safetensors bundles and applies rslens' Canonical Readout Law in f64 on the CPU: `r_write`, `r_read`, `s_read` and `s_write` matrices per (point, layer), the two vocabulary Grams, and each matrix as a resident `LensMatrix` for `lens_read_layers` or `s_lens_footprint`. BAR and `basis` bundles are refused.
  - `tests/test_lens_bundle_parity.py` compares against `rslens`, and passes with 1.1.0 and 1.1.1. With the same Grams the largest relative Frobenius differences are 1.5e-11 (`r_write`), 4.3e-7 (`r_read`), 4e-12 (`s_read`) and 3.9e-6 (`s_write`, from `rslens`' f32 product).

### Changed
- In the browser, `MelatoninModel.load` uploads a matrix larger than 8 MiB in blocks of rows (`Matrix::unwritten`, `Matrix::write_rows`). wasm32 memory never shrinks, and a model's embedding used to pass through it whole: with Gemma 3 270M the page's process took 1,625 MB while loading and kept 1,240 MB; it takes 416 MB and keeps 359 MB. The weights and the logits are the same bit for bit.
- The packed f16 GEMV and GEMM and the DeltaNet kernels are faster.

### Fixed
- An S-lens footprint of a model that norms its embeddings (Olmicro) reads each token's row through that norm, as the model does.
- In the browser, dropping a session or a prepared hook program destroys its GPU buffers.
- Natively, flushing evicted pool buffers no longer destroys one another thread is still encoding with, which dropped that submit and left zeros.
- `generate_greedy` destroys its session and hook buffers.
- Python `head_weights` shapes `q` and `k` by `key_dim`, so DeltaNet layers no longer fail.
- An out-of-memory error is reported by one failed call rather than by every later one.
- The buffer pool keeps only the latest 8 attention-pattern sizes, so decoding no longer keeps one per sequence length.

## [0.5.5] - 2026-12-26

### Added
- **Zero-interpretability fast path (`fastPath: true` / `model.generateFast`)** and **WASM SIMD128 CPU fallback (`backend: "auto" | "cpu"`)** for cross-browser and mobile chat/search workloads:
  - `initMelatonin()` (no arguments or WASM URL) preserves strict WebGPU initialization; passing `{ backend: "auto" }` or `{ fastPath: true }` enables automatic WASM SIMD128 CPU fallback when `navigator.gpu` is unavailable.
  - Pre-compiled `FastDecodePlan` with zero-barrier, zero-shared-memory norm-prologue GEMVs, 2×16-lane sub-warp & GQA-2 Split-K FlashDecode, unrolled 4-scalar Conv1D, and GPU-autonomous persistent greedy batching (`generateFast`).
- **GPU OV & head-write primitives**: `ovWeights`, `ovWriteDots`, `headWriteGrams`, and position-sliced `attn.pattern` hook reads.

### Changed
- **Major speedups in full Interpretability Mode (`fastPath: false`, default for `drowse.ai`)**:
  - Single-`ComputePass` command batching (`BatchedDispatch`) across all `ops/*` kernels and deferred read-only hook staging copies (`<= 4 MiB`), eliminating hundreds of per-op compute-pass boundaries while keeping every hook read, steering edit, ablation, and custom WGSL pass exact.
  - Hook-aware fused kernels (out-of-place `add+norm`, fused `Q+K+V` GEMV & `64×128×32` tiled GEMM, fused `Gate+Up+Act` GEMV & `64×64×32` tiled GEMM, fused `qk_norm+rope+kv`, FlashDecode, and unrolled 128-thread XOR-swizzled FlashAttention-2 prefill whenever `attn.pattern` is not hooked).
  - Subgroup-32 vocab stats/top-k, logit-lens matvec & multi-layer aggregate kernels, and single-submit batched `gather_matrix_batch_async` for `headWeights`, `neuronWeights`, and `lensReadLayers`.
  - WebGPU buffer-leak fixes (pooled uniform arenas and explicit buffer destruction on drop).
  - Every shader stays within baseline mobile WebGPU limits (`<= 256` threads/workgroup, `<= 16 KiB` shared memory, `<= 8` storage buffers/stage, workgroup-uniform subgroups) with portable core-WGSL fallbacks.

## [0.5.4] - 2026-12-15

### Fixed
- **An S-lens footprint masks each score with one bit test.** `s_lens_footprint`'s affine pass compared every score with every masked id, so a read cost rows × vocabulary × masked ids comparisons. The mask is now one bit per vocabulary id, built once per call from `mask_ids` (ids past the vocabulary are still ignored); the API is unchanged.
  - drowse.ai's token anatomy ranks its S-lens reads through `sLensFootprint`. On Gemma 3 1B (262,144 tokens; Apple M5 Max, headless Chromium), a 104-row footprint (k = 4) took 11.1 s on v0.5.3. On v0.5.4 the whole read takes 16–20 ms, `Σ_E u` included (through `lens_transport`), against 1.9–2.3 s for drowse.ai's earlier host ranking. Every row keeps its top ids and their order, and the scores agree to 1.4e-6.
  - A GPU test covers a mask across vocabulary shards, an id past the vocabulary and a masked probe, against an f64 reference.

## [0.5.3] - 2026-12-15

### Added
- **Head write dots on the GPU (`head_write_dots` / `model.headWriteDots`).** `vectors [m, d]` dotted with each selected softmax-attention head's `head_dim` columns of `o_proj` → `[m, n·head_dim]`. It runs the column-dot kernel of `neuron_write_dots`, so nothing is read back but the dots. Its values equal a host product over `head_weights(..).o` to f32 rounding.
  - drowse.ai's token anatomy computes each head's contribution `r · Σ_j ((g ⊙ γ)ᵀ W_O)[h·hd + j] · z[h·hd + j]` at every layer. Through `headWeights` that read back q, k, v and o for every head of every layer, then summed on the host; on Gemma 3 4B that stage took 2.8 s. Through `headWriteDots` it takes 0.11 s.
- **Lens transport on the GPU (`lens_transport` / `model.lensTransport`).** Rows `[c, m, d]` through `c` resident lens matrices (or identity) in one submission and one readback: `x @ M`, or with `transpose` `x @ Mᵀ` (the orientation `lensRead` applies).
  - `x @ Mᵀ` runs the linear kernels (GEMV up to 4 rows, tiled GEMM above).
  - `x @ M` reads `M` by columns through the column-dot kernel, which gained per-dispatch vector and output offsets.
  - Neither orientation copies or transposes a matrix. A transport larger than one storage binding runs in several passes (`Ops::lens_transport_in_passes_async`).
  - drowse.ai held its lens layers on the host and sent each 26 MB matrix back to the GPU for every one-row product, transposing it on the host first for an R read. Its token anatomy ran 135 of those (8.9 s on Gemma 3 4B) plus 136 single-row readouts (1.0 s). With the matrices resident and every read in one transport and one readout, a steady anatomy takes 0.74–0.90 s rather than 13.2–13.8 s, and the first 10.0 s rather than 24.3 s (RTX 4090, headless Chromium on Vulkan).
  - On the same rows, the transports agree with an f64 product to a median 8.0e-8 of each row's largest entry (worst 4.0e-6), against 6.5e-7 (worst 1.0e-5) for the old host-side path. Every read keeps its top-k tokens and every layer keeps its unit ranking.

### Changed
- A `LensMatrix`'s last holder destroys its planes on drop, so a lens freed in a browser leaves the GPU at once instead of at garbage collection.
- `neuron_write_dots` reports device loss as a `MelatoninGpuError`, as the other GPU calls do.

### Fixed
- The wasm build no longer warns about an unused `OwnedBuffer` import in the pass profiler.

## [0.5.2] - 2026-12-15

### Added
- **Neuron write dots on the GPU (`neuron_write_dots` / `model.neuronWriteDots`).** `vectors [m, d] · down_proj[:, ids]` for selected MLP neurons at one layer, computed where the weight lives: no weight is read back, and the result is one `[m, n]` readback. It covers dense gated and ungated MLPs and MoE layers (routed neuron `e·I + i` from the stacked `[E, D, I]` projection, then the shared expert's), over f32, packed f16 and MLC `q4f32_1` weights, row-sharded or not. Its values equal a host product over `neuron_weights(..).down` to f32 rounding (`ops::interp::matrix_col_dots_async` is the same op on any `Matrix`).
  - drowse.ai's token anatomy computes each neuron's contribution `act_n · (g ⊙ γ) · W_down[:, n]` over every neuron of every layer. Through `neuronWeights` that meant gathering gate, up and down for all 10,240 neurons of each of Gemma 3 4B's 34 layers, reading them back and uploading `down` again for the product. On an RTX 4090 (headless Chromium, Vulkan) that stage took 17.0 s of a 30.5 s anatomy. Through `neuronWriteDots` it takes 0.14 s, and the anatomy 13.5 s. The contributions match the old path to within 2.5e-6 of each layer's largest, and every layer ranks its neurons the same way.
  - The kernel (`MATRIX_COL_DOTS_WGSL`) gives each workgroup 32 ids for one vector, splits the rows into 8 slices per id and sums them in workgroup memory, so a warp reads 32 neighbouring columns of a row at a time. Each row shard of the weight accumulates into a cleared output in the same submission.

## [0.5.1] - 2026-12-15

### Fixed
- **Browser memory: one-off GPU buffers are destroyed when dropped.** wgpu's WebGPU backend drops a `GPUBuffer` without calling `destroy()`, so in the browser every one-off buffer kept its memory until the page's garbage collector ran. A run of weight gathers piled dead staging into Chromium's GPU process: one token-anatomy call on Gemma 3 4B (`neuronWeights` over every neuron of 34 layers, in 2,048-neuron chunks) took it from 3 GB to 41–45 GB, with the renderer at 19 GB, before a collection freed it. Now:
  - `create_staging_read_buffer` returns an `OwnedBuffer`, which destroys its buffer on drop. Every one-off readback (gathers, tensor reads, top-k, the per-step argmax) frees its staging once read, and `StagingPool` destroys the buffers it does not keep.
  - `Tensor::destroy_transient` destroys an unpooled tensor's buffer when its work is done and no other handle holds it. `run_custom_wgsl` uses it for its input, and the matrix row and column gathers for their id lists.
  - The same anatomy call now peaks at 4.0 GB in the GPU process and 6.8 GB in the renderer, and runs 52 → 42 s on an RTX 4090 (headless Chromium, Vulkan).
- Storage-pool overflow and uniform arenas still drop without `destroy()`. They can be dropped after recording and before their command buffer is submitted, which wgpu-core allows today; destroying them there would fail that submit.

## [0.5.0] - 2026-12-15

### Added
- **Multi-layer GPU lens read with optional fused full-vocabulary aggregate (`lens_read_layers` / `model.lensReadLayers`):**
  - Accepts `[L, d_model]` residual rows and per-layer resident `LensMatrix` handles (either a single stacked handle or an array of per-layer handles with optional `None`/identity slots).
  - Projects all `L` layers (`LENS_MATVEC_ROW_WGSL`), applies `final_norm` once, runs a single batched `[L, d] @ lm_head^T` GEMM (reading `lm_head` once instead of `L` times), and reduces exact per-layer `logsumexp`, top-`k` probabilities, and probe token probabilities.
  - When `aggregateTopW` / `aggregate_top_w` (`1..=256`) is set, computes the exact full-vocabulary aggregate `strength(v) = mean_l p_l(v)` and gathers `[w, L]` per-layer probabilities for every winning token in the **same single GPU submission and single readback** (`~21 KiB` readback for 26 layers on Gemma 3 1B), eliminating host two-pass certificates.
- **Encoder-only SAE (`createSae` without `wDec` / `create_sae(..., w_dec=None)`):**
  - `SaeWeights.w_dec` is now optional; omitting it roughly halves SAE GPU memory while keeping `encode`, `encodeTopK`, and `b_dec` centering (`subtractBDec`) bit-identical.
  - Added `hasDecoder` / `has_decoder` and `byteSize` / `byte_size` properties; calling `decode` on an encoder-only SAE returns a clear `Unsupported` error.
- **Packed pooled readback staging (`StagingPool`, `StagingArena`, `HostForwardOutput`, `forward_to_host_*` / `forward_prepared_to_host_*`):**
  - Coalesces all hook reads and optional host logits readback into a single reusable `MAP_READ` staging buffer, single `CommandEncoder`, single `queue.submit`, and single `map_async`.

### Changed
- **Zero-compute direct copy fast path for contiguous read/cache slices:** `HookRunner::exec_read` (`ReadSpec::Full`), `visit_remapped_positions`, and `exec_cache_to_gpu` now use `copy_buffer_to_buffer` at byte offsets for any contiguous position slice (`All`, `Last`, `Range`, single index when `batch == 1`, or `seq_len == 1`), skipping `gather_rows` dispatches and position buffer uploads; `LogitsMode::Last` skips `gather_token_rows` when `seq_len == 1`.
- **Register-cached `O(k)` blockwise top-k (`VOCAB_BLOCK_STATS_TOPK_WGSL`):** Caches up to 8 columns per thread in registers (single global VRAM pass) and tracks picked elements with an 8-bit `alive_mask`, eliminating quadratic `O(k^2)` shared-memory scans (`26× lensRead(topK=256)` drops from `767.2 ms` to `39.1 ms` in headless Chromium).

### Documentation
- Documented `maxAct` scaling on `createSae` / `SaeWeights` (divides post-activation values by `max(maxAct[j], 1e-30)`; omit for raw unnormalized activations).
- Documented `kMatrix` orientation on `sLensFootprint` / `s_lens_footprint` (row-major `[d_embed, d_resid]` applied as `u = (h - neutralMean) @ kMatrix^T`; transpose first if stored as `[d_resid, d_embed]`).
- Added v0.5.0 live-instrument read-path profile (`gemma3-1b` Q4 before/after numbers) to `BENCHMARKS.md`.

## [0.4.3] - 2026-12-14
- Added deterministic offline third-party license notice (`dist/NOTICE`) generated by `scripts/gen_third_party_notice.py` and verified by `scripts/check_wasm_dist.sh`.
- Documented the `WeightDtype::F16` precision split in `DESIGN.md` and API doc comments.

## [0.4.2] - 2026-12-14
- Fixed browser safetensors loading for unmodified `openai-community/gpt2` (`wpe.weight` as 2-D `f32` `Tensor`) and `EleutherAI/pythia-70m` (skipping non-float / static causal mask buffers).
- Added typed `MelatoninGpuError` (`DEVICE_LOST` / `OUT_OF_MEMORY` / `GPU_ERROR`), `deviceLost` promise, `onDeviceLost` / `onOutOfMemory` callbacks, and non-empty `adapterName` / `adapterInfo`.
- Added generic effective norm-gain reads (`normSites` / `normWeights`).
- Added exact device-side radix top-K (`topK` / `forwardTopK`) supporting arbitrary `k` (including `k = 1024+` on 262k vocabularies) with sparse penalties and logit bias.

## [0.4.1] - 2026-12-14
- Matched Hugging Face `tokenizers`'s `AddedVocabulary::extract_and_normalize` semantics in `Tokenizer` (including non-special added tokens, `single_word`, `lstrip`, `rstrip`, `normalized`, and `tokenizer_config.json` merge).

## [0.4.0] - 2026-12-14
- Added direct zero-conversion MLC `q4f32_1` weight loading (`mlc.rs`, `MlcDir`, `WasmWeightBuilder::from_mlc`, `streamMlcWeightsToBuilder`) and dequantizing Q4 GEMV/GEMM/embed/gather kernels, verified against `mlc_q4_torch` across all six `stdlogits/drowse-web-*` checkpoints.

## [0.3.1] - 2026-12-14
- Added browser WASM/JS `runCustomWgsl`, `LogitsMode` (`"all" | "last" | "none" | { positions }`), GPU-resident `LensMatrix` handles, and O(1) `Session::truncate`.

## [0.3.0] - 2026-12-14
- Added persistent declared `state_slots` surviving `Session::reset`, 8 uniform `u32` scalars + `HOOK_FLAG_COLD` in `HookContext`, standalone `run_custom_wgsl`, compact read-only MoE `mlp.act` materialization, and `before_writes` ordering.

## [0.2.0] - 2026-12-14
- Added per-forward `PreparedHookProgram` active masks, `ScaleShiftUnits`, versioned `HookProgram` wire format v1, `CustomWorkgroups::PerRow` + `@binding(4)` positions, and in-place `StateBank` operations.
