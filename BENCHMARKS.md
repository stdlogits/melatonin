# melatonin Baselines (Pre-Optimization)

Baseline measurements recorded on **2026-12-14** before the kernel-optimization pass. All shaders are the unoptimized Phase A–C reference WGSL kernels (`f32` activations and accumulation, packed `f16` weight storage via `unpack2x16float`).

## Environment & Reproduction

- **Machine:** Apple M5 Max, 128 GiB unified memory
- **OS:** macOS 27.3 (Build 26C60)
- **Browser:** Google Chrome for Testing `153.0.8010.12` (headless WebGPU on Metal via Dawn/Tint, `maxStorageBufferBindingSize = 4,294,967,292` bytes)
- **Native backend:** `wgpu 31.0.1` (`naga` -> Metal), Rust `1.100.1`, Python `3.13.18`, Node `v26.14.0`
- **Checkpoints (offline local HF cache, read-only):**
  - `Qwen/Qwen3-0.6B` (28 layers, `d_model=1024`, `d_ff=3072`, `vocab=151,936`, GQA 16Q/8KV)
  - `Qwen/Qwen3.5-0.8B` (24 layers: 18 Gated DeltaNet + 6 gated GQA, `d_model=1024`, `d_ff=3584`, `vocab=248,320`)
  - `google/gemma-3-270m` (18 sandwich-norm layers, `d_model=640`, `d_ff=2048`, `vocab=262,144`, GQA 4Q/1KV, sliding + full attention)

Exact commands to reproduce:

```bash
export CARGO_HOME=$PWD/.cargo-home npm_config_cache=$PWD/.npm-cache

# 1. Verify all 3 real checkpoints in headless Chromium WebGPU vs native Metal & HF transformers
HF_HUB_OFFLINE=1 node tests/browser_real_models.mjs

# 2. Reproduce the side-by-side Browser WebGPU vs Native Metal baseline table (packed f16, or pass `--q4`)
HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs
HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs --q4

# 3. Reproduce the native Metal hardware TIMESTAMP_QUERY per-op GPU timing breakdown (packed f16)
cargo run --release -p melatonin-core --example profile_ops
```

## Real-Checkpoint Browser Verification Summary

Running `HF_HUB_OFFLINE=1 node tests/browser_real_models.mjs` verified all three checkpoints in headless Chromium WebGPU over a local HTTP 206 Range server (`HttpRangeWeightSource`) and over a local in-memory / OPFS-style `Blob.slice` `WeightSource`:

| Model | Weight dtype | HTTP 206 requests | Browser vs Native logits (`max_abs` / `cos`) | Checked sites (`max_abs`) | 32-token greedy vs HF | Second `WeightSource` vs HTTP Range | Tokenizer (4 test strings) |
|---|---|---:|---|---|---|---|---|
| `Qwen/Qwen3-0.6B` | `f16` & `f32` | 626 | `0.000e+0` / `1.00000000` | `0.000e+0` (5 sites) | **Exact match** (`f16` & `f32`) | `InMemoryWeightSource`: `0.000e+0` | 4/4 exact HF IDs & round-trip |
| `Qwen/Qwen3.5-0.8B` | `f16` & `f32` | 674 | `0.000e+0` / `1.00000000` | `0.000e+0` (7 sites incl. `query_key`, `query_read`, `attn.z`) | **Exact match** (`f16` & `f32`) | OPFS-style `Blob.slice`: `0.000e+0` | 4/4 exact HF IDs & round-trip |
| `google/gemma-3-270m` | `f16` & `f32` | 476 | `0.000e+0` / `1.00000000` | `0.000e+0` (5 sites) | **Exact match** (`f16` & `f32`) | `InMemoryWeightSource`: `0.000e+0` | 4/4 exact HF IDs & round-trip (incl. `<0xXX>` byte fallback) |

---

## Side-by-Side Baseline (Packed `f16` Weights)

Methodology (`scripts/bench_real_models.mjs`):
- **Load time:** median of 3 cold loads (`HttpRangeWeightSource` over loopback HTTP 206 and `InMemoryWeightSource` for browser; `SafetensorsDir` mmap for native Metal).
- **Peak GPU memory:** exact GPU storage bytes tracked by `melatonin` after a 512-token prefill with `max_seq = 600` (`weight_bytes + session_cache_bytes + pool_peak_allocated_bytes`, deduplicating tied embeddings), plus native process peak RSS (`ru_maxrss`). Browser GPU-process RSS is not observable via JS WebGPU APIs (and `ps` is blocked inside Seatbelt), so the exact `melatonin`-tracked GPU footprint is the apples-to-apples number.
- **Prefill (128 / 512 tokens):** 1 warmup + median of 5 runs of `sampleNext(prompt, { session, temperature: 0, returnTopK: 1 })` (populates KV/DeltaNet cache and draws the first token on GPU without pulling `[T, V]` logits to host).
- **Decode & hook/lens latency:** starting from a 128-token prefilled context (`pos = 128`), 4 warmup tokens + median of 5 runs × 32 decode tokens:
  - **Plain decode:** `sampleNext([tok], { session, temperature: 0, returnTopK: 1 })`.
  - **+ Prepared drowse hooks:** `PreparedHookProgram` with 1 `resid_post` `add` + 1 rank-4 `projectOut` at 3 layers (`[7, 14, 21]` for Qwen3-0.6B, `[6, 12, 18]` for Qwen3.5-0.8B, `[4, 9, 14]` for Gemma-3-270m; 6 write ops/token, zero payload upload per step).
  - **+ Lens read:** prepared `read` of penultimate `resid_post` (`positions: "last"`) + `lensRead(vec, { topK: 8 })` on every decode token.
  - **+ Both:** the 3-layer drowse steering hooks plus the per-token penultimate `lensRead`.

| Metric (packed `f16`) | `Qwen/Qwen3-0.6B` Browser | `Qwen/Qwen3-0.6B` Native | `Qwen/Qwen3.5-0.8B` Browser | `Qwen/Qwen3.5-0.8B` Native | `google/gemma-3-270m` Browser | `google/gemma-3-270m` Native |
|---|---:|---:|---:|---:|---:|---:|
| **Load time** | 2,288 ms (HTTP) / 803 ms (InMem) | 435 ms (mmap) | 2,356 ms (HTTP) / 814 ms (InMem) | 570 ms (mmap) | 805 ms (HTTP) / 283 ms (InMem) | 210 ms (mmap) |
| **Peak GPU memory (tracked, prefill-512)** | **1,698 MiB** | **1,698 MiB** | **2,207 MiB** | **2,207 MiB** | **1,204 MiB** | **1,204 MiB** |
| &emsp;*Weights / Session cache / Scratch pool* | *1,137 / 131 / 430 MiB* | *1,137 / 131 / 430 MiB* | *1,436 / 33 / 737 MiB* | *1,436 / 33 / 737 MiB* | *511 / 21 / 672 MiB* | *511 / 21 / 672 MiB* |
| **OS peak RSS (process)** | n/a (browser sandbox) | 2,626 MiB | n/a (browser sandbox) | 3,418 MiB | n/a (browser sandbox) | 1,390 MiB |
| **Prefill 128 tok/s** *(median ms)* | **1,693.1 tok/s** *(75.6 ms)* | 418.1 tok/s *(306.2 ms)* | **1,171.1 tok/s** *(109.3 ms)* | 302.4 tok/s *(423.3 ms)* | **3,422.5 tok/s** *(37.4 ms)* | 802.3 tok/s *(159.5 ms)* |
| **Prefill 512 tok/s** *(median ms)* | **1,606.0 tok/s** *(318.8 ms)* | 473.4 tok/s *(1,081.6 ms)* | **1,117.9 tok/s** *(458.0 ms)* | 275.7 tok/s *(1,857.1 ms)* | **3,089.9 tok/s** *(165.7 ms)* | 879.8 tok/s *(581.9 ms)* |
| **Decode tok/s** *(plain, @ pos=128)* | **115.3 tok/s** *(8.68 ms/tok)* | 74.4 tok/s *(13.44 ms/tok)* | **106.9 tok/s** *(9.36 ms/tok)* | 70.9 tok/s *(14.11 ms/tok)* | **157.3 tok/s** *(6.36 ms/tok)* | 95.6 tok/s *(10.46 ms/tok)* |
| **Decode + prepared hooks** *(delta)* | 9.55 ms/tok *(+0.87 ms)* | 13.07 ms/tok *(-0.37 ms)* | 9.71 ms/tok *(+0.35 ms)* | 14.24 ms/tok *(+0.13 ms)* | 6.20 ms/tok *(-0.16 ms)* | 10.46 ms/tok *(+0.00 ms)* |
| **Decode + lens read** *(delta)* | 11.15 ms/tok *(+2.47 ms)* | 15.22 ms/tok *(+1.77 ms)* | 11.98 ms/tok *(+2.63 ms)* | 16.30 ms/tok *(+2.19 ms)* | 7.59 ms/tok *(+1.24 ms)* | 12.33 ms/tok *(+1.88 ms)* |
| **Decode + hooks + lens** *(delta)* | 11.07 ms/tok *(+2.39 ms)* | 14.92 ms/tok *(+1.47 ms)* | 12.13 ms/tok *(+2.78 ms)* | 16.21 ms/tok *(+2.10 ms)* | 8.39 ms/tok *(+2.03 ms)* | 12.09 ms/tok *(+1.63 ms)* |

> **Headline surprise:** Browser WebGPU (Chromium Dawn/Tint -> Metal) is **3.4–4.3× faster on prefill** and **1.5–1.6× faster on decode** than native Metal (`wgpu`/Naga -> Metal) running the exact same WGSL shaders on the exact same M5 Max GPU (see finding #2 below).

---

## Side-by-Side MLC `q4f32_1` Weights (v0.4.0)

Recorded on **2026-12-14** (`HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs --q4`, same M5 Max / macOS 27.3 / Chrome 153.0.8010.12 machine, `sampleNext` using `LogitsMode::Last`, medians of 3 loads / 5 prefill runs / 5×32 decode steps @ `pos = 128`, `max_seq = 600`):

| Metric (`q4f32`) | `drowse-web-qwen3-1.7b` Browser | `drowse-web-qwen3-1.7b` Native | `drowse-web-gemma3-1b` Browser | `drowse-web-gemma3-1b` Native |
|---|---:|---:|---:|---:|
| **Load time** | 1,635 ms (HTTP) / **77 ms** (InMem) | 178 ms (mmap) | 1,751 ms (HTTP) / **93 ms** (InMem) | 105 ms (mmap) |
| **Peak GPU memory (tracked, prefill-512)** | **1,246 MiB** | **1,246 MiB** | **704 MiB** | **704 MiB** |
| &emsp;*Weights / Session cache / Scratch pool* | *1,026 / 131 / 89 MiB* | *1,026 / 131 / 89 MiB* | *596 / 30 / 78 MiB* | *596 / 30 / 78 MiB* |
| **OS peak RSS (process)** | 2,585 MiB (GPU proc) | 2,297 MiB | 1,584 MiB (GPU proc) | 1,424 MiB |
| **Prefill 128 tok/s** *(median ms)* | **1,743.9 tok/s** *(73.4 ms)* | 643.2 tok/s *(199.0 ms)* | **3,026.0 tok/s** *(42.3 ms)* | 1,217.1 tok/s *(105.2 ms)* |
| **Prefill 512 tok/s** *(median ms)* | **1,573.9 tok/s** *(325.3 ms)* | 600.4 tok/s *(852.7 ms)* | **1,667.8 tok/s** *(307.0 ms)* | 1,189.3 tok/s *(430.5 ms)* |
| **Decode tok/s** *(plain, @ pos=128)* | **118.0 tok/s** *(8.47 ms/tok)* | 63.0 tok/s *(15.87 ms/tok)* | **90.2 tok/s** *(11.09 ms/tok)* | 68.7 tok/s *(14.56 ms/tok)* |
| **Decode + prepared hooks** *(delta)* | 8.50 ms/tok *(+0.03 ms)* | 14.53 ms/tok *(-1.34 ms)* | 10.73 ms/tok *(-0.36 ms)* | 14.44 ms/tok *(-0.12 ms)* |
| **Decode + lens read** *(delta)* | 9.28 ms/tok *(+0.81 ms)* | 17.89 ms/tok *(+2.02 ms)* | 13.22 ms/tok *(+2.13 ms)* | 15.90 ms/tok *(+1.34 ms)* |
| **Decode + hooks + lens** *(delta)* | 9.64 ms/tok *(+1.17 ms)* | 17.68 ms/tok *(+1.81 ms)* | 13.30 ms/tok *(+2.21 ms)* | 20.39 ms/tok *(+5.83 ms)* |

---

## Where the Time Goes (Optimizer's Starting Map)

Measured on native Metal via hardware `wgpu::Features::TIMESTAMP_QUERY` around every compute pass (`cargo run --release -p melatonin-core --example profile_ops`, `overflowed: 0`). Note that per-pass GPU timestamps sum sequential pass durations and can slightly exceed wall-clock latency when Metal overlaps adjacent passes, whereas on decode wall-clock latency exceeds the GPU pass sum due to host command encoding and queue submission round trips.

### Prefill (512 tokens, packed `f16` — GPU pass time)

| Kernel family | `Qwen3-0.6B` (1,532.0 ms GPU) | `Qwen3.5-0.8B` (1,825.5 ms GPU) | `gemma-3-270m` (595.8 ms GPU) |
|---|---:|---:|---:|
| `matmul-tiled-f16` (transformer blocks) | **1,100.8 ms (71.9%)** *(196 calls)* | **1,119.8 ms (61.3%)** *(186 calls)* | **264.3 ms (44.4%)** *(126 calls)* |
| `matmul-tiled-f16` (`lm_head` only) | **269.4 ms (17.6%)** *(1 call)* | **428.6 ms (23.5%)** *(1 call)* | **301.1 ms (50.5%)** *(1 call)* |
| `deltanet-rule` | — | **185.8 ms (10.2%)** *(18 calls)* | — |
| `rms-norm` | 75.5 ms (4.9%) *(113 calls)* | 8.5 ms (0.5%) *(61 calls)* | 2.3 ms (0.4%) *(109 calls)* |
| `attn-weighted-v` + `attn-scores-softmax` | 83.0 ms (5.4%) *(56 calls)* | 17.5 ms (1.0%) *(12 calls)* | 27.1 ms (4.6%) *(36 calls)* |
| `split-3` + `unary-act` (DeltaNet conv/SiLU) | — | 50.5 ms (2.8%) *(36 calls)* | — |
| Everything else (`rope`, `add`, `silu`/`gelu`, `kv-update`, `vocab-block-stats`) | 3.4 ms (0.2%) | 14.8 ms (0.8%) | 1.0 ms (0.2%) |

*(At prefill 128 tokens, `lm_head` is an even larger fraction: **26.0%** on Qwen3-0.6B, **23.2%** on Qwen3.5-0.8B, and **58.6%** on Gemma-3-270m.)*

### Decode (1 token @ `pos = 128`, packed `f16` — GPU pass time vs wall-clock)

| Kernel family | `Qwen3-0.6B` (6.91 ms GPU / 13.44 ms wall) | `Qwen3.5-0.8B` (7.24 ms GPU / 14.11 ms wall) | `gemma-3-270m` (4.48 ms GPU / 10.46 ms wall) |
|---|---:|---:|---:|
| `matmul-gemv-f16` (transformer blocks) | **3.42 ms (49.4%)** *(196 calls)* | **3.66 ms (50.5%)** *(186 calls)* | **1.19 ms (26.5%)** *(126 calls)* |
| `attn-weighted-v` | **1.30 ms (18.8%)** *(28 calls)* | 0.29 ms (4.0%) *(6 calls)* | **0.96 ms (21.4%)** *(18 calls)* |
| `matmul-gemv-f16` (`lm_head` only) | 0.53 ms (7.7%) *(1 call)* | **0.86 ms (11.9%)** *(1 call)* | **0.83 ms (18.5%)** *(1 call)* |
| `deltanet-rule` | — | **0.96 ms (13.3%)** *(18 calls)* | — |
| `rms-norm` | **0.64 ms (9.2%)** *(113 calls)* | 0.39 ms (5.5%) *(61 calls)* | **0.61 ms (13.5%)** *(109 calls)* |
| `attn-scores-softmax` | 0.52 ms (7.5%) *(28 calls)* | 0.18 ms (2.5%) *(6 calls)* | **0.54 ms (12.0%)** *(18 calls)* |
| `rope` + `add` + `kv-update` + `silu`/`gelu` + DeltaNet aux + `vocab-block-stats` | 0.51 ms (7.4%) | 0.90 ms (12.4%) | 0.35 ms (7.8%) |
| **Host/submit overhead (`wall - GPU`)** | **~6.5 ms** *(49% of native wall)* | **~6.9 ms** *(49% of native wall)* | **~6.0 ms** *(57% of native wall)* |

### Ranked Optimization Targets

1. **Skip computing logits for `0..T-1` during prefill when `logits` is not hooked.**
   `encode_forward` currently projects all `T` rows through `lm_head`, then `sample_next` / `generate_greedy` immediately slices out only row `T-1`. On 262k-vocab `gemma-3-270m`, that single wasted matmul consumes **50.5% of prefill-512 GPU time (58.6% at prefill-128)** and allocates a **512 MiB** scratch logits buffer (pushing scratch pool to **672 MiB**, larger than the 511 MiB model itself). On `Qwen3.5-0.8B` (248k vocab) it wastes **23.5% of prefill time** and **485 MiB** of scratch VRAM; on `Qwen3-0.6B` it wastes **17.6–26.0%** and **297 MiB**. When no hook targets `logits` on non-last positions, slicing `norm_final` to the last token before `lm_head` eliminates almost all of that time and memory.
2. **Replace `MATMUL_TILED_F16_WGSL` (16×16 GEMM) — and understand the 3.4–4.3× Naga vs Dawn/Tint gap.**
   Tiled GEMM is **61–72% of prefill GPU time** on Qwen3/3.5 (even excluding `lm_head`). The current shader (`ops/shaders.rs`) computes 1 output element per thread with a 16×16 workgroup tile, scalar `unpack2x16float` per load, and zero register tiling or `vec4` vectorization. Additionally, native `wgpu` (`naga` -> MSL) is **3.4–4.3× slower** than Chromium (`Dawn`/`Tint` -> MSL) on the same shader — consistent with Naga emitting bounds checks inside the inner `t = 0..16` workgroup-tile multiply-accumulate loop that Tint proves away. Register-blocked 64×64/32×64 tiles with `vec4` loads (and subgroup / cooperative matrix paths where available) will speed up both browser and native dramatically.
3. **Cut per-token host encoding, pass-count, and multi-submit overhead on decode.**
   On native Metal, GPU compute is only **4.5–7.2 ms** per token while wall-clock `sample_next` is **10.5–14.1 ms** (~49–57% host/driver overhead); even in Chromium, `sampleNext` takes **6.4–9.4 ms**. Each decode token currently opens **360–530 separate `ComputePass`es**, creates fresh `BindGroup`s per op, and `sample_next` executes **2–3 separate `queue.submit`s** (`forward` -> optional `slice_last` -> `vocab-block-stats-topk`) followed by **3 sequential `map_async` awaits** (`st_stats`, `st_vals`, `st_ids` in `ops/interp.rs`). Likewise, `lens_read` does **3 separate `queue.submit`s + 3 sequential `map_async` awaits + a host round-trip upload** of the hooked residual vector, accounting for most of the **+1.2–2.6 ms/tok** lens-read overhead (`vocab-block-stats-topk` itself is only **0.02 ms** on GPU!). Batching ops inside a single `ComputePass` (or fewer passes), fusing `sample_next` into the forward encoder, reading `lens_read` directly from GPU cache (`CacheToGpu`) in one submit, and packing staging readbacks into one buffer will reclaim several milliseconds per token.
4. **Vectorize `MATMUL_GEMV_F16_WGSL` (49–51% of Qwen3/3.5 decode GPU time).**
   The decode GEMV kernel processes 1 `u32` (2 f16s) per loop iteration per thread with 64 threads/row and 6 shared-memory reduction barriers (`partials[4][64]`). Loading `vec4<u32>` (8 f16 weights) / `vec4<f32>` activations per iteration and using subgroup reductions (or unrolled 32-thread warps) will improve memory bandwidth utilization — especially on MLP `gate`/`up`/`down` (which are 55–60% of block GEMV time) and large-vocab `lm_head`.
5. **Optimize decode attention (`ATTN_WEIGHTED_V_WGSL` + `ATTN_SCORES_SOFTMAX_WGSL`) — 26–33% of Qwen3/Gemma-3 decode GPU time.**
   Even at short context `pos = 128`, `attn-weighted-v` alone is **18.8%** of Qwen3-0.6B decode GPU time (1.30 ms) and **21.4%** of Gemma-3-270m (0.96 ms), with `attn-scores-softmax` adding another **7.5–12.0%**. `ATTN_WEIGHTED_V_WGSL` launches only `n_heads * head_dim` threads (e.g., 1,024 threads on Gemma-3 = 16 workgroups!) each looping serially over `0..total_kv` with a branch (`if (p != 0.0)`). Splitting/parallelizing across KV chunks (FlashDecoding) when `attn.pattern` is not hooked will collapse both passes and scale to long contexts.
6. **Optimize `DELTANET_RULE_WGSL` — 13.3% of Qwen3.5-0.8B decode GPU time, 10.2% of prefill-512.**
   Currently dispatches only `n_v_heads = 16` workgroups per layer, loops sequentially over `t = 0..seq_len` on prefill, and performs 4 global memory touches on `state[d_k, d_v]` per token (decay read+write, then update read+write). Holding the per-thread state column in registers cuts global state traffic in half on decode, and chunked WY prefill unlocks parallel GPU utilization on prefill.
7. **Fuse `add + rms_norm` and shrink `rms-norm` overhead — 9.2–13.5% of decode GPU time.**
   `RMS_NORM_WGSL` runs 109–113 separate passes per decode token (6 per sandwich-norm Gemma-3 layer), dispatching 1 workgroup of 256 threads per row (half idle on `head_dim = 128` QK-norms) with an 8-barrier tree reduction. Note: keep residual-stream sites (`resid_pre`/`resid_mid`/`resid_post`) intact when hooked, and fuse only when the intermediate site has no attached hook.
8. **Prepared hooks (`PreparedHookProgram`) are not a bottleneck.**
   Six write hooks across 3 layers (`add` + rank-4 `projectOut` at 3 `resid_post` sites) add **0.0–0.9 ms/tok** (within noise on native Metal and Gemma-3 browser), confirming zero-upload preparation works as designed.

---

## v0.5.0 Live-Instrument Read-Path Profile (`stdlogits/drowse-web-gemma3-1b`, Q4)

Measured on Apple M5 Max (macOS, headless Chromium WebGPU on `apple metal-3` and Native Metal `melatonin-py`, 32 steady-state decode steps at `pos = 128`, median of 3 runs after warmup; `L = 26`, `d = 1152`, `V = 262,144`, 8 probe token IDs):

### M4: 26 Last-Position `resid_post` Hook Reads (Before vs. After)

| Workload (`gemma3-1b` Q4, decode `pos = 128`) | Before (v0.4.3) | After (v0.5.0) | Overhead vs. 0 reads |
|---|---:|---:|---:|
| **Browser WebGPU — 0 reads, `logits: "last"`** | `9.406 ms` (`106.31 tok/s`) | `9.228 ms` (`108.36 tok/s`) | `1.000×` |
| **Browser WebGPU — 1 read (`last`), `logits: "last"`** | `9.737 ms` (`102.70 tok/s`) | `9.425 ms` (`106.10 tok/s`) | `1.021×` |
| **Browser WebGPU — 26 reads (`last`), `logits: "last"`** | `10.559 ms` (`94.70 tok/s`, `1.123×`) | **`9.316 ms` (`107.35 tok/s`)** | **`1.0095×` (`+0.088 ms`)** |
| **Browser WebGPU — 26 reads (`last`, unprepared), `logits: "last"`** | `10.809 ms` (`92.51 tok/s`, `1.149×`) | `9.291 ms` (`107.64 tok/s`) | `1.0068×` |
| **Browser WebGPU — 26 reads (`last`), `logits: "none"`** | `8.869 ms` (`112.76 tok/s`) | `8.503 ms` (`117.60 tok/s`) | — |
| **Native Metal — 0 reads, `logits: "last"`** | `16.376 ms` (`61.07 tok/s`) | `16.125 ms` (`62.02 tok/s`) | `1.000×` |
| **Native Metal — 26 reads (`last`), `logits: "last"`** | `18.244 ms` (`54.81 tok/s`, `1.114×`) | `17.790 ms` (`56.21 tok/s`) | `1.103×` |

**Profile finding:** The 10× live-instrument slowdown observed in `drowse.ai` (`~117 → 10–13 tok/s`) was **not** primarily caused by the 26 hook reads (`+1.15 ms` before M4, now `+0.088 ms` after packing all hook reads + logits into a single pooled `StagingArena` with 1 `queue.submit`, 1 `map_async`, and direct `copy_buffer_to_buffer` for contiguous position slices). The dominant cost was the **26–34 per-layer `lensRead` calls** (`65.4 ms` for `Promise.all(26× lensRead(topK=64))` pass 1 alone, plus pass-2 missing-token reads, and `767.2 ms` whenever the two-pass certificate fell back to `topK=256`).

### M1: Multi-Layer `lensReadLayers` + Fused Full-Vocab Aggregate (Before vs. After)

| Workload (`gemma3-1b` Q4, 26 layers, 8 probes) | Before (v0.4.3) | After (v0.5.0) | Speedup |
|---|---:|---:|---:|
| **Browser WebGPU — `Promise.all(26× lensRead(topK=64))`** | `65.4 ms` | `21.3 ms` *(register-cached `VOCAB_BLOCK_STATS_TOPK`)* | `3.1×` |
| **Browser WebGPU — `Promise.all(26× lensRead(topK=256))`** | `767.2 ms` | `39.1 ms` *(register-cached `VOCAB_BLOCK_STATS_TOPK`)* | `19.6×` |
| **Browser WebGPU — `lensReadLayers(topK=8, aggregateTopW=8)`** | `~80–327+ ms` *(two-pass cert)* | **`4.5 ms`** *(1 submit, 1 readback, exact full-vocab)* | **`~18–73×`** |
| **Browser WebGPU — `lensReadLayers(topK=64, aggregateTopW=64)`** | `~80–327+ ms` *(two-pass cert)* | **`8.8 ms`** *(1 submit, 1 readback, exact full-vocab)* | **`~9–37×`** |
| **Browser WebGPU — End-to-end decode (26 reads + `lensReadLayers` top-8/agg-8)** | `~90–100 ms` (`~10–11 tok/s`) | **`14.77 ms` (`67.71 tok/s`)** | **`~6×`** |
| **Native Metal — 26× `lens_read(top_k=64)`** | `84.07 ms` | `32.00 ms` | `2.6×` |
| **Native Metal — `lens_read_layers(top_k=8, aggregate_top_w=8)`** | — | **`10.42 ms`** | `8.1×` vs. v0.4.3 |
| **Native Metal — `lens_read_layers(top_k=64, aggregate_top_w=64)`** | — | **`15.65 ms`** | `5.4×` vs. v0.4.3 |
