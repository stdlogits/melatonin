# loupe Design

`loupe` is a WebGPU interpretability engine written in Rust on top of `wgpu`. One codebase compiles natively (Metal on macOS, Vulkan on Linux) and to `wasm32-unknown-unknown` (browser WebGPU). Every meaningful activation point in a language model is exposed as a named *site* that can be read or written at runtime without recompiling the model.

This document records the architecture, the site vocabulary across all target model families, the runtime hook and GPU-state contracts, and the phase plan.

---

## 1. Core Decision: Own WGSL Kernels on `wgpu`

We build directly on `wgpu` with our own WGSL compute kernels rather than wrapping Burn/CubeCL or ONNX Runtime Web:

1. **Exact control over site boundaries and numerics.** Interpretability hooks must land at exact semantic points (e.g., `down_proj` input after SiLU×up, `o_proj` input after elementwise gating, post-`q_norm` pre-RoPE queries, DeltaNet query-neuron key and query sides) and accumulate in `f32` to avoid `f16` overflow on massive late-layer activations. Direct kernel dispatch guarantees no graph compiler fuses away or reorders a site.
2. **Small dependency and wasm footprint.** `loupe-core` depends only on `wgpu`, `bytemuck`, `serde`, `serde_json`, `safetensors`, `half`, `thiserror` (and `pollster` on native). There is no autodiff graph, no framework runtime, and no MLIR/TVM toolchain.
3. **Clean surface for the optimization pass.** Every op lives behind a small `Ops` dispatch boundary and standalone WGSL shaders. A later performance pass can replace tiled GEMM, naive attention, or `f32` weights with subgroup-accelerated GEMM, FlashAttention, or quantized weight kernels one shader at a time without touching model graphs, sites, or hooks.
4. **No framework lock-in.** The MLC/TVM forks in `drowse.ai` ended up coupling steering semantics to compiler internals. Keeping the engine small and explicit prevents that failure mode.

---

## 2. System Architecture

### 2.1 Workspace and Crate Split

```
crates/
  loupe-core/     # Pure Rust + wgpu engine (native + wasm32-unknown-unknown)
  loupe-py/       # PyO3 native extension for Python parity tests and research
  loupe-wasm/     # (Phase C) wasm-bindgen + TS bindings for browser WebGPU
python/
  loupe/          # Thin ergonomic Python wrapper over loupe_native
scripts/
  make_fixtures.py
tests/
  test_qwen3_parity.py
```

`loupe-core` has zero Python or filesystem-only assumptions in its core execution path. Weight loading goes through a `WeightSource` trait (memory-mapped files on native; byte slices / streamed chunks on wasm32), and GPU readback is natively `async` (`wgpu::BufferSlice::map_async`), wrapped in `pollster::block_on` only at synchronous native entry points.

### 2.2 Device, Limits, and Buffers (`device.rs`, `tensor.rs`)

- **`GpuContext`** owns `wgpu::Instance`, `wgpu::Adapter`, `wgpu::Device`, and `wgpu::Queue`, plus cached `wgpu::Limits`.
- **Adapter limits:** On creation, `loupe` requests the adapter's supported `max_storage_buffer_binding_size` and `max_buffer_size` (falling back gracefully on constrained WebGPU implementations).
- **Large-matrix row sharding:** Vocabulary matrices (`embed_tokens`, `lm_head`) easily exceed WebGPU's 128 MiB default `max_storage_buffer_binding_size` in `f32` (e.g., Qwen3's `[151936, 1024]` is 593.5 MiB in `f32`). Every weight matrix is stored as a `Matrix` composed of one or more contiguous row chunks, each guaranteed `<= max_storage_buffer_binding_size`. On Metal/Vulkan where the limit is >= 1 GiB, `chunks.len() == 1` with zero overhead; in browsers with smaller limits, `embed_tokens` and `lm_head` automatically shard across the vocabulary dimension.
- **Per-pass `UniformArena`:** A forward pass encodes all ops and hooks into a single `wgpu::CommandEncoder` and calls `queue.submit` once. Uniform structs are appended into chunked `UNIFORM | COPY_DST` buffers (256-byte aligned, matching `min_uniform_buffer_offset_alignment`) using dynamic offsets, uploaded once before submit. This avoids per-dispatch buffer allocation and prevents `queue.write_buffer` races.
- **Scratch `BufferPool`:** Activation `Tensor`s wrap a pooled `Arc<wgpu::Buffer>` keyed by byte size. When a layer's temporary tensor is dropped (and not retained in a cache or capture), its buffer returns to the pool for the next layer. Because `wgpu` synchronizes storage buffer accesses across compute passes in submission order, a 28-layer pass uses O(1 layer) scratch memory.
- **Precision policy:**
  - All activations, residuals, norm statistics, softmax, KV cache, DeltaNet recurrent state, and matmul accumulators are **`f32`** by default.
  - Weights load as `f32` by default (`bf16` and `f16` safetensors are converted cleanly to `f32` on load). `WeightDtype::F16` (stored as packed `u32` pairs of IEEE `f16` and unpacked to `f32` inside matmul/embedding kernels) is designed into `Matrix` so memory-constrained browsers can halve weight VRAM without touching activation precision; quantization (Q4/Q8) slots into the same `Matrix` enum later.

### 2.3 Tensor and Op Layer (`tensor.rs`, `kernel.rs`, `ops/`)

A `Tensor` is a lightweight GPU handle:

```rust
pub struct Tensor {
    buffer: PooledBuffer,
    shape: SmallShape,   // up to 4 dims, e.g. [B, T, D] or [B, H, T, Dh]
    dtype: DType,        // F32, U32, I32
}
```

- **`KernelCache`** compiles WGSL modules and caches `wgpu::ComputePipeline`s keyed by `(source_hash, entry_point, layout_kind)`. Built-in op pipelines and user-supplied custom WGSL hook pipelines share this cache. Adding, removing, or swapping hooks between passes never rebuilds the model and only compiles a shader on first sight of its source.
- **`Ops`** exposes clean, model-agnostic primitives operating on a `&mut CommandEncoder` and `&mut UniformArena`:
  - `embed`: token lookup (sharded over vocab chunks) with optional scale.
  - `linear`: `Y = X @ W^T (+ b)`. Dispatches a coalesced row-reduction **GEMV** shader for `M <= 4` (decode) and a 16×16 shared-memory **tiled GEMM** shader for `M > 4` (prefill), iterating over `Matrix` row chunks.
  - `rms_norm` / `layer_norm`: exact `f32` variance reduction over the last dimension, supporting standard `w`, zero-centered `1 + w` (Qwen3.5, Gemma 3/4), and weightless norms (Gemma 4 `v_norm` / router norm).
  - `rope`: half-rotation RoPE with `pos_offset` and optional `rotary_dim < head_dim` (Qwen3.5, GPT-NeoX, Gemma 4).
  - `kv_cache_update`: scatters `[B, T, n_kv_heads, head_dim]` into `[B, n_kv_heads, max_seq, head_dim]` at `pos_offset`.
  - `gqa_attention`: computes scaled dot-product attention scores (`[B, n_heads, T_q, T_total]`) with causal mask, optional sliding window, and optional logit softcap; applies softmax in `f32`; exposes `attn.pattern` to hooks; computes `pattern @ V` directly into `[B, T_q, n_heads, head_dim]`.
  - Elementwise / activation ops: `add`, `silu_mul` (`silu(gate) * up`), `gelu_mul`, `gelu`, `sigmoid_mul`, `scale`, `argmax_last`.
  - **Phase B ops:** `causal_conv1d`, `gated_delta_rule` (chunked prefill + recurrent decode, plus optional query-neuron readout size), `rms_norm_gated`, `topk_router`, `moe_dispatch_combine`.

Every shader is isolated in `ops/shaders.rs` (or per-op `.wgsl` files) behind a narrow Rust dispatch signature, keeping the optimization pass strictly local to `ops/`.

### 2.4 Model Graph and Named Sites (`site.rs`, `model/`)

Each architecture implements the `Model` trait:

```rust
pub trait Model {
    fn info(&self) -> &ModelInfo;
    fn sites(&self) -> &[SiteDescriptor];
    fn new_session(&self, max_seq_len: usize) -> Result<Session>;
    fn forward_pass(
        &self,
        input_ids: &[u32],
        batch_size: usize,
        session: Option<&mut Session>,
        hooks: &HookProgram,
    ) -> Result<ForwardOutput>;
}
```

Inside `forward_pass`, the model executes its op sequence and calls `hook_runner.visit(site_id, &tensor, ctx, encoder, uniforms)` at every named site.

- When a site has no attached hooks, `visit` is a single `HashMap` / bitset lookup with zero GPU work.
- All token-indexed sites use token-major layout `[B, T, ...]` (e.g., `attn.q` is `[B, T, n_heads, head_dim]`, `attn.z` is `[B, T, n_heads, head_dim]` which is byte-identical to `[B, T, n_heads * head_dim]`). Every token `(b, t)` is therefore a contiguous slice of `D` floats, so every read/write hook kernel works uniformly across residual, norm, Q/K/V, head, attention-neuron, and MLP sites.
- Attention pattern sites (`attn.pattern`) have shape `[B, n_heads, T_q, T_total]`, and hooks address them with the same buffer primitives.

### 2.5 Runtime Hook API (`hooks.rs`, `ops/hook_ops.rs`)

A `HookProgram` maps `SiteId -> Vec<HookAction>`. Actions on a site execute in exact registration order, so reads can inspect pre-intervention values, post-intervention values, or both.

Every action carries:
- **`positions: PositionSpec`**: `All`, `Last`, `Range { start, end }`, `Indices(Vec<u32>)` (relative to the current pass's `0..T`), or `Absolute(Vec<u32>)` (matched against `pos_offset + t`, enabling position-specific interventions across prefill and decode).
- **`phase: PhaseFilter`**: `Any`, `PrefillOnly`, `DecodeOnly`, or `StepRange { start, end }`.

#### Reads

- **`ReadFull`**: copies the full site (or selected positions) into a host-mappable staging buffer (`COPY_DST | MAP_READ`).
- **`ReadUnits { indices: Vec<u32>, unit_width: u32 }`**: runs a GPU gather kernel extracting only the requested units (with `unit_width = 1` for neurons/attention-neurons/query-neurons, or `unit_width = head_dim` for heads) at the selected positions into a compact staging buffer before readback.
- **`CacheToGpu { slot: String }`**: copies the site (or selected positions) into a GPU-resident `ActivationCache` buffer for later `Patch` interventions without a host round trip.

All host readbacks are mapped asynchronously after the single `queue.submit` and returned in `ForwardOutput.reads`.

#### Writes

All write ops execute in-place on the site's GPU storage buffer via WGSL compute kernels:

1. **`Add { vector, scale }`**:
   `x[p, d] += scale * vector[d]` (or per-position `vector[p, d]`).
2. **`ProjectOut { read_rows, write_rows, scale }`**:
   Dual-frame subspace projection/ablation for rank `K` (`read_rows: [K, D]`, `write_rows: [K, D]`, supporting Mahalanobis-orthonormal frames where `R != W`):
   `c_k = dot(x[p, :], R[k, :])`, then `x[p, :] -= scale * sum_k c_k * W[k, :]`.
   With `scale = 1.0`, this projects out the subspace; with `scale = 1.0 - alpha`, it scales the subspace by `alpha`. Composing `ProjectOut` + `Add` implements any affine subspace clamp or steering move.
3. **`SetUnits { indices, values, unit_width }`**:
   Sets unit `u` (width `unit_width`, e.g., `1` for neurons, `head_dim` for heads) at selected positions to `values[i]` (scalar per unit, or `[unit_width]` per unit). Covers zero-ablation (`values = 0`) and dataset mean-ablation (`values = precomputed_mean`).
4. **`MeanAblateUnits { indices, unit_width }`**:
   Computes each requested unit's mean across all `(batch, position)` rows of the current pass directly on the GPU, then overwrites the selected positions with that mean (zero host round trip).
5. **`Patch { source, alpha }`**:
   Replaces (or blends with `alpha`: `x = (1 - alpha) * x + alpha * src`) selected positions/units from a GPU-resident cached tensor (`ActivationCache` or uploaded buffer).
6. **`CustomWgsl { source, entry_point, params, state_slot, workgroup_dispatch }`**:
   Runs an arbitrary user-supplied WGSL compute shader cached in `KernelCache`, bound through a fixed `@group(0)` ABI:
   ```wgsl
   struct HookContext {
       batch: u32,
       seq_len: u32,
       dim: u32,          // flattened per-token feature width
       pos_offset: u32,   // KV/recurrent sequence position offset
       phase: u32,        // 0 = prefill, 1 = decode
       step: u32,         // decode step index (0 during prefill)
       pos_start: u32,    // resolved active position range / count
       pos_end: u32,
   };

   @group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
   @group(0) @binding(1) var<uniform> ctx: HookContext;
   @group(0) @binding(2) var<storage, read> params: array<f32>;
   @group(0) @binding(3) var<storage, read_write> state: array<f32>;
   ```
   When `params` or `state_slot` is omitted, `loupe` binds a 4-byte dummy storage buffer so every custom shader sees the exact same bind group layout.

### 2.6 Caches, Decode State, and Persistent GPU Hook State (`cache.rs`)

A `Session` holds everything that persists across prefill and decode steps:

```rust
pub struct Session {
    pub layers: Vec<LayerCache>,
    pub pos: usize,          // tokens already committed to cache
    pub step: usize,         // decode steps executed (0 after prefill)
    pub state_bank: StateBank,
}

pub enum LayerCache {
    Kv(KvCache),                 // K, V [B, n_kv_heads, max_seq, head_dim] + optional sliding_window
    Recurrent(DeltaNetCache),    // memory S [B, n_v_heads, d_k, d_v] + conv_tail [B, conv_dim, K-1]
    SharedKv { source_layer: usize }, // Gemma 4 KV-sharing layers
    Empty,
}
```

- **`StateBank` (designed now, built-in ops extended later):** Maps user-named slots (`String -> Tensor`) to persistent GPU storage buffers that survive across decode steps without host round trips. In Phase A, `StateBank` already allocates, initializes, reads, and binds slots to `CustomWgsl` (`@binding(3)`). In Phase B/C (and for drowse's Rust steering core), built-in stateful hooks (`ProbeToState`, `GatedAdd`, `GatedProjectOut`, `CurveStep`) will read/write `StateBank` slots directly so drowse can gate token `t`'s steering on token `t - 1`'s probe readings entirely on GPU.
- **Position- and phase-dependent programs:** Every forward pass constructs a `RunContext { phase, pos_offset, step, batch, seq_len }`. `PhaseFilter` and `PositionSpec::Absolute` gate hook execution without mutating the `HookProgram`, and `HookContext` passes `pos_offset`, `phase`, and `step` into every GPU hook shader.

### 2.7 Native vs. `wasm32-unknown-unknown`

| Concern | Native (Metal / Vulkan) | Browser (`wasm32-unknown-unknown`) |
|---|---|---|
| Async runtime | `pollster::block_on` at sync API boundary | `wasm-bindgen-futures` -> JS `Promise` |
| Buffer readback | `map_async` + `device.poll(PollType::wait_indefinitely())` | `map_async` awaited via oneshot/Promise |
| Weight loading | `File` / `memmap2` from local HF cache | `fetch` / `ArrayBuffer` chunks via `WeightSource` |
| Large vocab buffers | Single buffer if adapter limit permits | Automatic row-sharding under `max_storage_buffer_binding_size` |
| Shaders | Identical WGSL | Identical WGSL |

`loupe-core` compiles cleanly for `--target wasm32-unknown-unknown` from Phase A onward.

### 2.8 Testing and Parity Strategy

- **No committed goldens.** Every parity test runs live against HF `transformers` (5.27.1, `torch` 2.15, `fp32` on CPU) using the exact same checkpoint and input token IDs.
- **Tiny random fixtures:** `scripts/make_fixtures.py` generates deterministic tiny random checkpoints into `fixtures/` (gitignored) exercising architectural edge cases (GQA, `head_dim != hidden_size / n_heads`, tied and untied embeddings, `q_norm`/`k_norm`, etc.).
- **Real checkpoints:** Tests also run against cached real checkpoints (`Qwen/Qwen3-0.6B` in Phase A; `Qwen/Qwen3.5-0.8B`, `allenai/Olmicro-275M-base`, etc. in Phase B) with `HF_HUB_OFFLINE=1`.
- **Three parity invariants:**
  1. Every named site matches HF within documented per-site `max_abs` and `cos_sim` tolerances.
  2. Hook parity: identical interventions via PyTorch forward hooks and `loupe` write hooks produce matching downstream activations and logits.
  3. Greedy decode parity: prefill + 32 KV-cached decode steps produce identical token IDs.

---

## 3. Site Vocabulary Across All Target Architectures

All site names follow `<scope>` or `blocks.{L}.<sublayer>.<point>`. Every architecture advertises its exact list of sites via `Model::sites()`.

### 3.1 Common Top-Level Sites

| Site | Shape | Notes |
|---|---|---|
| `embed` | `[B, T, d_model]` | Residual stream entering block 0. Includes `sqrt(d_model)` scale in Gemma 3/4, `embed_scale` + `embed_norm` in Olmicro, and `wte + wpe` in GPT-2. |
| `embed.raw` | `[B, T, d_model]` | Pre-`embed_norm` scaled embedding (Olmicro only). |
| `norm_final` | `[B, T, d_model]` | Output of final norm (`model.norm`, `final_layer_norm`, `ln_f`) entering `lm_head`. |
| `logits` | `[B, T, vocab_size]` | Output of `lm_head` (after `final_logit_softcapping` in Gemma 3/4 when set). |

### 3.2 Common Block Backbone (`blocks.{L}.*`)

Three norm layouts cover all target families (matching `neuron-lens/neuron_lens/anatomy.py`):

- **Pre-norm** (`qwen3`, `qwen3_moe`, `qwen3_5`, `qwen3_5_moe`, `olmo_hybrid` DeltaNet layers, `gpt_neox`, `gpt2`):
  `resid_pre` -> `ln1.out` -> mixer -> `attn.out` -> `resid_mid` -> `ln2.out` -> MLP -> `mlp.out` -> `resid_post`.
  *(For `gpt_neox` with `use_parallel_residual=true`, both `ln1.out` and `ln2.out` read `resid_pre`, `resid_mid` is omitted, and `resid_post = resid_pre + attn.out + mlp.out`.)*
- **Sandwich / peri-norm** (`gemma3_text`, `gemma4`, `olmicro`):
  `resid_pre` -> `ln1.out` (`input_layernorm`) -> mixer -> `attn.proj` -> `attn.out` (after `post_attention_layernorm`) -> `resid_mid` -> `ln2.out` (`pre_feedforward_layernorm` / `ffn_layernorm`) -> MLP -> `mlp.proj` -> `mlp.out` (after `post_feedforward_layernorm`) -> *(Gemma 4 PLE `ple.out` if enabled, then `layer_scalar`)* -> `resid_post`.
- **Post-norm only** (`olmo3`, `olmo_hybrid` softmax attention layers):
  `resid_pre` -> mixer -> `attn.proj` -> `attn.out` (after `post_attention_layernorm`) -> `resid_mid` -> MLP -> `mlp.proj` -> `mlp.out` (after `post_feedforward_layernorm`) -> `resid_post`. (`ln1.out` and `ln2.out` are omitted.)

### 3.3 Mixer Sites (`blocks.{L}.attn.*`)

#### Softmax Attention
Used by: `qwen3`, `qwen3_moe`, `qwen3_5` (`full_attention`), `qwen3_5_moe` (`full_attention`), `gemma3_text`, `gemma4`, `olmo3`, `olmo_hybrid` (`full_attention`), `olmicro` (`full_attention`), `gpt_neox`, `gpt2`.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.attn.q` | `[B, T, n_heads, head_dim]` | Queries after `q_norm` (where present: Qwen3/3.5, Gemma 3/4, OLMo 3, Olmo Hybrid, Olmicro), pre-RoPE. |
| `blocks.{L}.attn.k` | `[B, T, n_kv_heads, head_dim]` | Keys after `k_norm` (where present), pre-RoPE. (Omitted on Gemma 4 KV-shared layers.) |
| `blocks.{L}.attn.v` | `[B, T, n_kv_heads, head_dim]` | Values after `v_norm` (Gemma 4). (Omitted on Gemma 4 KV-shared layers.) |
| `blocks.{L}.attn.q_rot` | `[B, T, n_heads, head_dim]` | Queries after RoPE (omitted on `gpt2` and NoPE layers such as Olmicro `full_attention`). |
| `blocks.{L}.attn.k_rot` | `[B, T, n_kv_heads, head_dim]` | Keys after RoPE, written to KV cache (omitted on `gpt2`, NoPE, and KV-shared layers). |
| `blocks.{L}.attn.pattern` | `[B, n_heads, T_q, T_total]` | Attention probabilities post-softmax. |
| `blocks.{L}.attn.gate` | `[B, T, n_heads * head_dim]` | Elementwise output gate pre-sigmoid (`qwen3_5` `q_proj` gate half; `olmicro` `attn_gate`). |
| `blocks.{L}.attn.z_pre_gate` | `[B, T, n_heads, head_dim]` | Ungated head outputs before `sigmoid(gate)` (gated attention layers only). |
| `blocks.{L}.attn.z` | `[B, T, n_heads * head_dim]` | **Input to `o_proj`/`dense`/`c_proj`** (with gate applied when gated). **Head `h`** is slice `h` of width `head_dim`; in gated layers, coordinate `h * head_dim + c` is **attention neuron `n`**. |
| `blocks.{L}.attn.proj` | `[B, T, d_model]` | Output of `o_proj` before `post_attention_layernorm` (sandwich/post-norm layers only). |
| `blocks.{L}.attn.out` | `[B, T, d_model]` | Mixer contribution added to the residual stream. |

#### Gated DeltaNet (`linear_attention`)
Used by: `qwen3_5`, `qwen3_5_moe`, `olmo_hybrid`, `olmicro`.

Using the same `blocks.{L}.attn.*` prefix means `attn.z` is always the input to the mixer's output projection (`out_proj` / `o_proj`) and always exposes heads and attention neurons uniformly.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.attn.conv_out` | `[B, T, 2*key_dim + value_dim]` | Causal `conv1d` output before SiLU (stacked `[pre_q, pre_k, pre_v]`; separate `q/k/v_conv1d` in Olmo Hybrid / Olmicro). |
| `blocks.{L}.attn.q` | `[B, T, n_k_heads, d_k]` | L2-normalized scaled queries `q̂` (`d_k^{-1/2}`). |
| `blocks.{L}.attn.k` | `[B, T, n_k_heads, d_k]` | L2-normalized keys `k̂`. |
| `blocks.{L}.attn.v` | `[B, T, n_v_heads, d_v]` | Post-conv SiLU values `v`. |
| `blocks.{L}.attn.beta` | `[B, T, n_v_heads]` | Write strength `β` (`sigmoid(b)`, or `2 * sigmoid(b)` when `linear_allow_neg_eigval` is true in Olmo Hybrid / Olmicro). |
| `blocks.{L}.attn.decay` | `[B, T, n_v_heads]` | Log decay `g = -exp(A_log) * softplus(a + dt_bias)`. |
| `blocks.{L}.attn.gate` | `[B, T, n_v_heads * d_v]` | Output gate projection `z` pre-SiLU (`in_proj_z` / `g_proj`). |
| `blocks.{L}.attn.query_key` | `[B, T, n_k_heads * d_k]` | **Query neuron key side:** `β̄_t k̂_{t,c}` (`β̄` averaged over the key head's value heads). |
| `blocks.{L}.attn.query_read` | `[B, T, n_k_heads * d_k]` | **Query neuron query side:** `sign(q̂_{t,c}) * ‖q̂_{t,c} S_t[c,:] ⊙ gate_t / rms_t‖` summed in square over the key head's value heads. |
| `blocks.{L}.attn.o` | `[B, T, n_v_heads, d_v]` | Raw delta-rule memory readout `o_t = Σ_c q̂_{t,c} S_t[c,:]` before `RMSNormGated`. |
| `blocks.{L}.attn.z` | `[B, T, n_v_heads * d_v]` | **Input to `out_proj`/`o_proj`** (`RMSNorm(o) * silu(gate)`). **Head `h`** is slice `h` of width `d_v`; coordinate `h * d_v + c` is **attention neuron `n`**. |
| `blocks.{L}.attn.proj` | `[B, T, d_model]` | Output of `o_proj` before `post_attention_layernorm` (Olmicro). |
| `blocks.{L}.attn.out` | `[B, T, d_model]` | Mixer contribution added to the residual stream. |

### 3.4 MLP Sites (`blocks.{L}.mlp.*`)

#### Dense Gated MLP (SwiGLU / GeGLU)
Used by: `qwen3`, `qwen3_moe` (dense layers), `qwen3_5`, `gemma3_text`, `gemma4` (dense branch), `olmo3`, `olmo_hybrid`, `olmicro`.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.mlp.gate` | `[B, T, d_ff]` | `gate_proj(x)` pre-activation. |
| `blocks.{L}.mlp.up` | `[B, T, d_ff]` | `up_proj(x)`. |
| `blocks.{L}.mlp.act` | `[B, T, d_ff]` | **`act_fn(gate) * up`, input to `down_proj` (MLP neurons `0..d_ff`).** |
| `blocks.{L}.mlp.proj` | `[B, T, d_model]` | Output of `down_proj` before `post_feedforward_layernorm` (sandwich/post-norm layers only). |
| `blocks.{L}.mlp.out` | `[B, T, d_model]` | MLP contribution added to the residual stream. |

#### Dense Ungated MLP
Used by: `gpt_neox`, `gpt2`.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.mlp.pre` | `[B, T, d_ff]` | `dense_h_to_4h(x)` / `c_fc(x)` pre-activation. |
| `blocks.{L}.mlp.act` | `[B, T, d_ff]` | **`act_fn(pre)`, input to `dense_4h_to_h` / `c_proj` (MLP neurons `0..d_ff`).** |
| `blocks.{L}.mlp.out` | `[B, T, d_model]` | MLP contribution added to the residual stream. |

#### Sparse MoE MLP
Used by: `qwen3_moe`, `qwen3_5_moe`, `gemma4` (when `enable_moe_block = true`).

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.mlp.router_logits` | `[B, T, E]` | Raw router logits (`gate(x)` / `router.proj(norm(x) * scale * d^{-1/2})`). |
| `blocks.{L}.mlp.router_weights` | `[B, T, top_k]` | Top-k routing weights `ρ` (renormalized where configured; times `per_expert_scale` in Gemma 4). |
| `blocks.{L}.mlp.router_indices` | `[B, T, top_k]` (`u32`) | Selected expert IDs. |
| `blocks.{L}.mlp.act` | logical `[B, T, E*I + I_sh]` | **MoE neurons:** routed neuron `e*I + i` has activation `ρ * act(g) * u` (0 when unrouted); shared expert neuron `E*I + j` comes last with `σ(s) * act(g) * u`. Stored sparsely on GPU as `[B, T, top_k, I]` + optional `[B, T, I_sh]`; unit gathers and writes index directly into active slots. |
| `blocks.{L}.mlp.expert_out` | sparse `[B, T, top_k, d_model]` | Per-active-expert weighted output `ρ * down_proj_e(act_e)`. |
| `blocks.{L}.mlp.expert_norm` | `[B, T, E]` | **Expert activation:** `‖expert_out_e‖` (0 for inactive experts). |
| `blocks.{L}.mlp.shared.act` | `[B, T, I_sh]` | Shared expert activation (with sigmoid gate) when present (`qwen3_5_moe`, Gemma 4 parallel dense MLP). |
| `blocks.{L}.mlp.out` | `[B, T, d_model]` | Combined MLP contribution added to the residual stream. |

### 3.5 Architecture-Specific Summary Table

| Architecture (`model_type`) | Norm Layout | Norm Formula | Mixer(s) | RoPE / Pos | MLP | Extra Details |
|---|---|---|---|---|---|---|
| `qwen3` | Pre-norm | `x/rms * w` | GQA (`q_norm`, `k_norm` per head) | Full RoPE | SwiGLU | Optional sliding window |
| `qwen3_moe` | Pre-norm | `x/rms * w` | GQA (`q_norm`, `k_norm` per head) | Full RoPE | Sparse SwiGLU (+ optional dense layers) | `norm_topk_prob` |
| `qwen3_5` | Pre-norm | `x/rms * (1+w)` | 3:1 Gated DeltaNet + Gated GQA | Partial RoPE (`full_attention` only) | SwiGLU | Checkpoint prefix `model.language_model.` for VL checkpoints |
| `qwen3_5_moe` | Pre-norm | `x/rms * (1+w)` | 3:1 Gated DeltaNet + Gated GQA | Partial RoPE (`full_attention` only) | Sparse SwiGLU + gated shared expert | Same VL prefix handling |
| `gemma3_text` | Sandwich | `x/rms * (1+w)` | Sliding + Full GQA (`q_norm`, `k_norm`) | Per-layer-type RoPE | GeGLU (`gelu_pytorch_tanh`) | `embed_scale = sqrt(d)`, `query_pre_attn_scalar`, optional logit softcaps |
| `gemma4` | Sandwich | `x/rms * w` (weightless `v_norm` / router norm) | Sliding + Full GQA (`q_norm`, `k_norm`, `v_norm`, KV-sharing layers) | Per-layer-type / partial RoPE | GeGLU + optional parallel MoE | `layer_scalar`, optional Per-Layer Embeddings (`ple.out`), `final_logit_softcapping` |
| `olmo3` | Post-norm only | `x/rms * w` | Sliding + Full GQA (`q_norm`, `k_norm` across all heads flattened) | Per-layer-type RoPE (YaRN) | SwiGLU | Note full-width `q_norm`/`k_norm`, not per-head |
| `olmo_hybrid` | Mixed: Post-norm (attn) / Pre-norm (DeltaNet) | `x/rms * w` | Gated DeltaNet (`allow_neg_eigval`) + Full GQA | Full RoPE (attn only) | SwiGLU | Separate `q/k/v_conv1d`, `g_proj`, `o_norm` |
| `olmicro` | Sandwich (`ffn_layernorm`) | `x/rms * w` | Gated DeltaNet (`allow_neg_eigval`) + Gated Full Attention (`attn_gate`) | NoPE (`rope_theta = null`) | SwiGLU | `embed_scale` + `embed_norm`, per-head `q_norm`/`k_norm` |
| `gpt_neox` | Pre-norm (parallel or sequential) | `LayerNorm` | MHA (fused `query_key_value`, bias) | Partial RoPE | Ungated GELU (`dense_h_to_4h`, bias) | `use_parallel_residual` |
| `gpt2` | Pre-norm | `LayerNorm` | MHA (fused `c_attn`, `Conv1D` transposed weights, bias) | Learned `wpe` | Ungated GELU (`c_fc`, bias) | `wte + wpe` at `embed` |

---

## 4. Phase Roadmap

### Phase A (Current)
- `DESIGN.md` and Cargo workspace (`loupe-core`, `loupe-py`).
- Core `wgpu` runtime (`GpuContext`, `UniformArena`, `BufferPool`, `KernelCache`, `Ops`, `HookProgram`, `Session`/`Cache`/`StateBank`, `SafetensorsLoader` with `bf16 -> f32` and large-matrix row sharding).
- `qwen3` end-to-end (prefill, KV-cached decode, greedy generation, all sites readable and writable including dual-frame `ProjectOut`, `SetUnits`, `MeanAblateUnits`, `Patch`, and `CustomWgsl`).
- Live pytest parity harness against HF transformers on tiny random `qwen3` and `Qwen/Qwen3-0.6B` (per-site tolerances, hook parity, 32-step greedy decode).
- Verify `loupe-core` builds cleanly for `wasm32-unknown-unknown`.

### Phase B — Architecture Coverage
1. **Shared building blocks first:** `LayerNorm`, zero-centered `RMSNorm`, weightless `RMSNorm`, `gelu_pytorch_tanh`, `Conv1D` weight transpose, bias-enabled `linear`, partial RoPE, sliding-window attention, attention logit softcap, gated attention (`attn.gate`, `attn.z_pre_gate`), `GatedDeltaNet` (`causal_conv1d` + chunked/recurrent delta rule + `RMSNormGated` + query-neuron sites), and MoE (`topk_router`, sparse expert dispatch/combine, sparse unit gathers/writes, `expert_norm`).
2. **Models in order of leverage (each verified with tiny random + cached real checkpoint parity):**
   - `qwen3_5` (validates gated attention, Gated DeltaNet, attention neurons, query neurons, partial RoPE, zero-centered RMSNorm, VL prefix stripping — tested against `Qwen/Qwen3.5-0.8B`).
   - `olmicro` and `olmo_hybrid` (reuses DeltaNet + adds `allow_neg_eigval`, separate convs, sandwich norms, `embed_norm`, `attn_gate`, NoPE — tested against `allenai/Olmicro-275M-base`).
   - `qwen3_moe` and `qwen3_5_moe` (validates sparse MoE, shared expert, expert norms, sparse neuron hooks — tested on tiny random + `Qwen3-30B-A3B` / `Qwen3.5-35B-A3B` on `jobe` or sharded subset).
   - `olmo3` (post-norm-only layout, full-width `q_norm`/`k_norm`, sliding window, YaRN RoPE).
   - `gemma3_text` and `gemma4` (sandwich norms, `embed_scale`, logit softcaps, `v_norm`, KV-sharing layers, `layer_scalar`, PLE, parallel MoE).
   - `gpt_neox` (Pythia: `LayerNorm`, parallel residual, fused QKV, biases, partial RoPE) and `gpt2` (learned positional embeddings, `Conv1D`, ungated GELU).

### Phase C — Browser Delivery, Lens Reads, and Sampling
1. **`loupe-wasm` crate (`wasm-bindgen`):** Async WebGPU init (`navigator.gpu`), streaming safetensors loader (HTTP range requests / IndexedDB cache), TypeScript API + `@stdlogits/loupe` package (`github:stdlogits/loupe#vX.Y.Z`), and Playwright headless-Chromium WebGPU smoke test.
2. **GPU lens reads:** A dedicated `LensReader` op applying a per-layer linear lens matrix `J_L` (`[d_model, d_model]`) to a residual or direction, followed by `norm_final`, `lm_head`, and **GPU top-k** (two-stage workgroup top-k over vocab chunks) so `drowse.ai` and `neuron-lens.com` never pull `[151936]` floats to JS per token.
3. **Sampling & stateful steering hooks:** GPU-side temperature, top-k, top-p, repetition penalty, RNG sampling; built-in `StateBank` hooks (`ProbeToState`, `GatedAdd`, `GatedProjectOut`) ready for the shared Rust drowse steering core.
4. **Weight precision & optimization pass:** `f16` / quantized weights (Q4_K / Q8_0), subgroup-accelerated GEMM/GEMV, FlashAttention for long prefills, and fused residual+norm kernels — all confined behind `ops/` and `weights.rs`.
