# melatonin Design

`melatonin` is a WebGPU interpretability engine written in Rust on top of `wgpu`. One codebase compiles natively (Metal on macOS, Vulkan on Linux) and to `wasm32-unknown-unknown` (browser WebGPU). Every meaningful activation point in a language model is exposed as a named *site* that can be read or written at runtime without recompiling the model.

This document records the architecture, the site vocabulary across all target model families, the runtime hook and GPU-state contracts, and the phase plan.

---

## 1. Core Decision: Own WGSL Kernels on `wgpu`

We build directly on `wgpu` with our own WGSL compute kernels rather than wrapping Burn/CubeCL or ONNX Runtime Web:

1. **Exact control over site boundaries and numerics.** Interpretability hooks must land at exact semantic points (e.g., `down_proj` input after SiLU×up, `o_proj` input after elementwise gating, post-`q_norm` pre-RoPE queries, DeltaNet query-neuron key and query sides) and accumulate in `f32` to avoid `f16` overflow on massive late-layer activations. Direct kernel dispatch guarantees no graph compiler fuses away or reorders a site.
2. **Small dependency and wasm footprint.** `melatonin-core` depends only on `wgpu`, `bytemuck`, `serde`, `serde_json`, `safetensors`, `half`, `thiserror` (and `pollster` on native). There is no autodiff graph, no framework runtime, and no MLIR/TVM toolchain.
3. **Clean surface for the optimization pass.** Every op lives behind a small `Ops` dispatch boundary and standalone WGSL shaders. A later performance pass can replace tiled GEMM, naive attention, or `f32` weights with subgroup-accelerated GEMM, FlashAttention, or quantized weight kernels one shader at a time without touching model graphs, sites, or hooks.
4. **No framework lock-in.** The MLC/TVM forks in `drowse.ai` ended up coupling steering semantics to compiler internals. Keeping the engine small and explicit prevents that failure mode.

---

## 2. System Architecture

### 2.1 Workspace and Crate Split

```
crates/
  melatonin-core/     # Pure Rust + wgpu engine (native + wasm32-unknown-unknown), including wire.rs
  melatonin-py/       # PyO3 native extension for Python parity tests and research
  melatonin-wasm/     # wasm-bindgen + TS bindings for browser WebGPU
js/src/               # TypeScript wrapper & zero-dep HF BPE Tokenizer (@stdlogits/melatonin)
dist/                 # Committed JS + .d.ts + wasm build artifacts (Logprob pattern)
python/
  melatonin/          # Thin ergonomic Python wrapper over melatonin_native
scripts/
  make_fixtures.py    # Deterministic tiny random parity checkpoints (gitignored fixtures/)
tests/
  test_*_parity.py    # Live HF + neuron-lens + C2 parity suites
  browser_*.mjs       # Headless Chromium WebGPU smoke & real-model verification
```

`melatonin-core` has zero Python or filesystem-only assumptions in its core execution path. Weight loading goes through a `WeightSource` trait (memory-mapped files on native; byte slices / streamed chunks on wasm32), and GPU readback is natively `async` (`wgpu::BufferSlice::map_async`), wrapped in `pollster::block_on` only at synchronous native entry points.

### 2.2 Device, Limits, and Buffers (`device.rs`, `tensor.rs`)

- **`GpuContext`** owns `wgpu::Instance`, `wgpu::Adapter`, `wgpu::Device`, and `wgpu::Queue`, plus cached `wgpu::Limits`.
- **Adapter limits:** On creation, `melatonin` requests the adapter's supported `max_storage_buffer_binding_size` and `max_buffer_size` (falling back gracefully on constrained WebGPU implementations).
- **Large-matrix row sharding:** Vocabulary matrices (`embed_tokens`, `lm_head`) easily exceed WebGPU's 128 MiB default `max_storage_buffer_binding_size` in `f32` (e.g., Qwen3's `[151936, 1024]` is 593.5 MiB in `f32`). Every weight matrix is stored as a `Matrix` composed of one or more contiguous row chunks, each guaranteed `<= max_storage_buffer_binding_size`. On Metal/Vulkan where the limit is >= 1 GiB, `chunks.len() == 1` with zero overhead; in browsers with smaller limits, `embed_tokens` and `lm_head` automatically shard across the vocabulary dimension.
- **Per-pass `UniformArena`:** A forward pass encodes all ops and hooks into a single `wgpu::CommandEncoder` and calls `queue.submit` once. Uniform structs are appended into chunked `UNIFORM | COPY_DST` buffers (256-byte aligned, matching `min_uniform_buffer_offset_alignment`) using dynamic offsets, uploaded once before submit. This avoids per-dispatch buffer allocation and prevents `queue.write_buffer` races.
- **Scratch `BufferPool`:** Activation `Tensor`s wrap a pooled `Arc<wgpu::Buffer>` keyed by byte size. When a layer's temporary tensor is dropped (and not retained in a cache or capture), its buffer returns to the pool for the next layer. Because `wgpu` synchronizes storage buffer accesses across compute passes in submission order, a 28-layer pass uses O(1 layer) scratch memory.
- **Precision policy:**
  - **Activations & compute:** All activations, residuals, norm statistics, softmax, KV cache, DeltaNet recurrent state, hook payloads/`StateBank`, and matmul accumulators are always **`f32`** regardless of `WeightDtype`.
  - **`WeightDtype::F32` (default for native safetensors):** All weights are stored in `f32` (`bf16` and `f16` safetensors are decoded cleanly to `f32` on load).
  - **`WeightDtype::F16` (default for browser safetensors):**
    - **Stored as packed IEEE `f16`** (two `f16` values per `u32`, unpacked via `unpack2x16float` inside matmul/embedding/gather kernels with `f32` accumulation — no `shader-f16` extension required): **all 2-D `Matrix` weights**, namely token embeddings (`embed_tokens`, `wte`, `embed_in`), unembeddings (`lm_head`, `embed_out`), all attention/DeltaNet/MLP/router/shared-expert linear projections (`q/k/v/o_proj`, `c_attn`, `c_proj`, `c_fc`, `query_key_value`, `dense*`, `in_proj_*`, `out_proj`, `attn_gate`, `gate/up/down_proj`), and Gemma 4 PLE 2-D projections. These account for >99% of model parameters and VRAM.
    - **Intentionally kept in `f32`:**
      1. **All 1-D parameters** — norm weights and LayerNorm biases (`ln1`, `ln2`, `post_attn_norm`, `mlp.post_norm`, `q_norm`, `k_norm`, `o_norm`, `embed_norm`, `norm_final`, `ple.*_norm`), all linear projection biases, and DeltaNet per-head `A_log` / `dt_bias` — because they represent <0.1% of memory while directly governing variance reductions, residual scaling, and exponential decay.
      2. **Learned positional embeddings (`wpe.weight` in GPT-2, `[max_pos, d_model]`)** — small (3.0 MiB for GPT-2) and added directly into the `f32` residual stream by `ADD_POS_EMBED_WGSL`.
      3. **Small depthwise conv weights (`conv1d.weight`, `[C, K]` with `K = 4`) and per-layer scalars (`layer_scalar` in Gemma 4)** — negligible size and numerically sensitive in recurrent state / block scaling.
      4. **3-D stacked sparse MoE expert tensors (`experts.gate_up_proj`, `experts.down_proj`)** — currently stored as `f32` `Tensor`s for the MoE dispatch kernels (packing deferred to the kernel optimization pass).
    - **Parity expectation:** Both native (`SafetensorsDir`) and browser (`WasmWeightBuilder`) follow this exact split bit-for-bit (`0.000e+0` native vs browser `f16`). For checkpoints authored in `f16` (e.g. `EleutherAI/pythia-70m`), packed `f16` is lossless vs `f32`. For checkpoints authored in `f32` (e.g. `openai-community/gpt2`), quantizing the 2-D matrices to IEEE `f16` (10-bit mantissa) intentionally produces ~`2–3e-4` relative logit delta against `f32` (measured `rel = 2.88e-4`, `cos = 1.00000000`, exact 32-token greedy parity, `239.1 MiB` vs `474.7 MiB` weight memory).
  - **`WeightDtype::Q4F32` (v0.4.0, auto-selected for MLC checkpoints):** Stores published MLC-LLM `q4f32_1` 2-D matrices natively as paired `(q_weight: u32[out, in/8], q_scale: f32[out, in/32])` GPU buffers per chunk — 8 nibbles per `u32`, group size 32, symmetric zero-point `7.0`: `w = (f32((word >> (4 * i)) & 15u) - 7.0) * scale`. Norms and 1-D parameters remain `f32`. Both `raw` and `f32-to-bf16` MLC shard encodings are decoded cleanly (`uint32` records stay raw 4-byte `u32`), fused `c_attn` and `gate_up_proj` matrices are row-sliced in packed Q4 space at load time with zero dequantization, and pre-offset MLC norms (`gemma3_text`, `qwen3_5`) select `RmsNormMode::Standard`.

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
  - `embed`: token lookup (sharded over vocab chunks; supports `F32`, packed `F16`, and `Q4F32` dequant-on-read) with optional scale.
  - `linear`: `Y = X @ W^T (+ b)`. Dispatches a coalesced row-reduction **GEMV** shader for `M <= 4` (decode) and a shared-memory **tiled GEMM** shader for `M > 4` (prefill), iterating over `Matrix` row chunks. For `WeightDtype::Q4F32`, decode uses a 32×4 warp-per-row GEMV (`vec4<u32>` = 1 full 32-nibble group per lane iteration, factoring the group scale out of the 32-term inner dot product) and prefill uses a 32×32 register-blocked (2×2 per thread, 16×16 WG) tiled GEMM with `TK = 32` aligned to Q4 group boundaries (`dequantize once into shared memory, reuse 32×`). Static weight reads (`embed_rows`, `unembed_rows`, `neuron_weights`, `head_weights`) and vocabulary lens ops (`lens_read`, `s_lens_footprint`) dequantize `Q4F32` chunks on GPU so callers always receive exact `f32`.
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

### 2.5 Runtime Hook API (`hooks.rs`, `ops/hook_ops.rs`, `wire.rs`)

A `HookProgram` maps `SiteId -> Vec<SiteAction>` and optionally declares persistent `StateBank` slots (`state_slots: BTreeMap<String, usize>`). Every registered action receives a sequential global `action_id: usize` (`0..program.action_count()`) in registration (or wire `actions` array) order.

#### Per-Site Execution Ordering (`before_writes`)

- By default (`before_writes: false`), actions on a site execute in exact registration order, so a read registered before a write sees the pre-write activation and a read registered after a write sees the post-write activation.
- Setting `before_writes: true` on a `Read`, `ReadUnits`, or `CacheToGpu` action forces it to run in a pre-write pass before any write on that site, even when appended after writes (e.g., appending diagnostic reads to a wire program without shifting existing write `action_id`s used by `PreparedHookProgram::set_active`). Within each pass (pre-write, then normal), actions execute in registration order.

Every action carries:
- **`positions: PositionSpec`**: `All`, `Last`, `Range { start, end }`, `Indices(Vec<u32>)` (relative to the current pass's `0..T`), `Absolute(Vec<u32>)` (matched against `pos_offset + t`), or `FromAbsolute(usize)` (matches every position with `pos_offset + t >= start`, e.g., `FromAbsolute(1)` skips attention-sink position 0 during prefill and matches every decode step).
- **`phase: PhaseFilter`**: `Any`, `PrefillOnly`, `DecodeOnly`, or `StepRange { start, end }`.

#### Prepared Programs, Active Masks, and Derived-Site Gating

`PreparedHookProgram::prepare` pre-uploads all static host payloads (`Add`, `ProjectOut`, `SetUnits`, `ScaleShiftUnits`, `MeanAblateUnits`, `ReadUnits`, `Patch(HostData)`, `CustomWgsl` params) and pre-compiles custom WGSL pipelines once, enabling zero-upload decode steps.

Each `PreparedHookProgram` maintains a per-action `active: Vec<bool>` mask indexed by `action_id` (`0..num_actions()`, initialized to all `true`), toggled on the host before any forward pass without re-preparing:
- `set_active(&mut self, mask: &[bool]) -> Result<()>`
- `set_action_active(&mut self, action_id: usize, active: bool) -> Result<()>`
- `set_all_active(&mut self, active: bool)`
- `num_actions(&self) -> usize`, `active(&self) -> &[bool]`, `is_active(&self, action_id: usize) -> bool`

`HookRunner::has_site(site)` and `HookRunner::has_write(site)` return `true` **only** if at least one action on `site` is active (`active[id] == true`), matches the current `RunContext` (`phase.matches(ctx.phase, ctx.step)`), **and** selects at least one position (`positions.has_any(ctx.seq_len, ctx.pos_offset)`). Expensive derived sites — such as sparse MoE dense `blocks.{L}.mlp.act` (`[B, T, E*I + I_sh]`), MoE `mlp.expert_norm`, and Gated DeltaNet `attn.query_key` / `attn.query_read` — are therefore skipped completely when their hooks are disabled or phase-filtered (for instance, keeping an MoE `mlp.act` hook inactive or `DecodeOnly` during a long prefill avoids exceeding WebGPU's 128 MiB storage-binding limit).

Moreover, when a sparse MoE `blocks.{L}.mlp.act` site has **only** active read/cache actions (no active write) selecting a strict subset of sequence positions (`HookRunner::read_only_positions`, e.g., `PositionSpec::Last` for a gate read during a long prefill), `melatonin` materializes only the compact `[B, n_sel_pos, E*I + I_sh]` slice via `moe_dense_act_scatter_positions` (passing `single_pos` inline in the uniform for 1-position reads with zero position uploads) instead of the full `[B, T, E*I + I_sh]` buffer.

#### Reads

- **`ReadFull`**: copies the full site (or selected positions) into a host-mappable staging buffer (`COPY_DST | MAP_READ`).
- **Positioned pattern reads:** a `ReadFull` of `attn.pattern` at chosen positions copies only those query rows, `[B, H, n_pos, T_total]`.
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
   Sets unit `u` (width `unit_width`, e.g., `1` for neurons, `head_dim` for heads) at selected positions to `values[i]` (scalar, per-unit `[n_units]`, or per-element `[n_units * unit_width]`). Covers zero-ablation (`values = 0`) and dataset mean-ablation (`values = precomputed_mean`).
4. **`ScaleShiftUnits { indices, scale, shift, unit_width }`**:
   Affine per-unit transform `x'[p, u * w + c] = scale * x[p, u * w + c] + shift` on selected units (`mlp.act`, `attn.z`, `mlp.expert_norm`, etc.). Both `scale` and `shift` independently accept scalar (`len == 1`), per-unit (`len == indices.len()`), or per-element (`len == indices.len() * unit_width`) buffers. Covers soft blending toward a precomputed mean (`scale = 1 - alpha`, `shift = alpha * mean`) and unit gain modulation.
5. **`MeanAblateUnits { indices, unit_width }`**:
   Computes each requested unit's mean across all `(batch, position)` rows of the current pass directly on the GPU, then overwrites the selected positions with that mean (zero host round trip).
6. **`Patch { source, alpha }`**:
   Replaces (or blends with `alpha`: `x = (1 - alpha) * x + alpha * src`) selected positions/units from a GPU-resident cached tensor (`ActivationCache` or uploaded buffer).
7. **`CustomWgsl { source, entry_point, params, uniforms, state_slot, workgroups }`**:
   Runs an arbitrary user-supplied WGSL compute shader cached in `KernelCache`, bound through a fixed `@group(0)` ABI:
   ```wgsl
   struct HookContext {
       batch: u32,
       seq_len: u32,
       dim: u32,          // flattened per-token feature width
       pos_offset: u32,   // KV/recurrent sequence position offset
       phase: u32,        // 0 = prefill, 1 = decode
       step: u32,         // decode step index (0 during prefill)
       pos_start: u32,    // first resolved position (legacy range bound)
       pos_end: u32,      // last resolved position + 1 (legacy range bound)
       n_pos: u32,        // number of resolved positions in @binding(4)
       n_rows: u32,       // batch * n_pos (total selected rows)
       grid_x: u32,       // X dimension of the dispatched workgroup grid
       flags: u32,        // bit 0 (HOOK_FLAG_COLD = 1u): 1 on cold sequence start, 0 on continuation
       // Bytes 48..80: 8 user uniform u32 scalars (declare as u0..u7: u32 OR uniforms: array<vec4<u32>, 2>)
       u0: u32, u1: u32, u2: u32, u3: u32,
       u4: u32, u5: u32, u6: u32, u7: u32,
   };

   @group(0) @binding(0) var<storage, read_write> site_data: array<f32>;
   @group(0) @binding(1) var<uniform> ctx: HookContext;
   @group(0) @binding(2) var<storage, read> params: array<f32>;
   @group(0) @binding(3) var<storage, read_write> state: array<f32>;
   @group(0) @binding(4) var<storage, read> positions: array<u32>;
   ```
   - **Uniform scalars (`uniforms: [u32; 8]`):** Carried in `var<uniform>` (`HookContext` bytes 48..80), so WGSL uniformity analysis (Naga/Metal and Tint/WebGPU) treats them as uniform across invocations. Kernels can use `ctx.u0`..`ctx.u7` (or `array<vec4<u32>, 2>`) as loop bounds or branch conditions around `workgroupBarrier()` without fixed-count tile padding, and `bitcast<f32>(ctx.u*)` for uniform float scalars.
   - **Cold sequence hint (`flags` bit 0, `HOOK_FLAG_COLD = 1`):** Set to `1` when a forward starts a new sequence (`phase == Prefill && pos_offset == 0`, or explicit `cold = true` in standalone dispatch) and `0` when continuing a sequence (`phase == Decode` or `pos_offset > 0`), so kernels need not guess cold vs warm from `seq_len == 1 && n_rows == 1`.
   - **Workgroup dispatch (`CustomWorkgroups`):**
     - `Auto`: `dispatch_2d(batch * seq_len * dim, 256)` — one thread per element for flat elementwise kernels.
     - `PerRow`: `dispatch_rows(batch * n_pos)` — **exactly one workgroup per selected `(batch, pos)` row**, flattened over a 2D grid (`grid_x <= 65,535`, `grid_y = ceil(n_rows / grid_x)`, `grid_z = 1`). Kernels recover the row and position via:
       ```wgsl
       let row = wg.y * ctx.grid_x + wg.x;
       if (row >= ctx.n_rows) { return; }
       let b = row / ctx.n_pos;
       let p = positions[row % ctx.n_pos];
       let base = (b * ctx.seq_len + p) * ctx.dim;
       ```
       Unlike `Auto`, `PerRow` works cleanly when `dim < 256` and when `n_rows > 65,535`, and visits only exact resolved positions (including non-contiguous `PositionSpec::Indices`).
     - `Explicit([x, y, z])`: caller-specified 3D workgroup counts (validated against adapter limits).
   - **Standalone model-free dispatch:** `Ops::run_custom_wgsl_async` / `run_custom_wgsl_blocking` (Rust) and `melatonin.run_custom_wgsl(source, data, ...)` (Python, using a lazily cached `Ops` / `KernelCache`) dispatch a `CustomWgsl` kernel directly on any `[rows, d]` or `[B, T, d]` float32 tensor with given `params`, `uniforms`, `state`, `positions`, `workgroups`, and `cold` hint through the exact same `HookRunner` ABI — no model fixture required.
   - **Dummy fallbacks & backward compatibility:** When `params` is empty, `@binding(2)` binds a read-only dummy storage buffer; when `state_slot` is `None`, `@binding(3)` binds a separate read-write dummy storage buffer so WebGPU usage validation never sees a conflicting read+write alias. Legacy shaders declaring only the first 8 `HookContext` fields (32 bytes) or 12 fields (48 bytes) and bindings `0..=3` remain valid because the dynamic uniform binding window is 256 bytes.

#### 2.5.1 HookProgram Wire Format Contract (v1)

External engines (such as `drowse-core`) drive `melatonin` without linking `melatonin-core` or `wgpu` by emitting a `(json, buffers)` pair decoded by `melatonin_core::decode_hook_program_wire` (and produced by `encode_hook_program_wire`). Both `melatonin-py` (`HookProgram.from_wire` / `to_wire`, `Model.prepare_hooks_from_wire`) and `melatonin-wasm` / `@stdlogits/melatonin` (`HookProgram.fromWire` / `toWire`, `MelatoninModel.prepareHooksFromWire`) parse through this single validator.

- **Envelope:**
  ```json
  {
    "format": 1,
    "state_slots": { "foot_0": 5 },
    "actions": [ ... ]
  }
  ```
  `state_slots` is optional (default `{}` and omitted when empty); each value must be an integer `>= 1` giving the `f32` length of a persistent `StateBank` slot auto-allocated on first use and zeroed in place across `Session::reset`.
- **Versioning & strictness:**
  - `HOOK_PROGRAM_WIRE_VERSION = 1`. Decoders strictly require `"format": 1` and return an error for any missing or unknown version. All v0.3 additions (`state_slots`, `before_writes`, `custom_wgsl.uniforms`) are backward-compatible optional fields whose omission preserves exact v0.2 meaning.
  - All structs enforce `deny_unknown_fields` — misspelled or unrecognized keys fail decoding immediately.
  - Binary payloads travel out-of-band in a parallel list of `f32` arrays (`buffers: &[&[f32]]` in Rust, `Float32Array[]` in JS, `list[np.ndarray]` in Python) referenced by 0-based `*_buf_idx` fields. Out-of-range indices fail decoding.
  - **Action ID contract:** `actions[i]` is registered with `action_id = i` (`0..actions.len()`), matching `PreparedHookProgram::set_active(&[bool])` index `i` 1-to-1.
- **Common tagged sub-objects:**
  - `positions` (defaults to `{"kind": "all"}`):
    - `{"kind": "all"}`
    - `{"kind": "last"}`
    - `{"kind": "range", "start": u, "end": u}`
    - `{"kind": "indices", "indices": [u32, ...]}`
    - `{"kind": "absolute", "indices": [u32, ...]}`
    - `{"kind": "from_abs", "start": u}`
  - `phase` (defaults to `{"kind": "any"}`):
    - `{"kind": "any"}`
    - `{"kind": "prefill"}`
    - `{"kind": "decode"}`
    - `{"kind": "step_range", "start": u, "end": u}`
  - `workgroups` (for `custom_wgsl`, defaults to `{"kind": "auto"}`):
    - `{"kind": "auto"}`
    - `{"kind": "per_row"}`
    - `{"kind": "explicit", "dims": [u32, u32, u32]}`
- **Action variants (`"op"` tag):** All variants accept optional `positions` and `phase`.

| `"op"` | Required fields | Optional fields (default) |
|---|---|---|
| `"read"` | `site` | `tag` (`null` -> `site`), `before_writes` (`false`) |
| `"read_units"` | `site`, `indices` | `tag` (`null` -> `site`), `unit_width` (`1`), `before_writes` (`false`) |
| `"cache"` | `site`, `slot` | `before_writes` (`false`) |
| `"add"` | `site`, `buf_idx` | `scale` (`1.0`) |
| `"project_out"` | `site`, `read_buf_idx`, `write_buf_idx`, `rank`, `dim` | `scale` (`1.0`); both buffers must have length `rank * dim` |
| `"set_units"` | `site`, `indices`, `val_buf_idx` | `unit_width` (`1`) |
| `"scale_shift_units"` | `site`, `indices`, `scale_buf_idx`, `shift_buf_idx` | `unit_width` (`1`) |
| `"mean_ablate_units"` | `site`, `indices` | `unit_width` (`1`) |
| `"patch"` | `site`, and **exactly one** of `buf_idx` or `cache_slot` | `shape` (`null` -> `[buf.len()]`), `alpha` (`1.0`) |
| `"custom_wgsl"` | `site`, `source` | `entry_point` (`"main"`), `params_buf_idx` (`null`), `uniforms` (`[]`, max 8 `u32`s zero-padded to `[u32; 8]`), `state_slot` (`null`), `workgroups` (`{"kind": "auto"}`) |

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

- **`StateBank`:** Maps user-named slots (`String -> Tensor`) to persistent GPU storage buffers that survive across decode steps without host round trips and bind to `CustomWgsl` at `@binding(3)`:
  - **Declared (persistent) slots:** Registered on a `HookProgram` via `declare_state(name, len)` / wire `"state_slots"` or directly via `Session::declare_state(ctx, name, len)`. Forward passes call `Session::ensure_state_slots` automatically to zero-allocate any missing declared slot (validating length if already present). `Session::reset(ctx)` **zeroes declared slots in place** (`queue.write_buffer`) without reallocating their GPU buffers, so reused `PreparedHookProgram`s need zero host bookkeeping across generations.
  - **Ad-hoc slots:** Created via `create_zeros(ctx, name, len)` / `set_f32(ctx, name, data)` without declaration. `Session::reset(ctx)` drops ad-hoc slots.
  - **In-place updates & explicit clear:** `write_f32(ctx, name, data)` (`Session::write_state`), `zero_slot(ctx, name)` (`Session::zero_state`), and `zero_all(ctx)` (`Session::zero_all_state`) overwrite existing slot buffers in place; `Session::clear_state()` (`StateBank::clear()`) explicitly drops every slot, including declared ones.
- **KV prefix truncation (`Session::truncate(ctx, new_len)`):** Rewinds `pos` to `new_len` (`0 <= new_len <= pos`) so regenerate / fork flows reuse prefix KV caches without re-prefilling:
  - **Dense `KvCache` (`sliding_window: None`)**: O(1), zero GPU ops — linear layout preserves `0..new_len` intact.
  - **Sliding-window `KvCache` (`sliding_window: Some(w)`)**: O(1), zero GPU ops — `KvCache` currently stores linear `[B, n_kv_heads, max_seq, head_dim]` buffers with shader-side window masking, so prefix positions `0..new_len` remain intact.
  - **`SharedKv`**: O(1), zero GPU ops — shares the source layer's linear `KvCache`.
  - **`Recurrent` (Gated DeltaNet)**: `new_len == pos` is a no-op and `new_len == 0` delegates to `reset(ctx)`; any `0 < new_len < pos` is refused with `MelatoninError::Unsupported` rather than approximating, since fast-weight state `S` and causal conv tails cannot be rewound.
  - When `new_len < pos`, `step` rewinds by `old_pos - new_len` (saturating at `0`) and `StateBank` runs `reset_declared(ctx)` (zeroing declared slots in place and dropping ad-hoc slots) so stale branch state is never reused; hosts snapshotting custom state can call `write_state` afterward.
- **Logits selection (`LogitsMode`):** `forward_with_logits_*` / `forward_prepared_with_logits_*` (Python `logits="all"|"last"|"none"|{"positions":[...]}`, JS `ForwardOptions.logits`) control which positions execute `lm_head` and allocate logits scratch (`All` default; `Last`, `None`, and `Positions` skip unrequested rows and avoid the `[B, T, V]` scratch allocation, rejecting `None` if site `"logits"` has an active hook). `sample_next` and `generate_greedy` use `LogitsMode::Last`.
- **Resident lens matrices (`LensMatrix`):** `model.create_lens_matrix` / `model.createLensMatrix` uploads a `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` matrix once to GPU memory and reuses it across `lens_read` and `s_lens_footprint` via `lens_layer` / `k_layer` without per-call host-to-GPU upload (the inline array path remains supported).
- **Standalone custom-kernel runner (`run_custom_wgsl` / `runCustomWgsl`):** Both Python (`melatonin.run_custom_wgsl`) and WASM/JS (`ctx.runCustomWgsl` / top-level `runCustomWgsl`) expose `Ops::run_custom_wgsl_async` to dispatch any `@group(0)` custom WGSL shader on a `[rows, d]` or `[B, T, d]` buffer without loading a model.
- **Position- and phase-dependent programs:** Every forward pass constructs a `RunContext { phase, pos_offset, step, batch, seq_len }`. `PhaseFilter` and `PositionSpec::Absolute` gate hook execution without mutating the `HookProgram`, and `HookContext` passes `pos_offset`, `phase`, `step`, `n_pos`, `n_rows`, `grid_x`, `flags` (`HOOK_FLAG_COLD`), and `uniforms: [u32; 8]` into every custom GPU hook shader.

### 2.7 Native vs. `wasm32-unknown-unknown`

| Concern | Native (Metal / Vulkan) | Browser (`wasm32-unknown-unknown`) |
|---|---|---|
| Async runtime | `pollster::block_on` at sync API boundary | `wasm-bindgen-futures` -> JS `Promise` |
| Buffer readback | `map_async` + `device.poll(PollType::wait_indefinitely())` | `map_async` awaited via oneshot/Promise |
| Weight loading | `File` / `memmap2` from local HF cache | `fetch` / `ArrayBuffer` chunks via `WeightSource` |
| Large vocab buffers | Single buffer if adapter limit permits | Automatic row-sharding under `max_storage_buffer_binding_size` |
| Shaders | Identical WGSL | Identical WGSL |

`melatonin-core` compiles cleanly for `--target wasm32-unknown-unknown` from Phase A onward.

### 2.8 Testing and Parity Strategy

- **No committed goldens.** Every parity test runs live against HF `transformers` (5.27.1, `torch` 2.15, `fp32` on CPU) using the exact same checkpoint and input token IDs.
- **Tiny random fixtures:** `scripts/make_fixtures.py` generates deterministic tiny random checkpoints into `fixtures/` (gitignored) exercising architectural edge cases (GQA, `head_dim != hidden_size / n_heads`, tied and untied embeddings, `q_norm`/`k_norm`, etc.).
- **Real checkpoints:** Tests also run against cached real checkpoints (`Qwen/Qwen3-0.6B` in Phase A; `Qwen/Qwen3.5-0.8B`, `allenai/Olmicro-275M-base`, etc. in Phase B) with `HF_HUB_OFFLINE=1`.
- **Three parity invariants:**
  1. Every named site matches HF within documented per-site `max_abs` and `cos_sim` tolerances.
  2. Hook parity: identical interventions via PyTorch forward hooks and `melatonin` write hooks produce matching downstream activations and logits.
  3. Greedy decode parity: prefill + 32 KV-cached decode steps produce identical token IDs.

### 2.9 Lens Bundles (`lens_bundle/`)

The lens ops of §2.6 apply whatever matrix they are given. `lens_bundle` turns a `stdlogits.lens.v1` bundle (raw
lenses, their Hessians, residual covariances) into the matrices `rslens.RSLenses` applies, so the readout law has one
definition for Python, wasm and JS. `rslens` is the reference; `tests/test_lens_bundle_parity.py` compares against it.

- **CPU, f64.** The law needs symmetric eigendecompositions, which `linalg.rs` provides (Householder
  tridiagonalisation and implicit-shift QL) without a linear-algebra dependency in the downloaded wasm. A matrix costs
  seconds at `d = 1152`, so browser callers run it in a Worker and keep the result.
- **One plane at a time.** A `LensBundle` owns the file's bytes and decodes `[d, d]` planes on demand. In a browser the
  whole file is in wasm memory, which wasm32 caps at 4 GiB.
- **Refuse rather than approximate.** `basis` and BAR bundles, disagreeing shapes and non-finite values are errors.
- **Where we differ from `rslens`.** Matrices are computed in f64 and returned as f32 whatever the bundle's dtype, and
  the vocabulary Grams accumulate in f64 (`rslens` sums f32 blocks of an f32 vocabulary). Under a LayerNorm final norm
  the readout Gram has a null mode, and where the Hessians are zero (a penultimate R-lens pads its last layer so) no
  noise floor covers it. `rslens` 1.1.1 projects the mode out, as f64 leaves it out here. In 1.1.0 an f32 vocabulary's
  rounding decided whether the pseudoinverse kept it, and `r_read` at that layer could be wrong by its whole size.
  Applying an R matrix through `lens_read_layers` runs the model's own final norm, which also divides by the RMS (and
  adds a LayerNorm's bias), where `rslens`' read methods apply only its centring and gain. Under an RMSNorm the token
  ranking is the same and the probabilities are not `rslens`' logits' softmax.

---

## 3. Site Vocabulary Across All Target Architectures

All site names follow `<scope>` or `blocks.{L}.<sublayer>.<point>`. Every architecture advertises its exact list of sites via `Model::sites()`.

### 3.1 Common Top-Level Sites

| Site | Shape | Notes |
|---|---|---|
| `embed` | `[B, T, d_model]` | Residual stream entering block 0. Includes `sqrt(d_model)` scale in Gemma 3/4, `embed_scale` + `embed_norm` in Olmicro, and `wte + wpe` in GPT-2. |
| `embed.raw` | `[B, T, d_model]` | Pre-`embed_norm` scaled embedding (Olmicro only). |
| `resid_final` | `[B, T, d_model]` | What `norm_final` reads in a routed model: the readout router's mixture (Sprout only). |
| `route_final` | `[B, T, S]` | Share of the embedding and of each cell in `resid_final` (Sprout only). |
| `norm_final` | `[B, T, d_model]` | Output of final norm (`model.norm`, `final_layer_norm`, `ln_f`) entering `lm_head`. |
| `logits` | `[B, T, vocab_size]` | Output of `lm_head` (after `final_logit_softcapping` in Gemma 3/4 when set). |

### 3.2 Common Block Backbone (`blocks.{L}.*`)

Three norm layouts cover the families with one residual stream (matching `neuron-lens/neuron_lens/anatomy.py`):

- **Pre-norm** (`qwen3`, `qwen3_moe`, `qwen3_5`, `qwen3_5_moe`, `olmo_hybrid` DeltaNet layers, `gpt_neox`, `gpt2`):
  `resid_pre` -> `ln1.out` -> mixer -> `attn.out` -> `resid_mid` -> `ln2.out` -> MLP -> `mlp.out` -> `resid_post`.
  *(For `gpt_neox` with `use_parallel_residual=true`, both `ln1.out` and `ln2.out` read `resid_pre`, `resid_mid` is omitted, and `resid_post = resid_pre + attn.out + mlp.out`.)*
- **Sandwich / peri-norm** (`gemma3_text`, `gemma4`, `olmicro`):
  `resid_pre` -> `ln1.out` (`input_layernorm`) -> mixer -> `attn.proj` -> `attn.out` (after `post_attention_layernorm`) -> `resid_mid` -> `ln2.out` (`pre_feedforward_layernorm` / `ffn_layernorm`) -> MLP -> `mlp.proj` -> `mlp.out` (after `post_feedforward_layernorm`) -> *(Gemma 4 PLE `ple.out` if enabled, then `layer_scalar`)* -> `resid_post`.
- **Post-norm only** (`olmo3`, `olmo_hybrid` softmax attention layers):
  `resid_pre` -> mixer -> `attn.proj` -> `attn.out` (after `post_attention_layernorm`) -> `resid_mid` -> MLP -> `mlp.proj` -> `mlp.out` (after `post_feedforward_layernorm`) -> `resid_post`. (`ln1.out` and `ln2.out` are omitted.)

**Routed residual** (`sprout`): there is no single stream. Layers are grouped into cells of `routing_block_size` (four). Before each sublayer a router scores the embedding, the sum each finished cell left and the running cell, and the sublayer reads the softmax-weighted mixture; a last router mixes the embedding and the cells for `norm_final`. A sublayer adds its output to the running cell.

| Site | Shape | Meaning |
|---|---|---|
| `blocks.{L}.route_pre` | `[B, T, S]` | Share of each source in what the mixer reads. Absent at layer 0, which reads the embedding. |
| `blocks.{L}.resid_pre` | `[B, T, d_model]` | That mixture. |
| `blocks.{L}.cell_mid` | `[B, T, d_model]` | The running cell after the mixer. |
| `blocks.{L}.route_mid` | `[B, T, S]` | Share of each source in what the MLP reads. |
| `blocks.{L}.resid_mid` | `[B, T, d_model]` | That mixture. |
| `blocks.{L}.resid_post` | `[B, T, d_model]` | The running cell after the MLP. |

`S` counts the embedding, the finished cells and, inside a cell, the running one, in that order. With the shares held still, a write of layer `W` reaches a reader multiplied by the share of `W`'s cell. A write to `resid_pre` or `resid_mid` changes what that sublayer reads and nothing else; one to `cell_mid` or `resid_post` changes the cell, so every later reader of the cell gets it. `ops/route.rs` mixes the sources and applies the reader's RMSNorm in one pass; its weights, sources and outputs fill the eight storage buffers of a stage, so a router takes at most five sources.

### 3.3 Mixer Sites (`blocks.{L}.attn.*`)

#### Softmax Attention
Used by: `qwen3`, `qwen3_moe`, `qwen3_5` (`full_attention`), `qwen3_5_moe` (`full_attention`), `gemma3_text`, `gemma4`, `olmo3`, `olmo_hybrid` (`full_attention`), `olmicro` (`full_attention`), `sprout` (`full_attention`), `gpt_neox`, `gpt2`.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.attn.q` | `[B, T, n_heads, head_dim]` | Queries after `q_norm` (where present: Qwen3/3.5, Gemma 3/4, OLMo 3, Olmo Hybrid, Olmicro), pre-RoPE. |
| `blocks.{L}.attn.k` | `[B, T, n_kv_heads, head_dim]` | Keys after `k_norm` (where present), pre-RoPE. (Omitted on Gemma 4 KV-shared layers.) |
| `blocks.{L}.attn.v` | `[B, T, n_kv_heads, head_dim]` | Values after `v_norm` (Gemma 4). (Omitted on Gemma 4 KV-shared layers.) |
| `blocks.{L}.attn.q_rot` | `[B, T, n_heads, head_dim]` | Queries after RoPE (omitted on `gpt2` and NoPE layers such as Olmicro `full_attention`). |
| `blocks.{L}.attn.k_rot` | `[B, T, n_kv_heads, head_dim]` | Keys after RoPE, written to KV cache (omitted on `gpt2`, NoPE, and KV-shared layers). |
| `blocks.{L}.attn.q_map` | `[B, T, n_heads, head_dim]` | Queries after the head's bilinear map, `q B`, as they meet the keys (Sprout only). |
| `blocks.{L}.attn.pattern` | `[B, n_heads, T_q, T_total]` | Attention probabilities post-softmax. |
| `blocks.{L}.attn.gate` | `[B, T, n_heads * head_dim]` | Elementwise output gate pre-sigmoid (`qwen3_5` `q_proj` gate half; `olmicro` `attn_gate`). |
| `blocks.{L}.attn.z_pre_gate` | `[B, T, n_heads, head_dim]` | Ungated head outputs before `sigmoid(gate)` (gated attention layers only). |
| `blocks.{L}.attn.z` | `[B, T, n_heads * head_dim]` | **Input to `o_proj`/`dense`/`c_proj`** (with gate applied when gated). **Head `h`** is slice `h` of width `head_dim`; in gated layers, coordinate `h * head_dim + c` is **attention neuron `n`**. |
| `blocks.{L}.attn.proj` | `[B, T, d_model]` | Output of `o_proj` before `post_attention_layernorm` (sandwich/post-norm layers only). |
| `blocks.{L}.attn.out` | `[B, T, d_model]` | Mixer contribution added to the residual stream. |

#### Gated DeltaNet (`linear_attention`)
Used by: `qwen3_5`, `qwen3_5_moe`, `olmo_hybrid`, `olmicro`, `sprout`.

Using the same `blocks.{L}.attn.*` prefix means `attn.z` is always the input to the mixer's output projection (`out_proj` / `o_proj`) and always exposes heads and attention neurons uniformly.

| Site | Shape | Unit / Meaning |
|---|---|---|
| `blocks.{L}.attn.conv_out` | `[B, T, 2*key_dim + value_dim]` | Causal `conv1d` output before SiLU (stacked `[pre_q, pre_k, pre_v]`; separate `q/k/v_conv1d` in Olmo Hybrid / Olmicro). |
| `blocks.{L}.attn.q` | `[B, T, n_k_heads, d_k]` | L2-normalized scaled queries `q̂` (`d_k^{-1/2}`). |
| `blocks.{L}.attn.q_map` | `[B, T, n_k_heads, d_k]` | Queries after the head's bilinear map, `q̂ B`, as they read the state (Sprout only). |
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

**Bilinear attention (Sprout).** Queries and keys go through SiLU before their norms, so each of their channels is a neuron with a sign, and a head compares them through its own map: `q B kᵀ`. `head_weights` returns the maps as `qk_map` (`qkMap` in JS), `[n, d_k, d_k]` by row. `query_key` and `query_read` are not advertised there: a slot of the state belongs to a key channel alone, and the query channels reach it through `B`. The gate of these layers is a sigmoid (`o * sigmoid(gate)`).

In the static weight reads of a DeltaNet layer (`head_weights`, `ov_weights`), a `v` / `value` row is the projection row scaled by the sum of its conv taps: a read direction before the SiLU, so its dot with the mixer input is not `attn.v`.

**Query-neuron ablation semantics (Gated DeltaNet):**
A query neuron `n = h * d_k + c` owns row `c` of the recurrent state matrix `S_t` across key head `h`'s value heads. Its two sides correspond to two distinct causal interventions:
- **Key-side ablation (`blocks.{L}.attn.k` or `blocks.{L}.attn.query_key`):** Zeroing (or editing) channel `n` on `attn.k` directly edits `k̂_{t,c}`; writing to `attn.query_key` propagates back to `k̂_{t,c} = query_key'_{t,c} / max(β̄_t, 1e-30)` before the delta-rule update. Zeroing prevents slot `c` from writing `k̂_{t,c} u_t` into `S_t` and removes it from the prediction `k̂_t^T S_{t-1}` (while preserving existing decayed state from earlier tokens).
- **Query-side ablation (`blocks.{L}.attn.q`):** Zeroing (or editing) channel `n` on `attn.q` edits `q̂_{t,c}` before the readout `o_t = Σ_c q̂_{t,c} S_t[c, :]`. Zeroing stops slot `c` from contributing to `o_t` (and zeroes `attn.query_read` on channel `n`) while leaving the recurrent memory `S_t` intact for future tokens.
- **`blocks.{L}.attn.query_read` is a derived readout magnitude** (computed inside the recurrent pass only when hooked to keep the shader within WebGPU's 8-storage-buffer limit). Reads match `neuron_lens.qk_neurons.sides`; interventions target `attn.q` (read side) or `attn.k` / `attn.query_key` (write side).
- **L2-norm epsilon:** `melatonin` follows HF's `l2norm(x, eps=1e-6) = x * rsqrt(sum(x^2) + 1e-6)` so all forward activations and logits match HF to `~1e-6`. (`neuron_lens/qk_neurons.py` uses `F.normalize(eps=1e-6)` = `x / max(||x||, 1e-6)`, which agrees on trained weights for `pos >= 1` and differs only when `||x||^2 ~ 1e-6` such as 1-tap `conv1d` at position 0.)
- **Recurrent execution:** The delta-rule kernel runs sequentially over `t = 0..T` per `(batch, v_head)` workgroup carrying the same `S` and `conv_tail` buffers across steps, so full prefill, step-by-step decode, and mixed prefill-then-decode execute identical arithmetic.

### 3.4 MLP Sites (`blocks.{L}.mlp.*`)

#### Dense Gated MLP (SwiGLU / GeGLU)
Used by: `qwen3`, `qwen3_moe` (dense layers), `qwen3_5`, `gemma3_text`, `gemma4` (dense branch), `olmo3`, `olmo_hybrid`, `olmicro`, `sprout`.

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
| `blocks.{L}.mlp.act` | `[B, T, E*I + I_sh]` | **MoE neurons:** routed neuron `e*I + i` has activation `ρ * act(g) * u` (0 when unrouted); shared expert neuron `E*I + j` comes last with `σ(s) * act(g) * u`. Materialized only when `mlp.act` is hooked; writes sync back into active expert slots (`[B, T, top_k, I]`) and shared expert activations before `down_proj`. |
| `blocks.{L}.mlp.expert_out` | sparse `[B, T, top_k, d_model]` | Per-active-expert weighted output `down_proj_e(ρ * act_e)`. |
| `blocks.{L}.mlp.expert_norm` | `[B, T, E]` | **Expert activation:** `‖expert_out_e‖` (0 for inactive experts). Writing to `mlp.expert_norm` (e.g., `set_units(..., [e], 0.0)`) rescales active `expert_out[row, slot, :]` by `new_norm / old_norm` before combining into `mlp.out`. |
| `blocks.{L}.mlp.shared.act` | `[B, T, I_sh]` | Shared expert activation (with sigmoid gate) when present (`qwen3_5_moe`). |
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
| `sprout` | Pre-norm over a routed residual | `x/rms * w` | 3:1 bilinear Gated DeltaNet + bilinear Gated Full Attention (SiLU before the per-head `q_norm`/`k_norm`) | NoPE | SwiGLU | Block attention residuals (§3.2), a gain per branch, folded into the output projections in converted weights (`folded_branch_scales`) |
| `gpt_neox` | Pre-norm (parallel or sequential) | `LayerNorm` | MHA (fused `query_key_value`, bias) | Partial RoPE | Ungated GELU (`dense_h_to_4h`, bias) | `use_parallel_residual` |
| `gpt2` | Pre-norm | `LayerNorm` | MHA (fused `c_attn`, `Conv1D` transposed weights, bias) | Learned `wpe` | Ungated GELU (`c_fc`, bias) | `wte + wpe` at `embed` |

---

## 4. Phase Roadmap

### Phase A (Complete)
- `DESIGN.md` and Cargo workspace (`melatonin-core`, `melatonin-py`).
- Core `wgpu` runtime (`GpuContext`, `UniformArena`, `BufferPool`, `KernelCache`, `Ops`, `HookProgram`, `Session`/`Cache`/`StateBank`, `SafetensorsLoader` with `bf16 -> f32` and large-matrix row sharding).
- `qwen3` end-to-end (prefill, KV-cached decode, greedy generation, all sites readable and writable including dual-frame `ProjectOut`, `SetUnits`, `MeanAblateUnits`, `Patch`, and `CustomWgsl`).
- Live pytest parity harness against HF transformers on tiny random `qwen3` and `Qwen/Qwen3-0.6B` (per-site tolerances, hook parity, 32-step greedy decode).
- Verified `melatonin-core` builds cleanly for `wasm32-unknown-unknown`.

### Phase B — Architecture Coverage (Complete)
- Unified `DecoderModel` (`model/decoder.rs`) and Phase B WGSL kernels (`ops/shaders_b.rs`, `ops/deltanet.rs`, `ops/moe.rs`, `ops/norm.rs`, `ops/elem.rs`, `ops/rope.rs`): two-pass `LayerNorm`, `RMSNormGated`, `L2Norm`, exact erf GELU & Metal-safe clamped tanh GELU, `Conv1D` weight transpose, unaligned F32 safetensors decoding, YaRN and proportional RoPE, sliding-window attention, `GatedDeltaNet` (`causal_conv1d` + recurrent delta rule + `query_key`/`query_read`), sparse MoE (`topk_router`, active expert MLP, `expert_norm` rescaling, dense/sparse `mlp.act` sync), and `PositionSpec::FromAbsolute`.
- All 11 target model families loaded and verified live against HF transformers and `neuron-lens` (`attn_neurons`, `query_neurons`, `experts`): `qwen3`, `qwen3_moe`, `qwen3_5`, `qwen3_5_moe`, `olmicro`, `olmo_hybrid`, `olmo3`, `gemma3_text`, `gemma4` (both `gemma4_unified` / 12B and `gemma4` / E2B with PLE & KV sharing), `gpt_neox` (Pythia), and `gpt2`.
- Real checkpoint parity + 32-step greedy decode verified on `Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-0.8B`, `allenai/Olmicro-275M-base`, `EleutherAI/pythia-70m`, and `openai-community/gpt2`.

### Phase C — Browser Delivery & Generic Interpretability Ops (Complete)
1. **C0 fixes & numerical verification:**
   - **65,535 workgroup dispatch limit:** Every GPU compute dispatch in `ops/` uses 2D grid splitting (`dispatch_2d` / `dispatch_rows` with `grid_x <= 65535`, reconstructing linear job indices in WGSL), plus explicit adapter-limit validation on `CustomWgsl`. Verified via `test_oversized_dispatch_exceeding_65535_workgroups` (`N = 262,148` rows) and real `google/gemma-3-270m` (`vocab_size = 262,144`) full parity + 32-step greedy decode.
   - **Gemma 4 real configs:** Rebuilt `gemma4_12b_tiny` and `gemma4_e2b_tiny` directly from cached `google/gemma-4-12B` and `google/gemma-4-E2B` `config.json`s; every `text_config` option in both real configs is supported by `gemma.rs`.
   - **Pythia-70m conditioning vs HF fp64:** Verified against HF `float64` that the `~1e-4` relative spread at L3–L5 `attn.q`/`pattern` is softmax ill-conditioning on large-magnitude queries (`~233–969`), and `melatonin` is 1.5–3.1× *closer* to HF fp64 than HF fp32 on every worst site.
2. **C1 browser delivery (`crates/melatonin-wasm`, `@stdlogits/melatonin`, committed `dist/`):**
   - **Packed f16 weight storage (`WeightDtype::F16`):** 2D matrices pack two IEEE f16 values per `u32` and dequantize on the fly using core WGSL 1.0 `unpack2x16float` (no `shader-f16` extension required), halving GPU VRAM (0.8B model ~1.6 GB) while keeping all activations and accumulation `f32`.
   - **Pluggable `WeightSource` & streaming upload:** JS consumers implement `WeightSource` (`readText`, `readRange`, `size`) — e.g., `drowse.ai`'s OPFS cache — or use the built-in `HttpRangeWeightSource` (HTTP 206 Range requests, CORS-compatible with HF resolve URLs) or `InMemoryWeightSource`. `WasmWeightBuilder` + `PreloadedWeightSource` stream tensors one by one straight to WebGPU buffers so wasm32 linear memory never holds a full shard.
   - **Tokenizer choice:** Kept out of `.wasm` to avoid pulling regex/Unicode tables (~1.5–2.5 MB) into the wasm binary (`melatonin_wasm_bg.wasm` stays ~1.5 MB uncompressed). Shipped a lightweight zero-dependency TypeScript `Tokenizer` (`dist/tokenizer.js`) parsing HF `tokenizer.json` (ByteLevel and Metaspace BPE, added/special tokens, `encode`, `decode`, `resolveSingleToken`), verified exact against HF `AutoTokenizer` on `Qwen/Qwen3-0.6B`.
   - **Packaging & smoke test:** Committed `dist/` follows the Logprob pattern (`npm i github:stdlogits/melatonin#vX.Y.Z`) with `./scripts/check_wasm_dist.sh` verifying freshness, plus `tests/browser_smoke.mjs` verifying headless Chromium WebGPU against native `melatonin` on `qwen3_tiny` (f32 + packed f16), `qwen3_5_tiny`, C2 ops, and `Tokenizer`.
3. **C2 generic interpretability ops (`ops/shaders_c.rs`, `ops/interp.rs`, `PreparedHookProgram`):**
   - **Lens reads (`lens_read`, `s_lens_footprint`):** Sharded GPU vocab projection (`h @ J^T -> norm_final -> lm_head -> optional softcap`), two-stage blockwise `(max, sum_exp, sum_x_exp)` + exact top-k (`k <= 256`) + probe token gathers on GPU without pulling `[N, V]` to host; plus S-lens footprint projection over scaled `embed_tokens` with centering, covariance normalization, and token masking (one bit per vocabulary id, so a mask of any size costs each score one bit test).
   - **SAE encode & decode (`SaeWeights`):** GPU ReLU and JumpReLU SAEs with optional `b_dec` centering and `max_act` normalization, supporting dense encode, GPU top-k encode, and decode.
   - **Unit activity reducers (`top_units`):** Per-position `+` and `-` pole top-k (`k <= 64`) normalized by caller-supplied per-unit scales (`neuron-lens`'s `act_top`).
   - **Attention rows (`attn_rows`) & static weight reads (`embed_rows`, `unembed_rows`, `neuron_weights`, `head_weights`):** Gather directly from resident GPU weight matrices (F32 & packed F16, including GQA, Qwen3.5 gated `q_proj`, fused GPT-2/Pythia QKV, Gemma 4 KV sharing, and MoE routed + shared experts) so static reads match forward arithmetic bit-for-bit.
   - **Neuron write dots (`neuron_write_dots`):** `vectors [m, d] · down_proj[:, ids]` on the GPU for selected neurons (dense, ungated, and MoE routed + shared), without reading the weight back: one dispatch per weight shard reads each column segment through the same dequantization as the gathers (f32, packed f16, `q4f32_1`), with 8 row slices per column summed in workgroup memory. A full layer's contributions cost one `[m, n]` readback instead of a `[n, d]` gather.
   - **Neuron read dots (`neuron_read_dots`):** `vectors [m, d] · row(n)` for the gate and up rows of selected neurons, one submission and one `[2, m, n]` readback. A row is first taken as the MLP's norm reads it: times the gain, less its mean under a LayerNorm, and at unit length when asked. Stacked expert weights are refused.
   - **Head write dots (`head_write_dots`):** the same column dots over each selected head's `head_dim` columns of `o_proj` (`vectors [m, d] · o_proj[:, h·hd..(h+1)·hd]`), so a head's contribution `(g ⊙ γ)ᵀ W_O z_h` needs no `q`/`k`/`v`/`o` readback.
   - **Head write Grams (`head_write_grams`):** `[n_heads, head_dim, head_dim]`, each head's `o_proj` / `out_proj` write columns dotted with each other on the GPU, optionally mean-centred and scaled by `gamma [d]` first, so no weight is read back.
   - **OV reads (`ov_weights` / `ovWeights`):** the value row, gate row and write column of chosen OV attention neurons at a gated layer; a layer without a gate is refused. On a DeltaNet layer the value row is folded with the summed conv taps. `ov_write_dots` / `ovWriteDots` dots vectors with the write columns on the GPU.
   - **Lens transport (`lens_transport`):** rows `[c, m, d]` through `c` resident lens matrices in one submission and one readback (a pass per storage binding's worth of rows): `x @ Mᵀ` through the linear kernels (GEMV for up to 4 rows, tiled GEMM above), `x @ M` through the column-dot kernel reading `M` by columns, so neither orientation copies or transposes a matrix. A `LensMatrix`'s last holder destroys its planes on drop, so a freed lens leaves the GPU at once in the browser too.
   - **GPU sampling (`sample_next`):** Temperature (`<= 0` greedy argmax), top-k, top-p nucleus filtering, deterministic murmur3-seeded draw, exact full-vocab `entropy` and `logprob`, plus top-k alternatives and simultaneous hook reads.
   - **Prepared hook programs (`PreparedHookProgram`):** Pre-uploads all static hook payloads and pre-compiles custom WGSL shaders once; decode steps execute with zero payload allocations/uploads.

### Phase D — drowse.ai Integration & Performance Pass
1. **Engine contract v0.2 (Complete):** Per-forward `PreparedHookProgram` active masks gating `has_site`/`has_write` (preventing dense MoE `mlp.act` materialization when inactive or phase-filtered), sparse `ScaleShiftUnits`, versioned HookProgram wire format v1 (`wire.rs`, shared across Rust/Python/WASM), `CustomWorkgroups::PerRow` + `@binding(4)` resolved positions, and `Session::reset` clearing `StateBank` plus in-place `write_state`/`zero_state`.
2. **Engine contract v0.3 (Complete):** Declared persistent `StateBank` slots (`state_slots` in wire v1, auto-allocated on forward and zeroed in place across `Session::reset`, with explicit `clear_state()`), 8 user `u32` uniform scalars + `HOOK_FLAG_COLD` in `HookContext` for WGSL uniform-control-flow barrier loops, standalone model-free custom kernel dispatch (`Ops::run_custom_wgsl_*` / `melatonin.run_custom_wgsl`), compact selected-position read-only MoE `mlp.act` materialization, and `before_writes` pre-write read/cache ordering.
3. **Engine contract v0.3.1 (Complete):** Browser WASM/JS standalone custom-kernel runner (`ctx.runCustomWgsl` / `runCustomWgsl`), `LogitsMode` (`"all" | "last" | "none" | { positions }`) skipping unrequested `lm_head` rows and logits scratch (cutting `gemma-3-270m` prefill-512 pool peak from 538.5 MiB to 26.5–27.5 MiB and prefill-2048 from 2218.0 MiB to 170.0–171.0 MiB), GPU-resident `LensMatrix` / `MelatoninLensMatrix` handles (`[d, d]` and stacked `[L, d, d]`) reused across `lensRead` / `sLensFootprint`, and O(1) `Session::truncate(len)` for linear/sliding-window/shared KV caches (with clean `Unsupported` refusal for non-zero truncation on recurrent DeltaNet layers).
4. **`drowse-core` integration:** `drowse-core` emits melatonin's v1 wire format as data plus a `PerRow` custom WGSL kernel for curved-manifold steering whose foot lives in `StateBank`.
5. **MLC `q4f32_1` weights v0.4.0 (Complete):** Direct zero-conversion loader (`mlc.rs`, `MlcDir`, `WasmWeightBuilder::from_mlc`, `streamMlcWeightsToBuilder`) for published `stdlogits/drowse-web-*` checkpoints (`mlc-chat-config.json` + `tensor-cache.json` + `params_shard_*.bin`, both `raw` and `f32-to-bf16` encodings) through `WeightSource` (HTTP Range, in-memory, OPFS Blob, native mmap). Splits fused `c_attn` and `gate_up_proj` in packed Q4 space at load time, supports Gemma 3 linear RoPE scaling (`rope_scaling: { rope_type: "linear", factor }`), adds warp-per-row Q4 GEMV (`32×4`), register-blocked Q4 tiled GEMM (`32×32`, `TK=32`), Q4 embedding, and Q4 row/col weight gathers. All sites, hooks, `StateBank`, `lens_read`, `s_lens_footprint`, and static weight reads work unchanged. Verified live against `mlc_q4_torch` fp32 oracle on all six published `drowse-web-*` checkpoints.
6. **Tokenizer added-token parity v0.4.1 (Complete):** `Tokenizer` (`js/src/tokenizer.ts`) matches HF `tokenizers`'s `AddedVocabulary::extract_and_normalize` semantics: extracts all `added_tokens` (special and non-special) via two-pass `LeftmostLongest` Aho-Corasick (`normalized: false` before normalization, then normalize + `normalized: true`), honours `single_word` (Unicode `\w`), `lstrip` / `rstrip` (Unicode `\s` with prior-match clamping), and keeps `special` for `skipSpecialTokens` on decode.
7. **drowse.ai runtime fixes, norm gains & exact top-K v0.4.2 (Complete):**
   - **Browser safetensors loader fixes:** `WasmWeightBuilder::add_tensor_bytes` uploads 2D positional embeddings (`wpe.weight`) directly as `f32` `Tensor`s (so unmodified `openai-community/gpt2` safetensors load unchanged in the browser) and keeps 2D `conv1d`/`experts` tensors as CPU `f32`; both `streamWeightsToBuilder` and `add_tensor_bytes` skip non-float buffers (such as Pythia's `U8` `attention.bias`) and unused static causal-mask buffers (`*.attention.bias`/`*.attn.bias` of rank >= 2, `*.masked_bias`).
   - **Typed device loss & OOM + non-empty `adapterName`:** `GpuContext` wires `wgpu::Device::set_device_lost_callback` and `on_uncaptured_error`, guards `create_storage_buffer_init` against `mapped_at_creation` panics on lost/OOM devices, and surfaces `MelatoninError::DeviceLost` and `MelatoninError::OutOfMemory`. JS exposes `MelatoninGpuError` (`code: "DEVICE_LOST" | "OUT_OF_MEMORY" | "GPU_ERROR"`), `ctx.deviceLost: Promise<DeviceLostInfo>`, `ctx.onDeviceLost`, `ctx.onOutOfMemory`, `ctx.isDeviceLost`, `ctx.destroy()`, and populates `ctx.adapterName` / `ctx.adapterInfo` from browser `GPUAdapterInfo` (`description`, `vendor`, `architecture`, `device`).
   - **Generic norm gains (`norm_sites` / `norm_weights`):** Reads any norm's effective `f32` gain vector (and optional LayerNorm `bias` + `eps` + `kind: "rms_norm" | "layer_norm"`) by canonical site name (`embed_norm`, `blocks.{L}.ln1`, `blocks.{L}.attn.post_norm`, `blocks.{L}.ln2`, `blocks.{L}.mlp.post_norm`, `blocks.{L}.attn.{q,k,v,o}_norm`, `blocks.{L}.ple.post_norm`, `ple.projection_norm`, `norm_final`, plus HF aliases) exactly as `forward` applies it — folding Gemma/Qwen3.5 `1 + w`, MLC pre-offset Q4 norms, and weightless norms.
   - **Exact device-side top-K (`top_k_logits` / `forward_top_k`):** Exact 4-pass 8-bit GPU radix select (with early exit and 256-ID tie-block scan for massive exact ties) supporting arbitrary `k` (including `k = 1024+` on 262k vocabularies) with sparse presence/frequency penalties followed by sparse additive `logit_bias`, bit-exact IEEE-754 ordering (`-0.0 == +0.0`, ties broken by lower ID), and zero full-vocab readback via `forwardTopK`.
8. **Third-party license notice & `f16` precision policy v0.4.3 (Complete):** Added deterministic offline `dist/NOTICE` generation (`scripts/gen_third_party_notice.py`, invoked by `scripts/build_wasm.sh`, enforced by `scripts/check_wasm_dist.sh`, and listed in `package.json` `files`) covering all runtime Rust crates linked into `dist/wasm/melatonin_wasm_bg.wasm` (53 crates + Rust std) plus JS runtime dependencies (none). Documented the `WeightDtype::F16` precision split (2-D `Matrix` weights packed `f16`; 1-D norms/biases/`A_log`/`dt_bias`, `wpe.weight`, `conv1d.weight`, `layer_scalar`, and 3-D stacked MoE expert tensors kept `f32`) in `DESIGN.md` and API doc comments.
9. **Read-path overhaul & multi-layer lens read v0.5.0 (Complete):**
   - **Packed pooled staging & contiguous direct read copies (M4):** `StagingPool` + `StagingArena` (`tensor.rs`) pack all hook reads and optional host logits (`forward_to_host_*` / `forward_prepared_to_host_*`) into one reusable `MAP_READ` staging buffer, one `CommandEncoder`, one `queue.submit`, and one `map_async` batch. `HookRunner::exec_read` (`ReadSpec::Full`), `visit_remapped_positions`, and `exec_cache_to_gpu` take a zero-compute `copy_buffer_to_buffer` fast path for any contiguous position slice (`All`, `Last`, `Range`, single index when `batch == 1`, or `seq_len == 1`), and `LogitsMode::Last` skips `gather_token_rows` when `seq_len == 1`. On `stdlogits/drowse-web-gemma3-1b` Q4 in headless Chromium WebGPU, 26 last-position reads drop from `10.559 ms/tok` (`94.70 tok/s`, `1.123×`) to `9.316 ms/tok` (`107.35 tok/s`, `1.0095×` vs `9.228 ms/tok` with 0 reads — `+0.088 ms/tok` total).
   - **Single-submission multi-layer lens read & fused full-vocab aggregate (M1):** `lens_read_layers_*` / `model.lensReadLayers(vectors, { nLayers, lensMatrices, lensLayers, topK, probeTokenIds, aggregateTopW })` projects `[L, d]` through per-layer `J_l` (`LENS_MATVEC_ROW_WGSL`, accepting either a stacked `LensMatrix` or a per-layer handle array with `None`/identity entries), applies `final_norm` once, runs a single batched `[L, d] @ lm_head^T` GEMM (reading `lm_head` once instead of `L` times), reduces exact per-layer `logsumexp` (`LENS_ROW_LSE_WGSL`), top-`k` (`VOCAB_BLOCK_STATS_TOPK_WGSL` upgraded to register-cached `O(k)` with 8-bit `alive_mask`, merged via `LENS_MERGE_TOPK_WGSL`), and probe probabilities, and optionally fuses the exact full-vocabulary aggregate `strength(v) = mean_l p_l(v)` (`LENS_AGG_BLOCK_TOPK_WGSL` + `LENS_MERGE_TOPK_WGSL` + `LENS_AGG_GATHER_PROBS_WGSL`) returning `[w]` IDs, `[w]` strengths, and `[w, L]` per-layer probabilities — all in **one `queue.submit` and one `map_async`** (`~21 KiB` readback for 26 layers). On `gemma3-1b` Q4 in headless Chromium, 26-layer R-lens drops from `65.4 ms` (`topK=64` pass 1 alone, `767.2 ms` on `topK=256` fallback) to **`4.5 ms`** (`topK=8, aggregateTopW=8`) and **`8.8 ms`** (`topK=64, aggregateTopW=64`), lifting end-to-end 26-read + live R-lens decode to **`67.7 tok/s`** (`14.77 ms/tok`).
   - **Encoder-only SAE & `maxAct` contract (M3):** `SaeWeights.w_dec` is now `Option<Matrix>` (`wDec?` in TS, `w_dec=None` in Python). Omitting `w_dec` halves SAE GPU memory, keeps `encode` / `encodeTopK` (including `subtract_b_dec` with `b_dec`) bit-identical, exposes `hasDecoder` / `byteSize`, and fails `decode` cleanly with `MelatoninError::Unsupported`. Documented `maxAct`: when provided, post-activation values are divided by `max(maxAct[j], 1e-30)`; omit `maxAct` for raw unnormalized activations (as native drowse reports).
   - **S-lens `kMatrix` orientation (M2):** Documented across Rust, Python, JS/TS (`.d.ts`), and `DESIGN.md` that `kMatrix` (`sLensFootprint`) is row-major `[d_embed, d_resid]` (`[d_model, d_model]`, matching `lensMatrix` and PyTorch `nn.Linear`) and applied as `u = (h - neutralMean) @ kMatrix^T`, so callers storing `[d_resid, d_embed]` right-multiply matrices must transpose first.
10. **Kernel optimization pass (Next):** Subgroup-accelerated GEMM/GEMV, FlashAttention for long prefills, multi-op compute-pass batching, and fused residual+norm kernels — all confined behind `ops/` and `weights.rs`.
