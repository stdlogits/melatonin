# AGENTS.md

## What this is

`melatonin` is a WebGPU interpretability engine; drowse.ai runs on it, as drowsing runs on melatonin. It runs open-weight language models on the GPU
through `wgpu`, in the browser (wasm) and natively (Metal, Vulkan). Every interesting point inside each block is a
named *site* that can be read or written at runtime:

- **Reads** capture a site's activations, or a gathered set of its units.
- **Writes** add to, project out of, ablate, patch or replace a site's values, or run a custom kernel on them.

No model is recompiled to do either.

It is to be the one engine under drowse.ai (`stdlogits/drowse.ai`) and neuron-lens.com,
and a public MIT library (`stdlogits/melatonin`, going to 1.0.0 once its API is stable).

## Why it exists

drowse.ai runs on forks of WebLLM, MLC-LLM and TVM, about 25k lines of patches. Their compiled model libraries fix
drowse's steering program in each model (fixed ranks, curve counts, probe counts). Every new architecture needs fork
work, and Qwen3.5 compiles with no unit sites at all. An engine with named sites and hooks programmable at runtime
replaces those forks, and neuron-lens.com can use the same engine.

As of 2026-12 nothing like this exists:

- transformers.js / ONNX Runtime Web and WebLLM run Qwen3.5 and Gemma 4, but they expose no hooks on stock models.
- Burn/CubeCL could expose hooks, but it ships none of these models.
- The browser interpretability projects are small demos.

## Priorities

1. **Extensibility and usefulness.** Any site, composable interventions, and new architectures that are cheap to add.
2. **Exactness.** Every site matches HF transformers within a documented tolerance.
3. **Speed.** It matters, but a later pass will optimize the kernels heavily. Keep the kernel layer clean and
   swappable so that pass can work kernel by kernel without touching the model or hook layers.

## The wider plan (2026-12-14)

1. **drowse catches up to neuron-lens.** Done the same day: attention neurons, query neurons, experts, the
   penultimate R-lens, and every per-family catalog.
2. **This engine.** Phases A–C are done: Qwen3, then every target family, then browser delivery and the general
   interpretability ops.
3. **`drowse-core`**, a Rust crate inside `stdlogits/drowse.ai` (`crates/drowse-core`), holds drowse's semantics: the
   steering grammar, lowering and manifold fit math. It is compiled to wasm and lowers onto this engine's hooks. (It
   began in the Python drowse, now retired, which lowered it onto torch hooks.)
   - drowse-only semantics belong in drowse-core, built on this engine's custom-kernel and StateBank API: curved
     manifolds and their feet, gates and triggers, and the canonical order of curved and affine terms.
   - Ops any interpretability user would want belong here.
4. **drowse.ai moves onto this engine**, and the MLC/WebLLM/TVM forks are retired.
5. **Optionally, a Read mode on neuron-lens.com**: type text and see which catalogued units fire.

a9's calls so far:
- Extensibility and usefulness come first and speed second; another agent optimizes the kernels later.
- The repository is public (MIT, as of 2026-12-14); packages stay tag-pinned (`publish = false`, `"private": true`) until 1.0.0.
- `drowse.ai` hard-switches onto `melatonin` for all nine browser models, reading the six published MLC `q4f32_1` checkpoints (`stdlogits/drowse-web-*`) directly with no conversion step.

Packaging follows the Logprob pattern. Consumers pin a git tag (`github:stdlogits/melatonin#vX.Y.Z` for npm), with no
submodules, and the built package is committed under `dist/`. The crates are `melatonin-core`, `melatonin-py` and
`melatonin-wasm`, and the npm package is `@stdlogits/melatonin`.

## Models

The reference semantics are HF transformers' modeling files: transformers 5.27 and torch 2.15, in the shared
`~/.venv`. The architectures to cover:

- `qwen3` and `qwen3_moe`
- `qwen3_5`: gated attention plus Gated DeltaNet
- `qwen3_5_moe`
- `gemma3_text` and Gemma 4
- OLMo 3, Olmo Hybrid and Olmicro
- `sprout` (`stdlogits/sprout-1.1`), whose reference is `sprout.hf` in the `sprout-lm` package
- `gpt_neox` (Pythia)
- `gpt2`

Checkpoints from Qwen3 0.6B up, Qwen3.5 0.8B up and Olmicro 275M up are in `~/.cache/huggingface/hub`.

## Units

The sites are meant to expose every unit neuron-lens catalogs. Its `docs/design.md`, "The units", is the definition, and
`neuron_lens/ov_neurons.py`, `qk_neurons.py` and `experts.py` are the reference code (`~/Work/neuron-lens`).

- **Neuron** `n` of block `L`: coordinate `n` of `down_proj`'s input. In an MoE layer, `e·I + i` is neuron `i` of
  expert `e`, its activation includes the routing weight, and the shared expert comes last.
- **Head** `h`: its `head_dim` slice of `o_proj`'s input. It writes `W_O^h z`.
- **Attention neuron**, in a mixer whose output is gated elementwise: coordinate `h·d_head + c` of `o_proj`'s input,
  with the gate applied.
- **Query neuron**, in a Gated DeltaNet layer: key head `h`'s channel `c`. It has a key side `β̄ k̂_c` and a query side
  `q̂_c` times the slot's size.
- **Expert**: its activation is its output's norm.

Beside the units, every block exposes its residual (pre, mid, post), its norms' outputs, q/k/v and the logits.

## Working here

- **The Mac** (M5 Max) is the dev box, where `wgpu` runs on Metal. a9 wants any job over about 15 minutes of
  compute off it: it runs far slower than a GPU box, and a long job has drained its battery while plugged in.
- **jobe** (4090, Linux, Vulkan) is shared with luna's agents. `~/Messageboard/NOW.md` there is the booking sheet
  (its README has the format): a line in it books the GPU, and a job running there that this side didn't start is
  hers, which is why nothing runs beside it.
- **Python** is the shared `~/.venv` (uv-managed 3.13; install with `uv pip` only). It is every project's, so
  extensions built in a sandbox load from a gitignored directory on `PYTHONPATH` rather than installing into it.
- **Parity tests** compare against HF transformers live. Tiny random checkpoints are generated by a script and not
  committed. No recorded outputs serve as goldens.
- **Commits** are full sentences saying what is now true (see the history of the stdlogits repositories), with no AI
  co-author trailers: Standard Logits work names a9 and luna (a9, 2026-12-21).

## Layout

- `DESIGN.md`: engine architecture, WGSL/buffer design, hook API & versioned wire format v1 contract (§2.5.1), full site vocabulary across all 12 model families, Phase C browser delivery + interpretability ops, and roadmap.
- `BENCHMARKS.md`: baseline Browser WebGPU vs Native Metal measurements (load, memory, prefill, decode, prepared hooks, lens reads) and per-op GPU timing map on real HF checkpoints.
- `crates/melatonin-core/`: pure Rust + `wgpu` engine (native Metal/Vulkan and `wasm32-unknown-unknown`):
  - `device.rs`, `tensor.rs` (`DType`, `WeightDtype`: `F32`, packed `F16`, and MLC `Q4F32` `Matrix`, `BufferPool`, `StagingPool`/`StagingArena`), `kernel.rs`, `weights.rs` (`SafetensorsDir`, `InMemorySafetensors`, `PreloadedWeightSource`), `mlc.rs` (MLC `q4f32_1` config normalizer, shard decoder, fused Q4 row splitter, native mmap `MlcDir`), `cache.rs` (`Session`, `StateBank`, `Session::truncate`), `hooks.rs` (`HookProgram`, `PreparedHookProgram`, `CustomWorkgroups`, `LogitsMode`, `HostForwardOutput`), `wire.rs` (versioned `HookProgram` wire format v1), `site.rs`, `error.rs`
  - `lens_bundle/`: `stdlogits.lens.v1` parser (`mod.rs`: `LensBundle`, `LensBundleMeta`, `LensKind`, `LensPoint`, `VocabGram`), rslens' Canonical Readout Law (`law.rs`) and the symmetric eigensolver (`linalg.rs`); CPU only
  - `ops/`: typed GPU ops and WGSL kernels (`shaders.rs`, `shaders_b.rs`, `shaders_c.rs`, `hook_ops.rs`, `interp.rs`, `matmul.rs`, `attn.rs`, `norm.rs`, `rope.rs`, `elem.rs`, `embed.rs`, `deltanet.rs`, `moe.rs`)
  - `model/`: `mod.rs` (`LoadedModel` + C2 ops + `forward_to_host_*` + `lens_read_layers_*`), `qwen3.rs`, unified `decoder.rs`, plus loaders `qwen3_5.rs`, `qwen3_moe.rs`, `olmo.rs`, `gemma.rs`, `gpt.rs`
- `crates/melatonin-py/`: `pyo3` native Python extension (`melatonin_native`; `LensBundle` in `lens_bundle.rs`), built into `python/build/` (gitignored).
- `crates/melatonin-wasm/`: `wasm-bindgen` browser crate exposing `WasmGpuContext` (including `run_custom_wgsl`, `top_k_logits`, and device-loss/OOM signals), `WasmWeightBuilder` (safetensors & `from_mlc`), `WasmModel` (including `norm_sites`, `norm_weights`, `neuron_write_dots`, `head_write_dots`, `lens_transport`, `top_k_logits`, `forward_top_k`, `lens_read_layers`), `WasmSession`, `WasmPreparedHookProgram`, `WasmLensMatrix`, `WasmLensMatrixList`, `WasmSae` (supporting encoder-only mode), `WasmLensBundle`, and `WasmVocabGram`.
- `js/src/`: TypeScript API for `@stdlogits/melatonin` (`index.ts` including `MelatoninGpuError`, `adapterInfo`, `deviceLost`, `normWeights`, `neuronWriteDots`, `headWriteDots`, `lensTransport`, `topK`, `forwardTopK`, `lensReadLayers`, encoder-only `createSae`, `weights.ts` with `WeightSource` / `HttpRangeWeightSource` / `InMemoryWeightSource` / `streamMlcWeightsToBuilder`, `tokenizer.ts` zero-dep HF `tokenizer.json` BPE tokenizer, `lens_bundle.ts` with `LensBundle`).
- `dist/`: committed compiled JS, `.d.ts`, `dist/wasm/melatonin_wasm_bg.wasm`, and third-party license notice `dist/NOTICE` for tag-pinned npm installs (`github:stdlogits/melatonin#vX.Y.Z`, Logprob pattern).
- `python/melatonin/`: thin Python wrapper (`Model`, `Session`, `HookProgram`, `PreparedHookProgram`, `Sae`, `LensBundle`, `LensMatrix`, `ForwardOutput`, `GpuTensor`, `HOOK_PROGRAM_WIRE_VERSION`, `HOOK_FLAG_COLD`, `run_custom_wgsl`, `top_k`).
- `scripts/`: `build_py.sh` (builds `python/build/melatonin_native.so`), `build_wasm.sh` (builds `dist/` including `dist/NOTICE`), `gen_third_party_notice.py` (generates deterministic third-party license notice for `dist/`), `check_wasm_dist.sh` (verifies committed `dist/` and `dist/NOTICE` are current), `make_fixtures.py` (generates deterministic tiny random checkpoints into `fixtures/`, gitignored), and `bench_real_models.mjs` (side-by-side Browser WebGPU vs Native Metal benchmark harness for packed f16 and `--q4`).
- `tests/`: live parity suite against HF `transformers`, `neuron-lens`, and `mlc_q4_torch` (`_parity_helpers.py`, `test_qwen3_parity.py`, `test_qwen3_5_parity.py`, `test_olmo_parity.py`, `test_moe_parity.py`, `test_gemma_parity.py`, `test_gpt_parity.py`, `test_interp_ops_parity.py`, `test_mlc_q4_parity.py`, and `test_lens_bundle_parity.py` against `rslens`), `test_tokenizer_parity.mjs` (native Node + headless Chromium HF `tokenizers` added-token parity), `browser_smoke.mjs` (headless Chromium WebGPU smoke test vs native `melatonin`), and `browser_real_models.mjs` (real cached HF safetensors + MLC `q4f32_1` checkpoint verification in headless Chromium WebGPU).

## Commands

CI (`.github/workflows/ci.yml`) runs the gates that need neither a real GPU nor model weights: format, clippy, `cargo test -p melatonin-core` on Mesa's lavapipe (software Vulkan), the wasm32 checks, `tests/test_oom_error.mjs`, and `check_wasm_dist.sh` (on an arm64 macOS runner: rustc mixes the host triple into crate hashes, so only a build on the host `dist/` is made on reproduces it). The browser smoke, tokenizer parity, real-model and Python parity suites stay local. `rust-toolchain.toml` pins the compiler because the dist check compares the committed wasm byte for byte: to move to a newer rustc, change the pin, rebuild `dist/` and commit both.

When running inside a sandbox where `~/.cargo` or `~/.npm` is read-only, prefix cargo with `export CARGO_HOME=$PWD/.cargo-home` and npm with `export npm_config_cache=$PWD/.npm-cache`.

The commands assume a Python environment with numpy, torch and transformers is active, so that `python3` and `pytest` resolve to it (on a9's machines that's `~/.venv`). The node tests and benchmarks spawn `python3` for native references; set `PYTHON` to use another interpreter. The live parity suite expects a `neuron-lens` checkout beside this one.

```bash
# Rust checks (format, lint, GPU unit tests, browser wasm32 targets)
cargo fmt --all -- --check
PYO3_PYTHON="$(command -v python3)" cargo clippy --workspace --all-targets -- -D warnings
cargo test -p melatonin-core
cargo check -p melatonin-core --target wasm32-unknown-unknown
cargo check -p melatonin-wasm --target wasm32-unknown-unknown

# Build the Python extension into python/build/melatonin_native.so
./scripts/build_py.sh

# Build @stdlogits/melatonin JS + wasm into dist/ and verify freshness
./scripts/build_wasm.sh
./scripts/check_wasm_dist.sh

# Generate tiny random parity fixtures into fixtures/ (offline)
HF_HUB_OFFLINE=1 python scripts/make_fixtures.py

# Run the full live HF + neuron-lens + C2 op parity suite (offline)
HF_HUB_OFFLINE=1 PYTHONPATH=python:python/build:../neuron-lens:tests \
  pytest -v -s

# Check that an out-of-memory error is reported once (needs dist/, no GPU)
node --test tests/test_oom_error.mjs

# Run the headless Chromium WebGPU browser smoke test (f32, packed f16, C2 ops, Tokenizer)
node tests/browser_smoke.mjs

# Verify TS Tokenizer added-token parity against HF tokenizers in native Node and headless Chromium
HF_HUB_OFFLINE=1 node tests/test_tokenizer_parity.mjs

# Verify real cached HF safetensors + MLC q4f32_1 checkpoints in headless Chromium WebGPU
HF_HUB_OFFLINE=1 node tests/browser_real_models.mjs

# Run the side-by-side Browser WebGPU vs Native Metal benchmark (packed f16, or pass `--q4`)
HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs
HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs --q4

# Run the native Metal hardware TIMESTAMP_QUERY per-op profiler (packed f16, or pass `f32`)
cargo run --release -p melatonin-core --example profile_ops
```
