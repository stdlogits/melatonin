/* tslint:disable */
/* eslint-disable */

/**
 * Pure-Rust WASM SIMD128 CPU fast-path model (works on any browser/OS/mobile without WebGPU).
 */
export class WasmCpuModel {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    forward(tokens: Uint32Array | number[], batch_size: number, logits_mode?: string | null): any;
    forward_with_session(tokens: Uint32Array | number[], batch_size: number, session: WasmCpuSession, logits_mode?: string | null): any;
    static from_safetensors(config_json: string, shards: Array<any>, weight_dtype?: string | null): WasmCpuModel;
    generate_fast(prompt: Uint32Array | number[], max_new_tokens: number, temperature: number, top_k: number, top_p: number, seed: number, eos_token_ids?: Uint32Array | null, on_token?: Function | null): Uint32Array;
    generate_fast_with_session(prompt: Uint32Array | number[], session: WasmCpuSession, max_new_tokens: number, temperature: number, top_k: number, top_p: number, seed: number, eos_token_ids?: Uint32Array | null, on_token?: Function | null): Uint32Array;
    generate_greedy(prompt: Uint32Array | number[], max_new_tokens: number): Uint32Array;
    info(): any;
    memory_stats(): any;
    memory_stats_with_session(session: WasmCpuSession): any;
    new_session(max_seq: number): WasmCpuSession;
    sample_next(tokens: Uint32Array | number[], temperature: number, top_k: number, top_p: number, seed: number, return_top_k: number): any;
    sample_next_with_session(tokens: Uint32Array | number[], session: WasmCpuSession, temperature: number, top_k: number, top_p: number, seed: number, return_top_k: number): any;
}

/**
 * Persistent KV/recurrent cache for `WasmCpuModel`.
 */
export class WasmCpuSession {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    pos(): number;
    reset(): void;
    step(): number;
    truncate(new_len: number): void;
}

/**
 * Streaming CPU weight builder for browsers/devices without WebGPU (`backend: "cpu"` or `"auto"`).
 */
export class WasmCpuWeightBuilder {
    free(): void;
    [Symbol.dispose](): void;
    add_mlc_q4_pair(mlc_base: string, total_rows: number, cols: number, q_weight_raw: Uint8Array | number[], q_scale_raw: Uint8Array | number[], scale_dtype: string, scale_format: string): void;
    add_mlc_tensor_bytes(mlc_name: string, dtype: string, format: string, shape: Uint32Array | number[], raw: Uint8Array | number[]): void;
    add_tensor_bytes(name: string, dtype: string, shape: Uint32Array | number[], raw: Uint8Array | number[]): void;
    build(): WasmCpuModel;
    /**
     * Construct a streaming CPU weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
     */
    static from_mlc(mlc_chat_config_json: string): WasmCpuWeightBuilder;
    constructor(config_json: string, weight_dtype?: string | null);
}

/**
 * Shared WebGPU device & adapter context for browser `melatonin`.
 */
export class WasmGpuContext {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    adapter_name(): string;
    /**
     * Explicitly destroy the underlying WebGPU device (triggers `wait_device_lost`).
     */
    destroy(): void;
    device_lost_info(): any;
    has_shader_f16(): boolean;
    has_subgroups(): boolean;
    /**
     * Request a WebGPU adapter and device (`navigator.gpu`).
     */
    static init(): Promise<WasmGpuContext>;
    is_device_lost(): boolean;
    last_oom_error(): string | undefined;
    max_buffer_size(): number;
    max_storage_buffer_binding_size(): number;
    /**
     * Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seq_len, dim]`
     * float32 buffer without loading a model, returning `{ data: Float32Array, shape: number[], state: Float32Array | null }`.
     */
    run_custom_wgsl(source: string, data: Float32Array | number[], shape: Uint32Array | number[], entry_point?: string | null, params?: Float32Array | null, uniforms?: Uint32Array | null, state?: Float32Array | null, positions_json?: string | null, workgroups_json?: string | null, pos_offset?: number | null, phase?: string | null, step?: number | null, cold?: boolean | null): Promise<any>;
    runtime_subgroup_size(): number;
    /**
     * Resolves once the GPU has done all it was given so far.
     */
    settled(): Promise<void>;
    /**
     * The pending out-of-memory message, cleared so it is reported once.
     */
    take_last_oom_error(): string | undefined;
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
     * presence/frequency penalties and additive logit bias.
     */
    top_k_logits(logits: Float32Array | number[], k: number, bias_ids: Uint32Array | null | undefined, bias_vals: Float32Array | null | undefined, presence: number, frequency: number, pen_ids?: Uint32Array | null, pen_counts?: Uint32Array | null): Promise<any>;
    /**
     * Resolves with `{ reason, message }` when the underlying WebGPU device is lost.
     */
    wait_device_lost(): Promise<any>;
    /**
     * Resolves with the next uncaptured WebGPU out-of-memory error message, or `undefined` if lost.
     */
    wait_next_oom(): Promise<string | undefined>;
}

export class WasmLensBundle {
    free(): void;
    [Symbol.dispose](): void;
    d_model(): number;
    embed_gram_builder(): WasmVocabGram;
    /**
     * [`Self::matrix`] in `LensMatrix` orientation.
     */
    lens_matrix_data(kind: string, point: string, layer: number, gram?: Float64Array | number[] | null): Float32Array;
    matrix(kind: string, point: string, layer: number, gram?: Float64Array | number[] | null): Float32Array;
    meta_json(): string;
    n_layers(): number;
    constructor(bytes: Uint8Array | number[]);
    readout_gram_builder(): WasmVocabGram;
}

/**
 * GPU-resident `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix.
 */
export class WasmLensMatrix {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    byte_size(): number;
    d_model(): number;
    num_layers(): number;
}

/**
 * Ordered list of optional GPU-resident lens matrices passed to `lens_read_layers` (one per
 * row) and `lens_transport` (one per block of rows).
 */
export class WasmLensMatrixList {
    free(): void;
    [Symbol.dispose](): void;
    constructor();
    push(matrix: WasmLensMatrix, layer: number): void;
    push_identity(): void;
}

/**
 * Loaded WebGPU interpretability model in the browser.
 */
export class WasmModel {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    create_lens_matrix(data: Float32Array | number[]): WasmLensMatrix;
    create_sae(d_model: number, n_features: number, w_enc: Float32Array | number[], b_enc: Float32Array | number[], w_dec: Float32Array | null | undefined, b_dec: Float32Array | null | undefined, threshold: Float32Array | null | undefined, max_act: Float32Array | null | undefined, subtract_b_dec: boolean): WasmSae;
    embed_rows(token_ids: Uint32Array | number[]): Promise<Float32Array>;
    /**
     * Run a stateless forward pass asynchronously on WebGPU.
     */
    forward(tokens: Uint32Array | number[], batch_size: number, hooks_json?: string | null, hook_buffers?: Array<any> | null, logits_mode?: string | null): Promise<any>;
    forward_prepared(tokens: Uint32Array | number[], batch_size: number, prepared: WasmPreparedHookProgram, logits_mode?: string | null): Promise<any>;
    forward_prepared_with_session(tokens: Uint32Array | number[], batch_size: number, session: WasmSession, prepared: WasmPreparedHookProgram, logits_mode?: string | null): Promise<any>;
    forward_top_k(tokens: Uint32Array | number[], k: number, bias_ids: Uint32Array | null | undefined, bias_vals: Float32Array | null | undefined, presence: number, frequency: number, pen_ids?: Uint32Array | null, pen_counts?: Uint32Array | null, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    forward_top_k_prepared_with_session(tokens: Uint32Array | number[], session: WasmSession, prepared: WasmPreparedHookProgram, k: number, bias_ids: Uint32Array | null | undefined, bias_vals: Float32Array | null | undefined, presence: number, frequency: number, pen_ids?: Uint32Array | null, pen_counts?: Uint32Array | null): Promise<any>;
    forward_top_k_with_session(tokens: Uint32Array | number[], session: WasmSession, k: number, bias_ids: Uint32Array | null | undefined, bias_vals: Float32Array | null | undefined, presence: number, frequency: number, pen_ids?: Uint32Array | null, pen_counts?: Uint32Array | null, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    /**
     * Run a stateful forward pass using a persistent KV/recurrent `WasmSession`.
     */
    forward_with_session(tokens: Uint32Array | number[], batch_size: number, session: WasmSession, hooks_json?: string | null, hook_buffers?: Array<any> | null, logits_mode?: string | null): Promise<any>;
    /**
     * Load directly from in-memory safetensors shard `Uint8Array`s (convenient for small models/tests).
     */
    static from_safetensors(ctx: WasmGpuContext, config_json: string, shards: Array<any>, weight_dtype?: string | null): WasmModel;
    /**
     * High-throughput zero-interpretability generation (always uses fused fast path and
     * GPU-autonomous multi-step greedy batching when `temperature <= 0`).
     */
    generate_fast(prompt: Uint32Array | number[], max_new_tokens: number, temperature: number, top_k: number, top_p: number, seed: number, eos_token_ids?: Uint32Array | null, on_token?: Function | null): Promise<Uint32Array>;
    /**
     * High-throughput zero-interpretability generation using a persistent `WasmSession`.
     */
    generate_fast_with_session(prompt: Uint32Array | number[], session: WasmSession, max_new_tokens: number, temperature: number, top_k: number, top_p: number, seed: number, eos_token_ids?: Uint32Array | null, on_token?: Function | null): Promise<Uint32Array>;
    /**
     * Prefill `prompt` and decode `max_new_tokens` greedily on WebGPU.
     */
    generate_greedy(prompt: Uint32Array | number[], max_new_tokens: number, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<Uint32Array>;
    head_weights(layer: number, head_ids: Uint32Array | number[]): Promise<any>;
    /**
     * Dots of `vectors [m, hidden_size]` with the write vectors of `head_ids` at `layer` (each
     * head's `head_dim` columns of `o_proj`), computed on the GPU: `[m, head_ids.len() · head_dim]`.
     */
    head_write_dots(layer: number, vectors: Float32Array | number[], head_ids: Uint32Array | number[]): Promise<Float32Array>;
    head_write_grams(layer: number, gamma: Float32Array | number[] | null | undefined, centred: boolean): Promise<Float32Array>;
    info(): any;
    /**
     * Whether the zero-interpretability fast path is currently enabled.
     */
    is_fast_path(): boolean;
    lens_read(vectors: Float32Array | number[], n_rows: number, lens_matrix: Float32Array | null | undefined, top_k: number, probe_token_ids: Uint32Array | number[]): Promise<any>;
    lens_read_layers(vectors: Float32Array | number[], n_layers: number, lens_matrices: WasmLensMatrixList | null | undefined, top_k: number, probe_token_ids: Uint32Array | number[], aggregate_top_w?: number | null, row_token_ids?: Uint32Array | number[] | null): Promise<any>;
    lens_read_with_matrix(vectors: Float32Array | number[], n_rows: number, lens_matrix: WasmLensMatrix, layer: number, top_k: number, probe_token_ids: Uint32Array | number[]): Promise<any>;
    /**
     * Rows through resident lens matrices, one entry of `lens_matrices` per block of rows
     * (`vectors [c, m, hidden_size]`; an identity entry passes its rows through): `x @ M`, or
     * with `transpose` `x @ Mᵀ`, in one GPU submission → `[c, m, hidden_size]`.
     */
    lens_transport(vectors: Float32Array | number[], lens_matrices: WasmLensMatrixList, transpose: boolean): Promise<Float32Array>;
    memory_stats(): any;
    memory_stats_with_session(session: WasmSession): any;
    /**
     * Dots of `vectors [m, hidden_size]` with the read rows of `neuron_ids` at `layer` (the gate
     * and up rows, or an ungated MLP's up rows), computed on the GPU: `[parts, m,
     * neuron_ids.len()]`. A row is taken times `gain [hidden_size]` (none when empty), less its
     * mean when `centred` and at unit length when `unit`.
     */
    neuron_read_dots(layer: number, vectors: Float32Array | number[], neuron_ids: Uint32Array | number[], gain: Float32Array | number[], centred: boolean, unit: boolean): Promise<Float32Array>;
    neuron_weights(layer: number, neuron_ids: Uint32Array | number[]): Promise<any>;
    /**
     * Dots of `vectors [m, hidden_size]` with the write vectors of `neuron_ids` at `layer`
     * (columns of `down_proj`), computed on the GPU: `[m, neuron_ids.len()]`.
     */
    neuron_write_dots(layer: number, vectors: Float32Array | number[], neuron_ids: Uint32Array | number[]): Promise<Float32Array>;
    new_session(max_seq: number): WasmSession;
    /**
     * List canonical norm site names available on this model for `norm_weights`.
     */
    norm_sites(): any;
    /**
     * Read effective f32 norm gain (and optional LayerNorm bias) for `site` exactly as applied in forward.
     */
    norm_weights(site: string): Promise<any>;
    ov_weights(layer: number, unit_ids: Uint32Array | number[]): Promise<any>;
    ov_write_dots(layer: number, vectors: Float32Array | number[], unit_ids: Uint32Array | number[]): Promise<Float32Array>;
    prepare_hooks(hooks_json?: string | null, hook_buffers?: Array<any> | null): WasmPreparedHookProgram;
    read_attn_rows(tokens: Uint32Array | number[], batch_size: number, layer: number, heads: Uint32Array | number[], positions: Uint32Array | number[]): Promise<any>;
    reset_pool_peak(): void;
    s_lens_footprint(vectors: Float32Array | number[], n_rows: number, mean_e: Float32Array | number[], k_matrix: Float32Array | null | undefined, neutral_mean: Float32Array | null | undefined, cov_e: Float32Array | null | undefined, var_u: Float32Array | null | undefined, mask_ids: Uint32Array | number[], top_k: number, probe_token_ids: Uint32Array | number[], row_token_ids?: Uint32Array | number[] | null): Promise<any>;
    s_lens_footprint_with_matrix(vectors: Float32Array | number[], n_rows: number, mean_e: Float32Array | number[], k_matrix: WasmLensMatrix, layer: number, neutral_mean: Float32Array | null | undefined, cov_e: Float32Array | null | undefined, var_u: Float32Array | null | undefined, mask_ids: Uint32Array | number[], top_k: number, probe_token_ids: Uint32Array | number[], row_token_ids?: Uint32Array | number[] | null): Promise<any>;
    sae_decode(sae: WasmSae, acts: Float32Array | number[], n_rows: number): Promise<Float32Array>;
    sae_encode(sae: WasmSae, x: Float32Array | number[], n_rows: number): Promise<Float32Array>;
    sae_encode_topk(sae: WasmSae, x: Float32Array | number[], n_rows: number, top_k: number): Promise<any>;
    sample_next(tokens: Uint32Array | number[], temperature: number, top_k: number, top_p: number, seed: number, return_top_k: number, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    sample_next_prepared_with_session(tokens: Uint32Array | number[], session: WasmSession, prepared: WasmPreparedHookProgram, temperature: number, top_k: number, top_p: number, seed: number, return_top_k: number): Promise<any>;
    sample_next_with_session(tokens: Uint32Array | number[], session: WasmSession, temperature: number, top_k: number, top_p: number, seed: number, return_top_k: number, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    /**
     * Enable or disable the zero-interpretability fast path on this model.
     */
    set_fast_path(enabled: boolean): void;
    site_names(): Array<any>;
    sites(): any;
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
     * presence/frequency penalties and additive logit bias.
     */
    top_k_logits(logits: Float32Array | number[], k: number, bias_ids: Uint32Array | null | undefined, bias_vals: Float32Array | null | undefined, presence: number, frequency: number, pen_ids?: Uint32Array | null, pen_counts?: Uint32Array | null): Promise<any>;
    top_units(acts: Float32Array | number[], n_rows: number, scale_pos: Float32Array | number[], scale_neg: Float32Array | null | undefined, top_k: number): Promise<any>;
    unembed_rows(token_ids: Uint32Array | number[]): Promise<Float32Array>;
}

/**
 * Pre-uploaded GPU hook program for zero-allocation reuse across decode steps.
 */
export class WasmPreparedHookProgram {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    active(): Uint8Array;
    num_actions(): number;
    num_preloaded_buffers(): number;
    set_action_active(action_id: number, active: boolean): void;
    set_active(mask: Uint8Array | number[]): void;
    set_all_active(active: boolean): void;
    state_slots(): any;
}

/**
 * GPU-resident Sparse Autoencoder weights (ReLU or JumpReLU).
 */
export class WasmSae {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    byte_size(): number;
    d_model(): number;
    has_decoder(): boolean;
    n_features(): number;
}

/**
 * Persistent KV / recurrent cache, GPU activation cache, and `StateBank` across prefill & decode.
 */
export class WasmSession {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    clear_state(): void;
    create_state_zeros(slot: string, length: number): void;
    declare_state(slot: string, length: number): void;
    get_state(slot: string): Promise<Float32Array>;
    has_state(slot: string): boolean;
    pos(): number;
    reset(): void;
    set_state(slot: string, data: Float32Array | number[]): void;
    step(): number;
    truncate(new_len: number): void;
    write_state(slot: string, data: Float32Array | number[]): void;
    zero_all_state(): void;
    zero_state(slot: string): void;
}

/**
 * A vocabulary Gram fed a block of rows at a time, so the vocabulary matrix is never copied
 * into wasm memory whole.
 */
export class WasmVocabGram {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    finish(): Float64Array;
    push(rows: Float32Array | number[]): void;
}

/**
 * Incremental streaming weight builder: uploads tensors one-by-one straight to WebGPU buffers
 * so large checkpoints never hold full safetensors shards in wasm32 linear memory.
 */
export class WasmWeightBuilder {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Upload an MLC Q4 `(q_weight, q_scale)` pair straight to WebGPU buffers, splitting fused
     * `c_attn` and `gate_up_proj` matrices along row boundaries without dequantizing.
     */
    add_mlc_q4_pair(mlc_base: string, total_rows: number, cols: number, q_weight_raw: Uint8Array | number[], q_scale_raw: Uint8Array | number[], scale_dtype: string, scale_format: string): void;
    /**
     * Upload the rows of an MLC Q4 pair from `row_start` on. Its blocks come in order.
     */
    add_mlc_q4_rows(mlc_base: string, total_rows: number, cols: number, row_start: number, q_weight_raw: Uint8Array | number[], q_scale_raw: Uint8Array | number[], scale_dtype: string, scale_format: string): void;
    /**
     * Upload a direct (non-quantized) MLC tensor (norms, `conv1d_weight`, `A_log`, `dt_bias`)
     * directly onto WebGPU, handling both `"raw"` and `"f32-to-bf16"` encodings.
     */
    add_mlc_tensor_bytes(mlc_name: string, dtype: string, format: string, shape: Uint32Array | number[], raw: Uint8Array | number[]): void;
    /**
     * Decode and upload one safetensors tensor straight into GPU memory (2D matrices -> `Matrix`,
     * 1D non-scalar vectors & 2D positional embeddings -> `Tensor`, scalars & >=3D tensors ->
     * compact CPU f32). Non-float buffers (e.g. GPT-NeoX `U8` causal masks) and unused static
     * causal-mask buffers (`*.attn.bias` / `*.attention.bias` >= 2D, `*.masked_bias`) are skipped.
     */
    add_tensor_bytes(name: string, dtype: string, shape: Uint32Array | number[], raw: Uint8Array | number[]): void;
    /**
     * Decode and upload the rows of a safetensors matrix from `row_start` on. Its blocks come in
     * order. A block passes through wasm32 memory, which never shrinks; the matrix never does.
     */
    add_tensor_rows(name: string, dtype: string, shape: Uint32Array | number[], row_start: number, raw: Uint8Array | number[]): void;
    /**
     * Finalize the model graph from all uploaded weights.
     */
    build(): WasmModel;
    /**
     * Construct a streaming weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
     */
    static from_mlc(ctx: WasmGpuContext, mlc_chat_config_json: string): WasmWeightBuilder;
    constructor(ctx: WasmGpuContext, config_json: string, weight_dtype?: string | null);
    /**
     * Whether an MLC Q4 pair may come in blocks of rows ([`Self::add_mlc_q4_rows`]): a fused one,
     * which becomes several matrices, may not.
     */
    takes_mlc_q4_rows(mlc_base: string, total_rows: number, cols: number): boolean;
    /**
     * Whether a safetensors tensor may come in blocks of rows ([`Self::add_tensor_rows`]): a 2D
     * matrix that [`Self::add_tensor_bytes`] would pack to f16 as it is.
     */
    takes_rows(name: string, dtype: string, shape: Uint32Array | number[]): boolean;
}

/**
 * Current supported `HookProgram` wire format version.
 */
export function hook_program_wire_version(): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmcpumodel_free: (a: number, b: number) => void;
    readonly __wbg_wasmcpusession_free: (a: number, b: number) => void;
    readonly __wbg_wasmcpuweightbuilder_free: (a: number, b: number) => void;
    readonly __wbg_wasmgpucontext_free: (a: number, b: number) => void;
    readonly __wbg_wasmlensbundle_free: (a: number, b: number) => void;
    readonly __wbg_wasmlensmatrix_free: (a: number, b: number) => void;
    readonly __wbg_wasmlensmatrixlist_free: (a: number, b: number) => void;
    readonly __wbg_wasmmodel_free: (a: number, b: number) => void;
    readonly __wbg_wasmpreparedhookprogram_free: (a: number, b: number) => void;
    readonly __wbg_wasmsae_free: (a: number, b: number) => void;
    readonly __wbg_wasmsession_free: (a: number, b: number) => void;
    readonly __wbg_wasmvocabgram_free: (a: number, b: number) => void;
    readonly __wbg_wasmweightbuilder_free: (a: number, b: number) => void;
    readonly hook_program_wire_version: () => number;
    readonly wasmcpumodel_forward: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly wasmcpumodel_forward_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly wasmcpumodel_from_safetensors: (a: number, b: number, c: any, d: number, e: number) => [number, number, number];
    readonly wasmcpumodel_generate_fast: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number];
    readonly wasmcpumodel_generate_fast_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number, number];
    readonly wasmcpumodel_generate_greedy: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly wasmcpumodel_info: (a: number) => [number, number, number];
    readonly wasmcpumodel_memory_stats: (a: number) => [number, number, number];
    readonly wasmcpumodel_memory_stats_with_session: (a: number, b: number) => [number, number, number];
    readonly wasmcpumodel_new_session: (a: number, b: number) => number;
    readonly wasmcpumodel_sample_next: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly wasmcpumodel_sample_next_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number];
    readonly wasmcpusession_pos: (a: number) => number;
    readonly wasmcpusession_reset: (a: number) => void;
    readonly wasmcpusession_step: (a: number) => number;
    readonly wasmcpusession_truncate: (a: number, b: number) => [number, number];
    readonly wasmcpuweightbuilder_add_mlc_q4_pair: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number];
    readonly wasmcpuweightbuilder_add_mlc_tensor_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly wasmcpuweightbuilder_add_tensor_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasmcpuweightbuilder_build: (a: number) => [number, number, number];
    readonly wasmcpuweightbuilder_from_mlc: (a: number, b: number) => [number, number, number];
    readonly wasmcpuweightbuilder_new: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly wasmgpucontext_adapter_name: (a: number) => [number, number];
    readonly wasmgpucontext_destroy: (a: number) => void;
    readonly wasmgpucontext_device_lost_info: (a: number) => [number, number, number];
    readonly wasmgpucontext_has_shader_f16: (a: number) => number;
    readonly wasmgpucontext_has_subgroups: (a: number) => number;
    readonly wasmgpucontext_init: () => any;
    readonly wasmgpucontext_is_device_lost: (a: number) => number;
    readonly wasmgpucontext_last_oom_error: (a: number) => [number, number];
    readonly wasmgpucontext_max_buffer_size: (a: number) => number;
    readonly wasmgpucontext_max_storage_buffer_binding_size: (a: number) => number;
    readonly wasmgpucontext_run_custom_wgsl: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number, t: number, u: number) => any;
    readonly wasmgpucontext_runtime_subgroup_size: (a: number) => number;
    readonly wasmgpucontext_settled: (a: number) => any;
    readonly wasmgpucontext_take_last_oom_error: (a: number) => [number, number];
    readonly wasmgpucontext_top_k_logits: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmgpucontext_wait_device_lost: (a: number) => any;
    readonly wasmgpucontext_wait_next_oom: (a: number) => any;
    readonly wasmlensbundle_d_model: (a: number) => number;
    readonly wasmlensbundle_embed_gram_builder: (a: number) => [number, number, number];
    readonly wasmlensbundle_lens_matrix_data: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly wasmlensbundle_matrix: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly wasmlensbundle_meta_json: (a: number) => [number, number, number, number];
    readonly wasmlensbundle_n_layers: (a: number) => number;
    readonly wasmlensbundle_new: (a: number, b: number) => [number, number, number];
    readonly wasmlensbundle_readout_gram_builder: (a: number) => [number, number, number];
    readonly wasmlensmatrix_byte_size: (a: number) => number;
    readonly wasmlensmatrix_d_model: (a: number) => number;
    readonly wasmlensmatrix_num_layers: (a: number) => number;
    readonly wasmlensmatrixlist_new: () => number;
    readonly wasmlensmatrixlist_push: (a: number, b: number, c: number) => [number, number];
    readonly wasmlensmatrixlist_push_identity: (a: number) => void;
    readonly wasmmodel_create_lens_matrix: (a: number, b: number, c: number) => [number, number, number];
    readonly wasmmodel_create_sae: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number, number];
    readonly wasmmodel_embed_rows: (a: number, b: number, c: number) => any;
    readonly wasmmodel_forward: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => any;
    readonly wasmmodel_forward_prepared: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => any;
    readonly wasmmodel_forward_prepared_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => any;
    readonly wasmmodel_forward_top_k: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => any;
    readonly wasmmodel_forward_top_k_prepared_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => any;
    readonly wasmmodel_forward_top_k_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => any;
    readonly wasmmodel_forward_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmmodel_from_safetensors: (a: number, b: number, c: number, d: any, e: number, f: number) => [number, number, number];
    readonly wasmmodel_generate_fast: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmmodel_generate_fast_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => any;
    readonly wasmmodel_generate_greedy: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => any;
    readonly wasmmodel_head_weights: (a: number, b: number, c: number, d: number) => any;
    readonly wasmmodel_head_write_dots: (a: number, b: number, c: number, d: number, e: number, f: number) => any;
    readonly wasmmodel_head_write_grams: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly wasmmodel_info: (a: number) => [number, number, number];
    readonly wasmmodel_is_fast_path: (a: number) => number;
    readonly wasmmodel_lens_read: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => any;
    readonly wasmmodel_lens_read_layers: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => any;
    readonly wasmmodel_lens_read_with_matrix: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => any;
    readonly wasmmodel_lens_transport: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly wasmmodel_memory_stats: (a: number) => [number, number, number];
    readonly wasmmodel_memory_stats_with_session: (a: number, b: number) => [number, number, number];
    readonly wasmmodel_neuron_read_dots: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmmodel_neuron_weights: (a: number, b: number, c: number, d: number) => any;
    readonly wasmmodel_neuron_write_dots: (a: number, b: number, c: number, d: number, e: number, f: number) => any;
    readonly wasmmodel_new_session: (a: number, b: number) => number;
    readonly wasmmodel_norm_sites: (a: number) => [number, number, number];
    readonly wasmmodel_norm_weights: (a: number, b: number, c: number) => any;
    readonly wasmmodel_ov_weights: (a: number, b: number, c: number, d: number) => any;
    readonly wasmmodel_ov_write_dots: (a: number, b: number, c: number, d: number, e: number, f: number) => any;
    readonly wasmmodel_prepare_hooks: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly wasmmodel_read_attn_rows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => any;
    readonly wasmmodel_reset_pool_peak: (a: number) => void;
    readonly wasmmodel_s_lens_footprint: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number) => any;
    readonly wasmmodel_s_lens_footprint_with_matrix: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number) => any;
    readonly wasmmodel_sae_decode: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly wasmmodel_sae_encode: (a: number, b: number, c: number, d: number, e: number) => any;
    readonly wasmmodel_sae_encode_topk: (a: number, b: number, c: number, d: number, e: number, f: number) => any;
    readonly wasmmodel_sample_next: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => any;
    readonly wasmmodel_sample_next_prepared_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmmodel_sample_next_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => any;
    readonly wasmmodel_set_fast_path: (a: number, b: number) => void;
    readonly wasmmodel_site_names: (a: number) => any;
    readonly wasmmodel_sites: (a: number) => [number, number, number];
    readonly wasmmodel_top_k_logits: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => any;
    readonly wasmmodel_top_units: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => any;
    readonly wasmmodel_unembed_rows: (a: number, b: number, c: number) => any;
    readonly wasmpreparedhookprogram_active: (a: number) => any;
    readonly wasmpreparedhookprogram_num_actions: (a: number) => number;
    readonly wasmpreparedhookprogram_num_preloaded_buffers: (a: number) => number;
    readonly wasmpreparedhookprogram_set_action_active: (a: number, b: number, c: number) => [number, number];
    readonly wasmpreparedhookprogram_set_active: (a: number, b: number, c: number) => [number, number];
    readonly wasmpreparedhookprogram_set_all_active: (a: number, b: number) => void;
    readonly wasmpreparedhookprogram_state_slots: (a: number) => [number, number, number];
    readonly wasmsae_byte_size: (a: number) => number;
    readonly wasmsae_d_model: (a: number) => number;
    readonly wasmsae_has_decoder: (a: number) => number;
    readonly wasmsae_n_features: (a: number) => number;
    readonly wasmsession_clear_state: (a: number) => void;
    readonly wasmsession_create_state_zeros: (a: number, b: number, c: number, d: number) => void;
    readonly wasmsession_declare_state: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasmsession_get_state: (a: number, b: number, c: number) => any;
    readonly wasmsession_has_state: (a: number, b: number, c: number) => number;
    readonly wasmsession_pos: (a: number) => number;
    readonly wasmsession_reset: (a: number) => void;
    readonly wasmsession_set_state: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly wasmsession_step: (a: number) => number;
    readonly wasmsession_truncate: (a: number, b: number) => [number, number];
    readonly wasmsession_write_state: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly wasmsession_zero_all_state: (a: number) => void;
    readonly wasmsession_zero_state: (a: number, b: number, c: number) => [number, number];
    readonly wasmvocabgram_finish: (a: number) => [number, number];
    readonly wasmvocabgram_push: (a: number, b: number, c: number) => [number, number];
    readonly wasmweightbuilder_add_mlc_q4_pair: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number];
    readonly wasmweightbuilder_add_mlc_q4_rows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => [number, number];
    readonly wasmweightbuilder_add_mlc_tensor_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly wasmweightbuilder_add_tensor_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasmweightbuilder_add_tensor_rows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number];
    readonly wasmweightbuilder_build: (a: number) => [number, number, number];
    readonly wasmweightbuilder_from_mlc: (a: number, b: number, c: number) => [number, number, number];
    readonly wasmweightbuilder_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly wasmweightbuilder_takes_mlc_q4_rows: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly wasmweightbuilder_takes_rows: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => number;
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__145: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__146: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_: (a: number, b: number, c: any) => void;
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__144: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
