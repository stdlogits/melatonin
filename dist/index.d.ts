/**
 * `@stdlogits/melatonin` — WebGPU interpretability engine for browser & native.
 */
import { WasmCpuSession, WasmGpuContext, WasmLensMatrix, WasmModel, WasmPreparedHookProgram, WasmSae, WasmSession } from "./wasm/melatonin_wasm.js";
import { HttpRangeWeightSource, InMemoryWeightSource, LoadProgress, WeightSource, streamMlcWeightsToBuilder, streamWeightsToBuilder } from "./weights.js";
import { Tokenizer } from "./tokenizer.js";
export * from "./lens_bundle.js";
export { HttpRangeWeightSource, InMemoryWeightSource, Tokenizer, streamMlcWeightsToBuilder, streamWeightsToBuilder, };
export type { LoadProgress, WeightSource };
/**
 * Storage precision for 2-D model weight matrices (`Matrix` buffers).
 *
 * All activations, residuals, KV/recurrent caches, hooks, and matmul accumulators stay `f32`.
 * - `"f16"` (browser safetensors default): packs all 2-D linear projections and token
 *   embedding/unembedding matrices into IEEE `f16` (halving >99% of VRAM, unpacked to `f32`
 *   inside kernels), while intentionally keeping 1-D parameters (norms, biases, DeltaNet
 *   `A_log`/`dt_bias`), learned positional embeddings (`wpe.weight`), small `conv1d` weights,
 *   per-layer scalars, and 3-D stacked MoE expert tensors in `f32`. On checkpoints originally
 *   stored in `f32` (e.g. GPT-2), this produces an expected ~2–3e-4 relative logit delta vs `"f32"`.
 * - `"f32"`: stores all weights in `f32` for exact fp32 parity.
 * - `"q4f32"`: auto-selected for MLC `q4f32_1` checkpoints (4-bit matrices with `f32` scales and `f32` norms).
 */
export type WeightDtype = "f16" | "f32" | "q4f32";
/** Execution backend selection (`"auto"` tries WebGPU first and falls back to WASM SIMD128 CPU). */
export type MelatoninBackend = "auto" | "webgpu" | "cpu";
export interface InitMelatoninOptions {
    wasmModuleOrUrl?: URL | string | BufferSource;
    /** Execution backend preference (`"auto"` default: uses WebGPU when available, else WASM SIMD128 CPU). */
    backend?: MelatoninBackend;
}
export interface FastGenerateOptions {
    maxNewTokens: number;
    /** `<= 0` (default `0`) uses GPU-autonomous multi-step greedy batching. */
    temperature?: number;
    topK?: number;
    topP?: number;
    seed?: number;
    /** Stop immediately once any token ID in this list is generated. */
    eosTokenIds?: number[] | Uint32Array;
    /** Optional persistent KV/recurrent session (for multi-turn chat or prompt caching). */
    session?: MelatoninSession;
    /** Optional streaming token callback; return `false` to stop generation early. */
    onToken?: (tokenId: number) => boolean | void;
}
/** Current supported `HookProgram` wire format version (matches `melatonin_core::HOOK_PROGRAM_WIRE_VERSION`). */
export declare const HOOK_PROGRAM_WIRE_VERSION = 1;
/** Bitmask flag in `HookContext::flags` indicating a cold sequence start (`pos_offset == 0 && phase == prefill`). */
export declare const HOOK_FLAG_COLD = 1;
export type CustomWorkgroups = "auto" | "per_row" | [number, number, number];
export interface HookProgramWirePayload {
    json: string;
    buffers: Float32Array[];
}
export type PositionSpec = "all" | "last" | {
    range: [number, number];
} | {
    indices: number[];
} | {
    absolute: number[];
} | {
    fromAbs: number;
};
export type PhaseFilter = "any" | "prefill" | "decode" | {
    stepRange: [number, number];
};
export interface ModelInfo {
    model_type: string;
    num_layers: number;
    hidden_size: number;
    vocab_size: number;
    max_position_embeddings: number;
    weight_dtype: WeightDtype;
}
export interface MemoryStats {
    weight_bytes: number;
    session_cache_bytes: number;
    pool_allocated_bytes: number;
    pool_in_use_bytes: number;
    pool_peak_allocated_bytes: number;
    pool_peak_in_use_bytes: number;
    total_peak_gpu_bytes: number;
}
export interface SiteDescriptor {
    name: string;
    layer: number | null;
    kind: string;
    shape: number[];
    unit_width: number | null;
    description: string;
}
export interface TensorRead {
    data: Float32Array;
    shape: number[];
}
export interface ForwardOutput {
    logits: Float32Array;
    logitsShape: number[];
    reads: Record<string, TensorRead>;
}
export interface LoadModelOptions {
    /**
     * GPU weight storage precision for safetensors checkpoints (`"f16"` default for browsers; `"f32"` for exact fp32 parity).
     *
     * Under `"f16"`, 2-D linear projections and token embeddings/unembeddings are packed as IEEE `f16`
     * (unpacked to `f32` inside kernels), while 1-D params (norms, biases, `A_log`, `dt_bias`),
     * `wpe.weight`, `conv1d`, scalars, and 3-D MoE expert tensors intentionally stay `f32`.
     * Ignored for MLC `q4f32_1` checkpoints, which always load as `"q4f32"`.
     */
    weightDtype?: WeightDtype;
    /** Optional shared `MelatoninContext` from `initMelatonin()`. */
    context?: MelatoninContext;
    /** Optional progress callback during streaming weight upload. */
    onProgress?: (progress: LoadProgress) => void;
    /**
     * Enable the zero-interpretability fast path (`false` default: full interpretability).
     *
     * When `true`, `forward`, `sampleNext`, `generateGreedy`, and `generateFast` strip all
     * interpretability hooks/sites/caches and run fused single-ComputePass FlashAttention prefill +
     * pre-compiled zero-allocation `FastDecodePlan` decode with GPU-autonomous greedy batching.
     */
    fastPath?: boolean;
    /** Execution backend preference (`"auto"` default: WebGPU with seamless WASM SIMD128 CPU fallback). */
    backend?: MelatoninBackend;
}
export type LogitsMode = "all" | "last" | "none" | {
    positions: number[];
};
export interface ForwardOptions {
    batchSize?: number;
    session?: MelatoninSession;
    hooks?: HookProgram | PreparedHookProgram;
    /** Which token positions to compute `lm_head` logits for (`"all"` default, `"last"`, `"none"`, or `{ positions }`). */
    logits?: LogitsMode;
}
export interface CustomWgslOptions {
    /** Shape of `data`: `[rows, dim]` or `[batch, seqLen, dim]`. */
    shape: [number, number] | [number, number, number];
    entryPoint?: string;
    params?: Float32Array | number[];
    uniforms?: Uint32Array | number[];
    state?: Float32Array | number[];
    positions?: PositionSpec;
    workgroups?: CustomWorkgroups;
    posOffset?: number;
    phase?: "prefill" | "decode";
    step?: number;
    cold?: boolean;
}
export interface CustomWgslResult {
    data: Float32Array;
    shape: number[];
    state: Float32Array | null;
}
export interface LensReadResult {
    nRows: number;
    topK: number;
    topIds: Uint32Array;
    topProbs: Float32Array;
    probeProbs: Float32Array;
    logsumexp: Float32Array;
}
/**
 * Exact full-vocabulary layer-aggregated top-`w` output from `lensReadLayers`, where
 * `strength(v) = (1 / nLayers) * sum_{l=0..nLayers-1} p_l(v)`.
 */
export interface LensAggregateResult {
    topW: number;
    nLayers: number;
    /** `[topW]` token IDs ranked by `strength(v)` descending (ties broken by lower token ID ascending). */
    ids: Uint32Array;
    /** `[topW]` exact `strength(ids[i]) = mean_l p_l(ids[i])` over the full vocabulary. */
    strengths: Float32Array;
    /** Flattened `[topW, nLayers]` exact per-layer probabilities `p_l(ids[i])` (row `i` is token `ids[i]`). */
    perLayerProbs: Float32Array;
}
/**
 * Result of a batched multi-layer R-lens or logit-lens read (`lensReadLayers`) executed in a
 * single GPU submission and single readback.
 */
export interface MultiLayerLensReadResult {
    nLayers: number;
    topK: number;
    /** Flattened `[nLayers, topK]` token IDs ranked by probability descending (ties: id ascending). */
    topIds: Uint32Array;
    /** Flattened `[nLayers, topK]` exact full-vocabulary softmax probabilities. */
    topProbs: Float32Array;
    /** Flattened `[nLayers, probeTokenIds.length]` exact probabilities for requested probe token IDs. */
    probeProbs: Float32Array;
    /** `[nLayers]` exact full-vocabulary `logsumexp` per layer. */
    logsumexp: Float32Array;
    /** `[nLayers, m]` probabilities of each row's `rowTokenIds` (empty without them). */
    rowProbs: Float32Array;
    /** `[nLayers, m]` ranks: how many tokens have a strictly greater logit (0: the likeliest). */
    rowRanks: Uint32Array;
    /** Exact full-vocabulary fused aggregate when `aggregateTopW > 0`, else `null`. */
    aggregate: LensAggregateResult | null;
}
export interface LensReadLayersOptions {
    /** Number of layer rows in `vectors` (`[nLayers, hidden_size]`). Defaults to `vectors.length / hidden_size`. */
    nLayers?: number;
    /**
     * Resident GPU lens projection matrices `J_l` (`x_l = h_l @ J_l^T`, row-major `[d_model, d_model]`):
     * - omit for logit lens (identity for all rows);
     * - pass a single stacked `MelatoninLensMatrix` (indexed by `lensLayers ?? [0..nLayers-1]`);
     * - or pass an array of `nLayers` per-layer `MelatoninLensMatrix` handles (`null`/`undefined` entries use identity).
     */
    lensMatrices?: MelatoninLensMatrix | ReadonlyArray<MelatoninLensMatrix | null | undefined>;
    /**
     * Optional per-row layer index within each `MelatoninLensMatrix`.
     * For a single stacked handle defaults to `[0, 1, ..., nLayers - 1]`; for a per-layer array defaults to `0` for each handle.
     */
    lensLayers?: number[] | Uint32Array;
    /** Per-layer top-k tokens (`1..=256`, default `10`). */
    topK?: number;
    /** Exact probe token IDs evaluated at every layer. */
    probeTokenIds?: number[] | Uint32Array;
    /**
     * When set (`1..=256`), fuses the exact full-vocabulary aggregate `strength(v) = mean_l p_l(v)`
     * and gathers `[topW, nLayers]` per-layer probabilities for every winning token in the same
     * GPU submission and readback.
     */
    aggregateTopW?: number;
    /** Each row's own tokens, `[nLayers, m]` flattened with `m` from 1 to 9. */
    rowTokenIds?: number[] | Uint32Array;
}
export interface FootprintReadResult {
    nRows: number;
    topK: number;
    topIds: Uint32Array;
    topScores: Float32Array;
    probeScores: Float32Array;
    /** `[nRows, m]` footprints of each row's `rowTokenIds`, the mask aside (empty without them). */
    rowScores: Float32Array;
    /** `[nRows, m]` ranks: how many unmasked tokens have a strictly greater footprint. */
    rowRanks: Uint32Array;
}
export interface SaeTopKResult {
    nRows: number;
    topK: number;
    ids: Uint32Array;
    acts: Float32Array;
}
export interface TopUnitsResult {
    nRows: number;
    topK: number;
    posIds: Uint32Array;
    posScores: Float32Array;
    posRaw: Float32Array;
    negIds: Uint32Array;
    negScores: Float32Array;
    negRaw: Float32Array;
}
export interface NeuronWeights {
    dModel: number;
    gate: Float32Array | null;
    up: Float32Array;
    down: Float32Array;
}
export interface HeadWeights {
    headDim: number;
    keyDim?: number;
    dModel: number;
    q: Float32Array;
    k: Float32Array;
    v: Float32Array;
    o: Float32Array;
    /** `[n, keyDim, keyDim]` row-major bilinear maps `B`, by which a query meets a key as `qᵀ B k`
     *  (absent where queries meet keys channel by channel). */
    qkMap?: Float32Array;
}
export interface OvWeights {
    headDim: number;
    dModel: number;
    nHeads: number;
    nKvHeads: number;
    value: Float32Array;
    gate: Float32Array;
    o: Float32Array;
}
export type NormKind = "rms_norm" | "layer_norm";
export interface NormWeights {
    kind: NormKind;
    /** Effective per-coordinate multiplicative gain exactly as applied by `forward` (folding Gemma/Qwen3.5 `1 + w` and MLC pre-offset norms). */
    weight: Float32Array;
    /** Additive bias for LayerNorm when present; `null` for RMSNorm. */
    bias: Float32Array | null;
    eps: number;
}
export type SparseFloatMap = Map<number, number> | Record<number, number> | Array<[number, number]> | {
    ids: Uint32Array | number[];
    values: Float32Array | number[];
};
export type SparseCountMap = Map<number, number> | Record<number, number> | Array<[number, number]> | {
    ids: Uint32Array | number[];
    counts: Uint32Array | number[];
};
export interface SparseLogitPenalties {
    presence?: number;
    frequency?: number;
    counts?: SparseCountMap;
}
export interface TopKOptions {
    bias?: SparseFloatMap;
    penalties?: SparseLogitPenalties;
}
export interface TopKResult {
    ids: Uint32Array;
    logits: Float32Array;
}
export interface ForwardTopKOptions extends TopKOptions {
    session?: MelatoninSession;
    hooks?: HookProgram | PreparedHookProgram;
}
export interface ForwardTopKResult extends TopKResult {
    reads: Record<string, TensorRead>;
}
export type MelatoninGpuErrorCode = "DEVICE_LOST" | "OUT_OF_MEMORY" | "GPU_ERROR";
export interface DeviceLostInfo {
    reason: "destroyed" | "unknown" | string;
    message: string;
}
export interface AdapterInfo {
    /** Human-readable adapter label constructed from description/vendor/architecture/device. */
    name: string;
    vendor: string;
    architecture: string;
    device: string;
    description: string;
}
/**
 * Typed error raised when a WebGPU operation fails due to a lost device, out-of-memory
 * allocation, or GPU runtime failure.
 */
export declare class MelatoninGpuError extends Error {
    readonly code: MelatoninGpuErrorCode;
    readonly reason?: string;
    constructor(code: MelatoninGpuErrorCode, message: string, opts?: {
        reason?: string;
        cause?: unknown;
    });
    static isDeviceLost(err: unknown): err is MelatoninGpuError;
    static isOutOfMemory(err: unknown): err is MelatoninGpuError;
}
export interface SampleOptions {
    session?: MelatoninSession;
    hooks?: HookProgram | PreparedHookProgram;
    temperature?: number;
    topK?: number;
    topP?: number;
    seed?: number;
    returnTopK?: number;
}
export interface SampleResult {
    tokenId: number;
    logprob: number;
    entropy: number;
    topIds: Uint32Array;
    topProbs: Float32Array;
    reads: Record<string, TensorRead>;
}
/**
 * Initialize the wasm module and request a WebGPU adapter & device (or fall back to the
 * pure-Rust WASM SIMD128 CPU engine when `backend: "cpu"` or when WebGPU is unavailable
 * under `backend: "auto"`).
 */
export declare function initMelatonin(wasmModuleOrUrlOrOptions?: URL | string | BufferSource | InitMelatoninOptions): Promise<MelatoninContext>;
export declare class MelatoninContext {
    /** @internal */
    readonly _inner: WasmGpuContext | null;
    readonly backend: "webgpu" | "cpu";
    readonly adapterInfo: AdapterInfo;
    /** Resolves once with `{ reason, message }` when the underlying WebGPU device is lost. */
    readonly deviceLost: Promise<DeviceLostInfo>;
    private _lostInfo;
    private readonly _lostListeners;
    private readonly _oomListeners;
    private _oomPumpActive;
    constructor(inner: WasmGpuContext | null, adapterInfo?: AdapterInfo);
    /** @internal */
    static _createCpu(): MelatoninContext;
    private _requireGpu;
    get adapterName(): string;
    get hasSubgroups(): boolean;
    get hasShaderF16(): boolean;
    get runtimeSubgroupSize(): number;
    get maxStorageBufferBindingSize(): number;
    get maxBufferSize(): number;
    get isDeviceLost(): boolean;
    get deviceLostInfo(): DeviceLostInfo | null;
    /** The out-of-memory message no failed call has reported yet. */
    get lastOomError(): string | null;
    /** @internal */
    _takeOomError(): string | null;
    /** Register a callback invoked once when the device is lost (or immediately if already lost). Returns an unsubscribe function. */
    onDeviceLost(cb: (info: DeviceLostInfo) => void): () => void;
    /** Register a callback invoked whenever WebGPU surfaces an uncaptured out-of-memory error. Returns an unsubscribe function. */
    onOutOfMemory(cb: (err: MelatoninGpuError) => void): () => void;
    private _ensureOomPump;
    /** Explicitly destroy the underlying WebGPU device (triggers `deviceLost`). */
    destroy(): void;
    /**
     * Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seqLen, dim]`
     * float32 buffer without loading a model, using the exact same `@group(0)` hook ABI.
     */
    runCustomWgsl(source: string, data: Float32Array | number[], options: CustomWgslOptions): Promise<CustomWgslResult>;
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, optionally applying sparse
     * presence/frequency penalties followed by additive logit bias. Returns `{ ids, logits }` in
     * descending order with ties broken by lower token ID.
     */
    topK(logitsRow: Float32Array | number[], k: number, options?: TopKOptions): Promise<TopKResult>;
}
/**
 * Convenience wrapper for `ctx.runCustomWgsl(...)` using the default (or provided) `MelatoninContext`.
 */
export declare function runCustomWgsl(source: string, data: Float32Array | number[], options: CustomWgslOptions & {
    context?: MelatoninContext;
}): Promise<CustomWgslResult>;
/**
 * Convenience wrapper for `ctx.topK(...)` using the default (or provided) `MelatoninContext`.
 */
export declare function topK(logitsRow: Float32Array | number[], k: number, options?: TopKOptions & {
    context?: MelatoninContext;
}): Promise<TopKResult>;
/**
 * Runtime hook program defining site reads and in-place GPU write interventions.
 * Installing or swapping a `HookProgram` between forward passes or decode steps never rebuilds the model.
 */
export declare class HookProgram {
    private readonly entries;
    private readonly buffers;
    private readonly _stateSlots;
    private pushBuf;
    /** Declare a persistent `StateBank` slot of `length` f32 elements that survives `session.reset()` (zeroed in place). */
    declareState(slot: string, length: number): this;
    get stateSlots(): Record<string, number>;
    read(site: string, opts?: {
        tag?: string;
        positions?: PositionSpec;
        phase?: PhaseFilter;
        beforeWrites?: boolean;
    }): this;
    readUnits(site: string, indices: number[], opts?: {
        tag?: string;
        unitWidth?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
        beforeWrites?: boolean;
    }): this;
    cache(site: string, slot: string, opts?: {
        positions?: PositionSpec;
        phase?: PhaseFilter;
        beforeWrites?: boolean;
    }): this;
    add(site: string, vector: Float32Array | number[], opts?: {
        scale?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    projectOut(site: string, readRows: Float32Array | number[], writeRows: Float32Array | number[], rank: number, dim: number, opts?: {
        scale?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    setUnits(site: string, indices: number[], values: number | Float32Array | number[], opts?: {
        unitWidth?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    scaleShiftUnits(site: string, indices: number[], scale: number | Float32Array | number[], shift: number | Float32Array | number[], opts?: {
        unitWidth?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    meanAblateUnits(site: string, indices: number[], opts?: {
        unitWidth?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    patch(site: string, source: {
        cacheSlot: string;
    } | {
        values: Float32Array | number[];
        shape?: number[];
    }, opts?: {
        alpha?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    customWgsl(site: string, source: string, opts?: {
        entryPoint?: string;
        params?: Float32Array | number[];
        uniforms?: Uint32Array | number[];
        stateSlot?: string;
        workgroups?: CustomWorkgroups;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    get numActions(): number;
    /** Serialize into the versioned hook-program wire format (`format: 1`) plus `Float32Array` payload buffers. */
    toWire(): HookProgramWirePayload;
    /** Construct a `HookProgram` from a versioned wire JSON string and parallel `Float32Array` payload buffers. */
    static fromWire(json: string, buffers?: ArrayLike<Float32Array | number[]>): HookProgram;
    /** @internal */
    _serialize(): HookProgramWirePayload;
}
export declare class PreparedHookProgram {
    /** @internal */
    readonly _inner: WasmPreparedHookProgram;
    constructor(inner: WasmPreparedHookProgram);
    get numPreloadedBuffers(): number;
    get numActions(): number;
    get active(): boolean[];
    setActive(mask: ArrayLike<boolean | number>): void;
    setActionActive(actionId: number, active: boolean): void;
    setAllActive(active: boolean): void;
    get stateSlots(): Record<string, number>;
    free(): void;
}
export declare class MelatoninLensMatrix {
    /** @internal */
    readonly _inner: WasmLensMatrix;
    constructor(inner: WasmLensMatrix);
    get dModel(): number;
    get numLayers(): number;
    get byteSize(): number;
    free(): void;
}
export declare class MelatoninSae {
    /** @internal */
    readonly _inner: WasmSae;
    private readonly model;
    constructor(model: WasmModel, inner: WasmSae);
    get dModel(): number;
    get nFeatures(): number;
    /** Whether decoder weights (`wDec`) are resident (`false` for encoder-only SAEs). */
    get hasDecoder(): boolean;
    /** Total GPU buffer bytes held by this SAE's weights. */
    get byteSize(): number;
    encode(x: Float32Array | number[], nRows?: number): Promise<Float32Array>;
    encodeTopK(x: Float32Array | number[], topK: number, nRows?: number): Promise<SaeTopKResult>;
    decode(acts: Float32Array | number[], nRows?: number): Promise<Float32Array>;
    free(): void;
}
export declare class MelatoninSession {
    /** @internal */
    readonly _inner: WasmSession | null;
    /** @internal */
    readonly _cpuInner: WasmCpuSession | null;
    readonly backend: "webgpu" | "cpu";
    constructor(inner: WasmSession | WasmCpuSession, backend?: "webgpu" | "cpu");
    private _requireGpu;
    get pos(): number;
    get step(): number;
    reset(): void;
    truncate(length: number): void;
    clearState(): void;
    declareState(slot: string, length: number): void;
    createStateZeros(slot: string, length: number): void;
    setState(slot: string, data: Float32Array | number[]): void;
    writeState(slot: string, data: Float32Array | number[]): void;
    zeroState(slot: string): void;
    zeroAllState(): void;
    hasState(slot: string): boolean;
    getState(slot: string): Promise<Float32Array>;
    free(): void;
}
export declare class MelatoninModel {
    private readonly inner;
    private readonly cpuInner;
    private readonly ctx;
    readonly backend: "webgpu" | "cpu";
    readonly info: ModelInfo;
    private constructor();
    private _requireGpu;
    /** Whether the zero-interpretability fast path is currently enabled (`true` always on CPU backend). */
    get fastPath(): boolean;
    /** Toggle the zero-interpretability fast path at runtime (WebGPU backend). */
    setFastPath(enabled: boolean): void;
    /**
     * Load a model by streaming tensors from any `WeightSource` (HTTP range, OPFS, or in-memory)
     * directly into WebGPU buffers (or pure-Rust WASM SIMD128 CPU RAM when `backend: "cpu"` or
     * WebGPU is unavailable under `backend: "auto"`).
     *
     * Automatically detects published MLC `q4f32_1` repositories (`tensor-cache.json` +
     * `mlc-chat-config.json` + `params_shard_*.bin`) vs Hugging Face safetensors checkpoints
     * (`config.json` + `*.safetensors`). Safetensors checkpoints default to packed f16 (`"f16"`).
     */
    static load(source: WeightSource, options?: LoadModelOptions): Promise<MelatoninModel>;
    /** Convenience loader for a Hugging Face repository ID over CORS HTTP range requests. */
    static loadFromHuggingFace(repoId: string, options?: LoadModelOptions & {
        revision?: string;
        headers?: Record<string, string>;
    }): Promise<MelatoninModel>;
    siteNames(): string[];
    sites(): SiteDescriptor[];
    /** List canonical norm site names readable via `normWeights(site)`. */
    normSites(): string[];
    /** Read the effective f32 norm gain (and optional LayerNorm bias) for `site` as applied by `forward`. */
    normWeights(site: string): Promise<NormWeights>;
    newSession(maxSeq: number): MelatoninSession;
    memoryStats(session?: MelatoninSession): MemoryStats;
    resetPoolPeak(): void;
    prepareHooks(hooks: HookProgram): PreparedHookProgram;
    prepareHooksFromWire(json: string, buffers?: ArrayLike<Float32Array | number[]>): PreparedHookProgram;
    forward(tokens: number[] | Uint32Array, options?: ForwardOptions): Promise<ForwardOutput>;
    generateGreedy(prompt: number[] | Uint32Array, maxNewTokens: number, hooks?: HookProgram): Promise<Uint32Array>;
    /**
     * High-throughput zero-interpretability generation (works on both WebGPU and WASM SIMD128 CPU).
     *
     * On WebGPU, always executes the fused single-ComputePass fast path with GPU-autonomous
     * multi-step greedy batching when `temperature <= 0`, streaming tokens via `onToken` and
     * optionally persisting KV/recurrent state across turns in `session`.
     */
    generateFast(prompt: number[] | Uint32Array, options: FastGenerateOptions): Promise<Uint32Array>;
    /**
     * Upload a `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix
     * once onto WebGPU for zero-upload reuse in `lensRead` and `sLensFootprint`.
     */
    createLensMatrix(data: Float32Array | number[]): MelatoninLensMatrix;
    lensRead(vectors: Float32Array | number[], opts?: {
        nRows?: number;
        lensMatrix?: MelatoninLensMatrix | Float32Array | number[];
        lensLayer?: number;
        topK?: number;
        probeTokenIds?: number[] | Uint32Array;
    }): Promise<LensReadResult>;
    /**
     * Batched multi-layer GPU R-lens / logit-lens read over `[nLayers, d_model]` rows and per-layer
     * resident lens matrices in a single GPU submission and single readback.
     *
     * Per-layer semantics match `lensRead` (`p_l = softmax(softcap(W_U · final_norm(h_l @ J_l^T)))`).
     * When `aggregateTopW` is set (`1..=256`), also computes the exact full-vocabulary top-`w` of
     * `strength(v) = mean_l p_l(v)` and each winning token's `[w, nLayers]` per-layer probabilities
     * without a second pass.
     */
    lensReadLayers(vectors: Float32Array | number[], opts?: LensReadLayersOptions): Promise<MultiLayerLensReadResult>;
    /**
     * S-lens embedding-space footprint read over `[nRows, d_model]` residual vectors `h`:
     * `z(v) = (embed_scale * (u · E[v]) - u · meanE) / sqrt(max(varU, 1e-30))`
     * where `u = (h - neutralMean) @ kMatrix^T` (or `h - neutralMean` when `kMatrix` is omitted).
     *
     * **Orientation of `kMatrix`:** `kMatrix` is row-major `[d_embed, d_resid]` (`[d_model, d_model]`,
     * matching `lensMatrix` in `lensRead` and PyTorch `nn.Linear`), so row `j` of `kMatrix` is dotted
     * with `(h - neutralMean)` to produce embedding-basis coordinate `u[j]`. Callers whose S-lens
     * matrix is stored in `[d_resid, d_embed]` layout for `(h - neutralMean) @ K` must transpose it
     * before passing `kMatrix` (or before calling `createLensMatrix`).
     */
    sLensFootprint(vectors: Float32Array | number[], meanE: Float32Array | number[], opts?: {
        nRows?: number;
        /**
         * Optional row-major `[d_embed, d_resid]` (`[d_model, d_model]`) projection matrix applied as
         * `u = (h - neutralMean) @ kMatrix^T` (transpose first if stored as `[d_resid, d_embed]` for
         * right-multiplication `(h - neutralMean) @ K`). Accepts a GPU-resident `MelatoninLensMatrix`
         * or an inline flat float32 array; omit for identity projection.
         */
        kMatrix?: MelatoninLensMatrix | Float32Array | number[];
        /** Layer index within a stacked `MelatoninLensMatrix` `kMatrix` (default `0`). */
        kLayer?: number;
        neutralMean?: Float32Array | number[];
        covE?: Float32Array | number[];
        varU?: Float32Array | number[];
        maskIds?: number[] | Uint32Array;
        topK?: number;
        probeTokenIds?: number[] | Uint32Array;
        /** Each row's own tokens, `[nRows, m]` flattened with `m` from 1 to 9. */
        rowTokenIds?: number[] | Uint32Array;
    }): Promise<FootprintReadResult>;
    /**
     * Upload a GPU-resident Sparse Autoencoder (ReLU when `threshold` is omitted, JumpReLU when provided).
     *
     * - Omit `wDec` to create an **encoder-only** SAE (roughly halves GPU weight memory; `encode` and
     *   `encodeTopK` work identically, `bDec` may still be provided when `subtractBDec: true`, and
     *   calling `decode()` throws an unsupported error).
     * - `maxAct` (optional `[nFeatures]`): when provided, `encode` and `encodeTopK` divide every
     *   post-activation feature value by `max(maxAct[j], 1e-30)` (normalized `activation / maxAct`).
     *   Omit `maxAct` when raw unnormalized activations are desired (matching native drowse's SAE readout).
     */
    createSae(opts: {
        dModel: number;
        nFeatures: number;
        /** Row-major `[nFeatures, dModel]` encoder weight matrix (`pre = x_in @ wEnc^T + bEnc`). */
        wEnc: Float32Array | number[];
        /** `[nFeatures]` encoder bias vector. */
        bEnc: Float32Array | number[];
        /**
         * Optional row-major `[dModel, nFeatures]` decoder weight matrix (`recon = acts @ wDec^T + bDec`).
         * Omit to create an encoder-only SAE (halves GPU VRAM; `decode()` will throw).
         */
        wDec?: Float32Array | number[];
        /** Optional `[dModel]` decoder bias vector (also subtracted from inputs when `subtractBDec: true`). */
        bDec?: Float32Array | number[];
        /** Optional `[nFeatures]` JumpReLU threshold vector (`a > threshold[j] ? a : 0`). Omit for ReLU. */
        threshold?: Float32Array | number[];
        /**
         * Optional `[nFeatures]` per-feature maximum activation scale. When provided, every
         * post-activation feature value is divided by `max(maxAct[j], 1e-30)` during `encode` and
         * `encodeTopK`. Omit to return raw unnormalized activations (as native drowse's SAE readout does).
         */
        maxAct?: Float32Array | number[];
        /** When `true` and `bDec` is provided, subtract `bDec` from input vectors before `wEnc`. */
        subtractBDec?: boolean;
    }): MelatoninSae;
    topUnits(acts: Float32Array | number[], scalePos: Float32Array | number[], opts?: {
        nRows?: number;
        scaleNeg?: Float32Array | number[];
        topK?: number;
    }): Promise<TopUnitsResult>;
    attnRows(tokens: number[] | Uint32Array, layer: number, opts?: {
        batchSize?: number;
        heads?: number[];
        positions?: number[];
    }): Promise<TensorRead>;
    embedRows(tokenIds: number[] | Uint32Array): Promise<Float32Array>;
    unembedRows(tokenIds: number[] | Uint32Array): Promise<Float32Array>;
    neuronWeights(layer: number, neuronIds: number[] | Uint32Array): Promise<NeuronWeights>;
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the write vectors of `neuronIds` at
     * `layer` (columns of `down_proj`), on the GPU without reading the weights back: `[m, n]`,
     * row `r` holding `vectors[r] · down_proj[:, neuronIds[j]]`. Equal to a product over
     * `neuronWeights(layer, neuronIds).down` to f32 rounding, at a fraction of the cost.
     */
    neuronWriteDots(layer: number, vectors: Float32Array | number[], neuronIds: number[] | Uint32Array): Promise<Float32Array>;
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the read rows of `neuronIds` at `layer`,
     * on the GPU without reading the weights back: `[parts, m, n]`, the parts a gated MLP's gate and
     * up rows, or an ungated one's up rows. With `gain` (`[hidden_size]`) each row is first taken as
     * the norm before the MLP reads it (times the gain; less its mean with `centred`, as a LayerNorm
     * has it), and with `unit` at unit length. A mixture of experts is refused.
     */
    neuronReadDots(layer: number, vectors: Float32Array | number[], neuronIds: number[] | Uint32Array, form?: {
        gain?: Float32Array | null;
        centred?: boolean;
        unit?: boolean;
    }): Promise<Float32Array>;
    headWeights(layer: number, headIds: number[] | Uint32Array): Promise<HeadWeights>;
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the write vectors of `headIds` at
     * `layer` (each head's `head_dim` columns of `o_proj`), on the GPU without reading the weights
     * back: `[m, headIds.length · head_dim]`, entry `(r, j·head_dim + c)` holding
     * `vectors[r] · o_proj[:, headIds[j]·head_dim + c]`. Equal to a product over
     * `headWeights(layer, headIds).o` to f32 rounding.
     */
    headWriteDots(layer: number, vectors: Float32Array | number[], headIds: number[] | Uint32Array): Promise<Float32Array>;
    ovWeights(layer: number, unitIds: number[] | Uint32Array): Promise<OvWeights>;
    ovWriteDots(layer: number, vectors: Float32Array | number[], unitIds: number[] | Uint32Array): Promise<Float32Array>;
    /**
     * Compute every head's write Gram matrix `[n_heads, head_dim, head_dim]` at `layer` directly on
     * GPU from `o_proj` / `out_proj` without reading any weights back to CPU.
     */
    headWriteGrams(layer: number, opts?: {
        gamma?: Float32Array | number[] | null;
        centred?: boolean;
    }): Promise<Float32Array>;
    /**
     * Rows through resident lens matrices in one GPU submission and one readback: `vectors` is
     * `[c, m, hidden_size]` with one entry of `lensMatrices` per block of `m` rows, and block `b`'s
     * rows come back times `M_b` (`x @ M_b`) or, with `transpose`, times `M_bᵀ` (`x @ M_bᵀ`, the
     * orientation `lensRead` applies) → `[c, m, hidden_size]`. A `null` entry passes its rows
     * through. `lensLayers` picks each entry's plane within a stacked matrix (default `0`).
     * Neither orientation copies or transposes a matrix.
     */
    lensTransport(vectors: Float32Array | number[], lensMatrices: ReadonlyArray<MelatoninLensMatrix | null>, opts: {
        transpose: boolean;
        lensLayers?: number[] | Uint32Array;
    }): Promise<Float32Array>;
    sampleNext(tokens: number[] | Uint32Array, opts?: SampleOptions): Promise<SampleResult>;
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, optionally applying sparse
     * presence/frequency penalties followed by additive logit bias. Returns `{ ids, logits }` in
     * descending order with ties broken by lower token ID.
     */
    topK(logitsRow: Float32Array | number[], k: number, options?: TopKOptions): Promise<TopKResult>;
    /**
     * Run one forward step (`logits: "last"`) and compute exact device-side top-K candidates
     * directly on the GPU-resident logits row without transferring the full vocabulary row to JS.
     */
    forwardTopK(tokens: number[] | Uint32Array, k: number, options?: ForwardTopKOptions): Promise<ForwardTopKResult>;
    free(): void;
}
