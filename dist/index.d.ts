/**
 * `@stdlogits/loupe` — WebGPU interpretability engine for browser & native.
 */
import { WasmGpuContext, WasmSession } from "./wasm/loupe_wasm.js";
import { HttpRangeWeightSource, InMemoryWeightSource, LoadProgress, WeightSource, streamWeightsToBuilder } from "./weights.js";
import { Tokenizer } from "./tokenizer.js";
export { HttpRangeWeightSource, InMemoryWeightSource, Tokenizer, streamWeightsToBuilder, };
export type { LoadProgress, WeightSource };
export type WeightDtype = "f16" | "f32";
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
    /** GPU weight storage precision (`"f16"` default for browsers; `"f32"` for exact parity). */
    weightDtype?: WeightDtype;
    /** Optional shared `LoupeContext` from `initLoupe()`. */
    context?: LoupeContext;
    /** Optional progress callback during streaming weight upload. */
    onProgress?: (progress: LoadProgress) => void;
}
export interface ForwardOptions {
    batchSize?: number;
    session?: LoupeSession;
    hooks?: HookProgram;
}
/** Initialize the wasm module and request a WebGPU adapter & device. */
export declare function initLoupe(wasmModuleOrUrl?: URL | string | BufferSource): Promise<LoupeContext>;
export declare class LoupeContext {
    /** @internal */
    readonly _inner: WasmGpuContext;
    constructor(inner: WasmGpuContext);
    get adapterName(): string;
    get maxStorageBufferBindingSize(): number;
    get maxBufferSize(): number;
}
/**
 * Runtime hook program defining site reads and in-place GPU write interventions.
 * Installing or swapping a `HookProgram` between forward passes or decode steps never rebuilds the model.
 */
export declare class HookProgram {
    private readonly entries;
    private readonly buffers;
    private pushBuf;
    read(site: string, opts?: {
        tag?: string;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    readUnits(site: string, indices: number[], opts?: {
        tag?: string;
        unitWidth?: number;
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    cache(site: string, slot: string, opts?: {
        positions?: PositionSpec;
        phase?: PhaseFilter;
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
        stateSlot?: string;
        workgroups?: [number, number, number];
        positions?: PositionSpec;
        phase?: PhaseFilter;
    }): this;
    /** @internal */
    _serialize(): {
        json: string;
        buffers: Float32Array[];
    };
}
export declare class LoupeSession {
    /** @internal */
    readonly _inner: WasmSession;
    constructor(inner: WasmSession);
    get pos(): number;
    get step(): number;
    reset(): void;
    setState(slot: string, data: Float32Array | number[]): void;
    getState(slot: string): Promise<Float32Array>;
    free(): void;
}
export declare class LoupeModel {
    private readonly inner;
    readonly info: ModelInfo;
    private constructor();
    /**
     * Load a model by streaming tensors from any `WeightSource` (HTTP range, OPFS, or in-memory)
     * directly into WebGPU buffers. Defaults to packed f16 weight storage (`"f16"`).
     */
    static load(source: WeightSource, options?: LoadModelOptions): Promise<LoupeModel>;
    /** Convenience loader for a Hugging Face repository ID over CORS HTTP range requests. */
    static loadFromHuggingFace(repoId: string, options?: LoadModelOptions & {
        revision?: string;
        headers?: Record<string, string>;
    }): Promise<LoupeModel>;
    siteNames(): string[];
    sites(): SiteDescriptor[];
    newSession(maxSeq: number): LoupeSession;
    forward(tokens: number[] | Uint32Array, options?: ForwardOptions): Promise<ForwardOutput>;
    generateGreedy(prompt: number[] | Uint32Array, maxNewTokens: number, hooks?: HookProgram): Promise<Uint32Array>;
    free(): void;
}
