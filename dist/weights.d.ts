/**
 * Pluggable browser weight sources for melatonin.
 *
 * Consumers with their own verified OPFS / IndexedDB artifact cache (such as drowse.ai)
 * only need to implement the minimal 2-method `WeightSource` interface (`readText` + `readRange`).
 */
export interface WeightSource {
    /** Read a small UTF-8 file (`config.json`, `model.safetensors.index.json`, `tokenizer.json`). */
    readText(path: string): Promise<string>;
    /** Read half-open byte range `[start, end)` from a binary shard file. */
    readRange(path: string, start: number, end: number): Promise<Uint8Array>;
    /** Optional existence check (avoids a 404 probe for `model.safetensors.index.json`). */
    hasFile?(path: string): Promise<boolean>;
}
export interface LoadProgress {
    loadedTensors: number;
    totalTensors: number;
    loadedBytes: number;
    totalBytes: number;
    currentTensor: string;
}
export interface SafetensorsEntry {
    dtype: string;
    shape: number[];
    data_offsets: [number, number];
}
export interface ParsedShardHeader {
    shardPath: string;
    dataStart: number;
    tensors: Record<string, SafetensorsEntry>;
}
/**
 * Default HTTP weight source using `Range` requests against a base URL (including Hugging Face
 * `resolve/main/` URLs, which serve CORS + byte ranges). Automatically falls back to full-file
 * caching if a static server ignores `Range` headers and responds with 200.
 */
export declare class HttpRangeWeightSource implements WeightSource {
    readonly baseUrl: string;
    private readonly headers;
    private readonly fullFileCache;
    constructor(baseUrl: string, headers?: Record<string, string>);
    /** Construct an HTTP range source pointing at a Hugging Face Hub repository. */
    static fromHuggingFace(repoId: string, revision?: string, headers?: Record<string, string>): HttpRangeWeightSource;
    private urlFor;
    hasFile(path: string): Promise<boolean>;
    readText(path: string): Promise<string>;
    readRange(path: string, start: number, end: number): Promise<Uint8Array>;
}
/**
 * In-memory `WeightSource` backed by a filename -> bytes/string map (useful for tests,
 * bundled tiny models, or user-dropped files).
 */
export declare class InMemoryWeightSource implements WeightSource {
    private readonly files;
    private readonly decoder;
    private readonly encoder;
    constructor(files: Record<string, Uint8Array | ArrayBuffer | string>);
    hasFile(path: string): Promise<boolean>;
    readText(path: string): Promise<string>;
    readRange(path: string, start: number, end: number): Promise<Uint8Array>;
}
/** Parse a safetensors header using only two small range reads (`8` bytes + JSON header). */
export declare function parseSafetensorsHeader(source: WeightSource, shardPath: string): Promise<ParsedShardHeader>;
export interface MlcTensorRecord {
    name: string;
    dtype: string;
    shape: number[];
    format?: string;
    byteOffset: number;
    nbytes: number;
}
export interface MlcShardRecord {
    dataPath: string;
    nbytes: number;
    records: MlcTensorRecord[];
}
export interface MlcTensorCacheManifest {
    metadata: {
        ParamSize: number;
        ParamBytes?: number;
        BitsPerParam?: number;
    };
    records: MlcShardRecord[];
}
/**
 * Stream an MLC `q4f32_1` checkpoint (`tensor-cache.json` + `params_shard_*.bin`) from any
 * `WeightSource` (HTTP Range, in-memory, or OPFS Blob) straight into a `WasmWeightBuilder`,
 * fetching one tensor / Q4 pair at a time via `readRange`.
 */
export declare function streamMlcWeightsToBuilder(source: WeightSource, addDirect: (name: string, dtype: string, format: string, shape: Uint32Array, raw: Uint8Array) => void, addQ4Pair: (baseName: string, totalRows: number, cols: number, qWeightRaw: Uint8Array, qScaleRaw: Uint8Array, scaleDtype: string, scaleFormat: string) => void, onProgress?: (p: LoadProgress) => void, preloadedCacheJson?: string, sink?: Q4RowSink): Promise<void>;
/** As [`RowSink`], for the two tensors of a 4-bit matrix. */
export interface Q4RowSink {
    takes: (baseName: string, rows: number, cols: number) => boolean;
    add: (baseName: string, rows: number, cols: number, from: number, qWeightRaw: Uint8Array, qScaleRaw: Uint8Array, scaleDtype: string, scaleFormat: string) => void;
    settled: () => Promise<unknown>;
}
/** Where the rows of a large matrix go, block by block, for a builder that takes them so. */
export interface RowSink {
    /** Whether this tensor may come in blocks. */
    takes: (name: string, dtype: string, shape: Uint32Array) => boolean;
    add: (name: string, dtype: string, shape: Uint32Array, from: number, raw: Uint8Array) => void;
    /** Resolves once the GPU has taken what it was given. */
    settled: () => Promise<unknown>;
}
/**
 * Stream all text-model tensors from a `WeightSource` into a `WasmWeightBuilder` one tensor
 * at a time. With `sink` a large matrix comes in blocks of rows, so that neither the page nor
 * wasm linear memory, which never shrinks, holds one whole; without it both hold the largest.
 */
export declare function streamWeightsToBuilder(source: WeightSource, addTensor: (name: string, dtype: string, shape: Uint32Array, raw: Uint8Array) => void, onProgress?: (p: LoadProgress) => void, sink?: RowSink): Promise<void>;
