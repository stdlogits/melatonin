/**
 * `stdlogits.lens.v1` lens bundles, read through rslens' Canonical Readout Law.
 */
import type { MelatoninLensMatrix, MelatoninModel } from "./index.js";
/**
 * Where a residual is read or written in block `l`: `"in"` is the attention input, `"mid"` the
 * MLP input (after attention's write), `"out"` after the MLP's write.
 */
export type LensPoint = "in" | "mid" | "out";
export type LensKind = "r_write" | "r_read" | "s_read" | "s_write";
export interface LensBundleMeta {
    format: "stdlogits.lens.v1";
    rules: string;
    rules_hash: string;
    kind: string;
    target_layer: number | null;
    skip_first: number;
    doc_weighting: string;
    n_docs: number;
    split_half: Record<string, (number | null)[]>;
    d_model: number;
    n_layers: number;
    extra: Record<string, unknown>;
}
/**
 * A parsed lens bundle. Matrices are `[dModel, dModel]` row-major, computed synchronously on
 * the CPU; run large ones in a Worker.
 */
export declare class LensBundle {
    private readonly _inner;
    private constructor();
    /** Copy a bundle's bytes into wasm memory and validate it. */
    static load(bytes: Uint8Array | ArrayBuffer, wasmModuleOrUrl?: URL | string | BufferSource): Promise<LensBundle>;
    get dModel(): number;
    get nLayers(): number;
    get meta(): LensBundleMeta;
    /** Gram of a `[V, dModel]` unembedding under the bundle's final norm, over `kept` ids or all. */
    readoutGram(unembed: Float32Array, kept?: ArrayLike<number>): Float64Array;
    /** Gram of a `[V, dModel]` embedding, over `kept` ids or all. */
    embedGram(embed: Float32Array, kept?: ArrayLike<number>): Float64Array;
    private _gram;
    /** Conditioned R-lens: a vector `x` reads as `x @ M^T`. */
    rWrite(point: LensPoint, layer: number): Float32Array;
    /** Raw R through the read metric: a covector `x` reads as `x @ M^T`. */
    rRead(point: LensPoint, layer: number, readoutGram: Float64Array): Float32Array;
    /** Conditioned S-lens: a covector `x` reads as `u = x @ M`. */
    sRead(point: LensPoint, layer: number): Float32Array;
    /** Raw S through the polar whitener: a vector `x` reads as `u = x @ M`. */
    sWrite(point: LensPoint, layer: number, embedGram: Float64Array): Float32Array;
    private _matrix;
    /**
     * Upload one of the four matrices for `lensReadLayers` (R) or `sLensFootprint` (S, which is
     * uploaded transposed to `[d_embed, d_resid]`). `gram` is the Gram the `*Read`/`sWrite`
     * matrix needs.
     */
    lensMatrix(model: MelatoninModel, kind: LensKind, point: LensPoint, layer: number, gram?: Float64Array): MelatoninLensMatrix;
    free(): void;
}
