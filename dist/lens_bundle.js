/**
 * `stdlogits.lens.v1` lens bundles, read through rslens' Canonical Readout Law.
 */
import initWasm, { WasmLensBundle } from "./wasm/melatonin_wasm.js";
const GRAM_ROWS = 1024;
/**
 * A parsed lens bundle. Matrices are `[dModel, dModel]` row-major, computed synchronously on
 * the CPU; run large ones in a Worker.
 */
export class LensBundle {
    _inner;
    constructor(_inner) {
        this._inner = _inner;
    }
    /** Copy a bundle's bytes into wasm memory and validate it. */
    static async load(bytes, wasmModuleOrUrl) {
        await initWasm(wasmModuleOrUrl ? { module_or_path: wasmModuleOrUrl } : undefined);
        return new LensBundle(new WasmLensBundle(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)));
    }
    get dModel() {
        return this._inner.d_model();
    }
    get nLayers() {
        return this._inner.n_layers();
    }
    get meta() {
        return JSON.parse(this._inner.meta_json());
    }
    /** Gram of a `[V, dModel]` unembedding under the bundle's final norm, over `kept` ids or all. */
    readoutGram(unembed, kept) {
        return this._gram(this._inner.readout_gram_builder(), unembed, kept);
    }
    /** Gram of a `[V, dModel]` embedding, over `kept` ids or all. */
    embedGram(embed, kept) {
        return this._gram(this._inner.embed_gram_builder(), embed, kept);
    }
    _gram(builder, matrix, kept) {
        const d = this.dModel;
        try {
            if (matrix.length % d !== 0) {
                throw new Error(`vocabulary matrix length ${matrix.length} is not a multiple of dModel ${d}`);
            }
            const rows = matrix.length / d;
            const n = kept ? kept.length : rows;
            const block = kept ? new Float32Array(GRAM_ROWS * d) : undefined;
            for (let start = 0; start < n; start += GRAM_ROWS) {
                const end = Math.min(n, start + GRAM_ROWS);
                if (!block) {
                    builder.push(matrix.subarray(start * d, end * d));
                    continue;
                }
                for (let i = start; i < end; i++) {
                    const id = kept[i];
                    if (!Number.isInteger(id) || id < 0 || id >= rows) {
                        throw new Error(`kept token id ${id} out of range`);
                    }
                    block.set(matrix.subarray(id * d, (id + 1) * d), (i - start) * d);
                }
                builder.push(block.subarray(0, (end - start) * d));
            }
            return builder.finish();
        }
        finally {
            builder.free();
        }
    }
    /** Conditioned R-lens: a vector `x` reads as `x @ M^T`. */
    rWrite(point, layer) {
        return this._matrix("r_write", point, layer);
    }
    /** Raw R through the read metric: a covector `x` reads as `x @ M^T`. */
    rRead(point, layer, readoutGram) {
        return this._matrix("r_read", point, layer, readoutGram);
    }
    /** Conditioned S-lens: a covector `x` reads as `u = x @ M`. */
    sRead(point, layer) {
        return this._matrix("s_read", point, layer);
    }
    /** Raw S through the polar whitener: a vector `x` reads as `u = x @ M`. */
    sWrite(point, layer, embedGram) {
        return this._matrix("s_write", point, layer, embedGram);
    }
    _matrix(kind, point, layer, gram) {
        return this._inner.matrix(kind, point, checkLayer(layer), gram);
    }
    /**
     * Upload one of the four matrices for `lensReadLayers` (R) or `sLensFootprint` (S, which is
     * uploaded transposed to `[d_embed, d_resid]`). `gram` is the Gram the `*Read`/`sWrite`
     * matrix needs.
     */
    lensMatrix(model, kind, point, layer, gram) {
        if (model.info.hidden_size !== this.dModel) {
            throw new Error(`lens bundle has dModel ${this.dModel}, the model ${model.info.hidden_size}`);
        }
        return model.createLensMatrix(this._inner.lens_matrix_data(kind, point, checkLayer(layer), gram));
    }
    free() {
        this._inner.free();
    }
}
// wasm-bindgen would wrap -1 or 1.5 to some other layer.
function checkLayer(layer) {
    if (!Number.isInteger(layer) || layer < 0) {
        throw new Error(`lens layer must be a non-negative integer, got ${layer}`);
    }
    return layer;
}
