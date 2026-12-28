/**
 * `stdlogits.lens.v1` lens bundles, read through rslens' Canonical Readout Law.
 */

import initWasm, { WasmLensBundle, WasmVocabGram } from "./wasm/melatonin_wasm.js";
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

const GRAM_ROWS = 1024;

/**
 * A parsed lens bundle. Matrices are `[dModel, dModel]` row-major, computed synchronously on
 * the CPU; run large ones in a Worker.
 */
export class LensBundle {
  private constructor(private readonly _inner: WasmLensBundle) {}

  /** Copy a bundle's bytes into wasm memory and validate it. */
  static async load(
    bytes: Uint8Array | ArrayBuffer,
    wasmModuleOrUrl?: URL | string | BufferSource,
  ): Promise<LensBundle> {
    await initWasm(wasmModuleOrUrl ? { module_or_path: wasmModuleOrUrl } : undefined);
    return new LensBundle(new WasmLensBundle(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)));
  }

  get dModel(): number {
    return this._inner.d_model();
  }

  get nLayers(): number {
    return this._inner.n_layers();
  }

  get meta(): LensBundleMeta {
    return JSON.parse(this._inner.meta_json()) as LensBundleMeta;
  }

  /** Gram of a `[V, dModel]` unembedding under the bundle's final norm, over `kept` ids or all. */
  readoutGram(unembed: Float32Array, kept?: ArrayLike<number>): Float64Array {
    return this._gram(this._inner.readout_gram_builder(), unembed, kept);
  }

  /** Gram of a `[V, dModel]` embedding, over `kept` ids or all. */
  embedGram(embed: Float32Array, kept?: ArrayLike<number>): Float64Array {
    return this._gram(this._inner.embed_gram_builder(), embed, kept);
  }

  private _gram(builder: WasmVocabGram, matrix: Float32Array, kept?: ArrayLike<number>): Float64Array {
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
          const id = kept![i];
          if (!Number.isInteger(id) || id < 0 || id >= rows) {
            throw new Error(`kept token id ${id} out of range`);
          }
          block.set(matrix.subarray(id * d, (id + 1) * d), (i - start) * d);
        }
        builder.push(block.subarray(0, (end - start) * d));
      }
      return builder.finish();
    } finally {
      builder.free();
    }
  }

  /** Conditioned R-lens: a vector `x` reads as `x @ M^T`. */
  rWrite(point: LensPoint, layer: number): Float32Array {
    return this._matrix("r_write", point, layer);
  }

  /** Raw R through the read metric: a covector `x` reads as `x @ M^T`. */
  rRead(point: LensPoint, layer: number, readoutGram: Float64Array): Float32Array {
    return this._matrix("r_read", point, layer, readoutGram);
  }

  /** Conditioned S-lens: a covector `x` reads as `u = x @ M`. */
  sRead(point: LensPoint, layer: number): Float32Array {
    return this._matrix("s_read", point, layer);
  }

  /** Raw S through the polar whitener: a vector `x` reads as `u = x @ M`. */
  sWrite(point: LensPoint, layer: number, embedGram: Float64Array): Float32Array {
    return this._matrix("s_write", point, layer, embedGram);
  }

  private _matrix(kind: LensKind, point: LensPoint, layer: number, gram?: Float64Array): Float32Array {
    return this._inner.matrix(kind, point, checkLayer(layer), gram);
  }

  /**
   * Upload one of the four matrices for `lensReadLayers` (R) or `sLensFootprint` (S, which is
   * uploaded transposed to `[d_embed, d_resid]`). `gram` is the Gram the `*Read`/`sWrite`
   * matrix needs.
   */
  lensMatrix(
    model: MelatoninModel,
    kind: LensKind,
    point: LensPoint,
    layer: number,
    gram?: Float64Array,
  ): MelatoninLensMatrix {
    if (model.info.hidden_size !== this.dModel) {
      throw new Error(`lens bundle has dModel ${this.dModel}, the model ${model.info.hidden_size}`);
    }
    return model.createLensMatrix(this._inner.lens_matrix_data(kind, point, checkLayer(layer), gram));
  }

  free(): void {
    this._inner.free();
  }
}

// wasm-bindgen would wrap -1 or 1.5 to some other layer.
function checkLayer(layer: number): number {
  if (!Number.isInteger(layer) || layer < 0) {
    throw new Error(`lens layer must be a non-negative integer, got ${layer}`);
  }
  return layer;
}
