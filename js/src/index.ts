/**
 * `@stdlogits/loupe` — WebGPU interpretability engine for browser & native.
 */

import initWasm, {
  WasmGpuContext,
  WasmModel,
  WasmSession,
  WasmWeightBuilder,
} from "./wasm/loupe_wasm.js";
import {
  HttpRangeWeightSource,
  InMemoryWeightSource,
  LoadProgress,
  WeightSource,
  streamWeightsToBuilder,
} from "./weights.js";
import { Tokenizer } from "./tokenizer.js";

export {
  HttpRangeWeightSource,
  InMemoryWeightSource,
  Tokenizer,
  streamWeightsToBuilder,
};
export type { LoadProgress, WeightSource };

export type WeightDtype = "f16" | "f32";

export type PositionSpec =
  | "all"
  | "last"
  | { range: [number, number] }
  | { indices: number[] }
  | { absolute: number[] }
  | { fromAbs: number };

export type PhaseFilter =
  | "any"
  | "prefill"
  | "decode"
  | { stepRange: [number, number] };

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

let wasmInitialized = false;
let defaultContext: LoupeContext | null = null;

/** Initialize the wasm module and request a WebGPU adapter & device. */
export async function initLoupe(wasmModuleOrUrl?: URL | string | BufferSource): Promise<LoupeContext> {
  if (!wasmInitialized) {
    await initWasm(wasmModuleOrUrl ? { module_or_path: wasmModuleOrUrl } : undefined);
    wasmInitialized = true;
  }
  const inner = await WasmGpuContext.init();
  const ctx = new LoupeContext(inner);
  if (!defaultContext) defaultContext = ctx;
  return ctx;
}

export class LoupeContext {
  /** @internal */
  readonly _inner: WasmGpuContext;

  constructor(inner: WasmGpuContext) {
    this._inner = inner;
  }

  get adapterName(): string {
    return this._inner.adapter_name();
  }

  get maxStorageBufferBindingSize(): number {
    return this._inner.max_storage_buffer_binding_size();
  }

  get maxBufferSize(): number {
    return this._inner.max_buffer_size();
  }
}

function encodePos(pos: PositionSpec = "all"): Record<string, unknown> {
  if (pos === "all") return { kind: "all" };
  if (pos === "last") return { kind: "last" };
  if ("range" in pos) return { kind: "range", start: pos.range[0], end: pos.range[1] };
  if ("indices" in pos) return { kind: "indices", indices: pos.indices };
  if ("absolute" in pos) return { kind: "absolute", indices: pos.absolute };
  return { kind: "from_abs", start: pos.fromAbs };
}

function encodePhase(phase: PhaseFilter = "any"): Record<string, unknown> {
  if (phase === "any") return { kind: "any" };
  if (phase === "prefill") return { kind: "prefill" };
  if (phase === "decode") return { kind: "decode" };
  return { kind: "step_range", start: phase.stepRange[0], end: phase.stepRange[1] };
}

function toF32(v: Float32Array | number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

/**
 * Runtime hook program defining site reads and in-place GPU write interventions.
 * Installing or swapping a `HookProgram` between forward passes or decode steps never rebuilds the model.
 */
export class HookProgram {
  private readonly entries: Array<Record<string, unknown>> = [];
  private readonly buffers: Float32Array[] = [];

  private pushBuf(arr: Float32Array | number[]): number {
    const idx = this.buffers.length;
    this.buffers.push(toF32(arr));
    return idx;
  }

  read(
    site: string,
    opts: { tag?: string; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "read",
      site,
      tag: opts.tag ?? null,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  readUnits(
    site: string,
    indices: number[],
    opts: { tag?: string; unitWidth?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "read_units",
      site,
      tag: opts.tag ?? null,
      indices,
      unit_width: opts.unitWidth ?? 1,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  cache(
    site: string,
    slot: string,
    opts: { positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "cache",
      site,
      slot,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  add(
    site: string,
    vector: Float32Array | number[],
    opts: { scale?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "add",
      site,
      buf_idx: this.pushBuf(vector),
      scale: opts.scale ?? 1.0,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  projectOut(
    site: string,
    readRows: Float32Array | number[],
    writeRows: Float32Array | number[],
    rank: number,
    dim: number,
    opts: { scale?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "project_out",
      site,
      read_buf_idx: this.pushBuf(readRows),
      write_buf_idx: this.pushBuf(writeRows),
      rank,
      dim,
      scale: opts.scale ?? 1.0,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  setUnits(
    site: string,
    indices: number[],
    values: number | Float32Array | number[],
    opts: { unitWidth?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    const valArr = typeof values === "number" ? [values] : values;
    this.entries.push({
      op: "set_units",
      site,
      indices,
      val_buf_idx: this.pushBuf(valArr),
      unit_width: opts.unitWidth ?? 1,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  meanAblateUnits(
    site: string,
    indices: number[],
    opts: { unitWidth?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    this.entries.push({
      op: "mean_ablate_units",
      site,
      indices,
      unit_width: opts.unitWidth ?? 1,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  patch(
    site: string,
    source: { cacheSlot: string } | { values: Float32Array | number[]; shape?: number[] },
    opts: { alpha?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    if ("cacheSlot" in source) {
      this.entries.push({
        op: "patch",
        site,
        buf_idx: null,
        shape: null,
        cache_slot: source.cacheSlot,
        alpha: opts.alpha ?? 1.0,
        positions: encodePos(opts.positions),
        phase: encodePhase(opts.phase),
      });
    } else {
      this.entries.push({
        op: "patch",
        site,
        buf_idx: this.pushBuf(source.values),
        shape: source.shape ?? null,
        cache_slot: null,
        alpha: opts.alpha ?? 1.0,
        positions: encodePos(opts.positions),
        phase: encodePhase(opts.phase),
      });
    }
    return this;
  }

  customWgsl(
    site: string,
    source: string,
    opts: {
      entryPoint?: string;
      params?: Float32Array | number[];
      stateSlot?: string;
      workgroups?: [number, number, number];
      positions?: PositionSpec;
      phase?: PhaseFilter;
    } = {},
  ): this {
    this.entries.push({
      op: "custom_wgsl",
      site,
      source,
      entry_point: opts.entryPoint ?? "main",
      params_buf_idx: opts.params ? this.pushBuf(opts.params) : null,
      state_slot: opts.stateSlot ?? null,
      workgroups: opts.workgroups ?? null,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    });
    return this;
  }

  /** @internal */
  _serialize(): { json: string; buffers: Float32Array[] } {
    return {
      json: JSON.stringify(this.entries),
      buffers: this.buffers,
    };
  }
}

export class LoupeSession {
  /** @internal */
  readonly _inner: WasmSession;

  constructor(inner: WasmSession) {
    this._inner = inner;
  }

  get pos(): number {
    return this._inner.pos();
  }

  get step(): number {
    return this._inner.step();
  }

  reset(): void {
    this._inner.reset();
  }

  setState(slot: string, data: Float32Array | number[]): void {
    this._inner.set_state(slot, toF32(data));
  }

  async getState(slot: string): Promise<Float32Array> {
    return this._inner.get_state(slot);
  }

  free(): void {
    this._inner.free();
  }
}

export class LoupeModel {
  private readonly inner: WasmModel;
  readonly info: ModelInfo;

  private constructor(inner: WasmModel) {
    this.inner = inner;
    this.info = inner.info() as ModelInfo;
  }

  /**
   * Load a model by streaming tensors from any `WeightSource` (HTTP range, OPFS, or in-memory)
   * directly into WebGPU buffers. Defaults to packed f16 weight storage (`"f16"`).
   */
  static async load(
    source: WeightSource,
    options: LoadModelOptions = {},
  ): Promise<LoupeModel> {
    const ctx = options.context ?? defaultContext ?? (await initLoupe());
    const weightDtype = options.weightDtype ?? "f16";
    const configJson = await source.readText("config.json");
    const builder = new WasmWeightBuilder(ctx._inner, configJson, weightDtype);
    try {
      await streamWeightsToBuilder(
        source,
        (name, dtype, shape, raw) => {
          builder.add_tensor_bytes(name, dtype, shape, raw);
        },
        options.onProgress,
      );
      const model = builder.build();
      return new LoupeModel(model);
    } finally {
      builder.free();
    }
  }

  /** Convenience loader for a Hugging Face repository ID over CORS HTTP range requests. */
  static async loadFromHuggingFace(
    repoId: string,
    options: LoadModelOptions & { revision?: string; headers?: Record<string, string> } = {},
  ): Promise<LoupeModel> {
    const src = HttpRangeWeightSource.fromHuggingFace(
      repoId,
      options.revision ?? "main",
      options.headers,
    );
    return LoupeModel.load(src, options);
  }

  siteNames(): string[] {
    return this.inner.site_names() as string[];
  }

  sites(): SiteDescriptor[] {
    return this.inner.sites() as SiteDescriptor[];
  }

  newSession(maxSeq: number): LoupeSession {
    return new LoupeSession(this.inner.new_session(maxSeq));
  }

  async forward(
    tokens: number[] | Uint32Array,
    options: ForwardOptions = {},
  ): Promise<ForwardOutput> {
    const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
    const batchSize = options.batchSize ?? 1;
    const ser = options.hooks ? options.hooks._serialize() : null;
    if (options.session) {
      return (await this.inner.forward_with_session(
        tokArr,
        batchSize,
        options.session._inner,
        ser?.json,
        ser?.buffers,
      )) as ForwardOutput;
    }
    return (await this.inner.forward(
      tokArr,
      batchSize,
      ser?.json,
      ser?.buffers,
    )) as ForwardOutput;
  }

  async generateGreedy(
    prompt: number[] | Uint32Array,
    maxNewTokens: number,
    hooks?: HookProgram,
  ): Promise<Uint32Array> {
    const tokArr = prompt instanceof Uint32Array ? prompt : Uint32Array.from(prompt);
    const ser = hooks ? hooks._serialize() : null;
    return this.inner.generate_greedy(tokArr, maxNewTokens, ser?.json, ser?.buffers);
  }

  free(): void {
    this.inner.free();
  }
}
