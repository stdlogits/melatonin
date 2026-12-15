/**
 * `@stdlogits/melatonin` — WebGPU interpretability engine for browser & native.
 */

import initWasm, {
  WasmGpuContext,
  WasmLensMatrix,
  WasmModel,
  WasmPreparedHookProgram,
  WasmSae,
  WasmSession,
  WasmWeightBuilder,
} from "./wasm/melatonin_wasm.js";
import {
  HttpRangeWeightSource,
  InMemoryWeightSource,
  LoadProgress,
  WeightSource,
  streamMlcWeightsToBuilder,
  streamWeightsToBuilder,
} from "./weights.js";
import { Tokenizer } from "./tokenizer.js";

export {
  HttpRangeWeightSource,
  InMemoryWeightSource,
  Tokenizer,
  streamMlcWeightsToBuilder,
  streamWeightsToBuilder,
};
export type { LoadProgress, WeightSource };

export type WeightDtype = "f16" | "f32" | "q4f32";

/** Current supported `HookProgram` wire format version (matches `melatonin_core::HOOK_PROGRAM_WIRE_VERSION`). */
export const HOOK_PROGRAM_WIRE_VERSION = 1;

/** Bitmask flag in `HookContext::flags` indicating a cold sequence start (`pos_offset == 0 && phase == prefill`). */
export const HOOK_FLAG_COLD = 1;

export type CustomWorkgroups = "auto" | "per_row" | [number, number, number];

export interface HookProgramWirePayload {
  json: string;
  buffers: Float32Array[];
}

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
  /** GPU weight storage precision (`"f16"` default for browsers; `"f32"` for exact parity). */
  weightDtype?: WeightDtype;
  /** Optional shared `MelatoninContext` from `initMelatonin()`. */
  context?: MelatoninContext;
  /** Optional progress callback during streaming weight upload. */
  onProgress?: (progress: LoadProgress) => void;
}

export type LogitsMode = "all" | "last" | "none" | { positions: number[] };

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

export interface FootprintReadResult {
  nRows: number;
  topK: number;
  topIds: Uint32Array;
  topScores: Float32Array;
  probeScores: Float32Array;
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
  dModel: number;
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  o: Float32Array;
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

let wasmInitialized = false;
let defaultContext: MelatoninContext | null = null;

/** Initialize the wasm module and request a WebGPU adapter & device. */
export async function initMelatonin(wasmModuleOrUrl?: URL | string | BufferSource): Promise<MelatoninContext> {
  if (!wasmInitialized) {
    await initWasm(wasmModuleOrUrl ? { module_or_path: wasmModuleOrUrl } : undefined);
    wasmInitialized = true;
  }
  const inner = await WasmGpuContext.init();
  const ctx = new MelatoninContext(inner);
  if (!defaultContext) defaultContext = ctx;
  return ctx;
}

export class MelatoninContext {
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

  /**
   * Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seqLen, dim]`
   * float32 buffer without loading a model, using the exact same `@group(0)` hook ABI.
   */
  async runCustomWgsl(
    source: string,
    data: Float32Array | number[],
    options: CustomWgslOptions,
  ): Promise<CustomWgslResult> {
    const dataArr = toF32(data);
    const shapeArr = Uint32Array.from(options.shape);
    const paramsArr = options.params ? toF32(options.params) : undefined;
    let uniformsArr: Uint32Array | undefined;
    if (options.uniforms && options.uniforms.length > 0) {
      if (options.uniforms.length > 8) {
        throw new Error(
          `runCustomWgsl uniforms accepts at most 8 u32 values, got ${options.uniforms.length}`,
        );
      }
      uniformsArr =
        options.uniforms instanceof Uint32Array
          ? options.uniforms
          : Uint32Array.from(options.uniforms);
    }
    const stateArr = options.state ? toF32(options.state) : undefined;
    const posJson =
      options.positions !== undefined ? JSON.stringify(encodePos(options.positions)) : undefined;
    const wgJson =
      options.workgroups !== undefined
        ? JSON.stringify(encodeWorkgroups(options.workgroups))
        : undefined;
    return (await this._inner.run_custom_wgsl(
      source,
      dataArr,
      shapeArr,
      options.entryPoint,
      paramsArr,
      uniformsArr,
      stateArr,
      posJson,
      wgJson,
      options.posOffset,
      options.phase,
      options.step,
      options.cold,
    )) as CustomWgslResult;
  }
}

/**
 * Convenience wrapper for `ctx.runCustomWgsl(...)` using the default (or provided) `MelatoninContext`.
 */
export async function runCustomWgsl(
  source: string,
  data: Float32Array | number[],
  options: CustomWgslOptions & { context?: MelatoninContext },
): Promise<CustomWgslResult> {
  const ctx = options.context ?? defaultContext ?? (await initMelatonin());
  return ctx.runCustomWgsl(source, data, options);
}

function encodeLogitsMode(mode?: LogitsMode): string | undefined {
  if (mode === undefined || mode === "all") return undefined;
  if (mode === "last" || mode === "none") return mode;
  return JSON.stringify({ positions: mode.positions });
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

function encodeWorkgroups(wg?: CustomWorkgroups): Record<string, unknown> {
  if (!wg || wg === "auto") return { kind: "auto" };
  if (wg === "per_row") return { kind: "per_row" };
  return { kind: "explicit", dims: wg };
}

function toF32(v: Float32Array | number[]): Float32Array {
  return v instanceof Float32Array ? v : Float32Array.from(v);
}

function toF32List(buffers?: ArrayLike<Float32Array | number[]>): Float32Array[] {
  if (!buffers) return [];
  const out: Float32Array[] = [];
  for (let i = 0; i < buffers.length; i++) {
    out.push(toF32(buffers[i]));
  }
  return out;
}

/**
 * Runtime hook program defining site reads and in-place GPU write interventions.
 * Installing or swapping a `HookProgram` between forward passes or decode steps never rebuilds the model.
 */
export class HookProgram {
  private readonly entries: Array<Record<string, unknown>> = [];
  private readonly buffers: Float32Array[] = [];
  private readonly _stateSlots: Record<string, number> = {};

  private pushBuf(arr: Float32Array | number[]): number {
    const idx = this.buffers.length;
    this.buffers.push(toF32(arr));
    return idx;
  }

  /** Declare a persistent `StateBank` slot of `length` f32 elements that survives `session.reset()` (zeroed in place). */
  declareState(slot: string, length: number): this {
    if (!Number.isInteger(length) || length < 1) {
      throw new Error(`declared state slot '${slot}' length must be an integer >= 1`);
    }
    this._stateSlots[slot] = length;
    return this;
  }

  get stateSlots(): Record<string, number> {
    return { ...this._stateSlots };
  }

  read(
    site: string,
    opts: { tag?: string; positions?: PositionSpec; phase?: PhaseFilter; beforeWrites?: boolean } = {},
  ): this {
    const entry: Record<string, unknown> = {
      op: "read",
      site,
      tag: opts.tag ?? null,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    };
    if (opts.beforeWrites) entry.before_writes = true;
    this.entries.push(entry);
    return this;
  }

  readUnits(
    site: string,
    indices: number[],
    opts: {
      tag?: string;
      unitWidth?: number;
      positions?: PositionSpec;
      phase?: PhaseFilter;
      beforeWrites?: boolean;
    } = {},
  ): this {
    const entry: Record<string, unknown> = {
      op: "read_units",
      site,
      tag: opts.tag ?? null,
      indices,
      unit_width: opts.unitWidth ?? 1,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    };
    if (opts.beforeWrites) entry.before_writes = true;
    this.entries.push(entry);
    return this;
  }

  cache(
    site: string,
    slot: string,
    opts: { positions?: PositionSpec; phase?: PhaseFilter; beforeWrites?: boolean } = {},
  ): this {
    const entry: Record<string, unknown> = {
      op: "cache",
      site,
      slot,
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    };
    if (opts.beforeWrites) entry.before_writes = true;
    this.entries.push(entry);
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

  scaleShiftUnits(
    site: string,
    indices: number[],
    scale: number | Float32Array | number[],
    shift: number | Float32Array | number[],
    opts: { unitWidth?: number; positions?: PositionSpec; phase?: PhaseFilter } = {},
  ): this {
    const scaleArr = typeof scale === "number" ? [scale] : scale;
    const shiftArr = typeof shift === "number" ? [shift] : shift;
    this.entries.push({
      op: "scale_shift_units",
      site,
      indices,
      scale_buf_idx: this.pushBuf(scaleArr),
      shift_buf_idx: this.pushBuf(shiftArr),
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
      uniforms?: Uint32Array | number[];
      stateSlot?: string;
      workgroups?: CustomWorkgroups;
      positions?: PositionSpec;
      phase?: PhaseFilter;
    } = {},
  ): this {
    const entry: Record<string, unknown> = {
      op: "custom_wgsl",
      site,
      source,
      entry_point: opts.entryPoint ?? "main",
      params_buf_idx: opts.params ? this.pushBuf(opts.params) : null,
      state_slot: opts.stateSlot ?? null,
      workgroups: encodeWorkgroups(opts.workgroups),
      positions: encodePos(opts.positions),
      phase: encodePhase(opts.phase),
    };
    if (opts.uniforms && opts.uniforms.length > 0) {
      if (opts.uniforms.length > 8) {
        throw new Error(`customWgsl uniforms accepts at most 8 u32 values, got ${opts.uniforms.length}`);
      }
      entry.uniforms = Array.from(opts.uniforms);
    }
    this.entries.push(entry);
    return this;
  }

  get numActions(): number {
    return this.entries.length;
  }

  /** Serialize into the versioned hook-program wire format (`format: 1`) plus `Float32Array` payload buffers. */
  toWire(): HookProgramWirePayload {
    const envelope: Record<string, unknown> = {
      format: HOOK_PROGRAM_WIRE_VERSION,
    };
    if (Object.keys(this._stateSlots).length > 0) {
      envelope.state_slots = this._stateSlots;
    }
    envelope.actions = this.entries;
    return {
      json: JSON.stringify(envelope),
      buffers: this.buffers.slice(),
    };
  }

  /** Construct a `HookProgram` from a versioned wire JSON string and parallel `Float32Array` payload buffers. */
  static fromWire(
    json: string,
    buffers?: ArrayLike<Float32Array | number[]>,
  ): HookProgram {
    const parsed = JSON.parse(json) as {
      format?: unknown;
      state_slots?: unknown;
      actions?: unknown;
    };
    if (parsed.format !== HOOK_PROGRAM_WIRE_VERSION) {
      throw new Error(
        `unsupported hook program wire format version ${String(parsed.format)} (supported: ${HOOK_PROGRAM_WIRE_VERSION})`,
      );
    }
    if (!Array.isArray(parsed.actions)) {
      throw new Error("invalid hook program wire JSON: 'actions' must be an array");
    }
    const prog = new HookProgram();
    if (parsed.state_slots !== undefined) {
      if (typeof parsed.state_slots !== "object" || parsed.state_slots === null || Array.isArray(parsed.state_slots)) {
        throw new Error("invalid hook program wire JSON: 'state_slots' must be an object");
      }
      for (const [slot, len] of Object.entries(parsed.state_slots as Record<string, unknown>)) {
        if (typeof len !== "number" || !Number.isInteger(len) || len < 1) {
          throw new Error(`invalid hook program wire JSON: state_slots['${slot}'] must be an integer >= 1`);
        }
        prog._stateSlots[slot] = len;
      }
    }
    for (const action of parsed.actions) {
      prog.entries.push(action as Record<string, unknown>);
    }
    for (const buf of toF32List(buffers)) {
      prog.buffers.push(buf);
    }
    return prog;
  }

  /** @internal */
  _serialize(): HookProgramWirePayload {
    return this.toWire();
  }
}

export class PreparedHookProgram {
  /** @internal */
  readonly _inner: WasmPreparedHookProgram;

  constructor(inner: WasmPreparedHookProgram) {
    this._inner = inner;
  }

  get numPreloadedBuffers(): number {
    return this._inner.num_preloaded_buffers();
  }

  get numActions(): number {
    return this._inner.num_actions();
  }

  get active(): boolean[] {
    const raw = this._inner.active();
    const out: boolean[] = new Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
      out[i] = raw[i] !== 0;
    }
    return out;
  }

  setActive(mask: ArrayLike<boolean | number>): void {
    const bytes = new Uint8Array(mask.length);
    for (let i = 0; i < mask.length; i++) {
      bytes[i] = mask[i] ? 1 : 0;
    }
    this._inner.set_active(bytes);
  }

  setActionActive(actionId: number, active: boolean): void {
    this._inner.set_action_active(actionId, active);
  }

  setAllActive(active: boolean): void {
    this._inner.set_all_active(active);
  }

  get stateSlots(): Record<string, number> {
    return this._inner.state_slots() as Record<string, number>;
  }

  free(): void {
    this._inner.free();
  }
}

export class MelatoninLensMatrix {
  /** @internal */
  readonly _inner: WasmLensMatrix;

  constructor(inner: WasmLensMatrix) {
    this._inner = inner;
  }

  get dModel(): number {
    return this._inner.d_model();
  }

  get numLayers(): number {
    return this._inner.num_layers();
  }

  get byteSize(): number {
    return this._inner.byte_size();
  }

  free(): void {
    this._inner.free();
  }
}

export class MelatoninSae {
  /** @internal */
  readonly _inner: WasmSae;
  private readonly model: WasmModel;

  constructor(model: WasmModel, inner: WasmSae) {
    this.model = model;
    this._inner = inner;
  }

  get dModel(): number {
    return this._inner.d_model();
  }

  get nFeatures(): number {
    return this._inner.n_features();
  }

  async encode(x: Float32Array | number[], nRows?: number): Promise<Float32Array> {
    const arr = toF32(x);
    const rows = nRows ?? Math.floor(arr.length / this.dModel);
    return this.model.sae_encode(this._inner, arr, rows);
  }

  async encodeTopK(
    x: Float32Array | number[],
    topK: number,
    nRows?: number,
  ): Promise<SaeTopKResult> {
    const arr = toF32(x);
    const rows = nRows ?? Math.floor(arr.length / this.dModel);
    return (await this.model.sae_encode_topk(this._inner, arr, rows, topK)) as SaeTopKResult;
  }

  async decode(acts: Float32Array | number[], nRows?: number): Promise<Float32Array> {
    const arr = toF32(acts);
    const rows = nRows ?? Math.floor(arr.length / this.nFeatures);
    return this.model.sae_decode(this._inner, arr, rows);
  }

  free(): void {
    this._inner.free();
  }
}

export class MelatoninSession {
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

  truncate(length: number): void {
    this._inner.truncate(length);
  }

  clearState(): void {
    this._inner.clear_state();
  }

  declareState(slot: string, length: number): void {
    this._inner.declare_state(slot, length);
  }

  createStateZeros(slot: string, length: number): void {
    this._inner.create_state_zeros(slot, length);
  }

  setState(slot: string, data: Float32Array | number[]): void {
    this._inner.set_state(slot, toF32(data));
  }

  writeState(slot: string, data: Float32Array | number[]): void {
    this._inner.write_state(slot, toF32(data));
  }

  zeroState(slot: string): void {
    this._inner.zero_state(slot);
  }

  zeroAllState(): void {
    this._inner.zero_all_state();
  }

  hasState(slot: string): boolean {
    return this._inner.has_state(slot);
  }

  async getState(slot: string): Promise<Float32Array> {
    return this._inner.get_state(slot);
  }

  free(): void {
    this._inner.free();
  }
}

export class MelatoninModel {
  private readonly inner: WasmModel;
  readonly info: ModelInfo;

  private constructor(inner: WasmModel) {
    this.inner = inner;
    this.info = inner.info() as ModelInfo;
  }

  /**
   * Load a model by streaming tensors from any `WeightSource` (HTTP range, OPFS, or in-memory)
   * directly into WebGPU buffers.
   *
   * Automatically detects published MLC `q4f32_1` repositories (`tensor-cache.json` +
   * `mlc-chat-config.json` + `params_shard_*.bin`) vs Hugging Face safetensors checkpoints
   * (`config.json` + `*.safetensors`). Safetensors checkpoints default to packed f16 (`"f16"`).
   */
  static async load(
    source: WeightSource,
    options: LoadModelOptions = {},
  ): Promise<MelatoninModel> {
    const ctx = options.context ?? defaultContext ?? (await initMelatonin());

    let isMlc = false;
    let preloadedCacheJson: string | undefined;
    if (source.hasFile) {
      isMlc = await source.hasFile("tensor-cache.json");
    } else {
      try {
        preloadedCacheJson = await source.readText("tensor-cache.json");
        isMlc = true;
      } catch {
        isMlc = false;
      }
    }

    if (isMlc) {
      const mlcChatConfigJson = await source.readText("mlc-chat-config.json");
      const builder = WasmWeightBuilder.from_mlc(ctx._inner, mlcChatConfigJson);
      try {
        await streamMlcWeightsToBuilder(
          source,
          (name, dtype, format, shape, raw) => {
            builder.add_mlc_tensor_bytes(name, dtype, format, shape, raw);
          },
          (baseName, totalRows, cols, qWeightRaw, qScaleRaw, scaleDtype, scaleFormat) => {
            builder.add_mlc_q4_pair(
              baseName,
              totalRows,
              cols,
              qWeightRaw,
              qScaleRaw,
              scaleDtype,
              scaleFormat,
            );
          },
          options.onProgress,
          preloadedCacheJson,
        );
        const model = builder.build();
        return new MelatoninModel(model);
      } finally {
        builder.free();
      }
    }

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
      return new MelatoninModel(model);
    } finally {
      builder.free();
    }
  }

  /** Convenience loader for a Hugging Face repository ID over CORS HTTP range requests. */
  static async loadFromHuggingFace(
    repoId: string,
    options: LoadModelOptions & { revision?: string; headers?: Record<string, string> } = {},
  ): Promise<MelatoninModel> {
    const src = HttpRangeWeightSource.fromHuggingFace(
      repoId,
      options.revision ?? "main",
      options.headers,
    );
    return MelatoninModel.load(src, options);
  }

  siteNames(): string[] {
    return this.inner.site_names() as string[];
  }

  sites(): SiteDescriptor[] {
    return this.inner.sites() as SiteDescriptor[];
  }

  newSession(maxSeq: number): MelatoninSession {
    return new MelatoninSession(this.inner.new_session(maxSeq));
  }

  memoryStats(session?: MelatoninSession): MemoryStats {
    if (session) {
      return this.inner.memory_stats_with_session(session._inner) as MemoryStats;
    }
    return this.inner.memory_stats() as MemoryStats;
  }

  resetPoolPeak(): void {
    this.inner.reset_pool_peak();
  }

  prepareHooks(hooks: HookProgram): PreparedHookProgram {
    const ser = hooks._serialize();
    return new PreparedHookProgram(this.inner.prepare_hooks(ser.json, ser.buffers));
  }

  prepareHooksFromWire(
    json: string,
    buffers?: ArrayLike<Float32Array | number[]>,
  ): PreparedHookProgram {
    return new PreparedHookProgram(this.inner.prepare_hooks(json, toF32List(buffers)));
  }

  async forward(
    tokens: number[] | Uint32Array,
    options: ForwardOptions = {},
  ): Promise<ForwardOutput> {
    const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
    const batchSize = options.batchSize ?? 1;
    const logitsMode = encodeLogitsMode(options.logits);
    if (options.hooks instanceof PreparedHookProgram) {
      if (options.session) {
        return (await this.inner.forward_prepared_with_session(
          tokArr,
          batchSize,
          options.session._inner,
          options.hooks._inner,
          logitsMode,
        )) as ForwardOutput;
      }
      return (await this.inner.forward_prepared(
        tokArr,
        batchSize,
        options.hooks._inner,
        logitsMode,
      )) as ForwardOutput;
    }
    const ser = options.hooks ? options.hooks._serialize() : null;
    if (options.session) {
      return (await this.inner.forward_with_session(
        tokArr,
        batchSize,
        options.session._inner,
        ser?.json,
        ser?.buffers,
        logitsMode,
      )) as ForwardOutput;
    }
    return (await this.inner.forward(
      tokArr,
      batchSize,
      ser?.json,
      ser?.buffers,
      logitsMode,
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

  /**
   * Upload a `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix
   * once onto WebGPU for zero-upload reuse in `lensRead` and `sLensFootprint`.
   */
  createLensMatrix(data: Float32Array | number[]): MelatoninLensMatrix {
    return new MelatoninLensMatrix(this.inner.create_lens_matrix(toF32(data)));
  }

  async lensRead(
    vectors: Float32Array | number[],
    opts: {
      nRows?: number;
      lensMatrix?: MelatoninLensMatrix | Float32Array | number[];
      lensLayer?: number;
      topK?: number;
      probeTokenIds?: number[] | Uint32Array;
    } = {},
  ): Promise<LensReadResult> {
    const vecArr = toF32(vectors);
    const nRows = opts.nRows ?? Math.floor(vecArr.length / this.info.hidden_size);
    const probes = opts.probeTokenIds
      ? opts.probeTokenIds instanceof Uint32Array
        ? opts.probeTokenIds
        : Uint32Array.from(opts.probeTokenIds)
      : new Uint32Array(0);
    const topK = opts.topK ?? 10;
    if (opts.lensMatrix instanceof MelatoninLensMatrix) {
      return (await this.inner.lens_read_with_matrix(
        vecArr,
        nRows,
        opts.lensMatrix._inner,
        opts.lensLayer ?? 0,
        topK,
        probes,
      )) as LensReadResult;
    }
    const mat = opts.lensMatrix ? toF32(opts.lensMatrix) : undefined;
    return (await this.inner.lens_read(
      vecArr,
      nRows,
      mat,
      topK,
      probes,
    )) as LensReadResult;
  }

  async sLensFootprint(
    vectors: Float32Array | number[],
    meanE: Float32Array | number[],
    opts: {
      nRows?: number;
      kMatrix?: MelatoninLensMatrix | Float32Array | number[];
      kLayer?: number;
      neutralMean?: Float32Array | number[];
      covE?: Float32Array | number[];
      varU?: Float32Array | number[];
      maskIds?: number[] | Uint32Array;
      topK?: number;
      probeTokenIds?: number[] | Uint32Array;
    } = {},
  ): Promise<FootprintReadResult> {
    const vecArr = toF32(vectors);
    const nRows = opts.nRows ?? Math.floor(vecArr.length / this.info.hidden_size);
    const masks = opts.maskIds
      ? opts.maskIds instanceof Uint32Array
        ? opts.maskIds
        : Uint32Array.from(opts.maskIds)
      : new Uint32Array(0);
    const probes = opts.probeTokenIds
      ? opts.probeTokenIds instanceof Uint32Array
        ? opts.probeTokenIds
        : Uint32Array.from(opts.probeTokenIds)
      : new Uint32Array(0);
    const topK = opts.topK ?? 10;
    if (opts.kMatrix instanceof MelatoninLensMatrix) {
      return (await this.inner.s_lens_footprint_with_matrix(
        vecArr,
        nRows,
        toF32(meanE),
        opts.kMatrix._inner,
        opts.kLayer ?? 0,
        opts.neutralMean ? toF32(opts.neutralMean) : undefined,
        opts.covE ? toF32(opts.covE) : undefined,
        opts.varU ? toF32(opts.varU) : undefined,
        masks,
        topK,
        probes,
      )) as FootprintReadResult;
    }
    return (await this.inner.s_lens_footprint(
      vecArr,
      nRows,
      toF32(meanE),
      opts.kMatrix ? toF32(opts.kMatrix) : undefined,
      opts.neutralMean ? toF32(opts.neutralMean) : undefined,
      opts.covE ? toF32(opts.covE) : undefined,
      opts.varU ? toF32(opts.varU) : undefined,
      masks,
      topK,
      probes,
    )) as FootprintReadResult;
  }

  createSae(opts: {
    dModel: number;
    nFeatures: number;
    wEnc: Float32Array | number[];
    bEnc: Float32Array | number[];
    wDec: Float32Array | number[];
    bDec?: Float32Array | number[];
    threshold?: Float32Array | number[];
    maxAct?: Float32Array | number[];
    subtractBDec?: boolean;
  }): MelatoninSae {
    const inner = this.inner.create_sae(
      opts.dModel,
      opts.nFeatures,
      toF32(opts.wEnc),
      toF32(opts.bEnc),
      toF32(opts.wDec),
      opts.bDec ? toF32(opts.bDec) : undefined,
      opts.threshold ? toF32(opts.threshold) : undefined,
      opts.maxAct ? toF32(opts.maxAct) : undefined,
      opts.subtractBDec ?? false,
    );
    return new MelatoninSae(this.inner, inner);
  }

  async topUnits(
    acts: Float32Array | number[],
    scalePos: Float32Array | number[],
    opts: { nRows?: number; scaleNeg?: Float32Array | number[]; topK?: number } = {},
  ): Promise<TopUnitsResult> {
    const actsArr = toF32(acts);
    const spArr = toF32(scalePos);
    const nRows = opts.nRows ?? Math.floor(actsArr.length / spArr.length);
    return (await this.inner.top_units(
      actsArr,
      nRows,
      spArr,
      opts.scaleNeg ? toF32(opts.scaleNeg) : undefined,
      opts.topK ?? 16,
    )) as TopUnitsResult;
  }

  async attnRows(
    tokens: number[] | Uint32Array,
    layer: number,
    opts: { batchSize?: number; heads?: number[]; positions?: number[] } = {},
  ): Promise<TensorRead> {
    const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
    const heads = Uint32Array.from(opts.heads ?? []);
    const positions = Uint32Array.from(opts.positions ?? []);
    return (await this.inner.read_attn_rows(
      tokArr,
      opts.batchSize ?? 1,
      layer,
      heads,
      positions,
    )) as TensorRead;
  }

  async embedRows(tokenIds: number[] | Uint32Array): Promise<Float32Array> {
    const ids = tokenIds instanceof Uint32Array ? tokenIds : Uint32Array.from(tokenIds);
    return this.inner.embed_rows(ids);
  }

  async unembedRows(tokenIds: number[] | Uint32Array): Promise<Float32Array> {
    const ids = tokenIds instanceof Uint32Array ? tokenIds : Uint32Array.from(tokenIds);
    return this.inner.unembed_rows(ids);
  }

  async neuronWeights(layer: number, neuronIds: number[] | Uint32Array): Promise<NeuronWeights> {
    const ids = neuronIds instanceof Uint32Array ? neuronIds : Uint32Array.from(neuronIds);
    return (await this.inner.neuron_weights(layer, ids)) as NeuronWeights;
  }

  async headWeights(layer: number, headIds: number[] | Uint32Array): Promise<HeadWeights> {
    const ids = headIds instanceof Uint32Array ? headIds : Uint32Array.from(headIds);
    return (await this.inner.head_weights(layer, ids)) as HeadWeights;
  }

  async sampleNext(
    tokens: number[] | Uint32Array,
    opts: SampleOptions = {},
  ): Promise<SampleResult> {
    const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
    const temp = opts.temperature ?? 1.0;
    const topK = opts.topK ?? 64;
    const topP = opts.topP ?? 1.0;
    const seed = opts.seed ?? 0;
    const retTopK = opts.returnTopK ?? 8;

    if (opts.hooks instanceof PreparedHookProgram) {
      if (!opts.session) {
        throw new Error("sampleNext with PreparedHookProgram requires a MelatoninSession");
      }
      return (await this.inner.sample_next_prepared_with_session(
        tokArr,
        opts.session._inner,
        opts.hooks._inner,
        temp,
        topK,
        topP,
        seed,
        retTopK,
      )) as SampleResult;
    }
    const ser = opts.hooks ? opts.hooks._serialize() : null;
    if (opts.session) {
      return (await this.inner.sample_next_with_session(
        tokArr,
        opts.session._inner,
        temp,
        topK,
        topP,
        seed,
        retTopK,
        ser?.json,
        ser?.buffers,
      )) as SampleResult;
    }
    return (await this.inner.sample_next(
      tokArr,
      temp,
      topK,
      topP,
      seed,
      retTopK,
      ser?.json,
      ser?.buffers,
    )) as SampleResult;
  }

  free(): void {
    this.inner.free();
  }
}
