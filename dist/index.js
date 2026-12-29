/**
 * `@stdlogits/melatonin` — WebGPU interpretability engine for browser & native.
 */
import initWasm, { WasmCpuWeightBuilder, WasmGpuContext, WasmLensMatrixList, WasmWeightBuilder, } from "./wasm/melatonin_wasm.js";
import { HttpRangeWeightSource, InMemoryWeightSource, streamMlcWeightsToBuilder, streamWeightsToBuilder, } from "./weights.js";
import { Tokenizer } from "./tokenizer.js";
export * from "./lens_bundle.js";
export { HttpRangeWeightSource, InMemoryWeightSource, Tokenizer, streamMlcWeightsToBuilder, streamWeightsToBuilder, };
/** Current supported `HookProgram` wire format version (matches `melatonin_core::HOOK_PROGRAM_WIRE_VERSION`). */
export const HOOK_PROGRAM_WIRE_VERSION = 1;
/** Bitmask flag in `HookContext::flags` indicating a cold sequence start (`pos_offset == 0 && phase == prefill`). */
export const HOOK_FLAG_COLD = 1;
/**
 * Typed error raised when a WebGPU operation fails due to a lost device, out-of-memory
 * allocation, or GPU runtime failure.
 */
export class MelatoninGpuError extends Error {
    code;
    reason;
    constructor(code, message, opts) {
        super(message);
        this.name = "MelatoninGpuError";
        this.code = code;
        if (opts?.reason !== undefined) {
            this.reason = opts.reason;
        }
        if (opts?.cause !== undefined) {
            this.cause = opts.cause;
        }
    }
    static isDeviceLost(err) {
        return err instanceof MelatoninGpuError && err.code === "DEVICE_LOST";
    }
    static isOutOfMemory(err) {
        return err instanceof MelatoninGpuError && err.code === "OUT_OF_MEMORY";
    }
}
function classifyGpuError(err, ctx) {
    if (err instanceof MelatoninGpuError)
        return err;
    const obj = typeof err === "object" && err !== null ? err : null;
    const msg = err instanceof Error ? err.message : typeof err === "string" ? err : String(err);
    const code = obj && typeof obj.code === "string" ? obj.code : undefined;
    const reason = obj && typeof obj.reason === "string" ? obj.reason : undefined;
    if (code === "DEVICE_LOST") {
        return new MelatoninGpuError("DEVICE_LOST", msg, { reason, cause: err });
    }
    if (code === "OUT_OF_MEMORY") {
        ctx?._takeOomError();
        return new MelatoninGpuError("OUT_OF_MEMORY", msg, { cause: err });
    }
    if (ctx?.isDeviceLost) {
        const info = ctx.deviceLostInfo;
        return new MelatoninGpuError("DEVICE_LOST", info?.message ? `GPU device lost (${info.reason}): ${info.message}` : msg, { reason: info?.reason ?? reason, cause: err });
    }
    // Taken, not peeked: an out-of-memory error already reported must not relabel a later failure.
    const oom = ctx?._takeOomError();
    if (oom) {
        return new MelatoninGpuError("OUT_OF_MEMORY", `GPU out of memory: ${oom}`, { cause: err });
    }
    if (code === "GPU_ERROR") {
        const lower = msg.toLowerCase();
        if (lower.includes("device") && lower.includes("lost")) {
            return new MelatoninGpuError("DEVICE_LOST", msg, { reason: reason ?? "unknown", cause: err });
        }
        if (lower.includes("out of memory") || lower.includes("oom")) {
            return new MelatoninGpuError("OUT_OF_MEMORY", msg, { cause: err });
        }
        return new MelatoninGpuError("GPU_ERROR", msg, { cause: err });
    }
    return err;
}
async function wrapGpuCall(ctx, fn) {
    try {
        return await fn();
    }
    catch (err) {
        throw classifyGpuError(err, ctx);
    }
}
function formatAdapterInfo(rawName, info) {
    const vendor = (info?.vendor ?? "").trim();
    const architecture = (info?.architecture ?? "").trim();
    const device = (info?.device ?? "").trim();
    const description = (info?.description ?? "").trim();
    const wgpuName = rawName.trim();
    let name = description || wgpuName;
    if (!name) {
        const parts = [];
        for (const part of [vendor, architecture, device]) {
            if (part && !parts.includes(part)) {
                parts.push(part);
            }
        }
        name = parts.join(" ");
    }
    return { name, vendor, architecture, device, description };
}
async function probeBrowserAdapterInfo(wgpuName) {
    try {
        const nav = globalThis.navigator;
        const gpu = nav?.gpu;
        if (gpu && typeof gpu.requestAdapter === "function") {
            const adapter = (await gpu.requestAdapter({ powerPreference: "high-performance" }));
            if (adapter) {
                let info = adapter.info;
                if (!info && typeof adapter.requestAdapterInfo === "function") {
                    info = await adapter.requestAdapterInfo();
                }
                if (info) {
                    return formatAdapterInfo(wgpuName, info);
                }
            }
        }
    }
    catch {
        // Ignore probe errors; fall back to wgpu's adapter_name.
    }
    return formatAdapterInfo(wgpuName);
}
function encodeSparseFloatMap(map) {
    if (!map)
        return { ids: undefined, vals: undefined };
    if ("ids" in map && "values" in map) {
        const ids = map.ids instanceof Uint32Array ? map.ids : Uint32Array.from(map.ids);
        const vals = toF32(map.values);
        return { ids, vals };
    }
    if (map instanceof Map) {
        const ids = new Uint32Array(map.size);
        const vals = new Float32Array(map.size);
        let i = 0;
        for (const [k, v] of map.entries()) {
            ids[i] = k;
            vals[i] = v;
            i++;
        }
        return { ids, vals };
    }
    if (Array.isArray(map)) {
        const ids = new Uint32Array(map.length);
        const vals = new Float32Array(map.length);
        for (let i = 0; i < map.length; i++) {
            ids[i] = map[i][0];
            vals[i] = map[i][1];
        }
        return { ids, vals };
    }
    const entries = Object.entries(map);
    const ids = new Uint32Array(entries.length);
    const vals = new Float32Array(entries.length);
    for (let i = 0; i < entries.length; i++) {
        ids[i] = Number(entries[i][0]);
        vals[i] = entries[i][1];
    }
    return { ids, vals };
}
function encodeSparsePenalties(pen) {
    if (!pen || !pen.counts) {
        return {
            presence: pen?.presence ?? 0,
            frequency: pen?.frequency ?? 0,
            ids: undefined,
            counts: undefined,
        };
    }
    const presence = pen.presence ?? 0;
    const frequency = pen.frequency ?? 0;
    const map = pen.counts;
    if ("ids" in map && "counts" in map) {
        const ids = map.ids instanceof Uint32Array ? map.ids : Uint32Array.from(map.ids);
        const counts = map.counts instanceof Uint32Array ? map.counts : Uint32Array.from(map.counts);
        return { presence, frequency, ids, counts };
    }
    if (map instanceof Map) {
        const ids = new Uint32Array(map.size);
        const counts = new Uint32Array(map.size);
        let i = 0;
        for (const [k, v] of map.entries()) {
            ids[i] = k;
            counts[i] = v;
            i++;
        }
        return { presence, frequency, ids, counts };
    }
    if (Array.isArray(map)) {
        const ids = new Uint32Array(map.length);
        const counts = new Uint32Array(map.length);
        for (let i = 0; i < map.length; i++) {
            ids[i] = map[i][0];
            counts[i] = map[i][1];
        }
        return { presence, frequency, ids, counts };
    }
    const entries = Object.entries(map);
    const ids = new Uint32Array(entries.length);
    const counts = new Uint32Array(entries.length);
    for (let i = 0; i < entries.length; i++) {
        ids[i] = Number(entries[i][0]);
        counts[i] = entries[i][1];
    }
    return { presence, frequency, ids, counts };
}
let wasmInitialized = false;
let defaultContext = null;
let defaultCpuContext = null;
/**
 * Initialize the wasm module and request a WebGPU adapter & device (or fall back to the
 * pure-Rust WASM SIMD128 CPU engine when `backend: "cpu"` or when WebGPU is unavailable
 * under `backend: "auto"`).
 */
export async function initMelatonin(wasmModuleOrUrlOrOptions) {
    let wasmModuleOrUrl;
    let requestedBackend = "webgpu";
    if (wasmModuleOrUrlOrOptions !== undefined &&
        typeof wasmModuleOrUrlOrOptions === "object" &&
        !(wasmModuleOrUrlOrOptions instanceof URL) &&
        !(wasmModuleOrUrlOrOptions instanceof ArrayBuffer) &&
        !ArrayBuffer.isView(wasmModuleOrUrlOrOptions)) {
        wasmModuleOrUrl = wasmModuleOrUrlOrOptions.wasmModuleOrUrl;
        requestedBackend = wasmModuleOrUrlOrOptions.backend ?? "auto";
    }
    else {
        wasmModuleOrUrl = wasmModuleOrUrlOrOptions;
    }
    if (!wasmInitialized) {
        await initWasm(wasmModuleOrUrl ? { module_or_path: wasmModuleOrUrl } : undefined);
        wasmInitialized = true;
    }
    if (requestedBackend === "cpu") {
        const ctx = MelatoninContext._createCpu();
        defaultCpuContext = ctx;
        if (!defaultContext)
            defaultContext = ctx;
        return ctx;
    }
    let inner;
    try {
        inner = await WasmGpuContext.init();
    }
    catch (err) {
        if (requestedBackend === "auto") {
            const ctx = MelatoninContext._createCpu();
            defaultCpuContext = ctx;
            if (!defaultContext || defaultContext.isDeviceLost)
                defaultContext = ctx;
            return ctx;
        }
        throw classifyGpuError(err);
    }
    const adapterInfo = await probeBrowserAdapterInfo(inner.adapter_name());
    const ctx = new MelatoninContext(inner, adapterInfo);
    if (!defaultContext || defaultContext.isDeviceLost)
        defaultContext = ctx;
    return ctx;
}
export class MelatoninContext {
    /** @internal */
    _inner;
    backend;
    adapterInfo;
    /** Resolves once with `{ reason, message }` when the underlying WebGPU device is lost. */
    deviceLost;
    _lostInfo = null;
    _lostListeners = new Set();
    _oomListeners = new Set();
    _oomPumpActive = false;
    constructor(inner, adapterInfo) {
        this._inner = inner;
        this.backend = inner ? "webgpu" : "cpu";
        if (inner) {
            this.adapterInfo = adapterInfo ?? formatAdapterInfo(inner.adapter_name());
            this.deviceLost = inner.wait_device_lost().then((info) => {
                this._lostInfo = info;
                for (const cb of this._lostListeners) {
                    try {
                        cb(info);
                    }
                    catch {
                        // Ignore listener exceptions.
                    }
                }
                this._lostListeners.clear();
                return info;
            });
        }
        else {
            this.adapterInfo = adapterInfo ?? {
                name: "WASM SIMD128 CPU",
                vendor: "cpu",
                architecture: "wasm32-simd128",
                device: "cpu",
                description: "Pure-Rust WASM SIMD128 CPU fallback",
            };
            this.deviceLost = new Promise(() => { });
        }
    }
    /** @internal */
    static _createCpu() {
        return new MelatoninContext(null);
    }
    _requireGpu(op) {
        if (!this._inner) {
            throw new Error(`${op} requires a WebGPU context (current backend is 'cpu')`);
        }
        return this._inner;
    }
    get adapterName() {
        return this.adapterInfo.name;
    }
    get hasSubgroups() {
        return this._inner ? this._inner.has_subgroups() : false;
    }
    get hasShaderF16() {
        return this._inner ? this._inner.has_shader_f16() : false;
    }
    get runtimeSubgroupSize() {
        return this._inner ? this._inner.runtime_subgroup_size() : 0;
    }
    get maxStorageBufferBindingSize() {
        return this._inner ? this._inner.max_storage_buffer_binding_size() : 0;
    }
    get maxBufferSize() {
        return this._inner ? this._inner.max_buffer_size() : 0;
    }
    get isDeviceLost() {
        return this._lostInfo !== null || (this._inner ? this._inner.is_device_lost() : false);
    }
    get deviceLostInfo() {
        if (this._lostInfo)
            return this._lostInfo;
        if (!this._inner)
            return null;
        return this._inner.device_lost_info() ?? null;
    }
    /** The out-of-memory message no failed call has reported yet. */
    get lastOomError() {
        return this._inner ? (this._inner.last_oom_error() ?? null) : null;
    }
    /** @internal */
    _takeOomError() {
        return this._inner ? (this._inner.take_last_oom_error() ?? null) : null;
    }
    /** Register a callback invoked once when the device is lost (or immediately if already lost). Returns an unsubscribe function. */
    onDeviceLost(cb) {
        const existing = this.deviceLostInfo;
        if (existing) {
            queueMicrotask(() => cb(existing));
            return () => { };
        }
        this._lostListeners.add(cb);
        return () => {
            this._lostListeners.delete(cb);
        };
    }
    /** Register a callback invoked whenever WebGPU surfaces an uncaptured out-of-memory error. Returns an unsubscribe function. */
    onOutOfMemory(cb) {
        if (!this._inner)
            return () => { };
        this._oomListeners.add(cb);
        this._ensureOomPump();
        return () => {
            this._oomListeners.delete(cb);
        };
    }
    _ensureOomPump() {
        if (this._oomPumpActive || !this._inner)
            return;
        const inner = this._inner;
        this._oomPumpActive = true;
        const step = () => {
            if (this.isDeviceLost || this._oomListeners.size === 0) {
                this._oomPumpActive = false;
                return;
            }
            inner.wait_next_oom().then((msg) => {
                if (msg === undefined) {
                    this._oomPumpActive = false;
                    return;
                }
                const err = new MelatoninGpuError("OUT_OF_MEMORY", `GPU out of memory: ${msg}`);
                for (const cb of this._oomListeners) {
                    try {
                        cb(err);
                    }
                    catch {
                        // Ignore listener exceptions.
                    }
                }
                step();
            }, () => {
                this._oomPumpActive = false;
            });
        };
        step();
    }
    /** Explicitly destroy the underlying WebGPU device (triggers `deviceLost`). */
    destroy() {
        if (this._inner) {
            this._inner.destroy();
        }
    }
    /**
     * Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seqLen, dim]`
     * float32 buffer without loading a model, using the exact same `@group(0)` hook ABI.
     */
    async runCustomWgsl(source, data, options) {
        const inner = this._requireGpu("runCustomWgsl");
        const dataArr = toF32(data);
        const shapeArr = Uint32Array.from(options.shape);
        const paramsArr = options.params ? toF32(options.params) : undefined;
        let uniformsArr;
        if (options.uniforms && options.uniforms.length > 0) {
            if (options.uniforms.length > 8) {
                throw new Error(`runCustomWgsl uniforms accepts at most 8 u32 values, got ${options.uniforms.length}`);
            }
            uniformsArr =
                options.uniforms instanceof Uint32Array
                    ? options.uniforms
                    : Uint32Array.from(options.uniforms);
        }
        const stateArr = options.state ? toF32(options.state) : undefined;
        const posJson = options.positions !== undefined ? JSON.stringify(encodePos(options.positions)) : undefined;
        const wgJson = options.workgroups !== undefined
            ? JSON.stringify(encodeWorkgroups(options.workgroups))
            : undefined;
        return wrapGpuCall(this, async () => {
            return (await inner.run_custom_wgsl(source, dataArr, shapeArr, options.entryPoint, paramsArr, uniformsArr, stateArr, posJson, wgJson, options.posOffset, options.phase, options.step, options.cold));
        });
    }
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, optionally applying sparse
     * presence/frequency penalties followed by additive logit bias. Returns `{ ids, logits }` in
     * descending order with ties broken by lower token ID.
     */
    async topK(logitsRow, k, options = {}) {
        const inner = this._requireGpu("topK");
        const row = toF32(logitsRow);
        const bias = encodeSparseFloatMap(options.bias);
        const pen = encodeSparsePenalties(options.penalties);
        return wrapGpuCall(this, async () => {
            return (await inner.top_k_logits(row, k, bias.ids, bias.vals, pen.presence, pen.frequency, pen.ids, pen.counts));
        });
    }
}
/**
 * Convenience wrapper for `ctx.runCustomWgsl(...)` using the default (or provided) `MelatoninContext`.
 */
export async function runCustomWgsl(source, data, options) {
    const ctx = options.context ??
        (defaultContext && !defaultContext.isDeviceLost ? defaultContext : await initMelatonin());
    return ctx.runCustomWgsl(source, data, options);
}
/**
 * Convenience wrapper for `ctx.topK(...)` using the default (or provided) `MelatoninContext`.
 */
export async function topK(logitsRow, k, options = {}) {
    const ctx = options.context ??
        (defaultContext && !defaultContext.isDeviceLost ? defaultContext : await initMelatonin());
    return ctx.topK(logitsRow, k, options);
}
function encodeLogitsMode(mode) {
    if (mode === undefined || mode === "all")
        return undefined;
    if (mode === "last" || mode === "none")
        return mode;
    return JSON.stringify({ positions: mode.positions });
}
function encodePos(pos = "all") {
    if (pos === "all")
        return { kind: "all" };
    if (pos === "last")
        return { kind: "last" };
    if ("range" in pos)
        return { kind: "range", start: pos.range[0], end: pos.range[1] };
    if ("indices" in pos)
        return { kind: "indices", indices: pos.indices };
    if ("absolute" in pos)
        return { kind: "absolute", indices: pos.absolute };
    return { kind: "from_abs", start: pos.fromAbs };
}
function encodePhase(phase = "any") {
    if (phase === "any")
        return { kind: "any" };
    if (phase === "prefill")
        return { kind: "prefill" };
    if (phase === "decode")
        return { kind: "decode" };
    return { kind: "step_range", start: phase.stepRange[0], end: phase.stepRange[1] };
}
function encodeWorkgroups(wg) {
    if (!wg || wg === "auto")
        return { kind: "auto" };
    if (wg === "per_row")
        return { kind: "per_row" };
    return { kind: "explicit", dims: wg };
}
function toF32(v) {
    return v instanceof Float32Array ? v : Float32Array.from(v);
}
function toF32List(buffers) {
    if (!buffers)
        return [];
    const out = [];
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
    entries = [];
    buffers = [];
    _stateSlots = {};
    pushBuf(arr) {
        const idx = this.buffers.length;
        this.buffers.push(toF32(arr));
        return idx;
    }
    /** Declare a persistent `StateBank` slot of `length` f32 elements that survives `session.reset()` (zeroed in place). */
    declareState(slot, length) {
        if (!Number.isInteger(length) || length < 1) {
            throw new Error(`declared state slot '${slot}' length must be an integer >= 1`);
        }
        this._stateSlots[slot] = length;
        return this;
    }
    get stateSlots() {
        return { ...this._stateSlots };
    }
    read(site, opts = {}) {
        const entry = {
            op: "read",
            site,
            tag: opts.tag ?? null,
            positions: encodePos(opts.positions),
            phase: encodePhase(opts.phase),
        };
        if (opts.beforeWrites)
            entry.before_writes = true;
        this.entries.push(entry);
        return this;
    }
    readUnits(site, indices, opts = {}) {
        const entry = {
            op: "read_units",
            site,
            tag: opts.tag ?? null,
            indices,
            unit_width: opts.unitWidth ?? 1,
            positions: encodePos(opts.positions),
            phase: encodePhase(opts.phase),
        };
        if (opts.beforeWrites)
            entry.before_writes = true;
        this.entries.push(entry);
        return this;
    }
    cache(site, slot, opts = {}) {
        const entry = {
            op: "cache",
            site,
            slot,
            positions: encodePos(opts.positions),
            phase: encodePhase(opts.phase),
        };
        if (opts.beforeWrites)
            entry.before_writes = true;
        this.entries.push(entry);
        return this;
    }
    add(site, vector, opts = {}) {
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
    projectOut(site, readRows, writeRows, rank, dim, opts = {}) {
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
    setUnits(site, indices, values, opts = {}) {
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
    scaleShiftUnits(site, indices, scale, shift, opts = {}) {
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
    meanAblateUnits(site, indices, opts = {}) {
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
    patch(site, source, opts = {}) {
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
        }
        else {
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
    customWgsl(site, source, opts = {}) {
        const entry = {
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
    get numActions() {
        return this.entries.length;
    }
    /** Serialize into the versioned hook-program wire format (`format: 1`) plus `Float32Array` payload buffers. */
    toWire() {
        const envelope = {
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
    static fromWire(json, buffers) {
        const parsed = JSON.parse(json);
        if (parsed.format !== HOOK_PROGRAM_WIRE_VERSION) {
            throw new Error(`unsupported hook program wire format version ${String(parsed.format)} (supported: ${HOOK_PROGRAM_WIRE_VERSION})`);
        }
        if (!Array.isArray(parsed.actions)) {
            throw new Error("invalid hook program wire JSON: 'actions' must be an array");
        }
        const prog = new HookProgram();
        if (parsed.state_slots !== undefined) {
            if (typeof parsed.state_slots !== "object" || parsed.state_slots === null || Array.isArray(parsed.state_slots)) {
                throw new Error("invalid hook program wire JSON: 'state_slots' must be an object");
            }
            for (const [slot, len] of Object.entries(parsed.state_slots)) {
                if (typeof len !== "number" || !Number.isInteger(len) || len < 1) {
                    throw new Error(`invalid hook program wire JSON: state_slots['${slot}'] must be an integer >= 1`);
                }
                prog._stateSlots[slot] = len;
            }
        }
        for (const action of parsed.actions) {
            prog.entries.push(action);
        }
        for (const buf of toF32List(buffers)) {
            prog.buffers.push(buf);
        }
        return prog;
    }
    /** @internal */
    _serialize() {
        return this.toWire();
    }
}
export class PreparedHookProgram {
    /** @internal */
    _inner;
    constructor(inner) {
        this._inner = inner;
    }
    get numPreloadedBuffers() {
        return this._inner.num_preloaded_buffers();
    }
    get numActions() {
        return this._inner.num_actions();
    }
    get active() {
        const raw = this._inner.active();
        const out = new Array(raw.length);
        for (let i = 0; i < raw.length; i++) {
            out[i] = raw[i] !== 0;
        }
        return out;
    }
    setActive(mask) {
        const bytes = new Uint8Array(mask.length);
        for (let i = 0; i < mask.length; i++) {
            bytes[i] = mask[i] ? 1 : 0;
        }
        this._inner.set_active(bytes);
    }
    setActionActive(actionId, active) {
        this._inner.set_action_active(actionId, active);
    }
    setAllActive(active) {
        this._inner.set_all_active(active);
    }
    get stateSlots() {
        return this._inner.state_slots();
    }
    free() {
        this._inner.free();
    }
}
export class MelatoninLensMatrix {
    /** @internal */
    _inner;
    constructor(inner) {
        this._inner = inner;
    }
    get dModel() {
        return this._inner.d_model();
    }
    get numLayers() {
        return this._inner.num_layers();
    }
    get byteSize() {
        return this._inner.byte_size();
    }
    free() {
        this._inner.free();
    }
}
export class MelatoninSae {
    /** @internal */
    _inner;
    model;
    constructor(model, inner) {
        this.model = model;
        this._inner = inner;
    }
    get dModel() {
        return this._inner.d_model();
    }
    get nFeatures() {
        return this._inner.n_features();
    }
    /** Whether decoder weights (`wDec`) are resident (`false` for encoder-only SAEs). */
    get hasDecoder() {
        return this._inner.has_decoder();
    }
    /** Total GPU buffer bytes held by this SAE's weights. */
    get byteSize() {
        return this._inner.byte_size();
    }
    async encode(x, nRows) {
        const arr = toF32(x);
        const rows = nRows ?? Math.floor(arr.length / this.dModel);
        return this.model.sae_encode(this._inner, arr, rows);
    }
    async encodeTopK(x, topK, nRows) {
        const arr = toF32(x);
        const rows = nRows ?? Math.floor(arr.length / this.dModel);
        return (await this.model.sae_encode_topk(this._inner, arr, rows, topK));
    }
    async decode(acts, nRows) {
        const arr = toF32(acts);
        const rows = nRows ?? Math.floor(arr.length / this.nFeatures);
        return this.model.sae_decode(this._inner, arr, rows);
    }
    free() {
        this._inner.free();
    }
}
export class MelatoninSession {
    /** @internal */
    _inner;
    /** @internal */
    _cpuInner;
    backend;
    constructor(inner, backend = "webgpu") {
        this.backend = backend;
        if (backend === "webgpu") {
            this._inner = inner;
            this._cpuInner = null;
        }
        else {
            this._inner = null;
            this._cpuInner = inner;
        }
    }
    _requireGpu(op) {
        if (!this._inner) {
            throw new Error(`${op} requires a WebGPU session (current backend is 'cpu')`);
        }
        return this._inner;
    }
    get pos() {
        return this._inner ? this._inner.pos() : this._cpuInner.pos();
    }
    get step() {
        return this._inner ? this._inner.step() : this._cpuInner.step();
    }
    reset() {
        if (this._inner)
            this._inner.reset();
        else
            this._cpuInner.reset();
    }
    truncate(length) {
        if (this._inner)
            this._inner.truncate(length);
        else
            this._cpuInner.truncate(length);
    }
    clearState() {
        this._requireGpu("clearState").clear_state();
    }
    declareState(slot, length) {
        this._requireGpu("declareState").declare_state(slot, length);
    }
    createStateZeros(slot, length) {
        this._requireGpu("createStateZeros").create_state_zeros(slot, length);
    }
    setState(slot, data) {
        this._requireGpu("setState").set_state(slot, toF32(data));
    }
    writeState(slot, data) {
        this._requireGpu("writeState").write_state(slot, toF32(data));
    }
    zeroState(slot) {
        this._requireGpu("zeroState").zero_state(slot);
    }
    zeroAllState() {
        this._requireGpu("zeroAllState").zero_all_state();
    }
    hasState(slot) {
        return this._requireGpu("hasState").has_state(slot);
    }
    async getState(slot) {
        return this._requireGpu("getState").get_state(slot);
    }
    free() {
        if (this._inner)
            this._inner.free();
        else if (this._cpuInner)
            this._cpuInner.free();
    }
}
export class MelatoninModel {
    inner;
    cpuInner;
    ctx;
    backend;
    info;
    constructor(inner, cpuInner, ctx) {
        this.inner = inner;
        this.cpuInner = cpuInner;
        this.ctx = ctx;
        this.backend = inner ? "webgpu" : "cpu";
        this.info = (inner ? inner.info() : cpuInner.info());
    }
    _requireGpu(op) {
        if (!this.inner) {
            throw new Error(`${op} requires WebGPU backend (current model is running on 'cpu')`);
        }
        return this.inner;
    }
    /** Whether the zero-interpretability fast path is currently enabled (`true` always on CPU backend). */
    get fastPath() {
        return this.inner ? this.inner.is_fast_path() : true;
    }
    /** Toggle the zero-interpretability fast path at runtime (WebGPU backend). */
    setFastPath(enabled) {
        if (this.inner) {
            this.inner.set_fast_path(enabled);
        }
        else if (!enabled) {
            throw new Error("CPU backend only supports fastPath generation (interpretability requires WebGPU)");
        }
    }
    /**
     * Load a model by streaming tensors from any `WeightSource` (HTTP range, OPFS, or in-memory)
     * directly into WebGPU buffers (or pure-Rust WASM SIMD128 CPU RAM when `backend: "cpu"` or
     * WebGPU is unavailable under `backend: "auto"`).
     *
     * Automatically detects published MLC `q4f32_1` repositories (`tensor-cache.json` +
     * `mlc-chat-config.json` + `params_shard_*.bin`) vs Hugging Face safetensors checkpoints
     * (`config.json` + `*.safetensors`). Safetensors checkpoints default to packed f16 (`"f16"`).
     */
    static async load(source, options = {}) {
        const requestedBackend = options.backend ?? (options.fastPath ? "auto" : "webgpu");
        let ctx;
        if (options.context) {
            if (options.backend &&
                options.backend !== "auto" &&
                options.context.backend !== options.backend) {
                throw new Error(`MelatoninModel.load requested backend '${options.backend}' but provided context uses '${options.context.backend}'`);
            }
            ctx = options.context;
        }
        else if (requestedBackend === "cpu") {
            ctx = defaultCpuContext ?? (await initMelatonin({ backend: "cpu" }));
        }
        else if (requestedBackend === "webgpu") {
            ctx =
                defaultContext && defaultContext.backend === "webgpu" && !defaultContext.isDeviceLost
                    ? defaultContext
                    : await initMelatonin({ backend: "webgpu" });
        }
        else {
            ctx =
                defaultContext && !defaultContext.isDeviceLost
                    ? defaultContext
                    : await initMelatonin({ backend: "auto" });
        }
        let isMlc = false;
        let preloadedCacheJson;
        if (source.hasFile) {
            isMlc = await source.hasFile("tensor-cache.json");
        }
        else {
            try {
                preloadedCacheJson = await source.readText("tensor-cache.json");
                isMlc = true;
            }
            catch {
                isMlc = false;
            }
        }
        if (ctx.backend === "cpu") {
            if (isMlc) {
                const mlcChatConfigJson = await source.readText("mlc-chat-config.json");
                const builder = WasmCpuWeightBuilder.from_mlc(mlcChatConfigJson);
                try {
                    await streamMlcWeightsToBuilder(source, (name, dtype, format, shape, raw) => {
                        builder.add_mlc_tensor_bytes(name, dtype, format, shape, raw);
                    }, (baseName, totalRows, cols, qWeightRaw, qScaleRaw, scaleDtype, scaleFormat) => {
                        builder.add_mlc_q4_pair(baseName, totalRows, cols, qWeightRaw, qScaleRaw, scaleDtype, scaleFormat);
                    }, options.onProgress, preloadedCacheJson);
                    const cpuModel = builder.build();
                    return new MelatoninModel(null, cpuModel, ctx);
                }
                finally {
                    builder.free();
                }
            }
            const weightDtype = options.weightDtype ?? "f16";
            const configJson = await source.readText("config.json");
            const builder = new WasmCpuWeightBuilder(configJson, weightDtype);
            try {
                await streamWeightsToBuilder(source, (name, dtype, shape, raw) => {
                    builder.add_tensor_bytes(name, dtype, shape, raw);
                }, options.onProgress);
                const cpuModel = builder.build();
                return new MelatoninModel(null, cpuModel, ctx);
            }
            finally {
                builder.free();
            }
        }
        const gpuCtx = ctx._inner;
        // (A lost device never finishes what it was given: the next call then says that it is lost.)
        const settled = () => Promise.race([gpuCtx.settled(), ctx.deviceLost]);
        if (isMlc) {
            const mlcChatConfigJson = await source.readText("mlc-chat-config.json");
            const builder = WasmWeightBuilder.from_mlc(gpuCtx, mlcChatConfigJson);
            try {
                return await wrapGpuCall(ctx, async () => {
                    await streamMlcWeightsToBuilder(source, (name, dtype, format, shape, raw) => {
                        builder.add_mlc_tensor_bytes(name, dtype, format, shape, raw);
                    }, (baseName, totalRows, cols, qWeightRaw, qScaleRaw, scaleDtype, scaleFormat) => {
                        builder.add_mlc_q4_pair(baseName, totalRows, cols, qWeightRaw, qScaleRaw, scaleDtype, scaleFormat);
                    }, options.onProgress, preloadedCacheJson, {
                        takes: (base, rows, cols) => builder.takes_mlc_q4_rows(base, rows, cols),
                        add: (...block) => builder.add_mlc_q4_rows(...block),
                        settled,
                    });
                    const model = builder.build();
                    if (options.fastPath)
                        model.set_fast_path(true);
                    return new MelatoninModel(model, null, ctx);
                });
            }
            finally {
                builder.free();
            }
        }
        const weightDtype = options.weightDtype ?? "f16";
        const configJson = await source.readText("config.json");
        const builder = new WasmWeightBuilder(gpuCtx, configJson, weightDtype);
        try {
            return await wrapGpuCall(ctx, async () => {
                await streamWeightsToBuilder(source, (name, dtype, shape, raw) => {
                    builder.add_tensor_bytes(name, dtype, shape, raw);
                }, options.onProgress, {
                    takes: (name, dtype, shape) => builder.takes_rows(name, dtype, shape),
                    add: (...block) => builder.add_tensor_rows(...block),
                    settled,
                });
                const model = builder.build();
                if (options.fastPath)
                    model.set_fast_path(true);
                return new MelatoninModel(model, null, ctx);
            });
        }
        finally {
            builder.free();
        }
    }
    /** Convenience loader for a Hugging Face repository ID over CORS HTTP range requests. */
    static async loadFromHuggingFace(repoId, options = {}) {
        const src = HttpRangeWeightSource.fromHuggingFace(repoId, options.revision ?? "main", options.headers);
        return MelatoninModel.load(src, options);
    }
    siteNames() {
        return this._requireGpu("siteNames").site_names();
    }
    sites() {
        return this._requireGpu("sites").sites();
    }
    /** List canonical norm site names readable via `normWeights(site)`. */
    normSites() {
        return this._requireGpu("normSites").norm_sites();
    }
    /** Read the effective f32 norm gain (and optional LayerNorm bias) for `site` as applied by `forward`. */
    async normWeights(site) {
        const inner = this._requireGpu("normWeights");
        return wrapGpuCall(this.ctx, async () => {
            return (await inner.norm_weights(site));
        });
    }
    newSession(maxSeq) {
        if (this.inner) {
            return new MelatoninSession(this.inner.new_session(maxSeq), "webgpu");
        }
        return new MelatoninSession(this.cpuInner.new_session(maxSeq), "cpu");
    }
    memoryStats(session) {
        if (this.inner) {
            if (session) {
                if (!session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return this.inner.memory_stats_with_session(session._inner);
            }
            return this.inner.memory_stats();
        }
        if (session) {
            if (!session._cpuInner) {
                throw new Error("cannot pass a WebGPU session to a CPU model");
            }
            return this.cpuInner.memory_stats_with_session(session._cpuInner);
        }
        return this.cpuInner.memory_stats();
    }
    resetPoolPeak() {
        if (this.inner)
            this.inner.reset_pool_peak();
    }
    prepareHooks(hooks) {
        const inner = this._requireGpu("prepareHooks");
        const ser = hooks._serialize();
        return new PreparedHookProgram(inner.prepare_hooks(ser.json, ser.buffers));
    }
    prepareHooksFromWire(json, buffers) {
        const inner = this._requireGpu("prepareHooksFromWire");
        return new PreparedHookProgram(inner.prepare_hooks(json, toF32List(buffers)));
    }
    async forward(tokens, options = {}) {
        const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
        const batchSize = options.batchSize ?? 1;
        const logitsMode = encodeLogitsMode(options.logits);
        if (!this.inner) {
            if (options.hooks) {
                const empty = options.hooks instanceof PreparedHookProgram
                    ? options.hooks.numActions === 0
                    : options.hooks.numActions === 0;
                if (!empty) {
                    throw new Error("CPU backend does not support interpretability hooks (requires WebGPU)");
                }
            }
            if (options.session) {
                if (!options.session._cpuInner) {
                    throw new Error("cannot pass a WebGPU session to a CPU model");
                }
                return this.cpuInner.forward_with_session(tokArr, batchSize, options.session._cpuInner, logitsMode);
            }
            return this.cpuInner.forward(tokArr, batchSize, logitsMode);
        }
        const inner = this.inner;
        return wrapGpuCall(this.ctx, async () => {
            if (options.hooks instanceof PreparedHookProgram) {
                if (options.session) {
                    if (!options.session._inner) {
                        throw new Error("cannot pass a CPU session to a WebGPU model");
                    }
                    return (await inner.forward_prepared_with_session(tokArr, batchSize, options.session._inner, options.hooks._inner, logitsMode));
                }
                return (await inner.forward_prepared(tokArr, batchSize, options.hooks._inner, logitsMode));
            }
            const ser = options.hooks ? options.hooks._serialize() : null;
            if (options.session) {
                if (!options.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return (await inner.forward_with_session(tokArr, batchSize, options.session._inner, ser?.json, ser?.buffers, logitsMode));
            }
            return (await inner.forward(tokArr, batchSize, ser?.json, ser?.buffers, logitsMode));
        });
    }
    async generateGreedy(prompt, maxNewTokens, hooks) {
        const tokArr = prompt instanceof Uint32Array ? prompt : Uint32Array.from(prompt);
        if (!this.inner) {
            if (hooks && hooks.numActions > 0) {
                throw new Error("CPU backend does not support interpretability hooks (requires WebGPU)");
            }
            return this.cpuInner.generate_greedy(tokArr, maxNewTokens);
        }
        const inner = this.inner;
        const ser = hooks ? hooks._serialize() : null;
        return wrapGpuCall(this.ctx, () => inner.generate_greedy(tokArr, maxNewTokens, ser?.json, ser?.buffers));
    }
    /**
     * High-throughput zero-interpretability generation (works on both WebGPU and WASM SIMD128 CPU).
     *
     * On WebGPU, always executes the fused single-ComputePass fast path with GPU-autonomous
     * multi-step greedy batching when `temperature <= 0`, streaming tokens via `onToken` and
     * optionally persisting KV/recurrent state across turns in `session`.
     */
    async generateFast(prompt, options) {
        const tokArr = prompt instanceof Uint32Array ? prompt : Uint32Array.from(prompt);
        const maxNew = options.maxNewTokens;
        const temp = options.temperature ?? 0.0;
        const topK = options.topK ?? 64;
        const topP = options.topP ?? 1.0;
        const seed = options.seed ?? 0;
        const eosArr = options.eosTokenIds
            ? options.eosTokenIds instanceof Uint32Array
                ? options.eosTokenIds
                : Uint32Array.from(options.eosTokenIds)
            : undefined;
        const onToken = options.onToken;
        if (!this.inner) {
            if (options.session) {
                if (!options.session._cpuInner) {
                    throw new Error("cannot pass a WebGPU session to a CPU model");
                }
                return this.cpuInner.generate_fast_with_session(tokArr, options.session._cpuInner, maxNew, temp, topK, topP, seed, eosArr, onToken);
            }
            return this.cpuInner.generate_fast(tokArr, maxNew, temp, topK, topP, seed, eosArr, onToken);
        }
        const inner = this.inner;
        return wrapGpuCall(this.ctx, () => {
            if (options.session) {
                if (!options.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return inner.generate_fast_with_session(tokArr, options.session._inner, maxNew, temp, topK, topP, seed, eosArr, onToken);
            }
            return inner.generate_fast(tokArr, maxNew, temp, topK, topP, seed, eosArr, onToken);
        });
    }
    /**
     * Upload a `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix
     * once onto WebGPU for zero-upload reuse in `lensRead` and `sLensFootprint`.
     */
    createLensMatrix(data) {
        return new MelatoninLensMatrix(this._requireGpu("createLensMatrix").create_lens_matrix(toF32(data)));
    }
    async lensRead(vectors, opts = {}) {
        const inner = this._requireGpu("lensRead");
        const vecArr = toF32(vectors);
        const nRows = opts.nRows ?? Math.floor(vecArr.length / this.info.hidden_size);
        const probes = opts.probeTokenIds
            ? opts.probeTokenIds instanceof Uint32Array
                ? opts.probeTokenIds
                : Uint32Array.from(opts.probeTokenIds)
            : new Uint32Array(0);
        const topK = opts.topK ?? 10;
        if (opts.lensMatrix instanceof MelatoninLensMatrix) {
            return (await inner.lens_read_with_matrix(vecArr, nRows, opts.lensMatrix._inner, opts.lensLayer ?? 0, topK, probes));
        }
        const mat = opts.lensMatrix ? toF32(opts.lensMatrix) : undefined;
        return (await inner.lens_read(vecArr, nRows, mat, topK, probes));
    }
    /**
     * Batched multi-layer GPU R-lens / logit-lens read over `[nLayers, d_model]` rows and per-layer
     * resident lens matrices in a single GPU submission and single readback.
     *
     * Per-layer semantics match `lensRead` (`p_l = softmax(softcap(W_U · final_norm(h_l @ J_l^T)))`).
     * When `aggregateTopW` is set (`1..=256`), also computes the exact full-vocabulary top-`w` of
     * `strength(v) = mean_l p_l(v)` and each winning token's `[w, nLayers]` per-layer probabilities
     * without a second pass.
     */
    async lensReadLayers(vectors, opts = {}) {
        const vecArr = toF32(vectors);
        const nLayers = opts.nLayers ?? Math.floor(vecArr.length / this.info.hidden_size);
        const probes = opts.probeTokenIds
            ? opts.probeTokenIds instanceof Uint32Array
                ? opts.probeTokenIds
                : Uint32Array.from(opts.probeTokenIds)
            : new Uint32Array(0);
        const topK = opts.topK ?? 10;
        const aggW = opts.aggregateTopW && opts.aggregateTopW > 0 ? opts.aggregateTopW : undefined;
        let matList;
        if (opts.lensMatrices !== undefined) {
            matList = new WasmLensMatrixList();
            try {
                if (opts.lensMatrices instanceof MelatoninLensMatrix) {
                    for (let l = 0; l < nLayers; l++) {
                        const idx = opts.lensLayers ? opts.lensLayers[l] : l;
                        matList.push(opts.lensMatrices._inner, idx);
                    }
                }
                else {
                    if (opts.lensMatrices.length !== nLayers) {
                        throw new Error(`lensReadLayers lensMatrices length (${opts.lensMatrices.length}) != nLayers (${nLayers})`);
                    }
                    for (let l = 0; l < nLayers; l++) {
                        const entry = opts.lensMatrices[l];
                        if (entry === null || entry === undefined) {
                            matList.push_identity();
                        }
                        else {
                            const idx = opts.lensLayers ? opts.lensLayers[l] : 0;
                            matList.push(entry._inner, idx);
                        }
                    }
                }
            }
            catch (e) {
                matList.free();
                throw e;
            }
        }
        const inner = this._requireGpu("lensReadLayers");
        return wrapGpuCall(this.ctx, async () => {
            return (await inner.lens_read_layers(vecArr, nLayers, matList, topK, probes, aggW, opts.rowTokenIds ? Uint32Array.from(opts.rowTokenIds) : undefined));
        });
    }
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
    async sLensFootprint(vectors, meanE, opts = {}) {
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
        const inner = this._requireGpu("sLensFootprint");
        const rowIds = opts.rowTokenIds ? Uint32Array.from(opts.rowTokenIds) : undefined;
        return wrapGpuCall(this.ctx, async () => {
            if (opts.kMatrix instanceof MelatoninLensMatrix) {
                return (await inner.s_lens_footprint_with_matrix(vecArr, nRows, toF32(meanE), opts.kMatrix._inner, opts.kLayer ?? 0, opts.neutralMean ? toF32(opts.neutralMean) : undefined, opts.covE ? toF32(opts.covE) : undefined, opts.varU ? toF32(opts.varU) : undefined, masks, topK, probes, rowIds));
            }
            return (await inner.s_lens_footprint(vecArr, nRows, toF32(meanE), opts.kMatrix ? toF32(opts.kMatrix) : undefined, opts.neutralMean ? toF32(opts.neutralMean) : undefined, opts.covE ? toF32(opts.covE) : undefined, opts.varU ? toF32(opts.varU) : undefined, masks, topK, probes, rowIds));
        });
    }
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
    createSae(opts) {
        const modelInner = this._requireGpu("createSae");
        const inner = modelInner.create_sae(opts.dModel, opts.nFeatures, toF32(opts.wEnc), toF32(opts.bEnc), opts.wDec ? toF32(opts.wDec) : undefined, opts.bDec ? toF32(opts.bDec) : undefined, opts.threshold ? toF32(opts.threshold) : undefined, opts.maxAct ? toF32(opts.maxAct) : undefined, opts.subtractBDec ?? false);
        return new MelatoninSae(modelInner, inner);
    }
    async topUnits(acts, scalePos, opts = {}) {
        const inner = this._requireGpu("topUnits");
        const actsArr = toF32(acts);
        const spArr = toF32(scalePos);
        const nRows = opts.nRows ?? Math.floor(actsArr.length / spArr.length);
        return wrapGpuCall(this.ctx, () => inner.top_units(actsArr, nRows, spArr, opts.scaleNeg ? toF32(opts.scaleNeg) : undefined, opts.topK ?? 16));
    }
    async attnRows(tokens, layer, opts = {}) {
        const inner = this._requireGpu("attnRows");
        const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
        const heads = Uint32Array.from(opts.heads ?? []);
        const positions = Uint32Array.from(opts.positions ?? []);
        return wrapGpuCall(this.ctx, () => inner.read_attn_rows(tokArr, opts.batchSize ?? 1, layer, heads, positions));
    }
    async embedRows(tokenIds) {
        const inner = this._requireGpu("embedRows");
        const ids = tokenIds instanceof Uint32Array ? tokenIds : Uint32Array.from(tokenIds);
        return wrapGpuCall(this.ctx, () => inner.embed_rows(ids));
    }
    async unembedRows(tokenIds) {
        const inner = this._requireGpu("unembedRows");
        const ids = tokenIds instanceof Uint32Array ? tokenIds : Uint32Array.from(tokenIds);
        return wrapGpuCall(this.ctx, () => inner.unembed_rows(ids));
    }
    async neuronWeights(layer, neuronIds) {
        const inner = this._requireGpu("neuronWeights");
        const ids = neuronIds instanceof Uint32Array ? neuronIds : Uint32Array.from(neuronIds);
        return wrapGpuCall(this.ctx, () => inner.neuron_weights(layer, ids));
    }
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the write vectors of `neuronIds` at
     * `layer` (columns of `down_proj`), on the GPU without reading the weights back: `[m, n]`,
     * row `r` holding `vectors[r] · down_proj[:, neuronIds[j]]`. Equal to a product over
     * `neuronWeights(layer, neuronIds).down` to f32 rounding, at a fraction of the cost.
     */
    async neuronWriteDots(layer, vectors, neuronIds) {
        const inner = this._requireGpu("neuronWriteDots");
        const v = vectors instanceof Float32Array ? vectors : Float32Array.from(vectors);
        const ids = neuronIds instanceof Uint32Array ? neuronIds : Uint32Array.from(neuronIds);
        return wrapGpuCall(this.ctx, () => inner.neuron_write_dots(layer, v, ids));
    }
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the read rows of `neuronIds` at `layer`,
     * on the GPU without reading the weights back: `[parts, m, n]`, the parts a gated MLP's gate and
     * up rows, or an ungated one's up rows. With `gain` (`[hidden_size]`) each row is first taken as
     * the norm before the MLP reads it (times the gain; less its mean with `centred`, as a LayerNorm
     * has it), and with `unit` at unit length. A mixture of experts is refused.
     */
    async neuronReadDots(layer, vectors, neuronIds, form = {}) {
        const v = vectors instanceof Float32Array ? vectors : Float32Array.from(vectors);
        const ids = neuronIds instanceof Uint32Array ? neuronIds : Uint32Array.from(neuronIds);
        const { gain = null, centred = false, unit = false } = form;
        const inner = this._requireGpu("neuronReadDots");
        return wrapGpuCall(this.ctx, () => inner.neuron_read_dots(layer, v, ids, gain ?? new Float32Array(0), centred, unit));
    }
    async headWeights(layer, headIds) {
        const inner = this._requireGpu("headWeights");
        const ids = headIds instanceof Uint32Array ? headIds : Uint32Array.from(headIds);
        return wrapGpuCall(this.ctx, () => inner.head_weights(layer, ids));
    }
    /**
     * Dots of `vectors` (`[m, hidden_size]`, row-major) with the write vectors of `headIds` at
     * `layer` (each head's `head_dim` columns of `o_proj`), on the GPU without reading the weights
     * back: `[m, headIds.length · head_dim]`, entry `(r, j·head_dim + c)` holding
     * `vectors[r] · o_proj[:, headIds[j]·head_dim + c]`. Equal to a product over
     * `headWeights(layer, headIds).o` to f32 rounding.
     */
    async headWriteDots(layer, vectors, headIds) {
        const inner = this._requireGpu("headWriteDots");
        const v = vectors instanceof Float32Array ? vectors : Float32Array.from(vectors);
        const ids = headIds instanceof Uint32Array ? headIds : Uint32Array.from(headIds);
        return wrapGpuCall(this.ctx, () => inner.head_write_dots(layer, v, ids));
    }
    async ovWeights(layer, unitIds) {
        const inner = this._requireGpu("ovWeights");
        const ids = unitIds instanceof Uint32Array ? unitIds : Uint32Array.from(unitIds);
        return wrapGpuCall(this.ctx, () => inner.ov_weights(layer, ids));
    }
    async ovWriteDots(layer, vectors, unitIds) {
        const inner = this._requireGpu("ovWriteDots");
        const v = vectors instanceof Float32Array ? vectors : Float32Array.from(vectors);
        const ids = unitIds instanceof Uint32Array ? unitIds : Uint32Array.from(unitIds);
        return wrapGpuCall(this.ctx, () => inner.ov_write_dots(layer, v, ids));
    }
    /**
     * Compute every head's write Gram matrix `[n_heads, head_dim, head_dim]` at `layer` directly on
     * GPU from `o_proj` / `out_proj` without reading any weights back to CPU.
     */
    async headWriteGrams(layer, opts) {
        const inner = this._requireGpu("headWriteGrams");
        const g = opts?.gamma == null
            ? undefined
            : opts.gamma instanceof Float32Array ? opts.gamma : Float32Array.from(opts.gamma);
        const centred = opts?.centred ?? false;
        return wrapGpuCall(this.ctx, () => inner.head_write_grams(layer, g, centred));
    }
    /**
     * Rows through resident lens matrices in one GPU submission and one readback: `vectors` is
     * `[c, m, hidden_size]` with one entry of `lensMatrices` per block of `m` rows, and block `b`'s
     * rows come back times `M_b` (`x @ M_b`) or, with `transpose`, times `M_bᵀ` (`x @ M_bᵀ`, the
     * orientation `lensRead` applies) → `[c, m, hidden_size]`. A `null` entry passes its rows
     * through. `lensLayers` picks each entry's plane within a stacked matrix (default `0`).
     * Neither orientation copies or transposes a matrix.
     */
    async lensTransport(vectors, lensMatrices, opts) {
        const inner = this._requireGpu("lensTransport");
        const v = vectors instanceof Float32Array ? vectors : Float32Array.from(vectors);
        const list = new WasmLensMatrixList();
        try {
            lensMatrices.forEach((entry, b) => {
                if (entry === null)
                    list.push_identity();
                else
                    list.push(entry._inner, opts.lensLayers ? opts.lensLayers[b] : 0);
            });
        }
        catch (e) {
            list.free();
            throw e;
        }
        return wrapGpuCall(this.ctx, () => inner.lens_transport(v, list, opts.transpose));
    }
    async sampleNext(tokens, opts = {}) {
        const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
        const temp = opts.temperature ?? 1.0;
        const topK = opts.topK ?? 64;
        const topP = opts.topP ?? 1.0;
        const seed = opts.seed ?? 0;
        const retTopK = opts.returnTopK ?? 8;
        if (!this.inner) {
            if (opts.hooks) {
                const empty = opts.hooks instanceof PreparedHookProgram
                    ? opts.hooks.numActions === 0
                    : opts.hooks.numActions === 0;
                if (!empty) {
                    throw new Error("CPU backend does not support interpretability hooks (requires WebGPU)");
                }
            }
            if (opts.session) {
                if (!opts.session._cpuInner) {
                    throw new Error("cannot pass a WebGPU session to a CPU model");
                }
                return this.cpuInner.sample_next_with_session(tokArr, opts.session._cpuInner, temp, topK, topP, seed, retTopK);
            }
            return this.cpuInner.sample_next(tokArr, temp, topK, topP, seed, retTopK);
        }
        const inner = this.inner;
        return wrapGpuCall(this.ctx, async () => {
            if (opts.hooks instanceof PreparedHookProgram) {
                if (!opts.session) {
                    throw new Error("sampleNext with PreparedHookProgram requires a MelatoninSession");
                }
                if (!opts.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return (await inner.sample_next_prepared_with_session(tokArr, opts.session._inner, opts.hooks._inner, temp, topK, topP, seed, retTopK));
            }
            const ser = opts.hooks ? opts.hooks._serialize() : null;
            if (opts.session) {
                if (!opts.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return (await inner.sample_next_with_session(tokArr, opts.session._inner, temp, topK, topP, seed, retTopK, ser?.json, ser?.buffers));
            }
            return (await inner.sample_next(tokArr, temp, topK, topP, seed, retTopK, ser?.json, ser?.buffers));
        });
    }
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, optionally applying sparse
     * presence/frequency penalties followed by additive logit bias. Returns `{ ids, logits }` in
     * descending order with ties broken by lower token ID.
     */
    async topK(logitsRow, k, options = {}) {
        const inner = this._requireGpu("topK");
        const row = toF32(logitsRow);
        const bias = encodeSparseFloatMap(options.bias);
        const pen = encodeSparsePenalties(options.penalties);
        return wrapGpuCall(this.ctx, async () => {
            return (await inner.top_k_logits(row, k, bias.ids, bias.vals, pen.presence, pen.frequency, pen.ids, pen.counts));
        });
    }
    /**
     * Run one forward step (`logits: "last"`) and compute exact device-side top-K candidates
     * directly on the GPU-resident logits row without transferring the full vocabulary row to JS.
     */
    async forwardTopK(tokens, k, options = {}) {
        const inner = this._requireGpu("forwardTopK");
        const tokArr = tokens instanceof Uint32Array ? tokens : Uint32Array.from(tokens);
        const bias = encodeSparseFloatMap(options.bias);
        const pen = encodeSparsePenalties(options.penalties);
        return wrapGpuCall(this.ctx, async () => {
            if (options.hooks instanceof PreparedHookProgram) {
                if (!options.session) {
                    throw new Error("forwardTopK with PreparedHookProgram requires a MelatoninSession");
                }
                if (!options.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return (await inner.forward_top_k_prepared_with_session(tokArr, options.session._inner, options.hooks._inner, k, bias.ids, bias.vals, pen.presence, pen.frequency, pen.ids, pen.counts));
            }
            const ser = options.hooks ? options.hooks._serialize() : null;
            if (options.session) {
                if (!options.session._inner) {
                    throw new Error("cannot pass a CPU session to a WebGPU model");
                }
                return (await inner.forward_top_k_with_session(tokArr, options.session._inner, k, bias.ids, bias.vals, pen.presence, pen.frequency, pen.ids, pen.counts, ser?.json, ser?.buffers));
            }
            return (await inner.forward_top_k(tokArr, k, bias.ids, bias.vals, pen.presence, pen.frequency, pen.ids, pen.counts, ser?.json, ser?.buffers));
        });
    }
    free() {
        if (this.inner)
            this.inner.free();
        else if (this.cpuInner)
            this.cpuInner.free();
    }
}
