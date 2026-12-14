/* tslint:disable */
/* eslint-disable */

/**
 * Shared WebGPU device & adapter context for browser `loupe`.
 */
export class WasmGpuContext {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    adapter_name(): string;
    /**
     * Request a WebGPU adapter and device (`navigator.gpu`).
     */
    static init(): Promise<WasmGpuContext>;
    max_buffer_size(): number;
    max_storage_buffer_binding_size(): number;
}

/**
 * Loaded WebGPU interpretability model in the browser.
 */
export class WasmModel {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Run a stateless forward pass asynchronously on WebGPU.
     */
    forward(tokens: Uint32Array | number[], batch_size: number, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    /**
     * Run a stateful forward pass using a persistent KV/recurrent `WasmSession`.
     */
    forward_with_session(tokens: Uint32Array | number[], batch_size: number, session: WasmSession, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<any>;
    /**
     * Load directly from in-memory safetensors shard `Uint8Array`s (convenient for small models/tests).
     */
    static from_safetensors(ctx: WasmGpuContext, config_json: string, shards: Array<any>, weight_dtype?: string | null): WasmModel;
    /**
     * Prefill `prompt` and decode `max_new_tokens` greedily on WebGPU.
     */
    generate_greedy(prompt: Uint32Array | number[], max_new_tokens: number, hooks_json?: string | null, hook_buffers?: Array<any> | null): Promise<Uint32Array>;
    info(): any;
    new_session(max_seq: number): WasmSession;
    site_names(): Array<any>;
    sites(): any;
}

/**
 * Persistent KV / recurrent cache, GPU activation cache, and `StateBank` across prefill & decode.
 */
export class WasmSession {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    get_state(slot: string): Promise<Float32Array>;
    pos(): number;
    reset(): void;
    set_state(slot: string, data: Float32Array | number[]): void;
    step(): number;
}

/**
 * Incremental streaming weight builder: uploads tensors one-by-one straight to WebGPU buffers
 * so large checkpoints never hold full safetensors shards in wasm32 linear memory.
 */
export class WasmWeightBuilder {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Decode and upload one safetensors tensor straight into GPU memory (2D matrices -> `Matrix`,
     * 1D non-scalar vectors -> `Tensor`, scalars & >=3D tensors -> compact CPU f32).
     */
    add_tensor_bytes(name: string, dtype: string, shape: Uint32Array | number[], raw: Uint8Array | number[]): void;
    /**
     * Finalize the model graph from all uploaded weights.
     */
    build(): WasmModel;
    constructor(ctx: WasmGpuContext, config_json: string, weight_dtype?: string | null);
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmgpucontext_free: (a: number, b: number) => void;
    readonly __wbg_wasmmodel_free: (a: number, b: number) => void;
    readonly __wbg_wasmsession_free: (a: number, b: number) => void;
    readonly __wbg_wasmweightbuilder_free: (a: number, b: number) => void;
    readonly wasmgpucontext_adapter_name: (a: number) => [number, number];
    readonly wasmgpucontext_init: () => any;
    readonly wasmgpucontext_max_buffer_size: (a: number) => number;
    readonly wasmgpucontext_max_storage_buffer_binding_size: (a: number) => number;
    readonly wasmmodel_forward: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => any;
    readonly wasmmodel_forward_with_session: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => any;
    readonly wasmmodel_from_safetensors: (a: number, b: number, c: number, d: any, e: number, f: number) => [number, number, number];
    readonly wasmmodel_generate_greedy: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => any;
    readonly wasmmodel_info: (a: number) => [number, number, number];
    readonly wasmmodel_new_session: (a: number, b: number) => number;
    readonly wasmmodel_site_names: (a: number) => any;
    readonly wasmmodel_sites: (a: number) => [number, number, number];
    readonly wasmsession_get_state: (a: number, b: number, c: number) => any;
    readonly wasmsession_pos: (a: number) => number;
    readonly wasmsession_reset: (a: number) => void;
    readonly wasmsession_set_state: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly wasmsession_step: (a: number) => number;
    readonly wasmweightbuilder_add_tensor_bytes: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly wasmweightbuilder_build: (a: number) => [number, number, number];
    readonly wasmweightbuilder_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__23: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__24: (a: number, b: number, c: any) => [number, number];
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
