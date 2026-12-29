/* @ts-self-types="./melatonin_wasm.d.ts" */

/**
 * Pure-Rust WASM SIMD128 CPU fast-path model (works on any browser/OS/mobile without WebGPU).
 */
export class WasmCpuModel {
    static __wrap(ptr) {
        const obj = Object.create(WasmCpuModel.prototype);
        obj.__wbg_ptr = ptr;
        WasmCpuModelFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmCpuModelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmcpumodel_free(ptr, 0);
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {string | null} [logits_mode]
     * @returns {any}
     */
    forward(tokens, batch_size, logits_mode) {
        const val3 = +batch_size;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmcpumodel_forward(this.__wbg_ptr, ptr0, len0, val3, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {WasmCpuSession} session
     * @param {string | null} [logits_mode]
     * @returns {any}
     */
    forward_with_session(tokens, batch_size, session, logits_mode) {
        _assertClass(session, WasmCpuSession);
        const val3 = +batch_size;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmcpumodel_forward_with_session(this.__wbg_ptr, ptr0, len0, val3, session.__wbg_ptr, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {string} config_json
     * @param {Array<any>} shards
     * @param {string | null} [weight_dtype]
     * @returns {WasmCpuModel}
     */
    static from_safetensors(config_json, shards, weight_dtype) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(weight_dtype) ? 0 : passStringToWasm0(weight_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmcpumodel_from_safetensors(ptr0, len0, shards, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmCpuModel.__wrap(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} prompt
     * @param {number} max_new_tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {Uint32Array | null} [eos_token_ids]
     * @param {Function | null} [on_token]
     * @returns {Uint32Array}
     */
    generate_fast(prompt, max_new_tokens, temperature, top_k, top_p, seed, eos_token_ids, on_token) {
        const val2 = +max_new_tokens;
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpumodel_generate_fast(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5, val6, isLikeNone(eos_token_ids) ? 0 : addToExternrefTable0(eos_token_ids), isLikeNone(on_token) ? 0 : addToExternrefTable0(on_token));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} prompt
     * @param {WasmCpuSession} session
     * @param {number} max_new_tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {Uint32Array | null} [eos_token_ids]
     * @param {Function | null} [on_token]
     * @returns {Uint32Array}
     */
    generate_fast_with_session(prompt, session, max_new_tokens, temperature, top_k, top_p, seed, eos_token_ids, on_token) {
        _assertClass(session, WasmCpuSession);
        const val2 = +max_new_tokens;
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpumodel_generate_fast_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, val2, val3, val4, val5, val6, isLikeNone(eos_token_ids) ? 0 : addToExternrefTable0(eos_token_ids), isLikeNone(on_token) ? 0 : addToExternrefTable0(on_token));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} prompt
     * @param {number} max_new_tokens
     * @returns {Uint32Array}
     */
    generate_greedy(prompt, max_new_tokens) {
        const val2 = +max_new_tokens;
        const ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpumodel_generate_greedy(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {any}
     */
    info() {
        const ret = wasm.wasmcpumodel_info(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {any}
     */
    memory_stats() {
        const ret = wasm.wasmcpumodel_memory_stats(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {WasmCpuSession} session
     * @returns {any}
     */
    memory_stats_with_session(session) {
        _assertClass(session, WasmCpuSession);
        const ret = wasm.wasmcpumodel_memory_stats_with_session(this.__wbg_ptr, session.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {number} max_seq
     * @returns {WasmCpuSession}
     */
    new_session(max_seq) {
        const ret = wasm.wasmcpumodel_new_session(this.__wbg_ptr, max_seq);
        return WasmCpuSession.__wrap(ret);
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {number} return_top_k
     * @returns {any}
     */
    sample_next(tokens, temperature, top_k, top_p, seed, return_top_k) {
        const val2 = +temperature;
        const val3 = +top_k;
        const val4 = +top_p;
        const val5 = +seed;
        const val6 = +return_top_k;
        const ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpumodel_sample_next(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5, val6);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {WasmCpuSession} session
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {number} return_top_k
     * @returns {any}
     */
    sample_next_with_session(tokens, session, temperature, top_k, top_p, seed, return_top_k) {
        _assertClass(session, WasmCpuSession);
        const val2 = +temperature;
        const val3 = +top_k;
        const val4 = +top_p;
        const val5 = +seed;
        const val6 = +return_top_k;
        const ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpumodel_sample_next_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, val2, val3, val4, val5, val6);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) WasmCpuModel.prototype[Symbol.dispose] = WasmCpuModel.prototype.free;

/**
 * Persistent KV/recurrent cache for `WasmCpuModel`.
 */
export class WasmCpuSession {
    static __wrap(ptr) {
        const obj = Object.create(WasmCpuSession.prototype);
        obj.__wbg_ptr = ptr;
        WasmCpuSessionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmCpuSessionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmcpusession_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    pos() {
        const ret = wasm.wasmcpusession_pos(this.__wbg_ptr);
        return ret >>> 0;
    }
    reset() {
        wasm.wasmcpusession_reset(this.__wbg_ptr);
    }
    /**
     * @returns {number}
     */
    step() {
        const ret = wasm.wasmcpusession_step(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} new_len
     */
    truncate(new_len) {
        const ret = wasm.wasmcpusession_truncate(this.__wbg_ptr, new_len);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) WasmCpuSession.prototype[Symbol.dispose] = WasmCpuSession.prototype.free;

/**
 * Streaming CPU weight builder for browsers/devices without WebGPU (`backend: "cpu"` or `"auto"`).
 */
export class WasmCpuWeightBuilder {
    static __wrap(ptr) {
        const obj = Object.create(WasmCpuWeightBuilder.prototype);
        obj.__wbg_ptr = ptr;
        WasmCpuWeightBuilderFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmCpuWeightBuilderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmcpuweightbuilder_free(ptr, 0);
    }
    /**
     * @param {string} mlc_base
     * @param {number} total_rows
     * @param {number} cols
     * @param {Uint8Array | number[]} q_weight_raw
     * @param {Uint8Array | number[]} q_scale_raw
     * @param {string} scale_dtype
     * @param {string} scale_format
     */
    add_mlc_q4_pair(mlc_base, total_rows, cols, q_weight_raw, q_scale_raw, scale_dtype, scale_format) {
        const val6 = +total_rows;
        const val7 = +cols;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(mlc_base, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(q_weight_raw, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(q_scale_raw, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(scale_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passStringToWasm0(scale_format, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmcpuweightbuilder_add_mlc_q4_pair(this.__wbg_ptr, ptr0, len0, val6, val7, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {string} mlc_name
     * @param {string} dtype
     * @param {string} format
     * @param {Uint32Array | number[]} shape
     * @param {Uint8Array | number[]} raw
     */
    add_mlc_tensor_bytes(mlc_name, dtype, format, shape, raw) {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(mlc_name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(format, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray8ToWasm0(raw, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmcpuweightbuilder_add_mlc_tensor_bytes(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {string} name
     * @param {string} dtype
     * @param {Uint32Array | number[]} shape
     * @param {Uint8Array | number[]} raw
     */
    add_tensor_bytes(name, dtype, shape, raw) {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray8ToWasm0(raw, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmcpuweightbuilder_add_tensor_bytes(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {WasmCpuModel}
     */
    build() {
        const ret = wasm.wasmcpuweightbuilder_build(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmCpuModel.__wrap(ret[0]);
    }
    /**
     * Construct a streaming CPU weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
     * @param {string} mlc_chat_config_json
     * @returns {WasmCpuWeightBuilder}
     */
    static from_mlc(mlc_chat_config_json) {
        const ptr0 = passStringToWasm0(mlc_chat_config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmcpuweightbuilder_from_mlc(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmCpuWeightBuilder.__wrap(ret[0]);
    }
    /**
     * @param {string} config_json
     * @param {string | null} [weight_dtype]
     */
    constructor(config_json, weight_dtype) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(weight_dtype) ? 0 : passStringToWasm0(weight_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmcpuweightbuilder_new(ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WasmCpuWeightBuilderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) WasmCpuWeightBuilder.prototype[Symbol.dispose] = WasmCpuWeightBuilder.prototype.free;

/**
 * Shared WebGPU device & adapter context for browser `melatonin`.
 */
export class WasmGpuContext {
    static __wrap(ptr) {
        const obj = Object.create(WasmGpuContext.prototype);
        obj.__wbg_ptr = ptr;
        WasmGpuContextFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmGpuContextFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmgpucontext_free(ptr, 0);
    }
    /**
     * @returns {string}
     */
    adapter_name() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.wasmgpucontext_adapter_name(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * Explicitly destroy the underlying WebGPU device (triggers `wait_device_lost`).
     */
    destroy() {
        wasm.wasmgpucontext_destroy(this.__wbg_ptr);
    }
    /**
     * @returns {any}
     */
    device_lost_info() {
        const ret = wasm.wasmgpucontext_device_lost_info(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @returns {boolean}
     */
    has_shader_f16() {
        const ret = wasm.wasmgpucontext_has_shader_f16(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {boolean}
     */
    has_subgroups() {
        const ret = wasm.wasmgpucontext_has_subgroups(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Request a WebGPU adapter and device (`navigator.gpu`).
     * @returns {Promise<WasmGpuContext>}
     */
    static init() {
        const ret = wasm.wasmgpucontext_init();
        return ret;
    }
    /**
     * @returns {boolean}
     */
    is_device_lost() {
        const ret = wasm.wasmgpucontext_is_device_lost(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {string | undefined}
     */
    last_oom_error() {
        const ret = wasm.wasmgpucontext_last_oom_error(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * @returns {number}
     */
    max_buffer_size() {
        const ret = wasm.wasmgpucontext_max_buffer_size(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    max_storage_buffer_binding_size() {
        const ret = wasm.wasmgpucontext_max_storage_buffer_binding_size(this.__wbg_ptr);
        return ret;
    }
    /**
     * Dispatch a standalone `CustomWgsl` compute shader on a `[rows, dim]` or `[batch, seq_len, dim]`
     * float32 buffer without loading a model, returning `{ data: Float32Array, shape: number[], state: Float32Array | null }`.
     * @param {string} source
     * @param {Float32Array | number[]} data
     * @param {Uint32Array | number[]} shape
     * @param {string | null} [entry_point]
     * @param {Float32Array | null} [params]
     * @param {Uint32Array | null} [uniforms]
     * @param {Float32Array | null} [state]
     * @param {string | null} [positions_json]
     * @param {string | null} [workgroups_json]
     * @param {number | null} [pos_offset]
     * @param {string | null} [phase]
     * @param {number | null} [step]
     * @param {boolean | null} [cold]
     * @returns {Promise<any>}
     */
    run_custom_wgsl(source, data, shape, entry_point, params, uniforms, state, positions_json, workgroups_json, pos_offset, phase, step, cold) {
        const val8 = +(isLikeNone(pos_offset) ? Number.MAX_SAFE_INTEGER : (pos_offset) >>> 0);
        const val9 = +(isLikeNone(step) ? Number.MAX_SAFE_INTEGER : (step) >>> 0);
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, ptr6, len6;
        try {
            ptr0 = passStringToWasm0(source, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(entry_point) ? 0 : passStringToWasm0(entry_point, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(positions_json) ? 0 : passStringToWasm0(positions_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
            ptr5 = isLikeNone(workgroups_json) ? 0 : passStringToWasm0(workgroups_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len5 = WASM_VECTOR_LEN;
            ptr6 = isLikeNone(phase) ? 0 : passStringToWasm0(phase, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len6 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr6) { wasm.__wbindgen_free(ptr6, len6 * 1, 1); }
            if (ptr5) { wasm.__wbindgen_free(ptr5, len5 * 1, 1); }
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmgpucontext_run_custom_wgsl(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, isLikeNone(params) ? 0 : addToExternrefTable0(params), isLikeNone(uniforms) ? 0 : addToExternrefTable0(uniforms), isLikeNone(state) ? 0 : addToExternrefTable0(state), ptr4, len4, ptr5, len5, val8, ptr6, len6, val9, isLikeNone(cold) ? 0xFFFFFF : cold ? 1 : 0);
        return ret;
    }
    /**
     * @returns {number}
     */
    runtime_subgroup_size() {
        const ret = wasm.wasmgpucontext_runtime_subgroup_size(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Resolves once the GPU has done all it was given so far.
     * @returns {Promise<void>}
     */
    settled() {
        const ret = wasm.wasmgpucontext_settled(this.__wbg_ptr);
        return ret;
    }
    /**
     * The pending out-of-memory message, cleared so it is reported once.
     * @returns {string | undefined}
     */
    take_last_oom_error() {
        const ret = wasm.wasmgpucontext_take_last_oom_error(this.__wbg_ptr);
        let v1;
        if (ret[0] !== 0) {
            v1 = getStringFromWasm0(ret[0], ret[1]);
            wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        }
        return v1;
    }
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
     * presence/frequency penalties and additive logit bias.
     * @param {Float32Array | number[]} logits
     * @param {number} k
     * @param {Uint32Array | null | undefined} bias_ids
     * @param {Float32Array | null | undefined} bias_vals
     * @param {number} presence
     * @param {number} frequency
     * @param {Uint32Array | null} [pen_ids]
     * @param {Uint32Array | null} [pen_counts]
     * @returns {Promise<any>}
     */
    top_k_logits(logits, k, bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts) {
        const val2 = +k;
        const val3 = +presence;
        const val4 = +frequency;
        const ptr0 = passArrayF32ToWasm0(logits, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmgpucontext_top_k_logits(this.__wbg_ptr, ptr0, len0, val2, isLikeNone(bias_ids) ? 0 : addToExternrefTable0(bias_ids), isLikeNone(bias_vals) ? 0 : addToExternrefTable0(bias_vals), val3, val4, isLikeNone(pen_ids) ? 0 : addToExternrefTable0(pen_ids), isLikeNone(pen_counts) ? 0 : addToExternrefTable0(pen_counts));
        return ret;
    }
    /**
     * Resolves with `{ reason, message }` when the underlying WebGPU device is lost.
     * @returns {Promise<any>}
     */
    wait_device_lost() {
        const ret = wasm.wasmgpucontext_wait_device_lost(this.__wbg_ptr);
        return ret;
    }
    /**
     * Resolves with the next uncaptured WebGPU out-of-memory error message, or `undefined` if lost.
     * @returns {Promise<string | undefined>}
     */
    wait_next_oom() {
        const ret = wasm.wasmgpucontext_wait_next_oom(this.__wbg_ptr);
        return ret;
    }
}
if (Symbol.dispose) WasmGpuContext.prototype[Symbol.dispose] = WasmGpuContext.prototype.free;

export class WasmLensBundle {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmLensBundleFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmlensbundle_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    d_model() {
        const ret = wasm.wasmlensbundle_d_model(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {WasmVocabGram}
     */
    embed_gram_builder() {
        const ret = wasm.wasmlensbundle_embed_gram_builder(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmVocabGram.__wrap(ret[0]);
    }
    /**
     * [`Self::matrix`] in `LensMatrix` orientation.
     * @param {string} kind
     * @param {string} point
     * @param {number} layer
     * @param {Float64Array | number[] | null} [gram]
     * @returns {Float32Array}
     */
    lens_matrix_data(kind, point, layer, gram) {
        const val4 = +layer;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(kind, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(point, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(gram) ? 0 : passArrayF64ToWasm0(gram, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmlensbundle_lens_matrix_data(this.__wbg_ptr, ptr0, len0, ptr1, len1, val4, ptr2, len2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v5 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v5;
    }
    /**
     * @param {string} kind
     * @param {string} point
     * @param {number} layer
     * @param {Float64Array | number[] | null} [gram]
     * @returns {Float32Array}
     */
    matrix(kind, point, layer, gram) {
        const val4 = +layer;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(kind, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(point, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(gram) ? 0 : passArrayF64ToWasm0(gram, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 8, 8); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmlensbundle_matrix(this.__wbg_ptr, ptr0, len0, ptr1, len1, val4, ptr2, len2);
        if (ret[3]) {
            throw takeFromExternrefTable0(ret[2]);
        }
        var v5 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v5;
    }
    /**
     * @returns {string}
     */
    meta_json() {
        let deferred2_0;
        let deferred2_1;
        try {
            const ret = wasm.wasmlensbundle_meta_json(this.__wbg_ptr);
            var ptr1 = ret[0];
            var len1 = ret[1];
            if (ret[3]) {
                ptr1 = 0; len1 = 0;
                throw takeFromExternrefTable0(ret[2]);
            }
            deferred2_0 = ptr1;
            deferred2_1 = len1;
            return getStringFromWasm0(ptr1, len1);
        } finally {
            wasm.__wbindgen_free(deferred2_0, deferred2_1, 1);
        }
    }
    /**
     * @returns {number}
     */
    n_layers() {
        const ret = wasm.wasmlensbundle_n_layers(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {Uint8Array | number[]} bytes
     */
    constructor(bytes) {
        const ptr0 = passArray8ToWasm0(bytes, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmlensbundle_new(ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WasmLensBundleFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @returns {WasmVocabGram}
     */
    readout_gram_builder() {
        const ret = wasm.wasmlensbundle_readout_gram_builder(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmVocabGram.__wrap(ret[0]);
    }
}
if (Symbol.dispose) WasmLensBundle.prototype[Symbol.dispose] = WasmLensBundle.prototype.free;

/**
 * GPU-resident `[d_model, d_model]` or stacked `[num_layers, d_model, d_model]` lens projection matrix.
 */
export class WasmLensMatrix {
    static __wrap(ptr) {
        const obj = Object.create(WasmLensMatrix.prototype);
        obj.__wbg_ptr = ptr;
        WasmLensMatrixFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmLensMatrixFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmlensmatrix_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    byte_size() {
        const ret = wasm.wasmlensmatrix_byte_size(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    d_model() {
        const ret = wasm.wasmlensmatrix_d_model(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    num_layers() {
        const ret = wasm.wasmlensmatrix_num_layers(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) WasmLensMatrix.prototype[Symbol.dispose] = WasmLensMatrix.prototype.free;

/**
 * Ordered list of optional GPU-resident lens matrices passed to `lens_read_layers` (one per
 * row) and `lens_transport` (one per block of rows).
 */
export class WasmLensMatrixList {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmLensMatrixListFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmlensmatrixlist_free(ptr, 0);
    }
    constructor() {
        const ret = wasm.wasmlensmatrixlist_new();
        this.__wbg_ptr = ret;
        WasmLensMatrixListFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {WasmLensMatrix} matrix
     * @param {number} layer
     */
    push(matrix, layer) {
        _assertClass(matrix, WasmLensMatrix);
        const ret = wasm.wasmlensmatrixlist_push(this.__wbg_ptr, matrix.__wbg_ptr, layer);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    push_identity() {
        wasm.wasmlensmatrixlist_push_identity(this.__wbg_ptr);
    }
}
if (Symbol.dispose) WasmLensMatrixList.prototype[Symbol.dispose] = WasmLensMatrixList.prototype.free;

/**
 * Loaded WebGPU interpretability model in the browser.
 */
export class WasmModel {
    static __wrap(ptr) {
        const obj = Object.create(WasmModel.prototype);
        obj.__wbg_ptr = ptr;
        WasmModelFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmModelFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmmodel_free(ptr, 0);
    }
    /**
     * @param {Float32Array | number[]} data
     * @returns {WasmLensMatrix}
     */
    create_lens_matrix(data) {
        const ptr0 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_create_lens_matrix(this.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmLensMatrix.__wrap(ret[0]);
    }
    /**
     * @param {number} d_model
     * @param {number} n_features
     * @param {Float32Array | number[]} w_enc
     * @param {Float32Array | number[]} b_enc
     * @param {Float32Array | null | undefined} w_dec
     * @param {Float32Array | null | undefined} b_dec
     * @param {Float32Array | null | undefined} threshold
     * @param {Float32Array | null | undefined} max_act
     * @param {boolean} subtract_b_dec
     * @returns {WasmSae}
     */
    create_sae(d_model, n_features, w_enc, b_enc, w_dec, b_dec, threshold, max_act, subtract_b_dec) {
        const val3 = +d_model;
        const val4 = +n_features;
        const val5 = +subtract_b_dec;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(w_enc, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(b_enc, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_create_sae(this.__wbg_ptr, val3, val4, ptr0, len0, ptr1, len1, isLikeNone(w_dec) ? 0 : addToExternrefTable0(w_dec), isLikeNone(b_dec) ? 0 : addToExternrefTable0(b_dec), isLikeNone(threshold) ? 0 : addToExternrefTable0(threshold), isLikeNone(max_act) ? 0 : addToExternrefTable0(max_act), val5);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmSae.__wrap(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} token_ids
     * @returns {Promise<Float32Array>}
     */
    embed_rows(token_ids) {
        const ptr0 = passArray32ToWasm0(token_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_embed_rows(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * Run a stateless forward pass asynchronously on WebGPU.
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @param {string | null} [logits_mode]
     * @returns {Promise<any>}
     */
    forward(tokens, batch_size, hooks_json, hook_buffers, logits_mode) {
        const val4 = +batch_size;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward(this.__wbg_ptr, ptr0, len0, val4, ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers), ptr2, len2);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {WasmPreparedHookProgram} prepared
     * @param {string | null} [logits_mode]
     * @returns {Promise<any>}
     */
    forward_prepared(tokens, batch_size, prepared, logits_mode) {
        _assertClass(prepared, WasmPreparedHookProgram);
        const val3 = +batch_size;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward_prepared(this.__wbg_ptr, ptr0, len0, val3, prepared.__wbg_ptr, ptr1, len1);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {WasmSession} session
     * @param {WasmPreparedHookProgram} prepared
     * @param {string | null} [logits_mode]
     * @returns {Promise<any>}
     */
    forward_prepared_with_session(tokens, batch_size, session, prepared, logits_mode) {
        _assertClass(session, WasmSession);
        _assertClass(prepared, WasmPreparedHookProgram);
        const val3 = +batch_size;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward_prepared_with_session(this.__wbg_ptr, ptr0, len0, val3, session.__wbg_ptr, prepared.__wbg_ptr, ptr1, len1);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} k
     * @param {Uint32Array | null | undefined} bias_ids
     * @param {Float32Array | null | undefined} bias_vals
     * @param {number} presence
     * @param {number} frequency
     * @param {Uint32Array | null} [pen_ids]
     * @param {Uint32Array | null} [pen_counts]
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {Promise<any>}
     */
    forward_top_k(tokens, k, bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts, hooks_json, hook_buffers) {
        const val3 = +k;
        const val4 = +presence;
        const val5 = +frequency;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward_top_k(this.__wbg_ptr, ptr0, len0, val3, isLikeNone(bias_ids) ? 0 : addToExternrefTable0(bias_ids), isLikeNone(bias_vals) ? 0 : addToExternrefTable0(bias_vals), val4, val5, isLikeNone(pen_ids) ? 0 : addToExternrefTable0(pen_ids), isLikeNone(pen_counts) ? 0 : addToExternrefTable0(pen_counts), ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {WasmSession} session
     * @param {WasmPreparedHookProgram} prepared
     * @param {number} k
     * @param {Uint32Array | null | undefined} bias_ids
     * @param {Float32Array | null | undefined} bias_vals
     * @param {number} presence
     * @param {number} frequency
     * @param {Uint32Array | null} [pen_ids]
     * @param {Uint32Array | null} [pen_counts]
     * @returns {Promise<any>}
     */
    forward_top_k_prepared_with_session(tokens, session, prepared, k, bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts) {
        _assertClass(session, WasmSession);
        _assertClass(prepared, WasmPreparedHookProgram);
        const val2 = +k;
        const val3 = +presence;
        const val4 = +frequency;
        const ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_forward_top_k_prepared_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, prepared.__wbg_ptr, val2, isLikeNone(bias_ids) ? 0 : addToExternrefTable0(bias_ids), isLikeNone(bias_vals) ? 0 : addToExternrefTable0(bias_vals), val3, val4, isLikeNone(pen_ids) ? 0 : addToExternrefTable0(pen_ids), isLikeNone(pen_counts) ? 0 : addToExternrefTable0(pen_counts));
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {WasmSession} session
     * @param {number} k
     * @param {Uint32Array | null | undefined} bias_ids
     * @param {Float32Array | null | undefined} bias_vals
     * @param {number} presence
     * @param {number} frequency
     * @param {Uint32Array | null} [pen_ids]
     * @param {Uint32Array | null} [pen_counts]
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {Promise<any>}
     */
    forward_top_k_with_session(tokens, session, k, bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts, hooks_json, hook_buffers) {
        _assertClass(session, WasmSession);
        const val3 = +k;
        const val4 = +presence;
        const val5 = +frequency;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward_top_k_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, val3, isLikeNone(bias_ids) ? 0 : addToExternrefTable0(bias_ids), isLikeNone(bias_vals) ? 0 : addToExternrefTable0(bias_vals), val4, val5, isLikeNone(pen_ids) ? 0 : addToExternrefTable0(pen_ids), isLikeNone(pen_counts) ? 0 : addToExternrefTable0(pen_counts), ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        return ret;
    }
    /**
     * Run a stateful forward pass using a persistent KV/recurrent `WasmSession`.
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {WasmSession} session
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @param {string | null} [logits_mode]
     * @returns {Promise<any>}
     */
    forward_with_session(tokens, batch_size, session, hooks_json, hook_buffers, logits_mode) {
        _assertClass(session, WasmSession);
        const val4 = +batch_size;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = isLikeNone(logits_mode) ? 0 : passStringToWasm0(logits_mode, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_forward_with_session(this.__wbg_ptr, ptr0, len0, val4, session.__wbg_ptr, ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers), ptr2, len2);
        return ret;
    }
    /**
     * Load directly from in-memory safetensors shard `Uint8Array`s (convenient for small models/tests).
     * @param {WasmGpuContext} ctx
     * @param {string} config_json
     * @param {Array<any>} shards
     * @param {string | null} [weight_dtype]
     * @returns {WasmModel}
     */
    static from_safetensors(ctx, config_json, shards, weight_dtype) {
        _assertClass(ctx, WasmGpuContext);
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(weight_dtype) ? 0 : passStringToWasm0(weight_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmmodel_from_safetensors(ctx.__wbg_ptr, ptr0, len0, shards, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmModel.__wrap(ret[0]);
    }
    /**
     * High-throughput zero-interpretability generation (always uses fused fast path and
     * GPU-autonomous multi-step greedy batching when `temperature <= 0`).
     * @param {Uint32Array | number[]} prompt
     * @param {number} max_new_tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {Uint32Array | null} [eos_token_ids]
     * @param {Function | null} [on_token]
     * @returns {Promise<Uint32Array>}
     */
    generate_fast(prompt, max_new_tokens, temperature, top_k, top_p, seed, eos_token_ids, on_token) {
        const val2 = +max_new_tokens;
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_generate_fast(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5, val6, isLikeNone(eos_token_ids) ? 0 : addToExternrefTable0(eos_token_ids), isLikeNone(on_token) ? 0 : addToExternrefTable0(on_token));
        return ret;
    }
    /**
     * High-throughput zero-interpretability generation using a persistent `WasmSession`.
     * @param {Uint32Array | number[]} prompt
     * @param {WasmSession} session
     * @param {number} max_new_tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {Uint32Array | null} [eos_token_ids]
     * @param {Function | null} [on_token]
     * @returns {Promise<Uint32Array>}
     */
    generate_fast_with_session(prompt, session, max_new_tokens, temperature, top_k, top_p, seed, eos_token_ids, on_token) {
        _assertClass(session, WasmSession);
        const val2 = +max_new_tokens;
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_generate_fast_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, val2, val3, val4, val5, val6, isLikeNone(eos_token_ids) ? 0 : addToExternrefTable0(eos_token_ids), isLikeNone(on_token) ? 0 : addToExternrefTable0(on_token));
        return ret;
    }
    /**
     * Prefill `prompt` and decode `max_new_tokens` greedily on WebGPU.
     * @param {Uint32Array | number[]} prompt
     * @param {number} max_new_tokens
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {Promise<Uint32Array>}
     */
    generate_greedy(prompt, max_new_tokens, hooks_json, hook_buffers) {
        const val3 = +max_new_tokens;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(prompt, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_generate_greedy(this.__wbg_ptr, ptr0, len0, val3, ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        return ret;
    }
    /**
     * @param {number} layer
     * @param {Uint32Array | number[]} head_ids
     * @returns {Promise<any>}
     */
    head_weights(layer, head_ids) {
        const val2 = +layer;
        const ptr0 = passArray32ToWasm0(head_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_head_weights(this.__wbg_ptr, val2, ptr0, len0);
        return ret;
    }
    /**
     * Dots of `vectors [m, hidden_size]` with the write vectors of `head_ids` at `layer` (each
     * head's `head_dim` columns of `o_proj`), computed on the GPU: `[m, head_ids.len() · head_dim]`.
     * @param {number} layer
     * @param {Float32Array | number[]} vectors
     * @param {Uint32Array | number[]} head_ids
     * @returns {Promise<Float32Array>}
     */
    head_write_dots(layer, vectors, head_ids) {
        const val3 = +layer;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(head_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_head_write_dots(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1);
        return ret;
    }
    /**
     * @param {number} layer
     * @param {Float32Array | number[] | null | undefined} gamma
     * @param {boolean} centred
     * @returns {Promise<Float32Array>}
     */
    head_write_grams(layer, gamma, centred) {
        const val2 = +layer;
        const val3 = +centred;
        var ptr0 = isLikeNone(gamma) ? 0 : passArrayF32ToWasm0(gamma, wasm.__wbindgen_malloc);
        var len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_head_write_grams(this.__wbg_ptr, val2, ptr0, len0, val3);
        return ret;
    }
    /**
     * @returns {any}
     */
    info() {
        const ret = wasm.wasmmodel_info(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Whether the zero-interpretability fast path is currently enabled.
     * @returns {boolean}
     */
    is_fast_path() {
        const ret = wasm.wasmmodel_is_fast_path(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @param {Float32Array | number[]} vectors
     * @param {number} n_rows
     * @param {Float32Array | null | undefined} lens_matrix
     * @param {number} top_k
     * @param {Uint32Array | number[]} probe_token_ids
     * @returns {Promise<any>}
     */
    lens_read(vectors, n_rows, lens_matrix, top_k, probe_token_ids) {
        const val3 = +n_rows;
        const val4 = +top_k;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(probe_token_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_lens_read(this.__wbg_ptr, ptr0, len0, val3, isLikeNone(lens_matrix) ? 0 : addToExternrefTable0(lens_matrix), val4, ptr1, len1);
        return ret;
    }
    /**
     * @param {Float32Array | number[]} vectors
     * @param {number} n_layers
     * @param {WasmLensMatrixList | null | undefined} lens_matrices
     * @param {number} top_k
     * @param {Uint32Array | number[]} probe_token_ids
     * @param {number | null} [aggregate_top_w]
     * @param {Uint32Array | number[] | null} [row_token_ids]
     * @returns {Promise<any>}
     */
    lens_read_layers(vectors, n_layers, lens_matrices, top_k, probe_token_ids, aggregate_top_w, row_token_ids) {
        const val5 = +n_layers;
        const val6 = +top_k;
        const val7 = +(isLikeNone(aggregate_top_w) ? Number.MAX_SAFE_INTEGER : (aggregate_top_w) >>> 0);
        let ptr0, len0, ptr1 = 0, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            if (!isLikeNone(lens_matrices)) {
                _assertClass(lens_matrices, WasmLensMatrixList);
                ptr1 = lens_matrices.__destroy_into_raw();
            }
            ptr2 = passArray32ToWasm0(probe_token_ids, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = isLikeNone(row_token_ids) ? 0 : passArray32ToWasm0(row_token_ids, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) wasm.__wbg_wasmlensmatrixlist_free(ptr1, 1);
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_lens_read_layers(this.__wbg_ptr, ptr0, len0, val5, ptr1, val6, ptr2, len2, val7, ptr3, len3);
        return ret;
    }
    /**
     * @param {Float32Array | number[]} vectors
     * @param {number} n_rows
     * @param {WasmLensMatrix} lens_matrix
     * @param {number} layer
     * @param {number} top_k
     * @param {Uint32Array | number[]} probe_token_ids
     * @returns {Promise<any>}
     */
    lens_read_with_matrix(vectors, n_rows, lens_matrix, layer, top_k, probe_token_ids) {
        _assertClass(lens_matrix, WasmLensMatrix);
        const val3 = +n_rows;
        const val4 = +layer;
        const val5 = +top_k;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(probe_token_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_lens_read_with_matrix(this.__wbg_ptr, ptr0, len0, val3, lens_matrix.__wbg_ptr, val4, val5, ptr1, len1);
        return ret;
    }
    /**
     * Rows through resident lens matrices, one entry of `lens_matrices` per block of rows
     * (`vectors [c, m, hidden_size]`; an identity entry passes its rows through): `x @ M`, or
     * with `transpose` `x @ Mᵀ`, in one GPU submission → `[c, m, hidden_size]`.
     * @param {Float32Array | number[]} vectors
     * @param {WasmLensMatrixList} lens_matrices
     * @param {boolean} transpose
     * @returns {Promise<Float32Array>}
     */
    lens_transport(vectors, lens_matrices, transpose) {
        const val3 = +transpose;
        let ptr0, len0, ptr1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            _assertClass(lens_matrices, WasmLensMatrixList);
            ptr1 = lens_matrices.__destroy_into_raw();
        } catch (e) {
            if (ptr1) wasm.__wbg_wasmlensmatrixlist_free(ptr1, 1);
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_lens_transport(this.__wbg_ptr, ptr0, len0, ptr1, val3);
        return ret;
    }
    /**
     * @returns {any}
     */
    memory_stats() {
        const ret = wasm.wasmmodel_memory_stats(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * @param {WasmSession} session
     * @returns {any}
     */
    memory_stats_with_session(session) {
        _assertClass(session, WasmSession);
        const ret = wasm.wasmmodel_memory_stats_with_session(this.__wbg_ptr, session.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Dots of `vectors [m, hidden_size]` with the read rows of `neuron_ids` at `layer` (the gate
     * and up rows, or an ungated MLP's up rows), computed on the GPU: `[parts, m,
     * neuron_ids.len()]`. A row is taken times `gain [hidden_size]` (none when empty), less its
     * mean when `centred` and at unit length when `unit`.
     * @param {number} layer
     * @param {Float32Array | number[]} vectors
     * @param {Uint32Array | number[]} neuron_ids
     * @param {Float32Array | number[]} gain
     * @param {boolean} centred
     * @param {boolean} unit
     * @returns {Promise<Float32Array>}
     */
    neuron_read_dots(layer, vectors, neuron_ids, gain, centred, unit) {
        const val4 = +layer;
        const val5 = +centred;
        const val6 = +unit;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(neuron_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF32ToWasm0(gain, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_neuron_read_dots(this.__wbg_ptr, val4, ptr0, len0, ptr1, len1, ptr2, len2, val5, val6);
        return ret;
    }
    /**
     * @param {number} layer
     * @param {Uint32Array | number[]} neuron_ids
     * @returns {Promise<any>}
     */
    neuron_weights(layer, neuron_ids) {
        const val2 = +layer;
        const ptr0 = passArray32ToWasm0(neuron_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_neuron_weights(this.__wbg_ptr, val2, ptr0, len0);
        return ret;
    }
    /**
     * Dots of `vectors [m, hidden_size]` with the write vectors of `neuron_ids` at `layer`
     * (columns of `down_proj`), computed on the GPU: `[m, neuron_ids.len()]`.
     * @param {number} layer
     * @param {Float32Array | number[]} vectors
     * @param {Uint32Array | number[]} neuron_ids
     * @returns {Promise<Float32Array>}
     */
    neuron_write_dots(layer, vectors, neuron_ids) {
        const val3 = +layer;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(neuron_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_neuron_write_dots(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1);
        return ret;
    }
    /**
     * @param {number} max_seq
     * @returns {WasmSession}
     */
    new_session(max_seq) {
        const ret = wasm.wasmmodel_new_session(this.__wbg_ptr, max_seq);
        return WasmSession.__wrap(ret);
    }
    /**
     * List canonical norm site names available on this model for `norm_weights`.
     * @returns {any}
     */
    norm_sites() {
        const ret = wasm.wasmmodel_norm_sites(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Read effective f32 norm gain (and optional LayerNorm bias) for `site` exactly as applied in forward.
     * @param {string} site
     * @returns {Promise<any>}
     */
    norm_weights(site) {
        const ptr0 = passStringToWasm0(site, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_norm_weights(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * @param {number} layer
     * @param {Uint32Array | number[]} unit_ids
     * @returns {Promise<any>}
     */
    ov_weights(layer, unit_ids) {
        const val2 = +layer;
        const ptr0 = passArray32ToWasm0(unit_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_ov_weights(this.__wbg_ptr, val2, ptr0, len0);
        return ret;
    }
    /**
     * @param {number} layer
     * @param {Float32Array | number[]} vectors
     * @param {Uint32Array | number[]} unit_ids
     * @returns {Promise<Float32Array>}
     */
    ov_write_dots(layer, vectors, unit_ids) {
        const val3 = +layer;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(unit_ids, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_ov_write_dots(this.__wbg_ptr, val3, ptr0, len0, ptr1, len1);
        return ret;
    }
    /**
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {WasmPreparedHookProgram}
     */
    prepare_hooks(hooks_json, hook_buffers) {
        var ptr0 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        var len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_prepare_hooks(this.__wbg_ptr, ptr0, len0, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmPreparedHookProgram.__wrap(ret[0]);
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} batch_size
     * @param {number} layer
     * @param {Uint32Array | number[]} heads
     * @param {Uint32Array | number[]} positions
     * @returns {Promise<any>}
     */
    read_attn_rows(tokens, batch_size, layer, heads, positions) {
        const val4 = +batch_size;
        const val5 = +layer;
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray32ToWasm0(heads, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(positions, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_read_attn_rows(this.__wbg_ptr, ptr0, len0, val4, val5, ptr1, len1, ptr2, len2);
        return ret;
    }
    reset_pool_peak() {
        wasm.wasmmodel_reset_pool_peak(this.__wbg_ptr);
    }
    /**
     * @param {Float32Array | number[]} vectors
     * @param {number} n_rows
     * @param {Float32Array | number[]} mean_e
     * @param {Float32Array | null | undefined} k_matrix
     * @param {Float32Array | null | undefined} neutral_mean
     * @param {Float32Array | null | undefined} cov_e
     * @param {Float32Array | null | undefined} var_u
     * @param {Uint32Array | number[]} mask_ids
     * @param {number} top_k
     * @param {Uint32Array | number[]} probe_token_ids
     * @param {Uint32Array | number[] | null} [row_token_ids]
     * @returns {Promise<any>}
     */
    s_lens_footprint(vectors, n_rows, mean_e, k_matrix, neutral_mean, cov_e, var_u, mask_ids, top_k, probe_token_ids, row_token_ids) {
        const val6 = +n_rows;
        const val7 = +top_k;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(mean_e, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(mask_ids, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray32ToWasm0(probe_token_ids, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(row_token_ids) ? 0 : passArray32ToWasm0(row_token_ids, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_s_lens_footprint(this.__wbg_ptr, ptr0, len0, val6, ptr1, len1, isLikeNone(k_matrix) ? 0 : addToExternrefTable0(k_matrix), isLikeNone(neutral_mean) ? 0 : addToExternrefTable0(neutral_mean), isLikeNone(cov_e) ? 0 : addToExternrefTable0(cov_e), isLikeNone(var_u) ? 0 : addToExternrefTable0(var_u), ptr2, len2, val7, ptr3, len3, ptr4, len4);
        return ret;
    }
    /**
     * @param {Float32Array | number[]} vectors
     * @param {number} n_rows
     * @param {Float32Array | number[]} mean_e
     * @param {WasmLensMatrix} k_matrix
     * @param {number} layer
     * @param {Float32Array | null | undefined} neutral_mean
     * @param {Float32Array | null | undefined} cov_e
     * @param {Float32Array | null | undefined} var_u
     * @param {Uint32Array | number[]} mask_ids
     * @param {number} top_k
     * @param {Uint32Array | number[]} probe_token_ids
     * @param {Uint32Array | number[] | null} [row_token_ids]
     * @returns {Promise<any>}
     */
    s_lens_footprint_with_matrix(vectors, n_rows, mean_e, k_matrix, layer, neutral_mean, cov_e, var_u, mask_ids, top_k, probe_token_ids, row_token_ids) {
        _assertClass(k_matrix, WasmLensMatrix);
        const val6 = +n_rows;
        const val7 = +layer;
        const val8 = +top_k;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArrayF32ToWasm0(vectors, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(mean_e, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(mask_ids, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray32ToWasm0(probe_token_ids, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = isLikeNone(row_token_ids) ? 0 : passArray32ToWasm0(row_token_ids, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_s_lens_footprint_with_matrix(this.__wbg_ptr, ptr0, len0, val6, ptr1, len1, k_matrix.__wbg_ptr, val7, isLikeNone(neutral_mean) ? 0 : addToExternrefTable0(neutral_mean), isLikeNone(cov_e) ? 0 : addToExternrefTable0(cov_e), isLikeNone(var_u) ? 0 : addToExternrefTable0(var_u), ptr2, len2, val8, ptr3, len3, ptr4, len4);
        return ret;
    }
    /**
     * @param {WasmSae} sae
     * @param {Float32Array | number[]} acts
     * @param {number} n_rows
     * @returns {Promise<Float32Array>}
     */
    sae_decode(sae, acts, n_rows) {
        _assertClass(sae, WasmSae);
        const val2 = +n_rows;
        const ptr0 = passArrayF32ToWasm0(acts, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_sae_decode(this.__wbg_ptr, sae.__wbg_ptr, ptr0, len0, val2);
        return ret;
    }
    /**
     * @param {WasmSae} sae
     * @param {Float32Array | number[]} x
     * @param {number} n_rows
     * @returns {Promise<Float32Array>}
     */
    sae_encode(sae, x, n_rows) {
        _assertClass(sae, WasmSae);
        const val2 = +n_rows;
        const ptr0 = passArrayF32ToWasm0(x, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_sae_encode(this.__wbg_ptr, sae.__wbg_ptr, ptr0, len0, val2);
        return ret;
    }
    /**
     * @param {WasmSae} sae
     * @param {Float32Array | number[]} x
     * @param {number} n_rows
     * @param {number} top_k
     * @returns {Promise<any>}
     */
    sae_encode_topk(sae, x, n_rows, top_k) {
        _assertClass(sae, WasmSae);
        const val2 = +n_rows;
        const val3 = +top_k;
        const ptr0 = passArrayF32ToWasm0(x, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_sae_encode_topk(this.__wbg_ptr, sae.__wbg_ptr, ptr0, len0, val2, val3);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {number} return_top_k
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {Promise<any>}
     */
    sample_next(tokens, temperature, top_k, top_p, seed, return_top_k, hooks_json, hook_buffers) {
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const val7 = +return_top_k;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_sample_next(this.__wbg_ptr, ptr0, len0, val3, val4, val5, val6, val7, ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {WasmSession} session
     * @param {WasmPreparedHookProgram} prepared
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {number} return_top_k
     * @returns {Promise<any>}
     */
    sample_next_prepared_with_session(tokens, session, prepared, temperature, top_k, top_p, seed, return_top_k) {
        _assertClass(session, WasmSession);
        _assertClass(prepared, WasmPreparedHookProgram);
        const val2 = +temperature;
        const val3 = +top_k;
        const val4 = +top_p;
        const val5 = +seed;
        const val6 = +return_top_k;
        const ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_sample_next_prepared_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, prepared.__wbg_ptr, val2, val3, val4, val5, val6);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} tokens
     * @param {WasmSession} session
     * @param {number} temperature
     * @param {number} top_k
     * @param {number} top_p
     * @param {number} seed
     * @param {number} return_top_k
     * @param {string | null} [hooks_json]
     * @param {Array<any> | null} [hook_buffers]
     * @returns {Promise<any>}
     */
    sample_next_with_session(tokens, session, temperature, top_k, top_p, seed, return_top_k, hooks_json, hook_buffers) {
        _assertClass(session, WasmSession);
        const val3 = +temperature;
        const val4 = +top_k;
        const val5 = +top_p;
        const val6 = +seed;
        const val7 = +return_top_k;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray32ToWasm0(tokens, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(hooks_json) ? 0 : passStringToWasm0(hooks_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_sample_next_with_session(this.__wbg_ptr, ptr0, len0, session.__wbg_ptr, val3, val4, val5, val6, val7, ptr1, len1, isLikeNone(hook_buffers) ? 0 : addToExternrefTable0(hook_buffers));
        return ret;
    }
    /**
     * Enable or disable the zero-interpretability fast path on this model.
     * @param {boolean} enabled
     */
    set_fast_path(enabled) {
        wasm.wasmmodel_set_fast_path(this.__wbg_ptr, enabled);
    }
    /**
     * @returns {Array<any>}
     */
    site_names() {
        const ret = wasm.wasmmodel_site_names(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {any}
     */
    sites() {
        const ret = wasm.wasmmodel_sites(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
    /**
     * Exact device-side top-K selection over a `[V]` float32 logits row, with optional sparse
     * presence/frequency penalties and additive logit bias.
     * @param {Float32Array | number[]} logits
     * @param {number} k
     * @param {Uint32Array | null | undefined} bias_ids
     * @param {Float32Array | null | undefined} bias_vals
     * @param {number} presence
     * @param {number} frequency
     * @param {Uint32Array | null} [pen_ids]
     * @param {Uint32Array | null} [pen_counts]
     * @returns {Promise<any>}
     */
    top_k_logits(logits, k, bias_ids, bias_vals, presence, frequency, pen_ids, pen_counts) {
        const val2 = +k;
        const val3 = +presence;
        const val4 = +frequency;
        const ptr0 = passArrayF32ToWasm0(logits, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_top_k_logits(this.__wbg_ptr, ptr0, len0, val2, isLikeNone(bias_ids) ? 0 : addToExternrefTable0(bias_ids), isLikeNone(bias_vals) ? 0 : addToExternrefTable0(bias_vals), val3, val4, isLikeNone(pen_ids) ? 0 : addToExternrefTable0(pen_ids), isLikeNone(pen_counts) ? 0 : addToExternrefTable0(pen_counts));
        return ret;
    }
    /**
     * @param {Float32Array | number[]} acts
     * @param {number} n_rows
     * @param {Float32Array | number[]} scale_pos
     * @param {Float32Array | null | undefined} scale_neg
     * @param {number} top_k
     * @returns {Promise<any>}
     */
    top_units(acts, n_rows, scale_pos, scale_neg, top_k) {
        const val3 = +n_rows;
        const val4 = +top_k;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArrayF32ToWasm0(acts, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(scale_pos, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.wasmmodel_top_units(this.__wbg_ptr, ptr0, len0, val3, ptr1, len1, isLikeNone(scale_neg) ? 0 : addToExternrefTable0(scale_neg), val4);
        return ret;
    }
    /**
     * @param {Uint32Array | number[]} token_ids
     * @returns {Promise<Float32Array>}
     */
    unembed_rows(token_ids) {
        const ptr0 = passArray32ToWasm0(token_ids, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmmodel_unembed_rows(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
}
if (Symbol.dispose) WasmModel.prototype[Symbol.dispose] = WasmModel.prototype.free;

/**
 * Pre-uploaded GPU hook program for zero-allocation reuse across decode steps.
 */
export class WasmPreparedHookProgram {
    static __wrap(ptr) {
        const obj = Object.create(WasmPreparedHookProgram.prototype);
        obj.__wbg_ptr = ptr;
        WasmPreparedHookProgramFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmPreparedHookProgramFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmpreparedhookprogram_free(ptr, 0);
    }
    /**
     * @returns {Uint8Array}
     */
    active() {
        const ret = wasm.wasmpreparedhookprogram_active(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    num_actions() {
        const ret = wasm.wasmpreparedhookprogram_num_actions(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    num_preloaded_buffers() {
        const ret = wasm.wasmpreparedhookprogram_num_preloaded_buffers(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} action_id
     * @param {boolean} active
     */
    set_action_active(action_id, active) {
        const ret = wasm.wasmpreparedhookprogram_set_action_active(this.__wbg_ptr, action_id, active);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {Uint8Array | number[]} mask
     */
    set_active(mask) {
        const ptr0 = passArray8ToWasm0(mask, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmpreparedhookprogram_set_active(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {boolean} active
     */
    set_all_active(active) {
        wasm.wasmpreparedhookprogram_set_all_active(this.__wbg_ptr, active);
    }
    /**
     * @returns {any}
     */
    state_slots() {
        const ret = wasm.wasmpreparedhookprogram_state_slots(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return takeFromExternrefTable0(ret[0]);
    }
}
if (Symbol.dispose) WasmPreparedHookProgram.prototype[Symbol.dispose] = WasmPreparedHookProgram.prototype.free;

/**
 * GPU-resident Sparse Autoencoder weights (ReLU or JumpReLU).
 */
export class WasmSae {
    static __wrap(ptr) {
        const obj = Object.create(WasmSae.prototype);
        obj.__wbg_ptr = ptr;
        WasmSaeFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmSaeFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmsae_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    byte_size() {
        const ret = wasm.wasmsae_byte_size(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    d_model() {
        const ret = wasm.wasmsae_d_model(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {boolean}
     */
    has_decoder() {
        const ret = wasm.wasmsae_has_decoder(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    n_features() {
        const ret = wasm.wasmsae_n_features(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) WasmSae.prototype[Symbol.dispose] = WasmSae.prototype.free;

/**
 * Persistent KV / recurrent cache, GPU activation cache, and `StateBank` across prefill & decode.
 */
export class WasmSession {
    static __wrap(ptr) {
        const obj = Object.create(WasmSession.prototype);
        obj.__wbg_ptr = ptr;
        WasmSessionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmSessionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmsession_free(ptr, 0);
    }
    clear_state() {
        wasm.wasmsession_clear_state(this.__wbg_ptr);
    }
    /**
     * @param {string} slot
     * @param {number} length
     */
    create_state_zeros(slot, length) {
        const val2 = +length;
        const ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        wasm.wasmsession_create_state_zeros(this.__wbg_ptr, ptr0, len0, val2);
    }
    /**
     * @param {string} slot
     * @param {number} length
     */
    declare_state(slot, length) {
        const val2 = +length;
        const ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmsession_declare_state(this.__wbg_ptr, ptr0, len0, val2);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {string} slot
     * @returns {Promise<Float32Array>}
     */
    get_state(slot) {
        const ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmsession_get_state(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * @param {string} slot
     * @returns {boolean}
     */
    has_state(slot) {
        const ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmsession_has_state(this.__wbg_ptr, ptr0, len0);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    pos() {
        const ret = wasm.wasmsession_pos(this.__wbg_ptr);
        return ret >>> 0;
    }
    reset() {
        wasm.wasmsession_reset(this.__wbg_ptr);
    }
    /**
     * @param {string} slot
     * @param {Float32Array | number[]} data
     */
    set_state(slot, data) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmsession_set_state(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @returns {number}
     */
    step() {
        const ret = wasm.wasmsession_step(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @param {number} new_len
     */
    truncate(new_len) {
        const ret = wasm.wasmsession_truncate(this.__wbg_ptr, new_len);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * @param {string} slot
     * @param {Float32Array | number[]} data
     */
    write_state(slot, data) {
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(data, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmsession_write_state(this.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    zero_all_state() {
        wasm.wasmsession_zero_all_state(this.__wbg_ptr);
    }
    /**
     * @param {string} slot
     */
    zero_state(slot) {
        const ptr0 = passStringToWasm0(slot, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmsession_zero_state(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) WasmSession.prototype[Symbol.dispose] = WasmSession.prototype.free;

/**
 * A vocabulary Gram fed a block of rows at a time, so the vocabulary matrix is never copied
 * into wasm memory whole.
 */
export class WasmVocabGram {
    static __wrap(ptr) {
        const obj = Object.create(WasmVocabGram.prototype);
        obj.__wbg_ptr = ptr;
        WasmVocabGramFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmVocabGramFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmvocabgram_free(ptr, 0);
    }
    /**
     * @returns {Float64Array}
     */
    finish() {
        const ret = wasm.wasmvocabgram_finish(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @param {Float32Array | number[]} rows
     */
    push(rows) {
        const ptr0 = passArrayF32ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmvocabgram_push(this.__wbg_ptr, ptr0, len0);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
}
if (Symbol.dispose) WasmVocabGram.prototype[Symbol.dispose] = WasmVocabGram.prototype.free;

/**
 * Incremental streaming weight builder: uploads tensors one-by-one straight to WebGPU buffers
 * so large checkpoints never hold full safetensors shards in wasm32 linear memory.
 */
export class WasmWeightBuilder {
    static __wrap(ptr) {
        const obj = Object.create(WasmWeightBuilder.prototype);
        obj.__wbg_ptr = ptr;
        WasmWeightBuilderFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        WasmWeightBuilderFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_wasmweightbuilder_free(ptr, 0);
    }
    /**
     * Upload an MLC Q4 `(q_weight, q_scale)` pair straight to WebGPU buffers, splitting fused
     * `c_attn` and `gate_up_proj` matrices along row boundaries without dequantizing.
     * @param {string} mlc_base
     * @param {number} total_rows
     * @param {number} cols
     * @param {Uint8Array | number[]} q_weight_raw
     * @param {Uint8Array | number[]} q_scale_raw
     * @param {string} scale_dtype
     * @param {string} scale_format
     */
    add_mlc_q4_pair(mlc_base, total_rows, cols, q_weight_raw, q_scale_raw, scale_dtype, scale_format) {
        const val6 = +total_rows;
        const val7 = +cols;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(mlc_base, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(q_weight_raw, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(q_scale_raw, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(scale_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passStringToWasm0(scale_format, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_add_mlc_q4_pair(this.__wbg_ptr, ptr0, len0, val6, val7, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Upload the rows of an MLC Q4 pair from `row_start` on. Its blocks come in order.
     * @param {string} mlc_base
     * @param {number} total_rows
     * @param {number} cols
     * @param {number} row_start
     * @param {Uint8Array | number[]} q_weight_raw
     * @param {Uint8Array | number[]} q_scale_raw
     * @param {string} scale_dtype
     * @param {string} scale_format
     */
    add_mlc_q4_rows(mlc_base, total_rows, cols, row_start, q_weight_raw, q_scale_raw, scale_dtype, scale_format) {
        const val6 = +total_rows;
        const val7 = +cols;
        const val8 = +row_start;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(mlc_base, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(q_weight_raw, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(q_scale_raw, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passStringToWasm0(scale_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passStringToWasm0(scale_format, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_add_mlc_q4_rows(this.__wbg_ptr, ptr0, len0, val6, val7, val8, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Upload a direct (non-quantized) MLC tensor (norms, `conv1d_weight`, `A_log`, `dt_bias`)
     * directly onto WebGPU, handling both `"raw"` and `"f32-to-bf16"` encodings.
     * @param {string} mlc_name
     * @param {string} dtype
     * @param {string} format
     * @param {Uint32Array | number[]} shape
     * @param {Uint8Array | number[]} raw
     */
    add_mlc_tensor_bytes(mlc_name, dtype, format, shape, raw) {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passStringToWasm0(mlc_name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passStringToWasm0(format, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArray8ToWasm0(raw, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 1, 1); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_add_mlc_tensor_bytes(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Decode and upload one safetensors tensor straight into GPU memory (2D matrices -> `Matrix`,
     * 1D non-scalar vectors & 2D positional embeddings -> `Tensor`, scalars & >=3D tensors ->
     * compact CPU f32). Non-float buffers (e.g. GPT-NeoX `U8` causal masks) and unused static
     * causal-mask buffers (`*.attn.bias` / `*.attention.bias` >= 2D, `*.masked_bias`) are skipped.
     * @param {string} name
     * @param {string} dtype
     * @param {Uint32Array | number[]} shape
     * @param {Uint8Array | number[]} raw
     */
    add_tensor_bytes(name, dtype, shape, raw) {
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray8ToWasm0(raw, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_add_tensor_bytes(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Decode and upload the rows of a safetensors matrix from `row_start` on. Its blocks come in
     * order. A block passes through wasm32 memory, which never shrinks; the matrix never does.
     * @param {string} name
     * @param {string} dtype
     * @param {Uint32Array | number[]} shape
     * @param {number} row_start
     * @param {Uint8Array | number[]} raw
     */
    add_tensor_rows(name, dtype, shape, row_start, raw) {
        const val5 = +row_start;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArray8ToWasm0(raw, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 1, 1); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_add_tensor_rows(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2, val5, ptr3, len3);
        if (ret[1]) {
            throw takeFromExternrefTable0(ret[0]);
        }
    }
    /**
     * Finalize the model graph from all uploaded weights.
     * @returns {WasmModel}
     */
    build() {
        const ret = wasm.wasmweightbuilder_build(this.__wbg_ptr);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmModel.__wrap(ret[0]);
    }
    /**
     * Construct a streaming weight builder from an MLC `mlc-chat-config.json` (`q4f32_1`).
     * @param {WasmGpuContext} ctx
     * @param {string} mlc_chat_config_json
     * @returns {WasmWeightBuilder}
     */
    static from_mlc(ctx, mlc_chat_config_json) {
        _assertClass(ctx, WasmGpuContext);
        const ptr0 = passStringToWasm0(mlc_chat_config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmweightbuilder_from_mlc(ctx.__wbg_ptr, ptr0, len0);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return WasmWeightBuilder.__wrap(ret[0]);
    }
    /**
     * @param {WasmGpuContext} ctx
     * @param {string} config_json
     * @param {string | null} [weight_dtype]
     */
    constructor(ctx, config_json, weight_dtype) {
        _assertClass(ctx, WasmGpuContext);
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passStringToWasm0(config_json, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = isLikeNone(weight_dtype) ? 0 : passStringToWasm0(weight_dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_new(ctx.__wbg_ptr, ptr0, len0, ptr1, len1);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        WasmWeightBuilderFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Whether an MLC Q4 pair may come in blocks of rows ([`Self::add_mlc_q4_rows`]): a fused one,
     * which becomes several matrices, may not.
     * @param {string} mlc_base
     * @param {number} total_rows
     * @param {number} cols
     * @returns {boolean}
     */
    takes_mlc_q4_rows(mlc_base, total_rows, cols) {
        const val2 = +total_rows;
        const val3 = +cols;
        const ptr0 = passStringToWasm0(mlc_base, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.wasmweightbuilder_takes_mlc_q4_rows(this.__wbg_ptr, ptr0, len0, val2, val3);
        return ret !== 0;
    }
    /**
     * Whether a safetensors tensor may come in blocks of rows ([`Self::add_tensor_rows`]): a 2D
     * matrix that [`Self::add_tensor_bytes`] would pack to f16 as it is.
     * @param {string} name
     * @param {string} dtype
     * @param {Uint32Array | number[]} shape
     * @returns {boolean}
     */
    takes_rows(name, dtype, shape) {
        let ptr0, len0, ptr1, len1, ptr2, len2;
        try {
            ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passStringToWasm0(dtype, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray32ToWasm0(shape, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.wasmweightbuilder_takes_rows(this.__wbg_ptr, ptr0, len0, ptr1, len1, ptr2, len2);
        return ret !== 0;
    }
}
if (Symbol.dispose) WasmWeightBuilder.prototype[Symbol.dispose] = WasmWeightBuilder.prototype.free;

/**
 * Current supported `HookProgram` wire format version.
 * @returns {number}
 */
export function hook_program_wire_version() {
    const ret = wasm.hook_program_wire_version();
    return ret >>> 0;
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_208446807d0d1e30: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_String_8564e559799eccda: function(arg0, arg1) {
            const ret = String(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_Window_2eea0e8c11667edf: function(arg0) {
            const ret = arg0.Window;
            return ret;
        },
        __wbg_WorkerGlobalScope_3c7dac1200510f9e: function(arg0) {
            const ret = arg0.WorkerGlobalScope;
            return ret;
        },
        __wbg___wbindgen_boolean_get_4f1baf9a00be3c74: function(arg0) {
            const v = arg0;
            const ret = typeof(v) === 'boolean' ? v : undefined;
            return isLikeNone(ret) ? 0xFFFFFF : ret ? 1 : 0;
        },
        __wbg___wbindgen_debug_string_f249a2a76caa9a55: function(arg0, arg1) {
            const ret = debugString(arg1);
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_is_function_741ff2bb612836f5: function(arg0) {
            const ret = typeof(arg0) === 'function';
            return ret;
        },
        __wbg___wbindgen_is_null_c22311b1cc228e3a: function(arg0) {
            const ret = arg0 === null;
            return ret;
        },
        __wbg___wbindgen_is_string_fc456fee5d3317de: function(arg0) {
            const ret = typeof(arg0) === 'string';
            return ret;
        },
        __wbg___wbindgen_is_undefined_be5b34249ff1fc15: function(arg0) {
            const ret = arg0 === undefined;
            return ret;
        },
        __wbg___wbindgen_string_get_7ce8eee7fd327545: function(arg0, arg1) {
            const obj = arg1;
            const ret = typeof(obj) === 'string' ? obj : undefined;
            var ptr1 = isLikeNone(ret) ? 0 : passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            var len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbg__wbg_cb_unref_09736879a3f67559: function(arg0) {
            arg0._wbg_cb_unref();
        },
        __wbg_addEventListener_847fd86b8c33ec43: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.addEventListener(getStringFromWasm0(arg1, arg2), arg3);
        }, arguments); },
        __wbg_beginComputePass_217b869c92423fd3: function(arg0, arg1) {
            const ret = arg0.beginComputePass(arg1);
            return ret;
        },
        __wbg_call_a410eb4b59ed5965: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.call(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_clearBuffer_1e3222818279d144: function(arg0, arg1, arg2, arg3) {
            arg0.clearBuffer(arg1, arg2, arg3);
        },
        __wbg_clearBuffer_f85355bcc2ac4155: function(arg0, arg1, arg2) {
            arg0.clearBuffer(arg1, arg2);
        },
        __wbg_configure_508f3035b606bb74: function() { return handleError(function (arg0, arg1) {
            arg0.configure(arg1);
        }, arguments); },
        __wbg_constructor_76ad3e2c50d259de: function(arg0) {
            const ret = arg0.constructor;
            return ret;
        },
        __wbg_copyBufferToBuffer_058fe5a11db95e39: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4) {
            arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4);
        }, arguments); },
        __wbg_copyBufferToBuffer_ab515d9e18aba1b2: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5) {
            arg0.copyBufferToBuffer(arg1, arg2, arg3, arg4, arg5);
        }, arguments); },
        __wbg_createBindGroupLayout_db62c0c8d59c1362: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBindGroupLayout(arg1);
            return ret;
        }, arguments); },
        __wbg_createBindGroup_e6598a031aa86476: function(arg0, arg1) {
            const ret = arg0.createBindGroup(arg1);
            return ret;
        },
        __wbg_createBuffer_abdff9466d60b4ee: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createBuffer(arg1);
            return ret;
        }, arguments); },
        __wbg_createCommandEncoder_2bf53c21b5947b1d: function(arg0, arg1) {
            const ret = arg0.createCommandEncoder(arg1);
            return ret;
        },
        __wbg_createComputePipeline_52bc43fee5ce6adb: function(arg0, arg1) {
            const ret = arg0.createComputePipeline(arg1);
            return ret;
        },
        __wbg_createPipelineLayout_cfa06d2b432b7035: function(arg0, arg1) {
            const ret = arg0.createPipelineLayout(arg1);
            return ret;
        },
        __wbg_createQuerySet_3d61ba92e8c331a8: function() { return handleError(function (arg0, arg1) {
            const ret = arg0.createQuerySet(arg1);
            return ret;
        }, arguments); },
        __wbg_createShaderModule_e97d2748d02dfa91: function(arg0, arg1) {
            const ret = arg0.createShaderModule(arg1);
            return ret;
        },
        __wbg_description_08111d97288c92de: function(arg0, arg1) {
            const ret = arg1.description;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_destroy_8a62fca90b215bdb: function(arg0) {
            arg0.destroy();
        },
        __wbg_destroy_d7cbd1006906693e: function(arg0) {
            arg0.destroy();
        },
        __wbg_dispatchWorkgroups_cc6e45e0753d875d: function(arg0, arg1, arg2, arg3) {
            arg0.dispatchWorkgroups(arg1 >>> 0, arg2 >>> 0, arg3 >>> 0);
        },
        __wbg_done_57e08d0be6e30c02: function(arg0) {
            const ret = arg0.done;
            return ret;
        },
        __wbg_end_aca75d4ac2b04bad: function(arg0) {
            arg0.end();
        },
        __wbg_error_0b9aa66beeda96dc: function(arg0) {
            const ret = arg0.error;
            return ret;
        },
        __wbg_features_21b67b9db055df6a: function(arg0) {
            const ret = arg0.features;
            return ret;
        },
        __wbg_finish_19a97d34cce03dd8: function(arg0, arg1) {
            const ret = arg0.finish(arg1);
            return ret;
        },
        __wbg_finish_8642c0ffd4348612: function(arg0) {
            const ret = arg0.finish();
            return ret;
        },
        __wbg_getBindGroupLayout_4b08ca69637ed0b7: function(arg0, arg1) {
            const ret = arg0.getBindGroupLayout(arg1 >>> 0);
            return ret;
        },
        __wbg_getContext_1938edb9a972f63d: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getContext(getStringFromWasm0(arg1, arg2));
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        }, arguments); },
        __wbg_getMappedRange_7793601815075041: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = arg0.getMappedRange(arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_get_d7176cfb76d71114: function(arg0, arg1) {
            const ret = arg0[arg1 >>> 0];
            return ret;
        },
        __wbg_gpu_d3192d6ec3a8dfb0: function(arg0) {
            const ret = arg0.gpu;
            return ret;
        },
        __wbg_info_332523bd6a02ea1c: function(arg0) {
            const ret = arg0.info;
            return ret;
        },
        __wbg_instanceof_GpuInternalError_45c571db6064cba8: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUInternalError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuOutOfMemoryError_e31e89200639080c: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUOutOfMemoryError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_instanceof_GpuValidationError_d99878707b0b32ff: function(arg0) {
            let result;
            try {
                result = arg0 instanceof GPUValidationError;
            } catch (_) {
                result = false;
            }
            const ret = result;
            return ret;
        },
        __wbg_isFallbackAdapter_6bc5bf5dbbfbb11d: function(arg0) {
            const ret = arg0.isFallbackAdapter;
            return ret;
        },
        __wbg_label_41404e58f675de82: function(arg0, arg1) {
            const ret = arg1.label;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_length_186163212ffe79c3: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_6e9d2869242cabf3: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_b03a0fabb109b1e9: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_length_c702d06d28b96b72: function(arg0) {
            const ret = arg0.length;
            return ret;
        },
        __wbg_limits_217740ad49b007bc: function(arg0) {
            const ret = arg0.limits;
            return ret;
        },
        __wbg_limits_2a594a4714068364: function(arg0) {
            const ret = arg0.limits;
            return ret;
        },
        __wbg_lost_48e29484f60b325f: function(arg0) {
            const ret = arg0.lost;
            return ret;
        },
        __wbg_mapAsync_ce2b6eca2cec92cb: function(arg0, arg1, arg2, arg3) {
            const ret = arg0.mapAsync(arg1 >>> 0, arg2, arg3);
            return ret;
        },
        __wbg_maxBindGroupsPlusVertexBuffers_10dc68261d86255f: function(arg0) {
            const ret = arg0.maxBindGroupsPlusVertexBuffers;
            return ret;
        },
        __wbg_maxBindGroups_5891004bb0ead0d3: function(arg0) {
            const ret = arg0.maxBindGroups;
            return ret;
        },
        __wbg_maxBindingsPerBindGroup_c923a00c206afc1d: function(arg0) {
            const ret = arg0.maxBindingsPerBindGroup;
            return ret;
        },
        __wbg_maxBufferSize_4dc582b84f35b452: function(arg0) {
            const ret = arg0.maxBufferSize;
            return ret;
        },
        __wbg_maxColorAttachmentBytesPerSample_36c5e897e052d205: function(arg0) {
            const ret = arg0.maxColorAttachmentBytesPerSample;
            return ret;
        },
        __wbg_maxColorAttachments_ff23b26e06544226: function(arg0) {
            const ret = arg0.maxColorAttachments;
            return ret;
        },
        __wbg_maxComputeInvocationsPerWorkgroup_18eefb5aa0d4729c: function(arg0) {
            const ret = arg0.maxComputeInvocationsPerWorkgroup;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeX_1d2702ced49c81ee: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeX;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeY_e69c4a7a3dcf643b: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeY;
            return ret;
        },
        __wbg_maxComputeWorkgroupSizeZ_c64537dd6d429659: function(arg0) {
            const ret = arg0.maxComputeWorkgroupSizeZ;
            return ret;
        },
        __wbg_maxComputeWorkgroupStorageSize_a64e2260457552c3: function(arg0) {
            const ret = arg0.maxComputeWorkgroupStorageSize;
            return ret;
        },
        __wbg_maxComputeWorkgroupsPerDimension_cd44fb38897441be: function(arg0) {
            const ret = arg0.maxComputeWorkgroupsPerDimension;
            return ret;
        },
        __wbg_maxDynamicStorageBuffersPerPipelineLayout_0f7a4ebc038d1bd5: function(arg0) {
            const ret = arg0.maxDynamicStorageBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxDynamicUniformBuffersPerPipelineLayout_e206396c89eae2bc: function(arg0) {
            const ret = arg0.maxDynamicUniformBuffersPerPipelineLayout;
            return ret;
        },
        __wbg_maxInterStageShaderVariables_acb3b503d423a119: function(arg0) {
            const ret = arg0.maxInterStageShaderVariables;
            return ret;
        },
        __wbg_maxSampledTexturesPerShaderStage_9cad5010c7e6b12c: function(arg0) {
            const ret = arg0.maxSampledTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxSamplersPerShaderStage_d374babc6b0bec10: function(arg0) {
            const ret = arg0.maxSamplersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageBufferBindingSize_de9dac1adf65a8d9: function(arg0) {
            const ret = arg0.maxStorageBufferBindingSize;
            return ret;
        },
        __wbg_maxStorageBuffersInFragmentStage_d6eb21492a980305: function(arg0) {
            const ret = arg0.maxStorageBuffersInFragmentStage;
            return ret;
        },
        __wbg_maxStorageBuffersInVertexStage_64158125beb817cb: function(arg0) {
            const ret = arg0.maxStorageBuffersInVertexStage;
            return ret;
        },
        __wbg_maxStorageBuffersPerShaderStage_d6666b36d8a58c4c: function(arg0) {
            const ret = arg0.maxStorageBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxStorageTexturesInFragmentStage_41166a530778c580: function(arg0) {
            const ret = arg0.maxStorageTexturesInFragmentStage;
            return ret;
        },
        __wbg_maxStorageTexturesInVertexStage_c4756948aa1dbdd0: function(arg0) {
            const ret = arg0.maxStorageTexturesInVertexStage;
            return ret;
        },
        __wbg_maxStorageTexturesPerShaderStage_e680d021dd03ac70: function(arg0) {
            const ret = arg0.maxStorageTexturesPerShaderStage;
            return ret;
        },
        __wbg_maxTextureArrayLayers_58e9d2886a4b0add: function(arg0) {
            const ret = arg0.maxTextureArrayLayers;
            return ret;
        },
        __wbg_maxTextureDimension1D_5a1e99864203f07b: function(arg0) {
            const ret = arg0.maxTextureDimension1D;
            return ret;
        },
        __wbg_maxTextureDimension2D_aa34e0d100f5a7f2: function(arg0) {
            const ret = arg0.maxTextureDimension2D;
            return ret;
        },
        __wbg_maxTextureDimension3D_6aaea51c6d7a9419: function(arg0) {
            const ret = arg0.maxTextureDimension3D;
            return ret;
        },
        __wbg_maxUniformBufferBindingSize_37848d298b8c6776: function(arg0) {
            const ret = arg0.maxUniformBufferBindingSize;
            return ret;
        },
        __wbg_maxUniformBuffersPerShaderStage_492a0b7cb16b7933: function(arg0) {
            const ret = arg0.maxUniformBuffersPerShaderStage;
            return ret;
        },
        __wbg_maxVertexAttributes_0c72c6ed8119a209: function(arg0) {
            const ret = arg0.maxVertexAttributes;
            return ret;
        },
        __wbg_maxVertexBufferArrayStride_4aafc891cbb65b62: function(arg0) {
            const ret = arg0.maxVertexBufferArrayStride;
            return ret;
        },
        __wbg_maxVertexBuffers_38953892261a41bf: function(arg0) {
            const ret = arg0.maxVertexBuffers;
            return ret;
        },
        __wbg_message_a8668d126dd58979: function(arg0, arg1) {
            const ret = arg1.message;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_message_c0de4bc706e9ac67: function(arg0, arg1) {
            const ret = arg1.message;
            const ptr1 = passStringToWasm0(ret, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
            const len1 = WASM_VECTOR_LEN;
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 1, len1, true);
            getDataViewMemory0().setInt32((arg0 >>> 0) + 4 * 0, ptr1, true);
        },
        __wbg_minStorageBufferOffsetAlignment_6a3c39f4ad7f4951: function(arg0) {
            const ret = arg0.minStorageBufferOffsetAlignment;
            return ret;
        },
        __wbg_minUniformBufferOffsetAlignment_69446cf939c0dbd6: function(arg0) {
            const ret = arg0.minUniformBufferOffsetAlignment;
            return ret;
        },
        __wbg_name_fd11f69c917c5670: function(arg0) {
            const ret = arg0.name;
            return ret;
        },
        __wbg_navigator_9641ab32fa612dd1: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_navigator_c17f443a6fe5d38d: function(arg0) {
            const ret = arg0.navigator;
            return ret;
        },
        __wbg_new_13de428334042d26: function(arg0) {
            const ret = new Uint8Array(arg0);
            return ret;
        },
        __wbg_new_2bfd0f45e60518b1: function() { return handleError(function (arg0, arg1) {
            const ret = new OffscreenCanvas(arg0 >>> 0, arg1 >>> 0);
            return ret;
        }, arguments); },
        __wbg_new_37eb45aaf5eeb820: function() {
            const ret = new Array();
            return ret;
        },
        __wbg_new_7075786089b89c5e: function() {
            const ret = new Map();
            return ret;
        },
        __wbg_new_787b9fb330d55d78: function(arg0, arg1) {
            const ret = new Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_787c6ba65fdb1b00: function(arg0) {
            const ret = new Float32Array(arg0);
            return ret;
        },
        __wbg_new_cd4348290afae586: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_from_slice_3512352010266e02: function(arg0, arg1) {
            const ret = new Uint32Array(getArrayU32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_from_slice_355c10c5d8f2addb: function(arg0, arg1) {
            const ret = new Float32Array(getArrayF32FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_from_slice_b8daf545a41c6aa0: function(arg0, arg1) {
            const ret = new Uint8Array(getArrayU8FromWasm0(arg0, arg1));
            return ret;
        },
        __wbg_new_typed_6b60b99917da27d6: function() {
            const ret = new Object();
            return ret;
        },
        __wbg_new_typed_e09da9dae6ee5935: function(arg0, arg1) {
            try {
                var state0 = {a: arg0, b: arg1};
                var cb0 = (arg0, arg1) => {
                    const a = state0.a;
                    state0.a = 0;
                    try {
                        return wasm_bindgen_642e95931e59e244___convert__closures_____invoke___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined_______true_(a, state0.b, arg0, arg1);
                    } finally {
                        state0.a = a;
                    }
                };
                const ret = new Promise(cb0);
                return ret;
            } finally {
                state0.a = 0;
            }
        },
        __wbg_new_with_byte_offset_and_length_3cd32055a417f095: function(arg0, arg1, arg2) {
            const ret = new Uint8Array(arg0, arg1 >>> 0, arg2 >>> 0);
            return ret;
        },
        __wbg_new_with_length_5c0c9043ebd9ec32: function(arg0) {
            const ret = new Float32Array(arg0 >>> 0);
            return ret;
        },
        __wbg_next_af5ac6a08bb0a717: function() { return handleError(function (arg0) {
            const ret = arg0.next();
            return ret;
        }, arguments); },
        __wbg_onSubmittedWorkDone_c3071df8f9e882bb: function(arg0) {
            const ret = arg0.onSubmittedWorkDone();
            return ret;
        },
        __wbg_prototypesetcall_13162965d1fe7aa3: function(arg0, arg1, arg2) {
            Uint8Array.prototype.set.call(getArrayU8FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_22b1bb88c4ec5c5a: function(arg0, arg1, arg2) {
            Float32Array.prototype.set.call(getArrayF32FromWasm0(arg0, arg1), arg2);
        },
        __wbg_prototypesetcall_4aea6470234c8414: function(arg0, arg1, arg2) {
            Uint32Array.prototype.set.call(getArrayU32FromWasm0(arg0, arg1), arg2);
        },
        __wbg_push_c9f4893fc209f768: function(arg0, arg1) {
            const ret = arg0.push(arg1);
            return ret;
        },
        __wbg_queueMicrotask_1e8503a8a690f0a3: function(arg0) {
            const ret = arg0.queueMicrotask;
            return ret;
        },
        __wbg_queueMicrotask_4a1a4d8dd332373b: function(arg0) {
            queueMicrotask(arg0);
        },
        __wbg_queue_2fe18f51dae24ad8: function(arg0) {
            const ret = arg0.queue;
            return ret;
        },
        __wbg_reason_cc5e28e69f3661f5: function(arg0) {
            const ret = arg0.reason;
            return (__wbindgen_enum_GpuDeviceLostReason.indexOf(ret) + 1 || 3) - 1;
        },
        __wbg_removeEventListener_4e20bd5fac3de092: function() { return handleError(function (arg0, arg1, arg2, arg3) {
            arg0.removeEventListener(getStringFromWasm0(arg1, arg2), arg3);
        }, arguments); },
        __wbg_requestAdapter_585159593620fb46: function(arg0, arg1) {
            const ret = arg0.requestAdapter(arg1);
            return ret;
        },
        __wbg_requestDevice_e45d8656c8ce010d: function(arg0, arg1) {
            const ret = arg0.requestDevice(arg1);
            return ret;
        },
        __wbg_resolve_dbf78ab4942478b0: function(arg0) {
            const ret = Promise.resolve(arg0);
            return ret;
        },
        __wbg_setBindGroup_88b7fb085437fb4e: function(arg0, arg1, arg2) {
            arg0.setBindGroup(arg1 >>> 0, arg2);
        },
        __wbg_setBindGroup_cf21e26b898ea560: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.setBindGroup(arg1 >>> 0, arg2, getArrayU32FromWasm0(arg3, arg4), arg5, arg6 >>> 0);
        }, arguments); },
        __wbg_setPipeline_03892baf5dd74a5d: function(arg0, arg1) {
            arg0.setPipeline(arg1);
        },
        __wbg_set_118fefd528ab0a79: function(arg0, arg1, arg2) {
            arg0.set(arg1, arg2 >>> 0);
        },
        __wbg_set_2793479888329cb6: function() { return handleError(function (arg0, arg1, arg2) {
            const ret = Reflect.set(arg0, arg1, arg2);
            return ret;
        }, arguments); },
        __wbg_set_8282f7e0d2d01336: function(arg0, arg1, arg2) {
            const ret = arg0.set(arg1, arg2);
            return ret;
        },
        __wbg_set_access_765ccaa76b436f54: function(arg0, arg1) {
            arg0.access = __wbindgen_enum_GpuStorageTextureAccess[arg1];
        },
        __wbg_set_beginning_of_pass_write_index_edbd356340a505b2: function(arg0, arg1) {
            arg0.beginningOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_bind_group_layouts_5329f6a47819b2e9: function(arg0, arg1, arg2) {
            arg0.bindGroupLayouts = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_binding_2a0bed71de1fe704: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_binding_3d9d4b7a26fe2e2e: function(arg0, arg1) {
            arg0.binding = arg1 >>> 0;
        },
        __wbg_set_buffer_49291c4c965118d4: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_buffer_f3cfae17d1ada91e: function(arg0, arg1) {
            arg0.buffer = arg1;
        },
        __wbg_set_code_b90c14daa54c8978: function(arg0, arg1, arg2) {
            arg0.code = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_compute_5aafda558b85703e: function(arg0, arg1) {
            arg0.compute = arg1;
        },
        __wbg_set_count_ebd4c7761c525574: function(arg0, arg1) {
            arg0.count = arg1 >>> 0;
        },
        __wbg_set_d2d33b52458e984a: function(arg0, arg1, arg2) {
            arg0[arg1 >>> 0] = arg2;
        },
        __wbg_set_default_queue_36841423ab02cc9c: function(arg0, arg1) {
            arg0.defaultQueue = arg1;
        },
        __wbg_set_device_e1989a9753656b32: function(arg0, arg1) {
            arg0.device = arg1;
        },
        __wbg_set_e4b9a833d288759a: function(arg0, arg1, arg2) {
            arg0[arg1] = arg2;
        },
        __wbg_set_end_of_pass_write_index_0dd598186753cc51: function(arg0, arg1) {
            arg0.endOfPassWriteIndex = arg1 >>> 0;
        },
        __wbg_set_entries_83553e0d824e7225: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entries_a81c802d23f96bf0: function(arg0, arg1, arg2) {
            arg0.entries = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_entry_point_f6c84d10001d439f: function(arg0, arg1, arg2) {
            arg0.entryPoint = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_external_texture_13401fa1bd40c47a: function(arg0, arg1) {
            arg0.externalTexture = arg1;
        },
        __wbg_set_format_529223e60c23e379: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_format_866d67f28c039002: function(arg0, arg1) {
            arg0.format = __wbindgen_enum_GpuTextureFormat[arg1];
        },
        __wbg_set_has_dynamic_offset_164fb4a2b4721362: function(arg0, arg1) {
            arg0.hasDynamicOffset = arg1 !== 0;
        },
        __wbg_set_label_1e222b35c5da959d: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_28b02734f1f03ead: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_3128cf7873e92d5b: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_496e885ab069e462: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_510a72e0966ccd97: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_57f38231237c863c: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_5b17d3ac9a5e25bc: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_62dea017efeb3cd5: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_7f5e4047ed2f8586: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_a9374e13d2b4b935: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_bf0ea6dd771be417: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_label_bf51a1d84477ec41: function(arg0, arg1, arg2) {
            arg0.label = getStringFromWasm0(arg1, arg2);
        },
        __wbg_set_layout_b6354d9656935a96: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_d8388bf40a3a730e: function(arg0, arg1) {
            arg0.layout = arg1;
        },
        __wbg_set_layout_gpu_auto_layout_mode_e47bd2855a716f51: function(arg0, arg1) {
            arg0.layout = __wbindgen_enum_GpuAutoLayoutMode[arg1];
        },
        __wbg_set_mapped_at_creation_0616361b10981ac1: function(arg0, arg1) {
            arg0.mappedAtCreation = arg1 !== 0;
        },
        __wbg_set_min_binding_size_f64_d8b4e8185b1ce74d: function(arg0, arg1) {
            arg0.minBindingSize = arg1;
        },
        __wbg_set_module_f147ed4a69e3be88: function(arg0, arg1) {
            arg0.module = arg1;
        },
        __wbg_set_multisampled_d6ed016fc0043a05: function(arg0, arg1) {
            arg0.multisampled = arg1 !== 0;
        },
        __wbg_set_offset_f64_0a6e44a63de4bac0: function(arg0, arg1) {
            arg0.offset = arg1;
        },
        __wbg_set_power_preference_5c924792c0b7d1a5: function(arg0, arg1) {
            arg0.powerPreference = __wbindgen_enum_GpuPowerPreference[arg1];
        },
        __wbg_set_query_set_ecc6d618eba8d470: function(arg0, arg1) {
            arg0.querySet = arg1;
        },
        __wbg_set_required_features_c44faf98b88d8c08: function(arg0, arg1, arg2) {
            arg0.requiredFeatures = getArrayJsValueViewFromWasm0(arg1, arg2);
        },
        __wbg_set_required_limits_e2c075dba989e66d: function(arg0, arg1) {
            arg0.requiredLimits = arg1;
        },
        __wbg_set_resource_e4f3d29c3864a285: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_buffer_binding_f2479c87d3e760af: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_external_texture_e8df66e0fcb42bd6: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_resource_gpu_texture_view_8bb84664b75cd0f5: function(arg0, arg1) {
            arg0.resource = arg1;
        },
        __wbg_set_sample_type_211f00b57d41bf06: function(arg0, arg1) {
            arg0.sampleType = __wbindgen_enum_GpuTextureSampleType[arg1];
        },
        __wbg_set_sampler_23763dc73f0bab3d: function(arg0, arg1) {
            arg0.sampler = arg1;
        },
        __wbg_set_size_f64_022e714b45b83beb: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_size_f64_9f13972c2ee3222a: function(arg0, arg1) {
            arg0.size = arg1;
        },
        __wbg_set_storage_texture_9c4a1180856c82b6: function(arg0, arg1) {
            arg0.storageTexture = arg1;
        },
        __wbg_set_texture_996d791f1f9a8b68: function(arg0, arg1) {
            arg0.texture = arg1;
        },
        __wbg_set_timestamp_writes_0e7636ef4635ad55: function(arg0, arg1) {
            arg0.timestampWrites = arg1;
        },
        __wbg_set_type_1354c2198d440bad: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuQueryType[arg1];
        },
        __wbg_set_type_31e20f0b61e50f2e: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuSamplerBindingType[arg1];
        },
        __wbg_set_type_8dbdcbfa0280e69f: function(arg0, arg1) {
            arg0.type = __wbindgen_enum_GpuBufferBindingType[arg1];
        },
        __wbg_set_usage_c8b7e3dd0386c7f2: function(arg0, arg1) {
            arg0.usage = arg1 >>> 0;
        },
        __wbg_set_view_dimension_5ea01bec4c723843: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_view_dimension_9f23d7f33f12b18f: function(arg0, arg1) {
            arg0.viewDimension = __wbindgen_enum_GpuTextureViewDimension[arg1];
        },
        __wbg_set_visibility_d8ea3574e0e137eb: function(arg0, arg1) {
            arg0.visibility = arg1 >>> 0;
        },
        __wbg_static_accessor_GLOBAL_THIS_003ee833af9699fc: function() {
            const ret = typeof globalThis === 'undefined' ? undefined : globalThis;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_GLOBAL_e4293fb22cbe77da: function() {
            const ret = typeof global === 'undefined' ? undefined : global;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_SELF_53bb20457401453d: function() {
            const ret = typeof self === 'undefined' ? undefined : self;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_static_accessor_WINDOW_b5e0810bfecb7feb: function() {
            const ret = typeof window === 'undefined' ? undefined : window;
            return isLikeNone(ret) ? 0 : addToExternrefTable0(ret);
        },
        __wbg_subgroupMaxSize_032c175c9ace1bf4: function(arg0) {
            const ret = arg0.subgroupMaxSize;
            return ret;
        },
        __wbg_subgroupMinSize_03ce92546475196b: function(arg0) {
            const ret = arg0.subgroupMinSize;
            return ret;
        },
        __wbg_submit_8d87f9cb410e6352: function(arg0, arg1, arg2) {
            arg0.submit(getArrayJsValueViewFromWasm0(arg1, arg2));
        },
        __wbg_then_3a4f899454bcf8c9: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_then_656f253a5dd7d8ea: function(arg0, arg1, arg2) {
            const ret = arg0.then(arg1, arg2);
            return ret;
        },
        __wbg_then_e3f7f2d365708be8: function(arg0, arg1) {
            const ret = arg0.then(arg1);
            return ret;
        },
        __wbg_toString_55ffdf586349746b: function(arg0) {
            const ret = arg0.toString();
            return ret;
        },
        __wbg_unconfigure_9b44be57c8467275: function(arg0) {
            arg0.unconfigure();
        },
        __wbg_unmap_48f231ef442cb798: function(arg0) {
            arg0.unmap();
        },
        __wbg_valueOf_2ad4a09774ac959e: function(arg0) {
            const ret = arg0.valueOf();
            return ret;
        },
        __wbg_value_e0f328965e184931: function(arg0) {
            const ret = arg0.value;
            return ret;
        },
        __wbg_values_b379e8ec60e0ea71: function(arg0) {
            const ret = arg0.values();
            return ret;
        },
        __wbg_wasmgpucontext_new: function(arg0) {
            const ret = WasmGpuContext.__wrap(arg0);
            return ret;
        },
        __wbg_writeBuffer_9e17fa50d69736ec: function() { return handleError(function (arg0, arg1, arg2, arg3, arg4, arg5, arg6) {
            arg0.writeBuffer(arg1, arg2, getArrayU8FromWasm0(arg3, arg4), arg5, arg6);
        }, arguments); },
        __wbindgen_generic_0000000000000001: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [Externref], shim_idx: 674, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000002: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDevice")], shim_idx: 608, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_);
            return ret;
        },
        __wbindgen_generic_0000000000000003: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUDeviceLostInfo")], shim_idx: 611, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_);
            return ret;
        },
        __wbindgen_generic_0000000000000004: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("GPUUncapturedErrorEvent")], shim_idx: 611, ret: Unit, inner_ret: Some(Unit) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__144);
            return ret;
        },
        __wbindgen_generic_0000000000000005: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("any")], shim_idx: 608, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__145);
            return ret;
        },
        __wbindgen_generic_0000000000000006: function(arg0, arg1) {
            // Cast intrinsic for `Closure(Closure { owned: true, function: Function { arguments: [NamedExternref("undefined")], shim_idx: 608, ret: Result(Unit), inner_ret: Some(Result(Unit)) }, mutable: true }) -> Externref`.
            const ret = makeMutClosure(arg0, arg1, wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__146);
            return ret;
        },
        __wbindgen_generic_0000000000000007: function(arg0) {
            // Cast intrinsic for `F64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000008: function(arg0) {
            // Cast intrinsic for `I64 -> Externref`.
            const ret = arg0;
            return ret;
        },
        __wbindgen_generic_0000000000000009: function(arg0, arg1) {
            // Cast intrinsic for `Ref(Slice(U8)) -> NamedExternref("Uint8Array")`.
            const ret = getArrayU8FromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000a: function(arg0, arg1) {
            // Cast intrinsic for `Ref(String) -> Externref`.
            const ret = getStringFromWasm0(arg0, arg1);
            return ret;
        },
        __wbindgen_generic_000000000000000b: function(arg0) {
            // Cast intrinsic for `U64 -> Externref`.
            const ret = BigInt.asUintN(64, arg0);
            return ret;
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./melatonin_wasm_bg.js": import0,
    };
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2) {
    wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true_(arg0, arg1, arg2);
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__144(arg0, arg1, arg2) {
    wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuDeviceLostInfo__GpuDeviceLostInfo______true__144(arg0, arg1, arg2);
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___JsValue__core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true_(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__145(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__145(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__146(arg0, arg1, arg2) {
    const ret = wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___wasm_bindgen_642e95931e59e244___sys__JsNullable_wgpu_b86c08488e8c80b2___backend__webgpu__webgpu_sys__gen_GpuError__GpuError___core_6a51abefd5362b2___result__Result_____wasm_bindgen_642e95931e59e244___JsError___true__146(arg0, arg1, arg2);
    if (ret[1]) {
        throw takeFromExternrefTable0(ret[0]);
    }
}

function wasm_bindgen_642e95931e59e244___convert__closures_____invoke___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined_______true_(arg0, arg1, arg2, arg3) {
    wasm.wasm_bindgen_642e95931e59e244___convert__closures_____invoke___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined___js_sys_bd5ec165d6302fe1___Function_fn_wasm_bindgen_642e95931e59e244___JsValue_____wasm_bindgen_642e95931e59e244___sys__Undefined_______true_(arg0, arg1, arg2, arg3);
}


const __wbindgen_enum_GpuAutoLayoutMode = ["auto"];


const __wbindgen_enum_GpuBufferBindingType = ["uniform", "storage", "read-only-storage"];


const __wbindgen_enum_GpuDeviceLostReason = ["unknown", "destroyed"];


const __wbindgen_enum_GpuPowerPreference = ["low-power", "high-performance"];


const __wbindgen_enum_GpuQueryType = ["occlusion", "timestamp"];


const __wbindgen_enum_GpuSamplerBindingType = ["filtering", "non-filtering", "comparison"];


const __wbindgen_enum_GpuStorageTextureAccess = ["write-only", "read-only", "read-write"];


const __wbindgen_enum_GpuTextureFormat = ["r8unorm", "r8snorm", "r8uint", "r8sint", "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float", "rg16unorm", "rg16snorm", "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float", "rgba16unorm", "rgba16snorm", "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float", "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float", "depth32float-stencil8", "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb", "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm", "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb", "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb", "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm", "eac-rg11unorm", "eac-rg11snorm", "astc-4x4-unorm", "astc-4x4-unorm-srgb", "astc-5x4-unorm", "astc-5x4-unorm-srgb", "astc-5x5-unorm", "astc-5x5-unorm-srgb", "astc-6x5-unorm", "astc-6x5-unorm-srgb", "astc-6x6-unorm", "astc-6x6-unorm-srgb", "astc-8x5-unorm", "astc-8x5-unorm-srgb", "astc-8x6-unorm", "astc-8x6-unorm-srgb", "astc-8x8-unorm", "astc-8x8-unorm-srgb", "astc-10x5-unorm", "astc-10x5-unorm-srgb", "astc-10x6-unorm", "astc-10x6-unorm-srgb", "astc-10x8-unorm", "astc-10x8-unorm-srgb", "astc-10x10-unorm", "astc-10x10-unorm-srgb", "astc-12x10-unorm", "astc-12x10-unorm-srgb", "astc-12x12-unorm", "astc-12x12-unorm-srgb"];


const __wbindgen_enum_GpuTextureSampleType = ["float", "unfilterable-float", "depth", "sint", "uint"];


const __wbindgen_enum_GpuTextureViewDimension = ["1d", "2d", "2d-array", "cube", "cube-array", "3d"];
const WasmCpuModelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmcpumodel_free(ptr, 1));
const WasmCpuSessionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmcpusession_free(ptr, 1));
const WasmCpuWeightBuilderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmcpuweightbuilder_free(ptr, 1));
const WasmGpuContextFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmgpucontext_free(ptr, 1));
const WasmLensBundleFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmlensbundle_free(ptr, 1));
const WasmLensMatrixFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmlensmatrix_free(ptr, 1));
const WasmLensMatrixListFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmlensmatrixlist_free(ptr, 1));
const WasmModelFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmmodel_free(ptr, 1));
const WasmPreparedHookProgramFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmpreparedhookprogram_free(ptr, 1));
const WasmSaeFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmsae_free(ptr, 1));
const WasmSessionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmsession_free(ptr, 1));
const WasmVocabGramFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmvocabgram_free(ptr, 1));
const WasmWeightBuilderFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_wasmweightbuilder_free(ptr, 1));

function addToExternrefTable0(obj) {
    const idx = wasm.__externref_table_alloc();
    wasm.__wbindgen_externrefs.set(idx, obj);
    return idx;
}

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

const CLOSURE_DTORS = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(state => wasm.__wbindgen_destroy_closure(state.a, state.b));

function debugString(val) {
    switch (typeof val) {
        // primitive types
        case 'number':
        case 'boolean':
        case 'undefined':
        return `${val}`;
        case 'string':
        return JSON.stringify(val);
        case 'bigint':
        return `${val}n`;
        case 'symbol':
        return val.description !== undefined
            ? `Symbol(${val.description})`
            : 'Symbol';
        case 'function':
        return typeof val.name === 'string' && val.name !== ''
            ? `Function(${val.name})`
            : 'Function';
        case 'object': {
            if (val === null) {
                return 'null';
            }
            // objects
            if (Array.isArray(val)) {
                return '[' + Array.from(val, debugString).join(', ') + ']';
            }
            // errors
            if (val instanceof Error) {
                return `${val.name}: ${val.message}\n${val.stack}`;
            }

            const toStringOutput = toString.call(val);
            // Test for built-in
            const className = /\[object ([^\]]+)\]/.exec(toStringOutput)?.[1];

            // Failed to match the standard '[object ClassName]'
            if (className === undefined) {
                return toStringOutput;
            }
            if (className === 'Object') {
                // we're a user defined class or Object
                // JSON.stringify avoids problems with cycles, and is generally much
                // easier than looping through ownProperties of `val`.
                try {
                    return 'Object(' + JSON.stringify(val) + ')';
                } catch (_) {
                    return 'Object';
                }
            }
            // TODO we could test for more things here, like `Set`s and `Map`s.
            return className;
        }
        // Per MDN: 'This list of values is exhaustive.'
        // https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/typeof#description
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayJsValueViewFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    const mem = getDataViewMemory0();
    const result = [];
    for (let i = ptr; i < ptr + 4 * len; i += 4) {
        result.push(wasm.__wbindgen_externrefs.get(mem.getUint32(i, true)));
    }
    return result;
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedDataViewMemory0 = null;
function getDataViewMemory0() {
    if (cachedDataViewMemory0 === null || cachedDataViewMemory0.buffer.detached === true || (cachedDataViewMemory0.buffer.detached === undefined && cachedDataViewMemory0.buffer !== wasm.memory.buffer)) {
        cachedDataViewMemory0 = new DataView(wasm.memory.buffer);
    }
    return cachedDataViewMemory0;
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function handleError(f, args) {
    try {
        return f.apply(this, args);
    } catch (e) {
        const idx = addToExternrefTable0(e);
        wasm.__wbindgen_exn_store(idx);
    }
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function makeMutClosure(arg0, arg1, f) {
    const state = { a: arg0, b: arg1, cnt: 1 };
    const real = (...args) => {

        // First up with a closure we increment the internal reference
        // count. This ensures that the Rust closure environment won't
        // be deallocated while we're invoking it.
        state.cnt++;
        const a = state.a;
        state.a = 0;
        try {
            return f(a, state.b, ...args);
        } finally {
            state.a = a;
            real._wbg_cb_unref();
        }
    };
    real._wbg_cb_unref = () => {
        if (--state.cnt === 0) {
            wasm.__wbindgen_destroy_closure(state.a, state.b);
            state.a = 0;
            CLOSURE_DTORS.unregister(state);
        }
    };
    CLOSURE_DTORS.register(real, state, state);
    return real;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getFloat64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedDataViewMemory0 = null;
    cachedFloat32ArrayMemory0 = null;
    cachedFloat64ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('melatonin_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
