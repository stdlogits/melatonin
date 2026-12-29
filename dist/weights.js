/**
 * Pluggable browser weight sources for melatonin.
 *
 * Consumers with their own verified OPFS / IndexedDB artifact cache (such as drowse.ai)
 * only need to implement the minimal 2-method `WeightSource` interface (`readText` + `readRange`).
 */
/**
 * Default HTTP weight source using `Range` requests against a base URL (including Hugging Face
 * `resolve/main/` URLs, which serve CORS + byte ranges). Automatically falls back to full-file
 * caching if a static server ignores `Range` headers and responds with 200.
 */
export class HttpRangeWeightSource {
    baseUrl;
    headers;
    fullFileCache = new Map();
    constructor(baseUrl, headers = {}) {
        this.baseUrl = baseUrl.replace(/\/+$/, "");
        this.headers = headers;
    }
    /** Construct an HTTP range source pointing at a Hugging Face Hub repository. */
    static fromHuggingFace(repoId, revision = "main", headers = {}) {
        return new HttpRangeWeightSource(`https://huggingface.co/${repoId}/resolve/${revision}`, headers);
    }
    urlFor(path) {
        return `${this.baseUrl}/${path.replace(/^\/+/, "")}`;
    }
    async hasFile(path) {
        try {
            const resp = await fetch(this.urlFor(path), {
                method: "HEAD",
                headers: this.headers,
            });
            return resp.ok;
        }
        catch {
            return false;
        }
    }
    async readText(path) {
        const resp = await fetch(this.urlFor(path), { headers: this.headers });
        if (!resp.ok) {
            throw new Error(`HTTP ${resp.status} reading ${path} from ${this.baseUrl}`);
        }
        return resp.text();
    }
    async readRange(path, start, end) {
        const cached = this.fullFileCache.get(path);
        if (cached) {
            return cached.subarray(start, end);
        }
        const resp = await fetch(this.urlFor(path), {
            headers: {
                ...this.headers,
                Range: `bytes=${start}-${end - 1}`,
            },
        });
        if (resp.status === 206) {
            return new Uint8Array(await resp.arrayBuffer());
        }
        if (resp.status === 200) {
            // Server ignored Range header; cache full shard once and slice locally.
            const full = new Uint8Array(await resp.arrayBuffer());
            this.fullFileCache.set(path, full);
            return full.subarray(start, end);
        }
        throw new Error(`HTTP ${resp.status} reading range [${start}, ${end}) of ${path}`);
    }
}
/**
 * In-memory `WeightSource` backed by a filename -> bytes/string map (useful for tests,
 * bundled tiny models, or user-dropped files).
 */
export class InMemoryWeightSource {
    files = new Map();
    decoder = new TextDecoder();
    encoder = new TextEncoder();
    constructor(files) {
        for (const [k, v] of Object.entries(files)) {
            if (typeof v === "string") {
                this.files.set(k, this.encoder.encode(v));
            }
            else if (v instanceof Uint8Array) {
                this.files.set(k, v);
            }
            else {
                this.files.set(k, new Uint8Array(v));
            }
        }
    }
    async hasFile(path) {
        return this.files.has(path);
    }
    async readText(path) {
        const buf = this.files.get(path);
        if (!buf) {
            throw new Error(`InMemoryWeightSource: missing file '${path}'`);
        }
        return this.decoder.decode(buf);
    }
    async readRange(path, start, end) {
        const buf = this.files.get(path);
        if (!buf) {
            throw new Error(`InMemoryWeightSource: missing file '${path}'`);
        }
        return buf.subarray(start, end);
    }
}
/** Parse a safetensors header using only two small range reads (`8` bytes + JSON header). */
export async function parseSafetensorsHeader(source, shardPath) {
    const lenBytes = await source.readRange(shardPath, 0, 8);
    const view = new DataView(lenBytes.buffer, lenBytes.byteOffset, lenBytes.byteLength);
    const headerLen = Number(view.getBigUint64(0, true));
    const headerBytes = await source.readRange(shardPath, 8, 8 + headerLen);
    const raw = JSON.parse(new TextDecoder().decode(headerBytes));
    const tensors = {};
    for (const [name, meta] of Object.entries(raw)) {
        if (name === "__metadata__")
            continue;
        tensors[name] = meta;
    }
    return {
        shardPath,
        dataStart: 8 + headerLen,
        tensors,
    };
}
/** Skip non-text multimodal weights (vision/audio encoders) so they are never fetched over HTTP. */
function isUnusedMultimodalTensor(name) {
    return (name.includes("visual.") ||
        name.includes("vision_tower.") ||
        name.includes("vision_model.") ||
        name.includes("audio_tower.") ||
        name.includes("audio_model.") ||
        name.includes("multi_modal_projector.") ||
        name.includes("embed_vision.") ||
        name.includes("embed_audio."));
}
/**
 * Skip safetensors entries that the engine never uses so they are never fetched over HTTP Range
 * or decoded into memory:
 * - multimodal vision/audio weights;
 * - non-float buffers (e.g. Pythia / GPT-NeoX `U8` causal attention masks);
 * - static causal attention mask buffers (`*.attention.bias` / `*.attn.bias` of rank >= 2,
 *   and `*.attention.masked_bias` / `*.attn.masked_bias`).
 */
function isSkippedSafetensorsEntry(name, entry) {
    if (isUnusedMultimodalTensor(name))
        return true;
    if (entry.dtype !== "F32" && entry.dtype !== "F16" && entry.dtype !== "BF16")
        return true;
    if (name.endsWith(".attention.masked_bias") || name.endsWith(".attn.masked_bias"))
        return true;
    if (entry.shape.length >= 2 &&
        (name.endsWith(".attention.bias") || name.endsWith(".attn.bias"))) {
        return true;
    }
    return false;
}
/**
 * Stream an MLC `q4f32_1` checkpoint (`tensor-cache.json` + `params_shard_*.bin`) from any
 * `WeightSource` (HTTP Range, in-memory, or OPFS Blob) straight into a `WasmWeightBuilder`,
 * fetching one tensor / Q4 pair at a time via `readRange`.
 */
export async function streamMlcWeightsToBuilder(source, addDirect, addQ4Pair, onProgress, preloadedCacheJson, sink) {
    const rawJson = preloadedCacheJson ?? (await source.readText("tensor-cache.json"));
    const manifest = JSON.parse(rawJson);
    const byName = new Map();
    const orderedNames = [];
    let totalBytes = 0;
    for (const shard of manifest.records ?? []) {
        for (const rec of shard.records ?? []) {
            if (byName.has(rec.name)) {
                throw new Error(`MLC tensor-cache.json repeats tensor '${rec.name}'`);
            }
            if (rec.byteOffset < 0 || rec.byteOffset + rec.nbytes > shard.nbytes) {
                throw new Error(`MLC tensor '${rec.name}' extent [${rec.byteOffset}, ${rec.byteOffset + rec.nbytes}) exceeds shard '${shard.dataPath}' (${shard.nbytes} bytes)`);
            }
            byName.set(rec.name, {
                ...rec,
                shardPath: shard.dataPath,
                formatStr: rec.format ?? "raw",
            });
            orderedNames.push(rec.name);
            totalBytes += rec.nbytes;
        }
    }
    if (manifest.metadata &&
        typeof manifest.metadata.ParamSize === "number" &&
        byName.size !== manifest.metadata.ParamSize) {
        throw new Error(`MLC tensor-cache.json ParamSize (${manifest.metadata.ParamSize}) != parsed record count (${byName.size})`);
    }
    const jobs = [];
    let totalTensors = 0;
    for (const name of orderedNames) {
        if (name.endsWith(".q_scale"))
            continue;
        const rec = byName.get(name);
        if (name.endsWith(".q_weight")) {
            const baseName = name.slice(0, -".q_weight".length);
            const sRec = byName.get(`${baseName}.q_scale`);
            if (!sRec) {
                throw new Error(`MLC q4 tensor '${name}' missing matching '${baseName}.q_scale'`);
            }
            const [rows, words] = rec.shape;
            const even = rec.shape.length === 2 && rec.nbytes === rows * words * 4 && sRec.nbytes % rows === 0;
            const blocks = even && sink?.takes(baseName, rows, words * 8) ? rowBlocks(rows, words * 4) : null;
            totalTensors++;
            if (blocks) {
                for (const block of blocks)
                    jobs.push({ kind: "rows", baseName, wRec: rec, sRec, ...block });
            }
            else {
                jobs.push({ kind: "q4", baseName, wRec: rec, sRec });
            }
        }
        else {
            totalTensors++;
            jobs.push({ kind: "direct", rec });
        }
    }
    // Bounded concurrent prefetch window overlaps HTTP/OPFS I/O with WASM decode + GPU upload
    // while keeping peak in-flight memory strictly capped (mobile-safe).
    const MAX_CONCURRENCY = 6;
    const MAX_INFLIGHT_BYTES = 32 * 1024 * 1024;
    let loadedBytes = 0;
    let completed = 0;
    let nextIdx = 0;
    let inflightBytes = 0;
    let unsettled = 0;
    /** The bytes of one block of rows in a tensor of `rows` rows. */
    const part = (rec, { from, to }) => {
        const row = rec.nbytes / rec.shape[0];
        return [rec.byteOffset + from * row, rec.byteOffset + to * row];
    };
    const pending = [];
    const enqueueNext = () => {
        while (nextIdx < jobs.length && pending.length < MAX_CONCURRENCY) {
            const job = jobs[nextIdx];
            const share = job.kind === "rows" ? (job.to - job.from) / job.wRec.shape[0] : 1;
            const estBytes = job.kind === "direct" ? job.rec.nbytes : (job.wRec.nbytes + job.sRec.nbytes) * share;
            if (pending.length > 0 && inflightBytes + estBytes > MAX_INFLIGHT_BYTES) {
                break;
            }
            nextIdx++;
            inflightBytes += estBytes;
            if (job.kind === "direct") {
                const r = job.rec;
                pending.push(source
                    .readRange(r.shardPath, r.byteOffset, r.byteOffset + r.nbytes)
                    .then((bytes) => ({ kind: "direct", rec: r, bytes, nbytes: r.nbytes })));
            }
            else if (job.kind === "rows") {
                pending.push(Promise.all([
                    source.readRange(job.wRec.shardPath, ...part(job.wRec, job)),
                    source.readRange(job.sRec.shardPath, ...part(job.sRec, job)),
                ]).then(([wBytes, sBytes]) => ({ kind: "rows", job, wBytes, sBytes, nbytes: estBytes })));
            }
            else {
                const { baseName, wRec, sRec } = job;
                if (wRec.shape.length !== 2 || sRec.shape.length !== 2) {
                    throw new Error(`MLC q4 tensor '${baseName}' expected 2D shapes`);
                }
                const totalRows = wRec.shape[0];
                const cols = wRec.shape[1] * 8;
                pending.push(Promise.all([
                    source.readRange(wRec.shardPath, wRec.byteOffset, wRec.byteOffset + wRec.nbytes),
                    source.readRange(sRec.shardPath, sRec.byteOffset, sRec.byteOffset + sRec.nbytes),
                ]).then(([wBytes, sBytes]) => ({
                    kind: "q4",
                    baseName,
                    totalRows,
                    cols,
                    wBytes,
                    sBytes,
                    scaleDtype: sRec.dtype,
                    scaleFormat: sRec.formatStr,
                    nbytes: wRec.nbytes + sRec.nbytes,
                })));
            }
        }
    };
    enqueueNext();
    try {
        while (pending.length > 0) {
            const res = await pending.shift();
            inflightBytes = Math.max(0, inflightBytes - res.nbytes);
            enqueueNext();
            if (res.kind === "direct") {
                const r = res.rec;
                addDirect(r.name, r.dtype, r.formatStr, Uint32Array.from(r.shape), res.bytes);
                loadedBytes += res.nbytes;
                completed++;
                if (onProgress) {
                    onProgress({
                        loadedTensors: completed,
                        totalTensors,
                        loadedBytes,
                        totalBytes,
                        currentTensor: r.name,
                    });
                }
            }
            else if (res.kind === "rows") {
                const { baseName, wRec, sRec, from, to } = res.job;
                const [rows, words] = wRec.shape;
                sink.add(baseName, rows, words * 8, from, res.wBytes, res.sBytes, sRec.dtype, sRec.formatStr);
                loadedBytes += res.nbytes;
                unsettled += res.nbytes;
                if (to === rows || unsettled >= SETTLE_BYTES) {
                    unsettled = 0;
                    await sink.settled();
                }
                if (to === rows)
                    completed++;
                onProgress?.({ loadedTensors: completed, totalTensors, loadedBytes, totalBytes, currentTensor: baseName });
            }
            else {
                addQ4Pair(res.baseName, res.totalRows, res.cols, res.wBytes, res.sBytes, res.scaleDtype, res.scaleFormat);
                loadedBytes += res.nbytes;
                completed++;
                if (onProgress) {
                    onProgress({
                        loadedTensors: completed,
                        totalTensors,
                        loadedBytes,
                        totalBytes,
                        currentTensor: res.baseName,
                    });
                }
            }
        }
    }
    catch (err) {
        for (const p of pending) {
            p.catch(() => { });
        }
        throw err;
    }
}
/** A matrix larger than this comes in blocks of rows of about this size. */
const BLOCK_BYTES = 8 * 1024 * 1024;
/** After so many bytes in blocks the GPU's queue is waited for, which keeps a copy of each until then. */
const SETTLE_BYTES = 64 * 1024 * 1024;
/** The blocks of rows that `rows` rows of `rowBytes` each come in, or null where they are not many bytes. */
function rowBlocks(rows, rowBytes) {
    if (rows * rowBytes <= BLOCK_BYTES || rowBytes === 0)
        return null;
    const count = Math.max(1, Math.floor(BLOCK_BYTES / rowBytes));
    return Array.from({ length: Math.ceil(rows / count) }, (_, i) => ({
        from: i * count,
        to: Math.min(rows, (i + 1) * count),
    }));
}
/**
 * Stream all text-model tensors from a `WeightSource` into a `WasmWeightBuilder` one tensor
 * at a time. With `sink` a large matrix comes in blocks of rows, so that neither the page nor
 * wasm linear memory, which never shrinks, holds one whole; without it both hold the largest.
 */
export async function streamWeightsToBuilder(source, addTensor, onProgress, sink) {
    let shardFiles = [];
    let hasIndex = false;
    if (source.hasFile) {
        hasIndex = await source.hasFile("model.safetensors.index.json");
    }
    else {
        try {
            await source.readText("model.safetensors.index.json");
            hasIndex = true;
        }
        catch {
            hasIndex = false;
        }
    }
    if (hasIndex) {
        const idxJson = JSON.parse(await source.readText("model.safetensors.index.json"));
        const neededShards = new Set();
        for (const [tName, shard] of Object.entries(idxJson.weight_map)) {
            if (!isUnusedMultimodalTensor(tName)) {
                neededShards.add(shard);
            }
        }
        shardFiles = Array.from(neededShards).sort();
    }
    else {
        shardFiles = ["model.safetensors"];
    }
    const parsedShards = await Promise.all(shardFiles.map((s) => parseSafetensorsHeader(source, s)));
    const jobs = [];
    let totalBytes = 0;
    let totalTensors = 0;
    for (const shard of parsedShards) {
        for (const [name, entry] of Object.entries(shard.tensors)) {
            if (isSkippedSafetensorsEntry(name, entry))
                continue;
            const [relStart, relEnd] = entry.data_offsets;
            const absStart = shard.dataStart + relStart;
            const absEnd = shard.dataStart + relEnd;
            totalBytes += absEnd - absStart;
            totalTensors++;
            const job = {
                shardPath: shard.shardPath,
                name,
                dtype: entry.dtype,
                shape: entry.shape,
                absStart,
                absEnd,
            };
            const [rows, cols] = entry.shape;
            const rowBytes = entry.shape.length === 2 && rows > 0 ? (absEnd - absStart) / rows : 0;
            const blocks = cols > 0 && Number.isInteger(rowBytes) && sink?.takes(name, entry.dtype, Uint32Array.from(entry.shape))
                ? rowBlocks(rows, rowBytes)
                : null;
            if (!blocks) {
                jobs.push(job);
                continue;
            }
            for (const { from, to } of blocks) {
                jobs.push({
                    ...job,
                    absStart: absStart + from * rowBytes,
                    absEnd: absStart + to * rowBytes,
                    rows: { from, last: to === rows },
                });
            }
        }
    }
    // Bounded concurrent prefetch window overlaps HTTP/OPFS I/O with WASM decode + GPU upload
    // while keeping peak in-flight memory strictly capped (mobile-safe).
    const MAX_CONCURRENCY = 6;
    const MAX_INFLIGHT_BYTES = 32 * 1024 * 1024;
    let loadedBytes = 0;
    let completed = 0;
    let nextIdx = 0;
    let inflightBytes = 0;
    let unsettled = 0;
    const pending = [];
    const enqueueNext = () => {
        while (nextIdx < jobs.length && pending.length < MAX_CONCURRENCY) {
            const job = jobs[nextIdx];
            const nbytes = job.absEnd - job.absStart;
            if (pending.length > 0 && inflightBytes + nbytes > MAX_INFLIGHT_BYTES) {
                break;
            }
            nextIdx++;
            inflightBytes += nbytes;
            pending.push(source
                .readRange(job.shardPath, job.absStart, job.absEnd)
                .then((bytes) => ({ job, bytes, nbytes })));
        }
    };
    enqueueNext();
    try {
        while (pending.length > 0) {
            const { job, bytes, nbytes } = await pending.shift();
            inflightBytes = Math.max(0, inflightBytes - nbytes);
            enqueueNext();
            if (job.rows) {
                sink.add(job.name, job.dtype, Uint32Array.from(job.shape), job.rows.from, bytes);
                unsettled += nbytes;
                if (job.rows.last || unsettled >= SETTLE_BYTES) {
                    unsettled = 0;
                    await sink.settled();
                }
            }
            else {
                addTensor(job.name, job.dtype, Uint32Array.from(job.shape), bytes);
            }
            loadedBytes += nbytes;
            if (!job.rows || job.rows.last)
                completed++;
            if (onProgress) {
                onProgress({
                    loadedTensors: completed,
                    totalTensors,
                    loadedBytes,
                    totalBytes,
                    currentTensor: job.name,
                });
            }
        }
    }
    catch (err) {
        for (const p of pending) {
            p.catch(() => { });
        }
        throw err;
    }
}
