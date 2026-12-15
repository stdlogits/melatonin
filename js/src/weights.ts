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
export class HttpRangeWeightSource implements WeightSource {
  readonly baseUrl: string;
  private readonly headers: Record<string, string>;
  private readonly fullFileCache = new Map<string, Uint8Array>();

  constructor(baseUrl: string, headers: Record<string, string> = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.headers = headers;
  }

  /** Construct an HTTP range source pointing at a Hugging Face Hub repository. */
  static fromHuggingFace(
    repoId: string,
    revision = "main",
    headers: Record<string, string> = {},
  ): HttpRangeWeightSource {
    return new HttpRangeWeightSource(
      `https://huggingface.co/${repoId}/resolve/${revision}`,
      headers,
    );
  }

  private urlFor(path: string): string {
    return `${this.baseUrl}/${path.replace(/^\/+/, "")}`;
  }

  async hasFile(path: string): Promise<boolean> {
    try {
      const resp = await fetch(this.urlFor(path), {
        method: "HEAD",
        headers: this.headers,
      });
      return resp.ok;
    } catch {
      return false;
    }
  }

  async readText(path: string): Promise<string> {
    const resp = await fetch(this.urlFor(path), { headers: this.headers });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} reading ${path} from ${this.baseUrl}`);
    }
    return resp.text();
  }

  async readRange(path: string, start: number, end: number): Promise<Uint8Array> {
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
export class InMemoryWeightSource implements WeightSource {
  private readonly files = new Map<string, Uint8Array>();
  private readonly decoder = new TextDecoder();
  private readonly encoder = new TextEncoder();

  constructor(files: Record<string, Uint8Array | ArrayBuffer | string>) {
    for (const [k, v] of Object.entries(files)) {
      if (typeof v === "string") {
        this.files.set(k, this.encoder.encode(v));
      } else if (v instanceof Uint8Array) {
        this.files.set(k, v);
      } else {
        this.files.set(k, new Uint8Array(v));
      }
    }
  }

  async hasFile(path: string): Promise<boolean> {
    return this.files.has(path);
  }

  async readText(path: string): Promise<string> {
    const buf = this.files.get(path);
    if (!buf) {
      throw new Error(`InMemoryWeightSource: missing file '${path}'`);
    }
    return this.decoder.decode(buf);
  }

  async readRange(path: string, start: number, end: number): Promise<Uint8Array> {
    const buf = this.files.get(path);
    if (!buf) {
      throw new Error(`InMemoryWeightSource: missing file '${path}'`);
    }
    return buf.subarray(start, end);
  }
}

/** Parse a safetensors header using only two small range reads (`8` bytes + JSON header). */
export async function parseSafetensorsHeader(
  source: WeightSource,
  shardPath: string,
): Promise<ParsedShardHeader> {
  const lenBytes = await source.readRange(shardPath, 0, 8);
  const view = new DataView(lenBytes.buffer, lenBytes.byteOffset, lenBytes.byteLength);
  const headerLen = Number(view.getBigUint64(0, true));
  const headerBytes = await source.readRange(shardPath, 8, 8 + headerLen);
  const raw = JSON.parse(new TextDecoder().decode(headerBytes)) as Record<string, unknown>;
  const tensors: Record<string, SafetensorsEntry> = {};
  for (const [name, meta] of Object.entries(raw)) {
    if (name === "__metadata__") continue;
    tensors[name] = meta as SafetensorsEntry;
  }
  return {
    shardPath,
    dataStart: 8 + headerLen,
    tensors,
  };
}

/** Skip non-text multimodal weights (vision/audio encoders) so they are never fetched over HTTP. */
function isUnusedMultimodalTensor(name: string): boolean {
  return (
    name.includes("visual.") ||
    name.includes("vision_tower.") ||
    name.includes("vision_model.") ||
    name.includes("audio_tower.") ||
    name.includes("audio_model.") ||
    name.includes("multi_modal_projector.") ||
    name.includes("embed_vision.") ||
    name.includes("embed_audio.")
  );
}

/**
 * Skip safetensors entries that the engine never uses so they are never fetched over HTTP Range
 * or decoded into memory:
 * - multimodal vision/audio weights;
 * - non-float buffers (e.g. Pythia / GPT-NeoX `U8` causal attention masks);
 * - static causal attention mask buffers (`*.attention.bias` / `*.attn.bias` of rank >= 2,
 *   and `*.attention.masked_bias` / `*.attn.masked_bias`).
 */
function isSkippedSafetensorsEntry(name: string, entry: SafetensorsEntry): boolean {
  if (isUnusedMultimodalTensor(name)) return true;
  if (entry.dtype !== "F32" && entry.dtype !== "F16" && entry.dtype !== "BF16") return true;
  if (name.endsWith(".attention.masked_bias") || name.endsWith(".attn.masked_bias")) return true;
  if (
    entry.shape.length >= 2 &&
    (name.endsWith(".attention.bias") || name.endsWith(".attn.bias"))
  ) {
    return true;
  }
  return false;
}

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
export async function streamMlcWeightsToBuilder(
  source: WeightSource,
  addDirect: (
    name: string,
    dtype: string,
    format: string,
    shape: Uint32Array,
    raw: Uint8Array,
  ) => void,
  addQ4Pair: (
    baseName: string,
    totalRows: number,
    cols: number,
    qWeightRaw: Uint8Array,
    qScaleRaw: Uint8Array,
    scaleDtype: string,
    scaleFormat: string,
  ) => void,
  onProgress?: (p: LoadProgress) => void,
  preloadedCacheJson?: string,
): Promise<void> {
  const rawJson = preloadedCacheJson ?? (await source.readText("tensor-cache.json"));
  const manifest = JSON.parse(rawJson) as MlcTensorCacheManifest;

  interface IndexedRec extends MlcTensorRecord {
    shardPath: string;
    formatStr: string;
  }

  const byName = new Map<string, IndexedRec>();
  const orderedNames: string[] = [];
  let totalBytes = 0;

  for (const shard of manifest.records ?? []) {
    for (const rec of shard.records ?? []) {
      if (byName.has(rec.name)) {
        throw new Error(`MLC tensor-cache.json repeats tensor '${rec.name}'`);
      }
      if (rec.byteOffset < 0 || rec.byteOffset + rec.nbytes > shard.nbytes) {
        throw new Error(
          `MLC tensor '${rec.name}' extent [${rec.byteOffset}, ${rec.byteOffset + rec.nbytes}) exceeds shard '${shard.dataPath}' (${shard.nbytes} bytes)`,
        );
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

  if (
    manifest.metadata &&
    typeof manifest.metadata.ParamSize === "number" &&
    byName.size !== manifest.metadata.ParamSize
  ) {
    throw new Error(
      `MLC tensor-cache.json ParamSize (${manifest.metadata.ParamSize}) != parsed record count (${byName.size})`,
    );
  }

  const jobs: Array<
    | { kind: "direct"; rec: IndexedRec }
    | { kind: "q4"; baseName: string; wRec: IndexedRec; sRec: IndexedRec }
  > = [];

  for (const name of orderedNames) {
    if (name.endsWith(".q_scale")) continue;
    const rec = byName.get(name)!;
    if (name.endsWith(".q_weight")) {
      const baseName = name.slice(0, -".q_weight".length);
      const sRec = byName.get(`${baseName}.q_scale`);
      if (!sRec) {
        throw new Error(`MLC q4 tensor '${name}' missing matching '${baseName}.q_scale'`);
      }
      jobs.push({ kind: "q4", baseName, wRec: rec, sRec });
    } else {
      jobs.push({ kind: "direct", rec });
    }
  }

  let loadedBytes = 0;
  for (let i = 0; i < jobs.length; i++) {
    const job = jobs[i];
    if (job.kind === "direct") {
      const r = job.rec;
      const bytes = await source.readRange(r.shardPath, r.byteOffset, r.byteOffset + r.nbytes);
      addDirect(r.name, r.dtype, r.formatStr, Uint32Array.from(r.shape), bytes);
      loadedBytes += r.nbytes;
      if (onProgress) {
        onProgress({
          loadedTensors: i + 1,
          totalTensors: jobs.length,
          loadedBytes,
          totalBytes,
          currentTensor: r.name,
        });
      }
    } else {
      const { baseName, wRec, sRec } = job;
      if (wRec.shape.length !== 2 || sRec.shape.length !== 2) {
        throw new Error(`MLC q4 tensor '${baseName}' expected 2D shapes`);
      }
      const totalRows = wRec.shape[0];
      const cols = wRec.shape[1] * 8;
      const [wBytes, sBytes] = await Promise.all([
        source.readRange(wRec.shardPath, wRec.byteOffset, wRec.byteOffset + wRec.nbytes),
        source.readRange(sRec.shardPath, sRec.byteOffset, sRec.byteOffset + sRec.nbytes),
      ]);
      addQ4Pair(baseName, totalRows, cols, wBytes, sBytes, sRec.dtype, sRec.formatStr);
      loadedBytes += wRec.nbytes + sRec.nbytes;
      if (onProgress) {
        onProgress({
          loadedTensors: i + 1,
          totalTensors: jobs.length,
          loadedBytes,
          totalBytes,
          currentTensor: baseName,
        });
      }
    }
  }
}

/**
 * Stream all text-model tensors from a `WeightSource` into a `WasmWeightBuilder` one tensor
 * at a time so peak wasm linear memory stays bounded by the single largest tensor.
 */
export async function streamWeightsToBuilder(
  source: WeightSource,
  addTensor: (name: string, dtype: string, shape: Uint32Array, raw: Uint8Array) => void,
  onProgress?: (p: LoadProgress) => void,
): Promise<void> {
  let shardFiles: string[] = [];
  let hasIndex = false;
  if (source.hasFile) {
    hasIndex = await source.hasFile("model.safetensors.index.json");
  } else {
    try {
      await source.readText("model.safetensors.index.json");
      hasIndex = true;
    } catch {
      hasIndex = false;
    }
  }

  if (hasIndex) {
    const idxJson = JSON.parse(await source.readText("model.safetensors.index.json")) as {
      weight_map: Record<string, string>;
    };
    const neededShards = new Set<string>();
    for (const [tName, shard] of Object.entries(idxJson.weight_map)) {
      if (!isUnusedMultimodalTensor(tName)) {
        neededShards.add(shard);
      }
    }
    shardFiles = Array.from(neededShards).sort();
  } else {
    shardFiles = ["model.safetensors"];
  }

  const parsedShards = await Promise.all(
    shardFiles.map((s) => parseSafetensorsHeader(source, s)),
  );

  interface TensorJob {
    shardPath: string;
    name: string;
    dtype: string;
    shape: number[];
    absStart: number;
    absEnd: number;
  }

  const jobs: TensorJob[] = [];
  let totalBytes = 0;
  for (const shard of parsedShards) {
    for (const [name, entry] of Object.entries(shard.tensors)) {
      if (isSkippedSafetensorsEntry(name, entry)) continue;
      const [relStart, relEnd] = entry.data_offsets;
      const absStart = shard.dataStart + relStart;
      const absEnd = shard.dataStart + relEnd;
      totalBytes += absEnd - absStart;
      jobs.push({
        shardPath: shard.shardPath,
        name,
        dtype: entry.dtype,
        shape: entry.shape,
        absStart,
        absEnd,
      });
    }
  }

  let loadedBytes = 0;
  for (let i = 0; i < jobs.length; i++) {
    const job = jobs[i];
    const bytes = await source.readRange(job.shardPath, job.absStart, job.absEnd);
    addTensor(job.name, job.dtype, Uint32Array.from(job.shape), bytes);
    loadedBytes += job.absEnd - job.absStart;
    if (onProgress) {
      onProgress({
        loadedTensors: i + 1,
        totalTensors: jobs.length,
        loadedBytes,
        totalBytes,
        currentTensor: job.name,
      });
    }
  }
}
