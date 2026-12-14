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
      if (isUnusedMultimodalTensor(name)) continue;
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
