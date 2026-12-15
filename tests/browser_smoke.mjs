#!/usr/bin/env node
/**
 * Browser WebGPU smoke test for @stdlogits/melatonin in headless Chromium.
 *
 * Compares browser WebGPU (loaded over HTTP Range requests via HttpRangeWeightSource)
 * directly against native melatonin (Metal) on qwen3_tiny (f32 + packed f16) and qwen3_5_tiny
 * (Gated DeltaNet + gated attention), including hooks, KV/recurrent decode, greedy generation,
 * and Tokenizer parity against HF AutoTokenizer.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

function findChromiumExecutable() {
  const cacheRoot = path.join(os.homedir(), "Library", "Caches", "ms-playwright");
  if (fs.existsSync(cacheRoot)) {
    const dirs = fs
      .readdirSync(cacheRoot)
      .filter((d) => d.startsWith("chromium-"))
      .sort()
      .reverse();
    for (const d of dirs) {
      const candidates = [
        path.join(
          cacheRoot,
          d,
          "chrome-mac-arm64",
          "Google Chrome for Testing.app",
          "Contents",
          "MacOS",
          "Google Chrome for Testing",
        ),
        path.join(cacheRoot, d, "chrome-linux", "chrome"),
      ];
      for (const c of candidates) {
        if (fs.existsSync(c)) return c;
      }
    }
  }
  return undefined;
}

function getNativeReference() {
  const py = process.env.PYTHON ?? "python3";
  const script = `
import json, pathlib, numpy as np, melatonin
root = pathlib.Path(${JSON.stringify(ROOT)})
q3_tokens = [3, 19, 44, 128, 7, 91]
q35_tokens = [3, 19, 44, 128, 7, 91]

m3 = melatonin.Model.load(str(root / "fixtures" / "qwen3_tiny"))
hp3 = melatonin.HookProgram()
hp3.read("blocks.0.mlp.act")
hp3.read("blocks.1.attn.z")
out3 = m3.forward(q3_tokens, hooks=hp3)
g3 = list(m3.generate_greedy(q3_tokens[:4], max_new_tokens=16))

hp3_w = melatonin.HookProgram()
vec = np.linspace(-0.2, 0.2, 64, dtype=np.float32)
hp3_w.add("blocks.0.resid_pre", vec, scale=1.0)
hp3_w.set_units("blocks.1.mlp.act", [0, 3, 7], 0.0)
out3_w = m3.forward(q3_tokens, hooks=hp3_w)

# v0.2 native reference: wire v1 + scale_shift_units + PerRow custom_wgsl (d=64 < 256) + StateBank
per_row_wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, _pad: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + params[0] * state[j];
        j += 64u;
    }
}
"""
foot = np.linspace(-0.15, 0.15, 64, dtype=np.float32)
hp3_v2 = melatonin.HookProgram()
hp3_v2.scale_shift_units("blocks.0.mlp.act", [1, 5, 11], [0.5, 0.0, -1.0], [0.25, -0.5, 0.1], positions=[0, 3, 5])
hp3_v2.custom_wgsl("blocks.1.resid_post", per_row_wgsl, params=[0.75], state_slot="foot", workgroups="per_row", positions=[0, 2, 5])
v2_wire_json, v2_wire_bufs = hp3_v2.to_wire()
sess_v2 = m3.new_session(max_seq=32)
sess_v2.create_state_zeros("foot", 64)
sess_v2.write_state("foot", foot)
prep_v2 = m3.prepare_hooks_from_wire(v2_wire_json, v2_wire_bufs)
out3_v2, _ = m3.forward_prepared(q3_tokens, prepared=prep_v2, session=sess_v2)

# v0.3 native reference: declared state_slots + uniform barrier loop + HOOK_FLAG_COLD + before_writes read
v3_wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;
var<workgroup> sh_u: array<f32, 64>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    var acc: f32 = 0.0;
    for (var tile: u32 = 0u; tile < ctx.u0; tile = tile + 1u) {
        sh_u[lid.x] = f32(tile + 1u) * params[0];
        workgroupBarrier();
        acc = acc + sh_u[(lid.x + 1u) & 63u];
        workgroupBarrier();
    }
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + acc;
        j += 64u;
    }
    if (row == ctx.n_rows - 1u && lid.x == 0u) {
        state[0] = state[0] + 1.0;
        state[1] = select(0.0, 1.0, (ctx.flags & 1u) != 0u);
    }
}
"""
hp3_v3 = melatonin.HookProgram()
hp3_v3.declare_state("v3_slot", 4)
hp3_v3.custom_wgsl("blocks.1.resid_post", v3_wgsl, params=[0.02], uniforms=[4, 0], state_slot="v3_slot", workgroups="per_row")
hp3_v3.read("blocks.1.resid_post", tag="pre_post", before_writes=True)
hp3_v3.read("blocks.1.resid_post", tag="after_post", before_writes=False)
v3_wire_json, v3_wire_bufs = hp3_v3.to_wire()
sess_v3 = m3.new_session(max_seq=32)
prep_v3 = m3.prepare_hooks_from_wire(v3_wire_json, v3_wire_bufs)
out3_v3, _ = m3.forward_prepared(q3_tokens, prepared=prep_v3, session=sess_v3)

# C2 native references on qwen3_tiny
hp3_r = melatonin.HookProgram()
hp3_r.read("blocks.1.resid_post")
hp3_r.read("blocks.0.mlp.act")
out3_r = m3.forward(q3_tokens, hooks=hp3_r)
lens_ref = m3.lens_read(out3_r.reads["blocks.1.resid_post"][0], top_k=8, probe_token_ids=[0, 7, 19, 127])
acts0 = out3_r.reads["blocks.0.mlp.act"][0]
scales = np.linspace(0.5, 2.0, acts0.shape[-1], dtype=np.float32)
topu_ref = m3.top_units(acts0, scale_pos=scales, top_k=8)
attn_ref = m3.attn_rows(q3_tokens, layer=1, heads=[1, 3], positions=[0, 5])
emb_ref = m3.embed_rows([3, 19, 44])
nw_ref = m3.neuron_weights(0, [2, 5])
nwd_vecs = np.linspace(-1.0, 1.0, 2 * m3.info["hidden_size"]).astype(np.float32)
nwd_ref = m3.neuron_write_dots(0, nwd_vecs, [5, 2, 0, 63])
samp_ref = m3.sample_next(q3_tokens, temperature=0.8, top_k=16, top_p=0.9, seed=42, return_top_k=6)

# v0.3.1 M1 standalone custom WGSL reference (reducer + uniforms + cold + positions + state)
v31_wgsl = """
struct HookContext {
    batch: u32, seq_len: u32, dim: u32, pos_offset: u32,
    phase: u32, step: u32, pos_start: u32, pos_end: u32,
    n_pos: u32, n_rows: u32, grid_x: u32, flags: u32,
    u0: u32, u1: u32, u2: u32, u3: u32,
    u4: u32, u5: u32, u6: u32, u7: u32,
};
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> ctx: HookContext;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read> positions: array<u32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * ctx.grid_x + wg.x;
    if (row >= ctx.n_rows) { return; }
    let b = row / ctx.n_pos;
    let p = positions[row % ctx.n_pos];
    let base = (b * ctx.seq_len + p) * ctx.dim;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < ctx.u0; k = k + 1u) {
        var v: f32 = 0.0;
        if (lid.x < ctx.dim) { v = x[base + lid.x]; }
        smem[lid.x] = v;
        workgroupBarrier();
        acc = acc + smem[k % ctx.dim] * params[0];
        workgroupBarrier();
    }
    var j = lid.x;
    while (j < ctx.dim) {
        x[base + j] = x[base + j] + acc + f32(p);
        j = j + 64u;
    }
    if (row == ctx.n_rows - 1u && lid.x == 0u) {
        state[0] = acc;
        state[1] = select(0.0, 1.0, (ctx.flags & 1u) != 0u);
    }
}
"""
v31_in = np.linspace(-1.0, 1.0, 6 * 12, dtype=np.float32).reshape(6, 12)
v31_out, v31_st = melatonin.run_custom_wgsl(
    v31_wgsl,
    v31_in,
    params=[0.5],
    uniforms=[3],
    state=np.zeros(2, dtype=np.float32),
    positions=[0, 2, 5],
    workgroups="per_row",
    cold=True,
)
# v0.3.1 M3 resident lens matrix reference (stacked 2 x d x d)
d3 = m3.info["hidden_size"]
v31_lens_mats = np.stack([
    np.eye(d3, dtype=np.float32) * 0.9 + 0.01,
    np.eye(d3, dtype=np.float32) * 0.7 - 0.02,
], axis=0)
v31_lens_h = m3.create_lens_matrix(v31_lens_mats)
hwd_ref = m3.head_write_dots(1, nwd_vecs, [3, 0, 3])
lt_rows = nwd_vecs.reshape(2, 1, -1)
lt_ref_t = m3.lens_transport(lt_rows, [v31_lens_h, None], True, lens_layers=[1, 0])
lt_ref_n = m3.lens_transport(lt_rows, [v31_lens_h, v31_lens_h], False, lens_layers=[1, 0])
v31_lens_ref = m3.lens_read(
    np.asarray(out3_r.reads["blocks.1.resid_post"]).reshape(-1, d3),
    lens_matrix=v31_lens_h,
    lens_layer=1,
    top_k=8,
    probe_token_ids=[0, 7, 19, 127],
)
# v0.3.1 M4 session truncate reference: prefix q3_tokens[:3] + [25, 29]
s3_ref = m3.new_session(32)
m3.forward(q3_tokens[:3], session=s3_ref, logits="none")
v31_trunc_ref = m3.forward([25, 29], session=s3_ref, logits="all")

m35 = melatonin.Model.load(str(root / "fixtures" / "qwen3_5_tiny"))
hp35 = melatonin.HookProgram()
hp35.read("blocks.0.attn.query_key")
hp35.read("blocks.0.attn.query_read")
hp35.read("blocks.2.attn.z")
out35 = m35.forward(q35_tokens, hooks=hp35)
g35 = list(m35.generate_greedy(q35_tokens[:4], max_new_tokens=16))

# v0.4.2 norm_weights & forward_top_k references on qwen3_tiny
v42_ln1 = m3.norm_weights("blocks.0.ln1")["weight"].tolist()
v42_norm_final = m3.norm_weights("norm_final")["weight"].tolist()
v42_fwd_topk = m3.forward_top_k(
    q3_tokens,
    32,
    bias={3: 4.0, 17: -2.5},
    penalties={"presence": 0.5, "frequency": 0.2, "counts": {3: 2, 11: 3}},
)
v42_fwd_topk_ids = v42_fwd_topk["ids"].tolist()
v42_fwd_topk_logits = v42_fwd_topk["logits"].tolist()

# Optional tokenizer reference from cached Qwen/Qwen3-0.6B
tok_ref = None
snaps = sorted((pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots").glob("*"))
if snaps and (snaps[-1] / "tokenizer.json").exists():
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(snaps[-1], local_files_only=True)
    text = "The capital of France is Paris."
    tok_ref = {
        "tokenizer_path": str(snaps[-1] / "tokenizer.json"),
        "text": text,
        "ids": tk.encode(text, add_special_tokens=False),
        "word": "Paris",
        "word_id": tk.encode(" Paris", add_special_tokens=False)[0],
    }

print(json.dumps({
    "q3_tokens": q3_tokens,
    "q3_logits": np.asarray(out3.logits).ravel().tolist(),
    "q3_mlp_act": np.asarray(out3.reads["blocks.0.mlp.act"]).ravel().tolist(),
    "q3_attn_z": np.asarray(out3.reads["blocks.1.attn.z"]).ravel().tolist(),
    "q3_hook_logits": np.asarray(out3_w.logits).ravel().tolist(),
    "q3_v2_wire_json": v2_wire_json,
    "q3_v2_wire_bufs": [b.tolist() for b in v2_wire_bufs],
    "q3_v2_foot": foot.tolist(),
    "q3_v2_logits": np.asarray(out3_v2.logits).ravel().tolist(),
    "q3_v3_wire_json": v3_wire_json,
    "q3_v3_wire_bufs": [b.tolist() for b in v3_wire_bufs],
    "q3_v3_logits": np.asarray(out3_v3.logits).ravel().tolist(),
    "q3_v3_pre": np.asarray(out3_v3.reads["pre_post"]).ravel().tolist(),
    "q3_v3_after": np.asarray(out3_v3.reads["after_post"]).ravel().tolist(),
    "q3_greedy": g3,
    "q3_lens_ids": np.asarray(lens_ref["top_ids"]).ravel().tolist(),
    "q3_lens_probs": np.asarray(lens_ref["top_probs"]).ravel().tolist(),
    "q3_lens_probes": np.asarray(lens_ref["probe_probs"]).ravel().tolist(),
    "q3_topu_pos_ids": np.asarray(topu_ref["pos_ids"]).ravel().tolist(),
    "q3_topu_pos_scores": np.asarray(topu_ref["pos_scores"]).ravel().tolist(),
    "q3_attn_rows": np.asarray(attn_ref).ravel().tolist(),
    "q3_embed_rows": np.asarray(emb_ref).ravel().tolist(),
    "q3_nw_down": np.asarray(nw_ref["down"]).ravel().tolist(),
    "q3_nwd_vecs": nwd_vecs.tolist(),
    "q3_nwd": np.asarray(nwd_ref).ravel().tolist(),
    "q3_hwd": np.asarray(hwd_ref).ravel().tolist(),
    "q3_lt_t": np.asarray(lt_ref_t).ravel().tolist(),
    "q3_lt_n": np.asarray(lt_ref_n).ravel().tolist(),
    "q3_samp_tok": int(samp_ref["token_id"]),
    "q3_samp_ent": float(samp_ref["entropy"]),
    "q3_samp_top_probs": list(samp_ref["top_probs"]),
    "v31_wgsl": v31_wgsl,
    "v31_in": v31_in.ravel().tolist(),
    "v31_out": v31_out.ravel().tolist(),
    "v31_st": v31_st.ravel().tolist(),
    "v31_lens_mats": v31_lens_mats.ravel().tolist(),
    "v31_lens_ids": np.asarray(v31_lens_ref["top_ids"]).ravel().tolist(),
    "v31_lens_probs": np.asarray(v31_lens_ref["top_probs"]).ravel().tolist(),
    "v31_trunc_logits": np.asarray(v31_trunc_ref.logits).ravel().tolist(),
    "q35_tokens": q35_tokens,
    "q35_logits": np.asarray(out35.logits).ravel().tolist(),
    "q35_query_key": np.asarray(out35.reads["blocks.0.attn.query_key"]).ravel().tolist(),
    "q35_query_read": np.asarray(out35.reads["blocks.0.attn.query_read"]).ravel().tolist(),
    "q35_attn_z": np.asarray(out35.reads["blocks.2.attn.z"]).ravel().tolist(),
    "q35_greedy": g35,
    "v42_ln1": v42_ln1,
    "v42_norm_final": v42_norm_final,
    "v42_fwd_topk_ids": v42_fwd_topk_ids,
    "v42_fwd_topk_logits": v42_fwd_topk_logits,
    "tok_ref": {
        "tokenizer_path": str(snaps[-1] / "tokenizer.json"),
        "text": text,
        "ids": tk.encode(text, add_special_tokens=False),
        "word": "Paris",
        "word_id": tk.encode("Paris", add_special_tokens=False)[0],
        "spaced_word": " Paris",
        "spaced_word_id": tk.encode(" Paris", add_special_tokens=False)[0],
    } if snaps and (snaps[-1] / "tokenizer.json").exists() else None,
}))
`;
  const env = {
    ...process.env,
    HF_HUB_OFFLINE: "1",
    PYTHONPATH: `${ROOT}/python:${ROOT}/python/build`,
  };
  const stdout = execFileSync(py, ["-c", script], { env, maxBuffer: 64 * 1024 * 1024 });
  return JSON.parse(stdout.toString("utf8"));
}

function startStaticRangeServer(tokPath) {
  let rangeRequests = 0;
  const mime = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".safetensors": "application/octet-stream",
  };
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    if (urlPath === "/") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end("<!doctype html><html><body>melatonin browser smoke</body></html>");
      return;
    }
    if (urlPath === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    let filePath;
    if (urlPath === "/tokenizer.json" && tokPath) {
      filePath = tokPath;
    } else {
      const rel = urlPath.replace(/^\/+/, "");
      if (!rel.startsWith("dist/") && !rel.startsWith("fixtures/")) {
        res.writeHead(403);
        res.end("forbidden");
        return;
      }
      filePath = path.join(ROOT, rel);
    }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath);
    const contentType = mime[ext] || "application/octet-stream";

    if (req.method === "HEAD") {
      res.writeHead(200, {
        "Content-Type": contentType,
        "Content-Length": stat.size,
        "Accept-Ranges": "bytes",
      });
      res.end();
      return;
    }

    const range = req.headers.range;
    if (range) {
      const m = /bytes=(\d+)-(\d*)/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
        const len = end - start + 1;
        rangeRequests++;
        res.writeHead(206, {
          "Content-Type": contentType,
          "Content-Range": `bytes ${start}-${end}/${stat.size}`,
          "Accept-Ranges": "bytes",
          "Content-Length": len,
        });
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }
    }

    res.writeHead(200, {
      "Content-Type": contentType,
      "Content-Length": stat.size,
      "Accept-Ranges": "bytes",
    });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({
        server,
        url: `http://127.0.0.1:${addr.port}`,
        getRangeRequests: () => rangeRequests,
      });
    });
  });
}

function maxAbs(a, b) {
  if (a.length !== b.length) throw new Error(`len mismatch ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

function cosSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

async function main() {
  const ref = getNativeReference();
  const { server, url, getRangeRequests } = await startStaticRangeServer(ref.tok_ref?.tokenizer_path);
  const execPath = findChromiumExecutable();

  let browser;
  try {
    browser = await chromium.launch({
      headless: true,
      executablePath: execPath,
      args: [
        "--headless=new",
        "--enable-unsafe-webgpu",
        "--use-angle=metal",
        "--enable-features=Vulkan,UseSkiaRenderer",
        "--no-sandbox",
      ],
    });
    const page = await browser.newPage();
    page.on("console", (msg) => {
      if (msg.type() === "error") console.error("[browser error]", msg.text());
    });
    page.on("pageerror", (err) => console.error("[pageerror]", err));

    await page.goto(url);
    const res = await page.evaluate(
      async ({ baseUrl, q3Tokens, q35Tokens, tokText, tokWord, tokSpacedWord, v2WireJson, v2WireBufs, v2Foot, v3WireJson, v3WireBufs, v31Wgsl, v31In, v31LensMats, nwdVecs }) => {
        const mod = await import(`${baseUrl}/dist/index.js`);
        const ctx = await mod.initMelatonin(`${baseUrl}/dist/wasm/melatonin_wasm_bg.wasm`);

        // 1. qwen3_tiny in f32 over HTTP Range requests
        const src3 = new mod.HttpRangeWeightSource(`${baseUrl}/fixtures/qwen3_tiny`);
        const m3 = await mod.MelatoninModel.load(src3, { context: ctx, weightDtype: "f32" });
        const hp3 = new mod.HookProgram().read("blocks.0.mlp.act").read("blocks.1.attn.z");
        const out3 = await m3.forward(q3Tokens, { hooks: hp3 });

        // Step-by-step KV decode check
        const sess3 = m3.newSession(32);
        const stepLogits3 = [];
        for (const t of q3Tokens) {
          const r = await m3.forward([t], { session: sess3 });
          stepLogits3.push(...r.logits);
        }
        sess3.free();

        // Hooks: resid add + neuron zero ablation
        const vec = new Float32Array(64);
        for (let i = 0; i < 64; i++) vec[i] = -0.2 + (0.4 * i) / 63;
        const hp3W = new mod.HookProgram()
          .add("blocks.0.resid_pre", vec, { scale: 1.0 })
          .setUnits("blocks.1.mlp.act", [0, 3, 7], 0.0);
        const prep3W = m3.prepareHooks(hp3W);
        const out3W = await m3.forward(q3Tokens, { hooks: prep3W });
        // Toggle all inactive -> must match unhooked baseline logits
        prep3W.setAllActive(false);
        const out3WOff = await m3.forward(q3Tokens, { hooks: prep3W });
        prep3W.free();

        // v0.2 wire format v1 + PerRow custom_wgsl (d=64 < 256) + @binding(4) positions + StateBank in-place ops
        let rejectedBadWire = false;
        try {
          m3.prepareHooksFromWire(JSON.stringify({ format: 99, actions: [] }), []);
        } catch (_e) {
          rejectedBadWire = true;
        }
        const prepV2 = m3.prepareHooksFromWire(v2WireJson, v2WireBufs);
        const sessV2 = m3.newSession(32);
        sessV2.createStateZeros("foot", 64);
        const hasBeforeReset = sessV2.hasState("foot");
        sessV2.writeState("foot", v2Foot);
        const out3V2 = await m3.forward(q3Tokens, { session: sessV2, hooks: prepV2 });
        sessV2.zeroState("foot");
        const footZeroed = Array.from(await sessV2.getState("foot"));
        sessV2.reset();
        const hasAfterReset = sessV2.hasState("foot");
        sessV2.free();
        prepV2.free();

        // v0.3: declared state_slots surviving reset, uniform barrier loop + HOOK_FLAG_COLD, before_writes read
        const prepV3 = m3.prepareHooksFromWire(v3WireJson, v3WireBufs);
        const sessV3 = m3.newSession(32);
        const out3V3 = await m3.forward(q3Tokens, { session: sessV3, hooks: prepV3 });
        const v3StateCold = Array.from(await sessV3.getState("v3_slot"));
        await m3.forward([q3Tokens[0]], { session: sessV3, hooks: prepV3 });
        const v3StateWarm = Array.from(await sessV3.getState("v3_slot"));
        sessV3.reset();
        const v3HasAfterReset = sessV3.hasState("v3_slot");
        const v3StateAfterReset = Array.from(await sessV3.getState("v3_slot"));
        const out3V3Replay = await m3.forward(q3Tokens, { session: sessV3, hooks: prepV3 });
        sessV3.clearState();
        const v3HasAfterClear = sessV3.hasState("v3_slot");
        sessV3.free();
        prepV3.free();

        const g3 = Array.from(await m3.generateGreedy(q3Tokens.slice(0, 4), 16));

        // C2 ops in browser WebGPU
        const hp3R = new mod.HookProgram().read("blocks.1.resid_post").read("blocks.0.mlp.act");
        const out3R = await m3.forward(q3Tokens, { hooks: hp3R });
        const lensOut = await m3.lensRead(out3R.reads["blocks.1.resid_post"].data, {
          nRows: q3Tokens.length,
          topK: 8,
          probeTokenIds: [0, 7, 19, 127],
        });
        const acts0 = out3R.reads["blocks.0.mlp.act"].data;
        const nUnits = acts0.length / q3Tokens.length;
        const scales = new Float32Array(nUnits);
        for (let i = 0; i < nUnits; i++) scales[i] = 0.5 + (1.5 * i) / (nUnits - 1);
        const topuOut = await m3.topUnits(acts0, scales, { nRows: q3Tokens.length, topK: 8 });
        const attnOut = await m3.attnRows(q3Tokens, 1, { heads: [1, 3], positions: [0, 5] });
        const embOut = await m3.embedRows([3, 19, 44]);
        const nwOut = await m3.neuronWeights(0, [2, 5]);
        const nwdOut = await m3.neuronWriteDots(0, new Float32Array(nwdVecs), [5, 2, 0, 63]);
        const sampOut = await m3.sampleNext(q3Tokens, {
          temperature: 0.8,
          topK: 16,
          topP: 0.9,
          seed: 42,
          returnTopK: 6,
        });

        // v0.3.1 M1: standalone runCustomWgsl without a model
        const v31Custom = await ctx.runCustomWgsl(v31Wgsl, new Float32Array(v31In), {
          shape: [6, 12],
          params: [0.5],
          uniforms: [3],
          state: [0, 0],
          positions: { indices: [0, 2, 5] },
          workgroups: "per_row",
          cold: true,
        });

        // v0.3.1 M2: logits modes ("none", "last", { positions })
        const out3None = await m3.forward(q3Tokens, { logits: "none" });
        const out3Last = await m3.forward(q3Tokens, { logits: "last" });
        const out3Pos = await m3.forward(q3Tokens, { logits: { positions: [0, 3, 5] } });

        // v0.3.1 M3: resident MelatoninLensMatrix (stacked 2 x d x d)
        const v31LensHandle = m3.createLensMatrix(new Float32Array(v31LensMats));
        const hwdOut = await m3.headWriteDots(1, new Float32Array(nwdVecs), [3, 0, 3]);
        const ltT = await m3.lensTransport(new Float32Array(nwdVecs), [v31LensHandle, null], { transpose: true, lensLayers: [1, 0] });
        const ltN = await m3.lensTransport(new Float32Array(nwdVecs), [v31LensHandle, v31LensHandle], { transpose: false, lensLayers: [1, 0] });
        const v31LensOut = await m3.lensRead(out3R.reads["blocks.1.resid_post"].data, {
          nRows: q3Tokens.length,
          lensMatrix: v31LensHandle,
          lensLayer: 1,
          topK: 8,
          probeTokenIds: [0, 7, 19, 127],
        });
        const v31LensMeta = {
          dModel: v31LensHandle.dModel,
          numLayers: v31LensHandle.numLayers,
          byteSize: v31LensHandle.byteSize,
        };
        v31LensHandle.free();

        // v0.3.1 M4: session.truncate on dense KV cache
        const sessTrunc = m3.newSession(32);
        await m3.forward(q3Tokens, { session: sessTrunc, logits: "none" });
        sessTrunc.truncate(3);
        const truncPosAfter = sessTrunc.pos;
        const out3Trunc = await m3.forward([25, 29], { session: sessTrunc });
        sessTrunc.free();

        // v0.4.2: normSites / normWeights + exact device-side topK (262k k=1024 + ties) + forwardTopK
        const v42NormSites = m3.normSites();
        const v42Ln1 = await m3.normWeights("blocks.0.ln1");
        const v42NormFinal = await m3.normWeights("norm_final");
        const v42FwdTopK = await m3.forwardTopK(q3Tokens, 32, {
          bias: { 3: 4.0, 17: -2.5 },
          penalties: { presence: 0.5, frequency: 0.2, counts: { 3: 2, 11: 3 } },
        });

        // Standalone 262k exact top-1024 with ties, bias, and penalties + all-equal -0.0/+0.0 row
        const bigV = 262144;
        const bigRow = new Float32Array(bigV);
        let st = 0x12345678;
        for (let i = 0; i < bigV; i++) {
          st = (Math.imul(st, 1664525) + 1013904223) >>> 0;
          bigRow[i] = ((st >>> 8) / 16777216 - 0.5) * 20.0;
        }
        for (let i = 500; i < 1200; i += 3) bigRow[i] = 9.75;
        const bigBias = new Map([[7, 15.0], [262140, 18.0], [500, -3.0]]);
        const bigPen = { presence: 0.6, frequency: 0.25, counts: new Map([[7, 3], [262140, 1]]) };
        const bigTopK = await ctx.topK(bigRow, 1024, { bias: bigBias, penalties: bigPen });
        // Verify exact match against JS host sort
        const adj = new Float32Array(bigRow);
        adj[7] = Math.fround(adj[7] - Math.fround(Math.fround(0.25 * 3) + 0.6));
        adj[262140] = Math.fround(adj[262140] - Math.fround(Math.fround(0.25 * 1) + 0.6));
        adj[7] = Math.fround(adj[7] + 15.0);
        adj[262140] = Math.fround(adj[262140] + 18.0);
        adj[500] = Math.fround(adj[500] - 3.0);
        const hostIdx = Array.from({ length: bigV }, (_, i) => i);
        hostIdx.sort((a, b) => (adj[b] !== adj[a] ? adj[b] - adj[a] : a - b));
        let bigTopKExact = bigTopK.ids.length === 1024;
        for (let i = 0; i < 1024 && bigTopKExact; i++) {
          const eid = hostIdx[i];
          if (bigTopK.ids[i] !== eid || bigTopK.logits[i] !== adj[eid]) bigTopKExact = false;
        }
        // All-equal 262k row mixing +0.0 and -0.0 -> lowest 1024 ids
        const allEq = new Float32Array(bigV);
        for (let i = 0; i < bigV; i++) allEq[i] = i % 2 === 0 ? 0.0 : -0.0;
        const eqTopK = await ctx.topK(allEq, 1024);
        let eqTopKExact = eqTopK.ids.length === 1024;
        for (let i = 0; i < 1024 && eqTopKExact; i++) {
          if (eqTopK.ids[i] !== i) eqTopKExact = false;
        }

        // v0.4.2: typed device loss + deviceLost promise + onDeviceLost callback on a separate context
        const ctx2 = await mod.initMelatonin(`${baseUrl}/dist/wasm/melatonin_wasm_bg.wasm`);
        let lostCbReason = null;
        ctx2.onDeviceLost((info) => {
          lostCbReason = info.reason;
        });
        ctx2.destroy();
        const lostInfo = await ctx2.deviceLost;
        const lostFlag = ctx2.isDeviceLost;
        let lostErrTyped = false;
        let lostErrCode = null;
        try {
          await ctx2.runCustomWgsl(v31Wgsl, new Float32Array(v31In), { shape: [6, 12] });
        } catch (err) {
          lostErrTyped = err instanceof mod.MelatoninGpuError && mod.MelatoninGpuError.isDeviceLost(err);
          lostErrCode = err?.code ?? null;
        }

        // v0.5.0 M1/M3/M4: lensReadLayers (per-layer handles + stacked + fused aggregate),
        // encoder-only SAE (no wDec), and packed multi-layer last-position reads + logits="last".
        const d3 = m3.info.hidden_size;
        const nL3 = m3.info.num_layers;
        const hpV5 = new mod.HookProgram();
        for (let l = 0; l < nL3; l++) {
          hpV5.read(`blocks.${l}.resid_post`, { tag: `v5.r.${l}`, positions: "last" });
        }
        const prepV5 = m3.prepareHooks(hpV5);
        const outV5 = await m3.forward(q3Tokens, { hooks: prepV5, logits: "last" });
        prepV5.free();
        const v5StackedVecs = new Float32Array(nL3 * d3);
        for (let l = 0; l < nL3; l++) {
          v5StackedVecs.set(outV5.reads[`v5.r.${l}`].data, l * d3);
        }
        const v5Handles = [];
        const v5StackedMatData = new Float32Array(nL3 * d3 * d3);
        for (let l = 0; l < nL3; l++) {
          const mat = new Float32Array(d3 * d3);
          for (let i = 0; i < d3; i++) {
            mat[i * d3 + i] = 1.0 + 0.05 * l;
            mat[i * d3 + ((i + 1) % d3)] = 0.02 * (l + 1);
          }
          v5StackedMatData.set(mat, l * d3 * d3);
          v5Handles.push(m3.createLensMatrix(mat));
        }
        const v5StackedHandle = m3.createLensMatrix(v5StackedMatData);
        const v5Probes = [0, 7, 19, 127];
        const v5LayersList = await m3.lensReadLayers(v5StackedVecs, {
          nLayers: nL3,
          lensMatrices: v5Handles,
          topK: 8,
          probeTokenIds: v5Probes,
          aggregateTopW: 10,
        });
        const v5LayersStacked = await m3.lensReadLayers(v5StackedVecs, {
          nLayers: nL3,
          lensMatrices: v5StackedHandle,
          topK: 8,
          probeTokenIds: v5Probes,
          aggregateTopW: 10,
        });
        const v5Ref0 = await m3.lensRead(v5StackedVecs.subarray(0, d3), {
          nRows: 1,
          lensMatrix: v5Handles[0],
          topK: 8,
          probeTokenIds: v5Probes,
        });
        const v5Ref1 = await m3.lensRead(v5StackedVecs.subarray(d3, 2 * d3), {
          nRows: 1,
          lensMatrix: v5Handles[1],
          topK: 8,
          probeTokenIds: v5Probes,
        });
        let v5LensExact =
          v5LayersList.aggregate !== null &&
          v5LayersList.aggregate.topW === 10 &&
          v5LayersList.aggregate.nLayers === nL3 &&
          v5LayersList.aggregate.perLayerProbs.length === 10 * nL3 &&
          JSON.stringify(Array.from(v5LayersList.topIds)) ===
            JSON.stringify(Array.from(v5LayersStacked.topIds)) &&
          JSON.stringify(Array.from(v5LayersList.aggregate.ids)) ===
            JSON.stringify(Array.from(v5LayersStacked.aggregate.ids));
        for (let i = 0; i < 8 && v5LensExact; i++) {
          if (
            v5LayersList.topIds[i] !== v5Ref0.topIds[i] ||
            Math.abs(v5LayersList.topProbs[i] - v5Ref0.topProbs[i]) > 1e-5 ||
            v5LayersList.topIds[8 + i] !== v5Ref1.topIds[i] ||
            Math.abs(v5LayersList.topProbs[8 + i] - v5Ref1.topProbs[i]) > 1e-5
          ) {
            v5LensExact = false;
          }
        }
        // Check aggregate strength equals mean of returned perLayerProbs
        for (let r = 0; r < 10 && v5LensExact; r++) {
          let sum = 0;
          for (let l = 0; l < nL3; l++) sum += v5LayersList.aggregate.perLayerProbs[r * nL3 + l];
          if (Math.abs(v5LayersList.aggregate.strengths[r] - sum / nL3) > 1e-5) {
            v5LensExact = false;
          }
        }
        for (const h of v5Handles) h.free();
        v5StackedHandle.free();

        // Encoder-only SAE (omit wDec) vs full SAE
        const saeF = 128;
        const saeWEnc = new Float32Array(saeF * d3);
        const saeBEnc = new Float32Array(saeF);
        const saeWDec = new Float32Array(d3 * saeF);
        const saeBDec = new Float32Array(d3);
        const saeThr = new Float32Array(saeF).fill(0.05);
        for (let i = 0; i < saeWEnc.length; i++) saeWEnc[i] = Math.sin(i * 0.37) * 0.2;
        for (let i = 0; i < saeWDec.length; i++) saeWDec[i] = Math.cos(i * 0.23) * 0.2;
        for (let i = 0; i < d3; i++) saeBDec[i] = 0.01 * i;
        const saeFull = m3.createSae({
          dModel: d3,
          nFeatures: saeF,
          wEnc: saeWEnc,
          bEnc: saeBEnc,
          wDec: saeWDec,
          bDec: saeBDec,
          threshold: saeThr,
          subtractBDec: true,
        });
        const saeEncOnly = m3.createSae({
          dModel: d3,
          nFeatures: saeF,
          wEnc: saeWEnc,
          bEnc: saeBEnc,
          bDec: saeBDec,
          threshold: saeThr,
          subtractBDec: true,
        });
        const saeEncRow = v5StackedVecs.subarray(0, d3);
        const saeFullTop = await saeFull.encodeTopK(saeEncRow, 12, 1);
        const saeOnlyTop = await saeEncOnly.encodeTopK(saeEncRow, 12, 1);
        let saeDecodeRejected = false;
        try {
          await saeEncOnly.decode(new Float32Array(saeF), 1);
        } catch (_e) {
          saeDecodeRejected = true;
        }
        const v5SaeChecks = {
          fullHasDecoder: saeFull.hasDecoder,
          onlyHasDecoder: saeEncOnly.hasDecoder,
          byteSizeHalved: saeEncOnly.byteSize < saeFull.byteSize * 0.6,
          topIdsMatch:
            JSON.stringify(Array.from(saeFullTop.ids)) ===
            JSON.stringify(Array.from(saeOnlyTop.ids)),
          topActsMatch:
            JSON.stringify(Array.from(saeFullTop.acts)) ===
            JSON.stringify(Array.from(saeOnlyTop.acts)),
          decodeRejected: saeDecodeRejected,
        };
        saeFull.free();
        saeEncOnly.free();

        m3.free();

        // 2. qwen3_tiny in packed f16 weights (browser default!)
        const m3f16 = await mod.MelatoninModel.load(src3, { context: ctx, weightDtype: "f16" });
        const out3f16 = await m3f16.forward(q3Tokens);
        const g3f16 = Array.from(await m3f16.generateGreedy(q3Tokens.slice(0, 4), 16));
        m3f16.free();

        // 3. qwen3_5_tiny (Gated DeltaNet + gated attn) in f32
        const src35 = new mod.HttpRangeWeightSource(`${baseUrl}/fixtures/qwen3_5_tiny`);
        const m35 = await mod.MelatoninModel.load(src35, { context: ctx, weightDtype: "f32" });
        const hp35 = new mod.HookProgram()
          .read("blocks.0.attn.query_key")
          .read("blocks.0.attn.query_read")
          .read("blocks.2.attn.z");
        const out35 = await m35.forward(q35Tokens, { hooks: hp35 });

        // Step-by-step recurrent + KV decode check
        const sess35 = m35.newSession(32);
        const stepLogits35 = [];
        for (const t of q35Tokens) {
          const r = await m35.forward([t], { session: sess35 });
          stepLogits35.push(...r.logits);
        }
        // v0.3.1 M4: DeltaNet session refuses non-zero truncation, allows truncate(0)
        let q35TruncRefused = false;
        try {
          sess35.truncate(2);
        } catch (_e) {
          q35TruncRefused = true;
        }
        sess35.truncate(0);
        const q35PosAfterZeroTrunc = sess35.pos;
        sess35.free();
        const g35 = Array.from(await m35.generateGreedy(q35Tokens.slice(0, 4), 16));
        m35.free();

        // 4. Optional Tokenizer check
        let tokOut = null;
        if (tokText) {
          const tj = await (await fetch(`${baseUrl}/tokenizer.json`)).text();
          const tk = mod.Tokenizer.fromJson(tj);
          const ids = tk.encode(tokText);
          tokOut = {
            ids,
            decoded: tk.decode(ids),
            wordId: tk.resolveSingleToken(tokWord),
            spacedWordId: tk.resolveSingleToken(tokSpacedWord),
          };
        }

        return {
          adapter: ctx.adapterName,
          adapterInfo: ctx.adapterInfo,
          maxBinding: ctx.maxStorageBufferBindingSize,
          v42Checks: {
            hasLn1Site: v42NormSites.includes("blocks.0.ln1"),
            hasNormFinalSite: v42NormSites.includes("norm_final"),
            ln1Kind: v42Ln1.kind,
            ln1BiasIsNull: v42Ln1.bias === null,
            ln1Weight: Array.from(v42Ln1.weight),
            normFinalWeight: Array.from(v42NormFinal.weight),
            fwdTopKIds: Array.from(v42FwdTopK.ids),
            fwdTopKLogits: Array.from(v42FwdTopK.logits),
            bigTopKExact,
            eqTopKExact,
            lostReason: lostInfo.reason,
            lostCbReason,
            lostFlag,
            lostErrTyped,
            lostErrCode,
          },
          v5Checks: {
            v5LensExact,
            v5SaeChecks,
            v5LastLogits: Array.from(outV5.logits),
          },
          q3Logits: Array.from(out3.logits),
          q3StepLogits: stepLogits3,
          q3MlpAct: Array.from(out3.reads["blocks.0.mlp.act"].data),
          q3AttnZ: Array.from(out3.reads["blocks.1.attn.z"].data),
          q3HookLogits: Array.from(out3W.logits),
          q3HookOffLogits: Array.from(out3WOff.logits),
          q3V2Logits: Array.from(out3V2.logits),
          v2Checks: {
            rejectedBadWire,
            hasBeforeReset,
            hasAfterReset,
            footZeroMax: Math.max(...footZeroed.map((v) => Math.abs(v))),
          },
          q3V3Logits: Array.from(out3V3.logits),
          q3V3ReplayLogits: Array.from(out3V3Replay.logits),
          q3V3Pre: Array.from(out3V3.reads["pre_post"].data),
          q3V3After: Array.from(out3V3.reads["after_post"].data),
          v3Checks: {
            v3StateCold,
            v3StateWarm,
            v3HasAfterReset,
            v3StateAfterReset,
            v3HasAfterClear,
          },
          q3Greedy: g3,
          q3LensIds: Array.from(lensOut.topIds),
          q3LensProbs: Array.from(lensOut.topProbs),
          q3LensProbes: Array.from(lensOut.probeProbs),
          q3TopuPosIds: Array.from(topuOut.posIds),
          q3TopuPosScores: Array.from(topuOut.posScores),
          q3AttnRows: Array.from(attnOut.data),
          q3EmbedRows: Array.from(embOut),
          q3NwDown: Array.from(nwOut.down),
          q3Nwd: Array.from(nwdOut),
          q3Hwd: Array.from(hwdOut),
          q3LtT: Array.from(ltT),
          q3LtN: Array.from(ltN),
          q3SampTok: sampOut.tokenId,
          q3SampEnt: sampOut.entropy,
          q3SampTopProbs: Array.from(sampOut.topProbs),
          v31CustomData: Array.from(v31Custom.data),
          v31CustomShape: v31Custom.shape,
          v31CustomState: v31Custom.state ? Array.from(v31Custom.state) : null,
          v31NoneLen: out3None.logits.length,
          v31NoneShape: out3None.logitsShape,
          v31LastLogits: Array.from(out3Last.logits),
          v31LastShape: out3Last.logitsShape,
          v31PosLogits: Array.from(out3Pos.logits),
          v31PosShape: out3Pos.logitsShape,
          v31LensMeta,
          v31LensIds: Array.from(v31LensOut.topIds),
          v31LensProbs: Array.from(v31LensOut.topProbs),
          v31TruncPosAfter: truncPosAfter,
          v31TruncLogits: Array.from(out3Trunc.logits),
          v31Q35TruncRefused: q35TruncRefused,
          v31Q35PosAfterZeroTrunc: q35PosAfterZeroTrunc,
          q3F16Logits: Array.from(out3f16.logits),
          q3F16Greedy: g3f16,
          q35Logits: Array.from(out35.logits),
          q35StepLogits: stepLogits35,
          q35QueryKey: Array.from(out35.reads["blocks.0.attn.query_key"].data),
          q35QueryRead: Array.from(out35.reads["blocks.0.attn.query_read"].data),
          q35AttnZ: Array.from(out35.reads["blocks.2.attn.z"].data),
          q35Greedy: g35,
          tokOut,
        };
      },
      {
        baseUrl: url,
        q3Tokens: ref.q3_tokens,
        q35Tokens: ref.q35_tokens,
        tokText: ref.tok_ref?.text ?? null,
        tokWord: ref.tok_ref?.word ?? null,
        tokSpacedWord: ref.tok_ref?.spaced_word ?? null,
        v2WireJson: ref.q3_v2_wire_json,
        v2WireBufs: ref.q3_v2_wire_bufs,
        v2Foot: ref.q3_v2_foot,
        v3WireJson: ref.q3_v3_wire_json,
        v3WireBufs: ref.q3_v3_wire_bufs,
        v31Wgsl: ref.v31_wgsl,
        v31In: ref.v31_in,
        nwdVecs: ref.q3_nwd_vecs,
        v31LensMats: ref.v31_lens_mats,
      },
    );

    const checks = [
      ["qwen3_tiny f32 logits vs native", maxAbs(res.q3Logits, ref.q3_logits), cosSim(res.q3Logits, ref.q3_logits), 1e-5],
      ["qwen3_tiny f32 step decode vs prefill", maxAbs(res.q3StepLogits, res.q3Logits), cosSim(res.q3StepLogits, res.q3Logits), 1e-5],
      ["qwen3_tiny f32 blocks.0.mlp.act", maxAbs(res.q3MlpAct, ref.q3_mlp_act), cosSim(res.q3MlpAct, ref.q3_mlp_act), 1e-5],
      ["qwen3_tiny f32 blocks.1.attn.z", maxAbs(res.q3AttnZ, ref.q3_attn_z), cosSim(res.q3AttnZ, ref.q3_attn_z), 1e-5],
      ["qwen3_tiny f32 hooks (add+setUnits)", maxAbs(res.q3HookLogits, ref.q3_hook_logits), cosSim(res.q3HookLogits, ref.q3_hook_logits), 1e-5],
      ["qwen3_tiny f32 hooks inactive mask", maxAbs(res.q3HookOffLogits, res.q3Logits), cosSim(res.q3HookOffLogits, res.q3Logits), 0],
      ["qwen3_tiny f32 wire v1 (scaleShift+PerRow)", maxAbs(res.q3V2Logits, ref.q3_v2_logits), cosSim(res.q3V2Logits, ref.q3_v2_logits), 1e-5],
      ["qwen3_tiny f32 v0.3 wire (uniforms+state)", maxAbs(res.q3V3Logits, ref.q3_v3_logits), cosSim(res.q3V3Logits, ref.q3_v3_logits), 1e-5],
      ["qwen3_tiny f32 v0.3 replay after reset", maxAbs(res.q3V3ReplayLogits, res.q3V3Logits), cosSim(res.q3V3ReplayLogits, res.q3V3Logits), 0],
      ["qwen3_tiny f32 v0.3 beforeWrites read", maxAbs(res.q3V3Pre, ref.q3_v3_pre), cosSim(res.q3V3Pre, ref.q3_v3_pre), 1e-5],
      ["qwen3_tiny f32 v0.3 post-write read", maxAbs(res.q3V3After, ref.q3_v3_after), cosSim(res.q3V3After, ref.q3_v3_after), 1e-5],
      ["qwen3_tiny f32 C2 lensRead probs", maxAbs(res.q3LensProbs, ref.q3_lens_probs), cosSim(res.q3LensProbs, ref.q3_lens_probs), 1e-6],
      ["qwen3_tiny f32 C2 lensRead probes", maxAbs(res.q3LensProbes, ref.q3_lens_probes), cosSim(res.q3LensProbes, ref.q3_lens_probes), 1e-6],
      ["qwen3_tiny f32 C2 topUnits scores", maxAbs(res.q3TopuPosScores, ref.q3_topu_pos_scores), cosSim(res.q3TopuPosScores, ref.q3_topu_pos_scores), 1e-6],
      ["qwen3_tiny f32 C2 attnRows", maxAbs(res.q3AttnRows, ref.q3_attn_rows), cosSim(res.q3AttnRows, ref.q3_attn_rows), 1e-6],
      ["qwen3_tiny f32 C2 embedRows", maxAbs(res.q3EmbedRows, ref.q3_embed_rows), cosSim(res.q3EmbedRows, ref.q3_embed_rows), 1e-6],
      ["qwen3_tiny f32 C2 neuronWeights.down", maxAbs(res.q3NwDown, ref.q3_nw_down), cosSim(res.q3NwDown, ref.q3_nw_down), 1e-6],
      ["qwen3_tiny f32 v0.5.2 neuronWriteDots", maxAbs(res.q3Nwd, ref.q3_nwd), cosSim(res.q3Nwd, ref.q3_nwd), 1e-5],
      ["qwen3_tiny f32 v0.5.3 headWriteDots", maxAbs(res.q3Hwd, ref.q3_hwd), cosSim(res.q3Hwd, ref.q3_hwd), 1e-5],
      ["qwen3_tiny f32 v0.5.3 lensTransport x@Mt", maxAbs(res.q3LtT, ref.q3_lt_t), cosSim(res.q3LtT, ref.q3_lt_t), 1e-5],
      ["qwen3_tiny f32 v0.5.3 lensTransport x@M", maxAbs(res.q3LtN, ref.q3_lt_n), cosSim(res.q3LtN, ref.q3_lt_n), 1e-5],
      ["qwen3_tiny f32 C2 sampleNext probs", maxAbs(res.q3SampTopProbs, ref.q3_samp_top_probs), cosSim(res.q3SampTopProbs, ref.q3_samp_top_probs), 1e-6],
      ["v0.3.1 M1 runCustomWgsl data vs native", maxAbs(res.v31CustomData, ref.v31_out), cosSim(res.v31CustomData, ref.v31_out), 1e-5],
      ["v0.3.1 M2 logits='last' vs full", maxAbs(res.v31LastLogits, res.q3Logits.slice(-res.v31LastLogits.length)), cosSim(res.v31LastLogits, res.q3Logits.slice(-res.v31LastLogits.length)), 1e-5],
      ["v0.3.1 M3 resident lensRead probs", maxAbs(res.v31LensProbs, ref.v31_lens_probs), cosSim(res.v31LensProbs, ref.v31_lens_probs), 1e-6],
      ["v0.3.1 M4 session.truncate vs fresh", maxAbs(res.v31TruncLogits, ref.v31_trunc_logits), cosSim(res.v31TruncLogits, ref.v31_trunc_logits), 1e-5],
      ["qwen3_tiny f16 logits vs native f32", maxAbs(res.q3F16Logits, ref.q3_logits), cosSim(res.q3F16Logits, ref.q3_logits), 5e-3],
      ["qwen3_5_tiny f32 logits vs native", maxAbs(res.q35Logits, ref.q35_logits), cosSim(res.q35Logits, ref.q35_logits), 1e-5],
      ["qwen3_5_tiny f32 recurrent decode", maxAbs(res.q35StepLogits, res.q35Logits), cosSim(res.q35StepLogits, res.q35Logits), 1e-5],
      ["qwen3_5_tiny f32 query_key", maxAbs(res.q35QueryKey, ref.q35_query_key), cosSim(res.q35QueryKey, ref.q35_query_key), 1e-5],
      ["qwen3_5_tiny f32 query_read", maxAbs(res.q35QueryRead, ref.q35_query_read), cosSim(res.q35QueryRead, ref.q35_query_read), 1e-5],
      ["qwen3_5_tiny f32 attn.z", maxAbs(res.q35AttnZ, ref.q35_attn_z), cosSim(res.q35AttnZ, ref.q35_attn_z), 1e-5],
    ];

    console.log(`[browser WebGPU] adapter="${res.adapter}" info=${JSON.stringify(res.adapterInfo)} maxBinding=${res.maxBinding} http206RangeRequests=${getRangeRequests()}`);
    if (!res.adapter || res.adapter.trim().length === 0) {
      throw new Error(`Expected non-empty adapterName in headless Chromium, got ${JSON.stringify(res.adapterInfo)}`);
    }
    const v42 = res.v42Checks;
    if (
      !v42.hasLn1Site ||
      !v42.hasNormFinalSite ||
      v42.ln1Kind !== "rms_norm" ||
      !v42.ln1BiasIsNull ||
      maxAbs(v42.ln1Weight, ref.v42_ln1) !== 0 ||
      maxAbs(v42.normFinalWeight, ref.v42_norm_final) !== 0 ||
      JSON.stringify(v42.fwdTopKIds) !== JSON.stringify(ref.v42_fwd_topk_ids) ||
      maxAbs(v42.fwdTopKLogits, ref.v42_fwd_topk_logits) > 1e-5 ||
      !v42.bigTopKExact ||
      !v42.eqTopKExact ||
      v42.lostReason !== "destroyed" ||
      v42.lostCbReason !== "destroyed" ||
      !v42.lostFlag ||
      !v42.lostErrTyped ||
      v42.lostErrCode !== "DEVICE_LOST"
    ) {
      throw new Error(`v0.4.2 browser checks failed: ${JSON.stringify(v42)}`);
    }
    console.log(`  v0.4.2 adapterName + deviceLost/MelatoninGpuError + normWeights + 262k exact topK(1024): OK`);
    for (const [name, diff, cs, tol] of checks) {
      console.log(`  ${name.padEnd(40)} max_abs=${diff.toExponential(3)}  cos=${cs.toFixed(8)}`);
      if (diff > tol) throw new Error(`FAILED ${name}: diff=${diff} > tol=${tol}`);
    }
    if (getRangeRequests() < 50) {
      throw new Error(`Expected HTTP 206 Range streaming requests, got ${getRangeRequests()}`);
    }
    if (JSON.stringify(res.q3Greedy) !== JSON.stringify(ref.q3_greedy)) {
      throw new Error(`q3 f32 greedy mismatch: browser=${res.q3Greedy} native=${ref.q3_greedy}`);
    }
    if (JSON.stringify(res.q3F16Greedy) !== JSON.stringify(ref.q3_greedy)) {
      throw new Error(`q3 f16 greedy mismatch: browser=${res.q3F16Greedy} native=${ref.q3_greedy}`);
    }
    if (JSON.stringify(res.q35Greedy) !== JSON.stringify(ref.q35_greedy)) {
      throw new Error(`q35 f32 greedy mismatch: browser=${res.q35Greedy} native=${ref.q35_greedy}`);
    }
    if (JSON.stringify(res.q3LensIds) !== JSON.stringify(ref.q3_lens_ids)) {
      throw new Error(`C2 lensRead topIds mismatch`);
    }
    if (JSON.stringify(res.q3TopuPosIds) !== JSON.stringify(ref.q3_topu_pos_ids)) {
      throw new Error(`C2 topUnits posIds mismatch`);
    }
    if (res.q3SampTok !== ref.q3_samp_tok || Math.abs(res.q3SampEnt - ref.q3_samp_ent) > 1e-6) {
      throw new Error(`C2 sampleNext mismatch: browser=(${res.q3SampTok},${res.q3SampEnt}) native=(${ref.q3_samp_tok},${ref.q3_samp_ent})`);
    }
    if (!res.v2Checks.rejectedBadWire || !res.v2Checks.hasBeforeReset || res.v2Checks.hasAfterReset || res.v2Checks.footZeroMax !== 0) {
      throw new Error(`v0.2 browser wire/state checks failed: ${JSON.stringify(res.v2Checks)}`);
    }
    if (
      res.v3Checks.v3StateCold[0] !== 1 ||
      res.v3Checks.v3StateCold[1] !== 1 ||
      res.v3Checks.v3StateWarm[0] !== 2 ||
      res.v3Checks.v3StateWarm[1] !== 0 ||
      !res.v3Checks.v3HasAfterReset ||
      Math.max(...res.v3Checks.v3StateAfterReset.map((v) => Math.abs(v))) !== 0 ||
      res.v3Checks.v3HasAfterClear
    ) {
      throw new Error(`v0.3 browser state/cold checks failed: ${JSON.stringify(res.v3Checks)}`);
    }
    const vocab3 = res.v31LastLogits.length;
    const expectedPosLogits = [
      ...res.q3Logits.slice(0 * vocab3, 1 * vocab3),
      ...res.q3Logits.slice(3 * vocab3, 4 * vocab3),
      ...res.q3Logits.slice(5 * vocab3, 6 * vocab3),
    ];
    if (
      JSON.stringify(res.v31CustomShape) !== JSON.stringify([6, 12]) ||
      !res.v31CustomState ||
      maxAbs(res.v31CustomState, ref.v31_st) > 1e-5 ||
      res.v31NoneLen !== 0 ||
      res.v31NoneShape[1] !== 0 ||
      res.v31LastShape[1] !== 1 ||
      res.v31PosShape[1] !== 3 ||
      maxAbs(res.v31PosLogits, expectedPosLogits) > 1e-5 ||
      res.v31LensMeta.numLayers !== 2 ||
      JSON.stringify(res.v31LensIds) !== JSON.stringify(ref.v31_lens_ids) ||
      res.v31TruncPosAfter !== 3 ||
      !res.v31Q35TruncRefused ||
      res.v31Q35PosAfterZeroTrunc !== 0
    ) {
      throw new Error("v0.3.1 browser M1-M4 checks failed");
    }
    if (
      !res.v5Checks.v5LensExact ||
      !res.v5Checks.v5SaeChecks.fullHasDecoder ||
      res.v5Checks.v5SaeChecks.onlyHasDecoder ||
      !res.v5Checks.v5SaeChecks.byteSizeHalved ||
      !res.v5Checks.v5SaeChecks.topIdsMatch ||
      !res.v5Checks.v5SaeChecks.topActsMatch ||
      !res.v5Checks.v5SaeChecks.decodeRejected ||
      maxAbs(res.v5Checks.v5LastLogits, res.v31LastLogits) > 1e-6
    ) {
      throw new Error(`v0.5.0 browser read-path checks failed: ${JSON.stringify(res.v5Checks)}`);
    }
    console.log(`  v0.5.0 read-path: lensReadLayers (+ fused aggregate), encoder-only SAE, packed last-pos reads=exact`);
    console.log(`  greedy 16 tokens: qwen3(f32)=match, qwen3(f16)=match, qwen3_5(f32)=match; C2 sampleNext token+entropy=exact match`);

    if (ref.tok_ref && res.tokOut) {
      if (JSON.stringify(res.tokOut.ids) !== JSON.stringify(ref.tok_ref.ids)) {
        throw new Error(`Tokenizer encode mismatch: ts=${res.tokOut.ids} hf=${ref.tok_ref.ids}`);
      }
      if (res.tokOut.decoded !== ref.tok_ref.text) {
        throw new Error(`Tokenizer decode mismatch: ${res.tokOut.decoded}`);
      }
      if (res.tokOut.wordId !== ref.tok_ref.word_id || res.tokOut.spacedWordId !== ref.tok_ref.spaced_word_id) {
        throw new Error(`Tokenizer resolveSingleToken mismatch: ts=(${res.tokOut.wordId},${res.tokOut.spacedWordId}) hf=(${ref.tok_ref.word_id},${ref.tok_ref.spaced_word_id})`);
      }
      console.log(`  tokenizer (Qwen3-0.6B): encode/decode/resolveSingleToken exact match (${res.tokOut.ids.length} tokens)`);
    }

    console.log("BROWSER WEBGPU SMOKE TEST PASSED!");
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
