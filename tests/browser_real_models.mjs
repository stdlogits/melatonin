#!/usr/bin/env node
/**
 * Real-checkpoint headless Chromium WebGPU verification for @stdlogits/melatonin.
 *
 * Loads cached real checkpoints (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-0.8B`, `google/gemma-3-270m`)
 * from `~/.cache/huggingface/hub` (HF_HUB_OFFLINE=1, read-only) over a local HTTP 206 Range
 * server via `HttpRangeWeightSource` and via an `InMemoryWeightSource` / OPFS-style Blob
 * `WeightSource` second path.
 *
 * For each checkpoint, verifies:
 *   1. Full logits and representative sites against native melatonin (Metal), in both f16 and f32.
 *   2. Exact 32-token greedy generation against live HF transformers (fp32 CPU).
 *   3. `InMemoryWeightSource` and OPFS-style `Blob.slice` `WeightSource` parity with HTTP Range.
 *   4. `Tokenizer` round-trip and exact token ID parity against HF `AutoTokenizer`.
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

const MODELS = [
  {
    slug: "qwen3_06b",
    repoId: "Qwen/Qwen3-0.6B",
    hfDir: "models--Qwen--Qwen3-0.6B",
    hfClass: "AutoModelForCausalLM",
    prompt: "The capital of France is",
    addBos: false,
    sites: [
      "embed",
      "blocks.0.mlp.act",
      "blocks.14.attn.z",
      "blocks.27.resid_post",
      "norm_final",
    ],
    secondSource: "inmemory",
  },
  {
    slug: "qwen3_5_08b",
    repoId: "Qwen/Qwen3.5-0.8B",
    hfDir: "models--Qwen--Qwen3.5-0.8B",
    hfClass: "Qwen3_5ForConditionalGeneration",
    prompt: "The capital of France is",
    addBos: false,
    sites: [
      "embed",
      "blocks.0.attn.query_key",
      "blocks.0.attn.query_read",
      "blocks.3.attn.z",
      "blocks.12.mlp.act",
      "blocks.23.resid_post",
      "norm_final",
    ],
    secondSource: "opfs_blob",
  },
  {
    slug: "gemma3_270m",
    repoId: "google/gemma-3-270m",
    hfDir: "models--google--gemma-3-270m",
    hfClass: "AutoModelForCausalLM",
    prompt: "The capital of France is",
    addBos: true,
    sites: [
      "embed",
      "blocks.0.mlp.act",
      "blocks.9.attn.z",
      "blocks.17.resid_post",
      "norm_final",
    ],
    normCheck: "gemma3",
    secondSource: "inmemory",
  },
  {
    slug: "gpt2",
    repoId: "openai-community/gpt2",
    hfDir: "models--openai-community--gpt2",
    hfClass: "AutoModelForCausalLM",
    prompt: "The capital of France is",
    addBos: false,
    sites: [
      "embed",
      "blocks.0.mlp.act",
      "blocks.6.attn.z",
      "blocks.11.resid_post",
      "norm_final",
    ],
    normCheck: "gpt2",
    secondSource: "inmemory",
  },
  {
    slug: "pythia_70m",
    repoId: "EleutherAI/pythia-70m",
    hfDir: "models--EleutherAI--pythia-70m",
    hfClass: "AutoModelForCausalLM",
    prompt: "The capital of France is",
    addBos: false,
    sites: [
      "embed",
      "blocks.0.mlp.act",
      "blocks.3.attn.z",
      "blocks.5.resid_post",
      "norm_final",
    ],
    normCheck: "pythia",
    // Pythia-70m L3-L5 queries reach ~970 with sharp softmax; 1-ULP Dawn/Tint vs Naga drift
    // amplifies to ~1e-3 at blocks.3.attn.z while keeping cos >= 0.9999999 and logits rel < 1e-5.
    siteRelTol: 2e-3,
    siteAbsTol: 2e-3,
    secondSource: "opfs_blob",
  },
];

const Q4_MODELS = [
  {
    slug: "q4_qwen3_1_7b",
    repoId: "stdlogits/drowse-web-qwen3-1.7b",
    hfDir: "models--stdlogits--drowse-web-qwen3-1.7b",
    prompt: "The capital of France is",
    addBos: false,
    fullParity: true,
    headLayer: 0,
    secondSource: "inmemory",
  },
  {
    slug: "q4_gemma3_1b",
    repoId: "stdlogits/drowse-web-gemma3-1b",
    hfDir: "models--stdlogits--drowse-web-gemma3-1b",
    prompt: "The capital of France is",
    addBos: true,
    fullParity: true,
    headLayer: 0,
    normCheck: "gemma3_q4",
    secondSource: "opfs_blob",
  },
  {
    slug: "q4_qwen35_2b_base",
    repoId: "stdlogits/drowse-web-qwen35-2b-base",
    hfDir: "models--stdlogits--drowse-web-qwen35-2b-base",
    prompt: "The capital of France is",
    addBos: false,
    fullParity: true,
    headLayer: 3,
    secondSource: "opfs_blob",
  },
  {
    slug: "q4_gemma3_4b",
    repoId: "stdlogits/drowse-web-gemma3-4b",
    hfDir: "models--stdlogits--drowse-web-gemma3-4b",
    prompt: "The capital of France is",
    addBos: true,
    fullParity: false,
    headLayer: null,
    secondSource: null,
  },
  {
    slug: "q4_qwen3_4b",
    repoId: "stdlogits/drowse-web-qwen3-4b",
    hfDir: "models--stdlogits--drowse-web-qwen3-4b",
    prompt: "The capital of France is",
    addBos: false,
    fullParity: false,
    headLayer: null,
    secondSource: null,
  },
];

const TOKENIZER_TESTS = [
  "The capital of France is Paris.",
  "In 2026, WebGPU runs 12345 tokens/sec! Hello, world.\nLine 2.",
  "café naïve résumé — 日本語",
  "Gothic: 𐍈 end",
  "foo<think>bar</think>baz",
  " <think> hello </think> <tool_call>{}</tool_call>",
  "<think></think><tool_call></tool_call>",
  "<thin <think <tool_cal </thin <unuse [multimoda",
  "a<unused0>b <mask> [multimodal] <unused0><unused1>",
];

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

function findSnapshot(hfDir) {
  const snapsDir = path.join(os.homedir(), ".cache", "huggingface", "hub", hfDir, "snapshots");
  if (!fs.existsSync(snapsDir)) {
    throw new Error(`HF snapshot directory missing: ${snapsDir}`);
  }
  const snaps = fs.readdirSync(snapsDir).sort();
  if (snaps.length === 0) {
    throw new Error(`No snapshots found under ${snapsDir}`);
  }
  return path.join(snapsDir, snaps[snaps.length - 1]);
}

function tryFindMlcSnapshot(hfDir) {
  const snapsDir = path.join(os.homedir(), ".cache", "huggingface", "hub", hfDir, "snapshots");
  if (!fs.existsSync(snapsDir)) return null;
  const snaps = fs.readdirSync(snapsDir).sort();
  if (snaps.length === 0) return null;
  const snap = path.join(snapsDir, snaps[snaps.length - 1]);
  if (!fs.existsSync(path.join(snap, "tensor-cache.json"))) return null;
  const hasShard = fs.readdirSync(snap).some((f) => f.startsWith("params_shard_") && f.endsWith(".bin"));
  return hasShard ? snap : null;
}

/**
 * Compute native melatonin Q4F32 references (and optional mlc_q4_torch fp32 CPU oracle
 * per-layer resid_post + logits + 32-token greedy when ~/Work/drowse.ai is present).
 */
function buildQ4Ref(spec, snapPath, refDir) {
  const py = process.env.PYTHON ?? "python3";
  const script = `
import gc, importlib.util, json, pathlib, sys, numpy as np, torch, melatonin
from transformers import AutoTokenizer

snap = pathlib.Path(${JSON.stringify(snapPath)})
ref_dir = pathlib.Path(${JSON.stringify(refDir)})
prompt = ${JSON.stringify(spec.prompt)}
add_bos = ${spec.addBos ? "True" : "False"}
full_parity = ${spec.fullParity ? "True" : "False"}
head_layer = ${spec.headLayer === null ? "None" : String(spec.headLayer)}
norm_check = ${spec.normCheck ? JSON.stringify(spec.normCheck) : "None"}
tok_tests = ${JSON.stringify(TOKENIZER_TESTS)}

tk = AutoTokenizer.from_pretrained(snap, local_files_only=True)
prompt_ids = tk.encode(prompt, add_special_tokens=add_bos)
tok_refs = [tk.encode(t, add_special_tokens=False) for t in tok_tests]

def save_f32(name, arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    (ref_dir / f"{name}.bin").write_bytes(a.tobytes())
    return list(a.shape)

m = melatonin.Model.load(str(snap))
num_layers = int(m.info["num_layers"])
hp = melatonin.HookProgram()
if full_parity:
    for l in range(num_layers):
        hp.read(f"blocks.{l}.resid_post")
out = m.forward(prompt_ids, hooks=hp, logits="last" if not full_parity else "all")
save_f32("native_logits", np.asarray(out.logits))
if full_parity:
    for l in range(num_layers):
        save_f32(f"native_resid_{l}", np.asarray(out.reads[f"blocks.{l}.resid_post"]))
    save_f32("native_embed_rows", np.asarray(m.embed_rows([0, 1, 7, 42])))
    nw = m.neuron_weights(0, [0, 3, 17])
    save_f32("native_nw_gate", np.asarray(nw["gate"]))
    save_f32("native_nw_down", np.asarray(nw["down"]))
    if head_layer is not None:
        hw = m.head_weights(head_layer, [0])
        save_f32("native_hw_q", np.asarray(hw["q"]))
        save_f32("native_hw_o", np.asarray(hw["o"]))
native_greedy_32 = list(m.generate_greedy(prompt_ids, max_new_tokens=32))
del m
gc.collect()

oracle_path = pathlib.Path.home() / "Work" / "drowse.ai" / "browser-runtime" / "mlc_q4_torch.py"
has_oracle = False
oracle_greedy_32 = native_greedy_32
if full_parity and oracle_path.exists():
    spec_o = importlib.util.spec_from_file_location("mlc_q4_torch", oracle_path)
    mod_o = importlib.util.module_from_spec(spec_o)
    sys.modules["mlc_q4_torch"] = mod_o
    spec_o.loader.exec_module(mod_o)
    hf = mod_o.build_transformers_model(snap, device="cpu")
    captured = {}
    handles = []
    for idx, layer in enumerate(hf.model.layers):
        def _h(_m, _i, o, li=idx):
            t = o[0] if isinstance(o, tuple) else o
            captured[li] = t.detach().cpu().float().numpy()
        handles.append(layer.register_forward_hook(_h))
    try:
        with torch.no_grad():
            o_out = hf(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=False)
            save_f32("oracle_logits", o_out.logits.detach().cpu().float().numpy())
            for l in range(num_layers):
                save_f32(f"oracle_resid_{l}", captured[l])
            eos = getattr(hf.config, "eos_token_id", 0)
            pad_id = int(eos[0]) if isinstance(eos, (list, tuple)) else int(eos or 0)
            hf_gen = hf.generate(
                torch.tensor([prompt_ids], dtype=torch.long),
                max_new_tokens=32,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )[0].tolist()
            oracle_greedy_32 = hf_gen[len(prompt_ids):]
            has_oracle = True
            norm_ref_sites = []
            if norm_check == "gemma3_q4":
                blk0 = hf.model.layers[0]
                for s_name, mod in [
                    ("blocks.0.ln1", blk0.input_layernorm),
                    ("blocks.0.attn.post_norm", blk0.post_attention_layernorm),
                    ("blocks.0.ln2", blk0.pre_feedforward_layernorm),
                    ("blocks.0.mlp.post_norm", blk0.post_feedforward_layernorm),
                    ("blocks.0.attn.q_norm", blk0.self_attn.q_norm),
                    ("blocks.0.attn.k_norm", blk0.self_attn.k_norm),
                    ("norm_final", hf.model.norm),
                ]:
                    save_f32(f"oracle_norm_{s_name}_w", mod.weight.detach().cpu().float().numpy())
                    norm_ref_sites.append({"site": s_name, "kind": "rms_norm", "has_bias": False})
    finally:
        for h in handles:
            h.remove()
        del hf
        gc.collect()
else:
    norm_ref_sites = []

print(json.dumps({
    "num_layers": num_layers,
    "prompt_ids": prompt_ids,
    "native_greedy_32": native_greedy_32,
    "oracle_greedy_32": oracle_greedy_32,
    "has_oracle": has_oracle,
    "norm_ref_sites": norm_ref_sites,
    "greedy_text": tk.decode(oracle_greedy_32),
    "tok_refs": tok_refs,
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

/**
 * Compute native melatonin (f16 + f32) logits/sites and HF 32-token greedy + tokenizer references
 * for one model, writing binary Float32 arrays into a temporary in-memory map via a scratch dir.
 */
function buildNativeAndHfRef(spec, snapPath, refDir) {
  const py = process.env.PYTHON ?? "python3";
  const script = `
import json, pathlib, numpy as np, torch, melatonin
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration

snap = pathlib.Path(${JSON.stringify(snapPath)})
ref_dir = pathlib.Path(${JSON.stringify(refDir)})
cls_name = ${JSON.stringify(spec.hfClass)}
prompt = ${JSON.stringify(spec.prompt)}
add_bos = ${spec.addBos ? "True" : "False"}
sites = ${JSON.stringify(spec.sites)}
norm_check = ${spec.normCheck ? JSON.stringify(spec.normCheck) : "None"}
tok_tests = ${JSON.stringify(TOKENIZER_TESTS)}

tk = AutoTokenizer.from_pretrained(snap, local_files_only=True)
prompt_ids = tk.encode(prompt, add_special_tokens=add_bos)
tok_refs = [tk.encode(t, add_special_tokens=False) for t in tok_tests]

def save_f32(name, arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    (ref_dir / f"{name}.bin").write_bytes(a.tobytes())
    return list(a.shape)

shapes = {}
for dt in ("f16", "f32"):
    m = melatonin.Model.load(str(snap), weight_dtype=dt)
    hp = melatonin.HookProgram()
    for s in sites:
        hp.read(s)
    out = m.forward(prompt_ids, hooks=hp)
    shapes[f"{dt}_logits"] = save_f32(f"{dt}_logits", np.asarray(out.logits))
    for s in sites:
        shapes[f"{dt}_{s}"] = save_f32(f"{dt}_{s}", np.asarray(out.reads[s]))
    del m

cls = AutoModelForCausalLM if cls_name == "AutoModelForCausalLM" else Qwen3_5ForConditionalGeneration
hf = cls.from_pretrained(snap, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
with torch.no_grad():
    hf_gen = hf.generate(
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=32,
        do_sample=False,
        use_cache=True,
        pad_token_id=getattr(hf.config, "eos_token_id", 0) or 0,
    )[0].tolist()
hf_greedy_32 = hf_gen[len(prompt_ids):]
norm_ref_sites = []
if norm_check == "gemma3":
    blk0 = hf.model.layers[0]
    for s_name, mod in [
        ("blocks.0.ln1", blk0.input_layernorm),
        ("blocks.0.attn.post_norm", blk0.post_attention_layernorm),
        ("blocks.0.ln2", blk0.pre_feedforward_layernorm),
        ("blocks.0.mlp.post_norm", blk0.post_feedforward_layernorm),
        ("blocks.0.attn.q_norm", blk0.self_attn.q_norm),
        ("blocks.0.attn.k_norm", blk0.self_attn.k_norm),
        ("norm_final", hf.model.norm),
    ]:
        save_f32(f"hf_norm_{s_name}_w", 1.0 + mod.weight.detach().cpu().float().numpy())
        norm_ref_sites.append({"site": s_name, "kind": "rms_norm", "has_bias": False})
elif norm_check == "gpt2":
    blk0 = hf.transformer.h[0]
    for s_name, mod in [
        ("blocks.0.ln1", blk0.ln_1),
        ("blocks.0.ln2", blk0.ln_2),
        ("norm_final", hf.transformer.ln_f),
    ]:
        save_f32(f"hf_norm_{s_name}_w", mod.weight.detach().cpu().float().numpy())
        save_f32(f"hf_norm_{s_name}_b", mod.bias.detach().cpu().float().numpy())
        norm_ref_sites.append({"site": s_name, "kind": "layer_norm", "has_bias": True})
elif norm_check == "pythia":
    blk0 = hf.gpt_neox.layers[0]
    for s_name, mod in [
        ("blocks.0.ln1", blk0.input_layernorm),
        ("blocks.0.ln2", blk0.post_attention_layernorm),
        ("norm_final", hf.gpt_neox.final_layer_norm),
    ]:
        save_f32(f"hf_norm_{s_name}_w", mod.weight.detach().cpu().float().numpy())
        save_f32(f"hf_norm_{s_name}_b", mod.bias.detach().cpu().float().numpy())
        norm_ref_sites.append({"site": s_name, "kind": "layer_norm", "has_bias": True})
del hf

print(json.dumps({
    "prompt_ids": prompt_ids,
    "hf_greedy_32": hf_greedy_32,
    "hf_greedy_text": tk.decode(hf_greedy_32),
    "tok_refs": tok_refs,
    "norm_ref_sites": norm_ref_sites,
    "shapes": shapes,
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

function startServer(snapshots, refRoot) {
  const rangeCounts = {};
  const mime = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".safetensors": "application/octet-stream",
    ".bin": "application/octet-stream",
  };
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    if (urlPath === "/") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end("<!doctype html><html><body>melatonin real-model browser test</body></html>");
      return;
    }
    if (urlPath === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    let filePath = null;
    let slugForCount = null;
    if (urlPath.startsWith("/dist/")) {
      filePath = path.join(ROOT, urlPath.slice(1));
    } else if (urlPath.startsWith("/hf/")) {
      const parts = urlPath.slice(4).split("/");
      const slug = parts[0];
      const rel = parts.slice(1).join("/");
      if (snapshots[slug]) {
        filePath = path.join(snapshots[slug], rel);
        slugForCount = slug;
      }
    } else if (urlPath.startsWith("/refs/")) {
      filePath = path.join(refRoot, urlPath.slice(6));
    }

    if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    const stat = fs.statSync(filePath);
    const contentType = mime[path.extname(filePath)] || "application/octet-stream";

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
        if (slugForCount) {
          rangeCounts[slugForCount] = (rangeCounts[slugForCount] || 0) + 1;
        }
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
      resolve({
        server,
        url: `http://127.0.0.1:${server.address().port}`,
        getRangeCount: (slug) => rangeCounts[slug] || 0,
      });
    });
  });
}

async function main() {
  const q4Only = process.argv.includes("--q4-only");
  const snapshots = {};
  if (!q4Only) {
    for (const spec of MODELS) {
      snapshots[spec.slug] = findSnapshot(spec.hfDir);
    }
  }
  const activeQ4 = [];
  for (const spec of Q4_MODELS) {
    const snap = tryFindMlcSnapshot(spec.hfDir);
    if (snap) {
      snapshots[spec.slug] = snap;
      activeQ4.push(spec);
    } else {
      console.log(`[skip] MLC Q4 snapshot ${spec.repoId} not cached locally`);
    }
  }
  const refRoot = fs.mkdtempSync(path.join(os.tmpdir(), "melatonin-real-refs-"));
  const { server, url, getRangeCount } = await startServer(snapshots, refRoot);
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
    page.on("pageerror", (err) => console.error("[pageerror]", err));
    await page.goto(url);

    for (const spec of q4Only ? [] : MODELS) {
      console.log(`\n=== ${spec.repoId} ===`);
      const modelRefDir = path.join(refRoot, spec.slug);
      fs.mkdirSync(modelRefDir, { recursive: true });
      const ref = buildNativeAndHfRef(spec, snapshots[spec.slug], modelRefDir);
      console.log(
        `  HF 32-token greedy reference ready (${ref.prompt_ids.length} prompt toks -> ${JSON.stringify(ref.hf_greedy_text.slice(0, 60))}...)`,
      );

      // List safetensors/index files present in snapshot for the second WeightSource path
      const snapFiles = fs.readdirSync(snapshots[spec.slug]);
      const shardFiles = snapFiles.filter(
        (f) => f === "config.json" || f === "model.safetensors.index.json" || f.endsWith(".safetensors"),
      );

      const res = await page.evaluate(
        async ({ baseUrl, spec, ref, shardFiles, tokTests }) => {
          const mod = await import(`${baseUrl}/dist/index.js`);
          const ctx = await mod.initMelatonin(`${baseUrl}/dist/wasm/melatonin_wasm_bg.wasm`);

          function compareArrays(a, b) {
            if (a.length !== b.length) {
              throw new Error(`length mismatch ${a.length} vs ${b.length}`);
            }
            let maxAbs = 0;
            let maxMag = 0;
            let dot = 0;
            let na = 0;
            let nb = 0;
            for (let i = 0; i < a.length; i++) {
              const av = a[i];
              const bv = b[i];
              const d = Math.abs(av - bv);
              if (d > maxAbs) maxAbs = d;
              const mb = Math.abs(bv);
              if (mb > maxMag) maxMag = mb;
              dot += av * bv;
              na += av * av;
              nb += bv * bv;
            }
            const relMax = maxMag > 0 ? maxAbs / maxMag : maxAbs;
            const cos = na > 0 && nb > 0 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 1.0;
            return { maxAbs, relMax, cos };
          }

          async function fetchRefF32(name) {
            const resp = await fetch(`${baseUrl}/refs/${spec.slug}/${name}.bin`);
            if (!resp.ok) throw new Error(`failed to fetch ref ${name}`);
            return new Float32Array(await resp.arrayBuffer());
          }

          // 1. Tokenizer check (round-trip + exact HF ID parity)
          const tokJson = await (await fetch(`${baseUrl}/hf/${spec.slug}/tokenizer.json`)).text();
          const tokCfgResp = await fetch(`${baseUrl}/hf/${spec.slug}/tokenizer_config.json`);
          const tokCfgJson = tokCfgResp.ok ? await tokCfgResp.text() : undefined;
          const tk = mod.Tokenizer.fromJson(tokJson, tokCfgJson);
          const tokChecks = [];
          for (let i = 0; i < tokTests.length; i++) {
            const text = tokTests[i];
            const ids = tk.encode(text);
            const dec = tk.decode(ids);
            tokChecks.push({
              text,
              roundTripOk: dec === text,
              hfIdsOk: JSON.stringify(ids) === JSON.stringify(ref.tok_refs[i]),
              decoded: dec,
              nTokens: ids.length,
            });
          }

          // 2. HTTP Range loading & verification in both f16 and f32
          const dtypeResults = {};
          let httpF16Logits = null;
          for (const dt of ["f16", "f32"]) {
            const src = new mod.HttpRangeWeightSource(`${baseUrl}/hf/${spec.slug}`);
            const t0 = performance.now();
            const model = await mod.MelatoninModel.load(src, { context: ctx, weightDtype: dt });
            const loadMs = performance.now() - t0;

            // Verify plain-object info & sites (regression check against Map serialization)
            if (typeof model.info.hidden_size !== "number" || typeof model.info.vocab_size !== "number") {
              throw new Error(`model.info missing plain numeric fields: ${JSON.stringify(model.info)}`);
            }
            const siteList = model.sites();
            if (!Array.isArray(siteList) || typeof siteList[0].name !== "string") {
              throw new Error("model.sites() did not return plain objects");
            }

            const hp = new mod.HookProgram();
            for (const s of spec.sites) hp.read(s);
            const out = await model.forward(ref.prompt_ids, { hooks: hp });

            const refLogits = await fetchRefF32(`${dt}_logits`);
            const logitsDiff = compareArrays(out.logits, refLogits);

            const siteDiffs = {};
            for (const s of spec.sites) {
              const refSite = await fetchRefF32(`${dt}_${s}`);
              siteDiffs[s] = compareArrays(out.reads[s].data, refSite);
            }

            const greedy32 = Array.from(await model.generateGreedy(ref.prompt_ids, 32));
            const mem = model.memoryStats();

            let normDiffs = null;
            if (dt === "f16" && ref.norm_ref_sites && ref.norm_ref_sites.length > 0) {
              normDiffs = {};
              const availNorms = model.normSites();
              for (const nr of ref.norm_ref_sites) {
                if (!availNorms.includes(nr.site)) {
                  throw new Error(`normSites() missing expected '${nr.site}'`);
                }
                const nw = await model.normWeights(nr.site);
                if (nw.kind !== nr.kind) {
                  throw new Error(`normWeights('${nr.site}') kind=${nw.kind} expected ${nr.kind}`);
                }
                const refW = await fetchRefF32(`hf_norm_${nr.site}_w`);
                const wDiff = compareArrays(nw.weight, refW).maxAbs;
                let bDiff = 0;
                if (nr.has_bias) {
                  if (!nw.bias) throw new Error(`normWeights('${nr.site}') missing LayerNorm bias`);
                  const refB = await fetchRefF32(`hf_norm_${nr.site}_b`);
                  bDiff = compareArrays(nw.bias, refB).maxAbs;
                } else if (nw.bias !== null) {
                  throw new Error(`normWeights('${nr.site}') unexpected bias on RMSNorm`);
                }
                normDiffs[nr.site] = { wDiff, bDiff };
              }
            }

            if (dt === "f16") {
              httpF16Logits = out.logits;
            }
            model.free();

            dtypeResults[dt] = {
              loadMs,
              info: model.info,
              logitsDiff,
              siteDiffs,
              normDiffs,
              greedy32,
              mem,
            };
          }

          // 3. Second WeightSource path (InMemoryWeightSource or OPFS-style Blob.slice WeightSource)
          let secondSourceRes;
          if (spec.secondSource === "inmemory") {
            const files = {};
            for (const f of shardFiles) {
              const resp = await fetch(`${baseUrl}/hf/${spec.slug}/${f}`);
              files[f] = f.endsWith(".json")
                ? await resp.text()
                : new Uint8Array(await resp.arrayBuffer());
            }
            const src2 = new mod.InMemoryWeightSource(files);
            const t0 = performance.now();
            const m2 = await mod.MelatoninModel.load(src2, { context: ctx, weightDtype: "f16" });
            const loadMs = performance.now() - t0;
            const out2 = await m2.forward(ref.prompt_ids);
            const vsHttp = compareArrays(out2.logits, httpF16Logits);
            m2.free();
            secondSourceRes = { kind: "InMemoryWeightSource", loadMs, vsHttp };
          } else {
            // OPFS-style Blob/File-slice WeightSource implementing the 2-method WeightSource contract
            const texts = new Map();
            const blobs = new Map();
            for (const f of shardFiles) {
              const resp = await fetch(`${baseUrl}/hf/${spec.slug}/${f}`);
              if (f.endsWith(".json")) texts.set(f, await resp.text());
              else blobs.set(f, await resp.blob());
            }
            const opfsStyleSource = {
              async hasFile(p) {
                return texts.has(p) || blobs.has(p);
              },
              async readText(p) {
                const t = texts.get(p);
                if (t === undefined) throw new Error(`missing ${p}`);
                return t;
              },
              async readRange(p, start, end) {
                const b = blobs.get(p);
                if (!b) throw new Error(`missing ${p}`);
                return new Uint8Array(await b.slice(start, end).arrayBuffer());
              },
            };
            const t0 = performance.now();
            const m2 = await mod.MelatoninModel.load(opfsStyleSource, {
              context: ctx,
              weightDtype: "f16",
            });
            const loadMs = performance.now() - t0;
            const out2 = await m2.forward(ref.prompt_ids);
            const vsHttp = compareArrays(out2.logits, httpF16Logits);
            m2.free();
            secondSourceRes = { kind: "OPFS-style Blob WeightSource", loadMs, vsHttp };
          }

          return {
            maxBinding: ctx.maxStorageBufferBindingSize,
            tokChecks,
            dtypeResults,
            secondSourceRes,
          };
        },
        { baseUrl: url, spec, ref, shardFiles, tokTests: TOKENIZER_TESTS },
      );

      // Assert Tokenizer checks
      for (const tc of res.tokChecks) {
        if (!tc.roundTripOk || !tc.hfIdsOk) {
          throw new Error(
            `${spec.repoId} tokenizer failed on ${JSON.stringify(tc.text)}: roundTrip=${tc.roundTripOk} hfIds=${tc.hfIdsOk} decoded=${JSON.stringify(tc.decoded)}`,
          );
        }
      }
      console.log(
        `  tokenizer: ${res.tokChecks.length}/${res.tokChecks.length} texts exact HF IDs + exact round-trip`,
      );

      // Assert HTTP 206 Range requests actually streamed tensors
      const rCount = getRangeCount(spec.slug);
      if (rCount < 50) {
        throw new Error(`${spec.repoId}: expected >=50 HTTP 206 Range requests, got ${rCount}`);
      }
      console.log(`  http206RangeRequests=${rCount}`);

      // Assert f16 and f32 browser vs native parity + 32-token greedy vs HF
      for (const dt of ["f16", "f32"]) {
        const dr = res.dtypeResults[dt];
        const l = dr.logitsDiff;
        console.log(
          `  [${dt}] load=${dr.loadMs.toFixed(0)}ms  weights=${(dr.mem.weight_bytes / 1048576).toFixed(1)}MiB  logits max_abs=${l.maxAbs.toExponential(3)} rel=${l.relMax.toExponential(3)} cos=${l.cos.toFixed(8)}`,
        );
        // Browser WebGPU vs native Metal on same WGSL & same weight dtype should be near bit-exact
        if (l.relMax > 1e-5 && l.maxAbs > 1e-4) {
          throw new Error(
            `${spec.repoId} ${dt} logits mismatch vs native: max_abs=${l.maxAbs} rel=${l.relMax}`,
          );
        }
        if (l.cos < 0.999999) {
          throw new Error(`${spec.repoId} ${dt} logits cos=${l.cos} < 0.999999`);
        }
        const siteRelTol = spec.siteRelTol ?? 1e-5;
        const siteAbsTol = spec.siteAbsTol ?? 1e-4;
        for (const s of spec.sites) {
          const sd = dr.siteDiffs[s];
          console.log(
            `        site ${s.padEnd(28)} max_abs=${sd.maxAbs.toExponential(3)} rel=${sd.relMax.toExponential(3)} cos=${sd.cos.toFixed(8)}`,
          );
          if ((sd.relMax > siteRelTol && sd.maxAbs > siteAbsTol) || sd.cos < 0.999999) {
            throw new Error(
              `${spec.repoId} ${dt} site ${s} mismatch vs native: max_abs=${sd.maxAbs} rel=${sd.relMax} cos=${sd.cos}`,
            );
          }
        }
        if (JSON.stringify(dr.greedy32) !== JSON.stringify(ref.hf_greedy_32)) {
          throw new Error(
            `${spec.repoId} ${dt} 32-token greedy mismatch vs HF:\n  browser=${dr.greedy32}\n  hf     =${ref.hf_greedy_32}`,
          );
        }
        console.log(`        greedy 32 tokens vs HF: EXACT MATCH`);
        if (dr.normDiffs) {
          let maxW = 0;
          let maxB = 0;
          for (const [site, nd] of Object.entries(dr.normDiffs)) {
            if (nd.wDiff > maxW) maxW = nd.wDiff;
            if (nd.bDiff > maxB) maxB = nd.bDiff;
            if (nd.wDiff > 1e-6 || nd.bDiff > 1e-6) {
              throw new Error(`${spec.repoId} browser normWeights('${site}') mismatch: w=${nd.wDiff} b=${nd.bDiff}`);
            }
          }
          console.log(
            `        normWeights vs HF (${Object.keys(dr.normDiffs).length} sites): max_w_abs=${maxW.toExponential(3)} max_b_abs=${maxB.toExponential(3)}`,
          );
        }
      }

      // Assert second WeightSource path matches HttpRangeWeightSource bit-for-bit
      const s2 = res.secondSourceRes;
      console.log(
        `  [f16 ${s2.kind}] load=${s2.loadMs.toFixed(0)}ms  vs HttpRange max_abs=${s2.vsHttp.maxAbs.toExponential(3)}`,
      );
      if (s2.vsHttp.maxAbs > 0) {
        throw new Error(
          `${spec.repoId} ${s2.kind} differed from HttpRangeWeightSource: max_abs=${s2.vsHttp.maxAbs}`,
        );
      }
    }

    // === MLC q4f32_1 published models ===
    for (const spec of activeQ4) {
      console.log(`\n=== [MLC q4f32_1] ${spec.repoId} ===`);
      const modelRefDir = path.join(refRoot, spec.slug);
      fs.mkdirSync(modelRefDir, { recursive: true });
      const ref = buildQ4Ref(spec, snapshots[spec.slug], modelRefDir);
      console.log(
        `  Reference ready (${ref.has_oracle ? "mlc_q4_torch oracle + native" : "native"}; ${ref.prompt_ids.length} prompt toks -> ${JSON.stringify(ref.greedy_text.slice(0, 60))}...)`,
      );

      const shardFiles = fs
        .readdirSync(snapshots[spec.slug])
        .filter(
          (f) =>
            f === "mlc-chat-config.json" ||
            f === "tensor-cache.json" ||
            (f.startsWith("params_shard_") && f.endsWith(".bin")),
        );

      const res = await page.evaluate(
        async ({ baseUrl, spec, ref, shardFiles, tokTests }) => {
          const mod = await import(`${baseUrl}/dist/index.js`);
          const ctx = await mod.initMelatonin(`${baseUrl}/dist/wasm/melatonin_wasm_bg.wasm`);

          function compareArrays(a, b) {
            if (a.length !== b.length) {
              throw new Error(`length mismatch ${a.length} vs ${b.length}`);
            }
            let maxAbs = 0;
            let maxMag = 0;
            let dot = 0;
            let na = 0;
            let nb = 0;
            for (let i = 0; i < a.length; i++) {
              const av = a[i];
              const bv = b[i];
              const d = Math.abs(av - bv);
              if (d > maxAbs) maxAbs = d;
              const mb = Math.abs(bv);
              if (mb > maxMag) maxMag = mb;
              dot += av * bv;
              na += av * av;
              nb += bv * bv;
            }
            const relMax = maxMag > 0 ? maxAbs / maxMag : maxAbs;
            const cos = na > 0 && nb > 0 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 1.0;
            return { maxAbs, relMax, cos };
          }

          async function fetchRefF32(name) {
            const resp = await fetch(`${baseUrl}/refs/${spec.slug}/${name}.bin`);
            if (!resp.ok) throw new Error(`failed to fetch ref ${name}`);
            return new Float32Array(await resp.arrayBuffer());
          }

          // 1. Tokenizer check
          const tokJson = await (await fetch(`${baseUrl}/hf/${spec.slug}/tokenizer.json`)).text();
          const tokCfgResp = await fetch(`${baseUrl}/hf/${spec.slug}/tokenizer_config.json`);
          const tokCfgJson = tokCfgResp.ok ? await tokCfgResp.text() : undefined;
          const tk = mod.Tokenizer.fromJson(tokJson, tokCfgJson);
          const tokChecks = [];
          for (let i = 0; i < tokTests.length; i++) {
            const text = tokTests[i];
            const ids = tk.encode(text);
            const dec = tk.decode(ids);
            tokChecks.push({
              text,
              roundTripOk: dec === text,
              hfIdsOk: JSON.stringify(ids) === JSON.stringify(ref.tok_refs[i]),
              decoded: dec,
            });
          }

          // 2. Load over HttpRangeWeightSource (auto-detects MLC tensor-cache.json -> q4f32)
          const src = new mod.HttpRangeWeightSource(`${baseUrl}/hf/${spec.slug}`);
          const t0 = performance.now();
          const model = await mod.MelatoninModel.load(src, { context: ctx });
          const loadMs = performance.now() - t0;
          if (model.info.weight_dtype !== "q4f32") {
            throw new Error(`expected weight_dtype=q4f32, got ${model.info.weight_dtype}`);
          }

          const hp = new mod.HookProgram();
          if (spec.fullParity) {
            for (let l = 0; l < ref.num_layers; l++) hp.read(`blocks.${l}.resid_post`);
          }
          const out = await model.forward(ref.prompt_ids, {
            hooks: hp,
            logits: spec.fullParity ? "all" : "last",
          });

          const nativeLogits = await fetchRefF32("native_logits");
          const logitsVsNative = compareArrays(out.logits, nativeLogits);

          let worstResidNative = null;
          let worstResidOracle = null;
          let logitsVsOracle = null;
          let staticChecks = null;
          let hookLensOk = true;

          if (spec.fullParity) {
            worstResidNative = { layer: 0, maxAbs: 0, relMax: 0, cos: 1 };
            for (let l = 0; l < ref.num_layers; l++) {
              const nr = await fetchRefF32(`native_resid_${l}`);
              const d = compareArrays(out.reads[`blocks.${l}.resid_post`].data, nr);
              if (d.relMax > worstResidNative.relMax) {
                worstResidNative = { layer: l, ...d };
              }
              if (d.cos < worstResidNative.cos) worstResidNative.cos = d.cos;
            }
            if (ref.has_oracle) {
              const oracleLogits = await fetchRefF32("oracle_logits");
              logitsVsOracle = compareArrays(out.logits, oracleLogits);
              worstResidOracle = { layer: 0, maxAbs: 0, relMax: 0, cos: 1 };
              for (let l = 0; l < ref.num_layers; l++) {
                const or = await fetchRefF32(`oracle_resid_${l}`);
                const d = compareArrays(out.reads[`blocks.${l}.resid_post`].data, or);
                if (d.relMax > worstResidOracle.relMax) {
                  worstResidOracle = { layer: l, ...d };
                }
                if (d.cos < worstResidOracle.cos) worstResidOracle.cos = d.cos;
              }
            }

            // Static dequantized weight reads
            const emb = await model.embedRows([0, 1, 7, 42]);
            const embRef = await fetchRefF32("native_embed_rows");
            const nw = await model.neuronWeights(0, [0, 3, 17]);
            const gateRef = await fetchRefF32("native_nw_gate");
            const downRef = await fetchRefF32("native_nw_down");
            staticChecks = {
              embedMaxAbs: compareArrays(emb, embRef).maxAbs,
              nwGateMaxAbs: compareArrays(nw.gate, gateRef).maxAbs,
              nwDownMaxAbs: compareArrays(nw.down, downRef).maxAbs,
              hwQMaxAbs: 0,
              hwOMaxAbs: 0,
            };
            if (spec.headLayer !== null) {
              const hw = await model.headWeights(spec.headLayer, [0]);
              staticChecks.hwQMaxAbs = compareArrays(hw.q, await fetchRefF32("native_hw_q")).maxAbs;
              staticChecks.hwOMaxAbs = compareArrays(hw.o, await fetchRefF32("native_hw_o")).maxAbs;
            }
            if (ref.norm_ref_sites && ref.norm_ref_sites.length > 0) {
              staticChecks.normDiffs = {};
              const availNorms = model.normSites();
              for (const nr of ref.norm_ref_sites) {
                if (!availNorms.includes(nr.site)) {
                  throw new Error(`Q4 normSites() missing expected '${nr.site}'`);
                }
                const nw = await model.normWeights(nr.site);
                if (nw.kind !== nr.kind || nw.bias !== null) {
                  throw new Error(`Q4 normWeights('${nr.site}') unexpected metadata`);
                }
                const refW = await fetchRefF32(`oracle_norm_${nr.site}_w`);
                staticChecks.normDiffs[nr.site] = compareArrays(nw.weight, refW).maxAbs;
              }
            }

            // Hooks + PreparedHookProgram + lensRead on Q4 model
            const d = model.info.hidden_size;
            const steer = new Float32Array(d);
            for (let i = 0; i < d; i++) steer[i] = -0.02 + (0.04 * i) / (d - 1);
            const hpSteer = new mod.HookProgram()
              .add("blocks.0.resid_post", steer, { scale: 1.0 })
              .read("blocks.0.resid_post", { positions: "last" })
              .read(`blocks.${ref.num_layers - 1}.resid_post`, { positions: "last" });
            const prep = model.prepareHooks(hpSteer);
            const outOn = await model.forward(ref.prompt_ids, { hooks: prep, logits: "last" });
            prep.setActive([false, true, true]);
            const outOff = await model.forward(ref.prompt_ids, { hooks: prep, logits: "last" });
            const rOn = outOn.reads["blocks.0.resid_post"].data;
            const rOff = outOff.reads["blocks.0.resid_post"].data;
            let maxSteerErr = 0;
            for (let i = 0; i < d; i++) {
              const e = Math.abs(rOn[i] - rOff[i] - steer[i]);
              if (e > maxSteerErr) maxSteerErr = e;
            }
            const lastH = outOff.reads[`blocks.${ref.num_layers - 1}.resid_post`].data;
            const lens = await model.lensRead(lastH, { nRows: 1, topK: 5 });
            let argmax = 0;
            for (let i = 1; i < outOff.logits.length; i++) {
              if (outOff.logits[i] > outOff.logits[argmax]) argmax = i;
            }
            hookLensOk = maxSteerErr < 1e-4 && lens.topIds[0] === argmax;
            prep.free();
          }

          // 3. 32-token greedy generation with explicit session so we record peak GPU memory
          const sess = model.newSession(ref.prompt_ids.length + 40);
          model.resetPoolPeak();
          const tGen0 = performance.now();
          const greedy32 = [];
          let sr = await model.sampleNext(ref.prompt_ids, {
            session: sess,
            temperature: 0,
            returnTopK: 1,
          });
          greedy32.push(sr.tokenId);
          for (let step = 1; step < 32; step++) {
            sr = await model.sampleNext([sr.tokenId], {
              session: sess,
              temperature: 0,
              returnTopK: 1,
            });
            greedy32.push(sr.tokenId);
          }
          const genMs = performance.now() - tGen0;
          const mem = model.memoryStats(sess);
          const httpLogits = out.logits;
          sess.free();
          model.free();

          // 4. Second WeightSource path (InMemory or OPFS-style Blob) for primary Q4 models
          let secondSourceRes = null;
          if (spec.secondSource === "inmemory") {
            const files = {};
            for (const f of shardFiles) {
              const resp = await fetch(`${baseUrl}/hf/${spec.slug}/${f}`);
              files[f] = f.endsWith(".json")
                ? await resp.text()
                : new Uint8Array(await resp.arrayBuffer());
            }
            const src2 = new mod.InMemoryWeightSource(files);
            const t2 = performance.now();
            const m2 = await mod.MelatoninModel.load(src2, { context: ctx });
            const load2Ms = performance.now() - t2;
            const out2 = await m2.forward(ref.prompt_ids);
            const vsHttp = compareArrays(out2.logits, httpLogits);
            m2.free();
            secondSourceRes = { kind: "InMemoryWeightSource", loadMs: load2Ms, vsHttp };
          } else if (spec.secondSource === "opfs_blob") {
            const texts = new Map();
            const blobs = new Map();
            for (const f of shardFiles) {
              const resp = await fetch(`${baseUrl}/hf/${spec.slug}/${f}`);
              if (f.endsWith(".json")) texts.set(f, await resp.text());
              else blobs.set(f, await resp.blob());
            }
            const opfsStyleSource = {
              async hasFile(p) {
                return texts.has(p) || blobs.has(p);
              },
              async readText(p) {
                const t = texts.get(p);
                if (t === undefined) throw new Error(`missing ${p}`);
                return t;
              },
              async readRange(p, start, end) {
                const b = blobs.get(p);
                if (!b) throw new Error(`missing ${p}`);
                return new Uint8Array(await b.slice(start, end).arrayBuffer());
              },
            };
            const t2 = performance.now();
            const m2 = await mod.MelatoninModel.load(opfsStyleSource, { context: ctx });
            const load2Ms = performance.now() - t2;
            const out2 = await m2.forward(ref.prompt_ids);
            const vsHttp = compareArrays(out2.logits, httpLogits);
            m2.free();
            secondSourceRes = { kind: "OPFS-style Blob WeightSource", loadMs: load2Ms, vsHttp };
          }

          return {
            loadMs,
            genMs,
            tokChecks,
            logitsVsNative,
            worstResidNative,
            logitsVsOracle,
            worstResidOracle,
            staticChecks,
            hookLensOk,
            greedy32,
            mem,
            secondSourceRes,
          };
        },
        { baseUrl: url, spec, ref, shardFiles, tokTests: TOKENIZER_TESTS },
      );

      for (const tc of res.tokChecks) {
        if (!tc.roundTripOk || !tc.hfIdsOk) {
          throw new Error(
            `${spec.repoId} tokenizer failed on ${JSON.stringify(tc.text)}: roundTrip=${tc.roundTripOk} hfIds=${tc.hfIdsOk}`,
          );
        }
      }
      const rCount = getRangeCount(spec.slug);
      if (rCount < 100) {
        throw new Error(`${spec.repoId}: expected >=100 HTTP 206 Range requests, got ${rCount}`);
      }
      const m = res.mem;
      const toMiB = (b) => `${(b / 1048576).toFixed(1)}MiB`;
      console.log(
        `  [q4f32] load=${res.loadMs.toFixed(0)}ms  gen32=${res.genMs.toFixed(0)}ms  http206=${rCount}  peakGPU=${toMiB(m.total_peak_gpu_bytes)} (weights ${toMiB(m.weight_bytes)} + cache ${toMiB(m.session_cache_bytes)} + pool ${toMiB(m.pool_peak_allocated_bytes)})`,
      );
      const ln = res.logitsVsNative;
      console.log(
        `          vs native: logits rel=${ln.relMax.toExponential(3)} abs=${ln.maxAbs.toExponential(3)} cos=${ln.cos.toFixed(8)}`,
      );
      if ((ln.relMax > 1e-5 && ln.maxAbs > 1e-4) || ln.cos < 0.999999) {
        throw new Error(`${spec.repoId} logits vs native mismatch: ${JSON.stringify(ln)}`);
      }
      if (res.worstResidNative) {
        const wn = res.worstResidNative;
        console.log(
          `                     all ${ref.num_layers} resid_post worst_rel=${wn.relMax.toExponential(3)} (L${wn.layer}) min_cos=${wn.cos.toFixed(8)}`,
        );
        if ((wn.relMax > 1e-5 && wn.maxAbs > 1e-4) || wn.cos < 0.999999) {
          throw new Error(`${spec.repoId} resid_post vs native mismatch: ${JSON.stringify(wn)}`);
        }
      }
      if (res.logitsVsOracle && res.worstResidOracle) {
        const lo = res.logitsVsOracle;
        const wo = res.worstResidOracle;
        console.log(
          `          vs oracle: logits rel=${lo.relMax.toExponential(3)} cos=${lo.cos.toFixed(8)} | all ${ref.num_layers} resid_post worst_rel=${wo.relMax.toExponential(3)} (L${wo.layer}) min_cos=${wo.cos.toFixed(8)}`,
        );
        if (lo.relMax > 5e-5 || lo.cos < 0.999999 || wo.relMax > 5e-5 || wo.cos < 0.999999) {
          throw new Error(
            `${spec.repoId} vs oracle mismatch: logits=${JSON.stringify(lo)} resid=${JSON.stringify(wo)}`,
          );
        }
      }
      if (res.staticChecks) {
        const sc = res.staticChecks;
        if (
          sc.embedMaxAbs > 0 ||
          sc.nwGateMaxAbs > 0 ||
          sc.nwDownMaxAbs > 0 ||
          sc.hwQMaxAbs > 0 ||
          sc.hwOMaxAbs > 0
        ) {
          throw new Error(`${spec.repoId} static weight read mismatch: ${JSON.stringify(sc)}`);
        }
        if (!res.hookLensOk) {
          throw new Error(`${spec.repoId} hooks / lensRead check failed`);
        }
        if (sc.normDiffs) {
          let maxN = 0;
          for (const [site, nd] of Object.entries(sc.normDiffs)) {
            if (nd > maxN) maxN = nd;
            if (nd > 1e-6) {
              throw new Error(`${spec.repoId} browser Q4 normWeights('${site}') mismatch: ${nd}`);
            }
          }
          console.log(
            `          normWeights vs mlc_q4_torch (${Object.keys(sc.normDiffs).length} sites): max_abs=${maxN.toExponential(3)}`,
          );
        }
        console.log(
          `          static dequant reads (embed/neuron/head): exact 0.0 | PreparedHookProgram + lensRead: OK`,
        );
      }
      if (JSON.stringify(res.greedy32) !== JSON.stringify(ref.oracle_greedy_32)) {
        throw new Error(
          `${spec.repoId} 32-token greedy mismatch:\n  browser=${res.greedy32}\n  ref    =${ref.oracle_greedy_32}`,
        );
      }
      console.log(
        `          greedy 32 tokens vs ${ref.has_oracle ? "mlc_q4_torch oracle" : "native"}: EXACT MATCH`,
      );
      if (res.secondSourceRes) {
        const s2 = res.secondSourceRes;
        console.log(
          `          [${s2.kind}] load=${s2.loadMs.toFixed(0)}ms  vs HttpRange max_abs=${s2.vsHttp.maxAbs.toExponential(3)}`,
        );
        if (s2.vsHttp.maxAbs > 0) {
          throw new Error(`${spec.repoId} ${s2.kind} differed from HttpRange: ${s2.vsHttp.maxAbs}`);
        }
      }
    }

    console.log(
      `\nALL ${(q4Only ? 0 : MODELS.length) + activeQ4.length} REAL CHECKPOINTS PASSED BROWSER WEBGPU VERIFICATION!`,
    );
  } finally {
    if (browser) await browser.close();
    server.close();
    fs.rmSync(refRoot, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
