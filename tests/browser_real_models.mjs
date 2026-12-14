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
    secondSource: "inmemory",
  },
];

const TOKENIZER_TESTS = [
  "The capital of France is Paris.",
  "In 2026, WebGPU runs 12345 tokens/sec! Hello, world.\nLine 2.",
  "café naïve résumé — 日本語",
  "Gothic: 𐍈 end",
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

/**
 * Compute native melatonin (f16 + f32) logits/sites and HF 32-token greedy + tokenizer references
 * for one model, writing binary Float32 arrays into a temporary in-memory map via a scratch dir.
 */
function buildNativeAndHfRef(spec, snapPath, refDir) {
  const py = "/Users/a9lim/.venv/bin/python";
  const script = `
import json, pathlib, numpy as np, torch, melatonin
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration

snap = pathlib.Path(${JSON.stringify(snapPath)})
ref_dir = pathlib.Path(${JSON.stringify(refDir)})
cls_name = ${JSON.stringify(spec.hfClass)}
prompt = ${JSON.stringify(spec.prompt)}
add_bos = ${spec.addBos ? "True" : "False"}
sites = ${JSON.stringify(spec.sites)}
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
del hf

print(json.dumps({
    "prompt_ids": prompt_ids,
    "hf_greedy_32": hf_greedy_32,
    "hf_greedy_text": tk.decode(hf_greedy_32),
    "tok_refs": tok_refs,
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
  const snapshots = {};
  for (const spec of MODELS) {
    snapshots[spec.slug] = findSnapshot(spec.hfDir);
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

    for (const spec of MODELS) {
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
          const tk = mod.Tokenizer.fromJson(tokJson);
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

            if (dt === "f16") {
              httpF16Logits = out.logits;
            }
            model.free();

            dtypeResults[dt] = {
              loadMs,
              info: model.info,
              logitsDiff,
              siteDiffs,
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
      if (rCount < 100) {
        throw new Error(`${spec.repoId}: expected >=100 HTTP 206 Range requests, got ${rCount}`);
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
        for (const s of spec.sites) {
          const sd = dr.siteDiffs[s];
          console.log(
            `        site ${s.padEnd(28)} max_abs=${sd.maxAbs.toExponential(3)} rel=${sd.relMax.toExponential(3)} cos=${sd.cos.toFixed(8)}`,
          );
          if ((sd.relMax > 1e-5 && sd.maxAbs > 1e-4) || sd.cos < 0.999999) {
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

    console.log("\nALL 3 REAL CHECKPOINTS PASSED BROWSER WEBGPU VERIFICATION!");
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
