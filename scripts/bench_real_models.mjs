#!/usr/bin/env node
/**
 * Side-by-side baseline benchmark harness for @stdlogits/melatonin:
 * Browser WebGPU (headless Chromium) vs Native Metal (melatonin-py) on real HF checkpoints
 * (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3.5-0.8B`, `google/gemma-3-270m`) in packed f16.
 *
 * Measures steady-state medians for:
 *   - Load time (HTTP Range & InMemory in browser; SafetensorsDir mmap on native)
 *   - Peak GPU memory (melatonin-tracked GPU bytes + OS process RSS where observable)
 *   - Prefill tok/s at 128 and 512 tokens
 *   - Decode tok/s & per-token latency (at pos=128)
 *   - Per-token decode latency with a prepared drowse hook program (add + rank-4 projectOut at 3 layers)
 *   - Per-token decode latency with a penultimate lens_read each token (standalone & combined with hooks)
 *
 * Usage:
 *   HF_HUB_OFFLINE=1 node scripts/bench_real_models.mjs [--json]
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
    seedTokens: [785, 6722, 315, 9625, 374],
    hookLayers: [7, 14, 21],
    lensLayer: 26,
  },
  {
    slug: "qwen3_5_08b",
    repoId: "Qwen/Qwen3.5-0.8B",
    hfDir: "models--Qwen--Qwen3.5-0.8B",
    seedTokens: [760, 6511, 314, 9338, 369],
    hookLayers: [6, 12, 18],
    lensLayer: 22,
  },
  {
    slug: "gemma3_270m",
    repoId: "google/gemma-3-270m",
    hfDir: "models--google--gemma-3-270m",
    seedTokens: [2, 818, 5279, 529, 7001, 563],
    hookLayers: [4, 9, 14],
    lensLayer: 16,
    dtype: "f16",
  },
];

const Q4_MODELS = [
  {
    slug: "q4_qwen3_1_7b",
    repoId: "stdlogits/drowse-web-qwen3-1.7b",
    hfDir: "models--stdlogits--drowse-web-qwen3-1.7b",
    seedTokens: [785, 6722, 315, 9625, 374],
    hookLayers: [7, 14, 21],
    lensLayer: 26,
    dtype: "q4f32",
  },
  {
    slug: "q4_gemma3_1b",
    repoId: "stdlogits/drowse-web-gemma3-1b",
    hfDir: "models--stdlogits--drowse-web-gemma3-1b",
    seedTokens: [2, 818, 5279, 529, 7001, 563],
    hookLayers: [6, 13, 20],
    lensLayer: 24,
    dtype: "q4f32",
  },
];

const LOAD_RUNS = 3;
const PREFILL_RUNS = 5;
const DECODE_RUNS = 5;
const DECODE_STEPS = 32;
const MAX_SEQ = 600;

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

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
  const snaps = fs.readdirSync(snapsDir).sort();
  return path.join(snapsDir, snaps[snaps.length - 1]);
}

/** Sample RSS (in bytes) of the Chromium GPU helper process spawned under this Playwright session. */
function sampleChromiumGpuProcessRss() {
  try {
    const out = execFileSync("ps", ["-eo", "pid,ppid,rss,command"], { encoding: "utf8" });
    let gpuRssKb = 0;
    for (const line of out.split("\n")) {
      const m = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(line);
      if (!m) continue;
      const rssKb = Number(m[3]);
      const cmd = m[4];
      if (cmd.includes("Google Chrome for Testing") && cmd.includes("--type=gpu-process")) {
        gpuRssKb = Math.max(gpuRssKb, rssKb);
      }
    }
    return gpuRssKb > 0 ? gpuRssKb * 1024 : null;
  } catch {
    return null;
  }
}

function startStaticRangeServer(snapshots) {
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
      res.end("<!doctype html><html><body>melatonin benchmark</body></html>");
      return;
    }
    let filePath = null;
    if (urlPath.startsWith("/dist/")) {
      filePath = path.join(ROOT, urlPath.slice(1));
    } else if (urlPath.startsWith("/hf/")) {
      const parts = urlPath.slice(4).split("/");
      const slug = parts[0];
      const rel = parts.slice(1).join("/");
      if (snapshots[slug]) filePath = path.join(snapshots[slug], rel);
    }
    if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    const stat = fs.statSync(filePath);
    const ct = mime[path.extname(filePath)] || "application/octet-stream";
    if (req.method === "HEAD") {
      res.writeHead(200, {
        "Content-Type": ct,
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
        res.writeHead(206, {
          "Content-Type": ct,
          "Content-Range": `bytes ${start}-${end}/${stat.size}`,
          "Accept-Ranges": "bytes",
          "Content-Length": end - start + 1,
        });
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }
    }
    res.writeHead(200, {
      "Content-Type": ct,
      "Content-Length": stat.size,
      "Accept-Ranges": "bytes",
    });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      resolve({ server, url: `http://127.0.0.1:${server.address().port}` });
    });
  });
}

function benchNativeModel(spec, snapPath, dtype = "f16") {
  const py = process.env.PYTHON ?? "python3";
  const script = `
import json, resource, statistics, time, numpy as np, melatonin

snap = ${JSON.stringify(snapPath)}
dtype = ${JSON.stringify(dtype)}
seed = ${JSON.stringify(spec.seedTokens)}
hook_layers = ${JSON.stringify(spec.hookLayers)}
lens_layer = ${spec.lensLayer}
load_runs = ${LOAD_RUNS}
prefill_runs = ${PREFILL_RUNS}
decode_runs = ${DECODE_RUNS}
decode_steps = ${DECODE_STEPS}
max_seq = ${MAX_SEQ}

# 1. Load time (median of load_runs)
load_ms = []
model = None
for i in range(load_runs):
    if model is not None:
        del model
    t0 = time.perf_counter()
    model = melatonin.Model.load(snap, weight_dtype=dtype)
    load_ms.append((time.perf_counter() - t0) * 1000.0)

info = model.info
d = int(info["hidden_size"])
p128 = [seed[i % len(seed)] for i in range(128)]
p512 = [seed[i % len(seed)] for i in range(512)]

sess = model.new_session(max_seq)

# 2. Prefill 128
model.sample_next(p128, session=sess, temperature=0.0, return_top_k=1)  # warmup
p128_ms = []
for _ in range(prefill_runs):
    sess.reset()
    t0 = time.perf_counter()
    model.sample_next(p128, session=sess, temperature=0.0, return_top_k=1)
    p128_ms.append((time.perf_counter() - t0) * 1000.0)

# 3. Prefill 512 (capture peak GPU memory after prefill-512)
sess.reset()
model.reset_pool_peak()
model.sample_next(p512, session=sess, temperature=0.0, return_top_k=1)  # warmup
p512_ms = []
for _ in range(prefill_runs):
    sess.reset()
    t0 = time.perf_counter()
    model.sample_next(p512, session=sess, temperature=0.0, return_top_k=1)
    p512_ms.append((time.perf_counter() - t0) * 1000.0)
mem_prefill512 = model.memory_stats(sess)

# Helper to time steady-state decode (decode_runs x decode_steps after 128-token prefill)
def time_decode(prep=None, do_lens=False):
    lens_site = f"blocks.{lens_layer}.resid_post"
    # Warmup
    sess.reset()
    r = model.sample_next(p128, session=sess, hooks=prep, temperature=0.0, return_top_k=1)
    tok = int(r["token_id"])
    for _ in range(4):
        r = model.sample_next([tok], session=sess, hooks=prep, temperature=0.0, return_top_k=1)
        if do_lens:
            model.lens_read(r["reads"][lens_site].reshape(1, d), top_k=8)
        tok = int(r["token_id"])

    run_ms_per_tok = []
    for _ in range(decode_runs):
        sess.reset()
        r = model.sample_next(p128, session=sess, hooks=prep, temperature=0.0, return_top_k=1)
        tok = int(r["token_id"])
        for _ in range(2):
            r = model.sample_next([tok], session=sess, hooks=prep, temperature=0.0, return_top_k=1)
            tok = int(r["token_id"])
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            r = model.sample_next([tok], session=sess, hooks=prep, temperature=0.0, return_top_k=1)
            if do_lens:
                model.lens_read(r["reads"][lens_site].reshape(1, d), top_k=8)
            tok = int(r["token_id"])
        dt = (time.perf_counter() - t0) * 1000.0
        run_ms_per_tok.append(dt / decode_steps)
    return float(statistics.median(run_ms_per_tok)), run_ms_per_tok

# 4. Plain decode
dec_plain_ms, _ = time_decode(None, False)

# 5. Typical drowse prepared hook program: 1 resid add + 1 rank-4 project_out at 3 layers
vec = np.linspace(-0.02, 0.02, d, dtype=np.float32)
rank = 4
basis = np.zeros((rank, d), dtype=np.float32)
for k in range(rank):
    basis[k, k] = 1.0

hp_drowse = melatonin.HookProgram()
for l in hook_layers:
    site = f"blocks.{l}.resid_post"
    hp_drowse.add(site, vec, scale=1.0)
    hp_drowse.project_out(site, basis, basis, scale=1.0)
prep_drowse = model.prepare_hooks(hp_drowse)
dec_hooks_ms, _ = time_decode(prep_drowse, False)

# 6. Lens read each token (read penultimate resid_post at last pos + lens_read top_k=8)
hp_lens = melatonin.HookProgram()
hp_lens.read(f"blocks.{lens_layer}.resid_post", positions="last")
prep_lens = model.prepare_hooks(hp_lens)
dec_lens_ms, _ = time_decode(prep_lens, True)

# 7. Combined: drowse hooks + lens read each token
hp_both = melatonin.HookProgram()
for l in hook_layers:
    site = f"blocks.{l}.resid_post"
    hp_both.add(site, vec, scale=1.0)
    hp_both.project_out(site, basis, basis, scale=1.0)
hp_both.read(f"blocks.{lens_layer}.resid_post", positions="last")
prep_both = model.prepare_hooks(hp_both)
dec_both_ms, _ = time_decode(prep_both, True)

ru_maxrss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # bytes on macOS

p128_med = float(statistics.median(p128_ms))
p512_med = float(statistics.median(p512_ms))
print(json.dumps({
    "adapter": info["adapter_name"],
    "load_ms": float(statistics.median(load_ms)),
    "prefill_128_ms": p128_med,
    "prefill_128_tps": 128.0 / (p128_med / 1000.0),
    "prefill_512_ms": p512_med,
    "prefill_512_tps": 512.0 / (p512_med / 1000.0),
    "decode_ms": dec_plain_ms,
    "decode_tps": 1000.0 / dec_plain_ms,
    "decode_hooks_ms": dec_hooks_ms,
    "decode_lens_ms": dec_lens_ms,
    "decode_hooks_lens_ms": dec_both_ms,
    "mem_prefill512": mem_prefill512,
    "peak_rss_bytes": ru_maxrss_bytes,
}))
`;
  const env = {
    ...process.env,
    HF_HUB_OFFLINE: "1",
    PYTHONPATH: `${ROOT}/python:${ROOT}/python/build`,
  };
  const stdout = execFileSync(py, ["-c", script], { env, maxBuffer: 16 * 1024 * 1024 });
  return JSON.parse(stdout.toString("utf8"));
}

async function benchBrowserModel(browser, baseUrl, spec, snapPath, dtype = "f16") {
  const page = await browser.newPage();
  page.on("pageerror", (err) => console.error("[pageerror]", err));
  await page.goto(baseUrl);

  let peakGpuProcRss = sampleChromiumGpuProcessRss() || 0;
  const rssTimer = setInterval(() => {
    const r = sampleChromiumGpuProcessRss();
    if (r && r > peakGpuProcRss) peakGpuProcRss = r;
  }, 150);

  const snapFiles = fs
    .readdirSync(snapPath)
    .filter(
      (f) =>
        f === "config.json" ||
        f === "model.safetensors.index.json" ||
        f.endsWith(".safetensors") ||
        f === "mlc-chat-config.json" ||
        f === "tensor-cache.json" ||
        (f.startsWith("params_shard_") && f.endsWith(".bin")),
    );

  try {
    const res = await page.evaluate(
      async ({
        baseUrl,
        spec,
        snapFiles,
        dtype,
        loadRuns,
        prefillRuns,
        decodeRuns,
        decodeSteps,
        maxSeq,
      }) => {
        const mod = await import(`${baseUrl}/dist/index.js`);
        const ctx = await mod.initMelatonin(`${baseUrl}/dist/wasm/melatonin_wasm_bg.wasm`);

        function med(arr) {
          const s = [...arr].sort((a, b) => a - b);
          const m = Math.floor(s.length / 2);
          return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
        }

        // 1a. Load time via HttpRangeWeightSource (median of loadRuns)
        const loadHttpMs = [];
        let model = null;
        for (let i = 0; i < loadRuns; i++) {
          if (model) model.free();
          const src = new mod.HttpRangeWeightSource(`${baseUrl}/hf/${spec.slug}`);
          const t0 = performance.now();
          model = await mod.MelatoninModel.load(src, { context: ctx, weightDtype: dtype });
          loadHttpMs.push(performance.now() - t0);
        }

        const d = model.info.hidden_size;
        const p128 = Array.from(
          { length: 128 },
          (_, i) => spec.seedTokens[i % spec.seedTokens.length],
        );
        const p512 = Array.from(
          { length: 512 },
          (_, i) => spec.seedTokens[i % spec.seedTokens.length],
        );
        const sess = model.newSession(maxSeq);

        // 2. Prefill 128
        await model.sampleNext(p128, { session: sess, temperature: 0, returnTopK: 1 });
        const p128Ms = [];
        for (let i = 0; i < prefillRuns; i++) {
          sess.reset();
          const t0 = performance.now();
          await model.sampleNext(p128, { session: sess, temperature: 0, returnTopK: 1 });
          p128Ms.push(performance.now() - t0);
        }

        // 3. Prefill 512 (record peak GPU memory after prefill-512)
        sess.reset();
        model.resetPoolPeak();
        await model.sampleNext(p512, { session: sess, temperature: 0, returnTopK: 1 });
        const p512Ms = [];
        for (let i = 0; i < prefillRuns; i++) {
          sess.reset();
          const t0 = performance.now();
          await model.sampleNext(p512, { session: sess, temperature: 0, returnTopK: 1 });
          p512Ms.push(performance.now() - t0);
        }
        const memPrefill512 = model.memoryStats(sess);

        async function timeDecode(prep, doLens) {
          const lensSite = `blocks.${spec.lensLayer}.resid_post`;
          // Warmup
          sess.reset();
          let r = await model.sampleNext(p128, {
            session: sess,
            hooks: prep ?? undefined,
            temperature: 0,
            returnTopK: 1,
          });
          let tok = r.tokenId;
          for (let w = 0; w < 4; w++) {
            r = await model.sampleNext([tok], {
              session: sess,
              hooks: prep ?? undefined,
              temperature: 0,
              returnTopK: 1,
            });
            if (doLens) {
              await model.lensRead(r.reads[lensSite].data, { nRows: 1, topK: 8 });
            }
            tok = r.tokenId;
          }

          const runMsPerTok = [];
          for (let run = 0; run < decodeRuns; run++) {
            sess.reset();
            r = await model.sampleNext(p128, {
              session: sess,
              hooks: prep ?? undefined,
              temperature: 0,
              returnTopK: 1,
            });
            tok = r.tokenId;
            for (let w = 0; w < 2; w++) {
              r = await model.sampleNext([tok], {
                session: sess,
                hooks: prep ?? undefined,
                temperature: 0,
                returnTopK: 1,
              });
              tok = r.tokenId;
            }
            const t0 = performance.now();
            for (let s = 0; s < decodeSteps; s++) {
              r = await model.sampleNext([tok], {
                session: sess,
                hooks: prep ?? undefined,
                temperature: 0,
                returnTopK: 1,
              });
              if (doLens) {
                await model.lensRead(r.reads[lensSite].data, { nRows: 1, topK: 8 });
              }
              tok = r.tokenId;
            }
            runMsPerTok.push((performance.now() - t0) / decodeSteps);
          }
          return med(runMsPerTok);
        }

        // 4. Plain decode
        const decPlainMs = await timeDecode(null, false);

        // 5. Typical drowse prepared hooks: add + rank-4 projectOut at 3 layers
        const vec = new Float32Array(d);
        for (let i = 0; i < d; i++) vec[i] = -0.02 + (0.04 * i) / (d - 1);
        const rank = 4;
        const basis = new Float32Array(rank * d);
        for (let k = 0; k < rank; k++) basis[k * d + k] = 1.0;

        const hpDrowse = new mod.HookProgram();
        for (const l of spec.hookLayers) {
          const site = `blocks.${l}.resid_post`;
          hpDrowse.add(site, vec, { scale: 1.0 }).projectOut(site, basis, basis, rank, d, {
            scale: 1.0,
          });
        }
        const prepDrowse = model.prepareHooks(hpDrowse);
        const decHooksMs = await timeDecode(prepDrowse, false);
        prepDrowse.free();

        // 6. Lens read each token
        const hpLens = new mod.HookProgram().read(`blocks.${spec.lensLayer}.resid_post`, {
          positions: "last",
        });
        const prepLens = model.prepareHooks(hpLens);
        const decLensMs = await timeDecode(prepLens, true);
        prepLens.free();

        // 7. Combined: drowse hooks + lens read each token
        const hpBoth = new mod.HookProgram();
        for (const l of spec.hookLayers) {
          const site = `blocks.${l}.resid_post`;
          hpBoth.add(site, vec, { scale: 1.0 }).projectOut(site, basis, basis, rank, d, {
            scale: 1.0,
          });
        }
        hpBoth.read(`blocks.${spec.lensLayer}.resid_post`, { positions: "last" });
        const prepBoth = model.prepareHooks(hpBoth);
        const decBothMs = await timeDecode(prepBoth, true);
        prepBoth.free();

        sess.free();
        model.free();

        // 1b. Load time via InMemoryWeightSource (local bytes already cached, analogous to OPFS)
        const files = {};
        for (const f of snapFiles) {
          const resp = await fetch(`${baseUrl}/hf/${spec.slug}/${f}`);
          files[f] = f.endsWith(".json")
            ? await resp.text()
            : new Uint8Array(await resp.arrayBuffer());
        }
        const inMemSrc = new mod.InMemoryWeightSource(files);
        const loadMemMs = [];
        for (let i = 0; i < loadRuns; i++) {
          const t0 = performance.now();
          const m2 = await mod.MelatoninModel.load(inMemSrc, { context: ctx, weightDtype: dtype });
          loadMemMs.push(performance.now() - t0);
          m2.free();
        }

        const p128Med = med(p128Ms);
        const p512Med = med(p512Ms);
        return {
          maxBinding: ctx.maxStorageBufferBindingSize,
          load_http_ms: med(loadHttpMs),
          load_inmem_ms: med(loadMemMs),
          prefill_128_ms: p128Med,
          prefill_128_tps: 128.0 / (p128Med / 1000.0),
          prefill_512_ms: p512Med,
          prefill_512_tps: 512.0 / (p512Med / 1000.0),
          decode_ms: decPlainMs,
          decode_tps: 1000.0 / decPlainMs,
          decode_hooks_ms: decHooksMs,
          decode_lens_ms: decLensMs,
          decode_hooks_lens_ms: decBothMs,
          mem_prefill512: memPrefill512,
        };
      },
      {
        baseUrl,
        spec,
        snapFiles,
        dtype,
        loadRuns: LOAD_RUNS,
        prefillRuns: PREFILL_RUNS,
        decodeRuns: DECODE_RUNS,
        decodeSteps: DECODE_STEPS,
        maxSeq: MAX_SEQ,
      },
    );
    clearInterval(rssTimer);
    return { ...res, peak_gpu_proc_rss_bytes: peakGpuProcRss || null };
  } finally {
    clearInterval(rssTimer);
    await page.close();
  }
}

async function main() {
  const jsonOnly = process.argv.includes("--json");
  const q4Mode = process.argv.includes("--q4");
  const activeModels = q4Mode ? Q4_MODELS : MODELS;
  const snapshots = {};
  for (const spec of activeModels) {
    snapshots[spec.slug] = findSnapshot(spec.hfDir);
  }
  const { server, url } = await startStaticRangeServer(snapshots);
  const execPath = findChromiumExecutable();
  const chromiumVersion = execPath
    ? execFileSync(execPath, ["--version"], { encoding: "utf8" }).trim()
    : "unknown";
  const macVersion = execFileSync("sw_vers", ["-productVersion"], { encoding: "utf8" }).trim();
  const cpuBrand = execFileSync("sysctl", ["-n", "machdep.cpu.brand_string"], {
    encoding: "utf8",
  }).trim();

  let browser;
  const allResults = {
    machine: {
      cpu: cpuBrand,
      macos: macVersion,
      chromium: chromiumVersion,
      loadRuns: LOAD_RUNS,
      prefillRuns: PREFILL_RUNS,
      decodeRuns: DECODE_RUNS,
      decodeSteps: DECODE_STEPS,
      maxSeq: MAX_SEQ,
    },
    models: {},
  };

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

    for (const spec of activeModels) {
      const dt = spec.dtype || "f16";
      if (!jsonOnly) {
        console.error(`Benchmarking ${spec.repoId} (${dt})...`);
      }
      const nativeRes = benchNativeModel(spec, snapshots[spec.slug], dt);
      const browserRes = await benchBrowserModel(browser, url, spec, snapshots[spec.slug], dt);
      allResults.models[spec.repoId] = { dtype: dt, native: nativeRes, browser: browserRes };
    }
  } finally {
    if (browser) await browser.close();
    server.close();
  }

  if (jsonOnly) {
    console.log(JSON.stringify(allResults, null, 2));
    return;
  }

  const fmtMiB = (b) => `${(b / (1024 * 1024)).toFixed(0)} MiB`;
  const fmtDelta = (d) => `${d >= 0 ? "+" : ""}${d.toFixed(2)} ms`;
  console.log(
    `\nMachine: ${cpuBrand}, macOS ${macVersion}, ${chromiumVersion} (medians: load=${LOAD_RUNS}x, prefill=${PREFILL_RUNS}x, decode=${DECODE_RUNS}x${DECODE_STEPS} toks @ pos=128)\n`,
  );
  for (const [repoId, { dtype: dt, native: n, browser: b }] of Object.entries(allResults.models)) {
    console.log(`=== ${repoId} (${dt}) ===`);
    console.log(
      `  Load time:         browser HTTP=${b.load_http_ms.toFixed(0)} ms / InMem=${b.load_inmem_ms.toFixed(0)} ms  |  native mmap=${n.load_ms.toFixed(0)} ms`,
    );
    console.log(
      `  Peak GPU (tracked): browser=${fmtMiB(b.mem_prefill512.total_peak_gpu_bytes)} (weights ${fmtMiB(b.mem_prefill512.weight_bytes)} + cache ${fmtMiB(b.mem_prefill512.session_cache_bytes)} + pool ${fmtMiB(b.mem_prefill512.pool_peak_allocated_bytes)})  |  native=${fmtMiB(n.mem_prefill512.total_peak_gpu_bytes)}`,
    );
    console.log(
      `  OS peak RSS:       browser GPU-proc=${b.peak_gpu_proc_rss_bytes ? fmtMiB(b.peak_gpu_proc_rss_bytes) : "n/a"}  |  native proc=${fmtMiB(n.peak_rss_bytes)}`,
    );
    console.log(
      `  Prefill 128:       browser=${b.prefill_128_tps.toFixed(1)} tok/s (${b.prefill_128_ms.toFixed(1)} ms)  |  native=${n.prefill_128_tps.toFixed(1)} tok/s (${n.prefill_128_ms.toFixed(1)} ms)`,
    );
    console.log(
      `  Prefill 512:       browser=${b.prefill_512_tps.toFixed(1)} tok/s (${b.prefill_512_ms.toFixed(1)} ms)  |  native=${n.prefill_512_tps.toFixed(1)} tok/s (${n.prefill_512_ms.toFixed(1)} ms)`,
    );
    console.log(
      `  Decode (plain):    browser=${b.decode_tps.toFixed(1)} tok/s (${b.decode_ms.toFixed(2)} ms/tok)  |  native=${n.decode_tps.toFixed(1)} tok/s (${n.decode_ms.toFixed(2)} ms/tok)`,
    );
    console.log(
      `  Decode + hooks:    browser=${b.decode_hooks_ms.toFixed(2)} ms/tok (${fmtDelta(b.decode_hooks_ms - b.decode_ms)})  |  native=${n.decode_hooks_ms.toFixed(2)} ms/tok (${fmtDelta(n.decode_hooks_ms - n.decode_ms)})`,
    );
    console.log(
      `  Decode + lens:     browser=${b.decode_lens_ms.toFixed(2)} ms/tok (${fmtDelta(b.decode_lens_ms - b.decode_ms)})  |  native=${n.decode_lens_ms.toFixed(2)} ms/tok (${fmtDelta(n.decode_lens_ms - n.decode_ms)})`,
    );
    console.log(
      `  Decode + both:     browser=${b.decode_hooks_lens_ms.toFixed(2)} ms/tok (${fmtDelta(b.decode_hooks_lens_ms - b.decode_ms)})  |  native=${n.decode_hooks_lens_ms.toFixed(2)} ms/tok (${fmtDelta(n.decode_hooks_lens_ms - n.decode_ms)})\n`,
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
