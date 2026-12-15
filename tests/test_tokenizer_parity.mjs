#!/usr/bin/env node
/**
 * Exhaustive HF `tokenizers` added-token parity suite for @stdlogits/melatonin `Tokenizer`,
 * verified in BOTH native Node (direct import of `dist/tokenizer.js`) and headless Chromium
 * browser (`dist/index.js`).
 *
 * Covers:
 *   1. All real checkpoints in `browser_real_models.mjs` (`Qwen3-0.6B`, `Qwen3.5-0.8B`, `gemma-3-270m`).
 *   2. All six published MLC Q4 repos (`drowse-web-qwen3-1.7b`, `drowse-web-gemma3-1b`,
 *      `drowse-web-gemma3-1b-pt`, `drowse-web-qwen35-2b-base`, `drowse-web-gemma3-4b`,
 *      `drowse-web-qwen3-4b`), plus `gpt2` and `pythia-70m` when cached.
 *   3. Adversarial inputs: added tokens inside words, with/without surrounding spaces,
 *      adjacent pairs, partial prefixes (`<thin`, `<tool_cal`, `<unuse`, ...), and EVERY
 *      Qwen3 added token in content (both `special: true` and `special: false`).
 *   4. Synthetic adversarial tokenizers exercising `single_word` (including Unicode `\w`
 *      combining marks & astral letters and longest-match rejection without backtracking),
 *      `lstrip` / `rstrip` (ASCII & Unicode `\s` + clamping against prior match),
 *      `normalized: true` vs `false` (`Lowercase`, `NFC`, `Replace`), `LeftmostLongest`
 *      overlap & order resolution, and `decode(ids, skipSpecialTokens)`.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";
import { Tokenizer } from "../dist/tokenizer.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const REAL_REPOS = [
  { repoId: "Qwen/Qwen3-0.6B", hfDir: "models--Qwen--Qwen3-0.6B", required: true },
  { repoId: "Qwen/Qwen3.5-0.8B", hfDir: "models--Qwen--Qwen3.5-0.8B", required: true },
  { repoId: "google/gemma-3-270m", hfDir: "models--google--gemma-3-270m", required: true },
  { repoId: "stdlogits/drowse-web-qwen3-1.7b", hfDir: "models--stdlogits--drowse-web-qwen3-1.7b", required: false },
  { repoId: "stdlogits/drowse-web-gemma3-1b", hfDir: "models--stdlogits--drowse-web-gemma3-1b", required: false },
  { repoId: "stdlogits/drowse-web-gemma3-1b-pt", hfDir: "models--stdlogits--drowse-web-gemma3-1b-pt", required: false },
  { repoId: "stdlogits/drowse-web-qwen35-2b-base", hfDir: "models--stdlogits--drowse-web-qwen35-2b-base", required: false },
  { repoId: "stdlogits/drowse-web-gemma3-4b", hfDir: "models--stdlogits--drowse-web-gemma3-4b", required: false },
  { repoId: "stdlogits/drowse-web-qwen3-4b", hfDir: "models--stdlogits--drowse-web-qwen3-4b", required: false },
  { repoId: "openai-community/gpt2", hfDir: "models--openai-community--gpt2", required: false },
  { repoId: "EleutherAI/pythia-70m", hfDir: "models--EleutherAI--pythia-70m", required: false },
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

function findTokenizerJson(hfDir) {
  const snapsDir = path.join(os.homedir(), ".cache", "huggingface", "hub", hfDir, "snapshots");
  if (!fs.existsSync(snapsDir)) return null;
  const snaps = fs.readdirSync(snapsDir).sort();
  if (snaps.length === 0) return null;
  const tj = path.join(snapsDir, snaps[snaps.length - 1], "tokenizer.json");
  return fs.existsSync(tj) ? tj : null;
}

function buildByteLevelBaseVocab() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const vocab = {};
  for (let i = 0; i < cs.length; i++) {
    vocab[String.fromCodePoint(cs[i])] = i;
  }
  return vocab;
}

function makeSyntheticByteLevelTokenizer(normalizer, addedSpecs) {
  return {
    version: "1.0",
    normalizer,
    pre_tokenizer: { type: "ByteLevel", add_prefix_space: false, trim_offsets: false, use_regex: true },
    decoder: { type: "ByteLevel", add_prefix_space: false, trim_offsets: false, use_regex: true },
    model: { type: "BPE", vocab: buildByteLevelBaseVocab(), merges: [] },
    added_tokens: addedSpecs.map((t, i) => ({
      id: 256 + i,
      single_word: false,
      lstrip: false,
      rstrip: false,
      normalized: !(t.special ?? false),
      special: false,
      ...t,
    })),
  };
}

function buildAdversarialTexts(parsed) {
  const texts = [
    "The capital of France is Paris.",
    "foo<think>bar</think>baz",
    " <think> hello </think> ",
    "<think></think><tool_call></tool_call>",
    "<thin <think <tool_cal </thin </tool_cal",
    "<think>nested <tool_call>{\"a\":1}</tool_call> end</think>",
    "prefix<|im_start|>user\n<think>hi</think><|im_end|>suffix",
    "a<unused0>b <unused0> <mask> [multimodal] <unused6241><unused0>",
    "<unuse <unused <mas [multimoda",
    "hello   world  a    b        indent",
    "café naïve résumé — 日本語 𐍈",
  ];
  const added = parsed.added_tokens ?? [];
  // For Qwen3 / Qwen3.5 / GPT-2 / Pythia (<= 40 added tokens), test EVERY added token individually
  // and also combine every added token into one continuous string.
  const selected = added.length <= 40 ? added : added.slice(0, 20).concat(added.slice(-10));
  for (const t of selected) {
    texts.push(`pre${t.content}post`);
    texts.push(` ${t.content} `);
    texts.push(`${t.content}${t.content}`);
    if (t.content.length > 2) {
      texts.push(`x${t.content.slice(0, -1)}y`);
    }
  }
  if (added.length > 0 && added.length <= 40) {
    texts.push(added.map((t) => t.content).join(""));
    texts.push(added.map((t) => `w${t.content}w`).join(" "));
  }
  return texts;
}

function buildSyntheticSuites() {
  return [
    {
      name: "synthetic:flags_and_overlaps_lowercase",
      json: makeSyntheticByteLevelTokenizer({ type: "Lowercase" }, [
        { content: "my", lstrip: true, rstrip: true, normalized: true },
        { content: "name", normalized: true },
        { content: "ony", single_word: true, normalized: true },
        { content: "[CLS]", normalized: false, special: true },
        { content: "[SEP]", normalized: false, special: true },
        { content: "<mask>", single_word: true, lstrip: true, rstrip: true, normalized: false },
        { content: "<mas", normalized: false },
        { content: "abcd", normalized: false },
        { content: "ab", normalized: false },
        { content: "bc", normalized: false },
        { content: "bcd", normalized: false },
        { content: "abc", single_word: true, normalized: true },
      ]),
      texts: [
        "[CLS] My name is Anthony [SEP]",
        "[cls] MY NAME is ony [SEP]",
        "Hi <mask> there\t<mask>\t<mask>\u2000",
        "a<mask> <mask>b _<mask> -<mask>, <mask>. <mas <mask>",
        "◌\u0330<mask> <mask>\u0301 é<mask> 日<mask> 𐍈<mask> <mask>𐍈",
        "abcd abx abcx xbcx bcd abc ABC aBc xabc",
        "   my   name   ",
        "my<mask>my",
        "<a><mas><mask>",
      ],
    },
    {
      name: "synthetic:single_word_and_strip_interaction",
      json: makeSyntheticByteLevelTokenizer(null, [
        { content: "abc", single_word: true, normalized: false },
        { content: "ab", single_word: false, normalized: false },
        { content: "bc", single_word: false, normalized: false },
        { content: "<t>", rstrip: true, normalized: false },
        { content: "  ", normalized: false },
        { content: "<a>", rstrip: true, normalized: false },
        { content: "<b>", lstrip: true, normalized: false },
      ]),
      texts: [
        "abcd xabc xabcd abc -abc-",
        "a<t>   b",
        "x<a>   <b>y",
        "<a><b> <a> <b>",
      ],
    },
    {
      name: "synthetic:nfc_and_prefix_longest_match",
      json: makeSyntheticByteLevelTokenizer({ type: "NFC" }, [
        { content: "café", normalized: true },
        { content: "naïve", normalized: false },
        { content: "<thin", normalized: false },
        { content: "<think>", normalized: false },
        { content: "<think>!", normalized: false },
      ]),
      texts: [
        "cafe\u0301 café",
        "nai\u0308ve naïve",
        "<thin <think <think> <think>! <think>!<think>",
      ],
    },
    {
      name: "synthetic:replace_normalizer_gemma_style",
      json: makeSyntheticByteLevelTokenizer(
        { type: "Replace", pattern: { String: " " }, content: "\u2581" },
        [
          { content: "<unused0>", normalized: false },
          { content: " foo", normalized: true },
          { content: " bar", normalized: false },
        ],
      ),
      texts: [
        "a<unused0>b foo bar",
        " foo  bar <unused0> foo",
      ],
    },
  ];
}

function computeHfReferences(items) {
  const py = process.env.PYTHON ?? "python3";
  const script = `
import json, pathlib, sys
from tokenizers import Tokenizer as HfTok
from transformers import AutoTokenizer

req = json.loads(sys.stdin.read())
out = {}
for item in req:
    if item.get("useAuto"):
        tk = AutoTokenizer.from_pretrained(pathlib.Path(item["path"]).parent, local_files_only=True)
        cases = []
        for text in item["texts"]:
            ids = tk.encode(text, add_special_tokens=False)
            cases.append({
                "ids": ids,
                "decKeep": tk.decode(ids, skip_special_tokens=False),
                "decSkip": tk.decode(ids, skip_special_tokens=True),
            })
        out[item["name"]] = cases
        continue
    tk = HfTok.from_file(item["path"]) if "path" in item else HfTok.from_str(item["jsonStr"])
    cases = []
    for text in item["texts"]:
        enc = tk.encode(text, add_special_tokens=False)
        ids = enc.ids
        cases.append({
            "ids": ids,
            "decKeep": tk.decode(ids, skip_special_tokens=False),
            "decSkip": tk.decode(ids, skip_special_tokens=True),
        })
    out[item["name"]] = cases
print(json.dumps(out))
`;
  const stdout = execFileSync(py, ["-c", script], {
    input: JSON.stringify(items),
    maxBuffer: 64 * 1024 * 1024,
    encoding: "utf8",
  });
  return JSON.parse(stdout);
}

function startServer(tokPaths) {
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    if (urlPath === "/") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end("<!doctype html><html><body>melatonin tokenizer parity</body></html>");
      return;
    }
    if (urlPath.startsWith("/dist/")) {
      const fp = path.join(ROOT, urlPath.slice(1));
      if (!fs.existsSync(fp)) {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      const ct = fp.endsWith(".js") ? "text/javascript; charset=utf-8" : "application/octet-stream";
      res.writeHead(200, { "Content-Type": ct });
      fs.createReadStream(fp).pipe(res);
      return;
    }
    if (urlPath.startsWith("/tok/")) {
      const key = decodeURIComponent(urlPath.slice(5));
      const fp = tokPaths.get(key);
      if (!fp || !fs.existsSync(fp)) {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      fs.createReadStream(fp).pipe(res);
      return;
    }
    if (urlPath.startsWith("/tokcfg/")) {
      const key = decodeURIComponent(urlPath.slice(8));
      const fp = tokPaths.get(key);
      const cfgPath = fp ? path.join(path.dirname(fp), "tokenizer_config.json") : null;
      if (!cfgPath || !fs.existsSync(cfgPath)) {
        res.writeHead(404);
        res.end("not found");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      fs.createReadStream(cfgPath).pipe(res);
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      resolve({ server, url: `http://127.0.0.1:${server.address().port}` });
    });
  });
}

async function main() {
  const pyItems = [];
  const evalSuites = [];
  const tokPaths = new Map();

  for (const spec of REAL_REPOS) {
    const tjPath = findTokenizerJson(spec.hfDir);
    if (!tjPath) {
      if (spec.required) {
        throw new Error(`Required tokenizer.json missing for ${spec.repoId}`);
      }
      console.log(`[skip] ${spec.repoId} tokenizer.json not cached locally`);
      continue;
    }
    const parsed = JSON.parse(fs.readFileSync(tjPath, "utf8"));
    const texts = buildAdversarialTexts(parsed);
    tokPaths.set(spec.repoId, tjPath);
    pyItems.push({ name: spec.repoId, path: tjPath, texts });
    evalSuites.push({ name: spec.repoId, parsed, tokCfg: undefined, texts, isReal: true, withConfig: false });

    // If tokenizer_config.json defines extra added_tokens_decoder entries not in tokenizer.json
    // (e.g. Qwen3.5 <think>/</think>/<|audio_start|>), also verify Tokenizer.fromJson(tok, cfg)
    // against transformers AutoTokenizer.from_pretrained.
    const cfgPath = path.join(path.dirname(tjPath), "tokenizer_config.json");
    if (fs.existsSync(cfgPath)) {
      const parsedCfg = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
      const jsonIds = new Set((parsed.added_tokens ?? []).map((t) => t.id));
      const extraTokens = Object.entries(parsedCfg.added_tokens_decoder ?? {})
        .map(([k, v]) => ({ id: Number(k), ...v }))
        .filter((t) => !jsonIds.has(t.id));
      if (extraTokens.length > 0) {
        const autoName = `${spec.repoId}+config`;
        const autoTexts = [
          "foo<think>bar</think>baz",
          " <think> hello </think> <tool_response>ok</tool_response> ",
          ...extraTokens.flatMap((t) => [`pre${t.content}post`, ` ${t.content} `, `${t.content}${t.content}`]),
        ];
        tokPaths.set(autoName, tjPath);
        pyItems.push({ name: autoName, path: tjPath, texts: autoTexts, useAuto: true });
        evalSuites.push({
          name: autoName,
          parsed,
          tokCfg: parsedCfg,
          texts: autoTexts,
          isReal: true,
          withConfig: true,
        });
      }
    }
  }

  for (const s of buildSyntheticSuites()) {
    const jsonStr = JSON.stringify(s.json);
    pyItems.push({ name: s.name, jsonStr, texts: s.texts });
    evalSuites.push({ name: s.name, parsed: s.json, tokCfg: undefined, texts: s.texts, isReal: false, withConfig: false });
  }

  const hfRefs = computeHfReferences(pyItems);

  // 1. Native Node parity check
  let nativeCases = 0;
  for (const suite of evalSuites) {
    const t0 = performance.now();
    const tk = Tokenizer.fromJson(suite.parsed, suite.tokCfg);
    const initMs = performance.now() - t0;
    const refs = hfRefs[suite.name];
    for (let i = 0; i < suite.texts.length; i++) {
      nativeCases++;
      const text = suite.texts[i];
      const ids = tk.encode(text);
      const decKeep = tk.decode(ids, false);
      const decSkip = tk.decode(ids, true);
      const r = refs[i];
      if (
        JSON.stringify(ids) !== JSON.stringify(r.ids) ||
        decKeep !== r.decKeep ||
        decSkip !== r.decSkip
      ) {
        throw new Error(
          `Native Node tokenizer mismatch [${suite.name}] text=${JSON.stringify(text)}:\n` +
            `  ids  got=${JSON.stringify(ids)} ref=${JSON.stringify(r.ids)}\n` +
            `  keep got=${JSON.stringify(decKeep)} ref=${JSON.stringify(r.decKeep)}\n` +
            `  skip got=${JSON.stringify(decSkip)} ref=${JSON.stringify(r.decSkip)}`,
        );
      }
    }
    console.log(
      `[native ] ${suite.name.padEnd(44)} ${suite.texts.length.toString().padStart(3)}/${suite.texts.length} exact (init=${initMs.toFixed(1)}ms)`,
    );
  }

  // 2. Headless Chromium browser parity check (same suites through dist/index.js)
  const { server, url } = await startServer(tokPaths);
  const execPath = findChromiumExecutable();
  let browser;
  let browserCases = 0;
  try {
    browser = await chromium.launch({
      headless: true,
      executablePath: execPath,
      args: ["--headless=new", "--no-sandbox"],
    });
    const page = await browser.newPage();
    page.on("pageerror", (err) => console.error("[pageerror]", err));
    await page.goto(url);

    const browserSpecs = evalSuites.map((s) => ({
      name: s.name,
      isReal: s.isReal,
      withConfig: s.withConfig,
      inlineJson: s.isReal ? null : s.parsed,
      texts: s.texts,
      refs: hfRefs[s.name],
    }));

    const summary = await page.evaluate(
      async ({ baseUrl, specs }) => {
        const mod = await import(`${baseUrl}/dist/index.js`);
        const results = [];
        for (const s of specs) {
          const raw = s.isReal
            ? await (await fetch(`${baseUrl}/tok/${encodeURIComponent(s.name)}`)).text()
            : s.inlineJson;
          const rawCfg = s.withConfig
            ? await (await fetch(`${baseUrl}/tokcfg/${encodeURIComponent(s.name)}`)).text()
            : undefined;
          const t0 = performance.now();
          const tk = mod.Tokenizer.fromJson(raw, rawCfg);
          const initMs = performance.now() - t0;
          for (let i = 0; i < s.texts.length; i++) {
            const text = s.texts[i];
            const ids = tk.encode(text);
            const decKeep = tk.decode(ids, false);
            const decSkip = tk.decode(ids, true);
            const r = s.refs[i];
            if (
              JSON.stringify(ids) !== JSON.stringify(r.ids) ||
              decKeep !== r.decKeep ||
              decSkip !== r.decSkip
            ) {
              throw new Error(
                `Browser tokenizer mismatch [${s.name}] text=${JSON.stringify(text)}: ` +
                  `ids got=${JSON.stringify(ids)} ref=${JSON.stringify(r.ids)} ` +
                  `keep got=${JSON.stringify(decKeep)} ref=${JSON.stringify(r.decKeep)} ` +
                  `skip got=${JSON.stringify(decSkip)} ref=${JSON.stringify(r.decSkip)}`,
              );
            }
          }
          results.push({ name: s.name, count: s.texts.length, initMs });
        }
        return results;
      },
      { baseUrl: url, specs: browserSpecs },
    );

    for (const r of summary) {
      browserCases += r.count;
      console.log(
        `[browser] ${r.name.padEnd(44)} ${r.count.toString().padStart(3)}/${r.count} exact (init=${r.initMs.toFixed(1)}ms)`,
      );
    }
  } finally {
    if (browser) await browser.close();
    server.close();
  }

  console.log(
    `\nALL TOKENIZER ADDED-TOKEN PARITY TESTS PASSED (${evalSuites.length} tokenizers: ${nativeCases} native cases + ${browserCases} browser cases = ${nativeCases + browserCases} exact matches vs HF tokenizers)!`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
