/**
 * Lightweight, zero-dependency TypeScript tokenizer for HF `tokenizer.json` (BPE with
 * ByteLevel or Metaspace encoding + HF-compatible `AddedVocabulary` extraction).
 *
 * Kept in TypeScript (~10 KB) rather than compiled into `melatonin_wasm.wasm` to avoid adding
 * ~1.5-2.5 MB of regex/Unicode tables to the WebGPU binary. Consumers may also bypass this
 * and pass raw token ID arrays from `@huggingface/transformers` or any custom tokenizer.
 */
const DEFAULT_BYTE_LEVEL_REGEX = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
/** Matches Rust `regex` Unicode `\w` (Alphabetic | Mark | Decimal_Number | Connector_Punctuation | Join_Control). */
const UNICODE_WORD_CHAR = /^[\p{Alphabetic}\p{Mark}\p{Decimal_Number}\p{Connector_Punctuation}\p{Join_Control}]$/u;
/** Matches Rust `regex` Unicode `\s` (`\p{White_Space}`). */
const UNICODE_SPACE_CHAR = /^\p{White_Space}$/u;
/** Convert Rust/Python inline `(?i:...)` ASCII contractions into JS RegExp syntax. */
function compilePreTokenizerRegex(pattern) {
    if (!pattern)
        return DEFAULT_BYTE_LEVEL_REGEX;
    const translated = pattern.replace(/\(\?i:([^)]+)\)/g, (_m, inner) => {
        const ci = inner.replace(/[a-zA-Z]/g, (ch) => `[${ch.toLowerCase()}${ch.toUpperCase()}]`);
        return `(?:${ci})`;
    });
    try {
        return new RegExp(translated, "gu");
    }
    catch {
        return DEFAULT_BYTE_LEVEL_REGEX;
    }
}
/** Build a string normalizer function from HF `tokenizer.json`'s `normalizer` field. */
function buildNormalizer(spec) {
    if (!spec || !spec.type)
        return null;
    switch (spec.type) {
        case "NFC":
            return (s) => s.normalize("NFC");
        case "NFD":
            return (s) => s.normalize("NFD");
        case "NFKC":
            return (s) => s.normalize("NFKC");
        case "NFKD":
            return (s) => s.normalize("NFKD");
        case "Lowercase":
            return (s) => s.toLowerCase();
        case "StripAccents":
            return (s) => s.normalize("NFD").replace(/\p{Mn}/gu, "");
        case "Replace": {
            const content = spec.content ?? "";
            if (spec.pattern?.String !== undefined) {
                const needle = spec.pattern.String;
                if (needle.length === 0)
                    return (s) => s;
                return (s) => s.split(needle).join(content);
            }
            if (spec.pattern?.Regex !== undefined) {
                const re = compilePreTokenizerRegex(spec.pattern.Regex);
                return (s) => s.replace(re, content);
            }
            return null;
        }
        case "Prepend": {
            const prefix = spec.prepend ?? "";
            if (prefix.length === 0)
                return (s) => s;
            return (s) => (s.length > 0 ? prefix + s : s);
        }
        case "Strip": {
            const stripLeft = spec.strip_left ?? true;
            const stripRight = spec.strip_right ?? true;
            return (s) => {
                let lo = 0;
                let hi = s.length;
                if (stripLeft) {
                    while (lo < hi && UNICODE_SPACE_CHAR.test(s[lo]))
                        lo++;
                }
                if (stripRight) {
                    while (hi > lo && UNICODE_SPACE_CHAR.test(s[hi - 1]))
                        hi--;
                }
                return s.slice(lo, hi);
            };
        }
        case "Sequence": {
            const fns = (spec.normalizers ?? [])
                .map((sub) => buildNormalizer(sub))
                .filter((fn) => fn !== null);
            if (fns.length === 0)
                return null;
            if (fns.length === 1)
                return fns[0];
            return (s) => {
                let cur = s;
                for (let i = 0; i < fns.length; i++)
                    cur = fns[i](cur);
                return cur;
            };
        }
        default:
            return null;
    }
}
function isHighSurrogate(code) {
    return code >= 0xd800 && code <= 0xdbff;
}
function isLowSurrogate(code) {
    return code >= 0xdc00 && code <= 0xdfff;
}
function endsWithUnicodeWord(s, end) {
    if (end <= 0)
        return false;
    let start = end - 1;
    if (start > 0 && isLowSurrogate(s.charCodeAt(start)) && isHighSurrogate(s.charCodeAt(start - 1))) {
        start--;
    }
    return UNICODE_WORD_CHAR.test(s.slice(start, end));
}
function startsWithUnicodeWord(s, start) {
    if (start >= s.length)
        return false;
    let end = start + 1;
    if (end < s.length && isHighSurrogate(s.charCodeAt(start)) && isLowSurrogate(s.charCodeAt(end))) {
        end++;
    }
    return UNICODE_WORD_CHAR.test(s.slice(start, end));
}
function leftmostSpaceAtEnd(s, end) {
    let pos = end;
    while (pos > 0) {
        let prev = pos - 1;
        if (prev > 0 && isLowSurrogate(s.charCodeAt(prev)) && isHighSurrogate(s.charCodeAt(prev - 1))) {
            prev--;
        }
        if (!UNICODE_SPACE_CHAR.test(s.slice(prev, pos)))
            break;
        pos = prev;
    }
    return pos;
}
function rightmostSpaceAtStart(s, start) {
    let pos = start;
    while (pos < s.length) {
        let next = pos + 1;
        if (next < s.length && isHighSurrogate(s.charCodeAt(pos)) && isLowSurrogate(s.charCodeAt(next))) {
            next++;
        }
        if (!UNICODE_SPACE_CHAR.test(s.slice(pos, next)))
            break;
        pos = next;
    }
    return pos;
}
/**
 * Aho-Corasick matcher implementing `daachorse::MatchKind::LeftmostLongest` semantics
 * (earliest start wins; longest pattern wins on ties; non-overlapping iteration).
 * Scales cleanly to thousands of added tokens (e.g. Gemma 3's 6,415 added tokens).
 */
class LeftmostLongestMatcher {
    children;
    fail;
    depth;
    dictLen;
    dictId;
    constructor(patterns) {
        const children = [null];
        const depth = [0];
        const termId = [-1];
        for (const [pat, id] of patterns) {
            if (pat.length === 0)
                continue;
            let node = 0;
            for (let i = 0; i < pat.length; i++) {
                const ch = pat.charCodeAt(i);
                let map = children[node];
                if (!map) {
                    map = new Map();
                    children[node] = map;
                }
                let next = map.get(ch);
                if (next === undefined) {
                    next = children.length;
                    map.set(ch, next);
                    children.push(null);
                    depth.push(depth[node] + 1);
                    termId.push(-1);
                }
                node = next;
            }
            termId[node] = id;
        }
        const n = children.length;
        const fail = new Int32Array(n);
        const dictLen = new Int32Array(n);
        const dictId = new Int32Array(n);
        dictId.fill(-1);
        // BFS to compute failure links and longest-ending-pattern (`dictLen` / `dictId`) per state.
        const queue = new Int32Array(n);
        let qHead = 0;
        let qTail = 0;
        const rootChildren = children[0];
        if (rootChildren) {
            for (const child of rootChildren.values()) {
                fail[child] = 0;
                if (termId[child] !== -1) {
                    dictLen[child] = depth[child];
                    dictId[child] = termId[child];
                }
                queue[qTail++] = child;
            }
        }
        while (qHead < qTail) {
            const u = queue[qHead++];
            const uMap = children[u];
            if (!uMap)
                continue;
            for (const [ch, v] of uMap.entries()) {
                let f = fail[u];
                while (f !== 0 && !children[f]?.has(ch)) {
                    f = fail[f];
                }
                const fNext = children[f]?.get(ch);
                const fv = fNext !== undefined ? fNext : 0;
                fail[v] = fv;
                if (termId[v] !== -1) {
                    dictLen[v] = depth[v];
                    dictId[v] = termId[v];
                }
                else {
                    dictLen[v] = dictLen[fv];
                    dictId[v] = dictId[fv];
                }
                queue[qTail++] = v;
            }
        }
        this.children = children;
        this.fail = fail;
        this.depth = Int32Array.from(depth);
        this.dictLen = dictLen;
        this.dictId = dictId;
    }
    /**
     * Yield all non-overlapping matches in `text` following `LeftmostLongest` semantics
     * (matching `daachorse::DoubleArrayAhoCorasick::leftmost_find_iter`).
     */
    findAll(text) {
        const out = [];
        const n = text.length;
        let cursor = 0;
        while (cursor < n) {
            let state = 0;
            let bestStart = -1;
            let bestEnd = -1;
            let bestId = -1;
            for (let i = cursor; i < n; i++) {
                const ch = text.charCodeAt(i);
                let pruned = false;
                while (state !== 0 && !this.children[state]?.has(ch)) {
                    state = this.fail[state];
                    if (bestStart !== -1 && i - this.depth[state] > bestStart) {
                        pruned = true;
                        break;
                    }
                }
                if (pruned)
                    break;
                const next = this.children[state]?.get(ch);
                state = next !== undefined ? next : 0;
                if (bestStart !== -1 && i + 1 - this.depth[state] > bestStart) {
                    break;
                }
                const mLen = this.dictLen[state];
                if (mLen > 0) {
                    const mStart = i + 1 - mLen;
                    if (bestStart === -1 ||
                        mStart < bestStart ||
                        (mStart === bestStart && i + 1 > bestEnd)) {
                        bestStart = mStart;
                        bestEnd = i + 1;
                        bestId = this.dictId[state];
                    }
                }
            }
            if (bestStart === -1)
                break;
            out.push({ start: bestStart, end: bestEnd, id: bestId });
            cursor = bestEnd;
        }
        return out;
    }
}
/** Standard GPT-2 / Qwen / Pythia / OLMo byte-to-unicode table. */
function buildByteEncoder() {
    const bs = [];
    for (let b = 33; b <= 126; b++)
        bs.push(b);
    for (let b = 161; b <= 172; b++)
        bs.push(b);
    for (let b = 174; b <= 255; b++)
        bs.push(b);
    const cs = [...bs];
    let n = 0;
    for (let b = 0; b < 256; b++) {
        if (!bs.includes(b)) {
            bs.push(b);
            cs.push(256 + n);
            n++;
        }
    }
    const enc = new Map();
    const dec = new Map();
    for (let i = 0; i < bs.length; i++) {
        const ch = String.fromCodePoint(cs[i]);
        enc.set(bs[i], ch);
        dec.set(ch, bs[i]);
    }
    return { enc, dec };
}
const { enc: BYTE_ENC, dec: BYTE_DEC } = buildByteEncoder();
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder("utf-8", { fatal: false });
export class Tokenizer {
    vocab;
    idToToken;
    specialTokens;
    addedTokens;
    addedById;
    normalizedCache;
    normalizerFn;
    splitMatcher;
    splitNormalizedMatcher;
    mergeRanks;
    mode;
    metaspaceChar;
    splitRegex;
    bpeCache = new Map();
    constructor(json, tokenizerConfig) {
        this.vocab = new Map();
        this.idToToken = new Map();
        this.specialTokens = new Map();
        this.addedTokens = new Map();
        this.addedById = new Map();
        this.normalizedCache = new Map();
        for (const [tok, id] of Object.entries(json.model.vocab)) {
            this.vocab.set(tok, id);
            this.idToToken.set(id, tok);
        }
        this.normalizerFn = buildNormalizer(json.normalizer);
        const nonNormPatterns = [];
        const normPatterns = [];
        const mergedAdded = [...(json.added_tokens ?? [])];
        if (tokenizerConfig?.added_tokens_decoder) {
            const seenIds = new Set(mergedAdded.map((t) => t.id));
            const extra = Object.entries(tokenizerConfig.added_tokens_decoder)
                .map(([k, v]) => ({ id: v.id ?? Number(k), ...v }))
                .filter((t) => Number.isInteger(t.id) && !seenIds.has(t.id))
                .sort((a, b) => a.id - b.id);
            for (const t of extra) {
                mergedAdded.push(t);
            }
        }
        if (mergedAdded.length > 0) {
            for (const raw of mergedAdded) {
                if (!raw.content)
                    continue;
                const special = raw.special ?? false;
                const entry = {
                    id: raw.id,
                    content: raw.content,
                    singleWord: raw.single_word ?? false,
                    lstrip: raw.lstrip ?? false,
                    rstrip: raw.rstrip ?? false,
                    normalized: raw.normalized ?? !special,
                    special,
                };
                this.vocab.set(entry.content, entry.id);
                this.addedTokens.set(entry.content, entry.id);
                this.addedById.set(entry.id, entry);
                if (entry.special) {
                    this.specialTokens.set(entry.content, entry.id);
                }
                if (entry.normalized && this.normalizerFn) {
                    const normed = this.normalizerFn(entry.content);
                    if (normed !== entry.content) {
                        this.normalizedCache.set(entry.id, normed);
                    }
                    // simple_id_to_token returns the cached normalized form during decoding
                    this.idToToken.set(entry.id, normed);
                }
                else {
                    this.idToToken.set(entry.id, entry.content);
                }
            }
            for (const entry of this.addedById.values()) {
                if (entry.normalized) {
                    const pat = this.normalizedCache.get(entry.id) ?? entry.content;
                    if (pat.length > 0)
                        normPatterns.push([pat, entry.id]);
                }
                else {
                    nonNormPatterns.push([entry.content, entry.id]);
                }
            }
        }
        this.splitMatcher =
            nonNormPatterns.length > 0 ? new LeftmostLongestMatcher(nonNormPatterns) : null;
        this.splitNormalizedMatcher =
            normPatterns.length > 0 ? new LeftmostLongestMatcher(normPatterns) : null;
        this.mergeRanks = new Map();
        const merges = json.model.merges ?? [];
        for (let i = 0; i < merges.length; i++) {
            const m = merges[i];
            const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(" ", "\u0000");
            this.mergeRanks.set(key, i);
        }
        const usesMetaspace = json.decoder?.type === "Metaspace" ||
            json.pre_tokenizer?.type === "Metaspace" ||
            (json.decoder?.decoders?.some((d) => d.type === "Replace" || d.type === "Metaspace") ??
                false) ||
            this.vocab.has("\u2581the");
        this.mode = usesMetaspace ? "metaspace" : "byte_level";
        const decoderReplace = json.decoder?.decoders?.find((d) => d.type === "Replace")?.pattern?.String;
        this.metaspaceChar =
            json.decoder?.replacement ?? json.pre_tokenizer?.replacement ?? decoderReplace ?? "\u2581";
        const splitPat = json.pre_tokenizer?.pattern?.Regex ??
            json.pre_tokenizer?.pretokenizers?.find((p) => p.type === "Split" && p.pattern?.Regex)
                ?.pattern?.Regex;
        this.splitRegex = compilePreTokenizerRegex(splitPat);
    }
    /**
     * Construct a `Tokenizer` from HF `tokenizer.json` and an optional `tokenizer_config.json`
     * (merging any extra `added_tokens_decoder` entries, matching `AutoTokenizer.from_pretrained`,
     * e.g. Qwen3.5 base checkpoints whose `<think>`/`</think>` tokens live in `tokenizer_config.json`).
     */
    static fromJson(json, tokenizerConfig) {
        const parsed = typeof json === "string" ? JSON.parse(json) : json;
        const parsedCfg = tokenizerConfig === undefined
            ? undefined
            : typeof tokenizerConfig === "string"
                ? JSON.parse(tokenizerConfig)
                : tokenizerConfig;
        return new Tokenizer(parsed, parsedCfg);
    }
    get vocabSize() {
        return this.vocab.size;
    }
    /**
     * Match `AddedVocabulary::find_matches` from HF `tokenizers`: runs `LeftmostLongest`
     * matching, applies `single_word` boundary checks (Unicode `\w`), and expands `lstrip` /
     * `rstrip` whitespace spans (Unicode `\s`) without re-consuming already-matched prefix spaces.
     */
    findAddedMatches(sentence, matcher) {
        if (sentence.length === 0)
            return [];
        if (!matcher)
            return [{ text: sentence, id: null }];
        const splits = [];
        let startOffset = 0;
        for (const mat of matcher.findAll(sentence)) {
            let start = mat.start;
            let stop = mat.end;
            const entry = this.addedById.get(mat.id);
            if (!entry)
                continue;
            if (entry.singleWord) {
                const startSpace = start === 0 || !endsWithUnicodeWord(sentence, start);
                const stopSpace = stop === sentence.length || !startsWithUnicodeWord(sentence, stop);
                if (!startSpace || !stopSpace) {
                    continue;
                }
            }
            if (entry.lstrip) {
                const newStart = leftmostSpaceAtEnd(sentence, start);
                start = Math.max(newStart, startOffset);
            }
            if (entry.rstrip) {
                stop = rightmostSpaceAtStart(sentence, stop);
            }
            if (startOffset < start) {
                splits.push({ text: sentence.slice(startOffset, start), id: null });
            }
            splits.push({ text: sentence.slice(start, stop), id: mat.id });
            startOffset = stop;
        }
        if (startOffset < sentence.length) {
            splits.push({ text: sentence.slice(startOffset), id: null });
        }
        return splits;
    }
    /**
     * Two-pass `AddedVocabulary::extract_and_normalize`:
     *   1. Extract `normalized: false` added tokens from the raw input string.
     *   2. Normalize each remaining unmatched slice, then extract `normalized: true` added tokens.
     */
    extractAndNormalize(text) {
        const pass1 = this.findAddedMatches(text, this.splitMatcher);
        const out = [];
        for (const piece of pass1) {
            if (piece.id !== null) {
                out.push(piece);
                continue;
            }
            const normText = this.normalizerFn ? this.normalizerFn(piece.text) : piece.text;
            if (normText.length === 0)
                continue;
            if (this.splitNormalizedMatcher) {
                for (const sub of this.findAddedMatches(normText, this.splitNormalizedMatcher)) {
                    out.push(sub);
                }
            }
            else {
                out.push({ text: normText, id: null });
            }
        }
        return out;
    }
    bpe(token) {
        const cached = this.bpeCache.get(token);
        if (cached)
            return cached;
        let word = Array.from(token);
        if (word.length <= 1)
            return word;
        while (word.length > 1) {
            let bestRank = Infinity;
            let bestIdx = -1;
            for (let i = 0; i < word.length - 1; i++) {
                const rank = this.mergeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
                if (rank !== undefined && rank < bestRank) {
                    bestRank = rank;
                    bestIdx = i;
                }
            }
            if (bestIdx < 0)
                break;
            const merged = word[bestIdx] + word[bestIdx + 1];
            const next = [];
            let i = 0;
            while (i < word.length) {
                if (i < word.length - 1 && word[i] === word[bestIdx] && word[i + 1] === word[bestIdx + 1]) {
                    next.push(merged);
                    i += 2;
                }
                else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            word = next;
        }
        if (this.bpeCache.size < 50_000) {
            this.bpeCache.set(token, word);
        }
        return word;
    }
    /**
     * Encode UTF-8 text into token IDs, matching HF `tokenizers`'s `AddedVocabulary` extraction
     * (all `added_tokens`, both special and non-special, honouring `single_word`, `lstrip`,
     * `rstrip`, `normalized`, and `LeftmostLongest` matching) followed by pre-tokenization and BPE.
     */
    encode(text) {
        if (!text)
            return [];
        const ids = [];
        const segments = this.extractAndNormalize(text);
        for (const seg of segments) {
            if (seg.id !== null) {
                ids.push(seg.id);
                continue;
            }
            if (seg.text.length === 0)
                continue;
            if (this.mode === "metaspace") {
                // If normalizer did not already map ASCII space to metaspace (e.g. Metaspace pre-tokenizer),
                // map remaining ASCII spaces here.
                const norm = seg.text.replace(/ /g, this.metaspaceChar);
                for (const piece of this.bpe(norm)) {
                    const id = this.vocab.get(piece);
                    if (id !== undefined) {
                        ids.push(id);
                    }
                    else {
                        // Byte fallback (<0xXX>)
                        for (const b of UTF8_ENC.encode(piece)) {
                            const hex = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;
                            const bid = this.vocab.get(hex);
                            if (bid !== undefined)
                                ids.push(bid);
                        }
                    }
                }
            }
            else {
                // GPT-2 / Qwen / Pythia byte-level pre-tokenization
                const chunks = seg.text.match(this.splitRegex) ?? [seg.text];
                for (const chunk of chunks) {
                    const bytes = UTF8_ENC.encode(chunk);
                    let encoded = "";
                    for (const b of bytes)
                        encoded += BYTE_ENC.get(b) ?? "";
                    for (const piece of this.bpe(encoded)) {
                        const id = this.vocab.get(piece);
                        if (id !== undefined)
                            ids.push(id);
                    }
                }
            }
        }
        return ids;
    }
    /** Decode token IDs back to UTF-8 text (`skipSpecialTokens` filters only `special: true` tokens). */
    decode(ids, skipSpecialTokens = false) {
        const pieces = [];
        for (let i = 0; i < ids.length; i++) {
            const tok = this.idToToken.get(ids[i]);
            if (tok === undefined)
                continue;
            if (skipSpecialTokens && this.specialTokens.has(tok))
                continue;
            pieces.push(tok);
        }
        const joined = pieces.join("");
        if (this.mode === "metaspace") {
            // Decode SentencePiece / Gemma byte-fallback tokens (<0xXX>) as raw UTF-8 bytes.
            const out = [];
            let pendingBytes = [];
            const flushBytes = () => {
                if (pendingBytes.length > 0) {
                    out.push(UTF8_DEC.decode(Uint8Array.from(pendingBytes)));
                    pendingBytes = [];
                }
            };
            for (const piece of pieces) {
                if (piece.length === 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
                    const byteVal = Number.parseInt(piece.slice(3, 5), 16);
                    if (!Number.isNaN(byteVal)) {
                        pendingBytes.push(byteVal);
                        continue;
                    }
                }
                flushBytes();
                out.push(piece.split(this.metaspaceChar).join(" "));
            }
            flushBytes();
            return out.join("");
        }
        const bytes = [];
        for (const ch of joined) {
            const b = BYTE_DEC.get(ch);
            if (b !== undefined) {
                bytes.push(b);
            }
            else {
                for (const ub of UTF8_ENC.encode(ch))
                    bytes.push(ub);
            }
        }
        return UTF8_DEC.decode(Uint8Array.from(bytes));
    }
    /**
     * Resolve a word or literal string to a single token ID (for drowse's steering grammar),
     * trying both the raw form and a leading-space form. Returns `null` if it splits into != 1 token.
     */
    resolveSingleToken(word) {
        const direct = this.encode(word);
        if (direct.length === 1)
            return direct[0];
        if (!word.startsWith(" ")) {
            const spaced = this.encode(` ${word}`);
            if (spaced.length === 1)
                return spaced[0];
        }
        return null;
    }
}
