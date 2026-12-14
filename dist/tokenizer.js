/**
 * Lightweight, zero-dependency TypeScript tokenizer for HF `tokenizer.json` (BPE with
 * ByteLevel or Metaspace encoding + added/special tokens).
 *
 * Kept in TypeScript (~6 KB) rather than compiled into `melatonin_wasm.wasm` to avoid adding
 * ~1.5-2.5 MB of regex/Unicode tables to the WebGPU binary. Consumers may also bypass this
 * and pass raw token ID arrays from `@huggingface/transformers` or any custom tokenizer.
 */
const DEFAULT_BYTE_LEVEL_REGEX = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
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
    mergeRanks;
    mode;
    metaspaceChar;
    splitRegex;
    nfcNormalize;
    bpeCache = new Map();
    constructor(json) {
        this.vocab = new Map();
        this.idToToken = new Map();
        this.specialTokens = new Map();
        for (const [tok, id] of Object.entries(json.model.vocab)) {
            this.vocab.set(tok, id);
            this.idToToken.set(id, tok);
        }
        if (json.added_tokens) {
            for (const t of json.added_tokens) {
                this.vocab.set(t.content, t.id);
                this.idToToken.set(t.id, t.content);
                if (t.special) {
                    this.specialTokens.set(t.content, t.id);
                }
            }
        }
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
        this.metaspaceChar = json.decoder?.replacement ?? json.pre_tokenizer?.replacement ?? "\u2581";
        const splitPat = json.pre_tokenizer?.pattern?.Regex ??
            json.pre_tokenizer?.pretokenizers?.find((p) => p.type === "Split" && p.pattern?.Regex)
                ?.pattern?.Regex;
        this.splitRegex = compilePreTokenizerRegex(splitPat);
        this.nfcNormalize = json.normalizer?.type === "NFC";
    }
    static fromJson(json) {
        const parsed = typeof json === "string" ? JSON.parse(json) : json;
        return new Tokenizer(parsed);
    }
    get vocabSize() {
        return this.vocab.size;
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
    /** Encode UTF-8 text into token IDs (splitting added special tokens verbatim). */
    encode(text) {
        if (!text)
            return [];
        const ids = [];
        // Split on known special tokens first
        const specials = Array.from(this.specialTokens.keys()).filter((s) => text.includes(s));
        let segments = [{ text, special: false }];
        if (specials.length > 0) {
            specials.sort((a, b) => b.length - a.length);
            const escaped = specials.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
            const re = new RegExp(`(${escaped.join("|")})`, "g");
            segments = [];
            let last = 0;
            for (const m of text.matchAll(re)) {
                const idx = m.index ?? 0;
                if (idx > last)
                    segments.push({ text: text.slice(last, idx), special: false });
                segments.push({ text: m[0], special: true });
                last = idx + m[0].length;
            }
            if (last < text.length)
                segments.push({ text: text.slice(last), special: false });
        }
        for (const seg of segments) {
            if (seg.special) {
                const sid = this.specialTokens.get(seg.text);
                if (sid !== undefined)
                    ids.push(sid);
                continue;
            }
            const textSeg = this.nfcNormalize ? seg.text.normalize("NFC") : seg.text;
            if (this.mode === "metaspace") {
                const norm = textSeg.replace(/ /g, this.metaspaceChar);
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
                const chunks = textSeg.match(this.splitRegex) ?? [textSeg];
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
    /** Decode token IDs back to UTF-8 text. */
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
