/**
 * Lightweight, zero-dependency TypeScript tokenizer for HF `tokenizer.json` (BPE with
 * ByteLevel or Metaspace encoding + HF-compatible `AddedVocabulary` extraction).
 *
 * Kept in TypeScript (~10 KB) rather than compiled into `melatonin_wasm.wasm` to avoid adding
 * ~1.5-2.5 MB of regex/Unicode tables to the WebGPU binary. Consumers may also bypass this
 * and pass raw token ID arrays from `@huggingface/transformers` or any custom tokenizer.
 */
export interface HfAddedToken {
    id: number;
    content: string;
    single_word?: boolean;
    lstrip?: boolean;
    rstrip?: boolean;
    normalized?: boolean;
    special?: boolean;
}
export interface HfTokenizerConfigJson {
    added_tokens_decoder?: Record<string, Omit<HfAddedToken, "id"> & {
        id?: number;
    }>;
}
export interface HfNormalizerSpec {
    type?: string;
    normalizers?: HfNormalizerSpec[];
    pattern?: {
        String?: string;
        Regex?: string;
    };
    content?: string;
    prepend?: string;
    strip_left?: boolean;
    strip_right?: boolean;
}
export interface HfTokenizerJson {
    added_tokens?: HfAddedToken[];
    model: {
        type?: string;
        vocab: Record<string, number>;
        merges: Array<string | [string, string]>;
    };
    decoder?: {
        type?: string;
        decoders?: Array<{
            type?: string;
            replacement?: string;
            pattern?: {
                String?: string;
            };
        }>;
        replacement?: string;
    };
    pre_tokenizer?: {
        type?: string;
        pretokenizers?: Array<{
            type?: string;
            replacement?: string;
            pattern?: {
                Regex?: string;
                String?: string;
            };
        }>;
        replacement?: string;
        pattern?: {
            Regex?: string;
            String?: string;
        };
    };
    normalizer?: HfNormalizerSpec | null;
}
export declare class Tokenizer {
    readonly vocab: Map<string, number>;
    readonly idToToken: Map<number, string>;
    readonly specialTokens: Map<string, number>;
    readonly addedTokens: Map<string, number>;
    private readonly addedById;
    private readonly normalizedCache;
    private readonly normalizerFn;
    private readonly splitMatcher;
    private readonly splitNormalizedMatcher;
    private readonly mergeRanks;
    private readonly mode;
    private readonly metaspaceChar;
    private readonly splitRegex;
    private readonly bpeCache;
    private constructor();
    /**
     * Construct a `Tokenizer` from HF `tokenizer.json` and an optional `tokenizer_config.json`
     * (merging any extra `added_tokens_decoder` entries, matching `AutoTokenizer.from_pretrained`,
     * e.g. Qwen3.5 base checkpoints whose `<think>`/`</think>` tokens live in `tokenizer_config.json`).
     */
    static fromJson(json: string | HfTokenizerJson, tokenizerConfig?: string | HfTokenizerConfigJson): Tokenizer;
    get vocabSize(): number;
    /**
     * Match `AddedVocabulary::find_matches` from HF `tokenizers`: runs `LeftmostLongest`
     * matching, applies `single_word` boundary checks (Unicode `\w`), and expands `lstrip` /
     * `rstrip` whitespace spans (Unicode `\s`) without re-consuming already-matched prefix spaces.
     */
    private findAddedMatches;
    /**
     * Two-pass `AddedVocabulary::extract_and_normalize`:
     *   1. Extract `normalized: false` added tokens from the raw input string.
     *   2. Normalize each remaining unmatched slice, then extract `normalized: true` added tokens.
     */
    private extractAndNormalize;
    private bpe;
    /**
     * Encode UTF-8 text into token IDs, matching HF `tokenizers`'s `AddedVocabulary` extraction
     * (all `added_tokens`, both special and non-special, honouring `single_word`, `lstrip`,
     * `rstrip`, `normalized`, and `LeftmostLongest` matching) followed by pre-tokenization and BPE.
     */
    encode(text: string): number[];
    /** Decode token IDs back to UTF-8 text (`skipSpecialTokens` filters only `special: true` tokens). */
    decode(ids: ArrayLike<number>, skipSpecialTokens?: boolean): string;
    /**
     * Resolve a word or literal string to a single token ID (for drowse's steering grammar),
     * trying both the raw form and a leading-space form. Returns `null` if it splits into != 1 token.
     */
    resolveSingleToken(word: string): number | null;
}
