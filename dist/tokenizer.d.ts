/**
 * Lightweight, zero-dependency TypeScript tokenizer for HF `tokenizer.json` (BPE with
 * ByteLevel or Metaspace encoding + added/special tokens).
 *
 * Kept in TypeScript (~6 KB) rather than compiled into `melatonin_wasm.wasm` to avoid adding
 * ~1.5-2.5 MB of regex/Unicode tables to the WebGPU binary. Consumers may also bypass this
 * and pass raw token ID arrays from `@huggingface/transformers` or any custom tokenizer.
 */
export interface HfTokenizerJson {
    added_tokens?: Array<{
        id: number;
        content: string;
        special?: boolean;
    }>;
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
    normalizer?: {
        type?: string;
    };
}
export declare class Tokenizer {
    readonly vocab: Map<string, number>;
    readonly idToToken: Map<number, string>;
    readonly specialTokens: Map<string, number>;
    private readonly mergeRanks;
    private readonly mode;
    private readonly metaspaceChar;
    private readonly splitRegex;
    private readonly nfcNormalize;
    private readonly bpeCache;
    private constructor();
    static fromJson(json: string | HfTokenizerJson): Tokenizer;
    get vocabSize(): number;
    private bpe;
    /** Encode UTF-8 text into token IDs (splitting added special tokens verbatim). */
    encode(text: string): number[];
    /** Decode token IDs back to UTF-8 text. */
    decode(ids: ArrayLike<number>, skipSpecialTokens?: boolean): string;
    /**
     * Resolve a word or literal string to a single token ID (for drowse's steering grammar),
     * trying both the raw form and a leading-space form. Returns `null` if it splits into != 1 token.
     */
    resolveSingleToken(word: string): number | null;
}
