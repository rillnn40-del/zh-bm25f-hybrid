export type FusionStrategy = "rrf" | "rsf" | "dbsf";
export type MustIncludeStatus = "none" | "matched" | "relaxed";
export type LexicalMode = "hybrid" | "rerank_only";

export interface SearchDocument<TMeta = unknown> {
  readonly id: string;
  readonly title?: string;
  readonly aliases?: readonly string[];
  readonly summary?: string;
  readonly content?: string;
  /** Optional dense embedding vector (`Float32Array` or numeric array). */
  readonly embedding?: Float32Array | readonly number[];
  /** Optional model identifier associated with `embedding`. */
  readonly embeddingModel?: string;
  readonly meta?: TMeta;
}

export interface QueryEmbedding {
  readonly vector: Float32Array | readonly number[];
  /** Optional model identifier; when provided, only matching document vectors are scored. */
  readonly model?: string;
}

export interface Bm25fQueryToken {
  readonly key: string;
  readonly weight: number;
  /** False for single Han chars carved out of a multi-char clause (refinement only). */
  readonly canTriggerStandalone: boolean;
  /**
   * False for alternate morphological seams (an orphan single Han char adjoining a
   * multi-char dictionary word), which credit matched core mass without double-counting
   * the adjoining dictionary word in the coverage denominator.
   */
  readonly countsInCoverageDenom?: boolean;
}

export interface BuildIndexOptions {
  /** Emit contiguous Han character bigrams for dictionary-free Chinese OOV recall (default `true`). */
  readonly includeZhSubgrams?: boolean;
  /** Ignore aliases beginning with `/` (common regex trigger syntax, default `true`). */
  readonly skipSlashPrefixedAliases?: boolean;
}

export interface HybridSearchOptions {
  readonly queryText: string;
  readonly queryEmbedding?: QueryEmbedding | null;
  /** Optional external zero-copy embedding map keyed by `doc.id` (takes precedence over `doc.embedding`). */
  readonly vectorMap?: ReadonlyMap<string, Float32Array>;
  /** Optional model tag paired with `vectorMap`. */
  readonly vectorMapModel?: string;
  readonly mustInclude?: readonly string[];
  readonly excludeIds?: ReadonlySet<string>;
  readonly limit?: number;
  readonly candidatePoolSize?: number;
  readonly strategy?: FusionStrategy;
  /** A fixed weight opts out of automatic RSF weighting and exact-name priority. */
  readonly convexVectorAlpha?: number;
  readonly rrfK?: number;
  /** Minimum cosine applied when lexical coverage is not strong (or unconditionally in `rerank_only`). */
  readonly minVectorOnlyCosine?: number;
  /**
   * Relative cosine tail gate (`cos >= max(minVectorOnlyCosine, median + z * 1.4826 * MAD)`)
   * active when `>= 15` vectors are scored. Pass `null` to disable relative gating.
   */
  readonly minVectorOnlyZScore?: number | null;
  readonly lexicalMode?: LexicalMode;
  readonly kwicWindowChars?: number;
}

export interface HybridSearchHit<TMeta = unknown> {
  readonly id: string;
  readonly document: SearchDocument<TMeta>;
  readonly score: number;
  readonly bm25Score: number;
  /** True when the document passed the lexical information-mass coverage gate on its own. */
  readonly lexicalStrong: boolean;
  readonly matchedWord: boolean;
  readonly matchedSubgram: boolean;
  readonly cosine: number | null;
  readonly kwicSnippet: string;
  readonly matchedMustInclude: boolean;
}

export interface HybridSearchResult<TMeta = unknown> {
  readonly hits: readonly HybridSearchHit<TMeta>[];
  readonly mustIncludeTerms: readonly string[];
  readonly mustIncludeStatus: MustIncludeStatus;
  readonly bm25HitCount: number;
  readonly vectorHitCount: number;
  readonly topCosine: number | null;
  readonly queryTermIdfs: ReadonlyMap<string, number>;
}

export interface PlainBm25Document {
  readonly id: string;
  readonly text: string;
}

export interface PlainBm25Hit {
  readonly id: string;
  readonly score: number;
  readonly lexicalStrong: boolean;
  readonly matchedPrimary: boolean;
}

export type RerankDegradedReason =
  | "unconfigured"
  | "too_few_candidates"
  | "aborted"
  | "timeout"
  | "upstream_error"
  | "invalid_response"
  | null;

export type RerankFusionMode = "raw" | "joint";

export interface RerankCandidateInput {
  readonly id: string;
  readonly text: string;
  /** Normalized Stage-1 RSF score in `[0, 1]`, used only when `fusion: "joint"` is enabled. */
  readonly stage1Score?: number;
}

export interface RerankOrderedItem {
  readonly id: string;
  readonly index: number;
  /** Original score reported by the reranker, before any first-stage rank bonus. */
  readonly score: number;
}

export interface RerankResult {
  readonly applied: boolean;
  readonly items: readonly RerankOrderedItem[];
  readonly degradedReason: RerankDegradedReason;
  /** True when probability-based filtering rejected the entire result. */
  readonly abstained: boolean;
  /** True when the leading retained result has low reranker confidence. */
  readonly lowConfidence: boolean;
  /** Count of scored candidates filtered out by the absolute floor or relative ratio gate. */
  readonly filteredOutCount: number;
}

export interface RerankEndpointConfig {
  /** Base URL (e.g. `https://api.example.com/v1`); `/rerank` is appended if not already present. */
  readonly baseUrl: string;
  readonly model: string;
  readonly apiKey?: string;
  readonly extraHeaders?: Readonly<Record<string, string>>;
}
