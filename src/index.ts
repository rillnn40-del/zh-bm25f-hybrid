export {
  buildKwicSnippet,
  DEFAULT_KWIC_WINDOW_CHARS,
} from "./kwic.ts";
export {
  DEFAULT_RERANK_LOW_CONFIDENCE_CEILING,
  DEFAULT_RERANK_MIN_SCORE,
  DEFAULT_RERANK_RELATIVE_MIN_RATIO,
  DEFAULT_RERANK_TIMEOUT_MS,
  formatRerankDocument,
  RERANK_DOC_MAX_CHARS,
  RERANK_MAX_DOCUMENTS,
  rerankCandidates,
  rerankWithLocalOverlap,
} from "./reranker.ts";
export {
  buildHybridIndex,
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE,
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE,
  DEFAULT_CANDIDATE_POOL_PER_CHANNEL,
  DEFAULT_CONVEX_VECTOR_ALPHA,
  DEFAULT_FUSION_STRATEGY,
  DEFAULT_PASSIVE_VECTOR_ONLY_MIN_Z_SCORE,
  DEFAULT_RRF_K,
  type HybridIndex,
  scorePlainDocumentsBm25,
  searchDocuments,
  searchHybridIndex,
} from "./retriever.ts";
export {
  DEFAULT_INCLUDE_ZH_SUBGRAMS,
  MAX_MUST_INCLUDE_TERM_CHARS,
  MAX_MUST_INCLUDE_TERMS,
  normalizeMustIncludeTerms,
  tokenizeQuery,
} from "./tokenizer.ts";
export type {
  Bm25fQueryToken,
  BuildIndexOptions,
  FusionStrategy,
  HybridSearchHit,
  HybridSearchOptions,
  HybridSearchResult,
  LexicalMode,
  MustIncludeStatus,
  PlainBm25Document,
  PlainBm25Hit,
  QueryEmbedding,
  RerankCandidateInput,
  RerankDegradedReason,
  RerankEndpointConfig,
  RerankFusionMode,
  RerankOrderedItem,
  RerankResult,
  SearchDocument,
} from "./types.ts";
export {
  codePointLength,
  compareCodePoints,
  cosineSimilarity,
  normalizeText,
  truncateCodePoints,
} from "./utils.ts";
