/**
 * Shared data shapes for the benchmark harness.
 *
 * These types intentionally mirror the public `SearchDocument` shape of the
 * library under test so that the same JSONL corpus can be fed to every engine
 * adapter without translation layers.
 */

/** One retrievable unit. `content` is always present; the rest are optional. */
export interface CorpusDoc {
  readonly id: string;
  readonly title?: string;
  readonly aliases?: readonly string[];
  readonly summary?: string;
  readonly content: string;
}

/**
 * Query buckets.
 *
 * - `qa`             — CMRC 2018 (reading-comprehension questions).
 * - `web_qa`         — T2Retrieval / DuRetrieval (real web search queries).
 * - `alias`          — Wikidata-derived alias→entry queries (dev only, optional).
 * - `video_oov`      — VideoRetrieval (transliterated/fictional/title OOV entities).
 * - `ecom_bilingual` — EcomRetrieval (unspaced compound + mixed Chinese/ASCII/model tokens).
 * - `glossary_alias` — Empty-content bilingual glossary entries (title/aliases/summary only).
 * - `negative`       — the query's relevant documents were deleted from the corpus.
 */
export type QueryBucket =
  | "qa"
  | "web_qa"
  | "alias"
  | "video_oov"
  | "ecom_bilingual"
  | "glossary_alias"
  | "negative";

export interface QueryRecord {
  readonly id: string;
  readonly text: string;
  readonly bucket: QueryBucket;
  /** Document ids that count as relevant. Empty means "no answer exists". */
  readonly relevant: readonly string[];
}

export type SplitName = "dev" | "val" | "oov" | "sealed";

export interface DatasetStats {
  readonly docCount: number;
  readonly queryCount: number;
  readonly bucketCounts: Readonly<Record<string, number>>;
  readonly avgDocChars: number;
}

/** Uniform adapter contract every engine is wrapped into. */
export interface EngineAdapter {
  /** Stable display name, e.g. `zhbm25f` or `minisearch:segmenter`. */
  readonly name: string;
  /** Resolved implementation version, recorded in every result file. */
  readonly version: string;
  /** Extra facts worth recording (tokenizer notes, fallbacks taken, ...). */
  readonly notes?: readonly string[];
  /** Build whatever index the engine needs. Not timed per-query. */
  build(corpus: readonly CorpusDoc[]): Promise<void>;
  /** Return up to `k` document ids, best first. Empty means "abstained". */
  search(
    query: string,
    k: number,
    queryId?: string,
  ): readonly string[] | Promise<readonly string[]>;
}

/** Per-query outcome. Only numeric fields survive into val/sealed result files. */
export interface QueryOutcome {
  readonly queryId: string;
  readonly bucket: QueryBucket;
  readonly rr10: number;
  readonly recall5: number;
  readonly recall10: number;
  readonly ndcg10: number;
  readonly returned: number;
}
