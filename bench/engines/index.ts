/**
 * Engine adapters. Each wraps one retrieval library behind the shared
 * `EngineAdapter` contract so the runner never branches on engine identity.
 */

import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import {
  DEFAULT_EMBED_MODEL,
  DEFAULT_RERANK_MODEL,
  loadEmbeddingCache,
  loadRerankCache,
} from "../lib/cache.ts";
import { REPO_ROOT } from "../lib/io.ts";
import type { CorpusDoc, EngineAdapter, SplitName } from "../lib/types.ts";

const require = createRequire(import.meta.url);

interface PackageIdentity {
  readonly name: string;
  readonly version: string;
}

/**
 * Looks the installed version up by walking from the package's resolved entry
 * point toward the filesystem root. Some packages (MiniSearch among them) do
 * not export `./package.json`, so resolving the manifest directly is not
 * portable.
 */
function packageIdentity(packageName: string): PackageIdentity {
  let dir: string;
  try {
    dir = dirname(require.resolve(packageName));
  } catch {
    return { name: packageName, version: "unknown" };
  }
  for (;;) {
    const candidate = join(dir, "package.json");
    if (existsSync(candidate)) {
      const parsed = JSON.parse(readFileSync(candidate, "utf8")) as {
        name?: string;
        version?: string;
      };
      if (parsed.name) {
        return { name: parsed.name, version: parsed.version ?? "unknown" };
      }
    }
    const parent = dirname(dir);
    if (parent === dir) {
      return { name: packageName, version: "unknown" };
    }
    dir = parent;
  }
}

/**
 * Dynamic `import()` on Windows rejects bare `D:\...` paths; a `file://` URL is
 * required for absolute sources (e.g. `--candidate` pointing at another
 * worktree), while bare package specifiers must stay untouched.
 */
function importSource(specifier: string): Promise<unknown> {
  const absolute = isAbsolute(specifier) || /^[a-zA-Z]:[\\/]/.test(specifier);
  return import(absolute ? pathToFileURL(resolve(specifier)).href : specifier);
}

async function readJson(path: string): Promise<unknown> {
  return JSON.parse(await readFile(path, "utf8"));
}

// ---------------------------------------------------------------------------
// zh-bm25f-hybrid (the library under test)
// ---------------------------------------------------------------------------

/** Minimal shape of the public surface the bench relies on. */
interface ZhIndex {
  readonly docCount: number;
}

interface ZhHit {
  readonly id: string;
  readonly score: number;
  readonly lexicalStrong: boolean;
  readonly kwicSnippet?: string;
}

interface ZhModule {
  buildHybridIndex(
    docs: readonly CorpusDoc[],
    options?: { readonly includeZhSubgrams?: boolean },
  ): ZhIndex;
  searchHybridIndex(
    index: ZhIndex,
    options: {
      readonly queryText: string;
      readonly queryEmbedding?: { readonly vector: Float32Array; readonly model?: string } | null;
      readonly vectorMap?: ReadonlyMap<string, Float32Array>;
      readonly vectorMapModel?: string;
      readonly strategy?: "rrf" | "rsf" | "dbsf";
      readonly convexVectorAlpha?: number;
      readonly minVectorOnlyCosine?: number;
      readonly minVectorOnlyZScore?: number | null;
      readonly candidatePoolSize?: number;
      readonly limit?: number;
    },
  ): { readonly hits: readonly ZhHit[] };
  cosineSimilarity(a: Float32Array, b: Float32Array): number;
  formatRerankDocument?(args: {
    readonly title: string;
    readonly aliases?: readonly string[];
    readonly summary?: string;
    readonly kwicSnippet?: string;
    readonly fallbackContent?: string;
  }): string;
  rerankCandidates?(args: {
    readonly query: string;
    readonly candidates: readonly {
      readonly id: string;
      readonly text: string;
      readonly stage1Score?: number;
    }[];
    readonly topN: number;
    readonly endpoint: { readonly baseUrl: string; readonly model: string } | null;
    readonly minRelevanceScore?: number;
    readonly relativeMinRatio?: number;
    readonly fusion?: "raw" | "joint";
    readonly stage1RankBonus?: boolean;
    readonly fetchImpl?: typeof fetch;
  }): Promise<{ readonly items: readonly { readonly id: string }[] }>;
}

/**
 * Wraps a `src/index.ts` module. `sourcePath` lets `--candidate` point at a
 * second checkout (another worktree) for A/B comparisons without adding
 * experiment switches to the library.
 */
export async function createZhBm25fAdapter(options: {
  readonly sourcePath: string;
  readonly label: string;
  readonly version: string;
  readonly notes?: readonly string[];
}): Promise<EngineAdapter> {
  const module = (await importSource(options.sourcePath)) as ZhModule;
  if (typeof module.buildHybridIndex !== "function") {
    throw new Error(
      `zhbm25f adapter: ${options.sourcePath} does not export buildHybridIndex()`,
    );
  }
  let index: ZhIndex | null = null;
  return {
    name: options.label,
    version: options.version,
    notes: options.notes ?? [],
    async build(corpus) {
      index = module.buildHybridIndex(corpus);
    },
    search(query, k) {
      if (!index) throw new Error("zhbm25f adapter: build() was not called");
      // Lexical channel only: no query embedding, default includeZhSubgrams.
      const result = module.searchHybridIndex(index, {
        queryText: query,
        queryEmbedding: null,
        limit: k,
      });
      return result.hits.map((hit) => hit.id);
    },
  };
}

export async function defaultZhBm25fVersion(): Promise<string> {
  const pkg = (await readJson(join(REPO_ROOT, "package.json"))) as {
    version?: string;
  };
  return pkg.version ?? "unknown";
}

// ---------------------------------------------------------------------------
// MiniSearch
// ---------------------------------------------------------------------------

interface MiniSearchHit {
  readonly id: string;
}

interface MiniSearchLike {
  addAll(docs: readonly Record<string, unknown>[]): void;
  search(query: string, options?: Record<string, unknown>): MiniSearchHit[];
}

type MiniSearchCtor = new (options: Record<string, unknown>) => MiniSearchLike;

/**
 * `variant: "default"` uses MiniSearch's built-in tokenizer; `"segmenter"`
 * injects `Intl.Segmenter("zh-CN", { granularity: "word" })`.
 */
export async function createMiniSearchAdapter(
  variant: "default" | "segmenter",
): Promise<EngineAdapter> {
  const mod = (await importSource("minisearch")) as {
    default: MiniSearchCtor;
  };
  const MiniSearch = mod.default;
  const identity = packageIdentity("minisearch");
  const segmenter =
    variant === "segmenter"
      ? new Intl.Segmenter("zh-CN", { granularity: "word" })
      : null;
  const options: Record<string, unknown> = {
    fields: ["title", "aliases", "summary", "content"],
    storeFields: ["id"],
    idField: "id",
  };
  if (segmenter) {
    options["tokenize"] = (text: string): string[] =>
      [...segmenter.segment(text)]
        .filter((piece) => piece.isWordLike)
        .map((piece) => piece.segment.toLowerCase());
  }
  let engine: MiniSearchLike | null = null;
  return {
    name: `minisearch:${variant}`,
    version: identity.version,
    notes:
      variant === "default"
        ? ["MiniSearch built-in tokenizer (no CJK word segmentation)"]
        : ['Intl.Segmenter("zh-CN", word) tokenizer'],
    async build(corpus) {
      engine = new MiniSearch(options);
      engine.addAll(
        corpus.map((doc) => ({
          id: doc.id,
          title: doc.title ?? "",
          aliases: (doc.aliases ?? []).join(" "),
          summary: doc.summary ?? "",
          content: doc.content,
        })),
      );
    },
    search(query, k) {
      if (!engine) throw new Error("minisearch adapter: build() was not called");
      return engine.search(query, { limit: k }).map((hit) => String(hit.id));
    },
  };
}

// ---------------------------------------------------------------------------
// Orama
// ---------------------------------------------------------------------------

interface OramaDb {
  readonly [key: string]: unknown;
}

interface OramaModule {
  create(options: Record<string, unknown>): OramaDb;
  insert(db: OramaDb, doc: Record<string, unknown>): unknown;
  search(
    db: OramaDb,
    options: Record<string, unknown>,
  ): { readonly hits: readonly { readonly id: string }[] } | Promise<{ readonly hits: readonly { readonly id: string }[] }>;
}

/**
 * Orama with the official Mandarin tokenizer when the package loads, else a
 * `Intl.Segmenter` fallback. The `notes` recorded in the result file say which
 * path was taken, so mixed results can be spotted.
 */
export async function createOramaAdapter(): Promise<EngineAdapter> {
  const orama = (await importSource("@orama/orama")) as unknown as OramaModule;
  const identity = packageIdentity("@orama/orama");
  const notes: string[] = [];
  let tokenizer: unknown = undefined;
  try {
    const mandarin = (await importSource("@orama/tokenizers/mandarin")) as unknown as {
      createTokenizer: (config?: Record<string, unknown>) => unknown;
    };
    tokenizer = mandarin.createTokenizer({ language: "mandarin" });
    notes.push("@orama/tokenizers mandarin tokenizer");
  } catch (error) {
    const segmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });
    tokenizer = {
      tokenize: (text: string): string[] =>
        [...segmenter.segment(text)]
          .filter((piece) => piece.isWordLike)
          .map((piece) => piece.segment),
      normalizeToken: (token: string): string => token.toLowerCase(),
    };
    notes.push(
      `Intl.Segmenter fallback (mandarin tokenizer unavailable: ${
        error instanceof Error ? error.message : String(error)
      })`,
    );
  }
  const schema = {
    title: "string",
    aliases: "string",
    summary: "string",
    content: "string",
  } as const;
  let db: OramaDb | null = null;
  return {
    name: "orama",
    version: identity.version,
    notes,
    async build(corpus) {
      db = orama.create({ schema, components: { tokenizer } });
      for (const doc of corpus) {
        orama.insert(db, {
          id: doc.id,
          title: doc.title ?? "",
          aliases: (doc.aliases ?? []).join(" "),
          summary: doc.summary ?? "",
          content: doc.content,
        });
      }
    },
    search(query, k) {
      if (!db) throw new Error("orama adapter: build() was not called");
      const result = orama.search(db, {
        term: query,
        limit: k,
        properties: ["title", "aliases", "summary", "content"],
        tolerance: 0,
      });
      if (result instanceof Promise) {
        throw new Error(
          "orama adapter: search returned a Promise; the runner is synchronous",
        );
      }
      return result.hits.map((hit) => String(hit.id));
    },
  };
}

// ---------------------------------------------------------------------------
// Jieba + hand-written Okapi BM25
// ---------------------------------------------------------------------------

const BM25_K1 = 1.2;
const BM25_B = 0.75;
const BM25_FIELDS = ["title", "aliases", "summary", "content"] as const;

interface JiebaLike {
  cut(text: string, hmm?: boolean): string[];
}

interface JiebaModule {
  Jieba: { withDict(dict: Uint8Array): JiebaLike };
}

interface Bm25Corpus {
  readonly docs: readonly { readonly id: string; readonly length: number; readonly tf: Map<string, number> }[];
  readonly df: Map<string, number>;
  readonly avgLength: number;
}

function tokenizeJieba(jieba: JiebaLike, text: string): string[] {
  return jieba
    .cut(text, true)
    .map((token) => token.trim().toLowerCase())
    .filter((token) => token.length > 0 && !/^[\s\p{P}\p{S}]+$/u.test(token));
}

function buildBm25(jieba: JiebaLike, corpus: readonly CorpusDoc[]): Bm25Corpus {
  const docs: { id: string; length: number; tf: Map<string, number> }[] = [];
  const df = new Map<string, number>();
  let totalLength = 0;
  for (const doc of corpus) {
    const tf = new Map<string, number>();
    let length = 0;
    for (const field of BM25_FIELDS) {
      const text =
        field === "aliases" ? (doc.aliases ?? []).join(" ") : (doc[field] ?? "");
      for (const token of tokenizeJieba(jieba, text)) {
        tf.set(token, (tf.get(token) ?? 0) + 1);
        length += 1;
      }
    }
    for (const token of tf.keys()) {
      df.set(token, (df.get(token) ?? 0) + 1);
    }
    totalLength += length;
    docs.push({ id: doc.id, length, tf });
  }
  return {
    docs,
    df,
    avgLength: docs.length === 0 ? 0 : totalLength / docs.length,
  };
}

/** Standard Okapi BM25, single concatenated field, `k1 = 1.2`, `b = 0.75`. */
function searchBm25(corpus: Bm25Corpus, jieba: JiebaLike, query: string, k: number): string[] {
  const terms = [...new Set(tokenizeJieba(jieba, query))];
  if (terms.length === 0) {
    return [];
  }
  const n = corpus.docs.length;
  const scored: { id: string; score: number }[] = [];
  for (const doc of corpus.docs) {
    let score = 0;
    for (const term of terms) {
      const tf = doc.tf.get(term);
      if (!tf) continue;
      const df = corpus.df.get(term) ?? 0;
      const idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));
      const norm = tf + BM25_K1 * (1 - BM25_B + (BM25_B * doc.length) / (corpus.avgLength || 1));
      score += idf * ((tf * (BM25_K1 + 1)) / norm);
    }
    if (score > 0) {
      scored.push({ id: doc.id, score });
    }
  }
  scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.id.localeCompare(b.id)));
  return scored.slice(0, k).map((hit) => hit.id);
}

export async function createJiebaBm25Adapter(): Promise<EngineAdapter> {
  const jiebaModule = (await importSource("@node-rs/jieba")) as unknown as JiebaModule;
  const dictModule = (await importSource("@node-rs/jieba/dict.js")) as unknown as {
    dict: Uint8Array;
  };
  const identity = packageIdentity("@node-rs/jieba");
  const jieba = jiebaModule.Jieba.withDict(dictModule.dict);
  let corpus: Bm25Corpus | null = null;
  return {
    name: "jieba-bm25",
    version: identity.version,
    notes: [`hand-written Okapi BM25 (k1=${BM25_K1}, b=${BM25_B}), fields concatenated`],
    async build(docs) {
      corpus = buildBm25(jieba, docs);
    },
    search(query, k) {
      if (!corpus) throw new Error("jieba-bm25 adapter: build() was not called");
      return searchBm25(corpus, jieba, query, k);
    },
  };
}

// ---------------------------------------------------------------------------
// Dense-only & Hybrid / Rerank offline-cached adapters
// ---------------------------------------------------------------------------

export interface HybridTuneOptions {
  readonly embedModel?: string;
  readonly rerankModel?: string;
  readonly strategy?: "rrf" | "rsf" | "dbsf";
  readonly convexVectorAlpha?: number;
  readonly minVectorOnlyCosine?: number;
  readonly minVectorOnlyZScore?: number | null;
  readonly candidatePoolSize?: number;
  readonly rerankMinScore?: number;
  readonly rerankRelativeRatio?: number;
  readonly stage1RankBonus?: boolean;
}

export async function createDenseAdapter(
  split: SplitName,
  embedModel: string,
): Promise<EngineAdapter> {
  const module = (await importSource(join(REPO_ROOT, "src", "index.ts"))) as ZhModule;
  const cache = await loadEmbeddingCache(split, embedModel);
  let docEntries: Array<{ readonly id: string; readonly vec: Float32Array }> = [];
  return {
    name: "dense",
    version: `${cache.model} (${cache.dim}d)`,
    notes: [`offline cached exact Float32Array cosine (${cache.docVectors.size} docs)`],
    async build(corpus) {
      docEntries = corpus
        .map((doc) => ({ id: doc.id, vec: cache.docVectors.get(doc.id) }))
        .filter(
          (item): item is { readonly id: string; readonly vec: Float32Array } =>
            item.vec !== undefined,
        );
    },
    search(_query, k, queryId) {
      if (!queryId) throw new Error("dense adapter requires queryId");
      const qVec = cache.queryVectorsById.get(queryId);
      if (!qVec) throw new Error(`dense adapter: missing cached query vector for ${queryId}`);
      const scored = docEntries.map((entry) => ({
        id: entry.id,
        sim: module.cosineSimilarity(qVec, entry.vec),
      }));
      scored.sort((a, b) => (b.sim !== a.sim ? b.sim - a.sim : a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
      return scored.slice(0, k).map((item) => item.id);
    },
  };
}

export async function createZhHybridAdapter(options: {
  readonly split: SplitName;
  readonly sourcePath: string;
  readonly label: string;
  readonly version: string;
  readonly withRerank: boolean;
  readonly tune?: HybridTuneOptions;
}): Promise<EngineAdapter> {
  const module = (await importSource(options.sourcePath)) as ZhModule;
  const tune = options.tune ?? {};
  const embedModel = tune.embedModel ?? DEFAULT_EMBED_MODEL;
  const rerankModel = tune.rerankModel ?? DEFAULT_RERANK_MODEL;
  const embCache = await loadEmbeddingCache(options.split, embedModel);
  const rerankCache = options.withRerank
    ? await loadRerankCache(options.split, embedModel, rerankModel)
    : null;

  let index: ZhIndex | null = null;
  let docsById = new Map<string, CorpusDoc>();
  const strategy = tune.strategy ?? "rsf";
  const stage1Limit = 40;
  const usePriors = strategy === "rsf" && tune.stage1RankBonus === undefined;
  const notes = [
    `embed=${embedModel} (${embCache.dim}d)`,
    `strategy=${strategy}`,
    ...(tune.convexVectorAlpha !== undefined ? [`alpha=${tune.convexVectorAlpha}`] : []),
    ...(tune.minVectorOnlyZScore !== undefined ? [`z=${String(tune.minVectorOnlyZScore)}`] : []),
    ...(tune.minVectorOnlyCosine !== undefined ? [`minCos=${tune.minVectorOnlyCosine}`] : []),
    ...(options.withRerank
      ? [
          `rerank=${rerankModel} (cached)`,
          ...(tune.rerankMinScore !== undefined ? [`minScore=${tune.rerankMinScore}`] : []),
          ...(tune.rerankRelativeRatio !== undefined ? [`relRatio=${tune.rerankRelativeRatio}`] : []),
          usePriors ? "stage1Score=rsf" : `stage1Bonus=${String(tune.stage1RankBonus ?? false)}`,
        ]
      : []),
  ];

  const runStage1 = (query: string, k: number, queryId?: string) => {
    if (!index) throw new Error(`${options.label}: build() was not called`);
    if (!queryId) throw new Error(`${options.label} requires queryId`);
    const qVec = embCache.queryVectorsById.get(queryId);
    if (!qVec) throw new Error(`${options.label}: missing query vector for ${queryId}`);
    return module.searchHybridIndex(index, {
      queryText: query,
      queryEmbedding: { model: embCache.model, vector: qVec },
      vectorMap: embCache.docVectors,
      vectorMapModel: embCache.model,
      ...(tune.strategy !== undefined ? { strategy: tune.strategy } : {}),
      ...(tune.convexVectorAlpha !== undefined
        ? { convexVectorAlpha: tune.convexVectorAlpha }
        : {}),
      ...(tune.minVectorOnlyCosine !== undefined
        ? { minVectorOnlyCosine: tune.minVectorOnlyCosine }
        : {}),
      ...(tune.minVectorOnlyZScore !== undefined
        ? { minVectorOnlyZScore: tune.minVectorOnlyZScore }
        : {}),
      ...(tune.candidatePoolSize !== undefined
        ? { candidatePoolSize: tune.candidatePoolSize }
        : {}),
      limit: k,
    });
  };

  return {
    name: options.label,
    version: options.version,
    notes,
    async build(corpus) {
      index = module.buildHybridIndex(corpus);
      docsById = new Map(corpus.map((doc) => [doc.id, doc]));
    },
    search(query, k, queryId) {
      if (!options.withRerank) {
        return runStage1(query, k, queryId).hits.map((hit) => hit.id);
      }
      if (!module.formatRerankDocument || !module.rerankCandidates) {
        throw new Error(`${options.label}: missing rerank exports in ${options.sourcePath}`);
      }
      const stage1 = runStage1(query, stage1Limit, queryId);
      if (stage1.hits.length === 0) {
        return [];
      }
      const cachedRow = queryId ? rerankCache?.get(queryId) : undefined;
      if (!cachedRow) {
        throw new Error(`${options.label}: missing cached rerank scores for ${queryId}`);
      }
      const candidates = stage1.hits.map((hit) => {
        const doc = docsById.get(hit.id);
        return {
          id: hit.id,
          ...(usePriors ? { stage1Score: hit.score } : {}),
          text: module.formatRerankDocument!({
            title: doc?.title?.trim() || hit.id,
            ...(doc?.aliases ? { aliases: doc.aliases } : {}),
            ...(doc?.summary ? { summary: doc.summary } : {}),
            ...(hit.kwicSnippet ? { kwicSnippet: hit.kwicSnippet } : {}),
            fallbackContent: doc?.content ?? "",
          }),
        };
      });
      // Validate outside the production fail-open fetch boundary. Never leak
      // validation query or document IDs in a cache error.
      const results = candidates.map((candidate, index) => {
        const score = cachedRow[candidate.id];
        if (score === undefined || !Number.isFinite(score)) {
          throw new Error(`${options.label}: missing cached rerank score; check candidate pool coverage`);
        }
        return { index, relevance_score: score };
      });
      const cachedFetch: typeof fetch = async () => {
        return new Response(JSON.stringify({ results }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      };
      return module
        .rerankCandidates({
          query,
          candidates,
          topN: k,
          endpoint: { baseUrl: "https://cached.local/v1", model: rerankModel },
          ...(usePriors ? { fusion: "joint" as const } : {}),
          ...(tune.rerankMinScore !== undefined
            ? { minRelevanceScore: tune.rerankMinScore }
            : {}),
          ...(tune.rerankRelativeRatio !== undefined
            ? { relativeMinRatio: tune.rerankRelativeRatio }
            : {}),
          ...(tune.stage1RankBonus !== undefined
            ? { stage1RankBonus: tune.stage1RankBonus }
            : {}),
          fetchImpl: cachedFetch,
        })
        .then((res) => res.items.map((item) => item.id));
    },
  };
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

export interface EngineSelection {
  readonly split: SplitName;
  readonly engines: readonly string[];
  readonly candidatePath?: string;
  readonly hybridTune?: HybridTuneOptions;
}

export const KNOWN_ENGINES = [
  "zhbm25f",
  "minisearch:default",
  "minisearch:segmenter",
  "orama",
  "jieba-bm25",
] as const;

export const HYBRID_ENGINES = [
  "zhbm25f",
  "dense",
  "zhbm25f:hybrid",
  "zhbm25f:hybrid+rerank",
] as const;

export async function resolveEngines(
  selection: EngineSelection,
): Promise<EngineAdapter[]> {
  const adapters: EngineAdapter[] = [];
  const embedModel = selection.hybridTune?.embedModel ?? DEFAULT_EMBED_MODEL;
  for (const name of selection.engines) {
    if (name === "zhbm25f") {
      adapters.push(
        await createZhBm25fAdapter({
          sourcePath: join(REPO_ROOT, "src", "index.ts"),
          label: "zhbm25f",
          version: await defaultZhBm25fVersion(),
          notes: ["lexical channel only (queryEmbedding: null), default includeZhSubgrams"],
        }),
      );
      continue;
    }
    if (name === "dense") {
      adapters.push(await createDenseAdapter(selection.split, embedModel));
      continue;
    }
    if (name === "zhbm25f:hybrid" || name === "zhbm25f:hybrid+rerank") {
      adapters.push(
        await createZhHybridAdapter({
          split: selection.split,
          sourcePath: join(REPO_ROOT, "src", "index.ts"),
          label: name,
          version: await defaultZhBm25fVersion(),
          withRerank: name === "zhbm25f:hybrid+rerank",
          ...(selection.hybridTune ? { tune: selection.hybridTune } : {}),
        }),
      );
      continue;
    }
    if (
      name.startsWith("zhbm25f:hybrid@") ||
      name.startsWith("zhbm25f:hybrid+rerank@")
    ) {
      const isRerank = name.startsWith("zhbm25f:hybrid+rerank@");
      const prefix = isRerank ? "zhbm25f:hybrid+rerank@" : "zhbm25f:hybrid@";
      const path = name.slice(prefix.length);
      if (!path) {
        throw new Error(`${prefix}<path> requires a path to another src/index.ts`);
      }
      adapters.push(
        await createZhHybridAdapter({
          split: selection.split,
          sourcePath: path,
          label: name,
          version: "external",
          withRerank: isRerank,
          ...(selection.hybridTune ? { tune: selection.hybridTune } : {}),
        }),
      );
      continue;
    }
    if (name.startsWith("zhbm25f@")) {
      const path = name.slice("zhbm25f@".length);
      if (!path) {
        throw new Error("zhbm25f@<path> requires a path to another src/index.ts");
      }
      adapters.push(
        await createZhBm25fAdapter({
          sourcePath: path,
          label: name,
          version: "external",
          notes: [`imported from ${path}`],
        }),
      );
      continue;
    }
    if (name === "candidate") {
      if (!selection.candidatePath) {
        throw new Error("--engines candidate requires --candidate <path>");
      }
      adapters.push(
        await createZhBm25fAdapter({
          sourcePath: selection.candidatePath,
          label: `zhbm25f@${selection.candidatePath}`,
          version: "external",
          notes: [`imported from ${selection.candidatePath}`],
        }),
      );
      continue;
    }
    if (name === "minisearch:default" || name === "minisearch:segmenter") {
      adapters.push(await createMiniSearchAdapter(name.split(":")[1] as "default" | "segmenter"));
      continue;
    }
    if (name === "orama") {
      adapters.push(await createOramaAdapter());
      continue;
    }
    if (name === "jieba-bm25") {
      adapters.push(await createJiebaBm25Adapter());
      continue;
    }
    if (name === "all" || name === "all-hybrid") {
      continue;
    }
    throw new Error(
      `unknown engine "${name}" (known: ${KNOWN_ENGINES.join(", ")}, ${HYBRID_ENGINES.filter((e) => e !== "zhbm25f").join(", ")}, all, all-hybrid, candidate)`,
    );
  }
  return adapters;
}

