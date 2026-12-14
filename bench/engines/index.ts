/**
 * Engine adapters. Each wraps one retrieval library behind the shared
 * `EngineAdapter` contract so the runner never branches on engine identity.
 */

import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import { REPO_ROOT } from "../lib/io.ts";
import type { CorpusDoc, EngineAdapter } from "../lib/types.ts";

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

interface ZhModule {
  buildHybridIndex(
    docs: readonly CorpusDoc[],
    options?: { readonly includeZhSubgrams?: boolean },
  ): ZhIndex;
  searchHybridIndex(
    index: ZhIndex,
    options: {
      readonly queryText: string;
      readonly queryEmbedding?: null;
      readonly limit?: number;
    },
  ): { readonly hits: readonly { readonly id: string; readonly lexicalStrong: boolean }[] };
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
// Registry
// ---------------------------------------------------------------------------

export interface EngineSelection {
  readonly engines: readonly string[];
  readonly candidatePath?: string;
}

export const KNOWN_ENGINES = [
  "zhbm25f",
  "minisearch:default",
  "minisearch:segmenter",
  "orama",
  "jieba-bm25",
] as const;

export async function resolveEngines(
  selection: EngineSelection,
): Promise<EngineAdapter[]> {
  const adapters: EngineAdapter[] = [];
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
    if (name === "all") {
      continue;
    }
    throw new Error(
      `unknown engine "${name}" (known: ${KNOWN_ENGINES.join(", ")}, all, candidate)`,
    );
  }
  return adapters;
}

