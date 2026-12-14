/**
 * Offline vector & reranker score cache helpers.
 *
 * All cached vectors and rerank scores live under `bench/data/` (gitignored).
 * Manifests and score caches store only opaque document/query IDs and file
 * SHA-256 hashes — never raw query or document text — so `val` and `sealed`
 * output discipline remains intact.
 */

import { open, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

import {
  CORPUS_PATH,
  DATA_ROOT,
  QUERIES_PATH,
  ensureDir,
  fileExists,
  readCorpus,
  readQueries,
  sha256File,
  splitDir,
} from "./io.ts";
import type { CorpusDoc, QueryRecord, SplitName } from "./types.ts";

export const DEFAULT_EMBED_BASE_URL = "https://api.siliconflow.cn/v1";
export const DEFAULT_EMBED_MODEL = "Qwen/Qwen3-Embedding-4B";
export const DEFAULT_RERANK_MODEL = "Qwen/Qwen3-Reranker-4B";

export const DEFAULT_QUERY_INSTRUCT =
  "Given a search query about characters, lore, locations, items, or plot rules, retrieve the most relevant encyclopedia entries.";

const QWEN3_EMBED_RE = /(?:^|\/)qwen3-(?:vl-)?embedding-/i;
const EXISTING_INSTRUCT_RE = /^\s*Instruct\s*:/i;

export const EMBEDDINGS_ROOT = join(DATA_ROOT, "embeddings");
export const RERANK_CACHE_ROOT = join(DATA_ROOT, "rerank");

export function modelSlug(model: string): string {
  return model.trim().replace(/[^a-zA-Z0-9._-]+/g, "__");
}

export function embeddingDir(split: SplitName, model: string): string {
  return join(EMBEDDINGS_ROOT, split, modelSlug(model));
}

export function rerankCacheDir(
  split: SplitName,
  embedModel: string,
  rerankModel: string,
): string {
  return join(
    RERANK_CACHE_ROOT,
    split,
    `${modelSlug(embedModel)}__${modelSlug(rerankModel)}`,
  );
}

export function resolveApiKey(explicit?: string): string {
  const key =
    explicit?.trim() ||
    process.env["BENCH_API_KEY"]?.trim() ||
    process.env["BENCH_EMBED_API_KEY"]?.trim() ||
    process.env["BENCH_RERANK_API_KEY"]?.trim() ||
    process.env["SILICONFLOW_API_KEY"]?.trim() ||
    process.env["OPENAI_API_KEY"]?.trim() ||
    "";
  return key;
}

export function formatDocumentForEmbedding(doc: CorpusDoc): string {
  const headerParts = [
    doc.title?.trim() ?? "",
    doc.aliases && doc.aliases.length > 0 ? doc.aliases.join(", ") : "",
    doc.summary?.trim() ?? "",
  ].filter((part) => part.length > 0);
  const body = doc.content.trim();
  if (headerParts.length === 0) {
    return body;
  }
  return `${headerParts.join(" | ")}\n${body}`;
}

export function formatQueryForEmbedding(
  queryText: string,
  model: string,
  instructOverride?: string,
): string {
  const trimmed = queryText.trim();
  if (EXISTING_INSTRUCT_RE.test(trimmed)) {
    return trimmed;
  }
  const custom = instructOverride?.trim();
  const instruction =
    custom && custom.length > 0
      ? custom
      : QWEN3_EMBED_RE.test(model.trim())
        ? DEFAULT_QUERY_INSTRUCT
        : "";
  if (instruction.length === 0) {
    return trimmed;
  }
  return `Instruct: ${instruction}\nQuery: ${trimmed}`;
}

export interface EmbeddingManifest {
  readonly split: SplitName;
  readonly model: string;
  readonly dim: number;
  readonly docCount: number;
  readonly queryCount: number;
  readonly corpusSha256: string;
  readonly queriesSha256: string;
  readonly queryInstruction: string | null;
  readonly docIds: readonly string[];
  readonly queryIds: readonly string[];
}

export interface LoadedEmbeddingCache {
  readonly model: string;
  readonly dim: number;
  readonly docVectors: ReadonlyMap<string, Float32Array>;
  readonly queryVectorsById: ReadonlyMap<string, Float32Array>;
}

export async function writeFloat32Vectors(
  path: string,
  vectors: readonly Float32Array[],
  dim: number,
): Promise<void> {
  const packed = new Float32Array(vectors.length * dim);
  for (let i = 0; i < vectors.length; i += 1) {
    const vec = vectors[i];
    if (!vec || vec.length !== dim) {
      throw new Error(
        `vector ${i} dimension ${vec?.length ?? 0} != expected ${dim}`,
      );
    }
    packed.set(vec, i * dim);
  }
  const tmp = `${path}.tmp`;
  await writeFile(
    tmp,
    Buffer.from(packed.buffer, packed.byteOffset, packed.byteLength),
  );
  await rename(tmp, path);
}

export async function readFloat32Vectors(
  path: string,
  expectedCount: number,
  dim: number,
): Promise<Float32Array[]> {
  const raw = await readFile(path);
  const expectedBytes = expectedCount * dim * 4;
  if (raw.byteLength !== expectedBytes) {
    throw new Error(
      `${path}: byteLength ${raw.byteLength} != expected ${expectedBytes}`,
    );
  }
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  const floats = new Float32Array(copy.buffer);
  const vectors: Float32Array[] = [];
  for (let i = 0; i < expectedCount; i += 1) {
    const start = i * dim;
    vectors.push(floats.subarray(start, start + dim));
  }
  return vectors;
}

export async function loadEmbeddingCache(
  split: SplitName,
  model: string,
): Promise<LoadedEmbeddingCache> {
  const dir = embeddingDir(split, model);
  const manifestPath = join(dir, "manifest.json");
  const corpusBinPath = join(dir, "corpus.f32");
  const queriesBinPath = join(dir, "queries.f32");

  if (
    !(await fileExists(manifestPath)) ||
    !(await fileExists(corpusBinPath)) ||
    !(await fileExists(queriesBinPath))
  ) {
    throw new Error(
      `embedding cache missing for split="${split}" model="${model}" at ${dir}; run npm run bench:embed`,
    );
  }

  const manifest = JSON.parse(
    await readFile(manifestPath, "utf8"),
  ) as EmbeddingManifest;

  const sDir = splitDir(split);
  const corpusSha = await sha256File(join(sDir, CORPUS_PATH));
  const queriesSha = await sha256File(join(sDir, QUERIES_PATH));
  if (manifest.corpusSha256 !== corpusSha) {
    throw new Error(
      `embedding cache stale for "${split}": corpus sha256 changed; rerun npm run bench:embed -- --force`,
    );
  }
  if (manifest.queriesSha256 !== queriesSha) {
    throw new Error(
      `embedding cache stale for "${split}": queries sha256 changed; rerun npm run bench:embed -- --force`,
    );
  }

  const docList = await readFloat32Vectors(
    corpusBinPath,
    manifest.docCount,
    manifest.dim,
  );
  const queryList = await readFloat32Vectors(
    queriesBinPath,
    manifest.queryCount,
    manifest.dim,
  );

  const docVectors = new Map<string, Float32Array>();
  for (let i = 0; i < manifest.docIds.length; i += 1) {
    docVectors.set(manifest.docIds[i] as string, docList[i] as Float32Array);
  }
  const queryVectorsById = new Map<string, Float32Array>();
  for (let i = 0; i < manifest.queryIds.length; i += 1) {
    queryVectorsById.set(
      manifest.queryIds[i] as string,
      queryList[i] as Float32Array,
    );
  }

  return {
    model: manifest.model,
    dim: manifest.dim,
    docVectors,
    queryVectorsById,
  };
}

export interface RerankCacheManifest {
  readonly split: SplitName;
  readonly embedModel: string;
  readonly rerankModel: string;
  readonly corpusSha256: string;
  readonly queriesSha256: string;
  readonly queryCount: number;
  readonly candidatePoolPerChannel: number;
}

export interface RerankScoreRow {
  readonly queryId: string;
  readonly scores: Readonly<Record<string, number>>;
}

export async function appendJsonlLine(
  path: string,
  record: unknown,
): Promise<void> {
  const handle = await open(path, "a");
  try {
    await handle.writeFile(`${JSON.stringify(record)}\n`, "utf8");
  } finally {
    await handle.close();
  }
}

export async function loadRerankCache(
  split: SplitName,
  embedModel: string,
  rerankModel: string,
): Promise<ReadonlyMap<string, Readonly<Record<string, number>>>> {
  const dir = rerankCacheDir(split, embedModel, rerankModel);
  const manifestPath = join(dir, "manifest.json");
  const scoresPath = join(dir, "scores.jsonl");

  if (!(await fileExists(manifestPath)) || !(await fileExists(scoresPath))) {
    throw new Error(
      `rerank cache missing for split="${split}" (${embedModel} + ${rerankModel}) at ${dir}; run npm run bench:rerank-cache`,
    );
  }
  const manifest = JSON.parse(
    await readFile(manifestPath, "utf8"),
  ) as RerankCacheManifest;
  const sDir = splitDir(split);
  const corpusSha = await sha256File(join(sDir, CORPUS_PATH));
  const queriesSha = await sha256File(join(sDir, QUERIES_PATH));
  if (
    manifest.corpusSha256 !== corpusSha ||
    manifest.queriesSha256 !== queriesSha
  ) {
    throw new Error(
      `rerank cache stale for "${split}": dataset sha256 changed; rerun npm run bench:rerank-cache -- --force`,
    );
  }

  const raw = await readFile(scoresPath, "utf8");
  const byQueryId = new Map<string, Readonly<Record<string, number>>>();
  for (const line of raw.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const row = JSON.parse(trimmed) as RerankScoreRow;
    byQueryId.set(row.queryId, row.scores);
  }
  return byQueryId;
}

export async function readSplitInputs(split: SplitName): Promise<{
  readonly corpus: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
  readonly corpusSha256: string;
  readonly queriesSha256: string;
}> {
  const dir = splitDir(split);
  const corpusPath = join(dir, CORPUS_PATH);
  const queriesPath = join(dir, QUERIES_PATH);
  if (!(await fileExists(corpusPath)) || !(await fileExists(queriesPath))) {
    throw new Error(
      `split "${split}" is not prepared at ${dir}; run npm run bench:prepare`,
    );
  }
  const [corpus, queries, corpusSha256, queriesSha256] = await Promise.all([
    readCorpus(corpusPath),
    readQueries(queriesPath),
    sha256File(corpusPath),
    sha256File(queriesPath),
  ]);
  return { corpus, queries, corpusSha256, queriesSha256 };
}

export function assertSplitMutableForCache(
  split: SplitName,
  argv: readonly string[],
): void {
  if (split !== "sealed") {
    return;
  }
  if (
    !argv.includes("--i-am-releasing") ||
    process.env["ZH_BENCH_SEALED_ALLOW_SCORING"] !== "1"
  ) {
    throw new Error(
      "refusing to touch sealed split without --i-am-releasing and ZH_BENCH_SEALED_ALLOW_SCORING=1",
    );
  }
}

export async function writeManifestAtomic(
  dir: string,
  manifest: unknown,
): Promise<void> {
  await ensureDir(dir);
  const target = join(dir, "manifest.json");
  const tmp = `${target}.tmp`;
  await writeFile(tmp, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  await rename(tmp, target);
}
