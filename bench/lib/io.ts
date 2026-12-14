/**
 * Filesystem + hashing helpers for prepared datasets.
 *
 * JSONL is written with a canonical key order and `\n` line endings so that
 * re-running the preparation with the same seed yields byte-identical files.
 */

import { createHash } from "node:crypto";
import { createReadStream, existsSync } from "node:fs";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { createInterface } from "node:readline";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import type { CorpusDoc, DatasetStats, QueryRecord } from "./types.ts";

export const BENCH_ROOT = resolve(
  dirname(fileURLToPath(import.meta.url)),
  "..",
);
export const REPO_ROOT = resolve(BENCH_ROOT, "..");
export const DATA_ROOT = join(BENCH_ROOT, "data");
export const RESULTS_ROOT = join(BENCH_ROOT, "results");

/** Sealed split lives outside the repo so it cannot leak into a checkout. */
export const SEALED_DIR = resolve(
  process.env["ZH_BENCH_SEALED_DIR"] ??
    "D:\\Progran Files\\Dev\\Projects\\zh-bm25f-bench-sealed",
);

export async function ensureDir(path: string): Promise<void> {
  await mkdir(path, { recursive: true });
}

export function splitDir(split: string): string {
  return split === "sealed" ? SEALED_DIR : join(DATA_ROOT, split);
}

export async function sha256File(path: string): Promise<string> {
  const hash = createHash("sha256");
  await new Promise<void>((resolveDone, reject) => {
    const stream = createReadStream(path);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolveDone());
  });
  return hash.digest("hex");
}

export function sha256Text(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

/** Canonical JSON: keys in the declared order, no whitespace. */
function canonical(value: Record<string, unknown>): string {
  return JSON.stringify(value);
}

function corpusLine(doc: CorpusDoc): string {
  const out: Record<string, unknown> = { id: doc.id };
  if (doc.title !== undefined) out["title"] = doc.title;
  if (doc.aliases !== undefined) out["aliases"] = doc.aliases;
  if (doc.summary !== undefined) out["summary"] = doc.summary;
  out["content"] = doc.content;
  return canonical(out);
}

function queryLine(query: QueryRecord): string {
  return canonical({
    id: query.id,
    text: query.text,
    bucket: query.bucket,
    relevant: query.relevant,
  });
}

export async function writeJsonl<T>(
  path: string,
  rows: readonly T[],
  render: (row: T) => string,
): Promise<number> {
  const body = rows.map(render).join("\n");
  await writeFile(path, rows.length === 0 ? "" : `${body}\n`, "utf8");
  return rows.length;
}

export async function writeCorpus(
  path: string,
  docs: readonly CorpusDoc[],
): Promise<number> {
  return writeJsonl(path, docs, corpusLine);
}

export async function writeQueries(
  path: string,
  queries: readonly QueryRecord[],
): Promise<number> {
  return writeJsonl(path, queries, queryLine);
}

async function readJsonl<T>(path: string): Promise<T[]> {
  const rows: T[] = [];
  const rl = createInterface({
    input: createReadStream(path, { encoding: "utf8" }),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    if (line.length > 0) {
      rows.push(JSON.parse(line) as T);
    }
  }
  return rows;
}

export async function readCorpus(path: string): Promise<CorpusDoc[]> {
  return readJsonl<CorpusDoc>(path);
}

export async function readQueries(path: string): Promise<QueryRecord[]> {
  return readJsonl<QueryRecord>(path);
}

export interface SplitManifest {
  readonly split: string;
  readonly seed: number;
  readonly generatedBy: string;
  readonly sources: readonly SourceRef[];
  readonly counts: {
    readonly docs: number;
    readonly queries: number;
    readonly buckets: Readonly<Record<string, number>>;
  };
  readonly stats: DatasetStats;
  readonly files: Readonly<Record<string, { sha256: string; lines: number }>>;
  readonly notes: readonly string[];
  readonly extras?: Readonly<Record<string, unknown>>;
}

export interface SourceRef {
  readonly role: string;
  readonly datasetId?: string;
  readonly url: string;
  readonly revision?: string;
  readonly sha256?: string;
  readonly fields?: readonly string[];
}

export async function writeManifest(
  dir: string,
  manifest: SplitManifest,
): Promise<void> {
  await writeFile(
    join(dir, "manifest.json"),
    `${JSON.stringify(manifest, null, 2)}\n`,
    "utf8",
  );
}

export function corpusStats(
  docs: readonly CorpusDoc[],
  queries: readonly QueryRecord[],
): DatasetStats {
  const bucketCounts: Record<string, number> = {};
  for (const query of queries) {
    bucketCounts[query.bucket] = (bucketCounts[query.bucket] ?? 0) + 1;
  }
  const totalChars = docs.reduce(
    (sum, doc) =>
      sum +
      (doc.title ?? "").length +
      (doc.aliases ?? []).join("").length +
      (doc.summary ?? "").length +
      doc.content.length,
    0,
  );
  return {
    docCount: docs.length,
    queryCount: queries.length,
    bucketCounts,
    avgDocChars: docs.length === 0 ? 0 : totalChars / docs.length,
  };
}

export function fileExists(path: string): boolean {
  return existsSync(path);
}

/** Raw download cache. Never committed; `.gitignore` covers `bench/data/`. */
export const RAW_ROOT = join(DATA_ROOT, "raw");
export const CORPUS_PATH = "corpus.jsonl";
export const QUERIES_PATH = "queries.jsonl";

export async function readTextFile(path: string): Promise<string> {
  return readFile(path, "utf8");
}

export { readFile };
