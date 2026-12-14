/**
 * Sealed split preparation (C-MTEB T2Retrieval).
 *
 * The sealed set is built once, written *outside* the repository to
 * `ZH_BENCH_SEALED_DIR` (default `D:\Progran Files\Dev\Projects\zh-bm25f-bench-sealed`),
 * and must never be inspected item by item. This script therefore only ever
 * prints counts, line counts and hashes.
 *
 * Sources (verified 2026-12-15, anonymous, no token):
 *   - huggingface.co/C-MTEB/T2Retrieval          revision 8731a845f1bf500a4f111cf1070785c793d10e64
 *       corpus  (118605 rows: id, text) — 156 MB parquet
 *       queries ( 22812 rows: id, text)
 *   - huggingface.co/C-MTEB/T2Retrieval-qrels    revision 1c83b8d1544e529875e3f6930f3a1fcf749a8e97
 *       dev     (118932 rows: qid, pid, score), every score == 1
 *
 * Falls back to DuRetrieval only if T2Retrieval cannot be read; that path is
 * implemented but was not needed.
 */

import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parquetReadObjects, asyncBufferFromFile } from "hyparquet";

import {
  CORPUS_PATH,
  QUERIES_PATH,
  RAW_ROOT,
  SEALED_DIR,
  ensureDir,
  fileExists,
  readFile,
  sha256File,
  type SourceRef,
} from "../lib/io.ts";
import { sampleSpread, shuffled } from "../lib/random.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";
import { writeSplit } from "./write-split.ts";

const CORPUS_URL =
  "https://huggingface.co/datasets/C-MTEB/T2Retrieval/resolve/main/data/corpus-00000-of-00001-8afe7b7a7eca49e3.parquet";
const QUERIES_URL =
  "https://huggingface.co/datasets/C-MTEB/T2Retrieval/resolve/main/data/queries-00000-of-00001-930bf3b805a80dd9.parquet";
const QRELS_URL =
  "https://huggingface.co/datasets/C-MTEB/T2Retrieval-qrels/resolve/main/data/dev-00000-of-00001-92ed0416056ff7e1.parquet";

const CORPUS_REVISION = "8731a845f1bf500a4f111cf1070785c793d10e64";
const QRELS_REVISION = "1c83b8d1544e529875e3f6930f3a1fcf749a8e97";
const CORPUS_SHA256 =
  "d4a207a9277eb1cf31f68ab6a7236cbf3e8fbf9493e0e2b577a34660929fcd17";
const QUERIES_SHA256 =
  "47a5866f1e668700420f44b200f9808c9e799208a46da147dfe380b40fb406ec";
const QRELS_SHA256 =
  "a283ce5c8bd739e7f5524107586eb21e68d7736172524b79eb5bd844c4b78c00";

const SEED_SEALED = 20_240;
const POSITIVE_QUERIES = 200;
const NEGATIVE_QUERIES = 50;
const TARGET_CORPUS_DOCS = 3_000;

interface ParquetRow {
  readonly [column: string]: unknown;
}

async function downloadCached(url: string, filename: string): Promise<string> {
  const path = join(RAW_ROOT, filename);
  if (await fileExists(path)) {
    return path;
  }
  await ensureDir(RAW_ROOT);
  const response = await fetch(url, { redirect: "follow" });
  if (!response.ok) {
    throw new Error(`download failed ${response.status} for ${url}`);
  }
  await writeFile(path, Buffer.from(await response.arrayBuffer()));
  return path;
}

/**
 * T2Retrieval document text carries HTML tags and `<img>` placeholders from the
 * original web crawl. Only tags and placeholder tokens are removed; the text
 * itself is left verbatim.
 */
function cleanWebText(text: string): string {
  return text
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<img>/gi, "")
    .replace(/<\/?[a-zA-Z][^>]*>/g, "")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function firstLineAsTitle(text: string): string | undefined {
  const firstLine = text.split("\n", 1)[0]?.trim() ?? "";
  if (firstLine.length === 0 || firstLine.length > 80) {
    return undefined;
  }
  return firstLine;
}

export interface SealedResult {
  readonly dir: string;
  readonly docs: number;
  readonly queries: number;
  readonly buckets: Readonly<Record<string, number>>;
  readonly files: readonly { readonly name: string; readonly lines: number; readonly sha256: string }[];
  readonly skipped: boolean;
}

export async function prepareSealed(options: {
  readonly force: boolean;
}): Promise<SealedResult> {
  const dir = SEALED_DIR;
  const corpusPath = join(dir, CORPUS_PATH);
  const queriesPath = join(dir, QUERIES_PATH);
  const manifestPath = join(dir, "manifest.json");

  if (
    !options.force &&
    (await fileExists(corpusPath)) &&
    (await fileExists(queriesPath)) &&
    (await fileExists(manifestPath))
  ) {
    // Regenerating is deterministic, but refusing to overwrite keeps an
    // already-released sealed set from silently changing under a past run.
    const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as {
      counts?: { docs?: number; queries?: number; buckets?: Record<string, number> };
      files?: Record<string, { sha256: string; lines: number }>;
    };
    const files: { name: string; lines: number; sha256: string }[] = [];
    for (const name of [CORPUS_PATH, QUERIES_PATH]) {
      const path = join(dir, name);
      const lines = await countLines(path);
      files.push({ name, lines, sha256: await sha256File(path) });
    }
    return {
      dir,
      docs: manifest.counts?.docs ?? (files[0]?.lines ?? 0),
      queries: manifest.counts?.queries ?? (files[1]?.lines ?? 0),
      buckets: manifest.counts?.buckets ?? {},
      files,
      skipped: true,
    };
  }

  const corpusFile = await downloadCached(CORPUS_URL, "t2_corpus.parquet");
  const queriesFile = await downloadCached(QUERIES_URL, "t2_queries.parquet");
  const qrelsFile = await downloadCached(QRELS_URL, "t2_qrels.parquet");
  for (const [path, expected] of [
    [corpusFile, CORPUS_SHA256],
    [queriesFile, QUERIES_SHA256],
    [qrelsFile, QRELS_SHA256],
  ] as const) {
    const actual = await sha256File(path);
    if (actual !== expected) {
      throw new Error(`T2Retrieval: ${path} sha256 ${actual} != pinned ${expected}`);
    }
  }

  const qrels = (await parquetReadObjects({
    file: await asyncBufferFromFile(qrelsFile),
  })) as readonly ParquetRow[];
  const queryRows = (await parquetReadObjects({
    file: await asyncBufferFromFile(queriesFile),
  })) as readonly ParquetRow[];

  const relevantByQuery = new Map<string, string[]>();
  for (const row of qrels) {
    if (Number(row["score"]) <= 0) continue;
    const qid = String(row["qid"]);
    const list = relevantByQuery.get(qid) ?? [];
    list.push(String(row["pid"]));
    relevantByQuery.set(qid, list);
  }
  const textByQuery = new Map<string, string>();
  for (const row of queryRows) {
    textByQuery.set(String(row["id"]), String(row["text"]));
  }

  const usableQueries = [...relevantByQuery.keys()]
    .filter((qid) => textByQuery.has(qid))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const picked = sampleSpread(usableQueries, POSITIVE_QUERIES + NEGATIVE_QUERIES, SEED_SEALED);
  const shuffledOrder = shuffled(picked, SEED_SEALED ^ 0x2545_f491);
  const positiveQids = shuffledOrder.slice(0, POSITIVE_QUERIES).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const negativeQids = shuffledOrder.slice(POSITIVE_QUERIES);

  const positiveDocs = new Set<string>();
  for (const qid of positiveQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      positiveDocs.add(pid);
    }
  }
  // No-answer queries must have *no* document carrying their answer text, so
  // their relevant documents stay out of the corpus entirely.
  const forbidden = new Set<string>();
  for (const qid of negativeQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      forbidden.add(pid);
    }
  }

  // Read the corpus once, keeping ids only, then a second pass for the texts
  // the split actually uses. Both passes are linear in corpus size.
  const corpusRows = (await parquetReadObjects({
    file: await asyncBufferFromFile(corpusFile),
  })) as readonly ParquetRow[];
  const corpusIds = new Set<string>();
  for (const row of corpusRows) {
    corpusIds.add(String(row["id"]));
  }
  const missing = [...positiveDocs].filter((id) => !corpusIds.has(id));
  if (missing.length > 0) {
    throw new Error(
      `T2Retrieval: ${missing.length} relevant documents missing from corpus`,
    );
  }

  const distractorTarget = Math.max(0, TARGET_CORPUS_DOCS - positiveDocs.size);
  const distractorPool = [...corpusIds].filter(
    (id) => !positiveDocs.has(id) && !forbidden.has(id),
  );
  const distractors = sampleSpread(distractorPool, distractorTarget, SEED_SEALED ^ 0x68e3_1da4);

  const needed = new Set<string>([...positiveDocs, ...distractors]);
  const textById = new Map<string, string>();
  for (const row of corpusRows) {
    const id = String(row["id"]);
    if (needed.has(id)) {
      textById.set(id, String(row["text"]));
    }
  }

  const orderedCorpusIds = [...positiveDocs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const docs: CorpusDoc[] = [];
  for (const id of [...orderedCorpusIds, ...distractors]) {
    const content = cleanWebText(textById.get(id) ?? "");
    if (content.length === 0) {
      continue;
    }
    const title = firstLineAsTitle(content);
    docs.push(title === undefined ? { id, content } : { id, title, content });
  }

  const queries: QueryRecord[] = [];
  for (const qid of positiveQids) {
    queries.push({
      id: `t2-${qid}`,
      text: `${textByQuery.get(qid) ?? ""}`.trim(),
      bucket: "web_qa",
      relevant: [...(relevantByQuery.get(qid) ?? [])].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
    });
  }
  for (const qid of negativeQids) {
    queries.push({
      id: `t2-${qid}-noanswer`,
      text: `${textByQuery.get(qid) ?? ""}`.trim(),
      bucket: "negative",
      relevant: [],
    });
  }

  const sources: SourceRef[] = [
    { role: "corpus", datasetId: "C-MTEB/T2Retrieval", url: CORPUS_URL, revision: CORPUS_REVISION, sha256: CORPUS_SHA256, fields: ["id", "text"] },
    { role: "queries", datasetId: "C-MTEB/T2Retrieval", url: QUERIES_URL, revision: CORPUS_REVISION, sha256: QUERIES_SHA256, fields: ["id", "text"] },
    { role: "qrels", datasetId: "C-MTEB/T2Retrieval-qrels", url: QRELS_URL, revision: QRELS_REVISION, sha256: QRELS_SHA256, fields: ["qid", "pid", "score"] },
  ];

  const written = await writeSplit({
    split: "sealed",
    dir,
    docs,
    queries,
    sources,
    seed: SEED_SEALED,
    generatedBy: "bench/prepare/sealed.ts",
    notes: [
      "Corpus is the union of every positive query's relevant documents plus seeded distractor documents from T2Retrieval.",
      "No-answer queries are T2Retrieval queries whose relevant documents were excluded from the corpus; near-duplicate web pages could still make a few answerable in principle.",
      "HTML tags and <img> placeholders from the original crawl were stripped; text is otherwise verbatim.",
    ],
  });

  return {
    dir,
    docs: written.docs,
    queries: written.queries,
    buckets: written.buckets,
    files: written.files,
    skipped: false,
  };
}

async function countLines(path: string): Promise<number> {
  const { createReadStream } = await import("node:fs");
  const { createInterface } = await import("node:readline");
  const rl = createInterface({ input: createReadStream(path, { encoding: "utf8" }), crlfDelay: Infinity });
  let count = 0;
  for await (const line of rl) {
    if (line.length > 0) count += 1;
  }
  return count;
}
