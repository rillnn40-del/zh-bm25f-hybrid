/**
 * Harder validation slice from C-MTEB `DuRetrieval` (merged into `val`
 * alongside CMRC dev so validation covers both structured encyclopedia
 * entries and harder natural web queries without touching `sealed`).
 *
 * Sources (verified 2026-12-15, anonymous, no token):
 *   - huggingface.co/C-MTEB/DuRetrieval       revision a1a333e290fe30b10f3f56498e3a0d911a693ced
 *   - huggingface.co/C-MTEB/DuRetrieval-qrels revision 497b7bd1bbb25cb3757ff34d95a8be50a3de2279
 */

import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parquetReadObjects, asyncBufferFromFile } from "hyparquet";

import {
  RAW_ROOT,
  ensureDir,
  fileExists,
  sha256File,
  type SourceRef,
} from "../lib/io.ts";
import { sampleSpread, shuffled } from "../lib/random.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";

const CORPUS_URL =
  "https://huggingface.co/datasets/C-MTEB/DuRetrieval/resolve/a1a333e290fe30b10f3f56498e3a0d911a693ced/data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet";
const QUERIES_URL =
  "https://huggingface.co/datasets/C-MTEB/DuRetrieval/resolve/a1a333e290fe30b10f3f56498e3a0d911a693ced/data/queries-00000-of-00001-7c7edb40be6b560c.parquet";
const QRELS_URL =
  "https://huggingface.co/datasets/C-MTEB/DuRetrieval-qrels/resolve/497b7bd1bbb25cb3757ff34d95a8be50a3de2279/data/dev-00000-of-00001-d3c385852a7c0c9d.parquet";

const CORPUS_REVISION = "a1a333e290fe30b10f3f56498e3a0d911a693ced";
const QRELS_REVISION = "497b7bd1bbb25cb3757ff34d95a8be50a3de2279";
const CORPUS_SHA256 =
  "d4b4eb51b63549ef0851a15fc63c2a61b703dce95e3727b535a08f7ba1d14424";
const QUERIES_SHA256 =
  "62ac55e764bffd4ffceb0aa51e7a536a0e5932f23c8606566906db6a9efb4b94";
const QRELS_SHA256 =
  "c87e7c16f535a98b29ee0ebf6977639c793e3bd149c04634a1810273cfd3c3e5";

const SEED_DU = 20_241;
const POSITIVE_QUERIES = 200;
const NEGATIVE_QUERIES = 40;
const TARGET_DOCS = 3_200;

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

function cleanWebText(text: string): string {
  return text
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<img>/gi, "")
    .replace(/<\/?[a-zA-Z][^>]*>/g, "")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export interface DuRetrievalSlice {
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
  readonly sources: readonly SourceRef[];
}

export async function prepareDuRetrievalSlice(): Promise<DuRetrievalSlice> {
  const corpusFile = await downloadCached(CORPUS_URL, "du_corpus.parquet");
  const queriesFile = await downloadCached(QUERIES_URL, "du_queries.parquet");
  const qrelsFile = await downloadCached(QRELS_URL, "du_qrels.parquet");

  for (const [path, expected] of [
    [corpusFile, CORPUS_SHA256],
    [queriesFile, QUERIES_SHA256],
    [qrelsFile, QRELS_SHA256],
  ] as const) {
    const actual = await sha256File(path);
    if (actual !== expected) {
      throw new Error(`DuRetrieval: ${path} sha256 ${actual} != pinned ${expected}`);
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
  const picked = sampleSpread(usableQueries, POSITIVE_QUERIES + NEGATIVE_QUERIES, SEED_DU);
  const shuffledOrder = shuffled(picked, SEED_DU ^ 0x2545_f491);
  const positiveQids = shuffledOrder
    .slice(0, POSITIVE_QUERIES)
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const negativeQids = shuffledOrder.slice(POSITIVE_QUERIES);

  const positiveDocs = new Set<string>();
  for (const qid of positiveQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      positiveDocs.add(pid);
    }
  }
  const forbidden = new Set<string>();
  for (const qid of negativeQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      forbidden.add(pid);
    }
  }

  const corpusRows = (await parquetReadObjects({
    file: await asyncBufferFromFile(corpusFile),
  })) as readonly ParquetRow[];
  const corpusIds = new Set<string>();
  for (const row of corpusRows) {
    corpusIds.add(String(row["id"]));
  }

  const distractorTarget = Math.max(0, TARGET_DOCS - positiveDocs.size);
  const distractorPool = [...corpusIds].filter(
    (id) => !positiveDocs.has(id) && !forbidden.has(id),
  );
  const distractors = sampleSpread(distractorPool, distractorTarget, SEED_DU ^ 0x68e3_1da4);

  const needed = new Set<string>([...positiveDocs, ...distractors]);
  const textById = new Map<string, string>();
  for (const row of corpusRows) {
    const id = String(row["id"]);
    if (needed.has(id)) {
      textById.set(id, String(row["text"]));
    }
  }

  const orderedIds = [...needed].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const docs: CorpusDoc[] = [];
  const keptDocIds = new Set<string>();
  for (const id of orderedIds) {
    const content = cleanWebText(textById.get(id) ?? "");
    if (content.length === 0) {
      continue;
    }
    keptDocIds.add(id);
    docs.push({ id: `du:${id}`, content });
  }

  const queries: QueryRecord[] = [];
  for (const qid of positiveQids) {
    const relevant = [...(relevantByQuery.get(qid) ?? [])]
      .filter((pid) => keptDocIds.has(pid))
      .map((pid) => `du:${pid}`)
      .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    if (relevant.length === 0) {
      continue;
    }
    queries.push({
      id: `du-${qid}`,
      text: `${textByQuery.get(qid) ?? ""}`.trim(),
      bucket: "web_qa",
      relevant,
    });
  }
  for (const qid of negativeQids) {
    queries.push({
      id: `du-${qid}-noanswer`,
      text: `${textByQuery.get(qid) ?? ""}`.trim(),
      bucket: "negative",
      relevant: [],
    });
  }

  return {
    docs,
    queries,
    sources: [
      {
        role: "corpus",
        datasetId: "C-MTEB/DuRetrieval",
        url: CORPUS_URL,
        revision: CORPUS_REVISION,
        sha256: CORPUS_SHA256,
        fields: ["id", "text"],
      },
      {
        role: "queries",
        datasetId: "C-MTEB/DuRetrieval",
        url: QUERIES_URL,
        revision: CORPUS_REVISION,
        sha256: QUERIES_SHA256,
        fields: ["id", "text"],
      },
      {
        role: "qrels",
        datasetId: "C-MTEB/DuRetrieval-qrels",
        url: QRELS_URL,
        revision: QRELS_REVISION,
        sha256: QRELS_SHA256,
        fields: ["qid", "pid", "score"],
      },
    ],
  };
}
