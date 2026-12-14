/**
 * Writes one prepared split (corpus.jsonl, queries.jsonl, manifest.json) and
 * returns its stats. Every split goes through here so the manifest shape,
 * key order and hashing stay identical across sources.
 */

import { join } from "node:path";

import {
  CORPUS_PATH,
  QUERIES_PATH,
  corpusStats,
  ensureDir,
  sha256File,
  writeCorpus,
  writeManifest,
  writeQueries,
  type SourceRef,
} from "../lib/io.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";

export interface WriteSplitInput {
  readonly split: string;
  readonly dir: string;
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
  readonly sources: readonly SourceRef[];
  readonly seed: number;
  readonly generatedBy: string;
  readonly notes: readonly string[];
  readonly extras?: Readonly<Record<string, unknown>>;
}

export interface WriteSplitResult {
  readonly dir: string;
  readonly docs: number;
  readonly queries: number;
  readonly buckets: Readonly<Record<string, number>>;
  readonly avgDocChars: number;
  readonly files: readonly {
    readonly name: string;
    readonly lines: number;
    readonly sha256: string;
  }[];
}

export async function writeSplit(input: WriteSplitInput): Promise<WriteSplitResult> {
  await ensureDir(input.dir);
  const corpusPath = join(input.dir, CORPUS_PATH);
  const queriesPath = join(input.dir, QUERIES_PATH);
  const corpusLines = await writeCorpus(corpusPath, input.docs);
  const queryLines = await writeQueries(queriesPath, input.queries);

  const stats = corpusStats(input.docs, input.queries);
  const corpusSha = await sha256File(corpusPath);
  const queriesSha = await sha256File(queriesPath);

  await writeManifest(input.dir, {
    split: input.split,
    seed: input.seed,
    generatedBy: input.generatedBy,
    sources: input.sources,
    counts: {
      docs: stats.docCount,
      queries: stats.queryCount,
      buckets: stats.bucketCounts,
    },
    stats,
    files: {
      [CORPUS_PATH]: { sha256: corpusSha, lines: corpusLines },
      [QUERIES_PATH]: { sha256: queriesSha, lines: queryLines },
    },
    notes: input.notes,
    ...(input.extras === undefined ? {} : { extras: input.extras }),
  });

  return {
    dir: input.dir,
    docs: stats.docCount,
    queries: stats.queryCount,
    buckets: stats.bucketCounts,
    avgDocChars: stats.avgDocChars,
    files: [
      { name: CORPUS_PATH, lines: corpusLines, sha256: corpusSha },
      { name: QUERIES_PATH, lines: queryLines, sha256: queriesSha },
    ],
  };
}
