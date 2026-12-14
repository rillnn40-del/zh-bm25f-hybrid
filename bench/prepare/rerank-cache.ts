/**
 * Offline cross-encoder rerank score cache for `dev` and `val` splits:
 *
 *   npm run bench:rerank-cache -- --split dev,val
 *
 * Collects the Stage-1 union of Lexical Top-40 and Dense Top-40 per query,
 * formats each candidate with `formatRerankDocument`, calls `POST /rerank` in
 * chunks of `<= 40` documents, and saves `(queryId, docId -> relevance_score)`
 * without storing any query or document text. Interruptions resume cleanly.
 *
 * Never touches `sealed` unless both `--i-am-releasing` and
 * `ZH_BENCH_SEALED_ALLOW_SCORING=1` are set.
 */

import { readFile, rm } from "node:fs/promises";
import { join } from "node:path";

import {
  DEFAULT_CANDIDATE_POOL_PER_CHANNEL,
  RERANK_DOC_MAX_CHARS,
  RERANK_MAX_DOCUMENTS,
  buildHybridIndex,
  buildKwicSnippet,
  cosineSimilarity,
  formatRerankDocument,
  searchHybridIndex,
  truncateCodePoints,
} from "../../src/index.ts";
import {
  DEFAULT_EMBED_BASE_URL,
  DEFAULT_EMBED_MODEL,
  DEFAULT_RERANK_MODEL,
  appendJsonlLine,
  assertSplitMutableForCache,
  loadEmbeddingCache,
  readSplitInputs,
  rerankCacheDir,
  resolveApiKey,
  writeManifestAtomic,
  type RerankCacheManifest,
  type RerankScoreRow,
} from "../lib/cache.ts";
import { ensureDir, fileExists } from "../lib/io.ts";
import type { CorpusDoc, SplitName } from "../lib/types.ts";

interface CliArgs {
  readonly splits: readonly SplitName[];
  readonly baseUrl: string;
  readonly embedModel: string;
  readonly rerankModel: string;
  readonly apiKey: string;
  readonly poolPerChannel: number;
  readonly force: boolean;
}

function parseCli(argv: readonly string[]): CliArgs {
  let splits: SplitName[] = ["dev", "val"];
  let baseUrl =
    process.env["BENCH_RERANK_BASE_URL"]?.trim() ||
    process.env["BENCH_EMBED_BASE_URL"]?.trim() ||
    DEFAULT_EMBED_BASE_URL;
  let embedModel =
    process.env["BENCH_EMBED_MODEL"]?.trim() || DEFAULT_EMBED_MODEL;
  let rerankModel =
    process.env["BENCH_RERANK_MODEL"]?.trim() || DEFAULT_RERANK_MODEL;
  let explicitKey: string | undefined;
  let poolPerChannel = DEFAULT_CANDIDATE_POOL_PER_CHANNEL;
  const force = argv.includes("--force");

  const nextVal = (i: number, flag: string): string => {
    const val = argv[i + 1];
    if (!val || val.startsWith("--")) {
      throw new Error(`${flag} requires a value`);
    }
    return val;
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] as string;
    switch (arg) {
      case "--split": {
        splits = nextVal(i, arg)
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean) as SplitName[];
        for (const s of splits) {
          if (s !== "dev" && s !== "val" && s !== "sealed") {
            throw new Error(`unknown split "${s}"`);
          }
          assertSplitMutableForCache(s, argv);
        }
        i += 1;
        break;
      }
      case "--base-url":
        baseUrl = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--embed-model":
        embedModel = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--model":
      case "--rerank-model":
        rerankModel = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--api-key":
        explicitKey = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--pool": {
        const parsed = Number.parseInt(nextVal(i, arg), 10);
        if (!Number.isFinite(parsed) || parsed < 10 || parsed > 100) {
          throw new Error("--pool must be in [10, 100]");
        }
        poolPerChannel = parsed;
        i += 1;
        break;
      }
      case "--force":
      case "--i-am-releasing":
        break;
      default:
        throw new Error(`unknown argument "${arg}"`);
    }
  }

  const apiKey = resolveApiKey(explicitKey);
  if (!apiKey) {
    throw new Error(
      "Missing API key: set BENCH_RERANK_API_KEY / SILICONFLOW_API_KEY / OPENAI_API_KEY or pass --api-key",
    );
  }

  return {
    splits,
    baseUrl: baseUrl.replace(/\/+$/u, ""),
    embedModel,
    rerankModel,
    apiKey,
    poolPerChannel,
    force,
  };
}

async function fetchRerankScoresChunk(args: {
  readonly baseUrl: string;
  readonly model: string;
  readonly apiKey: string;
  readonly query: string;
  readonly documents: readonly string[];
}): Promise<number[]> {
  const url = args.baseUrl.endsWith("/rerank")
    ? args.baseUrl
    : `${args.baseUrl}/rerank`;
  const maxAttempts = 5;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          Authorization: `Bearer ${args.apiKey}`,
        },
        body: JSON.stringify({
          model: args.model,
          query: args.query,
          documents: args.documents,
          top_n: args.documents.length,
          return_documents: false,
        }),
        signal: AbortSignal.timeout(45_000),
      });
      if (!response.ok) {
        const body = await response.text().catch(() => "");
        if (
          (response.status === 429 || response.status >= 500) &&
          attempt + 1 < maxAttempts
        ) {
          await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
          continue;
        }
        throw new Error(
          `HTTP ${response.status} from ${url}: ${body.slice(0, 240)}`,
        );
      }
      const payload = (await response.json()) as {
        results?: Array<{ index?: number; relevance_score?: number }>;
      };
      if (!Array.isArray(payload.results)) {
        throw new Error("missing results array in rerank response");
      }
      const scores = new Array<number>(args.documents.length).fill(0);
      for (const row of payload.results) {
        if (
          typeof row.index === "number" &&
          Number.isInteger(row.index) &&
          row.index >= 0 &&
          row.index < args.documents.length &&
          typeof row.relevance_score === "number" &&
          Number.isFinite(row.relevance_score)
        ) {
          scores[row.index] = row.relevance_score;
        }
      }
      return scores;
    } catch (error) {
      if (attempt + 1 >= maxAttempts) {
        throw error;
      }
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
    }
  }
  throw new Error("unreachable");
}

async function prepareSplitRerankCache(
  split: SplitName,
  opts: CliArgs,
): Promise<void> {
  const inputs = await readSplitInputs(split);
  const embCache = await loadEmbeddingCache(split, opts.embedModel);
  const dir = rerankCacheDir(split, opts.embedModel, opts.rerankModel);
  await ensureDir(dir);

  const scoresPath = join(dir, "scores.jsonl");
  const manifestPath = join(dir, "manifest.json");
  if (opts.force) {
    await rm(scoresPath, { force: true });
    await rm(manifestPath, { force: true });
  }

  const existing = new Set<string>();
  if (await fileExists(scoresPath)) {
    const raw = await readFile(scoresPath, "utf8");
    for (const line of raw.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const row = JSON.parse(trimmed) as RerankScoreRow;
      existing.add(row.queryId);
    }
  }

  if (existing.size === inputs.queries.length && (await fileExists(manifestPath))) {
    console.log(
      `[${split}] rerank cache already up-to-date (${opts.rerankModel}, queries=${existing.size})`,
    );
    return;
  }

  const docsById = new Map<string, CorpusDoc>(
    inputs.corpus.map((doc) => [doc.id, doc]),
  );
  const hybridIndex = buildHybridIndex(inputs.corpus);
  const docEntries = inputs.corpus
    .map((doc) => ({ id: doc.id, vec: embCache.docVectors.get(doc.id) }))
    .filter(
      (item): item is { readonly id: string; readonly vec: Float32Array } =>
        item.vec !== undefined,
    );

  const pending = inputs.queries.filter((q) => !existing.has(q.id));
  if (pending.length > 0) {
    console.log(
      `  [${split}:rerank] scoring union pools for ${pending.length} remaining / ${inputs.queries.length} queries...`,
    );
  }

  let completed = existing.size;
  for (const query of pending) {
    const lex = searchHybridIndex(hybridIndex, {
      queryText: query.text,
      queryEmbedding: null,
      limit: opts.poolPerChannel,
      candidatePoolSize: opts.poolPerChannel,
    });
    const kwicById = new Map<string, string>();
    const unionIds = new Set<string>();
    for (const hit of lex.hits) {
      unionIds.add(hit.id);
      if (hit.kwicSnippet) {
        kwicById.set(hit.id, hit.kwicSnippet);
      }
    }

    const qVec = embCache.queryVectorsById.get(query.id);
    if (qVec) {
      const denseScored = docEntries
        .map((entry) => ({
          id: entry.id,
          sim: cosineSimilarity(qVec, entry.vec),
        }))
        .sort((a, b) => b.sim - a.sim);
      for (const item of denseScored.slice(0, opts.poolPerChannel)) {
        unionIds.add(item.id);
      }
    }

    const candidatePairs: Array<{ readonly id: string; readonly text: string }> = [];
    for (const docId of unionIds) {
      const doc = docsById.get(docId);
      if (!doc) continue;
      const kwicSnippet =
        kwicById.get(docId) ??
        buildKwicSnippet(doc.content, lex.queryTermIdfs);
      const formatted = formatRerankDocument({
        title: doc.title?.trim() || doc.id,
        ...(doc.aliases ? { aliases: doc.aliases } : {}),
        ...(doc.summary ? { summary: doc.summary } : {}),
        kwicSnippet,
        fallbackContent: doc.content,
      });
      candidatePairs.push({
        id: docId,
        text: truncateCodePoints(formatted, RERANK_DOC_MAX_CHARS),
      });
    }

    const scores: Record<string, number> = {};
    for (
      let offset = 0;
      offset < candidatePairs.length;
      offset += RERANK_MAX_DOCUMENTS
    ) {
      const chunk = candidatePairs.slice(offset, offset + RERANK_MAX_DOCUMENTS);
      const chunkScores = await fetchRerankScoresChunk({
        baseUrl: opts.baseUrl,
        model: opts.rerankModel,
        apiKey: opts.apiKey,
        query: query.text,
        documents: chunk.map((c) => c.text),
      });
      for (let i = 0; i < chunk.length; i += 1) {
        scores[chunk[i]!.id] = chunkScores[i]!;
      }
    }

    await appendJsonlLine(scoresPath, {
      queryId: query.id,
      scores,
    } satisfies RerankScoreRow);
    completed += 1;
    if (completed % 25 === 0 || completed === inputs.queries.length) {
      console.log(`  [${split}:rerank] ${completed}/${inputs.queries.length}`);
    }
  }

  const manifest: RerankCacheManifest = {
    split,
    embedModel: opts.embedModel,
    rerankModel: opts.rerankModel,
    corpusSha256: inputs.corpusSha256,
    queriesSha256: inputs.queriesSha256,
    queryCount: inputs.queries.length,
    candidatePoolPerChannel: opts.poolPerChannel,
  };
  await writeManifestAtomic(dir, manifest);
  console.log(
    `[${split}] rerank cache ready (${opts.rerankModel}, queries=${inputs.queries.length}) at ${dir}`,
  );
}

async function main(): Promise<number> {
  const opts = parseCli(process.argv.slice(2));
  console.log(
    `Rerank cache target: embed=${opts.embedModel} rerank=${opts.rerankModel} endpoint=${opts.baseUrl}`,
  );
  for (const split of opts.splits) {
    await prepareSplitRerankCache(split, opts);
  }
  return 0;
}

main().then(
  (code) => process.exit(code),
  (error) => {
    console.error(error instanceof Error ? error.stack : String(error));
    process.exit(1);
  },
);
