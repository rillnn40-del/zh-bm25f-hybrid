/**
 * Offline embedding precomputation for `dev` and `val` splits:
 *
 *   npm run bench:embed -- --split dev,val
 *
 * Calls an OpenAI-compatible `POST /embeddings` endpoint once per document and
 * query (prepending Qwen3 `Instruct: ...\nQuery: ...` for queries only), stores
 * packed Float32 binaries under `bench/data/embeddings/<split>/<model>/`, and
 * checkpoints completed items so interrupted runs resume cleanly.
 *
 * Never touches `sealed` unless both `--i-am-releasing` and
 * `ZH_BENCH_SEALED_ALLOW_SCORING=1` are set.
 */

import { readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";

import {
  DEFAULT_EMBED_BASE_URL,
  DEFAULT_EMBED_MODEL,
  DEFAULT_QUERY_INSTRUCT,
  assertSplitMutableForCache,
  embeddingDir,
  formatDocumentForEmbedding,
  formatQueryForEmbedding,
  readFloat32Vectors,
  readSplitInputs,
  resolveApiKey,
  writeFloat32Vectors,
  writeManifestAtomic,
  type EmbeddingManifest,
} from "../lib/cache.ts";
import { ensureDir, fileExists } from "../lib/io.ts";
import type { SplitName } from "../lib/types.ts";

interface CliArgs {
  readonly splits: readonly SplitName[];
  readonly baseUrl: string;
  readonly model: string;
  readonly apiKey: string;
  readonly batchSize: number;
  readonly instruct?: string;
  readonly force: boolean;
}

function parseCli(argv: readonly string[]): CliArgs {
  let splits: SplitName[] = ["dev", "val"];
  let baseUrl =
    process.env["BENCH_EMBED_BASE_URL"]?.trim() || DEFAULT_EMBED_BASE_URL;
  let model = process.env["BENCH_EMBED_MODEL"]?.trim() || DEFAULT_EMBED_MODEL;
  let explicitKey: string | undefined;
  let batchSize = 16;
  let instruct = process.env["BENCH_EMBED_QUERY_INSTRUCT"]?.trim();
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
      case "--model":
        model = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--api-key":
        explicitKey = nextVal(i, arg).trim();
        i += 1;
        break;
      case "--batch-size": {
        const parsed = Number.parseInt(nextVal(i, arg), 10);
        if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 64) {
          throw new Error("--batch-size must be in [1, 64]");
        }
        batchSize = parsed;
        i += 1;
        break;
      }
      case "--instruct":
        instruct = nextVal(i, arg).trim();
        i += 1;
        break;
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
      "Missing API key: set BENCH_EMBED_API_KEY / SILICONFLOW_API_KEY / OPENAI_API_KEY or pass --api-key",
    );
  }
  return {
    splits,
    baseUrl: baseUrl.replace(/\/+$/u, ""),
    model,
    apiKey,
    batchSize,
    ...(instruct ? { instruct } : {}),
    force,
  };
}

function normalizeUnit(values: readonly number[]): Float32Array {
  const vec = Float32Array.from(values);
  let norm = 0;
  for (let i = 0; i < vec.length; i += 1) {
    norm += vec[i]! * vec[i]!;
  }
  if (norm > 0) {
    const scale = 1 / Math.sqrt(norm);
    for (let i = 0; i < vec.length; i += 1) {
      vec[i] = vec[i]! * scale;
    }
  }
  return vec;
}

async function fetchEmbeddingsBatch(args: {
  readonly baseUrl: string;
  readonly model: string;
  readonly apiKey: string;
  readonly inputs: readonly string[];
}): Promise<Float32Array[]> {
  const url = args.baseUrl.endsWith("/embeddings")
    ? args.baseUrl
    : `${args.baseUrl}/embeddings`;
  const maxAttempts = 5;
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${args.apiKey}`,
        },
        body: JSON.stringify({
          model: args.model,
          input: args.inputs,
          encoding_format: "float",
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
        data?: Array<{ index?: number; embedding?: number[] }>;
      };
      if (!Array.isArray(payload.data) || payload.data.length !== args.inputs.length) {
        throw new Error(
          `unexpected embedding count ${payload.data?.length ?? 0} != ${args.inputs.length}`,
        );
      }
      const sorted = [...payload.data].sort(
        (a, b) => (a.index ?? 0) - (b.index ?? 0),
      );
      return sorted.map((row) => {
        if (!Array.isArray(row.embedding) || row.embedding.length === 0) {
          throw new Error("empty embedding row in response");
        }
        return normalizeUnit(row.embedding);
      });
    } catch (error) {
      if (attempt + 1 >= maxAttempts) {
        throw error;
      }
      await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
    }
  }
  throw new Error("unreachable");
}

interface CheckpointRecord {
  readonly id: string;
  readonly vec: readonly number[];
}

async function embedItemsWithCheckpoint(args: {
  readonly label: string;
  readonly items: readonly { readonly id: string; readonly text: string }[];
  readonly checkpointPath: string;
  readonly baseUrl: string;
  readonly model: string;
  readonly apiKey: string;
  readonly batchSize: number;
}): Promise<{ readonly vectors: Float32Array[]; readonly dim: number }> {
  const cached = new Map<string, Float32Array>();
  let dim = 0;
  if (await fileExists(args.checkpointPath)) {
    const raw = await readFile(args.checkpointPath, "utf8");
    for (const line of raw.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const row = JSON.parse(trimmed) as CheckpointRecord;
      const vec = Float32Array.from(row.vec);
      dim = vec.length;
      cached.set(row.id, vec);
    }
  }

  const pending = args.items.filter((item) => !cached.has(item.id));
  if (pending.length > 0) {
    console.log(
      `  [${args.label}] embedding ${pending.length} remaining / ${args.items.length} total...`,
    );
  }

  let done = cached.size;
  for (let offset = 0; offset < pending.length; offset += args.batchSize) {
    const batch = pending.slice(offset, offset + args.batchSize);
    const vecs = await fetchEmbeddingsBatch({
      baseUrl: args.baseUrl,
      model: args.model,
      apiKey: args.apiKey,
      inputs: batch.map((item) => item.text),
    });
    const lines: string[] = [];
    for (let i = 0; i < batch.length; i += 1) {
      const id = batch[i]!.id;
      const vec = vecs[i]!;
      dim = vec.length;
      cached.set(id, vec);
      lines.push(JSON.stringify({ id, vec: Array.from(vec) }));
    }
    await writeFile(args.checkpointPath, `${lines.join("\n")}\n`, {
      encoding: "utf8",
      flag: "a",
    });
    done += batch.length;
    if (done % 160 === 0 || done === args.items.length) {
      console.log(`  [${args.label}] ${done}/${args.items.length} (dim=${dim})`);
    }
  }

  const vectors = args.items.map((item) => {
    const vec = cached.get(item.id);
    if (!vec) {
      throw new Error(`missing embedded vector for ${item.id}`);
    }
    return vec;
  });
  return { vectors, dim };
}

async function prepareSplitEmbeddings(
  split: SplitName,
  opts: CliArgs,
): Promise<void> {
  const dir = embeddingDir(split, opts.model);
  await ensureDir(dir);

  const inputs = await readSplitInputs(split);
  const manifestPath = join(dir, "manifest.json");
  const corpusBin = join(dir, "corpus.f32");
  const queriesBin = join(dir, "queries.f32");

  if (
    !opts.force &&
    (await fileExists(manifestPath)) &&
    (await fileExists(corpusBin)) &&
    (await fileExists(queriesBin))
  ) {
    const existing = JSON.parse(
      await readFile(manifestPath, "utf8"),
    ) as EmbeddingManifest;
    if (
      existing.corpusSha256 === inputs.corpusSha256 &&
      existing.queriesSha256 === inputs.queriesSha256
    ) {
      await readFloat32Vectors(corpusBin, existing.docCount, existing.dim);
      await readFloat32Vectors(queriesBin, existing.queryCount, existing.dim);
      console.log(
        `[${split}] embedding cache already up-to-date (${existing.model}, dim=${existing.dim}, docs=${existing.docCount}, queries=${existing.queryCount})`,
      );
      return;
    }
  }

  const docCp = join(dir, ".corpus.checkpoint.jsonl");
  const queryCp = join(dir, ".queries.checkpoint.jsonl");
  if (opts.force) {
    await rm(docCp, { force: true });
    await rm(queryCp, { force: true });
  }

  const docRes = await embedItemsWithCheckpoint({
    label: `${split}:docs`,
    items: inputs.corpus.map((doc) => ({
      id: doc.id,
      text: formatDocumentForEmbedding(doc),
    })),
    checkpointPath: docCp,
    baseUrl: opts.baseUrl,
    model: opts.model,
    apiKey: opts.apiKey,
    batchSize: opts.batchSize,
  });

  const queryRes = await embedItemsWithCheckpoint({
    label: `${split}:queries`,
    items: inputs.queries.map((q) => ({
      id: q.id,
      text: formatQueryForEmbedding(q.text, opts.model, opts.instruct),
    })),
    checkpointPath: queryCp,
    baseUrl: opts.baseUrl,
    model: opts.model,
    apiKey: opts.apiKey,
    batchSize: opts.batchSize,
  });

  if (docRes.dim !== queryRes.dim) {
    throw new Error(`dim mismatch: docs=${docRes.dim} queries=${queryRes.dim}`);
  }

  await writeFloat32Vectors(corpusBin, docRes.vectors, docRes.dim);
  await writeFloat32Vectors(queriesBin, queryRes.vectors, queryRes.dim);

  const usedInstruct =
    opts.instruct ??
    (/(?:^|\/)qwen3-(?:vl-)?embedding-/i.test(opts.model)
      ? DEFAULT_QUERY_INSTRUCT
      : null);

  const manifest: EmbeddingManifest = {
    split,
    model: opts.model,
    dim: docRes.dim,
    docCount: inputs.corpus.length,
    queryCount: inputs.queries.length,
    corpusSha256: inputs.corpusSha256,
    queriesSha256: inputs.queriesSha256,
    queryInstruction: usedInstruct,
    docIds: inputs.corpus.map((d) => d.id),
    queryIds: inputs.queries.map((q) => q.id),
  };
  await writeManifestAtomic(dir, manifest);

  // Clean temporary text-free checkpoints once packed binaries succeed.
  await rm(docCp, { force: true });
  await rm(queryCp, { force: true });

  console.log(
    `[${split}] cached ${inputs.corpus.length} doc vectors + ${inputs.queries.length} query vectors (dim=${docRes.dim}) at ${dir}`,
  );
}

async function main(): Promise<number> {
  const opts = parseCli(process.argv.slice(2));
  console.log(`Embedding cache target: model=${opts.model} endpoint=${opts.baseUrl}`);
  for (const split of opts.splits) {
    await prepareSplitEmbeddings(split, opts);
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
