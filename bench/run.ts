/**
 * Evaluation runner: `npm run bench -- --split <dev|val|sealed> [options]`.
 *
 * Output discipline is enforced here, in code, per split:
 *
 * - `dev`     may print per-query failures with `--show-failures` (query text,
 *             expected ids and the engine's actual top-10).
 * - `val`     prints summaries only; `--show-failures` is a hard error and the
 *             result JSON keeps per-query *numbers* but no query text or ranks.
 * - `sealed`  requires `--i-am-releasing`, prints summaries only, appends an
 *             audit line to `<sealed dir>/runs.log`, and refuses to score unless
 *             `ZH_BENCH_SEALED_ALLOW_SCORING=1`; only `--verify-only` runs in
 *             this task.
 */

import { execFileSync } from "node:child_process";
import { appendFile, readFile, writeFile } from "node:fs/promises";
import { join, relative } from "node:path";

import {
  CORPUS_PATH,
  QUERIES_PATH,
  REPO_ROOT,
  RESULTS_ROOT,
  SEALED_DIR,
  ensureDir,
  fileExists,
  readCorpus,
  readQueries,
  sha256File,
  splitDir,
} from "./lib/io.ts";
import {
  falseRecallRate,
  ndcgAt,
  recallAt,
  reciprocalRankAt,
  summarize,
  type MetricSummary,
} from "./lib/metrics.ts";
import { pairedBootstrap, signTest } from "./lib/stats.ts";
import type {
  CorpusDoc,
  EngineAdapter,
  QueryOutcome,
  QueryRecord,
  SplitName,
} from "./lib/types.ts";
import { KNOWN_ENGINES, resolveEngines } from "./engines/index.ts";

const TOP_K = 10;
const WARMUP_ROUNDS = 3;
const LATENCY_ROUNDS = 5;
const COMPARE_SEED = 20_241_206;

interface CliOptions {
  readonly split: SplitName;
  readonly engines: readonly string[];
  readonly showFailures: boolean;
  readonly verifyOnly: boolean;
  readonly releasing: boolean;
  readonly compare: readonly [string, string] | null;
  readonly candidatePath?: string;
  readonly limit: number;
}

function usage(): string {
  return [
    "usage: npm run bench -- --split <dev|val|sealed> [options]",
    "",
    "  --split <name>        dev | val | sealed",
    "  --engines <list>      comma list, or 'all'",
    `                        (${KNOWN_ENGINES.join(", ")})`,
    "  --candidate <path>    another src/index.ts, run as 'candidate'",
    "  --compare <A> <B>     paired RR@10 comparison (10k bootstrap, fixed seed)",
    "  --show-failures       dev only: print per-query failures",
    "  --verify-only         sealed only: check files, counts and SHA-256",
    "  --i-am-releasing      required to score the sealed split",
    `  --limit <n>           top-k returned per query (default ${TOP_K})`,
  ].join("\n");
}

function parseArgs(
  argv: readonly string[],
): CliOptions | { readonly help: true } {
  if (argv.includes("--help") || argv.includes("-h")) {
    return { help: true };
  }
  let split: SplitName | undefined;
  let engines: string[] = [];
  let showFailures = false;
  let verifyOnly = false;
  let releasing = false;
  let compare: [string, string] | null = null;
  let candidatePath: string | undefined;
  let limit = TOP_K;

  const requireValue = (index: number, flag: string): string => {
    const value = argv[index + 1];
    if (value === undefined || value.startsWith("--")) {
      throw new Error(`${flag} requires a value`);
    }
    return value;
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] as string;
    switch (arg) {
      case "--split": {
        const value = requireValue(i, arg);
        if (value !== "dev" && value !== "val" && value !== "sealed") {
          throw new Error(`unknown split "${value}" (dev | val | sealed)`);
        }
        split = value;
        i += 1;
        break;
      }
      case "--engines": {
        engines = requireValue(i, arg)
          .split(",")
          .map((name) => name.trim())
          .filter((name) => name.length > 0);
        i += 1;
        break;
      }
      case "--candidate":
        candidatePath = requireValue(i, arg);
        i += 1;
        break;
      case "--compare": {
        const a = requireValue(i, arg);
        const b = requireValue(i + 1, arg);
        if (b.startsWith("--")) {
          throw new Error("--compare requires exactly two engine names");
        }
        compare = [a, b];
        i += 2;
        break;
      }
      case "--show-failures":
        showFailures = true;
        break;
      case "--verify-only":
        verifyOnly = true;
        break;
      case "--i-am-releasing":
        releasing = true;
        break;
      case "--limit": {
        const value = Number.parseInt(requireValue(i, arg), 10);
        if (!Number.isFinite(value) || value <= 0) {
          throw new Error("--limit must be a positive integer");
        }
        limit = value;
        i += 1;
        break;
      }
      default:
        throw new Error(`unknown argument "${arg}"\n\n${usage()}`);
    }
  }

  if (split === undefined) {
    throw new Error(`--split is required\n\n${usage()}`);
  }

  // Output discipline, enforced before any data is loaded.
  if (split === "val" && showFailures) {
    throw new Error(
      "--show-failures is refused for the val split: val is summary-only. " +
        "Inspect failures on dev instead.",
    );
  }
  if (split === "sealed") {
    if (showFailures) {
      throw new Error(
        "--show-failures is refused for the sealed split: sealed is summary-only.",
      );
    }
    if (!verifyOnly) {
      if (!releasing) {
        throw new Error(
          "scoring the sealed split requires --i-am-releasing; use " +
            "--split sealed --verify-only to validate files without scoring.",
        );
      }
      if (process.env["ZH_BENCH_SEALED_ALLOW_SCORING"] !== "1") {
        throw new Error(
          "sealed scoring is locked: set ZH_BENCH_SEALED_ALLOW_SCORING=1 only " +
            "for a release run.",
        );
      }
    }
  }

  if (split === "sealed" && verifyOnly) {
    // Verification reads files only; engine selection is meaningless here.
    return {
      split,
      engines: [],
      showFailures,
      verifyOnly,
      releasing,
      compare: null,
      ...(candidatePath === undefined ? {} : { candidatePath }),
      limit,
    };
  }

  if (compare !== null) {
    if (!compare[0] || !compare[1]) {
      throw new Error("--compare requires two engine names");
    }
    if (compare[0] === compare[1]) {
      throw new Error("--compare needs two different engines");
    }
    if (engines.length === 0) {
      engines = [compare[0], compare[1]];
    }
  }

  // Default to every engine; the headline runs use `--engines all` explicitly.
  const requested = engines.length === 0 ? ["all"] : engines;
  const expanded = requested.includes("all") ? [...KNOWN_ENGINES] : requested;
  return {
    split,
    engines: expanded,
    showFailures,
    verifyOnly,
    releasing,
    compare,
    ...(candidatePath === undefined ? {} : { candidatePath }),
    limit,
  };
}

// ---------------------------------------------------------------------------
// Result metadata
// ---------------------------------------------------------------------------

function gitCommit(): string {
  try {
    return execFileSync("git", ["rev-parse", "HEAD"], {
      cwd: REPO_ROOT,
      encoding: "utf8",
    }).trim();
  } catch {
    return "unknown";
  }
}

function formatRatio(value: number): string {
  return Number.isNaN(value) ? "n/a" : value.toFixed(4);
}

function formatPercent(value: number): string {
  return Number.isNaN(value) ? "n/a" : `${(value * 100).toFixed(1)}%`;
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

interface EngineRun {
  readonly engine: EngineAdapter;
  readonly outcomes: readonly QueryOutcome[];
  /** Only populated for `dev`; kept out of every other split's result file. */
  readonly rankings: ReadonlyMap<string, readonly string[]>;
  readonly indexMs: number;
  readonly latency: { readonly p50: number; readonly p95: number };
}

function scoreQuery(
  query: QueryRecord,
  ranking: readonly string[],
  limit: number,
): QueryOutcome {
  if (query.relevant.length === 0) {
    return {
      queryId: query.id,
      bucket: query.bucket,
      rr10: 0,
      recall5: 0,
      recall10: 0,
      ndcg10: 0,
      returned: ranking.length,
    };
  }
  const relevant = new Set(query.relevant);
  return {
    queryId: query.id,
    bucket: query.bucket,
    rr10: reciprocalRankAt(ranking, relevant, limit),
    recall5: recallAt(ranking, relevant, 5),
    recall10: recallAt(ranking, relevant, limit),
    ndcg10: ndcgAt(ranking, relevant, limit),
    returned: ranking.length,
  };
}

function nearestRank(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) {
    return Number.NaN;
  }
  const rank = Math.ceil((p / 100) * sorted.length);
  const index = Math.min(sorted.length - 1, Math.max(0, rank - 1));
  return sorted[index] as number;
}

async function runEngine(
  engine: EngineAdapter,
  corpus: readonly CorpusDoc[],
  queries: readonly QueryRecord[],
  limit: number,
  keepRankings: boolean,
): Promise<EngineRun> {
  const buildStart = process.hrtime.bigint();
  await engine.build(corpus);
  const indexMs = Number(process.hrtime.bigint() - buildStart) / 1e6;

  // Warm up so the latency numbers describe steady state, not JIT compilation.
  for (let round = 0; round < WARMUP_ROUNDS; round += 1) {
    for (const query of queries) {
      engine.search(query.text, limit);
    }
  }

  const samples: number[] = [];
  const outcomes: QueryOutcome[] = [];
  const rankings = new Map<string, readonly string[]>();
  for (let round = 0; round < LATENCY_ROUNDS; round += 1) {
    for (const query of queries) {
      const start = process.hrtime.bigint();
      const ranking = engine.search(query.text, limit);
      samples.push(Number(process.hrtime.bigint() - start) / 1e6);
      if (round === 0) {
        outcomes.push(scoreQuery(query, ranking, limit));
        if (keepRankings) {
          rankings.set(query.id, ranking);
        }
      }
    }
  }
  samples.sort((a, b) => a - b);
  return {
    engine,
    outcomes,
    rankings,
    indexMs,
    latency: { p50: nearestRank(samples, 50), p95: nearestRank(samples, 95) },
  };
}

interface RunSummary {
  readonly positives: MetricSummary;
  readonly buckets: Readonly<Record<string, MetricSummary>>;
  readonly falseRecall: number;
  readonly negatives: number;
}

function summarizeRun(run: EngineRun): RunSummary {
  const positiveRows = run.outcomes.filter((row) => row.bucket !== "negative");
  const negativeRows = run.outcomes.filter((row) => row.bucket === "negative");
  const byBucket = new Map<string, QueryOutcome[]>();
  for (const outcome of run.outcomes) {
    if (outcome.bucket === "negative") {
      continue;
    }
    const list = byBucket.get(outcome.bucket) ?? [];
    list.push(outcome);
    byBucket.set(outcome.bucket, list);
  }
  const buckets: Record<string, MetricSummary> = {};
  for (const [bucket, rows] of byBucket) {
    buckets[bucket] = summarize(rows);
  }
  return {
    positives: summarize(positiveRows),
    buckets,
    falseRecall: falseRecallRate(negativeRows),
    negatives: negativeRows.length,
  };
}

/**
 * Engines that can abstain are the ones under test here (the zh-bm25f family).
 * Everything else always returns `k` results, so the table marks them instead
 * of pretending their 100% "false recall" is a property of the query set.
 */
function supportsAbstention(engineName: string): boolean {
  return engineName.startsWith("zhbm25f") || engineName === "candidate";
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

interface SummaryRow {
  readonly engine: string;
  readonly recall5: number;
  readonly recall10: number;
  readonly mrr10: number;
  readonly ndcg10: number;
  readonly falseRecall: string;
  readonly indexMs: number;
  readonly p50: number;
  readonly p95: number;
}

function toRow(run: EngineRun): SummaryRow {
  const summary = summarizeRun(run);
  return {
    engine: run.engine.name,
    recall5: summary.positives.recall5,
    recall10: summary.positives.recall10,
    mrr10: summary.positives.mrr10,
    ndcg10: summary.positives.ndcg10,
    falseRecall: supportsAbstention(run.engine.name)
      ? formatPercent(summary.falseRecall)
      : "无拒答机制",
    indexMs: run.indexMs,
    p50: run.latency.p50,
    p95: run.latency.p95,
  };
}

function printTable(rows: readonly SummaryRow[]): void {
  const header = [
    "engine".padEnd(24),
    "R@5".padStart(7),
    "R@10".padStart(7),
    "MRR@10".padStart(7),
    "nDCG@10".padStart(8),
    "误召回".padStart(10),
    "index ms".padStart(10),
    "P50 ms".padStart(9),
    "P95 ms".padStart(9),
  ].join("  ");
  console.log(header);
  console.log("-".repeat(header.length));
  for (const row of rows) {
    console.log(
      [
        row.engine.padEnd(24),
        formatRatio(row.recall5).padStart(7),
        formatRatio(row.recall10).padStart(7),
        formatRatio(row.mrr10).padStart(7),
        formatRatio(row.ndcg10).padStart(8),
        row.falseRecall.padStart(10),
        row.indexMs.toFixed(1).padStart(10),
        row.p50.toFixed(3).padStart(9),
        row.p95.toFixed(3).padStart(9),
      ].join("  "),
    );
  }
}

function printBucketTables(runs: readonly EngineRun[]): void {
  const buckets = new Set<string>();
  for (const run of runs) {
    for (const bucket of Object.keys(summarizeRun(run).buckets)) {
      buckets.add(bucket);
    }
  }
  for (const bucket of [...buckets].sort()) {
    console.log(`\n[bucket: ${bucket}]`);
    printTable(
      runs.map((run) => {
        const metrics = summarizeRun(run).buckets[bucket] ?? summarize([]);
        return {
          engine: run.engine.name,
          recall5: metrics.recall5,
          recall10: metrics.recall10,
          mrr10: metrics.mrr10,
          ndcg10: metrics.ndcg10,
          falseRecall: "—",
          indexMs: run.indexMs,
          p50: run.latency.p50,
          p95: run.latency.p95,
        };
      }),
    );
  }
}

function printComparison(runA: EngineRun, runB: EngineRun): void {
  const byIdB = new Map(runB.outcomes.map((outcome) => [outcome.queryId, outcome]));
  const pairs = runA.outcomes
    .filter((outcome) => outcome.bucket !== "negative")
    .map((outcome) => ({ a: outcome, b: byIdB.get(outcome.queryId) }))
    .filter((pair): pair is { a: QueryOutcome; b: QueryOutcome } => pair.b !== undefined);

  const a = pairs.map((pair) => pair.a.rr10);
  const b = pairs.map((pair) => pair.b.rr10);
  const sign = signTest(a, b);
  const bootstrap = pairedBootstrap(a, b, { seed: COMPARE_SEED, resamples: 10_000 });

  console.log("");
  console.log(`[compare ${runA.engine.name} vs ${runB.engine.name}] n=${pairs.length}`);
  console.log(`  wins / ties / losses (RR@10): ${sign.wins} / ${sign.ties} / ${sign.losses}`);
  console.log(`  sign test p = ${sign.pValue.toFixed(4)}`);
  console.log(
    `  ΔMRR@10 = ${bootstrap.delta.toFixed(4)} ` +
      `[${bootstrap.lower.toFixed(4)}, ${bootstrap.upper.toFixed(4)}] ` +
      `(${(bootstrap.confidence * 100).toFixed(0)}% bootstrap, ${bootstrap.resamples} resamples)`,
  );
}

function printFailures(
  run: EngineRun,
  queries: readonly QueryRecord[],
): void {
  const byId = new Map(queries.map((query) => [query.id, query]));
  console.log(`\n[failures ${run.engine.name}]`);
  let printed = 0;
  let total = 0;
  for (const outcome of run.outcomes) {
    if (outcome.bucket === "negative" || outcome.rr10 > 0) {
      continue;
    }
    total += 1;
    if (printed >= 20) {
      continue;
    }
    printed += 1;
    const query = byId.get(outcome.queryId);
    if (!query) continue;
    const top = run.rankings.get(outcome.queryId) ?? [];
    console.log(`  ${query.id}`);
    console.log(`    query:    ${query.text}`);
    console.log(`    expected: ${query.relevant.join(", ")}`);
    console.log(`    top-10:   ${top.length === 0 ? "(no results)" : top.join(", ")}`);
  }
  if (total === 0) {
    console.log("  (none)");
  } else if (total > printed) {
    console.log(`  ... and ${total - printed} more`);
  }
}

// ---------------------------------------------------------------------------
// Sealed verification
// ---------------------------------------------------------------------------

interface VerifyReport {
  readonly ok: boolean;
  readonly lines: readonly string[];
}

async function verifySealed(): Promise<VerifyReport> {
  const lines: string[] = [];
  let ok = true;
  const manifestPath = join(SEALED_DIR, "manifest.json");
  const manifest = (await fileExists(manifestPath))
    ? (JSON.parse(await readFile(manifestPath, "utf8")) as {
        files?: Record<string, { sha256: string; lines: number }>;
        counts?: { docs?: number; queries?: number; buckets?: Record<string, number> };
        seed?: number;
      })
    : null;
  if (!manifest) {
    lines.push("MISSING manifest.json");
    ok = false;
  }

  for (const name of [CORPUS_PATH, QUERIES_PATH]) {
    const path = join(SEALED_DIR, name);
    if (!(await fileExists(path))) {
      lines.push(`MISSING ${name}`);
      ok = false;
      continue;
    }
    const sha = await sha256File(path);
    const text = await readFile(path, "utf8");
    const count = text.split("\n").filter((line) => line.length > 0).length;
    lines.push(`${name}: ${count} lines, sha256 ${sha}`);
    const expected = manifest?.files?.[name];
    if (!expected) {
      lines.push(`  no manifest entry for ${name}`);
      ok = false;
      continue;
    }
    if (expected.sha256 !== sha) {
      lines.push(`  MISMATCH sha256 (manifest ${expected.sha256})`);
      ok = false;
    }
    if (expected.lines !== count) {
      lines.push(`  MISMATCH line count (manifest ${expected.lines})`);
      ok = false;
    }
  }
  if (manifest) {
    lines.push(
      `manifest: seed=${manifest.seed ?? "?"} ` +
        `docs=${manifest.counts?.docs ?? "?"} queries=${manifest.counts?.queries ?? "?"} ` +
        `buckets=${JSON.stringify(manifest.counts?.buckets ?? {})}`,
    );
  }
  return { ok, lines };
}

async function appendSealedRunLog(engineNames: readonly string[]): Promise<void> {
  const path = join(SEALED_DIR, "runs.log");
  const line = `${new Date().toISOString()}\tcommit=${gitCommit()}\tengines=${engineNames.join(",")}\n`;
  await appendFile(path, line, "utf8");
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

async function main(): Promise<number> {
  let options: CliOptions | { readonly help: true };
  try {
    options = parseArgs(process.argv.slice(2));
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 2;
  }
  if ("help" in options) {
    console.log(usage());
    return 0;
  }

  if (options.split === "sealed" && options.verifyOnly) {
    const report = await verifySealed();
    for (const line of report.lines) {
      console.log(line);
    }
    console.log(report.ok ? "sealed verification OK" : "sealed verification FAILED");
    return report.ok ? 0 : 1;
  }

  const dir = splitDir(options.split);
  const corpusPath = join(dir, CORPUS_PATH);
  const queriesPath = join(dir, QUERIES_PATH);
  if (!(await fileExists(corpusPath)) || !(await fileExists(queriesPath))) {
    console.error(
      `split "${options.split}" is not prepared at ${dir}; run npm run bench:prepare`,
    );
    return 1;
  }
  const corpus = await readCorpus(corpusPath);
  const queries = await readQueries(queriesPath);
  const corpusSha = await sha256File(corpusPath);
  const queriesSha = await sha256File(queriesPath);

  const engines = await resolveEngines({
    engines: options.engines,
    ...(options.candidatePath === undefined
      ? {}
      : { candidatePath: options.candidatePath }),
  });
  if (engines.length === 0) {
    console.error("no engines selected");
    return 1;
  }

  console.log(
    `split=${options.split} docs=${corpus.length} queries=${queries.length} engines=${engines.length}`,
  );

  const keepRankings = options.split === "dev";
  const runs: EngineRun[] = [];
  for (const engine of engines) {
    const run = await runEngine(engine, corpus, queries, options.limit, keepRankings);
    runs.push(run);
    if (engine.notes && engine.notes.length > 0) {
      console.log(`  ${engine.name} ${engine.version}: ${engine.notes.join("; ")}`);
    }
  }

  console.log("");
  printTable(runs.map(toRow));
  if (options.split === "dev" || options.split === "val") {
    printBucketTables(runs);
  }

  if (options.compare !== null) {
    const [nameA, nameB] = options.compare;
    const runA = runs.find((run) => run.engine.name === nameA);
    const runB = runs.find((run) => run.engine.name === nameB);
    if (!runA || !runB) {
      console.error(`--compare: engine "${!runA ? nameA : nameB}" was not run`);
      return 1;
    }
    printComparison(runA, runB);
  }

  if (options.showFailures) {
    for (const run of runs) {
      printFailures(run, queries);
    }
  }

  const resultsDir = join(RESULTS_ROOT, options.split);
  await ensureDir(resultsDir);
  for (const run of runs) {
    const file = join(resultsDir, `${sanitizeFileName(run.engine.name)}.json`);
    const summary = summarizeRun(run);
    const payload = {
      split: options.split,
      engine: run.engine.name,
      engineVersion: run.engine.version,
      notes: run.engine.notes ?? [],
      gitCommit: gitCommit(),
      node: process.version,
      icu: process.versions.icu ?? null,
      dataset: { corpusSha256: corpusSha, queriesSha256: queriesSha },
      metrics: {
        overall: summary.positives,
        buckets: summary.buckets,
        falseRecallRate: summary.falseRecall,
        negativeQueries: summary.negatives,
      },
      performance: {
        indexMs: run.indexMs,
        p50: run.latency.p50,
        p95: run.latency.p95,
      },
      // Numbers only — no query text, no ranked id lists outside dev.
      perQuery: run.outcomes.map((outcome) => ({
        queryId: outcome.queryId,
        bucket: outcome.bucket,
        rr10: outcome.rr10,
        recall5: outcome.recall5,
        recall10: outcome.recall10,
        ndcg10: outcome.ndcg10,
        returned: outcome.returned,
      })),
    };
    await writeFile(file, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
    console.log(`wrote ${relative(REPO_ROOT, file)}`);
  }

  if (options.split === "sealed") {
    await appendSealedRunLog(runs.map((run) => run.engine.name));
  }
  return 0;
}

function sanitizeFileName(name: string): string {
  return name.replace(/[^a-zA-Z0-9._-]+/g, "_");
}

main().then(
  (code) => process.exit(code),
  (error) => {
    console.error(error instanceof Error ? error.stack : String(error));
    process.exit(1);
  },
);
