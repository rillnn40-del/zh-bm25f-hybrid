/**
 * CMRC 2018 preparation for the `dev` and `val` splits.
 *
 * Source (verified 2026-12-15): the official GitHub repository
 * `ymcui/cmrc2018`, branch `master`, SQuAD-style JSON:
 *   - squad-style-data/cmrc2018_train.json   (2403 paragraphs, 10142 questions)
 *   - squad-style-data/cmrc2018_dev.json     (848 paragraphs, 3219 questions)
 * Article level carries `title`; paragraph level carries `context` and `id`;
 * QA level carries `question` and `answers[].text`. Every CMRC paragraph lives
 * in its own article, so a paragraph is the natural retrieval unit.
 *
 * The Hugging Face mirror `hfl/cmrc2018` exposes only
 * `{ id, context, question, answers }` — no `title` — so the GitHub JSON is the
 * better source for a "paragraph of <wiki entry>" retrieval task.
 */

import { writeFile } from "node:fs/promises";
import { join } from "node:path";

import {
  RAW_ROOT,
  ensureDir,
  fileExists,
  readTextFile,
  sha256File,
  splitDir,
  type SourceRef,
} from "../lib/io.ts";
import { sampleSpread, shuffled } from "../lib/random.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";
import { buildAliasBucket } from "./alias.ts";
import { prepareDuRetrievalSlice } from "./dureader.ts";
import { writeSplit } from "./write-split.ts";

const TRAIN_URL =
  "https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_train.json";
const DEV_URL =
  "https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json";

export const CMRC_REPO_REVISION = "c0eb1b6ba219847457e6af3180da722bbeb656af";
const TRAIN_SHA256 =
  "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212";
const DEV_SHA256 =
  "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f";

const SEED_DEV = 20_180;
const SEED_VAL = 20_181;

interface CmrcAnswer {
  readonly text: string;
}

interface CmrcQa {
  readonly id: string;
  readonly question: string;
  readonly answers: readonly CmrcAnswer[];
}

interface CmrcParagraph {
  readonly id: string;
  readonly context: string;
  readonly qas: readonly CmrcQa[];
}

interface CmrcArticle {
  readonly id: string;
  readonly title: string;
  readonly paragraphs: readonly CmrcParagraph[];
}

interface CmrcDump {
  readonly version: string;
  readonly data: readonly CmrcArticle[];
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

/** One document per CMRC paragraph; `title` is the article (wiki entry) name. */
function toDocuments(dump: CmrcDump): CorpusDoc[] {
  const docs: CorpusDoc[] = [];
  for (const article of dump.data) {
    for (const paragraph of article.paragraphs) {
      docs.push({
        id: paragraph.id,
        title: article.title.trim(),
        content: paragraph.context.trim(),
      });
    }
  }
  return docs;
}

function hashSeed(text: string): number {
  let hash = 2_166_136_261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16_777_619);
  }
  return hash >>> 0;
}

export interface CmrcSelection {
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
}

export interface CmrcSplitPlan {
  readonly split: "dev" | "val";
  readonly positives: number;
  readonly negatives: number;
  readonly seed: number;
  /** Optional dev-only enrichment of the corpus + an extra query bucket. */
  readonly aliasBucket?: boolean;
}

export interface CmrcSplitResult {
  readonly split: "dev" | "val";
  readonly dir: string;
  readonly docs: number;
  readonly queries: number;
  readonly buckets: Readonly<Record<string, number>>;
  readonly avgDocChars: number;
  readonly aliasApplied: boolean;
  readonly aliasNote?: string;
}

/**
 * Builds one split.
 *
 * The corpus is *all* paragraphs of the source file, minus the paragraphs that
 * belong to the no-answer queries. Each no-answer query is an ordinary CMRC
 * question whose own paragraph was removed, so no labelled answer survives and
 * no manual annotation is needed. A handful may still be answerable in
 * principle through near-duplicate paragraphs elsewhere in the file; the
 * manifest records that caveat.
 *
 * Positive and no-answer paragraphs are both drawn from one uniformly spread
 * sample and then split by a seeded shuffle, so neither group is biased toward
 * the start or end of the file.
 */
function buildSplit(
  dump: CmrcDump,
  plan: CmrcSplitPlan,
): { docs: CorpusDoc[]; queries: QueryRecord[] } {
  const allDocs = toDocuments(dump);
  const questionsByParagraph = new Map<string, readonly string[]>();
  for (const article of dump.data) {
    for (const paragraph of article.paragraphs) {
      const questions = paragraph.qas
        .map((qa) => qa.question.trim())
        .filter((question) => question.length > 0);
      if (questions.length > 0) {
        questionsByParagraph.set(paragraph.id, questions);
      }
    }
  }

  const wanted = plan.positives + plan.negatives;
  const spread = sampleSpread([...questionsByParagraph.keys()], wanted, plan.seed);
  const chosen = shuffled(spread, plan.seed ^ 0x9e37_79b9);
  const positiveIds = new Set(chosen.slice(0, plan.positives));
  const negativeIds = chosen.slice(plan.positives);

  const queries: QueryRecord[] = [];
  const orderedPositives = chosen.filter((id) => positiveIds.has(id));
  for (const docId of orderedPositives) {
    const candidates = questionsByParagraph.get(docId) as readonly string[];
    // One question per paragraph, chosen deterministically per paragraph id.
    const question = shuffled(candidates, plan.seed + hashSeed(docId))[0] as string;
    queries.push({
      id: `${plan.split}-${docId}`,
      text: question,
      bucket: "qa",
      relevant: [docId],
    });
  }
  for (const docId of negativeIds) {
    const candidates = questionsByParagraph.get(docId) as readonly string[];
    const question = shuffled(candidates, plan.seed + hashSeed(docId))[0] as string;
    queries.push({
      id: `${plan.split}-${docId}-noanswer`,
      text: question,
      bucket: "negative",
      relevant: [],
    });
  }

  const removed = new Set(negativeIds);
  const docs = allDocs
    .filter((doc) => !removed.has(doc.id))
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return { docs, queries };
}

async function prepareOne(
  plan: CmrcSplitPlan,
  url: string,
  filename: string,
  expectedSha: string,
): Promise<CmrcSplitResult> {
  const rawPath = await downloadCached(url, filename);
  const actualSha = await sha256File(rawPath);
  if (actualSha !== expectedSha) {
    throw new Error(
      `CMRC ${plan.split}: ${filename} sha256 ${actualSha} != pinned ${expectedSha}`,
    );
  }
  const dump = JSON.parse(await readTextFile(rawPath)) as CmrcDump;
  const base = buildSplit(dump, plan);

  // Optional dev-only wiki alias bucket, applied before the split is written
  // so the enriched `aliases` land in corpus.jsonl itself.
  let docs: readonly CorpusDoc[] = base.docs;
  let queries: readonly QueryRecord[] = base.queries;
  let aliasApplied = false;
  let aliasNote: string | undefined;
  let aliasCacheSha: string | undefined;
  if (plan.aliasBucket === true) {
    const alias = await buildAliasBucket(docs, queries);
    docs = alias.docs;
    queries = alias.queries;
    aliasApplied = alias.applied;
    aliasCacheSha = alias.cacheSha256;
    aliasNote = alias.applied
      ? `Wikidata alias bucket: ${alias.aliasCount} alias queries`
      : `Wikidata alias bucket skipped: ${alias.reason ?? "unknown reason"}`;
  }

  const sources: SourceRef[] = [
    {
      role: "corpus+queries",
      url,
      revision: CMRC_REPO_REVISION,
      sha256: expectedSha,
      fields: [
        "data[].title",
        "data[].paragraphs[].id",
        "data[].paragraphs[].context",
        "data[].paragraphs[].qas[].question",
      ],
    },
  ];
  if (aliasApplied) {
    sources.push({
      role: "aliases",
      url: "https://www.wikidata.org/w/api.php?action=wbgetentities (sites=zhwiki)",
      ...(aliasCacheSha === undefined ? {} : { sha256: aliasCacheSha }),
      fields: ["entities.*.labels.zh", "entities.*.aliases.zh"],
    });
  }

  const notes = [
    "Documents are CMRC paragraphs; `title` is the wiki article (entry) name.",
    "The corpus holds every paragraph of the source file except those belonging to no-answer queries.",
    "No-answer queries are ordinary CMRC questions whose paragraph was removed from the corpus; near-duplicate paragraphs elsewhere could make a few answerable in principle.",
    "dev comes from cmrc2018_train, val combines cmrc2018_dev with a harder C-MTEB/DuRetrieval slice; dev and val share no documents (verified).",
  ];
  if (aliasNote !== undefined) {
    notes.push(aliasNote);
  }
  if (plan.split === "val") {
    const du = await prepareDuRetrievalSlice();
    docs = [...docs, ...du.docs];
    queries = [...queries, ...du.queries];
    sources.push(...du.sources);
    notes.push(
      `DuRetrieval hard slice merged into val: ${du.docs.length} web docs, ${du.queries.length} queries.`,
    );
  }

  const written = await writeSplit({
    split: plan.split,
    dir: splitDir(plan.split),
    docs,
    queries,
    sources,
    seed: plan.seed,
    generatedBy: "bench/prepare/cmrc.ts",
    notes,
    ...(aliasApplied ? { extras: { wikidataAliasBucket: true } } : {}),
  });

  return {
    split: plan.split,
    dir: written.dir,
    docs: written.docs,
    queries: written.queries,
    buckets: written.buckets,
    avgDocChars: written.avgDocChars,
    aliasApplied,
    ...(aliasNote === undefined ? {} : { aliasNote }),
  };
}

export async function prepareCmrc(
  options: { readonly aliasBucket?: boolean } = {},
): Promise<CmrcSplitResult[]> {
  const dev = await prepareOne(
    {
      split: "dev",
      positives: 80,
      negatives: 20,
      seed: SEED_DEV,
      aliasBucket: options.aliasBucket ?? true,
    },
    TRAIN_URL,
    "cmrc2018_train.json",
    TRAIN_SHA256,
  );
  const val = await prepareOne(
    { split: "val", positives: 150, negatives: 40, seed: SEED_VAL },
    DEV_URL,
    "cmrc2018_dev.json",
    DEV_SHA256,
  );
  return [dev, val];
}
