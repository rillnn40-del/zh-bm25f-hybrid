/**
 * Direction C (`oov`) split preparation:
 *
 *   1. `video_oov`      — `C-MTEB/VideoRetrieval` (fictional/transliterated entity
 *                         names, anime/film titles, mixed-language queries)
 *   2. `ecom_bilingual` — `C-MTEB/EcomRetrieval` (unspaced multi-attribute Chinese
 *                         strings, brand/model codes, alphanumeric tokens)
 *   3. `glossary_alias` — Wikidata zh+en entities with empty `content` (`""`),
 *                         testing zero-body glossary/terminology indexing & aliases
 *   4. `negative`       — removed-document queries from VideoRetrieval & EcomRetrieval
 *
 * Writes cleanly to `bench/data/oov/` without altering `dev`, `val`, or `sealed`.
 */

import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { asyncBufferFromFile, parquetReadObjects } from "hyparquet";

import {
  RAW_ROOT,
  ensureDir,
  fileExists,
  readTextFile,
  sha256File,
  sha256Text,
  splitDir,
  type SourceRef,
} from "../lib/io.ts";
import { sampleSpread, shuffled } from "../lib/random.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";
import { writeSplit } from "./write-split.ts";

const VIDEO_CORPUS_URL =
  "https://huggingface.co/datasets/C-MTEB/VideoRetrieval/resolve/58c2597a5943a2ba48f4668c3b90d796283c5639/data/corpus-00000-of-00001-3f9eee0a3ef9663e.parquet";
const VIDEO_QUERIES_URL =
  "https://huggingface.co/datasets/C-MTEB/VideoRetrieval/resolve/58c2597a5943a2ba48f4668c3b90d796283c5639/data/queries-00000-of-00001-718fd9848565c08f.parquet";
const VIDEO_QRELS_URL =
  "https://huggingface.co/datasets/C-MTEB/VideoRetrieval-qrels/resolve/main/data/dev-00000-of-00001-06b3de608f2202bb.parquet";

const ECOM_CORPUS_URL =
  "https://huggingface.co/datasets/C-MTEB/EcomRetrieval/resolve/687de13dc7294d6fd9be10c6945f9e8fec8166b9/data/corpus-00000-of-00001-7f0e87850b5c9454.parquet";
const ECOM_QUERIES_URL =
  "https://huggingface.co/datasets/C-MTEB/EcomRetrieval/resolve/687de13dc7294d6fd9be10c6945f9e8fec8166b9/data/queries-00000-of-00001-46d6d2b2f0ad8826.parquet";
const ECOM_QRELS_URL =
  "https://huggingface.co/datasets/C-MTEB/EcomRetrieval-qrels/resolve/39c90699b034ec22ac45b3abf5b0bbb5ffd421f9/data/dev-00000-of-00001-42566aaf5580f662.parquet";

const PINNED_FILES = {
  videoCorpus: {
    file: "video_corpus.parquet",
    url: VIDEO_CORPUS_URL,
    sha256: "02c3000524f7ff40c2a1d5a209f5cde9b81c7f8eadee41f6311bf2b9eeb483c0",
    datasetId: "C-MTEB/VideoRetrieval",
    revision: "58c2597a5943a2ba48f4668c3b90d796283c5639",
  },
  videoQueries: {
    file: "video_queries.parquet",
    url: VIDEO_QUERIES_URL,
    sha256: "0f3df85f0550833d7f5a009b43da777edfb9a298327ee020e02d19f47a3b1173",
    datasetId: "C-MTEB/VideoRetrieval",
    revision: "58c2597a5943a2ba48f4668c3b90d796283c5639",
  },
  videoQrels: {
    file: "video_qrels.parquet",
    url: VIDEO_QRELS_URL,
    sha256: "ce205fa71e98f9d42a7c438e762484ee167ea8a38c97ab2e6f6bdfd494336e95",
    datasetId: "C-MTEB/VideoRetrieval-qrels",
    revision: "faa71382b6a29cf1778d1f436b963e75cb5b927c",
  },
  ecomCorpus: {
    file: "ecom_corpus.parquet",
    url: ECOM_CORPUS_URL,
    sha256: "ad50bc86e74f45ac57ad5b2f475e564a6baef4b286d0af803ac673e26ba0e059",
    datasetId: "C-MTEB/EcomRetrieval",
    revision: "687de13dc7294d6fd9be10c6945f9e8fec8166b9",
  },
  ecomQueries: {
    file: "ecom_queries.parquet",
    url: ECOM_QUERIES_URL,
    sha256: "ddf99eba426a21182755979e5c8f3b0afe93808096437779a7ab2d6a316df686",
    datasetId: "C-MTEB/EcomRetrieval",
    revision: "687de13dc7294d6fd9be10c6945f9e8fec8166b9",
  },
  ecomQrels: {
    file: "ecom_qrels.parquet",
    url: ECOM_QRELS_URL,
    sha256: "189c199c2a3c615f8ec476549039e00f8e49f18905ede786d4003237d71d2933",
    datasetId: "C-MTEB/EcomRetrieval-qrels",
    revision: "39c90699b034ec22ac45b3abf5b0bbb5ffd421f9",
  },
} as const;

const SEED_OOV_VIDEO = 20_250;
const SEED_OOV_ECOM = 20_251;
const SEED_OOV_GLOSSARY = 20_252;

const VIDEO_POS = 120;
const VIDEO_NEG = 20;
const VIDEO_TARGET_DOCS = 1_500;

const ECOM_POS = 120;
const ECOM_NEG = 20;
const ECOM_TARGET_DOCS = 1_500;

const GLOSSARY_TITLE_SAMPLE = 250;
const GLOSSARY_MAX_QUERIES = 60;

const ASCII_OR_DIGIT_RE = /[a-zA-Z0-9]/;
const HAN_RUN_RE = /\p{Script=Han}{3,}/gu;
const zhSeg = new Intl.Segmenter("zh-CN", { granularity: "word" });

interface ParquetRow {
  readonly [column: string]: unknown;
}

async function downloadAndVerify(spec: {
  readonly file: string;
  readonly url: string;
  readonly sha256: string;
}): Promise<string> {
  const path = join(RAW_ROOT, spec.file);
  if (!(await fileExists(path))) {
    await ensureDir(RAW_ROOT);
    const response = await fetch(spec.url, { redirect: "follow" });
    if (!response.ok) {
      throw new Error(`download failed ${response.status} for ${spec.url}`);
    }
    await writeFile(path, Buffer.from(await response.arrayBuffer()));
  }
  const actual = await sha256File(path);
  if (actual !== spec.sha256) {
    throw new Error(`${spec.file} sha256 ${actual} != pinned ${spec.sha256}`);
  }
  return path;
}

/**
 * Objective linguistic flag (independent of any retrieval engine): true when
 * a query contains ASCII letters/digits or a Han run fragmented into >=2 single
 * characters by standard `zh-CN` ICU word segmentation.
 */
function hasOovOrMixedSignal(text: string): boolean {
  if (ASCII_OR_DIGIT_RE.test(text)) {
    return true;
  }
  for (const match of text.matchAll(HAN_RUN_RE)) {
    let singleHanCount = 0;
    for (const part of zhSeg.segment(match[0])) {
      if (part.isWordLike && Array.from(part.segment).length === 1) {
        singleHanCount += 1;
        if (singleHanCount >= 2) {
          return true;
        }
      }
    }
  }
  return false;
}

async function sampleParquetSlice(args: {
  readonly prefix: "video" | "ecom";
  readonly bucket: "video_oov" | "ecom_bilingual";
  readonly corpusSpec: { readonly file: string; readonly url: string; readonly sha256: string };
  readonly queriesSpec: { readonly file: string; readonly url: string; readonly sha256: string };
  readonly qrelsSpec: { readonly file: string; readonly url: string; readonly sha256: string };
  readonly positives: number;
  readonly negatives: number;
  readonly targetDocs: number;
  readonly seed: number;
}): Promise<{
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
}> {
  const [corpusFile, queriesFile, qrelsFile] = await Promise.all([
    downloadAndVerify(args.corpusSpec),
    downloadAndVerify(args.queriesSpec),
    downloadAndVerify(args.qrelsSpec),
  ]);

  const qrels = (await parquetReadObjects({
    file: await asyncBufferFromFile(qrelsFile),
  })) as readonly ParquetRow[];
  const queryRows = (await parquetReadObjects({
    file: await asyncBufferFromFile(queriesFile),
  })) as readonly ParquetRow[];
  const corpusRows = (await parquetReadObjects({
    file: await asyncBufferFromFile(corpusFile),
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
    const text = String(row["text"] ?? "").trim();
    if (text.length > 0) {
      textByQuery.set(String(row["id"]), text);
    }
  }
  const corpusIds = new Set<string>();
  const textById = new Map<string, string>();
  for (const row of corpusRows) {
    const id = String(row["id"]);
    const text = String(row["text"] ?? "").trim();
    if (text.length > 0) {
      corpusIds.add(id);
      textById.set(id, text);
    }
  }

  const usableQids = [...relevantByQuery.keys()]
    .filter(
      (qid) =>
        textByQuery.has(qid) &&
        (relevantByQuery.get(qid) ?? []).some((pid) => corpusIds.has(pid)),
    )
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  const oovMixedQids = usableQids.filter((qid) =>
    hasOovOrMixedSignal(textByQuery.get(qid) as string),
  );
  const plainQids = usableQids.filter(
    (qid) => !hasOovOrMixedSignal(textByQuery.get(qid) as string),
  );

  const halfPos = Math.floor(args.positives / 2);
  const pickedMixed = sampleSpread(
    oovMixedQids,
    Math.min(halfPos, oovMixedQids.length),
    args.seed,
  );
  const remainingNeed = args.positives + args.negatives - pickedMixed.length;
  const pickedMixedSet = new Set(pickedMixed);
  const restPool = [
    ...plainQids,
    ...oovMixedQids.filter((id) => !pickedMixedSet.has(id)),
  ].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const pickedRest = shuffled(
    sampleSpread(restPool, remainingNeed, args.seed ^ 0x45d9_f3b),
    args.seed ^ 0x2545_f491,
  );

  const positiveQids = [
    ...pickedMixed,
    ...pickedRest.slice(0, args.positives - pickedMixed.length),
  ].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const negativeQids = pickedRest.slice(args.positives - pickedMixed.length);

  const positiveDocs = new Set<string>();
  for (const qid of positiveQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      if (corpusIds.has(pid)) positiveDocs.add(pid);
    }
  }
  const forbidden = new Set<string>();
  for (const qid of negativeQids) {
    for (const pid of relevantByQuery.get(qid) ?? []) {
      forbidden.add(pid);
    }
  }

  const distractorTarget = Math.max(0, args.targetDocs - positiveDocs.size);
  const distractorPool = [...corpusIds]
    .filter((id) => !positiveDocs.has(id) && !forbidden.has(id))
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const distractors = sampleSpread(
    distractorPool,
    distractorTarget,
    args.seed ^ 0x68e3_1da4,
  );

  const needed = [...new Set<string>([...positiveDocs, ...distractors])].sort(
    (a, b) => (a < b ? -1 : a > b ? 1 : 0),
  );
  const docs: CorpusDoc[] = needed.map((id) => ({
    id: `${args.prefix}:${id}`,
    content: textById.get(id) as string,
  }));

  const queries: QueryRecord[] = [];
  for (const qid of positiveQids) {
    const rel = [...(relevantByQuery.get(qid) ?? [])]
      .filter((pid) => positiveDocs.has(pid))
      .map((pid) => `${args.prefix}:${pid}`)
      .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    queries.push({
      id: `${args.prefix}-${qid}`,
      text: textByQuery.get(qid) as string,
      bucket: args.bucket,
      relevant: rel,
    });
  }
  for (const qid of negativeQids) {
    queries.push({
      id: `${args.prefix}-${qid}-noanswer`,
      text: textByQuery.get(qid) as string,
      bucket: "negative",
      relevant: [],
    });
  }

  return { docs, queries };
}

interface WikidataEntity {
  readonly id: string;
  readonly labels?: Readonly<Record<string, { readonly value?: string }>>;
  readonly aliases?: Readonly<
    Record<string, readonly { readonly value?: string }[]>
  >;
  readonly descriptions?: Readonly<Record<string, { readonly value?: string }>>;
}

async function buildEmptyContentGlossaryBucket(): Promise<{
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
  readonly applied: boolean;
  readonly cacheSha256?: string;
  readonly note: string;
}> {
  const trainPath = join(RAW_ROOT, "cmrc2018_train.json");
  if (!(await fileExists(trainPath))) {
    return {
      docs: [],
      queries: [],
      applied: false,
      note: "glossary_alias skipped: cmrc2018_train.json not present yet",
    };
  }
  const dump = JSON.parse(await readTextFile(trainPath)) as {
    readonly data: readonly { readonly title: string }[];
  };
  const titles = [
    ...new Set(dump.data.map((a) => a.title.trim()).filter((t) => t.length > 0)),
  ].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const pickedTitles = sampleSpread(
    titles,
    Math.min(GLOSSARY_TITLE_SAMPLE, titles.length),
    SEED_OOV_GLOSSARY,
  );

  const cacheDir = join(RAW_ROOT, "wikidata_oov");
  await ensureDir(cacheDir);
  const payloads: string[] = [];
  try {
    for (let i = 0; i < pickedTitles.length; i += 50) {
      const batch = pickedTitles.slice(i, i + 50);
      const cached = join(
        cacheDir,
        `${sha256Text(batch.join("|")).slice(0, 16)}.json`,
      );
      if (await fileExists(cached)) {
        payloads.push(await readFile(cached, "utf8"));
        continue;
      }
      const params = new URLSearchParams({
        action: "wbgetentities",
        format: "json",
        formatversion: "2",
        sites: "zhwiki",
        titles: batch.join("|"),
        props: "labels|aliases|descriptions",
        languages: "zh|en",
        origin: "*",
      });
      const response = await fetch(
        `https://www.wikidata.org/w/api.php?${params.toString()}`,
        {
          headers: {
            "user-agent": "zh-bm25f-hybrid-bench/0.2 (oov glossary prep)",
          },
          signal: AbortSignal.timeout(15_000),
        },
      );
      if (!response.ok) {
        throw new Error(`wikidata ${response.status}`);
      }
      const body = await response.text();
      await writeFile(cached, body, "utf8");
      payloads.push(body);
    }
  } catch (error) {
    return {
      docs: [],
      queries: [],
      applied: false,
      note: `glossary_alias skipped: ${error instanceof Error ? error.message : String(error)}`,
    };
  }

  const docs: CorpusDoc[] = [];
  const candidateQueries: Array<{ readonly docId: string; readonly alias: string }> =
    [];
  const seenEntity = new Set<string>();

  for (const raw of payloads) {
    const parsed = JSON.parse(raw) as {
      readonly entities?: Record<string, WikidataEntity>;
    };
    for (const entity of Object.values(parsed.entities ?? {})) {
      if (!entity || typeof entity.id !== "string" || seenEntity.has(entity.id)) {
        continue;
      }
      const zhLabel = entity.labels?.["zh"]?.value?.trim();
      if (!zhLabel) continue;
      seenEntity.add(entity.id);

      const summary = entity.descriptions?.["zh"]?.value?.trim() ?? "";
      const seenAliases = new Set<string>([zhLabel.toLowerCase()]);
      const aliases: string[] = [];
      for (const lang of ["zh", "en"] as const) {
        const enLabel =
          lang === "en" ? entity.labels?.["en"]?.value?.trim() : undefined;
        if (enLabel && !seenAliases.has(enLabel.toLowerCase())) {
          seenAliases.add(enLabel.toLowerCase());
          aliases.push(enLabel);
        }
        for (const item of entity.aliases?.[lang] ?? []) {
          const val = item.value?.trim() ?? "";
          if (val.length < 2 || seenAliases.has(val.toLowerCase())) continue;
          seenAliases.add(val.toLowerCase());
          aliases.push(val);
        }
      }
      if (aliases.length === 0) continue;

      const docId = `glossary:${entity.id}`;
      docs.push({
        id: docId,
        title: zhLabel,
        aliases,
        ...(summary.length > 0 ? { summary } : {}),
        content: "",
      });
      for (const alias of aliases) {
        candidateQueries.push({ docId, alias });
      }
    }
  }

  docs.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const picked = shuffled(
    candidateQueries.sort((a, b) =>
      a.docId !== b.docId
        ? a.docId < b.docId
          ? -1
          : 1
        : a.alias < b.alias
          ? -1
          : a.alias > b.alias
            ? 1
            : 0,
    ),
    SEED_OOV_GLOSSARY ^ 0x5f37_5a1c,
  );
  const queries: QueryRecord[] = [];
  const usedDocIds = new Set<string>();
  for (const item of picked) {
    if (usedDocIds.has(item.docId)) continue;
    usedDocIds.add(item.docId);
    queries.push({
      id: `glossary-${String(queries.length + 1).padStart(3, "0")}`,
      text: item.alias,
      bucket: "glossary_alias",
      relevant: [item.docId],
    });
    if (queries.length >= GLOSSARY_MAX_QUERIES) break;
  }

  return {
    docs,
    queries,
    applied: queries.length > 0,
    cacheSha256: sha256Text(payloads.join("\n")),
    note: `Wikidata empty-content bilingual glossary: ${docs.length} docs, ${queries.length} queries`,
  };
}

export async function prepareOov(options: { readonly includeGlossary?: boolean } = {}) {
  const video = await sampleParquetSlice({
    prefix: "video",
    bucket: "video_oov",
    corpusSpec: PINNED_FILES.videoCorpus,
    queriesSpec: PINNED_FILES.videoQueries,
    qrelsSpec: PINNED_FILES.videoQrels,
    positives: VIDEO_POS,
    negatives: VIDEO_NEG,
    targetDocs: VIDEO_TARGET_DOCS,
    seed: SEED_OOV_VIDEO,
  });
  const ecom = await sampleParquetSlice({
    prefix: "ecom",
    bucket: "ecom_bilingual",
    corpusSpec: PINNED_FILES.ecomCorpus,
    queriesSpec: PINNED_FILES.ecomQueries,
    qrelsSpec: PINNED_FILES.ecomQrels,
    positives: ECOM_POS,
    negatives: ECOM_NEG,
    targetDocs: ECOM_TARGET_DOCS,
    seed: SEED_OOV_ECOM,
  });

  const glossary =
    options.includeGlossary === false
      ? { docs: [], queries: [], applied: false, note: "glossary_alias disabled" }
      : await buildEmptyContentGlossaryBucket();

  const docs = [...video.docs, ...ecom.docs, ...glossary.docs];
  const queries = [...video.queries, ...ecom.queries, ...glossary.queries];

  const sources: SourceRef[] = [
    {
      role: "video_oov",
      datasetId: PINNED_FILES.videoCorpus.datasetId,
      url: PINNED_FILES.videoCorpus.url,
      revision: PINNED_FILES.videoCorpus.revision,
      sha256: PINNED_FILES.videoCorpus.sha256,
      fields: ["id", "text"],
    },
    {
      role: "ecom_bilingual",
      datasetId: PINNED_FILES.ecomCorpus.datasetId,
      url: PINNED_FILES.ecomCorpus.url,
      revision: PINNED_FILES.ecomCorpus.revision,
      sha256: PINNED_FILES.ecomCorpus.sha256,
      fields: ["id", "text"],
    },
  ];
  if (glossary.applied && glossary.cacheSha256) {
    sources.push({
      role: "glossary_alias",
      url: "https://www.wikidata.org/w/api.php?action=wbgetentities (zh|en)",
      sha256: glossary.cacheSha256,
      fields: ["entities.*.labels", "entities.*.aliases", "entities.*.descriptions"],
    });
  }

  const written = await writeSplit({
    split: "oov",
    dir: splitDir("oov"),
    docs,
    queries,
    sources,
    seed: SEED_OOV_VIDEO,
    generatedBy: "bench/prepare/oov.ts",
    notes: [
      "Direction C split targeting OOV transliterations/proper nouns (VideoRetrieval), unspaced bilingual model codes (EcomRetrieval), and empty-content glossary cards (Wikidata).",
      glossary.note,
    ],
  });

  return {
    split: "oov" as const,
    ...written,
    glossaryNote: glossary.note,
  };
}
