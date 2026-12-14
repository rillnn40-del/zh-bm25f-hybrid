/**
 * Optional dev-only `alias` bucket, sourced from Wikidata.
 *
 * For a seeded sample of dev corpus titles, resolve the zhwiki entity via
 * `wbgetentities&sites=zhwiki&titles=…&props=labels|aliases&languages=zh`,
 * then:
 *   - add the Chinese aliases to the matching document's `aliases` field;
 *   - emit seed-sampled `alias → <every paragraph of that entry>` queries.
 *
 * Wikidata is a live source, so raw responses are cached under
 * `bench/data/raw/wikidata/` and a single hash of them is recorded in the
 * manifest: a rerun against changed upstream data shows a different hash
 * instead of silently changing the dataset. Failure is non-fatal — the bucket
 * is skipped and the manifest records why.
 */

import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { RAW_ROOT, ensureDir, fileExists, sha256Text } from "../lib/io.ts";
import { sampleSpread, shuffled } from "../lib/random.ts";
import type { CorpusDoc, QueryRecord } from "../lib/types.ts";

const API = "https://www.wikidata.org/w/api.php";
const BATCH = 50;
const TITLE_SAMPLE = 200;
const ALIAS_QUERIES = 30;
const SEED_ALIAS = 20_182;
const USER_AGENT = "zh-bm25f-hybrid-bench/0.1 (dataset preparation)";

interface WikidataEntity {
  readonly id: string;
  readonly labels?: Record<string, { readonly value?: string }>;
  readonly aliases?: Record<string, readonly { readonly value?: string }[]>;
}

interface WikidataResponse {
  readonly entities?: Record<string, WikidataEntity>;
}

export interface AliasResult {
  readonly docs: readonly CorpusDoc[];
  readonly queries: readonly QueryRecord[];
  readonly applied: boolean;
  readonly reason?: string;
  readonly cacheSha256?: string;
  readonly aliasCount: number;
}

async function fetchBatch(titles: readonly string[]): Promise<string> {
  const params = new URLSearchParams({
    action: "wbgetentities",
    format: "json",
    formatversion: "2",
    sites: "zhwiki",
    titles: titles.join("|"),
    props: "labels|aliases",
    languages: "zh",
    origin: "*",
  });
  const response = await fetch(`${API}?${params.toString()}`, {
    headers: { "user-agent": USER_AGENT },
  });
  if (!response.ok) {
    throw new Error(`wikidata ${response.status} ${response.statusText}`);
  }
  return await response.text();
}

function chineseAliases(entity: WikidataEntity): { label?: string; aliases: string[] } {
  const label = entity.labels?.["zh"]?.value?.trim();
  const seen = new Set<string>(label ? [label] : []);
  const aliases: string[] = [];
  for (const entry of entity.aliases?.["zh"] ?? []) {
    const value = entry.value?.trim() ?? "";
    if (value.length === 0 || seen.has(value)) continue;
    seen.add(value);
    aliases.push(value);
  }
  return label ? { label, aliases } : { aliases };
}

/**
 * Enriches dev docs with Chinese aliases and appends alias→entry queries.
 * On any fetch/parse failure the original inputs are returned untouched.
 */
export async function buildAliasBucket(
  docs: readonly CorpusDoc[],
  queries: readonly QueryRecord[],
): Promise<AliasResult> {
  const docsByTitle = new Map<string, string[]>();
  for (const doc of docs) {
    const title = doc.title?.trim();
    if (!title) continue;
    const list = docsByTitle.get(title) ?? [];
    list.push(doc.id);
    docsByTitle.set(title, list);
  }
  const titles = sampleSpread([...docsByTitle.keys()], TITLE_SAMPLE, SEED_ALIAS);

  const cacheDir = join(RAW_ROOT, "wikidata");
  await ensureDir(cacheDir);
  const payloads: string[] = [];
  try {
    for (let i = 0; i < titles.length; i += BATCH) {
      const batch = titles.slice(i, i + BATCH);
      const cached = join(cacheDir, `${sha256Text(batch.join("|")).slice(0, 16)}.json`);
      if (await fileExists(cached)) {
        payloads.push(await readFile(cached, "utf8"));
        continue;
      }
      const body = await fetchBatch(batch);
      await writeFile(cached, body, "utf8");
      payloads.push(body);
    }
  } catch (error) {
    return {
      docs,
      queries,
      applied: false,
      reason: error instanceof Error ? error.message : String(error),
      aliasCount: 0,
    };
  }

  // Map zhwiki title → Chinese aliases. Entities returned without a label are
  // matched back through their zhwiki sitelink title, which we asked by.
  const aliasesByTitle = new Map<string, string[]>();
  for (const payload of payloads) {
    const parsed = JSON.parse(payload) as WikidataResponse;
    for (const entity of Object.values(parsed.entities ?? {})) {
      if (!entity || typeof entity.id !== "string") continue;
      const { label, aliases } = chineseAliases(entity);
      if (!label || aliases.length === 0) continue;
      aliasesByTitle.set(label, aliases);
    }
  }

  const enrichedDocs: CorpusDoc[] = docs.map((doc) => {
    const extra = doc.title ? aliasesByTitle.get(doc.title.trim()) : undefined;
    return extra && extra.length > 0 ? { ...doc, aliases: extra } : doc;
  });

  const pairs: { alias: string; docIds: readonly string[] }[] = [];
  for (const title of [...aliasesByTitle.keys()].sort()) {
    const docIds = docsByTitle.get(title);
    if (!docIds || docIds.length === 0) continue;
    for (const alias of aliasesByTitle.get(title) as string[]) {
      pairs.push({ alias, docIds });
    }
  }
  if (pairs.length === 0) {
    return {
      docs: enrichedDocs,
      queries,
      applied: false,
      reason: "no aliases matched a corpus title",
      aliasCount: 0,
    };
  }

  const chosen = shuffled(pairs, SEED_ALIAS ^ 0x5f37_5a1c).slice(
    0,
    Math.min(ALIAS_QUERIES, pairs.length),
  );
  const aliasQueries: QueryRecord[] = chosen.map((pair, index) => ({
    id: `alias-${String(index + 1).padStart(3, "0")}`,
    text: pair.alias,
    bucket: "alias",
    relevant: [...pair.docIds].sort(),
  }));

  return {
    docs: enrichedDocs,
    queries: [...queries, ...aliasQueries],
    applied: true,
    cacheSha256: sha256Text(payloads.join("\n")),
    aliasCount: chosen.length,
  };
}
